//! `qwen4::mtp::quant_launch` (the MTP experts' NVFP4-at-load quantizer)
//! bit for bit against a host port of the reference's
//! `nvfp4_quantize_weight` (scripts/qwen4_reference.py): global scale bits,
//! e4m3 block scales and packed e2m1 codes (low nibble = even element), in
//! both output layouts (H = 2: gate/up rows interleaved; H = 1: down).
//! Data: random bf16 with whole-zero 16-blocks, exact E2M1 midpoints, signed
//! zeros and a per-projection outlier.
//!
//! Run under the GPU lock: `gpu-run -m "qwen4 mtp test" -M 6 -- <test binary>`.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::bf16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use grout::qwen4::dptr;
use grout::qwen4::mtp::quant_launch;
use std::sync::Arc;

fn gpu() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            eprintln!("skipping: no CUDA device");
            None
        }
    }
}

fn up<T: cutile::DType + Send + Sync + Clone + 'static>(s: &Arc<Stream>, v: Vec<T>, shape: &[usize]) -> Result<Arc<Tensor<T>>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
}

/// All 127 non-negative finite e4m3fn values, by code.
fn e4m3_table() -> Vec<f32> {
    (0u8..0x7f)
        .map(|c| {
            let (e, m) = ((c >> 3) as i32, (c & 7) as f32);
            if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) }
        })
        .collect()
}

/// f32 → e4m3fn code, round to nearest even (x >= 0, <= 464).
fn to_e4m3(t: &[f32], x: f32) -> u8 {
    let mut best = 0usize;
    for (i, &v) in t.iter().enumerate() {
        let (d, db) = ((v as f64 - x as f64).abs(), (t[best] as f64 - x as f64).abs());
        if d < db || (d == db && i % 2 == 0) {
            best = i;
        }
    }
    best as u8
}

/// The reference recipe on one projection `[r, k]`: (gs, codes [r·k], scales [r·k/16]).
fn quant_ref(t: &[f32], w: &[f32], k: usize) -> (f32, Vec<u8>, Vec<u8>) {
    let amax = w.iter().fold(0f32, |a, &x| a.max(x.abs()));
    let gs = amax / 2688.0;
    let mut codes = Vec::with_capacity(w.len());
    let mut scales = Vec::with_capacity(w.len() / 16);
    for b in w.chunks(16) {
        let a16 = b.iter().fold(0f32, |a, &x| a.max(x.abs()));
        let mut sc = to_e4m3(t, a16 / (6.0 * gs));
        if sc == 0 {
            sc = 0x38; // 1.0
        }
        let s = t[sc as usize];
        scales.push(sc);
        for &v in b {
            let x = v / (s * gs);
            let a = x.abs();
            let c = (a > 0.25) as u8
                + (a >= 0.75) as u8
                + (a > 1.25) as u8
                + (a >= 1.75) as u8
                + (a > 2.5) as u8
                + (a >= 3.5) as u8
                + (a > 5.0) as u8;
            codes.push(c | if x.is_sign_negative() { 8 } else { 0 });
        }
    }
    let _ = k;
    (gs, codes, scales)
}

/// Synthetic projection data (bf16-representable).
fn data(seed: u64, n: usize, k: usize) -> Vec<bf16> {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut v: Vec<f32> = (0..n).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * 0.02).collect();
    for (i, x) in v.iter_mut().enumerate() {
        let r = next() % 97;
        if r == 0 {
            *x = -0.0;
        } else if r == 1 {
            *x *= 40.0;
        }
        // A whole zero block now and then.
        if (i / 16) % 61 == 7 {
            *x = if i % 2 == 0 { 0.0 } else { -0.0 };
        }
    }
    // Exact midpoints of a block whose amax maps to scale 6 · s.
    for p in 0..(n / (16 * k)).max(1) {
        let b = &mut v[p * 16 * k..p * 16 * k + 16];
        let mids = [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0];
        for (j, x) in b.iter_mut().enumerate() {
            *x = mids[j % 8] / 6.0 * 0.5 * if j >= 8 { -1.0 } else { 1.0 };
        }
    }
    v.into_iter().map(bf16::from_f32).collect()
}

fn check<const H: usize>(s: &Arc<Stream>, p: usize, r: usize, k: usize) -> Result<()> {
    let t = e4m3_table();
    let x: Vec<bf16> = (0..p).flat_map(|i| data(i as u64 + 11 * k as u64, r * k, k)).collect();
    let xd = up(s, x.clone(), &[p * r * k])?;
    let wd = up(s, vec![0u8; p * r * k / 2], &[p * r * k / 2])?;
    let sd = up(s, vec![0u8; p * r * k / 16], &[p * r * k / 16])?;
    let gd = up(s, vec![0f32; p], &[p])?;
    let ctx = ExecutionContext::new(s.clone());
    quant_launch::<H>(&ctx, s, dptr(&xd), dptr(&wd), dptr(&sd), dptr(&gd), p, r, k)?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    drop(ctx);
    let (w, sc, g) = (
        wd.clone().to_host_vec().sync_on(s)?,
        sd.clone().to_host_vec().sync_on(s)?,
        gd.clone().to_host_vec().sync_on(s)?,
    );
    let (kp, ks) = (k / 2, k / 16);
    let mut bad = 0usize;
    for pp in 0..p {
        let xf: Vec<f32> = x[pp * r * k..(pp + 1) * r * k].iter().map(|v| v.to_f32()).collect();
        let (gs, codes, scales) = quant_ref(&t, &xf, k);
        assert_eq!(g[pp].to_bits(), gs.to_bits(), "gs of projection {pp}");
        for row in 0..r {
            let orow = (pp / H) * r + row;
            let half = pp % H;
            for c in 0..ks {
                let got = sc[orow * H * ks + half * ks + c];
                let want = scales[row * ks + c];
                if got != want && bad < 10 {
                    eprintln!("scale p {pp} row {row} blk {c}: got {got:#x} want {want:#x}");
                }
                bad += (got != want) as usize;
            }
            for c in 0..kp {
                let got = w[orow * H * kp + half * kp + c];
                let want = codes[row * k + 2 * c] | codes[row * k + 2 * c + 1] << 4;
                if got != want && bad < 10 {
                    eprintln!("code p {pp} row {row} byte {c}: got {got:#x} want {want:#x}");
                }
                bad += (got != want) as usize;
            }
        }
    }
    assert_eq!(bad, 0, "{bad} mismatches (P {p}, R {r}, K {k}, H {H})");
    Ok(())
}

#[test]
fn nvfp4_quant_matches_reference() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    // gate|up: 2 experts of [512, 2048] gate + up, interleaved.
    check::<2>(&s, 4, 512, 2048)?;
    // down: 3 experts of [2048, 512].
    check::<1>(&s, 3, 2048, 512)?;
    Ok(())
}
