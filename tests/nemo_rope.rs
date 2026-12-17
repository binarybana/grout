//! Nemotron-Decision YaRN RoPE tables + q-scale (host) and the fused
//! `qkv_rope_pack` kernel against a host f64 reference, at positions around
//! 0, the q-scale step 16383/16384/16385 and the last position 131071, with
//! partial row tiles and the head-major strided K/V views the engine uses.
//!
//! Run under the GPU lock: `gpu-run -m "nemo rope test" -M 6 -- <test binary>`.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::{Tensor, ToHostVec};
use grout::nemotron_decision::rope::{HALF, HEAD_DIM, RopeParams, launch_qkv_rope_pack, rope_ref_f64};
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

fn lcg(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            ((x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn up<T: cutile::DType + Send + Sync + Clone + 'static>(s: &Arc<Stream>, v: Vec<T>) -> Result<Arc<Tensor<T>>> {
    Ok(Arc::new(api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?))
}

unsafe fn view<T: cutile::DType>(t: &Tensor<T>, off: usize, shape: &[usize], strides: &[usize]) -> Tensor<T> {
    let ptr = t.device_pointer().cu_deviceptr() + (off * size_of::<T>()) as u64;
    unsafe {
        Tensor::borrow_raw_parts(
            ptr,
            t.context().clone(),
            shape.iter().map(|&d| d as i32).collect(),
            strides.iter().map(|&d| d as i32).collect(),
        )
    }
}

#[test]
fn yarn_host_tables() {
    let p = RopeParams::default();
    assert_eq!(p.attention_factor(), 1.0);
    let (low, high) = p.correction_range();
    eprintln!("correction range: low {low} high {high}");
    assert!(low < high && low >= 0.0 && high <= 127.0);
    let i32f = p.inv_freq_f32();
    let i64f = p.inv_freq_f64();
    assert_eq!(i32f.len(), HALF);
    for (i, (&a, &b)) in i32f.iter().zip(&i64f).enumerate() {
        let rel = ((a as f64 - b) / b).abs();
        assert!(rel < 2e-6, "inv_freq[{i}] f32 {a} vs f64 {b} (rel {rel:.2e})");
    }
    // Interpolated dims are exactly 1/factor of the plain RoPE frequency.
    assert!((i64f[63] * 16.0 - 1.0 / 5e6f64.powf(126.0 / 128.0)).abs() < 1e-18);
    assert_eq!(i64f[0], 1.0);
    // q-scale: identity below 16384, then bf16(1 + 0.1·ln(1 + floor(pos / 16384)))
    // (the reference's bf16 constants, REFERENCE.md).
    for (pos, want) in [(0usize, 1.0f32), (16383, 1.0), (16384, 1.0703125), (32768, 1.109375), (131071, 1.2109375)] {
        assert_eq!(p.q_scale(pos), want, "bf16 q_scale({pos})");
    }
    let p32 = RopeParams { qscale_bf16: false, ..RopeParams::default() };
    for (pos, want) in [
        (0usize, 1.0f64),
        (16383, 1.0),
        (16384, 1.0 + 0.1 * 2f64.ln()),
        (16385, 1.0 + 0.1 * 2f64.ln()),
        (32768, 1.0 + 0.1 * 3f64.ln()),
        (131071, 1.0 + 0.1 * 8f64.ln()),
    ] {
        let got = p32.q_scale(pos) as f64;
        assert!((got - want).abs() < 1e-6, "q_scale({pos}) = {got}, want {want}");
    }
    // Tables vs the f64 formula: the f32 angle (as torch) is off by at most
    // ~pos·inv·2⁻²⁴ plus the f32 inv_freq rounding.
    let n = 131072;
    let (cos, sin, qs) = p.tables(n);
    assert_eq!(qs.len(), n);
    let mut worst = 0f64;
    for pos in [0usize, 1, 2, 63, 64, 1000, 16383, 16384, 16385, 65535, 131071] {
        for i in 0..HALF {
            let ang = pos as f64 * i64f[i];
            let tol = ang * 4e-7 + 1e-6;
            let ec = (cos[pos * HALF + i] as f64 - ang.cos()).abs();
            let es = (sin[pos * HALF + i] as f64 - ang.sin()).abs();
            worst = worst.max(ec.max(es));
            assert!(ec <= tol && es <= tol, "pos {pos} dim {i}: cos err {ec:.2e} sin err {es:.2e} (tol {tol:.2e})");
        }
    }
    eprintln!("table max |err| vs f64 formula: {worst:.2e}");
}

#[test]
fn qkv_rope_pack_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let (nq, nkv) = (32usize, 8usize);
    let width = (nq + 2 * nkv) * HEAD_DIM;
    let p = RopeParams::default();
    let n_tab = 131072;
    let (cos, sin, qs) = p.tables(n_tab);
    let cos_d = up(&s, cos.clone())?;
    let sin_d = up(&s, sin.clone())?;
    let qs_d = up(&s, qs.clone())?;
    // A small "read" of T rows, chunk at row c0 of `rows` rows (partial
    // tiles), whose positions start at p0 (the tables' rows).
    let t = 100usize;
    for &(p0, c0, rows) in &[(0usize, 0usize, 37usize), (16376, 13, 21), (131040, 50, 32), (131071 - 40, 59, 41)] {
        let qkv_h = lcg(p0 as u32 + 7, rows * width, 2.0);
        let qkv = up(&s, qkv_h.clone())?;
        let q_all = up(&s, vec![f16::from_f32(0.0); t * nq * HEAD_DIM])?;
        let k_all = up(&s, vec![f16::from_f32(0.0); nkv * t * HEAD_DIM])?;
        let v_all = up(&s, vec![f16::from_f32(0.0); nkv * t * HEAD_DIM])?;
        {
            let ctx = ExecutionContext::new(s.clone());
            let qv = unsafe { view(&q_all, c0 * nq * HEAD_DIM, &[rows, nq, HEAD_DIM], &[nq * HEAD_DIM, HEAD_DIM, 1]) };
            let kst = [t * HEAD_DIM, HEAD_DIM, 1];
            let kv = unsafe { view(&k_all, c0 * HEAD_DIM, &[nkv, rows, HEAD_DIM], &kst) };
            let vv = unsafe { view(&v_all, c0 * HEAD_DIM, &[nkv, rows, HEAD_DIM], &kst) };
            let qkvv = unsafe { view(&qkv, 0, &[rows, width], &[width, 1]) };
            let cv = unsafe { view(&cos_d, p0 * HALF, &[rows, HALF], &[HALF, 1]) };
            let sv = unsafe { view(&sin_d, p0 * HALF, &[rows, HALF], &[HALF, 1]) };
            let qsv = unsafe { view(&qs_d, p0, &[rows], &[1]) };
            launch_qkv_rope_pack(&ctx, &qv, &kv, &vv, &qkvv, &cv, &sv, &qsv, rows, nq, nkv)?;
            s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        }
        let qh: Vec<f16> = q_all.to_host_vec().sync_on(&s)?;
        let kh: Vec<f16> = k_all.to_host_vec().sync_on(&s)?;
        let vh: Vec<f16> = v_all.to_host_vec().sync_on(&s)?;
        let mut emax = 0f64;
        for r in 0..rows {
            let pos = p0 + r;
            let c64: Vec<f64> = cos[pos * HALF..(pos + 1) * HALF].iter().map(|&v| v as f64).collect();
            let s64: Vec<f64> = sin[pos * HALF..(pos + 1) * HALF].iter().map(|&v| v as f64).collect();
            for h in 0..nq + 2 * nkv {
                let x: Vec<f64> = qkv_h[r * width + h * HEAD_DIM..][..HEAD_DIM].iter().map(|&v| v as f64).collect();
                let (want, got): (Vec<f64>, Vec<f64>) = if h < nq {
                    let w = rope_ref_f64(&x, &c64, &s64, qs[pos] as f64);
                    let g = qh[((c0 + r) * nq + h) * HEAD_DIM..][..HEAD_DIM].iter().map(|v| v.to_f64()).collect();
                    (w, g)
                } else if h < nq + nkv {
                    let w = rope_ref_f64(&x, &c64, &s64, 1.0);
                    let g = kh[((h - nq) * t + c0 + r) * HEAD_DIM..][..HEAD_DIM].iter().map(|v| v.to_f64()).collect();
                    (w, g)
                } else {
                    let g = vh[((h - nq - nkv) * t + c0 + r) * HEAD_DIM..][..HEAD_DIM].iter().map(|v| v.to_f64()).collect();
                    (x.clone(), g)
                };
                for dd in 0..HEAD_DIM {
                    let e = (got[dd] - want[dd]).abs();
                    emax = emax.max(e);
                    assert!(
                        e <= 1e-3 * want[dd].abs() + 1e-4,
                        "p0 {p0} row {r} head {h} dim {dd}: got {} want {}",
                        got[dd],
                        want[dd]
                    );
                }
            }
        }
        // Rows outside the chunk are untouched (zero).
        for r in (0..t).filter(|&r| r < c0 || r >= c0 + rows) {
            assert!(qh[r * nq * HEAD_DIM..][..nq * HEAD_DIM].iter().all(|v| v.to_f32() == 0.0), "q row {r} written");
            for h in 0..nkv {
                assert!(kh[(h * t + r) * HEAD_DIM..][..HEAD_DIM].iter().all(|v| v.to_f32() == 0.0), "k row {r} written");
            }
        }
        eprintln!("p0 {p0} c0 {c0} rows {rows}: max |err| {emax:.2e}");
    }
    Ok(())
}

/// Host tables vs the Python reference dump (`scripts/nemotron_decision_reference.py rope`,
/// `testdata/nemotron_decision/rope_reference.json`; override with `GROUT_NEMO_ROPE_REF`).
/// Skips when the file is absent.
#[test]
fn yarn_tables_match_python_dump() {
    let path = std::env::var("GROUT_NEMO_ROPE_REF").unwrap_or_else(|_| {
        format!("{}/testdata/nemotron_decision/rope_reference.json", env!("CARGO_MANIFEST_DIR"))
    });
    let Ok(text) = std::fs::read_to_string(&path) else {
        eprintln!("skipping: {path} missing");
        return;
    };
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    let f = |x: &serde_json::Value| x.as_f64().unwrap();
    let p = RopeParams::default();
    assert_eq!(f(&v["attention_scaling"]), p.attention_factor());
    let inv = p.inv_freq_f32();
    let mut inv_ulps = 0u32;
    for (i, want) in v["inv_freq"].as_array().unwrap().iter().enumerate() {
        let w = f(want) as f32;
        let d = (inv[i].to_bits() as i64 - w.to_bits() as i64).unsigned_abs() as u32;
        inv_ulps = inv_ulps.max(d);
        assert!(d <= 1, "inv_freq[{i}]: {} vs python {w} ({d} ulps)", inv[i]);
    }
    let pos: Vec<usize> = v["positions"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let n = pos.iter().max().unwrap() + 1;
    let (cos, sin, qs) = p.tables(n);
    let mut worst = 0f64;
    for (pi, &ps) in pos.iter().enumerate() {
        let wc = v["cos"][pi].as_array().unwrap();
        let ws = v["sin"][pi].as_array().unwrap();
        // Rows hold the 64 frequencies (split-half: lane i + 64 repeats lane
        // i), or all 128 lanes.
        assert!(wc.len() == HALF || wc.len() == 2 * HALF, "cos row of {}", wc.len());
        for i in 0..HALF {
            if wc.len() == 2 * HALF {
                assert_eq!(f(&wc[i]), f(&wc[i + HALF]));
            }
            // f32 angle identical up to the inv_freq ulp; cos/sin of it.
            let tol = 2e-6 + if inv_ulps > 0 { ps as f64 * 1.2e-7 } else { 0.0 };
            let ec = (cos[ps * HALF + i] as f64 - f(&wc[i])).abs();
            let es = (sin[ps * HALF + i] as f64 - f(&ws[i])).abs();
            worst = worst.max(ec.max(es));
            assert!(ec <= tol && es <= tol, "pos {ps} dim {i}: cos {} vs {}, sin {} vs {}", cos[ps * HALF + i], f(&wc[i]), sin[ps * HALF + i], f(&ws[i]));
        }
        let wq = f(&v["qscale_bf16"][pi]) as f32;
        assert_eq!(qs[ps], wq, "q-scale at {ps}");
        let p32 = RopeParams { qscale_bf16: false, ..RopeParams::default() };
        assert_eq!(p32.q_scale(ps), f(&v["qscale_f32"][pi]) as f32, "f32 q-scale at {ps}");
    }
    eprintln!("python rope dump: inv_freq max {inv_ulps} ulp, cos/sin max |diff| {worst:.2e}");
}
