//! FP8 prefill of trellis MLPs (`glimmer::fp8`): kernels against host references on synthetic data. Needs a GPU and the
//! cuda-oxide kernels. `gpu-run -m "trellis fp8" -M 8 -- <test binary> --nocapture --test-threads 1`.

use anyhow::{Result, ensure};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, f8e4m3fn};
use cutile::tensor::{Tensor, ToHostVec};
use grout::glimmer::fp8::{self, Codes, LARGE, SMALL};
use grout::glimmer::trellis::{BLOCK_LEN, CodebookKind, PackedTrellisWeight, STEPS, TrellisSpec, build_codebook};
use grout::glimmer::weights;
use grout::nemotron_decision::dequant::{e4m3_to_f32, f32_to_e4m3};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::sync::Arc;

fn setup() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 && weights::fast_path() => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            weights::skip("no CUDA device or no cuda-oxide kernels");
            None
        }
    }
}

fn up<T: cutile::DType>(s: &Arc<Stream>, v: Vec<T>) -> Result<Tensor<T>> {
    Ok(api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?)
}

fn view<A: cutile::DType, T: cutile::DType>(b: &Tensor<A>, shape: &[usize]) -> Tensor<T> {
    let st = if shape.len() == 2 { vec![shape[1] as i32, 1] } else { vec![1] };
    unsafe { Tensor::borrow_raw_parts(b.device_pointer().cu_deviceptr(), b.context().clone(), shape.iter().map(|&d| d as i32).collect(), st) }
}

fn down<T: cutile::DType>(s: &Arc<Stream>, t: &Tensor<T>) -> Result<Vec<T>> {
    let n: usize = t.shape().iter().map(|&d| d as usize).product();
    Ok(Arc::new(view::<T, T>(t, &[n])).to_host_vec().sync_on(s)?)
}

/// Device codes equal `e4m3(w / alpha)` of the host's decode, for block scales over five decades, rows from the middle of a tile.
#[test]
fn dequant_matches_host() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    for (l, r) in [(14, 5), (12, 6), (16, 6), (16, 7)] {
        let spec = TrellisSpec::new(l, r)?;
        let (cb0, cb1, _) = build_codebook(spec, CodebookKind::ThreeInst);
        let (n, k) = (64usize, 512usize);
        let nb = n * k / BLOCK_LEN;
        let mut g = StdRng::seed_from_u64((l * 100 + r) as u64);
        let syms: Vec<u8> = (0..nb * STEPS).map(|_| g.gen_range(0..(1u32 << r)) as u8).collect();
        let init: Vec<i32> = (0..nb).map(|_| g.gen_range(0..(1i32 << (l - r)))).collect();
        let scales: Vec<f16> = (0..nb).map(|_| f16::from_f32(10f32.powf(g.gen_range(-5.0..0.0)))).collect();
        let w = PackedTrellisWeight::from_host_unpacked(&s, n, k, spec, &syms, &init, &scales)?;
        let alpha = w.fp8_alpha();
        let (r0, rows) = (24usize, 32usize);
        let out = up(&s, vec![0xAAu8; n * k])?;
        unsafe { w.dequant_rows_fp8(&ctx, out.device_pointer().cu_deviceptr(), r0, rows)? };
        s.synchronize().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let got = down(&s, &out)?;
        let (mut sub, mut err, mut sq) = (0, 0f64, 0f64);
        for b in 0..rows * k / BLOCK_LEN {
            let j = r0 * k / BLOCK_LEN + b;
            let mut st = init[j] as usize;
            let f = (0.108_465_23f32 / alpha) * scales[j].to_f32();
            for t in 0..STEPS {
                let edge = (st << r) | syms[j * STEPS + t] as usize;
                st = edge & ((1 << (l - r)) - 1);
                for (i, c) in [cb0[edge], cb1[edge]].into_iter().enumerate() {
                    let q = (c / 0.108_465_23).round();
                    let (want, have) = (f32_to_e4m3(q * f), got[b * BLOCK_LEN + 2 * t + i]);
                    // -0 is 0.
                    ensure!(want & 0x7f == have & 0x7f && (want == have || want & 0x7f == 0), "L{l} R{r} block {b} step {t}.{i}: {} -> {have:#x}, want {want:#x}", q * f);
                    sub += usize::from(want & 0x78 == 0 && want & 7 != 0);
                    let d = e4m3_to_f32(have) as f64 - (q * f) as f64;
                    (err, sq) = (err + d * d, sq + (q * f) as f64 * (q * f) as f64);
                }
            }
        }
        ensure!(sub > 0, "no subnormal codes tested");
        ensure!(got[rows * k..].iter().all(|&b| b == 0xAA), "wrote past the rows asked for");
        println!("L{l} R{r}: {} codes equal, {sub} subnormal, rms error {:.4}", rows * k, (err / sq).sqrt());
    }
    Ok(())
}

/// Quantizer codes equal the host's; the GEMM equals an f64 product of the same operands; every tile gives the same bits.
#[test]
fn quantizer_and_gemm_match_host() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let mut g = StdRng::seed_from_u64(5);
    let (cap, k, n) = (256usize, 1536usize, 256usize);
    let x: Vec<f16> = (0..cap * k)
        .map(|i| {
            let (r, v) = (i / k, g.gen_range(-1.0f32..1.0));
            // A zero row, outliers, small values.
            f16::from_f32(if r == 3 { 0.0 } else if i % 701 == 0 { 400.0 * v } else if i % 5 == 0 { 1e-3 * v } else { v })
        })
        .collect();
    let w: Vec<f8e4m3fn> = (0..n * k).map(|_| f8e4m3fn(f32_to_e4m3(g.gen_range(-448.0f32..448.0) * g.gen_range(0.0f32..1.0).powi(4)))).collect();
    let (xd, wd) = (up(&s, x.clone())?, up(&s, w.clone())?);
    let q = Codes { codes: view(&up(&s, vec![0u8; 1])?, &[1, 1]), gs: up(&s, vec![0f32; cap])?, cap, k };
    let cb = up(&s, vec![0u8; cap * k])?;
    let q = Codes { codes: view(&cb, &[cap, k]), ..q };
    let wv = view::<_, f8e4m3fn>(&wd, &[n, k]);
    let alpha = 3.7e-3f32;
    for t in [1usize, 64, 100, 256] {
        fp8::quantize(&ctx, &q, &view(&xd, &[cap, k]), t)?;
        let (codes, gs) = (down(&s, &cb)?, down(&s, &q.gs)?);
        for r in 0..t {
            let am = x[r * k..][..k].iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            let want = if am > 0.0 { am / 448.0 } else { 1.0 };
            ensure!(gs[r] == want, "row {r}: scale {} want {want}", gs[r]);
            let ig = 1.0 / want;
            for j in 0..k {
                let (a, b) = (f32_to_e4m3((x[r * k + j].to_f32() * ig).clamp(-448.0, 448.0)), codes[r * k + j]);
                ensure!(a == b || (a | b) & 0x7f == 0, "row {r} col {j}: {b:#x} want {a:#x}");
            }
        }
        let mut first: Option<Vec<f32>> = None;
        for tl in SMALL.iter().map(|x| x.0).chain([LARGE]) {
            let od = up(&s, vec![0f32; cap * n])?;
            fp8::gemm(&ctx, &view(&od, &[cap, n]), &q, &wv, alpha, t, tl)?;
            let got = down(&s, &od)?[..t * n].to_vec();
            if let Some(f) = &first {
                ensure!(f.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "{t} rows: {tl:?} gives other bits");
                continue;
            }
            let mut worst = 0f64;
            for r in 0..t {
                for j in 0..n {
                    let (mut sum, mut mag) = (0f64, 0f64);
                    for c in 0..k {
                        let p = e4m3_to_f32(codes[r * k + c]) as f64 * e4m3_to_f32(w[j * k + c].0) as f64;
                        (sum, mag) = (sum + p, mag + p.abs());
                    }
                    let sc = alpha as f64 * gs[r] as f64;
                    worst = worst.max((got[r * n + j] as f64 - sum * sc).abs() / (mag * sc).max(1e-30));
                }
            }
            println!("{t} rows: error at most {worst:.2e} of the sum of magnitudes");
            ensure!(worst < 2e-5);
            first = Some(got);
        }
    }
    Ok(())
}
