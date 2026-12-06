//! `qwen4::dense::{linear_q8, linear_f16}` against a host f64 reference on
//! synthetic data, at Qwen4's real weight shapes and T ∈ {1, 5, 16, 17, 2048}
//! (one per dispatch path and both `gemm_q8_rows` tile sizes). Rows of `x`
//! past `t` hold NaN: no path may let them reach rows `< t`.
//!
//! Run under the GPU lock: `gpu-run -m "qwen4 dense test" -M 6 -- <test binary>`.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use grout::inkling::weights::{Q8Weight, quantize_q8_0};
use grout::qwen4::dense::{linear_f16, linear_q8};
use rayon::prelude::*;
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

/// Deterministic values in [-scale, scale).
fn lcg(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            ((x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn up<T: cutile::DType + Send + Sync + Clone + 'static>(
    s: &Arc<Stream>,
    v: Vec<T>,
    shape: &[usize],
) -> Result<Arc<Tensor<T>>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
}

const TS: [usize; 5] = [1, 5, 16, 17, 2048];
/// Rows of `x` / `out` allocated (the engine's `t_max`).
const T_MAX: usize = 2048;

/// Input rows `[T_MAX, k]` f16: values for rows `< t`, NaN after.
fn input(seed: u32, t: usize, k: usize) -> (Vec<f16>, Vec<f64>) {
    let v = lcg(seed, t * k, 1.0);
    let mut x16: Vec<f16> = v.iter().map(|&a| f16::from_f32(a)).collect();
    let xf: Vec<f64> = x16.iter().map(|h| h.to_f64()).collect();
    x16.resize(T_MAX * k, f16::NAN);
    (x16, xf)
}

/// Rows checked: all for small t, a spread of 48 for t = 2048.
fn checked_rows(t: usize) -> Vec<usize> {
    if t <= 64 { (0..t).collect() } else { (0..48).map(|i| (i * 977 + 13) % t).chain([0, t - 1]).collect() }
}

/// Max over checked rows of rel-L2(row), and the max abs error relative to
/// the row's max |ref|.
fn compare(got: &[f32], w: &[f64], xf: &[f64], m: usize, k: usize, t: usize) -> (f64, f64) {
    checked_rows(t)
        .par_iter()
        .map(|&r| {
            let x = &xf[r * k..(r + 1) * k];
            let (mut num, mut den, mut amax, mut emax) = (0f64, 0f64, 0f64, 0f64);
            for i in 0..m {
                let want: f64 = w[i * k..(i + 1) * k].iter().zip(x).map(|(a, b)| a * b).sum();
                let g = got[r * m + i] as f64;
                assert!(g.is_finite(), "row {r} col {i}: {g}");
                num += (g - want) * (g - want);
                den += want * want;
                amax = amax.max(want.abs());
                emax = emax.max((g - want).abs());
            }
            ((num / den.max(1e-300)).sqrt(), emax / amax.max(1e-300))
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0.max(b.0), a.1.max(b.1)))
}

/// Q8_0 shapes `(rows, K)`: HC down_inject, HC up, GDN fused, GDN out,
/// QSA fused, shared gate_up, shared down.
const Q8_SHAPES: [(usize, usize); 7] =
    [(264, 8192), (8192, 256), (12352, 2048), (2048, 4096), (9216, 2048), (1024, 2048), (2048, 512)];

#[test]
fn linear_q8_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for (si, &(m, k)) in Q8_SHAPES.iter().enumerate() {
        let wf = lcg(10 + si as u32, m * k, 0.05);
        let (q, sc) = quantize_q8_0(&wf, k);
        // Reference weight: exactly what the codes and scales say.
        let wd: Vec<f64> = q
            .par_iter()
            .enumerate()
            .map(|(i, &c)| c as f64 * sc[i / 32].to_f64())
            .collect();
        let w = Q8Weight { q: up(&s, q, &[m, k])?, s: up(&s, sc, &[m, k / 32])?, rows: m, cols: k };
        for &t in &TS {
            let (x16, xf) = input(100 + t as u32, t, k);
            let x = up(&s, x16, &[T_MAX, k])?;
            let out = Arc::new(api::zeros::<f32>(&[T_MAX, m]).sync_on(&s)?);
            let ctx = ExecutionContext::new(s.clone());
            linear_q8(&ctx, &w, &x, t, &out)?;
            s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            drop(ctx);
            let got = out.clone().to_host_vec().sync_on(&s)?;
            let (rl2, rmax) = compare(&got, &wd, &xf, m, k, t);
            eprintln!("linear_q8 {m}x{k} t={t}: rel-L2 {rl2:.2e}, max/amax {rmax:.2e}");
            assert!(rl2 < 1e-3, "linear_q8 {m}x{k} t={t}: rel-L2 {rl2}");
        }
    }
    Ok(())
}

/// f16 shapes `(rows used, weight rows, K)`: router (+ shared gate + pad),
/// indexer, PLE key, PLE value; the router also with only its 257 live rows.
const F16_SHAPES: [(usize, usize, usize); 5] =
    [(264, 264, 2048), (257, 264, 2048), (640, 640, 2048), (8192, 8192, 2048), (2048, 2048, 2048)];

#[test]
fn linear_f16_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for (si, &(rows, wrows, k)) in F16_SHAPES.iter().enumerate() {
        let w16: Vec<f16> = lcg(50 + si as u32, wrows * k, 0.05).into_iter().map(f16::from_f32).collect();
        let wd: Vec<f64> = w16.iter().map(|h| h.to_f64()).collect();
        let w = up(&s, w16, &[wrows, k])?;
        for &t in &TS {
            let (x16, xf) = input(200 + t as u32, t, k);
            let x = up(&s, x16, &[T_MAX, k])?;
            let out = Arc::new(api::zeros::<f32>(&[T_MAX, rows]).sync_on(&s)?);
            let ctx = ExecutionContext::new(s.clone());
            linear_f16(&ctx, &w, rows, &x, t, &out)?;
            s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            drop(ctx);
            let got = out.clone().to_host_vec().sync_on(&s)?;
            let (rl2, rmax) = compare(&got, &wd, &xf, rows, k, t);
            eprintln!("linear_f16 {rows}/{wrows}x{k} t={t}: rel-L2 {rl2:.2e}, max/amax {rmax:.2e}");
            assert!(rl2 < 1e-5, "linear_f16 {rows}x{k} t={t}: rel-L2 {rl2}");
        }
    }
    Ok(())
}
