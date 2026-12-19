//! `glimmer::kernels` against host references on synthetic data (no checkpoint needed, but a GPU).
//! `gpu-run -m "glimmer kernels" -M 8 -- <test binary> --test-threads 1`.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use grout::dense_fp4::{Nvfp4Weight, gemm_nvfp4};
use grout::glimmer::config::*;
use grout::glimmer::kernels as k;
use grout::glimmer::weights::{NvLinear, Part};
use grout::nemotron_decision::dequant::{E2M1, e4m3_to_f32, f32_to_e4m3, nvfp4_row_host};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::sync::Arc;

fn setup() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            grout::glimmer::weights::skip("no CUDA device");
            None
        }
    }
}

fn up<T: cutile::DType>(s: &Arc<Stream>, v: &[T], shape: &[usize]) -> Result<Tensor<T>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s)?;
    t.reshape(shape).map_err(|e| anyhow!("{e:?}"))
}

fn down<T: cutile::DType>(s: &Arc<Stream>, t: &Tensor<T>) -> Result<Vec<T>> {
    let n: usize = t.shape().iter().map(|&d| d as usize).product();
    let flat = unsafe { Tensor::<T>::borrow_raw_parts(t.device_pointer().cu_deviceptr(), t.context().clone(), vec![n as i32], vec![1]) };
    Ok(Arc::new(flat).to_host_vec().sync_on(s)?)
}

/// `t`'s bytes as a `[rows, cols]` tensor of `T`.
fn cast<T: cutile::DType>(t: &Tensor<u8>, shape: &[usize]) -> Tensor<T> {
    unsafe {
        Tensor::borrow_raw_parts(
            t.device_pointer().cu_deviceptr(),
            t.context().clone(),
            shape.iter().map(|&d| d as i32).collect(),
            vec![shape[1] as i32, 1],
        )
    }
}

fn randn(r: &mut StdRng, n: usize, sd: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let (a, b): (f32, f32) = (r.gen_range(1e-7..1.0), r.gen_range(0.0..1.0));
            sd * (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
        })
        .collect()
}

fn rms(x: &[f32], eps: f32) -> Vec<f64> {
    let ms = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len() as f64 + eps as f64;
    x.iter().map(|&v| v as f64 / ms.sqrt()).collect()
}

fn close(what: &str, got: f64, want: f64, rel: f64, abs: f64) {
    assert!((got - want).abs() <= rel * want.abs() + abs, "{what}: got {got}, want {want}");
}

/// Half an f16 ulp plus f32 noise.
const F16_REL: f64 = 5.5e-4;
const F16_ABS: f64 = 6.2e-8;

#[test]
fn norms_and_residual() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let mut r = StdRng::seed_from_u64(1);
    let (cap, t, h) = (64usize, 13usize, HIDDEN);
    // Rows of very different magnitude, some all zero, some tiny (eps matters).
    let mut h0 = randn(&mut r, cap * h, 1.0);
    let mut y = randn(&mut r, cap * h, 1.0);
    for i in 0..cap {
        let m = [1.0, 300.0, 1e-3, 0.0, 1e-4][i % 5];
        (0..h).for_each(|j| y[i * h + j] *= m);
        let m = [1.0, 40.0, 1e-3][i % 3];
        (0..h).for_each(|j| h0[i * h + j] *= m);
    }
    let w1: Vec<f32> = randn(&mut r, h, 0.3).iter().map(|v| 1.0 + v).collect();
    let w2: Vec<f32> = randn(&mut r, h, 3.0);
    let rs: Vec<f32> = (0..cap).map(|i| 0.5 + i as f32 * 0.1).collect();
    let (dh0, dy, drs) = (up(&s, &h0, &[cap, h])?, up(&s, &y, &[cap, h])?, up(&s, &rs, &[cap])?);
    let (dw1, dw2) = (up(&s, &w1, &[h])?, up(&s, &w2, &[h])?);
    let h1 = up(&s, &vec![0f32; cap * h], &[cap, h])?;
    let x = up(&s, &vec![f16::ZERO; cap * h], &[cap, h])?;
    let x0 = up(&s, &vec![f16::ZERO; cap * h], &[cap, h])?;
    k::post_add_pre(&ctx, &h1, &x, &dh0, &dy, &drs, &dw1, &dw2, t)?;
    k::rms_f16(&ctx, &x0, &dh0, &dw2, RMS_EPS, t)?;
    let (gh, gx, gx0) = (down(&s, &h1)?, down(&s, &x)?, down(&s, &x0)?);
    for i in 0..t {
        let row = i * h..(i + 1) * h;
        let ys: Vec<f32> = y[row.clone()].iter().map(|v| v * rs[i]).collect();
        let p = rms(&ys, POST_NORM_EPS);
        let hn: Vec<f32> = (0..h).map(|j| (h0[i * h + j] as f64 + p[j] * w1[j] as f64) as f32).collect();
        let z = rms(&hn, RMS_EPS);
        let z0 = rms(&h0[row], RMS_EPS);
        let inv = if hn[0] != 0.0 { (z[0] / hn[0] as f64).abs() } else { 0.0 };
        for j in 0..h {
            // f32 error of the sum is relative to its terms, not to the (possibly cancelled) result.
            let terms = h0[i * h + j].abs() as f64 + (p[j] * w1[j] as f64).abs();
            close("h1", gh[i * h + j] as f64, hn[j] as f64, 0.0, 1e-6 * terms + 1e-12);
            let w = w2[j] as f64;
            close("x", gx[i * h + j].to_f32() as f64, z[j] * w, F16_REL, F16_ABS + 2e-6 * terms * inv * w.abs());
            close("rms", gx0[i * h + j].to_f32() as f64, z0[j] * w, F16_REL, F16_ABS);
        }
    }
    // A row's bits do not depend on the number of rows.
    let (h1b, xb) = (up(&s, &vec![0f32; cap * h], &[cap, h])?, up(&s, &vec![f16::ZERO; cap * h], &[cap, h])?);
    k::post_add_pre(&ctx, &h1b, &xb, &dh0, &dy, &drs, &dw1, &dw2, 1)?;
    assert_eq!(down(&s, &h1b)?[..h], gh[..h]);
    assert_eq!(down(&s, &xb)?[..h], gx[..h]);
    Ok(())
}

#[test]
fn swiglu_and_softcap() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let mut r = StdRng::seed_from_u64(2);
    let (cap, t) = (64usize, 9usize);
    let mut gu = randn(&mut r, cap * 2 * INTER, 4.0);
    gu[0] = -200.0; // exp overflow: silu -> 0
    gu[1] = 200.0;
    let rs: Vec<f32> = (0..cap).map(|i| if i == 0 { 1.0 } else { 0.3 * i as f32 }).collect();
    let (dg, drs) = (up(&s, &gu, &[cap, 2 * INTER])?, up(&s, &rs, &[cap])?);
    let out = up(&s, &vec![f16::ZERO; cap * INTER], &[cap, INTER])?;
    k::silu_mul(&ctx, &out, &dg, &drs, t)?;
    let g = down(&s, &out)?;
    for i in 0..t {
        for j in 0..INTER {
            let a = (gu[i * 2 * INTER + j] * rs[i]) as f64;
            let b = (gu[i * 2 * INTER + INTER + j] * rs[i]) as f64;
            close("swiglu", g[i * INTER + j].to_f32() as f64, a / (1.0 + (-a).exp()) * b, F16_REL, F16_ABS);
        }
    }
    let (n, m) = (3usize, 0.19611613513818404f32);
    let x = randn(&mut r, n * VOCAB, 60.0);
    let (dx, o) = (up(&s, &x, &[n, VOCAB])?, up(&s, &vec![0f32; n * VOCAB], &[n, VOCAB])?);
    k::softcap(&ctx, &o, &dx, m, n)?;
    for (a, b) in down(&s, &o)?.iter().zip(&x) {
        close("softcap", *a as f64, 20.0 * (*b as f64 * m as f64 / 20.0).tanh(), 1e-6, 1e-6);
    }
    Ok(())
}

/// Random NVFP4 rows: codes `[n, k/2]`, scales `[n, k/16]`.
fn random_nv(r: &mut StdRng, n: usize, kk: usize) -> (Vec<u8>, Vec<u8>) {
    ((0..n * kk / 2).map(|_| r.r#gen()).collect(), (0..n * kk / 16).map(|_| r.gen_range(0x20u8..0x60)).collect())
}

#[test]
fn embedding_gather() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let mut r = StdRng::seed_from_u64(3);
    let (v, h, g2, cap) = (96usize, HIDDEN, 3.1e-4f32, 64usize);
    let (c, sc) = random_nv(&mut r, v, h);
    let (dc, ds) = (up(&s, &c, &[c.len()])?, up(&s, &sc, &[sc.len()])?);
    let w = NvLinear {
        n: v,
        k: h,
        w: Nvfp4Weight { codes: cast(&dc, &[v, h / 2]), scales: cast(&ds, &[v, h / 16]), n: v, k: h },
        parts: vec![Part { name: "embed", rows: 0..v, weight_scale_2: g2, input_scale: None }],
    };
    let ids: Vec<u32> = (0..cap).map(|i| ((i * 37 + 95) % v) as u32).collect();
    let di = up(&s, &ids, &[cap])?;
    for norm in [true, false] {
        let out = up(&s, &vec![0f32; cap * h], &[cap, h])?;
        k::embed(&ctx, &out, &di, &w, 11, norm)?;
        let g = down(&s, &out)?;
        for i in 0..11 {
            let id = ids[i] as usize;
            let e: Vec<f32> =
                nvfp4_row_host(&c[id * h / 2..(id + 1) * h / 2], &sc[id * h / 16..(id + 1) * h / 16], g2, false).iter().map(|x| x.to_f32()).collect();
            let want: Vec<f64> = if norm { rms(&e, RMS_EPS) } else { e.iter().map(|&x| x as f64).collect() };
            for j in 0..h {
                close("embed", g[i * h + j] as f64, want[j], if norm { 1e-6 } else { 0.0 }, 0.0);
            }
        }
    }
    Ok(())
}

/// Host NVFP4 activation quantizer (REFERENCE.md §4): packed codes, scales, row scale.
fn quant_host(x: &[f16], stat: Option<f32>) -> (Vec<u8>, Vec<u8>, f32) {
    let s = stat.unwrap_or_else(|| x.iter().fold(0f32, |m, v| m.max(v.to_f32().abs())).max(1e-12) / 2688.0);
    let (mut codes, mut scales) = (Vec::new(), Vec::new());
    for b in x.chunks_exact(16) {
        let am = b.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
        let sc = f32_to_e4m3((am / (6.0 * s)).clamp(2f32.powi(-9), 448.0));
        let q = e4m3_to_f32(sc) * s;
        let c: Vec<u8> = b
            .iter()
            .map(|v| {
                let a = (v.to_f32() / q).clamp(-6.0, 6.0);
                // Nearest magnitude, ties to the even code.
                let (mut best, mut bd) = (0usize, f32::MAX);
                for (i, &m) in E2M1[..8].iter().enumerate() {
                    let d = (a.abs() - m).abs();
                    if d < bd || (d == bd && i % 2 == 0) {
                        (best, bd) = (i, d);
                    }
                }
                best as u8 | if a.is_sign_negative() { 8 } else { 0 }
            })
            .collect();
        codes.extend(c.chunks_exact(2).map(|p| p[0] | p[1] << 4));
        scales.push(sc);
    }
    (codes, scales, s)
}

/// The two codes of a byte, with -0 mapped to +0.
fn nibbles(b: u8) -> (u8, u8) {
    let f = |c: u8| if c & 7 == 0 { 0 } else { c };
    (f(b & 15), f(b >> 4))
}

#[test]
fn quantizer_and_w4a4_gemm() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let mut r = StdRng::seed_from_u64(4);
    let (cap, t) = (64usize, 21usize);
    for kk in [HIDDEN, INTER] {
        let mut x: Vec<f16> = randn(&mut r, cap * kk, 1.0).into_iter().map(f16::from_f32).collect();
        // Outliers, small blocks (the 2^-9 clamp) and an all-zero row.
        for i in 0..cap {
            x[i * kk + 7 * i] = f16::from_f32(50.0);
            (32..48).for_each(|j| x[i * kk + j] = f16::from_f32(x[i * kk + j].to_f32() * 1e-5));
            if i == 5 {
                x[i * kk..(i + 1) * kk].fill(f16::ZERO);
            }
        }
        let dx = up(&s, &x, &[cap, kk])?;
        for stat in [None, Some(0.0041f32)] {
            let (bc, bs) = (up(&s, &vec![0u8; cap * kk / 2], &[cap * kk / 2])?, up(&s, &vec![0u8; cap * kk / 16], &[cap * kk / 16])?);
            let (qc, qs): (Tensor<f4e2m1fnx2>, Tensor<f8e4m3fn>) = (cast(&bc, &[cap, kk / 2]), cast(&bs, &[cap, kk / 16]));
            let rs = up(&s, &vec![0f32; cap], &[cap])?;
            k::quantize_rows(&ctx, &qc, &qs, &rs, &dx, stat, t)?;
            let (gc, gs, gr) = (down(&s, &bc)?, down(&s, &bs)?, down(&s, &rs)?);
            let mut xq = vec![0f32; t * kk];
            for i in 0..t {
                let (hc, hs, hr) = quant_host(&x[i * kk..(i + 1) * kk], stat);
                assert_eq!(gr[i], if stat.is_some() { 1.0 } else { hr }, "row scale {i}");
                assert_eq!(gs[i * kk / 16..(i + 1) * kk / 16], hs[..], "block scales, row {i}, K {kk}, {stat:?}");
                for (j, (a, b)) in gc[i * kk / 2..(i + 1) * kk / 2].iter().zip(&hc).enumerate() {
                    assert_eq!(nibbles(*a), nibbles(*b), "codes row {i} byte {j} K {kk} {stat:?}");
                    for (e, c) in [(2 * j, b & 15), (2 * j + 1, b >> 4)] {
                        xq[i * kk + e] = E2M1[c as usize] * e4m3_to_f32(hs[e / 16]) * hr;
                    }
                }
            }
            // The native GEMM on these codes = the emulated product.
            let n = 128usize;
            let ws2 = 2.3e-4f32;
            let (wc, wsc) = random_nv(&mut r, n, kk);
            let (dwc, dws) = (up(&s, &wc, &[wc.len()])?, up(&s, &wsc, &[wsc.len()])?);
            let w = Nvfp4Weight { codes: cast(&dwc, &[n, kk / 2]), scales: cast(&dws, &[n, kk / 16]), n, k: kk };
            let out = up(&s, &vec![0f32; cap * n], &[cap, n])?;
            gemm_nvfp4(&ctx, &out, &qc, &qs, &w, ws2 * stat.unwrap_or(1.0), false)?;
            let g = down(&s, &out)?;
            for i in 0..t {
                for a in 0..n {
                    let (mut want, mut mag) = (0f64, 0f64);
                    for j in 0..kk {
                        let b = wc[a * kk / 2 + j / 2];
                        let c = if j % 2 == 0 { b & 15 } else { b >> 4 };
                        let p = (E2M1[c as usize] * e4m3_to_f32(wsc[a * kk / 16 + j / 16])) as f64 * ws2 as f64 * xq[i * kk + j] as f64;
                        want += p;
                        mag += p.abs();
                    }
                    close("w4a4 gemm", (g[i * n + a] * gr[i]) as f64, want, 0.0, 2e-6 * mag + 1e-9);
                }
            }
        }
    }
    Ok(())
}
