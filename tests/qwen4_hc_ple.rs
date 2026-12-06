//! Qwen4 hyper-connection mixer / inject and PLE block (workstream D) against
//! host f64 references on synthetic data (gate G1), plus ignored G2 checks
//! against the transformers reference op dumps (`scripts/qwen4_reference.py
//! --dump-ops`).
//!
//! Projections: the blocks take their Q8_0 / f16 projection as a callback
//! (`hc_pre_with`, `ple_block_with`); these tests pass local ones (Inkling's
//! `gemv_q8` / `gemm_q8_rows` on the GPU, or a host f64 projection) so they
//! do not depend on `dense` (workstream E). `hc_pre` / `ple_block` with the
//! real `dense` are tried too and skipped while `dense` is a stub.
//!
//! Run: `gpu-run -m "qwen4 hc tests" -M 6 -- <test binary> --test-threads 1`
//! (`--ignored` for the G2 and timing tests).

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, memcpy_dtoh_async, memcpy_htod_async};
use cutile::tensor::{Reshape, Tensor};
use cutile::tile_kernel::TileKernel;
use grout::inkling::kernels::{gemm_q8_rows, gemv_q8};
use grout::inkling::weights::quantize_q8_0;
use grout::qwen4::config::{HC, HC_DI_ROWS, HC_RANK, HIDDEN, RESID};
use grout::qwen4::hc::{HcScratch, hc_inject, hc_pre, hc_pre_with};
use grout::qwen4::ple::{PLE_HIST, PleScratch, PleState, ple_block, ple_block_with, ple_post};
use grout::qwen4::weights::{HcWeights, PleWeights};
use grout::qwen4::{D, Q8Weight, dptr, rows_view};
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;

const EPS: f64 = 1e-6;

// ---------------------------------------------------------------- helpers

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

fn up<T: cutile::DType + Send + Sync + Clone + 'static>(s: &Arc<Stream>, v: Vec<T>, shape: &[usize]) -> Result<D<T>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
}

fn zeros<T: cutile::DType + cutile::cuda_core::DeviceCopy>(s: &Arc<Stream>, shape: &[usize]) -> Result<D<T>> {
    Ok(Arc::new(api::zeros::<T>(shape).sync_on(s)?))
}

/// The first `n` elements of `t` (synchronous).
fn d2h<T: Copy + Default>(s: &Arc<Stream>, t: &Tensor<T>, n: usize) -> Result<Vec<T>>
where
    T: cutile::DType,
{
    let mut v = vec![T::default(); n];
    unsafe { memcpy_dtoh_async(v.as_mut_ptr(), dptr(t), n, s) }.map_err(|e| anyhow!("{e:?}"))?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    Ok(v)
}

/// Writes `v` to the start of `t` (synchronous).
fn h2d<T: cutile::DType>(s: &Arc<Stream>, t: &Tensor<T>, v: &[T]) -> Result<()> {
    unsafe { memcpy_htod_async(dptr(t), v.as_ptr(), v.len(), s) }.map_err(|e| anyhow!("{e:?}"))?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))
}

fn sync(s: &Arc<Stream>) -> Result<()> {
    s.synchronize().map_err(|e| anyhow!("{e:?}"))
}

fn f16v(v: &[f32]) -> Vec<f16> {
    v.iter().map(|&x| f16::from_f32(x)).collect()
}

fn rel_l2(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut num, mut den) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        num += (g - w) * (g - w);
        den += w * w;
    }
    (num / den.max(1e-300)).sqrt()
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa * bb).sqrt()
}

fn to64<T: Copy>(v: &[T], f: impl Fn(T) -> f64) -> Vec<f64> {
    v.iter().map(|&x| f(x)).collect()
}

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Host Q8_0 weight: device copy + the dequantized values the GPU uses.
fn q8(s: &Arc<Stream>, w: &[f32], rows: usize, cols: usize) -> Result<(Q8Weight, Vec<f32>)> {
    let (q, sc) = quantize_q8_0(w, cols);
    let deq: Vec<f32> = q.iter().enumerate().map(|(i, &v)| v as f32 * sc[i / 32].to_f32()).collect();
    let qw = Q8Weight { q: up(s, q, &[rows, cols])?, s: up(s, sc, &[rows, cols / 32])?, rows, cols };
    Ok((qw, deq))
}

/// Test-local Q8_0 projection on the GPU: `gemv_q8` at t = 1, 16-row
/// `gemm_q8_rows` tiles otherwise (`out` needs `t.next_multiple_of(16)` rows).
fn q8_proj(ctx: &ExecutionContext, w: &Q8Weight, x: &Tensor<f16>, t: usize, out: &Tensor<f32>) -> Result<()> {
    let k_tiles = (w.cols / 256) as i32;
    if t == 1 {
        let br: usize = match w.rows {
            0..=2047 => 8,
            2048..=4095 => 16,
            _ => 64,
        };
        unsafe {
            gemv_q8(out, x, &*w.q, &*w.s, 0i32, 0i32, k_tiles)
                .generics(vec![br.to_string(), "256".into(), "8".into(), "2".into()])
                .grid((w.rows.div_ceil(br) as u32, 1, 1))
                .execute(ctx)
        }
        .map_err(|e| anyhow!("gemv_q8: {e:?}"))?;
    } else {
        for tile in 0..t.div_ceil(16) {
            unsafe {
                gemm_q8_rows(out, x, &*w.q, &*w.s, tile as i32, tile as i32, k_tiles)
                    .generics(vec!["64".into(), "256".into(), "8".into(), "16".into()])
                    .grid((w.rows.div_ceil(64) as u32, 1, 1))
                    .execute(ctx)
            }
            .map_err(|e| anyhow!("gemm_q8_rows: {e:?}"))?;
        }
    }
    Ok(())
}

/// Host projection `out[r] = W · x[r]` for r < t (f64 accumulation, f32
/// out); `x` is read back from the device, so the stream is synced.
fn host_proj(s: &Arc<Stream>, w: &[f32], rows: usize, x: &Tensor<f16>, t: usize, out: &Tensor<f32>) -> Result<()> {
    let k = w.len() / rows;
    let xv: Vec<f64> = to64(&d2h(s, x, t * k)?, |v: f16| v.to_f32() as f64);
    let y: Vec<f32> = (0..t * rows)
        .into_par_iter()
        .map(|i| {
            let (r, o) = (i / rows, i % rows);
            let (wr, xr) = (&w[o * k..][..k], &xv[r * k..][..k]);
            wr.iter().zip(xr).map(|(&a, &b)| a as f64 * b).sum::<f64>() as f32
        })
        .collect();
    h2d(s, out, &y)
}

fn matvec(w: &[f32], rows: usize, x: &[f64]) -> Vec<f64> {
    let k = x.len();
    (0..rows).map(|o| w[o * k..][..k].iter().zip(x).map(|(&a, &b)| a as f64 * b).sum()).collect()
}

/// Grouped RMSNorm (per 2048) with the folded weight, f64.
fn gnorm(x: &[f64], w: &[f32]) -> Vec<f64> {
    let mut y = vec![0f64; x.len()];
    for (g, (xs, ys)) in x.chunks(HIDDEN).zip(y.chunks_mut(HIDDEN)).enumerate() {
        let ms = xs.iter().map(|v| v * v).sum::<f64>() / HIDDEN as f64;
        let inv = 1.0 / (ms + EPS).sqrt();
        for (c, (a, b)) in xs.iter().zip(ys.iter_mut()).enumerate() {
            *b = a * inv * w[g * HIDDEN + c] as f64;
        }
    }
    y
}

// --------------------------------------------------------- HC reference

struct HostHc {
    norm: Vec<f32>,
    /// Dequantized `down_inject` `[264, 8192]` and `up` `[8192, 256]`.
    di: Vec<f32>,
    up: Vec<f32>,
}

/// One row of the mixer in f64: `(m [2048], inj [4])`.
fn hc_ref(h: &HostHc, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let xn = gnorm(x, &h.norm);
    let d = matvec(&h.di, HC_DI_ROWS, &xn);
    let lo: Vec<f64> = d[..HC_RANK].iter().map(|&v| (v / 4.0) * sig(v / 4.0)).collect();
    let g: Vec<f64> = matvec(&h.up, RESID, &lo).into_iter().map(sig).collect();
    let m = (0..HIDDEN).map(|c| (0..HC).map(|s| g[s * HIDDEN + c] * xn[s * HIDDEN + c]).sum::<f64>() / 4.0).collect();
    let inj = (0..HC).map(|s| 2.0 * sig(d[HC_RANK + s] / 4.0)).collect();
    (m, inj)
}

/// Synthetic mixer weights (`final_mixer`: inject rows zero).
fn synth_hc(s: &Arc<Stream>, seed: u32, final_mixer: bool) -> Result<(HcWeights, HostHc)> {
    let norm: Vec<f32> = lcg(seed, RESID, 0.3).into_iter().map(|v| 1.0 + v).collect();
    let mut di = lcg(seed + 1, HC_DI_ROWS * RESID, 2.0 * (3.0 / RESID as f32).sqrt());
    let inj_rows = if final_mixer { 0 } else { HC };
    di[(HC_RANK + inj_rows) * RESID..].fill(0.0);
    let upw = lcg(seed + 2, RESID * HC_RANK, 3.0 * (3.0 / HC_RANK as f32).sqrt());
    let (dq, ddeq) = q8(s, &di, HC_DI_ROWS, RESID)?;
    let (uq, udeq) = q8(s, &upw, RESID, HC_RANK)?;
    let w = HcWeights { norm: up(s, norm.clone(), &[RESID])?, down_inject: dq, up: uq };
    Ok((w, HostHc { norm, di: ddeq, up: udeq }))
}

/// Residual rows with per-stream magnitudes 0.5..20 (as after many layers).
fn synth_x(seed: u32, t: usize) -> Vec<f32> {
    let mut x = lcg(seed, t * RESID, 1.0);
    for (i, v) in x.iter_mut().enumerate() {
        let s = (i / HIDDEN) % HC;
        *v *= [0.5f32, 3.0, 20.0, 1.0][s];
    }
    x
}

fn skip_unimplemented(r: Result<()>, what: &str) -> Result<bool> {
    match r {
        Ok(()) => Ok(true),
        Err(e) if format!("{e:#}").contains("unimplemented") => {
            eprintln!("  {what}: skipped ({e:#})");
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

#[test]
fn hc_pre_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for &final_mixer in &[false, true] {
        let (w, h) = synth_hc(&s, 11 + final_mixer as u32, final_mixer)?;
        for &t in &[1usize, 5, 16, 37] {
            let t_max = 48;
            let sc = HcScratch::new(&s, t_max, 0)?;
            let xh = synth_x(100 + t as u32, t);
            let x = up(&s, [xh.clone(), vec![0f32; (t_max - t) * RESID]].concat(), &[t_max, RESID])?;
            let m = zeros::<f16>(&s, &[t_max, HIDDEN])?;
            let inj = zeros::<f32>(&s, &[t_max, HC])?;
            let ctx = ExecutionContext::new(s.clone());
            let inj_arg = if final_mixer { None } else { Some(&*inj) };
            hc_pre_with(&ctx, &w, &x, t, &sc, &m, inj_arg, q8_proj)?;
            sync(&s)?;
            let got_m = to64(&d2h(&s, &m, t * HIDDEN)?, |v: f16| v.to_f32() as f64);
            let got_i = to64(&d2h(&s, &inj, t * HC)?, |v: f32| v as f64);
            let (mut want_m, mut want_i) = (Vec::new(), Vec::new());
            for r in 0..t {
                let (mm, ii) = hc_ref(&h, &to64(&xh[r * RESID..][..RESID], |v| v as f64));
                want_m.extend(mm);
                want_i.extend(ii);
            }
            let em = rel_l2(&got_m, &want_m);
            println!("hc_pre final={final_mixer} t={t}: m rel-L2 {em:.2e}");
            assert!(em <= 1e-3, "m rel-L2 {em}");
            if final_mixer {
                assert!(got_i.iter().all(|&v| v == 0.0), "final mixer wrote inj");
                assert!(d2h(&s, &sc.inj_sink, t_max * HC)?.iter().all(|&v| v == 0.0), "inj sink written");
            } else {
                let ei = rel_l2(&got_i, &want_i);
                println!("  inj rel-L2 {ei:.2e}");
                assert!(ei <= 1e-3, "inj rel-L2 {ei}");
            }
            // The same through `dense::linear_q8` once workstream E lands.
            let m2 = zeros::<f16>(&s, &[t_max, HIDDEN])?;
            if skip_unimplemented(hc_pre(&ctx, &w, &x, t, &sc, &m2, inj_arg), "hc_pre with dense::linear_q8")? {
                sync(&s)?;
                let got2 = to64(&d2h(&s, &m2, t * HIDDEN)?, |v: f16| v.to_f32() as f64);
                let e2 = rel_l2(&got2, &want_m);
                println!("  dense::linear_q8: m rel-L2 {e2:.2e}");
                assert!(e2 <= 1e-3, "dense m rel-L2 {e2}");
            }
        }
    }
    Ok(())
}

/// Per-row kernels: t rows in one call == t calls of one row (the final
/// mixer path, through a one-row `rows_view`), bit for bit, given the same
/// per-row projection.
#[test]
fn hc_pre_rows_independent() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let (w, h) = synth_hc(&s, 21, false)?;
    let t = 19;
    let t_max = 32;
    let sc = HcScratch::new(&s, t_max, 0)?;
    let xh = synth_x(7, t);
    let x = up(&s, [xh, vec![0f32; (t_max - t) * RESID]].concat(), &[t_max, RESID])?;
    let proj = |ctx: &ExecutionContext, wq: &Q8Weight, xx: &Tensor<f16>, n: usize, out: &Tensor<f32>| {
        let _ = ctx;
        let dq = if wq.rows == HC_DI_ROWS { &h.di } else { &h.up };
        host_proj(&s, dq, wq.rows, xx, n, out)
    };
    let (m, inj) = (zeros::<f16>(&s, &[t_max, HIDDEN])?, zeros::<f32>(&s, &[t_max, HC])?);
    let ctx = ExecutionContext::new(s.clone());
    hc_pre_with(&ctx, &w, &x, t, &sc, &m, Some(&inj), proj)?;
    sync(&s)?;
    let (all_m, all_i) = (d2h(&s, &m, t * HIDDEN)?, d2h(&s, &inj, t * HC)?);
    for r in 0..t {
        let xr = unsafe { rows_view(&x, r, 1) };
        let (m1, i1) = (zeros::<f16>(&s, &[16, HIDDEN])?, zeros::<f32>(&s, &[16, HC])?);
        hc_pre_with(&ctx, &w, &xr, 1, &sc, &m1, Some(&i1), proj)?;
        sync(&s)?;
        let got = d2h(&s, &m1, HIDDEN)?;
        assert!(got.iter().zip(&all_m[r * HIDDEN..]).all(|(a, b)| a.to_bits() == b.to_bits()), "row {r} m");
        assert_eq!(d2h(&s, &i1, HC)?, all_i[r * HC..][..HC].to_vec(), "row {r} inj");
    }
    Ok(())
}

#[test]
fn hc_inject_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for &t in &[1usize, 37] {
        let t_max = 48;
        let xh = synth_x(3 + t as u32, t_max);
        let yh = lcg(5, t_max * HIDDEN, 4.0);
        let ih: Vec<f32> = lcg(9, t_max * HC, 1.0).into_iter().map(|v| 1.0 + v).collect();
        let (x, y, inj) = (up(&s, xh.clone(), &[t_max, RESID])?, up(&s, yh.clone(), &[t_max, HIDDEN])?, up(&s, ih.clone(), &[t_max, HC])?);
        let xo = up(&s, vec![-7f32; t_max * RESID], &[t_max, RESID])?;
        let ctx = ExecutionContext::new(s.clone());
        hc_inject(&ctx, &x, &xo, &inj, &y, t)?;
        sync(&s)?;
        let got = d2h(&s, &xo, t_max * RESID)?;
        let (mut gd, mut wd, mut go, mut wo) = (vec![], vec![], vec![], vec![]);
        for r in 0..t {
            for sidx in 0..HC {
                for c in 0..HIDDEN {
                    let i = r * RESID + sidx * HIDDEN + c;
                    let upd = ih[r * HC + sidx] as f64 * yh[r * HIDDEN + c] as f64;
                    gd.push(got[i] as f64 - xh[i] as f64);
                    wd.push(upd);
                    go.push(got[i] as f64);
                    wo.push(xh[i] as f64 + upd);
                }
            }
        }
        let (ed, eo) = (rel_l2(&gd, &wd), rel_l2(&go, &wo));
        println!("hc_inject t={t}: update rel-L2 {ed:.2e}, x_out rel-L2 {eo:.2e}");
        assert!(ed <= 1e-5 && eo <= 1e-6, "{ed} {eo}");
        assert!(got[t * RESID..].iter().all(|&v| v == -7.0), "rows >= t written");
    }
    Ok(())
}

// --------------------------------------------------------- PLE reference

/// e4m3fn byte → value.
fn e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (((b >> 3) & 0xF) as i32, (b & 7) as f32);
    if e == 0 { sign * m / 8.0 * 2f32.powi(-6) } else { sign * (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

struct HostPle {
    key: Vec<f32>,
    value: Vec<f32>,
    nk: Vec<f32>,
    nq: Vec<f32>,
    nc: Vec<f32>,
    /// Lag-major `[4, RESID]`.
    conv: Vec<f32>,
}

/// PLE output rows (`out`, to add to X) for a whole sequence from position
/// 0, in f64. `key` / `val` rows are the (scaled) projections.
fn ple_ref_from_proj(h: &HostPle, x: &[f64], key: &[f64], val: &[f64], t: usize) -> Vec<f64> {
    let mut gvn = vec![0f64; t * RESID];
    let mut gv = vec![0f64; t * RESID];
    for r in 0..t {
        let kn = gnorm(&key[r * RESID..][..RESID], &h.nk);
        let qn = gnorm(&x[r * RESID..][..RESID], &h.nq);
        for s in 0..HC {
            let dot: f64 = (0..HIDDEN).map(|c| kn[s * HIDDEN + c] * qn[s * HIDDEN + c]).sum::<f64>() / (HIDDEN as f64).sqrt();
            let sg = if dot == 0.0 { 0.0 } else { dot.signum() * dot.abs().max(1e-6).sqrt() };
            let g = sig(sg);
            for c in 0..HIDDEN {
                gv[r * RESID + s * HIDDEN + c] = g * val[r * HIDDEN + c];
            }
        }
        let n = gnorm(&gv[r * RESID..][..RESID], &h.nc);
        gvn[r * RESID..][..RESID].copy_from_slice(&n);
    }
    let mut out = vec![0f64; t * RESID];
    for r in 0..t {
        for c in 0..RESID {
            let mut acc = 0f64;
            for lag in 0..4 {
                if r >= 3 * lag {
                    acc += h.conv[lag * RESID + c] as f64 * gvn[(r - 3 * lag) * RESID + c];
                }
            }
            out[r * RESID + c] = gv[r * RESID + c] + acc * sig(acc);
        }
    }
    out
}

fn synth_ple(s: &Arc<Stream>, seed: u32) -> Result<(PleWeights, HostPle)> {
    let f16r = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(|x| f16::from_f32(x).to_f32()).collect() };
    let key = f16r(lcg(seed, RESID * HIDDEN, 0.05));
    let value = f16r(lcg(seed + 1, HIDDEN * HIDDEN, 0.05));
    let norm = |sd: u32| -> Vec<f32> { lcg(sd, RESID, 0.3).into_iter().map(|v| 1.0 + v).collect() };
    let (nk, nq, nc) = (norm(seed + 2), norm(seed + 3), norm(seed + 4));
    let conv = lcg(seed + 5, 4 * RESID, 0.6);
    let w = PleWeights {
        key: up(s, f16v(&key), &[RESID, HIDDEN])?,
        value: up(s, f16v(&value), &[HIDDEN, HIDDEN])?,
        norm_key: up(s, nk.clone(), &[RESID])?,
        norm_query: up(s, nq.clone(), &[RESID])?,
        norm_conv: up(s, nc.clone(), &[RESID])?,
        conv: up(s, conv.clone(), &[4, RESID])?,
    };
    Ok((w, HostPle { key, value, nk, nq, nc, conv }))
}

/// Random valid e4m3fn bytes (no NaN).
fn synth_fp8(seed: u32, n: usize) -> Vec<u8> {
    lcg(seed, n, 1.0)
        .into_iter()
        .map(|v| {
            let b = (((v + 1.0) * 128.0) as u32).min(255) as u8;
            if b & 0x7F == 0x7F { b - 1 } else { b }
        })
        .collect()
}

/// Full `ple_block` (fp8 dequant, projections, gate, conv) over two chunks
/// against the f64 reference of the whole sequence.
#[test]
fn ple_block_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let (w, h) = synth_ple(&s, 31)?;
    let scale = 0.0123f32;
    let (t_all, t_max) = (45usize, 48usize);
    let fp8 = synth_fp8(77, t_all * HIDDEN);
    let xh = synth_x(41, t_all);
    // Host reference: emb = fp8 · scale.
    let emb: Vec<f64> = fp8.iter().map(|&b| e4m3(b) as f64 * scale as f64).collect();
    let (mut key, mut val) = (Vec::new(), Vec::new());
    for r in 0..t_all {
        key.extend(matvec(&h.key, RESID, &emb[r * HIDDEN..][..HIDDEN]));
        val.extend(matvec(&h.value, HIDDEN, &emb[r * HIDDEN..][..HIDDEN]));
    }
    let want = ple_ref_from_proj(&h, &to64(&xh, |v| v as f64), &key, &val, t_all);

    let proj = |ctx: &ExecutionContext, wt: &Tensor<f16>, rows: usize, x: &Tensor<f16>, n: usize, out: &Tensor<f32>| {
        let _ = (ctx, wt);
        host_proj(&s, if rows == RESID { &h.key } else { &h.value }, rows, x, n, out)
    };
    let sc = PleScratch::new(&s, t_max, 0)?;
    let mut st = PleState::new(&s)?;
    let (xi, xo) = (zeros::<f32>(&s, &[t_max, RESID])?, zeros::<f32>(&s, &[t_max, RESID])?);
    let e8 = zeros::<u8>(&s, &[t_max, HIDDEN])?;
    let mut got = Vec::new();
    for (r0, n) in [(0usize, 29usize), (29, 16)] {
        h2d(&s, &xi, &xh[r0 * RESID..(r0 + n) * RESID])?;
        h2d(&s, &e8, &fp8[r0 * HIDDEN..(r0 + n) * HIDDEN])?;
        let ctx = ExecutionContext::new(s.clone());
        ple_block_with(&ctx, &w, &xi, &xo, &e8, scale, n, &mut st, &sc, proj)?;
        sync(&s)?;
        got.extend(d2h(&s, &xo, n * RESID)?);
        // The dequantized table rows are the raw e4m3 values, exactly.
        let embd = d2h(&s, &sc.emb, n * HIDDEN)?;
        assert!(embd.iter().zip(&fp8[r0 * HIDDEN..]).all(|(a, &b)| a.to_f32() == e4m3(b)), "dequant");
    }
    let gd: Vec<f64> = got.iter().zip(&xh).map(|(&a, &b)| a as f64 - b as f64).collect();
    let go = to64(&got, |v| v as f64);
    let wo: Vec<f64> = want.iter().zip(&xh).map(|(a, &b)| a + b as f64).collect();
    let (ed, eo) = (rel_l2(&gd, &want), rel_l2(&go, &wo));
    println!("ple_block: update rel-L2 {ed:.2e}, x_out rel-L2 {eo:.2e}, cos {:.8}", cosine(&gd, &want));
    assert!(ed <= 1e-5 && eo <= 1e-5, "{ed} {eo}");

    // The same through `dense::linear_f16` once workstream E lands.
    st.reset(&s)?;
    h2d(&s, &xi, &xh[..29 * RESID])?;
    h2d(&s, &e8, &fp8[..29 * HIDDEN])?;
    let ctx = ExecutionContext::new(s.clone());
    if skip_unimplemented(ple_block(&ctx, &w, &xi, &xo, &e8, scale, 29, &mut st, &sc), "ple_block with dense::linear_f16")? {
        sync(&s)?;
        let g2 = d2h(&s, &xo, 29 * RESID)?;
        let gd2: Vec<f64> = g2.iter().zip(&xh).map(|(&a, &b)| a as f64 - b as f64).collect();
        let e2 = rel_l2(&gd2, &want[..29 * RESID]);
        println!("  dense::linear_f16: update rel-L2 {e2:.2e}");
        assert!(e2 <= 1e-4, "{e2}");
    }
    Ok(())
}

/// Synthetic projections for `ple_post`: `t` rows of key / val / x, with a
/// zero key row (gate score exactly 0 → σ(0)).
fn synth_post(t: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut key = lcg(51, t * RESID, 2.0);
    key[3 * RESID..4 * RESID].fill(0.0);
    (key, lcg(52, t * HIDDEN, 30.0), synth_x(53, t))
}

/// `ple_post` over `chunks` (row counts) from a fresh state: x_out rows and
/// the final history.
fn run_post(s: &Arc<Stream>, w: &PleWeights, scale: f32, chunks: &[usize]) -> Result<(Vec<f32>, Vec<f32>)> {
    let t_all: usize = chunks.iter().sum();
    let (key, val, xh) = synth_post(t_all);
    let t_max = 48;
    let sc = PleScratch::new(s, t_max, 0)?;
    let mut st = PleState::new(s)?;
    let (xi, xo) = (zeros::<f32>(s, &[t_max, RESID])?, zeros::<f32>(s, &[t_max, RESID])?);
    let (mut out, mut r0) = (Vec::new(), 0);
    for &n in chunks {
        h2d(s, &sc.key, &key[r0 * RESID..(r0 + n) * RESID])?;
        h2d(s, &sc.val, &val[r0 * HIDDEN..(r0 + n) * HIDDEN])?;
        h2d(s, &xi, &xh[r0 * RESID..(r0 + n) * RESID])?;
        let ctx = ExecutionContext::new(s.clone());
        ple_post(&ctx, w, &xi, &xo, scale, n, &mut st, &sc)?;
        sync(s)?;
        out.extend(d2h(s, &xo, n * RESID)?);
        r0 += n;
    }
    Ok((out, d2h(s, &st.hist[st.cur], PLE_HIST * RESID)?))
}

/// Gate G1 state rule: the conv history carried across chunk splits gives
/// bit-identical outputs and history (1 + 7 + 11 + 21 vs one call), and
/// decode (40 one-token steps) equals prefill. Also checks the one-call
/// output against the f64 reference.
#[test]
fn ple_chunk_splits_bit_identical() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let (w, h) = synth_ple(&s, 61)?;
    let scale = 0.37f32;
    let t = 40;
    let (one, hist1) = run_post(&s, &w, scale, &[t])?;
    let (key, val, xh) = synth_post(t);
    let want = ple_ref_from_proj(
        &h,
        &to64(&xh, |v| v as f64),
        &to64(&key, |v| v as f64 * scale as f64),
        &to64(&val, |v| v as f64 * scale as f64),
        t,
    );
    let gd: Vec<f64> = one.iter().zip(&xh).map(|(&a, &b)| a as f64 - b as f64).collect();
    let e = rel_l2(&gd, &want);
    println!("ple_post t={t}: update rel-L2 {e:.2e}");
    assert!(e <= 1e-5, "{e}");
    // History = gvn of the last 9 rows: nonzero, and row 3's gate was σ(0).
    assert!(hist1.iter().any(|&v| v != 0.0));
    for chunks in [vec![1usize, 7, 11, 21], vec![1; t], vec![9, 9, 22], vec![8, 2, 30]] {
        let (got, hist) = run_post(&s, &w, scale, &chunks)?;
        let same = got.iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits());
        let same_h = hist.iter().zip(&hist1).all(|(a, b)| a.to_bits() == b.to_bits());
        println!("  chunks {:?}: x_out identical {same}, history identical {same_h}", &chunks[..chunks.len().min(5)]);
        assert!(same && same_h);
    }
    Ok(())
}

// ------------------------------------------------------------ timing

/// Per-call wall time (enqueue + run, synced at the end) of the mixer and
/// inject, at T = 1 (decode: 81 mixers per token) and T = 2048.
#[test]
#[ignore]
fn hc_timing() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let (w, _) = synth_hc(&s, 91, false)?;
    let none = |_: &ExecutionContext, _: &Q8Weight, _: &Tensor<f16>, _: usize, _: &Tensor<f32>| Ok(());
    for &t in &[1usize, 2048] {
        let t_max = t.next_multiple_of(16);
        let sc = HcScratch::new(&s, t_max, 0)?;
        let x = up(&s, synth_x(1, t_max), &[t_max, RESID])?;
        let x2 = zeros::<f32>(&s, &[t_max, RESID])?;
        let (m, inj, y) = (zeros::<f16>(&s, &[t_max, HIDDEN])?, zeros::<f32>(&s, &[t_max, HC])?, zeros::<f32>(&s, &[t_max, HIDDEN])?);
        let iters = if t == 1 { 810 } else { 40 };
        let time = |label: &str, f: &mut dyn FnMut(&ExecutionContext) -> Result<()>| -> Result<()> {
            for _ in 0..2 {
                let ctx = ExecutionContext::new(s.clone());
                for _ in 0..10 {
                    f(&ctx)?;
                }
                sync(&s)?;
            }
            let t0 = Instant::now();
            for i in (0..iters).step_by(81) {
                let ctx = ExecutionContext::new(s.clone());
                for _ in i..(i + 81).min(iters) {
                    f(&ctx)?;
                }
            }
            let enq = t0.elapsed().as_secs_f64();
            sync(&s)?;
            let per = |x: f64| x * 1e6 / iters as f64;
            println!("T={t:5} {label:32} {:8.1} us/call (host enqueue {:.1})", per(t0.elapsed().as_secs_f64()), per(enq));
            Ok(())
        };
        time("hc_pre glue (no projections)", &mut |ctx| hc_pre_with(ctx, &w, &x, t, &sc, &m, Some(&inj), none))?;
        time("hc_inject", &mut |ctx| hc_inject(ctx, &x, &x2, &inj, &y, t))?;
        if t == 1 {
            time("hc_pre + gemv_q8 projections", &mut |ctx| hc_pre_with(ctx, &w, &x, t, &sc, &m, Some(&inj), q8_proj))?;
            time("  gemv_q8 projections alone", &mut |ctx| {
                q8_proj(ctx, &w.down_inject, &sc.xn, 1, &sc.d)?;
                q8_proj(ctx, &w.up, &sc.lo, 1, &sc.g)
            })?;
        }
    }
    // PLE (one block per chunk; decode cost is one call per token).
    let (pw, _) = synth_ple(&s, 5)?;
    for &t in &[1usize, 2048] {
        let t_max = t.next_multiple_of(16);
        let sc = PleScratch::new(&s, t_max, 0)?;
        let mut st = PleState::new(&s)?;
        let x = up(&s, synth_x(1, t_max), &[t_max, RESID])?;
        let x2 = zeros::<f32>(&s, &[t_max, RESID])?;
        let iters = if t == 1 { 200 } else { 20 };
        for _ in 0..3 {
            let ctx = ExecutionContext::new(s.clone());
            ple_post(&ctx, &pw, &x, &x2, 0.5, t, &mut st, &sc)?;
        }
        sync(&s)?;
        let t0 = Instant::now();
        let ctx = ExecutionContext::new(s.clone());
        for _ in 0..iters {
            ple_post(&ctx, &pw, &x, &x2, 0.5, t, &mut st, &sc)?;
        }
        sync(&s)?;
        println!("T={t:5} {:32} {:8.1} us/call", "ple_post (gate + conv)", t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
    Ok(())
}

// ------------------------------------------------- G2: reference dumps

mod g2 {
    use super::*;
    use safetensors::{Dtype, SafeTensors};
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

    pub const MODEL: &str = "/home/jason/src/hf_models/qwen4_35b_a3b_nvfp4";
    pub const OPS: &str = "/home/jason/src/hf_models/qwen4_ref/ops_wt1538_emu";

    /// A sharded safetensors checkpoint or a single dump file, mmap'd; each
    /// file's header is parsed once.
    pub struct St {
        files: HashMap<PathBuf, memmap2::Mmap>,
        map: HashMap<String, PathBuf>,
        /// name → (dtype, shape, byte offset in its file, byte length)
        loc: HashMap<String, (Dtype, Vec<usize>, usize, usize)>,
    }

    impl St {
        pub fn checkpoint(dir: &str) -> Result<Self> {
            let idx: serde_json::Value = serde_json::from_slice(&std::fs::read(Path::new(dir).join("model.safetensors.index.json"))?)?;
            let mut map = HashMap::new();
            for (k, v) in idx["weight_map"].as_object().unwrap() {
                map.insert(k.clone(), Path::new(dir).join(v.as_str().unwrap()));
            }
            Ok(Self { files: HashMap::new(), map, loc: HashMap::new() })
        }

        pub fn file(path: &Path) -> Result<Self> {
            let mut s = Self { files: HashMap::new(), map: HashMap::new(), loc: HashMap::new() };
            s.open(path)?;
            for k in s.loc.keys() {
                s.map.insert(k.clone(), path.to_path_buf());
            }
            Ok(s)
        }

        fn open(&mut self, path: &Path) -> Result<()> {
            if self.files.contains_key(path) {
                return Ok(());
            }
            let mm = unsafe { memmap2::Mmap::map(&std::fs::File::open(path)?)? };
            let base = mm.as_ptr() as usize;
            for (name, v) in SafeTensors::deserialize(&mm)?.tensors() {
                let off = v.data().as_ptr() as usize - base;
                self.loc.insert(name, (v.dtype(), v.shape().to_vec(), off, v.data().len()));
            }
            self.files.insert(path.to_path_buf(), mm);
            Ok(())
        }

        pub fn has(&self, name: &str) -> bool {
            self.map.contains_key(name)
        }

        fn view(&mut self, name: &str) -> Result<(Dtype, Vec<usize>, &[u8])> {
            let path = self.map.get(name).ok_or_else(|| anyhow!("no tensor {name}"))?.clone();
            self.open(&path)?;
            let (dt, shape, off, len) = self.loc[name].clone();
            Ok((dt, shape, &self.files[&path][off..off + len]))
        }

        /// (dtype, shape, bytes) of `name`.
        pub fn raw(&mut self, name: &str) -> Result<(Dtype, Vec<usize>, Vec<u8>)> {
            let (dt, shape, b) = self.view(name)?;
            Ok((dt, shape, b.to_vec()))
        }

        /// Rows `r` (`row_bytes` each) of tensor `name`, without copying the rest.
        pub fn rows(&mut self, name: &str, rows: &[usize], row_bytes: usize, out: &mut Vec<u8>) -> Result<()> {
            let (_, _, d) = self.view(name)?;
            for &r in rows {
                out.extend_from_slice(&d[r * row_bytes..][..row_bytes]);
            }
            Ok(())
        }

        /// Any float tensor as f32 (bf16 / f16 / f32).
        pub fn f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
            let (dt, shape, b) = self.raw(name)?;
            let v = match dt {
                Dtype::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
                Dtype::BF16 => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
                Dtype::F16 => b.chunks_exact(2).map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
                d => anyhow::bail!("{name}: dtype {d:?}"),
            };
            Ok((shape, v))
        }

        pub fn i64(&mut self, name: &str) -> Result<Vec<i64>> {
            let (dt, _, b) = self.raw(name)?;
            anyhow::ensure!(dt == Dtype::I64, "{name}: {dt:?}");
            Ok(b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
        }
    }

    /// Mixer weights as the loader stores them: norm +1 folded f32,
    /// `down | inject | 0` Q8_0 `[264, 8192]`, `up` Q8_0.
    pub fn hc_weights(s: &Arc<Stream>, ck: &mut St, prefix: &str) -> Result<(HcWeights, HostHc)> {
        let norm: Vec<f32> = ck.f32(&format!("{prefix}.hc_norm.weight"))?.1.into_iter().map(|v| 1.0 + v).collect();
        let mut di = ck.f32(&format!("{prefix}.input_mix_weight_down.weight"))?.1;
        let inj = format!("{prefix}.block_inject_weight.weight");
        if ck.has(&inj) {
            di.extend(ck.f32(&inj)?.1);
        }
        di.resize(HC_DI_ROWS * RESID, 0.0);
        let upw = ck.f32(&format!("{prefix}.input_mix_weight_up.weight"))?.1;
        let (dq, ddeq) = q8(s, &di, HC_DI_ROWS, RESID)?;
        let (uq, udeq) = q8(s, &upw, RESID, HC_RANK)?;
        Ok((HcWeights { norm: up(s, norm.clone(), &[RESID])?, down_inject: dq, up: uq }, HostHc { norm, di: ddeq, up: udeq }))
    }

    pub fn report(label: &str, got: &[f64], want: &[f64]) -> (f64, f64) {
        let (e, c) = (rel_l2(got, want), cosine(got, want));
        println!("{label:28} rel-L2 {e:.3e}  cos {c:.8}");
        (e, c)
    }
}

/// Runs a mixer over every row of `x` (chunks of up to 2048) with the GPU
/// test-local Q8_0 projection: (m, inj) as f64.
fn run_hc(s: &Arc<Stream>, w: &HcWeights, xh: &[f32], with_inj: bool) -> Result<(Vec<f64>, Vec<f64>)> {
    let t_all = xh.len() / RESID;
    let t_max = t_all.min(2048).next_multiple_of(16);
    let sc = HcScratch::new(s, t_max, 0)?;
    let x = zeros::<f32>(s, &[t_max, RESID])?;
    let (m, inj) = (zeros::<f16>(s, &[t_max, HIDDEN])?, zeros::<f32>(s, &[t_max, HC])?);
    let (mut gm, mut gi) = (Vec::new(), Vec::new());
    for r0 in (0..t_all).step_by(2048) {
        let n = (t_all - r0).min(2048);
        h2d(s, &x, &xh[r0 * RESID..(r0 + n) * RESID])?;
        let ctx = ExecutionContext::new(s.clone());
        hc_pre_with(&ctx, w, &x, n, &sc, &m, with_inj.then_some(&*inj), q8_proj)?;
        sync(s)?;
        gm.extend(to64(&d2h(s, &m, n * HIDDEN)?, |v: f16| v.to_f32() as f64));
        gi.extend(to64(&d2h(s, &inj, n * HC)?, |v: f32| v as f64));
    }
    Ok((gm, gi))
}

/// G2, layer 0: attn and mlp mixers (m, inj) and both injects vs the
/// emulated reference dump (q8 hc weights, fp32 activations).
#[test]
#[ignore]
fn g2_layer0_hc_vs_reference() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut ck = g2::St::checkpoint(g2::MODEL)?;
    let mut d = g2::St::file(&std::path::Path::new(g2::OPS).join("L0.safetensors"))?;
    let x_in = d.f32("X_in")?.1;
    let f = |v: Vec<f32>| to64(&v, |x| x as f64);
    for (half, x) in [("attn", x_in.clone()), ("mlp", Vec::new())] {
        let x = if half == "attn" {
            x
        } else {
            // X_mid = X_in + attn.inj ⊗ attn.y through hc_inject.
            let (inj, y) = (d.f32("attn.inj")?.1, d.f32("attn.y")?.1);
            inject_host_gpu(&s, &x_in, &inj, &y)?
        };
        let (w, _) = g2::hc_weights(&s, &mut ck, &format!("model.language_model.layers.0.{half}_hyper_connection"))?;
        let (gm, gi) = run_hc(&s, &w, &x, true)?;
        let (em, cm) = g2::report(&format!("L0 {half}.m"), &gm, &f(d.f32(&format!("{half}.m"))?.1));
        let (ei, ci) = g2::report(&format!("L0 {half}.inj"), &gi, &f(d.f32(&format!("{half}.inj"))?.1));
        assert!(em <= 3e-3 && cm >= 0.9999 && ei <= 3e-3 && ci >= 0.9999);
        if half == "mlp" {
            let (inj, y) = (d.f32("mlp.inj")?.1, d.f32("mlp.y")?.1);
            let xo = inject_host_gpu(&s, &x, &inj, &y)?;
            let (eo, _) = g2::report("L0 X_out (hc_inject)", &f(xo), &f(d.f32("X_out")?.1));
            assert!(eo <= 1e-5);
        }
    }
    Ok(())
}

/// `x + inj ⊗ y` on the GPU for all rows (chunks of 2048).
fn inject_host_gpu(s: &Arc<Stream>, xh: &[f32], ih: &[f32], yh: &[f32]) -> Result<Vec<f32>> {
    let t_all = xh.len() / RESID;
    let t_max = t_all.min(2048).next_multiple_of(16);
    let (x, xo) = (zeros::<f32>(s, &[t_max, RESID])?, zeros::<f32>(s, &[t_max, RESID])?);
    let (inj, y) = (zeros::<f32>(s, &[t_max, HC])?, zeros::<f32>(s, &[t_max, HIDDEN])?);
    let mut out = Vec::new();
    for r0 in (0..t_all).step_by(2048) {
        let n = (t_all - r0).min(2048);
        h2d(s, &x, &xh[r0 * RESID..(r0 + n) * RESID])?;
        h2d(s, &inj, &ih[r0 * HC..(r0 + n) * HC])?;
        h2d(s, &y, &yh[r0 * HIDDEN..(r0 + n) * HIDDEN])?;
        let ctx = ExecutionContext::new(s.clone());
        hc_inject(&ctx, &x, &xo, &inj, &y, n)?;
        sync(s)?;
        out.extend(d2h(s, &xo, n * RESID)?);
    }
    Ok(out)
}

/// G2, final mixer: `final.m` from layer 39's `X_out` (skipped until the
/// reference has dumped layer 39).
#[test]
#[ignore]
fn g2_final_mixer_vs_reference() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let l39 = std::path::Path::new(g2::OPS).join("L39.safetensors");
    if !l39.exists() {
        eprintln!("skipping: {} not dumped yet", l39.display());
        return Ok(());
    }
    let mut ck = g2::St::checkpoint(g2::MODEL)?;
    let x = g2::St::file(&l39)?.f32("X_out")?.1;
    let want = g2::St::file(&std::path::Path::new(g2::OPS).join("meta.safetensors"))?.f32("final.m")?.1;
    let (w, _) = g2::hc_weights(&s, &mut ck, "model.language_model.hyper_connection_mixer")?;
    let (gm, _) = run_hc(&s, &w, &x, false)?;
    let (e, c) = g2::report("final.m", &gm, &to64(&want, |v| v as f64));
    assert!(e <= 3e-3 && c >= 0.9999);
    Ok(())
}

/// G2, layer 1 PLE: table rows from the checkpoint at the reference's
/// `ple.rows` (checks `fp8 × weight_scale == ple.emb` bit for bit), then
/// `ple_block` (host f64 projections with the f16-rounded key/value weights,
/// two chunks) vs `ple.out`.
#[test]
#[ignore]
fn g2_layer1_ple_vs_reference() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    const SHARD_ROWS: usize = 1_250_028;
    const T: usize = 512;
    let mut ck = g2::St::checkpoint(g2::MODEL)?;
    let mut d = g2::St::file(&std::path::Path::new(g2::OPS).join("L1.safetensors"))?;
    let p = "model.language_model.layers.1.ple";
    let rows = d.i64("ple.rows")?;
    let scale_v = ck.f32(&format!("{p}.ple_embedding.ngram_embedding.weight_scale"))?.1;
    assert_eq!(scale_v.len(), 1);
    let scale = scale_v[0];
    let mut fp8 = Vec::with_capacity(T * HIDDEN);
    for &r in &rows[..T * 16] {
        let r = r as usize;
        let name = format!("{p}.ple_embedding.ngram_embedding.shard_{}.weight", r / SHARD_ROWS);
        ck.rows(&name, &[r % SHARD_ROWS], 128, &mut fp8)?;
    }
    let emb_ref = d.f32("ple.emb")?.1;
    let exact = fp8.iter().zip(&emb_ref).all(|(&b, &e)| e4m3(b) * scale == e);
    println!("table scale {scale:e}; fp8 × scale == ple.emb: {exact}");
    assert!(exact, "engram rows / scale semantics differ from the reference");

    let f16r = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(|x| f16::from_f32(x).to_f32()).collect() };
    let key = f16r(ck.f32(&format!("{p}.key_proj.weight"))?.1);
    let value = f16r(ck.f32(&format!("{p}.value_proj.weight"))?.1);
    let norm = |ck: &mut g2::St, n: &str| -> Result<Vec<f32>> {
        Ok(ck.f32(&format!("{p}.{n}.weight"))?.1.into_iter().map(|v| 1.0 + v).collect())
    };
    let (nk, nq, nc) = (norm(&mut ck, "norm_key")?, norm(&mut ck, "norm_query")?, norm(&mut ck, "norm_conv")?);
    let (cshape, cw) = ck.f32(&format!("{p}.conv1d.weight"))?;
    assert_eq!(cshape, vec![RESID, 1, 4]);
    // Lag-major: lag[ℓ][c] = w[c, 0, 3 - ℓ].
    let mut conv = vec![0f32; 4 * RESID];
    for c in 0..RESID {
        for l in 0..4 {
            conv[l * RESID + c] = cw[c * 4 + 3 - l];
        }
    }
    let w = PleWeights {
        key: up(&s, f16v(&key), &[RESID, HIDDEN])?,
        value: up(&s, f16v(&value), &[HIDDEN, HIDDEN])?,
        norm_key: up(&s, nk, &[RESID])?,
        norm_query: up(&s, nq, &[RESID])?,
        norm_conv: up(&s, nc, &[RESID])?,
        conv: up(&s, conv, &[4, RESID])?,
    };
    let proj = |_: &ExecutionContext, _: &Tensor<f16>, r: usize, x: &Tensor<f16>, n: usize, out: &Tensor<f32>| {
        host_proj(&s, if r == RESID { &key } else { &value }, r, x, n, out)
    };
    let x_in = d.f32("X_in")?.1;
    let t_max = 304;
    let sc = PleScratch::new(&s, t_max, 0)?;
    let mut st = PleState::new(&s)?;
    let (xi, xo) = (zeros::<f32>(&s, &[t_max, RESID])?, zeros::<f32>(&s, &[t_max, RESID])?);
    let e8 = zeros::<u8>(&s, &[t_max, HIDDEN])?;
    let mut got = Vec::new();
    for (r0, n) in [(0usize, 300usize), (300, T - 300)] {
        h2d(&s, &xi, &x_in[r0 * RESID..(r0 + n) * RESID])?;
        h2d(&s, &e8, &fp8[r0 * HIDDEN..(r0 + n) * HIDDEN])?;
        let ctx = ExecutionContext::new(s.clone());
        ple_block_with(&ctx, &w, &xi, &xo, &e8, scale, n, &mut st, &sc, proj)?;
        sync(&s)?;
        got.extend(d2h(&s, &xo, n * RESID)?);
    }
    let gd: Vec<f64> = got.iter().zip(&x_in).map(|(&a, &b)| a as f64 - b as f64).collect();
    let want = to64(&d.f32("ple.out")?.1[..T * RESID], |v| v as f64);
    let (e, c) = g2::report("L1 ple.out", &gd, &want);
    assert!(e <= 3e-3 && c >= 0.9999);
    Ok(())
}
