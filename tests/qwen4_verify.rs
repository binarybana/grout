//! Qwen4 multi-row verify kernels (`grout::qwen4::simt_verify`, agent M2)
//! against (a) the one-token fused kernels run row by row (`simt::hc_mix`,
//! `simt::moe_fused`: must be bit-identical) and (b) the cuTile t-row chains
//! they replace (`hc_pre`, `moe_block`, `linear_q8` + `hc_inject`; summation
//! order only). Synthetic weights at the model's shapes. Skipped without the
//! cuda-oxide PTX.
//!
//! The references run with `GROUT_QWEN4_SIMT_VERIFY=0` (set before the
//! first `simt_verify::mode()` call), so `dense` / `hc` / `moe` take the
//! tile chains; the verify side is called directly.
//!
//! Run: `gpu-run -m "qwen4 verify tests" -M 6 -- <test binary> --test-threads 1`
//! (`--ignored verify_chain_timings` for graph-captured per-chain timings).

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::bytemuck::AnyBitPattern;
use cutile::cuda_core::{Context, IntoResult, Stream, memcpy_dtoh_async, memcpy_htod_async, sys as cu_sys};
use cutile::tensor::{Reshape, Tensor};
use grout::inkling::weights::quantize_q8_0;
use grout::qwen4::config::{
    GDN_PROJ_ROWS, GDN_Z, HC, HC_DI_ROWS, HC_RANK, HIDDEN, MOE_INTER, NUM_EXPERTS, QSA_PROJ_ROWS, RESID, ROUTER_ROWS,
    ROUTER_SHARED, SHARED_INTER, TOP_K,
};
use grout::qwen4::hc::{HcScratch, hc_inject, hc_pre};
use grout::qwen4::moe::{self, MoeScratch};
use grout::qwen4::simt::{self, SimtScratch};
use grout::qwen4::simt_verify::{self as sv, Q8RowsKernel};
use grout::qwen4::weights::{HcWeights, MoeWeights, Nvfp4Experts};
use grout::inkling::engine::SamplingParams;
use grout::qwen4::config::VOCAB;
use grout::qwen4::sample::{Sampler, VOCAB_PAD, set_sampling_words};
use grout::qwen4::sample_rows::RowsSampler;
use grout::qwen4::{D, Q8Weight, StepBuf, dense, dptr};
use std::sync::{Arc, Once};
use std::time::Instant;

fn gpu() -> Option<Arc<Stream>> {
    static ENV: Once = Once::new();
    ENV.call_once(|| unsafe {
        std::env::set_var("GROUT_QWEN4_SIMT_VERIFY", "0");
    });
    if grout::inkling::simt::ptx().is_none() {
        eprintln!("skipping: no cuda-oxide PTX");
        return None;
    }
    assert_eq!(*sv::mode(), sv::Mode::NONE, "tile references need the verify dispatch off");
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            eprintln!("skipping: no CUDA device");
            None
        }
    }
}

/// xorshift64* stream.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn uni(&mut self, a: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
    }
    fn vec(&mut self, n: usize, a: f32) -> Vec<f32> {
        (0..n).map(|_| self.uni(a)).collect()
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

fn up<T: cutile::DType + Send + Sync + Clone + 'static>(s: &Arc<Stream>, v: Vec<T>, shape: &[usize]) -> Result<D<T>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
}

fn up_u8_as<T: cutile::DType + AnyBitPattern>(s: &Arc<Stream>, v: Vec<u8>, shape: &[usize]) -> Result<D<T>> {
    let n = v.len();
    let t = up(s, v, &[n])?;
    t.reinterpret::<T>(shape).map_err(|e| anyhow!("{e:?}"))
}

fn zeros<T: cutile::DType + cutile::cuda_core::DeviceCopy>(s: &Arc<Stream>, shape: &[usize]) -> Result<D<T>> {
    Ok(Arc::new(api::zeros::<T>(shape).sync_on(s)?))
}

fn d2h<T: cutile::DType + Copy + Default>(s: &Arc<Stream>, t: &Tensor<T>, n: usize) -> Result<Vec<T>> {
    d2h_at(s, dptr(t), n)
}

fn d2h_at<T: Copy + Default>(s: &Arc<Stream>, p: u64, n: usize) -> Result<Vec<T>> {
    let mut v = vec![T::default(); n];
    unsafe { memcpy_dtoh_async(v.as_mut_ptr(), p, n, s) }.map_err(|e| anyhow!("{e:?}"))?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    Ok(v)
}

fn h2d<T: cutile::DType>(s: &Arc<Stream>, t: &Tensor<T>, v: &[T]) -> Result<()> {
    unsafe { memcpy_htod_async(dptr(t), v.as_ptr(), v.len(), s) }.map_err(|e| anyhow!("{e:?}"))?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))
}

fn q8(s: &Arc<Stream>, w: &[f32], rows: usize, cols: usize) -> Result<Q8Weight> {
    let (q, sc) = quantize_q8_0(w, cols);
    Ok(Q8Weight { q: up(s, q, &[rows, cols])?, s: up(s, sc, &[rows, cols / 32])?, rows, cols })
}

/// Host reference of a Q8_0 linear: `y[q][r] = sum_k w_q[r,k] * s[r,k/32]
/// * x[q,k]` in f64 for output rows `r` in `rs`, `q < t`. Returns
/// `[t][rs.len()]`.
struct HostQ8 {
    q: Vec<i8>,
    s: Vec<f16>,
    k: usize,
}

impl HostQ8 {
    fn new(w: &[f32], k: usize) -> Self {
        let (q, s) = quantize_q8_0(w, k);
        Self { q, s, k }
    }
    fn rows(&self, x: &[f16], t: usize, rs: &[usize]) -> Vec<Vec<f64>> {
        let k = self.k;
        (0..t)
            .map(|q| {
                let xq = &x[q * k..(q + 1) * k];
                rs.iter()
                    .map(|&r| {
                        (0..k / 32)
                            .map(|b| {
                                let d: f64 = (0..32).map(|i| self.q[r * k + b * 32 + i] as f64 * xq[b * 32 + i].to_f64()).sum();
                                d * self.s[r * k / 32 + b].to_f64()
                            })
                            .sum()
                    })
                    .collect()
            })
            .collect()
    }
}

/// max over sampled rows of |got - ref| / max |ref| (`got` row stride `ld`).
fn host_err(got: &[f32], ld: usize, want: &[Vec<f64>], rs: &[usize]) -> f64 {
    let scale = want.iter().flatten().fold(0f64, |a, v| a.max(v.abs())).max(1e-30);
    let mut e = 0f64;
    for (q, wq) in want.iter().enumerate() {
        for (j, &r) in rs.iter().enumerate() {
            e = e.max((got[q * ld + r] as f64 - wq[j]).abs());
        }
    }
    e / scale
}

fn sample_rows(m: usize) -> Vec<usize> {
    let step = (m / 600).max(1);
    (0..m).step_by(step).chain([m - 1]).collect()
}

fn f16s(v: &[f32]) -> Vec<f16> {
    v.iter().map(|&x| f16::from_f32(x)).collect()
}

fn to32(v: &[f16]) -> Vec<f32> {
    v.iter().map(|x| x.to_f32()).collect()
}

/// (max |a - b| / max |b|, max |a - b|).
fn diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().map(|v| v.abs()).fold(0.0, f32::max).max(1e-30);
    let d = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    (d / scale, d)
}

/// f16 outputs: within one f16 ulp of the reference plus an absolute floor
/// of `floor * max |b|`.
fn check_f16(name: &str, a: &[f32], b: &[f32], floor: f32) {
    let scale = b.iter().map(|v| v.abs()).fold(0.0, f32::max);
    let mut worst = 0.0f32;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let ulp = f16::from_f32(y.abs()).to_f32() * 2f32.powi(-10);
        let tol = ulp.max(floor * scale);
        assert!((x - y).abs() <= tol, "{name}[{i}]: {x} vs {y} (tol {tol})");
        worst = worst.max((x - y).abs() / scale);
    }
    eprintln!("{name}: max |d| / max |ref| = {worst:.2e}");
}

fn bits_eq<T: PartialEq + std::fmt::Debug>(name: &str, a: &[T], b: &[T]) {
    let bad = a.iter().zip(b).position(|(x, y)| x != y);
    assert!(bad.is_none(), "{name}: first difference at {}: {:?} vs {:?}", bad.unwrap(), a[bad.unwrap()], b[bad.unwrap()]);
}

const ROWS: [usize; 6] = [1, 2, 3, 4, 8, 16];

// ---------------------------------------------------------------- dense

#[test]
fn q8_rows_match_tile() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(11);
    let shapes = [
        (GDN_PROJ_ROWS, HIDDEN),
        (QSA_PROJ_ROWS, HIDDEN),
        (HIDDEN, GDN_Z),
        (HC_DI_ROWS, RESID),
        (RESID, HC_RANK),
        (2 * SHARED_INTER, HIDDEN),
        (HIDDEN, SHARED_INTER),
        (100_001, HIDDEN),
    ];
    for (m, k) in shapes {
        let wf = rng.vec(m * k, 0.05);
        let w = q8(&s, &wf, m, k)?;
        let hq = HostQ8::new(&wf, k);
        let xh = f16s(&rng.vec(16 * k, 1.0));
        let x = up(&s, xh.clone(), &[16, k])?;
        let rs = sample_rows(m);
        let href = hq.rows(&xh, 16, &rs);
        for t in [2usize, 3, 4, 5, 8, 9, 16] {
            let kern = sv::q8_rows_choice(m, k, t);
            if kern == Q8RowsKernel::Tile {
                continue;
            }
            let (a, b) = (zeros::<f32>(&s, &[16, m])?, zeros::<f32>(&s, &[16, m])?);
            let ctx = ExecutionContext::new(s.clone());
            dense::linear_q8(&ctx, &w, &x, t, &a)?; // tile
            sv::linear_q8_rows(&ctx, kern, &w, &x, t, &b)?;
            let (r, _) = diff(&d2h(&s, &b, t * m)?, &d2h(&s, &a, t * m)?);
            let ev = host_err(&d2h(&s, &b, t * m)?, m, &href[..t], &rs);
            let et = host_err(&d2h(&s, &a, t * m)?, m, &href[..t], &rs);
            eprintln!("{m}x{k} t={t} {kern:?}: vs host f64 {ev:.2e} (tile vs host {et:.2e}; verify vs tile {r:.2e})");
            assert!(ev < 1e-5, "{m}x{k} t={t}: {ev}");
            // Rows past t untouched.
            if t < 16 {
                assert!(d2h(&s, &b, 16 * m)?[t * m..].iter().all(|&v| v == 0.0), "{m}x{k} t={t}: rows past t written");
            }
        }
    }
    Ok(())
}

#[test]
fn q8_inject_rows_match_linear_plus_inject() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(12);
    let (m, k) = (HIDDEN, GDN_Z);
    let wf = rng.vec(m * k, 0.05);
    let w = q8(&s, &wf, m, k)?;
    let hq = HostQ8::new(&wf, k);
    let rs = sample_rows(m);
    for t in [1usize, 2, 4, 9, 16] {
        let xh = f16s(&rng.vec(16 * k, 1.0));
        let x = up(&s, xh.clone(), &[16, k])?;
        let xi = up(&s, rng.vec(16 * RESID, 3.0), &[16, RESID])?;
        let inj = up(&s, rng.vec(16 * HC, 1.0).iter().map(|v| 1.0 + v).collect(), &[16, HC])?;
        let (y_t, xo_t) = (zeros::<f32>(&s, &[16, m])?, zeros::<f32>(&s, &[16, RESID])?);
        let (y_s, xo_s) = (zeros::<f32>(&s, &[16, m])?, zeros::<f32>(&s, &[16, RESID])?);
        let ctx = ExecutionContext::new(s.clone());
        dense::linear_q8(&ctx, &w, &x, t, &y_t)?;
        hc_inject(&ctx, &xi, &xo_t, &inj, &y_t, t)?;
        sv::linear_q8_inject_rows(&ctx, &w, &x, t, Some((dptr(&xi), dptr(&xo_s), &inj)), Some(&y_s))?;
        let (ry, _) = diff(&d2h(&s, &y_s, t * m)?, &d2h(&s, &y_t, t * m)?);
        let (rx, dx) = diff(&d2h(&s, &xo_s, t * RESID)?, &d2h(&s, &xo_t, t * RESID)?);
        let href = hq.rows(&xh, t, &rs);
        let ys = d2h(&s, &y_s, t * m)?;
        let ev = host_err(&ys, m, &href, &rs);
        // X' = X + inj ⊗ y, exactly in f32 from the kernel's own y.
        let (xiv, xov, injv) = (d2h(&s, &xi, t * RESID)?, d2h(&s, &xo_s, t * RESID)?, d2h(&s, &inj, t * HC)?);
        for q in 0..t {
            for st in 0..HC {
                for r in 0..m {
                    let o = q * RESID + st * m + r;
                    let want = ys[q * m + r].mul_add(injv[q * HC + st], xiv[o]);
                    let want2 = xiv[o] + ys[q * m + r] * injv[q * HC + st];
                    assert!(xov[o] == want || xov[o] == want2, "t={t} X'[{q},{st},{r}]: {} vs {want}", xov[o]);
                }
            }
        }
        eprintln!("inject t={t}: y vs host f64 {ev:.2e}; vs tile+inject: y rel {ry:.2e}, X' rel {rx:.2e} (abs {dx:.2e})");
        assert!(ev < 1e-5, "t={t}: y vs host {ev}");
        assert!(d2h(&s, &xo_s, 16 * RESID)?[t * RESID..].iter().all(|&v| v == 0.0), "rows past t written");
    }
    Ok(())
}

/// The exact dense rows (`GROUT_QWEN4_Q8V=exact`): every row bit-identical
/// to the T = 1 SIMT GEMV / inject GEMV of plain decode at each Qwen4 shape.
#[test]
fn exact_rows_bit_identical_to_one_token() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(21);
    let shapes = [
        (GDN_PROJ_ROWS, HIDDEN),
        (QSA_PROJ_ROWS, HIDDEN),
        (HIDDEN, GDN_Z),
        (2 * SHARED_INTER, HIDDEN),
        (HIDDEN, SHARED_INTER),
        (HC_DI_ROWS, RESID),
        (RESID, HC_RANK),
        (100_001, HIDDEN),
    ];
    let pdl = simt::flags().pdl;
    for (m, k) in shapes {
        let w = q8(&s, &rng.vec(m * k, 0.05), m, k)?;
        let x = up(&s, f16s(&rng.vec(16 * k, 1.0)), &[16, k])?;
        let (kern, warps) = simt::q8_choice(m, k);
        let one = zeros::<f32>(&s, &[16, m])?;
        let ctx = ExecutionContext::new(s.clone());
        for q in 0..16 {
            unsafe {
                grout::inkling::simt_gemv::gemv_q8(&ctx, kern, dptr(&one), dptr(&x), dptr(&w.q), dptr(&w.s), m, k, q, q, warps, pdl)?
            };
        }
        let want = d2h(&s, &one, 16 * m)?;
        for t in [2usize, 3, 4, 16] {
            let ldo = m + 64;
            let got = zeros::<f32>(&s, &[16, ldo])?;
            sv::gemv_q8_rows_exact(&ctx, &w, &x, t, &got, ldo)?;
            let g = d2h(&s, &got, 16 * ldo)?;
            for q in 0..t {
                bits_eq(&format!("{m}x{k} t={t} row {q}"), &g[q * ldo..q * ldo + m], &want[q * m..(q + 1) * m]);
            }
            assert!(g[t * ldo..].iter().all(|&v| v == 0.0), "{m}x{k} t={t}: rows past t written");
        }
        eprintln!("exact rows {m}x{k} ({kern:?}, {warps} warps): bit-identical");
    }
    // K % 512 == 0 (l32) and not (l16).
    for k in [GDN_Z, 2304] {
        let m = HIDDEN;
        let w = q8(&s, &rng.vec(m * k, 0.05), m, k)?;
        let x = up(&s, f16s(&rng.vec(16 * k, 1.0)), &[16, k])?;
        let xi = up(&s, rng.vec(16 * RESID, 3.0), &[16, RESID])?;
        let inj = up(&s, rng.vec(16 * HC, 1.0), &[16, HC])?;
        let (y1, xo1) = (zeros::<f32>(&s, &[16, m])?, zeros::<f32>(&s, &[16, RESID])?);
        let ctx = ExecutionContext::new(s.clone());
        for q in 0..16u64 {
            simt::gemv_q8_inject_raw(
                &ctx,
                &w,
                dptr(&x) + q * (k * 2) as u64,
                dptr(&xi) + q * (RESID * 4) as u64,
                dptr(&xo1) + q * (RESID * 4) as u64,
                dptr(&inj) + q * (HC * 4) as u64,
                dptr(&y1) + q * (m * 4) as u64,
            )?;
        }
        let (wy, wx) = (d2h(&s, &y1, 16 * m)?, d2h(&s, &xo1, 16 * RESID)?);
        for t in [2usize, 4, 16] {
            let (y, xo) = (zeros::<f32>(&s, &[16, m])?, zeros::<f32>(&s, &[16, RESID])?);
            sv::linear_q8_inject_rows_exact(&ctx, &w, &x, t, Some((dptr(&xi), dptr(&xo), &inj)), Some(&y))?;
            bits_eq(&format!("inject K={k} t={t} y"), &d2h(&s, &y, t * m)?, &wy[..t * m]);
            bits_eq(&format!("inject K={k} t={t} X'"), &d2h(&s, &xo, t * RESID)?, &wx[..t * RESID]);
        }
        eprintln!("exact inject K={k}: bit-identical");
    }
    Ok(())
}

#[test]
fn lm_head_rows_match_tile() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(16);
    let (m, k, ldo) = (100_001usize, HIDDEN, 100_352usize);
    let wf = rng.vec(m * k, 0.05);
    let w = q8(&s, &wf, m, k)?;
    let hq = HostQ8::new(&wf, k);
    let xh = f16s(&rng.vec(16 * k, 1.0));
    let x = up(&s, xh.clone(), &[16, k])?;
    let rs = sample_rows(m);
    let href = hq.rows(&xh, 16, &rs);
    let a = zeros::<f32>(&s, &[16, m])?;
    let ctx = ExecutionContext::new(s.clone());
    dense::linear_q8(&ctx, &w, &x, 16, &a)?; // tile, all 16 rows
    let want = d2h(&s, &a, 16 * m)?;
    for t in [1usize, 2, 3, 4, 5, 8, 9, 16] {
        let b = zeros::<f32>(&s, &[16, ldo])?;
        sv::lm_head_rows(&ctx, &w, &x, t, &b, ldo)?;
        let got = d2h(&s, &b, 16 * ldo)?;
        let ev = host_err(&got, ldo, &href[..t], &rs);
        let mut worst = 0.0f32;
        for q in 0..16 {
            let (g, wq) = (&got[q * ldo..(q + 1) * ldo], &want[q * m..(q + 1) * m]);
            if q < t {
                worst = worst.max(diff(&g[..m], wq).0);
                assert!(g[m..].iter().all(|&v| v == 0.0), "t={t} row {q}: padding written");
            } else {
                assert!(g.iter().all(|&v| v == 0.0), "t={t}: row {q} past t written");
            }
        }
        eprintln!("lm_head rows t={t}: vs host f64 {ev:.2e} (vs tile {worst:.2e})");
        assert!(ev < 1e-5, "t={t}: {ev}");
    }
    Ok(())
}

// ---------------------------------------------------------------- sampling

/// Row `j` of the multi-row sampler == the plain sampler on row `j`'s
/// logits at position `pos0 + j + 1` (greedy, full-vocabulary Gumbel,
/// top-k / top-p / min-p; presence with the drafts `ids[1..=j]` marked).
#[test]
fn rows_sampler_matches_plain() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(17);
    let plain = Sampler::new(&s)?;
    let rows = RowsSampler::new(&s)?;
    let t = 16usize;
    let logits = zeros::<f32>(&s, &[t, VOCAB_PAD])?;
    let one = zeros::<f32>(&s, &[VOCAB_PAD])?;
    let ids = zeros::<i32>(&s, &[t])?;
    let ids1 = zeros::<i32>(&s, &[16])?;
    let pos0 = 1234usize;
    let mut lv = vec![0.0f32; t * VOCAB_PAD];
    for (j, row) in lv.chunks_mut(VOCAB_PAD).enumerate() {
        for v in row[..VOCAB].iter_mut() {
            *v = rng.uni(3.0);
        }
        // A few near-ties and a strong head.
        row[(j * 7919) % VOCAB] = 9.0;
        row[(j * 104_729 + 17) % VOCAB] = 8.9;
    }
    h2d(&s, &logits, &lv)?;
    let draft: Vec<i32> = (0..t).map(|j| ((j * 7919) % VOCAB) as i32).collect();
    h2d(&s, &ids, &draft)?;
    let cfgs: [(Option<SamplingParams>, f32); 4] = [
        (None, 0.0),
        (Some(SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: None }), 0.0),
        (Some(SamplingParams { temperature: 0.7, top_k: 20, top_p: 0.95, min_p: 0.05, seed: None }), 0.0),
        (Some(SamplingParams { temperature: 0.7, top_k: 20, top_p: 0.95, min_p: 0.0, seed: None }), 1.5),
    ];
    for (ci, (sp, presence)) in cfgs.iter().enumerate() {
        for seed in [1u64, 99] {
            let mut step = StepBuf::temp(&s, pos0, t)?;
            set_sampling_words(&mut step.host, sp.as_ref(), seed, *presence);
            step.set_chunk(&s, pos0, t)?;
            let ctx = ExecutionContext::new(s.clone());
            unsafe { cutile::cuda_core::memset_d8_async(plain.pres_ptr(), 0, VOCAB_PAD, &s) }.map_err(|e| anyhow!("{e:?}"))?;
            rows.launch(&ctx, &logits, t, &plain.pres, &ids, &step.dev)?;
            s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            let got: Vec<u32> = (0..t).map(|j| rows.token(j)).collect();
            let mut want = Vec::new();
            for j in 0..t {
                // Plain step at pos0 + j (count = pos0 + j + 1), presence map
                // = the drafts 1..=j.
                unsafe { cutile::cuda_core::memset_d8_async(plain.pres_ptr(), 0, VOCAB_PAD, &s) }.map_err(|e| anyhow!("{e:?}"))?;
                let mut pm = vec![0i8; VOCAB_PAD];
                for d in 1..=j {
                    pm[draft[d] as usize] = 1;
                }
                h2d(&s, &plain.pres, &pm)?;
                h2d(&s, &one, &lv[j * VOCAB_PAD..(j + 1) * VOCAB_PAD])?;
                let mut st1 = StepBuf::temp(&s, pos0 + j, 1)?;
                set_sampling_words(&mut st1.host, sp.as_ref(), seed, *presence);
                st1.set_chunk(&s, pos0 + j, 1)?;
                plain.launch(&ctx, &one, &st1.dev, &ids1)?;
                s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
                want.push(plain.token());
            }
            drop(ctx);
            eprintln!("cfg {ci} seed {seed}: {got:?}");
            assert_eq!(got, want, "cfg {ci} seed {seed}");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- HC mixer

fn hc_weights(s: &Arc<Stream>, rng: &mut Rng, final_mixer: bool) -> Result<HcWeights> {
    let norm: Vec<f32> = (0..RESID).map(|_| 1.0 + rng.uni(0.5)).collect();
    let mut di = rng.vec(HC_DI_ROWS * RESID, 0.03);
    let zero_from = if final_mixer { HC_RANK } else { HC_RANK + HC };
    di[zero_from * RESID..].fill(0.0);
    Ok(HcWeights {
        norm: up(s, norm, &[RESID])?,
        down_inject: q8(s, &di, HC_DI_ROWS, RESID)?,
        up: q8(s, &rng.vec(RESID * HC_RANK, 0.2), RESID, HC_RANK)?,
    })
}

#[test]
fn hc_rows_match_one_token_and_tile() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(13);
    let sc_t = HcScratch::new(&s, 16, 16)?;
    let sc_v = HcScratch::new(&s, 64, 16)?;
    let sc_1 = HcScratch::new(&s, 16, 16)?;
    let ss = SimtScratch::new(&s)?;
    for (case, final_mixer) in [(0, false), (1, true), (2, false)] {
        let w = hc_weights(&s, &mut rng, final_mixer)?;
        for t in ROWS {
            // Streams of different scales (RMS 0.5 .. 40), per row.
            let x: Vec<f32> =
                (0..t * RESID).map(|i| rng.uni(1.0) * [0.5f32, 4.0, 40.0, 1.5][(i % RESID) / HIDDEN] * (1.0 + (i / RESID) as f32)).collect();
            let x = up(&s, x, &[t, RESID])?;
            let (m_t, m_v) = (zeros::<f16>(&s, &[16, HIDDEN])?, zeros::<f16>(&s, &[16, HIDDEN])?);
            let (i_t, i_v) = (zeros::<f32>(&s, &[16, HC])?, zeros::<f32>(&s, &[16, HC])?);
            let (m_1, i_1) = (zeros::<f16>(&s, &[1, HIDDEN])?, zeros::<f32>(&s, &[1, HC])?);
            let inj = |d: &D<f32>| if final_mixer { None } else { Some(d.clone()) };
            let ctx = ExecutionContext::new(s.clone());
            hc_pre(&ctx, &w, &x, t, &sc_t, &m_t, inj(&i_t).as_deref())?; // tile (dispatch off)
            sv::hc_mix_rows(&ctx, &w, &x, t, &sc_v, &m_v, inj(&i_v).as_deref())?;
            let mv = d2h(&s, &m_v, t * HIDDEN)?;
            let iv = d2h(&s, &i_v, t * HC)?;
            // (a) bit-identical to the one-token fused mixer, row by row.
            for q in 0..t {
                let row = dptr(&x) + (q * RESID * 4) as u64;
                simt::hc_mix(&ctx, &w, row, &sc_1, &ss, &m_1, inj(&i_1).as_deref())?;
                let m1 = d2h(&s, &m_1, HIDDEN)?;
                bits_eq(&format!("case {case} t={t} row {q} m"), &mv[q * HIDDEN..(q + 1) * HIDDEN], &m1);
                if !final_mixer {
                    bits_eq(&format!("case {case} t={t} row {q} inj"), &iv[q * HC..(q + 1) * HC], &d2h(&s, &i_1, HC)?);
                }
            }
            // (b) the tile chain, up to its own rounding (its Q8 GEMMs are
            // ~2.5e-4 off a host f64 reference; the verify kernels ~1e-7).
            check_f16(&format!("case {case} t={t} m vs tile"), &to32(&mv), &to32(&d2h(&s, &m_t, t * HIDDEN)?), 1e-3);
            check_f16(
                &format!("case {case} t={t} lo vs tile"),
                &to32(&d2h(&s, &sc_v.lo, t * HC_RANK)?),
                &to32(&d2h(&s, &sc_t.lo, t * HC_RANK)?),
                1e-3,
            );
            if !final_mixer {
                // The tile chain's Q8 GEMMs round (~1e-4); (a) is the check.
                let (r, _) = diff(&iv, &d2h(&s, &i_t, t * HC)?);
                eprintln!("case {case} t={t} inj vs tile rel {r:.2e}");
                assert!(r < 1e-3, "case {case} t={t} inj rel {r}");
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- MoE

/// Random e4m3 scale codes, values 2^-3 .. 3.75.
fn scale_codes(rng: &mut Rng, n: usize) -> Vec<u8> {
    (0..n)
        .map(|_| {
            let r = rng.next();
            let e = 4 + (r % 5) as u8;
            let m = ((r >> 8) % 8) as u8;
            (e << 3) | m
        })
        .collect()
}

fn moe_weights(s: &Arc<Stream>, rng: &mut Rng) -> Result<MoeWeights> {
    let (e, i2, h, i) = (NUM_EXPERTS, 2 * MOE_INTER, HIDDEN, MOE_INTER);
    let g13: Vec<f32> = (0..2 * e).map(|j| if j % 2 == 0 { 0.010 } else { 0.016 } * (1.0 + 0.5 * rng.uni(1.0))).collect();
    let g2: Vec<f32> = (0..e).map(|_| 0.006 * (1.0 + 0.5 * rng.uni(1.0))).collect();
    let mut router = rng.vec(ROUTER_ROWS * h, 0.08);
    router[(ROUTER_SHARED + 1) * h..].fill(0.0);
    Ok(MoeWeights {
        router: up(s, f16s(&router), &[ROUTER_ROWS, h])?,
        experts: Nvfp4Experts {
            w13: up_u8_as(s, rng.bytes(e * i2 * h / 2), &[e * i2, h / 2])?,
            s13: up_u8_as(s, scale_codes(rng, e * i2 * h / 16), &[e * i2, h / 16])?,
            g13: up(s, g13, &[e, 2])?,
            w2: up_u8_as(s, rng.bytes(e * h * i / 2), &[e * h, i / 2])?,
            s2: up_u8_as(s, scale_codes(rng, e * h * i / 16), &[e * h, i / 16])?,
            g2: up(s, g2, &[e])?,
        },
        shared_gate_up: q8(s, &rng.vec(2 * SHARED_INTER * h, 0.05), 2 * SHARED_INTER, h)?,
        shared_down: q8(s, &rng.vec(h * SHARED_INTER, 0.05), h, SHARED_INTER)?,
    })
}

#[test]
fn moe_rows_match_one_token_and_tile() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(14);
    let w = moe_weights(&s, &mut rng)?;
    let (sc_t, sc_v, sc_1) = (MoeScratch::new(&s, 16, 16)?, MoeScratch::new(&s, 16, 16)?, MoeScratch::new(&s, 16, 16)?);
    let ss = SimtScratch::new(&s)?;
    for t in ROWS {
        // Rows 1.. near row 0 (shared experts, like consecutive tokens).
        let base = rng.vec(HIDDEN, 1.0);
        let mut mv = Vec::with_capacity(t * HIDDEN);
        for q in 0..t {
            let mix = if q % 2 == 1 { 0.1 } else { 1.0 };
            mv.extend(base.iter().map(|&b| b + mix * rng.uni(1.0)));
        }
        let m = up(&s, f16s(&mv), &[t, HIDDEN])?;
        let xi = up(&s, rng.vec(t * RESID, 3.0), &[t, RESID])?;
        let injv: Vec<f32> = (0..t * HC).map(|_| 1.0 + rng.uni(0.7)).collect();
        let inj = up(&s, injv.clone(), &[t, HC])?;
        let (y_t, xo_t) = (zeros::<f32>(&s, &[16, HIDDEN])?, zeros::<f32>(&s, &[16, RESID])?);
        let (y_v, xo_v) = (zeros::<f32>(&s, &[16, HIDDEN])?, zeros::<f32>(&s, &[16, RESID])?);
        let ctx = ExecutionContext::new(s.clone());
        moe::moe_block(&ctx, &w, &m, t, &sc_t, &y_t)?; // existing t-row path (dispatch off)
        hc_inject(&ctx, &xi, &xo_t, &inj, &y_t, t)?;
        sv::moe_rows(&ctx, &w, &m, t, &sc_v, Some(&y_v), Some((dptr(&xi), dptr(&xo_v), &inj)))?;
        let ids_v = d2h(&s, &sc_v.topk_idx, t * TOP_K)?;
        let tw_v = d2h(&s, &sc_v.topk_w, t * TOP_K)?;
        let lg_v = d2h(&s, &sc_v.logits, t * ROUTER_ROWS)?;
        let yv = d2h(&s, &y_v, t * HIDDEN)?;
        let xov = d2h(&s, &xo_v, t * RESID)?;
        let distinct: std::collections::HashSet<i32> = ids_v.iter().copied().collect();
        // (a) per row, bit-identical to the one-token fused block.
        for q in 0..t {
            let m1 = up(&s, f16s(&mv[q * HIDDEN..(q + 1) * HIDDEN]), &[1, HIDDEN])?;
            let inj1 = up(&s, injv[q * HC..(q + 1) * HC].to_vec(), &[1, HC])?;
            let (y1, xo1) = (zeros::<f32>(&s, &[1, HIDDEN])?, zeros::<f32>(&s, &[1, RESID])?);
            let xi_row = dptr(&xi) + (q * RESID * 4) as u64;
            simt::moe_fused(&ctx, &w, &m1, &sc_1, &ss, &y1, Some((xi_row, dptr(&xo1), &inj1)))?;
            let r = |v: &[f32], n: usize| v[q * n..(q + 1) * n].to_vec();
            bits_eq(&format!("t={t} row {q} ids"), &ids_v[q * TOP_K..(q + 1) * TOP_K], &d2h(&s, &sc_1.topk_idx, TOP_K)?);
            bits_eq(&format!("t={t} row {q} w"), &r(&tw_v, TOP_K), &d2h(&s, &sc_1.topk_w, TOP_K)?);
            bits_eq(&format!("t={t} row {q} logits"), &r(&lg_v, ROUTER_ROWS)[..=ROUTER_SHARED], &d2h(&s, &sc_1.logits, ROUTER_ROWS)?[..=ROUTER_SHARED]);
            bits_eq(&format!("t={t} row {q} y"), &r(&yv, HIDDEN), &d2h(&s, &y1, HIDDEN)?);
            bits_eq(&format!("t={t} row {q} X'"), &r(&xov, RESID), &d2h(&s, &xo1, RESID)?);
        }
        // (b) the existing t-row chain (cuBLAS router, tile shared expert):
        // same routing; y up to rounding (f16 activations on both sides).
        let ids_t = d2h(&s, &sc_t.topk_idx, t * TOP_K)?;
        assert_eq!(ids_v, ids_t, "t={t}: routing differs from the tile chain");
        let (rl, _) = diff(&lg_v, &d2h(&s, &sc_t.logits, t * ROUTER_ROWS)?);
        let (ry, _) = diff(&yv, &d2h(&s, &y_t, t * HIDDEN)?);
        let (rx, _) = diff(&xov, &d2h(&s, &xo_t, t * RESID)?);
        eprintln!("t={t}: {} distinct experts of {}; vs tile: logits {rl:.2e}, y {ry:.2e}, X' {rx:.2e}", distinct.len(), t * TOP_K);
        assert!(rl < 1e-5 && ry < 2e-3 && rx < 2e-3, "t={t} vs tile");
    }
    Ok(())
}

// ---------------------------------------------------------------- timings

fn time_graph(s: &Arc<Stream>, iters: usize, record: impl Fn(&ExecutionContext) -> Result<()>) -> Result<f64> {
    let ctx = ExecutionContext::new(s.clone());
    record(&ctx)?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    drop(ctx);
    let ctx = ExecutionContext::new(s.clone());
    unsafe { s.begin_capture(cu_sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED) }
        .map_err(|e| anyhow!("{e:?}"))?;
    for _ in 0..iters {
        record(&ctx)?;
    }
    let graph = unsafe { s.end_capture() }.map_err(|e| anyhow!("{e:?}"))?;
    let mut exec = std::mem::MaybeUninit::<cu_sys::CUgraphExec>::uninit();
    unsafe { cu_sys::cuGraphInstantiateWithFlags(exec.as_mut_ptr(), graph, 0).result() }.map_err(|e| anyhow!("{e:?}"))?;
    let exec = unsafe { exec.assume_init() };
    let launch = || -> Result<()> {
        unsafe { cu_sys::cuGraphLaunch(exec, s.cu_stream()).result() }.map_err(|e| anyhow!("{e:?}"))?;
        s.synchronize().map_err(|e| anyhow!("{e:?}"))
    };
    launch()?;
    let reps = 10;
    let t0 = Instant::now();
    for _ in 0..reps {
        launch()?;
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / (reps * iters) as f64;
    unsafe {
        let _ = cu_sys::cuGraphExecDestroy(exec);
        let _ = cu_sys::cuGraphDestroy(graph);
    }
    Ok(us)
}

/// Per-chain µs at 1/2/3/4/8/16 rows, graph-captured (weights of several
/// layers rotated to defeat the L2): the existing t-row chain (tile /
/// cuBLAS / per-assignment GEMVs, + `hc_inject`), the verify kernels, and
/// `rows x` the fused one-token chain.
#[test]
#[ignore]
fn verify_chain_timings() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(15);
    let copies = 8;
    let iters = 32;
    let hcw: Vec<HcWeights> = (0..copies).map(|_| hc_weights(&s, &mut rng, false)).collect::<Result<_>>()?;
    let moew: Vec<MoeWeights> = (0..2).map(|_| moe_weights(&s, &mut rng)).collect::<Result<_>>()?;
    let outw: Vec<Q8Weight> =
        (0..copies).map(|_| q8(&s, &rng.vec(HIDDEN * GDN_Z, 0.05), HIDDEN, GDN_Z)).collect::<Result<_>>()?;
    let sc = HcScratch::new(&s, 64, 16)?;
    let msc = MoeScratch::new(&s, 16, 16)?;
    let ss = SimtScratch::new(&s)?;
    let x = up(&s, rng.vec(16 * RESID, 2.0), &[16, RESID])?;
    let x2 = zeros::<f32>(&s, &[16, RESID])?;
    let m = up(&s, f16s(&rng.vec(16 * HIDDEN, 1.0)), &[16, HIDDEN])?;
    let o16 = up(&s, f16s(&rng.vec(16 * GDN_Z, 1.0)), &[16, GDN_Z])?;
    let inj = up(&s, rng.vec(16 * HC, 1.0).iter().map(|v| 1.0 + v).collect(), &[16, HC])?;
    let y = zeros::<f32>(&s, &[16, HIDDEN])?;
    let mo = zeros::<f16>(&s, &[16, HIDDEN])?;
    let i = std::cell::Cell::new(0usize);
    let next = || {
        let v = i.get();
        i.set(v + 1);
        v
    };
    let ctx = ExecutionContext::new(s.clone());
    sv::preload(&ctx)?;
    drop(ctx);
    // One-token fused chains.
    let hc1 = time_graph(&s, iters, |ctx| simt::hc_mix(ctx, &hcw[next() % copies], dptr(&x), &sc, &ss, &mo, Some(&inj)))?;
    let out1 = time_graph(&s, iters, |ctx| {
        simt::gemv_q8_inject(ctx, &outw[next() % copies], &o16, Some((dptr(&x), dptr(&x2), &inj)), None)
    })?;
    let moe1 = time_graph(&s, iters, |ctx| {
        simt::moe_fused(ctx, &moew[next() % 2], &m, &msc, &ss, &y, Some((dptr(&x), dptr(&x2), &inj)))
    })?;
    eprintln!("| chain | rows | existing t-row us | verify us | rows x T=1 fused us |");
    eprintln!("| --- | --: | --: | --: | --: |");
    for t in ROWS {
        let hc_t = time_graph(&s, iters, |ctx| {
            hc_pre(ctx, &hcw[next() % copies], &x, t, &sc, &mo, Some(&inj))?;
            hc_inject(ctx, &x, &x2, &inj, &y, t)
        })?;
        let hc_v = time_graph(&s, iters, |ctx| sv::hc_mix_rows(ctx, &hcw[next() % copies], &x, t, &sc, &mo, Some(&inj)))?;
        eprintln!("| HC mixer (+ inject on the tile side) | {t} | {hc_t:.2} | {hc_v:.2} | {:.2} |", t as f64 * hc1);
        let out_t = time_graph(&s, iters, |ctx| {
            dense::linear_q8(ctx, &outw[next() % copies], &o16, t, &y)?;
            hc_inject(ctx, &x, &x2, &inj, &y, t)
        })?;
        let out_v = time_graph(&s, iters, |ctx| {
            sv::linear_q8_inject_rows(ctx, &outw[next() % copies], &o16, t, Some((dptr(&x), dptr(&x2), &inj)), None)
        })?;
        eprintln!("| out_proj 2048x4096 + inject | {t} | {out_t:.2} | {out_v:.2} | {:.2} |", t as f64 * out1);
        let moe_t = time_graph(&s, iters, |ctx| {
            moe::moe_block(ctx, &moew[next() % 2], &m, t, &msc, &y)?;
            hc_inject(ctx, &x, &x2, &inj, &y, t)
        })?;
        let moe_v = time_graph(&s, iters, |ctx| {
            sv::moe_rows(ctx, &moew[next() % 2], &m, t, &msc, None, Some((dptr(&x), dptr(&x2), &inj)))
        })?;
        eprintln!("| MoE + inject | {t} | {moe_t:.2} | {moe_v:.2} | {:.2} |", t as f64 * moe1);
    }
    eprintln!("(pdl {}; MoE: 2 weight sets rotated, random m rows -> ~8t distinct experts)", simt::flags().pdl);
    Ok(())
}

/// µs per call of the exact rows kernels vs the fast choice
/// (`q8_rows_choice`) and `t` x the T = 1 GEMV, graph-captured, weights
/// rotated over copies larger than L2. Ignored (timing).
#[test]
#[ignore]
fn exact_rows_timings() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(5);
    let pdl = simt::flags().pdl;
    for (name, m, k) in [
        ("GDN proj", GDN_PROJ_ROWS, HIDDEN),
        ("QSA proj", QSA_PROJ_ROWS, HIDDEN),
        ("out_proj", HIDDEN, GDN_Z),
        ("shared gate_up", 2 * SHARED_INTER, HIDDEN),
        ("lm_head", VOCAB, HIDDEN),
    ] {
        let copies = (256 << 20) / (m * k) + 1;
        let w0 = q8(&s, &rng.vec(m * k, 0.05), m, k)?;
        let ws: Vec<Q8Weight> = (0..copies.min(8))
            .map(|_| Ok(Q8Weight { q: up(&s, d2h(&s, &w0.q, m * k)?, &[m, k])?, s: w0.s.clone(), rows: m, cols: k }))
            .collect::<Result<_>>()?;
        let x = up(&s, f16s(&rng.vec(16 * k, 1.0)), &[16, k])?;
        let out = zeros::<f32>(&s, &[16, m])?;
        let n = ws.len();
        let (kern, warps) = simt::q8_choice(m, k);
        let mut line = format!("{name} {m}x{k} (µs per call; T=1 {kern:?} {warps} warps):");
        for t in [1usize, 2, 4, 8] {
            let mut ex = String::new();
            for xr in [1u32, 2, 4] {
                ex += &format!(" | x{xr}");
                for wp in [1u32, 2, 4, 8] {
                    sv::set_exact_warps(wp);
                    sv::set_exact_xr(xr);
                    let us = time_graph(&s, n, |ctx| ws.iter().try_for_each(|w| sv::gemv_q8_rows_exact(ctx, w, &x, t, &out, m)))?;
                    ex += &format!(" w{wp} {:.1}", us / n as f64);
                }
            }
            sv::set_exact_warps(0);
            sv::set_exact_xr(0);
            let fast = if t > 1 {
                let c = sv::q8_rows_choice(m, k, t);
                if c == Q8RowsKernel::Tile {
                    f64::NAN
                } else {
                    time_graph(&s, n, |ctx| ws.iter().try_for_each(|w| sv::linear_q8_rows(ctx, c, w, &x, t, &out)))?
                }
            } else {
                time_graph(&s, n, |ctx| {
                    ws.iter().try_for_each(|w| unsafe {
                        grout::inkling::simt_gemv::gemv_q8(ctx, kern, dptr(&out), dptr(&x), dptr(&w.q), dptr(&w.s), m, k, 0, 0, warps, pdl)
                    })
                })?
            };
            line += &format!("\n  t={t} exact{ex} | q8_rows_choice {:.1}", fast / n as f64);
        }
        eprintln!("{line}");
    }
    Ok(())
}
