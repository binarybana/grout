//! Qwen4 cuda-oxide decode kernels (`grout::qwen4::simt`) against the cuTile
//! chains they replace, on synthetic weights at the model's shapes (PLAN_NEXT
//! §N.3 / §N.4 gate). f32 outputs differ only by summation order; f16
//! outputs (m, lo, expert activations) by that plus one f16 rounding, so they
//! are compared with an absolute floor. Skipped without the cuda-oxide PTX.
//!
//! The cuTile references run with `GROUT_QWEN4_SIMT_GEMV=0` and
//! `GROUT_QWEN4_SIMT_MOE=0` (set before the first `simt::flags()` call);
//! the SIMT side is called directly.
//!
//! Run: `gpu-run -m "qwen4 simt tests" -M 6 -- <test binary> --test-threads 1`
//! (`--ignored chain_timings` for graph-captured chain timings).

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, IntoResult, Stream, memcpy_dtoh_async, memcpy_htod_async, sys as cu_sys};
use cutile::cuda_core::bytemuck::AnyBitPattern;
use cutile::tensor::{Reshape, Tensor};
use grout::inkling::weights::quantize_q8_0;
use grout::qwen4::config::{
    GDN_PROJ_ROWS, GDN_Z, HC, HC_DI_ROWS, HC_RANK, HIDDEN, MOE_INTER, NUM_EXPERTS, QSA_PROJ_ROWS, RESID, ROUTER_ROWS,
    ROUTER_SHARED, SHARED_INTER, TOP_K,
};
use grout::qwen4::hc::{HcScratch, hc_inject, hc_pre};
use grout::qwen4::moe::{self, Dense, MoePath, MoeScratch};
use grout::qwen4::simt::{self, SimtScratch};
use grout::qwen4::weights::{HcWeights, MoeWeights, Nvfp4Experts};
use grout::qwen4::{D, Q8Weight, dense, dptr};
use std::sync::{Arc, Once};
use std::time::Instant;

fn gpu() -> Option<Arc<Stream>> {
    static ENV: Once = Once::new();
    ENV.call_once(|| unsafe {
        std::env::set_var("GROUT_QWEN4_SIMT_GEMV", "0");
        std::env::set_var("GROUT_QWEN4_SIMT_MOE", "0");
    });
    if grout::inkling::simt::ptx().is_none() {
        eprintln!("skipping: no cuda-oxide PTX");
        return None;
    }
    assert!(!simt::flags().gemv && !simt::flags().moe_gemv, "tile references need the SIMT dispatch off");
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
    let mut v = vec![T::default(); n];
    unsafe { memcpy_dtoh_async(v.as_mut_ptr(), dptr(t), n, s) }.map_err(|e| anyhow!("{e:?}"))?;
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

/// f16 outputs: every element within one f16 ulp of the reference value,
/// plus an absolute floor of `floor * max |b|` (tiny values move several of
/// their own ulps when the f32 sum before the rounding differs).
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

// ---------------------------------------------------------------- dense GEMVs

#[test]
fn simt_gemv_q8_matches_tile() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(1);
    let shapes = [
        (GDN_PROJ_ROWS, HIDDEN),
        (QSA_PROJ_ROWS, HIDDEN),
        (HIDDEN, GDN_Z),
        (HC_DI_ROWS, RESID),
        (RESID, HC_RANK),
        (2 * SHARED_INTER, HIDDEN),
        (HIDDEN, SHARED_INTER),
        (40_000, HIDDEN),
        (100_001, HIDDEN),
    ];
    for (m, k) in shapes {
        let w = q8(&s, &rng.vec(m * k, 0.05), m, k)?;
        let x = up(&s, f16s(&rng.vec(k, 1.0)), &[1, k])?;
        let (a, b) = (zeros::<f32>(&s, &[1, m])?, zeros::<f32>(&s, &[1, m])?);
        let ctx = ExecutionContext::new(s.clone());
        dense::linear_q8(&ctx, &w, &x, 1, &a)?; // tile (SIMT dispatch off)
        simt::gemv_q8(&ctx, &w, &x, &b)?;
        let (r, _) = diff(&d2h(&s, &b, m)?, &d2h(&s, &a, m)?);
        eprintln!("gemv {m}x{k} ({:?}): rel {r:.2e}", simt::q8_choice(m, k));
        assert!(r < 1e-5, "{m}x{k}: {r}");
    }
    Ok(())
}

#[test]
fn inject_gemv_matches_linear_plus_hc_inject() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(2);
    let (m, k) = (HIDDEN, GDN_Z);
    let w = q8(&s, &rng.vec(m * k, 0.05), m, k)?;
    let x = up(&s, f16s(&rng.vec(k, 1.0)), &[1, k])?;
    let xi = up(&s, rng.vec(RESID, 3.0), &[1, RESID])?;
    let inj = up(&s, vec![0.3f32, 1.7, 0.9, 1.2], &[1, HC])?;
    let (y_t, xo_t) = (zeros::<f32>(&s, &[1, m])?, zeros::<f32>(&s, &[1, RESID])?);
    let (y_s, xo_s) = (zeros::<f32>(&s, &[1, m])?, zeros::<f32>(&s, &[1, RESID])?);
    let ctx = ExecutionContext::new(s.clone());
    dense::linear_q8(&ctx, &w, &x, 1, &y_t)?;
    hc_inject(&ctx, &xi, &xo_t, &inj, &y_t, 1)?;
    simt::gemv_q8_inject(&ctx, &w, &x, Some((dptr(&xi), dptr(&xo_s), &inj)), Some(&y_s))?;
    let (ry, _) = diff(&d2h(&s, &y_s, m)?, &d2h(&s, &y_t, m)?);
    let (rx, dx) = diff(&d2h(&s, &xo_s, RESID)?, &d2h(&s, &xo_t, RESID)?);
    eprintln!("inject gemv: y rel {ry:.2e}, X' rel {rx:.2e} (abs {dx:.2e})");
    assert!(ry < 1e-5 && rx < 1e-5);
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
fn fused_hc_matches_tile_chain() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(3);
    let sc_t = HcScratch::new(&s, 16, 16)?;
    let sc_s = HcScratch::new(&s, 16, 16)?;
    let ss = SimtScratch::new(&s)?;
    for (case, final_mixer) in [(0, false), (1, true), (2, false)] {
        let w = hc_weights(&s, &mut rng, final_mixer)?;
        // Streams of different scales (RMS 0.5 .. 40).
        let x: Vec<f32> = (0..RESID).map(|i| rng.uni(1.0) * [0.5f32, 4.0, 40.0, 1.5][i / HIDDEN]).collect();
        let x = up(&s, x, &[1, RESID])?;
        let (m_t, m_s) = (zeros::<f16>(&s, &[1, HIDDEN])?, zeros::<f16>(&s, &[1, HIDDEN])?);
        let (i_t, i_s) = (zeros::<f32>(&s, &[1, HC])?, zeros::<f32>(&s, &[1, HC])?);
        // Repeat to exercise the counter reset.
        for _ in 0..3 {
            let ctx = ExecutionContext::new(s.clone());
            let inj = |t: &D<f32>| if final_mixer { None } else { Some(t.clone()) };
            hc_pre(&ctx, &w, &x, 1, &sc_t, &m_t, inj(&i_t).as_deref())?;
            simt::hc_mix(&ctx, &w, dptr(&x), &sc_s, &ss, &m_s, inj(&i_s).as_deref())?;
        }
        let xn_s = to32(&d2h(&s, &sc_s.xn, RESID)?);
        let xn_t = to32(&d2h(&s, &sc_t.xn, RESID)?);
        check_f16(&format!("case {case} xn"), &xn_s, &xn_t, 1e-6);
        let lo_s = to32(&d2h(&s, &sc_s.lo, HC_RANK)?);
        let lo_t = to32(&d2h(&s, &sc_t.lo, HC_RANK)?);
        check_f16(&format!("case {case} lo"), &lo_s, &lo_t, 2e-4);
        let ms = to32(&d2h(&s, &m_s, HIDDEN)?);
        let mt = to32(&d2h(&s, &m_t, HIDDEN)?);
        check_f16(&format!("case {case} m"), &ms, &mt, 2e-4);
        if !final_mixer {
            let (r, _) = diff(&d2h(&s, &i_s, HC)?, &d2h(&s, &i_t, HC)?);
            eprintln!("case {case} inj rel {r:.2e}");
            assert!(r < 1e-5);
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
fn simt_experts_match_tile() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(4);
    let w = moe_weights(&s, &mut rng)?;
    let (sc_t, sc_s) = (MoeScratch::new(&s, 16, 16)?, MoeScratch::new(&s, 16, 16)?);
    for t in [1usize, 3] {
        let m = up(&s, f16s(&rng.vec(t * HIDDEN, 1.0)), &[t, HIDDEN])?;
        let ids: Vec<i32> = (0..t * TOP_K).map(|j| ((j * 37 + 11 * t) % NUM_EXPERTS) as i32).collect();
        h2d(&s, &sc_t.topk_idx, &ids)?;
        h2d(&s, &sc_s.topk_idx, &ids)?;
        let ctx = ExecutionContext::new(s.clone());
        moe::experts_gemv(&ctx, &w.experts, &m, t, &sc_t)?;
        simt::experts_gemv(&ctx, &w.experts, &m, t, &sc_s)?;
        let n = t * TOP_K;
        let a_s = to32(&d2h(&s, &sc_s.act, n * MOE_INTER)?);
        let a_t = to32(&d2h(&s, &sc_t.act, n * MOE_INTER)?);
        check_f16(&format!("t={t} act"), &a_s, &a_t, 1e-4);
        // Down from the same (tile) activations is exact up to order; here
        // each side used its own act, so allow the f16 act difference.
        let (r, _) = diff(&d2h(&s, &sc_s.expert_out, n * HIDDEN)?, &d2h(&s, &sc_t.expert_out, n * HIDDEN)?);
        eprintln!("t={t} expert_out rel {r:.2e}");
        assert!(r < 2e-3, "{r}");
    }
    Ok(())
}

#[test]
fn fused_moe_matches_tile_chain() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(5);
    let w = moe_weights(&s, &mut rng)?;
    let (sc_t, sc_s) = (MoeScratch::new(&s, 16, 16)?, MoeScratch::new(&s, 16, 16)?);
    let ss = SimtScratch::new(&s)?;
    let inj = up(&s, vec![0.3f32, 1.7, 0.9, 1.2], &[1, HC])?;
    for case in 0..4 {
        let m = up(&s, f16s(&rng.vec(HIDDEN, 1.0)), &[1, HIDDEN])?;
        let xi = up(&s, rng.vec(RESID, 3.0), &[1, RESID])?;
        let (y_t, xo_t) = (zeros::<f32>(&s, &[16, HIDDEN])?, zeros::<f32>(&s, &[1, RESID])?);
        let (y_s, xo_s) = (zeros::<f32>(&s, &[1, HIDDEN])?, zeros::<f32>(&s, &[1, RESID])?);
        let ctx = ExecutionContext::new(s.clone());
        moe::moe_block_with(&Dense, &ctx, &w, &m, 1, &sc_t, &y_t, MoePath::Gemv)?;
        hc_inject(&ctx, &xi, &xo_t, &inj, &y_t, 1)?;
        simt::moe_fused(&ctx, &w, &m, &sc_s, &ss, &y_s, Some((dptr(&xi), dptr(&xo_s), &inj)))?;
        let id_t = d2h(&s, &sc_t.topk_idx, TOP_K)?;
        let id_s = d2h(&s, &sc_s.topk_idx, TOP_K)?;
        assert_eq!(id_s, id_t, "case {case}: expert ids");
        let (rw, _) = diff(&d2h(&s, &sc_s.topk_w, TOP_K)?, &d2h(&s, &sc_t.topk_w, TOP_K)?);
        let lg_t = d2h(&s, &sc_t.logits, ROUTER_ROWS)?;
        let lg_s = d2h(&s, &sc_s.logits, ROUTER_ROWS)?;
        let (rl, _) = diff(&lg_s[..=ROUTER_SHARED], &lg_t[..=ROUTER_SHARED]);
        let (ry, _) = diff(&d2h(&s, &y_s, HIDDEN)?, &d2h(&s, &y_t, HIDDEN)?);
        let (rx, _) = diff(&d2h(&s, &xo_s, RESID)?, &d2h(&s, &xo_t, RESID)?);
        eprintln!("case {case}: ids {id_s:?}, logits rel {rl:.2e}, w rel {rw:.2e}, y rel {ry:.2e}, X' rel {rx:.2e}");
        assert!(rl < 1e-5 && rw < 1e-5, "router");
        // y: the expert activations are f16 on both sides (one rounding
        // apart where the f32 sums differ).
        assert!(ry < 2e-3 && rx < 2e-3, "y / X'");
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

/// One token through each chain, captured `iters` times into a graph
/// (weights of `copies` layers rotated to defeat the L2).
#[test]
#[ignore]
fn chain_timings() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rng = Rng::new(6);
    let copies = 8;
    let iters = 64;
    let hcw: Vec<HcWeights> = (0..copies).map(|_| hc_weights(&s, &mut rng, false)).collect::<Result<_>>()?;
    let moew: Vec<MoeWeights> = (0..2).map(|_| moe_weights(&s, &mut rng)).collect::<Result<_>>()?;
    let outw: Vec<Q8Weight> =
        (0..copies).map(|_| q8(&s, &rng.vec(HIDDEN * GDN_Z, 0.05), HIDDEN, GDN_Z)).collect::<Result<_>>()?;
    let sc = HcScratch::new(&s, 16, 16)?;
    let msc = MoeScratch::new(&s, 16, 16)?;
    let ss = SimtScratch::new(&s)?;
    let x = up(&s, rng.vec(RESID, 2.0), &[1, RESID])?;
    let x2 = zeros::<f32>(&s, &[1, RESID])?;
    let m = up(&s, f16s(&rng.vec(HIDDEN, 1.0)), &[1, HIDDEN])?;
    let o16 = up(&s, f16s(&rng.vec(GDN_Z, 1.0)), &[1, GDN_Z])?;
    let inj = up(&s, vec![0.3f32, 1.7, 0.9, 1.2], &[1, HC])?;
    let y = zeros::<f32>(&s, &[16, HIDDEN])?;
    let mo = zeros::<f16>(&s, &[1, HIDDEN])?;
    let i = std::cell::Cell::new(0usize);
    let next = || {
        let v = i.get();
        i.set(v + 1);
        v
    };
    let hc_t = time_graph(&s, iters, |ctx| {
        let w = &hcw[next() % copies];
        hc_pre(ctx, w, &x, 1, &sc, &mo, Some(&inj))?;
        hc_inject(ctx, &x, &x2, &inj, &y, 1)
    })?;
    let hc_s = time_graph(&s, iters, |ctx| simt::hc_mix(ctx, &hcw[next() % copies], dptr(&x), &sc, &ss, &mo, Some(&inj)))?;
    let out_t = time_graph(&s, iters, |ctx| {
        let w = &outw[next() % copies];
        dense::linear_q8(ctx, w, &o16, 1, &y)?;
        hc_inject(ctx, &x, &x2, &inj, &y, 1)
    })?;
    let out_s = time_graph(&s, iters, |ctx| {
        simt::gemv_q8_inject(ctx, &outw[next() % copies], &o16, Some((dptr(&x), dptr(&x2), &inj)), None)
    })?;
    let moe_t = time_graph(&s, iters, |ctx| {
        let w = &moew[next() % 2];
        moe::moe_block_with(&Dense, ctx, w, &m, 1, &msc, &y, MoePath::Gemv)?;
        hc_inject(ctx, &x, &x2, &inj, &y, 1)
    })?;
    let moe_s = time_graph(&s, iters, |ctx| {
        simt::moe_fused(ctx, &moew[next() % 2], &m, &msc, &ss, &y, Some((dptr(&x), dptr(&x2), &inj)))
    })?;
    let moe_e = time_graph(&s, iters, |ctx| {
        let w = &moew[next() % 2];
        moe::moe_block_with(&Dense, ctx, w, &m, 1, &msc, &y, MoePath::Gemv)
    })?;
    let mut stage = [0.0f64; 3];
    for (k, st) in stage.iter_mut().enumerate() {
        *st = time_graph(&s, iters, |ctx| {
            simt::moe_fused_stages(ctx, &moew[next() % 2], &m, &msc, &ss, &y, Some((dptr(&x), dptr(&x2), &inj)), 1 << k)
        })?;
    }
    eprintln!("| chain | tile us | fused us |");
    eprintln!("| MoE stages: router {:.2} / up {:.2} / down {:.2} |", stage[0], stage[1], stage[2]);
    eprintln!("| HC mixer + inject | {hc_t:.2} | {hc_s:.2} (inject in producer) |");
    eprintln!("| out_proj 2048x4096 + inject | {out_t:.2} | {out_s:.2} |");
    eprintln!("| MoE (GEMV path) + inject | {moe_t:.2} | {moe_s:.2} |  (MoE alone tile {moe_e:.2})");
    eprintln!("(pdl {}; MoE weights: 2 layers rotated, partly L2-resident)", simt::flags().pdl);
    Ok(())
}
