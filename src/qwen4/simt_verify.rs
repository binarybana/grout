//! Multi-row (speculative verify) kernels for Qwen4 (PLAN_NEXT §S.3, agent
//! M2): `oxide-kernels/src/qwen4_verify.rs` plus Inkling's multi-row Q8_0
//! kernels (`inkling::simt_verify`), for chunks of `2..=ROWS_MAX` rows.
//!
//! `GROUT_QWEN4_SIMT_VERIFY` (read once): a comma-separated set of
//! - `q8`: dense Q8_0 projections of 2-16 rows on the exact-rows kernels
//!   ([`q8_rows_choice`]; `GROUT_QWEN4_Q8V=fast` for the tensor-core / SIMT
//!   FMA ones) instead of the cuTile `gemm_q8_rows` (`dense::linear_q8`
//!   dispatches; lm_head included), and `dense::linear_f16` per row on the
//!   T = 1 `gemv_f16`,
//! - `hc`: the HC mixer of 2-16 rows in 2 launches ([`hc_mix_rows`];
//!   `hc::hc_pre` dispatches) instead of 5,
//! - `moe`: the MoE block of 2-16 rows in 3 launches ([`moe_rows`];
//!   `moe::moe_block` dispatches): router GEMV + top-8, routed + shared
//!   gate_up, routed + shared down + combine (+ inject),
//! - `inject`: the residual inject in the producer's epilogue for 2-16 rows
//!   ([`linear_q8_inject_rows`], [`moe_rows`] with `inject`); the engine's
//!   `run_layers` decides (the blocks above stay inject-free),
//!
//! `all` / `1`, or `0` / `none` / `off`. Default (unset or empty): `all`
//! when grout carries the cuda-oxide PTX, else none.
//!
//! Exactness: every verify row is bit-identical to plain decode of that
//! token (whole forward, logits included; `qwen4_spec_drift` /
//! `qwen4_spec_layers` check it on the model). The HC and MoE kernels are
//! the one-token fused kernels (`simt.rs`, `oxide-kernels/src/qwen4.rs`)
//! with a row index in the grid; the dense exact-rows kernels run the T = 1
//! GEMV's per-lane arithmetic (`row_dot`, `group_sum`) for up to 4 tokens
//! per weight load ([`gemv_q8_rows_exact`], [`linear_q8_inject_rows_exact`]).
//! Any other summation order (the `fast` MMA kernel, ~1e-7 relative; the
//! cuTile chain, ~2e-4) is amplified by NVFP4 KV rounding, MoE routing ties
//! and top-p / top-k cutoffs into visible sampling bias (TODO.md, M2
//! sampling-correctness section).
//!
//! Expert weights: each row's CTAs read their 8 experts; CTAs of the same
//! expert block run side by side (row index fastest in the grid), so DRAM
//! serves each distinct expert of the block once and L2 the repeats (the
//! expert dedup of the cost model, without a union pass).
#![allow(clippy::too_many_arguments)]

use super::config::{HC, HC_DI_ROWS, HC_RANK, HIDDEN, MOE_INTER, RESID, RMS_EPS, ROUTER_ROWS, SHARED_INTER, TOP_K};
use super::hc::HcScratch;
use super::moe::MoeScratch;
use super::weights::{HcWeights, MoeWeights};
use super::{Q8Weight, dptr, simt};
use crate::inkling::simt_gemv;
use crate::inkling::simt_verify::{self as isv, Q8Mma, Q8Rows};
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_async::launch::AsyncKernelLaunchBuilder;
use cutile::cuda_core::Function;
use cutile::tensor::Tensor;
use std::sync::{Arc, Mutex, OnceLock};

/// Most rows the multi-row paths take (n-gram verify; MTP uses 2-4).
pub const ROWS_MAX: usize = 16;
/// Rows up to which `hc_pre` / `head_rows` take [`hc_mix_rows`].
pub const HC_ROWS_MAX: usize = ROWS_MAX;
/// `MoeScratch::act` rows per verify row in [`moe_rows`] (8 routed + shared).
pub const ACT_ROWS: usize = TOP_K + 1;

/// The `GROUT_QWEN4_SIMT_VERIFY` switches (module docs).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Mode {
    pub q8: bool,
    pub hc: bool,
    pub moe: bool,
    pub inject: bool,
}

impl Mode {
    pub const ALL: Mode = Mode { q8: true, hc: true, moe: true, inject: true };
    pub const NONE: Mode = Mode { q8: false, hc: false, moe: false, inject: false };

    /// Parses a `GROUT_QWEN4_SIMT_VERIFY` value; `None` for unset / empty.
    pub fn parse(v: &str) -> Option<Mode> {
        let v = v.trim();
        if v.is_empty() {
            return None;
        }
        let mut m = Mode::NONE;
        for w in v.split(',').map(str::trim) {
            match w {
                "all" | "1" => m = Mode::ALL,
                "0" | "none" | "off" => m = Mode::NONE,
                "q8" => m.q8 = true,
                "hc" => m.hc = true,
                "moe" => m.moe = true,
                "inject" => m.inject = true,
                _ => eprintln!("qwen4: GROUT_QWEN4_SIMT_VERIFY: unknown entry {w:?}"),
            }
        }
        Some(m)
    }
}

/// The switches, read once (all off without the cuda-oxide PTX).
pub fn mode() -> &'static Mode {
    static M: OnceLock<Mode> = OnceLock::new();
    M.get_or_init(|| {
        if crate::inkling::simt::ptx().is_none() {
            return Mode::NONE;
        }
        Mode::parse(&std::env::var("GROUT_QWEN4_SIMT_VERIFY").unwrap_or_default()).unwrap_or(Mode::ALL)
    })
}

/// One startup log line.
pub fn describe() -> String {
    let m = mode();
    format!("qwen4: verify kernels (2..{ROWS_MAX} rows): q8 {} hc {} moe {} inject {}", m.q8, m.hc, m.moe, m.inject)
}

struct Kernels {
    hc_down: Arc<Function>,
    hc_up_mix: Arc<Function>,
    router: Arc<Function>,
    moe_up: Arc<Function>,
    moe_down: Arc<Function>,
    /// `q4v_q8_mma_inj_w{4,8}_n{1,2}`: [w4n1, w8n1, w4n2, w8n2].
    mma_inj: [Arc<Function>; 4],
    /// `q4v_q8_rows_ld_*`: [l32 nb3 r4, l16 nb2 r8].
    rows_ld: [Arc<Function>; 2],
    /// `q4v_gemv_q8_rows_*_x{1,2,4}` (exact rows): [l32, l16 nb2, l32 nb3]
    /// x [x1, x2, x4].
    exact: [[Arc<Function>; 3]; 3],
    /// `q4v_gemv_q8_inject_rows_*_x{1,2,4}` (exact rows): [l32, l16] x
    /// [x1, x2, x4].
    exact_inj: [[Arc<Function>; 3]; 2],
}

fn kernels() -> Result<&'static Kernels> {
    static K: OnceLock<std::result::Result<Kernels, String>> = OnceLock::new();
    K.get_or_init(|| {
        let load = || -> Result<Kernels> {
            let module = simt_gemv::module()?;
            let f = |n: &str| -> Result<Arc<Function>> {
                Ok(Arc::new(module.load_function(n).map_err(|e| anyhow!("{n}: {e:?}"))?))
            };
            Ok(Kernels {
                hc_down: f("q4v_hc_down_k")?,
                hc_up_mix: f("q4v_hc_up_mix_k")?,
                router: f("q4v_router_k")?,
                moe_up: f("q4v_moe_up_k")?,
                moe_down: f("q4v_moe_down_k")?,
                mma_inj: [
                    f("q4v_q8_mma_inj_w4_n1")?,
                    f("q4v_q8_mma_inj_w8_n1")?,
                    f("q4v_q8_mma_inj_w4_n2")?,
                    f("q4v_q8_mma_inj_w8_n2")?,
                ],
                rows_ld: [f("q4v_q8_rows_ld_l32_nb3_r4")?, f("q4v_q8_rows_ld_l16_nb2_r8")?],
                exact: {
                    let g = |b: &str| -> Result<[Arc<Function>; 3]> {
                        Ok([f(&format!("{b}_x1"))?, f(&format!("{b}_x2"))?, f(&format!("{b}_x4"))?])
                    };
                    [g("q4v_gemv_q8_rows_l32")?, g("q4v_gemv_q8_rows_l16_nb2")?, g("q4v_gemv_q8_rows_l32_nb3")?]
                },
                exact_inj: {
                    let g = |b: &str| -> Result<[Arc<Function>; 3]> {
                        Ok([f(&format!("{b}_x1"))?, f(&format!("{b}_x2"))?, f(&format!("{b}_x4"))?])
                    };
                    [g("q4v_gemv_q8_inject_rows_l32")?, g("q4v_gemv_q8_inject_rows_l16")?]
                },
            })
        };
        load().map_err(|e| format!("{e:#}"))
    })
    .as_ref()
    .map_err(|e| anyhow!("{e}"))
}

/// Loads the kernels and allocates this stream's router counter (so neither
/// happens inside a graph capture).
pub fn preload(ctx: &ExecutionContext) -> Result<()> {
    isv::preload()?;
    kernels()?;
    counter(ctx).map(|_| ())
}

unsafe fn launch(
    ctx: &ExecutionContext,
    f: &Arc<Function>,
    grid: (u32, u32, u32),
    threads: u32,
    push: impl FnOnce(&mut AsyncKernelLaunchBuilder<'static>),
) -> Result<()> {
    unsafe { simt_gemv::launch(ctx, f, grid, threads, simt::flags().pdl, push) }
}

/// (device, stream) → the router's last-CTA counter (zeroed u32s, reset by
/// the kernel itself). Allocated on first use (`preload` at engine load:
/// never inside a graph capture) and never freed: cuda-async frees dropped
/// allocations on a worker thread, which must not race a capture
/// (`engine_verify::VerifyBufs`).
static COUNTERS: Mutex<Vec<((usize, usize), Arc<Tensor<i32>>)>> = Mutex::new(Vec::new());

fn counter(ctx: &ExecutionContext) -> Result<u64> {
    let stream = ctx.get_cuda_stream();
    let key = (ctx.get_device_id(), stream.cu_stream() as usize);
    let mut cache = COUNTERS.lock().unwrap();
    if let Some((_, t)) = cache.iter().find(|(k, _)| *k == key) {
        return Ok(dptr(t));
    }
    let t = Arc::new(cutile::api::zeros::<i32>(&[16]).sync_on(stream).map_err(|e| anyhow!("verify counter alloc: {e:?}"))?);
    let p = dptr(&t);
    cache.push((key, t));
    Ok(p)
}

// ---- dense Q8_0 ---------------------------------------------------------------

/// Kernel of a 2-16 row Q8_0 projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q8RowsKernel {
    /// The cuTile `gemm_q8_rows` (`dense::linear_q8`'s fallback).
    Tile,
    /// Inkling's SIMT FMA multi-row kernel (weights converted once, rows
    /// re-read; time grows with rows) and its warps per CTA.
    Fma(Q8Rows, u32),
    /// The tensor-core kernel (`W` warps splitting K, `8 nt` rows; time
    /// flat in rows).
    Mma(Q8Mma),
    /// One T = 1 SIMT GEMV launch per row (`simt::gemv_q8`): each row
    /// bit-identical to plain decode (`GROUT_QWEN4_Q8V=t1`).
    PerRow,
    /// The T = 1 GEMV's arithmetic with the row folded into the grid
    /// (`q4v_gemv_q8_rows_*`, index into `exact`) and its warps per CTA:
    /// bit-identical rows in one launch.
    Exact(usize, u32),
}

/// Warps-per-CTA override of the exact-rows kernels (0 = the table; the CTA
/// size does not change any row's arithmetic), for timing sweeps.
static EXACT_WARPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Sets [`EXACT_WARPS`] (tests / benches).
pub fn set_exact_warps(w: u32) {
    EXACT_WARPS.store(w, std::sync::atomic::Ordering::Relaxed);
}

fn exact_warps(dflt: u32) -> u32 {
    match EXACT_WARPS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => dflt,
        w => w,
    }
}

/// Tokens-per-CTA override of the exact-rows kernels (0 = the table; 1, 2
/// or 4), for timing sweeps.
static EXACT_XR: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Sets [`EXACT_XR`] (tests / benches).
pub fn set_exact_xr(x: u32) {
    EXACT_XR.store(x, std::sync::atomic::Ordering::Relaxed);
}

/// Tokens per CTA and warps per CTA of the exact-rows kernels for an `m x
/// k` weight at `t` rows (neither changes a row's arithmetic), from
/// `exact_rows_timings` (tests/qwen4_verify.rs; RTX 5090, 2026-12-06, L2
/// defeated; µs at t = 2 / 4 / 8, fast MMA/FMA kernels in brackets):
/// - GDN proj 12352x2048: x4 w2 18.2 / 19.8 / 34.4 [17.7 / 18.4 / 18.9]
/// - QSA proj 9216x2048: x4 w4 14.3 / 16.4 / 25.7 [12.1 / 14.0 / -]
/// - out_proj 2048x4096: x1 w8 6.4 at 2, x2 w2 7.5 at 4, x4 w2 10.5 at 8
///   [8.3 / 8.2 / 8.4]
/// - shared gate_up 1024x2048: x1 w8 2.7 / 3.1, x2 w2 3.8 at 8 [3.4 / 3.5 / 3.5]
/// - lm_head 248320x2048: x4 304 / 311 / 611 [304 / 309 / -]
/// x1 re-reads the weights per token from DRAM on the large shapes.
fn exact_cfg(m: usize, k: usize, t: usize, warps: u32) -> (usize, u32) {
    match (m, k) {
        (12352, 2048) => (4, 2),
        (9216, 2048) => (4, 4),
        (2048, _) if k % 512 == 0 && k >= 4096 => match t {
            0..=2 => (1, 8),
            3..=4 => (2, 2),
            _ => (4, 2),
        },
        (1024, 2048) => {
            if t <= 4 {
                (1, 8)
            } else {
                (2, 2)
            }
        }
        _ => (4, warps),
    }
}

/// Tokens per CTA (index into the `_x{1,2,4}` variants, and the count).
fn exact_xr(dflt: usize) -> (usize, usize) {
    let x = match EXACT_XR.load(std::sync::atomic::Ordering::Relaxed) {
        0 => dflt,
        v => v as usize,
    };
    match x {
        1 => (0, 1),
        2 => (1, 2),
        _ => (2, 4),
    }
}

/// The exact-rows kernel matching `simt::q8_choice(m, k)` (`None`: a T = 1
/// variant without a rows copy; run it per row).
pub fn exact_choice(m: usize, k: usize) -> Option<(usize, u32)> {
    let (kern, warps) = simt::q8_choice(m, k);
    let i = match kern {
        simt_gemv::Q8Kernel::L32 => 0,
        simt_gemv::Q8Kernel::L16Nb2 => 1,
        simt_gemv::Q8Kernel::L32Nb3 => 2,
        _ => return None,
    };
    Some((i, warps))
}

/// `GROUT_QWEN4_Q8V`: unset / `exact` (default): the exact-rows kernels
/// (every verify row bit-identical to plain decode's T = 1 GEMV, also the
/// inject, the lm_head and `dense::linear_f16`); `fast`: the per-shape
/// MMA / FMA / tile choice (summation order differs from decode: see the
/// TODO's sampling-correctness section); `tile` / `fma` / `mma` force one
/// family (where its shape constraints hold); `t1` runs the T = 1 GEMVs
/// once per row (exact, slow; A/B).
fn q8v_force() -> Option<&'static str> {
    static F: OnceLock<Option<String>> = OnceLock::new();
    F.get_or_init(|| {
        std::env::var("GROUT_QWEN4_Q8V").ok().filter(|v| matches!(v.as_str(), "tile" | "fma" | "mma" | "t1" | "exact" | "fast"))
    })
    .as_deref()
}

fn per_row() -> bool {
    q8v_force() == Some("t1")
}

fn exact() -> bool {
    matches!(q8v_force(), None | Some("exact"))
}

/// Whether `dense::linear_f16` runs verify rows (2..=16) through the T = 1
/// `gemv_f16` per row (bit-identical to decode; the exact mode).
pub fn exact_f16() -> bool {
    exact() && mode().q8
}

/// The kernel for an `m x k` Q8_0 weight and `nr` rows (2..=16), from
/// `inkling_gemv_bench --rows N --pdl` at Qwen4's shapes (RTX 5090,
/// 2026-12-06, L2 defeated; µs at 2 / 4 / 8 / 16 rows, T=1 SIMT GEMV in
/// brackets):
/// - GDN proj 12352x2048 [15.1]: MMA w8 17.8 / 18.3 / 18.7 / 22.5 (tile 22.5-24.1)
/// - QSA proj 9216x2048 [11.7]: FMA l16 r8 12.1 / 14.0; tile 14.2 / 14.4 at 8 / 16 (MMA 14.2-15.8)
/// - out_proj 2048x4096 [6.1]: FMA l32 r4 7.6 at 2; MMA w8 8.2 / 8.3 / 9.1 (tile 13.7-16.3)
/// - HC down_inject 264x8192 [5.5]: MMA w8 9.4-11.1 (tile 25-30)
/// - HC up 8192x256 [1.4]: MMA w4 n2 2.2 (tile 3.4)
/// - shared gate_up 1024x2048 [2.5]: MMA w8 3.5-3.9 (tile 7.4)
/// - shared down 2048x512 [1.2]: MMA w8 1.8-2.0 (tile 3.0)
/// - lm_head 248320x2048 [299]: FMA l32 r4 300 at 2, l16 r8 309 at 4; tile
///   334 / 339 at 8 / 16 (MMA 338-372)
pub fn q8_rows_choice(m: usize, k: usize, nr: usize) -> Q8RowsKernel {
    let mma_ok = |w: u32| (k / 32) % w as usize == 0 && k % 32 == 0;
    let nt = if nr <= 8 { 1 } else { 2 };
    let fma = |lpr: u32, nb: u32, mr: u32, warps: u32| {
        let r = Q8Rows { lpr, nb, mr };
        (k % (16 * lpr as usize) == 0 && nr <= mr as usize).then_some(Q8RowsKernel::Fma(r, warps))
    };
    match q8v_force() {
        Some("t1") => return Q8RowsKernel::PerRow,
        None | Some("exact") => return exact_choice(m, k).map_or(Q8RowsKernel::PerRow, |(i, w)| Q8RowsKernel::Exact(i, w)),
        Some("tile") => return Q8RowsKernel::Tile,
        Some("mma") if mma_ok(8) => return Q8RowsKernel::Mma(Q8Mma { w: 8, nt }),
        Some("fma") => {
            let mr = if nr <= 4 { 4 } else if nr <= 8 { 8 } else { 16 };
            if let Some(f) = fma(16, 2, mr.max(8), 8).or_else(|| fma(16, 4, mr, 8)) {
                return f;
            }
        }
        _ => {}
    }
    if m > 65535 {
        // lm_head.
        return match nr {
            0..=2 => fma(32, 3, 4, 8),
            3..=4 => fma(16, 2, 8, 8),
            _ => None,
        }
        .unwrap_or(Q8RowsKernel::Tile);
    }
    if (m, k) == (9216, 2048) {
        // QSA proj: the FMA kernel at <= 4 rows, the tile beyond.
        return if nr <= 4 { fma(16, 2, 8, 8).unwrap_or(Q8RowsKernel::Tile) } else { Q8RowsKernel::Tile };
    }
    if (m, k) == (2048, 4096) && nr <= 2 {
        if let Some(f) = fma(32, 3, 4, 8) {
            return f;
        }
    }
    if (m, k) == (8192, 256) && mma_ok(4) {
        return Q8RowsKernel::Mma(Q8Mma { w: 4, nt: 2 });
    }
    if mma_ok(8) { Q8RowsKernel::Mma(Q8Mma { w: 8, nt }) } else { Q8RowsKernel::Tile }
}

/// `out[r, :] = w · x[r, :]` for `r < t` (`2 <= t <= ROWS_MAX`) on `kern`
/// (not `Tile`: the caller runs the tile kernel); `dense::linear_q8`'s
/// contract (`x` `[>= t, K]` f16, `out` `[>= t, rows]` f32; this path writes
/// rows `< t` only).
pub fn linear_q8_rows(
    ctx: &ExecutionContext,
    kern: Q8RowsKernel,
    w: &Q8Weight,
    x: &Tensor<f16>,
    t: usize,
    out: &Tensor<f32>,
) -> Result<()> {
    ensure!((1..=ROWS_MAX).contains(&t), "linear_q8_rows: t = {t}");
    let pdl = simt::flags().pdl;
    let (m, k) = (w.rows, w.cols);
    match kern {
        Q8RowsKernel::Tile => anyhow::bail!("linear_q8_rows: the tile kernel is dense::linear_q8's"),
        Q8RowsKernel::Fma(r, warps) => unsafe {
            isv::gemm_q8_rows(ctx, r, dptr(out), dptr(x), dptr(&w.q), dptr(&w.s), m, k, t, 0, 0, warps, pdl)
        },
        Q8RowsKernel::Mma(v) => unsafe {
            isv::gemm_q8_mma(ctx, v, dptr(out), dptr(x), dptr(&w.q), dptr(&w.s), m, k, t, 0, 0, pdl)
        },
        Q8RowsKernel::Exact(..) => gemv_q8_rows_exact(ctx, w, x, t, out, m),
        Q8RowsKernel::PerRow => {
            let (kern, warps) = simt::q8_choice(m, k);
            for r in 0..t {
                unsafe { simt_gemv::gemv_q8(ctx, kern, dptr(out), dptr(x), dptr(&w.q), dptr(&w.s), m, k, r, r, warps, pdl)? };
            }
            Ok(())
        }
    }
}

/// `y = w · x[r]` for `r < t` (Q8_0 `[m, K]`, tensor cores) and, with
/// `inject = Some((x_in, x_out, inj))`, `x_out[r, s, c] = x_in[r, s, c] +
/// inj[r, s] * y[r, c]` for the 4 streams (`[t, 4, m]` f32 rows; `inj`
/// `[>= t, 4]`): `hc::hc_inject` after `dense::linear_q8`, in one launch.
/// `y` (`[>= t, m]` f32) is written when given. `m` must be `HIDDEN` with
/// an inject (stream width).
pub fn linear_q8_inject_rows(
    ctx: &ExecutionContext,
    w: &Q8Weight,
    x: &Tensor<f16>,
    t: usize,
    inject: Option<(u64, u64, &Tensor<f32>)>,
    y: Option<&Tensor<f32>>,
) -> Result<()> {
    ensure!((1..=ROWS_MAX).contains(&t), "linear_q8_inject_rows: t = {t}");
    ensure!(inject.is_none() || w.rows == HIDDEN, "linear_q8_inject_rows: {} rows with an inject", w.rows);
    let (m, k) = (w.rows, w.cols);
    if per_row() {
        let (xi, xo, inj) = inject.map_or((0, 0, 0), |(xi, xo, inj)| (xi, xo, dptr(inj)));
        let row = (RESID * 4) as u64;
        for r in 0..t as u64 {
            let off = |p: u64, b: u64| if p == 0 { 0 } else { p + r * b };
            simt::gemv_q8_inject_raw(
                ctx,
                w,
                dptr(x) + r * (k * 2) as u64,
                off(xi, row),
                off(xo, row),
                off(inj, (HC * 4) as u64),
                y.map_or(0, |t| dptr(t) + r * (m * 4) as u64),
            )?;
        }
        return Ok(());
    }
    if exact() {
        return linear_q8_inject_rows_exact(ctx, w, x, t, inject, y);
    }
    let wv = if (k / 32) % 8 == 0 { 8 } else { 4 };
    ensure!(k % 32 == 0 && (k / 32) % wv == 0, "linear_q8_inject_rows: K = {k}");
    let i = usize::from(wv == 8) + if t > 8 { 2 } else { 0 };
    let ks = kernels()?;
    let (xi, xo, inj) = inject.map_or((0, 0, 0), |(xi, xo, inj)| (xi, xo, dptr(inj)));
    let yp = y.map_or(0, |t| dptr(t));
    // 1-2 rows of the 2048 x 4096 out_proj: the SIMT FMA kernel (all SMs;
    // the MMA kernel has 128 CTAs there). `GROUT_QWEN4_Q8V` forces a family.
    let fma = match q8v_force() {
        Some("fma") => k % 512 == 0 && t <= 4,
        Some("tile" | "mma") => false,
        _ => t <= 2 && k % 512 == 0 && k >= 4096,
    };
    if fma {
        let (f, lpr) = if t <= 2 { (&ks.rows_ld[0], 32u32) } else { (&ks.rows_ld[1], 16) };
        let warps = 8u32;
        let rows_per_cta = (warps * 32 / lpr) as usize;
        let args = (yp, xo, xi, inj, dptr(x), dptr(&w.q), dptr(&w.s), m as u32, k as u32, t as u32, m as u32);
        return unsafe { launch(ctx, f, (m.div_ceil(rows_per_cta) as u32, 1, 1), warps * 32, |b| { b.push_args(args); }) };
    }
    let args = (yp, xo, xi, inj, dptr(x), dptr(&w.q), dptr(&w.s), m as u32, k as u32, t as u32, m as u32);
    unsafe { launch(ctx, &ks.mma_inj[i], (m.div_ceil(16) as u32, 1, 1), wv as u32 * 32, |b| { b.push_args(args); }) }
}

/// [`linear_q8_inject_rows`] with every row bit-identical to the T = 1
/// `simt::gemv_q8_inject` (its kernel choice and arithmetic, the row folded
/// into the grid).
pub fn linear_q8_inject_rows_exact(
    ctx: &ExecutionContext,
    w: &Q8Weight,
    x: &Tensor<f16>,
    t: usize,
    inject: Option<(u64, u64, &Tensor<f32>)>,
    y: Option<&Tensor<f32>>,
) -> Result<()> {
    ensure!((1..=ROWS_MAX).contains(&t), "linear_q8_inject_rows: t = {t}");
    ensure!(w.rows == HIDDEN, "linear_q8_inject_rows_exact: {} rows (HIDDEN expected)", w.rows);
    let (m, k) = (w.rows, w.cols);
    let ks = kernels()?;
    let (x0, w0) = if k % 512 == 0 { exact_cfg(m, k, t, 1) } else { (4, 4) };
    let (xsel, xr) = exact_xr(x0);
    let (f, lpr) = if k % 512 == 0 { (&ks.exact_inj[0][xsel], 32u32) } else { (&ks.exact_inj[1][xsel], 16) };
    ensure!(k % (16 * lpr as usize) == 0, "linear_q8_inject_rows: K = {k}");
    let warps = exact_warps(w0);
    let rows_per_cta = (warps * 32 / lpr) as usize;
    let (xi, xo, inj) = inject.map_or((0, 0, 0), |(xi, xo, inj)| (xi, xo, dptr(inj)));
    let yp = y.map_or(0, |t| dptr(t));
    let args = (xo, xi, inj, yp, dptr(x), dptr(&w.q), dptr(&w.s), m as u32, k as u32, t as u32);
    unsafe { launch(ctx, f, (m.div_ceil(rows_per_cta) as u32, t.div_ceil(xr) as u32, 1), warps * 32, |b| { b.push_args(args); }) }
}

/// `out[r * ldo + v] = w[v] · x[r]` for `r < t`, every row bit-identical to
/// the T = 1 `simt::gemv_q8` (one launch, the row folded into the grid).
pub fn gemv_q8_rows_exact(ctx: &ExecutionContext, w: &Q8Weight, x: &Tensor<f16>, t: usize, out: &Tensor<f32>, ldo: usize) -> Result<()> {
    ensure!((1..=ROWS_MAX).contains(&t), "gemv_q8_rows_exact: t = {t}");
    let (m, k) = (w.rows, w.cols);
    ensure!(ldo >= m, "gemv_q8_rows_exact: ldo {ldo} < {m}");
    let pdl = simt::flags().pdl;
    let Some((i, warps)) = exact_choice(m, k) else {
        let (kern, warps) = simt::q8_choice(m, k);
        for r in 0..t {
            let o = dptr(out) + (r * ldo * 4) as u64;
            unsafe { simt_gemv::gemv_q8(ctx, kern, o, dptr(x), dptr(&w.q), dptr(&w.s), m, k, r, 0, warps, pdl)? };
        }
        return Ok(());
    };
    let (x0, warps) = exact_cfg(m, k, t, warps);
    let warps = exact_warps(warps);
    let lpr = if i == 1 { 16 } else { 32 };
    let rows_per_cta = (warps * 32 / lpr) as usize;
    let ks = kernels()?;
    let (xi, xr) = exact_xr(x0);
    let args = (dptr(out), dptr(x), dptr(&w.q), dptr(&w.s), m as u32, k as u32, t as u32, ldo as u32);
    unsafe { launch(ctx, &ks.exact[i][xi], (m.div_ceil(rows_per_cta) as u32, t.div_ceil(xr) as u32, 1), warps * 32, |b| { b.push_args(args); }) }
}

/// The verify lm_head: `out[r * ldo + v] = w[v] · x[r]` for `r < t`
/// (`ldo >= w.rows`, e.g. `VOCAB_PAD` for [`super::sample_rows`]). The
/// SIMT FMA kernels up to 4 rows (`inkling_gemv_bench`: 300 µs at 2 rows,
/// 309 at 4, vs 299 for one), the tensor-core kernel beyond (~360-370).
pub fn lm_head_rows(ctx: &ExecutionContext, w: &Q8Weight, x: &Tensor<f16>, t: usize, out: &Tensor<f32>, ldo: usize) -> Result<()> {
    ensure!((1..=ROWS_MAX).contains(&t), "lm_head_rows: t = {t}");
    let (m, k) = (w.rows, w.cols);
    let os = out.shape();
    let n_out: usize = os.iter().map(|&d| d as usize).product();
    ensure!(ldo >= m && n_out >= (t - 1) * ldo + m, "lm_head_rows: out {os:?}, ldo {ldo}, {t} rows of {m}");
    if per_row() {
        let (kern, warps) = simt::q8_choice(m, k);
        let pdl = simt::flags().pdl;
        for r in 0..t {
            let o = dptr(out) + (r * ldo * 4) as u64;
            unsafe { simt_gemv::gemv_q8(ctx, kern, o, dptr(x), dptr(&w.q), dptr(&w.s), m, k, r, 0, warps, pdl)? };
        }
        return Ok(());
    }
    let ks = kernels()?;
    if exact() {
        return gemv_q8_rows_exact(ctx, w, x, t, out, ldo);
    }
    if t <= 4 && k % 512 == 0 {
        let (f, lpr) = if t <= 2 { (&ks.rows_ld[0], 32u32) } else { (&ks.rows_ld[1], 16) };
        let warps = 8u32;
        let rows_per_cta = (warps * 32 / lpr) as usize;
        let args = (dptr(out), 0u64, 0u64, 0u64, dptr(x), dptr(&w.q), dptr(&w.s), m as u32, k as u32, t as u32, ldo as u32);
        return unsafe { launch(ctx, f, (m.div_ceil(rows_per_cta) as u32, 1, 1), warps * 32, |b| { b.push_args(args); }) };
    }
    ensure!(k % 128 == 0, "lm_head_rows: K = {k}");
    let i = if t > 8 { 2 } else { 0 };
    let args = (dptr(out), 0u64, 0u64, 0u64, dptr(x), dptr(&w.q), dptr(&w.s), m as u32, k as u32, t as u32, ldo as u32);
    unsafe { launch(ctx, &ks.mma_inj[i], (m.div_ceil(16) as u32, 1, 1), 4 * 32, |b| { b.push_args(args); }) }
}

// ---- HC mixer -----------------------------------------------------------------

/// Whether [`hc_mix_rows`] can run `t` rows on `hc` (its split-K parts use
/// `hc.d` as `[4 t, HC_DI_ROWS]`: scratch built for `t_max >= 4 t`).
pub fn hc_rows_fit(hc: &HcScratch, t: usize) -> bool {
    (1..=HC_ROWS_MAX).contains(&t) && hc.d.shape()[0] as usize >= 4 * t && hc.xn.shape()[0] as usize >= t
}

/// `hc::hc_pre` for rows `< t` (`x` `[>= t, RESID]` f32 → `m` `[>= t,
/// HIDDEN]` f16 and, unless the final mixer (`inj = None`), `inj` `[>= t,
/// 4]` f32) in 2 launches: `q4v_hc_down_k` (norm + down_inject split-K over
/// the 4 streams, parts in `hc.d` rows `4r..4r+4`) and `q4v_hc_up_mix_k`.
/// Also writes `hc.xn` and `hc.lo` rows `< t` as `hc_pre` does. Per row
/// bit-identical to `simt::hc_mix`.
pub fn hc_mix_rows(
    ctx: &ExecutionContext,
    w: &HcWeights,
    x: &Tensor<f32>,
    t: usize,
    hc: &HcScratch,
    m: &Tensor<f16>,
    inj: Option<&Tensor<f32>>,
) -> Result<()> {
    ensure!((1..=HC_ROWS_MAX).contains(&t), "hc_mix_rows: t = {t}");
    ensure!(w.down_inject.rows == HC_DI_ROWS && w.down_inject.cols == RESID, "hc down_inject shape");
    ensure!(w.up.rows == RESID && w.up.cols == HC_RANK, "hc up shape");
    ensure!(hc.d.shape()[0] as usize >= 4 * t && hc.xn.shape()[0] as usize >= t, "hc_mix_rows: scratch for {t} rows");
    let ks = kernels()?;
    let nr = t as u32;
    let groups = if inj.is_some() { (HC_RANK + HC).div_ceil(8) } else { HC_RANK / 8 };
    let args = (dptr(&hc.xn), dptr(&hc.d), dptr(x), dptr(&w.norm), dptr(&w.down_inject.q), dptr(&w.down_inject.s), RMS_EPS, nr);
    unsafe { launch(ctx, &ks.hc_down, (groups as u32 * nr, HC as u32, 1), 256, |b| { b.push_args(args); })? };
    let args = (
        dptr(m),
        dptr(&hc.lo),
        inj.map_or(0, |t| dptr(t)),
        dptr(&hc.d),
        dptr(&hc.xn),
        dptr(&w.up.q),
        dptr(&w.up.s),
        inj.is_some() as u32,
        nr,
    );
    unsafe { launch(ctx, &ks.hc_up_mix, ((HIDDEN / 16) as u32 * nr, 1, 1), 256, |b| { b.push_args(args); }) }
}

// ---- MoE ------------------------------------------------------------------------

/// Whether [`moe_rows`] can run `t` rows on `sc` (`act` holds `ACT_ROWS`
/// rows per token).
pub fn moe_rows_fit(sc: &MoeScratch, t: usize) -> bool {
    (1..=ROWS_MAX).contains(&t) && sc.topk_idx.shape()[0] as usize >= t && sc.act.shape()[0] as usize >= ACT_ROWS * t
}

/// The MoE block for rows `< t` in 3 launches (per row bit-identical to
/// `simt::moe_fused`): `q4v_router_k` (router logits `sc.logits` `[t, 264]`,
/// top-8 `sc.topk_idx` / `sc.topk_w` `[t, 8]`), `q4v_moe_up_k` (SwiGLU of
/// the 8 routed + shared experts into `sc.act` rows `9r..9r+9`),
/// `q4v_moe_down_k` (routed + shared down, fixed-order combine into `y` rows
/// `< t` when given, and with `inject = Some((x_in, x_out, inj))` the
/// residual inject `x_out[r, s, :] = x_in[r, s, :] + inj[r, s] * y[r, :]`).
pub fn moe_rows(
    ctx: &ExecutionContext,
    w: &MoeWeights,
    m: &Tensor<f16>,
    t: usize,
    sc: &MoeScratch,
    y: Option<&Tensor<f32>>,
    inject: Option<(u64, u64, &Tensor<f32>)>,
) -> Result<()> {
    ensure!((1..=ROWS_MAX).contains(&t), "moe_rows: t = {t}");
    ensure!(w.router.shape()[0] as usize == ROUTER_ROWS, "router rows");
    ensure!(w.shared_gate_up.rows == 2 * SHARED_INTER && w.shared_down.cols == SHARED_INTER, "shared expert shape");
    ensure!(
        sc.topk_idx.shape()[0] as usize >= t && sc.act.shape()[0] as usize >= ACT_ROWS * t,
        "moe_rows: scratch for {t} rows"
    );
    ensure!(y.is_some() || inject.is_some(), "moe_rows: no output");
    let ks = kernels()?;
    let nr = t as u32;
    let cnt = counter(ctx)?;
    let args = (dptr(&sc.topk_idx), dptr(&sc.topk_w), dptr(&sc.logits), dptr(&w.router), dptr(m), cnt, nr);
    unsafe { launch(ctx, &ks.router, ((ROUTER_ROWS / 4) as u32, 1, 1), 128, |b| { b.push_args(args); })? };
    let ex = &w.experts;
    let args = (
        dptr(&sc.act),
        dptr(m),
        dptr(&sc.topk_idx),
        dptr(&ex.w13),
        dptr(&ex.s13),
        dptr(&ex.g13),
        dptr(&w.shared_gate_up.q),
        dptr(&w.shared_gate_up.s),
        nr,
    );
    unsafe {
        launch(ctx, &ks.moe_up, ((TOP_K + 2) as u32 * nr, (MOE_INTER / 8) as u32, 1), 64, |b| { b.push_args(args); })?
    };
    let (xi, xo, inj) = inject.map_or((0, 0, 0), |(xi, xo, inj)| (xi, xo, dptr(inj)));
    let args = (
        xo,
        xi,
        inj,
        y.map_or(0, |t| dptr(t)),
        dptr(&sc.act),
        dptr(&sc.topk_idx),
        dptr(&sc.topk_w),
        dptr(&sc.logits),
        dptr(&ex.w2),
        dptr(&ex.s2),
        dptr(&ex.g2),
        dptr(&w.shared_down.q),
        dptr(&w.shared_down.s),
        nr,
    );
    let th = 128usize;
    unsafe { launch(ctx, &ks.moe_down, ((HIDDEN * 16 / th) as u32 * nr, 1, 1), th as u32, |b| { b.push_args(args); }) }
}
