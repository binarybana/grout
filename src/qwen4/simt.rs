//! cuda-oxide (whole SIMT) decode kernels for Qwen4 (`oxide-kernels/src/qwen4.rs`,
//! plus Inkling's `gemv.rs` GEMVs). Owner: agent K (PLAN_NEXT §N.3/§N.4).
//!
//! Each piece has a switch, read once from the environment (`=0` / `off`
//! turns it off; default on when grout carries the cuda-oxide PTX, see
//! `inkling::simt::ptx_source`), so one build runs every ABBA variant:
//! - `GROUT_QWEN4_SIMT_GEMV`: dense Q8_0 GEMVs at `t == 1` (`dense::linear_q8`).
//! - `GROUT_QWEN4_SIMT_MOE`: NVFP4 expert GEMVs on the MoE GEMV path (any `t`
//!   below the grouped threshold).
//! - `GROUT_QWEN4_FUSE_HC`: the HC mixer at `t == 1` as `q4_hc_down_k` +
//!   `q4_hc_up_mix_k` (2 launches instead of 5).
//! - `GROUT_QWEN4_FUSE_INJECT`: the residual inject in the producer's epilogue
//!   (GDN `out_proj`, QSA `o_proj`, fused MoE down) at `t == 1`.
//! - `GROUT_QWEN4_FUSE_MOE`: the MoE block at `t == 1` in 3 launches
//!   (`q4_router_k`, `q4_moe_up_k`, `q4_moe_down_k`).
//! - `GROUT_QWEN4_PDL`: launch these kernels with programmatic dependent
//!   launch (each waits before touching activations; weights load first).
//!
//! All kernels take raw device pointers and run on the caller's stream (and
//! so in captured graphs). Decode-only kernels assume one token (row 0 of
//! every activation, or the row pointer given).
#![allow(clippy::too_many_arguments)]

use super::config::{HC, HC_DI_ROWS, HC_RANK, HIDDEN, MOE_INTER, RESID, RMS_EPS, ROUTER_ROWS, SHARED_INTER, TOP_K};
use super::hc::HcScratch;
use super::moe::MoeScratch;
use super::weights::{HcWeights, MoeWeights, Nvfp4Experts};
use super::{Alloc, D, Q8Weight, dptr, nbytes};
use crate::inkling::simt_gemv::{self, Q8Kernel};
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_async::launch::AsyncKernelLaunchBuilder;
use cutile::cuda_core::{Function, Stream};
use cutile::tensor::Tensor;
use std::sync::{Arc, OnceLock};

/// Which SIMT paths are on (see the module docs).
#[derive(Debug, Clone, Copy)]
pub struct Flags {
    pub gemv: bool,
    pub moe_gemv: bool,
    pub hc: bool,
    pub inject: bool,
    pub moe: bool,
    pub pdl: bool,
}

fn env_on(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => !matches!(v.trim(), "0" | "off" | "none" | "false"),
        Err(_) => default,
    }
}

/// The switches, read once. All off without the cuda-oxide PTX.
pub fn flags() -> &'static Flags {
    static F: OnceLock<Flags> = OnceLock::new();
    F.get_or_init(|| {
        let ptx = crate::inkling::simt::ptx().is_some();
        let on = |n: &str| ptx && env_on(n, true);
        Flags {
            gemv: on("GROUT_QWEN4_SIMT_GEMV"),
            moe_gemv: on("GROUT_QWEN4_SIMT_MOE"),
            hc: on("GROUT_QWEN4_FUSE_HC"),
            inject: on("GROUT_QWEN4_FUSE_INJECT"),
            moe: on("GROUT_QWEN4_FUSE_MOE"),
            pdl: on("GROUT_QWEN4_PDL"),
        }
    })
}

/// One startup log line.
pub fn describe() -> String {
    let f = flags();
    match crate::inkling::simt::ptx_source() {
        Some((_, origin)) => format!(
            "qwen4: cuda-oxide kernels ({origin} PTX): simt_gemv {} simt_moe {} fuse_hc {} fuse_inject {} fuse_moe {} pdl {}",
            f.gemv, f.moe_gemv, f.hc, f.inject, f.moe, f.pdl
        ),
        None => "qwen4: no cuda-oxide PTX (built without cargo-oxide); decode on the cuTile kernels".into(),
    }
}

struct Kernels {
    up2: Arc<Function>,
    down2: Arc<Function>,
    inject_l32: Arc<Function>,
    inject_l16: Arc<Function>,
    hc_down: Arc<Function>,
    hc_up_mix: Arc<Function>,
    router: Arc<Function>,
    moe_up: Arc<Function>,
    moe_down: Arc<Function>,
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
                up2: f("q4_moe_up2_nvfp4")?,
                down2: f("moe_down2_nvfp4_simt")?,
                inject_l32: f("q4_gemv_q8_inject_l32")?,
                inject_l16: f("q4_gemv_q8_inject_l16")?,
                hc_down: f("q4_hc_down_k")?,
                hc_up_mix: f("q4_hc_up_mix_k")?,
                router: f("q4_router_k")?,
                moe_up: f("q4_moe_up_k")?,
                moe_down: f("q4_moe_down_k")?,
            })
        };
        load().map_err(|e| format!("{e:#}"))
    })
    .as_ref()
    .map_err(|e| anyhow!("{e}"))
}

/// Loads the module (so a first launch inside graph capture does not).
pub fn preload() -> Result<()> {
    kernels().map(|_| ())
}

unsafe fn launch(
    ctx: &ExecutionContext,
    f: &Arc<Function>,
    grid: (u32, u32, u32),
    threads: u32,
    push: impl FnOnce(&mut AsyncKernelLaunchBuilder<'static>),
) -> Result<()> {
    unsafe { simt_gemv::launch(ctx, f, grid, threads, flags().pdl, push) }
}

/// Device scratch of the fused kernels (split-K partials and the
/// last-CTA counters; the counters are zero between launches).
pub struct SimtScratch {
    part: D<f32>,
    cnt: D<i32>,
}

/// Counter slots (the router's last-CTA counter at `ROUTER_CNT`).
const CNT_SLOTS: usize = 64;
const ROUTER_CNT: usize = 0;

impl SimtScratch {
    pub fn new(stream: &Arc<Stream>) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let s = Self { part: a.zeros(&[HC * HC_DI_ROWS])?, cnt: a.zeros(&[CNT_SLOTS])? };
        debug_assert_eq!(a.bytes, Self::bytes());
        Ok(s)
    }

    pub fn bytes() -> usize {
        nbytes::<f32>(HC * HC_DI_ROWS) + nbytes::<i32>(CNT_SLOTS)
    }
}

// ---- dense Q8_0 GEMVs -------------------------------------------------------

/// SIMT Q8_0 kernel and warps per CTA for Qwen4's `[m, k]` weights, from
/// `inkling_gemv_bench --pdl` sweeps on an RTX 5090 (2026-12-05; L2 defeated).
pub fn q8_choice(m: usize, k: usize) -> (Q8Kernel, u32) {
    let (kern, w) = match (m, k) {
        (_, 256) => (Q8Kernel::L16Nb2, 8),             // HC up 8192 x 256: 1.38 us (tile 2.73)
        (2048, 512) => (Q8Kernel::L16Nb2, 8),          // shared down: 1.27 (tile 2.02)
        (1024, 2048) => (Q8Kernel::L32, 1),            // shared gate_up: 2.50 (3.23)
        (2048, 4096) => (Q8Kernel::L32, 1),            // GDN out_proj / QSA o_proj: 6.05 (7.23)
        (264, 8192) => (Q8Kernel::L32, 8),             // HC down_inject: 5.48 (8.79)
        (9216, 2048) => (Q8Kernel::L32, 8),            // QSA proj: 11.7 (15.5)
        (12352, 2048) => (Q8Kernel::L32, 2),           // GDN proj: 15.7 (20.9)
        (m, _) if m > 65535 => (Q8Kernel::L32Nb3, 2),  // lm_head: 300 (335)
        _ => simt_gemv::q8_choice(m, k),
    };
    if k % (16 * kern.lanes_per_row() as usize) == 0 { (kern, w) } else { (Q8Kernel::L16Nb2, 8) }
}

/// `out[0, :] = w · x[0, :]` (row 0 of `x` `[>= 1, K]` f16 → row 0 of `out`
/// f32), `dense::linear_q8`'s `t == 1` contract.
pub fn gemv_q8(ctx: &ExecutionContext, w: &Q8Weight, x: &Tensor<f16>, out: &Tensor<f32>) -> Result<()> {
    let (kern, warps) = q8_choice(w.rows, w.cols);
    unsafe {
        simt_gemv::gemv_q8(
            ctx,
            kern,
            dptr(out),
            dptr(x),
            dptr(&w.q),
            dptr(&w.s),
            w.rows,
            w.cols,
            0,
            0,
            warps,
            flags().pdl,
        )
    }
}

/// `y = w · x[0]` (Q8_0 `[HIDDEN, K]`) and, with `inject = Some((x_in,
/// x_out, inj))`, `x_out[s, c] = x_in[s, c] + inj[s] * y[c]` for the 4
/// streams (row 0 / the given row pointers; `hc::hc_inject`'s math). `y`
/// (row 0) is written when given.
pub fn gemv_q8_inject(
    ctx: &ExecutionContext,
    w: &Q8Weight,
    x: &Tensor<f16>,
    inject: Option<(u64, u64, &Tensor<f32>)>,
    y: Option<&Tensor<f32>>,
) -> Result<()> {
    let (xi, xo, inj) = match inject {
        Some((xi, xo, inj)) => (xi, xo, dptr(inj)),
        None => (0, 0, 0),
    };
    gemv_q8_inject_raw(ctx, w, dptr(x), xi, xo, inj, y.map_or(0, |t| dptr(t)))
}

/// [`gemv_q8_inject`] on raw device pointers (`x` one f16 row, `xi` / `xo`
/// one `[RESID]` f32 row, `inj` one `[HC]` f32 row, `y` one f32 row; `0` =
/// none): M2's exact verify rows (`GROUT_QWEN4_Q8V=t1`) run it per row.
pub fn gemv_q8_inject_raw(ctx: &ExecutionContext, w: &Q8Weight, x: u64, xi: u64, xo: u64, inj: u64, yp: u64) -> Result<()> {
    ensure!(w.rows == HIDDEN, "gemv_q8_inject: {} rows (HIDDEN expected)", w.rows);
    let ks = kernels()?;
    let (f, lpr, warps) = if w.cols % 512 == 0 { (&ks.inject_l32, 32u32, 1u32) } else { (&ks.inject_l16, 16, 4) };
    ensure!(w.cols % (16 * lpr as usize) == 0, "gemv_q8_inject: K = {}", w.cols);
    let rows_per_cta = (warps * 32 / lpr) as usize;
    let (m, k) = (w.rows as u32, w.cols as u32);
    let args = (xo, xi, inj, yp, x, dptr(&w.q), dptr(&w.s), m, k);
    unsafe { launch(ctx, f, (w.rows.div_ceil(rows_per_cta) as u32, 1, 1), warps * 32, |b| { b.push_args(args); }) }
}

// ---- HC mixer ---------------------------------------------------------------

/// The HC mixer for one token: `x_row` (device pointer to one `[RESID]` f32
/// row of X) → `m` row 0 (f16) and, unless the final mixer (`inj = None`),
/// `inj` row 0 (f32 `[HC]`). Uses `hc.xn` / `hc.lo` row 0 as scratch
/// (`hc_pre`'s buffers, same contents).
pub fn hc_mix(
    ctx: &ExecutionContext,
    w: &HcWeights,
    x_row: u64,
    hc: &HcScratch,
    ss: &SimtScratch,
    m: &Tensor<f16>,
    inj: Option<&Tensor<f32>>,
) -> Result<()> {
    ensure!(w.down_inject.rows == HC_DI_ROWS && w.down_inject.cols == RESID, "hc down_inject shape");
    ensure!(w.up.rows == RESID && w.up.cols == HC_RANK, "hc up shape");
    let ks = kernels()?;
    let has_inj = inj.is_some() as u32;
    // Rows 0..260 (lo + inject) or 0..256, 8 per CTA.
    let groups = if inj.is_some() { (HC_RANK + HC).div_ceil(8) } else { HC_RANK / 8 };
    let args = (
        dptr(&hc.xn),
        dptr(&ss.part),
        x_row,
        dptr(&w.norm),
        dptr(&w.down_inject.q),
        dptr(&w.down_inject.s),
        RMS_EPS,
    );
    unsafe { launch(ctx, &ks.hc_down, (groups as u32, HC as u32, 1), 256, |b| { b.push_args(args); })? };
    let args = (
        dptr(m),
        dptr(&hc.lo),
        inj.map_or(0, |t| dptr(t)),
        dptr(&ss.part),
        dptr(&hc.xn),
        dptr(&w.up.q),
        dptr(&w.up.s),
        has_inj,
    );
    unsafe { launch(ctx, &ks.hc_up_mix, ((HIDDEN / 16) as u32, 1, 1), 256, |b| { b.push_args(args); }) }
}

// ---- MoE --------------------------------------------------------------------

/// Warps per CTA of the expert GEMVs (`GROUT_QWEN4_SIMT_MOE_WARPS=<up>,<down>`).
fn moe_warps() -> (u32, u32) {
    static W: OnceLock<(u32, u32)> = OnceLock::new();
    *W.get_or_init(|| {
        std::env::var("GROUT_QWEN4_SIMT_MOE_WARPS")
            .ok()
            .and_then(|v| {
                let (a, b) = v.split_once(',')?;
                Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
            })
            .unwrap_or((2, 2))
    })
}

/// The routed experts of `t` tokens on the SIMT GEMVs (`moe::experts_gemv`'s
/// contract): `sc.act` rows `< 8t` (f16 SwiGLU), `sc.expert_out` rows `< 8t`.
pub fn experts_gemv(ctx: &ExecutionContext, ex: &Nvfp4Experts, m: &Tensor<f16>, t: usize, sc: &MoeScratch) -> Result<()> {
    let ks = kernels()?;
    let (uw, dw) = moe_warps();
    let n = (t * TOP_K) as u32;
    // Up: 8 lanes per (gate, up) pair; down: 4 lanes per 2 rows.
    let up_rows_per_cta = (uw * 32 / 8 * 2) as usize;
    let dn_rows_per_cta = (dw * 32 / 4 * 2) as usize;
    let (rpe_up, rpe_dn) = (2 * MOE_INTER, HIDDEN);
    ensure!(rpe_up % up_rows_per_cta == 0 && rpe_dn % dn_rows_per_cta == 0, "SIMT MoE warps {uw},{dw}");
    let args = (
        dptr(&sc.act),
        dptr(m),
        dptr(&sc.topk_idx),
        dptr(&ex.w13),
        dptr(&ex.s13),
        dptr(&ex.g13),
        TOP_K as u32,
        rpe_up as u32,
        HIDDEN as u32,
    );
    unsafe { launch(ctx, &ks.up2, (n, (rpe_up / up_rows_per_cta) as u32, 1), uw * 32, |b| { b.push_args(args); })? };
    let args = (
        dptr(&sc.expert_out),
        dptr(&sc.act),
        dptr(&sc.topk_idx),
        dptr(&ex.w2),
        dptr(&ex.s2),
        dptr(&ex.g2),
        rpe_dn as u32,
        MOE_INTER as u32,
    );
    unsafe { launch(ctx, &ks.down2, (n, (rpe_dn / dn_rows_per_cta) as u32, 1), dw * 32, |b| { b.push_args(args); }) }
}

/// The MoE block for one token in 3 launches: router + top-8 (`sc.logits`,
/// `sc.topk_idx`, `sc.topk_w` row 0), routed + shared gate_up (`sc.act` rows
/// 0..9), routed + shared down with the combine into `y` row 0 and, with
/// `inject = Some((x_in, x_out, inj))`, the residual inject.
pub fn moe_fused(
    ctx: &ExecutionContext,
    w: &MoeWeights,
    m: &Tensor<f16>,
    sc: &MoeScratch,
    ss: &SimtScratch,
    y: &Tensor<f32>,
    inject: Option<(u64, u64, &Tensor<f32>)>,
) -> Result<()> {
    moe_fused_stages(ctx, w, m, sc, ss, y, inject, 7)
}

/// `moe_fused` limited to the stages in `mask` (bit 0 router, 1 up, 2 down;
/// for timing).
pub fn moe_fused_stages(
    ctx: &ExecutionContext,
    w: &MoeWeights,
    m: &Tensor<f16>,
    sc: &MoeScratch,
    ss: &SimtScratch,
    y: &Tensor<f32>,
    inject: Option<(u64, u64, &Tensor<f32>)>,
    mask: u8,
) -> Result<()> {
    ensure!(w.router.shape()[0] as usize == ROUTER_ROWS, "router rows");
    ensure!(w.shared_gate_up.rows == 2 * SHARED_INTER && w.shared_down.cols == SHARED_INTER, "shared expert shape");
    let ks = kernels()?;
    let cnt = dptr(&ss.cnt) + (ROUTER_CNT * size_of::<i32>()) as u64;
    let args = (dptr(&sc.topk_idx), dptr(&sc.topk_w), dptr(&sc.logits), dptr(&w.router), dptr(m), cnt);
    if mask & 1 != 0 {
        unsafe { launch(ctx, &ks.router, ((ROUTER_ROWS / 4) as u32, 1, 1), 128, |b| { b.push_args(args); })? };
    }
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
    );
    // 64 threads: 8 routed row pairs per CTA (rows a < 8), 4 shared pairs
    // (a = 8, 9).
    if mask & 2 != 0 {
        unsafe { launch(ctx, &ks.moe_up, ((TOP_K + 2) as u32, (MOE_INTER / 8) as u32, 1), 64, |b| { b.push_args(args); })? };
    }
    let (xi, xo, inj) = match inject {
        Some((xi, xo, inj)) => (xi, xo, dptr(inj)),
        None => (0, 0, 0),
    };
    let args = (
        xo,
        xi,
        inj,
        dptr(y),
        dptr(&sc.act),
        dptr(&sc.topk_idx),
        dptr(&sc.topk_w),
        dptr(&sc.logits),
        dptr(&ex.w2),
        dptr(&ex.s2),
        dptr(&ex.g2),
        dptr(&w.shared_down.q),
        dptr(&w.shared_down.s),
    );
    // 16 lanes per output channel.
    let th = down_threads();
    if mask & 4 != 0 {
        unsafe { launch(ctx, &ks.moe_down, ((HIDDEN * 16 / th) as u32, 1, 1), th as u32, |b| { b.push_args(args); })? };
    }
    Ok(())
}

/// Threads per CTA of `q4_moe_down_k` (`GROUT_QWEN4_MOE_DOWN_THREADS`, 32..1024).
fn down_threads() -> usize {
    static T: OnceLock<usize> = OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("GROUT_QWEN4_MOE_DOWN_THREADS").ok().and_then(|v| v.parse().ok()).filter(|t: &usize| t.is_power_of_two() && (32..=1024).contains(t)).unwrap_or(128)
    })
}
