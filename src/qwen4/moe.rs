//! MoE (RESEARCH §5.7, transformers `Qwen4MoeTextSparseMoeBlock`): softmax
//! over 256 routed experts (fp32), top-8, renormalized (`norm_topk_prob`,
//! class default true; the checkpoint config does not set it); plain SwiGLU
//! NVFP4 experts; plus a shared expert gated by `σ(shared_expert_gate · m)`.
//! `y = Σ w_i expert_i(m) + σ(g · m) · shared(m)`. No routing scale, no bias.
//! Owner: workstream C (Inkling's kernels copied and generalized into
//! `moe_kernels.rs`; Inkling's are untouched).
//!
//! Pipeline: router GEMV (`linear_f16`, 264 rows: 256 routed | shared gate |
//! pad) → `route_top8` → experts → shared expert (`linear_q8` gate|up,
//! `shared_swiglu`, `linear_q8` down) → `moe_combine` (adds the gated shared
//! expert). Experts, by chunk length (`MoePath::Auto`):
//! - **GEMV** (`t < grouped_min()`): per-assignment NVFP4 up GEMV + SwiGLU
//!   (`g13[e, row & 1]`), then down GEMV; weights dequantized exactly, f16
//!   activations. Works for any `t <= t_max`.
//! - **Grouped** (prefill): `moe_count` / `moe_plan` (64-row tiles per expert,
//!   on the device), `moe_pack_fp4` (two-term FP4 activations), `moe_up_fp4`
//!   and `moe_down_fp4` on the block-scaled FP4 tensor cores, which writes
//!   bf16 rows in padded order; `moe_combine_padded` gathers them.

#[path = "moe_kernels.rs"]
pub mod kernels;

use self::kernels::{
    moe_combine, moe_combine_padded, moe_count, moe_down_fp4, moe_down_gemv, moe_pack_fp4, moe_plan, moe_quant_fp4_rb, moe_up_fp4,
    moe_down_w4a16, moe_rowmap, moe_up_gemv, moe_up_w4a16, route_top8, shared_swiglu,
};
use super::config::{HIDDEN, MOE_INTER, NUM_EXPERTS, ROUTER_ROWS, ROUTER_SHARED, SHARED_INTER, TOP_K};
use super::weights::{MoeWeights, Nvfp4Experts};
use super::{Alloc, D, Q8Weight, dptr, nbytes};
use anyhow::{Result, anyhow, ensure};
use cutile::core::{bf16, f16};
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Stream, f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use std::sync::{Arc, OnceLock};

/// Assignment rows per grouped expert tile (the MMA's N). cuTile's
/// block-scaled MMA runs N = 16 / 32 2-3x slower per FLOP than 64.
pub const MOE_TG: usize = 64;
/// Grouped weight rows per CTA and K step.
const GROUPED_BR: usize = 128;
const GROUPED_BK: usize = 128;
/// Rows per CTA of `moe_quant_fp4_rb` (divides `MOE_TG`).
const QUANT_RB: usize = 16;
/// `moe_combine*` columns per CTA (`GROUT_QWEN4_MOE_COMBINE_CH`).
const COMBINE_CH: usize = 1024;

fn combine_ch() -> usize {
    static C: OnceLock<usize> = OnceLock::new();
    *C.get_or_init(|| {
        let c = env_usize("GROUT_QWEN4_MOE_COMBINE_CH", COMBINE_CH);
        assert!(c.is_power_of_two() && (64..=HIDDEN).contains(&c), "bad combine width {c}");
        c
    })
}
/// Default first chunk length on the grouped path (`GROUT_QWEN4_MOE_GROUPED_MIN`).
const GROUPED_MIN: usize = 32;

/// Padded rows of the grouped path for up to `t_max` tokens: every
/// assignment plus < `MOE_TG` padding rows per expert.
pub fn pad_rows(t_max: usize) -> usize {
    MOE_TG * max_tiles(t_max)
}

/// Worst-case tile count for `t` tokens.
fn max_tiles(t: usize) -> usize {
    (t * TOP_K).div_ceil(MOE_TG) + NUM_EXPERTS
}

/// GEMV tile shapes (weight rows per CTA, K step, load latency hint);
/// `GROUT_QWEN4_MOE_{UP,DOWN}_{BR,BK}` and `GROUT_QWEN4_MOE_LATENCY` override.
#[derive(Clone, Copy, Debug)]
struct GemvTiles {
    up_br: usize,
    up_bk: usize,
    down_br: usize,
    down_bk: usize,
    latency: usize,
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn gemv_tiles() -> GemvTiles {
    static T: OnceLock<GemvTiles> = OnceLock::new();
    *T.get_or_init(|| {
        let t = GemvTiles {
            up_br: env_usize("GROUT_QWEN4_MOE_UP_BR", 64),
            up_bk: env_usize("GROUT_QWEN4_MOE_UP_BK", 256),
            down_br: env_usize("GROUT_QWEN4_MOE_DOWN_BR", 128),
            down_bk: env_usize("GROUT_QWEN4_MOE_DOWN_BK", 64),
            latency: env_usize("GROUT_QWEN4_MOE_LATENCY", 2).clamp(1, 10),
        };
        let ok = |br: usize, bk: usize, rows: usize, k: usize| {
            br >= 2 && br.is_power_of_two() && rows % br == 0 && bk >= 16 && bk.is_power_of_two() && k % bk == 0
        };
        assert!(ok(t.up_br, t.up_bk, 2 * MOE_INTER, HIDDEN), "bad MoE up GEMV tiles {t:?}");
        assert!(ok(t.down_br, t.down_bk, HIDDEN, MOE_INTER), "bad MoE down GEMV tiles {t:?}");
        t
    })
}

/// First chunk length that takes the grouped tensor-core path.
pub fn grouped_min() -> usize {
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| env_usize("GROUT_QWEN4_MOE_GROUPED_MIN", GROUPED_MIN).max(1))
}

/// Which expert implementation `moe_block_with` runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoePath {
    /// GEMV below `grouped_min()` tokens, grouped from there.
    Auto,
    /// Per-assignment GEMVs (exact weight decode, f16 activations).
    Gemv,
    /// Grouped FP4 tensor cores (two-term FP4 activations, W4A4), whatever
    /// `w4a16_enabled` says (`Auto` takes W4A16 by default).
    Grouped,
}

/// The dense projections the MoE block needs (router, shared expert):
/// `dense::{linear_q8, linear_f16}` in the engine; tests substitute their
/// own. Same contract as `dense` (rows `< t` read and written).
pub trait DenseOps {
    fn linear_q8(&self, ctx: &ExecutionContext, w: &Q8Weight, x: &Tensor<f16>, t: usize, out: &Tensor<f32>) -> Result<()>;
    fn linear_f16(
        &self,
        ctx: &ExecutionContext,
        w: &Tensor<f16>,
        rows: usize,
        x: &Tensor<f16>,
        t: usize,
        out: &Tensor<f32>,
    ) -> Result<()>;
}

/// `DenseOps` on `qwen4::dense` (the engine's).
pub struct Dense;

impl DenseOps for Dense {
    fn linear_q8(&self, ctx: &ExecutionContext, w: &Q8Weight, x: &Tensor<f16>, t: usize, out: &Tensor<f32>) -> Result<()> {
        super::dense::linear_q8(ctx, w, x, t, out)
    }
    fn linear_f16(
        &self,
        ctx: &ExecutionContext,
        w: &Tensor<f16>,
        rows: usize,
        x: &Tensor<f16>,
        t: usize,
        out: &Tensor<f32>,
    ) -> Result<()> {
        super::dense::linear_f16(ctx, w, rows, x, t, out)
    }
}

/// Two-term FP4 activation rows: E2M1 codes, e4m3 scales per 16, f32 row
/// scale; the planes also as `[rows, K / 128, 64 | 8]` (written per 128
/// columns by the quantizers).
struct Fp4Planes {
    a1: D<f4e2m1fnx2>,
    s1: D<f8e4m3fn>,
    a2: D<f4e2m1fnx2>,
    s2: D<f8e4m3fn>,
    gs: D<f32>,
    a1_3: D<f4e2m1fnx2>,
    s1_3: D<f8e4m3fn>,
    a2_3: D<f4e2m1fnx2>,
    s2_3: D<f8e4m3fn>,
}

impl Fp4Planes {
    fn new(a: &mut Alloc, rows: usize, k: usize) -> Result<Self> {
        let e = |e| anyhow!("reinterpret: {e:?}");
        let codes = |a: &mut Alloc| -> Result<D<f4e2m1fnx2>> {
            a.zeros::<u8>(&[rows, k / 2])?.reinterpret::<f4e2m1fnx2>(&[rows, k / 2]).map_err(e)
        };
        let scales = |a: &mut Alloc| -> Result<D<f8e4m3fn>> {
            a.zeros::<u8>(&[rows, k / 16])?.reinterpret::<f8e4m3fn>(&[rows, k / 16]).map_err(e)
        };
        let (a1, s1, a2, s2) = (codes(a)?, scales(a)?, codes(a)?, scales(a)?);
        Ok(Self {
            a1_3: a1.reinterpret::<f4e2m1fnx2>(&[rows, k / 128, 64]).map_err(e)?,
            s1_3: s1.reinterpret::<f8e4m3fn>(&[rows, k / 128, 8]).map_err(e)?,
            a2_3: a2.reinterpret::<f4e2m1fnx2>(&[rows, k / 128, 64]).map_err(e)?,
            s2_3: s2.reinterpret::<f8e4m3fn>(&[rows, k / 128, 8]).map_err(e)?,
            a1,
            s1,
            a2,
            s2,
            gs: a.zeros(&[rows])?,
        })
    }

    fn bytes(rows: usize, k: usize) -> usize {
        rows * (2 * (k / 2 + k / 16) + 4)
    }
}

/// Per-call scratch shared by the 40 MoE layers. Fields are C's to change;
/// keep `new` / `bytes`. Dense outputs have `t_max` rounded up to 16 rows
/// (the `dense` contract for `1 < t <= 16`).
pub struct MoeScratch {
    t_max: usize,
    /// Router logits `[rows16, ROUTER_ROWS]` f32 (col 256 = shared gate).
    pub logits: D<f32>,
    /// Top-8 expert ids `[t_max, TOP_K]` i32 (descending weight, ties to
    /// the lower id) and renormalized weights f32.
    pub topk_idx: D<i32>,
    pub topk_w: D<f32>,
    /// Expert SwiGLU activations `[pad_rows, MOE_INTER]` f16: rows `8t + k`
    /// on the GEMV path, padded per-expert rows on the grouped path.
    pub act: D<f16>,
    act3: D<f16>,
    /// Expert outputs, two views of one buffer (`out_buf`): GEMV path
    /// `[t_max * TOP_K, HIDDEN]` f32, row `8t + k`; grouped path
    /// `[pad_rows, HIDDEN]` bf16 in padded order (row `pos[t, k]`).
    pub expert_out: D<f32>,
    pub pad_out: D<bf16>,
    #[allow(dead_code)]
    out_buf: D<u8>,
    /// Shared expert: gate|up `[rows16, 2 * SHARED_INTER]` f32 (interleaved),
    /// activation `[rows16, SHARED_INTER]` f16, output `[rows16, HIDDEN]` f32.
    pub sh_gu: D<f32>,
    pub sh_act: D<f16>,
    pub sh_out: D<f32>,
    // Grouped path: expert counts / ranks / tile plan / padded row of each
    // assignment, and the FP4 planes of the up and down inputs.
    counts: D<i32>,
    rank: D<i32>,
    plan: D<i32>,
    pos: D<i32>,
    /// W4A16 path: assignment `8t + k` of each padded row (−1: padding).
    rowmap: D<i32>,
    up: Fp4Planes,
    down: Fp4Planes,
}

impl MoeScratch {
    pub fn new(stream: &Arc<Stream>, t_max: usize, max_seq: usize) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let r16 = t_max.next_multiple_of(16);
        let pr = pad_rows(t_max);
        let act: D<f16> = a.zeros(&[pr, MOE_INTER])?;
        let out_buf: D<u8> = a.zeros(&[out_bytes(t_max)])?;
        // SAFETY: both views lie inside `out_buf`, which the struct keeps alive.
        let (expert_out, pad_out) =
            unsafe { (raw_view::<f32>(&out_buf, &[t_max * TOP_K, HIDDEN]), raw_view::<bf16>(&out_buf, &[pr, HIDDEN])) };
        let s = Self {
            t_max,
            logits: a.zeros(&[r16, ROUTER_ROWS])?,
            topk_idx: a.zeros(&[t_max, TOP_K])?,
            topk_w: a.zeros(&[t_max, TOP_K])?,
            act3: act
                .reinterpret::<f16>(&[pr, MOE_INTER / 128, 128])
                .map_err(|e| anyhow!("reinterpret: {e:?}"))?,
            act,
            expert_out,
            pad_out,
            out_buf,
            sh_gu: a.zeros(&[r16, 2 * SHARED_INTER])?,
            sh_act: a.zeros(&[r16, SHARED_INTER])?,
            sh_out: a.zeros(&[r16, HIDDEN])?,
            counts: a.zeros(&[NUM_EXPERTS])?,
            rank: a.zeros(&[t_max, TOP_K])?,
            plan: a.zeros(&[3, NUM_EXPERTS])?,
            pos: a.zeros(&[t_max, TOP_K])?,
            rowmap: a.zeros(&[pr])?,
            up: Fp4Planes::new(&mut a, pr, HIDDEN)?,
            down: Fp4Planes::new(&mut a, pr, MOE_INTER)?,
        };
        debug_assert_eq!(a.bytes, Self::bytes(t_max, max_seq));
        Ok(s)
    }

    pub fn bytes(t_max: usize, _max_seq: usize) -> usize {
        let r16 = t_max.next_multiple_of(16);
        let pr = pad_rows(t_max);
        nbytes::<f32>(r16 * (ROUTER_ROWS + 2 * SHARED_INTER + HIDDEN) + t_max * TOP_K)
            + out_bytes(t_max)
            + nbytes::<i32>(3 * t_max * TOP_K + NUM_EXPERTS + 3 * NUM_EXPERTS + pr)
            + nbytes::<f16>(pr * MOE_INTER + r16 * SHARED_INTER)
            + Fp4Planes::bytes(pr, HIDDEN)
            + Fp4Planes::bytes(pr, MOE_INTER)
    }
}

/// Bytes of the shared expert-output buffer.
fn out_bytes(t_max: usize) -> usize {
    nbytes::<f32>(t_max * TOP_K * HIDDEN).max(nbytes::<bf16>(pad_rows(t_max) * HIDDEN))
}

/// A contiguous `shape` view of the start of `owner`.
///
/// SAFETY: the view must fit in `owner` and not outlive it.
unsafe fn raw_view<T: cutile::DType>(owner: &Tensor<u8>, shape: &[usize]) -> D<T> {
    debug_assert!(shape.iter().product::<usize>() * size_of::<T>() <= owner.shape()[0] as usize);
    let mut strides = vec![1i32; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1] as i32;
    }
    let sh: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    Arc::new(unsafe { Tensor::borrow_raw_parts(dptr(owner), owner.context().clone(), sh, strides) })
}

/// `[rows, cols]` u8 view of a packed FP4 tensor (one byte per pair).
///
/// SAFETY: the view must not outlive `w`.
unsafe fn byte_view(w: &Tensor<f4e2m1fnx2>) -> D<u8> {
    let sh: Vec<i32> = w.shape().iter().map(|&d| d as i32).collect();
    Arc::new(unsafe { Tensor::borrow_raw_parts(dptr(w), w.context().clone(), sh.clone(), vec![sh[1], 1]) })
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("qwen4 moe kernel `{name}` failed: {e:?}")
}

fn gnr(v: &[usize]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

/// `y = MoE(m)` for rows `< t`, router through combine incl. the shared
/// expert: `m` `[>= t, HIDDEN]` f16, `y` `[>= t, HIDDEN]` f32.
pub fn moe_block(
    ctx: &ExecutionContext,
    w: &MoeWeights,
    m: &Tensor<f16>,
    t: usize,
    sc: &MoeScratch,
    y: &Tensor<f32>,
) -> Result<()> {
    moe_block_with(&Dense, ctx, w, m, t, sc, y, MoePath::Auto)
}

/// `moe_block` with explicit dense projections and expert path.
#[allow(clippy::too_many_arguments)]
pub fn moe_block_with(
    dense: &dyn DenseOps,
    ctx: &ExecutionContext,
    w: &MoeWeights,
    m: &Tensor<f16>,
    t: usize,
    sc: &MoeScratch,
    y: &Tensor<f32>,
    path: MoePath,
) -> Result<()> {
    moe_block_inner(dense, ctx, w, m, t, sc, y, path, None)
}

/// `moe_block` with a hook between the router GEMM and the top-8 routing:
/// `router_hook(&sc.logits)` may rewrite rows `< t` of the router logits
/// (`[rows16, ROUTER_ROWS]` f32) on the stream (numerics studies:
/// routing-flip counts, forced routing; `NUMERICS.md`).
pub fn moe_block_hooked(
    ctx: &ExecutionContext,
    w: &MoeWeights,
    m: &Tensor<f16>,
    t: usize,
    sc: &MoeScratch,
    y: &Tensor<f32>,
    router_hook: &mut dyn FnMut(&Tensor<f32>) -> Result<()>,
) -> Result<()> {
    moe_block_inner(&Dense, ctx, w, m, t, sc, y, MoePath::Auto, Some(router_hook))
}

#[allow(clippy::too_many_arguments)]
fn moe_block_inner(
    dense: &dyn DenseOps,
    ctx: &ExecutionContext,
    w: &MoeWeights,
    m: &Tensor<f16>,
    t: usize,
    sc: &MoeScratch,
    y: &Tensor<f32>,
    path: MoePath,
    router_hook: Option<&mut dyn FnMut(&Tensor<f32>) -> Result<()>>,
) -> Result<()> {
    ensure!((1..=sc.t_max).contains(&t), "moe_block: t = {t} outside 1..={}", sc.t_max);
    // Verify-sized chunks: the 3-launch multi-row block (M2,
    // `GROUT_QWEN4_SIMT_VERIFY` `moe`; `sc.act` rows `9r..9r+9`).
    if path == MoePath::Auto
        && router_hook.is_none()
        && t > 1
        && super::simt_verify::mode().moe
        && super::simt_verify::moe_rows_fit(sc, t)
    {
        return super::simt_verify::moe_rows(ctx, w, m, t, sc, Some(y), None);
    }
    dense.linear_f16(ctx, &w.router, ROUTER_ROWS, m, t, &sc.logits)?;
    if let Some(h) = router_hook {
        h(&sc.logits)?;
    }
    route(ctx, sc, t)?;
    let grouped = match path {
        MoePath::Auto => t >= grouped_min(),
        MoePath::Gemv => false,
        MoePath::Grouped => true,
    };
    let w4a16 = grouped && path == MoePath::Auto && w4a16_enabled();
    if w4a16 {
        experts_w4a16(ctx, &w.experts, m, t, sc)?;
    } else if grouped {
        experts_grouped(ctx, &w.experts, m, t, sc)?;
    } else if super::simt::flags().moe_gemv {
        super::simt::experts_gemv(ctx, &w.experts, m, t, sc)?;
    } else {
        experts_gemv(ctx, &w.experts, m, t, sc)?;
    }
    dense.linear_q8(ctx, &w.shared_gate_up, m, t, &sc.sh_gu)?;
    unsafe { q4pdl!(shared_swiglu(&*sc.sh_act, &*sc.sh_gu).grid((t as u32, 1, 1))).execute(ctx) }
        .map_err(kerr("shared_swiglu"))?;
    dense.linear_q8(ctx, &w.shared_down, &sc.sh_act, t, &sc.sh_out)?;
    if grouped && !w4a16 { combine_padded(ctx, sc, t, y) } else { combine(ctx, sc, t, y) }
}

/// Top-8 routing of rows `< t` of `sc.logits` into `sc.topk_idx` / `topk_w`.
pub fn route(ctx: &ExecutionContext, sc: &MoeScratch, t: usize) -> Result<()> {
    unsafe { q4pdl!(route_top8(&*sc.topk_idx, &*sc.topk_w, &*sc.logits).grid((t as u32, 1, 1))).execute(ctx) }
        .map_err(kerr("route_top8"))?;
    Ok(())
}

/// `y = Σ_k w_k expert_out[8t + k] + σ(logits[t, 256]) · sh_out[t]`.
pub fn combine(ctx: &ExecutionContext, sc: &MoeScratch, t: usize, y: &Tensor<f32>) -> Result<()> {
    unsafe {
        q4pdl!(moe_combine(y, &*sc.expert_out, &*sc.topk_w, &*sc.sh_out, &*sc.logits, ROUTER_SHARED as i32)
            .generics(gnr(&[combine_ch()]))
            .grid((t as u32, (HIDDEN / combine_ch()) as u32, 1)))
            .execute(ctx)
    }
    .map_err(kerr("moe_combine"))?;
    Ok(())
}

/// `combine` for the grouped path: expert rows from `sc.pad_out` at `sc.pos`.
pub fn combine_padded(ctx: &ExecutionContext, sc: &MoeScratch, t: usize, y: &Tensor<f32>) -> Result<()> {
    unsafe {
        moe_combine_padded(y, &*sc.pad_out, &*sc.topk_w, &*sc.pos, &*sc.sh_out, &*sc.logits, ROUTER_SHARED as i32)
            .generics(gnr(&[combine_ch()]))
            .grid((t as u32, (HIDDEN / combine_ch()) as u32, 1))
            .execute(ctx)
    }
    .map_err(kerr("moe_combine_padded"))?;
    Ok(())
}

/// Routed experts on the per-assignment GEMVs: `sc.expert_out` rows `< 8t`.
pub fn experts_gemv(ctx: &ExecutionContext, ex: &Nvfp4Experts, m: &Tensor<f16>, t: usize, sc: &MoeScratch) -> Result<()> {
    let g = gemv_tiles();
    let n_assign = (t * TOP_K) as u32;
    let up_rows = 2 * MOE_INTER / g.up_br;
    unsafe {
        q4pdl!(moe_up_gemv(
            &*sc.act,
            m,
            &*sc.topk_idx,
            &*ex.w13,
            &*ex.s13,
            &*ex.g13,
            up_rows as i32,
            (HIDDEN / g.up_bk) as i32,
        )
        .generics(gnr(&[g.up_br, g.up_br / 2, g.up_bk, g.up_bk / 2, g.up_bk / 16, g.latency]))
        .grid((n_assign, up_rows as u32, 1)))
        .execute(ctx)
    }
    .map_err(kerr("moe_up_gemv"))?;
    let down_rows = HIDDEN / g.down_br;
    unsafe {
        q4pdl!(moe_down_gemv(
            &*sc.expert_out,
            &*sc.act,
            &*sc.topk_idx,
            &*ex.w2,
            &*ex.s2,
            &*ex.g2,
            down_rows as i32,
            (MOE_INTER / g.down_bk) as i32,
        )
        .generics(gnr(&[g.down_br, g.down_bk, g.down_bk / 2, g.down_bk / 16, g.latency]))
        .grid((n_assign, down_rows as u32, 1)))
        .execute(ctx)
    }
    .map_err(kerr("moe_down_gemv"))?;
    Ok(())
}

/// Routed experts on the block-scaled FP4 tensor cores, plan built on the
/// device (no host sync): `sc.pad_out` rows `sc.pos[..t]`.
/// Prefill experts as W4A16 (PLAN_NEXT §P.2 (b)), the default grouped path
/// of `MoePath::Auto`: NVFP4 weights dequantized to f16 in-tile, f16
/// activations gathered by row, f16 tensor cores, f32 accumulate. GEMV-level
/// numerics (NUMERICS.md §4) at ~2x the W4A4 MoE time. `GROUT_QWEN4_MOE_W4A4=1`
/// (or `GROUT_QWEN4_MOE_W4A16=0`) selects the faster two-term FP4 W4A4 path.
pub fn w4a16_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let w4a4 = std::env::var("GROUT_QWEN4_MOE_W4A4").is_ok_and(|v| v == "1");
        let off = std::env::var("GROUT_QWEN4_MOE_W4A16").is_ok_and(|v| v == "0");
        !(w4a4 || off)
    })
}

/// W4A16 tile shapes (`GROUT_QWEN4_MOE_W4A16_{UP,DOWN}_{BR,BK}`); best of
/// a sweep at pp2048: up 256 x 128, down 128 x 128.
fn w4a16_tiles() -> (usize, usize, usize, usize) {
    static T: OnceLock<(usize, usize, usize, usize)> = OnceLock::new();
    *T.get_or_init(|| {
        (
            env_usize("GROUT_QWEN4_MOE_W4A16_UP_BR", 256),
            env_usize("GROUT_QWEN4_MOE_W4A16_UP_BK", 128),
            env_usize("GROUT_QWEN4_MOE_W4A16_DOWN_BR", 128),
            env_usize("GROUT_QWEN4_MOE_W4A16_DOWN_BK", 128),
        )
    })
}

/// Grouped experts on the W4A16 kernels: count / plan as `experts_grouped`,
/// then `moe_rowmap`, `moe_up_w4a16` (into `sc.act`), `moe_down_w4a16`
/// (into `sc.expert_out` rows `8t + k`, for `combine`).
pub fn experts_w4a16(ctx: &ExecutionContext, ex: &Nvfp4Experts, m: &Tensor<f16>, t: usize, sc: &MoeScratch) -> Result<()> {
    let tg = MOE_TG;
    let tiles = max_tiles(t);
    let (ubr, ubk, dbr, dbk) = w4a16_tiles();
    let up_rows = 2 * MOE_INTER / ubr;
    let down_rows = HIDDEN / dbr;
    let stream = ctx.get_cuda_stream();
    // Dequant variant (`GROUT_QWEN4_MOE_W4A16_DQ`): 0 E2M1 -> f32 -> f16,
    // 1 (default) E2M1 -> f16, 2 bit trick on the packed bytes; all exact
    // (pp2048 12.19K / 12.37K / 11.58K t/s at 128x64 tiles).
    let dq = env_usize("GROUT_QWEN4_MOE_W4A16_DQ", 1);
    // SAFETY: byte views of the packed weights, which `ex` keeps alive.
    let (w13b, w2b) = unsafe { (byte_view(&ex.w13), byte_view(&ex.w2)) };
    unsafe {
        cutile::cuda_core::memset_d8_async(dptr(&sc.counts), 0, nbytes::<i32>(NUM_EXPERTS), stream)
            .map_err(|e| anyhow!("memset failed: {e:?}"))?;
        cutile::cuda_core::memset_d8_async(dptr(&sc.rowmap), 0xff, nbytes::<i32>(tiles * tg), stream)
            .map_err(|e| anyhow!("memset failed: {e:?}"))?;
        moe_count(&*sc.rank, &*sc.counts, &*sc.topk_idx).grid((t as u32, 1, 1)).execute(ctx)
    }
    .map_err(kerr("moe_count"))?;
    unsafe { moe_plan(&*sc.plan, &*sc.counts).generics(gnr(&[tg])).grid((1, 1, 1)).execute(ctx) }
        .map_err(kerr("moe_plan"))?;
    unsafe {
        moe_rowmap(&*sc.rowmap, &*sc.pos, &*sc.topk_idx, &*sc.rank, &*sc.plan)
            .generics(gnr(&[tg]))
            .grid((t as u32, 1, 1))
            .execute(ctx)
    }
    .map_err(kerr("moe_rowmap"))?;
    unsafe {
        moe_up_w4a16(&*sc.act, m, &*sc.rowmap, &*sc.plan, &*ex.w13, &*w13b, &*ex.s13, &*ex.g13, up_rows as i32, (HIDDEN / ubk) as i32)
            .generics(gnr(&[ubr, ubr / 2, ubk, ubk / 2, ubk / 16, tg, dq]))
            .grid((tiles as u32, up_rows as u32, 1))
            .execute(ctx)
    }
    .map_err(kerr("moe_up_w4a16"))?;
    unsafe {
        moe_down_w4a16(
            &*sc.expert_out,
            &*sc.act,
            &*sc.rowmap,
            &*sc.plan,
            &*ex.w2,
            &*w2b,
            &*ex.s2,
            &*ex.g2,
            down_rows as i32,
            (MOE_INTER / dbk) as i32,
        )
        .generics(gnr(&[dbr, dbk, dbk / 2, dbk / 16, tg, dq]))
        .grid((tiles as u32, down_rows as u32, 1))
        .execute(ctx)
    }
    .map_err(kerr("moe_down_w4a16"))?;
    Ok(())
}

pub fn experts_grouped(
    ctx: &ExecutionContext,
    ex: &Nvfp4Experts,
    m: &Tensor<f16>,
    t: usize,
    sc: &MoeScratch,
) -> Result<()> {
    let tg = MOE_TG;
    let tiles = max_tiles(t);
    let (br, bk) = (GROUPED_BR, GROUPED_BK);
    let up_rows = 2 * MOE_INTER / br;
    let down_rows = HIDDEN / br;
    let m_rows = m.shape()[0] as usize;
    let m3 = m.view(&[m_rows, HIDDEN / 128, 128]).map_err(|e| anyhow!("view of m: {e:?}"))?;
    let (u, d) = (&sc.up, &sc.down);
    unsafe {
        cutile::cuda_core::memset_d8_async(dptr(&sc.counts), 0, nbytes::<i32>(NUM_EXPERTS), ctx.get_cuda_stream())
            .map_err(|e| anyhow!("memset failed: {e:?}"))?;
        moe_count(&*sc.rank, &*sc.counts, &*sc.topk_idx).grid((t as u32, 1, 1)).execute(ctx)
    }
    .map_err(kerr("moe_count"))?;
    unsafe { moe_plan(&*sc.plan, &*sc.counts).generics(gnr(&[tg])).grid((1, 1, 1)).execute(ctx) }
        .map_err(kerr("moe_plan"))?;
    let nb_h = HIDDEN / 128;
    unsafe {
        moe_pack_fp4(
            &*u.a1_3,
            &*u.s1_3,
            &*u.a2_3,
            &*u.s2_3,
            &*u.gs,
            &*sc.pos,
            &m3,
            &*sc.topk_idx,
            &*sc.rank,
            &*sc.plan,
            nb_h as i32,
        )
        .generics(gnr(&[tg, nb_h, 8 * nb_h]))
        .grid((t as u32, 1, 1))
        .execute(ctx)
    }
    .map_err(kerr("moe_pack_fp4"))?;
    unsafe {
        moe_up_fp4(
            &*sc.act,
            &*u.a1,
            &*u.s1,
            &*u.a2,
            &*u.s2,
            &*u.gs,
            &*sc.plan,
            &*ex.w13,
            &*ex.s13,
            &*ex.g13,
            up_rows as i32,
            (HIDDEN / bk) as i32,
        )
        .generics(gnr(&[br, br / 2, bk, bk / 2, bk / 16, tg]))
        .grid((tiles as u32, up_rows as u32, 1))
        .execute(ctx)
    }
    .map_err(kerr("moe_up_fp4"))?;
    unsafe {
        moe_quant_fp4_rb(
            &*d.a1_3,
            &*d.s1_3,
            &*d.a2_3,
            &*d.s2_3,
            &*d.gs,
            &*sc.act3,
            &*sc.plan,
            (MOE_INTER / 128) as i32,
        )
        .generics(gnr(&[tg, QUANT_RB, 8 * QUANT_RB]))
        .grid(((tiles * tg / QUANT_RB) as u32, 1, 1))
        .execute(ctx)
    }
    .map_err(kerr("moe_quant_fp4_rb"))?;
    unsafe {
        moe_down_fp4(
            &*sc.pad_out,
            &*d.a1,
            &*d.s1,
            &*d.a2,
            &*d.s2,
            &*d.gs,
            &*sc.plan,
            &*ex.w2,
            &*ex.s2,
            &*ex.g2,
            down_rows as i32,
            (MOE_INTER / bk) as i32,
        )
        .generics(gnr(&[br, bk, bk / 2, bk / 16, tg]))
        .grid((tiles as u32, down_rows as u32, 1))
        .execute(ctx)
    }
    .map_err(kerr("moe_down_fp4"))?;
    Ok(())
}
