//! Multi-row (speculative verify) dispatch, PLAN_NEXT §S.3: the call sites
//! of the ring verify forward (`engine_spec.rs`, `engine::run_layers` in
//! ring mode) for chunks of `t` rows, `1 <= t <= VERIFY_ROWS_MAX` (MTP: `t =
//! k + 1 <= 4`; the ring kernels allow up to 16 for n-gram rounds), each with
//! the contract of the generic function it wraps (named in each doc). Rows
//! `>= t` of every output may receive junk.
//!
//! M2's verify kernels (`simt_verify`, `GROUT_QWEN4_SIMT_VERIFY`, default
//! `all` with the cuda-oxide PTX) dispatch inside the generic functions
//! (`dense::linear_q8`, `hc::hc_pre`, `moe::moe_block`) for 2..=16 rows, so
//! these wrappers reach them unchanged. Spec-specific pieces call M2's
//! kernels directly: the ring GDN / QSA arms inject with
//! `simt_verify::linear_q8_inject_rows` when `inject` is on, and the verify
//! head / selection (`engine_spec::verify_body`) is `lm_head_rows` at row
//! stride `VOCAB_PAD` + `sample_rows::RowsSampler` (same contract as
//! [`sample_rows`] here, which is the generic per-row fallback).
//!
//! - `linear_q8` / `linear_f16`: dense projections of the trunk layers (GDN
//!   proj / out_proj, QSA proj / indexer / o_proj, shared expert, router,
//!   PLE key / value) at `t` rows (`dense::linear_q8` / `linear_f16`).
//! - `moe_block`: the routed + shared MoE block (`moe::moe_block`).
//! - `qsa_attend`: selection + attention of a ring verify chunk after
//!   `qsa_prep` / `qsa_pool_ring` (`qsa_select` + `qsa_attend_launch`,
//!   sparse path).
//! - `lm_head`: the `[VOCAB, HIDDEN]` Q8_0 lm_head at `t` rows into row
//!   stride `VOCAB` (`dense::linear_q8`).
//! - `sample_rows`: next-token selection for each verify row (see
//!   [`RowSample`] for the exact contract: noise position, presence).

use super::Q8Weight;
use super::dense;
use super::moe::{self, DenseOps, MoePath, MoeScratch};
use super::qsa::{QsaCache, QsaScratch, qsa_attend_launch, qsa_select};
use super::sample::{Sampler, VOCAB_PAD};
use super::weights::MoeWeights;
use anyhow::Result;
use cutile::core::f16;
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::tensor::Tensor;

/// Most rows of a verify chunk the spec loop issues (MTP depth 3 + 1).
pub const VERIFY_ROWS_MAX: usize = 4;

/// `dense::linear_q8` at verify rows.
pub fn linear_q8(ctx: &ExecutionContext, w: &Q8Weight, x: &Tensor<f16>, t: usize, out: &Tensor<f32>) -> Result<()> {
    dense::linear_q8(ctx, w, x, t, out)
}

/// `dense::linear_f16` at verify rows.
pub fn linear_f16(ctx: &ExecutionContext, w: &Tensor<f16>, rows: usize, x: &Tensor<f16>, t: usize, out: &Tensor<f32>) -> Result<()> {
    dense::linear_f16(ctx, w, rows, x, t, out)
}

/// `DenseOps` over this module (the MoE block's router and shared expert).
pub struct VerifyDense;

impl DenseOps for VerifyDense {
    fn linear_q8(&self, ctx: &ExecutionContext, w: &Q8Weight, x: &Tensor<f16>, t: usize, out: &Tensor<f32>) -> Result<()> {
        linear_q8(ctx, w, x, t, out)
    }
    fn linear_f16(&self, ctx: &ExecutionContext, w: &Tensor<f16>, rows: usize, x: &Tensor<f16>, t: usize, out: &Tensor<f32>) -> Result<()> {
        linear_f16(ctx, w, rows, x, t, out)
    }
}

/// `moe::moe_block` at verify rows.
pub fn moe_block(ctx: &ExecutionContext, w: &MoeWeights, m: &Tensor<f16>, t: usize, sc: &MoeScratch, y: &Tensor<f32>) -> Result<()> {
    moe::moe_block_with(&VerifyDense, ctx, w, m, t, sc, y, MoePath::Auto)
}

/// Selection + attention of a ring verify chunk (`qsa::qsa_core_ring`,
/// after `qsa_prep` and `qsa_pool_ring`): `sc.o16` rows `< t`.
pub fn qsa_attend(ctx: &ExecutionContext, sp: &Tensor<i32>, pos0: usize, t: usize, cache: &QsaCache, sc: &QsaScratch) -> Result<()> {
    qsa_select(ctx, sp, pos0, t, cache, sc)?;
    qsa_attend_launch(ctx, sp, pos0, t, cache, sc, false)
}

/// The lm_head at `t` verify rows: `out` `[>= 16, VOCAB]` f32 (row stride
/// `VOCAB`; rows `t..16` may receive junk).
pub fn lm_head(ctx: &ExecutionContext, w: &Q8Weight, m: &Tensor<f16>, t: usize, out: &Tensor<f32>) -> Result<()> {
    dense::linear_q8(ctx, w, m, t, out)
}

/// Inputs of [`sample_rows`].
///
/// Row `i` (`i < t`) holds the logits after verify token `i` (position
/// `pos0 + i`) and selects the token at position `pos0 + i + 1`, exactly as
/// plain decoding would after that prefix:
/// - parameters from `vsp` row `i` (`[t, SP_WORDS]`; `count = pos0 + i + 1`
///   keys the Gumbel noise, the sampling words are the engine's);
/// - presence penalty (when on) over `pres` = the reply's presence map
///   (a scratch copy the caller made for this verify) plus the drafts of
///   rows `1..=i`. The reference implementation gets that for free by
///   sampling rows in order and letting each row's pick land in `pres`:
///   row `i + 1` only matters if row `i` picked draft `i + 1`.
/// - the pick goes to `out[i]` (device) and `host_out[i]` (mapped pinned
///   words). Nothing else is written (the real presence map is the
///   commit's).
pub struct RowSample<'a> {
    /// Row `i`'s logits start at element `i * stride` (`[VOCAB_PAD]` read;
    /// past `VOCAB` masked).
    pub logits: &'a Tensor<f32>,
    pub stride: usize,
    pub vsp: &'a Tensor<i32>,
    pub pres: &'a Tensor<i8>,
    pub out: &'a Tensor<i32>,
    pub host_out: &'a Tensor<i32>,
}

/// Device selection for `t` verify rows ([`RowSample`]).
pub fn sample_rows(ctx: &ExecutionContext, sampler: &Sampler, rs: &RowSample, t: usize) -> Result<()> {
    for i in 0..t {
        // SAFETY: views inside the caller's buffers (logits holds `t - 1`
        // strides + VOCAB_PAD values; vsp `t` rows; out / host_out `t`
        // words), used by launches the caller keeps them alive for.
        let (lg, sp, o, h) = unsafe {
            (
                view1(rs.logits, i * rs.stride, VOCAB_PAD),
                view1(rs.vsp, i * super::SP_WORDS, super::SP_WORDS),
                view1(rs.out, i, 1),
                view1(rs.host_out, i, 1),
            )
        };
        sampler.launch_with(ctx, &lg, &sp, &o, &h, rs.pres)?;
    }
    Ok(())
}

/// `[n]` view of `t` from element `off`.
///
/// SAFETY: `off + n` elements must lie inside `t`; the view must not outlive it.
pub unsafe fn view1<T: cutile::DType>(t: &Tensor<T>, off: usize, n: usize) -> Tensor<T> {
    unsafe {
        Tensor::borrow_raw_parts(super::dptr(t) + (off * size_of::<T>()) as u64, t.context().clone(), vec![n as i32], vec![1])
    }
}
