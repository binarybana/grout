//! MoE (RESEARCH §5.7): softmax over 256 routed experts (fp32), top-8,
//! renormalized; plain SwiGLU NVFP4 experts; plus a shared expert gated by
//! `σ(shared_expert_gate · m)`. `y = Σ w_i expert_i(m) + shared`. Owner:
//! workstream C (copy and generalize Inkling's kernels; don't edit them).
//!
//! Router GEMV (`dense::linear_f16`, 264 rows) → `route_softmax_top8` →
//! decode: per-assignment NVFP4 up GEMV (`g13[e, row & 1]`) + SwiGLU, then
//! down GEMV; prefill later: grouped FP4 tensor-core path (`moe_count/plan`,
//! `quantize_rows_fp4`, `moe_up/down_fp4`, TG = 64). Shared expert via
//! `dense::linear_q8`; `combine`.

use super::config::{HIDDEN, MOE_INTER, ROUTER_ROWS, SHARED_INTER, TOP_K};
use super::weights::MoeWeights;
use super::{Alloc, D, nbytes};
use crate::qwen4_todo;
use anyhow::Result;
use cutile::core::f16;
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::Stream;
use cutile::tensor::Tensor;
use std::sync::Arc;

/// Per-call scratch shared by the 40 MoE layers. Fields are C's to change;
/// keep `new` / `bytes`.
pub struct MoeScratch {
    /// Router logits `[t_max, ROUTER_ROWS]` f32 (col 256 = shared gate).
    pub logits: D<f32>,
    /// Top-8 expert ids `[t_max, TOP_K]` i32 and renormalized weights f32.
    pub topk_idx: D<i32>,
    pub topk_w: D<f32>,
    /// SwiGLU activations `[t_max * TOP_K, MOE_INTER]` f16.
    pub act: D<f16>,
    /// Per-assignment expert outputs `[t_max * TOP_K, HIDDEN]` f32.
    pub expert_out: D<f32>,
    /// Shared expert: gate|up `[t_max, 2 * SHARED_INTER]` f32, activation
    /// `[t_max, SHARED_INTER]` f16, output `[t_max, HIDDEN]` f32.
    pub sh_gu: D<f32>,
    pub sh_act: D<f16>,
    pub sh_out: D<f32>,
}

impl MoeScratch {
    pub fn new(stream: &Arc<Stream>, t_max: usize, max_seq: usize) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let s = Self {
            logits: a.zeros(&[t_max, ROUTER_ROWS])?,
            topk_idx: a.zeros(&[t_max, TOP_K])?,
            topk_w: a.zeros(&[t_max, TOP_K])?,
            act: a.zeros(&[t_max * TOP_K, MOE_INTER])?,
            expert_out: a.zeros(&[t_max * TOP_K, HIDDEN])?,
            sh_gu: a.zeros(&[t_max, 2 * SHARED_INTER])?,
            sh_act: a.zeros(&[t_max, SHARED_INTER])?,
            sh_out: a.zeros(&[t_max, HIDDEN])?,
        };
        debug_assert_eq!(a.bytes, Self::bytes(t_max, max_seq));
        Ok(s)
    }

    pub fn bytes(t_max: usize, _max_seq: usize) -> usize {
        nbytes::<f32>(t_max * (ROUTER_ROWS + TOP_K + TOP_K * HIDDEN + 2 * SHARED_INTER + HIDDEN))
            + nbytes::<i32>(t_max * TOP_K)
            + nbytes::<f16>(t_max * (TOP_K * MOE_INTER + SHARED_INTER))
    }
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
    let _ = (ctx, w, m, t, sc, y);
    qwen4_todo!("moe::moe_block (C)")
}
