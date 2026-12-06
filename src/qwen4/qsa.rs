//! Qwen Sparse Attention (RESEARCH §5.5): gated GQA (16 q / 2 kv heads ×
//! 256, partial NeoX RoPE on dims 0..64) over the tokens a 4-head MQA indexer
//! picks: top-512 complete 4-token groups by `Σ_h relu(iq·pooled_k)/√128`,
//! plus the query's own unfinished group. Owner: workstream B.
//!
//! `linear_q8(proj)`, `linear_f16(indexer)` → `qsa_prep` (q/k norm + RoPE,
//! K/V write at `pos`, iq norm + RoPE, raw ik → tail, pooled key = rope(norm(
//! mean of 4 raw ik)) at the group's first position for every group the
//! chunk completes) → `qsa_scores` (groups `g < ⌊count_t/4⌋`, else −inf) →
//! `qsa_topk` (512 per row, ascending group ids; all groups when ≤ 512) →
//! `qsa_attend` (scale 1/16, online softmax, × σ(gate) → f16 `[T, 4096]`) →
//! `linear_q8(o_proj)`. Up to 512 complete groups (≤ 2051 tokens) this is
//! plain causal attention. A query that closes its group gets no tail and
//! competes for its own group (reference behaviour; RESEARCH §12.3).

use super::config::{HEAD_DIM, IDX_DIM, IDX_HEADS, IDX_PROJ_ROWS, IDX_RATIO, IDX_TOPK, NUM_HEADS, NUM_KV_HEADS, QSA_PROJ_ROWS, ROPE_DIM, rope_inv_freq};
use super::weights::QsaWeights;
use super::{Alloc, D, nbytes};
use crate::qwen4_todo;
use anyhow::Result;
use cutile::core::f16;
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::Stream;
use cutile::tensor::Tensor;
use std::sync::Arc;

/// One QSA layer's cache for positions `0..len` (`len == pos0` before a
/// chunk; the block sets `len = pos0 + t`). Sparsity is in compute only:
/// every position's K/V is kept.
pub struct QsaCache {
    /// Post-norm, post-RoPE keys `[NUM_KV_HEADS, max_seq, HEAD_DIM]` f16.
    pub k: D<f16>,
    /// Values `[NUM_KV_HEADS, max_seq, HEAD_DIM]` f16.
    pub v: D<f16>,
    /// Pooled indexer keys `[max_seq / 4, IDX_DIM]` f16, normed + roped at
    /// the group's first position; valid for groups `< len / 4`.
    pub pooled: D<f16>,
    /// Raw indexer keys of the unfinished group (`len % 4` rows valid)
    /// `[IDX_RATIO, IDX_DIM]` f32, ping-ponged (read `cur`, write `cur ^ 1`).
    pub ik_tail: [D<f32>; 2],
    pub cur: usize,
    pub len: usize,
}

impl QsaCache {
    pub fn new(stream: &Arc<Stream>, max_seq: usize) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let s = Self {
            k: a.zeros(&[NUM_KV_HEADS, max_seq, HEAD_DIM])?,
            v: a.zeros(&[NUM_KV_HEADS, max_seq, HEAD_DIM])?,
            pooled: a.zeros(&[max_seq.div_ceil(IDX_RATIO), IDX_DIM])?,
            ik_tail: a.pair(&[IDX_RATIO, IDX_DIM])?,
            cur: 0,
            len: 0,
        };
        debug_assert_eq!(a.bytes, Self::bytes(max_seq));
        Ok(s)
    }

    pub fn bytes(max_seq: usize) -> usize {
        nbytes::<f16>(2 * NUM_KV_HEADS * max_seq * HEAD_DIM + max_seq.div_ceil(IDX_RATIO) * IDX_DIM)
            + 2 * nbytes::<f32>(IDX_RATIO * IDX_DIM)
    }

    /// Empties the cache (stale rows are never read past `len`).
    pub fn reset(&mut self) {
        self.cur = 0;
        self.len = 0;
    }
}

/// Per-call scratch shared by the 10 QSA layers. Fields are B's to change;
/// keep `new` / `bytes`.
pub struct QsaScratch {
    /// Fused projection out `[t_max, QSA_PROJ_ROWS]` f32.
    pub proj: D<f32>,
    /// Indexer projection out `[t_max, IDX_PROJ_ROWS]` f32.
    pub idx: D<f32>,
    /// Normed + roped queries `[t_max, NUM_HEADS * HEAD_DIM]` f16.
    pub q: D<f16>,
    /// Normed + roped indexer queries `[t_max, IDX_HEADS * IDX_DIM]` f16.
    pub iq: D<f16>,
    /// Group scores `[t_max, max_seq / 4]` f32.
    pub scores: D<f32>,
    /// Selected group ids `[t_max, IDX_TOPK]` i32 (ascending; −1 pads).
    pub sel: D<i32>,
    /// Gated attention output `[t_max, NUM_HEADS * HEAD_DIM]` f16.
    pub o16: D<f16>,
    /// RoPE inverse frequencies `[ROPE_DIM / 2]` f32 (`config::rope_inv_freq`).
    pub inv_freq: D<f32>,
}

impl QsaScratch {
    pub fn new(stream: &Arc<Stream>, t_max: usize, max_seq: usize) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let s = Self {
            proj: a.zeros(&[t_max, QSA_PROJ_ROWS])?,
            idx: a.zeros(&[t_max, IDX_PROJ_ROWS])?,
            q: a.zeros(&[t_max, NUM_HEADS * HEAD_DIM])?,
            iq: a.zeros(&[t_max, IDX_HEADS * IDX_DIM])?,
            scores: a.zeros(&[t_max, max_seq.div_ceil(IDX_RATIO)])?,
            sel: a.zeros(&[t_max, IDX_TOPK])?,
            o16: a.zeros(&[t_max, NUM_HEADS * HEAD_DIM])?,
            inv_freq: a.upload(rope_inv_freq().to_vec(), &[ROPE_DIM / 2])?,
        };
        debug_assert_eq!(a.bytes, Self::bytes(t_max, max_seq));
        Ok(s)
    }

    pub fn bytes(t_max: usize, max_seq: usize) -> usize {
        nbytes::<f32>(t_max * (QSA_PROJ_ROWS + IDX_PROJ_ROWS + max_seq.div_ceil(IDX_RATIO)) + ROPE_DIM / 2)
            + nbytes::<f16>(t_max * (2 * NUM_HEADS * HEAD_DIM + IDX_HEADS * IDX_DIM))
            + nbytes::<i32>(t_max * IDX_TOPK)
    }
}

/// `y = QSA(m)` for positions `pos0..pos0 + t` (`cache.len == pos0`): `m`
/// `[>= t, HIDDEN]` f16, `y` `[>= t, HIDDEN]` f32.
#[allow(clippy::too_many_arguments)]
pub fn qsa_block(
    ctx: &ExecutionContext,
    w: &QsaWeights,
    m: &Tensor<f16>,
    pos0: usize,
    t: usize,
    cache: &mut QsaCache,
    sc: &QsaScratch,
    y: &Tensor<f32>,
) -> Result<()> {
    let _ = (ctx, w, m, pos0, t, cache, sc, y);
    qwen4_todo!("qsa::qsa_block (B)")
}
