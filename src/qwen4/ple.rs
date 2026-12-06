//! PLE block at layer 1 (`Qwen4MoeTextPLELayer`, RESEARCH §5.6), applied to
//! the residual before layer 1's attention mixer. Owner: workstream D.
//!
//! `emb = fp8 × scale` → f16 `[T, 2048]`; `key = grouped_norm(key_proj(emb))`,
//! `val = value_proj(emb)` (via `dense::linear_f16`); `qry =
//! grouped_norm(X)`; `s = Σ key·qry / √2048` per stream, `s = sign(s) ·
//! √max(|s|, 1e-6)`; `gv = σ(s) · val`; `gvn = grouped_norm(gv)`;
//! `X_out = X_in + gv + silu(conv_dil3(gvn))` with a 9-row history.

use super::config::{HC, PLE_CONV, PLE_DIL, PLE_DIM, RESID};
use super::weights::PleWeights;
use super::{Alloc, D, nbytes};
use crate::qwen4_todo;
use anyhow::Result;
use cutile::core::f16;
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::Stream;
use cutile::tensor::Tensor;
use std::sync::Arc;

/// Rows of conv history: `(PLE_CONV - 1) * PLE_DIL` = 9.
pub const PLE_HIST: usize = (PLE_CONV - 1) * PLE_DIL;

/// Conv history, oldest first: `hist[cur]` `[PLE_HIST, RESID]` f32 holds
/// `gvn[t-9..t-1]` before the chunk; the block writes `hist[cur ^ 1]` and
/// flips `cur`. Zero at sequence start.
pub struct PleState {
    pub hist: [D<f32>; 2],
    pub cur: usize,
}

impl PleState {
    pub fn new(stream: &Arc<Stream>) -> Result<Self> {
        Ok(Self { hist: Alloc::new(stream).pair(&[PLE_HIST, RESID])?, cur: 0 })
    }

    pub fn bytes() -> usize {
        2 * nbytes::<f32>(PLE_HIST * RESID)
    }

    pub fn reset(&mut self, stream: &Arc<Stream>) -> Result<()> {
        self.cur = 0;
        self.hist.iter().try_for_each(|h| super::zero(stream, h))
    }
}

/// Fields are D's to change; keep `new` / `bytes`.
pub struct PleScratch {
    /// Dequantized table rows `[t_max, PLE_DIM]` f16.
    pub emb: D<f16>,
    /// `key_proj` out `[t_max, RESID]` f32.
    pub key: D<f32>,
    /// `value_proj` out `[t_max, HIDDEN]` f32.
    pub val: D<f32>,
    /// Per-stream gate scores `[t_max, HC]` f32.
    pub s: D<f32>,
    /// `gv` and `gvn` `[t_max, RESID]` f32.
    pub gv: D<f32>,
    pub gvn: D<f32>,
}

impl PleScratch {
    pub fn new(stream: &Arc<Stream>, t_max: usize, max_seq: usize) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let s = Self {
            emb: a.zeros(&[t_max, PLE_DIM])?,
            key: a.zeros(&[t_max, RESID])?,
            val: a.zeros(&[t_max, PLE_DIM])?,
            s: a.zeros(&[t_max, HC])?,
            gv: a.zeros(&[t_max, RESID])?,
            gvn: a.zeros(&[t_max, RESID])?,
        };
        debug_assert_eq!(a.bytes, Self::bytes(t_max, max_seq));
        Ok(s)
    }

    pub fn bytes(t_max: usize, _max_seq: usize) -> usize {
        nbytes::<f16>(t_max * PLE_DIM)
            + nbytes::<f32>(t_max * (3 * RESID + PLE_DIM + HC))
    }
}

/// `x_out = x_in + PLE(x_in, emb)` for rows `< t` (`[>= t, RESID]` f32,
/// distinct buffers). `emb_fp8` `[>= t, 2048]` holds the chunk's engram
/// bytes (`EngramStore::gather`), `scale` the table scale.
#[allow(clippy::too_many_arguments)]
pub fn ple_block(
    ctx: &ExecutionContext,
    w: &PleWeights,
    x_in: &Tensor<f32>,
    x_out: &Tensor<f32>,
    emb_fp8: &Tensor<u8>,
    scale: f32,
    t: usize,
    st: &mut PleState,
    sc: &PleScratch,
) -> Result<()> {
    let _ = (ctx, w, x_in, x_out, emb_fp8, scale, t, st, sc);
    qwen4_todo!("ple::ple_block (D)")
}
