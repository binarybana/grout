//! Hyper-connections (`Qwen4MoeTextGatedResidual`, RESEARCH §5.3). Owner:
//! workstream D.
//!
//! `hc_pre`: `xn = grouped_rmsnorm(X, norm)` (4 × 2048) → f16; one Q8_0
//! GEMV/GEMM with `down_inject`; `lo = silu(d[:256] / 4)` → f16 and
//! `inj = 2σ(d[256..260] / 4)`; `g = σ(up · lo)`; `m = mean_s g_s · xn_s` → f16.
//! The final mixer is the same with `inj = None`. `hc_inject`: the per-stream
//! scaled add-back onto the un-normed residual.

use super::config::{HC_DI_ROWS, HC_RANK, RESID};
use super::weights::HcWeights;
use super::{Alloc, D, nbytes};
use crate::qwen4_todo;
use anyhow::Result;
use cutile::core::f16;
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::Stream;
use cutile::tensor::Tensor;
use std::sync::Arc;

/// Per-call scratch, shared by all 81 mixers. Fields are D's to change;
/// keep `new` / `bytes`.
pub struct HcScratch {
    /// Normed streams `[t_max, RESID]` f16.
    pub xn: D<f16>,
    /// `down_inject` output `[t_max, HC_DI_ROWS]` f32.
    pub d: D<f32>,
    /// `silu(d / 4)` `[t_max, HC_RANK]` f16.
    pub lo: D<f16>,
    /// `up` output `[t_max, RESID]` f32 (pre-sigmoid gates).
    pub g: D<f32>,
}

impl HcScratch {
    pub fn new(stream: &Arc<Stream>, t_max: usize, max_seq: usize) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let s = Self {
            xn: a.zeros(&[t_max, RESID])?,
            d: a.zeros(&[t_max, HC_DI_ROWS])?,
            lo: a.zeros(&[t_max, HC_RANK])?,
            g: a.zeros(&[t_max, RESID])?,
        };
        debug_assert_eq!(a.bytes, Self::bytes(t_max, max_seq));
        Ok(s)
    }

    pub fn bytes(t_max: usize, _max_seq: usize) -> usize {
        nbytes::<f16>(t_max * RESID)
            + nbytes::<f32>(t_max * HC_DI_ROWS)
            + nbytes::<f16>(t_max * HC_RANK)
            + nbytes::<f32>(t_max * RESID)
    }
}

/// Mixer: `x` `[>= t, RESID]` f32 → `m` `[>= t, HIDDEN]` f16 and, unless
/// this is the final mixer (`inj = None`), `inj` `[>= t, HC]` f32.
pub fn hc_pre(
    ctx: &ExecutionContext,
    w: &HcWeights,
    x: &Tensor<f32>,
    t: usize,
    sc: &HcScratch,
    m: &Tensor<f16>,
    inj: Option<&Tensor<f32>>,
) -> Result<()> {
    let _ = (ctx, w, x, t, sc, m, inj);
    qwen4_todo!("hc::hc_pre (D)")
}

/// `x_out[r, s, :] = x_in[r, s, :] + inj[r, s] * y[r, :]` for `r < t`
/// (`x_in`, `x_out` `[>= t, RESID]` f32, distinct buffers).
pub fn hc_inject(
    ctx: &ExecutionContext,
    x_in: &Tensor<f32>,
    x_out: &Tensor<f32>,
    inj: &Tensor<f32>,
    y: &Tensor<f32>,
    t: usize,
) -> Result<()> {
    let _ = (ctx, x_in, x_out, inj, y, t);
    qwen4_todo!("hc::hc_inject (D)")
}
