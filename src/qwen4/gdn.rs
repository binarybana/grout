//! Gated DeltaNet block (Qwen3.5 GDN with a sigmoid output gate, RESEARCH
//! §5.4). Owner: workstream A.
//!
//! `linear_q8(proj)` → `gdn_prep` (causal conv k=4 + silu over the 8192 qkv
//! channels, l2norm(eps 1e-6)·128^-0.5 on q, l2norm on k, `beta = σ(b)`,
//! `g = −exp(A_log)·softplus(a + dt_bias)`, next conv state) → `gdn_scan`
//! (in-kernel loop over t; v-head j uses qk head j/2; fp32 state) →
//! `gdn_out` (`w · rms(o) · σ(z)` → f16 `[T, 4096]`) → `linear_q8(out_proj)`.

use super::config::{GDN_CONV, GDN_DK, GDN_DV, GDN_PROJ_ROWS, GDN_QKV, GDN_V_HEADS, GDN_Z};
use super::weights::GdnWeights;
use super::{Alloc, D, nbytes};
use crate::qwen4_todo;
use anyhow::Result;
use cutile::core::f16;
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::Stream;
use cutile::tensor::Tensor;
use std::sync::Arc;

/// One GDN layer's recurrent state, ping-ponged (read `cur`, write
/// `cur ^ 1`, flip on success). Zero at sequence start.
pub struct GdnState {
    /// `[GDN_V_HEADS, GDN_DK, GDN_DV]` f32 (`S[h][k][v]`).
    pub s: [D<f32>; 2],
    /// Conv history, oldest first: `[GDN_CONV - 1, GDN_QKV]` f32 = pre-conv
    /// qkv of `x[t-3..t-1]`.
    pub conv: [D<f32>; 2],
    pub cur: usize,
}

impl GdnState {
    pub fn new(stream: &Arc<Stream>) -> Result<Self> {
        let mut a = Alloc::new(stream);
        Ok(Self {
            s: a.pair(&[GDN_V_HEADS, GDN_DK, GDN_DV])?,
            conv: a.pair(&[GDN_CONV - 1, GDN_QKV])?,
            cur: 0,
        })
    }

    pub fn bytes() -> usize {
        2 * nbytes::<f32>(GDN_V_HEADS * GDN_DK * GDN_DV + (GDN_CONV - 1) * GDN_QKV)
    }

    pub fn reset(&mut self, stream: &Arc<Stream>) -> Result<()> {
        self.cur = 0;
        self.s.iter().chain(&self.conv).try_for_each(|b| super::zero(stream, b))
    }
}

/// Per-call scratch shared by the 30 GDN layers. Fields are A's to change;
/// keep `new` / `bytes`.
pub struct GdnScratch {
    /// Fused projection out `[t_max, GDN_PROJ_ROWS]` f32.
    pub proj: D<f32>,
    /// Post-conv q | k | v `[t_max, GDN_QKV]` f32 (q, k normalized).
    pub qkv: D<f32>,
    /// `beta`, `g` `[t_max, GDN_V_HEADS]` f32.
    pub beta: D<f32>,
    pub g: D<f32>,
    /// Scan output `[t_max, GDN_Z]` f32, gated-normed into `o16`.
    pub o: D<f32>,
    pub o16: D<f16>,
}

impl GdnScratch {
    pub fn new(stream: &Arc<Stream>, t_max: usize, max_seq: usize) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let s = Self {
            proj: a.zeros(&[t_max, GDN_PROJ_ROWS])?,
            qkv: a.zeros(&[t_max, GDN_QKV])?,
            beta: a.zeros(&[t_max, GDN_V_HEADS])?,
            g: a.zeros(&[t_max, GDN_V_HEADS])?,
            o: a.zeros(&[t_max, GDN_Z])?,
            o16: a.zeros(&[t_max, GDN_Z])?,
        };
        debug_assert_eq!(a.bytes, Self::bytes(t_max, max_seq));
        Ok(s)
    }

    pub fn bytes(t_max: usize, _max_seq: usize) -> usize {
        nbytes::<f32>(t_max * (GDN_PROJ_ROWS + GDN_QKV + 2 * GDN_V_HEADS + GDN_Z)) + nbytes::<f16>(t_max * GDN_Z)
    }
}

/// `y = GDN(m)` for rows `< t`: `m` `[>= t, HIDDEN]` f16, `y` `[>= t,
/// HIDDEN]` f32. Advances `st` by `t` tokens.
pub fn gdn_block(
    ctx: &ExecutionContext,
    w: &GdnWeights,
    m: &Tensor<f16>,
    t: usize,
    st: &mut GdnState,
    sc: &GdnScratch,
    y: &Tensor<f32>,
) -> Result<()> {
    let _ = (ctx, w, m, t, st, sc, y);
    qwen4_todo!("gdn::gdn_block (A)")
}
