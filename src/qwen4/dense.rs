//! Dense projections, f32 out. Owner: workstream E (P0/P1).
//!
//! `linear_q8` dispatch (Inkling's `dense()` without SIMT/PDL): `t == 1` →
//! `gemv_q8`; `t <= 16` → `gemm_q8_rows` (whole 8/16-row tiles); else
//! `q8_dequant` into a dequant scratch → cuBLAS f32-acc
//! (`cublas::gemm_f16_f32out_raw`). `linear_f16`: cuBLAS (or a GEMV kernel
//! at `t == 1`) on an f16 weight.
//!
//! Contract for callers: `x` rows `0..t` are read (`[>= t, K]` f16); `out`
//! rows `0..t` are written (`[>= t, rows]` f32) and, for `1 < t <= 16`,
//! rows up to `t.next_multiple_of(16)` may receive junk, so `out` must have
//! at least that many rows (every `t_max`-row scratch does).
//!
//! The dequant scratch (`DEQUANT_ELEMS` f16, the largest prefill Q8_0
//! weight) is owned here, per (device, stream) like `cublas`'s handles, and
//! allocated on first use; the engine's fit check counts `scratch_bytes()`.

use super::Q8Weight;
use super::config::{GDN_PROJ_ROWS, HIDDEN};
use crate::qwen4_todo;
use anyhow::Result;
use cutile::core::f16;
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::tensor::Tensor;

/// Generic Inkling kernels this module dispatches to (made `pub(crate)` in
/// P0; do not edit them, copy into a Qwen4 module if they need changes).
#[allow(unused_imports)]
use crate::inkling::kernels::{gemm_q8_rows, gemv_q8, q8_dequant};

/// Largest Q8_0 weight dequantized for prefill: the fused GDN projection.
pub const DEQUANT_ELEMS: usize = GDN_PROJ_ROWS * HIDDEN;

/// Device bytes this module allocates on its own (the dequant scratch).
pub fn scratch_bytes() -> usize {
    DEQUANT_ELEMS * size_of::<f16>()
}

/// `out[r, :] = w · x[r, :]` for `r < t` (Q8_0 weight `[rows, cols]`).
pub fn linear_q8(ctx: &ExecutionContext, w: &Q8Weight, x: &Tensor<f16>, t: usize, out: &Tensor<f32>) -> Result<()> {
    let _ = (ctx, w, x, t, out);
    qwen4_todo!("dense::linear_q8 (E)")
}

/// `out[r, :] = w · x[r, :]` for `r < t` (f16 weight `[rows, K]`).
pub fn linear_f16(
    ctx: &ExecutionContext,
    w: &Tensor<f16>,
    rows: usize,
    x: &Tensor<f16>,
    t: usize,
    out: &Tensor<f32>,
) -> Result<()> {
    let _ = (ctx, w, rows, x, t, out);
    qwen4_todo!("dense::linear_f16 (E)")
}
