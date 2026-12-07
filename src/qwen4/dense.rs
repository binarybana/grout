//! Dense projections, f32 out. Owner: workstream E (P0/P1).
//!
//! `linear_q8` dispatch (Inkling's `dense()` without PDL): `t == 1` →
//! the SIMT GEMV (`simt::gemv_q8`, `GROUT_QWEN4_SIMT_GEMV`) or `gemv_q8`;
//! `t <= 16` → the multi-row verify kernels (`simt_verify::q8_rows_choice`,
//! `GROUT_QWEN4_SIMT_VERIFY` `q8`) or `gemm_q8_rows` (whole 8/16-row
//! tiles); else `q8_dequant`
//! into a dequant scratch → cuBLAS f32-acc
//! (`cublas::gemm_f16_f32out_raw`). `linear_f16`: `t == 1` → the lead's
//! `engine::gemv_f16` (Phase N, `GROUT_QWEN4_GEMV_F16=0` reverts); `2..=16`
//! rows with the exact verify rows (`simt_verify::exact_f16`) → `gemv_f16`
//! once per row (bit-identical to decode); else cuBLAS f32-acc.
//!
//! Contract for callers: `x` rows `0..t` are read (`[>= t, K]` f16); `out`
//! rows `0..t` are written (`[>= t, rows]` f32) and, for `1 < t <= 16`,
//! rows up to `t.next_multiple_of(16)` may receive junk, so `out` must have
//! at least that many rows (every `t_max`-row scratch does). Junk rows past
//! `out`'s extent are masked by the kernel, so a smaller `out` is also safe.
//!
//! The dequant scratch (`DEQUANT_ELEMS` f16, the largest prefill Q8_0
//! weight) is owned here, per (device, stream) like `cublas`'s handles, and
//! allocated on first use; the engine's fit check counts `scratch_bytes()`.
//! It is never freed (as the cuBLAS handles), and is reused by every
//! prefill GEMM on its stream, which orders the dequant → GEMM pairs.
//!
//! Rounding: the paths differ only in f32 summation order (`gemm_q8_rows`
//! and the dequant path both multiply f16-rounded `q * s` by f16 `x` with
//! f32 accumulation; `gemv_q8` accumulates `q * x` per 32-block in f32 and
//! scales the block sum).

use super::Q8Weight;
use super::config::{GDN_PROJ_ROWS, HIDDEN};
use crate::cublas::{gemm_f16_f32out_ldbc_raw, gemm_f16_f32out_raw};
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use std::sync::Mutex;

/// Generic Inkling kernels this module dispatches to (do not edit them; copy
/// into a Qwen4 module if they need changes).
use crate::inkling::kernels::{gemm_q8_rows, gemv_q8, q8_dequant};

/// Largest Q8_0 weight dequantized for prefill: the fused GDN projection.
pub const DEQUANT_ELEMS: usize = GDN_PROJ_ROWS * HIDDEN;

/// Rows above which `linear_q8` leaves the Q8_0 row kernels for
/// dequant + cuBLAS.
pub const ROWS_MAX: usize = 16;

/// `gemv_q8` / `gemm_q8_rows` K step (divides every Qwen4 Q8_0 weight's K:
/// 256, 512, 2048, 4096, 8192) and the GEMV's load latency hint.
const Q8_BK: usize = 256;
const Q8_LATENCY: usize = 2;
/// `gemm_q8_rows` weight rows per CTA.
const Q8_ROWS_BR: usize = 64;

/// Device bytes this module allocates on its own (the dequant scratch).
pub fn scratch_bytes() -> usize {
    DEQUANT_ELEMS * size_of::<f16>()
}

/// (device, stream) → dequant scratch device pointer.
static SCRATCH: Mutex<Vec<((usize, usize), u64)>> = Mutex::new(Vec::new());

pub(super) fn dequant_scratch(ctx: &ExecutionContext) -> Result<u64> {
    let stream = ctx.get_cuda_stream();
    let key = (ctx.get_device_id(), stream.cu_stream() as usize);
    let mut cache = SCRATCH.lock().unwrap();
    if let Some(&(_, p)) = cache.iter().find(|(k, _)| *k == key) {
        return Ok(p);
    }
    // SAFETY: a plain stream-ordered allocation; kept for the process.
    let p = unsafe { cutile::cuda_core::malloc_async(scratch_bytes(), stream) }
        .map_err(|e| anyhow!("qwen4 dense: dequant scratch alloc failed: {e:?}"))?;
    cache.push((key, p));
    Ok(p)
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("kernel `{name}` failed: {e:?}")
}

fn check(x: &Tensor<f16>, out: &Tensor<f32>, rows: usize, k: usize, t: usize) -> Result<()> {
    let (xs, os) = (x.shape(), out.shape());
    ensure!(t > 0, "dense: t = 0");
    ensure!(
        xs.len() == 2 && xs[1] as usize == k && xs[0] as usize >= t,
        "dense: x {xs:?} for t = {t}, K = {k}"
    );
    ensure!(
        os.len() == 2 && os[1] as usize == rows && os[0] as usize >= t,
        "dense: out {os:?} for t = {t}, rows = {rows}"
    );
    Ok(())
}

/// `out[r, :] = w · x[r, :]` for `r < t` (Q8_0 weight `[rows, cols]`).
pub fn linear_q8(ctx: &ExecutionContext, w: &Q8Weight, x: &Tensor<f16>, t: usize, out: &Tensor<f32>) -> Result<()> {
    let (m, k) = (w.rows, w.cols);
    check(x, out, m, k, t)?;
    ensure!(k % Q8_BK == 0, "dense: Q8_0 K = {k} is not a multiple of {Q8_BK}");
    if t == 1 && super::simt::flags().gemv {
        return super::simt::gemv_q8(ctx, w, x, out);
    }
    if t == 1 {
        // Rows per CTA, measured on an RTX 5090 for Inkling.
        let br = match m {
            0..=2047 => 8,
            2048..=4095 => 16,
            4096..=65535 => 64,
            _ => 32,
        };
        unsafe {
            gemv_q8(out, x, &*w.q, &*w.s, 0, 0, (k / Q8_BK) as i32)
                .generics(vec![
                    br.to_string(),
                    Q8_BK.to_string(),
                    (Q8_BK / 32).to_string(),
                    Q8_LATENCY.to_string(),
                ])
                .grid((m.div_ceil(br) as u32, 1, 1))
                .execute(ctx)
        }
        .map_err(kerr("gemv_q8"))?;
        return Ok(());
    }
    if t <= ROWS_MAX && t <= super::simt_verify::ROWS_MAX && super::simt_verify::mode().q8 {
        let kern = super::simt_verify::q8_rows_choice(m, k, t);
        if kern != super::simt_verify::Q8RowsKernel::Tile {
            return super::simt_verify::linear_q8_rows(ctx, kern, w, x, t, out);
        }
    }
    if t <= ROWS_MAX {
        let nr = if t <= 8 { 8 } else { 16 };
        unsafe {
            gemm_q8_rows(out, x, &*w.q, &*w.s, 0, 0, (k / Q8_BK) as i32)
                .generics(vec![
                    Q8_ROWS_BR.to_string(),
                    Q8_BK.to_string(),
                    (Q8_BK / 32).to_string(),
                    nr.to_string(),
                ])
                .grid((m.div_ceil(Q8_ROWS_BR) as u32, 1, 1))
                .execute(ctx)
        }
        .map_err(kerr("gemm_q8_rows"))?;
        return Ok(());
    }
    ensure!(m * k <= DEQUANT_ELEMS, "dense: {m}x{k} Q8_0 weight exceeds the dequant scratch");
    let scratch = dequant_scratch(ctx)?;
    // SAFETY: the scratch outlives the view (never freed); this stream
    // orders the dequant before the GEMM and after any earlier GEMM.
    let wdq = unsafe { crate::inkling::weights::borrow::<f16>(ctx.get_cuda_stream(), scratch, &[m, k]) };
    let (br, bk) = (64usize, 128usize);
    unsafe {
        q8_dequant(&wdq, &*w.q, &*w.s)
            .generics(vec![br.to_string(), bk.to_string(), (bk / 32).to_string()])
            .grid((m.div_ceil(br) as u32, (k / bk) as u32, 1))
            .execute(ctx)
    }
    .map_err(kerr("q8_dequant"))?;
    unsafe { gemm_f16_f32out_raw(ctx, scratch, super::dptr(x), super::dptr(out), m, t, k) }
}

/// Weight rows `row0..row0 + n` of a Q8_0 weight against `t` rows of `x`,
/// written into columns `col0..col0 + n` of `out` (`[>= t, ldc]` f32, any
/// `ldc >= col0 + n`): `out[r, col0 + j] = w[row0 + j] · x[r]`. Always
/// dequant → cuBLAS (any `t`), so `n * K <= DEQUANT_ELEMS`. For the
/// vocab-sliced full-logits lm_head (`n = DEQUANT_ELEMS / HIDDEN` rows per
/// slice).
#[allow(clippy::too_many_arguments)]
pub fn linear_q8_slice(
    ctx: &ExecutionContext,
    w: &Q8Weight,
    row0: usize,
    n: usize,
    x: &Tensor<f16>,
    t: usize,
    out: &Tensor<f32>,
    col0: usize,
) -> Result<()> {
    let k = w.cols;
    let (xs, os) = (x.shape(), out.shape());
    ensure!(t > 0 && n > 0 && row0 + n <= w.rows, "dense slice: rows {row0}+{n} of {}, t = {t}", w.rows);
    ensure!(xs.len() == 2 && xs[1] as usize == k && xs[0] as usize >= t, "dense slice: x {xs:?} for t = {t}, K = {k}");
    let ldc = *os.get(1).ok_or_else(|| anyhow!("dense slice: out {os:?}"))? as usize;
    ensure!(os.len() == 2 && os[0] as usize >= t && col0 + n <= ldc, "dense slice: out {os:?} for t = {t}, cols {col0}+{n}");
    ensure!(n * k <= DEQUANT_ELEMS, "dense slice: {n}x{k} exceeds the dequant scratch");
    let scratch = dequant_scratch(ctx)?;
    // SAFETY: row views of live weights and the never-freed scratch, used
    // only by the launches below on this stream.
    let (q, s, wdq) = unsafe {
        (
            super::rows_view(&w.q, row0, n),
            super::rows_view(&w.s, row0, n),
            crate::inkling::weights::borrow::<f16>(ctx.get_cuda_stream(), scratch, &[n, k]),
        )
    };
    let (br, bk) = (64usize, 128usize);
    unsafe {
        q8_dequant(&wdq, &*q, &*s)
            .generics(vec![br.to_string(), bk.to_string(), (bk / 32).to_string()])
            .grid((n.div_ceil(br) as u32, (k / bk) as u32, 1))
            .execute(ctx)
    }
    .map_err(kerr("q8_dequant"))?;
    let c = super::dptr(out) + (col0 * size_of::<f32>()) as u64;
    unsafe { gemm_f16_f32out_ldbc_raw(ctx, scratch, super::dptr(x), c, n, t, k, k, ldc) }
}

/// `out[r, :] = w · x[r, :]` for `r < t` (f16 weight `[>= rows, K]`; only
/// its first `rows` rows are used).
pub fn linear_f16(
    ctx: &ExecutionContext,
    w: &Tensor<f16>,
    rows: usize,
    x: &Tensor<f16>,
    t: usize,
    out: &Tensor<f32>,
) -> Result<()> {
    let ws = w.shape();
    ensure!(ws.len() == 2 && ws[0] as usize >= rows, "dense: f16 weight {ws:?} for {rows} rows");
    let k = ws[1] as usize;
    check(x, out, rows, k, t)?;
    if t == 1 && gemv_f16_on() && rows % 8 == 0 && k % 256 == 0 {
        return super::engine::gemv_f16(ctx, w, rows, x, out);
    }
    if t > 1 && t <= super::simt_verify::ROWS_MAX && gemv_f16_on() && rows % 8 == 0 && k % 256 == 0 && super::simt_verify::exact_f16() {
        // Verify rows bit-identical to plain decode: the T = 1 kernel per row.
        let ld = out.shape()[1] as usize;
        for r in 0..t {
            // SAFETY: one-row views of `x` / `out` (row `r < t`), which outlive them.
            let (xv, ov) = unsafe {
                (
                    Tensor::<f16>::borrow_raw_parts(super::dptr(x) + (r * k * 2) as u64, x.context().clone(), vec![1, k as i32], vec![k as i32, 1]),
                    Tensor::<f32>::borrow_raw_parts(super::dptr(out) + (r * ld * 4) as u64, out.context().clone(), vec![1, ld as i32], vec![ld as i32, 1]),
                )
            };
            super::engine::gemv_f16(ctx, w, rows, &xv, &ov)?;
        }
        return Ok(());
    }
    unsafe { gemm_f16_f32out_raw(ctx, super::dptr(w), super::dptr(x), super::dptr(out), rows, t, k) }
}

/// `GROUT_QWEN4_GEMV_F16=0`: decode `linear_f16` through cuBLAS (as before
/// Phase N) instead of the `gemv_f16` kernel (graph-capturable, no cuBLAS
/// handle on the decode path).
fn gemv_f16_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GROUT_QWEN4_GEMV_F16").map_or(true, |v| v != "0"))
}
