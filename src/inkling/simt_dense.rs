//! Q8_0 dense projections of short prefill chunks without the dequantized
//! weight copy (`GROUT_INKLING_Q8D`): `gemm_q8d_mma_*` in
//! `oxide-kernels/src/q8d.rs` (same PTX as `simt_gemv`) dequantizes each
//! weight in registers exactly as `q8_dequant` does and runs f16 x f16 ->
//! f32 tensor-core MMAs, so a chunk of up to [`q8d_max_rows`] rows skips the
//! `q8_dequant` pass (about 2 ms a chunk over all dense weights) and the
//! cuBLAS GEMM. Same weights as the cuBLAS path; only the f32 summation
//! order differs.
#![allow(clippy::too_many_arguments)]

use std::sync::{Arc, OnceLock};

use anyhow::{Result, anyhow, ensure};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::Function;

/// One `gemm_q8d_mma_w{w}_n{nt}` variant: `w` warps per CTA splitting K,
/// `nt` n-tiles of 8 rows (up to `8 * nt` rows).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q8d {
    pub w: u32,
    pub nt: u32,
}

impl Q8d {
    pub const ALL: [Q8d; 4] = [
        Q8d { w: 8, nt: 2 },
        Q8d { w: 8, nt: 4 },
        Q8d { w: 8, nt: 8 },
        Q8d { w: 4, nt: 8 },
    ];

    pub fn name(self) -> String {
        format!("gemm_q8d_mma_w{}_n{}", self.w, self.nt)
    }
}

fn kernels() -> Result<&'static Vec<Arc<Function>>> {
    static K: OnceLock<std::result::Result<Vec<Arc<Function>>, String>> = OnceLock::new();
    K.get_or_init(|| {
        let load = || -> Result<Vec<Arc<Function>>> {
            let module = super::simt_gemv::module()?;
            Q8d::ALL
                .iter()
                .map(|v| {
                    let n = v.name();
                    Ok(Arc::new(
                        module
                            .load_function(&n)
                            .map_err(|e| anyhow!("{n}: {e:?}"))?,
                    ))
                })
                .collect()
        };
        load().map_err(|e| format!("{e:#}"))
    })
    .as_ref()
    .map_err(|e| anyhow!("{e}"))
}

/// Loads the kernels (so a first launch inside graph capture does not).
pub fn preload() -> Result<()> {
    kernels().map(|_| ())
}

/// `GROUT_INKLING_Q8D`: the most rows of a prefill chunk whose Q8_0 dense
/// projections run on `gemm_q8d_mma` (`0` / `off` = always `q8_dequant` +
/// cuBLAS). Default 64 when the cuda-oxide PTX is available, else 0.
pub fn q8d_max_rows() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let default = if super::simt::ptx().is_some() { 64 } else { 0 };
        match std::env::var("GROUT_INKLING_Q8D") {
            Ok(v) if v == "off" => 0,
            Ok(v) if !v.is_empty() => v.parse().unwrap_or(default).min(64),
            _ => default,
        }
    })
}

/// The variant for `nr` rows of an `m x k` weight, or `None` when `nr` is
/// past [`q8d_max_rows`] or the shape does not fit (`k / 32` must split
/// evenly over the warps). From `inkling_dense_bench --q8d` on an RTX 5090
/// (8 rotated weight copies; us, dequant + cuBLAS -> this): q_side 6552 x
/// 2304 26.5 -> 15.5 (9-16 rows), 28.1 -> 19.1 (32), 34.9 -> 27.8 (48),
/// 35.1 -> 34.2 (64); o_proj 2304 x 3072 14.1 -> 6.6 (9), 14.5 -> 9.8 (32),
/// 17.2 -> 15.5 (64); k/v 1056 x 2304 8.2 -> 4.3 (9), 7.8 -> 5.2 (32), 9.2 ->
/// 7.9 (64). Past 64 rows (activations re-read once per 16 weight rows) it
/// loses: 128 rows 0.5-0.75x.
pub fn q8d_choice(m: usize, k: usize, nr: usize) -> Option<Q8d> {
    if nr == 0 || nr > q8d_max_rows() || k % 32 != 0 || m >= 65536 {
        return None;
    }
    static W4: OnceLock<bool> = OnceLock::new();
    // `GROUT_INKLING_Q8D_W4=1` (numerics checks): every chunk on the 4-warp
    // variant, i.e. the same arithmetic with K summed in 4 parts, not 8.
    if *W4.get_or_init(|| std::env::var("GROUT_INKLING_Q8D_W4").is_ok_and(|v| v == "1")) {
        return ((k / 32) % 4 == 0).then_some(Q8d { w: 4, nt: 8 });
    }
    let v = match nr {
        0..=16 => Q8d { w: 8, nt: 2 },
        17..=32 => Q8d { w: 8, nt: 4 },
        _ if m >= 4096 => Q8d { w: 4, nt: 8 },
        _ => Q8d { w: 8, nt: 8 },
    };
    ((k / 32) % v.w as usize == 0).then_some(v)
}

/// `out[out_row0 + j, r] = sum_k f16(w[r, k] * s[r, k / 32]) * x[x_row0 + j, k]`
/// for `j < nr` (`out` f32 with row stride `m`, `x` f16 with row stride `k`).
///
/// # Safety
/// Device pointers: `w` `[m, k]` i8, `s` `[m, k / 32]` f16, `x` with rows
/// `x_row0 .. x_row0 + nr`, `out` with rows `out_row0 .. out_row0 + nr`;
/// alive until the kernel completes (or its graph is last replayed).
pub unsafe fn gemm_q8d(
    ctx: &ExecutionContext,
    kern: Q8d,
    out: u64,
    x: u64,
    w: u64,
    s: u64,
    m: usize,
    k: usize,
    nr: usize,
    x_row0: usize,
    out_row0: usize,
    pdl: bool,
) -> Result<()> {
    let ks = kernels()?;
    ensure!(
        k % 32 == 0 && (k / 32) % kern.w as usize == 0 && nr >= 1 && nr <= 8 * kern.nt as usize,
        "{}: K = {k}, {nr} rows",
        kern.name()
    );
    let idx = Q8d::ALL
        .iter()
        .position(|&v| v == kern)
        .ok_or_else(|| anyhow!("no SIMT kernel {}", kern.name()))?;
    let grid = (m.div_ceil(16) as u32, 1, 1);
    unsafe {
        super::simt_gemv::launch(ctx, &ks[idx], grid, kern.w * 32, pdl, |b| {
            b.push_args((
                out,
                x,
                w,
                s,
                m as u32,
                k as u32,
                nr as u32,
                x_row0 as u32,
                out_row0 as u32,
            ));
        })
    }
}
