//! Far part of global-layer prefill attention straight from the int8 KV
//! cache on int8 tensor cores (cuda-oxide `attn_far_i8`,
//! `oxide-kernels/src/far.rs`): replaces `kv_dequant_kv` +
//! `attention_prefill_far_split` for the far key tiles of int8 global caches
//! (`GROUT_INKLING_FAR_I8`, on by default with the PTX). Lossy: Q is
//! quantized to int8 per (token, head, 64 channels) for an exact int8 Q K^T
//! (P V as the tile kernel: f16 products, f32 accumulation; `h` accumulates
//! each 64-key tile in f16, ~1% faster); prefill KL stays within the
//! chunk-size noise floor (see
//! src/inkling/TODO.md, "int8 tensor-core far attention"). Same partial
//! layout as the tile split kernel, so `attention_far_merge` folds the
//! splits.

use std::sync::{Arc, OnceLock};

use anyhow::{Result, anyhow};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_async::launch::AsyncKernelLaunchBuilder;
use cutile::cuda_core::{Function, LaunchConfig, sys};

/// Tokens per CTA and keys per shared-memory tile (`far::TOK`, `far::BN`).
const TOK: usize = 64;
const BN: u32 = 64;
/// Threads per CTA (16-row warps over `TOK` tokens x the 3 heads of a KV
/// head).
const THREADS: u32 = (3 * TOK / 16 * 32) as u32;
/// Dynamic shared memory per CTA (`far::FAR_SMEM`).
const STAGES: u32 = 3;
const SMEM: u32 = STAGES * (BN * 192 + BN * 4 + BN * 272) + 16 * STAGES;

/// Which far-attention kernel prefill runs on int8 global caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FarMode {
    /// The tile path (`kv_dequant_kv` + `attention_prefill_far_split`).
    Off,
    /// int8 Q K^T, f16 P V with f32 accumulation (the default).
    Qk8,
    /// int8 Q K^T, f16 P V with f16 accumulation per 64-key tile.
    Qk8Hacc,
}

/// `GROUT_INKLING_FAR_I8`: `qk` (= `1`, default with the PTX), `h`, or `0` /
/// `off` (the tile path). Needs the PTX (otherwise off).
pub fn far_mode() -> FarMode {
    static M: OnceLock<FarMode> = OnceLock::new();
    *M.get_or_init(|| {
        let v = std::env::var("GROUT_INKLING_FAR_I8").unwrap_or_default();
        let m = match v.trim() {
            "" | "1" | "qk" => FarMode::Qk8,
            "h" | "hacc" => FarMode::Qk8Hacc,
            "0" | "off" => FarMode::Off,
            w => {
                eprintln!("inkling: GROUT_INKLING_FAR_I8: unknown value {w:?} (qk, h, 0)");
                FarMode::Qk8
            }
        };
        if super::simt::ptx().is_none() { FarMode::Off } else { m }
    })
}

fn kernels() -> Result<&'static [Arc<Function>; 1]> {
    static K: OnceLock<std::result::Result<[Arc<Function>; 1], String>> = OnceLock::new();
    K.get_or_init(|| {
        let load = || -> Result<[Arc<Function>; 1]> {
            let module = super::simt_gemv::module()?;
            let f = |n: &str| -> Result<Arc<Function>> {
                let f = module.load_function(n).map_err(|e| anyhow!("{n}: {e:?}"))?;
                // SAFETY: a live function handle of the loaded module.
                let rc = unsafe {
                    sys::cuFuncSetAttribute(
                        f.cu_function(),
                        sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        SMEM as i32,
                    )
                };
                anyhow::ensure!(rc == sys::cudaError_enum_CUDA_SUCCESS, "{n}: setting {SMEM} B of shared memory: {rc:?}");
                Ok(Arc::new(f))
            };
            Ok([f("attn_far_i8")?])
        };
        load().map_err(|e| format!("{e:#}"))
    })
    .as_ref()
    .map_err(|e| anyhow!("{e}"))
}

/// CTAs of one split that fit on the GPU at once (`launch_bounds` of the
/// kernel: 1 per SM at 64 tokens per CTA, 2 at 32).
pub fn resident_ctas(sms: usize) -> usize {
    sms * if TOK == 64 { 1 } else { 2 }
}

/// Splits for the far tiles of a `t`-token chunk: the count that minimizes
/// (waves of resident CTAs) x (64-key tiles per CTA + ~2 tiles of fixed
/// cost), within `max_splits`.
pub fn splits(t: usize, kv_heads: usize, far_tiles: usize, sms: usize, max_splits: usize) -> usize {
    let ctas = t.div_ceil(TOK) * kv_heads;
    let slots = resident_ctas(sms);
    let cost = |z: usize| ctas.saturating_mul(z).div_ceil(slots) * (far_tiles.div_ceil(z) + 2);
    (1..=max_splits.min(far_tiles).max(1)).min_by_key(|&z| (cost(z), z)).unwrap_or(1)
}

/// Loads the kernels.
pub fn preload() -> Result<()> {
    kernels().map(|_| ())
}

/// One far-attention launch.
pub struct FarI8 {
    /// Partials `[rows, num_heads, 128]` f32 and `[rows, num_heads]` m / l.
    pub part_acc: u64,
    pub part_m: u64,
    pub part_l: u64,
    /// Queries `[t, num_heads, 128]` f16.
    pub q: u64,
    /// Cache codes `[kv_heads, rows_cap, 128]` i8 and scales `[.., 2]` f16.
    pub k8: u64,
    pub ks: u64,
    pub v8: u64,
    pub vs: u64,
    pub rows_cap: usize,
    /// First query position (i32 on the device).
    pub pos: u64,
    pub t_len: usize,
    pub num_heads: usize,
    pub kv_heads: usize,
    pub rel_extent: usize,
    pub scale: f32,
    /// Query blocks (`ceil(t_len / 64)`), key tiles per split, splits, and
    /// the first partial slot.
    pub nqb: usize,
    pub split_tiles: usize,
    pub splits: usize,
    pub slot0: usize,
    /// f16 accumulation of P V within each 64-key tile.
    pub hacc: bool,
}

/// # Safety
/// The pointers must be valid for the shapes in `a` and outlive the launch;
/// the partial rows `((slot0 + splits) * nqb) * 64` must fit.
pub unsafe fn attn_far_i8(ctx: &ExecutionContext, a: &FarI8, pdl: bool) -> Result<()> {
    anyhow::ensure!(a.num_heads == 3 * a.kv_heads, "attn_far_i8 needs a GQA group of 3");
    let f = &kernels()?[0];
    let mut b = AsyncKernelLaunchBuilder::new(f.clone());
    b.push_args((a.part_acc, a.part_m, a.part_l, a.q, a.k8, a.ks, a.v8, a.vs, a.rows_cap as u32, a.pos));
    b.push_args((
        a.t_len as u32,
        a.num_heads as u32,
        a.rel_extent as u32,
        a.scale,
        a.split_tiles as u32,
        a.slot0 as u32,
        a.nqb as u32,
        a.hacc as u32,
    ));
    b.set_launch_config(LaunchConfig {
        grid_dim: (a.t_len.div_ceil(TOK) as u32, a.kv_heads as u32, a.splits as u32),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: SMEM,
    });
    if pdl {
        // SAFETY: the kernel waits (`griddepcontrol.wait`) before any load.
        unsafe { b.programmatic_dependent_launch() };
    }
    unsafe { b.execute(ctx) }.map_err(|e| anyhow!("attn_far_i8 launch: {e:?}"))
}
