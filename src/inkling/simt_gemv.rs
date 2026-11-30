//! Whole-SIMT weight-streaming decode GEMVs (`oxide-kernels/src/gemv.rs`):
//! the Q8_0 dense GEMV and the NVFP4 / MXFP8 expert gate_up and down GEMVs,
//! MMVQ-style (a group of lanes per weight row, 128-bit non-caching weight
//! loads, f16 activations, f32 accumulation). Same contracts as the cuTile
//! `gemv_q8`, `moe_{up,down}_{nvfp4,mxfp8}`; only the summation order differs.
//!
//! The engine uses them by default when the cuda-oxide PTX is available (see
//! [`gemv_mode`] and [`super::simt::ptx_source`]).
#![allow(clippy::too_many_arguments)]

use std::sync::{Arc, OnceLock};

use anyhow::{Result, anyhow, ensure};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_async::launch::AsyncKernelLaunchBuilder;
use cutile::cuda_core::{Function, LaunchConfig, Module};

/// `GROUT_INKLING_SIMT_GEMV`: a comma-separated set of `q8` (dense Q8_0
/// GEMVs), `moe` (NVFP4 + MXFP8 expert GEMVs), `all`, or `0` / `none` /
/// `off`. Default (unset or empty): `all` when the cuda-oxide PTX is
/// available ([`super::simt::ptx`]), else none.
pub fn gemv_mode() -> (bool, bool) {
    static MODE: OnceLock<(bool, bool)> = OnceLock::new();
    *MODE.get_or_init(|| {
        let v = std::env::var("GROUT_INKLING_SIMT_GEMV").unwrap_or_default();
        parse_gemv_mode(&v).unwrap_or_else(|| {
            let on = super::simt::ptx().is_some();
            (on, on)
        })
    })
}

/// Parses a `GROUT_INKLING_SIMT_GEMV` value; `None` for unset / empty.
pub fn parse_gemv_mode(v: &str) -> Option<(bool, bool)> {
    let v = v.trim();
    if v.is_empty() {
        return None;
    }
    let mut m = (false, false);
    for w in v.split(',').map(str::trim) {
        match w {
            "all" | "1" => m = (true, true),
            "0" | "none" | "off" => m = (false, false),
            "q8" => m.0 = true,
            "moe" => m.1 = true,
            _ => eprintln!("inkling: GROUT_INKLING_SIMT_GEMV: unknown entry {w:?}"),
        }
    }
    Some(m)
}

/// Q8_0 GEMV variants: lanes per row (`l8`, `l16`, `l32`; 16 B per lane per
/// step) and how many 16-byte loads each lane issues before consuming any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q8Kernel {
    /// 8 lanes per row, up to 12 loads in flight per lane.
    L8,
    /// 16 lanes per row, up to 12 loads in flight per lane.
    L16,
    /// 16 lanes per row, 4 loads per batch.
    L16Nb4,
    /// 32 lanes per row, 6 loads per batch.
    L32,
    L16Nb2,
    L16Nb6,
    L32Nb3,
    L8Nb4,
}

impl Q8Kernel {
    pub const ALL: [Q8Kernel; 8] = [
        Q8Kernel::L8,
        Q8Kernel::L16,
        Q8Kernel::L16Nb4,
        Q8Kernel::L32,
        Q8Kernel::L16Nb2,
        Q8Kernel::L16Nb6,
        Q8Kernel::L32Nb3,
        Q8Kernel::L8Nb4,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Q8Kernel::L8 => "gemv_q8_l8",
            Q8Kernel::L16 => "gemv_q8_l16",
            Q8Kernel::L16Nb4 => "gemv_q8_l16_nb4",
            Q8Kernel::L32 => "gemv_q8_l32",
            Q8Kernel::L16Nb2 => "gemv_q8_l16_nb2",
            Q8Kernel::L16Nb6 => "gemv_q8_l16_nb6",
            Q8Kernel::L32Nb3 => "gemv_q8_l32_nb3",
            Q8Kernel::L8Nb4 => "gemv_q8_l8_nb4",
        }
    }

    pub fn lanes_per_row(self) -> u32 {
        match self {
            Q8Kernel::L8 | Q8Kernel::L8Nb4 => 8,
            Q8Kernel::L16 | Q8Kernel::L16Nb4 | Q8Kernel::L16Nb2 | Q8Kernel::L16Nb6 => 16,
            Q8Kernel::L32 | Q8Kernel::L32Nb3 => 32,
        }
    }
}

struct Kernels {
    _module: Arc<Module>,
    q8: Vec<Arc<Function>>,
    up_nvfp4: Arc<Function>,
    down_nvfp4: Arc<Function>,
    up_mxfp8: Arc<Function>,
    down_mxfp8: Arc<Function>,
    up2_nvfp4: Arc<Function>,
    down2_nvfp4: Arc<Function>,
}

fn kernels() -> Result<&'static Kernels> {
    static K: OnceLock<std::result::Result<Kernels, String>> = OnceLock::new();
    K.get_or_init(|| {
        let load = || -> Result<Kernels> {
            let module = super::simt::load_ptx_module()?;
            let f = |n: &str| -> Result<Arc<Function>> {
                Ok(Arc::new(module.load_function(n).map_err(|e| anyhow!("{n}: {e:?}"))?))
            };
            Ok(Kernels {
                q8: Q8Kernel::ALL.iter().map(|k| f(k.name())).collect::<Result<_>>()?,
                up_nvfp4: f("moe_up_nvfp4_simt")?,
                down_nvfp4: f("moe_down_nvfp4_simt")?,
                up_mxfp8: f("moe_up_mxfp8_simt")?,
                down_mxfp8: f("moe_down_mxfp8_simt")?,
                up2_nvfp4: f("moe_up2_nvfp4_simt")?,
                down2_nvfp4: f("moe_down2_nvfp4_simt")?,
                _module: module,
            })
        };
        load().map_err(|e| format!("{e:#}"))
    })
    .as_ref()
    .map_err(|e| anyhow!("{e}"))
}

/// Loads the module (so a later first launch inside graph capture does not).
pub fn preload() -> Result<()> {
    kernels().map(|_| ())?;
    super::simt_verify::preload()
}

/// The loaded SIMT module (for the verify kernels, `simt_verify.rs`).
pub(super) fn module() -> Result<&'static Arc<Module>> {
    kernels().map(|k| &k._module)
}

pub(super) unsafe fn launch(
    ctx: &ExecutionContext,
    f: &Arc<Function>,
    grid: (u32, u32, u32),
    threads: u32,
    pdl: bool,
    push: impl FnOnce(&mut AsyncKernelLaunchBuilder<'static>),
) -> Result<()> {
    let mut b = AsyncKernelLaunchBuilder::new(f.clone());
    push(&mut b);
    b.set_launch_config(LaunchConfig { grid_dim: grid, block_dim: (threads, 1, 1), shared_mem_bytes: 0 });
    if pdl {
        // SAFETY: every kernel here waits (`griddepcontrol.wait`) before its
        // first activation access; only weight loads precede the wait.
        unsafe { b.programmatic_dependent_launch() };
    }
    unsafe { b.execute(ctx) }.map_err(|e| anyhow!("SIMT GEMV launch: {e:?}"))
}

/// `out[out_row, r] = sum_k w[r, k] * s[r, k / 32] * x[x_row, k]` (`gemv_q8`'s
/// contract; `out` has row stride `m`, `x` row stride `k`). `warps` per CTA.
///
/// # Safety
/// Device pointers: `out` f32 with row `out_row` of `m`, `x` f16 with row
/// `x_row` of `k`, `w` `[m, k]` i8, `s` `[m, k / 32]` f16; `k % (16 *
/// lanes_per_row) == 0`. They must outlive the launch (or its graph).
pub unsafe fn gemv_q8(
    ctx: &ExecutionContext,
    kern: Q8Kernel,
    out: u64,
    x: u64,
    w: u64,
    s: u64,
    m: usize,
    k: usize,
    x_row: usize,
    out_row: usize,
    warps: u32,
    pdl: bool,
) -> Result<()> {
    let ks = kernels()?;
    let lpr = kern.lanes_per_row();
    ensure!(k % (16 * lpr as usize) == 0, "{}: K = {k}", kern.name());
    let idx = Q8Kernel::ALL.iter().position(|&v| v == kern).unwrap();
    let rows_per_cta = (warps * 32 / lpr) as usize;
    let grid = (m.div_ceil(rows_per_cta) as u32, 1, 1);
    unsafe {
        launch(ctx, &ks.q8[idx], grid, warps * 32, pdl, |b| {
            b.push_args((out, x, w, s, m as u32, k as u32, x_row as u32, out_row as u32));
        })
    }
}

/// The Q8_0 kernel and warps per CTA for an `m x k` weight, measured on an
/// RTX 5090 with PDL (`inkling_gemv_bench --pdl`). `GROUT_INKLING_SIMT_Q8 =
/// <kernel name>:<warps>` overrides it for every shape.
pub fn q8_choice(m: usize, k: usize) -> (Q8Kernel, u32) {
    static OVERRIDE: OnceLock<Option<(Q8Kernel, u32)>> = OnceLock::new();
    let o = OVERRIDE.get_or_init(|| {
        let v = std::env::var("GROUT_INKLING_SIMT_Q8").ok()?;
        let (n, w) = v.split_once(':')?;
        let kern = Q8Kernel::ALL.into_iter().find(|k| k.name() == n || k.name().trim_start_matches("gemv_q8_") == n)?;
        Some((kern, w.parse().ok()?))
    });
    if let Some((kern, w)) = *o
        && k % (16 * kern.lanes_per_row() as usize) == 0
    {
        return (kern, w);
    }
    // k/v (1056 x 2304) 2.75 us, o_proj (2304 x 3072) 5.50, q_side
    // (6552 x 2304) 9.82, unembedding (200058 x 2304) 288.
    match m {
        0..=2047 => (Q8Kernel::L16, 8),
        2048..=4095 if k % 512 == 0 => (Q8Kernel::L32, 1),
        2048..=4095 => (Q8Kernel::L16Nb4, 2),
        4096..=65535 => (Q8Kernel::L16Nb4, 1),
        _ => (Q8Kernel::L16, 8),
    }
}

/// Warps per CTA of the expert gate_up and down kernels
/// (`GROUT_INKLING_SIMT_MOE_WARPS=<up>,<down>`).
pub fn moe_warps() -> (u32, u32) {
    static W: OnceLock<(u32, u32)> = OnceLock::new();
    *W.get_or_init(|| {
        std::env::var("GROUT_INKLING_SIMT_MOE_WARPS")
            .ok()
            .and_then(|v| {
                let (a, b) = v.split_once(',')?;
                Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
            })
            .unwrap_or((2, 2))
    })
}

/// Lanes per row of the expert kernels: NVFP4 up 8 / down 4, MXFP8 up 16 /
/// down 8 (each lane streams 9 chunks of a 2304 / 1152-wide row).
pub const UP_NVFP4_LPR: u32 = 8;
pub const DOWN_NVFP4_LPR: u32 = 4;
pub const UP_MXFP8_LPR: u32 = 16;
pub const DOWN_MXFP8_LPR: u32 = 8;

/// The weights of one expert format: `w` packed values, `s` block scales,
/// `g` per-expert f32 factors (NVFP4 only).
#[derive(Debug, Clone, Copy)]
pub enum ExpertPtrs {
    Nvfp4 { w: u64, s: u64, g: u64 },
    Mxfp8 { w: u64, s: u64 },
}

/// `moe_up_{nvfp4,mxfp8}`: f16 `act[a, :rows / 2]` = softcapped SwiGLU of
/// the interleaved gate_up rows of expert `idx[a]` against `x[a / top_k]`,
/// for assignments `a < n_assign` (the identity `order` of the tile kernels).
///
/// # Safety
/// Device pointers as the tile kernels; `k` a multiple of the kernel's
/// lanes-per-row step.
pub unsafe fn moe_up(
    ctx: &ExecutionContext,
    ex: ExpertPtrs,
    act: u64,
    x: u64,
    idx: u64,
    n_assign: usize,
    top_k: usize,
    rows_per_expert: usize,
    k: usize,
    gate_cap: f32,
    up_cap: f32,
    warps: u32,
    pdl: bool,
) -> Result<()> {
    let ks = kernels()?;
    let r2 = matches!(ex, ExpertPtrs::Nvfp4 { .. }) && moe_r2();
    let (f, lpr, vpc) = match ex {
        ExpertPtrs::Nvfp4 { .. } if r2 => (&ks.up2_nvfp4, UP_NVFP4_LPR, 32),
        ExpertPtrs::Nvfp4 { .. } => (&ks.up_nvfp4, UP_NVFP4_LPR, 32),
        ExpertPtrs::Mxfp8 { .. } => (&ks.up_mxfp8, UP_MXFP8_LPR, 16),
    };
    let rows_per_cta = (warps * 32 / lpr) as usize * if r2 { 2 } else { 1 };
    ensure!(rows_per_expert % rows_per_cta == 0 && k % (vpc * lpr as usize) == 0, "moe_up SIMT shape");
    let grid = (n_assign as u32, (rows_per_expert / rows_per_cta) as u32, 1);
    let (tk, rpe, kk) = (top_k as u32, rows_per_expert as u32, k as u32);
    unsafe {
        launch(ctx, f, grid, warps * 32, pdl, |b| match ex {
            ExpertPtrs::Nvfp4 { w, s, g } => {
                b.push_args((act, x, idx, w, s, g, tk, rpe, kk, gate_cap, up_cap));
            }
            ExpertPtrs::Mxfp8 { w, s } => {
                b.push_args((act, x, idx, w, s, tk, rpe, kk, gate_cap, up_cap));
            }
        })
    }
}

/// `moe_down_{nvfp4,mxfp8}`: f32 `out[a, :rows]` = expert `idx[a]`'s down
/// projection of `act[a, :k]`, for `a < n_assign`.
///
/// # Safety
/// As [`moe_up`].
pub unsafe fn moe_down(
    ctx: &ExecutionContext,
    ex: ExpertPtrs,
    out: u64,
    act: u64,
    idx: u64,
    n_assign: usize,
    rows_per_expert: usize,
    k: usize,
    warps: u32,
    pdl: bool,
) -> Result<()> {
    let ks = kernels()?;
    let r2 = matches!(ex, ExpertPtrs::Nvfp4 { .. }) && moe_r2();
    let (f, lpr, vpc) = match ex {
        ExpertPtrs::Nvfp4 { .. } if r2 => (&ks.down2_nvfp4, DOWN_NVFP4_LPR, 32),
        ExpertPtrs::Nvfp4 { .. } => (&ks.down_nvfp4, DOWN_NVFP4_LPR, 32),
        ExpertPtrs::Mxfp8 { .. } => (&ks.down_mxfp8, DOWN_MXFP8_LPR, 16),
    };
    let rows_per_cta = (warps * 32 / lpr) as usize * if r2 { 2 } else { 1 };
    ensure!(rows_per_expert % rows_per_cta == 0 && k % (vpc * lpr as usize) == 0, "moe_down SIMT shape");
    let grid = (n_assign as u32, (rows_per_expert / rows_per_cta) as u32, 1);
    let (rpe, kk) = (rows_per_expert as u32, k as u32);
    unsafe {
        launch(ctx, f, grid, warps * 32, pdl, |b| match ex {
            ExpertPtrs::Nvfp4 { w, s, g } => {
                b.push_args((out, act, idx, w, s, g, rpe, kk));
            }
            ExpertPtrs::Mxfp8 { w, s } => {
                b.push_args((out, act, idx, w, s, rpe, kk));
            }
        })
    }
}

/// `GROUT_INKLING_MOE_R2`: the NVFP4 expert GEMVs with two rows per lane
/// group (`moe_up2_nvfp4_simt`, `moe_down2_nvfp4_simt`: one activation load
/// for both rows; the same bits). Default on; `0` turns it off.
pub fn moe_r2() -> bool {
    static R2: OnceLock<bool> = OnceLock::new();
    *R2.get_or_init(|| std::env::var("GROUT_INKLING_MOE_R2").map_or(true, |v| v != "0"))
}
