//! Tile <-> SIMT interop (cuTile 0.5 `#[cutile::foreign]` + a cuda-oxide tile
//! library). Experimental; see `src/inkling/PERF_TODO.md` ("Tile <-> SIMT").
//!
//! The SIMT side is `simt/grout_simtlib` (Rust `#[tile_export]` device
//! functions), packaged by `simt/build.sh` into a static `.tilelib` that
//! `tileiras --preview=simt -l` links into each kernel here. The kernels live
//! in their own module: a `#[cutile::module]` that declares a foreign
//! function threads an extra ordering token through its kernels, so the
//! declarations stay out of `inkling_kernels`.
//!
//! - `route_topk_simt`: `route_topk` with the top-8 selection done by one warp
//!   (`topk8_128`: `redux.sync.max` + ballot per round instead of three block
//!   reductions). The sigmoid, the weight sum and the scaling stay in tile
//!   code, so the result is bit-identical to `route_topk`.
//!   `GROUT_INKLING_SIMT=1` switches the engine to it.
//! - `simt_*_probe`: toolchain probes for the tests (`tests/inkling_simt.rs`).
//!
//! Whole SIMT kernels (`simt/grout_simtk`, cuda-oxide `#[kernel]`s compiled to
//! PTX by `simt/build.sh`) are loaded with `cuda_async::load_module_from_ptx`
//! and launched with `AsyncKernelLaunchBuilder` on the caller's
//! `ExecutionContext`, so they sit on the engine's stream (and in captured
//! graphs) like any cuTile kernel:
//! - `route_topk_warp`: the whole `route_topk` on one warp per token.
//!   `GROUT_INKLING_SIMT=2` switches the engine to it.
#![allow(clippy::too_many_arguments)]

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use anyhow::{Result, anyhow};
use cutile::cuda_async::device_context::load_module_from_ptx;
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_async::launch::AsyncKernelLaunchBuilder;
use cutile::cuda_core::{Function, LaunchConfig, Module};
use cutile::tensor::Tensor;
use cutile::tile_kernel::{CompileOptions, TileLibrarySpec};

#[cutile::module]
pub mod simt_kernels {
    use cutile::core::*;

    /// `max(x, 0)` per element (128 independent SIMT invocations).
    #[cutile::foreign]
    pub unsafe fn relu128(x: Tile<f32, { [128] }>) -> Tile<f32, { [128] }>;

    /// Sum over each warp's 32 elements (warp shuffles; `sync = "warp"`).
    #[cutile::foreign]
    pub unsafe fn warp_sum128(x: Tile<f32, { [128] }>) -> Tile<f32, { [128] }>;

    /// Top-8 of 128 by `sel`, ties to the lower index: element k < 8 of the
    /// results is the k-th expert and its `sc`; the rest are zero.
    #[cutile::foreign]
    pub unsafe fn topk8_128(
        sel: Tile<f32, { [128] }>,
        sc: Tile<f32, { [128] }>,
        #[inout] ids: Tile<i32, { [128] }>,
        #[inout] ws: Tile<f32, { [128] }>,
    ) -> (Tile<i32, { [128] }>, Tile<f32, { [128] }>);

    /// Probe: `out = relu(x)` and `sums = warp_sum(x)` over one [128] tile.
    #[cutile::entry(print_ir = false)]
    unsafe fn simt_probe(
        out: &Tensor<f32, { [-1] }>,
        sums: &Tensor<f32, { [-1] }>,
        x: &Tensor<f32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: Tile<f32, { [128] }> = x.partition(const_shape![128]).load([pid.0]);
        let r: Tile<f32, { [128] }> = unsafe { relu128(t) };
        let s: Tile<f32, { [128] }> = unsafe { warp_sum128(t) };
        let mut op = unsafe { out.partition_full_mut(const_shape![128]) };
        op.store(r, [pid.0]);
        let mut sp = unsafe { sums.partition_full_mut(const_shape![128]) };
        sp.store(s, [pid.0]);
    }

    /// Probe: `simt_probe`'s relu under PDL (`gdc_wait_tko` first, the
    /// activations token-ordered after it), launched with
    /// `programmatic_dependent_launch`.
    #[cutile::entry(print_ir = false)]
    unsafe fn simt_probe_pdl(out: &Tensor<f32, { [-1] }>, x: &Tensor<f32, { [-1] }>) {
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe {
            out.set_token(tok);
            x.set_token(tok);
        }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: Tile<f32, { [128] }> = x.partition(const_shape![128]).load([pid.0]);
        let r: Tile<f32, { [128] }> = unsafe { relu128(t) };
        let one: Tile<f32, { [128] }> = constant(1.0f32, const_shape![128]);
        let mut op = unsafe { out.partition_full_mut(const_shape![128]) };
        op.store(r + one, [pid.0]);
    }

    /// `inkling_kernels::route_topk` with the selection on one warp. Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn route_topk_simt(
        idx_out: &Tensor<i32, { [-1, -1] }>,
        w_out: &Tensor<f32, { [-1, -1] }>,
        logits: &Tensor<f32, { [-1, -1] }>,
        bias: &Tensor<f32, { [-1] }>,
        route_scale: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let lg: Tile<f32, { [1, 128] }> = logits.partition(const_shape![1, 128]).load([t, 0i32]);
        let lg: Tile<f32, { [128] }> = lg.reshape(const_shape![128]);
        let one: Tile<f32, { [128] }> = constant(1.0f32, const_shape![128]);
        let zero: Tile<f32, { [128] }> = constant(0.0f32, const_shape![128]);
        let sc: Tile<f32, { [128] }> = true_div(one, one + exp(zero - lg));
        let b: Tile<f32, { [128] }> = bias.partition(const_shape![128]).load([0i32]);
        let sel: Tile<f32, { [128] }> = sc + b;
        let ids0: Tile<i32, { [128] }> = constant(0i32, const_shape![128]);
        let (ids, ws) = unsafe { topk8_128(sel, sc, ids0, zero) };
        // Elements 8.. are zero: fold [16, 8] onto its first row (exact).
        let ids8: Tile<i32, { [8] }> = reduce_sum(ids.reshape(const_shape![16, 8]), 0i32);
        let ws8: Tile<f32, { [8] }> = reduce_sum(ws.reshape(const_shape![16, 8]), 0i32);
        let wsum: Tile<f32, { [1] }> = reduce_sum(ws8, 0i32);
        let wsum_s: f32 = tile_to_scalar(wsum.reshape(const_shape![]));
        let wsum: f32 = wsum_s + 1.0e-20f32;
        let f: f32 = route_scale / wsum;
        let fb: Tile<f32, { [8] }> = broadcast_scalar(f, const_shape![8]);
        let ws8: Tile<f32, { [8] }> = ws8 * fb;
        let mut ip = unsafe { idx_out.partition_full_mut(const_shape![1, 8]) };
        let mut wp = unsafe { w_out.partition_full_mut(const_shape![1, 8]) };
        ip.store(ids8.reshape(const_shape![1, 8]), [t, 0i32]);
        wp.store(ws8.reshape(const_shape![1, 8]), [t, 0i32]);
    }

    /// `route_topk_simt` compiled for a one-warp CTA (`num_worker_warps_per_cta = 1`).
    #[cutile::entry(print_ir = false, optimization_hints = (sm_120 = (num_worker_warps_per_cta = 1,),))]
    unsafe fn route_topk_simt_w1(
        idx_out: &Tensor<i32, { [-1, -1] }>,
        w_out: &Tensor<f32, { [-1, -1] }>,
        logits: &Tensor<f32, { [-1, -1] }>,
        bias: &Tensor<f32, { [-1] }>,
        route_scale: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let lg: Tile<f32, { [1, 128] }> = logits.partition(const_shape![1, 128]).load([t, 0i32]);
        let lg: Tile<f32, { [128] }> = lg.reshape(const_shape![128]);
        let one: Tile<f32, { [128] }> = constant(1.0f32, const_shape![128]);
        let zero: Tile<f32, { [128] }> = constant(0.0f32, const_shape![128]);
        let sc: Tile<f32, { [128] }> = true_div(one, one + exp(zero - lg));
        let b: Tile<f32, { [128] }> = bias.partition(const_shape![128]).load([0i32]);
        let sel: Tile<f32, { [128] }> = sc + b;
        let ids0: Tile<i32, { [128] }> = constant(0i32, const_shape![128]);
        let (ids, ws) = unsafe { topk8_128(sel, sc, ids0, zero) };
        // Elements 8.. are zero: fold [16, 8] onto its first row (exact).
        let ids8: Tile<i32, { [8] }> = reduce_sum(ids.reshape(const_shape![16, 8]), 0i32);
        let ws8: Tile<f32, { [8] }> = reduce_sum(ws.reshape(const_shape![16, 8]), 0i32);
        let wsum: Tile<f32, { [1] }> = reduce_sum(ws8, 0i32);
        let wsum_s: f32 = tile_to_scalar(wsum.reshape(const_shape![]));
        let wsum: f32 = wsum_s + 1.0e-20f32;
        let f: f32 = route_scale / wsum;
        let fb: Tile<f32, { [8] }> = broadcast_scalar(f, const_shape![8]);
        let ws8: Tile<f32, { [8] }> = ws8 * fb;
        let mut ip = unsafe { idx_out.partition_full_mut(const_shape![1, 8]) };
        let mut wp = unsafe { w_out.partition_full_mut(const_shape![1, 8]) };
        ip.store(ids8.reshape(const_shape![1, 8]), [t, 0i32]);
        wp.store(ws8.reshape(const_shape![1, 8]), [t, 0i32]);
    }
}

/// The tile library: `$GROUT_SIMT_TILELIB`, else `target/simt/grout_simtlib.tilelib`
/// (what `simt/build.sh` writes). `None` when neither exists.
pub fn tilelib_path() -> Option<PathBuf> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        let p = std::env::var_os("GROUT_SIMT_TILELIB")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/simt/grout_simtlib.tilelib")
            });
        p.is_file().then_some(p)
    })
    .clone()
}

/// Compile options linking the tile library into a launch.
pub fn with_tilelib() -> Result<CompileOptions> {
    let p = tilelib_path().ok_or_else(|| {
        anyhow::anyhow!("SIMT tile library not found: run simt/build.sh or set GROUT_SIMT_TILELIB")
    })?;
    Ok(CompileOptions::new().tile_library(TileLibrarySpec::new(p)))
}

/// `GROUT_INKLING_SIMT`: 0 (default) the tile kernels, 1 the tile-library
/// call (`route_topk_simt`), 2 the whole SIMT kernel (`route_topk_warp`).
pub fn simt_mode() -> u32 {
    static MODE: OnceLock<u32> = OnceLock::new();
    *MODE.get_or_init(|| {
        std::env::var("GROUT_INKLING_SIMT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    })
}

/// The whole-kernel PTX: `$GROUT_SIMT_PTX`, else `target/simt/grout_simtk.ptx`.
pub fn ptx_path() -> Option<PathBuf> {
    let p = std::env::var_os("GROUT_SIMT_PTX").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/simt/grout_simtk.ptx")
    });
    p.is_file().then_some(p)
}

struct SimtModule {
    _module: Arc<Module>,
    route_topk_warp: Arc<Function>,
}

fn simt_module() -> Result<&'static SimtModule> {
    static M: OnceLock<std::result::Result<SimtModule, String>> = OnceLock::new();
    M.get_or_init(|| {
        let load = || -> Result<SimtModule> {
            let p = ptx_path().ok_or_else(|| {
                anyhow!("SIMT PTX not found: run simt/build.sh or set GROUT_SIMT_PTX")
            })?;
            let ptx = std::fs::read_to_string(&p)?;
            let module = load_module_from_ptx(&ptx, 0).map_err(|e| anyhow!("{e:?}"))?;
            let f = module.load_function("route_topk_warp").map_err(|e| anyhow!("{e:?}"))?;
            Ok(SimtModule { _module: module, route_topk_warp: Arc::new(f) })
        };
        load().map_err(|e| format!("{e:#}"))
    })
    .as_ref()
    .map_err(|e| anyhow!("{e}"))
}

/// Enqueues `route_topk_warp` (same contract as `inkling_kernels::route_topk`
/// over `t` tokens) on `ctx`'s stream.
///
/// # Safety
/// The tensors must be `[t, 8]` i32, `[t, 8]` f32, `[t, 128]` f32 and `[128]`
/// f32, alive until the kernel completes (or the graph it is captured in is
/// last replayed).
pub unsafe fn route_topk_warp(
    ctx: &ExecutionContext,
    idx_out: &Tensor<i32>,
    w_out: &Tensor<f32>,
    logits: &Tensor<f32>,
    bias: &Tensor<f32>,
    route_scale: f32,
    t: usize,
) -> Result<()> {
    let m = simt_module()?;
    let ptr = |p: u64| p;
    let mut b = AsyncKernelLaunchBuilder::new(m.route_topk_warp.clone());
    b.push_args((
        ptr(idx_out.device_pointer().cu_deviceptr()),
        ptr(w_out.device_pointer().cu_deviceptr()),
        ptr(logits.device_pointer().cu_deviceptr()),
        ptr(bias.device_pointer().cu_deviceptr()),
        route_scale,
        t as u32,
    ));
    b.set_launch_config(LaunchConfig {
        grid_dim: (t.div_ceil(4) as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    });
    unsafe { b.execute(ctx) }.map_err(|e| anyhow!("route_topk_warp: {e:?}"))
}
