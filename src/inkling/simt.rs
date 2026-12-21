//! Tile <-> SIMT interop (cuTile 0.5 `#[cutile::foreign]` + a cuda-oxide tile
//! library). Experimental; see `src/inkling/PERF_TODO.md` ("Tile <-> SIMT").
//!
//! The SIMT side is `simt/grout_simtlib` (Rust `#[tile_export]` device
//! functions), packaged by `simt/build.sh` (a dev helper, not part of the
//! normal build) into a static `.tilelib` that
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
//! Whole SIMT kernels (`oxide-kernels/`, cuda-oxide `#[kernel]`s compiled to
//! PTX by grout's build.rs and embedded, see [`ptx_source`]) are loaded with
//! `cuda_async::load_module_from_ptx`
//! and launched with `AsyncKernelLaunchBuilder` on the caller's
//! `ExecutionContext`, so they sit on the engine's stream (and in captured
//! graphs) like any cuTile kernel:
//! - `route_topk_warp`: the whole `route_topk` on one warp per token.
//!   `GROUT_INKLING_SIMT=2` switches the engine to it.
//! - The decode glue fusion (`GROUT_INKLING_FUSE`, see `fuse`): `mix_norm_k`,
//!   `post_attn_k`, `moe_finish_k`, `prepare_k`, `msg_gate_k`, `router_k`,
//!   PDL-launched (`griddepcontrol`), Basalt's per-visit grouping.
#![allow(clippy::too_many_arguments)]

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use anyhow::{Result, anyhow};
use cutile::cuda_async::device_context::{load_module_from_ptx, with_cuda_context};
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

/// The tile library (the `GROUT_INKLING_SIMT=1` prototype only):
/// `$GROUT_SIMT_TILELIB`, else `target/simt/grout_simtlib.tilelib` (what the
/// dev helper `simt/build.sh` writes). `None` when neither exists.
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

/// The whole-kernel PTX grout's build.rs compiled from `oxide-kernels/` and
/// embedded (the `oxide-kernels` feature, with cargo-oxide installed).
#[cfg(grout_oxide_ptx)]
pub const EMBEDDED_PTX: Option<&str> =
    Some(include_str!(concat!(env!("OUT_DIR"), "/oxide_kernels.ptx")));
#[cfg(not(grout_oxide_ptx))]
pub const EMBEDDED_PTX: Option<&str> = None;

/// [`EMBEDDED_PTX`] compiled by build.rs, if it found `ptxas`.
#[cfg(grout_oxide_cubin)]
static EMBEDDED_CUBIN: Option<&[u8]> = Some(include_bytes!(concat!(env!("OUT_DIR"), "/oxide_kernels.cubin")));
#[cfg(not(grout_oxide_cubin))]
static EMBEDDED_CUBIN: Option<&[u8]> = None;

/// The whole-kernel PTX and where it came from: `$GROUT_SIMT_PTX` (a `.ptx`
/// file, for kernel development: `cargo oxide build` in a copy of
/// `oxide-kernels/`), else [`EMBEDDED_PTX`]. `None` without either; the
/// engine then runs the cuTile kernels.
pub fn ptx_source() -> Option<(&'static str, &'static str)> {
    static P: OnceLock<Option<(&'static str, &'static str)>> = OnceLock::new();
    *P.get_or_init(|| {
        if let Some(p) = std::env::var_os("GROUT_SIMT_PTX").filter(|v| !v.is_empty()) {
            let p = PathBuf::from(p);
            match std::fs::read_to_string(&p) {
                Ok(s) => {
                    let origin = format!("GROUT_SIMT_PTX={}", p.display());
                    return Some((Box::leak(s.into_boxed_str()) as &str, Box::leak(origin.into_boxed_str()) as &str));
                }
                Err(e) => eprintln!("inkling: GROUT_SIMT_PTX={}: {e}; ignoring it", p.display()),
            }
        }
        EMBEDDED_PTX.map(|s| (s, "embedded"))
    })
}

/// The whole-kernel PTX text, if any (see [`ptx_source`]).
pub fn ptx() -> Option<&'static str> {
    ptx_source().map(|(s, _)| s)
}

/// Loads the whole-kernel module: the embedded cubin, else (none, `GROUT_SIMT_CUBIN=0`, another PTX in
/// `$GROUT_SIMT_PTX`, or a GPU it is not for) the PTX, which the driver compiles in 8 s unless it is in its cache.
pub(crate) fn load_ptx_module() -> Result<Arc<Module>> {
    let ptx = ptx().ok_or_else(|| {
        anyhow!(
            "no cuda-oxide PTX: grout was built without the oxide-kernels feature or without \
             cargo-oxide (see the build warning / README), and GROUT_SIMT_PTX is not set"
        )
    })?;
    let off = std::env::var("GROUT_SIMT_CUBIN").is_ok_and(|v| v == "0");
    if let Some(cubin) = EMBEDDED_CUBIN.filter(|_| !off && EMBEDDED_PTX == Some(ptx)) {
        match with_cuda_context(0, |c| c.load_module_from_image(cubin)) {
            Ok(Ok(m)) => return Ok(m),
            Ok(Err(e)) => eprintln!("cuda-oxide kernels: the embedded cubin does not load ({e:?}); compiling the PTX"),
            Err(e) => return Err(anyhow!("{e:?}")),
        }
    }
    load_module_from_ptx(ptx, 0).map_err(|e| anyhow!("{e:?}"))
}

/// One line for the engine's startup log: which decode kernels are active.
pub fn describe_path() -> String {
    let f = fuse();
    let (q8, moe) = super::simt_gemv::gemv_mode();
    let on = |b: bool, n: &'static str| b.then_some(n);
    let fl: Vec<&str> = [
        on(f.mix, "mix"),
        on(f.post, "post"),
        on(f.finish, "finish"),
        on(f.prep, "prep"),
        on(f.gate, "gate"),
        on(f.route, "route"),
    ]
    .into_iter()
    .flatten()
    .collect();
    let gl: Vec<&str> = [on(q8, "q8"), on(moe, "moe")].into_iter().flatten().collect();
    let list = |v: &[&str]| if v.is_empty() { "off".to_string() } else { v.join(",") };
    match ptx_source() {
        Some((_, origin)) => format!(
            "inkling: cuda-oxide kernels ({origin} PTX): fusion {}, SIMT GEMVs {}, expert guess {:?}, gate2 {}",
            list(&fl),
            list(&gl),
            guess_mode(),
            gate2_on()
        ),
        None => "inkling: no cuda-oxide PTX (built without the oxide-kernels feature or \
                 cargo-oxide); decode glue and GEMVs on the cuTile kernels"
            .to_string(),
    }
}

struct SimtModule {
    _module: Arc<Module>,
    route_topk_warp: Arc<Function>,
    mix_norm: Arc<Function>,
    post_attn: Arc<Function>,
    moe_finish: Arc<Function>,
    prepare: Arc<Function>,
    msg_gate: Arc<Function>,
    router: Arc<Function>,
    router2: Arc<Function>,
    gate_down: Arc<Function>,
    gate_apply: Arc<Function>,
    expert_prefetch: Arc<Function>,
}

fn simt_module() -> Result<&'static SimtModule> {
    static M: OnceLock<std::result::Result<SimtModule, String>> = OnceLock::new();
    M.get_or_init(|| {
        let load = || -> Result<SimtModule> {
            let module = load_ptx_module()?;
            let f = |name: &str| -> Result<Arc<Function>> {
                Ok(Arc::new(module.load_function(name).map_err(|e| anyhow!("{name}: {e:?}"))?))
            };
            Ok(SimtModule {
                route_topk_warp: f("route_topk_warp")?,
                mix_norm: f("mix_norm_k")?,
                post_attn: f("post_attn_k")?,
                moe_finish: f("moe_finish_k")?,
                prepare: f("prepare_k")?,
                msg_gate: f("msg_gate_k")?,
                router: f("router_k")?,
                router2: f("router2_k")?,
                gate_down: f("gate_down_k")?,
                gate_apply: f("gate_apply_k")?,
                expert_prefetch: f("expert_prefetch_k")?,
                _module: module,
            })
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

/// `GROUT_INKLING_FUSE`: which fused whole-row SIMT kernels replace their
/// cuTile chains in short chunks (t < 16): a comma list of `mix` (depth
/// attention + input norm), `post` (post-attention conv + residual + MLP
/// depth attention + norm), `finish` (MoE combine + post-MLP conv +
/// residual), `prep` (q post + relative bias + k/v conv into the cache),
/// `gate` (a loop message gate: down + up + blend + its norm, one launch with
/// grid barriers), `route` (router GEMV + top-k in one PDL launch instead of
/// cuBLAS + `route_topk`), `all` (`mix,post,finish,prep`), or `0` / `none` /
/// `off`. Default (unset or empty): `all` when the cuda-oxide PTX is
/// available ([`ptx`]), else none. `gate` and `route` are opt-in only.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Fuse {
    pub mix: bool,
    pub post: bool,
    pub finish: bool,
    pub prep: bool,
    pub gate: bool,
    pub route: bool,
}

impl Fuse {
    // `gate` (10% slower) and `route` (no gain) stay out of `all`; see
    // src/inkling/TODO.md.
    pub const ALL: Fuse = Fuse { mix: true, post: true, finish: true, prep: true, gate: false, route: false };

    /// Parses a `GROUT_INKLING_FUSE` value; `None` for unset / empty
    /// (the default).
    pub fn parse(v: &str) -> Option<Fuse> {
        let v = v.trim();
        if v.is_empty() {
            return None;
        }
        let mut f = Fuse::default();
        for w in v.split(',').map(str::trim) {
            match w {
                "all" | "1" => f = Fuse { gate: f.gate, route: f.route, ..Fuse::ALL },
                "0" | "none" | "off" => f = Fuse::default(),
                "mix" => f.mix = true,
                "post" => f.post = true,
                "finish" => f.finish = true,
                "prep" => f.prep = true,
                "gate" => f.gate = true,
                "route" => f.route = true,
                _ => eprintln!("inkling: GROUT_INKLING_FUSE: unknown entry {w:?}"),
            }
        }
        Some(f)
    }
}

pub fn fuse() -> Fuse {
    static F: OnceLock<Fuse> = OnceLock::new();
    *F.get_or_init(|| {
        let v = std::env::var("GROUT_INKLING_FUSE").unwrap_or_default();
        Fuse::parse(&v).unwrap_or(if ptx().is_some() { Fuse::ALL } else { Fuse::default() })
    })
}

fn p<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn run(
    f: &Arc<Function>,
    name: &str,
    ctx: &ExecutionContext,
    grid: (u32, u32, u32),
    block: u32,
    pdl: bool,
    push: impl FnOnce(&mut AsyncKernelLaunchBuilder),
) -> Result<()> {
    let mut b = AsyncKernelLaunchBuilder::new(f.clone());
    push(&mut b);
    b.set_launch_config(LaunchConfig { grid_dim: grid, block_dim: (block, 1, 1), shared_mem_bytes: 0 });
    if pdl {
        // SAFETY: the fused kernels wait (`griddepcontrol.wait`) before
        // touching anything their predecessor writes.
        unsafe { b.programmatic_dependent_launch() };
    }
    unsafe { b.execute(ctx) }.map_err(|e| anyhow!("{name}: {e:?}"))
}

/// Slot-buffer geometry for the fused kernels: `st` is `[slots * t_max, H]`
/// f32, `xin` `[3 * t_max, H]` f16.
#[derive(Clone, Copy)]
pub struct Slots<'a> {
    pub st: &'a Tensor<f32>,
    pub xin: &'a Tensor<cutile::core::f16>,
    pub t_max: usize,
}

/// `mix_norm_k`: `depth_attn` for queries `q0..q0 + nq` over the blocks in
/// `block_mask` and slot `partial`, into slots `out_slot0 + q`; with
/// `norms = Some(w)` (one weight per query) also the weighted RMS norm of
/// each output into `xin` row block `q`. Grid (t, nq).
///
/// # Safety
/// Tensors must outlive the kernel (or the graph it is captured in).
pub unsafe fn mix_norm(
    ctx: &ExecutionContext,
    s: Slots,
    queries: &Tensor<f32>,
    q0: usize,
    nq: usize,
    block_mask: u32,
    partial: usize,
    out_slot0: usize,
    norms: Option<[&Tensor<cutile::core::f16>; 3]>,
    eps: f32,
    t: usize,
    pdl: bool,
) -> Result<()> {
    let m = simt_module()?;
    let (w, on) = match norms {
        Some(w) => ([p(w[0]), p(w[1]), p(w[2])], 1u32),
        None => ([0u64; 3], 0u32),
    };
    debug_assert!(on == 0 || q0 + nq <= 3);
    run(&m.mix_norm, "mix_norm_k", ctx, (t as u32, nq as u32, 1), 768, pdl, |b| {
        b.push_args((
            p(s.st),
            p(queries),
            p(s.xin),
            w[0],
            w[1],
            w[2],
            s.t_max as u32,
            block_mask,
            partial as u32,
            out_slot0 as u32,
            q0 as u32,
            on,
            eps,
        ));
    })
}

/// `post_attn_k`: post-attention conv of slot `src` (+ the residual slot
/// `h_slot` unless `boundary` is a block slot, which then receives `h_slot`)
/// into `resid`, then the MLP depth attention over `block_mask` (including
/// the boundary block) with partial `resid` into `out`, normed into `xin`
/// row block 0 when `norm` is set.
///
/// # Safety
/// As `mix_norm`.
pub unsafe fn post_attn(
    ctx: &ExecutionContext,
    s: Slots,
    query: &Tensor<f32>,
    norm: Option<&Tensor<cutile::core::f16>>,
    taps: &Tensor<f32>,
    old: &Tensor<f32>,
    new: &Tensor<f32>,
    block_mask: u32,
    boundary: Option<usize>,
    h_slot: usize,
    src: usize,
    resid: usize,
    out: usize,
    inv_div: f32,
    eps: f32,
    hist: u64,
    t: usize,
    pdl: bool,
) -> Result<()> {
    let m = simt_module()?;
    let (nw, on) = match norm {
        Some(w) => (p(w), 1u32),
        None => (0u64, 0u32),
    };
    run(&m.post_attn, "post_attn_k", ctx, (t as u32, 1, 1), 768, pdl, |b| {
        b.push_args((
            p(s.st),
            p(query),
            p(s.xin),
            nw,
            p(taps),
            p(old),
            p(new),
            s.t_max as u32,
            t as u32,
            block_mask,
            boundary.map_or(u32::MAX, |b| b as u32),
            h_slot as u32,
            src as u32,
            resid as u32,
            out as u32,
            inv_div,
            on,
            eps,
            hist,
        ));
    })
}

/// `moe_finish_k`: `moe_combine` of `expert_out` rows `pos[t, k]` weighted
/// by `topk_w` into slot `tmp`, then the post-MLP conv + residual slot
/// `resid` into slot `out`.
///
/// # Safety
/// As `mix_norm`.
pub unsafe fn moe_finish(
    ctx: &ExecutionContext,
    s: Slots,
    expert_out: &Tensor<f32>,
    topk_w: &Tensor<f32>,
    pos: &Tensor<i32>,
    taps: &Tensor<f32>,
    old: &Tensor<f32>,
    new: &Tensor<f32>,
    tmp: usize,
    resid: usize,
    out: usize,
    inv_div: f32,
    hist: u64,
    t: usize,
    pdl: bool,
) -> Result<()> {
    let m = simt_module()?;
    run(&m.moe_finish, "moe_finish_k", ctx, (t as u32, (crate::inkling::config::HIDDEN / 256) as u32, 1), 256, pdl, |b| {
        b.push_args((
            p(s.st),
            p(expert_out),
            p(topk_w),
            p(pos),
            p(taps),
            p(old),
            p(new),
            s.t_max as u32,
            t as u32,
            tmp as u32,
            resid as u32,
            out as u32,
            inv_div,
            hist,
        ));
    })
}

/// One head's key or value side for `prepare`: the projection output
/// (`[t, ld]`, dynamic taps at column 1024), the lag-major conv weight, the
/// conv states (this parity, the other), the f16 cache, and the int8 codes +
/// scales.
pub struct PrepKv<'a> {
    pub src: &'a Tensor<f32>,
    pub wl: &'a Tensor<f32>,
    pub old: &'a Tensor<f32>,
    pub new: &'a Tensor<f32>,
    pub cache: &'a Tensor<cutile::core::f16>,
    pub codes: &'a Tensor<i8>,
    pub scales: &'a Tensor<cutile::core::f16>,
    /// Verify's conv history rows of this conv (0: none).
    pub hist: u64,
}

/// Scalars of `prepare`.
pub struct PrepArgs {
    pub dynamic: bool,
    pub q8: bool,
    pub ring: u32,
    pub log_scale: bool,
    pub inv_div: f32,
    pub eps: f32,
    pub qk_thr: f32,
    pub rel_thr: f32,
    pub alpha: f32,
    pub inv_n_floor: f32,
}

/// `prepare_k`: `q_post` + `rel_table` + both `kv_conv_cache`s of `t` rows
/// in one launch (grid (t, 8 KV heads)).
///
/// # Safety
/// As `mix_norm`.
pub unsafe fn prepare(
    ctx: &ExecutionContext,
    qs: &Tensor<f32>,
    q_scale: &Tensor<cutile::core::f16>,
    rel_scale: &Tensor<cutile::core::f16>,
    rel_proj: &Tensor<cutile::core::f16>,
    q16: &Tensor<cutile::core::f16>,
    rel: &Tensor<f32>,
    pos: &Tensor<i32>,
    k: PrepKv,
    v: PrepKv,
    a: PrepArgs,
    t: usize,
    pdl: bool,
) -> Result<()> {
    let m = simt_module()?;
    let qs_ld = qs.shape()[1] as u32;
    let kv_ld = k.src.shape()[1] as u32;
    let rows16 = k.cache.shape()[1] as u32;
    let rows8 = k.codes.shape()[1] as u32;
    run(&m.prepare, "prepare_k", ctx, (t as u32, 8, 1), 544, pdl, |b| {
        b.push_args((
            p(qs),
            p(q_scale),
            p(rel_scale),
            p(rel_proj),
            p(q16),
            p(rel),
            p(pos),
            p(k.src),
            p(v.src),
            p(k.wl),
            p(v.wl),
            p(k.old),
            p(k.new),
            p(v.old),
            p(v.new),
            p(k.cache),
            p(v.cache),
            p(k.codes),
            p(v.codes),
            p(k.scales),
            p(v.scales),
        ));
        b.push_args((
            qs_ld,
            kv_ld,
            a.dynamic as u32,
            a.q8 as u32,
            rows16,
            rows8,
            a.ring,
            t as u32,
            a.log_scale as u32,
            a.inv_div,
            a.eps,
            a.qk_thr,
            a.rel_thr,
            a.alpha,
            a.inv_n_floor,
            k.hist,
            v.hist,
        ));
    })
}

/// Rows a `msg_gate_k` launch takes at most: its grid barriers need every
/// CTA of a row resident, and 2 x 64 CTAs (288 threads, ~80 registers) fit
/// one wave beside the other branches' gates.
pub const MSG_GATE_MAX_ROWS: usize = 2;

/// Per-stream scratch of `msg_gate_k` (one per graph branch that runs a
/// gate): partial sums of squares `[t_max, 64]` and barrier words
/// `[t_max, 4]` (zeroed once; each barrier leaves its count at zero).
pub struct GateScratch {
    pub part: Arc<Tensor<f32>>,
    pub bar: Arc<Tensor<i32>>,
    /// `gate_apply_k`'s per-row last-CTA counters.
    pub cnt: Arc<Tensor<i32>>,
}

impl GateScratch {
    pub fn new(stream: &Arc<cutile::cuda_core::Stream>, t_max: usize) -> Result<Self> {
        use cutile::cuda_async::device_operation::DeviceOp;
        let part = cutile::api::zeros::<f32>(&[t_max, 64]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
        let bar = cutile::api::zeros::<i32>(&[t_max, 4]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
        let cnt = cutile::api::zeros::<i32>(&[t_max]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
        Ok(Self { part: Arc::new(part), bar: Arc::new(bar), cnt: Arc::new(cnt) })
    }
}

/// `msg_gate_k`: message gate (`down` `[64, 2 * half]` f16, `forget` /
/// `gain` `[H, 64]` f32) of slots `h_slot`, `m_slot` into `out_slot`, and
/// with `norm = Some((w, blk))` its weighted RMS norm into `xin` row block
/// `blk`. `g64` `[t_max, 64]` and `scr` must be private to the stream.
///
/// # Safety
/// As `mix_norm`; at most one launch per `scr` in flight.
pub unsafe fn msg_gate(
    ctx: &ExecutionContext,
    s: Slots,
    down: &Tensor<cutile::core::f16>,
    forget: &Tensor<f32>,
    gain: &Tensor<f32>,
    norm: Option<(&Tensor<cutile::core::f16>, usize)>,
    g64: &Tensor<f32>,
    scr: &GateScratch,
    h_slot: usize,
    m_slot: usize,
    out_slot: usize,
    eps: f32,
    t: usize,
    pdl: bool,
) -> Result<()> {
    let m = simt_module()?;
    let (nw, blk, on) = match norm {
        Some((w, b)) => (p(w), b as u32, 1u32),
        None => (0u64, 0u32, 0u32),
    };
    let ld = down.shape()[1] as u32;
    // 64 CTAs a row must be co-resident (grid barriers): one wave.
    anyhow::ensure!(t <= MSG_GATE_MAX_ROWS, "msg_gate_k: {t} rows");
    run(&m.msg_gate, "msg_gate_k", ctx, (64, t as u32, 1), 288, pdl, |b| {
        b.push_args((
            p(s.st),
            p(s.xin),
            p(down),
            p(forget),
            p(gain),
            nw,
            p(g64),
            p(&scr.part),
            p(&scr.bar),
            s.t_max as u32,
            h_slot as u32,
            m_slot as u32,
            out_slot as u32,
            blk,
            ld,
            ld / 2,
            on,
            eps,
        ));
    })
}

/// `router_k`: `logits[t] = router . xin[t]` (f16 `[128, H]` weights, f16
/// input rows `xin` `0..t`) and the top-8 routing of each row
/// (`route_topk_warp`'s arithmetic). `cnt`: `[t_max]` zeroed counters,
/// private to the stream.
///
/// # Safety
/// As `mix_norm`.
pub unsafe fn router(
    ctx: &ExecutionContext,
    idx_out: &Tensor<i32>,
    w_out: &Tensor<f32>,
    logits: &Tensor<f32>,
    router: &Tensor<cutile::core::f16>,
    bias: &Tensor<f32>,
    xin: &Tensor<cutile::core::f16>,
    cnt: &Tensor<i32>,
    route_scale: f32,
    t: usize,
    pdl: bool,
) -> Result<()> {
    let m = simt_module()?;
    run(&m.router, "router_k", ctx, (16, t as u32, 1), 256, pdl, |b| {
        b.push_args((p(idx_out), p(w_out), p(logits), p(router), p(bias), p(xin), p(cnt), route_scale));
    })
}

/// `router2_k`: [`router`] for this visit plus the guess of the next
/// visit's experts (its router `grouter` / `gbias` on this visit's MLP
/// input `xin`) into `gidx` (`[t, 8]`; `gw`, `glogits` scratch; `gcnt` its
/// own `[t]` counters).
///
/// # Safety
/// As [`router`]; the guess buffers are written by the kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn router2(
    ctx: &ExecutionContext,
    idx_out: &Tensor<i32>,
    w_out: &Tensor<f32>,
    logits: &Tensor<f32>,
    router: &Tensor<cutile::core::f16>,
    bias: &Tensor<f32>,
    cnt: &Tensor<i32>,
    gidx: u64,
    gw: &Tensor<f32>,
    glogits: &Tensor<f32>,
    grouter: &Tensor<cutile::core::f16>,
    gbias: &Tensor<f32>,
    gcnt: &Tensor<i32>,
    xin: &Tensor<cutile::core::f16>,
    route_scale: f32,
    t: usize,
    pdl: bool,
) -> Result<()> {
    let m = simt_module()?;
    run(&m.router2, "router2_k", ctx, (32, t as u32, 1), 256, pdl, |b| {
        b.push_args((p(idx_out), p(w_out), p(logits), p(router), p(bias), p(cnt), gidx, p(gw), p(glogits), p(grouter), p(gbias), p(gcnt), p(xin), route_scale));
    })
}

/// `expert_prefetch_k`: L2 prefetch of `n` experts listed at `gidx` (device
/// `[rows, 8]` i32; expert `i` is entry `i % kpr` of row `i / kpr`), up to four per-expert ranges `(base, bytes)` (the
/// expert's range starts at `base + e * bytes`; `bytes == 0` skips it).
///
/// # Safety
/// The ranges must lie inside live allocations for every listed expert.
pub unsafe fn expert_prefetch(ctx: &ExecutionContext, gidx: u64, n: usize, kpr: usize, ranges: [(u64, u64); 4], pdl: bool) -> Result<()> {
    let m = simt_module()?;
    let [r0, r1, r2, r3] = ranges;
    run(&m.expert_prefetch, "expert_prefetch_k", ctx, (n as u32, 4, 1), 128, pdl, |b| {
        b.push_args((gidx, r0.0, r1.0, r2.0, r3.0, r0.1 as u32, r1.1 as u32, r2.1 as u32, r3.1 as u32, kpr as u32));
    })
}

/// `GROUT_INKLING_GUESS`: L2 prefetch of each decode visit's guessed
/// experts (the visit's router on the previous visit's MLP input, Basalt's
/// guess, `router2_k` beside the visit before's router), on its own stream
/// so it streams while the glue before the experts runs (fork point:
/// [`guess_at`]). `up` (gate/up weights + scales; the default with the
/// cuda-oxide PTX), `all` (+ down: slower), `router` (only `router2_k`, no
/// prefetch), `0` / `off` (cuBLAS router + `route_topk`, or `router_k` with
/// `GROUT_INKLING_FUSE=route`). The prefetch needs the graph branches
/// (`GROUT_INKLING_BRANCHES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Guess {
    Off,
    /// `router2_k` only (the guess without the prefetch; for measuring).
    Router,
    Up,
    All,
}

pub fn guess_mode() -> Guess {
    static G: OnceLock<Guess> = OnceLock::new();
    *G.get_or_init(|| match std::env::var("GROUT_INKLING_GUESS").unwrap_or_default().trim() {
        "up" | "1" => Guess::Up,
        "all" => Guess::All,
        "router" => Guess::Router,
        "" if ptx().is_some() => Guess::Up,
        "" | "0" | "off" | "none" => Guess::Off,
        v => {
            eprintln!("inkling: GROUT_INKLING_GUESS: unknown value {v:?}");
            Guess::Off
        }
    })
}

/// `GROUT_INKLING_GUESS_AT`: where the guess prefetch forks off, `qkv`
/// (after the projections), `attn` (after the attention, default), `o`
/// (after the output projection). 2026-11-30, tg128 d0/4K/32K t/s: qkv
/// 238 / 222 / 200 (it slows the attention's KV reads), attn 245 / 232 /
/// 209, o 242 / 229 / 207, no guess 235 / 223 / 202.
pub fn guess_at() -> u32 {
    static G: OnceLock<u32> = OnceLock::new();
    *G.get_or_init(|| match std::env::var("GROUT_INKLING_GUESS_AT").unwrap_or_default().trim() {
        "qkv" => 0,
        "o" => 2,
        _ => 1,
    })
}

/// `GROUT_INKLING_GUESS_VERIFY`: the expert guess prefetch also for verify
/// rounds of up to this many rows (default 8; 0: decode only). 2026-11-30
/// at 2.6K: r2 6.06 -> 5.98 ms, r4 7.52 -> 7.45, r8 unchanged (8 rows),
/// 16 experts in all (`GROUT_INKLING_GUESS_N=16`) slower at every size.
/// With the streaming tensor-core verify MoE (round 3, ms at 2.6K / 65K /
/// 200K): none -> up to 4 rows r2 6.37 / 7.52 / 8.96 -> 6.22 / 7.30 / 8.79;
/// up to 8 rows r5 -0.09, r6 -0.10, r8 -0.12 to -0.14 at every depth; 16
/// rows +0.2 (so 8).
pub fn guess_verify_rows() -> usize {
    static G: OnceLock<usize> = OnceLock::new();
    *G.get_or_init(|| std::env::var("GROUT_INKLING_GUESS_VERIFY").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}

/// `GROUT_INKLING_GUESS_N`: experts a verify round's guess prefetches in
/// all (each row's best `n / rows`; default 8).
pub fn guess_n() -> usize {
    static G: OnceLock<usize> = OnceLock::new();
    *G.get_or_init(|| std::env::var("GROUT_INKLING_GUESS_N").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}

/// The message gate as two launches (`gate_down_k`, then `gate_apply_k`
/// with the norm done by the row's last CTA): same contract as [`msg_gate`]
/// without grid barriers.
///
/// # Safety
/// As [`msg_gate`].
pub unsafe fn msg_gate2(
    ctx: &ExecutionContext,
    s: Slots,
    down: &Tensor<cutile::core::f16>,
    forget: &Tensor<f32>,
    gain: &Tensor<f32>,
    norm: Option<(&Tensor<cutile::core::f16>, usize)>,
    g64: &Tensor<f32>,
    scr: &GateScratch,
    h_slot: usize,
    m_slot: usize,
    out_slot: usize,
    eps: f32,
    t: usize,
    pdl: bool,
) -> Result<()> {
    let m = simt_module()?;
    let (nw, blk, on) = match norm {
        Some((w, b)) => (p(w), b as u32, 1u32),
        None => (0u64, 0u32, 0u32),
    };
    let ld = down.shape()[1] as u32;
    let tm = s.t_max as u32;
    run(&m.gate_down, "gate_down_k", ctx, (64, t as u32, 1), 288, pdl, |b| {
        b.push_args((p(s.st), p(down), p(g64), tm, h_slot as u32, m_slot as u32, ld, ld / 2, eps));
    })?;
    run(&m.gate_apply, "gate_apply_k", ctx, (64, t as u32, 1), 288, pdl, |b| {
        b.push_args((
            p(s.st),
            p(s.xin),
            p(forget),
            p(gain),
            nw,
            p(g64),
            p(&scr.part),
            p(&scr.cnt),
            tm,
            h_slot as u32,
            m_slot as u32,
            out_slot as u32,
            blk,
            on,
            eps,
        ));
    })
}

/// `GROUT_INKLING_GATE2`: the two-launch SIMT message gate ([`msg_gate2`])
/// for per-row chunks. Default on with the PTX; `0` turns it off.
pub fn gate2_on() -> bool {
    static G: OnceLock<bool> = OnceLock::new();
    *G.get_or_init(|| ptx().is_some() && std::env::var("GROUT_INKLING_GATE2").map_or(true, |v| v != "0"))
}


/// `GROUT_INKLING_PF_DOWN`: once a decode visit's experts are routed, an
/// L2 prefetch of their down weights on
/// the prefetch stream: it streams while the gate/up GEMV reads the guessed
/// experts from L2. Default on (with the guess); `0` turns it off.
/// 2026-11-30 tg128 d0 / 4K / 32K: 261.4 / 247.6 / 221.7 -> 266.9 / 252.6
/// / 225.4. On 2-4 verify rows it lost 0.1 ms a round, so decode only.
pub fn pf_down() -> bool {
    static P: OnceLock<bool> = OnceLock::new();
    *P.get_or_init(|| std::env::var("GROUT_INKLING_PF_DOWN").map_or(true, |v| v != "0"))
}
