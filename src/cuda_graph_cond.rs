//! One CUDA graph for many length regimes: a device-side router picks the
//! body (plans/done/PLAN_NEMOTRON_DECISION_ZERO_WARMUP_GRAPHS.md §2.3 Option B / Phase 3).
//!
//! [`ConditionalGraph`] is a top-level graph of two parts:
//!
//! 1. a one-thread **router** kernel node that reads the length `t` from a
//!    1-word device buffer (`d_t`, i32 or f32) and sets the conditional
//!    handle(s) to the index of the first regime whose upper bound is `>= t`;
//! 2. a **conditional** node (`CU_GRAPH_COND_TYPE_SWITCH`, CUDA >= 12.8) whose
//!    child bodies `0..n` are filled by stream capture
//!    (`cuStreamBeginCaptureToGraph`) through a caller closure
//!    `FnMut(&ExecutionContext, regime) -> Result<()>` -- the same closures
//!    [`crate::inkling::engine::RawGraph::capture`]-style callers already
//!    write (cuTile launches through grout's `ExecutionContext`, memsets,
//!    D2D copies). Fallback [`CondKind::Ifs`]: one size-1 `IF` node per
//!    regime, all depending on the router, which sets exactly one handle
//!    (CUDA >= 12.4).
//!
//! The caller writes `t` into `d_t` (stream-ordered, before the launch) and
//! launches the one executable graph for every `t` in `1..=bounds[n-1]`; no
//! re-instantiation, no host-side regime selection. A `t` outside every
//! regime (`t < 1` or `t > bounds[n-1]`) runs no body.
//!
//! The router is `cuda_graph_cond/router.cu`, committed as PTX
//! (`router.ptx`, regenerate with the commands in the .cu) and JIT-compiled by
//! the driver at first use. `cudaGraphSetConditional` is a CUDA device
//! runtime builtin that the driver resolves at module load (the PTX only has
//! `.extern .func cudaGraphSetConditional`; `ptxas` / `cuModuleLoadData`
//! link it without libcudadevrt), so neither nvcc nor the toolkit's
//! libcudadevrt is needed at build or run time.
//!
//! Body constraints (CUDA): kernel, memset, memcpy, empty, child-graph and
//! conditional nodes only (no event record/wait, host or alloc nodes), all
//! on the stream's context. Everything referenced by the bodies must outlive
//! the graph (same contract as `RawGraph`).
//!
//! [`PlainGraph`] is the host-dispatched alternative (Option A): one
//! captured graph per regime, launched through the driver.

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::{Function, IntoResult, Module, Stream, sys as cu_sys};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

/// Most regimes one graph can route between (the router's fixed parameter block).
pub const MAX_REGIMES: usize = 8;

const ROUTER_PTX: &str = include_str!("cuda_graph_cond/router.ptx");

/// How the router selects the body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CondKind {
    /// One `SWITCH` conditional node (CUDA >= 12.8).
    Switch,
    /// One size-1 `IF` node per regime, in parallel after the router (CUDA >= 12.4).
    Ifs,
}

impl CondKind {
    /// `Switch` when the driver supports it, else `Ifs`; `None` before CUDA 12.4.
    pub fn best_supported() -> Option<CondKind> {
        let v = driver_version()?;
        if v >= 12080 {
            Some(CondKind::Switch)
        } else if v >= 12040 {
            Some(CondKind::Ifs)
        } else {
            None
        }
    }
}

/// Element type of the length word `d_t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LenType {
    I32,
    /// Truncated toward zero.
    F32,
}

/// `cuDriverGetVersion` (e.g. 13020), if the driver answers.
pub fn driver_version() -> Option<i32> {
    let mut v = 0i32;
    // SAFETY: out-pointer to a local.
    unsafe { cu_sys::cuDriverGetVersion(&mut v) }.result().ok()?;
    Some(v)
}

/// Must match `RouterParams` in router.cu.
#[repr(C)]
#[derive(Clone, Copy)]
struct RouterParams {
    handles: [u64; MAX_REGIMES],
    bounds: [u32; MAX_REGIMES],
    n: u32,
    is_f32: u32,
    mode: u32,
    pad: u32,
}
const _: () = assert!(std::mem::size_of::<RouterParams>() == 112);

/// The router function for a device (the module is loaded once per device).
fn router_fn(device: usize) -> Result<Arc<Function>> {
    static LOADED: Mutex<Vec<(usize, Arc<Module>, Arc<Function>)>> = Mutex::new(Vec::new());
    let mut l = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, f)) = l.iter().find(|e| e.0 == device) {
        return Ok(f.clone());
    }
    let m = cutile::cuda_async::device_context::load_module_from_ptx(ROUTER_PTX, device)
        .map_err(|e| anyhow!("loading the conditional-graph router PTX: {e:?}"))?;
    let f = Arc::new(m.load_function("grout_cond_router").map_err(|e| anyhow!("grout_cond_router: {e:?}"))?);
    l.push((device, m, f.clone()));
    Ok(f)
}

fn check(r: cu_sys::CUresult, what: &'static str) -> Result<()> {
    r.result().map_err(|e| anyhow!("{what} failed: {e:?}"))
}

/// Owns a CUgraph until it is handed over.
struct GraphGuard(cu_sys::CUgraph);

impl Drop for GraphGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = cu_sys::cuGraphDestroy(self.0);
            }
        }
    }
}

/// Captures `record`'s work on `stream` into the existing (empty) graph
/// `into` (a conditional body). Returns the capture's ExecutionContext: keep
/// it alive until the graph has been uploaded and the stream synchronized.
fn capture_into(
    stream: &Arc<Stream>,
    into: cu_sys::CUgraph,
    record: impl FnOnce(&ExecutionContext) -> Result<()>,
) -> Result<ExecutionContext> {
    let ctx = ExecutionContext::new(stream.clone());
    let s = stream.cu_stream();
    stream.context().bind_to_thread().map_err(|e| anyhow!("bind context: {e:?}"))?;
    unsafe {
        check(
            cu_sys::cuStreamBeginCaptureToGraph(
                s,
                into,
                std::ptr::null(),
                std::ptr::null(),
                0,
                cu_sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED,
            ),
            "cuStreamBeginCaptureToGraph",
        )?;
    }
    let recorded = record(&ctx);
    let mut out: cu_sys::CUgraph = std::ptr::null_mut();
    let ended = unsafe { cu_sys::cuStreamEndCapture(s, &mut out) }.result();
    recorded.context("conditional body capture failed")?;
    ended.map_err(|e| anyhow!("cuStreamEndCapture failed: {e:?}"))?;
    ensure!(out == into, "capture ended into a different graph");
    Ok(ctx)
}

fn count_nodes(g: cu_sys::CUgraph) -> usize {
    let mut n: usize = 0;
    // SAFETY: valid graph; a null node array returns the count only.
    let _ = unsafe { cu_sys::cuGraphGetNodes(g, std::ptr::null_mut(), &mut n) };
    n
}

fn instantiate(stream: &Stream, graph: cu_sys::CUgraph) -> Result<cu_sys::CUgraphExec> {
    let mut exec: cu_sys::CUgraphExec = std::ptr::null_mut();
    unsafe {
        check(cu_sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0), "cuGraphInstantiate")?;
        if let Err(e) = cu_sys::cuGraphUpload(exec, stream.cu_stream()).result() {
            let _ = cu_sys::cuGraphExecDestroy(exec);
            bail!("cuGraphUpload failed: {e:?}");
        }
    }
    Ok(exec)
}

/// A conditional graph: one launch runs the body of `t`'s regime, `t` read
/// on the device. See the module docs.
pub struct ConditionalGraph {
    graph: cu_sys::CUgraph,
    exec: cu_sys::CUgraphExec,
    bounds: Vec<u32>,
    kind: CondKind,
    body_nodes: Vec<usize>,
    _router: Arc<Function>,
}

// SAFETY: opaque driver handles; the driver API is thread safe.
unsafe impl Send for ConditionalGraph {}
unsafe impl Sync for ConditionalGraph {}

impl ConditionalGraph {
    /// Builds and instantiates the graph. `bounds` are the regimes' inclusive
    /// upper bounds, strictly ascending (regime `i` = `bounds[i-1]+1..=bounds[i]`,
    /// regime 0 starts at 1), at most [`MAX_REGIMES`]. `d_t` is the device
    /// address of the length word (it must outlive the graph). `body(ctx, i)`
    /// enqueues regime `i`'s work on `ctx` (captured, not run); it is called
    /// once per regime in order. The stream must be idle and not capturing.
    pub fn build(
        stream: &Arc<Stream>,
        d_t: u64,
        len_type: LenType,
        bounds: &[u32],
        kind: CondKind,
        mut body: impl FnMut(&ExecutionContext, usize) -> Result<()>,
    ) -> Result<Self> {
        let n = bounds.len();
        ensure!((1..=MAX_REGIMES).contains(&n), "{n} regimes (1..={MAX_REGIMES} supported)");
        ensure!(bounds[0] >= 1 && bounds.windows(2).all(|w| w[0] < w[1]), "regime bounds must ascend from >= 1: {bounds:?}");
        ensure!(bounds[n - 1] <= i32::MAX as u32, "bound too large");
        ensure!(d_t != 0, "null d_t");
        let need = match kind {
            CondKind::Switch => 12080,
            CondKind::Ifs => 12040,
        };
        let v = driver_version().unwrap_or(0);
        ensure!(v >= need, "{kind:?} conditional nodes need a CUDA {need} driver, have {v}");

        let cx = stream.context();
        cx.bind_to_thread().map_err(|e| anyhow!("bind context: {e:?}"))?;
        let cu_ctx = cx.cu_ctx();
        let router = router_fn(cx.ordinal())?;

        let mut g = GraphGuard(std::ptr::null_mut());
        unsafe { check(cu_sys::cuGraphCreate(&mut g.0, 0), "cuGraphCreate")? };

        // Handles: a SWITCH defaults to `n` (no body) each launch, IFs to 0.
        let n_handles = if kind == CondKind::Switch { 1 } else { n };
        let mut handles = [0u64; MAX_REGIMES];
        for h in handles.iter_mut().take(n_handles) {
            let default = if kind == CondKind::Switch { n as u32 } else { 0 };
            unsafe {
                check(
                    cu_sys::cuGraphConditionalHandleCreate(h, g.0, cu_ctx, default, cu_sys::CU_GRAPH_COND_ASSIGN_DEFAULT),
                    "cuGraphConditionalHandleCreate",
                )?;
            }
        }

        // Router kernel node.
        let mut bnd = [u32::MAX; MAX_REGIMES];
        bnd[..n].copy_from_slice(bounds);
        let mut rp = RouterParams {
            handles,
            bounds: bnd,
            n: n as u32,
            is_f32: (len_type == LenType::F32) as u32,
            mode: (kind == CondKind::Ifs) as u32,
            pad: 0,
        };
        let mut d_t_arg = d_t;
        let mut args: [*mut c_void; 2] = [(&mut d_t_arg) as *mut u64 as *mut c_void, (&mut rp) as *mut RouterParams as *mut c_void];
        let kp = cu_sys::CUDA_KERNEL_NODE_PARAMS {
            // SAFETY: the function outlives the graph (`_router`).
            func: unsafe { router.cu_function() },
            gridDimX: 1,
            gridDimY: 1,
            gridDimZ: 1,
            blockDimX: 1,
            blockDimY: 1,
            blockDimZ: 1,
            sharedMemBytes: 0,
            kernelParams: args.as_mut_ptr(),
            extra: std::ptr::null_mut(),
            kern: std::ptr::null_mut(),
            ctx: std::ptr::null_mut(),
        };
        let mut router_node: cu_sys::CUgraphNode = std::ptr::null_mut();
        unsafe { check(cu_sys::cuGraphAddKernelNode_v2(&mut router_node, g.0, std::ptr::null(), 0, &kp), "add router node")? };

        // Conditional node(s); collect the body graphs (owned by the nodes).
        let mut bodies: Vec<cu_sys::CUgraph> = Vec::with_capacity(n);
        let cond_nodes = if kind == CondKind::Switch { 1 } else { n };
        for c in 0..cond_nodes {
            // SAFETY: an all-zero CUgraphNodeParams is the documented "reserved = 0" state.
            let mut p: cu_sys::CUgraphNodeParams = unsafe { std::mem::zeroed() };
            p.type_ = cu_sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_CONDITIONAL;
            p.__bindgen_anon_1.conditional = cu_sys::CUDA_CONDITIONAL_NODE_PARAMS {
                handle: handles[c],
                type_: if kind == CondKind::Switch {
                    cu_sys::CUgraphConditionalNodeType_enum_CU_GRAPH_COND_TYPE_SWITCH
                } else {
                    cu_sys::CUgraphConditionalNodeType_enum_CU_GRAPH_COND_TYPE_IF
                },
                size: if kind == CondKind::Switch { n as u32 } else { 1 },
                phGraph_out: std::ptr::null_mut(),
                ctx: cu_ctx,
            };
            let mut node: cu_sys::CUgraphNode = std::ptr::null_mut();
            unsafe {
                check(
                    cu_sys::cuGraphAddNode_v2(&mut node, g.0, &router_node, std::ptr::null(), 1, &mut p),
                    "add conditional node",
                )?;
                let out = p.__bindgen_anon_1.conditional.phGraph_out;
                ensure!(!out.is_null(), "conditional node returned no body graphs");
                let k = if kind == CondKind::Switch { n } else { 1 };
                bodies.extend_from_slice(std::slice::from_raw_parts(out, k));
            }
        }

        // Capture the bodies.
        let mut ctxs = Vec::with_capacity(n);
        for (i, &b) in bodies.iter().enumerate() {
            ctxs.push(capture_into(stream, b, |ctx| body(ctx, i)).with_context(|| format!("regime {i} (t <= {})", bounds[i]))?);
        }
        let body_nodes = bodies.iter().map(|&b| count_nodes(b)).collect();

        let exec = instantiate(stream, g.0)?;
        let graph = std::mem::replace(&mut g.0, std::ptr::null_mut());
        let me = Self { graph, exec, bounds: bounds.to_vec(), kind, body_nodes, _router: router };
        stream.synchronize().map_err(|e| anyhow!("stream sync failed: {e:?}"))?;
        // Idle stream: dropping the contexts releases their capture-time leases.
        drop(ctxs);
        Ok(me)
    }

    /// The regime the router picks for `t` (host mirror), `None` = no body.
    pub fn regime_for(&self, t: usize) -> Option<usize> {
        regime_for(&self.bounds, t)
    }

    pub fn bounds(&self) -> &[u32] {
        &self.bounds
    }

    pub fn kind(&self) -> CondKind {
        self.kind
    }

    /// Nodes captured into each regime's body.
    pub fn body_node_counts(&self) -> &[usize] {
        &self.body_nodes
    }

    /// Nodes of the top-level graph (router + conditional node(s)).
    pub fn node_count(&self) -> usize {
        count_nodes(self.graph)
    }

    /// Launches the graph on `stream`: the router reads `d_t` when it runs
    /// (stream order), so a preceding async write of `t` is seen.
    ///
    /// # Safety
    /// `d_t` and every buffer the bodies reference must still be alive.
    pub unsafe fn launch(&self, stream: &Stream) -> Result<()> {
        unsafe { cu_sys::cuGraphLaunch(self.exec, stream.cu_stream()) }.result().map_err(|e| anyhow!("cuGraphLaunch failed: {e:?}"))
    }
}

impl Drop for ConditionalGraph {
    fn drop(&mut self) {
        unsafe {
            let _ = cu_sys::cuGraphExecDestroy(self.exec);
            let _ = cu_sys::cuGraphDestroy(self.graph);
        }
    }
}

/// Index of the first bound `>= t` (`t >= 1`), the router's rule.
pub fn regime_for(bounds: &[u32], t: usize) -> Option<usize> {
    if t == 0 {
        return None;
    }
    bounds.iter().position(|&b| t <= b as usize)
}

/// A plain captured graph launched through the driver (host dispatch,
/// Option A; same as `inkling::engine::RawGraph`, public for benches/tests).
pub struct PlainGraph {
    graph: cu_sys::CUgraph,
    exec: cu_sys::CUgraphExec,
}

unsafe impl Send for PlainGraph {}
unsafe impl Sync for PlainGraph {}

impl PlainGraph {
    /// Captures `record`'s work on `stream` (it does not run).
    pub fn capture(stream: &Arc<Stream>, record: impl FnOnce(&ExecutionContext) -> Result<()>) -> Result<Self> {
        stream.context().bind_to_thread().map_err(|e| anyhow!("bind context: {e:?}"))?;
        let mut g = GraphGuard(std::ptr::null_mut());
        unsafe { check(cu_sys::cuGraphCreate(&mut g.0, 0), "cuGraphCreate")? };
        let ctx = capture_into(stream, g.0, record)?;
        let exec = instantiate(stream, g.0)?;
        let graph = std::mem::replace(&mut g.0, std::ptr::null_mut());
        let me = Self { graph, exec };
        stream.synchronize().map_err(|e| anyhow!("stream sync failed: {e:?}"))?;
        drop(ctx);
        Ok(me)
    }

    pub fn node_count(&self) -> usize {
        count_nodes(self.graph)
    }

    /// # Safety
    /// Every buffer the graph references must still be alive.
    pub unsafe fn launch(&self, stream: &Stream) -> Result<()> {
        unsafe { cu_sys::cuGraphLaunch(self.exec, stream.cu_stream()) }.result().map_err(|e| anyhow!("cuGraphLaunch failed: {e:?}"))
    }
}

impl Drop for PlainGraph {
    fn drop(&mut self) {
        unsafe {
            let _ = cu_sys::cuGraphExecDestroy(self.exec);
            let _ = cu_sys::cuGraphDestroy(self.graph);
        }
    }
}
