//! Layer-major prefill engine for Nemotron-3.5-Decision (PLAN §3 P1.5;
//! owner: engine agent P1 B).
//!
//! A read is one bidirectional prefill. The whole sequence goes through
//! layer l before layer l + 1, so only one layer's Q/K/V exists at a time
//! (no KV cache). Per layer, on one stream:
//!
//! ```text
//! for each QKV chunk c:   xn = f16(rms(resid[c]) · w_attn)                    (eps = rms_norm_eps, plain w·x̂)
//!                         [emulated: xq_g = fake_quant(xn, scale_g) per distinct input scale]
//!                         qkv[c] = xn · Wqkvᵀ  (cuBLAS f16 → f32, COMPUTE_32F; split per scale group)
//!                         qkv_rope_pack: Q[c] (YaRN rope · q-scale), K/V[:, c] (rope on K), f16
//! att = fmha(Q, K, V)     non-causal, GQA 4, BM = BN = 64 (`fmha_f16`, key count from the device)
//!                         [--attn fp8: K/V → e4m3 + e8m0 scales, `fmha_fp8` kernels]
//! for each QKV chunk c:   resid[c] += att[c] · Woᵀ   (beta = 1)  [emulated: fake_quant(att[c])]
//! for each MLP chunk c:   xn = f16(rms(resid[c]) · w_mlp)  [emulated: per gate/up scale]
//!                         gu = xn · Wgate|upᵀ (f32);  h = f16(silu(gate) · up)  [emulated: fake_quant(h)]
//!                         resid[c] += h · Wdownᵀ   (beta = 1)
//! ```
//!
//! Weights are borrowed through [`WeightsRef`] (raw device pointers kept
//! alive by `keepalive`), so the engine runs the loader's `DecisionWeights`
//! and the synthetic test weights alike. Activation fake-quantization
//! (checkpoint-emulated mode) is delegated to an [`ActQuantizer`].
//!
//! Native mode (P4, opt-in): every projection runs on the block-scaled
//! tensor cores (`crate::dense_fp4`): the input is quantized (same codes /
//! scales as emulated mode) into `xq`'s bytes and multiplied with the packed
//! checkpoint weights ([`LinearRef::native`]), alpha = input_scale x weight
//! scale, O / down accumulate into the residual in the GEMM epilogue. The
//! SwiGLU is fused with the down input's quantization
//! (`GROUT_NEMO_NATIVE_FUSE=0` runs `nemo_silu_mul` + quantize instead).

use super::fmha_fp8::{self, AttnPrecision, Qkv8};
use super::memplan::{self, Arena, Chunks, Dims};
use super::rope::{self, RopeParams};
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{PinnedHostBuffer, Stream};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use std::any::Any;
use std::ops::Range;
use std::sync::{Arc, Mutex};

pub const HEAD_DIM: usize = 128;
/// Reads of at least this many tokens synchronize after every layer
/// (cancellation point); shorter reads run all layers in one context.
pub const SYNC_LAYERS_FROM: usize = 16384;

/// The error of a cancelled read (`err.downcast_ref::<Cancelled>()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("read cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// Query tile of the attention kernels (output rows are padded to it).
const FMHA_BM: usize = super::fmha_f16::FMHA_F16_BM;
/// Column tile of the embedding gather and SiLU-mul kernels.
const EW_BC: usize = super::config::SHAPE_ALIGN;

/// Arithmetic mode (PLAN §2b; defined in `config.rs`, shared with the
/// loader and the server): `DequantF16` = W4A16 / W8A16 (f16 weights, f16
/// activations); `Emulated` = W4A4 / W8A8 activation fake-quant at every
/// projection input before the same f16 GEMMs; `Native` = the block-scaled
/// tensor-core GEMMs on the packed weights.
pub use super::config::ArithMode;
/// Input (activation) quantization of one projection part (defined in
/// `quant_emu.rs`; equality is bitwise on the scale, so equal parts can share
/// one quantized input).
pub use super::quant_emu::ActQuant;

/// Fake-quantizes projection inputs (emulated mode): `out = dequant(quant(x))`
/// for `x`, `out` `[rows, k]` f16 (distinct buffers), per the P0 contract.
pub trait ActQuantizer {
    fn fake_quant(&self, ctx: &ExecutionContext, out: &Tensor<f16>, x: &Tensor<f16>, act: ActQuant) -> Result<()>;
}

/// One original projection inside a (possibly fused) linear.
#[derive(Clone, Debug)]
pub struct PartRef {
    pub name: &'static str,
    /// Output rows of this projection inside the fused weight.
    pub rows: Range<usize>,
    pub act: ActQuant,
}

/// A linear `[n, k]` (output rows x input features) with its parts.
#[derive(Clone, Debug)]
pub struct LinearRef {
    pub data: LinearData,
    pub n: usize,
    pub k: usize,
    pub parts: Vec<PartRef>,
}

/// The device weights of a [`LinearRef`].
#[derive(Clone, Debug)]
pub enum LinearData {
    /// f16 `[n, k]` row-major (cuBLAS `A`) at this device address
    /// (dequant-f16 and emulated modes).
    F16(u64),
    /// Packed checkpoint weights (native mode).
    Native(NativeRef),
}

impl LinearRef {
    fn f16_ptr(&self) -> Result<u64> {
        match &self.data {
            LinearData::F16(p) => Ok(*p),
            LinearData::Native(_) => bail!("linear has packed weights, not f16 (native mode)"),
        }
    }

    fn native(&self) -> Result<&NativeRef> {
        match &self.data {
            LinearData::Native(n) => Ok(n),
            LinearData::F16(_) => bail!("native mode: linear without packed weights"),
        }
    }
}

/// Packed checkpoint weights of a format-uniform linear (native mode), rows
/// fused like the f16 weight: NVFP4 codes `[n, k/2]` + e4m3 block scales
/// `[n, k/16]`, or FP8 codes `[n, k]`. `wscale[i]` is part i's per-tensor
/// weight scale (`weight_scale_2` / FP8 `weight_scale`).
#[derive(Clone, Debug)]
pub struct NativeRef {
    pub fp4: bool,
    pub codes: u64,
    pub scales: u64,
    pub wscale: Vec<f32>,
}

impl NativeRef {
    /// Bytes per weight row of the codes.
    fn row_bytes(&self, k: usize) -> usize {
        if self.fp4 { k / 2 } else { k }
    }
}

/// One decoder layer. Norm weights are device f32 `[hidden]`.
#[derive(Clone, Debug)]
pub struct LayerRef {
    pub attn_norm: u64,
    pub qkv: LinearRef,
    pub o: LinearRef,
    pub mlp_norm: u64,
    pub gate_up: LinearRef,
    pub down: LinearRef,
}

/// The token embedding: a device bf16 `[vocab, hidden]` table, or a host
/// row source (`fill(id, out)` writes the f32 row) gathered on the CPU.
pub enum EmbedRef {
    Device(u64),
    Host(Box<dyn Fn(u32, &mut [f32]) + Send + Sync>),
}

/// The weights the engine runs, as raw device pointers. `keepalive` owns
/// (shares) whatever holds the pointed-to buffers.
pub struct WeightsRef {
    pub dims: Dims,
    /// RMSNorm epsilon (`rms_norm_eps`; 1e-5 for this checkpoint).
    pub rms_eps: f32,
    pub embed: EmbedRef,
    pub layers: Vec<LayerRef>,
    pub keepalive: Vec<Arc<dyn Any + Send + Sync>>,
}

impl WeightsRef {
    /// Checks shapes against `dims`.
    pub fn validate(&self) -> Result<()> {
        let d = &self.dims;
        ensure!(self.rms_eps.is_finite() && self.rms_eps > 0.0, "rms_eps {} must be positive and finite", self.rms_eps);
        ensure!(self.layers.len() == d.layers, "weights: {} layers, dims say {}", self.layers.len(), d.layers);
        for (l, w) in self.layers.iter().enumerate() {
            let chk = |name: &str, lin: &LinearRef, n: usize, k: usize| -> Result<()> {
                ensure!(lin.n == n && lin.k == k, "layer {l} {name}: [{}, {}], expected [{n}, {k}]", lin.n, lin.k);
                let mut next = 0;
                for p in &lin.parts {
                    ensure!(p.rows.start == next && p.rows.end > p.rows.start, "layer {l} {name}: parts not contiguous");
                    next = p.rows.end;
                }
                ensure!(next == n, "layer {l} {name}: parts cover {next} of {n} rows");
                Ok(())
            };
            chk("qkv", &w.qkv, d.qkv_rows(), d.hidden)?;
            chk("o", &w.o, d.hidden, d.q_width())?;
            chk("gate_up", &w.gate_up, 2 * d.inter, d.hidden)?;
            chk("down", &w.down, d.hidden, d.inter)?;
        }
        Ok(())
    }
}

/// Engine settings.
#[derive(Clone, Copy, Debug)]
pub struct EngineConfig {
    pub max_seq: usize,
    pub chunks: Chunks,
    pub mode: ArithMode,
    /// Allocate the arena for `max_seq` up front (server); otherwise grow it
    /// lazily per read.
    pub prealloc: bool,
    /// Native mode: fuse the SwiGLU with the down input's quantization
    /// (default; `GROUT_NEMO_NATIVE_FUSE=0` turns it off, see
    /// [`native_fuse_from_env`]).
    pub native_fuse: bool,
    /// Attention arithmetic (review 2.7.3): f16 (default) or FP8
    /// (`--attn fp8` / `GROUT_NEMO_ATTN=fp8`, see [`super::fmha_fp8`]).
    pub attn: AttnPrecision,
}

impl EngineConfig {
    pub fn new(max_seq: usize, mode: ArithMode) -> Self {
        Self { max_seq, chunks: Chunks::from_env(), mode, prealloc: false, native_fuse: native_fuse_from_env(), attn: AttnPrecision::default() }
    }
}

/// `1/sqrt(HEAD_DIM)`, moved by `GROUT_NEMO_QK_SCALE_ULP` f32 ulps (test hook).
fn qk_scale_from_env() -> f32 {
    let s = 1.0f32 / (HEAD_DIM as f32).sqrt();
    match std::env::var("GROUT_NEMO_QK_SCALE_ULP").ok().and_then(|v| v.parse::<i32>().ok()) {
        Some(n) => f32::from_bits((s.to_bits() as i64 + n as i64) as u32),
        None => s,
    }
}

/// `GROUT_NEMO_NATIVE_FUSE` (read once per engine; anything but `0` = on).
pub fn native_fuse_from_env() -> bool {
    std::env::var("GROUT_NEMO_NATIVE_FUSE").as_deref() != Ok("0")
}

#[cutile::module]
pub mod nemo_engine_kernels {
    use cutile::core::*;

    /// The device row bound `d_t[0]` (see `dense_fp4::RowLimit`).
    fn row_limit(d_t: &Tensor<i32, { [-1] }>) -> i32 {
        let tt: Tile<i32, { [1] }> = d_t.partition(const_shape![1]).load([0i32]);
        let t: i32 = tile_to_scalar(tt.reshape(const_shape![]));
        t
    }

    /// `out[t, c·BC..] = f32(table[ids[t], c·BC..])` (bf16 embedding gather).
    /// Rows at or past `d_t[0]` exit. Grid: (T, H / BC, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn nemo_embed_bf16<const BC: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        ids: &Tensor<u32, { [-1] }>,
        table: &Tensor<bf16, { [-1, -1] }>,
        d_t: &Tensor<i32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        if t < row_limit(d_t) {
            let c: i32 = pid.1;
            let id_tile: Tile<u32, { [1] }> = ids.partition(const_shape![1]).load([t]);
            let id_i: Tile<i32, { [1] }> = bitcast(id_tile);
            let id: i32 = tile_to_scalar(id_i.reshape(const_shape![]));
            let x: Tile<bf16, { [1, BC] }> = table.partition(const_shape![1, BC]).load([id, c]);
            let xf: Tile<f32, { [1, BC] }> = convert_tile(x);
            let mut op = unsafe { out.partition_full_mut(const_shape![1, BC]) };
            op.store(xf, [t, c]);
        }
    }

    /// `out[r] = f16(w · (x[r] · rsqrt(mean(x[r]²) + eps)))` over H f32
    /// columns (one row per CTA; rows at or past `d_t[0]` exit). Grid: (rows, 1, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn nemo_rms_f16<const H: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f32, { [-1] }>,
        inv_n: f32,
        eps: f32,
        d_t: &Tensor<i32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        if r < row_limit(d_t) {
            let xv: Tile<f32, { [1, H] }> = x.partition(const_shape![1, H]).load([r, 0i32]);
            let ss: Tile<f32, { [1] }> = reduce_sum(xv * xv, 1i32);
            let ss_s: f32 = tile_to_scalar(ss.reshape(const_shape![]));
            let ms: f32 = ss_s * inv_n + eps;
            let inv_t: Tile<f32, { [] }> = rsqrt(scalar_to_tile(ms), ftz::Disabled);
            let inv: f32 = tile_to_scalar(inv_t);
            let wv: Tile<f32, { [H] }> = w.partition(const_shape![H]).load([0i32]);
            let xh: Tile<f32, { [1, H] }> = xv * inv.broadcast(const_shape![1, H]);
            let y: Tile<f32, { [1, H] }> = xh * wv.reshape(const_shape![1, H]);
            let y16: Tile<f16, { [1, H] }> = convert_tile(y);
            let mut op = unsafe { out.partition_full_mut(const_shape![1, H]) };
            op.store(y16, [r, 0i32]);
        }
    }

    /// `out[r, j] = f16(silu(gu[r, j]) · gu[r, I + j])` with `I = UPT · BC`
    /// (gate | up GEMM output, f32). Grid: (rows, UPT, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn nemo_silu_mul<const BC: i32, const UPT: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        gu: &Tensor<f32, { [-1, -1] }>,
        d_t: &Tensor<i32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        if r < row_limit(d_t) {
            let c: i32 = pid.1;
            let gp = gu.partition(const_shape![1, BC]);
            let g: Tile<f32, { [1, BC] }> = gp.load([r, c]);
            let u: Tile<f32, { [1, BC] }> = gp.load([r, c + UPT]);
            let one: Tile<f32, { [1, BC] }> = constant(1.0f32, const_shape![1, BC]);
            let zero: Tile<f32, { [1, BC] }> = constant(0.0f32, const_shape![1, BC]);
            let e: Tile<f32, { [1, BC] }> = exp(zero - g);
            let s: Tile<f32, { [1, BC] }> = true_div(g, one + e);
            let y: Tile<f32, { [1, BC] }> = s * u;
            let y16: Tile<f16, { [1, BC] }> = convert_tile(y);
            let mut op = unsafe { out.partition_full_mut(const_shape![1, BC]) };
            op.store(y16, [r, c]);
        }
    }
}

pub use nemo_engine_kernels::{nemo_embed_bf16, nemo_rms_f16, nemo_silu_mul};

pub(crate) fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

/// A contiguous `shape` view of `t` starting `off` elements in.
///
/// SAFETY: the caller keeps `t` alive while the view is used.
pub(crate) unsafe fn view<T: cutile::DType>(t: &Tensor<T>, off: usize, shape: &[usize]) -> Tensor<T> {
    let n: usize = shape.iter().product();
    let len = t.shape().iter().map(|&d| d as usize).product::<usize>();
    assert!(off + n <= len, "nemo view out of range: {off} + {n} > {len}");
    let mut strides = vec![1i32; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1] as i32;
    }
    let ptr = dptr(t) + (off * size_of::<T>()) as u64;
    unsafe { Tensor::borrow_raw_parts(ptr, t.context().clone(), shape.iter().map(|&d| d as i32).collect(), strides) }
}

/// A strided view (`shape`, `strides` in elements) of `t` at element `off`.
///
/// SAFETY: as [`view`]; the caller checks the extent.
pub(crate) unsafe fn view_strided<T: cutile::DType>(t: &Tensor<T>, off: usize, shape: &[usize], strides: &[usize]) -> Tensor<T> {
    let len = t.shape().iter().map(|&d| d as usize).product::<usize>();
    let last = off + shape.iter().zip(strides).map(|(&s, &st)| (s - 1) * st).sum::<usize>();
    assert!(last < len, "nemo strided view out of range");
    let ptr = dptr(t) + (off * size_of::<T>()) as u64;
    unsafe {
        Tensor::borrow_raw_parts(
            ptr,
            t.context().clone(),
            shape.iter().map(|&d| d as i32).collect(),
            strides.iter().map(|&d| d as i32).collect(),
        )
    }
}

/// A `shape` view of raw device memory at `ptr` (weights).
///
/// SAFETY: `ptr` holds at least `shape.product()` elements, kept alive.
pub(crate) unsafe fn raw_view<T: cutile::DType>(like: &Tensor<f32>, ptr: u64, shape: &[usize]) -> Tensor<T> {
    let mut strides = vec![1i32; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1] as i32;
    }
    unsafe { Tensor::borrow_raw_parts(ptr, like.context().clone(), shape.iter().map(|&d| d as i32).collect(), strides) }
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("nemo kernel `{name}` failed: {e:?}")
}

/// Per-layer host copies of sampled residual rows (`[rows, hidden]` f32).
#[derive(Default, Debug)]
pub struct ForwardDump {
    pub rows: Vec<usize>,
    pub embed: Vec<f32>,
    /// Output of each layer, `layers[l]` = `[rows.len(), hidden]`.
    pub layers: Vec<Vec<f32>>,
}

/// Pinned host staging of a forward's small copies (short-read latency C1):
/// the token ids (H2D) and the readout rows (D2H). From pinned memory both
/// copies are truly asynchronous, so ids -> embed -> layers -> readout rows
/// is one stream submission with one synchronization (pageable copies sync
/// the stream; a pageable D2H blocks the host per copy).
#[derive(Default)]
struct Staging {
    ids: Option<PinnedHostBuffer<u32>>,
    rows: Option<PinnedHostBuffer<f32>>,
    /// The device length word's staging (`[1]`, see [`Engine::queue_d_t`]).
    dt: Option<PinnedHostBuffer<i32>>,
    /// An enqueued copy may still read / write the buffers (set when one is
    /// enqueued, cleared once the stream is synchronized after it).
    inflight: bool,
    /// Residual rows the last forward copied out after its last layer
    /// (`readout_rows` of [`Engine::forward_full`]): served by
    /// [`Engine::read_rows`] without touching the device.
    prefetched: Option<(Vec<usize>, Vec<f32>)>,
}

/// Grows `buf` (pinned) to at least `n` elements (power-of-two sizes from `min`).
fn pinned_at_least<T: cutile::cuda_core::DeviceCopy>(
    buf: &mut Option<PinnedHostBuffer<T>>,
    stream: &Stream,
    n: usize,
    min: usize,
) -> Result<()> {
    if buf.as_ref().is_none_or(|b| b.len() < n) {
        *buf = None;
        let len = n.max(min).next_power_of_two();
        *buf = Some(PinnedHostBuffer::zeroed(stream.context(), len).map_err(|e| anyhow!("pinned host alloc of {len}: {e:?}"))?);
    }
    Ok(())
}

/// Drops finished forwards' [`ExecutionContext`]s on a background thread
/// (short-read latency C1). Dropping a forward's context releases the access
/// leases of its ~340 launches: 0.2-0.45 ms of host work (more under CPU
/// load) that would otherwise sit between the final synchronization and the
/// result, with the GPU idle. Contexts are only handed over after their
/// stream work completed (the drop then never synchronizes), so this is pure
/// host bookkeeping; every forward still gets a fresh context (no lease
/// build-up). The engine's drop joins the thread, so no context outlives it.
///
/// A context's drop still touches its stream (cuda-async's
/// `Submission::drop` probes it: a `cuStreamQuery`, and on a busy stream an
/// enqueued host callback), and any query or enqueue on a stream that is
/// being captured invalidates the capture (`CUDA_ERROR_STREAM_CAPTURE_
/// INVALIDATED`, 901). So every graph capture first [`CtxReaper::drain`]s.
struct CtxReaper {
    tx: Option<std::sync::mpsc::Sender<ReapMsg>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

enum ReapMsg {
    Ctx(ExecutionContext),
    /// Acknowledged once every context queued before it is dropped.
    Flush(std::sync::mpsc::SyncSender<()>),
}

impl CtxReaper {
    fn new() -> Self {
        // `GROUT_NEMO_CTX_REAPER=0` drops contexts inline (as before).
        if std::env::var("GROUT_NEMO_CTX_REAPER").as_deref() == Ok("0") {
            return Self { tx: None, thread: None };
        }
        let (tx, rx) = std::sync::mpsc::channel::<ReapMsg>();
        let thread = std::thread::Builder::new().name("nemo-ctx-reaper".into()).spawn(move || {
            for m in rx {
                match m {
                    ReapMsg::Ctx(ctx) => drop(ctx),
                    ReapMsg::Flush(ack) => {
                        let _ = ack.send(());
                    }
                }
            }
        });
        match thread {
            Ok(t) => Self { tx: Some(tx), thread: Some(t) },
            Err(_) => Self { tx: None, thread: None },
        }
    }

    /// Drops `ctx` (whose stream work has completed) off the caller's thread.
    fn reap(&self, ctx: ExecutionContext) {
        if let Some(tx) = &self.tx
            && let Err(e) = tx.send(ReapMsg::Ctx(ctx))
        {
            drop(e.0);
        }
    }

    /// Returns once every context handed over so far has been dropped (no
    /// reaper work can touch a stream after this until the next `reap`).
    fn drain(&self) {
        if let Some(tx) = &self.tx {
            let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
            if tx.send(ReapMsg::Flush(ack_tx)).is_ok() {
                let _ = ack_rx.recv();
            }
        }
    }
}

impl CtxReaper {
    /// Drops the queued contexts and stops the thread.
    fn shutdown(&mut self) {
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for CtxReaper {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Release the last forwards' leases before the arena and weights go.
        self.reaper.shutdown();
    }
}

/// Short reads up to this many tokens can replay a CUDA graph (C2).
pub const GRAPH_MAX_T: usize = 2048;

/// Row alignment of the fixed-capacity views (PLAN_ZERO_WARMUP_GRAPHS §2.1):
/// a multiple of 16 gives every length the same cuTile divisibility key
/// (shape hints are capped at 16). Also the width of the graph regimes
/// ([`regimes_for`]): views (and the GEMM epilogues, which store every row
/// of their view) cover at most 15 rows past the read. A 64-row alignment
/// cost +1..2% end to end at T = 140 / 450 / 700 (the NVFP4 GEMM epilogue
/// writing up to 68 padding rows), Phase 0 record in TODO.md.
pub const CAP_ALIGN: usize = 16;

/// Row alignment of the arena (and the rope tables): the attention output
/// view spans the capacity rounded up to the query tile (64).
const ROWS_ALIGN: usize = 64;


/// Row geometry of one forward or graph body (PLAN_ZERO_WARMUP_GRAPHS §2.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Geo {
    /// Rows the host-side dispatch (tiles, chunks) is for: the read length,
    /// or a graph regime's longest read (same tiles for the whole regime).
    pub t: usize,
    /// Rows of the views of the row-independent kernels (a multiple of
    /// [`CAP_ALIGN`] >= `t`; `t` itself on the exact-shape path).
    pub cap: usize,
    /// Grids cover `cap` rows, tiles past the device length exit (graph
    /// bodies); otherwise grids cover the read's rows.
    pub grid_cap: bool,
    /// f16 attention and the rope pack run over `cap`-row views (K / V
    /// head stride `cap`) with the device key count; otherwise exact
    /// `t`-row views (FP8 / packed attention, non-native modes).
    pub attn_cap: bool,
}

impl Geo {
    fn exact(t: usize) -> Self {
        Self { t, cap: t, grid_cap: false, attn_cap: false }
    }

    /// Rows of K / V per head (the head stride, in rows).
    fn kv_rows(&self) -> usize {
        if self.attn_cap { self.cap } else { self.t }
    }
}

/// A CUDA-graph regime (PLAN_ZERO_WARMUP_GRAPHS §2.3): every read length in
/// `lo..=hi` gets the same tile choices from `dense_fp4`'s dispatch, so one
/// graph captured over `cap`-row views serves all of them (the device length
/// `d_t` bounds the work).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Regime {
    pub lo: usize,
    pub hi: usize,
    pub cap: usize,
}

/// A launch whose tile choice depends on the row count (the regime key).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TileSite {
    /// `dense_fp4::gemm_tiles(fp4, m, n, k)`.
    Gemm { fp4: bool, n: usize, k: usize },
    /// `dense_fp4::quant_tile` (standalone activation quantizer).
    Quant { fp4: bool },
    /// `dense_fp4::silu_quant_tile` (fused SwiGLU quantizer).
    SiluQuant { fp4: bool },
    /// `dense_fp4::rms_occ` (fused RMSNorm quantizer occupancy, width `h`;
    /// constant unless opt-in `nemo_rms_quant_*` records are loaded).
    RmsQuant { fp4: bool, h: usize },
}

impl TileSite {
    /// Row tiles of a GEMM site's grid for `m` rows (0 for quantizers).
    fn m_tiles(&self, m: usize) -> usize {
        match *self {
            TileSite::Gemm { fp4, n, k } => m.div_ceil(crate::dense_fp4::gemm_tiles(fp4, m, n, k).bm),
            _ => 0,
        }
    }

    /// The tile `dense_fp4` dispatches for `m` rows (whatever its tables say
    /// at run time: derived, never hardcoded here).
    pub fn choice(&self, m: usize) -> [usize; 5] {
        use crate::dense_fp4 as df;
        let q = |fp4: bool| if fp4 { df::QuantKind::Nvfp4 } else { df::QuantKind::Fp8 };
        match *self {
            TileSite::Gemm { fp4, n, k } => {
                let t = df::gemm_tiles(fp4, m, n, k);
                [t.bm, t.bn, t.bk, t.lat, t.gm]
            }
            TileSite::Quant { fp4 } => {
                let (r, c) = df::quant_tile(q(fp4), m);
                [r, c, 0, 0, 0]
            }
            TileSite::SiluQuant { fp4 } => {
                let (r, c) = df::silu_quant_tile(q(fp4), m);
                [r, c, 2, 0, 0]
            }
            TileSite::RmsQuant { fp4, h } => [df::rms_occ(q(fp4), m, h) as usize, h, 3, 0, 0],
        }
    }
}

/// Maximal runs `lo..=hi` of row counts in `1..=max_m` over which every
/// site's tile choice is the same.
pub fn tile_runs(sites: &[TileSite], max_m: usize) -> Vec<(usize, usize)> {
    let sig = |m: usize| sites.iter().map(|s| s.choice(m)).collect::<Vec<_>>();
    let mut runs = Vec::new();
    if max_m == 0 {
        return runs;
    }
    let (mut lo, mut cur) = (1, sig(1));
    for m in 2..=max_m {
        let s = sig(m);
        if s != cur {
            runs.push((lo, m - 1));
            lo = m;
            cur = s;
        }
    }
    runs.push((lo, max_m));
    runs
}

/// Graph regimes of read lengths `1..=max_t` for `sites`: runs over which
/// every site's tile choice and every GEMM's number of row tiles are the
/// same, also cut every [`CAP_ALIGN`] rows (bounds the padding rows a
/// replay computes and stores). So a regime graph launches exactly the GEMM grids of an eager
/// forward of any of its lengths (no early-exit GEMM CTAs: Phase 0 measured
/// up to +10% per GEMM for a padded grid once the real CTAs fill the GPU,
/// the exiting ones then wait for a free slot); only the cheap row kernels
/// (quantizers, RMSNorm, embedding, rope, attention query tiles) have CTAs
/// past the length. Capacity = the longest read rounded up to
/// [`CAP_ALIGN`], at most `cap_limit`.
pub fn regimes_for(sites: &[TileSite], max_t: usize, cap_limit: usize) -> Vec<Regime> {
    let key = |m: usize| sites.iter().map(|s| (s.choice(m), s.m_tiles(m))).collect::<Vec<_>>();
    let mut out = Vec::new();
    if max_t == 0 {
        return out;
    }
    let mut push = |lo: usize, hi: usize| out.push(Regime { lo, hi, cap: hi.next_multiple_of(CAP_ALIGN).min(cap_limit).max(hi) });
    let (mut lo, mut cur) = (1, key(1));
    for m in 2..=max_t {
        let k = key(m);
        if k != cur || (m - 1).is_multiple_of(CAP_ALIGN) {
            push(lo, m - 1);
            lo = m;
            cur = k;
        }
    }
    push(lo, max_t);
    out
}

/// Tile sites of a native Nemotron-Decision forward when the per-layer
/// formats are not known (server prewarm, before the weights load): every
/// projection shape (and part shape) in both formats. Its regimes refine
/// any checkpoint's.
pub fn all_tile_sites(d: &Dims) -> Vec<TileSite> {
    let (h, qw, i) = (d.hidden, d.q_width(), d.inter);
    let kvw = d.nkv * HEAD_DIM;
    let mut v = Vec::new();
    for fp4 in [true, false] {
        for (n, k) in [(d.qkv_rows(), h), (qw, h), (kvw, h), (h, qw), (2 * i, h), (i, h), (h, i)] {
            v.push(TileSite::Gemm { fp4, n, k });
        }
        v.push(TileSite::Quant { fp4 });
        v.push(TileSite::SiluQuant { fp4 });
        v.push(TileSite::RmsQuant { fp4, h });
    }
    v.sort();
    v.dedup();
    v
}

/// Regime-indexed CUDA graphs of short native single reads
/// (PLAN_ZERO_WARMUP_GRAPHS Phase 2, replacing C2's exact-length LRU):
/// embedding + all layers over a regime's fixed-capacity views, the read
/// length in the device word `d_t` (copied in before each replay with the
/// ids). One graph per regime ([`Regime`], ~20 up to 2048 tokens), captured
/// right after the first (eager) read in the regime, or all at once by
/// [`Engine::capture_graphs`] (server prewarm), so the next read of any
/// length in it replays; replays are bit-identical to the eager forward (same kernels,
/// same tiles, every valid row the same arithmetic). Graphs reference the
/// arena's buffers: they are dropped whenever the arena is reallocated or
/// released. `GROUT_NEMO_GRAPH=0` turns graphs off (`=always` captures before
/// a regime's first read: tests); `GROUT_NEMO_GRAPH_LOG=1` logs captures.
struct GraphCache {
    on: bool,
    always: bool,
    log: bool,
    /// One slot per engine regime.
    graphs: Vec<Option<crate::inkling::engine::RawGraph>>,
    /// Graphs captured / replayed since the engine was built.
    captures: usize,
    replays: usize,
    /// Failed captures (each read then ran eagerly); graphs turn off after
    /// [`GRAPH_MAX_CAPTURE_FAILURES`].
    failures: usize,
}

/// Failed graph captures after which an engine stops trying (eager reads).
const GRAPH_MAX_CAPTURE_FAILURES: usize = 8;

impl GraphCache {
    fn from_env(regimes: usize) -> Self {
        let v = std::env::var("GROUT_NEMO_GRAPH");
        let (on, always) = (v.as_deref() != Ok("0"), v.as_deref() == Ok("always"));
        let log = std::env::var("GROUT_NEMO_GRAPH_LOG").as_deref() == Ok("1");
        Self { on, always, log, graphs: (0..regimes).map(|_| None).collect(), captures: 0, replays: 0, failures: 0 }
    }

    fn clear(&mut self) {
        self.graphs.iter_mut().for_each(|g| *g = None);
    }
}

/// The engine: weights, rope tables, activation arena.
pub struct Engine {
    pub stream: Arc<Stream>,
    pub dims: Dims,
    pub cfg: EngineConfig,
    w: WeightsRef,
    quant: Option<Box<dyn ActQuantizer>>,
    arena: Option<Arena>,
    pub(crate) cos: Arc<Tensor<f32>>,
    pub(crate) sin: Arc<Tensor<f32>>,
    pub(crate) qs: Arc<Tensor<f32>>,
    /// Length of the last forward (rows of `resid` that are valid).
    last_t: usize,
    /// See [`Engine::fused_swiglu`].
    fused_swiglu: bool,
    /// FP8 attention: the Hadamard matrix and whether Q/K are rotated by it
    /// (`GROUT_NEMO_ATTN_ROT`, default on).
    hadamard: Arc<Tensor<f16>>,
    attn_rotate: bool,
    /// Attention scale `1/sqrt(128)`; `GROUT_NEMO_QK_SCALE_ULP=n` moves it by
    /// n f32 ulps (a 1e-7 perturbation: the noise control for comparing
    /// native-mode variants, whose W4A4 activation rounding is chaotic).
    qk_scale: f32,
    /// See [`Staging`].
    staging: Mutex<Staging>,
    /// `GROUT_NEMO_HOST_TIMING=1`: print each short forward's host enqueue
    /// time (start to final synchronization) and wall time to stderr.
    host_timing: bool,
    /// See [`CtxReaper`].
    reaper: CtxReaper,
    /// See [`GraphCache`].
    graphs: Mutex<GraphCache>,
    /// CUDA-graph regimes of short native reads (empty outside native mode
    /// or when the chunks are shorter than [`GRAPH_MAX_T`]).
    regimes: Vec<Regime>,
}

impl Engine {
    /// Builds the engine: rope tables for `cfg.max_seq` positions, and the
    /// arena (for `max_seq` if `cfg.prealloc`). `quant` is required in
    /// emulated mode.
    pub fn new(
        stream: &Arc<Stream>,
        w: WeightsRef,
        rope: &RopeParams,
        quant: Option<Box<dyn ActQuantizer>>,
        mut cfg: EngineConfig,
    ) -> Result<Self> {
        w.validate()?;
        cfg.attn = cfg.attn.for_mode(cfg.mode);
        let d = w.dims;
        ensure!(d.hidden % EW_BC == 0 && d.inter % EW_BC == 0, "hidden / inter must be multiples of {EW_BC}");
        ensure!(d.nq % d.nkv == 0, "GQA: {} q heads over {} kv heads", d.nq, d.nkv);
        ensure!(cfg.max_seq > 0, "max_seq must be positive");
        ensure!(cfg.mode != ArithMode::Emulated || quant.is_some(), "emulated mode needs an activation quantizer");
        for (l, lw) in w.layers.iter().enumerate() {
            for lin in [&lw.qkv, &lw.o, &lw.gate_up, &lw.down] {
                if cfg.mode != ArithMode::DequantF16 {
                    for p in &lin.parts {
                        p.act.validate().with_context(|| format!("layer {l} part {}", p.name))?;
                    }
                }
                if cfg.mode != ArithMode::Native {
                    lin.f16_ptr().with_context(|| format!("layer {l}"))?;
                    continue;
                }
                let nr = lin.native().with_context(|| format!("layer {l}"))?;
                ensure!(nr.wscale.len() == lin.parts.len(), "native mode: layer {l}: scales per part");
                for (p, ws) in lin.parts.iter().zip(&nr.wscale) {
                    let ok = matches!((nr.fp4, p.act), (true, ActQuant::Nvfp4 { .. }) | (false, ActQuant::Fp8 { .. }));
                    ensure!(ok, "native mode: layer {l} part {}: format {:?} vs packed fp4={}", p.name, p.act, nr.fp4);
                    ensure!(ws.is_finite() && *ws > 0.0, "native mode: layer {l} part {}: weight scale {ws}", p.name);
                }
                // The quantizers' tile (QBK = 256) is the strictest K
                // requirement (the GEMMs need K % 128, dequant K % 16).
                ensure!(lin.k % crate::dense_fp4::QBK == 0, "native mode: K = {} not a multiple of {}", lin.k, crate::dense_fp4::QBK);
            }
        }
        if cfg.mode == ArithMode::Native {
            // Load the dense_fp4 tile records now, not inside a forward / capture.
            let _ = crate::dense_fp4::tuned::table();
        }
        // Tables for the fixed-capacity views too (rows up to the aligned max_seq).
        let (cos, sin, qs) = rope.tables(cfg.max_seq.next_multiple_of(ROWS_ALIGN));
        let up = |v: Vec<f32>| -> Result<Arc<Tensor<f32>>> {
            let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(stream).map_err(|e| anyhow!("H2D failed: {e:?}"))?;
            Ok(Arc::new(t))
        };
        let (cos, sin, qs) = (up(cos)?, up(sin)?, up(qs)?);
        let hadamard = {
            use cutile::tensor::Reshape;
            let h = api::copy_host_vec_to_device(&Arc::new(fmha_fp8::hadamard())).sync_on(stream).map_err(|e| anyhow!("H2D failed: {e:?}"))?;
            Arc::new(h.reshape(&[HEAD_DIM, HEAD_DIM]).map_err(|e| anyhow!("{e:?}"))?)
        };
        memplan::memlog("rope tables");
        let fused_swiglu = cfg.mode == ArithMode::Native && cfg.native_fuse && w.layers.iter().all(|l| l.down.parts.len() == 1);
        let mut e = Self { stream: stream.clone(), dims: d, cfg, w, quant, arena: None, cos, sin, qs, last_t: 0, fused_swiglu, hadamard, attn_rotate: fmha_fp8::rotate_from_env(), qk_scale: qk_scale_from_env(), staging: Mutex::default(), host_timing: std::env::var("GROUT_NEMO_HOST_TIMING").as_deref() == Ok("1"), reaper: CtxReaper::new(), graphs: Mutex::new(GraphCache::from_env(0)), regimes: Vec::new() };
        if cfg.mode == ArithMode::Native {
            // Regimes from the dispatch functions (initializes `sm_count`
            // before any capture). Graph bodies run one chunk, so regimes
            // stop at the chunk length.
            let max_t = GRAPH_MAX_T.min(cfg.chunks.qkv).min(cfg.chunks.mlp).min(cfg.max_seq);
            e.regimes = regimes_for(&e.tile_sites(), max_t, e.max_rows());
            e.graphs = Mutex::new(GraphCache::from_env(e.regimes.len()));
        }
        if cfg.prealloc {
            e.ensure_arena(cfg.max_seq)?;
        }
        Ok(e)
    }

    /// `max_seq` rounded up to the attention query tile (64): the most rows
    /// a view covers.
    fn max_rows(&self) -> usize {
        self.cfg.max_seq.next_multiple_of(ROWS_ALIGN)
    }

    /// The CUDA-graph regimes of short native reads (see [`Regime`]).
    pub fn regimes(&self) -> &[Regime] {
        &self.regimes
    }

    /// Failed graph captures since the engine was built (each fell back to
    /// an eager read).
    pub fn graph_capture_failures(&self) -> usize {
        self.graphs.lock().unwrap_or_else(|e| e.into_inner()).failures
    }

    /// Drops every captured regime graph (tests / stress: the next read of
    /// each regime captures again).
    pub fn clear_graphs(&self) {
        self.graphs.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    /// CUDA graphs captured and replayed so far.
    pub fn graph_stats(&self) -> (usize, usize) {
        let g = self.graphs.lock().unwrap_or_else(|e| e.into_inner());
        (g.captures, g.replays)
    }

    /// The regime of a read of `t` tokens.
    fn regime_of(&self, t: usize) -> Option<usize> {
        self.regimes.iter().position(|r| r.lo <= t && t <= r.hi)
    }

    /// The row-count-dependent launches of this engine's native forward.
    fn tile_sites(&self) -> Vec<TileSite> {
        let mut v = Vec::new();
        let fused = self.cfg.native_fuse;
        for lw in &self.w.layers {
            for (i, lin) in [&lw.qkv, &lw.o, &lw.gate_up, &lw.down].into_iter().enumerate() {
                let Ok(nr) = lin.native() else { continue };
                for (r0, r1) in native_runs(lin, nr) {
                    v.push(TileSite::Gemm { fp4: nr.fp4, n: r1 - r0, k: lin.k });
                }
                // Inputs: qkv / gate_up fused with the RMSNorm when their parts
                // share one quantization (else quantized standalone); o always
                // standalone; down fused with the SwiGLU or standalone.
                let standalone = match i {
                    0 | 2 => !(fused && one_input_quant(lin)),
                    1 => true,
                    _ => !self.fused_swiglu,
                };
                v.push(if standalone {
                    TileSite::Quant { fp4: nr.fp4 }
                } else if i == 3 {
                    TileSite::SiluQuant { fp4: nr.fp4 }
                } else {
                    TileSite::RmsQuant { fp4: nr.fp4, h: lin.k }
                });
            }
        }
        v.sort();
        v.dedup();
        v
    }

    /// Native mode with the SwiGLU fused into the down input's quantization
    /// (`EngineConfig::native_fuse` and single-part down projections): the
    /// arena then has no f16 SwiGLU buffer.
    pub fn fused_swiglu(&self) -> bool {
        self.fused_swiglu
    }

    /// RMSNorm epsilon of the weights (`rms_norm_eps`).
    pub fn rms_eps(&self) -> f32 {
        self.w.rms_eps
    }

    /// Bytes of the current arena (0 before the first read).
    pub fn arena_bytes(&self) -> usize {
        self.arena.as_ref().map_or(0, |a| a.bytes())
    }

    /// Frees the activation arena (it is rebuilt on the next read).
    pub fn release_arena(&mut self) {
        self.graphs.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        self.arena = None;
        self.staging.get_mut().unwrap_or_else(|e| e.into_inner()).prefetched = None;
    }

    /// Makes the arena hold at least `rows` rows (views of fixed-capacity
    /// forwards span up to `t` rounded up to [`CAP_ALIGN`]).
    fn ensure_arena(&mut self, rows: usize) -> Result<()> {
        // The attention output view of a `rows`-row capacity spans it rounded
        // up to the query tile.
        let rows = rows.next_multiple_of(ROWS_ALIGN);
        if self.arena.as_ref().is_some_and(|a| a.cap >= rows) {
            return Ok(());
        }
        let max_rows = self.max_rows();
        let cap = if self.cfg.prealloc { max_rows } else { rows.next_multiple_of(4096).min(max_rows) }.max(rows);
        // Free the old buffers before allocating the new ones (graphs
        // reference them).
        self.graphs.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        self.arena = None;
        self.stream.synchronize().map_err(|e| anyhow!("sync failed: {e:?}"))?;
        // Native mode uses the `xq` scratch as bytes for the packed
        // activations (sized for that, see `memplan::Sizes`).
        let a = Arena::new(&self.stream, &self.dims, cap, self.cfg.chunks, self.cfg.mode, self.fused_swiglu(), self.cfg.attn)?;
        self.arena = Some(a);
        memplan::memlog("arena");
        Ok(())
    }

    /// The eager geometry of a forward over `t` tokens: native forwards use
    /// fixed-capacity views (one cuTile variant per tile choice, whatever
    /// the length) with exact grids; other modes exact shapes.
    fn eager_geo(&self, t: usize, packed: Option<&super::packed::PackedForward>) -> Geo {
        if self.cfg.mode != ArithMode::Native {
            return Geo::exact(t);
        }
        let span = packed.map_or(t, |p| p.max_read_len);
        let attn_cap = packed.is_none() && !self.cfg.attn.fp8_for(span);
        Geo { t, cap: t.next_multiple_of(CAP_ALIGN), grid_cap: false, attn_cap }
    }

    /// The geometry of regime `r`'s graph body.
    fn regime_geo(r: &Regime) -> Geo {
        Geo { t: r.hi, cap: r.cap, grid_cap: true, attn_cap: true }
    }

    /// Writes `t` into the device length word `d_t` (from pinned staging,
    /// stream-ordered; the forward's final synchronization orders the next
    /// overwrite of the staging slot).
    fn queue_d_t(&self, st: &mut Staging, t: usize) -> Result<()> {
        let a = self.arena.as_ref().ok_or_else(|| anyhow!("no arena"))?;
        pinned_at_least(&mut st.dt, &self.stream, 1, 1)?;
        let pin = st.dt.as_mut().unwrap();
        pin[0] = i32::try_from(t).map_err(|_| anyhow!("read of {t} tokens"))?;
        unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&a.d_t), pin.as_ptr(), 1, &self.stream) }.map_err(|e| anyhow!("d_t H2D: {e:?}"))?;
        st.inflight = true;
        Ok(())
    }

    /// Runs the whole read `ids` (positions `0..T`, fully bidirectional)
    /// through all layers, leaving the last layer's output (before the final
    /// norm) in the residual. With `dump_rows`, also returns those rows of
    /// the embedding and of every layer's output.
    pub fn forward(&mut self, ids: &[u32], dump_rows: Option<&[usize]>) -> Result<Option<ForwardDump>> {
        self.forward_cancellable(ids, dump_rows, &|| false)
    }

    /// [`Engine::forward`] that checks `cancel` between layers and returns
    /// [`Cancelled`] (as the error) once it is true. Reads of at least
    /// [`SYNC_LAYERS_FROM`] tokens synchronize the stream after every layer
    /// (≥ ~50 ms of GPU work each), so a cancel stops the remaining layers;
    /// shorter reads enqueue all layers in one context and synchronize once
    /// (a cancel is then seen between reads).
    pub fn forward_cancellable(
        &mut self,
        ids: &[u32],
        dump_rows: Option<&[usize]>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Option<ForwardDump>> {
        self.forward_with(ids, dump_rows, cancel, None)
    }

    /// The forward over `ids`; `packed` (P5) supplies per-token rope tables
    /// and the block mask for a packed batch (`None` = positions `0..T`,
    /// full bidirectional attention). Passed per call, so no packed state
    /// outlives the forward (also on an error or a caught panic).
    pub(crate) fn forward_with(
        &mut self,
        ids: &[u32],
        dump_rows: Option<&[usize]>,
        cancel: &dyn Fn() -> bool,
        packed: Option<&super::packed::PackedForward>,
    ) -> Result<Option<ForwardDump>> {
        self.forward_full(ids, dump_rows, cancel, packed, None)
    }

    /// [`Engine::forward_with`] that also copies the residual rows
    /// `readout_rows` to the host behind the last layer, inside the forward's
    /// final synchronization; [`Engine::read_rows`] of the same rows then
    /// returns them without another device round trip.
    pub(crate) fn forward_full(
        &mut self,
        ids: &[u32],
        dump_rows: Option<&[usize]>,
        cancel: &dyn Fn() -> bool,
        packed: Option<&super::packed::PackedForward>,
        readout_rows: Option<&[usize]>,
    ) -> Result<Option<ForwardDump>> {
        let t0 = std::time::Instant::now();
        let t = ids.len();
        let d = self.dims;
        ensure!(t > 0, "empty read");
        ensure!(t <= self.cfg.max_seq, "read of {t} tokens exceeds max_seq {}", self.cfg.max_seq);
        if let Some(&bad) = ids.iter().find(|&&i| i as usize >= d.vocab) {
            bail!("token id {bad} outside the vocabulary ({})", d.vocab);
        }
        if let Some(rows) = dump_rows {
            ensure!(rows.iter().all(|&r| r < t), "dump row out of range");
        }
        if let Some(rows) = readout_rows {
            ensure!(rows.iter().all(|&r| r < t), "readout row out of range");
        }
        let per_layer = dump_rows.is_some() || t >= SYNC_LAYERS_FROM;
        // Short single reads replay their regime's CUDA graph (Phase 2).
        // Native mode only: dequant-f16 / emulated forwards allocate inside
        // the forward (cuBLAS, fake-quant temporaries), which a graph cannot
        // replay.
        let regime = if !per_layer && packed.is_none() && matches!(self.w.embed, EmbedRef::Device(_)) {
            self.regime_of(t).filter(|&r| !self.cfg.attn.fp8_for(self.regimes[r].lo) && !self.cfg.attn.fp8_for(self.regimes[r].hi))
        } else {
            None
        };
        let geo = self.eager_geo(t, packed);
        self.ensure_arena(regime.map_or(geo.cap, |r| self.regimes[r].cap.max(geo.cap)))?;
        self.last_t = 0;
        let a = self.arena.as_ref().unwrap();
        let s = &self.stream;
        let tp = t.next_multiple_of(FMHA_BM);
        let mut st = self.staging.lock().unwrap_or_else(|e| e.into_inner());
        st.prefetched = None;
        if st.inflight {
            // A failed forward may have left a copy from / to the staging buffers queued.
            s.synchronize().map_err(|e| anyhow!("sync failed: {e:?}"))?;
            st.inflight = false;
        }
        // ids and the device length → device from pinned staging
        // (asynchronous; the forward's final synchronization orders the next
        // overwrite).
        pinned_at_least(&mut st.ids, s, t, 4096)?;
        let pin = st.ids.as_mut().unwrap();
        pin[..t].copy_from_slice(ids);
        unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&a.ids), pin.as_ptr(), t, s) }.map_err(|e| anyhow!("ids H2D: {e:?}"))?;
        st.inflight = true;
        self.queue_d_t(&mut st, t)?;
        // Q padding rows feed only attention rows >= T (never read); zero
        // them anyway so stale data cannot hold NaNs (exact-shape attention;
        // the fixed-capacity f16 path masks by the device length).
        if tp > t && !geo.attn_cap {
            let off = t * d.q_width() * 2;
            unsafe { cutile::cuda_core::memset_d8_async(dptr(&a.q) + off as u64, 0, (tp - t) * d.q_width() * 2, s) }
                .map_err(|e| anyhow!("memset: {e:?}"))?;
        }
        // Packed forwards: the block-masked attention reads K/V capacity views (one JIT variant for every length);
        // their rows past `t` must be finite (see `fmha_masked::zero_kv_tails`).
        if packed.is_some() {
            for b in [&a.k, &a.v] {
                super::fmha_masked::zero_kv_tails(b, d.nkv, t, kv_head_stride(a, d, t), s)?;
            }
        }
        let mut dump = dump_rows.map(|r| ForwardDump { rows: r.to_vec(), ..Default::default() });
        if let Some(r) = regime
            && self.forward_graph(r, t, readout_rows, cancel, &mut st, t0)?
        {
            self.last_t = t;
            return Ok(None);
        }
        // One context for the embedding and all layers of a short read (no
        // synchronization between them); per-layer reads get one per layer.
        let mut ctx = Some(ExecutionContext::new(s.clone()));
        match &self.w.embed {
            EmbedRef::Device(_) => self.embed(ctx.as_ref().unwrap(), geo)?,
            EmbedRef::Host(fill) => {
                // Gather in slabs of 4096 rows (bounded host memory).
                let h = d.hidden;
                let mut buf = vec![0f32; 4096.min(t) * h];
                for r0 in (0..t).step_by(4096) {
                    let n = 4096.min(t - r0);
                    for (i, &id) in ids[r0..r0 + n].iter().enumerate() {
                        fill(id, &mut buf[i * h..(i + 1) * h]);
                    }
                    unsafe {
                        cutile::cuda_core::memcpy_htod_async(dptr(&a.resid) + (r0 * h * 4) as u64, buf.as_ptr(), n * h, s)
                    }
                    .map_err(|e| anyhow!("embed H2D: {e:?}"))?;
                    s.synchronize().map_err(|e| anyhow!("sync failed: {e:?}"))?;
                }
            }
        }
        if per_layer {
            // The embedding's context is dropped with an idle stream.
            s.synchronize().map_err(|e| anyhow!("sync failed: {e:?}"))?;
            st.inflight = false;
            ctx = None;
            if let Some(dm) = dump.as_mut() {
                dm.embed = self.read_rows_t(&mut st, &dm.rows, t)?;
            }
        }
        if cancel() {
            return Err(Cancelled.into());
        }
        let rows_out = readout_rows.map(|r| (r.to_vec(), vec![0f32; r.len() * d.hidden]));
        if per_layer {
            for l in 0..d.layers {
                {
                    let ctx = ExecutionContext::new(s.clone());
                    self.layer(&ctx, l, geo, packed)?;
                    if l + 1 == d.layers
                        && let Some((r, _)) = &rows_out
                    {
                        self.enqueue_rows(&mut st, r)?;
                    }
                    // Drop the context with an idle stream (releases leases;
                    // off this thread); the sync is also the cancellation point.
                    s.synchronize().map_err(|e| anyhow!("layer {l} sync failed: {e:?}"))?;
                    st.inflight = false;
                    self.reaper.reap(ctx);
                }
                if let Some(dm) = dump.as_mut() {
                    let r = self.read_rows_t(&mut st, &dm.rows, t)?;
                    dm.layers.push(r);
                }
                if l + 1 < d.layers && cancel() {
                    return Err(Cancelled.into());
                }
            }
        } else {
            for l in 0..d.layers {
                self.layer(ctx.as_ref().unwrap(), l, geo, packed)?;
            }
            if let Some((r, _)) = &rows_out {
                self.enqueue_rows(&mut st, r)?;
            }
            let enq = t0.elapsed();
            s.synchronize().map_err(|e| anyhow!("forward sync failed: {e:?}"))?;
            st.inflight = false;
            if let Some(c) = ctx.take() {
                self.reaper.reap(c);
            }
            if self.host_timing {
                eprintln!("nemo host: T={t} enqueue {:.0} us wall {:.0} us", enq.as_secs_f64() * 1e6, t0.elapsed().as_secs_f64() * 1e6);
            }
        }
        if let Some((r, mut v)) = rows_out {
            v.copy_from_slice(&st.rows.as_ref().unwrap()[..r.len() * d.hidden]);
            st.prefetched = Some((r, v));
        }
        drop(st);
        if let Some(r) = regime {
            // The first read of a regime ran eagerly (and JIT-compiled its
            // variants): capture the regime's graph for the next one.
            self.ensure_graph(r)?;
        }
        self.last_t = t;
        Ok(dump)
    }

    /// The device embedding gather (ids already in the arena) over `geo`'s rows.
    fn embed(&self, ctx: &ExecutionContext, geo: Geo) -> Result<()> {
        let EmbedRef::Device(table) = &self.w.embed else { bail!("host embedding") };
        let (a, d) = (self.arena.as_ref().unwrap(), self.dims);
        let out = unsafe { view(&a.resid, 0, &[geo.cap, d.hidden]) };
        let idv = unsafe { view(&a.ids, 0, &[geo.cap]) };
        let table = unsafe { raw_view::<cutile::core::bf16>(&a.resid, *table, &[d.vocab, d.hidden]) };
        let bc = super::tuned::embed_bc(geo.t);
        ensure!(d.hidden % bc == 0, "embed tile {bc} does not divide hidden {}", d.hidden);
        let dt = crate::dense_fp4::borrow_d_t(&a.d_t);
        let rows = if geo.grid_cap { geo.cap } else { geo.t };
        unsafe {
            nemo_embed_bf16(&out, &idv, &table, &dt)
                .generics(vec![bc.to_string()])
                .grid((rows as u32, (d.hidden / bc) as u32, 1))
                .execute(ctx)
        }
        .map_err(kerr("nemo_embed_bf16"))?;
        Ok(())
    }

    /// Enqueues regime `r`'s graph body (embedding + all layers over its
    /// fixed-capacity views, bounded by the device length) on `ctx`: what
    /// [`Engine::capture_regime`] records. Also the body a conditional
    /// (device-dispatched) graph would hold per regime.
    pub(crate) fn record_regime(&self, ctx: &ExecutionContext, r: usize) -> Result<()> {
        let reg = *self.regimes.get(r).ok_or_else(|| anyhow!("no graph regime {r}"))?;
        ensure!(self.arena.as_ref().is_some_and(|a| a.cap >= reg.cap), "arena smaller than regime {reg:?}");
        let geo = Self::regime_geo(&reg);
        self.embed(ctx, geo)?;
        for l in 0..self.dims.layers {
            self.layer(ctx, l, geo, None)?;
        }
        Ok(())
    }

    /// Captures regime `r`'s graph (see [`Engine::record_regime`]).
    /// Drains the context reaper first (a context drop on another thread
    /// would query / enqueue on the capturing stream and invalidate the
    /// capture). On an error the stream is left out of capture mode.
    pub(crate) fn capture_regime(&self, r: usize) -> Result<crate::inkling::engine::RawGraph> {
        // `GROUT_NEMO_CAPTURE_DRAIN=0`: skip the drain (stress-test control only).
        if std::env::var("GROUT_NEMO_CAPTURE_DRAIN").as_deref() != Ok("0") {
            self.reaper.drain();
        }
        crate::inkling::engine::RawGraph::capture(&self.stream, |ctx| self.record_regime(ctx, r))
            .inspect_err(|_| self.end_stale_capture())
            .with_context(|| format!("nemo graph capture (regime {:?})", self.regimes.get(r)))
    }

    /// Ends a capture left open on the engine stream (after a failed
    /// capture; normally a no-op) and discards its graph, so the stream
    /// accepts eager work again.
    fn end_stale_capture(&self) {
        use cutile::cuda_core::sys as cu;
        let cs = self.stream.cu_stream();
        let mut status: cu::CUstreamCaptureStatus = cu::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_NONE;
        // SAFETY: valid stream; the graph out-parameter is destroyed if set.
        unsafe {
            if cu::cuStreamIsCapturing(cs, &mut status) == cu::cudaError_enum_CUDA_SUCCESS
                && status != cu::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_NONE
            {
                let mut g: cu::CUgraph = std::ptr::null_mut();
                let _ = cu::cuStreamEndCapture(cs, &mut g);
                if !g.is_null() {
                    let _ = cu::cuGraphDestroy(g);
                }
            }
        }
    }

    /// Captures every regime's graph not captured yet (server prewarm, after
    /// one read per tile choice has JIT-compiled the kernels; a cold capture
    /// compiles too, just slower). Returns the number captured.
    pub fn capture_graphs(&mut self) -> Result<usize> {
        if !self.graphs.get_mut().unwrap_or_else(|e| e.into_inner()).on || self.regimes.is_empty() {
            return Ok(0);
        }
        let need = self.regimes.iter().map(|r| r.cap).max().unwrap_or(0);
        self.ensure_arena(need)?;
        let before = self.graph_stats().0;
        for r in 0..self.regimes.len() {
            self.ensure_graph(r)?;
        }
        Ok(self.graph_stats().0 - before)
    }

    /// Captures regime `r`'s graph unless it exists or graphs are off.
    fn ensure_graph(&self, r: usize) -> Result<()> {
        let mut gc = self.graphs.lock().unwrap_or_else(|e| e.into_inner());
        if !gc.on || gc.graphs[r].is_some() {
            return Ok(());
        }
        let tc = std::time::Instant::now();
        let free0 = if gc.log { memplan::device_free() } else { None };
        let g = match self.capture_regime(r) {
            Ok(g) => g,
            Err(e) => {
                // Not fatal: the read runs (or ran) eagerly; a later read of
                // the regime tries again, up to GRAPH_MAX_CAPTURE_FAILURES.
                gc.failures += 1;
                let off = gc.failures >= GRAPH_MAX_CAPTURE_FAILURES;
                eprintln!(
                    "nemo graph: capture of regime {r} failed ({e:#}); running eagerly{}",
                    if off { "; CUDA graphs disabled for this engine" } else { "" }
                );
                if off {
                    gc.clear();
                    gc.on = false;
                }
                return Ok(());
            }
        };
        gc.captures += 1;
        if gc.log {
            let used = free0.zip(memplan::device_free()).map_or(0.0, |(a, b)| (a as f64 - b as f64) / (1u64 << 20) as f64);
            let reg = self.regimes[r];
            eprintln!(
                "nemo graph: captured regime {r} (T {}..={}, cap {}; {} nodes) in {:.2} ms, device +{used:.1} MiB, {} captures",
                reg.lo,
                reg.hi,
                reg.cap,
                g.node_count(),
                tc.elapsed().as_secs_f64() * 1e3,
                gc.captures
            );
        }
        gc.graphs[r] = Some(g);
        Ok(())
    }

    /// The graph path of [`Engine::forward_full`] (ids and the device length
    /// already queued H2D): replays regime `r`'s graph (capturing it first
    /// with `GROUT_NEMO_GRAPH=always`), copies the readout rows and
    /// synchronizes once. False when graphs are off or the regime has no
    /// graph yet (the caller runs eagerly, then captures).
    fn forward_graph(
        &self,
        r: usize,
        t: usize,
        readout_rows: Option<&[usize]>,
        cancel: &dyn Fn() -> bool,
        st: &mut Staging,
        t0: std::time::Instant,
    ) -> Result<bool> {
        {
            let gc = self.graphs.lock().unwrap_or_else(|e| e.into_inner());
            if !gc.on || (gc.graphs[r].is_none() && !gc.always) {
                return Ok(false);
            }
        }
        self.ensure_graph(r)?;
        if cancel() {
            return Err(Cancelled.into());
        }
        let mut gc = self.graphs.lock().unwrap_or_else(|e| e.into_inner());
        if gc.graphs[r].is_none() {
            // The capture failed (logged): this read runs eagerly.
            return Ok(false);
        }
        let s = &self.stream;
        // SAFETY: the graph references the arena (alive; the cache is cleared
        // whenever it is reallocated), the weights and the rope tables (owned).
        if let Err(e) = unsafe { gc.graphs[r].as_ref().unwrap().launch(s) } {
            // Not replayable (e.g. a kernel path that allocates): run this and
            // every later read eagerly.
            eprintln!("nemo graph: replay of regime {r} (T={t}) failed ({e:#}); CUDA graphs disabled for this engine");
            gc.clear();
            gc.on = false;
            return Ok(false);
        }
        gc.replays += 1;
        drop(gc);
        let h = self.dims.hidden;
        if let Some(r) = readout_rows {
            self.enqueue_rows(st, r)?;
        }
        let enq = t0.elapsed();
        s.synchronize().map_err(|e| anyhow!("forward sync failed: {e:?}"))?;
        st.inflight = false;
        if self.host_timing {
            eprintln!("nemo host: T={t} graph enqueue {:.0} us wall {:.0} us", enq.as_secs_f64() * 1e6, t0.elapsed().as_secs_f64() * 1e6);
        }
        if let Some(r) = readout_rows {
            st.prefetched = Some((r.to_vec(), st.rows.as_ref().unwrap()[..r.len() * h].to_vec()));
        }
        Ok(true)
    }

    /// Enqueues the D2H copies of residual rows `rows` into the pinned row
    /// staging (row i at `i * hidden`); the caller synchronizes.
    fn enqueue_rows(&self, st: &mut Staging, rows: &[usize]) -> Result<()> {
        let a = self.arena.as_ref().ok_or_else(|| anyhow!("no forward has run"))?;
        let h = self.dims.hidden;
        pinned_at_least(&mut st.rows, &self.stream, rows.len() * h, 16 * h)?;
        let pin = st.rows.as_mut().unwrap();
        st.inflight = true;
        for (i, &r) in rows.iter().enumerate() {
            unsafe { cutile::cuda_core::memcpy_dtoh_async(pin[i * h..].as_mut_ptr(), dptr(&a.resid) + (r * h * 4) as u64, h, &self.stream) }
                .map_err(|e| anyhow!("D2H failed: {e:?}"))?;
        }
        Ok(())
    }

    /// One accuracy-mode read for a server: forward over `ids` (positions
    /// `0..T`) and the untempered option logits of each question (in
    /// order). `cancel` as in [`Engine::forward_cancellable`].
    pub fn run_read(
        &mut self,
        ids: &[u32],
        questions: &[super::readout::ReadoutQuestion],
        final_norm_w: &[f32],
        head: &dyn super::readout::LmHead,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<Vec<f32>>> {
        let rows: Vec<usize> = questions.iter().map(|q| q.row).collect();
        self.forward_full(ids, None, cancel, None, Some(&rows))?;
        let s = super::readout::readout(self, ids, questions, final_norm_w, head)?;
        Ok(s.into_iter().map(|q| q.logits).collect())
    }

    /// Host copies of residual rows (`[rows.len(), hidden]` f32) after the
    /// last forward.
    pub fn read_rows(&self, rows: &[usize]) -> Result<Vec<f32>> {
        ensure!(self.last_t > 0, "no completed forward");
        let mut st = self.staging.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((r, v)) = &st.prefetched
            && r == rows
        {
            return Ok(v.clone());
        }
        self.read_rows_t(&mut st, rows, self.last_t)
    }

    /// D2H of residual rows through the pinned staging (stream-ordered after
    /// the work already queued; one synchronization).
    fn read_rows_t(&self, st: &mut Staging, rows: &[usize], t: usize) -> Result<Vec<f32>> {
        let a = self.arena.as_ref().ok_or_else(|| anyhow!("no forward has run"))?;
        let h = self.dims.hidden;
        ensure!(rows.iter().all(|&r| r < t && r < a.cap), "row out of range");
        self.enqueue_rows(st, rows)?;
        self.stream.synchronize().map_err(|e| anyhow!("sync failed: {e:?}"))?;
        st.inflight = false;
        Ok(st.rows.as_ref().unwrap()[..rows.len() * h].to_vec())
    }

    /// `out[rows, lin.n] (ldc) (+)= x[rows, lin.k] · Wᵀ`, fake-quantizing `x`
    /// per distinct input scale in emulated mode (`xq` holds the quantized
    /// copies). Adjacent parts that share an input run as one GEMM.
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &self,
        ctx: &ExecutionContext,
        lin: &LinearRef,
        x: &Tensor<f16>,
        rows: usize,
        out: u64,
        ldc: usize,
        accumulate: bool,
        xq: &Tensor<f16>,
        lim: Option<crate::dense_fp4::RowLimit>,
    ) -> Result<()> {
        let k = lin.k;
        if self.cfg.mode == ArithMode::Native {
            return self.linear_native(ctx, lin, Some(x), rows, out, ldc, accumulate, xq, lim);
        }
        let wptr = lin.f16_ptr()?;
        let emulate = self.cfg.mode == ArithMode::Emulated && lin.parts.iter().any(|p| p.act != ActQuant::None);
        // Source per part: None = x, Some(g) = quantized group g.
        let mut groups: Vec<ActQuant> = Vec::new();
        let mut src: Vec<Option<usize>> = Vec::with_capacity(lin.parts.len());
        for p in &lin.parts {
            if !emulate || p.act == ActQuant::None {
                src.push(None);
                continue;
            }
            let g = match groups.iter().position(|g| *g == p.act) {
                Some(g) => g,
                None => {
                    groups.push(p.act);
                    groups.len() - 1
                }
            };
            src.push(Some(g));
        }
        let xq_len = xq.shape().iter().map(|&d| d as usize).product::<usize>();
        ensure!(groups.len() * rows * k <= xq_len, "fake-quant scratch too small ({} groups of {rows}x{k})", groups.len());
        for (g, act) in groups.iter().enumerate() {
            let qv = unsafe { view(xq, g * rows * k, &[rows, k]) };
            self.quant.as_ref().expect("checked in new").fake_quant(ctx, &qv, x, *act)?;
        }
        let mut i = 0;
        while i < lin.parts.len() {
            let mut j = i + 1;
            while j < lin.parts.len() && src[j] == src[i] {
                j += 1;
            }
            let r0 = lin.parts[i].rows.start;
            let r1 = lin.parts[j - 1].rows.end;
            let b = match src[i] {
                None => dptr(x),
                Some(g) => dptr(xq) + (g * rows * k * 2) as u64,
            };
            unsafe {
                crate::cublas::gemm_f16_f32out_beta_raw(
                    ctx,
                    wptr + (r0 * k * 2) as u64,
                    b,
                    out + (r0 * 4) as u64,
                    r1 - r0,
                    rows,
                    k,
                    k,
                    ldc,
                    accumulate,
                )?
            };
            i = j;
        }
        Ok(())
    }

    /// Native-mode linear (`crate::dense_fp4`): quantizes `x` (or, with
    /// `x = None`, uses the activation already quantized into `xq` for the
    /// first part's input scale) and runs one block-scaled GEMM per run of
    /// parts sharing input scale and weight scale bits (one run per fused
    /// linear in this checkpoint). The packed activation lives in `xq`'s
    /// bytes: NVFP4 codes `[rows, k/2]` then scales `[rows, k/16]`, or FP8
    /// codes `[rows, k]`. `rows` = the views' rows; `lim` bounds the work
    /// (fixed-capacity views, see `dense_fp4::RowLimit`).
    #[allow(clippy::too_many_arguments)]
    fn linear_native(
        &self,
        ctx: &ExecutionContext,
        lin: &LinearRef,
        x: Option<&Tensor<f16>>,
        rows: usize,
        out: u64,
        ldc: usize,
        accumulate: bool,
        xq: &Tensor<f16>,
        lim: Option<crate::dense_fp4::RowLimit>,
    ) -> Result<()> {
        use crate::dense_fp4 as df;
        let k = lin.k;
        let nr = lin.native()?;
        let xq_bytes = 2 * xq.shape().iter().map(|&d| d as usize).product::<usize>();
        ensure!(native_act_bytes(rows, k, nr.fp4) <= xq_bytes, "native activation scratch too small ({rows}x{k})");
        let base = dptr(xq);
        let sc_off = native_scale_off(rows, k);
        let a_codes = |w: usize| unsafe { raw_as::<u8>(xq, base, &[rows, w]) };
        let mut quantized: Option<u32> = if x.is_none() { Some(act_bits(&lin.parts[0].act)) } else { None };
        for (r0, r1) in native_runs(lin, nr) {
            let i = lin.parts.iter().position(|p| p.rows.start == r0).expect("run starts at a part");
            let act = lin.parts[i].act;
            let is = f32::from_bits(act_bits(&act));
            if quantized != Some(act_bits(&act)) {
                let x = x.ok_or_else(|| anyhow!("native: pre-quantized input does not match part {}", lin.parts[i].name))?;
                if nr.fp4 {
                    let (c, sc) = (a_codes(k / 2), unsafe { raw_as::<u8>(xq, base + sc_off as u64, &[rows, k / 16]) });
                    df::quantize_nvfp4_lim(ctx, x, is, &reint(&c), &reint(&sc), lim)?;
                } else {
                    df::quantize_fp8_lim(ctx, x, is, &reint(&a_codes(k)), lim)?;
                }
                quantized = Some(act_bits(&act));
            }
            let n = r1 - r0;
            let o: Tensor<f32> = unsafe {
                Tensor::borrow_raw_parts(out + (r0 * 4) as u64, xq.context().clone(), vec![rows as i32, n as i32], vec![ldc as i32, 1])
            };
            let alpha = is * nr.wscale[i];
            let wc = nr.codes + (r0 * nr.row_bytes(k)) as u64;
            if nr.fp4 {
                let w = df::Nvfp4Weight {
                    codes: unsafe { raw_as(xq, wc, &[n, k / 2]) },
                    scales: unsafe { raw_as(xq, nr.scales + (r0 * k / 16) as u64, &[n, k / 16]) },
                    n,
                    k,
                };
                let sc = unsafe { raw_as::<u8>(xq, base + sc_off as u64, &[rows, k / 16]) };
                df::gemm_nvfp4_lim(ctx, &o, &reint(&a_codes(k / 2)), &reint(&sc), &w, alpha, accumulate, lim)?;
            } else {
                let w = df::Fp8Weight { codes: unsafe { raw_as(xq, wc, &[n, k]) }, n, k };
                df::gemm_fp8_lim(ctx, &o, &reint(&a_codes(k)), &w, alpha, accumulate, lim)?;
            }
        }
        Ok(())
    }

    /// Teacher-forced single layer (Gate 1a): runs layer `l` (index into
    /// the loaded layers) on the f32 hidden states `input` (`[t, hidden]`,
    /// positions `0..t`) and returns its output `[t, hidden]`.
    pub fn layer_teacher_forced(&mut self, l: usize, input: &[f32]) -> Result<Vec<f32>> {
        let h = self.dims.hidden;
        ensure!(input.len() % h == 0 && !input.is_empty(), "input of {} values", input.len());
        ensure!(l < self.dims.layers, "layer {l} not loaded");
        let t = input.len() / h;
        ensure!(t <= self.cfg.max_seq, "{t} rows > max_seq");
        let geo = self.eager_geo(t, None);
        self.ensure_arena(geo.cap)?;
        self.last_t = 0;
        let s = self.stream.clone();
        {
            let a = self.arena.as_ref().unwrap();
            {
                let mut st = self.staging.lock().unwrap_or_else(|e| e.into_inner());
                self.queue_d_t(&mut st, t)?;
                unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&a.resid), input.as_ptr(), t * h, &s) }
                    .map_err(|e| anyhow!("H2D: {e:?}"))?;
                s.synchronize().map_err(|e| anyhow!("sync failed: {e:?}"))?;
                st.inflight = false;
            }
            let ctx = ExecutionContext::new(s.clone());
            self.layer(&ctx, l, geo, None)?;
            s.synchronize().map_err(|e| anyhow!("sync failed: {e:?}"))?;
        }
        self.last_t = t;
        self.staging.get_mut().unwrap_or_else(|e| e.into_inner()).prefetched = None;
        self.read_rows(&(0..t).collect::<Vec<_>>())
    }

    /// One projection on given f16 operands (Gate 1a "identical operands"):
    /// `y = x16 · W_partᵀ` for part `part` (e.g. "q", "down") of layer `l`,
    /// with the input fake-quantized first in emulated mode. Returns `y`
    /// (`[rows, part rows]` f32) and, in emulated mode, the quantized input.
    pub fn project(&mut self, l: usize, part: &str, x16: &[f16]) -> Result<(Vec<f32>, Option<Vec<f16>>)> {
        let w = &self.w.layers[l];
        let (lin, p) = [&w.qkv, &w.o, &w.gate_up, &w.down]
            .into_iter()
            .find_map(|lin| lin.parts.iter().find(|p| p.name == part).map(|p| (lin, p.clone())))
            .ok_or_else(|| anyhow!("no projection `{part}` in layer {l}"))?;
        let k = lin.k;
        ensure!(x16.len() % k == 0, "x16 of {} values for k {k}", x16.len());
        let rows = x16.len() / k;
        let n = p.rows.len();
        let pi = lin.parts.iter().position(|q| q.name == p.name).unwrap();
        let data = match &lin.data {
            LinearData::F16(ptr) => LinearData::F16(ptr + (p.rows.start * k * 2) as u64),
            LinearData::Native(nr) => LinearData::Native(NativeRef {
                fp4: nr.fp4,
                codes: nr.codes + (p.rows.start * nr.row_bytes(k)) as u64,
                scales: if nr.fp4 { nr.scales + (p.rows.start * k / 16) as u64 } else { 0 },
                wscale: vec![nr.wscale[pi]],
            }),
        };
        let sub = LinearRef { data, n, k, parts: vec![PartRef { name: p.name, rows: 0..n, act: p.act }] };
        let s = self.stream.clone();
        let x = Arc::new(api::copy_host_vec_to_device(&Arc::new(x16.to_vec())).sync_on(&s).map_err(|e| anyhow!("{e:?}"))?);
        let xq: Arc<Tensor<f16>> = Arc::new(api::zeros::<f16>(&[rows * k]).sync_on(&s).map_err(|e| anyhow!("{e:?}"))?);
        let y: Arc<Tensor<f32>> = Arc::new(api::zeros::<f32>(&[rows * n]).sync_on(&s).map_err(|e| anyhow!("{e:?}"))?);
        let xv = unsafe { view(&x, 0, &[rows, k]) };
        {
            let ctx = ExecutionContext::new(s.clone());
            self.linear(&ctx, &sub, &xv, rows, dptr(&y), n, false, &xq, None)?;
            s.synchronize().map_err(|e| anyhow!("sync failed: {e:?}"))?;
        }
        let yh = api::copy_device_to_host_vec(&y).sync_on(&s).map_err(|e| anyhow!("{e:?}"))?;
        let quantized = self.cfg.mode == ArithMode::Emulated && p.act != ActQuant::None;
        let xqh = if quantized { Some(api::copy_device_to_host_vec(&xq).sync_on(&s).map_err(|e| anyhow!("{e:?}"))?) } else { None };
        Ok((yh, xqh))
    }

    /// RMSNorm of `x` (`[rows, H]` view) to f16 `out`, `grid` rows (one per CTA).
    fn rms(&self, ctx: &ExecutionContext, out: &Tensor<f16>, x: &Tensor<f32>, w: u64, grid: usize) -> Result<()> {
        let h = self.dims.hidden;
        let wv = unsafe { raw_view::<f32>(x, w, &[h]) };
        let dt = crate::dense_fp4::borrow_d_t(&self.arena.as_ref().unwrap().d_t);
        unsafe {
            nemo_rms_f16(out, x, &wv, 1.0f32 / h as f32, self.w.rms_eps, &dt)
                .generics(vec![h.to_string()])
                .grid((grid as u32, 1, 1))
                .execute(ctx)
        }
        .map_err(kerr("nemo_rms_f16"))?;
        Ok(())
    }

    fn layer(&self, ctx: &ExecutionContext, l: usize, geo: Geo, packed: Option<&super::packed::PackedForward>) -> Result<()> {
        let d = self.dims;
        let a = self.arena.as_ref().unwrap();
        let w = &self.w.layers[l];
        let t = geo.t;
        // Chunk rows from the view capacity (not `t`: a single-chunk read's
        // views must span the capacity, or their shapes follow the length).
        let c = self.cfg.chunks.for_len(geo.cap);
        let (h, qw, qkvn) = (d.hidden, d.q_width(), d.qkv_rows());
        let tp = t.next_multiple_of(FMHA_BM);
        // Rows of chunk `c0` (`rows` of the read; `vr` of the views, fixed
        // capacity on the native path) and its row bound.
        let span = |c0: usize, chunk: usize| -> (usize, usize) {
            let rows = chunk.min(t - c0);
            (rows, chunk.min(geo.cap - c0).max(rows))
        };
        let lim = |rows: usize, vr: usize| crate::dense_fp4::RowLimit { d_t: &a.d_t, m: rows, grid_m: if geo.grid_cap { vr } else { rows } };
        // K / V head stride (rows): the capacity on the native f16 path; on the FP8 / packed paths `t` rounded up to
        // the attention tile when the arena has room, so their capacity views are disjoint (`kv_head_stride`).
        let kh = if geo.attn_cap { geo.kv_rows() } else { kv_head_stride(a, d, t) / HEAD_DIM };
        let kv_hs = kh * HEAD_DIM;

        // ---- QKV + rope pack, chunked.
        for c0 in (0..t).step_by(c.qkv) {
            let (rows, vr) = span(c0, c.qkv);
            let xr = unsafe { view(&a.resid, c0 * h, &[vr, h]) };
            let xn = unsafe { view(&a.xn, 0, &[vr, h]) };
            let qkv = unsafe { view(&a.f32s, 0, &[vr, qkvn]) };
            let lm = lim(rows, vr);
            if self.rms_quant_native(ctx, &w.qkv, &xr, w.attn_norm, vr, &a.xq, lm)? {
                self.linear_native(ctx, &w.qkv, None, vr, dptr(&qkv), qkvn, false, &a.xq, Some(lm))?;
            } else {
                self.rms(ctx, &xn, &xr, w.attn_norm, lm.grid_m)?;
                self.linear(ctx, &w.qkv, &xn, vr, dptr(&qkv), qkvn, false, &a.xq, Some(lm))?;
            }
            // Rope views: capacity rows on every path (fixed capacity on the
            // f16 path, K / V head stride `kh` = cap; `t` rounded up to
            // CAP_ALIGN for FP8 / packed attention, head stride `kh` >= that),
            // so the rope pack's JIT key does not follow the read length (the
            // device length bounds the work; `vr` = `rows` on the exact path).
            let rr = vr;
            let qkv = unsafe { view(&a.f32s, 0, &[rr, qkvn]) };
            let qv = unsafe { view(&a.q, c0 * qw, &[rr, d.nq, HEAD_DIM]) };
            let kst = [kh * HEAD_DIM, HEAD_DIM, 1];
            let kv = unsafe { view_strided(&a.k, c0 * HEAD_DIM, &[d.nkv, rr, HEAD_DIM], &kst) };
            let vv = unsafe { view_strided(&a.v, c0 * HEAD_DIM, &[d.nkv, rr, HEAD_DIM], &kst) };
            // Packed forwards (P5) use per-token tables gathered at their positions.
            let (tc, ts, tq) = match packed {
                Some(p) => (&p.cos, &p.sin, &p.qs),
                None => (&*self.cos, &*self.sin, &*self.qs),
            };
            let cos = unsafe { view(tc, c0 * rope::HALF, &[rr, rope::HALF]) };
            let sin = unsafe { view(ts, c0 * rope::HALF, &[rr, rope::HALF]) };
            let qs = unsafe { view(tq, c0, &[rr]) };
            // f16 path: cover the rows up to the next multiple of 64 too, within
            // the view (K / V tail rows zeroed for the attention's last key
            // tile; rows past the view load as zeros).
            let grid = if !geo.attn_cap {
                rows
            } else if geo.grid_cap {
                vr
            } else {
                rows.next_multiple_of(FMHA_BM).min(vr)
            };
            rope::launch_qkv_rope_pack_lim(ctx, &qv, &kv, &vv, &qkv, &cos, &sin, &qs, grid, d.nq, d.nkv, Some(&a.d_t), c0)?;
        }

        // ---- Attention (non-causal; block-masked for packed forwards, P5).
        let span_len = packed.map_or(t, |p| p.max_read_len);
        // The FP8 and block-masked kernels take capacity views (rows rounded
        // up to `fmha_masked::CAP_ALIGN`, length as an f32 scalar): one JIT
        // variant for every read / batch length.
        if self.cfg.attn.fp8_for(span_len) {
            // FP8 attention (review 2.7.3): Q/K/V to e4m3 once per layer
            // (block-masked kernel for packed forwards).
            let q = unsafe { view(&a.q, 0, &[tp, d.nq, HEAD_DIM]) };
            let k = unsafe { super::fmha_masked::kv_cap_view(&a.k, d.nkv, t, kv_hs) };
            let v = unsafe { super::fmha_masked::kv_cap_view(&a.v, d.nkv, t, kv_hs) };
            let sz = fmha_fp8::qkv8_bytes(t, d.nq, d.nkv);
            let sh = fmha_fp8::qkv8_shapes(t, d.nq, d.nkv);
            let off = |i: usize| dptr(&a.kv8) + sz[..i].iter().sum::<usize>() as u64;
            let (q8, qs) = unsafe { (raw_as(&a.xq, off(0), &sh[0]), raw_as(&a.xq, off(1), &sh[1])) };
            let (k8, ks) = unsafe { (raw_as(&a.xq, off(2), &sh[2]), raw_as(&a.xq, off(3), &sh[3])) };
            let (v8, vs) = unsafe { (raw_as(&a.xq, off(4), &sh[4]), raw_as(&a.xq, off(5), &sh[5])) };
            let ops = Qkv8 { t, q8: &q8, qs: &qs, k8: &k8, ks: &ks, v8: &v8, vs: &vs, had: &self.hadamard, rotate: self.attn_rotate };
            fmha_fp8::launch_quant(ctx, &ops, &q, &k, &v, d.nq, d.nkv)?;
            let att = unsafe { view(&a.att, 0, &[tp, d.nq, HEAD_DIM]) };
            match packed {
                Some(p) => fmha_fp8::launch_fmha_fp8_masked(ctx, &att, &ops, &p.mask, d.nq, d.nkv, self.qk_scale),
                None => fmha_fp8::launch_fmha_fp8(ctx, &att, &ops, d.nq, d.nkv, self.qk_scale),
            }
            .with_context(|| format!("layer {l}"))?;
        } else if let Some(p) = packed {
            let q = unsafe { view(&a.q, 0, &[tp, d.nq, HEAD_DIM]) };
            let k = unsafe { super::fmha_masked::kv_cap_view(&a.k, d.nkv, t, kv_hs) };
            let v = unsafe { super::fmha_masked::kv_cap_view(&a.v, d.nkv, t, kv_hs) };
            let att = unsafe { view(&a.att, 0, &[tp, d.nq, HEAD_DIM]) };
            super::fmha_masked::launch_fmha_block_masked(ctx, &att, &q, &k, &v, &p.mask, d.nq, d.nkv, self.qk_scale)?;
        } else {
            // f16 (`fmha_f16`: device key count, so one variant / graph for
            // every length): fixed-capacity views on the native path, exact
            // `t`-row views (output `tp` rows) otherwise.
            let (qr, orows) = if geo.attn_cap { (geo.cap, geo.cap.next_multiple_of(FMHA_BM)) } else { (t, tp) };
            let q = unsafe { view(&a.q, 0, &[qr, d.nq, HEAD_DIM]) };
            let kst = [kh * HEAD_DIM, HEAD_DIM, 1];
            let k = unsafe { view_strided(&a.k, 0, &[d.nkv, qr, HEAD_DIM], &kst) };
            let v = unsafe { view_strided(&a.v, 0, &[d.nkv, qr, HEAD_DIM], &kst) };
            let att = unsafe { view(&a.att, 0, &[orows, d.nq, HEAD_DIM]) };
            let grid = if geo.grid_cap { geo.cap } else { t };
            super::fmha_f16::launch(ctx, &att, &q, &k, &v, &a.d_t, grid, d.nq, d.nkv, self.qk_scale).with_context(|| format!("layer {l}"))?;
        }

        // ---- O projection, accumulated into the residual.
        for c0 in (0..t).step_by(c.qkv) {
            let (rows, vr) = span(c0, c.qkv);
            let att = unsafe { view(&a.att, c0 * qw, &[vr, qw]) };
            self.linear(ctx, &w.o, &att, vr, dptr(&a.resid) + (c0 * h * 4) as u64, h, true, &a.xq, Some(lim(rows, vr)))?;
        }

        // ---- MLP, chunked.
        let inter = d.inter;
        for c0 in (0..t).step_by(c.mlp) {
            let (rows, vr) = span(c0, c.mlp);
            let lm = lim(rows, vr);
            let xr = unsafe { view(&a.resid, c0 * h, &[vr, h]) };
            let xn = unsafe { view(&a.xn, 0, &[vr, h]) };
            let gu = unsafe { view(&a.f32s, 0, &[vr, 2 * inter]) };
            if self.rms_quant_native(ctx, &w.gate_up, &xr, w.mlp_norm, vr, &a.xq, lm)? {
                self.linear_native(ctx, &w.gate_up, None, vr, dptr(&gu), 2 * inter, false, &a.xq, Some(lm))?;
            } else {
                self.rms(ctx, &xn, &xr, w.mlp_norm, lm.grid_m)?;
                self.linear(ctx, &w.gate_up, &xn, vr, dptr(&gu), 2 * inter, false, &a.xq, Some(lm))?;
            }
            if self.fused_swiglu() {
                // SwiGLU fused with the down input's quantization (the same
                // f16 values `nemo_silu_mul` would produce).
                self.silu_quant_native(ctx, &w.down, &gu, vr, &a.xq, lm)?;
                self.linear_native(ctx, &w.down, None, vr, dptr(&a.resid) + (c0 * h * 4) as u64, h, true, &a.xq, Some(lm))?;
                continue;
            }
            let hh = unsafe { view(&a.h, 0, &[vr, inter]) };
            let dt = crate::dense_fp4::borrow_d_t(&a.d_t);
            unsafe {
                nemo_silu_mul(&hh, &gu, &dt)
                    .generics(vec![EW_BC.to_string(), (inter / EW_BC).to_string()])
                    .grid((lm.grid_m as u32, (inter / EW_BC) as u32, 1))
                    .execute(ctx)
            }
            .map_err(kerr("nemo_silu_mul"))?;
            self.linear(ctx, &w.down, &hh, vr, dptr(&a.resid) + (c0 * h * 4) as u64, h, true, &a.xq, Some(lm))?;
        }
        Ok(())
    }
}

impl Engine {
    /// Native mode: RMSNorm of `x` (weight at `w`) quantized straight into
    /// `xq` for `lin`'s input (review 2.7.2; the same codes as RMSNorm to
    /// f16 then quantize). Returns false (nothing launched) outside native
    /// mode, when `lin`'s parts do not share one input quantization, or with
    /// `GROUT_NEMO_NATIVE_FUSE=0`; then the caller runs the unfused path.
    #[allow(clippy::too_many_arguments)]
    fn rms_quant_native(
        &self,
        ctx: &ExecutionContext,
        lin: &LinearRef,
        x: &Tensor<f32>,
        w: u64,
        rows: usize,
        xq: &Tensor<f16>,
        lim: crate::dense_fp4::RowLimit,
    ) -> Result<bool> {
        use crate::dense_fp4 as df;
        let LinearData::Native(nr) = &lin.data else { return Ok(false) };
        if !one_input_quant(lin) || self.cfg.mode != ArithMode::Native || !self.cfg.native_fuse {
            return Ok(false);
        }
        let is = f32::from_bits(act_bits(&lin.parts[0].act));
        let h = lin.k;
        let xq_bytes = 2 * xq.shape().iter().map(|&d| d as usize).product::<usize>();
        ensure!(native_act_bytes(rows, h, nr.fp4) <= xq_bytes, "native activation scratch too small ({rows}x{h})");
        let wv = unsafe { raw_view::<f32>(x, w, &[h]) };
        let base = dptr(xq);
        let v = |off: usize, n: usize| unsafe { raw_as::<u8>(xq, base + off as u64, &[rows, n]) };
        if nr.fp4 {
            df::rms_quantize_nvfp4_lim(ctx, x, &wv, self.rms_eps(), is, &reint(&v(0, h / 2)), &reint(&v(native_scale_off(rows, h), h / 16)), Some(lim))?;
        } else {
            df::rms_quantize_fp8_lim(ctx, x, &wv, self.rms_eps(), is, &reint(&v(0, h)), Some(lim))?;
        }
        Ok(true)
    }

    /// Native mode: `f16(silu(gate) · up)` of `gu` quantized straight into
    /// `xq` for `down`'s (single) part.
    fn silu_quant_native(
        &self,
        ctx: &ExecutionContext,
        down: &LinearRef,
        gu: &Tensor<f32>,
        rows: usize,
        xq: &Tensor<f16>,
        lim: crate::dense_fp4::RowLimit,
    ) -> Result<()> {
        use crate::dense_fp4 as df;
        let k = down.k;
        let nr = down.native()?;
        let is = match down.parts[0].act {
            ActQuant::Nvfp4 { input_scale } | ActQuant::Fp8 { input_scale } => input_scale,
            ActQuant::None => bail!("native mode: BF16 down"),
        };
        let xq_bytes = 2 * xq.shape().iter().map(|&d| d as usize).product::<usize>();
        ensure!(native_act_bytes(rows, k, nr.fp4) <= xq_bytes, "native activation scratch too small ({rows}x{k})");
        let base = dptr(xq);
        let v = |off: usize, w: usize| unsafe { raw_as::<u8>(xq, base + off as u64, &[rows, w]) };
        if nr.fp4 {
            df::silu_mul_quantize_nvfp4_lim(ctx, gu, is, &reint(&v(0, k / 2)), &reint(&v(native_scale_off(rows, k), k / 16)), Some(lim))
        } else {
            df::silu_mul_quantize_fp8_lim(ctx, gu, is, &reint(&v(0, k)), Some(lim))
        }
    }
}

/// The bits of a part's input scale (0 for BF16 parts).
fn act_bits(a: &ActQuant) -> u32 {
    match *a {
        ActQuant::Nvfp4 { input_scale } | ActQuant::Fp8 { input_scale } => input_scale.to_bits(),
        ActQuant::None => 0,
    }
}

/// Output-row ranges of a native linear's GEMMs: runs of adjacent parts with
/// the same input scale and weight scale bits (one GEMM each).
fn native_runs(lin: &LinearRef, nr: &NativeRef) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut i = 0;
    while i < lin.parts.len() {
        let mut j = i + 1;
        while j < lin.parts.len()
            && act_bits(&lin.parts[j].act) == act_bits(&lin.parts[i].act)
            && nr.wscale[j].to_bits() == nr.wscale[i].to_bits()
        {
            j += 1;
        }
        v.push((lin.parts[i].rows.start, lin.parts[j - 1].rows.end));
        i = j;
    }
    v
}

/// Whether all of `lin`'s parts share one (non-BF16) input quantization
/// (then the RMSNorm can quantize it directly).
fn one_input_quant(lin: &LinearRef) -> bool {
    let b = act_bits(&lin.parts[0].act);
    lin.parts[0].act != ActQuant::None && lin.parts.iter().all(|p| p.act != ActQuant::None && act_bits(&p.act) == b)
}

/// Byte offset of the NVFP4 activation block scales `[rows, k/16]` in the
/// native activation scratch (after the codes `[rows, k/2]`), 256-byte
/// aligned whatever `rows` and `k` are.
/// Head stride (elements) of the arena K/V (`[Hkv, T, 128]` per layer, written by the rope pack): `T` rounded up to
/// the attention tile when the arena has room, so the long / packed attention kernels get disjoint capacity views of
/// one JIT variant for every length (`fmha_masked::kv_cap_view`); else `T` (a read at an unaligned capacity). The
/// stride's divisibility hint is 16 either way, so the rope pack and dense attention keys do not change.
fn kv_head_stride(a: &Arena, d: Dims, t: usize) -> usize {
    let tp = t.next_multiple_of(FMHA_BM);
    (if d.nkv * tp * HEAD_DIM <= a.sizes.kv { tp } else { t }) * HEAD_DIM
}

pub(crate) fn native_scale_off(rows: usize, k: usize) -> usize {
    (rows * k / 2).next_multiple_of(256)
}

/// Bytes of one packed native activation: NVFP4 codes + aligned scales, or
/// FP8 codes.
pub(crate) fn native_act_bytes(rows: usize, k: usize, fp4: bool) -> usize {
    if fp4 { native_scale_off(rows, k) + rows * k / 16 } else { rows * k }
}

/// A contiguous `shape` view of raw device memory at `ptr` (context of `like`).
///
/// SAFETY: `ptr` holds at least `shape.product()` elements, kept alive.
unsafe fn raw_as<T: cutile::DType>(like: &Tensor<f16>, ptr: u64, shape: &[usize]) -> Tensor<T> {
    let mut strides = vec![1i32; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1] as i32;
    }
    unsafe { Tensor::borrow_raw_parts(ptr, like.context().clone(), shape.iter().map(|&d| d as i32).collect(), strides) }
}

/// The same device bytes as `T` (same shape).
fn reint<T: cutile::DType>(t: &Tensor<u8>) -> Tensor<T> {
    let shape: Vec<i32> = t.shape().to_vec();
    let strides: Vec<i32> = t.strides().to_vec();
    unsafe { Tensor::borrow_raw_parts(dptr(t), t.context().clone(), shape, strides) }
}

// ---- The loader's weights (`weights.rs`, agent P1 A) ----------------------

use super::config::DecisionConfig;
use super::quant_emu;
use super::weights::{DecisionWeights, Embed, Linear, LinearWeights};

/// Engine dimensions of a checkpoint config.
pub fn dims_of(cfg: &DecisionConfig) -> Result<Dims> {
    ensure!(cfg.head_dim == HEAD_DIM, "head_dim {} (the engine supports 128)", cfg.head_dim);
    Ok(Dims {
        hidden: cfg.hidden,
        nq: cfg.heads,
        nkv: cfg.kv_heads,
        inter: cfg.intermediate,
        layers: cfg.layers,
        vocab: cfg.vocab,
    })
}

/// RoPE parameters of a checkpoint config.
pub fn rope_of(cfg: &DecisionConfig) -> Result<RopeParams> {
    let r = &cfg.rope;
    ensure!(r.truncate.unwrap_or(true), "YaRN truncate = false is not implemented");
    Ok(RopeParams {
        theta: r.theta,
        factor: r.factor,
        original_max: r.original_max_position_embeddings,
        beta_fast: r.beta_fast,
        beta_slow: r.beta_slow,
        mscale: r.mscale,
        mscale_all_dim: r.mscale_all_dim,
        qscale_beta: r.llama_4_scaling_beta,
        qscale_bf16: true,
        head_dim: cfg.head_dim,
    })
}

fn linear_ref(l: &Linear) -> LinearRef {
    use super::weights::NativeLinear;
    let data = match &l.weights {
        LinearWeights::F16(w) => LinearData::F16(dptr(w)),
        LinearWeights::Native(nl) => {
            // BF16 parts never reach native mode (the loader rejects them).
            let wscale = l.parts.iter().map(|p| p.format.weight_scale().unwrap_or(f32::NAN)).collect();
            LinearData::Native(match nl {
                NativeLinear::Nvfp4 { codes, scales } => NativeRef { fp4: true, codes: dptr(codes), scales: dptr(scales), wscale },
                NativeLinear::Fp8 { codes } => NativeRef { fp4: false, codes: dptr(codes), scales: 0, wscale },
            })
        }
    };
    LinearRef {
        data,
        n: l.n,
        k: l.k,
        parts: l.parts.iter().map(|p| PartRef { name: p.name, rows: p.rows.clone(), act: p.format.act() }).collect(),
    }
}

/// The engine's view of loaded weights (kept alive through `w`).
pub fn weights_ref(w: &Arc<DecisionWeights>) -> Result<WeightsRef> {
    // A partial load (`LoadOptions::layers`) runs just those layers.
    let dims = Dims { layers: w.layers.len(), ..dims_of(&w.cfg)? };
    let layers = w
        .layers
        .iter()
        .map(|l| LayerRef {
            attn_norm: dptr(&l.attn_norm),
            qkv: linear_ref(&l.qkv),
            o: linear_ref(&l.o),
            mlp_norm: dptr(&l.mlp_norm),
            gate_up: linear_ref(&l.gate_up),
            down: linear_ref(&l.down),
        })
        .collect();
    let embed = match &w.embed {
        Embed::Device(t) => EmbedRef::Device(dptr(t)),
        Embed::Host(rows) => {
            let rows = rows.clone();
            EmbedRef::Host(Box::new(move |id, out| rows.row_into(id as usize, out)))
        }
    };
    let keep: Arc<dyn Any + Send + Sync> = w.clone();
    Ok(WeightsRef { dims, rms_eps: w.cfg.rms_eps, embed, layers, keepalive: vec![keep] })
}

/// [`ActQuantizer`] over the loader's fake-quant kernels (`quant_emu.rs`).
pub struct EmuQuant;

impl ActQuantizer for EmuQuant {
    fn fake_quant(&self, ctx: &ExecutionContext, out: &Tensor<f16>, x: &Tensor<f16>, act: ActQuant) -> Result<()> {
        let rows = x.shape()[0] as usize;
        quant_emu::fake_quant(ctx, act, x, out, rows)
    }
}

impl Engine {
    /// The engine over loaded weights, in the weights' arithmetic mode.
    /// Attention precision from `GROUT_NEMO_ATTN` (see [`Engine::for_weights_attn`]).
    pub fn for_weights(stream: &Arc<Stream>, w: &Arc<DecisionWeights>, max_seq: usize, chunks: Chunks, prealloc: bool) -> Result<Self> {
        Self::for_weights_attn(stream, w, max_seq, chunks, prealloc, AttnPrecision::from_env()?)
    }

    /// [`Engine::for_weights`] with an explicit attention precision.
    pub fn for_weights_attn(
        stream: &Arc<Stream>,
        w: &Arc<DecisionWeights>,
        max_seq: usize,
        chunks: Chunks,
        prealloc: bool,
        attn: AttnPrecision,
    ) -> Result<Self> {
        let mode = w.mode;
        let cfg = EngineConfig { max_seq, chunks, mode, prealloc, native_fuse: native_fuse_from_env(), attn };
        let quant: Option<Box<dyn ActQuantizer>> = if mode == ArithMode::Emulated { Some(Box::new(EmuQuant)) } else { None };
        Self::new(stream, weights_ref(w)?, &rope_of(&w.cfg)?, quant, cfg)
    }
}
