//! Text engine: chunked prefill, decode and multi-row blocks over the native NVFP4 weights. Owner: CORE.
//!
//! One block = `forward_block`: `kv.begin_block(t)`, embedding, 52 layers, final norm; nothing is committed until
//! [`Engine::commit`]. Logits are computed on demand for any rows of the last block ([`Engine::logits`]).
//!
//! # Arithmetic ([`Policy`])
//! - `Reference`: every projection W4A16. A projection's weight rows are dequantized to f16 in a shared staging buffer
//!   (`nvfp4_to_f16`, at most [`STAGE_ELEMS`] elements at a time, always cut the same way) and multiplied by cuBLAS
//!   (f16 x f16, f32 accumulate). The lm_head is tiled through the same staging.
//! - `Fast`: also W4A16 everywhere, through the faster kernels.
//! - `W4a4x2` (the default): `Fast` with all four projections of *prefill* blocks in two-term FP4 ([`super::fp4x2`]): exact weights,
//!   inputs as a sum of two NVFP4 terms. Passes the quality gate; no weight staging.
//! - `W4a4` (opt-in): `Fast` with the MLP projections of *prefill* blocks in W4A4 ([`MlpPrefill`]). Not a default: it
//!   fails the quality gate with both activation scales ([`W4A4_HELP`]). Which arithmetic a token gets depends on the
//!   block kind, never on the block's row count, so a short last chunk is computed like a long one.
//!
//! Activations live in one arena of `chunk` rows (rounded up to 64); kernels get fixed-capacity views, so their JIT
//! variants do not depend on the block length. The residual stream ping-pongs between two buffers.

use super::attn::{self, AttnPath, AttnScratch, KvExpand};
use super::config::*;
use super::{fp4x2, fp8};
use super::trellis::{PackedTrellisWeight, TrellisInfo};
use super::kernels::{self as k, ROWS_PAD};
use super::kv::{GlimmerKv, KvConfig};
use super::tree::{MoveTable, Tree};
use super::weights::{self, GlimmerWeights, LayerWeights, LoadOptions, MlpWeight, NvLinear, alloc, dptr};
use crate::cublas::gemm_f16_f32out_ldbc_raw;
use crate::dense_fp4::{Nvfp4Weight, RowLimit, gemm_nvfp4_lim, unbounded_d_t};
use crate::inkling::engine::{RawGraph, SamplingParams};
use crate::nemotron_decision::dequant::nvfp4_to_f16;
use crate::qwen4::{StepBuf, memlog};
use super::simt_gemv::{self, Out, W4};
use std::cell::Cell;
use crate::tok::{Tokenizer, TokenizerExt};
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::{Context, Stream, f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::Tensor;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// f16 elements of the weight staging buffer (the fused attention projection, 110.5 MiB).
pub const STAGE_ELEMS: usize = QKVG_ROWS * HIDDEN;
/// Rows per logits batch.
pub const LOGIT_ROWS: usize = 16;
/// `EngineOptions::chunk`: the largest of [`CHUNKS`] that fits, see `resolve_memory`.
pub const CHUNK_AUTO: usize = 0;
/// Prefill chunk sizes tried by `CHUNK_AUTO`. One weight dequantization (~55 ms over all layers) serves a whole chunk:
/// measured at pp8192, 8192 rows are 14% and 4096 rows 6% faster than 2048. They cost 3.2 / 1.6 / 0.8 / 0.4 GB of
/// activations, plus as many more rows in each local KV ring.
pub const CHUNKS: [usize; 4] = [8192, 4096, 2048, 1024];
pub const DEFAULT_MAX_SEQ: usize = 32768;

/// MLP arithmetic of prefill blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlpPrefill {
    W4A16,
    /// NVFP4 activations, the checkpoint's static `input_scale`.
    W4A4Static,
    /// NVFP4 activations, per-token scales (the QAT recipe).
    W4A4Dynamic,
    /// Two NVFP4 terms, one per-token scale, on all four projections and not only the MLP's.
    W4A4x2,
}

impl MlpPrefill {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "w4a16" => Self::W4A16,
            "static" => Self::W4A4Static,
            "dynamic" => Self::W4A4Dynamic,
            "w4a4x2" => Self::W4A4x2,
            o => bail!("prefill arithmetic `{o}` (expected w4a16, static, dynamic or w4a4x2)"),
        })
    }

    /// One-term FP4 MLP activations: fails the quality gate, and the arena needs buffers for the codes.
    pub fn one_term(self) -> bool {
        matches!(self, Self::W4A4Static | Self::W4A4Dynamic)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Policy {
    pub mlp_prefill: MlpPrefill,
    pub attn: AttnPath,
    pub step: StepPath,
}

/// Projections of step blocks (decode, verify; at most [`LOGIT_ROWS`] rows) and of logits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepPath {
    /// Staged f16 weights + cuBLAS, as in prefill. A row's bits depend on the block's row count.
    Staged,
    /// Native NVFP4 cuda-oxide kernels and fused residual glue, replayed from a CUDA graph per row count. A row's bits
    /// do not depend on the block's row count. Needs the PTX (`simt_gemv::simt_on`), else staged.
    Simt,
}

impl Policy {
    pub fn reference() -> Self {
        Self { mlp_prefill: MlpPrefill::W4A16, attn: AttnPath::Reference, step: StepPath::Staged }
    }

    /// `fast`; its axes can be set one by one: `GROUT_GLIMMER_ATTN=reference|fast`, `GROUT_GLIMMER_STEP=staged|simt`.
    fn fast() -> Result<Self> {
        let axis = |name: &str, slow: &str, quick: &str| match std::env::var(name).ok().as_deref() {
            None => Ok(true),
            Some(v) if v == quick => Ok(true),
            Some(v) if v == slow => Ok(false),
            Some(v) => Err(anyhow!("{name}={v} (expected {slow} or {quick})")),
        };
        Ok(Self {
            mlp_prefill: MlpPrefill::W4A16,
            attn: if axis("GROUT_GLIMMER_ATTN", "reference", "fast")? { AttnPath::Fast } else { AttnPath::Reference },
            step: if axis("GROUT_GLIMMER_STEP", "staged", "simt")? { StepPath::Simt } else { StepPath::Staged },
        })
    }

    /// `--arith`: `reference`, `fast`, `w4a4x2` or `w4a4`. `GROUT_GLIMMER_W4A4_SCALE=static|dynamic` picks the latter's scale.
    pub fn parse(arith: &str) -> Result<Self> {
        match arith {
            "reference" => Ok(Self::reference()),
            "fast" => Self::fast(),
            "w4a4" => {
                let scale = std::env::var("GROUT_GLIMMER_W4A4_SCALE").ok();
                let mlp_prefill = scale.as_deref().map_or(Ok(W4A4_SCALE), MlpPrefill::parse)?;
                ensure!(mlp_prefill.one_term(), "GROUT_GLIMMER_W4A4_SCALE: expected static or dynamic");
                Ok(Self { mlp_prefill, ..Self::fast()? })
            }
            "w4a4x2" => Ok(Self { mlp_prefill: MlpPrefill::W4A4x2, ..Self::fast()? }),
            o => bail!("--arith `{o}` (expected reference, fast, w4a4x2 or w4a4)"),
        }
    }
}

/// Activation scale of `--arith w4a4` (both fail the gate; the choice is by speed, see TODO.md).
pub const W4A4_SCALE: MlpPrefill = MlpPrefill::W4A4Static;
/// Measured on 33,429 positions against the BF16 model.
pub const W4A4_HELP: &str = "W4A4 MLP activations in prefill raise the KL against BF16 to 1.28x (static scale) / 1.23x (dynamic) \
of W4A16's and the loss by 0.0079 / 0.0051 nats/token; the limits for a default are 1.15x and 0.005";

/// `--arith` without a flag: two-term FP4 prefill. The user's decision of 2026-12-19, see TODO.md; `fast` is W4A16.
pub const ARITH_DEFAULT: &str = "w4a4x2";

/// Trellis MLPs in FP8 where prefill is [`MlpPrefill::W4A4x2`]; `GROUT_GLIMMER_TRELLIS_FP8=0`: in f16 (half the
/// speed, KL against BF16 1.5-6.7% lower).
pub fn trellis_fp8() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GROUT_GLIMMER_TRELLIS_FP8").map_or(true, |v| v != "0"))
}

/// `--kv-dtype auto` and no flag: [`kv_default`].
pub const KV_AUTO: &str = "auto";
/// NVFP4 global layers with the prefill chunk's own rows exact, whatever the free memory. The user's decision of
/// 2026-12-19, knowing the cost in [`NVFP4_NOTE`], which is over the +0.005 the gates allowed.
pub const KV_DEFAULT: &str = "nvfp4,own";

/// [`KV_DEFAULT`], read by prefill chunks in MXFP8 where the prefill arithmetic is [`ARITH_DEFAULT`]: so `--arith fast` alone
/// gives W4A16 with f16 attention. `GROUT_GLIMMER_ATTN_FP8` overrides it ([`KvConfig::fp8`]).
pub fn kv_default(p: &Policy) -> &'static str {
    if p.mlp_prefill == MlpPrefill::W4A4x2 { "nvfp4,own,fp8" } else { KV_DEFAULT }
}
const NVFP4_NOTE: &str = "NVFP4 global KV (the default) costs some quality on long decodes: +0.006 to +0.009 nats/token against \
f16 KV, measured at 16K-27K tokens; --kv-dtype f16 avoids it and takes 3.6x the memory per token";
const W4A4_KV_WARNING: &str = "warning: --arith w4a4 on top of NVFP4 KV combines two lossy modes: the KL against BF16 is 1.31-1.34x \
of W4A16's; add --kv-dtype f16 for W4A4 alone";

/// What to tell the user about the quality of KV `format` with these prefill MLPs.
pub fn quality_notes(format: &str, mlp: MlpPrefill) -> Vec<String> {
    let mut v = Vec::new();
    if format != "f16" {
        v.push(format!("note: {NVFP4_NOTE}"));
        if mlp.one_term() {
            v.push(W4A4_KV_WARNING.to_string());
        }
    }
    v
}

/// What to tell the user about trellis MLPs (TRELLIS.md §5d: default prefill arithmetic, 33423 tokens).
pub fn trellis_note(t: &TrellisInfo) -> String {
    let Some(s) = t.uniform() else {
        let of = |r: usize| t.matrices.iter().filter(|m| m.0.r == r).count();
        let parts: Vec<String> = [7, 6, 5].into_iter().filter(|&r| of(r) > 0).map(|r| format!("{} at R={r}", of(r))).collect();
        return format!("note: trellis MLPs of mixed bitrates (matrices: {}; {:.2} GiB) instead of the checkpoint's", parts.join(", "), t.bytes() as f64 / (1u64 << 30) as f64);
    };
    // Measured for the importance-weighted files (`--importance`, the `_hm` ones), `--arith w4a4x2`, chunk 128 (TRELLIS.md §5e).
    let measured = match (s.l, s.r) {
        (16, 7) => "KL against BF16 0.064, NLL +0.030 (importance-weighted file)",
        (16, 6) => "KL against BF16 0.083, NLL +0.032 (importance-weighted file)",
        (14, 5) => "KL against BF16 0.123, NLL +0.054 (importance-weighted file)",
        _ => "KL against BF16 not measured",
    };
    format!("note: trellis MLPs (L={}, R={}) instead of the checkpoint's: {measured}; the NVFP4 ones have 0.068 and +0.037", s.l, s.r)
}

#[derive(Clone, Debug)]
pub struct EngineOptions {
    /// Context length; `qwen4::engine::MAX_SEQ_AUTO` = the largest that fits (see `auto_max_seq`).
    pub max_seq: usize,
    /// Most rows in one block, or [`CHUNK_AUTO`].
    pub chunk: usize,
    /// Device bytes to leave for what is loaded later (drafter, image encoder) when anything here is automatic.
    pub reserve: usize,
    pub policy: Policy,
    pub layers: Option<std::ops::Range<usize>>,
    /// Global layers' KV: a `KvConfig::with_format` string, or `None` / [`KV_AUTO`].
    pub kv: Option<String>,
    /// See [`LoadOptions::trellis_mlp`] (read by [`Engine::load`] only).
    pub trellis_mlp: Option<PathBuf>,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self { max_seq: DEFAULT_MAX_SEQ, chunk: CHUNK_AUTO, reserve: 0, policy: Policy::reference(), layers: None, kv: None, trellis_mlp: None }
    }
}

/// What a block is for: prefill blocks may use cheaper arithmetic, step blocks (decode, verify) never do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    Prefill,
    Step,
}

/// Residual rows that replace token embeddings (image features). `positions` are absolute token positions, strictly
/// increasing; `rows` `[positions.len(), HIDDEN]` f32 on the device, already through `perception_emb_norm`: they are
/// written after `embed_norm`, unchanged.
pub struct EmbedOverride {
    pub positions: Vec<usize>,
    pub rows: Tensor<f32>,
}

/// An intermediate tensor shown to a [`Probe`] (rows `0..t` are live).
pub enum ProbeT<'a> {
    F32(&'a Tensor<f32>),
    F16(&'a Tensor<f16>),
}

/// Debug hook: `(layer, name, tensor)` after each step of a layer, with the stream idle. Names follow the reference
/// dumps: `input_norm`, `qkvg`, `attn_gated`, `o`, `resid_mid`, `pre_ff_norm`, `mlp_gate_up`, `down_in`, `down`, `hidden`
/// (and `embed_norm` with layer 0, before the first).
pub type Probe<'a> = &'a mut dyn FnMut(usize, &str, ProbeT) -> Result<()>;

#[derive(Default)]
pub struct BlockOpts<'a> {
    pub embeds: Option<&'a EmbedOverride>,
    /// Layers whose output residual is kept for [`Engine::tap`].
    pub taps: &'a [usize],
    pub probe: Option<Probe<'a>>,
    /// Parent row of every row: the block is a draft tree ([`super::tree`]). Step blocks only; needs
    /// [`Engine::rows_independent`]. `None`: the rows follow each other.
    pub tree: Option<&'a [u8]>,
}

struct Arena {
    /// Rows (a multiple of 64).
    cap: usize,
    ids: Tensor<u32>,
    resid: [Tensor<f32>; 2],
    /// Norm output: the next projection's input (the final norm's after the last layer).
    x: Tensor<f16>,
    /// The memory of `proj`, `y` and `stage` in this order. Behind the attention's `cap * QKVG_ROWS` f32 it holds the
    /// expanded KV during a prefill block's attention, see [`Arena::kv_expand`].
    slab: Tensor<f32>,
    /// Fused projection outputs, `cap * 2 * INTER` f32.
    proj: Tensor<f32>,
    /// Gated attention output (o input).
    attn: Tensor<f16>,
    /// SwiGLU output (down input); the softmax state of the expanded attention during that.
    swiglu: Tensor<f16>,
    /// o / down output.
    y: Tensor<f32>,
    ones: Tensor<f32>,
    rs: Tensor<f32>,
    /// Quantized activation codes and scales (W4A4), sized for the down input.
    qc: Tensor<u8>,
    qs: Tensor<u8>,
    stage: Tensor<f16>,
    logits: [Tensor<f32>; 2],
}

impl Arena {
    fn new(stream: &Arc<Stream>, chunk: usize, w4a4: bool) -> Result<Self> {
        let cap = chunk.next_multiple_of(ROWS_PAD);
        let q = if w4a4 { cap } else { 1 };
        let s = stream;
        let (proj_len, y_len) = (cap * 2 * INTER * 4, cap * HIDDEN * 4);
        let slab: Tensor<f32> = alloc(s, &[(proj_len + y_len) / 4 + STAGE_ELEMS / 2])?;
        // SAFETY: views of the slab, which the arena owns.
        let (proj, y, stage) = unsafe {
            (
                view(&slab, 0, &[cap, 2 * INTER], &[2 * INTER, 1]),
                view(&slab, proj_len, &[cap, HIDDEN], &[HIDDEN, 1]),
                view(&slab, proj_len + y_len, &[STAGE_ELEMS], &[1]),
            )
        };
        let a = Self {
            cap,
            slab,
            ids: alloc(s, &[cap])?,
            resid: [alloc(s, &[cap, HIDDEN])?, alloc(s, &[cap, HIDDEN])?],
            x: alloc(s, &[cap, HIDDEN])?,
            proj,
            attn: alloc(s, &[cap, Q_WIDTH])?,
            swiglu: alloc(s, &[cap, INTER])?,
            y,
            ones: alloc(s, &[cap])?,
            rs: alloc(s, &[cap])?,
            qc: alloc(s, &[q * INTER / 2])?,
            qs: alloc(s, &[q * INTER / 16])?,
            stage,
            logits: [alloc(s, &[LOGIT_ROWS, VOCAB])?, alloc(s, &[LOGIT_ROWS, VOCAB])?],
        };
        // Padding rows are computed like live ones: start them finite.
        for (p, n) in [
            (dptr(&a.ids), cap * 4),
            (dptr(&a.resid[0]), cap * HIDDEN * 4),
            (dptr(&a.resid[1]), cap * HIDDEN * 4),
            (dptr(&a.x), cap * HIDDEN * 2),
            (dptr(&a.proj), cap * 2 * INTER * 4),
            (dptr(&a.attn), cap * Q_WIDTH * 2),
            (dptr(&a.swiglu), cap * INTER * 2),
            (dptr(&a.y), cap * HIDDEN * 4),
        ] {
            unsafe { cutile::cuda_core::memset_d8_async(p, 0, n, s) }.map_err(|e| anyhow!("memset: {e:?}"))?;
        }
        let one = vec![1f32; cap];
        unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&a.ones), one.as_ptr(), cap, s) }.map_err(|e| anyhow!("H2D: {e:?}"))?;
        s.synchronize().map_err(|e| anyhow!("sync: {e:?}"))?;
        Ok(a)
    }

    /// The scratch of the prefill attention over NVFP4 KV, in memory that is dead while it runs: the slab behind the
    /// q|k|v|gate columns, i.e. the previous layer's gate|up (read last by its SwiGLU), `y` (by its residual add) and the
    /// staged weights, and for the softmax state `swiglu` (read last by its down projection). All are written again
    /// after this layer's attention, before anything reads them. What stays behind in padding rows is junk like theirs (no
    /// row reads another). Step blocks, taps, the norms' outputs and logits are elsewhere or come later.
    ///
    /// Room for 148 positions per arena row and 113,152 more: 416K at chunk 2048, 720K at 4096, more than the model has at
    /// 8192. Longer contexts take several passes.
    fn kv_expand(&self, stream: &Arc<Stream>, fp8: bool) -> Result<KvExpand> {
        let off = self.cap * QKVG_ROWS * 4;
        let len = self.slab.shape()[0] as usize * 4 - off;
        // SAFETY: the arena is never reallocated and is dropped with the engine; see above for what is live.
        unsafe { KvExpand::over(stream, (dptr(&self.slab) + off as u64, len), (dptr(&self.swiglu), self.cap * INTER * 2), self.cap, fp8) }
    }

    fn bytes(chunk: usize, w4a4: bool) -> usize {
        let cap = chunk.next_multiple_of(ROWS_PAD);
        let q = if w4a4 { cap } else { 1 };
        cap * (4 + 3 * HIDDEN * 4 + HIDDEN * 2 + 8 * INTER + Q_WIDTH * 2 + INTER * 2 + 8)
            + q * (INTER / 2 + INTER / 16)
            + STAGE_ELEMS * 2
            + 2 * LOGIT_ROWS * VOCAB * 4
    }
}

/// A view of `t`'s memory.
///
/// # Safety
/// `t` must outlive the view and hold `shape` with `strides` (elements) from element `off` on.
unsafe fn view<A: cutile::DType, T: cutile::DType>(t: &Tensor<A>, off_bytes: usize, shape: &[usize], strides: &[usize]) -> Tensor<T> {
    let len: usize = t.shape().iter().map(|&d| d as usize).product::<usize>() * size_of::<A>();
    let last = shape.iter().zip(strides).map(|(&n, &s)| (n - 1) * s).sum::<usize>() + 1;
    assert!(off_bytes + last * size_of::<T>() <= len, "glimmer view {shape:?} / {strides:?} at {off_bytes} of {len} bytes");
    let v = |x: &[usize]| x.iter().map(|&d| d as i32).collect::<Vec<i32>>();
    unsafe { Tensor::borrow_raw_parts(dptr(t) + off_bytes as u64, t.context().clone(), v(shape), v(strides)) }
}

pub struct Engine {
    pub weights: Arc<GlimmerWeights>,
    pub policy: Policy,
    stream: Arc<Stream>,
    kv: GlimmerKv,
    step: StepBuf,
    attn: AttnScratch,
    a: Arena,
    /// Views into `a`, for NVFP4 global KV ([`KvConfig::expands`]).
    expand: Option<KvExpand>,
    /// Most rows per block.
    chunk: usize,
    max_seq: usize,
    /// Rows of the last block (its final-normed rows are in `a.x`).
    last_t: usize,
    taps: Vec<(usize, Tensor<f32>)>,
    /// Layers the last block tapped: the buffers of others hold an older block's rows.
    tapped: Vec<usize>,
    /// Step graphs by (rows, taps); `None` with `GROUT_GLIMMER_GRAPH=0`. They hold raw pointers into `weights`, `a`,
    /// `kv`, `attn`, `step` and `taps`, none of which is ever reallocated while the engine lives.
    graphs: Option<std::collections::HashMap<(usize, Vec<usize>), RawGraph>>,
    /// Whether `a.logits[1]` holds the logits of all rows of the last block.
    step_logits: Cell<bool>,
    /// The K / V copy of [`Engine::commit_path`], loaded at the first tree block.
    moves: Option<MoveTable>,
    /// `GROUT_GLIMMER_CHECK_FINITE=1`: every layer's output residual and next norm output must be finite (slow: host
    /// readback). The f16 activation range was audited on a sample of text (largest value 1459), which is no bound.
    check_finite: bool,
    /// Stage timer (`GROUT_GLIMMER_PROFILE=1`): the stream is synchronized after every stage, which adds its own cost.
    prof: Option<std::cell::RefCell<Prof>>,
    /// Slice rows and tiles of `gate_up` and `down` in FP8, instead of [`fp8::plan`]'s (`glimmer_bench --fp8`).
    pub fp8_plan: [Option<(usize, fp8::Tiles)>; 2],
    /// Trellis MLPs always staged, not fused (the warmup of the staged kernels).
    staged_only: Cell<bool>,
    /// Records this process's cuTile specializations for the next start, on drop.
    _jit_record: crate::jit_prewarm::RecordOnDrop,
}

struct Prof {
    last: Instant,
    stages: std::collections::BTreeMap<&'static str, (f64, usize)>,
}

impl Engine {
    pub fn load(dir: &Path, opts: &EngineOptions) -> Result<Self> {
        memlog::mark_start();
        crate::model::enable_jit_disk_cache();
        // Compiles the cuTile specializations recorded by earlier runs while the weights load. Before `Context::new`:
        // `start` retains the primary context first, the two must not race.
        crate::jit_prewarm::start(crate::jit_prewarm::Model::MuseGlimmer);
        let stream = Context::new(0)
            .and_then(|c| c.new_stream())
            .map_err(|e| anyhow!("CUDA init failed: {e:?}"))?;
        let r = weights::load_with(dir, &stream, &LoadOptions { layers: opts.layers.clone(), trellis_mlp: opts.trellis_mlp.clone() }).and_then(|w| Self::new(stream, Arc::new(w), opts));
        if r.is_err() {
            // Its threads panic if the process ends under them.
            let _ = crate::jit_prewarm::wait();
        }
        r
    }

    pub fn new(stream: Arc<Stream>, weights: Arc<GlimmerWeights>, opts: &EngineOptions) -> Result<Self> {
        let opts = &resolve_memory(opts, weights.layers.len())?;
        ensure!(opts.chunk >= 1 && opts.max_seq >= 1, "chunk {} / max_seq {}", opts.chunk, opts.max_seq);
        ensure!(opts.max_seq <= MAX_POSITIONS, "max_seq {} exceeds the model's {MAX_POSITIONS}", opts.max_seq);
        ensure!(
            weights.layers.first().is_some_and(|l| l.index == 0),
            "the engine needs layers 0..n (a subset must start at layer 0)"
        );
        if opts.policy.step == StepPath::Simt {
            for l in &weights.layers {
                for (name, x) in [("q|k|v|gate", Some(&l.qkvg)), ("gate|up", l.gate_up.nvfp4())] {
                    let Some(x) = x else { continue };
                    let runs = x.scale_runs().len();
                    ensure!(runs == 1, "layer {}: the parts of {name} have {runs} different weight_scale_2; the fast step kernels need one (--arith reference runs them)", l.index);
                }
            }
        }
        if let Some(MlpWeight::Trellis(_)) = weights.layers.first().map(|l| &l.gate_up) {
            ensure!(!opts.policy.mlp_prefill.one_term(), "trellis MLPs have no one-term FP4 prefill (--arith w4a4)");
        }
        let chunk = opts.chunk.min(opts.max_seq);
        let mut kc = KvConfig::glimmer(opts.max_seq, chunk);
        if let Some(f) = &opts.kv {
            kc = kc.with_format(f)?;
        }
        kc.kinds.truncate(weights.layers.len());
        if let Some(on) = super::kv::fp8_env() {
            let what = match (on, kc.fp8_prefill()) {
                (true, true) => "=1: prefill chunks read the global layers in MXFP8",
                (true, false) => "=1 has no effect: it needs the nvfp4 KV format",
                (false, _) => "=0: prefill attention in f16",
            };
            eprintln!("glimmer engine: GROUT_GLIMMER_ATTN_FP8{what}");
        }
        let (kv_bytes, w4a4) = (kc.bytes(), opts.policy.mlp_prefill.one_term());
        let kv = GlimmerKv::new(&stream, kc)?;
        if opts.policy.step == StepPath::Simt && simt_gemv::simt_on() {
            simt_gemv::preload()?;
            let mut seen = Vec::new();
            for (w, swiglu) in weights.layers.iter().flat_map(|l| [(&l.gate_up, true), (&l.down, false)]) {
                if let MlpWeight::Trellis(w) = w {
                    if !seen.contains(&(w.spec, swiglu)) {
                        w.preload(swiglu)?;
                        seen.push((w.spec, swiglu));
                    }
                }
            }
            attn::preload()?;
        }
        let step = StepBuf::new(&stream)?;
        let attn = AttnScratch::new(&stream, chunk)?;
        let a = Arena::new(&stream, chunk, w4a4)?;
        let expand = if kv.config().expands() { Some(a.kv_expand(&stream, kv.config().fp8_prefill())?) } else { None };
        memlog::mark("engine ready");
        if memlog::enabled() {
            let m = |b: usize| b as f64 / (1 << 20) as f64;
            eprintln!(
                "glimmer engine: KV {:.0} MiB (max_seq {}), activations {:.0} MiB (chunk {chunk}), attention scratch {:.0} MiB",
                m(kv_bytes),
                opts.max_seq,
                m(Arena::bytes(chunk, w4a4)),
                m(AttnScratch::bytes(chunk))
            );
        }
        Ok(Self { weights, policy: opts.policy, stream, kv, step, attn, a, expand, chunk, max_seq: opts.max_seq, last_t: 0, taps: Vec::new(), tapped: Vec::new(),
            graphs: (!std::env::var("GROUT_GLIMMER_GRAPH").is_ok_and(|v| v == "0")).then(Default::default),
            step_logits: Cell::new(false),
            check_finite: std::env::var("GROUT_GLIMMER_CHECK_FINITE").is_ok_and(|v| v == "1"),
            prof: std::env::var("GROUT_GLIMMER_PROFILE")
                .is_ok_and(|v| v == "1")
                .then(|| std::cell::RefCell::new(Prof { last: Instant::now(), stages: Default::default() })),
            fp8_plan: [None; 2],
            moves: None,
            staged_only: Cell::new(false),
            _jit_record: crate::jit_prewarm::RecordOnDrop::new(),
        })
    }

    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    /// Committed tokens.
    pub fn len(&self) -> usize {
        self.kv.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kv.len() == 0
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// Whether the MLPs are trellis weights.
    pub fn trellis(&self) -> bool {
        self.weights.layers.first().is_some_and(|l| l.gate_up.nvfp4().is_none())
    }

    pub fn kv(&self) -> &GlimmerKv {
        &self.kv
    }

    /// Contexts of more than this many tokens are prefilled with several attention passes (NVFP4 KV). `None`: never.
    pub fn one_pass_rows(&self) -> Option<usize> {
        self.expand.as_ref().map(|x| x.rows())
    }

    /// Bytes of the arena the prefill attention uses as scratch, from behind its q|k|v|gate input on (tests).
    pub fn expansion_bytes(&self) -> usize {
        self.expand.as_ref().map_or(0, |x| x.bytes())
    }

    /// Cuts those passes to `rows` positions (a multiple of 64, at least the block + 64), to reach that variant with a short
    /// context; `None` undoes it. Same results either way.
    pub fn limit_pass(&mut self, rows: Option<usize>) -> Result<()> {
        self.expand.as_mut().map_or(Ok(()), |x| x.set_limit(rows))
    }

    /// Snapshot / restore / truncate between blocks.
    pub fn kv_mut(&mut self) -> &mut GlimmerKv {
        &mut self.kv
    }

    pub fn reset(&mut self) {
        self.kv.reset();
        self.last_t = 0;
    }

    pub fn commit(&mut self, n: usize) -> Result<()> {
        self.kv.commit(n)
    }

    pub fn rollback(&mut self) -> Result<()> {
        self.kv.rollback()
    }

    /// The tree of the last block, if it was one.
    pub fn tree(&self) -> Option<&Tree> {
        self.attn.tree.current()
    }

    /// Closes a tree block, keeping rows `0..main` of the main line and then `sib`, a row whose parent is row
    /// `main - 1`: its K / V rows move to position `main` in every layer, and its taps and hidden row to row `main`, so
    /// that the block's outputs read as those of a plain block of `main + 1` rows. Asynchronous (stream-ordered).
    pub fn commit_path(&mut self, main: usize, sib: usize) -> Result<()> {
        let (pos0, t) = self.kv.block().context("commit_path without a block")?;
        let tree = self.attn.tree.current().context("commit_path after a plain block")?;
        ensure!(main >= 1 && main <= sib && sib < t && tree.depth()[sib] as usize == main, "row {sib} does not follow {main} main rows");
        ensure!(tree.path(sib)[..main].iter().copied().eq(0..main), "row {sib} is not a child of the main line");
        if sib != main {
            let ctx = ExecutionContext::new(self.stream.clone());
            self.moves.as_ref().context("no move table")?.launch(&ctx, pos0 + sib, pos0 + main)?;
            for &l in &self.tapped {
                let d = dptr(self.tap_buffer(l).context("tap buffer")?);
                self.copy_f32(d + (main * HIDDEN * 4) as u64, d + (sib * HIDDEN * 4) as u64, HIDDEN)?;
            }
            let x = dptr(&self.a.x);
            unsafe { cutile::cuda_core::memcpy_dtod_async::<f16>(x + (main * HIDDEN * 2) as u64, x + (sib * HIDDEN * 2) as u64, HIDDEN, &self.stream) }
                .map_err(|e| anyhow!("D2D copy: {e:?}"))?;
            // The context is dropped with an idle stream (releases its leases).
            self.sync()?;
            self.step_logits.set(false);
        }
        self.kv.commit(main + 1)
    }

    fn sync(&self) -> Result<()> {
        self.stream.synchronize().map_err(|e| anyhow!("stream sync: {e:?}"))
    }

    /// Ends a profiled stage (nothing without `GROUT_GLIMMER_PROFILE`).
    fn tick(&self, stage: &'static str) -> Result<()> {
        if let Some(p) = &self.prof {
            self.sync()?;
            let mut p = p.borrow_mut();
            let dt = p.last.elapsed().as_secs_f64();
            let e = p.stages.entry(stage).or_default();
            *e = (e.0 + dt, e.1 + 1);
            p.last = Instant::now();
        }
        Ok(())
    }

    /// Stage times since the last call: `(stage, seconds, count)`, longest first.
    pub fn take_profile(&self) -> Vec<(&'static str, f64, usize)> {
        let Some(p) = &self.prof else { return Vec::new() };
        let mut v: Vec<_> = std::mem::take(&mut p.borrow_mut().stages).into_iter().map(|(k, (s, n))| (k, s, n)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    fn copy_f32(&self, dst: u64, src: u64, elems: usize) -> Result<()> {
        unsafe { cutile::cuda_core::memcpy_dtod_async::<f32>(dst, src, elems, &self.stream) }.map_err(|e| anyhow!("D2D copy: {e:?}"))
    }

    /// W4A16: `out[r, col0 + j] = w[j] · x[r]` for `t` rows, `out` with row stride `ldc`, by staged f16 weights.
    fn linear_staged(&self, ctx: &ExecutionContext, w: &NvLinear, x: u64, t: usize, out: u64, ldc: usize) -> Result<()> {
        // Slices depend on the weight only, so a row's GEMM shape differs between blocks in `t` alone.
        let step = (STAGE_ELEMS / w.k) / 128 * 128;
        for (run, g2) in w.scale_runs() {
            let mut r0 = run.start;
            while r0 < run.end {
                let n = step.min(run.end - r0);
                // SAFETY: the weights and the staging outlive the launches; this stream orders dequant -> GEMM -> reuse.
                unsafe {
                    let wv = w.rows(r0..r0 + n);
                    let st = view::<f16, f16>(&self.a.stage, 0, &[n, w.k], &[w.k, 1]);
                    nvfp4_to_f16(ctx, &st, &wv.codes, &wv.scales, g2)?;
                    self.tick("dequant")?;
                    gemm_f16_f32out_ldbc_raw(ctx, dptr(&st), x, out + (r0 * 4) as u64, n, t, w.k, w.k, ldc)?;
                    self.tick("gemm")?;
                }
                r0 += n;
            }
        }
        Ok(())
    }

    /// [`Self::linear_staged`] for an MLP projection; `out` has its row stride `n`.
    fn mlp_staged(&self, ctx: &ExecutionContext, w: &MlpWeight, x: u64, t: usize, out: u64) -> Result<()> {
        let w = match w {
            MlpWeight::Nvfp4(w) => return self.linear_staged(ctx, w, x, t, out, w.n),
            MlpWeight::Trellis(w) => w,
        };
        let step = (STAGE_ELEMS / w.k) / 128 * 128;
        let mut r0 = 0;
        while r0 < w.n {
            let n = step.min(w.n - r0);
            let st = dptr(&self.a.stage);
            // SAFETY: as in `linear_staged`; `n * k <= STAGE_ELEMS`.
            unsafe {
                w.dequant_rows(ctx, st, r0, n)?;
                self.tick("dequant")?;
                gemm_f16_f32out_ldbc_raw(ctx, st, x, out + (r0 * 4) as u64, n, t, w.k, w.k, w.n)?;
                self.tick("gemm")?;
            }
            r0 += n;
        }
        Ok(())
    }

    const STAGE_BYTES: usize = 2 * STAGE_ELEMS;

    /// A trellis MLP projection in FP8 ([`fp8`]) of f16 `x [cap, K]`, whose codes go to `buf` (as in [`Self::linear_x2`]);
    /// `out [cap, n]`. `plan`: weight rows per slice and the tile.
    #[allow(clippy::too_many_arguments)]
    fn linear_fp8<T: cutile::DType>(
        &self,
        ctx: &ExecutionContext,
        w: &PackedTrellisWeight,
        x: &Tensor<f16>,
        buf: &Tensor<T>,
        t: usize,
        out: &Tensor<f32>,
        (step, tl): (usize, fp8::Tiles),
    ) -> Result<()> {
        ensure!(step > 0 && step % fp8::SLICE_ROWS == 0 && step * w.k <= Self::STAGE_BYTES, "fp8 slices of {step} rows");
        let (dequant, gemm) = if w.n == HIDDEN { ("dequant down", "gemm fp8 down") } else { ("dequant gate_up", "gemm fp8 gate_up") };
        let cap = self.a.cap;
        // SAFETY: the callers pass a buffer that is dead until the next stage.
        let q = unsafe { fp8::Codes { codes: view(buf, 0, &[cap, w.k], &[w.k, 1]), gs: view(&self.a.rs, 0, &[cap], &[1]), cap, k: w.k } };
        fp8::quantize(ctx, &q, x, t)?;
        self.tick("quantize")?;
        if let Some(g) = w.fused_for(t).filter(|_| !self.staged_only.get()) {
            // SAFETY: `out` holds `cap >= t` rows of `n`, the codes and scales `t` rows; all outlive the launch.
            unsafe { w.fused_fp8(ctx, dptr(out), w.n, dptr(&q.codes), dptr(&q.gs), t, g)? };
            return self.tick(if w.n == HIDDEN { "fused down" } else { "fused gate_up" });
        }
        for r0 in (0..w.n).step_by(step) {
            let n = step.min(w.n - r0);
            // SAFETY: as in `linear_staged`; `n * k` bytes.
            unsafe {
                let st = view::<f16, f8e4m3fn>(&self.a.stage, 0, &[n, w.k], &[w.k, 1]);
                w.dequant_rows_fp8(ctx, dptr(&st), r0, n)?;
                self.tick(dequant)?;
                let o = view::<f32, f32>(out, r0 * 4, &[cap, n], &[w.n, 1]);
                fp8::gemm(ctx, &o, &q, &st, w.fp8_alpha(), t, tl)?;
                self.tick(gemm)?;
            }
        }
        Ok(())
    }

    /// An MLP projection of a step block.
    fn mlp_step(ctx: &ExecutionContext, w: &MlpWeight, x: &Tensor<f16>, t: usize, out: Out) -> Result<()> {
        match w {
            MlpWeight::Nvfp4(w) => simt_gemv::project(ctx, Self::w4(w)?, x, t, out, true),
            MlpWeight::Trellis(w) => w.project(ctx, x, t, out, true),
        }
    }

    /// W4A4: quantizes `x [cap, K]` and multiplies natively. `out` is `[cap, n]`; the true product is `rs[r] * out[r]`.
    fn linear_w4a4(&self, ctx: &ExecutionContext, w: &NvLinear, x: &Tensor<f16>, t: usize, out: &Tensor<f32>) -> Result<()> {
        let (a, kk) = (&self.a, w.k);
        let input_scale = match self.policy.mlp_prefill {
            MlpPrefill::W4A4Static => Some(w.uniform_input_scale().context("MLP projection without one static input_scale")?),
            _ => None,
        };
        // SAFETY: arena views used by the launches below only.
        let (qc, qs) = unsafe {
            (
                view::<u8, f4e2m1fnx2>(&a.qc, 0, &[a.cap, kk / 2], &[kk / 2, 1]),
                view::<u8, f8e4m3fn>(&a.qs, 0, &[a.cap, kk / 16], &[kk / 16, 1]),
            )
        };
        k::quantize_rows(ctx, &qc, &qs, &a.rs, x, input_scale, t)?;
        self.tick("quantize")?;
        let d_t = unbounded_d_t(ctx, out)?;
        for (run, g2) in w.scale_runs() {
            let alpha = g2 * input_scale.unwrap_or(1.0);
            // SAFETY: as above.
            let (wv, o): (Nvfp4Weight, Tensor<f32>) =
                unsafe { (w.rows(run.clone()), view(out, run.start * 4, &[a.cap, run.len()], &[w.n, 1])) };
            gemm_nvfp4_lim(ctx, &o, &qc, &qs, &wv, alpha, false, Some(RowLimit { d_t: &d_t, m: t, grid_m: t }))?;
        }
        self.tick("gemm w4a4")?;
        Ok(())
    }

    /// Two-term codes of a `[cap, k]` input in the memory of `buf` (9/8 k bytes per row), row scales in `rs`.
    ///
    /// # Safety
    /// Nothing else may live in `buf` from the quantizer's launch to the GEMM's.
    unsafe fn x2_codes<T: cutile::DType>(&self, buf: &Tensor<T>, k: usize) -> fp4x2::Codes {
        let cap = self.a.cap;
        unsafe {
            fp4x2::Codes {
                codes: view(buf, 0, &[cap, k], &[k, 1]),
                scales: view(buf, cap * k, &[cap, k / 8], &[k / 8, 1]),
                gs: view(&self.a.rs, 0, &[cap], &[1]),
                cap,
                k,
            }
        }
    }

    /// Two-term FP4: `out[r] = w · x[r]` for `t` rows, `x` in `q`; `out [cap, w.n]`. `tiles`: not the automatic ones.
    fn gemm_x2(&self, ctx: &ExecutionContext, w: &NvLinear, q: &fp4x2::Codes, t: usize, out: &Tensor<f32>, tiles: Option<fp4x2::Tiles>) -> Result<()> {
        for (run, g2) in w.scale_runs() {
            // SAFETY: the weights and the arena outlive the launch.
            let (wv, o) = unsafe { (w.rows(run.clone()), view::<f32, f32>(out, run.start * 4, &[self.a.cap, run.len()], &[w.n, 1])) };
            fp4x2::gemm(ctx, &o, q, &wv, g2, t, tiles.unwrap_or_else(|| fp4x2::tiles(t, run.len())))?;
        }
        self.tick("gemm fp4x2")
    }

    /// [`Self::gemm_x2`] of f16 `x [cap, K]`, its codes in `buf` (see [`Self::x2_codes`]).
    fn linear_x2<T: cutile::DType>(&self, ctx: &ExecutionContext, w: &NvLinear, x: &Tensor<f16>, buf: &Tensor<T>, t: usize, out: &Tensor<f32>) -> Result<()> {
        // SAFETY: the callers pass a buffer that is dead until the next stage.
        let q = unsafe { self.x2_codes(buf, w.k) };
        fp4x2::quantize(ctx, &q, x, t, fp4x2::QUANT)?;
        self.tick("quantize")?;
        self.gemm_x2(ctx, w, &q, t, out, None)
    }

    /// Compiles what prefill blocks of other row counts than the warmup's would launch: the two-term GEMMs pick their tile by
    /// the row count. Overwrites the activations of the last block.
    pub fn warm_prefill_tiles(&mut self) -> Result<()> {
        if self.policy.mlp_prefill != MlpPrefill::W4A4x2 {
            return Ok(());
        }
        self.last_t = 0;
        let ctx = ExecutionContext::new(self.stream.clone());
        for tl in fp4x2::SMALL.iter().map(|x| x.0).chain([fp4x2::LARGE]) {
            for l in &self.weights.layers {
                for w in [Some(&l.qkvg), Some(&l.o), l.gate_up.nvfp4(), l.down.nvfp4()].into_iter().flatten() {
                    // SAFETY: arena views; the stream is idle and nothing in the arena is live between blocks.
                    let (q, out) = unsafe { (self.x2_codes(&self.a.swiglu, w.k), view::<f32, f32>(&self.a.proj, 0, &[self.a.cap, w.n], &[w.n, 1])) };
                    self.gemm_x2(&ctx, w, &q, 1, &out, Some(tl))?;
                }
            }
        }
        // All layers are alike: the GEMMs do not depend on the trellis format, and the unpacking kernels are preloaded.
        if let Some(LayerWeights { gate_up: MlpWeight::Trellis(g), down: MlpWeight::Trellis(d), .. }) = self.weights.layers.first().filter(|_| trellis_fp8()) {
            // Slices of any length launch the same kernels.
            let rows = |k: usize| Self::STAGE_BYTES / k / fp8::SLICE_ROWS * fp8::SLICE_ROWS;
            // The fused kernels of every layer's format (mixed files have several).
            for l in &self.weights.layers {
                if let LayerWeights { gate_up: MlpWeight::Trellis(g), down: MlpWeight::Trellis(d), .. } = l {
                    for w in [g, d] {
                        for t in 1..=self.a.cap {
                            if let Some(geo) = w.fused_for(t) {
                                w.preload_fused(geo)?;
                            }
                        }
                    }
                }
            }
            // The staged kernels, for blocks above the fused ones.
            self.staged_only.set(true);
            for (tl, _) in fp8::TILES {
                // SAFETY: as above.
                let out = unsafe { view::<f32, f32>(&self.a.proj, 0, &[self.a.cap, g.n], &[g.n, 1]) };
                self.linear_fp8(&ctx, g, &self.a.x, &self.a.swiglu, 1, &out, (rows(g.k), tl))?;
                self.linear_fp8(&ctx, d, &self.a.swiglu, &self.a.proj, 1, &self.a.y, (rows(d.k), tl))?;
            }
            self.staged_only.set(false);
        }
        self.sync()
    }

    /// Runs `ids` (at most `chunk`) as an open KV block at the current length. Returns its first position. On an error
    /// the block is rolled back.
    pub fn forward_block(&mut self, ids: &[u32], kind: BlockKind, opts: &mut BlockOpts) -> Result<usize> {
        let t = ids.len();
        ensure!(t >= 1 && t <= self.chunk, "block of {t} tokens (chunk {})", self.chunk);
        if let Some(&bad) = ids.iter().find(|&&i| i as usize >= VOCAB) {
            bail!("token id {bad} outside the vocabulary ({VOCAB})");
        }
        let tree = opts.tree.map(Tree::new).transpose()?;
        if let Some(tree) = &tree {
            ensure!(tree.len() == t, "a tree of {} rows for a block of {t}", tree.len());
            ensure!(kind == BlockKind::Step && self.rows_independent(), "draft trees need the fast step kernels");
            if self.moves.is_none() {
                self.moves = Some(MoveTable::new(&self.stream, &self.kv)?);
            }
        }
        self.last_t = 0;
        self.tapped.clear();
        for &l in opts.taps {
            ensure!(l < self.weights.layers.len(), "tap of layer {l}");
            if !self.taps.iter().any(|(x, _)| *x == l) {
                self.taps.push((l, alloc(&self.stream, &[self.a.cap, HIDDEN])?));
            }
        }
        self.attn.tree.set(&self.stream, tree.as_ref())?;
        let pos0 = self.kv.begin_block(t)?;
        self.step_logits.set(false);
        let r = if kind == BlockKind::Step && self.simt_step(t) { self.run_step(ids, pos0, opts) } else { self.run_layers(ids, pos0, kind, opts) };
        let r = r.and_then(|()| self.sync());
        if let Err(e) = r {
            let _ = self.sync();
            let _ = self.kv.rollback();
            return Err(e);
        }
        self.last_t = t;
        self.tapped.extend_from_slice(opts.taps);
        Ok(pos0)
    }

    /// Turns step graphs on (empty) or off (every step launches its kernels one by one). Same results either way.
    pub fn use_graphs(&mut self, on: bool) -> Result<()> {
        self.sync()?;
        self.graphs = on.then(Default::default);
        Ok(())
    }

    fn simt_step(&self, t: usize) -> bool {
        self.policy.step == StepPath::Simt && t <= LOGIT_ROWS && simt_gemv::simt_on()
    }

    /// Whether the rows of a step block get the same bits (residuals, K/V, logits) for every block row count and
    /// position in the block. Holds for every KV format: blocks of up to 16 rows read their own keys as decode would (the
    /// exact own block of `nvfp4,own` is for larger prefill chunks only).
    pub fn rows_independent(&self) -> bool {
        self.simt_step(1) && self.policy.attn == AttnPath::Fast
    }

    /// A step block through the SIMT kernels, its logits included: replayed from a graph, or launched one by one when
    /// something has to happen in between (probes, overrides, the debug switches).
    fn run_step(&mut self, ids: &[u32], pos0: usize, opts: &mut BlockOpts) -> Result<()> {
        let t = ids.len();
        self.step.set_chunk(&self.stream, pos0, t)?;
        unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&self.a.ids), ids.as_ptr(), t, &self.stream) }
            .map_err(|e| anyhow!("ids H2D: {e:?}"))?;
        let mut taps = opts.taps.to_vec();
        taps.sort_unstable();
        taps.dedup();
        let graph = self.graphs.is_some() && opts.probe.is_none() && opts.embeds.is_none() && !self.check_finite && self.prof.is_none();
        let key = (t, taps);
        if graph && let Some(g) = self.graphs.as_ref().and_then(|g| g.get(&key)) {
            // SAFETY: see `graphs`.
            unsafe { g.launch(&self.stream)? };
            self.step_logits.set(true);
            return Ok(());
        }
        // Also before a capture: the cuTile kernels are compiled on their first launch, which must not happen in one.
        // This run's results stand.
        let ctx = ExecutionContext::new(self.stream.clone());
        let r = self.record_step(&ctx, pos0, t, &key.1, opts);
        // The context is dropped with an idle stream (releases its leases).
        self.sync()?;
        drop(ctx);
        r?;
        if graph {
            let g = RawGraph::capture(&self.stream, |ctx| self.record_step(ctx, pos0, t, &key.1, &mut BlockOpts::default()))?;
            self.graphs.as_mut().context("step graphs")?.insert(key, g);
        }
        self.step_logits.set(true);
        Ok(())
    }

    fn w4(w: &NvLinear) -> Result<W4<'_>> {
        Ok(W4 { codes: &w.w.codes, scales: &w.w.scales, g2: w.uniform_scale().context("SIMT projection without one weight_scale_2")? })
    }

    /// Launches a step block on `ctx`: embedding to logits. Everything that depends on the position is read from
    /// `step.dev`.
    fn record_step(&self, ctx: &ExecutionContext, pos0: usize, t: usize, taps: &[usize], opts: &mut BlockOpts) -> Result<()> {
        let (w, a) = (&*self.weights, &self.a);
        let h = &a.resid[0];
        let embeds = opts.embeds;
        let mut probe = |l: usize, name: &str, p: ProbeT| -> Result<()> {
            if let Some(f) = opts.probe.as_mut() {
                self.sync()?;
                f(l, name, p)?;
            }
            Ok(())
        };
        self.tick("between blocks")?;
        k::embed(ctx, h, &a.ids, &w.embed, t, true)?;
        if let Some(o) = embeds {
            self.apply_override(o, pos0, t)?;
        }
        self.tick("embed")?;
        probe(0, "embed_norm", ProbeT::F32(h))?;
        // SAFETY: an arena view, used by this block's launches only.
        let qkvg = unsafe { view::<f32, f32>(&a.proj, 0, &[a.cap, QKVG_ROWS], &[QKVG_ROWS, 1]) };
        // `glue` reads `h` early under PDL: not right after the embedding, which writes it.
        simt_gemv::glue(ctx, h, &a.x, None, &w.layers[0].pre_attn, RMS_EPS, t, false)?;
        self.tick("glue")?;
        // `project` / `glue` ignore this unless GROUT_GLIMMER_SIMT_PDL=1 (no net gain measured).
        let mut pdl = true;
        for (i, l) in w.layers.iter().enumerate() {
            probe(i, "input_norm", ProbeT::F16(&a.x))?;
            simt_gemv::project(ctx, Self::w4(&l.qkvg)?, &a.x, t, Out::Plain(&qkvg), pdl)?;
            self.tick("qkvg")?;
            probe(i, "qkvg", ProbeT::F32(&qkvg))?;
            attn::attention(ctx, &self.step.dev, t, &self.kv, i, &qkvg, &self.attn, self.expand.as_ref(), &a.attn, self.policy.attn)?;
            self.tick(if is_global(i) { "attention global" } else { "attention local" })?;
            probe(i, "attn_gated", ProbeT::F16(&a.attn))?;
            simt_gemv::project(ctx, Self::w4(&l.o)?, &a.attn, t, Out::Plain(&a.y), true)?;
            self.tick("o")?;
            probe(i, "o", ProbeT::F32(&a.y))?;
            simt_gemv::glue(ctx, h, &a.x, Some((&a.y, &l.post_attn, POST_NORM_EPS)), &l.pre_ff, RMS_EPS, t, true)?;
            self.tick("glue")?;
            probe(i, "resid_mid", ProbeT::F32(h))?;
            probe(i, "pre_ff_norm", ProbeT::F16(&a.x))?;
            Self::mlp_step(ctx, &l.gate_up, &a.x, t, Out::SwiGlu(&a.swiglu))?;
            self.tick("gate|up")?;
            probe(i, "down_in", ProbeT::F16(&a.swiglu))?;
            Self::mlp_step(ctx, &l.down, &a.swiglu, t, Out::Plain(&a.y))?;
            self.tick("down")?;
            probe(i, "down", ProbeT::F32(&a.y))?;
            let next = w.layers.get(i + 1).map_or(&w.final_norm, |n| &n.pre_attn);
            simt_gemv::glue(ctx, h, &a.x, Some((&a.y, &l.post_ff, POST_NORM_EPS)), next, RMS_EPS, t, true)?;
            self.tick("glue")?;
            probe(i, "hidden", ProbeT::F32(h))?;
            if self.check_finite {
                self.assert_finite(i, pos0, t, h)?;
            }
            // No programmatic dependency on a copy node.
            pdl = !taps.contains(&i);
            if !pdl {
                self.copy_f32(dptr(self.tap_buffer(i).context("tap buffer")?), dptr(h), t * HIDDEN)?;
            }
        }
        simt_gemv::project(ctx, Self::w4(&w.lm_head)?, &a.x, t, self.logit_out(), pdl)?;
        self.tick("lm_head")
    }

    fn logit_out(&self) -> Out<'_> {
        Out::Logits { out: &self.a.logits[1], mult: self.weights.cfg.output_multiplier(), cap: SOFTCAP }
    }

    fn run_layers(&mut self, ids: &[u32], pos0: usize, kind: BlockKind, opts: &mut BlockOpts) -> Result<()> {
        let t = ids.len();
        self.step.set_chunk(&self.stream, pos0, t)?;
        unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&self.a.ids), ids.as_ptr(), t, &self.stream) }
            .map_err(|e| anyhow!("ids H2D: {e:?}"))?;
        // One context per block: access leases pile up in a long-lived one.
        let ctx = ExecutionContext::new(self.stream.clone());
        let this = &*self;
        this.tick("between blocks")?;
        let (w, a) = (&*this.weights, &this.a);
        let probed = opts.probe.is_some();
        let mut probe = |l: usize, name: &str, p: ProbeT| -> Result<()> {
            if let Some(f) = opts.probe.as_mut() {
                this.sync()?;
                f(l, name, p)?;
            }
            Ok(())
        };
        k::embed(&ctx, &a.resid[0], &a.ids, &w.embed, t, true)?;
            this.tick("embed")?;
        if let Some(o) = opts.embeds {
            this.apply_override(o, pos0, t)?;
        }
        probe(0, "embed_norm", ProbeT::F32(&a.resid[0]))?;
        // SAFETY (views): arena memory, alive and only used by this block's launches.
        let (qkvg, gate_up) = unsafe {
            (
                view::<f32, f32>(&a.proj, 0, &[a.cap, QKVG_ROWS], &[QKVG_ROWS, 1]),
                view::<f32, f32>(&a.proj, 0, &[a.cap, 2 * INTER], &[2 * INTER, 1]),
            )
        };
        let w4a4 = kind == BlockKind::Prefill && this.policy.mlp_prefill.one_term();
        let x2 = kind == BlockKind::Prefill && this.policy.mlp_prefill == MlpPrefill::W4A4x2;
        k::rms_f16(&ctx, &a.x, &a.resid[0], &w.layers[0].pre_attn, RMS_EPS, t)?;
            this.tick("norms")?;
        // Two-term codes live in `swiglu` (SwiGLU output otherwise): written by a norm or a quantizer, read by the GEMM that
        // follows, so nothing is in it during attention. Whether the norm writes them itself, instead of `x`, which probes
        // and `check_finite` look at, changes no bit.
        let fused = x2 && !probed && !this.check_finite;
        let codes = unsafe { this.x2_codes(&a.swiglu, HIDDEN) };
        // Trellis MLPs: all layers are alike.
        let auto = [(2 * INTER, HIDDEN), (HIDDEN, INTER)].map(|(n, k)| fp8::plan(t, n, k, Self::STAGE_BYTES));
        let plans = [0, 1].map(|i| this.fp8_plan[i].unwrap_or(auto[i]));
        let mut ready = false;
        let mut cur = 0;
        for (i, l) in w.layers.iter().enumerate() {
            probe(i, "input_norm", ProbeT::F16(&a.x))?;
            if ready {
                this.gemm_x2(&ctx, &l.qkvg, &codes, t, &qkvg, None)?;
            } else if x2 {
                this.linear_x2(&ctx, &l.qkvg, &a.x, &a.swiglu, t, &qkvg)?;
            } else {
                this.linear_staged(&ctx, &l.qkvg, dptr(&a.x), t, dptr(&qkvg), QKVG_ROWS)?;
            }
            probe(i, "qkvg", ProbeT::F32(&qkvg))?;
            attn::attention(&ctx, &this.step.dev, t, &this.kv, i, &qkvg, &this.attn, this.expand.as_ref(), &a.attn, this.policy.attn)?;
            this.tick("attention")?;
            probe(i, "attn_gated", ProbeT::F16(&a.attn))?;
            if x2 {
                this.linear_x2(&ctx, &l.o, &a.attn, &a.swiglu, t, &a.y)?;
            } else {
                this.linear_staged(&ctx, &l.o, dptr(&a.attn), t, dptr(&a.y), HIDDEN)?;
            }
            probe(i, "o", ProbeT::F32(&a.y))?;
            // Trellis weights take the norm's f16 output.
            ready = fused && l.gate_up.nvfp4().is_some();
            if ready {
                fp4x2::post_add_pre_quantize(&ctx, &a.resid[cur ^ 1], &codes, &a.resid[cur], &a.y, &l.post_attn, &l.pre_ff, t, fp4x2::NORM_QUANT)?;
            } else {
                k::post_add_pre(&ctx, &a.resid[cur ^ 1], &a.x, &a.resid[cur], &a.y, &a.ones, &l.post_attn, &l.pre_ff, t)?;
            }
            this.tick("norms")?;
            cur ^= 1;
            probe(i, "resid_mid", ProbeT::F32(&a.resid[cur]))?;
            probe(i, "pre_ff_norm", ProbeT::F16(&a.x))?;
            let rs = if w4a4 { &a.rs } else { &a.ones };
            if w4a4 {
                this.linear_w4a4(&ctx, l.gate_up.nvfp4().context("W4A4 needs NVFP4 MLPs")?, &a.x, t, &gate_up)?;
            } else if let (true, MlpWeight::Nvfp4(w)) = (x2, &l.gate_up) {
                if ready {
                    this.gemm_x2(&ctx, w, &codes, t, &gate_up, None)?;
                } else {
                    this.linear_x2(&ctx, w, &a.x, &a.swiglu, t, &gate_up)?;
                }
            } else if let (true, MlpWeight::Trellis(w)) = (x2 && trellis_fp8(), &l.gate_up) {
                this.linear_fp8(&ctx, w, &a.x, &a.swiglu, t, &gate_up, plans[0])?;
            } else {
                this.mlp_staged(&ctx, &l.gate_up, dptr(&a.x), t, dptr(&gate_up))?;
            }
            probe(i, "mlp_gate_up", ProbeT::F32(&gate_up))?;
            k::silu_mul(&ctx, &a.swiglu, &gate_up, rs, t)?;
            this.tick("swiglu")?;
            probe(i, "down_in", ProbeT::F16(&a.swiglu))?;
            if w4a4 {
                this.linear_w4a4(&ctx, l.down.nvfp4().context("W4A4 needs NVFP4 MLPs")?, &a.swiglu, t, &a.y)?;
            } else if let (true, MlpWeight::Nvfp4(w)) = (x2, &l.down) {
                // `proj` (gate|up) was read by the SwiGLU.
                this.linear_x2(&ctx, w, &a.swiglu, &a.proj, t, &a.y)?;
            } else if let (true, MlpWeight::Trellis(w)) = (x2 && trellis_fp8(), &l.down) {
                this.linear_fp8(&ctx, w, &a.swiglu, &a.proj, t, &a.y, plans[1])?;
            } else {
                this.mlp_staged(&ctx, &l.down, dptr(&a.swiglu), t, dptr(&a.y))?;
            }
            probe(i, "down", ProbeT::F32(&a.y))?;
            let next = w.layers.get(i + 1).map_or(&w.final_norm, |n| &n.pre_attn);
            // The final norm's output is read as f16.
            ready = fused && i + 1 < w.layers.len();
            if ready {
                fp4x2::post_add_pre_quantize(&ctx, &a.resid[cur ^ 1], &codes, &a.resid[cur], &a.y, &l.post_ff, next, t, fp4x2::NORM_QUANT)?;
            } else {
                k::post_add_pre(&ctx, &a.resid[cur ^ 1], &a.x, &a.resid[cur], &a.y, rs, &l.post_ff, next, t)?;
            }
            this.tick("norms")?;
            cur ^= 1;
            probe(i, "hidden", ProbeT::F32(&a.resid[cur]))?;
            if this.check_finite {
                this.assert_finite(i, pos0, t, &a.resid[cur])?;
            }
            if opts.taps.contains(&i) {
                let (_, d) = this.taps.iter().find(|(x, _)| *x == i).context("tap buffer")?;
                this.copy_f32(dptr(d), dptr(&a.resid[cur]), t * HIDDEN)?;
            }
        }
        // The context is dropped with an idle stream (releases its leases).
        this.sync()
    }

    fn assert_finite(&self, layer: usize, pos0: usize, t: usize, resid: &Tensor<f32>) -> Result<()> {
        let mut h = vec![0f32; t * HIDDEN];
        read_into(&self.stream, resid, 0, &mut h)?;
        let mut x = vec![f16::ZERO; t * HIDDEN];
        read_into(&self.stream, &self.a.x, 0, &mut x)?;
        for (what, bad) in [("residual", h.iter().position(|v| !v.is_finite())), ("norm output", x.iter().position(|v| !v.is_finite()))] {
            if let Some(i) = bad {
                bail!("non-finite {what} after layer {layer}: position {}, channel {}", pos0 + i / HIDDEN, i % HIDDEN);
            }
        }
        Ok(())
    }

    fn apply_override(&self, o: &EmbedOverride, pos0: usize, t: usize) -> Result<()> {
        let n = o.positions.len();
        ensure!(o.rows.shape() == [n as i32, HIDDEN as i32], "embedding override rows {:?} for {n} positions", o.rows.shape());
        ensure!(o.positions.windows(2).all(|p| p[0] < p[1]), "embedding override positions must increase");
        let (lo, hi) = (o.positions.partition_point(|&p| p < pos0), o.positions.partition_point(|&p| p < pos0 + t));
        let mut i = lo;
        while i < hi {
            let mut j = i + 1;
            while j < hi && o.positions[j] == o.positions[j - 1] + 1 {
                j += 1;
            }
            let dst = dptr(&self.a.resid[0]) + ((o.positions[i] - pos0) * HIDDEN * 4) as u64;
            self.copy_f32(dst, dptr(&o.rows) + (i * HIDDEN * 4) as u64, (j - i) * HIDDEN)?;
            i = j;
        }
        Ok(())
    }

    /// Output residual of `layer` (`[cap, HIDDEN]`, rows of the last block), if that block tapped it.
    pub fn tap(&self, layer: usize) -> Option<&Tensor<f32>> {
        if self.tapped.contains(&layer) { self.tap_buffer(layer) } else { None }
    }

    fn tap_buffer(&self, layer: usize) -> Option<&Tensor<f32>> {
        self.taps.iter().find(|(l, _)| *l == layer).map(|(_, t)| t)
    }

    /// Final-normed hidden rows of the last block (`[cap, HIDDEN]` f16, the lm_head input).
    pub fn final_hidden(&self) -> (&Tensor<f16>, usize) {
        (&self.a.x, self.last_t)
    }

    /// Device logits (after multiplier and softcap) of rows `r0..r0 + n` of the last block, `n <= LOGIT_ROWS`: rows
    /// `0..n` of the returned `[LOGIT_ROWS, VOCAB]` tensor, valid until the next call.
    pub fn logits(&self, r0: usize, n: usize) -> Result<&Tensor<f32>> {
        ensure!(n >= 1 && n <= LOGIT_ROWS && r0 + n <= self.last_t, "logits of rows {r0}+{n} of {}", self.last_t);
        if self.step_logits.get() && r0 == 0 {
            return Ok(&self.a.logits[1]);
        }
        let ctx = ExecutionContext::new(self.stream.clone());
        if self.simt_step(n) {
            // Overwrites the block's own logits, if they were there.
            self.step_logits.set(false);
            // SAFETY: an arena view.
            let x = unsafe { view::<f16, f16>(&self.a.x, r0 * HIDDEN * 2, &[n, HIDDEN], &[HIDDEN, 1]) };
            simt_gemv::project(&ctx, Self::w4(&self.weights.lm_head)?, &x, n, self.logit_out(), false)?;
            self.sync()?;
            return Ok(&self.a.logits[1]);
        }
        let x = dptr(&self.a.x) + (r0 * HIDDEN * 2) as u64;
        self.linear_staged(&ctx, &self.weights.lm_head, x, n, dptr(&self.a.logits[0]), VOCAB)?;
        k::softcap(&ctx, &self.a.logits[1], &self.a.logits[0], self.weights.cfg.output_multiplier(), n)?;
        self.sync()?;
        Ok(&self.a.logits[1])
    }

    /// Host logits `[n, VOCAB]` of rows `r0..r0 + n` of the last block (any `n`).
    pub fn read_logits(&self, r0: usize, n: usize) -> Result<Vec<f32>> {
        let mut out = vec![0f32; n * VOCAB];
        for (i, c) in out.chunks_mut(LOGIT_ROWS * VOCAB).enumerate() {
            let rows = c.len() / VOCAB;
            let d = self.logits(r0 + i * LOGIT_ROWS, rows)?;
            read_into(&self.stream, d, 0, c)?;
        }
        Ok(out)
    }

    /// Runs and commits `ids` in chunks. `each(engine, pos0, t)` is called after every chunk (its rows are still in the
    /// taps, final hidden rows and logits).
    pub fn prefill_with(
        &mut self,
        ids: &[u32],
        embeds: Option<&EmbedOverride>,
        taps: &[usize],
        each: &mut dyn FnMut(&Engine, usize, usize) -> Result<()>,
    ) -> Result<()> {
        ensure!(!ids.is_empty(), "empty prefill");
        ensure!(self.len() + ids.len() <= self.max_seq, "context overflow: {} + {} > {}", self.len(), ids.len(), self.max_seq);
        for c in ids.chunks(self.chunk) {
            let pos0 = self.forward_block(c, BlockKind::Prefill, &mut BlockOpts { embeds, taps, ..Default::default() })?;
            self.commit(c.len())?;
            each(self, pos0, c.len())?;
        }
        Ok(())
    }

    pub fn prefill(&mut self, ids: &[u32]) -> Result<()> {
        self.prefill_with(ids, None, &[], &mut |_, _, _| Ok(()))
    }

    /// One decode step: runs and commits `token`.
    pub fn decode(&mut self, token: u32) -> Result<()> {
        self.forward_block(&[token], BlockKind::Step, &mut BlockOpts::default())?;
        self.commit(1)
    }

    /// Host logits of the last row of the last block.
    pub fn last_logits(&self) -> Result<Vec<f32>> {
        ensure!(self.last_t > 0, "no logits before a forward pass");
        self.read_logits(self.last_t - 1, 1)
    }

    /// Generates up to `max_new` tokens after `prompt` (fed on top of the committed context). `on_token` returns
    /// false to stop. The last token is not fed back.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampling: Option<&SamplingParams>,
        stop: &[u32],
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Generated> {
        let t0 = Instant::now();
        self.prefill(prompt)?;
        let mut logits = self.last_logits()?;
        let prompt_s = t0.elapsed();
        let seed = sampling.and_then(|s| s.seed).unwrap_or_else(|| rand::thread_rng().r#gen());
        let (mut tokens, t1) = (Vec::new(), Instant::now());
        while tokens.len() < max_new {
            let id = match sampling {
                Some(p) => sample(&logits, p, seed, self.len()),
                None => argmax(&logits) as u32,
            };
            tokens.push(id);
            if stop.contains(&id) || !on_token(id) || tokens.len() == max_new || self.len() == self.max_seq {
                break;
            }
            self.decode(id)?;
            logits = self.last_logits()?;
        }
        Ok(Generated { prompt_tokens: prompt.len(), tokens, prompt: prompt_s, decode: t1.elapsed() })
    }
}

/// Device bytes of the engine's activation arena (memory planning; attention scratch and KV come on top).
pub fn activation_bytes(chunk: usize, w4a4: bool) -> usize {
    Arena::bytes(chunk, w4a4)
}

/// `EngineOptions::kv` for a user's `--kv-dtype`: `auto`, `f16`, or `nvfp4` = [`kv_default`] (prefill chunks read their own rows
/// exactly). The variant that quantizes those too (`KvConfig`'s plain `nvfp4`) missed the chunk-split gate: it is for
/// experiments, with `GROUT_GLIMMER_KV_PLAIN=1`.
pub fn user_kv_format(s: &str, p: &Policy) -> Result<String> {
    let plain = std::env::var("GROUT_GLIMMER_KV_PLAIN").is_ok_and(|v| v == "1");
    Ok(match s.trim().to_ascii_lowercase().as_str() {
        KV_AUTO => KV_AUTO,
        "f16" => "f16",
        "nvfp4" if plain => "nvfp4",
        "nvfp4" => kv_default(p),
        KV_DEFAULT => KV_DEFAULT,
        o => bail!("KV format `{o}` (expected auto, f16 or nvfp4)"),
    }
    .into())
}

fn kv_bytes(opts: &EngineOptions, max_seq: usize, format: &str, layers: usize) -> Result<usize> {
    let mut kc = KvConfig::glimmer(max_seq, opts.chunk.min(max_seq)).with_format(format)?;
    kc.kinds.truncate(layers);
    Ok(kc.bytes())
}

/// Resolves the automatic ones of chunk, KV format and context length against the free device memory, less
/// `opts.reserve` and a margin (`GROUT_GLIMMER_RESERVE_MB`, default 1024: cuBLAS workspaces, JIT modules, the desktop).
/// Under memory pressure the chunk shrinks; the KV format is [`kv_default`] or the one given and never changes. An automatic
/// context is the largest multiple of 1024 that fits with 2048-row chunks.
fn resolve_memory(opts: &EngineOptions, layers: usize) -> Result<EngineOptions> {
    let margin = super::memplan::env_mib("GROUT_GLIMMER_RESERVE_MB")?.unwrap_or(1024) as f64;
    resolve_in(opts, layers, margin, &|| memlog::free_mib().context("device memory query failed"))
}

/// [`resolve_memory`] with `margin` MiB kept free of what `free` reports (asked only when something is automatic).
fn resolve_in(opts: &EngineOptions, layers: usize, margin: f64, free: &dyn Fn() -> Result<f64>) -> Result<EngineOptions> {
    let mut o = opts.clone();
    let auto_ctx = o.max_seq == crate::qwen4::engine::MAX_SEQ_AUTO;
    let auto_kv = o.kv.as_deref().is_none_or(|k| k.trim().eq_ignore_ascii_case(KV_AUTO));
    let auto_chunk = o.chunk == CHUNK_AUTO;
    let f = if auto_kv { kv_default(&o.policy).to_string() } else { o.kv.clone().unwrap_or_default() };
    if !auto_ctx && !auto_chunk {
        o.kv = Some(f);
        return Ok(o);
    }
    let mib = (1 << 20) as f64;
    let w4a4 = o.policy.mlp_prefill.one_term();
    let room = free()? - margin - o.reserve as f64 / mib;
    // KV + activations, MiB.
    let need = |n: usize, f: &str, chunk: usize| -> Result<f64> {
        let o = EngineOptions { chunk: chunk.min(n), ..opts.clone() };
        Ok((kv_bytes(&o, n, f, layers)? + Arena::bytes(o.chunk, w4a4) + AttnScratch::bytes(o.chunk)) as f64 / mib)
    };
    if auto_ctx {
        let chunk = if auto_chunk { 2048 } else { o.chunk };
        let (mut lo, mut hi) = (0, MAX_POSITIONS / 1024);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if need(mid * 1024, &f, chunk)? <= room { lo = mid } else { hi = mid - 1 }
        }
        ensure!(lo > 0, "no room for a KV cache: {room:.0} MiB available");
        o.max_seq = lo * 1024;
    }
    let chunks: Vec<usize> = if auto_chunk { CHUNKS.to_vec() } else { vec![o.chunk] };
    for &c in &chunks {
        let n = need(o.max_seq, &f, c)?;
        if n <= room {
            eprintln!("glimmer: {} tokens of context, global KV {f}, chunk {}: {n:.0} of {room:.0} MiB available", o.max_seq, c.min(o.max_seq));
            (o.kv, o.chunk) = (Some(f), c.min(o.max_seq));
            return Ok(o);
        }
    }
    let least = need(o.max_seq, &f, chunks[chunks.len() - 1])?;
    let tip = if f == "f16" { "; --kv-dtype nvfp4 takes less" } else { "" };
    bail!("a context of {} tokens does not fit with {f} KV: {least:.0} MiB of KV and activations, {room:.0} MiB available{tip}", o.max_seq)
}

pub struct Generated {
    pub prompt_tokens: usize,
    pub tokens: Vec<u32>,
    pub prompt: Duration,
    pub decode: Duration,
}

impl Generated {
    pub fn prompt_tps(&self) -> f64 {
        self.prompt_tokens as f64 / self.prompt.as_secs_f64().max(1e-9)
    }

    /// Steps after the first token per second.
    pub fn decode_tps(&self) -> f64 {
        self.tokens.len().saturating_sub(1) as f64 / self.decode.as_secs_f64().max(1e-9)
    }
}

/// Blocking read of `out.len()` elements of `t` from element `off`.
pub fn read_into<T: cutile::DType + cutile::cuda_core::DeviceCopy>(stream: &Arc<Stream>, t: &Tensor<T>, off: usize, out: &mut [T]) -> Result<()> {
    let len = t.shape().iter().map(|&d| d as usize).product::<usize>();
    ensure!(off + out.len() <= len, "read of {}+{} of {len}", off, out.len());
    let p = dptr(t) + (off * size_of::<T>()) as u64;
    unsafe { cutile::cuda_core::memcpy_dtoh_async(out.as_mut_ptr(), p, out.len(), stream) }.map_err(|e| anyhow!("D2H copy: {e:?}"))?;
    stream.synchronize().map_err(|e| anyhow!("stream sync: {e:?}"))
}

/// First index of the largest value.
pub fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
}

/// Host sampler: temperature, then top-k, top-p, min-p on the distribution (as transformers' warpers), one uniform
/// per logical position, so the draw does not depend on how tokens were scheduled.
pub fn sample(logits: &[f32], p: &SamplingParams, seed: u64, position: usize) -> u32 {
    if p.temperature <= 0.0 {
        return argmax(logits) as u32;
    }
    let mut c: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
    let by = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if p.top_k > 0 && p.top_k < c.len() {
        c.select_nth_unstable_by(p.top_k - 1, by);
        c.truncate(p.top_k);
    }
    c.sort_unstable_by(by);
    let top = c[0].1;
    // The difference first: it is 0 for the top token at any temperature, where `x / T` alone can overflow.
    let mut w: Vec<f64> = c.iter().map(|x| ((x.1 - top) as f64 / p.temperature as f64).exp()).collect();
    let total: f64 = w.iter().sum();
    if p.top_p < 1.0 {
        // Keep the smallest prefix whose mass reaches top_p.
        let (mut acc, mut keep) = (0.0, w.len());
        for (i, x) in w.iter().enumerate() {
            acc += x / total;
            if acc >= p.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
        w.truncate(keep);
    }
    if p.min_p > 0.0 {
        let n = w.iter().take_while(|&&x| x >= p.min_p as f64).count().max(1);
        w.truncate(n);
    }
    let mut rng = StdRng::seed_from_u64(seed ^ (position as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let mut u = rng.gen_range(0.0..1.0) * w.iter().sum::<f64>();
    for (i, x) in w.iter().enumerate() {
        u -= x;
        if u < 0.0 {
            return c[i].0;
        }
    }
    c[w.len() - 1].0
}

/// Engine + tokenizer + generation config: what the CLI uses.
pub struct GlimmerModel {
    pub engine: Engine,
    pub tokenizer: Tokenizer,
    pub generation: GenerationConfig,
    pub dir: PathBuf,
}

impl GlimmerModel {
    pub fn load(dir: &Path, opts: &EngineOptions) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let tokenizer = crate::tok::load(&path).map_err(|e| anyhow!("failed to load {}: {e}", path.display()))?;
        let generation = GenerationConfig::load(dir)?;
        Ok(Self { engine: Engine::load(dir, opts)?, tokenizer, generation, dir: dir.to_path_buf() })
    }

    /// The checkpoint's chat template around one user message, ending in the generation prompt.
    pub fn render_user_prompt(&self, text: &str, effort: &str) -> Result<String> {
        self.render_image_prompt(0, text, effort)
    }

    /// The same with `images` images before the text: the template writes one `<|patch|>` for each
    /// (see `vision::expand_images`).
    pub fn render_image_prompt(&self, images: usize, text: &str, effort: &str) -> Result<String> {
        let content = if images == 0 {
            serde_json::json!(text)
        } else {
            let mut parts = vec![serde_json::json!({"type": "image"}); images];
            parts.push(serde_json::json!({"type": "text", "text": text}));
            serde_json::json!(parts)
        };
        let t = crate::server::template::ChatTemplate::from_model_dir(&self.dir)?;
        let ctx = serde_json::json!({
            "messages": [{"role": "user", "content": content}],
            "add_generation_prompt": true,
            "reasoning_effort": effort,
            "bos_token": "<|begin_of_text|>",
        });
        t.render(ctx.as_object().context("template context")?)
    }

    /// Token ids of `text` as is (special tokens in it are recognized, none are added).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.tokenizer.encode_ids(text, false).map_err(|e| anyhow!("tokenizer: {e}"))
    }

    pub fn decode_text(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        self.tokenizer.decode_ids(ids, skip_special).map_err(|e| anyhow!("tokenizer: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The format is the default or the one asked for, however much memory there is.
    #[test]
    fn automatic_memory_choices() {
        let auto = EngineOptions { max_seq: crate::qwen4::engine::MAX_SEQ_AUTO, ..Default::default() };
        let get = |o: &EngineOptions, free: f64| resolve_in(o, LAYERS, 1024.0, &|| Ok(free));
        let a = get(&auto, 6000.0).unwrap();
        assert_eq!((a.kv.as_deref(), a.chunk), (Some(KV_DEFAULT), 2048));
        let f = get(&EngineOptions { kv: Some("f16".into()), ..auto.clone() }, 6000.0).unwrap();
        assert!(f.max_seq > 100_000 && f.max_seq < 400_000, "{}", f.max_seq);
        assert!(f.kv.as_deref() == Some("f16") && a.max_seq > 3 * f.max_seq);
        let x = EngineOptions { max_seq: 2 * f.max_seq, ..auto };
        for free in [6000.0, 20000.0] {
            for kv in [None, Some("auto".to_string())] {
                assert_eq!(get(&EngineOptions { kv, ..x.clone() }, free).unwrap().kv.as_deref(), Some(KV_DEFAULT));
            }
        }
        // Nothing automatic but the format: no memory query, still the default.
        let y = EngineOptions { max_seq: 4096, chunk: 1024, ..Default::default() };
        assert_eq!(resolve_in(&y, LAYERS, 0.0, &|| bail!("asked")).unwrap().kv.as_deref(), Some(KV_DEFAULT));
        let e = get(&EngineOptions { kv: Some("f16".into()), ..x }, 6000.0).unwrap_err().to_string();
        assert!(e.contains("--kv-dtype nvfp4"), "{e}");
    }

    /// Two lossy modes at once are never silent, also when the KV format is only the default.
    #[test]
    fn w4a4_with_quantized_kv_warns() {
        assert!(quality_notes("f16", MlpPrefill::W4A4Static).is_empty());
        assert_eq!(quality_notes(KV_DEFAULT, MlpPrefill::W4A16).len(), 1);
        // Passes the gate with this KV format, and takes no memory of its own.
        assert_eq!(quality_notes(KV_DEFAULT, MlpPrefill::W4A4x2).len(), 1);
        assert!(!Policy::parse("w4a4x2").unwrap().mlp_prefill.one_term());
        // The default prefill brings MXFP8 attention along, W4A16 does not.
        for (arith, kv) in [(ARITH_DEFAULT, "nvfp4,own,fp8"), ("fast", KV_DEFAULT), ("reference", KV_DEFAULT)] {
            let p = Policy::parse(arith).unwrap();
            assert_eq!((kv_default(&p), user_kv_format("nvfp4", &p).unwrap().as_str(), user_kv_format("f16", &p).unwrap().as_str()), (kv, kv, "f16"));
        }
        for m in [MlpPrefill::W4A4Static, MlpPrefill::W4A4Dynamic] {
            let v = quality_notes(KV_DEFAULT, m);
            assert!(v.len() == 2 && v[1].starts_with("warning") && v[1].contains("--kv-dtype f16"), "{v:?}");
        }
    }

    /// Any positive temperature is accepted by the server; tiny ones approach greedy.
    #[test]
    fn tiny_temperature_is_greedy() {
        let logits = [1.0f32, 19.0, 2.0, 2.9, -5.0];
        for t in [1e-3f32, 1e-30, 1e-37, 1e-38, 1e-40] {
            let p = SamplingParams { temperature: t, top_k: 0, top_p: 0.95, min_p: 0.0, seed: None };
            assert_eq!(sample(&logits, &p, 7, 3), 1, "T = {t:e}");
        }
    }

    #[test]
    fn host_sampler_truncates_and_is_seeded() {
        let logits = [1.0f32, 3.0, 2.0, 2.9, -5.0];
        let p = |k, tp, mp| SamplingParams { temperature: 1.0, top_k: k, top_p: tp, min_p: mp, seed: None };
        let set = |q: &SamplingParams| {
            let mut s: Vec<u32> = (0..4000).map(|i| sample(&logits, q, 7, i)).collect();
            s.sort();
            s.dedup();
            s
        };
        assert_eq!(set(&p(2, 1.0, 0.0)), vec![1, 3]);
        // p = .39, .35, .14, .05, ...: .39 + .35 < .8 <= + .14
        assert_eq!(set(&p(0, 0.8, 0.0)), vec![1, 2, 3]);
        assert_eq!(set(&p(0, 1.0, 0.5)), vec![1, 3]);
        assert_eq!(set(&p(1, 1.0, 0.0)), vec![1]);
        let z: f64 = logits.iter().map(|&x| (x as f64).exp()).sum();
        let hits = (0..20000).filter(|&i| sample(&logits, &p(0, 1.0, 0.0), 3, i) == 1).count() as f64 / 20000.0;
        assert!((hits - 3f64.exp() / z).abs() < 0.015, "{hits}");
        assert_eq!(sample(&logits, &p(0, 1.0, 0.0), 3, 11), sample(&logits, &p(0, 1.0, 0.0), 3, 11));
    }
}
