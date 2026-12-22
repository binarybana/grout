//! DFlash-2 drafter (`DFlash2DraftModel`, the W4A16 NVFP4 assistant checkpoint). Owner: DFLASH.
//!
//! Semantics: `REFERENCE.md` §6. Five layers over a block of `rows` tokens, `[anchor, mask, mask, ..]`: the committed
//! target positions `0..len` are *context* (keys and values only), the anchor (the last sampled token, not yet run
//! through the target) sits at position `len`, and row `i >= 1` proposes the token of position `len + i`. Proposals are
//! deterministic, so a verifier accepts with the point-mass rule.
//!
//! # State
//! The only state is one f16 K/V ring per layer, `[5, 2, 8 heads, R, 128]`, key `p` at row `p % R`, and two numbers:
//! `len` (positions `< len` are committed) and `lo` (keys `[lo, len)` are in the ring).
//! - [`Drafter::append_context`] is the only thing that moves `len` forward, and it takes committed target tokens only.
//!   The block's own keys go to the ring rows of positions `len .. len + rows`: past `len`, so they are never context,
//!   and the next append overwrites them. `lo` rises to `len + written - R` whenever rows are written.
//! - A rejected draft therefore needs no rollback here. [`Drafter::truncate`] cuts the context back (prefix resume):
//!   always valid; when part of the window is gone the drafter just sees fewer keys until new ones arrive. That costs
//!   acceptance, never correctness. [`Drafter::snapshot`] keeps real copies.
//! - A context row is computed alone (bit-identical however the appends are cut).
//!
//! # Arithmetic
//! Projections: `simt_gemv`'s W4A16 kernels; the BF16 matrices (block convolutions, selector) in f16, which holds every
//! value above 6e-5 exactly. Residual, norms and convolutions f32. Everything else is in
//! `oxide-kernels/src/glimmer_dflash.rs`; there is no cuTile fallback ([`available`]): without the cuda-oxide PTX
//! there is no drafter.
//!
//! # Ties
//! Candidates are ordered by unary logit, equal logits by smaller id; the walk takes the first largest score.

use super::config::*;
use super::simt_gemv as simt;
use super::weights::{GlimmerWeights, NvLinear, Planner, alloc, dptr};
use crate::inkling::engine::RawGraph;
use crate::inkling::simt_gemv::launch;
use crate::inkling::upload::{self, Dst, Job};
use crate::nemotron_decision::weights::Checkpoint;
use crate::qwen4::memlog;
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_async::launch::AsyncKernelLaunchBuilder;
use cutile::cuda_core::{
    Function, LaunchConfig, PinnedHostBuffer, Stream, memcpy_dtod_async, memcpy_dtoh_async, memcpy_htod_async, memset_d8_async, sys,
};
use cutile::tensor::Tensor;
use safetensors::Dtype;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const DRAFT_LAYERS: usize = 5;
/// Target layers whose output residual the context is made of.
pub const TAPS: [usize; DRAFT_LAYERS] = [1, 13, 25, 37, 49];
/// Rows of a full block: the anchor and 15 drafts.
pub const BLOCK: usize = 16;
pub const MASK_TOKEN: u32 = 201_818;
/// Next best choices reported per draft position.
pub const ALTS: usize = 3;
/// Words of the draft output: ids and confidences `[BLOCK]` each, then `[BLOCK - 1, ALTS]` alternative ids and their
/// probabilities.
const OUT_WORDS: usize = 2 * BLOCK + 2 * (BLOCK - 1) * ALTS;
const KVH: usize = 8;
/// q | k | v of the fused projection.
const QKV: usize = Q_WIDTH + 2 * KVH * HEAD_DIM;
const KV_COLS: usize = 2 * KVH * HEAD_DIM;
const RANK: usize = 256;
const TOPK: usize = 16;
/// Outputs of a block convolution's kernel projection: 2 sides, 2 taps, 416 groups.
const CONV_OUT: usize = 4 * HIDDEN / 16;
/// First-pass top-k spans of 1024 logits.
const SPANS: usize = VOCAB.div_ceil(1024);
/// Applied to the taps before they are cast to f16 (and undone in `hidden_norm`): keeps residuals up to 1e6 finite.
const TAP_GAIN: f32 = 1.0 / 16.0;
/// [`ring_for`] a target with prefill chunks of 2048 rows.
pub const DEFAULT_RING: usize = 4160;
const STEP_WORDS: usize = 8;
/// Dynamic shared memory of `dfl_attn_k`: 8 warps x 16 rows x (128 partial sums, maximum, sum), f32.
const ATTN_SMEM: u32 = 8 * 16 * (128 + 2) * 4;

/// Ring rows for a target whose local rings have `target` rows ([`KvConfig::ring_rows`](super::kv::KvConfig::ring_rows)):
/// the drafter then has the whole window after every cut the target takes without a snapshot. More than the target's by a
/// block, because a rejected draft overwrites 16 old rows here.
pub fn ring_for(target: usize) -> usize {
    (target + BLOCK).next_multiple_of(64)
}

/// Whether the drafter can run: its kernels are cuda-oxide only. Looks at the PTX text, so it needs no CUDA context and
/// hides no error; a module that does not load fails [`Drafter::load`].
pub fn available() -> bool {
    simt::simt_on() && crate::inkling::simt::ptx().is_some_and(|p| p.contains("dfl_attn_k"))
}

fn env_off(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "0" || v == "off")
}

struct DraftLayer {
    /// `input_layernorm`, `post_attention_layernorm`.
    norms: [Arc<Tensor<f32>>; 2],
    qkv: NvLinear,
    o: NvLinear,
    gate_up: NvLinear,
    down: NvLinear,
    /// Attention and MLP block convolutions: f16 `[1664, 6656]`, f32 `[4, 6656]`.
    kproj: [Tensor<f16>; 2],
    base: [Arc<Tensor<f32>>; 2],
}

struct Weights {
    fc: NvLinear,
    hidden_norm: Arc<Tensor<f32>>,
    layers: Vec<DraftLayer>,
    norm: Arc<Tensor<f32>>,
    /// `[5, 128]`.
    qn: Arc<Tensor<f32>>,
    kn: Arc<Tensor<f32>>,
    hproj: Tensor<f16>,
    pred: Tensor<f16>,
    succ: Tensor<f16>,
    bytes: usize,
}

struct Buffers {
    step: Tensor<i32>,
    /// `[layers, 2, 8, R, 128]`.
    ring: Tensor<f16>,
    rope: [Tensor<f32>; 2],
    /// Context rows: taps `[16, 33280]`, `fc` output, context, k|v `[5, 16, 2048]`.
    taps: Tensor<f16>,
    cy: Tensor<f32>,
    ctx: Tensor<f16>,
    ckv: Tensor<f32>,
    /// Block rows.
    x: Tensor<f32>,
    h: Tensor<f32>,
    u: Tensor<f16>,
    a: Tensor<f16>,
    delta: Tensor<f32>,
    qkv: Tensor<f32>,
    q: Tensor<f16>,
    attn: Tensor<f16>,
    swiglu: Tensor<f16>,
    y: Tensor<f32>,
    logits: Tensor<f32>,
    part: Tensor<u32>,
    unary: Tensor<f32>,
    cand: Tensor<u32>,
    g: Tensor<f32>,
    /// ids `0..16` (anchor, drafts), then 15 f32 confidences at `16..31`.
    out: Tensor<u32>,
    bytes: usize,
}

/// The target's tap rows to append: rows `row0 .. row0 + n` of five f32 `[.., 6656]` tensors, in [`TAPS`] order
/// (`Engine::tap`). They belong to the positions `len .. len + n`.
#[derive(Clone, Copy)]
pub struct TapRows<'a> {
    pub taps: [&'a Tensor<f32>; DRAFT_LAYERS],
    pub row0: usize,
    pub n: usize,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Draft {
    /// `rows - 1` proposals for the positions after the anchor's.
    pub tokens: Vec<u32>,
    /// Softmax probability of each among its 16 candidates given the one before (a cheap acceptance estimate; it has no
    /// influence on correctness).
    pub conf: Vec<f32>,
    /// Per proposal, the next [`ALTS`] best candidates given the same predecessor, with their probabilities.
    pub alts: Vec<[(u32, f32); ALTS]>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GraphKey {
    /// Tap pointers of the append part (zeros: no append).
    taps: [u64; DRAFT_LAYERS],
    /// Block rows of the draft part (0: none).
    rows: usize,
}

/// Device copies of the live context rows.
pub struct DraftSnapshot {
    len: usize,
    lo: usize,
    buf: Option<PinnedHostBuffer<u8>>,
    bytes: usize,
}

impl DraftSnapshot {
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// First key it holds.
    pub fn lo(&self) -> usize {
        self.lo
    }

    /// Its copy, [`DraftSnapshot::bytes`] long.
    pub fn data(&self) -> &[u8] {
        match &self.buf {
            // SAFETY: the buffer holds `bytes` initialized bytes and nothing writes to it any more.
            Some(h) => unsafe { std::slice::from_raw_parts(h.as_ptr(), self.bytes) },
            None => &[],
        }
    }
}

/// The host-side position bookkeeping (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    r: usize,
    len: usize,
    lo: usize,
}

impl Span {
    /// Rows for positions `len .. len + n` are about to be written.
    fn write(&mut self, n: usize) {
        self.lo = self.lo.max((self.len + n).saturating_sub(self.r));
    }

    fn append(&mut self, n: usize) {
        self.write(n);
        self.len += n;
    }

    /// How many of the next `n` positions, the first ones, no draft after `rest` more will see.
    fn unneeded(&self, n: usize, rest: usize) -> usize {
        (n + rest).saturating_sub(self.r).min(n)
    }

    /// Positions `len .. len + n` pass without their rows being written.
    fn skip(&mut self, n: usize) {
        if n > 0 {
            self.len += n;
            self.lo = self.len;
        }
    }

    fn truncate(&mut self, n: usize) {
        self.len = n;
        self.lo = self.lo.min(n);
    }

    /// Context keys the next block's first row sees.
    fn visible(&self) -> usize {
        self.len - self.lo.max((self.len + 1).saturating_sub(WINDOW))
    }
}

pub struct Drafter {
    stream: Arc<Stream>,
    target: Arc<GlimmerWeights>,
    w: Weights,
    b: Buffers,
    s: Span,
    graphs: HashMap<GraphKey, RawGraph>,
    use_graphs: bool,
    pdl: bool,
    host: PinnedHostBuffer<u32>,
    max_pos: usize,
    /// Rows of the block launched last.
    last_rows: usize,
}

fn f16_tensor(stream: &Arc<Stream>, ck: &Checkpoint, jobs: &mut Vec<Job>, name: &str, shape: [usize; 2]) -> Result<Tensor<f16>> {
    let i = ck.expect(name, Dtype::BF16, &shape)?;
    let t = alloc::<f16>(stream, &shape)?;
    jobs.push(Job { file: i.file, off: i.off as u64, len: i.len, dst: Dst::Device(dptr(&t)) });
    Ok(t)
}

fn upload_f32(stream: &Arc<Stream>, v: &[f32], shape: &[usize]) -> Result<Tensor<f32>> {
    ensure!(v.len() == shape.iter().product::<usize>(), "upload: {} values for {shape:?}", v.len());
    let t = alloc::<f32>(stream, shape)?;
    // SAFETY: `t` holds `v.len()` f32; drained before `v` goes.
    unsafe { memcpy_htod_async(dptr(&t), v.as_ptr(), v.len(), stream) }.map_err(|e| anyhow!("H2D: {e:?}"))?;
    sync(stream)?;
    Ok(t)
}

fn sync(stream: &Arc<Stream>) -> Result<()> {
    // SAFETY: waits only.
    #[allow(unused_unsafe)]
    unsafe { stream.synchronize() }.map_err(|e| anyhow!("stream sync: {e:?}"))
}

/// Rows `r0..` of a contiguous row-major matrix, as a view.
///
/// # Safety
/// `t` must outlive the view's uses.
unsafe fn rows_from<T: cutile::DType>(t: &Tensor<T>, r0: usize, cols: usize) -> Tensor<T> {
    let n = t.shape().iter().map(|&d| d as usize).product::<usize>() / cols - r0;
    unsafe {
        Tensor::borrow_raw_parts(
            dptr(t) + (r0 * cols * size_of::<T>()) as u64,
            t.context().clone(),
            vec![n as i32, cols as i32],
            vec![cols as i32, 1],
        )
    }
}

/// Fails unless the checkpoint is the drafter this file implements.
fn check_config(dir: &Path) -> Result<()> {
    let p = dir.join("config.json");
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| p.display().to_string())?)?;
    let d = &v["dflash_config"];
    let want = |what: &str, got: &serde_json::Value, want: serde_json::Value| -> Result<()> {
        let same = match (got.as_f64(), want.as_f64()) {
            (Some(a), Some(b)) => a == b,
            _ => *got == want,
        };
        ensure!(same, "drafter config: {what} = {got}, this build supports {want}");
        Ok(())
    };
    want("architectures", &v["architectures"][0], "DFlash2DraftModel".into())?;
    for (k, x) in [
        ("hidden_size", HIDDEN),
        ("intermediate_size", INTER),
        ("num_hidden_layers", DRAFT_LAYERS),
        ("num_attention_heads", HEADS),
        ("num_key_value_heads", KVH),
        ("head_dim", HEAD_DIM),
        ("vocab_size", VOCAB),
        ("sliding_window", WINDOW),
    ] {
        want(k, &v[k], x.into())?;
    }
    want("rms_norm_eps", &v["rms_norm_eps"], 1e-5.into())?;
    want("rope_theta", &v["rope_parameters"]["rope_theta"], ROPE_THETA.into())?;
    for (k, x) in [("block_size", BLOCK), ("mask_token_id", MASK_TOKEN as usize), ("conv_kernel_size", 2), ("conv_group_size", 16), ("selector_rank", RANK), ("selector_top_k", TOPK)] {
        want(k, &d[k], x.into())?;
    }
    want("target_layer_ids", &d["target_layer_ids"], TAPS.to_vec().into())
}

impl Weights {
    fn load(dir: &Path, stream: &Arc<Stream>) -> Result<Self> {
        check_config(dir)?;
        let ck = Checkpoint::open(dir)?;
        let mut pl = Planner::new(&ck, stream);
        let mut jobs = Vec::new();
        let fc = pl.linear(&[("fc", "fc".into(), HIDDEN)], DRAFT_LAYERS * HIDDEN, false)?;
        let mut layers = Vec::new();
        let (mut qn, mut kn) = (Vec::new(), Vec::new());
        for l in 0..DRAFT_LAYERS {
            let a = |s: &str| format!("layers.{l}.self_attn.{s}_proj");
            let m = |s: &str| format!("layers.{l}.mlp.{s}_proj");
            let kv = KVH * HEAD_DIM;
            let qkv = pl.linear(&[("q", a("q"), Q_WIDTH), ("k", a("k"), kv), ("v", a("v"), kv)], HIDDEN, false)?;
            let o = pl.linear(&[("o", a("o"), HIDDEN)], Q_WIDTH, false)?;
            let gate_up = pl.linear(&[("gate", m("gate"), INTER), ("up", m("up"), INTER)], HIDDEN, false)?;
            let down = pl.linear(&[("down", m("down"), HIDDEN)], INTER, false)?;
            for (n, x) in [("q|k|v", &qkv), ("gate|up", &gate_up)] {
                ensure!(x.uniform_scale().is_some(), "drafter layer {l}: {n} has unequal weight scales");
            }
            let norm = |s: &str| pl.norm(&format!("layers.{l}.{s}.weight"), HIDDEN, 0.0);
            let norms = [norm("input_layernorm")?, norm("post_attention_layernorm")?];
            qn.extend(ck.bf16_vec(&format!("layers.{l}.self_attn.q_norm.weight"), HEAD_DIM)?);
            kn.extend(ck.bf16_vec(&format!("layers.{l}.self_attn.k_norm.weight"), HEAD_DIM)?);
            let mut conv = |c: &str| -> Result<(Tensor<f16>, Arc<Tensor<f32>>)> {
                let k = f16_tensor(stream, &ck, &mut jobs, &format!("layers.{l}.{c}.kernel_projection.weight"), [CONV_OUT, HIDDEN])?;
                let name = format!("layers.{l}.{c}.base_kernel");
                ck.expect(&name, Dtype::BF16, &[2, 2, HIDDEN])?;
                let raw = ck.bytes(&name)?.chunks_exact(2);
                let base: Vec<f32> = raw.map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect();
                Ok((k, Arc::new(upload_f32(stream, &base, &[4, HIDDEN])?)))
            };
            let ((ka, ba), (km, bm)) = (conv("attention_conv")?, conv("mlp_conv")?);
            layers.push(DraftLayer { norms, qkv, o, gate_up, down, kproj: [ka, km], base: [ba, bm] });
        }
        let hidden_norm = pl.norm("hidden_norm.weight", HIDDEN, 0.0)?;
        let norm = pl.norm("norm.weight", HIDDEN, 0.0)?;
        let s = "candidate_selector.";
        let hproj = f16_tensor(stream, &ck, &mut jobs, &format!("{s}hidden_projection.weight"), [RANK, HIDDEN])?;
        let pred = f16_tensor(stream, &ck, &mut jobs, &format!("{s}predecessor_codebook"), [VOCAB, RANK])?;
        let succ = f16_tensor(stream, &ck, &mut jobs, &format!("{s}successor_codebook"), [VOCAB, RANK])?;
        pl.run().context("drafter weight upload")?;
        upload::run(&ck.paths, jobs, stream).context("drafter weight upload")?;
        // BF16 -> f16 in place.
        let ctx = ExecutionContext::new(stream.clone());
        let mut bytes = fc.bytes() + (2 + 2 * DRAFT_LAYERS) * HIDDEN * 4 + 2 * DRAFT_LAYERS * HEAD_DIM * 4;
        let conv = layers.iter().flat_map(|l| l.kproj.iter());
        for t in conv.chain([&hproj, &pred, &succ]) {
            let n = t.shape().iter().map(|&d| d as usize).product::<usize>();
            bytes += n * 2;
            let f = simt::function("dfl_bf16_to_f16_k")?;
            unsafe { launch(&ctx, &f, (n.div_ceil(2048) as u32, 1, 1), 256, false, |b| { b.push_args((dptr(t), n as u32)); }) }?;
        }
        for l in &layers {
            bytes += l.qkv.bytes() + l.o.bytes() + l.gate_up.bytes() + l.down.bytes() + 2 * 4 * HIDDEN * 4;
        }
        sync(stream)?;
        let qn = Arc::new(upload_f32(stream, &qn, &[DRAFT_LAYERS, HEAD_DIM])?);
        let kn = Arc::new(upload_f32(stream, &kn, &[DRAFT_LAYERS, HEAD_DIM])?);
        Ok(Self { fc, hidden_norm, layers, norm, qn, kn, hproj, pred, succ, bytes })
    }
}

/// `(cos, sin)` of `p * step * theta^(-2 i / 128)` for `p < 1024`.
fn rope_table(step: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(1024 * HEAD_DIM);
    for p in 0..1024usize {
        for i in 0..HEAD_DIM / 2 {
            let a = (p * step) as f64 * ROPE_THETA.powf(-2.0 * i as f64 / HEAD_DIM as f64);
            v.extend([a.cos() as f32, a.sin() as f32]);
        }
    }
    v
}

impl Buffers {
    fn new(stream: &Arc<Stream>, r: usize) -> Result<Self> {
        let s = stream;
        let b = BLOCK;
        let mut out = Self {
            step: alloc(s, &[STEP_WORDS])?,
            ring: alloc(s, &[DRAFT_LAYERS * 2 * KVH * r, HEAD_DIM])?,
            rope: [upload_f32(s, &rope_table(1024), &[1024, HEAD_DIM])?, upload_f32(s, &rope_table(1), &[1024, HEAD_DIM])?],
            taps: alloc(s, &[b, DRAFT_LAYERS * HIDDEN])?,
            cy: alloc(s, &[b, HIDDEN])?,
            ctx: alloc(s, &[b, HIDDEN])?,
            ckv: alloc(s, &[DRAFT_LAYERS * b, KV_COLS])?,
            x: alloc(s, &[b, HIDDEN])?,
            h: alloc(s, &[b, HIDDEN])?,
            u: alloc(s, &[b, HIDDEN])?,
            a: alloc(s, &[b, HIDDEN])?,
            delta: alloc(s, &[b, CONV_OUT])?,
            qkv: alloc(s, &[b, QKV])?,
            q: alloc(s, &[b, Q_WIDTH])?,
            attn: alloc(s, &[b, Q_WIDTH])?,
            swiglu: alloc(s, &[b, INTER])?,
            y: alloc(s, &[b, HIDDEN])?,
            logits: alloc(s, &[b - 1, VOCAB])?,
            part: alloc(s, &[(b - 1) * SPANS, 32])?,
            unary: alloc(s, &[b - 1, TOPK])?,
            cand: alloc(s, &[b - 1, TOPK])?,
            g: alloc(s, &[b - 1, RANK])?,
            out: alloc(s, &[OUT_WORDS])?,
            bytes: 0,
        };
        // Tiles at the ends of the context read rows nothing has written: weight 0, but an Inf or NaN there would still
        // make the sum NaN.
        let bytes = DRAFT_LAYERS * 2 * KVH * r * HEAD_DIM * 2;
        // SAFETY: the ring holds `bytes` bytes.
        unsafe { memset_d8_async(dptr(&out.ring), 0, bytes, s) }.map_err(|e| anyhow!("clearing the ring: {e:?}"))?;
        let n = |t: &[i32], e: usize| t.iter().map(|&d| d as usize).product::<usize>() * e;
        out.bytes = [&out.taps, &out.ctx, &out.u, &out.a, &out.q, &out.attn, &out.swiglu, &out.ring].iter().map(|t| n(t.shape(), 2)).sum::<usize>()
            + [&out.cy, &out.ckv, &out.x, &out.h, &out.delta, &out.qkv, &out.y, &out.logits, &out.unary, &out.g, &out.rope[0], &out.rope[1]]
                .iter()
                .map(|t| n(t.shape(), 4))
                .sum::<usize>()
            + n(out.part.shape(), 4)
            + n(out.cand.shape(), 4)
            + 4 * (OUT_WORDS + STEP_WORDS);
        Ok(out)
    }
}

/// Lets `f` use `bytes` of dynamic shared memory (the default limit is 48 KiB).
pub(crate) fn allow_smem(f: &Function, bytes: u32) -> Result<()> {
    let a = sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
    // SAFETY: a live function handle.
    let r = unsafe { sys::cuFuncSetAttribute(f.cu_function(), a, bytes as i32) };
    ensure!(r == 0, "dynamic shared memory limit of {bytes} bytes: CUDA error {r}");
    Ok(())
}

/// Output of [`Rec::w4`]: f32 rows at a device address, or the SwiGLU product of a fused gate|up weight.
enum W4Out<'a> {
    Plain(u64),
    SwiGlu(&'a Tensor<f16>),
}

/// The launches of one round, on `ctx` (eager or under capture).
struct Rec<'a> {
    ctx: &'a ExecutionContext,
    w: &'a Weights,
    b: &'a Buffers,
    target: &'a GlimmerWeights,
    r: usize,
    pdl: bool,
    /// The first launch has nothing to overlap with.
    first: std::cell::Cell<bool>,
}

impl Rec<'_> {
    fn pdl(&self) -> bool {
        !self.first.replace(false) && self.pdl
    }

    fn rows_kernel(&self, name: &str, rows: usize, push: impl FnOnce(&mut cutile::tile_kernel::AsyncKernelLaunchBuilder<'static>)) -> Result<()> {
        let f = simt::function(name)?;
        unsafe { launch(self.ctx, &f, (rows as u32, 1, 1), 832, self.pdl(), push) }
    }

    /// `simt_gemv`'s kernels with the split that is fastest at 8-16 rows (the target's is tied to its one-row decode;
    /// nothing here has to match it). Tall weights: one warp per tile; the others: four warps splitting K.
    fn w4(&self, w: &NvLinear, x: &Tensor<f16>, nr: usize, out: W4Out) -> Result<()> {
        let g2 = w.uniform_scale().context("unequal weight scales")?;
        let (kind, o, cols, tile) = match out {
            W4Out::Plain(o) => ("plain", o, w.n, 16),
            W4Out::SwiGlu(o) => ("swiglu", dptr(o), w.n / 2, 8),
        };
        ensure!(x.shape()[0] as usize >= nr && x.shape()[1] as usize == w.k && nr <= BLOCK, "drafter W4: x {:?}", x.shape());
        let split = if cols >= INTER { 1 } else { 4 };
        let name = format!("glm_w4_{kind}_w{split}_n{}_b4", nr.div_ceil(8));
        // SAFETY: the weights, buffers and callers' output pointers hold `nr` rows and outlive the graph.
        unsafe {
            simt::launch_raw(
                self.ctx, &name, o, dptr(x), w.codes_ptr(), w.scales_ptr(), g2, w.n, w.k, nr, (0.0, 0.0),
                cols.div_ceil(tile), split, self.pdl(),
            )
        }
    }

    fn f16_proj(&self, w: &Tensor<f16>, x: u64, out: &Tensor<f32>, nr: usize) -> Result<()> {
        let (m, k) = (w.shape()[0] as u32, w.shape()[1] as u32);
        let f = simt::function("dfl_f16_proj_k")?;
        unsafe { launch(self.ctx, &f, (m / 16, 1, 1), 128, self.pdl(), |b| { b.push_args((dptr(out), x, dptr(w), m, k, nr as u32)); }) }
    }

    #[allow(clippy::too_many_arguments)]
    fn qkv(&self, q: u64, src: &Tensor<f32>, kv_col: usize, pos_word: u32, cnt_word: i32, layer0: usize, grid: (u32, u32, u32)) -> Result<()> {
        let f = simt::function("dfl_qkv_k")?;
        let (b, w) = (self.b, self.w);
        unsafe {
            launch(self.ctx, &f, grid, 384, self.pdl(), |l| {
                l.push_args((q, dptr(&b.ring), dptr(src), src.shape()[1] as u32, BLOCK as u32, kv_col as u32, dptr(&b.step), pos_word));
                l.push_args((cnt_word, self.r as u32, layer0 as u32, dptr(&w.qn), dptr(&w.kn), dptr(&b.rope[0]), dptr(&b.rope[1])));
            })
        }
    }

    /// Step rows `ROW0 .. ROW0 + N` of `taps` become context at positions `POS0 ..`.
    fn append(&self, taps: [u64; DRAFT_LAYERS]) -> Result<()> {
        let (b, w) = (self.b, self.w);
        self.rows_kernel("dfl_taps_k", BLOCK, |l| {
            l.push_args((dptr(&b.taps), dptr(&b.step), taps[0], taps[1], taps[2], taps[3], taps[4], TAP_GAIN));
        })?;
        self.w4(&w.fc, &b.taps, BLOCK, W4Out::Plain(dptr(&b.cy)))?;
        self.rows_kernel("dfl_norm_k", BLOCK, |l| {
            l.push_args((dptr(&b.ctx), dptr(&b.cy), dptr(&w.hidden_norm), 1.0 / TAP_GAIN));
        })?;
        for (i, l) in w.layers.iter().enumerate() {
            let g2 = l.qkv.uniform_scale().context("unequal weight scales")?;
            let (n, k, r0) = (KV_COLS, HIDDEN, Q_WIDTH);
            let out = dptr(&b.ckv) + (i * BLOCK * KV_COLS * 4) as u64;
            // SAFETY: rows `r0 .. r0 + n` of the weight, 16 rows of `ctx` and of layer `i` in `ckv`.
            unsafe {
                simt::launch_raw(
                    self.ctx, "glm_w4_plain_w4_n2_b4", out, dptr(&b.ctx), l.qkv.codes_ptr() + (r0 * k / 2) as u64,
                    l.qkv.scales_ptr() + (r0 * k / 16) as u64, g2, n, k, BLOCK, (0.0, 0.0), n / 16, 4, self.pdl(),
                )
            }?;
        }
        self.qkv(0, &b.ckv, 0, 0, 1, 0, (BLOCK as u32, DRAFT_LAYERS as u32, 1))
    }

    /// The block of `rows` rows at position `LEN`, through the selector.
    fn draft(&self, rows: usize, mut probe: Option<Probe>) -> Result<()> {
        let (b, w) = (self.b, self.w);
        let first = &w.layers[0];
        let e = &self.target.embed;
        let g2 = e.uniform_scale().context("embedding: several weight scales")?;
        self.rows_kernel("dfl_embed_k", rows, |l| {
            l.push_args((dptr(&b.x), dptr(&b.h), dptr(&b.u), dptr(&b.out), dptr(&b.step), e.codes_ptr(), e.scales_ptr(), g2));
            l.push_args((dptr(&first.norms[0]), MASK_TOKEN));
        })?;
        for (i, l) in w.layers.iter().enumerate() {
            let next = if i + 1 < w.layers.len() { &w.layers[i + 1].norms[0] } else { &w.norm };
            for sub in 0..2 {
                self.f16_proj(&l.kproj[sub], dptr(&b.u), &b.delta, rows)?;
                self.rows_kernel("dfl_prepare_k", rows, |k| {
                    k.push_args((dptr(&b.a), dptr(&b.h), dptr(&b.delta), dptr(&l.base[sub])));
                })?;
                if sub == 0 {
                    self.w4(&l.qkv, &b.a, rows, W4Out::Plain(dptr(&b.qkv)))?;
                    self.qkv(dptr(&b.q), &b.qkv, Q_WIDTH, 2, -1, i, (rows as u32, 1, 1))?;
                    let f = simt::function("dfl_attn_k")?;
                    let ring = dptr(&b.ring) + (i * 2 * KVH * self.r * HEAD_DIM * 2) as u64;
                    let grid = ((4 * rows).div_ceil(16) as u32, KVH as u32, 1);
                    allow_smem(&f, ATTN_SMEM)?;
                    let mut k = AsyncKernelLaunchBuilder::new(f);
                    k.push_args((dptr(&b.attn), dptr(&b.q), ring, dptr(&b.step), self.r as u32, rows as u32));
                    k.set_launch_config(LaunchConfig { grid_dim: grid, block_dim: (256, 1, 1), shared_mem_bytes: ATTN_SMEM });
                    if self.pdl() {
                        // SAFETY: the kernel reads only step words before its `griddepcontrol.wait`.
                        unsafe { k.programmatic_dependent_launch() };
                    }
                    // SAFETY: the buffers hold `rows` rows and the ring, and outlive the graph.
                    unsafe { k.execute(self.ctx) }.map_err(|e| anyhow!("dfl_attn_k launch: {e:?}"))?;
                    self.w4(&l.o, &b.attn, rows, W4Out::Plain(dptr(&b.y)))?;
                } else {
                    self.w4(&l.gate_up, &b.a, rows, W4Out::SwiGlu(&b.swiglu))?;
                    self.w4(&l.down, &b.swiglu, rows, W4Out::Plain(dptr(&b.y)))?;
                }
                if let Some(p) = probe.as_mut() {
                    let c = ["attention_conv", "mlp_conv"][sub];
                    p(&format!("L{i}.{c}.delta"), &b.delta)?;
                    p(&format!("L{i}.{c}.in"), &b.h)?;
                    p(&format!("L{i}.{c}.sublayer"), &b.y)?;
                }
                let nw = if sub == 0 { &l.norms[1] } else { next };
                self.rows_kernel("dfl_finish_k", rows, |k| {
                    k.push_args((dptr(&b.x), dptr(&b.h), dptr(&b.u), dptr(&b.y), dptr(&b.delta), dptr(&l.base[sub]), dptr(nw)));
                })?;
            }
            if let Some(p) = probe.as_mut() {
                p(&format!("hidden.{i}"), &b.x)?;
            }
        }
        if let Some(p) = probe.as_mut() {
            p("final", &b.h)?;
        }
        // Row 0 (the anchor's) proposes nothing.
        let n = rows - 1;
        // SAFETY: a view of `b.u` for this launch; the buffers outlive the graph.
        let u1 = unsafe { rows_from(&b.u, 1, HIDDEN) };
        self.w4(&self.target.lm_head, &u1, n, W4Out::Plain(dptr(&b.logits)))?;
        let f = simt::function("dfl_topk1_k")?;
        unsafe {
            launch(self.ctx, &f, (SPANS.div_ceil(4) as u32, n as u32, 1), 128, self.pdl(), |k| {
                k.push_args((dptr(&b.part), dptr(&b.logits), VOCAB as u32, SPANS as u32));
            })
        }?;
        let f = simt::function("dfl_topk2_k")?;
        unsafe {
            launch(self.ctx, &f, (n as u32, 1, 1), 256, self.pdl(), |k| {
                k.push_args((dptr(&b.unary), dptr(&b.cand), dptr(&b.part), SPANS as u32));
            })
        }?;
        self.f16_proj(&w.hproj, dptr(&u1), &b.g, n)?;
        let f = simt::function("dfl_select_k")?;
        let alts = dptr(&b.out) + (2 * BLOCK * 4) as u64;
        unsafe {
            launch(self.ctx, &f, (1, 1, 1), 512, self.pdl(), |k| {
                k.push_args((dptr(&b.out), dptr(&b.out) + 64, dptr(&b.unary), dptr(&b.cand), dptr(&b.g), dptr(&w.pred)));
                k.push_args((dptr(&w.succ), dptr(&b.step), n as u32, alts, alts + ((BLOCK - 1) * ALTS * 4) as u64));
            })
        }
    }
}

/// `(name, tensor)` after each step of an eager draft; names follow the oracle's dump.
pub type Probe<'a> = &'a mut dyn FnMut(&str, &Tensor<f32>) -> Result<()>;

impl Drafter {
    /// Loads the assistant checkpoint. `target` supplies the embedding and the lm_head; `ring` (a multiple of 64, at
    /// least 2112) is the context ring's length: `ring_for(engine.kv().config().ring_rows())`.
    pub fn load(dir: &Path, stream: &Arc<Stream>, target: Arc<GlimmerWeights>, ring: usize) -> Result<Self> {
        ensure!(available(), "the DFlash drafter needs the cuda-oxide kernels (build without them, or GROUT_GLIMMER_SIMT=0)");
        ensure!(ring % 64 == 0 && ring >= WINDOW + 64, "drafter ring of {ring} rows (a multiple of 64, >= {})", WINDOW + 64);
        memlog::mark("drafter start");
        let w = Weights::load(dir, stream)?;
        let b = Buffers::new(stream, ring)?;
        let host = PinnedHostBuffer::zeroed(stream.context(), OUT_WORDS).map_err(|e| anyhow!("pinned alloc: {e:?}"))?;
        sync(stream)?;
        memlog::mark("drafter ready");
        Ok(Self {
            stream: stream.clone(),
            target,
            w,
            b,
            s: Span { r: ring, len: 0, lo: 0 },
            graphs: HashMap::new(),
            use_graphs: !env_off("GROUT_GLIMMER_DFLASH_GRAPH"),
            // 2% slower at 16 rows: the launches are few and long.
            pdl: std::env::var("GROUT_GLIMMER_DFLASH_PDL").is_ok_and(|v| v == "1"),
            host,
            max_pos: MAX_POSITIONS,
            last_rows: 0,
        })
    }

    /// Committed positions (must equal the target's KV length whenever a draft is asked for).
    pub fn len(&self) -> usize {
        self.s.len
    }

    pub fn is_empty(&self) -> bool {
        self.s.len == 0
    }

    /// Context keys the next block sees (at most 2047).
    pub fn visible(&self) -> usize {
        self.s.visible()
    }

    /// Device bytes: (weights, context ring, everything else). All of it is allocated by `load`.
    pub fn bytes(&self) -> (usize, usize, usize) {
        let ring = Self::ring_bytes(self.s.r);
        (self.w.bytes, ring, self.b.bytes - ring)
    }

    /// The context ring.
    pub fn ring_bytes(ring: usize) -> usize {
        DRAFT_LAYERS * 2 * KVH * ring * HEAD_DIM * 2
    }

    /// Runs eagerly / through graphs, with or without PDL (benches, tests).
    pub fn set_mode(&mut self, graphs: bool, pdl: bool) {
        if self.pdl != pdl {
            self.graphs.clear();
        }
        (self.use_graphs, self.pdl) = (graphs, pdl);
    }

    fn rec<'a>(&'a self, ctx: &'a ExecutionContext) -> Rec<'a> {
        Rec { ctx, w: &self.w, b: &self.b, target: &self.target, r: self.s.r, pdl: self.pdl, first: std::cell::Cell::new(true) }
    }

    fn set_step(&self, pos0: usize, n: usize, row0: usize, len: usize, lo: usize, anchor: u32) -> Result<()> {
        let v = [pos0 as i32, n as i32, len as i32, lo as i32, anchor as i32, row0 as i32, 0, 0];
        // SAFETY: `step` holds the words; a pageable source is staged before the call returns.
        unsafe { memcpy_htod_async(dptr(&self.b.step), v.as_ptr(), STEP_WORDS, &self.stream) }.map_err(|e| anyhow!("step H2D: {e:?}"))
    }

    fn run(&mut self, key: GraphKey) -> Result<()> {
        let append = key.taps != [0; DRAFT_LAYERS];
        let record = |this: &Self, ctx: &ExecutionContext| -> Result<()> {
            let r = this.rec(ctx);
            if append {
                r.append(key.taps)?;
            }
            if key.rows > 0 {
                r.draft(key.rows, None)?;
            }
            Ok(())
        };
        if !self.use_graphs {
            let ctx = ExecutionContext::new(self.stream.clone());
            record(self, &ctx)?;
            // The context's leases go with it: let the stream pass them first.
            return sync(&self.stream);
        }
        if !self.graphs.contains_key(&key) {
            sync(&self.stream)?;
            let g = RawGraph::capture(&self.stream, |ctx| record(self, ctx))?;
            self.graphs.insert(key, g);
        }
        // SAFETY: `self` owns every buffer but the taps, whose owner the caller keeps (`TapRows`).
        unsafe { self.graphs[&key].launch(&self.stream) }
    }

    fn tap_ptrs(t: &TapRows) -> Result<[u64; DRAFT_LAYERS]> {
        for x in t.taps {
            let d = x.shape();
            ensure!(d.len() == 2 && d[1] as usize == HIDDEN && d[0] as usize >= t.row0 + t.n, "tap {d:?} for rows {}+{}", t.row0, t.n);
        }
        Ok(t.taps.map(dptr))
    }

    /// Ring rows.
    pub fn ring(&self) -> usize {
        self.s.r
    }

    /// Appends committed target tokens at positions `len .. len + n`. Asynchronous: the tap rows must stay as they are
    /// until the stream has passed this, and at the same addresses as long as the drafter lives or until
    /// [`Drafter::forget_graphs`].
    pub fn append_context(&mut self, t: TapRows) -> Result<()> {
        self.append_impl(t, 0, 0).map(|_| ())
    }

    /// [`Drafter::append_context`] inside a prefill, `rest` tokens of which are still to come: rows the ring would drop
    /// again before its end are not computed.
    pub fn prefill_context(&mut self, t: TapRows, rest: usize) -> Result<()> {
        self.append_impl(t, 0, rest).map(|_| ())
    }

    /// Appends all but the last `<= keep` rows and returns how many are left.
    fn append_impl(&mut self, t: TapRows, keep: usize, rest: usize) -> Result<usize> {
        let taps = Self::tap_ptrs(&t)?;
        ensure!(self.s.len + t.n <= self.max_pos, "drafter context past {} positions", self.max_pos);
        let drop = self.s.unneeded(t.n, rest);
        self.s.skip(drop);
        let mut done = drop;
        while t.n - done > keep {
            let n = (t.n - done).min(BLOCK);
            self.set_step(self.s.len, n, t.row0 + done, 0, 0, 0)?;
            self.run(GraphKey { taps, rows: 0 })?;
            self.s.append(n);
            done += n;
        }
        Ok(t.n - done)
    }

    /// `n` committed positions whose taps are not available or not worth collecting (the early part of a prefill): the
    /// context restarts after them.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        ensure!(self.s.len + n <= self.max_pos, "drafter context past {} positions", self.max_pos);
        self.s.skip(n);
        Ok(())
    }

    /// Launches `append_context(t)` (if any) and the draft of `rows - 1` tokens after `anchor`, the token at position
    /// `len + t.n`, as one graph. Asynchronous; the tokens are then on the device ([`Drafter::ids`]) and, after
    /// [`Drafter::read`], on the host. With fewer than `rows` positions left before the last one the model has, the
    /// context is appended but nothing is drafted: `read` returns an empty draft, and [`Drafter::ids`] is stale.
    pub fn launch_draft(&mut self, t: Option<TapRows>, anchor: u32, rows: usize) -> Result<()> {
        ensure!((2..=BLOCK).contains(&rows), "draft block of {rows} rows (2..={BLOCK})");
        ensure!((anchor as usize) < VOCAB, "anchor token {anchor}");
        let mut key = GraphKey { taps: [0; DRAFT_LAYERS], rows };
        let (mut pos0, mut n, mut row0) = (0, 0, 0);
        if let Some(t) = t.filter(|t| t.n > 0) {
            if self.s.len + t.n + rows > self.max_pos {
                self.append_context(t)?;
                self.last_rows = 1;
                return Ok(());
            }
            let left = self.append_impl(t, BLOCK, 0)?;
            key.taps = Self::tap_ptrs(&t)?;
            (pos0, n, row0) = (self.s.len, left, t.row0 + t.n - left);
            self.s.append(left);
        }
        if self.s.len + rows > self.max_pos {
            self.last_rows = 1;
            return Ok(());
        }
        self.s.write(rows);
        self.set_step(pos0, n, row0, self.s.len, self.s.lo, anchor)?;
        self.run(key)?;
        self.last_rows = rows;
        Ok(())
    }

    /// Device ids of the last draft, u32 `[OUT_WORDS]`: `[anchor, d_1 .. d_{rows-1}]` first, i.e. the verify block's input.
    pub fn ids(&self) -> &Tensor<u32> {
        &self.b.out
    }

    /// Waits for the last draft and returns it.
    pub fn read(&mut self) -> Result<Draft> {
        ensure!(self.last_rows > 0, "no draft was launched");
        let n = self.last_rows - 1;
        if n == 0 {
            return Ok(Draft::default());
        }
        // SAFETY: both hold OUT_WORDS words; drained before the read.
        unsafe { memcpy_dtoh_async(self.host.as_mut_ptr(), dptr(&self.b.out), OUT_WORDS, &self.stream) }.map_err(|e| anyhow!("draft D2H: {e:?}"))?;
        sync(&self.stream)?;
        // SAFETY: the buffer holds OUT_WORDS initialized words and the copy is done.
        let w = unsafe { std::slice::from_raw_parts(self.host.as_ptr(), OUT_WORDS) };
        let (ids, p) = w[2 * BLOCK..].split_at((BLOCK - 1) * ALTS);
        let alts = (0..n).map(|i| std::array::from_fn(|r| (ids[i * ALTS + r], f32::from_bits(p[i * ALTS + r])))).collect();
        Ok(Draft { tokens: w[1..=n].to_vec(), conf: w[BLOCK..BLOCK + n].iter().map(|&b| f32::from_bits(b)).collect(), alts })
    }

    /// Lowers the number of positions (tests of the end of the context).
    #[doc(hidden)]
    pub fn set_max_positions(&mut self, n: usize) {
        self.max_pos = n.min(MAX_POSITIONS);
    }

    /// `launch_draft` without an append, then `read`.
    pub fn draft(&mut self, anchor: u32, rows: usize) -> Result<Draft> {
        self.launch_draft(None, anchor, rows)?;
        self.read()
    }

    /// Eager draft that shows its intermediate tensors (stream idle at every call).
    pub fn draft_probed(&mut self, anchor: u32, rows: usize, probe: Probe) -> Result<Draft> {
        ensure!((2..=BLOCK).contains(&rows), "draft block of {rows} rows");
        self.s.write(rows);
        self.set_step(0, 0, 0, self.s.len, self.s.lo, anchor)?;
        let ctx = ExecutionContext::new(self.stream.clone());
        let stream = self.stream.clone();
        let mut p = |n: &str, t: &Tensor<f32>| -> Result<()> {
            sync(&stream)?;
            probe(n, t)
        };
        self.rec(&ctx).draft(rows, Some(&mut p))?;
        sync(&self.stream)?;
        self.last_rows = rows;
        self.read()
    }

    /// Top-16 unary logits and candidate ids of the last draft's rows (tests).
    pub fn candidates(&self) -> Result<(Vec<f32>, Vec<u32>)> {
        let n = (self.last_rows.max(1) - 1) * TOPK;
        let (mut v, mut c) = (vec![0f32; n], vec![0u32; n]);
        // SAFETY: the device tensors hold 15 * 16 values; drained before return.
        unsafe { memcpy_dtoh_async(v.as_mut_ptr(), dptr(&self.b.unary), n, &self.stream) }.map_err(|e| anyhow!("D2H: {e:?}"))?;
        unsafe { memcpy_dtoh_async(c.as_mut_ptr(), dptr(&self.b.cand), n, &self.stream) }.map_err(|e| anyhow!("D2H: {e:?}"))?;
        sync(&self.stream)?;
        Ok((v, c))
    }

    /// What the selector read for the last draft's rows: top-16 unary logits, candidate ids (`[n, 16]` each) and the
    /// projected hidden states `[n, 256]` (measurement: the pairwise scores can be recomputed on the host).
    #[doc(hidden)]
    pub fn selector_inputs(&self) -> Result<(Vec<f32>, Vec<u32>, Vec<f32>)> {
        let (u, c) = self.candidates()?;
        let mut g = vec![0f32; (self.last_rows.max(1) - 1) * RANK];
        // SAFETY: `b.g` holds 15 * 256 values; drained before return.
        unsafe { memcpy_dtoh_async(g.as_mut_ptr(), dptr(&self.b.g), g.len(), &self.stream) }.map_err(|e| anyhow!("D2H: {e:?}"))?;
        sync(&self.stream)?;
        Ok((u, c, g))
    }

    /// The hidden states the last draft's selector projected: rows `1..` of the block, f16 bits `[n, HIDDEN]`
    /// (measurement and selector fine-tuning).
    #[doc(hidden)]
    pub fn selector_hidden(&self) -> Result<Vec<u16>> {
        let n = (self.last_rows.max(1) - 1) * HIDDEN;
        let mut v = vec![0u16; n];
        // SAFETY: `b.u` holds `BLOCK * HIDDEN` f16, row 0 the anchor's; drained before return.
        unsafe { memcpy_dtoh_async(v.as_mut_ptr(), dptr(&self.b.u) + (HIDDEN * 2) as u64, n, &self.stream) }
            .map_err(|e| anyhow!("D2H: {e:?}"))?;
        sync(&self.stream)?;
        Ok(v)
    }

    /// The selector's predecessor and successor codebooks, f16 bits `[VOCAB, 256]` (measurement).
    #[doc(hidden)]
    pub fn selector_codebooks(&self) -> Result<(Vec<u16>, Vec<u16>)> {
        let read = |t: &Tensor<f16>| -> Result<Vec<u16>> {
            let mut v = vec![0u16; VOCAB * RANK];
            // SAFETY: the codebook holds `VOCAB * RANK` f16; drained before return.
            unsafe { memcpy_dtoh_async(v.as_mut_ptr(), dptr(t), v.len(), &self.stream) }.map_err(|e| anyhow!("D2H: {e:?}"))?;
            sync(&self.stream)?;
            Ok(v)
        };
        Ok((read(&self.w.pred)?, read(&self.w.succ)?))
    }

    /// Context K / V rows of positions `[a, b)`, f16 bits `[5 * 16, b - a, 128]` (tests).
    pub fn context_rows(&self, a: usize, b: usize) -> Result<Vec<u16>> {
        ensure!(a >= self.s.lo && b <= self.s.len && a <= b, "rows {a}..{b} of {}..{}", self.s.lo, self.s.len);
        let mut v = vec![0u16; DRAFT_LAYERS * 2 * KVH * (b - a) * HEAD_DIM];
        for s in self.segments(a, b) {
            // SAFETY: `segments` covers exactly `v`.
            unsafe { memcpy_dtoh_async((v.as_mut_ptr() as *mut u8).add(s.1), s.0, s.2, &self.stream) }.map_err(|e| anyhow!("D2H: {e:?}"))?;
        }
        sync(&self.stream)?;
        Ok(v)
    }

    /// Cuts the context back to `n` committed tokens. Returns the keys still visible (`min(n, 2047)` when nothing of
    /// the window was overwritten).
    pub fn truncate(&mut self, n: usize) -> Result<usize> {
        ensure!(n <= self.s.len, "drafter truncate to {n} of {}", self.s.len);
        self.s.truncate(n);
        Ok(self.s.visible())
    }

    pub fn reset(&mut self) {
        self.s = Span { r: self.s.r, len: 0, lo: 0 };
    }

    /// Drops the captured graphs (required before freeing tap buffers that were passed in).
    pub fn forget_graphs(&mut self) -> Result<()> {
        sync(&self.stream)?;
        self.graphs.clear();
        Ok(())
    }

    /// (device address, packed offset, bytes) of the ring rows of positions `[a, b)` in every plane.
    fn segments(&self, a: usize, b: usize) -> Vec<(u64, usize, usize)> {
        let (r, rb) = (self.s.r, HEAD_DIM * 2);
        let mut v = Vec::new();
        for pl in 0..DRAFT_LAYERS * 2 * KVH {
            let mut p = a;
            while p < b {
                let n = (b - p).min(r - p % r);
                v.push((dptr(&self.b.ring) + ((pl * r + p % r) * rb) as u64, (pl * (b - a) + p - a) * rb, n * rb));
                p += n;
            }
        }
        v
    }

    pub fn snapshot_bytes(&self) -> usize {
        self.s.visible() * DRAFT_LAYERS * 2 * KVH * HEAD_DIM * 2
    }

    /// What [`Drafter::snapshot`] would copy, for a caller with its own host memory: the first key and (device address,
    /// offset, bytes) of each piece, [`Drafter::snapshot_bytes`] in all.
    pub fn context_segments(&self) -> (usize, Vec<(u64, usize, usize)>) {
        let lo = self.s.len - self.s.visible();
        (lo, self.segments(lo, self.s.len))
    }

    /// Takes the position of a context of `len` tokens holding keys from `lo` on, and returns where the caller has to
    /// copy them (laid out as [`Drafter::context_segments`]) before the next launch.
    pub fn load_context(&mut self, len: usize, lo: usize) -> Result<Vec<(u64, usize, usize)>> {
        ensure!(lo <= len && len - lo < WINDOW && len <= self.max_pos, "drafter context {lo}..{len}");
        (self.s.len, self.s.lo) = (len, lo);
        Ok(self.segments(lo, len))
    }

    /// Copies the visible context to pinned host memory (20 KiB per key, 40 MiB at most; waits).
    pub fn snapshot(&self) -> Result<DraftSnapshot> {
        let (len, lo, bytes) = (self.s.len, self.s.len - self.s.visible(), self.snapshot_bytes());
        let mut buf = None;
        if bytes > 0 {
            let mut h = PinnedHostBuffer::<u8>::zeroed(self.stream.context(), bytes).map_err(|e| anyhow!("pinned alloc: {e:?}"))?;
            for s in self.segments(lo, len) {
                // SAFETY: inside both allocations; drained below.
                unsafe { memcpy_dtoh_async(h.as_mut_ptr().add(s.1), s.0, s.2, &self.stream) }.map_err(|e| anyhow!("snapshot D2H: {e:?}"))?;
            }
            sync(&self.stream)?;
            buf = Some(h);
        }
        Ok(DraftSnapshot { len, lo, buf, bytes })
    }

    /// Returns to the snapshot's context (waits).
    pub fn restore(&mut self, s: &DraftSnapshot) -> Result<()> {
        if let Some(h) = &s.buf {
            let segs = self.segments(s.lo, s.len);
            if segs.iter().map(|x| x.2).sum::<usize>() != s.bytes {
                bail!("drafter snapshot of {} bytes does not fit this ring", s.bytes);
            }
            for g in segs {
                // SAFETY: inside both allocations; drained below.
                unsafe { memcpy_htod_async(g.0, h.as_ptr().add(g.1), g.2, &self.stream) }.map_err(|e| anyhow!("restore H2D: {e:?}"))?;
            }
            sync(&self.stream)?;
        }
        (self.s.len, self.s.lo) = (s.len, s.lo);
        Ok(())
    }

    /// Captures the graph of a round that appends from `taps` and drafts `rows` rows, so the first round does not pay
    /// for it.
    pub fn warm(&mut self, taps: [&Tensor<f32>; DRAFT_LAYERS], rows: usize) -> Result<()> {
        ensure!(self.s.len == 0, "warm the drafter before its first use");
        self.launch_draft(Some(TapRows { taps, row0: 0, n: 1 }), BOS, rows)?;
        self.read()?;
        self.reset();
        Ok(())
    }
}

/// Device bytes a drafter in `dir` takes ([`Drafter::bytes`]), for planning before it is loaded: its weights are on the
/// device as they are in the file; 64 MiB cover the fixed buffers and alignment.
pub fn plan_bytes(dir: &Path, ring: usize) -> Result<usize> {
    let mut files = 0;
    for f in std::fs::read_dir(dir).with_context(|| dir.display().to_string())? {
        let p = f?.path();
        if p.extension().is_some_and(|e| e == "safetensors") {
            files += std::fs::metadata(&p)?.len() as usize;
        }
    }
    ensure!(files > 0, "no safetensors in {}", dir.display());
    Ok(files + Drafter::ring_bytes(ring) + (64 << 20))
}

/// Drafter directory next to the target's (`<target>_assistant`), or `$GROUT_GLIMMER_DRAFT_DIR`.
pub fn default_dir(target: &Path) -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("GROUT_GLIMMER_DRAFT_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(d)).filter(|d| d.join("config.json").is_file());
    }
    let name = target.file_name()?.to_str()?;
    let dirs = [format!("{name}_assistant"), format!("{name}-assistant")];
    dirs.iter().map(|d| target.with_file_name(d)).find(|d| d.join("config.json").is_file())
}

/// Device copy helper for callers that keep tap rows themselves: rows `[src0, src0 + n)` of `src` to `dst0 ..` of `dst`
/// (both `[.., 6656]` f32), asynchronous.
pub fn copy_tap_rows(stream: &Arc<Stream>, dst: &Tensor<f32>, dst0: usize, src: &Tensor<f32>, src0: usize, n: usize) -> Result<()> {
    let rows = |t: &Tensor<f32>| t.shape()[0] as usize;
    ensure!(dst0 + n <= rows(dst) && src0 + n <= rows(src) && dst.shape()[1] == src.shape()[1], "tap copy of {n} rows");
    let rb = HIDDEN * 4;
    // SAFETY: ranges checked; the tensors outlive the stream's work by the callers' contract.
    unsafe { memcpy_dtod_async::<u8>(dptr(dst) + (dst0 * rb) as u64, dptr(src) + (src0 * rb) as u64, n * rb, stream) }.map_err(|e| anyhow!("tap D2D: {e:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_tracks_what_the_ring_holds() {
        let mut s = Span { r: 2112, len: 0, lo: 0 };
        s.append(16);
        s.write(16);
        assert_eq!((s.len, s.lo, s.visible()), (16, 0, 16));
        for _ in 0..200 {
            s.append(16);
            s.write(16);
        }
        // 3216 committed, block rows up to 3232: everything below 3232 - 2112 is gone.
        assert_eq!((s.len, s.lo, s.visible()), (3216, 1120, 2047));
        s.truncate(3200);
        assert_eq!(s.visible(), 2047);
        s.truncate(2000);
        assert_eq!((s.lo, s.visible()), (1120, 880));
        s.truncate(500);
        assert_eq!((s.lo, s.visible()), (500, 0));
        s.append(3);
        assert_eq!((s.lo, s.visible()), (500, 3));
        s.skip(1000);
        assert_eq!((s.len, s.lo, s.visible()), (1503, 1503, 0));
    }

    #[test]
    fn ring_holds_the_window_at_every_length() {
        for r in [2112usize, DEFAULT_RING] {
            let mut s = Span { r, len: 0, lo: 0 };
            for i in 0..1000 {
                s.append(i % 16 + 1);
                s.write(BLOCK);
                assert_eq!(s.visible(), s.len.min(WINDOW - 1));
            }
        }
    }

    /// Prompts of several lengths in chunks, replies in rounds, then every cut the target can take without a snapshot:
    /// the drafter sees the whole window (the rule of `append_impl`, rows actually computed).
    #[test]
    fn ring_follows_every_cut_the_target_takes() {
        use crate::glimmer::kv::{KvConfig, KvState};
        for chunk in [256usize, 1024, 2048, 4096, 8192] {
            let cfg = KvConfig::glimmer(131_072, chunk);
            for (prompt, reply) in [(3000, 5000), (8000, 0), (8000, 100), (30_000, 7), (9000, 9000), (100, 2000)] {
                let mut kv = KvState::new(&cfg);
                let mut s = Span { r: ring_for(cfg.ring_rows()), len: 0, lo: 0 };
                while kv.len() < prompt + reply {
                    let t = if kv.len() < prompt { (prompt - kv.len()).min(chunk) } else { BLOCK };
                    kv.begin(t).unwrap();
                    let n = if kv.len() < prompt { t } else { (prompt + reply - kv.len()).min(5) };
                    kv.commit(n).unwrap();
                    let rest = prompt.saturating_sub(kv.len());
                    let drop = s.unneeded(n, rest);
                    s.skip(drop);
                    s.append(n - drop);
                    if rest == 0 {
                        s.write(BLOCK);
                    }
                }
                let len = kv.len();
                for cut in (1..=len).filter(|&c| kv.can_truncate(c)) {
                    let mut x = Span { ..s };
                    x.truncate(cut);
                    assert_eq!(x.visible(), cut.min(WINDOW - 1), "chunk {chunk}, {prompt} + {reply} cut to {cut}");
                }
            }
        }
    }
}
