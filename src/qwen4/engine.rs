//! `Qwen4Engine`: the Qwen4 forward pass, caches and generation loop
//! (single sequence, eager, host sampling; PLAN §1 "basic"). Owner: lead.
//!
//! Forward pass (RESEARCH §5.2), one chunk of `t <= t_max` tokens at
//! positions `pos0..pos0 + t`:
//! ```text
//! X = repeat(embed[ids], 4)                       embed_rows        (lead)
//! for l in 0..40:
//!     if l == 1: X = X + PLE(X, engram rows)      ple::ple_block    (D)
//!     m, inj = HC_pre(X, attn_hc[l])              hc::hc_pre        (D)
//!     y = GDN(m) if l % 4 != 3 else QSA(m)        gdn (A) / qsa (B)
//!     X = X + inj ⊗ y                             hc::hc_inject     (D)
//!     m, inj = HC_pre(X, mlp_hc[l]); y = MoE(m)   hc (D), moe (C)
//!     X = X + inj ⊗ y                             hc::hc_inject     (D)
//! out = HC_final(X[last])                         hc::hc_pre, inj None
//! logits = lm_head(out)                           dense::linear_q8  (E)
//! ```
//! `X` ping-pongs between `b.x[0]` and `b.x[1]` (every op that changes it
//! reads one and writes the other). The engram bytes are gathered on the
//! host (`engram`, E) and copied up before the chunk runs. Logits are only
//! computed for the chunk's last row (`feed_all_logits`: every row, through
//! a vocab-sliced lm_head); sampling is on the host.
//!
//! [`Probe`] runs a partial forward (layers `0..n`, block outputs optionally
//! replaced, X read back after every half) for layerwise checks against the
//! reference dumps.

use crate::tok::{Tokenizer, TokenizerExt};
use super::config::{EOS_TOKEN, HC, HIDDEN, IDX_PROJ_ROWS, LAYERS, PLE_LAYER, Qwen4Config, RESID, ROUTER_ROWS, VOCAB};
use super::dense::{self, DEQUANT_ELEMS, linear_f16, linear_q8, linear_q8_slice};
use super::engram::{EngramStore, TOKEN_BYTES};
use super::gdn::ring::gdn_core_ring;
use super::gdn::{GdnScratch, GdnState, gdn_block, gdn_core};
use super::hc::{HcScratch, hc_inject, hc_inject_norm, hc_pre, hc_pre_normed};
use super::moe::{MoeScratch, moe_block, moe_block_hooked};
use super::ple::{PleScratch, PleState, ple_block, ple_block_ring};
use super::qsa::{QsaCache, QsaFormat, QsaNorms, QsaScratch, Selection, qsa_block, qsa_core, qsa_core_ring};
use super::verify;
use super::sample::{self, Sampler, VOCAB_PAD};
use super::simt::{self, SimtScratch};
use super::weights::{self, Mixer, ModelWeights};
use super::{Alloc, D, Q8Weight, StepBuf, StepParams, dptr, nbytes, rows_view};
use crate::inkling::engine::{RawGraph, SamplingParams};
use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Event, PinnedHostBuffer, Stream, memcpy_dtoh_async, memcpy_htod_async};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Default prefill chunk (rows of every activation buffer).
#[path = "engine_mtp.rs"]
mod engine_mtp;
pub use engine_mtp::{LoadOpts, MtpMode};
#[path = "engine_verify.rs"]
mod engine_verify;
pub use engine_verify::VerifyTiming;
#[path = "engine_spec.rs"]
mod engine_spec;
pub use engine_spec::SpecStats;
#[path = "engine_snap.rs"]
mod engine_snap;
pub use engine_snap::{PREFIX_MARK_MIN, Prefilled, Resume, SNAPSHOTS_DEFAULT, SnapMark, plan_resume, snapshots_from_env};
#[path = "engine_vision.rs"]
mod engine_vision;
pub use engine_vision::{ImageSpan, VISION_TOKENS_DEFAULT, expand_image_pads, pad_runs};

pub const T_MAX: usize = 2048;
/// `t_max` for [`Qwen4Engine::load`] meaning "from the fit check" (P.6):
/// [`T_BIG`] when an explicit `max_seq` fits at it, else [`T_MAX`] (and
/// `MAX_SEQ_AUTO` always takes `T_MAX`: memory goes to context first).
/// `GROUT_QWEN4_AUTO_CHUNK=0`: always `T_MAX`.
pub const T_AUTO: usize = usize::MAX;
/// The larger prefill chunk: +3-4% prefill throughput at 16K / 32K deep
/// (RTX 5090) for ~0.96 GiB more scratch.
pub const T_BIG: usize = 4096;
/// Default context (PLAN §1: 32K default, verified to 64K).
pub const MAX_SEQ: usize = 32_768;
/// `max_seq` for [`Qwen4Engine::load`] meaning "the largest multiple of
/// `AUTO_STEP` that fits" next to the reserve (`--max-seq-len auto`), up to
/// `max_position_embeddings` or `GROUT_QWEN4_AUTO_CAP`.
pub const MAX_SEQ_AUTO: usize = 0;
const AUTO_STEP: usize = 1024;

/// `auto`'s upper bound: `max_position_embeddings` (1M), or
/// `GROUT_QWEN4_AUTO_CAP` if set and lower. The interim 262144 cap was lifted
/// after the 512K needle test (TODO.md, checkpoint N).
fn auto_cap(cfg: &Qwen4Config) -> usize {
    let env = std::env::var("GROUT_QWEN4_AUTO_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    cfg.text.max_position_embeddings.min(env).max(AUTO_STEP)
}
/// `MtpMode::Auto` with `--max-seq-len auto` drops the MTP layer when the
/// largest context that fits with it is shorter than this.
const MTP_AUTO_MIN: usize = MAX_SEQ;
/// Smallest prefill chunk the fit check steps down to.
const T_MIN: usize = 512;

/// `--max-seq-len` values: a token count or `auto` (`MAX_SEQ_AUTO`).
pub fn parse_max_seq(s: &str) -> std::result::Result<usize, String> {
    match s {
        "auto" => Ok(MAX_SEQ_AUTO),
        _ => match s.parse::<usize>() {
            Ok(0) => Err("0 is not a context length (use `auto`)".into()),
            Ok(n) => Ok(n),
            Err(e) => Err(format!("{s:?}: {e} (expected a token count or `auto`)")),
        },
    }
}
/// Device memory kept free after every engine buffer: cuBLAS workspaces,
/// cuTile modules, driver slack. `GROUT_QWEN4_RESERVE_MB` overrides.
/// Measured (`GROUT_MEMLOG=1`, max_seq 131072, chunk 2048): everything
/// allocated after the buffers is 278 MiB (warmup 130, then +148 on the
/// first long prefill: cuBLAS at large shapes; nothing more over a 106K
/// prefill + 4K decode or sampled requests; no transients in 10 Hz
/// nvidia-smi); `feed_all_logits` adds 64 MiB. Reserve = 278 + 128.
/// Re-measured 2026-12-06 after graphs / PDL / MTP / WY (server, 32K,
/// nvfp4 + fp8): warmup grows +578 MiB (114 prewarmed kernels' modules,
/// decode-graph instantiation); a 416 MiB reserve OOMed in warmup at the
/// `auto` pick. Reserve = 578 + 148 (first long prefill) + 106.
const RESERVE_MB: usize = 832;

#[cutile::module]
pub mod qwen4_engine_kernels {
    use cutile::core::*;

    /// `x[t, s * nc + c] = f32(table[ids[t], c])` (CH-wide column chunk `c`)
    /// for each of the 4 residual streams `s`. Grid: (T, nc = 2048 / CH).
    #[cutile::entry(print_ir = false)]
    unsafe fn embed_rows<const CH: i32>(
        x: &Tensor<f32, { [-1, -1] }>,
        ids: &Tensor<i32, { [-1] }>,
        table: &Tensor<f16, { [-1, -1] }>,
        nc: i32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { x.set_token(gtok); ids.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1;
        let id_t: Tile<i32, { [1] }> = ids.partition(const_shape![1]).load([t]);
        let tok: i32 = tile_to_scalar(id_t.reshape(const_shape![]));
        let v16: Tile<f16, { [1, CH] }> = table.partition(const_shape![1, CH]).load([tok, c]);
        let v: Tile<f32, { [1, CH] }> = convert_tile(v16);
        let mut op = unsafe { x.partition_full_mut(const_shape![1, CH]) };
        for s in 0i32..4i32 {
            op.store(v, [t, s * nc + c]);
        }
    }

    /// f16-weight GEMV for one row (decode `linear_f16`): `out[0, r] =
    /// Σ_k w[r, k] · x[0, k]`, f32 products and accumulation (BK-wide
    /// partial sums, reduced at the end). `w` `[>= rows, K]` (rows a
    /// multiple of BR), K a multiple of BK. Grid: (rows / BR,).
    #[cutile::entry(print_ir = false)]
    unsafe fn gemv_f16<const BR: i32, const BK: i32, const LAT: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<f16, { [-1, -1] }>,
        k_tiles: i32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(gtok); x.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let wp = w.partition(const_shape![BR, BK]);
        let xp = x.partition(const_shape![1, BK]);
        let mut acc: Tile<f32, { [BR, BK] }> = constant(0.0f32, const_shape![BR, BK]);
        for kk in 0i32..k_tiles {
            let w16: Tile<f16, { [BR, BK] }> = wp.load_pipelined::<LAT>([pid.0, kk]);
            let wv: Tile<f32, { [BR, BK] }> = convert_tile(w16);
            let x16: Tile<f16, { [1, BK] }> = xp.load([0i32, kk]);
            let xv: Tile<f32, { [1, BK] }> = convert_tile(x16);
            acc = acc + wv * xv.broadcast(const_shape![BR, BK]);
        }
        let y: Tile<f32, { [BR] }> = reduce_sum(acc, 1i32);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BR]) };
        op.store(y.reshape(const_shape![1, BR]), [0i32, pid.0]);
    }

    /// End of the decode graph: advances `StepParams` past the step on the
    /// device (`pos0 += t`, `count += t`, `parity ^= 1`, `token = ids[0]`,
    /// the token `sample_final` just chose). One CTA; every stored word is
    /// computed from the loaded tile (data-dependent, so loads precede the
    /// store).
    #[cutile::entry(print_ir = false)]
    unsafe fn step_advance(step: &Tensor<i32, { [-1] }>, ids: &Tensor<i32, { [-1] }>) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { step.set_token(gtok); ids.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let w: Tile<i32, { [32] }> = step.partition(const_shape![32]).load([0i32]);
        let p0: Tile<i32, { [1] }> = step.partition(const_shape![1]).load([0i32]);
        let pos0: i32 = tile_to_scalar(p0.reshape(const_shape![]));
        let t1: Tile<i32, { [1] }> = step.partition(const_shape![1]).load([1i32]);
        let t: i32 = tile_to_scalar(t1.reshape(const_shape![]));
        let pa: Tile<i32, { [1] }> = step.partition(const_shape![1]).load([3i32]);
        let parity: i32 = tile_to_scalar(pa.reshape(const_shape![]));
        let tk: Tile<i32, { [1] }> = ids.partition(const_shape![1]).load([0i32]);
        let tok: i32 = tile_to_scalar(tk.reshape(const_shape![]));
        let lane: Tile<i32, { [32] }> = iota(const_shape![32]);
        let c0: Tile<i32, { [32] }> = constant(0i32, const_shape![32]);
        let v0: Tile<i32, { [32] }> = broadcast_scalar(pos0 + t, const_shape![32]);
        let w: Tile<i32, { [32] }> = select(eq_tile(lane, c0), v0, w);
        let c2: Tile<i32, { [32] }> = constant(2i32, const_shape![32]);
        let v2: Tile<i32, { [32] }> = broadcast_scalar(pos0 + t + t, const_shape![32]);
        let w: Tile<i32, { [32] }> = select(eq_tile(lane, c2), v2, w);
        let c3: Tile<i32, { [32] }> = constant(3i32, const_shape![32]);
        let v3: Tile<i32, { [32] }> = broadcast_scalar(1i32 - parity, const_shape![32]);
        let w: Tile<i32, { [32] }> = select(eq_tile(lane, c3), v3, w);
        let c9: Tile<i32, { [32] }> = constant(9i32, const_shape![32]);
        let v9: Tile<i32, { [32] }> = broadcast_scalar(tok, const_shape![32]);
        let w: Tile<i32, { [32] }> = select(eq_tile(lane, c9), v9, w);
        let mut op = unsafe { step.partition_full_mut(const_shape![32]) };
        op.store(w, [0i32]);
    }
}

/// `step_advance` (one CTA): `StepParams` past a decode step on the device.
pub fn step_advance(ctx: &ExecutionContext, step: &Tensor<i32>, ids: &Tensor<i32>) -> Result<()> {
    unsafe { q4pdl!(qwen4_engine_kernels::step_advance(step, ids).grid((1, 1, 1))).execute(ctx) }
        .map_err(|e| anyhow!("kernel `step_advance` failed: {e:?}"))?;
    Ok(())
}


/// `out[0, :rows] = w[:rows] · x[0]` (f16 weight, f32 out) with
/// `gemv_f16`; `rows` a multiple of 8, K a multiple of 256. Owner: lead
/// (N.1.4: cuBLAS out of decode).
pub fn gemv_f16(ctx: &ExecutionContext, w: &Tensor<f16>, rows: usize, x: &Tensor<f16>, out: &Tensor<f32>) -> Result<()> {
    let k = w.shape()[1] as usize;
    ensure!(rows % 8 == 0 && k % GEMV_F16_BK == 0, "gemv_f16: {rows} x {k}");
    let br = match rows {
        0..=1023 => 8,
        1024..=4095 => 16,
        _ => 32,
    };
    let br = if rows % br == 0 { br } else { 8 };
    unsafe {
        q4pdl!(qwen4_engine_kernels::gemv_f16(out, x, w, (k / GEMV_F16_BK) as i32)
            .generics(vec![br.to_string(), GEMV_F16_BK.to_string(), "2".to_string()])
            .grid(((rows / br) as u32, 1, 1)))
            .execute(ctx)
    }
    .map_err(|e| anyhow!("kernel `gemv_f16` failed: {e:?}"))?;
    Ok(())
}

/// K step of `gemv_f16`.
const GEMV_F16_BK: usize = 256;

/// Column chunk of `embed_rows` (8 CTAs per token).
const EMBED_CH: usize = 256;

/// Rows per lm_head pass of [`Qwen4Engine::feed_all_logits`] (one
/// `[FEED_ROWS, VOCAB]` f32 device + pinned host buffer, ~64 MB each).
const FEED_ROWS: usize = 64;
/// Vocab rows per lm_head slice: the largest that fits the dense dequant
/// scratch (12,352; 21 slices).
const VOCAB_SLICE: usize = DEQUANT_ELEMS / HIDDEN;

/// Which half of a layer a [`Probe`] callback is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Half {
    /// HC pre → GDN / QSA (after the PLE at layer 1) → inject.
    Attn,
    /// HC pre → MoE → inject.
    Mlp,
}

/// Hooks for a partial forward ([`Qwen4Engine::feed_probe`]): layerwise
/// checks against reference dumps, numerics studies. Host syncs per half.
pub struct Probe<'a> {
    /// Layers to run (`0..layers`). Below `LAYERS` the final mixer and
    /// lm_head are skipped (the logits are stale afterwards).
    pub layers: usize,
    /// `(layer, half, pos0, t)`, called after the half's HC mixer: `Some(y)`
    /// (`t * HIDDEN` f32, rows `pos0..pos0 + t`) replaces the block's output
    /// and the block does not run (its state does not advance).
    pub y_override: &'a mut dyn FnMut(usize, Half, usize, usize) -> Result<Option<Vec<f32>>>,
    /// `(site, pos0, x)` with X (`t * RESID` f32): `None` after the
    /// embedding, `Some((l, half))` after each half.
    pub on_x: &'a mut dyn FnMut(Option<(usize, Half)>, usize, &[f32]) -> Result<()>,
    /// `(layer, pos0, t, logits)`, called between the MoE router GEMM and the
    /// top-8 routing with the router logits (`t * ROUTER_ROWS` f32, rows
    /// `pos0..pos0 + t`; columns 0..256 routed, 256 the shared-expert gate).
    /// Returning `true` uploads the (edited) logits back: routing-flip counts
    /// and forced routing (`NUMERICS.md`).
    pub router: Option<&'a mut dyn FnMut(usize, usize, usize, &mut [f32]) -> Result<bool>>,
}

/// Engine-owned activations (lead).
struct Buffers {
    /// Residual ping-pong `[t_max, RESID]` f32.
    x: [D<f32>; 2],
    /// Block input `[t_max, HIDDEN]` f16.
    m: D<f16>,
    /// Block output `[t_max, HIDDEN]` f32.
    y: D<f32>,
    /// Per-stream inject weights `[t_max, HC]` f32.
    inj: D<f32>,
    /// Chunk token ids `[t_max]` i32.
    ids: D<i32>,
    /// Engram FP8 rows of the chunk `[t_max, TOKEN_BYTES]` u8.
    emb_fp8: D<u8>,
    /// Logits of the chunk's last row `[1, VOCAB]` f32: a view of the
    /// first `VOCAB` entries of `logits_pad`.
    logits: D<f32>,
    /// `[VOCAB_PAD]` f32 (whole `sample_cands` blocks; the tail stays 0 and
    /// is masked).
    logits_pad: D<f32>,
}

impl Buffers {
    fn new(stream: &Arc<Stream>, t_max: usize) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let logits_pad: D<f32> = a.zeros(&[VOCAB_PAD])?;
        // SAFETY: a view of `logits_pad`'s first VOCAB values; both live in
        // `Buffers`, so the view never outlives the allocation.
        let logits = Arc::new(unsafe {
            Tensor::borrow_raw_parts(dptr(&logits_pad), logits_pad.context().clone(), vec![1, VOCAB as i32], vec![VOCAB as i32, 1])
        });
        let b = Self {
            x: a.pair(&[t_max, RESID])?,
            m: a.zeros(&[t_max, HIDDEN])?,
            y: a.zeros(&[t_max, HIDDEN])?,
            inj: a.zeros(&[t_max, HC])?,
            ids: a.zeros(&[t_max])?,
            emb_fp8: a.zeros(&[t_max, TOKEN_BYTES])?,
            logits,
            logits_pad,
        };
        debug_assert_eq!(a.bytes, Self::bytes(t_max));
        Ok(b)
    }

    fn bytes(t_max: usize) -> usize {
        nbytes::<f32>(t_max * (2 * RESID + HIDDEN + HC) + VOCAB_PAD)
            + nbytes::<f16>(t_max * HIDDEN)
            + nbytes::<i32>(t_max)
            + t_max * TOKEN_BYTES
    }
}

/// Per-call scratch of each workstream, shared across layers.
struct Scratch {
    hc: HcScratch,
    gdn: GdnScratch,
    qsa: QsaScratch,
    moe: MoeScratch,
    ple: PleScratch,
    simt: SimtScratch,
}

impl Scratch {
    fn bytes(t_max: usize, max_seq: usize) -> usize {
        HcScratch::bytes(t_max, max_seq)
            + GdnScratch::bytes(t_max, max_seq)
            + QsaScratch::bytes(t_max, max_seq)
            + MoeScratch::bytes(t_max, max_seq)
            + PleScratch::bytes(t_max, max_seq)
            + SimtScratch::bytes()
            + dense::scratch_bytes()
    }
}

/// Page-locked staging for the per-chunk copies.
struct Host {
    ids: PinnedHostBuffer<i32>,
    emb: PinnedHostBuffer<u8>,
    /// The next chunk's engram rows, gathered while the GPU runs this one
    /// (`feed`; swapped with `emb`, see `staged`).
    emb_next: PinnedHostBuffer<u8>,
    logits: PinnedHostBuffer<f32>,
}

/// A `*mut u8` staging slice handed to the prefetch thread (the pinned
/// buffer outlives the scoped thread; nothing else touches it meanwhile).
struct SendSlice(*mut u8, usize);
unsafe impl Send for SendSlice {}

/// Whether `feed` gathers chunk N + 1's engram rows on a host thread while
/// the GPU runs chunk N (PLAN_NEXT §P.5; `GROUT_QWEN4_ENGRAM_PIPE=0`: off).
fn engram_pipe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GROUT_QWEN4_ENGRAM_PIPE").map_or(true, |v| v != "0"))
}

/// T = 1 decode as two CUDA graphs per state parity (PLAN_NEXT §N.1.3):
/// `g0` = embedding + layer 0 (GDN, no engram input), `g1` = PLE + layers
/// 1..40 + final mixer + lm_head + device sampling + `step_advance`. The
/// host gathers the engram row (it needs the token) while `g0` runs; `g0`
/// for the next token is enqueued right after `g1`, reading the sampled id
/// from `ids[0]` on the device (speculative: it only writes `cur ^ 1`
/// state halves and activations, so a different fed token just reruns it).
struct DecodeGraphs {
    g0: [RawGraph; 2],
    g1: [RawGraph; 2],
    /// Recorded after each `g1`: the token and logits are ready, and the
    /// host staging (ids, engram) copied before it can be rewritten.
    done: Event,
}

#[derive(Default)]
struct GraphState {
    /// `GROUT_QWEN4_GRAPHS=0` / `set_graphs(false)`: eager decode.
    off: bool,
    /// The device `StepParams` hold `chunk(pos, 1)` for this `pos` (set by
    /// `step_advance` or an upload; eager chunks clear it).
    dev_pos: Option<usize>,
    /// `g0` for position `pos` already ran on the device-sampled id.
    spec_g0: Option<usize>,
    /// A `g1` was launched and `done` not waited on yet.
    inflight: bool,
    /// The last `g1` sampled a token `next_token` has not returned yet.
    tok_pending: bool,
}

/// Prefill timing accumulated by every eager chunk (`forward_chunk`), for
/// benchmarks: [`Qwen4Engine::chunk_timing`] / [`Qwen4Engine::reset_chunk_timing`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ChunkTiming {
    pub chunks: usize,
    pub tokens: usize,
    /// Host engram gather (the part the GPU waits for), seconds.
    pub gather_s: f64,
    /// Device time from the inputs' copies to the chunk's last kernel
    /// (CUDA events), milliseconds.
    pub gpu_ms: f64,
    /// Wall time of the chunks (gather, launches, sync), seconds.
    pub wall_s: f64,
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4Output {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub prompt_elapsed: Duration,
    pub decode_elapsed: Duration,
    /// Speculative decoding statistics (`generate_spec_streaming`).
    pub spec: Option<SpecStats>,
}

impl Qwen4Output {
    pub fn prompt_tps(&self) -> f64 {
        self.prompt_tokens as f64 / self.prompt_elapsed.as_secs_f64().max(1e-9)
    }

    pub fn decode_tps(&self) -> f64 {
        self.token_ids.len().saturating_sub(1) as f64 / self.decode_elapsed.as_secs_f64().max(1e-9)
    }
}

pub struct Qwen4Engine {
    /// Decode graphs (captured at the first graph step; dropped first).
    graphs: Option<DecodeGraphs>,
    /// The f16 embedding table in page-locked host memory; `w.embed` is a
    /// zero-copy device view of it (PLAN_NEXT K.2). `None`:
    /// `GROUT_QWEN4_EMBED_HOST=0`, the table stays on the GPU. `w.embed`
    /// only borrows it; the engine syncs in `Drop` before fields drop.
    #[allow(dead_code)]
    embed_host: Option<PinnedHostBuffer<f16>>,
    /// Graph-mode bookkeeping (`graph_step`).
    gs: GraphState,
    /// The MTP draft layer (`--mtp`; `engine_mtp.rs`).
    mtp: Option<engine_mtp::MtpState>,
    /// Speculative decoding state (rings, verify buffers, policy; with the
    /// MTP layer; `engine_spec.rs`).
    spec: Option<engine_spec::Spec>,
    cfg: Qwen4Config,
    model_dir: PathBuf,
    tokenizer: Tokenizer,
    stream: Arc<Stream>,
    w: ModelWeights,
    engram: Arc<EngramStore>,
    b: Buffers,
    sc: Scratch,
    /// Per GDN layer (`cfg.kind_index(l)`), per QSA layer, and the PLE conv.
    gdn: Vec<GdnState>,
    qsa: Vec<QsaCache>,
    ple: PleState,
    /// `StepParams` on the device (written before every eager chunk).
    step: StepBuf,
    /// Device next-token selection (`sample.rs`).
    sampler: Sampler,
    /// Noise key of the device sampler (from `SamplingParams::seed`, else
    /// drawn per `set_sampling`).
    seed: u64,
    host: Host,
    t_max: usize,
    max_seq: usize,
    /// Tokens in the caches (positions `0..history.len()`).
    history: Vec<u32>,
    sampling: Option<SamplingParams>,
    presence_penalty: f32,
    /// Distinct tokens generated in the current `generate*` call (presence
    /// penalty).
    generated: HashSet<u32>,
    rng: StdRng,
    /// Verify-block buffers (`engine_verify.rs`), created on first use.
    verify_bufs: Option<engine_verify::VerifyBufs>,
    /// Prefix snapshots (`engine_snap.rs`).
    snap: engine_snap::Snaps,
    /// Image input (`engine_vision.rs`; `LoadOpts::vision_tokens`).
    vision: Option<engine_vision::VisionState>,
    /// Chunk start / end events and the accumulated [`ChunkTiming`].
    timing_ev: [Event; 2],
    timing: ChunkTiming,
    /// `engram_preload`: a token sequence from position 0 and its engram bytes.
    engram_pre: Option<(Vec<u32>, Vec<u8>)>,
    /// `host.emb` already holds the engram rows of these tokens after this
    /// history (prefetched by the previous chunk of a `feed`).
    staged: Option<(Vec<u32>, [u32; 2])>,
    _jit_record: crate::jit_prewarm::RecordOnDrop,
}

impl Qwen4Engine {
    /// Loads the checkpoint and allocates caches for `max_seq` tokens and
    /// chunks of up to `t_max` (rounded up to whole 16-row tiles). Fit
    /// check (PLAN_NEXT K.5): `MAX_SEQ_AUTO` takes the largest multiple of
    /// 1024 that fits at `t_max`; an explicit `max_seq` that does not fit
    /// halves the chunk down to 512, then fails with the numbers. QSA cache
    /// formats from `GROUT_QWEN4_KV` / `GROUT_QWEN4_INDEXER` (default nvfp4 /
    /// fp8).
    pub fn load(model_dir: &Path, max_seq: usize, t_max: usize) -> Result<Self> {
        Self::load_with(model_dir, max_seq, t_max, LoadOpts::from_env()?)
    }

    /// [`Self::load`] with explicit options (QSA cache formats from
    /// `--kv-dtype` / `--indexer-dtype`, MTP draft layer).
    pub fn load_with(model_dir: &Path, max_seq: usize, t_max: usize, opts: LoadOpts) -> Result<Self> {
        let qsa_fmt = opts.qsa;
        crate::model::enable_jit_disk_cache();
        // The tokenizer (13 MB of JSON, ~0.3 s) parses on its own thread,
        // off the CUDA-init -> weight-stream critical path.
        let tok_dir = model_dir.to_path_buf();
        let tokenizer = std::thread::spawn(move || {
            ["tokenizer-compat/tokenizer.json", "tokenizer.json"]
                .iter()
                .map(|f| tok_dir.join(f))
                .find(|p| p.exists())
                .context("no tokenizer-compat/tokenizer.json or tokenizer.json")
                .and_then(|p| crate::tok::load(&p).map_err(|e| anyhow!("{}: {e}", p.display())))
        });
        // Prewarms the kernels the last Qwen4 run of this tree recorded (or
        // the checked-in seed), compiled while the weights load.
        crate::jit_prewarm::start(crate::jit_prewarm::Model::Qwen4);
        ensure!(t_max > 0, "t_max must be positive");
        let auto_t = t_max == T_AUTO;
        let t_max = if auto_t { T_MAX } else { t_max };
        let (asked_seq, asked_t) = (max_seq, t_max.next_multiple_of(16));
        let t_max = asked_t;
        let cfg = Qwen4Config::from_model_dir(model_dir)?;

        let device = Context::new(0).map_err(|e| anyhow!("CUDA init failed: {e:?}"))?;
        let stream = device.new_stream().map_err(|e| anyhow!("stream creation failed: {e:?}"))?;
        let t0 = Instant::now();
        let mut w = weights::load(model_dir, &cfg, &stream)?;
        eprintln!("qwen4: weights loaded in {:.1}s ({:.2} GiB)", t0.elapsed().as_secs_f64(), gib(w.bytes));
        let embed_host = embed_to_host(&stream, &mut w)?;
        let want = opts.mtp;
        let mut mtp_off_why: Option<String> = None;
        let mut mtp_w = match engine_mtp::load_weights(model_dir, &opts, &stream) {
            Ok(w) => w,
            Err(e) if want == MtpMode::Auto => {
                mtp_off_why = Some(format!("the MTP layer did not load: {e:#}"));
                None
            }
            Err(e) => return Err(e),
        };
        let tokenizer = tokenizer.join().map_err(|_| anyhow!("tokenizer thread panicked"))??;
        let engram = Arc::new(EngramStore::open(model_dir, &cfg)?);
        // The vision tower and its activations are allocated before the fit
        // check measures free memory (like the MTP weights); `need_bytes`
        // adds the M-RoPE table.
        let vision = engine_vision::load(model_dir, &stream, opts.vision_tokens)?;

        // Fit check before allocating anything sized by max_seq. The MTP
        // weights are loaded (`free` excludes them); its state (draft cache,
        // rings, verify buffers) is in `need_bytes`. `Auto` keeps the MTP
        // when the asked context fits with it (`auto`: the largest that
        // does, at least `MTP_AUTO_MIN`), else drops it and fits without.
        let reserve = std::env::var("GROUT_QWEN4_RESERVE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(RESERVE_MB) << 20;
        let mut free = crate::inkling::dspark::device_free()? as usize;
        let cap = auto_cap(&cfg);
        let mut opts = LoadOpts { mtp: if mtp_w.is_some() { MtpMode::On } else { MtpMode::Off }, ..opts };
        // P.6: the larger prefill chunk when an explicit context fits at it
        // with everything loaded so far (MTP layer, vision, snapshot staging);
        // otherwise the MTP fallback below runs at the asked chunk as before.
        let big = auto_t
            && max_seq != MAX_SEQ_AUTO
            && std::env::var("GROUT_QWEN4_AUTO_CHUNK").map_or(true, |v| v != "0")
            && need_bytes(&cfg, &opts, max_seq, T_BIG).total() + reserve <= free;
        let t_max = if big { T_BIG } else { t_max };
        let mut fitted = None;
        if let Some(mw) = &mtp_w {
            match fit(&cfg, &opts, max_seq, t_max, cap, free, reserve) {
                Ok((ms, _)) if want == MtpMode::Auto && asked_seq == MAX_SEQ_AUTO && ms < MTP_AUTO_MIN.min(cap) => {
                    mtp_off_why = Some(format!("with it `auto` would fit only {ms} tokens (< {MTP_AUTO_MIN})"));
                }
                Ok(f) => fitted = Some(f),
                Err(e) if want == MtpMode::Auto => {
                    mtp_off_why = Some(format!("{e:#} (the MTP layer holds {:.2} GiB + its state)", gib(mw.bytes)));
                }
                Err(e) => return Err(e.context("with the MTP draft layer (--mtp); --no-mtp decodes plainly")),
            }
        }
        if fitted.is_none() {
            if let Some(mw) = mtp_w.take() {
                // Drop the MTP weights and wait for the device to get the
                // memory back (stream-ordered frees land asynchronously).
                let back = mw.bytes;
                drop(mw);
                for _ in 0..100 {
                    stream.synchronize().map_err(|e| anyhow!("stream sync failed: {e:?}"))?;
                    let now = crate::inkling::dspark::device_free()? as usize;
                    if now + (64 << 20) >= free + back {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                free = crate::inkling::dspark::device_free()? as usize;
            }
            opts.mtp = MtpMode::Off;
            fitted = Some(fit(&cfg, &opts, max_seq, t_max, cap, free, reserve)?);
        }
        match (&mtp_off_why, &mtp_w) {
            (Some(why), _) => eprintln!("qwen4: speculative decoding off: {why}"),
            (None, Some(_)) => eprintln!(
                "qwen4: speculative decoding on (MTP draft layer, {})",
                if want == MtpMode::Auto { "auto: it fits" } else { "--mtp / GROUT_QWEN4_MTP=1" }
            ),
            (None, None) => eprintln!("qwen4: speculative decoding off (--no-mtp / GROUT_QWEN4_MTP=0)"),
        }
        let (max_seq, t_max) = fitted.context("fit")?;
        let need = need_bytes(&cfg, &opts, max_seq, t_max);
        // Whether `GROUT_QWEN4_AUTO_CAP` (not memory) bounded `auto`.
        let capped = asked_seq == MAX_SEQ_AUTO
            && max_seq == cap
            && cap < cfg.text.max_position_embeddings
            && need_bytes(&cfg, &opts, cap + AUTO_STEP, t_max).total() + reserve <= free;
        eprintln!(
            "qwen4: fit: max_seq {max_seq}{}, chunk {t_max}{}: buffers {:.2} GiB (state+KV {:.2}; QSA {qsa_fmt}{}), free {:.2} GiB, reserve {:.2}",
            match (asked_seq == MAX_SEQ_AUTO, capped) {
                (true, true) => format!(" (auto, capped at {cap} by GROUT_QWEN4_AUTO_CAP)"),
                (true, false) if max_seq == cap => format!(" (auto: max_position_embeddings {cap})"),
                (true, false) => " (auto: the largest that fits)".to_string(),
                _ => String::new(),
            },
            if t_max < asked_t { format!(" (stepped down from {asked_t})") } else { String::new() },
            gib(need.total()),
            gib(need.state),
            match &mtp_w {
                Some(m) => format!(
                    "; MTP weights {:.2} (already loaded) + state {:.2} (draft cache {}{}, spec {:.2})",
                    gib(m.bytes),
                    gib(engine_mtp::state_bytes(&opts, max_seq)),
                    opts.mtp_qsa,
                    if opts.hot_vocab { ", hot head" } else { "" },
                    gib(engine_spec::bytes(cfg.num_gdn(), cfg.num_qsa()))
                ),
                None => "; MTP off".to_string(),
            },
            gib(free),
            gib(reserve)
        );

        let b = Buffers::new(&stream, t_max)?;
        let sc = Scratch {
            hc: HcScratch::new(&stream, t_max, max_seq)?,
            gdn: GdnScratch::new(&stream, t_max, max_seq)?,
            qsa: {
                let mut q = QsaScratch::new(&stream, t_max, max_seq)?;
                if vision.is_some() {
                    q.enable_mrope(&stream, max_seq)?;
                }
                q
            },
            moe: MoeScratch::new(&stream, t_max, max_seq)?,
            ple: PleScratch::new(&stream, t_max, max_seq)?,
            simt: SimtScratch::new(&stream)?,
        };
        eprintln!("{}", simt::describe());
        let fl = simt::flags();
        if fl.gemv || fl.moe_gemv || fl.hc || fl.inject || fl.moe {
            simt::preload()?;
        }
        if *super::simt_verify::mode() != super::simt_verify::Mode::NONE {
            eprintln!("{}", super::simt_verify::describe());
            super::simt_verify::preload(&ExecutionContext::new(stream.clone()))?;
        }
        let gdn = (0..cfg.num_gdn()).map(|_| GdnState::new(&stream)).collect::<Result<_>>()?;
        let qsa = (0..cfg.num_qsa()).map(|_| QsaCache::new(&stream, max_seq, qsa_fmt)).collect::<Result<_>>()?;
        let ple = PleState::new(&stream)?;
        let step = StepBuf::new(&stream)?;
        let sampler = Sampler::new(&stream)?;
        let pinned = |e| anyhow!("pinned host alloc failed: {e:?}");
        let ev_err = |e| anyhow!("event creation failed: {e:?}");
        let cu = stream.context();
        let mtp = engine_mtp::new_state(&stream, mtp_w, &w, max_seq, &opts)?;
        let spec = if mtp.is_some() { Some(engine_spec::new_spec(&stream, cfg.num_gdn(), cfg.num_qsa())?) } else { None };
        let snap = engine_snap::Snaps::new(&stream, opts.snapshots, engine_snap::snapshot_bytes(cfg.num_gdn(), cfg.num_qsa(), mtp.is_some()))?;
        let host = Host {
            ids: PinnedHostBuffer::zeroed(cu, t_max).map_err(pinned)?,
            emb: PinnedHostBuffer::zeroed(cu, t_max * TOKEN_BYTES).map_err(pinned)?,
            emb_next: PinnedHostBuffer::zeroed(cu, t_max * TOKEN_BYTES).map_err(pinned)?,
            logits: PinnedHostBuffer::zeroed(cu, VOCAB).map_err(pinned)?,
        };
        let timing_ev = [cu.new_event().map_err(ev_err)?, cu.new_event().map_err(ev_err)?];
        let mut engine = Self {
            embed_host,
            graphs: None,
            gs: GraphState { off: std::env::var("GROUT_QWEN4_GRAPHS").is_ok_and(|v| v == "0"), ..Default::default() },
            mtp,
            spec,
            cfg,
            model_dir: model_dir.to_path_buf(),
            tokenizer,
            stream,
            w,
            engram,
            b,
            sc,
            gdn,
            qsa,
            ple,
            step,
            sampler,
            seed: 0,
            host,
            t_max,
            max_seq,
            history: Vec::new(),
            sampling: None,
            presence_penalty: 0.0,
            generated: HashSet::new(),
            rng: StdRng::from_entropy(),
            verify_bufs: None,
            snap,
            vision,
            timing_ev,
            timing: ChunkTiming::default(),
            engram_pre: None,
            staged: None,
            _jit_record: crate::jit_prewarm::RecordOnDrop::new(),
        };
        engine.sync_sampling_words();
        engine.sync()?;
        Ok(engine)
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.cfg
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Prefill chunk (`t_max`) after the fit check.
    pub fn prefill_chunk(&self) -> usize {
        self.t_max
    }

    /// QSA cache formats (`load_with`).
    pub fn qsa_format(&self) -> QsaFormat {
        self.qsa.first().map(|c| c.fmt).unwrap_or_default()
    }

    /// Tokens currently in the caches.
    pub fn cached_tokens(&self) -> &[u32] {
        &self.history
    }

    pub fn pos(&self) -> usize {
        self.history.len()
    }

    /// `None`: greedy. Reseeds the sampler when `seed` is set.
    pub fn set_sampling(&mut self, sampling: Option<SamplingParams>) {
        if let Some(seed) = sampling.and_then(|s| s.seed) {
            self.rng = StdRng::seed_from_u64(seed);
        }
        self.seed = match sampling.and_then(|s| s.seed) {
            Some(s) => s,
            None => rand::Rng::r#gen(&mut self.rng),
        };
        self.sampling = sampling;
        self.sync_sampling_words();
    }

    /// Mirrors the sampling configuration into the `StepParams` sampling
    /// words (uploaded with the next chunk or `next_token`).
    fn sync_sampling_words(&mut self) {
        sample::set_sampling_words(&mut self.step.host, self.sampling.as_ref(), self.seed, self.presence_penalty);
        // The device words are stale: re-upload before the next graph step,
        // and re-select a token a graph already sampled with the old ones.
        self.gs.dev_pos = None;
        self.gs.spec_g0 = None;
        self.gs.tok_pending = false;
    }

    /// Decode graphs on or off (`GROUT_QWEN4_GRAPHS=0` sets the default
    /// off). Off: every chunk runs eagerly.
    pub fn set_graphs(&mut self, on: bool) -> Result<()> {
        self.leave_graph_mode()?;
        self.gs.off = !on;
        Ok(())
    }

    /// Whether `next_token` selects on the device (greedy, or the
    /// sampling parameters `sample::device_ok` accepts; else the host
    /// sampler over the full logits). `GROUT_QWEN4_DEVICE_SAMPLE=0` forces
    /// the host.
    pub fn device_sampling(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("GROUT_QWEN4_DEVICE_SAMPLE").map_or(true, |v| v != "0"))
            && sample::device_ok(self.sampling.as_ref())
    }

    /// Subtracted from the logit of every token already generated in this
    /// call (OpenAI `presence_penalty`; Qwen non-thinking default 1.5).
    pub fn set_presence_penalty(&mut self, p: f32) {
        self.presence_penalty = p;
        self.sync_sampling_words();
    }

    /// Starts a new reply for the presence penalty, for callers that drive
    /// `feed` / `next_token` themselves (the server's resuming decode loop).
    pub fn clear_generated(&mut self) {
        self.generated.clear();
        // Stream-ordered before any later sampling launch.
        if let Err(e) = self.sampler.clear_presence(&self.stream) {
            eprintln!("qwen4: presence map clear failed: {e:#}");
        }
    }

    /// Empties every cache and recurrent state.
    pub fn reset(&mut self) -> Result<()> {
        self.leave_graph_mode()?;
        self.ring_reset()?;
        for s in &mut self.gdn {
            s.reset(&self.stream)?;
        }
        self.qsa.iter_mut().for_each(QsaCache::reset);
        self.ple.reset(&self.stream)?;
        self.mtp_reset();
        self.vision_reset();
        self.history.clear();
        self.snap.drop_after(0);
        self.sync()
    }

    /// Encodes text without a chat template (control tokens in `text` are
    /// matched as special tokens; the server's encoder is workstream G's).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.tokenizer.encode_ids(text, false).map_err(|e| anyhow!("tokenize failed: {e}"))?;
        Ok(enc)
    }

    /// A single user turn with the generation prompt (compat template,
    /// RESEARCH §7), for the CLI.
    pub fn render_prompt(&self, prompt: &str, effort: &str) -> String {
        let open = if effort == "off" { "<think></think>" } else { "<think>" };
        format!(
            "<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{open}"
        )
    }

    /// Runs `tokens` (any length, in `t_max` chunks) through the model.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<()> {
        ensure!(!tokens.is_empty(), "feed needs at least one token");
        ensure!(
            self.pos() + tokens.len() <= self.max_seq,
            "context overflow: {} + {} > max_seq {}",
            self.pos(),
            tokens.len(),
            self.max_seq
        );
        if tokens.len() == 1 && !self.gs.off && !(self.vision.is_some() && tokens[0] == super::vision::IMAGE_PAD) {
            return self.graph_step(tokens[0]);
        }
        let chunks: Vec<&[u32]> = tokens.chunks(self.t_max).collect();
        for (i, chunk) in chunks.iter().enumerate() {
            let next = chunks.get(i + 1).filter(|_| engram_pipe()).copied();
            self.forward_chunk_next(chunk, None, next)?;
        }
        Ok(())
    }

    /// Prefill timing of the eager chunks since the last reset.
    pub fn chunk_timing(&self) -> ChunkTiming {
        self.timing
    }

    pub fn reset_chunk_timing(&mut self) {
        self.timing = ChunkTiming::default();
    }

    /// Benchmarks: gathers the engram bytes of the sequence `tokens` (from
    /// position 0) into host memory once; later chunks whose tokens and
    /// two-token history match it at their position copy from there instead
    /// of reading the mmap'd table (2 KiB per token, but a cold row costs a
    /// 4 KiB page: 64K tokens touch ~4 GiB of page cache). `&[]` drops it.
    pub fn engram_preload(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            self.engram_pre = None;
            return;
        }
        let mut bytes = vec![0u8; tokens.len() * TOKEN_BYTES];
        self.engram.gather(tokens, [EOS_TOKEN; 2], &mut bytes);
        self.engram_pre = Some((tokens.to_vec(), bytes));
    }

    /// Feeds `tokens` and returns the last token's logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.feed(tokens)?;
        self.logits()
    }

    /// One decode step; returns the logits after `token`.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.feed(&[token])?;
        self.logits()
    }

    /// Logits of the last fed token.
    pub fn logits(&mut self) -> Result<Vec<f32>> {
        Ok(self.fetch_logits()?.to_vec())
    }

    /// Picks the next token from the last fed token's logits: presence
    /// penalty on the tokens generated so far in this call, then argmax, or
    /// Inkling's host `pick` (temperature, top-k, top-p, min-p) when
    /// sampling.
    pub fn next_token(&mut self) -> Result<u32> {
        if std::mem::take(&mut self.gs.tok_pending) {
            self.wait_graph()?;
            if self.device_sampling() {
                let tok = self.sampler.token();
                self.generated.insert(tok);
                return Ok(tok);
            }
        }
        if self.device_sampling() {
            ensure!(!self.history.is_empty(), "no logits before the first token");
            // The host mirror describes the last chunk (its `count` keys the
            // noise); it overwrites a graph's advanced words, and the sample
            // replaces `ids[0]` under a speculative `g0`.
            self.step.upload(&self.stream)?;
            self.gs.dev_pos = None;
            self.gs.spec_g0 = None;
            let ctx = ExecutionContext::new(self.stream.clone());
            let ran = self.sampler.launch(&ctx, &self.b.logits_pad, &self.step.dev, &self.b.ids);
            let synced = self.sync();
            drop(ctx);
            ran?;
            synced?;
            let tok = self.sampler.token();
            self.generated.insert(tok);
            return Ok(tok);
        }
        self.fetch_logits()?;
        let logits = self.host.logits.as_mut_slice();
        if self.presence_penalty != 0.0 {
            for &id in &self.generated {
                logits[id as usize] -= self.presence_penalty;
            }
        }
        let tok = match self.sampling {
            None => crate::inkling::engine::argmax(logits) as u32,
            Some(sp) => crate::inkling::engine::pick(sp, logits, &mut self.rng),
        };
        self.generated.insert(tok);
        Ok(tok)
    }

    /// One decode step: feeds `token` and picks the next token (presence
    /// penalty, greedy or sampling as `next_token`). Equivalent to
    /// `feed(&[token])` then `next_token()`.
    pub fn decode(&mut self, token: u32) -> Result<u32> {
        self.feed(&[token])?;
        self.next_token()
    }

    /// Prefills `ids` from an empty cache, then decodes up to `max_new`
    /// tokens, calling `on_token` with each (return `false` to stop). Stops
    /// after a stop id (`generation_config.json` eos ids).
    pub fn generate_ids_streaming(
        &mut self,
        ids: &[u32],
        max_new: usize,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<Qwen4Output> {
        // Append-only resume (keep the caches when `ids` extends
        // `history`) is Phase 3 (lead).
        self.reset()?;
        self.clear_generated();
        let t0 = Instant::now();
        self.feed(ids)?;
        let prompt_elapsed = t0.elapsed();
        let t1 = Instant::now();
        let mut out = Vec::new();
        while out.len() < max_new {
            let tok = self.next_token()?;
            out.push(tok);
            if !on_token(tok) || self.cfg.stop_ids().contains(&tok) || out.len() == max_new {
                break;
            }
            self.feed(&[tok])?;
        }
        Ok(Qwen4Output {
            text: self.tokenizer.decode_ids(&out, true).map_err(|e| anyhow!("detokenize failed: {e}"))?,
            token_ids: out,
            prompt_tokens: ids.len(),
            prompt_elapsed,
            decode_elapsed: t1.elapsed(),
            spec: None,
        })
    }

    /// Generates from an already-rendered prompt: speculatively when the
    /// MTP layer is loaded ([`Self::spec_enabled`]), else plain.
    pub fn generate(&mut self, prompt: &str, max_new: usize) -> Result<Qwen4Output> {
        let ids = self.encode(prompt)?;
        self.generate_ids(&ids, max_new)
    }

    /// [`Self::generate`] from token ids (image prompts: pad runs expanded,
    /// images queued with [`Self::queue_images`]).
    pub fn generate_ids(&mut self, ids: &[u32], max_new: usize) -> Result<Qwen4Output> {
        if self.spec_enabled() {
            return self.generate_spec_streaming(ids, max_new, |_| true);
        }
        self.generate_ids_streaming(ids, max_new, |_| true)
    }

    /// Feeds `tokens` (chunked by `t_max`) and calls `on_rows(pos, logits)`
    /// with the logits of every fed token, up to `FEED_ROWS` rows at a time:
    /// `logits` holds `n * VOCAB` values for positions `pos..pos + n`. The
    /// final mixer runs on every row; lm_head runs per row block in
    /// `VOCAB_SLICE`-row slices (dequant → cuBLAS into a column block of
    /// the `[FEED_ROWS, VOCAB]` buffer). For the KL harness
    /// (`examples/qwen4_kld.rs`); slower than [`Self::feed`].
    pub fn feed_all_logits(&mut self, tokens: &[u32], on_rows: &mut dyn FnMut(usize, &[f32]) -> Result<()>) -> Result<()> {
        self.feed_all_logits_probe(tokens, None, on_rows)
    }

    /// [`Self::feed_all_logits`] with `probe`'s hooks (`probe.layers` must
    /// be `LAYERS`).
    pub fn feed_all_logits_probe(
        &mut self,
        tokens: &[u32],
        mut probe: Option<&mut Probe>,
        on_rows: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        ensure!(!tokens.is_empty(), "feed needs at least one token");
        ensure!(probe.as_ref().is_none_or(|p| p.layers == LAYERS), "feed_all_logits_probe needs a full-depth probe");
        ensure!(self.pos() + tokens.len() <= self.max_seq, "context overflow");
        let pinned = |e| anyhow!("pinned host alloc failed: {e:?}");
        let mut host = PinnedHostBuffer::<f32>::zeroed(self.stream.context(), FEED_ROWS * VOCAB).map_err(pinned)?;
        let dev = Alloc::new(&self.stream).zeros::<f32>(&[FEED_ROWS, VOCAB])?;
        self.leave_graph_mode()?;
        self.ring_leave()?;
        for chunk in tokens.chunks(self.t_max) {
            let (pos0, t) = (self.pos(), chunk.len());
            self.upload_inputs(chunk)?;
            let ctx = ExecutionContext::new(self.stream.clone());
            let ran = (|| -> Result<()> {
                let cur = self.forward_body(&ctx, pos0, t, probe.as_deref_mut())?;
                let (w, b, sc) = (&self.w, &self.b, &self.sc);
                hc_pre(&ctx, &w.final_hc, &b.x[cur], t, &sc.hc, &b.m, None)?;
                for r0 in (0..t).step_by(FEED_ROWS) {
                    let n = FEED_ROWS.min(t - r0);
                    // SAFETY: `b.m` outlives the view.
                    let m = unsafe { rows_view(&b.m, r0, n) };
                    lm_head_rows(&ctx, &w.lm_head, &m, n, &dev)?;
                    // SAFETY: pinned destination of FEED_ROWS * VOCAB f32;
                    // synced before it is read.
                    unsafe {
                        memcpy_dtoh_async(host.as_mut_ptr(), dptr(&dev), n * VOCAB, &self.stream)
                            .map_err(|e| anyhow!("logits D2H failed: {e:?}"))?;
                    }
                    self.sync()?;
                    on_rows(pos0 + r0, &host.as_slice()[..n * VOCAB])?;
                }
                // Keep `logits()` valid: the last row's logits as `feed` leaves them.
                let last = unsafe { rows_view(&b.m, t - 1, 1) };
                linear_q8(&ctx, &w.lm_head, &last, 1, &b.logits)
            })();
            let synced = self.sync();
            drop(ctx);
            ran?;
            synced?;
            self.history.extend_from_slice(chunk);
        }
        Ok(())
    }

    /// Feeds `tokens` (chunked by `t_max`) through a partial forward with
    /// `probe`'s hooks (see [`Probe`]). The caches advance as in `feed`, so
    /// decode-style checks feed one token at a time after a prefill chunk.
    pub fn feed_probe(&mut self, tokens: &[u32], probe: &mut Probe) -> Result<()> {
        ensure!(!tokens.is_empty(), "feed needs at least one token");
        ensure!(probe.layers <= LAYERS, "probe of {} layers", probe.layers);
        ensure!(self.pos() + tokens.len() <= self.max_seq, "context overflow");
        for chunk in tokens.chunks(self.t_max) {
            self.forward_chunk(chunk, Some(probe))?;
        }
        Ok(())
    }

    // ---- internals ----------------------------------------------------------

    fn sync(&self) -> Result<()> {
        self.stream.synchronize().map_err(|e| anyhow!("stream sync failed: {e:?}"))
    }

    /// Waits for the last `g1` (token, logits, staging copies).
    fn wait_graph(&mut self) -> Result<()> {
        if std::mem::take(&mut self.gs.inflight) {
            let g = self.graphs.as_ref().context("graph in flight without graphs")?;
            g.done.synchronize().map_err(|e| anyhow!("decode graph wait failed: {e:?}"))?;
        }
        Ok(())
    }

    /// Before eager work: wait for graphs in flight and forget the
    /// device-side graph state (eager chunks upload their own `StepParams`
    /// and ids).
    fn leave_graph_mode(&mut self) -> Result<()> {
        self.wait_graph()?;
        let off = self.gs.off;
        self.gs = GraphState { off, ..Default::default() };
        Ok(())
    }

    /// Ping-pong parity shared by every state (all flip once per chunk).
    fn parity(&self) -> usize {
        let p = self.ple.cur;
        debug_assert!(self.gdn.iter().all(|s| s.cur == p) && self.qsa.iter().all(|c| c.cur == p));
        p
    }

    /// Sets every state's `cur` to `p` (capture), returning the old values.
    fn set_parity(&mut self, p: usize) -> (Vec<usize>, Vec<(usize, usize)>, usize) {
        let saved = (
            self.gdn.iter().map(|s| s.cur).collect(),
            self.qsa.iter().map(|c| (c.cur, c.len)).collect(),
            self.ple.cur,
        );
        self.gdn.iter_mut().for_each(|s| s.cur = p);
        self.qsa.iter_mut().for_each(|c| c.cur = p);
        self.ple.cur = p;
        saved
    }

    /// Captures `g0` / `g1` for both parities (`DecodeGraphs`). The host
    /// state the block functions advance while recording is restored.
    fn capture_graphs(&mut self) -> Result<()> {
        let t0 = Instant::now();
        let pos = self.pos();
        let saved = self.set_parity(0);
        let stream = self.stream.clone();
        let mut g0 = Vec::new();
        let mut g1 = Vec::new();
        let res = (|| -> Result<()> {
            for p in 0..2 {
                self.set_parity(p);
                self.qsa.iter_mut().for_each(|c| c.len = pos);
                g0.push(RawGraph::capture(&stream, |ctx| {
                    embed_rows(ctx, &self.w.embed, &self.b.ids, 1, &self.b.x[0])?;
                    let cur = self.run_layers(ctx, pos, 1, 0..1, 0, None)?;
                    ensure!(cur == 0, "layer 0 left X in b.x[{cur}]");
                    Ok(())
                })?);
                self.set_parity(p);
                self.qsa.iter_mut().for_each(|c| c.len = pos);
                g1.push(RawGraph::capture(&stream, |ctx| {
                    let cur = self.run_layers(ctx, pos, 1, 1..LAYERS, 0, None)?;
                    self.head_last(ctx, cur, 1)?;
                    self.sampler.launch(ctx, &self.b.logits_pad, &self.step.dev, &self.b.ids)?;
                    step_advance(ctx, &self.step.dev, &self.b.ids)
                })?);
            }
            Ok(())
        })();
        let (gc, qc, pc) = saved;
        self.gdn.iter_mut().zip(gc).for_each(|(s, c)| s.cur = c);
        self.qsa.iter_mut().zip(qc).for_each(|(s, (c, l))| (s.cur, s.len) = (c, l));
        self.ple.cur = pc;
        res?;
        let done = self.stream.context().new_event_with_flags(None).map_err(|e| anyhow!("event create failed: {e:?}"))?;
        let (Ok(g0), Ok(g1)) = (<[RawGraph; 2]>::try_from(g0), <[RawGraph; 2]>::try_from(g1)) else { unreachable!() };
        eprintln!(
            "qwen4: decode graphs captured in {:.2}s (g0 {} + g1 {} nodes per token)",
            t0.elapsed().as_secs_f64(),
            g0[0].node_count(),
            g1[0].node_count()
        );
        self.graphs = Some(DecodeGraphs { g0, g1, done });
        Ok(())
    }

    /// One T = 1 step through the decode graphs (`DecodeGraphs`); returns
    /// without waiting (`next_token` / `logits` wait).
    fn graph_step(&mut self, tok: u32) -> Result<()> {
        self.ring_leave()?;
        if self.graphs.is_none() {
            self.leave_graph_mode()?;
            self.capture_graphs()?;
        }
        let pos = self.pos();
        let p = self.parity();
        // The previous g1 has passed: host staging is free, `host_tok` valid.
        self.wait_graph()?;
        let reuse = self.gs.spec_g0 == Some(pos) && self.sampler.token() == tok;
        if self.gs.dev_pos != Some(pos) {
            self.step.set_chunk(&self.stream, pos, 1)?;
            self.gs.dev_pos = Some(pos);
        }
        self.mtp_stale();
        let g = self.graphs.as_ref().context("no decode graphs")?;
        if !reuse {
            self.host.ids.as_mut_slice()[0] = tok as i32;
            // SAFETY: pinned source; the previous copy from it finished
            // before `done` (waited above).
            unsafe {
                memcpy_htod_async(dptr(&self.b.ids), self.host.ids.as_ptr(), 1, &self.stream)
                    .map_err(|e| anyhow!("ids H2D failed: {e:?}"))?;
                g.g0[p].launch(&self.stream)?;
            }
        }
        // Overlaps g0 on the device.
        let hist = self.engram_hist();
        self.engram.gather(&[tok], hist, &mut self.host.emb.as_mut_slice()[..TOKEN_BYTES]);
        // SAFETY: as above; the engine owns every buffer the graphs use.
        unsafe {
            memcpy_htod_async(dptr(&self.b.emb_fp8), self.host.emb.as_ptr(), TOKEN_BYTES, &self.stream)
                .map_err(|e| anyhow!("engram H2D failed: {e:?}"))?;
            g.g1[p].launch(&self.stream)?;
        }
        g.done.record(&self.stream).map_err(|e| anyhow!("event record failed: {e:?}"))?;
        self.gs.inflight = true;
        self.gs.tok_pending = true;
        // Host mirror of what the graph did to the states.
        self.gdn.iter_mut().for_each(|s| s.cur ^= 1);
        self.ple.cur ^= 1;
        for c in &mut self.qsa {
            c.cur ^= 1;
            c.len += 1;
        }
        self.history.push(tok);
        // `step_advance` moved the device words to `chunk(pos + 1, 1)`; the
        // host mirror keeps `chunk(pos, 1)` (the eager re-select's noise key).
        self.step.host = StepParams { pos0: pos as i32, t: 1, count: pos as i32 + 1, token: -1, ..self.step.host };
        self.gs.dev_pos = Some(pos + 1);
        self.gs.spec_g0 = None;
        if self.device_sampling() && pos + 1 < self.max_seq {
            let g = self.graphs.as_ref().context("no decode graphs")?;
            // SAFETY: as above.
            unsafe { g.g0[p ^ 1].launch(&self.stream)? };
            self.gs.spec_g0 = Some(pos + 1);
        }
        Ok(())
    }

    /// The two tokens before position `pos()`, oldest first, EOS-padded
    /// (`EngramStore` applies the EOS lookback rule).
    fn engram_hist(&self) -> [u32; 2] {
        let h = &self.history;
        let at = |back: usize| if h.len() >= back { h[h.len() - back] } else { EOS_TOKEN };
        [at(2), at(1)]
    }

    /// Host-side inputs of a chunk (ids, engram rows) and their copies.
    fn upload_inputs(&mut self, tokens: &[u32]) -> Result<()> {
        let t = tokens.len();
        for (d, &s) in self.host.ids.as_mut_slice().iter_mut().zip(tokens) {
            *d = s as i32;
        }
        let hist = self.engram_hist();
        let pos0 = self.history.len();
        let staged = self.staged.take();
        if staged.is_some_and(|(ids, h)| ids == tokens && h == hist) {
            return self.copy_inputs(t);
        }
        let dst = &mut self.host.emb.as_mut_slice()[..t * TOKEN_BYTES];
        // Rows depend on the token and the two before it only.
        let pre = self.engram_pre.as_ref().filter(|(ids, _)| {
            ids.len() >= pos0 + t && ids[pos0..pos0 + t] == *tokens && ids[pos0.saturating_sub(2)..pos0] == self.history[pos0.saturating_sub(2)..]
        });
        match pre {
            Some((_, bytes)) => dst.copy_from_slice(&bytes[pos0 * TOKEN_BYTES..(pos0 + t) * TOKEN_BYTES]),
            None => self.engram.gather(tokens, hist, dst),
        }
        self.copy_inputs(t)
    }

    /// Stream-ordered copies of the staged ids and engram rows of `t` tokens.
    fn copy_inputs(&mut self, t: usize) -> Result<()> {
        // SAFETY: pinned sources and device buffers outlive the copies; the
        // chunk syncs before the staging buffers are rewritten.
        unsafe {
            memcpy_htod_async(dptr(&self.b.ids), self.host.ids.as_ptr(), t, &self.stream)
                .map_err(|e| anyhow!("ids H2D failed: {e:?}"))?;
            memcpy_htod_async(dptr(&self.b.emb_fp8), self.host.emb.as_ptr(), t * TOKEN_BYTES, &self.stream)
                .map_err(|e| anyhow!("engram H2D failed: {e:?}"))?;
        }
        Ok(())
    }

    /// One chunk at `pos()`: inputs, forward (+ last-row logits unless a
    /// partial probe), sync. A fresh `ExecutionContext` per chunk (a
    /// long-lived one accumulates leases).
    fn forward_chunk(&mut self, tokens: &[u32], probe: Option<&mut Probe>) -> Result<()> {
        self.forward_chunk_next(tokens, probe, None)
    }

    /// [`Self::forward_chunk`]; with `next`, the engram rows of the chunk
    /// that follows are gathered into `host.emb_next` on a host thread while
    /// this one runs (then staged for it).
    fn forward_chunk_next(&mut self, tokens: &[u32], probe: Option<&mut Probe>, next: Option<&[u32]>) -> Result<()> {
        let (pos0, t) = (self.pos(), tokens.len());
        ensure!(t > 0 && t <= self.t_max, "chunk of {t} tokens (t_max {})", self.t_max);
        self.leave_graph_mode()?;
        self.ring_leave()?;
        let t0 = Instant::now();
        self.upload_inputs(tokens)?;
        let gather_s = t0.elapsed().as_secs_f64();
        // The next chunk's history: the last two tokens before it.
        let next_hist = next.map(|_| {
            let mut h = self.engram_hist().to_vec();
            h.extend_from_slice(tokens);
            [h[h.len() - 2], h[h.len() - 1]]
        });
        std::thread::scope(|scope| -> Result<()> {
            let pre = next.zip(next_hist).map(|(nx, hist)| {
                let eng = self.engram.clone();
                let n = nx.len();
                let dst = SendSlice(self.host.emb_next.as_mut_slice().as_mut_ptr(), n * TOKEN_BYTES);
                let ids = nx.to_vec();
                scope.spawn(move || {
                    let dst = dst;
                    // SAFETY: `emb_next` holds t_max rows (n <= t_max); its
                    // last H2D copy finished (the previous chunk synced) and
                    // only this thread writes it until the join below.
                    let out = unsafe { std::slice::from_raw_parts_mut(dst.0, dst.1) };
                    eng.gather(&ids, hist, out);
                    (ids, hist)
                })
            });
            let ran = self.forward_launch_sync(tokens, probe, pos0, t, t0, gather_s);
            if let Some(h) = pre {
                let w = Instant::now();
                let staged = h.join().map_err(|_| anyhow!("engram prefetch thread panicked"))?;
                self.timing.gather_s += w.elapsed().as_secs_f64();
                if ran.is_ok() {
                    std::mem::swap(&mut self.host.emb, &mut self.host.emb_next);
                    self.staged = Some(staged);
                }
            }
            ran
        })
    }

    /// The device part of a chunk whose inputs are uploaded: forward, head,
    /// MTP, sync, timing, history.
    fn forward_launch_sync(
        &mut self,
        tokens: &[u32],
        probe: Option<&mut Probe>,
        pos0: usize,
        t: usize,
        t0: Instant,
        gather_s: f64,
    ) -> Result<()> {
        let ev = |e| anyhow!("event record failed: {e:?}");
        self.timing_ev[0].record(&self.stream).map_err(ev)?;
        let ctx = ExecutionContext::new(self.stream.clone());
        let head = probe.as_ref().is_none_or(|p| p.layers == LAYERS);
        let ran = self.forward_body(&ctx, pos0, t, probe).and_then(|cur| {
            if !head {
                self.mtp_stale();
                return Ok(());
            }
            self.head_last(&ctx, cur, t)?;
            self.mtp_after_chunk(&ctx, cur, pos0, t)
        });
        let recorded = self.timing_ev[1].record(&self.stream).map_err(ev);
        let synced = self.sync();
        drop(ctx);
        ran?;
        synced?;
        recorded?;
        let gpu_ms = self.timing_ev[0].elapsed_time(&self.timing_ev[1]).map_err(|e| anyhow!("event timing failed: {e:?}"))?;
        let tm = &mut self.timing;
        tm.chunks += 1;
        tm.tokens += t;
        tm.gather_s += gather_s;
        tm.gpu_ms += gpu_ms as f64;
        tm.wall_s += t0.elapsed().as_secs_f64();
        self.history.extend_from_slice(tokens);
        Ok(())
    }

    /// The decoder layers of one chunk (module docs): embedding, then
    /// `LAYERS` (or `probe.layers`) layers. Returns the index of the `b.x`
    /// buffer holding the final X (H_mtp, P7).
    fn forward_body(&mut self, ctx: &ExecutionContext, pos0: usize, t: usize, mut probe: Option<&mut Probe>) -> Result<usize> {
        let layers = probe.as_ref().map_or(LAYERS, |p| p.layers);
        self.vision_chunk(pos0, t)?;
        self.step.set_chunk(&self.stream, pos0, t)?;
        embed_rows(ctx, &self.w.embed, &self.b.ids, t, &self.b.x[0])?;
        self.vision_inject(pos0, t)?;
        if let Some(p) = probe.as_deref_mut() {
            (p.on_x)(None, pos0, &d2h(&self.stream, &self.b.x[0], t * RESID)?)?;
        }
        self.run_layers(ctx, pos0, t, 0..layers, 0, probe)
    }

    /// Layers `range` of a chunk on X in `b.x[cur]` (the device
    /// `StepParams` must already describe the chunk). Returns the `b.x`
    /// index holding the result. No host syncs unless `probe` is set
    /// (graph-capturable at t = 1).
    fn run_layers(
        &mut self,
        ctx: &ExecutionContext,
        pos0: usize,
        t: usize,
        range: std::ops::Range<usize>,
        mut cur: usize,
        mut probe: Option<&mut Probe>,
    ) -> Result<usize> {
        let Self { cfg, w, engram, b, sc, gdn, qsa, ple, stream, step, spec, .. } = self;
        let sp = &*step.dev;
        // Ring mode (speculative verify, `engine_spec.rs`): GDN / QSA tail /
        // PLE state in position-indexed rings, dense work through `verify`.
        let ring = spec.as_ref().and_then(|s| s.rings());
        ensure!(ring.is_none() || probe.is_none(), "probes do not run in ring mode");
        // One-token fused SIMT paths (simt.rs switches). Also under a probe
        // (X is still materialized after every half, so `on_x` sees it; a
        // `y_override` takes the unfused inject; a router hook takes the
        // hooked MoE, arm order below), so the forced-routing numerics
        // (`qwen4_numerics --chunk-b 1`) measure the decode kernels.
        let fl = *simt::flags();
        let dec = t == 1;
        // Verify-sized chunks (2..=16 rows, M2's `simt_verify`): the inject
        // in the producer's epilogue (GDN/QSA out_proj, MoE down) and the
        // 3-launch MoE; `hc_pre` / `linear_q8` / `moe_block` dispatch the
        // other multi-row kernels themselves.
        let vm = *super::simt_verify::mode();
        let rows = t > 1 && t <= super::simt_verify::ROWS_MAX;
        // Prefill: `hc_inject_norm` + `hc_pre_normed` (`normed`: `sc.hc.xn`
        // already holds the next mixer's normed X).
        let fuse = t > super::qsa::SHORT_T_MAX && ring.is_none() && super::hc::fuse_norm_enabled();
        let mut normed = false;
        for (l, lw) in w.layers.iter().enumerate().skip(range.start).take(range.len()) {
            if l == PLE_LAYER {
                let pw = lw.ple.as_ref().context("layer 1 has no PLE weights")?;
                match &ring {
                    Some(r) => ple_block_ring(
                        ctx,
                        pw,
                        &b.x[cur],
                        &b.x[cur ^ 1],
                        &b.emb_fp8,
                        engram.scale(),
                        sp,
                        t,
                        r.ple,
                        &sc.ple,
                        verify::linear_f16,
                    )?,
                    None => ple_block(ctx, pw, &b.x[cur], &b.x[cur ^ 1], &b.emb_fp8, engram.scale(), sp, t, ple, &sc.ple)?,
                }
                cur ^= 1;
            }
            for half in [Half::Attn, Half::Mlp] {
                let hw = if half == Half::Attn { &lw.attn_hc } else { &lw.mlp_hc };
                if dec && fl.hc {
                    simt::hc_mix(ctx, hw, dptr(&b.x[cur]), &sc.hc, &sc.simt, &b.m, Some(&b.inj))?;
                } else if std::mem::take(&mut normed) {
                    hc_pre_normed(ctx, hw, t, &sc.hc, &b.m, Some(&b.inj))?;
                } else {
                    hc_pre(ctx, hw, &b.x[cur], t, &sc.hc, &b.m, Some(&b.inj))?;
                }
                let given = match probe.as_deref_mut() {
                    Some(p) => (p.y_override)(l, half, pos0, t)?,
                    None => None,
                };
                // Inject in the producer's epilogue (X[cur] → X[cur ^ 1]).
                let inject = ((dec && fl.inject) || (rows && vm.inject))
                    .then(|| (dptr(&b.x[cur]), dptr(&b.x[cur ^ 1]), &*b.inj));
                let mut injected = false;
                match (given, half, &lw.mixer) {
                    (Some(y), ..) => h2d(stream, &b.y, &y, t * HIDDEN)?,
                    (None, Half::Attn, Mixer::Gdn(gw)) if ring.is_some() => {
                        let gr = &ring.as_ref().context("ring")?.gdn[cfg.kind_index(l)];
                        verify::linear_q8(ctx, &gw.proj, &b.m, t, &sc.gdn.proj)?;
                        gdn_core_ring(ctx, gw.into(), &sc.gdn.proj, sp, t, gr, &sc.gdn)?;
                        // `inject` is set for one row (`fl.inject`) or verify
                        // rows (`vm.inject`, M2's multi-row kernels).
                        if let Some(inj) = inject {
                            if t == 1 {
                                simt::gemv_q8_inject(ctx, &gw.out_proj, &sc.gdn.o16, Some(inj), None)?;
                            } else {
                                super::simt_verify::linear_q8_inject_rows(ctx, &gw.out_proj, &sc.gdn.o16, t, Some(inj), None)?;
                            }
                            injected = true;
                        } else {
                            verify::linear_q8(ctx, &gw.out_proj, &sc.gdn.o16, t, &b.y)?;
                        }
                    }
                    (None, Half::Attn, Mixer::Qsa(qw)) if ring.is_some() => {
                        let ki = cfg.kind_index(l);
                        let tr = &ring.as_ref().context("ring")?.qsa[ki];
                        verify::linear_q8(ctx, &qw.proj, &b.m, t, &sc.qsa.proj)?;
                        verify::linear_f16(ctx, &qw.indexer, IDX_PROJ_ROWS, &b.m, t, &sc.qsa.idx)?;
                        qsa_core_ring(ctx, &QsaNorms::from(qw), sp, pos0, t, &qsa[ki], tr, &sc.qsa)?;
                        if let Some(inj) = inject {
                            if t == 1 {
                                simt::gemv_q8_inject(ctx, &qw.o_proj, &sc.qsa.o16, Some(inj), None)?;
                            } else {
                                super::simt_verify::linear_q8_inject_rows(ctx, &qw.o_proj, &sc.qsa.o16, t, Some(inj), None)?;
                            }
                            injected = true;
                        } else {
                            verify::linear_q8(ctx, &qw.o_proj, &sc.qsa.o16, t, &b.y)?;
                        }
                    }
                    (None, Half::Attn, Mixer::Gdn(gw)) => {
                        let st = &mut gdn[cfg.kind_index(l)];
                        if let Some(inj) = inject {
                            linear_q8(ctx, &gw.proj, &b.m, t, &sc.gdn.proj)?;
                            gdn_core(ctx, gw.into(), &sc.gdn.proj, sp, t, st, &sc.gdn)?;
                            if dec {
                                simt::gemv_q8_inject(ctx, &gw.out_proj, &sc.gdn.o16, Some(inj), None)?;
                            } else {
                                super::simt_verify::linear_q8_inject_rows(ctx, &gw.out_proj, &sc.gdn.o16, t, Some(inj), None)?;
                            }
                            injected = true;
                        } else {
                            gdn_block(ctx, gw, &b.m, sp, t, st, &sc.gdn, &b.y)?
                        }
                    }
                    (None, Half::Attn, Mixer::Qsa(qw)) => {
                        let cache = &mut qsa[cfg.kind_index(l)];
                        if let Some(inj) = inject {
                            ensure!(cache.len == pos0, "qsa: cache holds {} positions, chunk at {pos0}", cache.len);
                            linear_q8(ctx, &qw.proj, &b.m, t, &sc.qsa.proj)?;
                            linear_f16(ctx, &qw.indexer, IDX_PROJ_ROWS, &b.m, t, &sc.qsa.idx)?;
                            qsa_core(ctx, &QsaNorms::from(qw), sp, pos0, t, cache, &sc.qsa, Selection::Auto)?;
                            if dec {
                                simt::gemv_q8_inject(ctx, &qw.o_proj, &sc.qsa.o16, Some(inj), None)?;
                            } else {
                                super::simt_verify::linear_q8_inject_rows(ctx, &qw.o_proj, &sc.qsa.o16, t, Some(inj), None)?;
                            }
                            injected = true;
                        } else {
                            qsa_block(ctx, qw, &b.m, sp, pos0, t, cache, &sc.qsa, &b.y)?
                        }
                    }
                    (None, Half::Mlp, _) => match probe.as_deref_mut().and_then(|p| p.router.as_deref_mut()) {
                        Some(hook) => {
                            let mut h = |logits: &Tensor<f32>| -> Result<()> {
                                let mut v = d2h(stream, logits, t * ROUTER_ROWS)?;
                                if hook(l, pos0, t, &mut v)? {
                                    h2d(stream, logits, &v, t * ROUTER_ROWS)?;
                                }
                                Ok(())
                            };
                            moe_block_hooked(ctx, &lw.moe, &b.m, t, &sc.moe, &b.y, &mut h)?
                        }
                        None if dec && fl.moe => {
                            simt::moe_fused(ctx, &lw.moe, &b.m, &sc.moe, &sc.simt, &b.y, inject)?;
                            injected = inject.is_some();
                        }
                        None if rows && vm.moe && inject.is_some() && super::simt_verify::moe_rows_fit(&sc.moe, t) => {
                            super::simt_verify::moe_rows(ctx, &lw.moe, &b.m, t, &sc.moe, None, inject)?;
                            injected = true;
                        }
                        None if ring.is_some() => verify::moe_block(ctx, &lw.moe, &b.m, t, &sc.moe, &b.y)?,
                        None => moe_block(ctx, &lw.moe, &b.m, t, &sc.moe, &b.y)?,
                    },
                }
                if !injected {
                    // The next mixer's norm, fused into the inject (prefill;
                    // not across the PLE block or past the range).
                    let next_norm = match half {
                        _ if !fuse => None,
                        Half::Attn => Some(&lw.mlp_hc.norm),
                        Half::Mlp if l + 1 < range.end && l + 1 != PLE_LAYER => Some(&w.layers[l + 1].attn_hc.norm),
                        Half::Mlp => None,
                    };
                    match next_norm {
                        Some(nw) => {
                            hc_inject_norm(ctx, &b.x[cur], &b.x[cur ^ 1], &b.inj, &b.y, t, nw, &sc.hc)?;
                            normed = true;
                        }
                        None => hc_inject(ctx, &b.x[cur], &b.x[cur ^ 1], &b.inj, &b.y, t)?,
                    }
                }
                cur ^= 1;
                if let Some(p) = probe.as_deref_mut() {
                    (p.on_x)(Some((l, half)), pos0, &d2h(stream, &b.x[cur], t * RESID)?)?;
                }
            }
        }
        Ok(cur)
    }

    /// Final mixer (= the output norm) and lm_head on the chunk's last row
    /// into `b.logits`.
    fn head_last(&self, ctx: &ExecutionContext, cur: usize, t: usize) -> Result<()> {
        let (w, b, sc) = (&self.w, &self.b, &self.sc);
        // SAFETY: the view lives inside this call; `b.x[cur]` outlives it.
        if simt::flags().hc {
            let row = dptr(&b.x[cur]) + ((t - 1) * RESID * size_of::<f32>()) as u64;
            simt::hc_mix(ctx, &w.final_hc, row, &sc.hc, &sc.simt, &b.m, None)?;
        } else {
            let last = unsafe { rows_view(&b.x[cur], t - 1, 1) };
            hc_pre(ctx, &w.final_hc, &last, 1, &sc.hc, &b.m, None)?;
        }
        linear_q8(ctx, &w.lm_head, &b.m, 1, &b.logits)
    }

    /// Copies the last row's logits to pinned host memory.
    fn fetch_logits(&mut self) -> Result<&[f32]> {
        ensure!(!self.history.is_empty(), "no logits before the first token");
        // SAFETY: pinned destination of VOCAB f32; synced below.
        unsafe {
            memcpy_dtoh_async(self.host.logits.as_mut_ptr(), dptr(&self.b.logits), VOCAB, &self.stream)
                .map_err(|e| anyhow!("logits D2H failed: {e:?}"))?;
        }
        self.sync()?;
        Ok(self.host.logits.as_slice())
    }
}

/// Device bytes of the engine's buffers at (`max_seq`, `t_max`).
struct Need {
    buffers: usize,
    scratch: usize,
    state: usize,
}

impl Need {
    fn total(&self) -> usize {
        self.buffers + self.scratch + self.state
    }
}

fn need_bytes(cfg: &Qwen4Config, opts: &LoadOpts, max_seq: usize, t_max: usize) -> Need {
    Need {
        buffers: Buffers::bytes(t_max),
        scratch: Scratch::bytes(t_max, max_seq),
        state: cfg.num_gdn() * GdnState::bytes()
            + cfg.num_qsa() * QsaCache::bytes(max_seq, opts.qsa)
            + PleState::bytes()
            + StepBuf::bytes()
            + Sampler::bytes()
            + engine_mtp::state_bytes(opts, max_seq)
            + if opts.mtp_on() { engine_spec::bytes(cfg.num_gdn(), cfg.num_qsa()) } else { 0 }
            + if opts.snapshots > 0 { engine_snap::snapshot_bytes(cfg.num_gdn(), cfg.num_qsa(), opts.mtp_on()) } else { 0 }
            + if opts.vision_tokens > 0 { QsaScratch::mrope_bytes(max_seq) } else { 0 },
    }
}

/// K.5: (`max_seq`, `t_max`) to allocate with `opts` (QSA formats, MTP). `MAX_SEQ_AUTO`: the largest
/// multiple of `AUTO_STEP` up to `cap` that fits at `t_max`; explicit:
/// `t_max` halved down to `T_MIN` until it fits, else an error with the
/// numbers.
fn fit(cfg: &Qwen4Config, opts: &LoadOpts, max_seq: usize, t_max: usize, cap: usize, free: usize, reserve: usize) -> Result<(usize, usize)> {
    let fits = |ms: usize, tm: usize| need_bytes(cfg, opts, ms, tm).total() + reserve <= free;
    if max_seq == MAX_SEQ_AUTO {
        let ms = (1..=cap / AUTO_STEP).rev().map(|k| k * AUTO_STEP).find(|&ms| fits(ms, t_max));
        return ms.map(|ms| (ms, t_max)).with_context(|| {
            format!(
                "qwen4: not even {AUTO_STEP} tokens fit at chunk {t_max}: need {:.2} GiB + {:.2} reserve, {:.2} GiB free",
                gib(need_bytes(cfg, opts, AUTO_STEP, t_max).total()),
                gib(reserve),
                gib(free)
            )
        });
    }
    let mut tm = t_max;
    loop {
        if fits(max_seq, tm) {
            return Ok((max_seq, tm));
        }
        if tm <= T_MIN {
            anyhow::bail!(
                "qwen4: max_seq {max_seq} needs {:.2} GiB + {:.2} reserve even at chunk {tm} ({:.2} GiB at chunk {t_max}), \
                 {:.2} GiB free; lower --max-seq-len or use `auto`",
                gib(need_bytes(cfg, opts, max_seq, tm).total()),
                gib(reserve),
                gib(need_bytes(cfg, opts, max_seq, t_max).total()),
                gib(free)
            );
        }
        tm = (tm / 2).max(T_MIN).next_multiple_of(16);
    }
}

/// Moves `w.embed` (f16 `[VOCAB, HIDDEN]`, 0.95 GiB) to page-locked host
/// memory and points `w.embed` at it (device-accessible at the same address
/// under unified addressing): `embed_rows` reads 4 KiB per token over PCIe,
/// the same bytes, so bit-identical; frees 0.95 GiB of device memory.
fn embed_to_host(stream: &Arc<Stream>, w: &mut ModelWeights) -> Result<Option<PinnedHostBuffer<f16>>> {
    if std::env::var("GROUT_QWEN4_EMBED_HOST").is_ok_and(|v| v == "0") {
        return Ok(None);
    }
    let n = VOCAB * HIDDEN;
    ensure!(w.embed.shape() == [VOCAB as i32, HIDDEN as i32], "embed shape {:?}", w.embed.shape());
    let mut host = PinnedHostBuffer::<f16>::zeroed(stream.context(), n).map_err(|e| anyhow!("pinned embed alloc failed: {e:?}"))?;
    // SAFETY: pinned destination of n f16; synced below.
    unsafe { memcpy_dtoh_async(host.as_mut_ptr(), dptr(&w.embed), n, stream) }.map_err(|e| anyhow!("embed D2H failed: {e:?}"))?;
    stream.synchronize().map_err(|e| anyhow!("stream sync failed: {e:?}"))?;
    // SAFETY: `host` lives in the engine next to `w` and outlives every use.
    let view = unsafe {
        Tensor::<f16>::borrow_raw_parts(host.as_ptr() as u64, w.embed.context().clone(), vec![VOCAB as i32, HIDDEN as i32], vec![HIDDEN as i32, 1])
    };
    // Drops the device table. The free completes asynchronously (completion
    // tracking) and the pool keeps freed blocks: wait for it and trim, so
    // the fit check sees the 0.95 GiB.
    let before = crate::inkling::dspark::device_free()? as usize;
    w.embed = Arc::new(view);
    let t0 = Instant::now();
    let mut freed = 0;
    while t0.elapsed() < Duration::from_secs(2) {
        stream.synchronize().map_err(|e| anyhow!("stream sync failed: {e:?}"))?;
        weights::trim_mem_pool()?;
        freed = (crate::inkling::dspark::device_free()? as usize).saturating_sub(before);
        if freed >= n * 2 / 2 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    eprintln!("qwen4: embed table on the host (pinned, zero-copy): {:.2} GiB device memory freed in {:.0} ms", gib(freed), t0.elapsed().as_secs_f64() * 1e3);
    Ok(Some(host))
}

impl Drop for Qwen4Engine {
    fn drop(&mut self) {
        // Graphs in flight use the buffers dropped after this.
        let _ = self.stream.synchronize();
    }
}

/// `x[r, s, :] = embed[ids[r], :]` (f16 → f32) for every stream `s < HC`,
/// rows `r < t`. Owner: lead (P2).
pub fn embed_rows(ctx: &ExecutionContext, embed: &Tensor<f16>, ids: &Tensor<i32>, t: usize, x: &Tensor<f32>) -> Result<()> {
    ensure!(t > 0 && t <= ids.shape()[0] as usize && t <= x.shape()[0] as usize, "embed_rows: t = {t}");
    ensure!(x.shape()[1] as usize == RESID && embed.shape()[1] as usize == HIDDEN, "embed_rows shapes");
    let nc = HIDDEN / EMBED_CH;
    unsafe {
        q4pdl!(qwen4_engine_kernels::embed_rows(x, ids, embed, nc as i32)
            .generics(vec![EMBED_CH.to_string()])
            .grid((t as u32, nc as u32, 1)))
            .execute(ctx)
    }
    .map_err(|e| anyhow!("kernel `embed_rows` failed: {e:?}"))?;
    Ok(())
}

/// Full-vocab logits of `t <= out rows` rows of the final mixer output `m`
/// (`[>= t, HIDDEN]` f16) into `out` (`[>= t, VOCAB]` f32), in
/// `VOCAB_SLICE`-row lm_head slices (dequant → cuBLAS, any `t`).
pub fn lm_head_rows(ctx: &ExecutionContext, lm_head: &Q8Weight, m: &Tensor<f16>, t: usize, out: &Tensor<f32>) -> Result<()> {
    for v0 in (0..lm_head.rows).step_by(VOCAB_SLICE) {
        let n = VOCAB_SLICE.min(lm_head.rows - v0);
        linear_q8_slice(ctx, lm_head, v0, n, m, t, out, v0)?;
    }
    Ok(())
}

/// `n` f32 of device `t` (from its start) to a host Vec; syncs `stream`.
fn d2h(stream: &Arc<Stream>, t: &Tensor<f32>, n: usize) -> Result<Vec<f32>> {
    let mut v = vec![0f32; n];
    // SAFETY: `v` holds n f32 and outlives the copy (synced below).
    unsafe { memcpy_dtoh_async(v.as_mut_ptr(), dptr(t), n, stream) }.map_err(|e| anyhow!("D2H failed: {e:?}"))?;
    stream.synchronize().map_err(|e| anyhow!("stream sync failed: {e:?}"))?;
    Ok(v)
}

/// `host[..n]` into device `t` (from its start); syncs `stream` (pageable
/// source).
fn h2d(stream: &Arc<Stream>, t: &Tensor<f32>, host: &[f32], n: usize) -> Result<()> {
    ensure!(host.len() >= n, "h2d: {} < {n} values", host.len());
    // SAFETY: `host` outlives the copy (synced below); `t` holds >= n f32.
    unsafe { memcpy_htod_async(dptr(t), host.as_ptr(), n, stream) }.map_err(|e| anyhow!("H2D failed: {e:?}"))?;
    stream.synchronize().map_err(|e| anyhow!("stream sync failed: {e:?}"))
}

fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::config::LAYERS;

    /// PLAN §5: f16 K/V + pooled keys at 64K ≈ 1.29 GiB; GDN + PLE ≈ 0.13 GiB.
    #[test]
    fn state_bytes_match_plan_budget() {
        let cfg = Qwen4Config::parse(include_str!("testdata/config.json")).unwrap();
        let kv = cfg.num_qsa() * QsaCache::bytes(65_536, QsaFormat::F16);
        assert!((gib(kv) - 1.29).abs() < 0.02, "{}", gib(kv));
        let st = cfg.num_gdn() * GdnState::bytes() + PleState::bytes();
        assert!((gib(st) - 0.13).abs() < 0.02, "{}", gib(st));
        assert_eq!(cfg.num_gdn() + cfg.num_qsa(), LAYERS);
    }

    /// `auto` takes the largest multiple of `AUTO_STEP` that fits, stops at
    /// a cap (`GROUT_QWEN4_AUTO_CAP`) however much memory is free; explicit
    /// lengths past a cap still fit.
    #[test]
    fn auto_fit_and_cap() {
        let cfg = Qwen4Config::parse(include_str!("testdata/config.json")).unwrap();
        let fmt = QsaFormat::resolve(Some("nvfp4"), Some("fp8")).unwrap();
        let (free, reserve) = (64usize << 30, RESERVE_MB << 20);
        if std::env::var("GROUT_QWEN4_AUTO_CAP").is_err() {
            assert_eq!(auto_cap(&cfg), cfg.text.max_position_embeddings);
        }
        let opts = LoadOpts { qsa: fmt, ..LoadOpts::default() };
        let (ms, tm) = fit(&cfg, &opts, MAX_SEQ_AUTO, T_MAX, 262_144, free, reserve).unwrap();
        assert_eq!((ms, tm), (262_144, T_MAX));
        let (ms, _) = fit(&cfg, &opts, 524_288, T_MAX, 262_144, free, reserve).unwrap();
        assert_eq!(ms, 524_288);
        // 6 GiB free: the largest multiple of AUTO_STEP that fits.
        let six = 6usize << 30;
        let (ms, _) = fit(&cfg, &opts, MAX_SEQ_AUTO, T_MAX, cfg.text.max_position_embeddings, six, reserve).unwrap();
        assert!(need_bytes(&cfg, &opts, ms, T_MAX).total() + reserve <= six);
        assert!(need_bytes(&cfg, &opts, ms + AUTO_STEP, T_MAX).total() + reserve > six);
        // Memory still bounds `auto` below the cap.
        let small = need_bytes(&cfg, &LoadOpts { qsa: fmt, ..LoadOpts::default() }, 65_536, T_MAX).total() + reserve;
        let (ms, _) = fit(&cfg, &LoadOpts { qsa: fmt, ..LoadOpts::default() }, MAX_SEQ_AUTO, T_MAX, auto_cap(&cfg), small, reserve).unwrap();
        assert_eq!(ms, 65_536);
    }

    /// The MTP layer's state is in the fit: `auto` picks a shorter context
    /// with it, a quantized draft cache gives some back, and the flags map
    /// to the modes (a flag wins over `GROUT_QWEN4_MTP`, else auto).
    #[test]
    fn auto_fit_with_mtp() {
        let cfg = Qwen4Config::parse(include_str!("testdata/config.json")).unwrap();
        let (free, reserve, cap) = (6usize << 30, RESERVE_MB << 20, cfg.text.max_position_embeddings);
        let off = LoadOpts::default();
        let on = LoadOpts { mtp: MtpMode::On, ..LoadOpts::default() };
        let on_f16 = LoadOpts { mtp_qsa: QsaFormat::F16, ..on };
        let on_q = LoadOpts { mtp_qsa: QsaFormat::NVFP4_FP8, ..on };
        let auto = |o: &LoadOpts| fit(&cfg, o, MAX_SEQ_AUTO, T_MAX, cap, free, reserve).unwrap().0;
        let (a_off, a_f16, a_q) = (auto(&off), auto(&on_f16), auto(&on_q));
        assert!(a_off > a_q && a_q > a_f16, "{a_off} {a_q} {a_f16}");
        let per_token = |o: &LoadOpts| need_bytes(&cfg, o, 2 * AUTO_STEP, T_MAX).total() - need_bytes(&cfg, o, AUTO_STEP, T_MAX).total();
        assert_eq!(per_token(&on_f16) - per_token(&off), AUTO_STEP * QsaFormat::F16.bytes_per_token());
        assert_eq!(per_token(&on_q) - per_token(&off), AUTO_STEP * QsaFormat::NVFP4_FP8.bytes_per_token());
        if std::env::var("GROUT_QWEN4_MTP").is_err() {
            assert_eq!(LoadOpts::mtp_from_flags(false, false).unwrap(), MtpMode::Auto);
        }
        assert_eq!(LoadOpts::mtp_from_flags(true, false).unwrap(), MtpMode::On);
        assert_eq!(LoadOpts::mtp_from_flags(false, true).unwrap(), MtpMode::Off);
    }

    /// Largest max_seq (multiple of 1024) passing `load_with`'s fit check
    /// per QSA format, and what `--max-seq-len auto` picks, for
    /// `QWEN4_FREE_GIB` = the "free" of a real load's log line (device free
    /// after the weights) and t_max 2048.
    #[test]
    #[ignore]
    fn max_context_per_format() {
        let cfg = Qwen4Config::parse(include_str!("testdata/config.json")).unwrap();
        let free = (std::env::var("QWEN4_FREE_GIB").map_or(8.0, |v| v.parse::<f64>().unwrap()) * (1u64 << 30) as f64) as usize;
        let reserve = RESERVE_MB << 20;
        let cap = auto_cap(&cfg);
        for (kv, ix) in [("f16", "f16"), ("int8", "f16"), ("nvfp4", "f16"), ("f16", "fp8"), ("nvfp4", "fp8")] {
            let fmt = QsaFormat::resolve(Some(kv), Some(ix)).unwrap();
            let fits = |m: usize| need_bytes(&cfg, &LoadOpts { qsa: fmt, ..LoadOpts::default() }, m, T_MAX).total() + reserve <= free;
            let mut m = 1024;
            while fits(m + 1024) {
                m += 1024;
            }
            let auto = fit(&cfg, &LoadOpts { qsa: fmt, ..LoadOpts::default() }, MAX_SEQ_AUTO, T_MAX, cap, free, reserve).map_or(0, |r| r.0);
            eprintln!(
                "{fmt}: {} B/token/layer, max_seq {m} ({}K), auto {auto} ({}K) at {:.2} GiB free",
                fmt.bytes_per_token(),
                m / 1024,
                auto / 1024,
                gib(free)
            );
        }
    }
}
