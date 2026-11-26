//! Inkling-2-Mini forward pass and generation.
//!
//! # Schedule
//! Mirrors `Inkling2LoopTextModel.forward` in transformers:
//! layers `[0, core_start)` once, layers `[core_start, core_end)` for
//! `num_passes` passes, then `[core_end, num_layers)` once. Every pass
//! restarts from the pre-loop hidden state and block states; passes after
//! the first gate their q/k/v/MLP inputs with *messages* (depth attention
//! over the previous pass' last block state and final hidden state). Each
//! (layer, pass) application owns its KV cache and conv states, so there are
//! `num_layers + (passes - 1) * loop_layers` = 48 of each.
//!
//! # Activations
//! All f32 activations live in one zero-initialized slot buffer
//! `[NUM_SLOTS, t_max, H]` (see the `SLOT_*` constants). Block states (the
//! inputs of block-boundary layers, consumed by the attention-residual depth
//! attention) occupy slots `0..8`, which is the window `depth_attn` reads
//! with one tile; the rest are working buffers. The host only juggles slot
//! indices, so prefill chunks and single-token decode share one code path.
//!
//! GEMMs run on cuBLAS (f16 in, f32 out, f32 accumulate); everything else is
//! a cuTile kernel from `kernels.rs`.

use super::config::{
    CONV_K, HEAD_DIM, HIDDEN, INTERMEDIATE, InklingConfig, KV_DIM, MAX_BLOCK_SLOTS, MTP_BLOCK,
    MTP_TAPS, NUM_EXPERTS, NUM_HEADS, NUM_KV_HEADS, Q_DIM, REL_EXTENT, TOP_K,
};
use super::dspark::Dspark;
use super::dspark_kernels::{
    argmax_final, argmax_partial, conv_commit, conv_history, moe_group_device, rms_norm_f32out,
};
use super::kernels::{
    attention_merge_grouped, attention_prefill, attention_split_grouped, conv_state_update, depth_attn, embed_norm,
    gemm_q8_rows, gemv_q8,
    hidden_conv,
    kv_conv_cache, moe_combine, moe_down_grouped_mxfp8, moe_down_grouped_nvfp4, moe_down_mxfp8,
    moe_down_nvfp4, moe_up_grouped_mxfp8, moe_up_grouped_nvfp4, moe_up_mxfp8, moe_up_nvfp4,
    logits_select, msg_gate_apply, msg_gate_down, msg_gate_prep, q_post, rel_table, rms_norm_f16out, route_topk,
    select_reduce,
};
use super::weights::{
    self, DTensor, ExpertWeights, KV_SIDE_ROWS_MAX, LayerWeights, MessageGate, ModelWeights,
    Q8Weight, Q_SIDE_ROWS, QS_GATE, QS_REL, QS_SINK,
};
use crate::cublas::gemm_f16_f32out_raw;
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{IntoResult, sys as cu_sys};
use cutile::cuda_core::{
    Context, PinnedHostBuffer, Stream, memcpy_dtod_async, memcpy_dtoh_async, memcpy_htod_async,
};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use rand::Rng;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;

/// 256-wide chunks for kernels that parallelize over the hidden dimension.
const CHUNK: usize = 256;
const NCH: i32 = (HIDDEN / CHUNK) as i32;
/// Single-tile row width (>= H) for per-row RMS norms: one load per row.
const ROW_CH: usize = weights::MESSAGE_GATE_HALF;
/// Message gate (decode): down-projection rows and hidden columns per CTA.
const MSG_GATE_ROWS: usize = 4;
/// Chunks shorter than this use the fused `msg_gate_down`, which re-reads
/// the projection per token; longer ones norm into `gcat` and run a GEMM.
const MSG_GATE_FUSED_MAX_TOKENS: usize = 16;
const MSG_APPLY_COLS: usize = 64;
/// Chunk width for depth attention, which holds 8 block states per chunk.
const DEPTH_CH: usize = 1024;

const fn chunks(width: usize) -> i32 {
    HIDDEN.div_ceil(width) as i32
}

// Block-state slots 0..MAX_BLOCK_SLOTS: boundary layer `6 * b` stores its input
// in slot `b`; SLOT_PREV_BLOCK holds the previous pass' last loop block.
const SLOT_PREV_BLOCK: usize = MAX_BLOCK_SLOTS - 1;
/// Depth-attention outputs (up to 3 queries: q/k/v inputs of global layers).
const SLOT_BAR: usize = MAX_BLOCK_SLOTS;
/// q, k, v, mlp messages.
const SLOT_MSG: usize = SLOT_BAR + 3;
const SLOT_HA: usize = SLOT_MSG + 4;
const SLOT_HB: usize = SLOT_HA + 1;
const SLOT_RESID: usize = SLOT_HB + 1;
const SLOT_HPRE: usize = SLOT_RESID + 1;
const SLOT_HPREV: usize = SLOT_HPRE + 1;
/// Message-gated q, k, v, mlp inputs.
const SLOT_GATED: usize = SLOT_HPREV + 1;
const SLOT_TMP: usize = SLOT_GATED + 4;
const NUM_SLOTS: usize = SLOT_TMP + 1;

/// MoE GEMV tiling: BR weight rows x BK input values per step, separately
/// for gate_up (K = H) and down (K = I). Overridable with
/// `GROUT_INKLING_MOE_{UP,DOWN}_{BR,BK}`.
#[derive(Debug, Clone, Copy)]
struct MoeTiles {
    up_br: usize,
    up_bk: usize,
    down_br: usize,
    down_bk: usize,
    /// `load_pipelined` latency hint for the weight/scale loads.
    latency: usize,
}

impl MoeTiles {
    fn from_env() -> Result<Self> {
        let get = |name: &str, default: usize| -> Result<usize> {
            match std::env::var(name) {
                Ok(v) => v
                    .parse()
                    .with_context(|| format!("{name}={v} is not a number")),
                Err(_) => Ok(default),
            }
        };
        let tiles = Self {
            // Tuned end to end on an RTX 5090 (tg128): taller tiles keep
            // more weight bytes in flight per CTA; 32 x 128 ran ~20% slower.
            up_br: get("GROUT_INKLING_MOE_UP_BR", 64)?,
            up_bk: get("GROUT_INKLING_MOE_UP_BK", 256)?,
            down_br: get("GROUT_INKLING_MOE_DOWN_BR", 128)?,
            down_bk: get("GROUT_INKLING_MOE_DOWN_BK", 64)?,
            latency: get("GROUT_INKLING_MOE_LATENCY", 2)?,
        };
        ensure!(
            (1..=10).contains(&tiles.latency),
            "GROUT_INKLING_MOE_LATENCY must be in 1..=10"
        );
        for (what, br, bk, rows, k) in [
            ("up", tiles.up_br, tiles.up_bk, 2 * INTERMEDIATE, HIDDEN),
            ("down", tiles.down_br, tiles.down_bk, HIDDEN, INTERMEDIATE),
        ] {
            ensure!(
                br.is_power_of_two() && br >= 2 && rows % br == 0,
                "MoE {what} BR={br} must be a power of two dividing {rows}"
            );
            ensure!(
                bk.is_power_of_two() && bk >= 32 && k % bk == 0,
                "MoE {what} BK={bk} must be a power of two >= 32 dividing {k}"
            );
        }
        Ok(tiles)
    }
}

/// Key splits of the split-K attention used by decode and short chunks,
/// separately for global and sliding-window layers (powers of two <= 64;
/// `GROUT_INKLING_ATTN_SPLITS{,_SLIDING}` override). The decode graph fixes
/// the grid, so the split count is an upper bound: each split takes at least
/// `min_tiles` key tiles (`GROUT_INKLING_ATTN_MIN_TILES`) and the splits past
/// the last tile exit immediately.
#[derive(Debug, Clone, Copy)]
struct AttnSplits {
    global: usize,
    sliding: usize,
    min_tiles: usize,
}

impl AttnSplits {
    fn from_env() -> Result<Self> {
        let get = |name: &str, default: usize| -> Result<usize> {
            match std::env::var(name) {
                Ok(v) => v
                    .parse()
                    .with_context(|| format!("{name}={v} is not a number")),
                Err(_) => Ok(default),
            }
        };
        let splits = Self {
            global: get("GROUT_INKLING_ATTN_SPLITS", 32)?,
            sliding: get("GROUT_INKLING_ATTN_SPLITS_SLIDING", 16)?,
            min_tiles: get("GROUT_INKLING_ATTN_MIN_TILES", 1)?,
        };
        for n in [splits.global, splits.sliding] {
            ensure!(
                n.is_power_of_two() && n <= ATTN_MAX_SPLITS,
                "attention split count {n} must be a power of two <= {ATTN_MAX_SPLITS}"
            );
        }
        ensure!(splits.min_tiles >= 1, "GROUT_INKLING_ATTN_MIN_TILES must be >= 1");
        Ok(splits)
    }
}

const ATTN_BN: usize = 64;
const ATTN_MAX_SPLITS: usize = 64;
/// Row tiles of `attention_split_grouped`: `t * group` rows padded to one of
/// these (chunks shorter than `PREFILL_ATTN_MIN_TOKENS`).
const ATTN_GROUP_BMS: [usize; 3] = [16, 32, 64];
/// Chunks of at least this many tokens use the tensor-core prefill attention;
/// shorter ones use split-K `attention_split_grouped` + `attention_merge_grouped`.
const PREFILL_ATTN_MIN_TOKENS: usize = 16;
const PREFILL_ATTN_BM: usize = 64;
const PREFILL_ATTN_BN: usize = 64;

/// Chunks of at least this many tokens use the expert-grouped tensor-core
/// MoE kernels; smaller ones (decode) use the per-assignment GEMVs.
const GROUPED_MOE_MIN_TOKENS: usize = 8;
/// Assignments per expert group (the MMA's N dimension).
const MOE_GROUP: usize = 16;
/// Expert assignments of a verify chunk (`moe_group_device` handles at most
/// this many, with at most `MOE_GROUP` tokens).
const VERIFY_ASSIGN: usize = MTP_BLOCK * TOP_K;
/// Group size (MMA N) of the verify MoE: a token picks an expert at most
/// once, so an expert gets at most `MTP_BLOCK` verify assignments.
const VERIFY_MOE_GROUP: usize = MTP_BLOCK;
/// Grouped-MoE weight rows per CTA and NVFP4 K step.
const MOE_GROUPED_BR: usize = 64;
const MOE_GROUPED_BK: usize = 64;

/// `gemv_q8` K step (divides every Q8_0 weight's K) and load latency hint.
const Q8_BK: usize = 256;
const Q8_LATENCY: usize = 2;
/// `gemm_q8_rows`: rows per call (the MMA's N) and weight rows per CTA.
pub(super) const Q8_ROWS: usize = MTP_BLOCK;
const Q8_ROWS_BR: usize = 64;

/// Vocabulary entries per CTA in the first next-token selection stage.
const SELECT_BS: usize = 1024;

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("kernel `{name}` failed: {e:?}")
}

/// A CUDA graph captured and replayed through the driver API directly.
///
/// `cuda_async`'s `CudaGraph::launch` re-acquires an access lease on every
/// buffer the graph touches on each replay (about a thousand allocations
/// here: activations plus every weight tensor), which cost ~0.3 ms of host
/// time per decode step. The engine owns all of those buffers for its whole
/// lifetime and runs everything on one stream, so it does not need that
/// tracking.
pub(super) struct RawGraph {
    graph: cu_sys::CUgraph,
    exec: cu_sys::CUgraphExec,
}

// SAFETY: opaque driver handles; the driver API is thread safe.
unsafe impl Send for RawGraph {}
unsafe impl Sync for RawGraph {}

impl RawGraph {
    /// Captures the work `record` enqueues on `stream`. The work does not run.
    pub(super) fn capture(
        stream: &Arc<Stream>,
        record: impl FnOnce(&ExecutionContext) -> Result<()>,
    ) -> Result<Self> {
        let ctx = ExecutionContext::new(stream.clone());
        unsafe {
            stream
                .begin_capture(cu_sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED)
                .map_err(|e| anyhow!("begin capture failed: {e:?}"))?;
        }
        let recorded = record(&ctx);
        let ended = unsafe { stream.end_capture() };
        let graph = match (recorded, ended) {
            (Ok(()), Ok(g)) if !g.is_null() => g,
            (Ok(()), Ok(_)) => bail!("cuStreamEndCapture returned a null graph"),
            (Err(e), Ok(g)) => {
                if !g.is_null() {
                    unsafe {
                        let _ = cu_sys::cuGraphDestroy(g);
                    }
                }
                return Err(e.context("decode graph capture failed"));
            }
            (Err(e), Err(_)) => return Err(e.context("decode graph capture failed")),
            (Ok(()), Err(e)) => bail!("end capture failed: {e:?}"),
        };
        let mut exec = std::mem::MaybeUninit::<cu_sys::CUgraphExec>::uninit();
        unsafe {
            if let Err(e) = cu_sys::cuGraphInstantiateWithFlags(exec.as_mut_ptr(), graph, 0).result() {
                let _ = cu_sys::cuGraphDestroy(graph);
                bail!("graph instantiate failed: {e:?}");
            }
        }
        let g = Self {
            graph,
            exec: unsafe { exec.assume_init() },
        };
        unsafe { cu_sys::cuGraphUpload(g.exec, stream.cu_stream()).result() }
            .map_err(|e| anyhow!("graph upload failed: {e:?}"))?;
        stream
            .synchronize()
            .map_err(|e| anyhow!("stream sync failed: {e:?}"))?;
        // Idle stream: dropping the context releases its capture-time leases.
        drop(ctx);
        Ok(g)
    }

    /// # Safety
    /// Every buffer the graph references must still be alive.
    pub(super) unsafe fn launch(&self, stream: &Stream) -> Result<()> {
        unsafe { cu_sys::cuGraphLaunch(self.exec, stream.cu_stream()).result() }
            .map_err(|e| anyhow!("graph launch failed: {e:?}"))
    }
}

impl Drop for RawGraph {
    fn drop(&mut self) {
        unsafe {
            let _ = cu_sys::cuGraphExecDestroy(self.exec);
            let _ = cu_sys::cuGraphDestroy(self.graph);
        }
    }
}

/// Rows of conv-input history a verify records per conv: the 3 state rows
/// plus one per verified token.
pub(super) const HIST_ROWS: usize = CONV_K - 1 + MTP_BLOCK;
/// Vocabulary columns per `argmax_partial` block.
pub(super) const ARGMAX_BR: usize = 1024;
/// Partial maxima reduced per `argmax_final` chunk.
pub(super) const ARGMAX_NP: usize = 1024;

/// Per-cache-slot conv states: ping-pong pairs indexed by `parity`, `[3, C]`
/// f32 each. They are views into `Buffers::conv_kv` / `conv_hid` (see
/// `conv_block`) so one kernel can roll back all of them after a verify.
struct ConvStates {
    k: [DTensor<f32>; 2],
    v: [DTensor<f32>; 2],
    attn: [DTensor<f32>; 2],
    mlp: [DTensor<f32>; 2],
}

/// Row block (of 3 rows) of conv `which` (0 = k / attn, 1 = v / mlp) of
/// cache slot `ci` at `parity` in `conv_kv` / `conv_hid`.
fn conv_block(n_cache: usize, parity: usize, ci: usize, which: usize) -> usize {
    (parity * n_cache + ci) * 2 + which
}

/// What a forward pass produces besides the next-token logits.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct FwdMode {
    /// Record the draft's target features in `Buffers::taps`.
    pub taps: bool,
    /// Speculative verify: logits and device argmax for every row, conv
    /// inputs recorded for `commit` instead of advancing the conv states,
    /// and the capturable per-assignment MoE path.
    pub verify: bool,
}

pub(super) struct Buffers {
    /// `[NUM_SLOTS * t_max, H]` and the same storage as `[NUM_SLOTS, t_max, H]`.
    st: DTensor<f32>,
    st3: DTensor<f32>,
    qs: DTensor<f32>,
    /// Key/value projection outputs: `[t_max, KV_DIM]` for sliding layers,
    /// `[t_max, KV_DIM + KV_DYN_COLS]` for global layers (dynamic conv taps).
    ks_static: DTensor<f32>,
    vs_static: DTensor<f32>,
    ks_dynamic: DTensor<f32>,
    vs_dynamic: DTensor<f32>,
    /// `[3 * t_max, H]` f16 GEMM inputs (q, k, v / MLP input in row block 0).
    xin: DTensor<f16>,
    q16: DTensor<f16>,
    rel: DTensor<f32>,
    attn16: DTensor<f16>,
    /// Split-K attention partials for chunks shorter than
    /// `PREFILL_ATTN_MIN_TOKENS`, one set of views per `ATTN_GROUP_BMS` row
    /// tile: `[KV heads * ATTN_MAX_SPLITS, BM, HEAD_DIM]`
    /// value accumulators and `[KV heads * ATTN_MAX_SPLITS, BM]` running
    /// max / sum.
    attn_parts: Vec<AttnParts>,
    router_logits: DTensor<f32>,
    topk_idx: DTensor<i32>,
    topk_idx_flat: DTensor<i32>,
    topk_w: DTensor<f32>,
    /// Identity assignment order for the decode GEMVs.
    order: DTensor<i32>,
    /// Prefill: assignments sorted by expert, and `(expert, start, count, _)`
    /// groups of at most `MOE_GROUP` consecutive entries.
    sorted_order: DTensor<i32>,
    groups: DTensor<i32>,
    act16: DTensor<f16>,
    expert_out: DTensor<f32>,
    /// `[t_max, 2 * ROW_CH]` f16 message-gate GEMM input (prefill): `rms(h)`
    /// and `rms(message)` each zero-padded to `ROW_CH` columns.
    gcat: DTensor<f16>,
    g64: DTensor<f32>,
    pub(super) ids: DTensor<u32>,
    /// `[1]` position of the chunk's first token (read by the kernels).
    pub(super) pos: DTensor<i32>,
    /// `[MTP_BLOCK, vocab]` logits. Outside verify only row 0 is written, and
    /// `logits_select` softcaps it in place; verify rows stay raw. `logits1`
    /// is row 0 as `[vocab]`.
    pub(super) logits: DTensor<f32>,
    logits1: DTensor<f32>,
    /// Next-token selection: per-block winners, `[inv_temp bits, seed]`, and
    /// the selected token id.
    sel_val: DTensor<f32>,
    sel_idx: DTensor<i32>,
    samp: DTensor<i32>,
    next: DTensor<u32>,
    /// Device argmax of each verify row.
    pub(super) vids: DTensor<u32>,
    /// `argmax_partial` per-block maxima `[MTP_BLOCK, nb]`.
    am_v: DTensor<f32>,
    am_i: DTensor<i32>,
    /// Draft features `[MTP_TAPS, t_max, H]`: the partial-block hidden state at
    /// the input of the first three tapped layer visits, then the final-norm
    /// output.
    pub(super) taps: DTensor<f32>,
    /// `taps` as `[MTP_TAPS * t_max, H]`.
    taps2: DTensor<f32>,
    /// All conv states, `[(2 * n_cache * 2) * 3, C]` (see `conv_block`).
    conv_kv: DTensor<f32>,
    conv_hid: DTensor<f32>,
    /// Verify conv-input history, `[(n_cache * 2) * HIST_ROWS, C]`.
    hist_kv: DTensor<f32>,
    hist_hid: DTensor<f32>,
    /// Small per-round scalars for the draft and commit kernels (see `dspark.rs`).
    pub(super) spec: DTensor<i32>,
}

struct AttnParts {
    bm: usize,
    acc: DTensor<f32>,
    m: DTensor<f32>,
    l: DTensor<f32>,
}

/// Page-locked staging buffers, so per-step copies are truly asynchronous.
/// Each is rewritten only after the stream has synchronized past the copy
/// that last read or wrote it (every public engine call ends synchronized).
struct HostStaging {
    ids: PinnedHostBuffer<u32>,
    pos: PinnedHostBuffer<i32>,
    samp: PinnedHostBuffer<i32>,
    next: PinnedHostBuffer<u32>,
    logits: PinnedHostBuffer<f32>,
}

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        // generation_config.json: do_sample with temperature 1.0.
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
        }
    }
}

pub struct InklingOutput {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub prompt_elapsed: Duration,
    pub decode_elapsed: Duration,
    /// Speculative decoding: verify rounds run and draft tokens accepted.
    pub spec_rounds: usize,
    pub spec_accepted: usize,
}

impl InklingOutput {
    pub fn prompt_tps(&self) -> f64 {
        self.prompt_tokens as f64 / self.prompt_elapsed.as_secs_f64().max(1e-9)
    }
    /// Mean tokens committed per speculative round (accepted drafts + bonus).
    pub fn mean_accepted_len(&self) -> Option<f64> {
        (self.spec_rounds > 0)
            .then(|| (self.spec_accepted + self.spec_rounds) as f64 / self.spec_rounds as f64)
    }

    pub fn decode_tps(&self) -> f64 {
        // The first generated token comes from the prefill logits.
        let steps = self.token_ids.len().saturating_sub(1);
        steps as f64 / self.decode_elapsed.as_secs_f64().max(1e-9)
    }
}

pub struct InklingEngine {
    pub(super) cfg: InklingConfig,
    pub(super) w: ModelWeights,
    pub(super) tokenizer: Tokenizer,
    model_dir: PathBuf,
    pub(super) stream: Arc<Stream>,
    pub(super) t_max: usize,
    pub(super) max_seq: usize,
    pub(super) b: Buffers,
    kv: Vec<(DTensor<f16>, DTensor<f16>)>,
    conv: Vec<ConvStates>,
    pub(super) parity: usize,
    /// Tokens already in the caches.
    pub(super) pos: usize,
    sampling: Option<SamplingParams>,
    reasoning_effort: f32,
    chat_template: bool,
    identity_order: Vec<i32>,
    host: HostStaging,
    /// `logits_select` blocks and the power-of-two `select_reduce` width.
    sel_blocks: usize,
    sel_nb: usize,
    /// Decode CUDA graphs indexed by conv-state parity (captured lazily).
    decode_graphs: Vec<RawGraph>,
    /// Set once an eager decode step has JIT-compiled every decode kernel.
    decode_warm: bool,
    pub(super) use_cuda_graphs: bool,
    moe_tiles: MoeTiles,
    attn_splits: AttnSplits,
    /// Layer visits whose input `h` is tapped for the draft (the fourth tap
    /// is the final-norm output).
    tap_visits: [usize; MTP_TAPS - 1],
    /// Verify uses the expert-grouped MoE kernels with device-side grouping
    /// (`GROUT_INKLING_VERIFY_MOE=gemv` selects the per-assignment GEMVs).
    verify_grouped_moe: bool,
    /// The DSpark draft head, when loaded (`load_mtp`).
    pub(super) dspark: Option<Dspark>,
    /// Lazily captured speculative-round graphs (see `dspark.rs`).
    pub(super) spec_graphs: super::dspark::SpecGraphs,
    /// Host staging for `b.spec` and readbacks.
    pub(super) spec_host: Vec<i32>,
}

impl InklingEngine {
    /// Loads the model. `t_max` bounds the prefill chunk (and activation
    /// buffers); `max_seq` sizes the KV caches.
    pub fn load(model_dir: &Path, max_seq: usize, t_max: usize) -> Result<Self> {
        let cfg = InklingConfig::from_model_dir(model_dir)?;
        let lc = &cfg.text.loop_config;
        let block = cfg.text.n_layers_per_attn_res_block;
        // The message source is the previous pass' block states after the
        // first loop block (transformers' `num_pre_loop_blocks + 1`); this
        // engine keeps exactly one of them in SLOT_PREV_BLOCK.
        ensure!(
            lc.num_passes == 1 || (lc.core_end - lc.core_start) / block == 2,
            "message passing needs exactly two attention-residual blocks per loop pass"
        );
        ensure!(
            cfg.text.num_hidden_layers / block <= SLOT_PREV_BLOCK,
            "too many blocks for slot layout"
        );
        ensure!(
            t_max > 0 && max_seq > 0,
            "t_max and max_seq must be positive"
        );
        // Activation buffers come in whole `gemm_q8_rows` row tiles.
        let t_max = t_max.next_multiple_of(Q8_ROWS);

        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("failed to load tokenizer.json: {e}"))?;

        let device = Context::new(0).map_err(|e| anyhow!("CUDA init failed: {e:?}"))?;
        let stream = device
            .new_stream()
            .map_err(|e| anyhow!("stream creation failed: {e:?}"))?;

        let t0 = Instant::now();
        let w = weights::load(model_dir, &cfg, &stream)?;
        eprintln!(
            "inkling: weights loaded in {:.1}s",
            t0.elapsed().as_secs_f64()
        );

        let zeros_f32 = |shape: &[usize]| -> Result<DTensor<f32>> {
            Ok(Arc::new(
                api::zeros::<f32>(shape)
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("alloc: {e:?}"))?,
            ))
        };
        let zeros_f16 = |shape: &[usize]| -> Result<DTensor<f16>> {
            Ok(Arc::new(
                api::zeros::<f16>(shape)
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("alloc: {e:?}"))?,
            ))
        };
        let zeros_i32 = |shape: &[usize]| -> Result<DTensor<i32>> {
            Ok(Arc::new(
                api::zeros::<i32>(shape)
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("alloc: {e:?}"))?,
            ))
        };
        let st = zeros_f32(&[NUM_SLOTS * t_max, HIDDEN])?;
        let st3 = st
            .reinterpret::<f32>(&[NUM_SLOTS, t_max, HIDDEN])
            .map_err(|e| anyhow!("{e:?}"))?;
        let topk_idx = zeros_i32(&[t_max, TOP_K])?;
        let topk_idx_flat = topk_idx
            .reinterpret::<i32>(&[t_max * TOP_K])
            .map_err(|e| anyhow!("{e:?}"))?;
        let attn_splits = AttnSplits::from_env()?;
        let taps = zeros_f32(&[MTP_TAPS, t_max, HIDDEN])?;
        let part_rows = NUM_KV_HEADS * ATTN_MAX_SPLITS;
        let bm_max = *ATTN_GROUP_BMS.last().unwrap();
        ensure!(
            (PREFILL_ATTN_MIN_TOKENS - 1) * (NUM_HEADS / NUM_KV_HEADS) <= bm_max,
            "grouped attention row tile too small"
        );
        let attn_parts = ATTN_GROUP_BMS
            .iter()
            .map(|&bm| {
                Ok(AttnParts {
                    bm,
                    acc: zeros_f32(&[part_rows, bm, HEAD_DIM])?,
                    m: zeros_f32(&[part_rows, bm])?,
                    l: zeros_f32(&[part_rows, bm])?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let vocab = cfg.text.unpadded_vocab_size;
        let sel_blocks = vocab.div_ceil(SELECT_BS);
        let sel_nb = sel_blocks.next_power_of_two();
        let logits = zeros_f32(&[MTP_BLOCK, vocab])?;
        // Row 0 as `[vocab]`; `b.logits` owns the storage for the view's life.
        let logits1 = Arc::new(unsafe {
            Tensor::<f32>::borrow_raw_parts(
                dptr(&logits),
                logits.context().clone(),
                vec![vocab as i32],
                vec![1],
            )
        });
        let b = Buffers {
            st,
            st3,
            qs: zeros_f32(&[t_max, Q_SIDE_ROWS])?,
            ks_static: zeros_f32(&[t_max, KV_DIM])?,
            vs_static: zeros_f32(&[t_max, KV_DIM])?,
            ks_dynamic: zeros_f32(&[t_max, KV_SIDE_ROWS_MAX])?,
            vs_dynamic: zeros_f32(&[t_max, KV_SIDE_ROWS_MAX])?,
            xin: zeros_f16(&[3 * t_max, HIDDEN])?,
            q16: zeros_f16(&[t_max, NUM_HEADS, HEAD_DIM])?,
            rel: zeros_f32(&[t_max, NUM_HEADS, REL_EXTENT])?,
            attn16: zeros_f16(&[t_max, Q_DIM])?,
            attn_parts,
            router_logits: zeros_f32(&[t_max, NUM_EXPERTS])?,
            topk_idx,
            topk_idx_flat,
            topk_w: zeros_f32(&[t_max, TOP_K])?,
            order: zeros_i32(&[t_max * TOP_K])?,
            sorted_order: zeros_i32(&[t_max * TOP_K])?,
            groups: zeros_i32(&[t_max * TOP_K, 4])?,
            act16: zeros_f16(&[t_max * TOP_K, INTERMEDIATE])?,
            expert_out: zeros_f32(&[t_max * TOP_K, HIDDEN])?,
            gcat: zeros_f16(&[t_max, 2 * ROW_CH])?,
            g64: zeros_f32(&[t_max, super::config::GATE_RANK])?,
            ids: Arc::new(
                api::zeros::<u32>(&[t_max])
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("alloc: {e:?}"))?,
            ),
            pos: zeros_i32(&[1])?,
            logits,
            logits1,
            sel_val: zeros_f32(&[sel_nb])?,
            sel_idx: zeros_i32(&[sel_nb])?,
            samp: zeros_i32(&[2])?,
            next: Arc::new(
                api::zeros::<u32>(&[1])
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("alloc: {e:?}"))?,
            ),
            vids: Arc::new(
                api::zeros::<u32>(&[MTP_BLOCK])
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("alloc: {e:?}"))?,
            ),
            am_v: zeros_f32(&[MTP_BLOCK, vocab.div_ceil(ARGMAX_BR)])?,
            am_i: zeros_i32(&[MTP_BLOCK, vocab.div_ceil(ARGMAX_BR)])?,
            taps2: taps
                .reinterpret::<f32>(&[MTP_TAPS * t_max, HIDDEN])
                .map_err(|e| anyhow!("{e:?}"))?,
            taps,
            conv_kv: zeros_f32(&[2 * cfg.num_cache_layers() * 2 * (CONV_K - 1), KV_DIM])?,
            conv_hid: zeros_f32(&[2 * cfg.num_cache_layers() * 2 * (CONV_K - 1), HIDDEN])?,
            hist_kv: zeros_f32(&[cfg.num_cache_layers() * 2 * HIST_ROWS, KV_DIM])?,
            hist_hid: zeros_f32(&[cfg.num_cache_layers() * 2 * HIST_ROWS, HIDDEN])?,
            spec: zeros_i32(&[8])?,
        };
        let pinned_err = |e| anyhow!("pinned host alloc failed: {e:?}");
        let cu = stream.context();
        let host = HostStaging {
            ids: PinnedHostBuffer::zeroed(cu, t_max).map_err(pinned_err)?,
            pos: PinnedHostBuffer::zeroed(cu, 1).map_err(pinned_err)?,
            samp: PinnedHostBuffer::zeroed(cu, 2).map_err(pinned_err)?,
            next: PinnedHostBuffer::zeroed(cu, 1).map_err(pinned_err)?,
            logits: PinnedHostBuffer::zeroed(cu, vocab).map_err(pinned_err)?,
        };

        let n_cache = cfg.num_cache_layers();
        // `[3, C]` views of the shared conv-state buffers. The engine owns
        // the buffers (`b.conv_kv` / `b.conv_hid`) for as long as the views.
        let state_view = |all: &DTensor<f32>, c: usize, block: usize| -> DTensor<f32> {
            let rows = CONV_K - 1;
            let ptr = dptr(all) + (block * rows * c * 4) as u64;
            Arc::new(unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    ptr,
                    all.context().clone(),
                    vec![rows as i32, c as i32],
                    vec![c as i32, 1],
                )
            })
        };
        let mut kv = Vec::with_capacity(n_cache);
        let mut conv = Vec::with_capacity(n_cache);
        for ci in 0..n_cache {
            kv.push((
                zeros_f16(&[NUM_KV_HEADS, max_seq, HEAD_DIM])?,
                zeros_f16(&[NUM_KV_HEADS, max_seq, HEAD_DIM])?,
            ));
            let pair = |all: &DTensor<f32>, c: usize, which: usize| -> [DTensor<f32>; 2] {
                [0, 1].map(|par| state_view(all, c, conv_block(n_cache, par, ci, which)))
            };
            conv.push(ConvStates {
                k: pair(&b.conv_kv, KV_DIM, 0),
                v: pair(&b.conv_kv, KV_DIM, 1),
                attn: pair(&b.conv_hid, HIDDEN, 0),
                mlp: pair(&b.conv_hid, HIDDEN, 1),
            });
        }
        let kv_bytes = n_cache * 2 * NUM_KV_HEADS * max_seq * HEAD_DIM * 2;
        eprintln!(
            "inkling: {n_cache} KV caches x {max_seq} tokens = {:.2} GiB; prefill chunk {t_max}",
            kv_bytes as f64 / (1u64 << 30) as f64
        );

        let identity_order: Vec<i32> = (0..(t_max * TOP_K) as i32).collect();
        let tap_visits = match &cfg.mtp {
            Some(m) if m.target_layer_ids.len() == MTP_TAPS => {
                [m.target_layer_ids[0], m.target_layer_ids[1], m.target_layer_ids[2]]
            }
            _ => [usize::MAX; MTP_TAPS - 1],
        };
        let engine = Self {
            cfg,
            w,
            tokenizer,
            model_dir: model_dir.to_path_buf(),
            stream,
            t_max,
            max_seq,
            b,
            kv,
            conv,
            parity: 0,
            pos: 0,
            sampling: None,
            reasoning_effort: 0.9,
            chat_template: true,
            identity_order,
            host,
            sel_blocks,
            sel_nb,
            decode_graphs: Vec::new(),
            decode_warm: false,
            use_cuda_graphs: true,
            moe_tiles: MoeTiles::from_env()?,
            attn_splits,
            tap_visits,
            verify_grouped_moe: std::env::var("GROUT_INKLING_VERIFY_MOE").as_deref() != Ok("gemv"),
            dspark: None,
            spec_graphs: Default::default(),
            spec_host: vec![0; 8],
        };
        engine.upload_order(&engine.identity_order)?;
        engine.sync()?;
        Ok(engine)
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn config(&self) -> &InklingConfig {
        &self.cfg
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn set_sampling(&mut self, sampling: Option<SamplingParams>) {
        self.sampling = sampling;
    }

    pub fn set_chat_template_enabled(&mut self, enabled: bool) {
        self.chat_template = enabled;
    }

    /// Thinking effort written into the chat template's system preamble
    /// (`0.0..=0.99`; the template's default is 0.9).
    pub fn set_reasoning_effort(&mut self, effort: f32) -> Result<()> {
        ensure!(
            (0.0..=0.99).contains(&effort),
            "reasoning effort must be in [0.0, 0.99]"
        );
        self.reasoning_effort = effort;
        Ok(())
    }

    /// Runs eager work on a fresh `ExecutionContext` and synchronizes, so
    /// the context's buffer leases are released when it drops (see
    /// `forward_chunk`).
    pub(super) fn eager<R>(&self, f: impl FnOnce(&ExecutionContext) -> Result<R>) -> Result<R> {
        let ctx = ExecutionContext::new(self.stream.clone());
        let r = f(&ctx)?;
        self.sync()?;
        drop(ctx);
        Ok(r)
    }

    pub(super) fn sync(&self) -> Result<()> {
        self.stream
            .synchronize()
            .map_err(|e| anyhow!("stream sync failed: {e:?}"))
    }

    /// Renders the chat template for a single user turn, matching
    /// `chat_template.jinja` with `add_generation_prompt=True` (which adds
    /// nothing: the model emits `<|message_model|>` itself).
    pub fn render_prompt(&self, prompt: &str) -> String {
        if !self.chat_template {
            return prompt.to_string();
        }
        let effort = if self.reasoning_effort == 0.0 {
            "0".to_string()
        } else {
            format!("{}", self.reasoning_effort)
        };
        format!(
            "<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>\
             <|message_user|><|content_text|>{prompt}<|end_message|>"
        )
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!("tokenization failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Clears the caches so the next call starts a new sequence.
    pub fn reset(&mut self) -> Result<()> {
        for t in [&self.b.conv_kv, &self.b.conv_hid] {
            unsafe {
                let bytes = t.shape().iter().map(|&d| d as usize).product::<usize>() * 4;
                cutile::cuda_core::memset_d8_async(dptr(t), 0, bytes, &self.stream)
                    .map_err(|e| anyhow!("memset failed: {e:?}"))?;
            }
        }
        self.pos = 0;
        self.parity = 0;
        self.sync()
    }

    fn upload_order(&self, order: &[i32]) -> Result<()> {
        unsafe {
            memcpy_htod_async(
                dptr(&self.b.order),
                order.as_ptr(),
                order.len(),
                &self.stream,
            )
            .map_err(|e| anyhow!("order H2D failed: {e:?}"))?;
        }
        // The host slice must outlive the async copy.
        self.sync()
    }

    fn copy_slot(&self, dst: usize, src: usize, t: usize) -> Result<()> {
        if dst == src {
            return Ok(());
        }
        let row_bytes = (HIDDEN * 4) as u64;
        let base = dptr(&self.b.st);
        unsafe {
            memcpy_dtod_async::<u8>(
                base + (dst * self.t_max) as u64 * row_bytes,
                base + (src * self.t_max) as u64 * row_bytes,
                t * HIDDEN * 4,
                &self.stream,
            )
            .map_err(|e| anyhow!("slot copy failed: {e:?}"))
        }
    }

    fn slot_row0(&self, slot: usize) -> i32 {
        (slot * self.t_max) as i32
    }

    /// `out[n, m] = x[n, k] · w[m, k]^T`, f32 out. `x_row0` offsets into a
    /// row-major f16 input with `k` columns.
    pub(super) fn gemm(
        &self,
        ctx: &ExecutionContext,
        w: &Tensor<f16>,
        m: usize,
        k: usize,
        x: &Tensor<f16>,
        x_row0: usize,
        n: usize,
        out_ptr: u64,
    ) -> Result<()> {
        let x_ptr = dptr(x) + (x_row0 * k * 2) as u64;
        unsafe { gemm_f16_f32out_raw(ctx, dptr(w), x_ptr, out_ptr, m, n, k) }
    }

    /// `out[out_row0 + i, :] = x[x_row0 + i, :] · w^T` for `i < n`: the Q8_0
    /// GEMV for a single token (decode), `gemm_q8_rows` for up to `Q8_ROWS`
    /// tokens (speculative verify, short prefill tails), cuBLAS on the f16
    /// weights for longer chunks. Keeping short chunks on Q8_0 keeps verify
    /// numerically close to decode (and halves its dense weight reads).
    ///
    /// `gemm_q8_rows` writes whole `Q8_ROWS`-row tiles: rows `n..Q8_ROWS` of
    /// `out` past the chunk receive junk, so every `out` here is a per-chunk
    /// scratch buffer of at least `Q8_ROWS` rows.
    #[allow(clippy::too_many_arguments)]
    fn proj(
        &self,
        ctx: &ExecutionContext,
        w16: Option<&Tensor<f16>>,
        q8: &Q8Weight,
        x: &Tensor<f16>,
        x_row0: usize,
        n: usize,
        out: &Tensor<f32>,
        out_row0: usize,
    ) -> Result<()> {
        let (m, k) = (q8.rows, q8.cols);
        debug_assert_eq!(x.shape()[1] as usize, k);
        debug_assert_eq!(out.shape()[1] as usize, m);
        if n > 1 && (n <= Q8_ROWS || w16.is_none()) {
            ensure!(
                n <= Q8_ROWS && x_row0 % Q8_ROWS == 0 && out_row0 % Q8_ROWS == 0,
                "Q8_0 rows GEMM for {n} rows at x row {x_row0}, out row {out_row0}"
            );
            return self.gemm_q8_rows(ctx, q8, x, x_row0 / Q8_ROWS, out, out_row0 / Q8_ROWS);
        }
        if n == 1 {
            // Rows per CTA, measured on an RTX 5090 (`inkling_gemv_bench`):
            // k/v (1056 rows) 8, o_proj (2304) 16, q_side (6552) 64,
            // unembedding (200K) 32.
            let br = match m {
                0..=2047 => 8,
                2048..=4095 => 16,
                4096..=65535 => 64,
                _ => 32,
            };
            unsafe {
                gemv_q8(
                    out,
                    x,
                    &*q8.q,
                    &*q8.s,
                    x_row0 as i32,
                    out_row0 as i32,
                    (k / Q8_BK) as i32,
                )
                .generics(vec![
                    br.to_string(),
                    Q8_BK.to_string(),
                    (Q8_BK / 32).to_string(),
                    Q8_LATENCY.to_string(),
                ])
                .grid((m.div_ceil(br) as u32, 1, 1))
                .execute(ctx)
            }
            .map_err(kerr("gemv_q8"))?;
            return Ok(());
        }
        let out_ptr = dptr(out) + (out_row0 * m * 4) as u64;
        self.gemm(ctx, w16.unwrap(), m, k, x, x_row0, n, out_ptr)
    }

    /// `gemm_q8_rows` over `Q8_ROWS`-row tile `x_tile` of `x` into tile
    /// `out_tile` of `out`.
    pub(super) fn gemm_q8_rows(
        &self,
        ctx: &ExecutionContext,
        q8: &Q8Weight,
        x: &Tensor<f16>,
        x_tile: usize,
        out: &Tensor<f32>,
        out_tile: usize,
    ) -> Result<()> {
        let (m, k) = (q8.rows, q8.cols);
        unsafe {
            gemm_q8_rows(out, x, &*q8.q, &*q8.s, x_tile as i32, out_tile as i32, (k / Q8_BK) as i32)
                .generics(vec![
                    Q8_ROWS_BR.to_string(),
                    Q8_BK.to_string(),
                    (Q8_BK / 32).to_string(),
                    Q8_ROWS.to_string(),
                ])
                .grid((m.div_ceil(Q8_ROWS_BR) as u32, 1, 1))
                .execute(ctx)
        }
        .map_err(kerr("gemm_q8_rows"))?;
        Ok(())
    }

    fn depth_attn(
        &self,
        ctx: &ExecutionContext,
        queries: &Tensor<f32>,
        nq: usize,
        block_mask: u32,
        partial: usize,
        out_slot0: usize,
        t: usize,
    ) -> Result<()> {
        unsafe {
            depth_attn(
                &*self.b.st3,
                queries,
                block_mask as i32,
                partial as i32,
                out_slot0 as i32,
                chunks(DEPTH_CH),
                1.0 / HIDDEN as f32,
                1.0e-6f32,
                1.0 / (HIDDEN as f32).sqrt(),
            )
            .generics(vec![DEPTH_CH.to_string()])
            .grid((t as u32, nq as u32, 1))
            .execute(ctx)
        }
        .map_err(kerr("depth_attn"))?;
        Ok(())
    }

    fn rms_norm(
        &self,
        ctx: &ExecutionContext,
        src_slot: usize,
        w: &Tensor<f16>,
        out_block: usize,
        t: usize,
    ) -> Result<()> {
        unsafe {
            rms_norm_f16out(
                &*self.b.xin,
                &*self.b.st,
                w,
                self.slot_row0(src_slot),
                (out_block * self.t_max) as i32,
                chunks(ROW_CH),
                1.0 / HIDDEN as f32,
                self.cfg.text.rms_norm_eps,
            )
            .generics(vec![ROW_CH.to_string()])
            .grid((t as u32, 1, 1))
            .execute(ctx)
        }
        .map_err(kerr("rms_norm_f16out"))?;
        Ok(())
    }

    /// `Inkling2LoopMessageGate(h, message)` into `out_slot`.
    fn message_gate(
        &self,
        ctx: &ExecutionContext,
        gate: &MessageGate,
        h_slot: usize,
        m_slot: usize,
        out_slot: usize,
        t: usize,
    ) -> Result<()> {
        let rank = super::config::GATE_RANK;
        if t < MSG_GATE_FUSED_MAX_TOKENS {
            unsafe {
                msg_gate_down(
                    &*self.b.g64,
                    &*self.b.st,
                    &*gate.down,
                    self.slot_row0(h_slot),
                    self.slot_row0(m_slot),
                    NCH,
                    (ROW_CH / CHUNK) as i32,
                    1.0 / HIDDEN as f32,
                    self.cfg.text.rms_norm_eps,
                )
                .generics(vec![MSG_GATE_ROWS.to_string()])
                .grid((t as u32, (rank / MSG_GATE_ROWS) as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("msg_gate_down"))?;
        } else {
            unsafe {
                msg_gate_prep(
                    &*self.b.gcat,
                    &*self.b.st,
                    self.slot_row0(h_slot),
                    self.slot_row0(m_slot),
                    chunks(ROW_CH),
                    1.0 / HIDDEN as f32,
                    self.cfg.text.rms_norm_eps,
                )
                .generics(vec![ROW_CH.to_string()])
                .grid((t as u32, 1, 1))
                .execute(ctx)
            }
            .map_err(kerr("msg_gate_prep"))?;
            self.gemm(
                ctx,
                &gate.down,
                rank,
                2 * ROW_CH,
                &self.b.gcat,
                0,
                t,
                dptr(&self.b.g64),
            )?;
        }
        // Narrow column tiles spread a decode token over more CTAs; prefill
        // has enough tokens and prefers wide ones.
        let apply_cols = if t < MSG_GATE_FUSED_MAX_TOKENS { MSG_APPLY_COLS } else { CHUNK };
        unsafe {
            msg_gate_apply(
                &*self.b.st,
                &*self.b.st,
                &*self.b.g64,
                &*gate.forget,
                &*gate.gain,
                self.slot_row0(h_slot),
                self.slot_row0(m_slot),
                self.slot_row0(out_slot),
            )
            .generics(vec![apply_cols.to_string()])
            .grid((t as u32, (HIDDEN / apply_cols) as u32, 1))
            .execute(ctx)
        }
        .map_err(kerr("msg_gate_apply"))?;
        Ok(())
    }

    /// Advances a conv state by `t` inputs (ping-pong `old` -> `new`), or in
    /// verify mode records `old` plus the inputs as history `hist_conv` (the
    /// conv index `ci * 2 + which`) of `hist` for `commit`.
    #[allow(clippy::too_many_arguments)]
    fn conv_state_update(
        &self,
        ctx: &ExecutionContext,
        new: &Tensor<f32>,
        old: &Tensor<f32>,
        src: &Tensor<f32>,
        src_row0: i32,
        channels: usize,
        t: usize,
        verify: Option<(&Tensor<f32>, usize)>,
    ) -> Result<()> {
        if let Some((hist, hist_conv)) = verify {
            unsafe {
                conv_history(
                    hist,
                    old,
                    src,
                    (hist_conv * HIST_ROWS) as i32,
                    src_row0,
                    t as i32,
                )
                .grid(((channels / 128) as u32, 1, 1))
                .execute(ctx)
            }
            .map_err(kerr("conv_history"))?;
            return Ok(());
        }
        unsafe {
            conv_state_update(new, old, src, src_row0, 0i32, t as i32)
                .grid(((channels / 128) as u32, 1, 1))
                .execute(ctx)
        }
        .map_err(kerr("conv_state_update"))?;
        Ok(())
    }

    /// One decoder layer application (`Inkling2Loop{Sliding,Full}{,Loop}DecoderLayer`).
    /// Reads the layer input from `h_slot`, writes the output to `out_slot`,
    /// and returns the block mask after the layer.
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        ctx: &ExecutionContext,
        l: usize,
        pass: usize,
        h_slot: usize,
        out_slot: usize,
        block_mask: u32,
        t: usize,
        verify: bool,
    ) -> Result<u32> {
        let cfg = &self.cfg;
        let tc = &cfg.text;
        let lw: &LayerWeights = &self.w.layers[l];
        let sliding = cfg.is_sliding(l);
        let boundary = cfg.is_block_boundary(l);
        let messages = pass > 0 && cfg.is_loop_layer(l);
        let ci = cfg.cache_index(l, pass);
        let par = self.parity;

        // --- attention inputs: depth attention over block states (+ messages)
        let (mut xq, mut xk, mut xv) = (h_slot, h_slot, h_slot);
        if let Some(queries) = &lw.attn_queries {
            let nq = if sliding { 1 } else { 3 };
            self.depth_attn(ctx, queries, nq, block_mask, h_slot, SLOT_BAR, t)?;
            if sliding {
                (xq, xk, xv) = (SLOT_BAR, SLOT_BAR, SLOT_BAR);
            } else {
                (xq, xk, xv) = (SLOT_BAR, SLOT_BAR + 1, SLOT_BAR + 2);
            }
        }
        if messages {
            let j = l - tc.loop_config.core_start;
            let prev_mask = 1u32 << SLOT_PREV_BLOCK;
            self.depth_attn(
                ctx,
                &self.w.message_queries[j],
                4,
                prev_mask,
                SLOT_HPREV,
                SLOT_MSG,
                t,
            )?;
            let gates = lw
                .message_gates
                .as_ref()
                .context("loop layer without message gates")?;
            for (i, x) in [xq, xk, xv].into_iter().enumerate() {
                self.message_gate(ctx, &gates[i], x, SLOT_MSG + i, SLOT_GATED + i, t)?;
            }
            (xq, xk, xv) = (SLOT_GATED, SLOT_GATED + 1, SLOT_GATED + 2);
        }

        // --- input norms -> f16 GEMM inputs (row blocks 0/1/2 of xin)
        let shared_kv_input = xk == xq && xv == xq;
        if sliding {
            self.rms_norm(ctx, xq, &lw.input_norms[0], 0, t)?;
            if !shared_kv_input {
                self.rms_norm(ctx, xk, &lw.input_norms[0], 1, t)?;
                self.rms_norm(ctx, xv, &lw.input_norms[0], 2, t)?;
            }
        } else {
            self.rms_norm(ctx, xq, &lw.input_norms[0], 0, t)?;
            self.rms_norm(ctx, xk, &lw.input_norms[1], 1, t)?;
            self.rms_norm(ctx, xv, &lw.input_norms[2], 2, t)?;
        }
        let (k_block, v_block) = if sliding && shared_kv_input {
            (0, 0)
        } else {
            (1, 2)
        };

        // --- projections
        let a = &lw.attn;
        debug_assert_eq!(a.q_side_q8.rows, Q_SIDE_ROWS);
        self.proj(ctx, Some(&a.q_side), &a.q_side_q8, &self.b.xin, 0, t, &self.b.qs, 0)?;
        let (ks, vs) = if a.dynamic_conv {
            (&self.b.ks_dynamic, &self.b.vs_dynamic)
        } else {
            (&self.b.ks_static, &self.b.vs_static)
        };
        debug_assert_eq!(ks.shape()[1] as usize, a.kv_rows);
        let (xk_row, xv_row) = (k_block * self.t_max, v_block * self.t_max);
        self.proj(ctx, Some(&a.k_side), &a.k_side_q8, &self.b.xin, xk_row, t, ks, 0)?;
        self.proj(ctx, Some(&a.v_side), &a.v_side_q8, &self.b.xin, xv_row, t, vs, 0)?;

        let log_scale = if sliding { 0i32 } else { 1i32 };
        let inv_n_floor = 1.0 / tc.log_scaling_n_floor;
        unsafe {
            q_post(
                &*self.b.q16,
                &*self.b.qs,
                &*a.q_scale,
                &*self.b.pos,
                log_scale,
                tc.qk_l2_clip_threshold,
                tc.log_scaling_alpha,
                inv_n_floor,
            )
            .grid((t as u32, NUM_HEADS as u32, 1))
            .execute(ctx)
        }
        .map_err(kerr("q_post"))?;
        unsafe {
            rel_table(
                &*self.b.rel,
                &*self.b.qs,
                &*a.rel_scale,
                &*a.rel_proj,
                (QS_REL / super::config::D_REL) as i32,
                &*self.b.pos,
                log_scale,
                tc.rel_l2_clip_threshold,
                tc.log_scaling_alpha,
                inv_n_floor,
            )
            .grid((t as u32, NUM_HEADS as u32, 1))
            .execute(ctx)
        }
        .map_err(kerr("rel_table"))?;

        // --- key/value short convs -> KV cache
        let dynamic = a.dynamic_conv;
        let inv_div = if dynamic {
            1.0 / ((2 * CONV_K + 1) as f32).sqrt()
        } else {
            1.0 / ((CONV_K + 1) as f32).sqrt()
        };
        let (kc, vc) = (&self.kv[ci].0, &self.kv[ci].1);
        let cs = &self.conv[ci];
        for (is_key, (src, state, wl, cache)) in [
            (1i32, (ks, &cs.k, &a.k_conv, kc)),
            (0i32, (vs, &cs.v, &a.v_conv, vc)),
        ] {
            unsafe {
                kv_conv_cache(
                    &**cache,
                    &**src,
                    &*state[par],
                    &**wl,
                    0i32,
                    dynamic as i32,
                    (KV_DIM / CONV_K) as i32,
                    inv_div,
                    is_key,
                    tc.qk_l2_clip_threshold,
                    tc.rms_norm_eps,
                    &*self.b.pos,
                )
                .grid((t as u32, NUM_KV_HEADS as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("kv_conv_cache"))?;
            let hist = verify.then(|| (&*self.b.hist_kv, ci * 2 + (1 - is_key as usize)));
            self.conv_state_update(ctx, &state[1 - par], &state[par], src, 0, KV_DIM, t, hist)?;
        }

        // --- attention (+ sinks, relative bias, output gate) and o_proj
        let window = if sliding {
            tc.sliding_window_size as i32
        } else {
            0
        };
        let group = (NUM_HEADS / NUM_KV_HEADS) as i32;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        if t >= PREFILL_ATTN_MIN_TOKENS {
            unsafe {
                attention_prefill(
                    &*self.b.attn16,
                    &*self.b.q16,
                    &**kc,
                    &**vc,
                    &*self.b.rel,
                    &*self.b.qs,
                    &*self.b.pos,
                    t as i32,
                    window,
                    group,
                    NUM_HEADS as i32,
                    REL_EXTENT as i32,
                    (QS_GATE / HEAD_DIM) as i32,
                    QS_SINK as i32,
                    scale,
                )
                .generics(vec![
                    PREFILL_ATTN_BM.to_string(),
                    PREFILL_ATTN_BN.to_string(),
                ])
                .grid((t.div_ceil(PREFILL_ATTN_BM) as u32, NUM_HEADS as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("attention_prefill"))?;
        } else {
            let splits = if sliding {
                self.attn_splits.sliding
            } else {
                self.attn_splits.global
            };
            let parts = self
                .b
                .attn_parts
                .iter()
                .find(|p| p.bm >= t * group as usize)
                .context("no grouped-attention row tile fits the chunk")?;
            unsafe {
                attention_split_grouped(
                    &*parts.acc,
                    &*parts.m,
                    &*parts.l,
                    &*self.b.q16,
                    &**kc,
                    &**vc,
                    &*self.b.rel,
                    &*self.b.pos,
                    t as i32,
                    window,
                    group,
                    NUM_HEADS as i32,
                    REL_EXTENT as i32,
                    self.attn_splits.min_tiles as i32,
                    scale,
                )
                .generics(vec![
                    parts.bm.to_string(),
                    ATTN_BN.to_string(),
                    splits.to_string(),
                ])
                .grid((NUM_KV_HEADS as u32, splits as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("attention_split_grouped"))?;
            unsafe {
                attention_merge_grouped(
                    &*self.b.attn16,
                    &*parts.acc,
                    &*parts.m,
                    &*parts.l,
                    &*self.b.qs,
                    group,
                    (QS_GATE / HEAD_DIM) as i32,
                    QS_SINK as i32,
                )
                .generics(vec![splits.to_string(), parts.bm.to_string()])
                .grid((t as u32, NUM_HEADS as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("attention_merge_grouped"))?;
        }
        let tmp_row = SLOT_TMP * self.t_max;
        self.proj(ctx, Some(&a.o_proj), &a.o_proj_q8, &self.b.attn16, 0, t, &self.b.st, tmp_row)?;

        // --- post-attention conv; boundary layers stash their input as a block
        let resid = if boundary { -1 } else { self.slot_row0(h_slot) };
        unsafe {
            hidden_conv(
                &*self.b.st,
                &*self.b.st,
                &*cs.attn[par],
                &*lw.post_attn_conv,
                self.slot_row0(SLOT_TMP),
                resid,
                self.slot_row0(SLOT_RESID),
                1.0 / ((CONV_K + 1) as f32).sqrt(),
            )
            .grid((t as u32, NCH as u32, 1))
            .execute(ctx)
        }
        .map_err(kerr("hidden_conv"))?;
        self.conv_state_update(
            ctx,
            &cs.attn[1 - par],
            &cs.attn[par],
            &self.b.st,
            self.slot_row0(SLOT_TMP),
            HIDDEN,
            t,
            verify.then(|| (&*self.b.hist_hid, ci * 2)),
        )?;

        let mut mask = block_mask;
        if boundary {
            let slot = l / tc.n_layers_per_attn_res_block;
            self.copy_slot(slot, h_slot, t)?;
            mask |= 1 << slot;
        }

        // --- MLP input: depth attention (+ message gate) -> norm
        self.depth_attn(ctx, &lw.mlp_query, 1, mask, SLOT_RESID, SLOT_BAR, t)?;
        let mut m_slot = SLOT_BAR;
        if messages {
            let gates = lw
                .message_gates
                .as_ref()
                .context("loop layer without message gates")?;
            self.message_gate(ctx, &gates[3], SLOT_BAR, SLOT_MSG + 3, SLOT_GATED + 3, t)?;
            m_slot = SLOT_GATED + 3;
        }
        self.rms_norm(ctx, m_slot, &lw.post_attn_norm, 0, t)?;

        // --- router + experts
        self.gemm(
            ctx,
            &lw.router,
            NUM_EXPERTS,
            HIDDEN,
            &self.b.xin,
            0,
            t,
            dptr(&self.b.router_logits),
        )?;
        unsafe {
            route_topk(
                &*self.b.topk_idx,
                &*self.b.topk_w,
                &*self.b.router_logits,
                &*lw.router_bias,
                tc.route_scale,
            )
            .grid((t as u32, 1, 1))
            .execute(ctx)
        }
        .map_err(kerr("route_topk"))?;
        let n_assign = t * TOP_K;
        if verify && self.verify_grouped_moe {
            // Group on the device so the verify graph needs no host round
            // trip: one group per distinct expert (a token picks an expert at
            // most once, so a group holds at most t <= MOE_GROUP assignments),
            // padded with empty groups to a fixed grid of n_assign.
            unsafe {
                moe_group_device(
                    &*self.b.sorted_order,
                    &*self.b.groups,
                    &*self.b.topk_idx_flat,
                    n_assign as i32,
                )
                .generics(vec![VERIFY_ASSIGN.to_string()])
                .grid((1, 1, 1))
                .execute(ctx)
            }
            .map_err(kerr("moe_group_device"))?;
            self.experts_grouped(ctx, &lw.experts, n_assign, VERIFY_MOE_GROUP)?;
        } else if t >= GROUPED_MOE_MIN_TOKENS && !verify {
            let n_groups = self.group_assignments_by_expert(n_assign)?;
            self.experts_grouped(ctx, &lw.experts, n_groups, MOE_GROUP)?;
        } else {
            self.experts(ctx, &lw.experts, n_assign)?;
        }
        unsafe {
            moe_combine(
                &*self.b.st,
                &*self.b.expert_out,
                &*self.b.topk_w,
                self.slot_row0(SLOT_TMP),
            )
            .grid((t as u32, NCH as u32, 1))
            .execute(ctx)
        }
        .map_err(kerr("moe_combine"))?;

        // --- post-MLP conv + residual
        unsafe {
            hidden_conv(
                &*self.b.st,
                &*self.b.st,
                &*cs.mlp[par],
                &*lw.post_mlp_conv,
                self.slot_row0(SLOT_TMP),
                self.slot_row0(SLOT_RESID),
                self.slot_row0(out_slot),
                1.0 / ((CONV_K + 1) as f32).sqrt(),
            )
            .grid((t as u32, NCH as u32, 1))
            .execute(ctx)
        }
        .map_err(kerr("hidden_conv"))?;
        self.conv_state_update(
            ctx,
            &cs.mlp[1 - par],
            &cs.mlp[par],
            &self.b.st,
            self.slot_row0(SLOT_TMP),
            HIDDEN,
            t,
            verify.then(|| (&*self.b.hist_hid, ci * 2 + 1)),
        )?;
        Ok(mask)
    }

    /// Prefill: order expert assignments by expert so CTAs sharing an
    /// expert's weights run back to back (better L2 reuse).
    /// Prefill: reads the routing back, sorts assignments by expert and
    /// uploads `MOE_GROUP`-sized per-expert groups. Returns the group count.
    /// (Synchronizes the stream, so it never runs inside a captured graph.)
    fn group_assignments_by_expert(&self, n_assign: usize) -> Result<usize> {
        let mut idx = vec![0i32; n_assign];
        unsafe {
            memcpy_dtoh_async(
                idx.as_mut_ptr(),
                dptr(&self.b.topk_idx),
                n_assign,
                &self.stream,
            )
            .map_err(|e| anyhow!("routing D2H failed: {e:?}"))?;
        }
        self.sync()?;
        let (order, groups) = group_by_expert(&idx, MOE_GROUP);
        unsafe {
            memcpy_htod_async(
                dptr(&self.b.sorted_order),
                order.as_ptr(),
                order.len(),
                &self.stream,
            )
            .map_err(|e| anyhow!("order H2D failed: {e:?}"))?;
            memcpy_htod_async(
                dptr(&self.b.groups),
                groups.as_ptr(),
                groups.len(),
                &self.stream,
            )
            .map_err(|e| anyhow!("groups H2D failed: {e:?}"))?;
        }
        // The host vectors must outlive the async copies.
        self.sync()?;
        Ok(groups.len() / 4)
    }

    /// Expert-grouped MoE over `n_groups` groups of at most `tg` assignments.
    fn experts_grouped(
        &self,
        ctx: &ExecutionContext,
        ex: &ExpertWeights,
        n_groups: usize,
        tg: usize,
    ) -> Result<()> {
        let tc = &self.cfg.text;
        let (br, bk) = (MOE_GROUPED_BR, MOE_GROUPED_BK);
        let up_rows = (2 * INTERMEDIATE / br) as i32;
        let down_rows = (HIDDEN / br) as i32;
        let (hidden, inter) = (HIDDEN as i32, INTERMEDIATE as i32);
        match ex {
            ExpertWeights::Nvfp4 {
                w13,
                s13,
                g13,
                w2,
                s2,
                g2,
            } => {
                unsafe {
                    moe_up_grouped_nvfp4(
                        &*self.b.act16,
                        &*self.b.xin,
                        &*self.b.groups,
                        &*self.b.sorted_order,
                        &**w13,
                        &**s13,
                        &**g13,
                        TOP_K as i32,
                        up_rows,
                        (HIDDEN / bk) as i32,
                        hidden,
                        inter,
                        tc.mlp_gate_softcap,
                        tc.mlp_up_softcap,
                    )
                    .generics(vec![
                        br.to_string(),
                        (br / 2).to_string(),
                        bk.to_string(),
                        (bk / 2).to_string(),
                        (bk / 16).to_string(),
                        tg.to_string(),
                    ])
                    .grid((n_groups as u32, up_rows as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_up_grouped_nvfp4"))?;
                unsafe {
                    moe_down_grouped_nvfp4(
                        &*self.b.expert_out,
                        &*self.b.act16,
                        &*self.b.groups,
                        &*self.b.sorted_order,
                        &**w2,
                        &**s2,
                        &**g2,
                        down_rows,
                        (INTERMEDIATE / bk) as i32,
                        hidden,
                        inter,
                    )
                    .generics(vec![
                        br.to_string(),
                        bk.to_string(),
                        (bk / 2).to_string(),
                        (bk / 16).to_string(),
                        tg.to_string(),
                    ])
                    .grid((n_groups as u32, down_rows as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_down_grouped_nvfp4"))?;
            }
            ExpertWeights::Mxfp8 { w13, s13, w2, s2 } => {
                unsafe {
                    moe_up_grouped_mxfp8(
                        &*self.b.act16,
                        &*self.b.xin,
                        &*self.b.groups,
                        &*self.b.sorted_order,
                        &**w13,
                        &**s13,
                        TOP_K as i32,
                        up_rows,
                        (HIDDEN / 32) as i32,
                        hidden,
                        inter,
                        tc.mlp_gate_softcap,
                        tc.mlp_up_softcap,
                    )
                    .generics(vec![br.to_string(), (br / 2).to_string(), tg.to_string()])
                    .grid((n_groups as u32, up_rows as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_up_grouped_mxfp8"))?;
                unsafe {
                    moe_down_grouped_mxfp8(
                        &*self.b.expert_out,
                        &*self.b.act16,
                        &*self.b.groups,
                        &*self.b.sorted_order,
                        &**w2,
                        &**s2,
                        down_rows,
                        (INTERMEDIATE / 32) as i32,
                        hidden,
                        inter,
                    )
                    .generics(vec![br.to_string(), tg.to_string()])
                    .grid((n_groups as u32, down_rows as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_down_grouped_mxfp8"))?;
            }
        }
        Ok(())
    }

    fn experts(&self, ctx: &ExecutionContext, ex: &ExpertWeights, n_assign: usize) -> Result<()> {
        let tc = &self.cfg.text;
        let mt = self.moe_tiles;
        let up_rows = (2 * INTERMEDIATE / mt.up_br) as i32;
        let down_rows = (HIDDEN / mt.down_br) as i32;
        let g_up = vec![
            mt.up_br.to_string(),
            (mt.up_br / 2).to_string(),
            mt.up_bk.to_string(),
        ];
        match ex {
            ExpertWeights::Nvfp4 {
                w13,
                s13,
                g13,
                w2,
                s2,
                g2,
            } => {
                let mut gen_up = g_up.clone();
                gen_up.extend([
                    (mt.up_bk / 2).to_string(),
                    (mt.up_bk / 16).to_string(),
                    mt.latency.to_string(),
                ]);
                unsafe {
                    moe_up_nvfp4(
                        &*self.b.act16,
                        &*self.b.xin,
                        &*self.b.order,
                        &*self.b.topk_idx_flat,
                        &**w13,
                        &**s13,
                        &**g13,
                        TOP_K as i32,
                        up_rows,
                        (HIDDEN / mt.up_bk) as i32,
                        tc.mlp_gate_softcap,
                        tc.mlp_up_softcap,
                    )
                    .generics(gen_up)
                    .grid((n_assign as u32, up_rows as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_up_nvfp4"))?;
                let gen_down = vec![
                    mt.down_br.to_string(),
                    mt.down_bk.to_string(),
                    (mt.down_bk / 2).to_string(),
                    (mt.down_bk / 16).to_string(),
                    mt.latency.to_string(),
                ];
                unsafe {
                    moe_down_nvfp4(
                        &*self.b.expert_out,
                        &*self.b.act16,
                        &*self.b.order,
                        &*self.b.topk_idx_flat,
                        &**w2,
                        &**s2,
                        &**g2,
                        down_rows,
                        (INTERMEDIATE / mt.down_bk) as i32,
                    )
                    .generics(gen_down)
                    .grid((n_assign as u32, down_rows as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_down_nvfp4"))?;
            }
            ExpertWeights::Mxfp8 { w13, s13, w2, s2 } => {
                let mut gen_up = g_up.clone();
                gen_up.extend([(mt.up_bk / 32).to_string(), mt.latency.to_string()]);
                unsafe {
                    moe_up_mxfp8(
                        &*self.b.act16,
                        &*self.b.xin,
                        &*self.b.order,
                        &*self.b.topk_idx_flat,
                        &**w13,
                        &**s13,
                        TOP_K as i32,
                        up_rows,
                        (HIDDEN / mt.up_bk) as i32,
                        tc.mlp_gate_softcap,
                        tc.mlp_up_softcap,
                    )
                    .generics(gen_up)
                    .grid((n_assign as u32, up_rows as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_up_mxfp8"))?;
                let gen_down = vec![
                    mt.down_br.to_string(),
                    mt.down_bk.to_string(),
                    (mt.down_bk / 32).to_string(),
                    mt.latency.to_string(),
                ];
                unsafe {
                    moe_down_mxfp8(
                        &*self.b.expert_out,
                        &*self.b.act16,
                        &*self.b.order,
                        &*self.b.topk_idx_flat,
                        &**w2,
                        &**s2,
                        down_rows,
                        (INTERMEDIATE / mt.down_bk) as i32,
                    )
                    .generics(gen_down)
                    .grid((n_assign as u32, down_rows as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_down_mxfp8"))?;
            }
        }
        Ok(())
    }

    /// Runs `tokens` (at most `t_max`) through the model at the current
    /// position and returns the softcapped logits of the last token.
    /// With `hidden_dump`, also returns the hidden state after every applied
    /// layer (`[applied_layers + 1][t * H]`, matching transformers'
    /// `output_hidden_states`).
    /// Copies the chunk's token ids and start position to the device
    /// (outside any captured graph, so a replay sees the current values).
    pub(super) fn upload_inputs(&mut self, tokens: &[u32]) -> Result<()> {
        let t = tokens.len();
        ensure!(
            t > 0 && t <= self.t_max,
            "chunk of {t} tokens exceeds t_max {}",
            self.t_max
        );
        ensure!(
            self.pos + t <= self.max_seq,
            "sequence length {} exceeds max_seq {}",
            self.pos + t,
            self.max_seq
        );
        self.host.ids[..t].copy_from_slice(tokens);
        self.host.pos[0] = self.pos as i32;
        // Pinned sources: the copies are asynchronous, and the staging
        // buffers are not touched again until the step has synchronized.
        unsafe {
            memcpy_htod_async(dptr(&self.b.ids), self.host.ids.as_ptr(), t, &self.stream)
                .map_err(|e| anyhow!("token H2D failed: {e:?}"))?;
            memcpy_htod_async(dptr(&self.b.pos), self.host.pos.as_ptr(), 1, &self.stream)
                .map_err(|e| anyhow!("position H2D failed: {e:?}"))?;
        }
        Ok(())
    }

    /// The whole forward pass for `t` tokens already uploaded by
    /// `upload_inputs`: every op is enqueued on `ctx`'s stream with no host
    /// synchronization or allocation, so with `t == 1` it can be captured as
    /// a CUDA graph. Leaves the last token's raw logits in `b.logits`.
    pub(super) fn forward_body(
        &self,
        ctx: &ExecutionContext,
        t: usize,
        mode: FwdMode,
        mut hidden_dump: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<()> {
        ensure!(!mode.verify || t <= MTP_BLOCK, "verify of {t} > {MTP_BLOCK} tokens");
        let verify = mode.verify;
        let tc = &self.cfg.text;
        let lc = &tc.loop_config;
        unsafe {
            embed_norm(
                &*self.b.st,
                &*self.b.ids,
                &*self.w.embed,
                &*self.w.embed_norm,
                0i32,
                chunks(ROW_CH),
                1.0 / HIDDEN as f32,
                tc.rms_norm_eps,
            )
            .generics(vec![ROW_CH.to_string()])
            .grid((t as u32, 1, 1))
            .execute(ctx)
        }
        .map_err(kerr("embed_norm"))?;

        let mut dump = |slot: usize| -> Result<()> {
            if let Some(d) = hidden_dump.as_deref_mut() {
                d.push(self.read_slot(slot, t)?);
            }
            Ok(())
        };
        dump(0)?;

        let other = |s: usize| if s == SLOT_HA { SLOT_HB } else { SLOT_HA };
        // The draft's taps: the layer input `h` (the running partial block) at
        // the tapped visits.
        let mut visit = 0usize;
        let tap = |visit: usize, h: usize| -> Result<()> {
            if !mode.taps {
                return Ok(());
            }
            if let Some(j) = self.tap_visits.iter().position(|&v| v == visit) {
                self.copy_slot_to_tap(ctx, j, h, t)?;
            }
            Ok(())
        };
        let mut h = 0usize;
        let mut mask = 0u32;
        for l in 0..lc.core_start {
            let out = other(h);
            tap(visit, h)?;
            visit += 1;
            mask = self.layer(ctx, l, 0, h, out, mask, t, verify)?;
            dump(out)?;
            h = out;
        }
        self.copy_slot(SLOT_HPRE, h, t)?;
        let pre_mask = mask;
        let last_loop_block = (lc.core_end / tc.n_layers_per_attn_res_block) - 1;
        for pass in 0..lc.num_passes {
            if pass > 0 {
                self.copy_slot(SLOT_PREV_BLOCK, last_loop_block, t)?;
                self.copy_slot(SLOT_HPREV, h, t)?;
            }
            mask = pre_mask;
            h = SLOT_HPRE;
            for l in lc.core_start..lc.core_end {
                let out = other(h);
                tap(visit, h)?;
                visit += 1;
                mask = self.layer(ctx, l, pass, h, out, mask, t, verify)?;
                dump(out)?;
                h = out;
            }
        }
        for l in lc.core_end..tc.num_hidden_layers {
            let out = other(h);
            tap(visit, h)?;
            visit += 1;
            mask = self.layer(ctx, l, 0, h, out, mask, t, verify)?;
            dump(out)?;
            h = out;
        }

        // final_input depth attention -> norm -> unembed (last token, or every
        // token in verify mode)
        self.depth_attn(ctx, &self.w.final_query, 1, mask, h, SLOT_BAR, t)?;
        if mode.taps {
            unsafe {
                rms_norm_f32out(
                    &*self.b.taps2,
                    &*self.b.st,
                    &*self.w.final_norm,
                    self.slot_row0(SLOT_BAR),
                    ((MTP_TAPS - 1) * self.t_max) as i32,
                    (HIDDEN / CHUNK) as i32,
                    1.0 / HIDDEN as f32,
                    tc.rms_norm_eps,
                )
                .generics(vec![CHUNK.to_string()])
                .grid((t as u32, 1, 1))
                .execute(ctx)
            }
            .map_err(kerr("rms_norm_f32out"))?;
        }
        let (row0, rows) = if verify { (0, t) } else { (t - 1, 1) };
        unsafe {
            rms_norm_f16out(
                &*self.b.xin,
                &*self.b.st,
                &*self.w.final_norm,
                self.slot_row0(SLOT_BAR) + row0 as i32,
                0i32,
                chunks(ROW_CH),
                1.0 / HIDDEN as f32,
                tc.rms_norm_eps,
            )
            .generics(vec![ROW_CH.to_string()])
            .grid((rows as u32, 1, 1))
            .execute(ctx)
        }
        .map_err(kerr("rms_norm_f16out"))?;
        if verify {
            // Every row's logits (raw: the draft compares argmaxes) and their
            // device argmaxes.
            self.proj(ctx, None, &self.w.unembed, &self.b.xin, 0, rows, &self.b.logits, 0)?;
            self.argmax_rows(ctx, &self.b.logits, rows, &self.b.vids, 0)
        } else {
            self.proj(ctx, None, &self.w.unembed, &self.b.xin, 0, 1, &self.b.logits, 0)?;
            self.select_next(ctx)
        }
    }

    /// Device argmax of the first `rows` rows of `logits` (`[_, vocab]`) into
    /// `ids[out0 + row]`.
    pub(super) fn argmax_rows(
        &self,
        ctx: &ExecutionContext,
        logits: &Tensor<f32>,
        rows: usize,
        ids: &Tensor<u32>,
        out0: usize,
    ) -> Result<()> {
        let vocab = self.cfg.text.unpadded_vocab_size;
        let nb = vocab.div_ceil(ARGMAX_BR);
        unsafe {
            argmax_partial(&*self.b.am_v, &*self.b.am_i, logits, vocab as i32)
                .generics(vec![ARGMAX_BR.to_string()])
                .grid((rows as u32, nb as u32, 1))
                .execute(ctx)
        }
        .map_err(kerr("argmax_partial"))?;
        unsafe {
            argmax_final(ids, &*self.b.am_v, &*self.b.am_i, nb as i32, out0 as i32)
                .generics(vec![ARGMAX_NP.to_string()])
                .grid((rows as u32, 1, 1))
                .execute(ctx)
        }
        .map_err(kerr("argmax_final"))?;
        Ok(())
    }

    /// Copies `t` rows of slot `src` to tap `j`.
    fn copy_slot_to_tap(&self, _ctx: &ExecutionContext, j: usize, src: usize, t: usize) -> Result<()> {
        let row_bytes = (HIDDEN * 4) as u64;
        unsafe {
            memcpy_dtod_async::<u8>(
                dptr(&self.b.taps) + (j * self.t_max) as u64 * row_bytes,
                dptr(&self.b.st) + (src * self.t_max) as u64 * row_bytes,
                t * HIDDEN * 4,
                &self.stream,
            )
            .map_err(|e| anyhow!("tap copy failed: {e:?}"))
        }
    }

    /// Rolls every conv state back to the one after the first
    /// `b.spec[SPEC_COMMIT_N]` tokens of the last verify.
    pub(super) fn conv_commit(&self, ctx: &ExecutionContext) -> Result<()> {
        let n_cache = self.cfg.num_cache_layers();
        let block0 = (self.parity * n_cache * 2) as i32;
        for (state, hist, c) in [
            (&self.b.conv_kv, &self.b.hist_kv, KV_DIM),
            (&self.b.conv_hid, &self.b.hist_hid, HIDDEN),
        ] {
            unsafe {
                conv_commit(
                    &**state,
                    &**hist,
                    &*self.b.spec,
                    super::dspark::SPEC_COMMIT_N as i32,
                    block0,
                    HIST_ROWS as i32,
                )
                .grid(((n_cache * 2) as u32, (c / 128) as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("conv_commit"))?;
        }
        Ok(())
    }

    /// Softcaps `b.logits` in place and writes the selected next token
    /// (greedy or Gumbel-max sampling, per `b.samp`) to `b.next`.
    fn select_next(&self, ctx: &ExecutionContext) -> Result<()> {
        unsafe {
            logits_select(
                &*self.b.logits1,
                &*self.b.sel_val,
                &*self.b.sel_idx,
                &*self.b.samp,
                &*self.b.pos,
                self.cfg.text.unpadded_vocab_size as i32,
                self.cfg.text.final_logit_softcapping,
            )
            .generics(vec![SELECT_BS.to_string()])
            .grid((self.sel_blocks as u32, 1, 1))
            .execute(ctx)
        }
        .map_err(kerr("logits_select"))?;
        unsafe {
            select_reduce(
                &*self.b.next,
                &*self.b.sel_val,
                &*self.b.sel_idx,
                self.sel_blocks as i32,
            )
            .generics(vec![self.sel_nb.to_string()])
            .grid((1, 1, 1))
            .execute(ctx)
        }
        .map_err(kerr("select_reduce"))?;
        Ok(())
    }

    /// Copies the last fed token's (softcapped) logits into the pinned
    /// staging buffer.
    fn fetch_logits(&mut self) -> Result<&[f32]> {
        let vocab = self.cfg.text.unpadded_vocab_size;
        unsafe {
            memcpy_dtoh_async(
                self.host.logits.as_mut_ptr(),
                dptr(&self.b.logits),
                vocab,
                &self.stream,
            )
            .map_err(|e| anyhow!("logits D2H failed: {e:?}"))?;
        }
        self.sync()?;
        Ok(&self.host.logits[..])
    }

    /// Enqueues the copy of `b.next` into pinned memory (read after a sync).
    fn enqueue_next_copy(&mut self) -> Result<()> {
        unsafe {
            memcpy_dtoh_async(self.host.next.as_mut_ptr(), dptr(&self.b.next), 1, &self.stream)
                .map_err(|e| anyhow!("next-token D2H failed: {e:?}"))
        }
    }

    /// Eager forward of up to `t_max` tokens at the current position. With
    /// `hidden_dump`, also returns the hidden state after every applied layer
    /// (`[applied_layers + 1][t * H]`, like transformers' `output_hidden_states`).
    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        hidden_dump: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<()> {
        self.upload_inputs(tokens)?;
        // A fresh context per chunk: an `ExecutionContext` holds an access
        // lease on every buffer each launch touches until it is dropped, and
        // each allocation scans its live leases on every new access. A
        // long-lived context made every later launch (graph replays included)
        // slower in proportion to how much eager work the process had done.
        let ctx = ExecutionContext::new(self.stream.clone());
        let mode = FwdMode {
            taps: self.dspark.is_some(),
            verify: false,
        };
        self.forward_body(&ctx, tokens.len(), mode, hidden_dump)?;
        self.sync()?;
        // Dropped with the stream idle, so the leases are released here.
        drop(ctx);
        self.pos += tokens.len();
        self.parity ^= 1;
        Ok(())
    }

    /// Captures the single-token forward as CUDA graphs, one per conv-state
    /// parity (the ping-pong buffers are baked into the graph). Positions and
    /// token ids are read from device memory, so the graphs stay valid for
    /// the engine's lifetime. Every kernel must already be JIT-compiled.
    fn capture_decode_graphs(&mut self) -> Result<()> {
        let saved = self.parity;
        let mut graphs = Vec::with_capacity(2);
        for parity in 0..2 {
            self.parity = parity;
            let graph = RawGraph::capture(&self.stream, |ctx| {
                self.forward_body(ctx, 1, FwdMode::default(), None)
            });
            match graph {
                Ok(g) => graphs.push(g),
                Err(e) => {
                    self.parity = saved;
                    return Err(e);
                }
            }
        }
        self.parity = saved;
        self.decode_graphs = graphs;
        Ok(())
    }

    /// One decode step: replays the captured graph for the current parity
    /// (capturing on first use, after an eager step has compiled every
    /// kernel), and returns the selected next token. One host sync per step:
    /// token/position upload, graph, and the 4-byte token readback are all
    /// asynchronous on the stream.
    pub(super) fn decode_step(&mut self, token: u32) -> Result<u32> {
        if !self.use_cuda_graphs || (self.decode_graphs.is_empty() && !self.decode_warm) {
            self.decode_warm = true;
            self.forward_chunk(&[token], None)?;
            return self.next_token();
        }
        if self.decode_graphs.is_empty() {
            self.capture_decode_graphs()?;
        }
        ensure!(
            self.pos < self.max_seq,
            "sequence length {} exceeds max_seq {}",
            self.pos + 1,
            self.max_seq
        );
        self.upload_inputs(&[token])?;
        // SAFETY: the graph only references engine-owned buffers.
        unsafe { self.decode_graphs[self.parity].launch(&self.stream)? };
        self.enqueue_next_copy()?;
        self.sync()?;
        self.pos += 1;
        self.parity ^= 1;
        Ok(self.host.next[0])
    }

    /// Disables CUDA-graph replay for decode (every step runs eagerly).
    pub fn set_cuda_graphs_enabled(&mut self, enabled: bool) {
        self.use_cuda_graphs = enabled;
    }

    fn read_slot(&self, slot: usize, t: usize) -> Result<Vec<f32>> {
        let mut out = vec![0f32; t * HIDDEN];
        unsafe {
            memcpy_dtoh_async(
                out.as_mut_ptr(),
                dptr(&self.b.st) + (slot * self.t_max * HIDDEN * 4) as u64,
                t * HIDDEN,
                &self.stream,
            )
            .map_err(|e| anyhow!("slot D2H failed: {e:?}"))?;
        }
        self.sync()?;
        Ok(out)
    }

    /// Feeds `tokens` (any length, chunked by `t_max`) without reading
    /// anything back; see [`Self::logits`] and [`Self::next_token`].
    pub fn feed(&mut self, tokens: &[u32]) -> Result<()> {
        ensure!(!tokens.is_empty(), "prefill needs at least one token");
        for chunk in tokens.chunks(self.t_max) {
            let pos0 = self.pos;
            self.forward_chunk(chunk, None)?;
            if self.dspark.is_some() {
                // The draft's context K/V for these positions, from the taps.
                self.write_draft_context(pos0, chunk.len())?;
            }
        }
        Ok(())
    }

    /// Feeds `tokens` and returns the last token's logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.feed(tokens)?;
        self.logits()
    }

    /// Softcapped logits of the last fed token.
    pub fn logits(&mut self) -> Result<Vec<f32>> {
        Ok(self.fetch_logits()?.to_vec())
    }

    /// The next token the device selected after the last fed token: the
    /// argmax, or a temperature sample during [`Self::generate`] when only a
    /// temperature is set.
    pub fn next_token(&mut self) -> Result<u32> {
        self.enqueue_next_copy()?;
        self.sync()?;
        Ok(self.host.next[0])
    }

    /// Single-chunk prefill that also returns per-layer hidden states, for
    /// comparison against `scripts/inkling_reference.py`.
    pub fn prefill_with_hidden_states(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let mut dump = Vec::new();
        self.forward_chunk(tokens, Some(&mut dump))?;
        Ok((self.logits()?, dump))
    }

    /// One decode step; returns the token's logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.decode_step(token)?;
        self.logits()
    }

    /// One decode step; returns the device-selected next token without
    /// copying the logits back.
    pub fn decode(&mut self, token: u32) -> Result<u32> {
        self.decode_step(token)
    }

    /// Writes `[inv_temp bits, seed]` for the device-side selection.
    pub(super) fn upload_selection(&mut self, inv_temp: f32, seed: i32) -> Result<()> {
        self.host.samp[0] = inv_temp.to_bits() as i32;
        self.host.samp[1] = seed;
        unsafe {
            memcpy_htod_async(dptr(&self.b.samp), self.host.samp.as_ptr(), 2, &self.stream)
                .map_err(|e| anyhow!("sampling params H2D failed: {e:?}"))?;
        }
        self.sync()
    }

    /// Generates up to `max_new_tokens` from `prompt` (chat template applied
    /// unless disabled), stopping at `<|content_model_end_sampling|>`.
    pub fn generate(&mut self, prompt: &str, max_new_tokens: usize) -> Result<InklingOutput> {
        let ids = self.encode(&self.render_prompt(prompt))?;
        self.generate_ids(&ids, max_new_tokens)
    }

    pub fn generate_ids(&mut self, ids: &[u32], max_new_tokens: usize) -> Result<InklingOutput> {
        ensure!(max_new_tokens > 0, "max_new_tokens must be positive");
        let greedy = self.sampling.is_none_or(|sp| sp.temperature <= 0.0);
        if self.dspark.is_some() && greedy {
            return self.generate_ids_speculative(ids, max_new_tokens);
        }
        self.reset()?;
        let mut rng = rand::thread_rng();
        // Greedy and plain temperature sampling select on the device; top-k /
        // top-p sampling reads the logits back and picks on the host.
        let host_sampling = self
            .sampling
            .filter(|sp| sp.temperature > 0.0 && (sp.top_k > 0 || sp.top_p < 1.0));
        let inv_temp = match self.sampling {
            Some(sp) if sp.temperature > 0.0 && host_sampling.is_none() => 1.0 / sp.temperature,
            _ => 0.0,
        };
        self.upload_selection(inv_temp, rng.r#gen())?;
        let t0 = Instant::now();
        self.feed(ids)?;
        let mut next = match host_sampling {
            Some(sp) => pick(sp, self.fetch_logits()?, &mut rng),
            None => self.next_token()?,
        };
        let prompt_elapsed = t0.elapsed();
        let t1 = Instant::now();
        let mut out = Vec::with_capacity(max_new_tokens);
        loop {
            out.push(next);
            if next == self.cfg.eos_token_id || out.len() >= max_new_tokens {
                break;
            }
            if self.pos >= self.max_seq {
                bail!("reached max_seq {} during generation", self.max_seq);
            }
            let device_next = self.decode_step(next)?;
            next = match host_sampling {
                Some(sp) => pick(sp, self.fetch_logits()?, &mut rng),
                None => device_next,
            };
        }
        let decode_elapsed = t1.elapsed();
        let text = self
            .tokenizer
            .decode(&out, false)
            .map_err(|e| anyhow!("decode failed: {e}"))?;
        Ok(InklingOutput {
            text,
            token_ids: out,
            prompt_tokens: ids.len(),
            prompt_elapsed,
            decode_elapsed,
            spec_rounds: 0,
            spec_accepted: 0,
        })
    }
}


/// Host-side sampling with top-k / top-p from softcapped logits.
fn pick(sp: SamplingParams, logits: &[f32], rng: &mut impl Rng) -> u32 {
    if sp.temperature <= 0.0 {
        return argmax(logits) as u32;
    }
    // Tokens more than 40 temperatures below the max have relative
    // probability < e^-40; dropping them before sorting changes nothing
    // measurable and avoids sorting the whole vocabulary.
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let floor = max - 40.0 * sp.temperature;
    let mut cand: Vec<(usize, f32)> = logits
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, l)| l >= floor)
        .collect();
    cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if sp.top_k > 0 {
        cand.truncate(sp.top_k);
    }
    let max = cand[0].1;
    let mut probs: Vec<f32> = cand
        .iter()
        .map(|(_, l)| ((l - max) / sp.temperature).exp())
        .collect();
    let total: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= total);
    if sp.top_p < 1.0 {
        let mut acc = 0.0;
        let mut keep = probs.len();
        for (i, p) in probs.iter().enumerate() {
            acc += p;
            if acc >= sp.top_p {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep);
        let s: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= s);
    }
    let mut r: f32 = rng.r#gen();
    for (i, p) in probs.iter().enumerate() {
        r -= p;
        if r <= 0.0 {
            return cand[i].0 as u32;
        }
    }
    cand[probs.len() - 1].0 as u32
}

/// Sorts expert assignments by expert id and splits each expert's run into
/// groups of at most `group` assignments. Returns the sorted assignment ids
/// and flattened `(expert, start, count, 0)` rows.
fn group_by_expert(idx: &[i32], group: usize) -> (Vec<i32>, Vec<i32>) {
    let mut order: Vec<i32> = (0..idx.len() as i32).collect();
    order.sort_by_key(|&a| idx[a as usize]);
    let mut groups = Vec::new();
    let mut i = 0;
    while i < order.len() {
        let e = idx[order[i] as usize];
        let mut j = i;
        while j < order.len() && idx[order[j] as usize] == e && j - i < group {
            j += 1;
        }
        groups.extend_from_slice(&[e, i as i32, (j - i) as i32, 0]);
        i = j;
    }
    (order, groups)
}

pub(super) fn argmax(xs: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in xs.iter().enumerate() {
        if x > xs[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_by_expert_splits_runs() {
        // experts: a0=5 a1=2 a2=5 a3=5 a4=2
        let (order, groups) = group_by_expert(&[5, 2, 5, 5, 2], 2);
        assert_eq!(order, vec![1, 4, 0, 2, 3]);
        assert_eq!(groups, vec![2, 0, 2, 0, 5, 2, 2, 0, 5, 4, 1, 0]);
    }

    #[test]
    fn verify_moe_groups_fit() {
        assert!(VERIFY_MOE_GROUP >= MTP_BLOCK && VERIFY_MOE_GROUP <= MOE_GROUP);
    }

    #[test]
    fn slot_layout_keeps_blocks_in_depth_attention_window() {
        assert!(SLOT_PREV_BLOCK < MAX_BLOCK_SLOTS);
        assert_eq!(SLOT_BAR, MAX_BLOCK_SLOTS);
        assert!(NUM_SLOTS <= 32);
        assert_eq!(HIDDEN % CHUNK, 0);
        assert_eq!(weights::KV_DYN_COLS, 32);
    }
}
