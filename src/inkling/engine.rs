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
    CONV_K, HEAD_DIM, HIDDEN, INTERMEDIATE, InklingConfig, KV_DIM, MAX_BLOCK_SLOTS, NUM_EXPERTS,
    NUM_HEADS, NUM_KV_HEADS, Q_DIM, REL_EXTENT, TOP_K,
};
use super::kernels::{
    attention_merge, attention_prefill, attention_split, conv_state_update, depth_attn, embed_norm, hidden_conv,
    kv_conv_cache, moe_combine, moe_down_grouped_mxfp8, moe_down_grouped_nvfp4, moe_down_mxfp8,
    moe_down_nvfp4, moe_up_grouped_mxfp8, moe_up_grouped_nvfp4, moe_up_mxfp8, moe_up_nvfp4,
    msg_gate_apply, msg_gate_prep, q_post, rel_table, rms_norm_f16out, route_topk,
};
use super::weights::{
    self, DTensor, ExpertWeights, KV_SIDE_ROWS_MAX, LayerWeights, MessageGate, ModelWeights,
    Q_SIDE_ROWS, QS_GATE, QS_REL, QS_SINK,
};
use crate::cublas::gemm_f16_f32out_raw;
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::cuda_graph::CudaGraph;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext, GraphNode};
use cutile::cuda_async::error::DeviceError;
use cutile::cuda_core::{Context, Stream, memcpy_dtod_async, memcpy_dtoh_async, memcpy_htod_async};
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
            up_br: get("GROUT_INKLING_MOE_UP_BR", 32)?,
            up_bk: get("GROUT_INKLING_MOE_UP_BK", 128)?,
            down_br: get("GROUT_INKLING_MOE_DOWN_BR", 32)?,
            down_bk: get("GROUT_INKLING_MOE_DOWN_BK", 128)?,
        };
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

fn attn_splits_from_env() -> Result<usize> {
    let splits = match std::env::var("GROUT_INKLING_ATTN_SPLITS") {
        Ok(v) => v
            .parse()
            .with_context(|| format!("GROUT_INKLING_ATTN_SPLITS={v} is not a number"))?,
        Err(_) => ATTN_SPLITS_DEFAULT,
    };
    ensure!(
        splits.is_power_of_two() && splits <= 64,
        "GROUT_INKLING_ATTN_SPLITS={splits} must be a power of two <= 64"
    );
    Ok(splits)
}

const ATTN_BN: usize = 64;
/// Default key splits for the split-K attention used by decode and short
/// chunks (`GROUT_INKLING_ATTN_SPLITS` overrides; a power of two <= 64).
const ATTN_SPLITS_DEFAULT: usize = 32;
/// Chunks of at least this many tokens use the tensor-core prefill attention;
/// shorter ones use split-K `attention_split` + `attention_merge`.
const PREFILL_ATTN_MIN_TOKENS: usize = 16;
const PREFILL_ATTN_BM: usize = 64;
const PREFILL_ATTN_BN: usize = 64;

/// Chunks of at least this many tokens use the expert-grouped tensor-core
/// MoE kernels; smaller ones (decode) use the per-assignment GEMVs.
const GROUPED_MOE_MIN_TOKENS: usize = 8;
/// Assignments per expert group (the MMA's N dimension).
const MOE_GROUP: usize = 16;
/// Grouped-MoE weight rows per CTA and NVFP4 K step.
const MOE_GROUPED_BR: usize = 64;
const MOE_GROUPED_BK: usize = 64;

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("kernel `{name}` failed: {e:?}")
}

/// Records a closure that enqueues work on the capture context's stream as
/// one `CudaGraph::scope` node (same pattern as the Qwen3 decode graph).
struct KernelGraphOp<F>(F);

impl<F: FnOnce(&ExecutionContext) -> Result<(), DeviceError> + Send> GraphNode
    for KernelGraphOp<F>
{
}

impl<F: FnOnce(&ExecutionContext) -> Result<(), DeviceError> + Send> DeviceOp for KernelGraphOp<F> {
    type Output = ();
    unsafe fn execute(self, ctx: &ExecutionContext) -> Result<(), DeviceError> {
        (self.0)(ctx)
    }
}

impl<F: FnOnce(&ExecutionContext) -> Result<(), DeviceError> + Send> std::future::IntoFuture
    for KernelGraphOp<F>
{
    type Output = Result<(), DeviceError>;
    type IntoFuture = cutile::cuda_async::device_future::DeviceFuture<(), Self>;
    fn into_future(self) -> Self::IntoFuture {
        cutile::cuda_async::device_future::DeviceFuture::failed(DeviceError::Internal(
            "KernelGraphOp is only for graph capture".into(),
        ))
    }
}

/// Lets the capture closure borrow the engine. `CudaGraph::scope` runs the
/// closure synchronously on the calling thread while the borrow is live, so
/// the reference never actually crosses threads.
#[derive(Clone, Copy)]
struct AssertSendSync<'a>(&'a InklingEngine);
unsafe impl Send for AssertSendSync<'_> {}
unsafe impl Sync for AssertSendSync<'_> {}

struct ConvStates {
    /// Ping-pong pairs indexed by `parity`; `[3, C]` f32 each.
    k: [DTensor<f32>; 2],
    v: [DTensor<f32>; 2],
    attn: [DTensor<f32>; 2],
    mlp: [DTensor<f32>; 2],
}

struct Buffers {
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
    /// `PREFILL_ATTN_MIN_TOKENS`: `[rows * splits, HEAD_DIM]` value
    /// accumulators and `[rows, splits]` running max / sum, where
    /// `rows = (PREFILL_ATTN_MIN_TOKENS - 1) * NUM_HEADS`.
    attn_acc: DTensor<f32>,
    attn_m: DTensor<f32>,
    attn_l: DTensor<f32>,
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
    /// `[t_max, 2 * ROW_CH]` f16 message-gate input: `rms(h)` and
    /// `rms(message)` each zero-padded to `ROW_CH` columns.
    gcat: DTensor<f16>,
    g64: DTensor<f32>,
    ids: DTensor<u32>,
    /// `[1]` position of the chunk's first token (read by the kernels).
    pos: DTensor<i32>,
    logits: DTensor<f32>,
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
}

impl InklingOutput {
    pub fn prompt_tps(&self) -> f64 {
        self.prompt_tokens as f64 / self.prompt_elapsed.as_secs_f64().max(1e-9)
    }
    pub fn decode_tps(&self) -> f64 {
        // The first generated token comes from the prefill logits.
        let steps = self.token_ids.len().saturating_sub(1);
        steps as f64 / self.decode_elapsed.as_secs_f64().max(1e-9)
    }
}

pub struct InklingEngine {
    cfg: InklingConfig,
    w: ModelWeights,
    tokenizer: Tokenizer,
    model_dir: PathBuf,
    stream: Arc<Stream>,
    ctx: ExecutionContext,
    t_max: usize,
    max_seq: usize,
    b: Buffers,
    kv: Vec<(DTensor<f16>, DTensor<f16>)>,
    conv: Vec<ConvStates>,
    parity: usize,
    /// Tokens already in the caches.
    pos: usize,
    sampling: Option<SamplingParams>,
    reasoning_effort: f32,
    chat_template: bool,
    identity_order: Vec<i32>,
    /// Host staging for `b.pos`.
    pos_host: Vec<i32>,
    /// Decode CUDA graphs indexed by conv-state parity (captured lazily).
    decode_graphs: Vec<CudaGraph<()>>,
    /// Set once an eager decode step has JIT-compiled every decode kernel.
    decode_warm: bool,
    use_cuda_graphs: bool,
    moe_tiles: MoeTiles,
    attn_splits: usize,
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

        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("failed to load tokenizer.json: {e}"))?;

        let device = Context::new(0).map_err(|e| anyhow!("CUDA init failed: {e:?}"))?;
        let stream = device
            .new_stream()
            .map_err(|e| anyhow!("stream creation failed: {e:?}"))?;
        let ctx = ExecutionContext::new(stream.clone());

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
        let attn_splits = attn_splits_from_env()?;
        let attn_rows = (PREFILL_ATTN_MIN_TOKENS - 1) * NUM_HEADS;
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
            attn_acc: zeros_f32(&[attn_rows * attn_splits, HEAD_DIM])?,
            attn_m: zeros_f32(&[attn_rows, attn_splits])?,
            attn_l: zeros_f32(&[attn_rows, attn_splits])?,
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
            logits: zeros_f32(&[1, cfg.text.unpadded_vocab_size])?,
        };

        let n_cache = cfg.num_cache_layers();
        let mut kv = Vec::with_capacity(n_cache);
        let mut conv = Vec::with_capacity(n_cache);
        for _ in 0..n_cache {
            kv.push((
                zeros_f16(&[NUM_KV_HEADS, max_seq, HEAD_DIM])?,
                zeros_f16(&[NUM_KV_HEADS, max_seq, HEAD_DIM])?,
            ));
            let pair = |c: usize| -> Result<[DTensor<f32>; 2]> {
                Ok([zeros_f32(&[CONV_K - 1, c])?, zeros_f32(&[CONV_K - 1, c])?])
            };
            conv.push(ConvStates {
                k: pair(KV_DIM)?,
                v: pair(KV_DIM)?,
                attn: pair(HIDDEN)?,
                mlp: pair(HIDDEN)?,
            });
        }
        let kv_bytes = n_cache * 2 * NUM_KV_HEADS * max_seq * HEAD_DIM * 2;
        eprintln!(
            "inkling: {n_cache} KV caches x {max_seq} tokens = {:.2} GiB; prefill chunk {t_max}",
            kv_bytes as f64 / (1u64 << 30) as f64
        );

        let identity_order: Vec<i32> = (0..(t_max * TOP_K) as i32).collect();
        let engine = Self {
            cfg,
            w,
            tokenizer,
            model_dir: model_dir.to_path_buf(),
            stream,
            ctx,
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
            pos_host: vec![0],
            decode_graphs: Vec::new(),
            decode_warm: false,
            use_cuda_graphs: true,
            moe_tiles: MoeTiles::from_env()?,
            attn_splits,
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

    fn sync(&self) -> Result<()> {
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
        for c in &self.conv {
            for t in c.k.iter().chain(&c.v).chain(&c.attn).chain(&c.mlp) {
                unsafe {
                    let bytes = t.shape().iter().map(|&d| d as usize).product::<usize>() * 4;
                    cutile::cuda_core::memset_d8_async(dptr(t), 0, bytes, &self.stream)
                        .map_err(|e| anyhow!("memset failed: {e:?}"))?;
                }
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
    fn gemm(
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
        let rank = super::config::GATE_RANK;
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
            .grid((t as u32, NCH as u32, 1))
            .execute(ctx)
        }
        .map_err(kerr("msg_gate_apply"))?;
        Ok(())
    }

    fn conv_state_update(
        &self,
        ctx: &ExecutionContext,
        new: &Tensor<f32>,
        old: &Tensor<f32>,
        src: &Tensor<f32>,
        src_row0: i32,
        channels: usize,
        t: usize,
    ) -> Result<()> {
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
        self.gemm(
            ctx,
            &a.q_side,
            Q_SIDE_ROWS,
            HIDDEN,
            &self.b.xin,
            0,
            t,
            dptr(&self.b.qs),
        )?;
        let (ks, vs) = if a.dynamic_conv {
            (&self.b.ks_dynamic, &self.b.vs_dynamic)
        } else {
            (&self.b.ks_static, &self.b.vs_static)
        };
        debug_assert_eq!(ks.shape()[1] as usize, a.kv_rows);
        self.gemm(
            ctx,
            &a.k_side,
            a.kv_rows,
            HIDDEN,
            &self.b.xin,
            k_block * self.t_max,
            t,
            dptr(ks),
        )?;
        self.gemm(
            ctx,
            &a.v_side,
            a.kv_rows,
            HIDDEN,
            &self.b.xin,
            v_block * self.t_max,
            t,
            dptr(vs),
        )?;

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
            self.conv_state_update(ctx, &state[1 - par], &state[par], src, 0, KV_DIM, t)?;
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
            let splits = self.attn_splits.to_string();
            unsafe {
                attention_split(
                    &*self.b.attn_acc,
                    &*self.b.attn_m,
                    &*self.b.attn_l,
                    &*self.b.q16,
                    &**kc,
                    &**vc,
                    &*self.b.rel,
                    &*self.b.pos,
                    window,
                    group,
                    NUM_HEADS as i32,
                    REL_EXTENT as i32,
                    scale,
                )
                .generics(vec![ATTN_BN.to_string(), splits.clone()])
                .grid((t as u32, NUM_HEADS as u32, self.attn_splits as u32))
                .execute(ctx)
            }
            .map_err(kerr("attention_split"))?;
            unsafe {
                attention_merge(
                    &*self.b.attn16,
                    &*self.b.attn_acc,
                    &*self.b.attn_m,
                    &*self.b.attn_l,
                    &*self.b.qs,
                    NUM_HEADS as i32,
                    (QS_GATE / HEAD_DIM) as i32,
                    QS_SINK as i32,
                )
                .generics(vec![splits])
                .grid((t as u32, NUM_HEADS as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("attention_merge"))?;
        }
        let tmp_ptr = dptr(&self.b.st) + (SLOT_TMP * self.t_max * HIDDEN * 4) as u64;
        self.gemm(ctx, &a.o_proj, HIDDEN, Q_DIM, &self.b.attn16, 0, t, tmp_ptr)?;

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
        if t >= GROUPED_MOE_MIN_TOKENS {
            let n_groups = self.group_assignments_by_expert(n_assign)?;
            self.experts_grouped(ctx, &lw.experts, n_groups)?;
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

    fn experts_grouped(
        &self,
        ctx: &ExecutionContext,
        ex: &ExpertWeights,
        n_groups: usize,
    ) -> Result<()> {
        let tc = &self.cfg.text;
        let (br, bk, tg) = (MOE_GROUPED_BR, MOE_GROUPED_BK, MOE_GROUP);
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
                gen_up.extend([(mt.up_bk / 2).to_string(), (mt.up_bk / 16).to_string()]);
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
                gen_up.push((mt.up_bk / 32).to_string());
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
    fn upload_inputs(&mut self, tokens: &[u32]) -> Result<()> {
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
        self.pos_host[0] = self.pos as i32;
        unsafe {
            memcpy_htod_async(dptr(&self.b.ids), tokens.as_ptr(), t, &self.stream)
                .map_err(|e| anyhow!("token H2D failed: {e:?}"))?;
            memcpy_htod_async(dptr(&self.b.pos), self.pos_host.as_ptr(), 1, &self.stream)
                .map_err(|e| anyhow!("position H2D failed: {e:?}"))?;
        }
        // The host slices must outlive the async copies.
        self.sync()
    }

    /// The whole forward pass for `t` tokens already uploaded by
    /// `upload_inputs`: every op is enqueued on `ctx`'s stream with no host
    /// synchronization or allocation, so with `t == 1` it can be captured as
    /// a CUDA graph. Leaves the last token's raw logits in `b.logits`.
    fn forward_body(
        &self,
        ctx: &ExecutionContext,
        t: usize,
        mut hidden_dump: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<()> {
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
        let mut h = 0usize;
        let mut mask = 0u32;
        for l in 0..lc.core_start {
            let out = other(h);
            mask = self.layer(ctx, l, 0, h, out, mask, t)?;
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
                mask = self.layer(ctx, l, pass, h, out, mask, t)?;
                dump(out)?;
                h = out;
            }
        }
        for l in lc.core_end..tc.num_hidden_layers {
            let out = other(h);
            mask = self.layer(ctx, l, 0, h, out, mask, t)?;
            dump(out)?;
            h = out;
        }

        // final_input depth attention -> norm -> unembed (last token only)
        self.depth_attn(ctx, &self.w.final_query, 1, mask, h, SLOT_BAR, t)?;
        unsafe {
            rms_norm_f16out(
                &*self.b.xin,
                &*self.b.st,
                &*self.w.final_norm,
                self.slot_row0(SLOT_BAR) + (t as i32 - 1),
                0i32,
                chunks(ROW_CH),
                1.0 / HIDDEN as f32,
                tc.rms_norm_eps,
            )
            .generics(vec![ROW_CH.to_string()])
            .grid((1, 1, 1))
            .execute(ctx)
        }
        .map_err(kerr("rms_norm_f16out"))?;
        self.gemm(
            ctx,
            &self.w.unembed,
            tc.unpadded_vocab_size,
            HIDDEN,
            &self.b.xin,
            0,
            1,
            dptr(&self.b.logits),
        )
    }

    /// Copies the last token's logits to the host and applies
    /// `final_logit_softcapping`.
    fn read_logits(&self) -> Result<Vec<f32>> {
        let vocab = self.cfg.text.unpadded_vocab_size;
        let mut logits = vec![0f32; vocab];
        unsafe {
            memcpy_dtoh_async(
                logits.as_mut_ptr(),
                dptr(&self.b.logits),
                vocab,
                &self.stream,
            )
            .map_err(|e| anyhow!("logits D2H failed: {e:?}"))?;
        }
        self.sync()?;
        let cap = self.cfg.text.final_logit_softcapping;
        for x in logits.iter_mut() {
            *x = (*x / cap).tanh() * cap;
        }
        Ok(logits)
    }

    /// Eager forward of up to `t_max` tokens at the current position; returns
    /// the softcapped logits of the last token. With `hidden_dump`, also
    /// returns the hidden state after every applied layer
    /// (`[applied_layers + 1][t * H]`, like transformers' `output_hidden_states`).
    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        hidden_dump: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<f32>> {
        self.upload_inputs(tokens)?;
        self.forward_body(&self.ctx, tokens.len(), hidden_dump)?;
        let logits = self.read_logits()?;
        self.pos += tokens.len();
        self.parity ^= 1;
        Ok(logits)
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
            let engine = AssertSendSync(&*self);
            let graph = CudaGraph::scope(&self.stream, |s| {
                s.record(KernelGraphOp(move |ctx: &ExecutionContext| {
                    engine
                        .0
                        .forward_body(ctx, 1, None)
                        .map_err(|e| DeviceError::Internal(format!("{e:#}")))
                }))
            })
            .map_err(|e| anyhow!("decode graph capture failed: {e:?}"))?;
            graphs.push(graph);
        }
        self.parity = saved;
        self.decode_graphs = graphs;
        Ok(())
    }

    /// One decode step: replays the captured graph for the current parity
    /// (capturing on first use, after an eager step has compiled every kernel).
    fn decode_step(&mut self, token: u32) -> Result<Vec<f32>> {
        if !self.use_cuda_graphs {
            return self.forward_chunk(&[token], None);
        }
        if self.decode_graphs.is_empty() {
            if !self.decode_warm {
                self.decode_warm = true;
                return self.forward_chunk(&[token], None);
            }
            self.capture_decode_graphs()?;
        }
        self.upload_inputs(&[token])?;
        self.decode_graphs[self.parity]
            .launch()
            .sync_on(&self.stream)
            .map_err(|e| anyhow!("decode graph launch failed: {e:?}"))?;
        let logits = self.read_logits()?;
        self.pos += 1;
        self.parity ^= 1;
        Ok(logits)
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

    /// Feeds `tokens` (any length, chunked by `t_max`) and returns the last
    /// token's logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill needs at least one token");
        let mut logits = Vec::new();
        for chunk in tokens.chunks(self.t_max) {
            logits = self.forward_chunk(chunk, None)?;
        }
        Ok(logits)
    }

    /// Single-chunk prefill that also returns per-layer hidden states, for
    /// comparison against `scripts/inkling_reference.py`.
    pub fn prefill_with_hidden_states(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let mut dump = Vec::new();
        let logits = self.forward_chunk(tokens, Some(&mut dump))?;
        Ok((logits, dump))
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.decode_step(token)
    }

    fn pick(&self, logits: &[f32], rng: &mut impl Rng) -> u32 {
        let Some(sp) = self.sampling else {
            return argmax(logits) as u32;
        };
        if sp.temperature <= 0.0 {
            return argmax(logits) as u32;
        }
        let mut cand: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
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

    /// Generates up to `max_new_tokens` from `prompt` (chat template applied
    /// unless disabled), stopping at `<|content_model_end_sampling|>`.
    pub fn generate(&mut self, prompt: &str, max_new_tokens: usize) -> Result<InklingOutput> {
        let ids = self.encode(&self.render_prompt(prompt))?;
        self.generate_ids(&ids, max_new_tokens)
    }

    pub fn generate_ids(&mut self, ids: &[u32], max_new_tokens: usize) -> Result<InklingOutput> {
        ensure!(max_new_tokens > 0, "max_new_tokens must be positive");
        self.reset()?;
        let mut rng = rand::thread_rng();
        let t0 = Instant::now();
        let mut logits = self.prefill(ids)?;
        let prompt_elapsed = t0.elapsed();
        let t1 = Instant::now();
        let mut out = Vec::with_capacity(max_new_tokens);
        loop {
            let next = self.pick(&logits, &mut rng);
            out.push(next);
            if next == self.cfg.eos_token_id || out.len() >= max_new_tokens {
                break;
            }
            if self.pos >= self.max_seq {
                bail!("reached max_seq {} during generation", self.max_seq);
            }
            logits = self.step(next)?;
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
        })
    }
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

fn argmax(xs: &[f32]) -> usize {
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
    fn slot_layout_keeps_blocks_in_depth_attention_window() {
        assert!(SLOT_PREV_BLOCK < MAX_BLOCK_SLOTS);
        assert_eq!(SLOT_BAR, MAX_BLOCK_SLOTS);
        assert!(NUM_SLOTS <= 32);
        assert_eq!(HIDDEN % CHUNK, 0);
        assert_eq!(weights::KV_DYN_COLS, 32);
    }
}
