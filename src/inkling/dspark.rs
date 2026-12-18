//! Speculative decoding (greedy or plain temperature) with Inkling-2-Mini's own draft head
//! (`mtp.safetensors`, `mtp_config`): a DSpark/DFlare block drafter.
//!
//! # Draft
//! Each round drafts 7 tokens in one forward of 3 small dense layers over a
//! block of 8 positions `p .. p + 8`: the anchor (the last committed token,
//! at position `p`) embedded with the target's `embed` + `embed_norm`, then 7
//! copies of `mask_embed`. Attention inside the block is bidirectional; it
//! also sees context K/V that each draft layer builds from the target's
//! features ("taps") at every committed position (all of them for the global
//! layer, the 1024 before the block for local layers). Rows 1..8 of the
//! final hidden state predict the tokens *at* positions `p + 1 .. p + 8`:
//! their base logits (target LM head) are corrected one step at a time by
//! a rank-256 recurrent "Markov" head fed with the previously drafted token,
//! whose `hidden_out` projection is folded into the LM head at load time.
//!
//! # Taps
//! `target_layer_ids = [5, 23, 41, 48]` are layer *visits* (loop passes
//! counted): the running partial block `h` at the input of visits 5, 23 and
//! 41, and the target's final-norm output. The target records them in
//! `Buffers::taps` for every token of a prefill chunk or verify.
//!
//! # Round
//! `draft_policy.rs` picks how many of the 7 drafts to verify each round (or
//! a plain step instead) from running acceptance and measured round costs.
//! `verify` runs the anchor and those drafts through the target at
//! `p .. p + k + 1` without advancing it: the conv inputs are recorded instead of
//! advancing the conv states, and every row gets logits and a device
//! argmax. With `k` drafts accepted, `commit(k + 1)` rebuilds the conv
//! states after token `k` and writes the draft context K/V for the 8
//! verified rows (rows past `k` are overwritten by the next block). The next
//! anchor is the target's argmax at row `k`.
//!
//! # Sampling (T > 0)
//! Plain temperature sampling speculates too, by exact rejection sampling.
//! The drafts are deterministic (a point-mass `q`), so "draw `y ~ p_i` from
//! verify row `i`, accept the draft iff `y` equals it, else emit `y`" is the
//! textbook rule: accept with `p_i(x)`, otherwise a draw from `p_i` with `x`
//! removed; the last row's draw is the bonus. `verify_select` draws each row
//! by Gumbel-max with the noise plain decoding uses at that position (hash
//! of seed, fed position, token id), so every committed token is the same
//! function of its context and the seed as in plain decoding: one seed gives
//! the same text up to the verify path's numerics, through n-gram rounds,
//! rollback and EOS alike. DSpark draws its drafts with that same noise
//! (Gumbel coupling, `GROUT_INKLING_GUMBEL_DRAFT`), which changes only the
//! acceptance rate, never the output. Where rounds don't pay, the loop
//! verifies fewer drafts or decodes plainly (`draft_policy.rs`).
//!
//! Every per-round scalar lives in `Buffers::spec` (`SPEC_*` slots), so the
//! commit, draft and verify phases are each captured once as CUDA graphs.
//!
//! Numerics follow vLLM's `vllm/models/inkling2/nvidia/dspark.py` (and
//! `ops/dspark.py`), but in fp32 activations with f16 weights rather than
//! bf16 throughout.

use crate::tok::TokenizerExt;
use super::config::{
    HEAD_DIM, HIDDEN, KV_DIM, MTP_BLOCK, VERIFY_ROWS, MTP_INTERMEDIATE, MTP_LAYERS, MTP_RANK, MTP_TAPS,
    NUM_HEADS, NUM_KV_HEADS, Q_DIM,
};
use super::dspark_kernels::{
    add_rms_norm, argmax_final, draft_attn_merge, draft_attn_split, fill_mask, head_norm_rope,
    f32_to_f16_amax, markov_conf, markov_logits_argmax, markov_step, rows_to_q8, mix_rmsnorm, silu_mul,
};
use super::engine::{
    ARGMAX_NP, FwdMode, InklingEngine, InklingOutput, Q8_ROWS, RawGraph, dptr, hint_free, kerr, pdl_on,
};
use super::kernels::{embed_norm, q8_dequant};
use super::weights::{self, DTensor, MtpWeights, borrow};
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{memcpy_dtoh_async, memcpy_htod_async};
use cutile::tensor::{Reshape, Tensor};
use cutile::tile_kernel::TileKernel;
use std::sync::Arc;
use std::time::Instant;

/// `Buffers::spec` slots.
/// Position of row 0 of the taps whose draft context K/V `write_ctx` writes.
pub(super) const SPEC_CTX_POS: usize = 0;
/// Taps row of the last committed token before the anchor (`f_rnn`).
pub(super) const SPEC_FRNN_ROW: usize = 1;
/// Anchor position `p` (the draft block covers `p .. p + 8`).
pub(super) const SPEC_ANCHOR_POS: usize = 2;
/// Tokens of the last verify to commit.
pub(super) const SPEC_COMMIT_N: usize = 3;
/// Leading drafts forced by the n-gram drafter (already in `b.ids[1..]`).
pub(super) const SPEC_FORCED_N: usize = 4;
/// Position of a `Phase::Step` token, whose draft context the step writes
/// (separate from `SPEC_CTX_POS` so a Commit can precede it in one upload).
pub(super) const SPEC_STEP_POS: usize = 5;
/// `b.spec` slots `upload_spec` copies.
const SPEC_SLOTS: usize = 6;

/// N-gram rounds: EMA weight of their tokens per round, which the policy
/// prices at the measured 16-row round cost (`DraftPolicy::ngram_rate`);
/// while they don't pay, only `NGRAM_MAX_MATCH`-token matches draft.
const NGRAM_EMA: f64 = 0.25;
const NGRAM_MAX_MATCH: usize = super::ngram::MAX_MATCH;

use super::draft_policy::{
    EXPLORE_ROUNDS, PLAIN_MARGIN, PLAIN_MAX, PLAIN_MIN, PLAIN_REFRESH, PLAIN_REFRESH_NEAR, PROBE_KEEP, PROBE_ROUNDS,
};

/// Draft tokens per round.
pub const DRAFT_TOKENS: usize = MTP_BLOCK - 1;

/// Whether to load the draft head (`--mtp` / `--no-mtp`, default `Auto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpMode {
    /// Load it when `mtp.safetensors` exists and it fits in device memory
    /// next to the target's caches; otherwise log why and decode plainly.
    Auto,
    /// Load it or fail.
    On,
    Off,
}

impl MtpMode {
    /// From a `--mtp` / `--no-mtp` flag pair (clap keeps only the last one).
    pub fn from_flags(on: bool, off: bool) -> Self {
        match (on, off) {
            (_, true) => MtpMode::Off,
            (true, false) => MtpMode::On,
            (false, false) => MtpMode::Auto,
        }
    }
}

/// Device memory `MtpMode::Auto` leaves free after the draft head is loaded.
/// Measured (RTX 5090, `GROUT_MEMLOG=1` / `GROUT_WARMUP_LOG=1`, 229K-320K
/// tokens): the server's warmup allocates ~250 MiB after the head load (JIT
/// modules and the decode / speculative CUDA graphs, cuBLAS), and 196K-303K
/// token sessions (prefix snapshots, n-gram 16-row rounds, greedy, sampled
/// and top-p requests) at most another 32 MiB; the other ~480 MiB leave the
/// desktop room to grow (its use moved by ~0.6 GiB over a day here). The fold's scratch must fit too
/// (`fold_scratch_bytes`, 220 MiB). `GROUT_INKLING_MTP_RESERVE_MIB` overrides it.
const MTP_RESERVE: u64 = 768 << 20;

/// Rows per block of `f32_to_f16_amax`.
const FOLD_BR: usize = 16;

/// Vocab rows per chunk of the Markov-head fold (`fold_markov_head`): 220
/// MiB of scratch (f16 unembedding rows + f32 product) instead of 1.1 GiB.
/// Sized for bit-identity with a single pass over the vocab: cuBLAS picks
/// the `U @ Wh` kernel (m = 256) the same way for any chunk of >= 4096 rows,
/// but its `U @ bh` GEMV (m = 1) reduces differently below ~36K rows (and
/// at 131072) on the RTX 5090 / cuBLAS 13; 36864..98304 all match.
/// `inkling_mtp::markov_fold_chunking_is_bit_identical` checks it.
/// `GROUT_INKLING_FOLD_ROWS` overrides it (rounded up to 64 rows).
fn fold_rows() -> usize {
    std::env::var("GROUT_INKLING_FOLD_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&r| r > 0)
        .unwrap_or(40960)
        .next_multiple_of(64)
}

/// Device scratch of the fold for a `vocab`-row head.
fn fold_scratch_bytes(vocab: usize) -> u64 {
    let rows = fold_rows().min(vocab);
    (rows * (HIDDEN * 2 + MTP_RANK * 4) + vocab.div_ceil(rows) * rows.div_ceil(FOLD_BR) * 4) as u64
}

/// `MTP_RESERVE`, or `GROUT_INKLING_MTP_RESERVE_MIB`.
fn mtp_reserve() -> u64 {
    std::env::var("GROUT_INKLING_MTP_RESERVE_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map_or(MTP_RESERVE, |m| m << 20)
}

/// Free device memory in bytes (`cuMemGetInfo`).
pub fn device_free() -> Result<u64> {
    let (mut free, mut total) = (0usize, 0usize);
    let rc = unsafe { cutile::cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) };
    ensure!(rc as u32 == 0, "cuMemGetInfo failed: {rc:?}");
    Ok(free as u64)
}

const CH: usize = 256;
const ROW_CH: usize = weights::MESSAGE_GATE_HALF;
const QKV_COLS: usize = Q_DIM + 2 * KV_DIM;
const ATTN_BN: usize = 64;
const ATTN_SPLITS: usize = 16;
/// Padded query rows of the block attention's MMA tile.
const Q_ROWS: usize = 16;
const LOGITS_BR: usize = 64;
/// State lanes per CTA of `markov_step`: 32 CTAs of 8 lanes (8 CTAs of 32
/// were latency-bound: a 7-step draft 0.08-0.16 ms slower per round at 10K;
/// 16 lanes ties with 8).
const MARKOV_R: usize = 8;

/// `ring` / `ring_tiles` of a draft cache that never wraps.
const NO_RING: i32 = 1 << 30;

/// Rows of a sliding draft layer's KV ring. The draft at anchor `p` reads
/// keys `p - window .. p + 8`; one launch writes at most `t_max` context
/// rows (a prefill chunk) or a 16-row commit. Sized like the target's rings
/// (`window + t_max`) plus a verify block, so a prefix snapshot survives at
/// least as long as the target's rings allow (`draft_ring_keeps`), rounded
/// up to whole key tiles (`draft_attn_split` reads `ATTN_BN`-row tiles,
/// which must not straddle the wrap).
fn draft_ring_rows(window: usize, t_max: usize) -> usize {
    (window + t_max + VERIFY_ROWS).next_multiple_of(ATTN_BN)
}

/// The loaded draft head and its device state.
pub struct Dspark {
    w: MtpWeights,
    /// `softmax(fuse_weight)` rows: draft layers 0..3, then the Markov head.
    alpha: [[f32; MTP_TAPS]; MTP_LAYERS + 1],
    /// Per draft layer: 0 for global, else the sliding window.
    window: [usize; MTP_LAYERS],
    eps: f32,
    /// LM head folded with `hidden_out`: `[vocab, MTP_RANK]` f16 and `[vocab]`.
    wf: DTensor<f16>,
    bf: DTensor<f32>,
    /// `wf` as int8 codes with an f32 scale per row (`GROUT_INKLING_MARKOV_Q8`,
    /// default on; `0` keeps the f16 head): 51 instead of 102 MB, so a
    /// draft's Markov steps after the first read it from L2. Placeholders
    /// when `wq_on` is false.
    wq: (DTensor<i8>, DTensor<f32>),
    wq_on: bool,
    /// neox RoPE tables `[max_seq, HEAD_DIM / 2]`.
    cos: DTensor<f32>,
    sin: DTensor<f32>,
    /// Per draft layer `[NUM_KV_HEADS, rows, HEAD_DIM]` K and V: position
    /// `p` at row `p % ring[l]`. Sliding layers keep a ring of
    /// `draft_ring_rows`; the global layer keeps every position.
    cache: Vec<(DTensor<f16>, DTensor<f16>)>,
    /// Per draft layer: the int8 cache (codes `[NUM_KV_HEADS, rows, 128]`,
    /// f16 scales `[.., 2]`, `kv_conv_cache`'s format) that replaces the f16
    /// one (then a 1-row placeholder) for the global layer with
    /// `GROUT_INKLING_DRAFT_KV8` (default on with the cuda-oxide PTX).
    kv8: Vec<Option<DraftKv8>>,
    /// Placeholders for the int8 arguments of f16 layers.
    kv8_none: DraftKv8,
    /// Per draft layer: cache rows (`max_seq` for a full cache).
    ring: [usize; MTP_LAYERS],
    // Block activations.
    x: DTensor<f32>,
    dx: DTensor<f32>,
    y16: DTensor<f16>,
    qkv: DTensor<f32>,
    q16: DTensor<f16>,
    attn_acc: DTensor<f32>,
    attn_m: DTensor<f32>,
    attn_l: DTensor<f32>,
    attn16: DTensor<f16>,
    gu: DTensor<f32>,
    act16: DTensor<f16>,
    /// `[MTP_BLOCK, 2H]` f16: final draft hidden `hN` | `f_rnn`.
    hcat: DTensor<f16>,
    /// `[MTP_BLOCK, vocab]` target logits of every `hcat` row; rows 1.. (the
    /// mask rows) are the `DRAFT_TOKENS` base logits of the Markov head.
    base8: DTensor<f32>,
    /// `[DRAFT_TOKENS, 3 * rank]` Markov context.
    rctx: DTensor<f32>,
    state: DTensor<f32>,
    latent: DTensor<f32>,
    mp_v: DTensor<f32>,
    mp_i: DTensor<i32>,
    /// `[4, nb]` confidence partials of `markov_logits_argmax`.
    mp_c: DTensor<f32>,
    /// `[16]`: per draft, its probability under the draft head (0..7) and
    /// its score margin (8..15), from `markov_conf` (when `conf_on`).
    conf: DTensor<f32>,
    /// Compute the draft confidences (`markov_conf` per Markov step).
    conf_on: bool,
    /// `markov_logits_k` per-CTA partials and its finish counter
    /// (`GROUT_INKLING_SIMT_DRAFT=markov`).
    mk_part: DTensor<f32>,
    mk_cnt: DTensor<i32>,
    // Context K/V staging, `t_max` rows.
    ctx16: DTensor<f16>,
    ctxkv: DTensor<f32>,
    /// At T > 0, sample drafts with the target's Gumbel noise instead of
    /// taking the draft's argmax (`GROUT_INKLING_GUMBEL_DRAFT`, default on).
    gumbel_draft: bool,
}

/// An int8 draft KV cache (see `Dspark::kv8`).
struct DraftKv8 {
    k: DTensor<i8>,
    ks: DTensor<f16>,
    v: DTensor<i8>,
    vs: DTensor<f16>,
}

/// `GROUT_INKLING_DRAFT_Q8`: the draft block's dense layers (q/k/v, o,
/// gate/up, down) as Q8_0 instead of f16, on the verify Q8_0 kernels (half
/// the bytes; changes drafts, never outputs). Default on with the PTX; `0`
/// keeps f16 + cuBLAS.
pub(super) fn draft_q8() -> bool {
    static Q: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *Q.get_or_init(|| {
        std::env::var("GROUT_INKLING_DRAFT_Q8").map_or(true, |v| v != "0")
            && super::simt_verify::verify_mode().q8
    })
}

/// Whether the draft's global layer keeps an int8 KV cache
/// (`GROUT_INKLING_DRAFT_KV8`, default on when the cuda-oxide PTX, whose
/// `attn_decode_i8_mt` reads it, is embedded; `0` keeps f16). Drafts only
/// steer acceptance: the output is the same either way.
pub(super) fn draft_kv8() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        super::simt::ptx().is_some() && std::env::var("GROUT_INKLING_DRAFT_KV8").map_or(true, |v| v != "0")
    })
}

/// Lazily captured graphs of the speculative phases, per block size (rows
/// `1..=VERIFY_ROWS`; Commit uses `commit_rows`, Draft and Step one size)
/// and conv parity.
#[derive(Default)]
pub struct SpecGraphs {
    warm: [[bool; VERIFY_ROWS + 1]; 4],
    graphs: [[[Option<RawGraph>; 2]; VERIFY_ROWS + 1]; 4],
    /// First-use eager runs and graph captures so far, and their wall time.
    cold: (usize, f64),
}

#[derive(Debug, Clone, Copy)]
enum Phase {
    /// Conv-state rollback + draft context K/V of the last verify.
    Commit = 0,
    Draft = 1,
    Verify = 2,
    /// A plain one-token decode step that also writes the token's draft
    /// context (a round of 0 drafts, see `draft_policy.rs`).
    Step = 3,
}

/// Markov steps a draft for a `rows`-row verify runs: `rows - 1` with
/// `GROUT_INKLING_SIMT_VERIFY=draft` (later drafts would go unverified),
/// else all `DRAFT_TOKENS` (one Draft graph per parity).
fn draft_steps(rows: usize) -> usize {
    if super::simt_verify::verify_mode().draft {
        rows.saturating_sub(1).clamp(1, DRAFT_TOKENS)
    } else {
        DRAFT_TOKENS
    }
}

/// `SpecGraphs` index of a block size.
fn rows_idx(rows: usize) -> usize {
    debug_assert!((1..=VERIFY_ROWS).contains(&rows));
    rows
}

/// Rows of draft context a commit writes after a verify of `rows`: a whole
/// draft block (or a 16-row block), so there are two Commit graphs. Rows
/// past the verified ones hold stale taps; their positions are past the
/// next anchor, so no draft reads them before a later commit rewrites them.
fn commit_rows(rows: usize) -> usize {
    if rows > MTP_BLOCK { VERIFY_ROWS } else { MTP_BLOCK }
}

impl InklingEngine {
    /// Loads the DSpark draft head from `mtp.safetensors`. Afterwards,
    /// greedy generation decodes speculatively and every prefill also
    /// writes the draft's context.
    pub fn load_mtp(&mut self) -> Result<()> {
        let m = self.cfg.validate_mtp()?.clone();
        ensure!(
            m.sliding_window_size > 0,
            "mtp sliding_window_size must be positive"
        );
        let t0 = Instant::now();
        let mut w = weights::load_mtp(&self.model_dir().to_path_buf(), &self.cfg, &self.stream)?;
        if draft_q8() {
            // Q8_0 block projections, rounded on the device; the f16 ones go.
            for lw in &mut w.layers {
                let q = |t: &Option<DTensor<f16>>| -> Result<weights::Q8Weight> {
                    let t = t.as_ref().context("draft f16 weights")?;
                    let (rows, cols) = (t.shape()[0] as usize, t.shape()[1] as usize);
                    let qt = Arc::new(api::zeros::<i8>(&[rows, cols]).sync_on(&self.stream).map_err(|e| anyhow!("alloc: {e:?}"))?);
                    let st = Arc::new(api::zeros::<f16>(&[rows, cols / 32]).sync_on(&self.stream).map_err(|e| anyhow!("alloc: {e:?}"))?);
                    self.eager(|ctx| unsafe { super::simt_draft::q8_from_f16(ctx, dptr(&qt), dptr(&st), dptr(t), rows * cols / 32) })?;
                    Ok(weights::Q8Weight { q: qt, s: st, rows, cols })
                };
                lw.q8 = Some([q(&lw.wqkv)?, q(&lw.o_proj)?, q(&lw.gate_up)?, q(&lw.down)?]);
                (lw.wqkv, lw.o_proj, lw.gate_up, lw.down) = (None, None, None, None);
            }
        }
        let stream = self.stream.clone();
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
        let vocab = self.cfg.text.unpadded_vocab_size;
        let (rank, inter, max_seq, t_max) = (MTP_RANK, MTP_INTERMEDIATE, self.max_seq, self.t_max);

        let mut alpha = [[0f32; MTP_TAPS]; MTP_LAYERS + 1];
        for (r, row) in alpha.iter_mut().enumerate() {
            let raw = &w.fuse_weight[r * MTP_TAPS..(r + 1) * MTP_TAPS];
            let mx = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f64> = raw.iter().map(|&x| ((x - mx) as f64).exp()).collect();
            let sum: f64 = e.iter().sum();
            for (a, e) in row.iter_mut().zip(&e) {
                *a = (e / sum) as f32;
            }
        }
        let mut window = [0usize; MTP_LAYERS];
        for &l in &m.local_layer_ids {
            window[l] = m.sliding_window_size;
        }

        // Fold `hidden_out` into the LM head: wf = U @ Wh, bf = U @ bh, with U
        // the target's (Q8_0) unembedding, dequantized for the fold only.
        let (wf, bf) = self.fold_markov_head(&w, fold_rows())?;
        let wq_on = std::env::var("GROUT_INKLING_MARKOV_Q8").map_or(true, |v| v != "0");
        let wq_rows = if wq_on { vocab } else { LOGITS_BR };
        let q = Arc::new(api::zeros::<i8>(&[wq_rows, rank]).sync_on(&stream).map_err(|e| anyhow!("alloc: {e:?}"))?);
        let sc = Arc::new(api::zeros::<f32>(&[wq_rows]).sync_on(&stream).map_err(|e| anyhow!("alloc: {e:?}"))?);
        if wq_on {
            self.eager(|ctx| unsafe {
                rows_to_q8(&*q, &*sc, &*wf)
                    .generics(vec![LOGITS_BR.to_string(), rank.to_string()])
                    .grid((vocab.div_ceil(LOGITS_BR) as u32, 1, 1))
                    .execute(ctx)
                    .map_err(kerr("rows_to_q8"))
                    .map(|_| ())
            })?;
        }
        let wq = (q, sc);
        // neox RoPE: angle(p, i) = p * theta^(-2i / head_dim).
        let half = HEAD_DIM / 2;
        let mut cos = vec![0f32; max_seq * half];
        let mut sin = vec![0f32; max_seq * half];
        for i in 0..half {
            let inv = m.rope_theta.powf(-((2 * i) as f64) / HEAD_DIM as f64);
            for p in 0..max_seq {
                let a = p as f64 * inv;
                cos[p * half + i] = a.cos() as f32;
                sin[p * half + i] = a.sin() as f32;
            }
        }
        let upload = |v: Vec<f32>| -> Result<DTensor<f32>> {
            Ok(Arc::new(
                api::copy_host_vec_to_device(&Arc::new(v))
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("H2D copy failed: {e:?}"))?
                    .reshape(&[max_seq, half])
                    .map_err(|e| anyhow!("reshape failed: {e:?}"))?,
            ))
        };
        let (cos, sin) = (upload(cos)?, upload(sin)?);

        let zeros_i8 = |shape: &[usize]| -> Result<DTensor<i8>> {
            Ok(Arc::new(
                api::zeros::<i8>(shape)
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("alloc: {e:?}"))?,
            ))
        };
        let kv8_new = |rows: usize| -> Result<DraftKv8> {
            Ok(DraftKv8 {
                k: zeros_i8(&[NUM_KV_HEADS, rows, HEAD_DIM])?,
                ks: zeros_f16(&[NUM_KV_HEADS, rows, 2])?,
                v: zeros_i8(&[NUM_KV_HEADS, rows, HEAD_DIM])?,
                vs: zeros_f16(&[NUM_KV_HEADS, rows, 2])?,
            })
        };
        let ring = self.draft_cache_rows()?;
        let mut cache = Vec::with_capacity(MTP_LAYERS);
        let mut kv8 = Vec::with_capacity(MTP_LAYERS);
        for (l, &rows) in ring.iter().enumerate() {
            let q8 = window[l] == 0 && draft_kv8();
            let f16_rows = if q8 { 1 } else { rows };
            cache.push((
                zeros_f16(&[NUM_KV_HEADS, f16_rows, HEAD_DIM])?,
                zeros_f16(&[NUM_KV_HEADS, f16_rows, HEAD_DIM])?,
            ));
            kv8.push(if q8 { Some(kv8_new(rows)?) } else { None });
        }
        let kv8_none = kv8_new(1)?;
        let nb = vocab.div_ceil(LOGITS_BR);
        let base8 = zeros_f32(&[MTP_BLOCK, vocab])?;
        let d = Dspark {
            alpha,
            window,
            eps: m.rms_norm_eps,
            wf,
            bf,
            wq,
            wq_on,
            cos,
            sin,
            cache,
            kv8,
            kv8_none,
            ring,
            x: zeros_f32(&[MTP_BLOCK, HIDDEN])?,
            dx: zeros_f32(&[MTP_BLOCK, HIDDEN])?,
            y16: zeros_f16(&[MTP_BLOCK, HIDDEN])?,
            qkv: zeros_f32(&[MTP_BLOCK, QKV_COLS])?,
            // `head_norm_rope` stores to `q_out[t, h]` with `(t, h)` the block
            // id, so cuTile requires `q_out` to cover its whole grid: up to
            // `t_max` rows (context writes, which have no query heads) and
            // every head slot. Only `[0..8, 0..NUM_HEADS]` is ever written.
            q16: zeros_f16(&[Q_ROWS.max(t_max), NUM_HEADS + 2 * NUM_KV_HEADS, HEAD_DIM])?,
            attn_acc: zeros_f32(&[NUM_HEADS * ATTN_SPLITS, Q_ROWS, HEAD_DIM])?,
            attn_m: zeros_f32(&[NUM_HEADS * Q_ROWS, ATTN_SPLITS])?,
            attn_l: zeros_f32(&[NUM_HEADS * Q_ROWS, ATTN_SPLITS])?,
            attn16: zeros_f16(&[Q_ROWS, Q_DIM])?,
            gu: zeros_f32(&[MTP_BLOCK, 2 * inter])?,
            act16: zeros_f16(&[MTP_BLOCK, inter])?,
            hcat: zeros_f16(&[MTP_BLOCK, 2 * HIDDEN])?,
            base8,
            rctx: zeros_f32(&[DRAFT_TOKENS, 3 * rank])?,
            state: zeros_f32(&[2, rank])?,
            latent: zeros_f32(&[1, rank])?,
            mp_v: zeros_f32(&[1, nb])?,
            mp_i: zeros_i32(&[1, nb])?,
            mp_c: zeros_f32(&[4, nb])?,
            conf: zeros_f32(&[16])?,
            mk_part: zeros_f32(&[super::simt_draft::MARKOV_PART * super::simt_draft::markov_blocks(vocab)])?,
            mk_cnt: zeros_i32(&[1])?,
            conf_on: std::env::var("GROUT_MTP_CONF").is_ok_and(|v| v != "0")
                || self.draft_policy.conf != super::draft_policy::ConfWindow::Off,
            ctx16: zeros_f16(&[t_max, HIDDEN])?,
            ctxkv: zeros_f32(&[t_max, 2 * KV_DIM])?,
            gumbel_draft: std::env::var("GROUT_INKLING_GUMBEL_DRAFT").map_or(true, |v| v != "0"),
            w,
        };
        self.dspark = Some(d);
        self.sync()?;
        eprintln!(
            "inkling: DSpark draft ready in {:.1}s (alpha {:?})",
            t0.elapsed().as_secs_f64(),
            self.dspark.as_ref().map(|d| d.alpha)
        );
        Ok(())
    }

    /// The Markov head's LM-head fold `wf = f16(U @ Wh)` (`[vocab, rank]`)
    /// and `bf = U @ bh` (`[vocab]`, f32), with `U` the target's Q8_0
    /// unembedding. Runs on the device in `chunk`-row pieces of the vocab
    /// (dequantize to f16, two cuBLAS GEMMs, round to f16 with a max-|x|
    /// per row block for the overflow check), so the scratch is one chunk
    /// (`fold_scratch_bytes`) instead of a whole f16 copy of the
    /// unembedding. The last chunk ends at `vocab`, overlapping the one
    /// before, so every GEMM has the same shape: cuBLAS chooses its kernel
    /// (and so the summation order) by shape, and a short tail chunk would
    /// round differently (see `fold_rows`).
    fn fold_markov_head(&self, w: &MtpWeights, chunk: usize) -> Result<(DTensor<f16>, DTensor<f32>)> {
        let vocab = self.cfg.text.unpadded_vocab_size;
        let rank = MTP_RANK;
        let u = &self.w.unembed;
        ensure!(u.rows == vocab && u.cols == HIDDEN, "unembedding {}x{}", u.rows, u.cols);
        ensure!(chunk > 0 && chunk % 64 == 0, "fold chunk {chunk} rows");
        let chunk = chunk.min(vocab);
        let alloc = |n: usize| -> Result<u64> {
            unsafe { cutile::cuda_core::malloc_async(n, &self.stream) }.map_err(|e| anyhow!("fold alloc: {e:?}"))
        };
        let new_f16 = |shape: &[usize]| -> Result<DTensor<f16>> {
            Ok(Arc::new(
                api::zeros::<f16>(shape).sync_on(&self.stream).map_err(|e| anyhow!("alloc: {e:?}"))?,
            ))
        };
        let wf = new_f16(&[vocab, rank])?;
        let bf: DTensor<f32> = Arc::new(
            api::zeros::<f32>(&[vocab]).sync_on(&self.stream).map_err(|e| anyhow!("alloc: {e:?}"))?,
        );
        let (nchunks, cblocks) = (vocab.div_ceil(chunk), chunk.div_ceil(FOLD_BR));
        let nblocks = nchunks * cblocks;
        let (u16p, f32p, amaxp) = (alloc(chunk * HIDDEN * 2)?, alloc(chunk * rank * 4)?, alloc(nblocks * 4)?);
        let stream = &self.stream;
        let res = self.eager(|ctx| {
            for c in 0..nchunks {
                // The last chunk ends at `vocab` (overlapping the one before),
                // so every GEMM has the same shape (see the doc comment).
                let row0 = (c * chunk).min(vocab - chunk);
                let n = chunk;
                unsafe {
                    let uq = borrow::<i8>(stream, dptr(&u.q) + (row0 * HIDDEN) as u64, &[n, HIDDEN]);
                    let us = borrow::<f16>(
                        stream,
                        dptr(&u.s) + (row0 * (HIDDEN / 32) * 2) as u64,
                        &[n, HIDDEN / 32],
                    );
                    let u16 = borrow::<f16>(stream, u16p, &[n, HIDDEN]);
                    q8_dequant(&u16, &uq, &us)
                        .generics(vec!["64".into(), "128".into(), "4".into()])
                        .grid((n.div_ceil(64) as u32, (HIDDEN / 128) as u32, 1))
                        .execute(ctx)
                        .map_err(kerr("q8_dequant"))?;
                    self.gemm(ctx, &w.hidden_out_t, rank, HIDDEN, &u16, 0, n, f32p)?;
                    self.gemm(ctx, &w.hidden_out_bias, 1, HIDDEN, &u16, 0, n, dptr(&bf) + (row0 * 4) as u64)?;
                    let x = borrow::<f32>(stream, f32p, &[n, rank]);
                    let out = borrow::<f16>(stream, dptr(&wf) + (row0 * rank * 2) as u64, &[n, rank]);
                    let amax = borrow::<f32>(stream, amaxp + (c * cblocks * 4) as u64, &[cblocks]);
                    f32_to_f16_amax(&out, &amax, &x, n as i32)
                        .generics(vec![FOLD_BR.to_string(), rank.to_string()])
                        .grid((n.div_ceil(FOLD_BR) as u32, 1, 1))
                        .execute(ctx)
                        .map_err(kerr("f32_to_f16_amax"))?;
                }
            }
            let mut amax = vec![0f32; nblocks];
            unsafe {
                memcpy_dtoh_async(amax.as_mut_ptr(), amaxp, nblocks, &self.stream)
                    .map_err(|e| anyhow!("fold D2H failed: {e:?}"))?;
            }
            Ok(amax)
        });
        for p in [u16p, f32p, amaxp] {
            unsafe { cutile::cuda_core::free_async(p, &self.stream) }.map_err(|e| anyhow!("free: {e:?}"))?;
        }
        self.sync()?;
        let max_abs = res?.iter().fold(0f32, |a, &x| a.max(x));
        ensure!(max_abs < 6.0e4, "folded Markov head |w| = {max_abs} overflows f16");
        Ok((wf, bf))
    }

    /// FNV-1a hashes of the folded Markov head's `wf` and `bf` bytes when
    /// folded in `chunk`-row pieces (a multiple of 64; 0 hashes the loaded
    /// head), for tests. Needs the draft head loaded.
    #[doc(hidden)]
    pub fn markov_fold_hash(&self, chunk: usize) -> Result<(u64, u64)> {
        let d = self.dsp()?;
        let (wf, bf) = if chunk == 0 { (d.wf.clone(), d.bf.clone()) } else { self.fold_markov_head(&d.w, chunk)? };
        let mut a = vec![f16::from_f32(0.0); wf.shape().iter().product::<i32>() as usize];
        let mut b = vec![0f32; bf.shape().iter().product::<i32>() as usize];
        unsafe {
            memcpy_dtoh_async(a.as_mut_ptr(), dptr(&wf), a.len(), &self.stream).map_err(|e| anyhow!("{e:?}"))?;
            memcpy_dtoh_async(b.as_mut_ptr(), dptr(&bf), b.len(), &self.stream).map_err(|e| anyhow!("{e:?}"))?;
        }
        self.sync()?;
        let fnv = |bytes: &mut dyn Iterator<Item = u8>| {
            bytes.fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x as u64).wrapping_mul(0x0100_0000_01b3))
        };
        Ok((
            fnv(&mut a.iter().flat_map(|x| x.to_bits().to_le_bytes())),
            fnv(&mut b.iter().flat_map(|x| x.to_le_bytes())),
        ))
    }

    /// Cache rows of each draft layer: a ring of `draft_ring_rows` for the
    /// sliding layers (unless `GROUT_INKLING_KV_RING=0`, or the ring would
    /// not be shorter than `max_seq`), `max_seq` for the global one.
    fn draft_cache_rows(&self) -> Result<[usize; MTP_LAYERS]> {
        let m = self.cfg.validate_mtp()?;
        let ring_enabled = std::env::var("GROUT_INKLING_KV_RING").as_deref() != Ok("0");
        let ring = draft_ring_rows(m.sliding_window_size, self.t_max);
        let mut rows = [self.max_seq; MTP_LAYERS];
        for &l in &m.local_layer_ids {
            if ring_enabled && ring < self.max_seq {
                rows[l] = ring;
            }
        }
        Ok(rows)
    }

    /// Whether a prefix snapshot at `pos` still has its draft context once
    /// the KV writes reach (excluding) `end` (see `note_kv_write`): drafting
    /// from `pos` reads keys `pos - window ..` of the sliding layers, and the
    /// draft and commit phases write up to `VERIFY_ROWS` rows past `end`.
    /// Always true without the draft or its rings.
    pub(super) fn draft_ring_keeps(&self, pos: usize, end: usize) -> bool {
        let Some(d) = &self.dspark else { return true };
        d.window
            .iter()
            .zip(&d.ring)
            .all(|(&w, &r)| w == 0 || r >= self.max_seq || end + VERIFY_ROWS <= pos + r - w)
    }

    /// The draft's sliding-window rings, as `InklingEngine::ring_buffers`
    /// lists them: K / V device bases, ring rows, window.
    pub(super) fn draft_ring_buffers(&self) -> Vec<(u64, u64, usize, usize)> {
        let Some(d) = &self.dspark else { return Vec::new() };
        (0..MTP_LAYERS)
            .filter(|&l| d.window[l] > 0 && d.ring[l] < self.max_seq)
            .map(|l| (dptr(&d.cache[l].0), dptr(&d.cache[l].1), d.ring[l], d.window[l]))
            .collect()
    }

    /// Device memory the draft head keeps once loaded, and the transient
    /// extra `load_mtp` needs for the LM-head fold (f16 unembedding + f32
    /// result): weights (about the file size), folded head, RoPE tables, the
    /// f16 context K/V (4 KiB per token for the global draft layer plus the
    /// two sliding layers' fixed rings, `draft_cache_rows`) and staging.
    pub fn mtp_device_bytes(&self) -> Result<(u64, u64)> {
        let file = std::fs::metadata(self.model_dir().join("mtp.safetensors"))?.len();
        let vocab = self.cfg.text.unpadded_vocab_size as u64;
        let (max_seq, t_max) = (self.max_seq as u64, self.t_max as u64);
        let (h, rank, kvd) = (HIDDEN as u64, MTP_RANK as u64, KV_DIM as u64);
        // f16 head, bias, base logits, and the int8 head + row scales.
        let folded = vocab * rank * 2 + vocab * 4 + MTP_BLOCK as u64 * vocab * 4 + vocab * (rank + 4);
        let rope = max_seq * HEAD_DIM as u64 * 4;
        let m = self.cfg.validate_mtp()?;
        let ctx_kv: u64 = self
            .draft_cache_rows()?
            .iter()
            .enumerate()
            .map(|(l, &r)| {
                let global = !m.local_layer_ids.contains(&l);
                // int8: a code per value and an f16 scale per 64 values.
                let per = if global && draft_kv8() { kvd + kvd / 64 * 2 } else { kvd * 2 };
                2 * r as u64 * per
            })
            .sum();
        let staging = t_max * (h * 2 + 2 * kvd * 4)
            + (Q_ROWS.max(self.t_max) * (NUM_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM * 2) as u64;
        let scratch = fold_scratch_bytes(vocab as usize);
        // Q8_0 block projections (34 bytes per 32 values) instead of the
        // file's 16-bit ones.
        let block = (QKV_COLS * HIDDEN + HIDDEN * Q_DIM + 3 * MTP_INTERMEDIATE * HIDDEN) as u64 * MTP_LAYERS as u64;
        let file = if draft_q8() { file - block * 2 + block / 32 * 34 } else { file };
        Ok((file + folded + rope + ctx_kv + staging + (128 << 20), scratch))
    }

    /// Loads the draft head per `mode`. `Auto` skips it, with a log line,
    /// when `mtp.safetensors` or the config's `mtp_config` is missing, when
    /// it would leave less than `mtp_reserve()` of device memory free (long
    /// `max_seq`: the global draft layer's K/V is 4 KiB per token), or when
    /// the load fails. Returns whether it is loaded.
    pub fn load_mtp_mode(&mut self, mode: MtpMode) -> Result<bool> {
        if mode == MtpMode::Off {
            return Ok(false);
        }
        if mode == MtpMode::On {
            self.load_mtp()?;
            return Ok(true);
        }
        let skip = |why: String| {
            eprintln!("inkling: speculative decoding off: {why} (--no-mtp silences this)");
            Ok(false)
        };
        if let Err(e) = self.cfg.validate_mtp() {
            return skip(format!("{e:#}"));
        }
        let path = self.model_dir().join("mtp.safetensors");
        if !path.exists() {
            return skip(format!(
                "{} not found (`hf download thinkingmachines/Inkling-2-Mini mtp.safetensors --local-dir {}`)",
                path.display(),
                self.model_dir().display()
            ));
        }
        let (keep, scratch) = self.mtp_device_bytes()?;
        self.sync()?;
        let free = device_free()?;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let reserve = mtp_reserve();
        if free < keep + reserve.max(scratch) {
            return skip(format!(
                "the draft head needs {:.2} GiB at --max-seq-len {} and {:.2} GiB of device memory is free \
                 (keeping {:.2} GiB spare); a shorter --max-seq-len (or --prefill-chunk) enables it",
                gib(keep),
                self.max_seq,
                gib(free),
                gib(reserve)
            ));
        }
        if let Err(e) = self.load_mtp() {
            self.dspark = None;
            return skip(format!("loading the draft head failed: {e:#}"));
        }
        let after = device_free()?;
        eprintln!(
            "inkling: device memory free {:.2} -> {:.2} GiB with the draft head (estimated {:.2} GiB)",
            gib(free),
            gib(after),
            gib(keep)
        );
        Ok(true)
    }

    /// Runs every speculative phase once eagerly (JIT) and captures its CUDA
    /// graphs for both conv parities and every block size the loop uses
    /// (verify of 2..=8 rows, 16 for long n-gram copies, their commits, the
    /// draft, the plain step), so no request pays for them. Then times each
    /// round size to seed `draft_policy`'s costs. Prefills `ids` first and
    /// resets afterwards: the phases run on real but meaningless state.
    pub fn warm_spec_graphs(&mut self, ids: &[u32]) -> Result<()> {
        self.dsp()?;
        ensure!(!ids.is_empty(), "warm_spec_graphs needs a prompt");
        self.reset()?;
        self.feed(ids)?;
        let p = self.pos;
        if p + VERIFY_ROWS + 1 > self.max_seq {
            return self.reset();
        }
        // Distinct tokens, so verify rows route to as many experts as text.
        let block: Vec<u32> = (0..VERIFY_ROWS).map(|i| ids[i % ids.len()]).collect();
        let mut phases = vec![(Phase::Commit, MTP_BLOCK), (Phase::Commit, VERIFY_ROWS), (Phase::Step, 1)];
        let mut steps: Vec<usize> = (2..=MTP_BLOCK).map(draft_steps).collect();
        steps.dedup();
        phases.extend(steps.into_iter().map(|s| (Phase::Draft, s)));
        phases.extend((2..=MTP_BLOCK).chain([VERIFY_ROWS]).map(|r| (Phase::Verify, r)));
        let upload = |e: &mut Self, rows: usize| -> Result<()> {
            e.spec_host[SPEC_STEP_POS] = p as i32;
            // Commit 1 token at p, draft from p, verify / step at p.
            e.upload_spec([p as i32, 0, p as i32, 1], Some(&block[..rows]), Some(p))?;
            e.note_kv_write(p + rows);
            Ok(())
        };
        for parity in [0, 1] {
            for &(phase, rows) in &phases {
                self.parity = parity;
                upload(self, rows)?;
                let (pi, ri) = (phase as usize, rows_idx(rows));
                // First call: eager (JIT); then capture this parity's graph.
                for _ in 0..2 {
                    if !self.use_cuda_graphs && self.spec_graphs.warm[pi][ri] {
                        break;
                    }
                    if self.spec_graphs.graphs[pi][ri][parity].is_some() {
                        break;
                    }
                    self.run_phase(phase, rows)?;
                }
                self.sync()?;
            }
        }
        // Round costs as the loop runs them (upload, commit, draft, verify,
        // readback), median of a few.
        let mut times = [None; super::draft_policy::NGRAM + 1];
        for (i, t) in times.iter_mut().enumerate() {
            let rows = match i {
                0 => 1,
                super::draft_policy::NGRAM => VERIFY_ROWS,
                k => k + 1,
            };
            let mut v = Vec::new();
            for rep in 0..7 {
                self.parity = rep % 2;
                let t0 = Instant::now();
                upload(self, rows)?;
                if i == 0 {
                    // Plain steps mostly follow plain steps: no commit.
                    self.run_phase(Phase::Step, 1)?;
                    self.read_u32(&self.b.next, 1)?;
                } else {
                    self.run_phase(Phase::Commit, commit_rows(rows))?;
                    if rows <= MTP_BLOCK {
                        self.run_phase(Phase::Draft, draft_steps(self.round_draft_rows(rows)))?;
                    }
                    self.run_phase(Phase::Verify, rows)?;
                    self.read_u32(&self.b.ids, rows)?;
                    self.read_u32(&self.b.vids, rows)?;
                }
                if rep > 0 {
                    v.push(t0.elapsed().as_secs_f64());
                }
            }
            v.sort_by(f64::total_cmp);
            *t = Some(v[v.len() / 2]);
        }
        self.draft_policy.calibrate(&times);
        eprintln!("inkling: speculative round costs (drafts: expected tokens / ms) {}", self.draft_policy.table());
        self.reset()
    }

    /// Benchmark helper (`inkling_verify_bench`): wall times of `reps`
    /// speculative rounds per size at the current position (after
    /// `warm_spec_graphs` and a `feed`), as the loop runs them (upload,
    /// commit, draft, verify, readback). `sizes` are verify row counts (1 =
    /// a plain step). With `verify_only`, only the verify graph (or the
    /// step) and a sync. Returns per size the sorted times in seconds. The
    /// conv states are scratch afterwards (reset before generating).
    #[doc(hidden)]
    pub fn time_spec_rounds(&mut self, block: &[u32], sizes: &[usize], reps: usize, verify_only: bool) -> Result<Vec<Vec<f64>>> {
        self.dsp()?;
        let p = self.pos;
        ensure!(
            block.len() >= VERIFY_ROWS && p + VERIFY_ROWS + 1 <= self.max_seq,
            "time_spec_rounds: short block or no room"
        );
        let parity = self.parity;
        let mut out = Vec::new();
        for &rows in sizes {
            ensure!((1..=VERIFY_ROWS).contains(&rows), "rows {rows}");
            let mut v = Vec::new();
            for rep in 0..reps + 1 {
                self.parity = rep % 2;
                let t0 = Instant::now();
                self.spec_host[SPEC_STEP_POS] = p as i32;
                self.upload_spec([p as i32, 0, p as i32, 1], Some(&block[..rows]), Some(p))?;
                self.note_kv_write(p + rows);
                if rows == 1 {
                    self.run_phase(Phase::Step, 1)?;
                    self.read_u32(&self.b.next, 1)?;
                } else if verify_only {
                    self.run_phase(Phase::Verify, rows)?;
                    self.sync()?;
                } else {
                    self.run_phase(Phase::Commit, commit_rows(rows))?;
                    if rows <= MTP_BLOCK {
                        self.run_phase(Phase::Draft, draft_steps(self.round_draft_rows(rows)))?;
                        if self.draft_policy.conf != super::draft_policy::ConfWindow::Off {
                            // The loop reads the confidences before verifying.
                            self.read_u32(&self.b.ids, MTP_BLOCK)?;
                        }
                    }
                    self.run_phase(Phase::Verify, rows)?;
                    self.read_u32(&self.b.ids, rows)?;
                    self.read_u32(&self.b.vids, rows)?;
                }
                if rep > 0 {
                    v.push(t0.elapsed().as_secs_f64());
                }
            }
            v.sort_by(f64::total_cmp);
            out.push(v);
        }
        self.parity = parity;
        Ok(out)
    }

    /// Verify rows whose drafts a round of `rows` rows drafts: the whole
    /// block with draft-confidence windows (the window is picked after
    /// drafting), else `rows`.
    fn round_draft_rows(&self, rows: usize) -> usize {
        if self.draft_policy.conf != super::draft_policy::ConfWindow::Off { MTP_BLOCK } else { rows }
    }

    /// Deterministic speculative decoding (`--deterministic`, also
    /// `GROUT_INKLING_DETERMINISTIC=1` at load): the draft policy prices
    /// rounds from a static cost table instead of measured times, so
    /// one request and seed decode the same tokens in every run (see
    /// `draft_policy.rs`). Plain decoding is deterministic either way.
    pub fn set_deterministic(&mut self, on: bool) {
        self.draft_policy.set_deterministic(on);
    }

    pub fn deterministic(&self) -> bool {
        self.draft_policy.deterministic()
    }

    fn dsp(&self) -> Result<&Dspark> {
        self.dspark.as_ref().context("DSpark draft not loaded")
    }

    /// Uploads `b.spec[0..5]`, `block` (the anchor, then any forced
    /// drafts) to `b.ids` and `pos` to `b.pos` (the latter two only when
    /// given). `SPEC_FORCED_N` is the number of forced drafts.
    fn upload_spec(&mut self, spec: [i32; 4], block: Option<&[u32]>, pos: Option<usize>) -> Result<()> {
        debug_assert!(block.is_none_or(|b| (1..=VERIFY_ROWS).contains(&b.len())));
        self.spec_host[..4].copy_from_slice(&spec);
        self.spec_host[SPEC_FORCED_N] = block.map_or(0, |b| b.len() as i32 - 1);
        let pos = pos.map(|p| [p as i32]);
        unsafe {
            memcpy_htod_async(dptr(&self.b.spec), self.spec_host.as_ptr(), SPEC_SLOTS, &self.stream)
                .map_err(|e| anyhow!("spec H2D failed: {e:?}"))?;
            if let Some(a) = block {
                memcpy_htod_async(dptr(&self.b.ids), a.as_ptr(), a.len(), &self.stream)
                    .map_err(|e| anyhow!("anchor H2D failed: {e:?}"))?;
            }
            if let Some(p) = &pos {
                memcpy_htod_async(dptr(&self.b.pos), p.as_ptr(), 1, &self.stream)
                    .map_err(|e| anyhow!("position H2D failed: {e:?}"))?;
            }
        }
        // No sync: copies from pageable memory are staged before the call
        // returns, so the host values may change right away, and the
        // kernels that read them are ordered after them on the stream.
        Ok(())
    }

    /// `mix_rmsnorm` of tap-mix row `r` into f16 `out`.
    #[allow(clippy::too_many_arguments)]
    fn mix(
        &self,
        ctx: &ExecutionContext,
        out: &Tensor<f16>,
        r: usize,
        w: &Tensor<f16>,
        row_idx: i32,
        src_row0: usize,
        src_step: i32,
        out_chunk0: usize,
        rows: usize,
    ) -> Result<()> {
        let d = self.dsp()?;
        let a = d.alpha[r];
        if super::simt_draft::draft_mode().norm {
            let t_max = self.b.taps.shape()[1] as usize;
            return unsafe {
                super::simt_draft::mix_norm(
                    ctx,
                    dptr(out),
                    dptr(&*self.b.taps),
                    dptr(w),
                    a,
                    dptr(&*self.b.spec),
                    row_idx,
                    src_row0,
                    src_step,
                    t_max,
                    out.shape()[1] as usize,
                    out_chunk0 * CH,
                    rows,
                    d.eps,
                    pdl_on(),
                )
            };
        }
        unsafe {
            mix_rmsnorm(
                out,
                &*self.b.taps,
                w,
                a[0],
                a[1],
                a[2],
                a[3],
                &*self.b.spec,
                row_idx,
                hint_free(src_row0),
                src_step,
                0i32,
                out_chunk0 as i32,
                (HIDDEN / CH) as i32,
                1.0 / HIDDEN as f32,
                d.eps,
            )
            .generics(vec![CH.to_string()])
            .grid((rows as u32, 1, 1))
            .execute(ctx)
        }
        .map_err(kerr("mix_rmsnorm"))?;
        Ok(())
    }

    /// Draft context K/V for taps rows `0..rows` at positions
    /// `b.spec[pos_slot] ..`, in every draft layer; the sliding layers skip
    /// rows before `sliding_from` (prefill: rows no later draft reads).
    fn write_ctx_body(&self, ctx: &ExecutionContext, rows: usize, pos_slot: usize, sliding_from: usize) -> Result<()> {
        let d = self.dsp()?;
        for (l, lw) in d.w.layers.iter().enumerate() {
            let t0 = if d.window[l] > 0 { sliding_from.min(rows) } else { 0 };
            let n = rows - t0;
            if n == 0 {
                continue;
            }
            self.mix(ctx, &d.ctx16, l, &lw.dflare_norm, -1, t0, 1, 0, n)?;
            self.gemm(ctx, &lw.wkv_ctx, 2 * KV_DIM, HIDDEN, &d.ctx16, 0, n, dptr(&d.ctxkv))?;
            let ring = if d.ring[l] < self.max_seq { d.ring[l] as i32 } else { NO_RING };
            let q8 = d.kv8[l].as_ref();
            let k8 = q8.unwrap_or(&d.kv8_none);
            unsafe {
                head_norm_rope(
                    &*d.q16,
                    &*d.cache[l].0,
                    &*d.cache[l].1,
                    &*d.ctxkv,
                    &*lw.k_norm_ctx,
                    &*lw.k_norm_ctx,
                    &*d.cos,
                    &*d.sin,
                    &*self.b.spec,
                    pos_slot as i32,
                    hint_free(t0),
                    ring,
                    0i32,
                    d.eps,
                    &*k8.k,
                    &*k8.ks,
                    &*k8.v,
                    &*k8.vs,
                    q8.is_some() as i32,
                )
                .grid((n as u32, (2 * NUM_KV_HEADS) as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("head_norm_rope"))?;
        }
        Ok(())
    }

    /// Writes the draft context for the last `rows` tokens forwarded (taps
    /// rows `0..rows`), which start at position `pos0`, as a prefill that
    /// ends at `feed_end`. The sliding layers write only positions from
    /// `feed_end - window` on: drafting resumes at `feed_end` (the next
    /// token or a snapshot there) and never reads further back. Eager.
    pub(super) fn write_draft_context(&mut self, pos0: usize, rows: usize, feed_end: usize) -> Result<()> {
        ensure!(rows <= self.t_max, "context rows {rows} > t_max");
        let window = self.dsp()?.window.iter().copied().max().unwrap_or(0);
        let sliding_from = feed_end.saturating_sub(window).saturating_sub(pos0);
        let mut spec = [0i32; 4];
        spec.copy_from_slice(&self.spec_host[..4]);
        spec[SPEC_CTX_POS] = pos0 as i32;
        self.upload_spec(spec, None, None)?;
        self.eager(|ctx| self.write_ctx_body(ctx, rows, SPEC_CTX_POS, sliding_from))
    }

    /// `feed` with the draft loaded: every chunk's forward (with taps) and
    /// its draft-context write are enqueued without waiting on the host, as
    /// in the plain `feed`, so the GPU runs the chunks back to back; one
    /// sync at the end. Same kernels and arguments as `forward_chunk` +
    /// `write_draft_context` per chunk (`GROUT_INKLING_FEED_SYNC=1`).
    pub(super) fn feed_with_draft_context(&mut self, tokens: &[u32]) -> Result<()> {
        let end = self.pos + tokens.len();
        let window = self.dsp()?.window.iter().copied().max().unwrap_or(0);
        let starts: Vec<i32> = (0..tokens.len()).step_by(self.t_max).map(|s| (self.pos + s) as i32).collect();
        // Each chunk's `b.spec` (its context position), alive until the sync.
        let specs: Vec<[i32; SPEC_SLOTS]> = starts
            .iter()
            .map(|&s| {
                let mut sp = [0i32; SPEC_SLOTS];
                sp.copy_from_slice(&self.spec_host[..SPEC_SLOTS]);
                sp[SPEC_CTX_POS] = s;
                sp[SPEC_FORCED_N] = 0;
                sp
            })
            .collect();
        let ctx = ExecutionContext::new(self.stream.clone());
        let mut run = || -> Result<()> {
            for ((chunk, start), spec) in tokens.chunks(self.t_max).zip(&starts).zip(&specs) {
                let pos0 = self.pos;
                // SAFETY: `tokens`, `starts` and `specs` outlive the sync below.
                unsafe { self.enqueue_inputs(chunk, start)? };
                self.note_kv_write(pos0 + chunk.len());
                self.forward_body(&ctx, chunk.len(), FwdMode { taps: true, verify: false }, None)?;
                unsafe {
                    memcpy_htod_async(dptr(&self.b.spec), spec.as_ptr(), SPEC_SLOTS, &self.stream)
                        .map_err(|e| anyhow!("spec H2D failed: {e:?}"))?;
                }
                let sliding_from = end.saturating_sub(window).saturating_sub(pos0);
                self.write_ctx_body(&ctx, chunk.len(), SPEC_CTX_POS, sliding_from)?;
                self.pos += chunk.len();
                self.history.extend_from_slice(chunk);
                self.parity ^= 1;
            }
            Ok(())
        };
        let te = Instant::now();
        let ran = run();
        let enq = te.elapsed();
        let synced = self.sync();
        if std::env::var("GROUT_PROMPT_TIMING").is_ok_and(|v| v == "1") {
            eprintln!("feed: host enqueue {:.2} ms, total {:.2} ms", enq.as_secs_f64() * 1e3, te.elapsed().as_secs_f64() * 1e3);
        }
        drop(ctx);
        ran?;
        synced?;
        if let Some(last) = specs.last() {
            self.spec_host[..SPEC_SLOTS].copy_from_slice(last);
        }
        Ok(())
    }

    /// The draft forward and Markov sampling for the anchor in `b.ids[0]` at
    /// `b.spec[SPEC_ANCHOR_POS]`; writes the first `steps` drafts to
    /// `b.ids[1..]` (the Markov head runs one step per draft).
    fn draft_body(&self, ctx: &ExecutionContext, steps: usize) -> Result<()> {
        let steps = steps.clamp(1, DRAFT_TOKENS);
        let d = self.dsp()?;
        let tc = &self.cfg.text;
        let (eps, inv_n, nch) = (d.eps, 1.0 / HIDDEN as f32, (HIDDEN / CH) as i32);
        let rows = MTP_BLOCK as u32;
        let vocab = tc.unpadded_vocab_size;

        // f_rnn: the Markov head's mix of the taps before the anchor, into
        // the second half of every `hcat` row.
        self.mix(
            ctx,
            &d.hcat,
            MTP_LAYERS,
            &d.w.markov_norm,
            SPEC_FRNN_ROW as i32,
            0,
            0,
            HIDDEN / CH,
            MTP_BLOCK,
        )?;

        // Block input: normalized anchor embedding, then mask embeddings.
        unsafe {
            embed_norm(
                &*d.x,
                &*self.b.ids,
                &*self.w.embed,
                &*self.w.embed_norm,
                0i32,
                HIDDEN.div_ceil(ROW_CH) as i32,
                inv_n,
                tc.rms_norm_eps,
            )
            .generics(vec![ROW_CH.to_string()])
            .grid((1, 1, 1))
            .execute(ctx)
        }
        .map_err(kerr("embed_norm"))?;
        unsafe {
            fill_mask(&*d.x, &*d.w.mask_embed)
                .grid((DRAFT_TOKENS as u32, (HIDDEN / 256) as u32, 1))
                .execute(ctx)
        }
        .map_err(kerr("fill_mask"))?;

        let simt_norm = super::simt_draft::draft_mode().norm;
        let add_norm = |w: &Tensor<f16>, out: &Tensor<f16>, add: bool, chunk0: usize| -> Result<()> {
            if simt_norm {
                return unsafe {
                    super::simt_draft::add_norm(
                        ctx,
                        dptr(&*d.x),
                        dptr(&*d.dx),
                        dptr(w),
                        dptr(out),
                        add,
                        0,
                        out.shape()[1] as usize,
                        chunk0 * CH,
                        MTP_BLOCK,
                        eps,
                        pdl_on(),
                    )
                };
            }
            unsafe {
                add_rms_norm(
                    &*d.x,
                    &*d.dx,
                    w,
                    out,
                    add as i32,
                    0i32,
                    chunk0 as i32,
                    nch,
                    inv_n,
                    eps,
                )
                .generics(vec![CH.to_string()])
                .grid((rows, 1, 1))
                .execute(ctx)
            }
            .map_err(kerr("add_rms_norm"))?;
            Ok(())
        };
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        for (l, lw) in d.w.layers.iter().enumerate() {
            add_norm(&lw.input_norm, &d.y16, l > 0, 0)?;
            let wq8 = lw.q8.as_ref();
            if let Some(q) = wq8 {
                self.dense(ctx, &q[0], &d.y16, 0, MTP_BLOCK, &d.qkv, 0, true)?;
            } else {
            self.gemm(ctx, lw.wqkv.as_ref().context("draft f16 weights")?, QKV_COLS, HIDDEN, &d.y16, 0, MTP_BLOCK, dptr(&d.qkv))?;
            }
            let (kc, vc) = (&d.cache[l].0, &d.cache[l].1);
            let (ring, ring_tiles) = if d.ring[l] < self.max_seq {
                (d.ring[l] as i32, (d.ring[l] / ATTN_BN) as i32)
            } else {
                (NO_RING, NO_RING)
            };
            let q8 = d.kv8[l].as_ref();
            let k8 = q8.unwrap_or(&d.kv8_none);
            unsafe {
                head_norm_rope(
                    &*d.q16,
                    &**kc,
                    &**vc,
                    &*d.qkv,
                    &*lw.q_norm,
                    &*lw.k_norm,
                    &*d.cos,
                    &*d.sin,
                    &*self.b.spec,
                    SPEC_ANCHOR_POS as i32,
                    0f32,
                    ring,
                    NUM_HEADS as i32,
                    eps,
                    &*k8.k,
                    &*k8.ks,
                    &*k8.v,
                    &*k8.vs,
                    q8.is_some() as i32,
                )
                .grid((rows, (NUM_HEADS + 2 * NUM_KV_HEADS) as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("head_norm_rope"))?;
            if let Some(k8) = q8 {
                // Int8 global cache: the multi-tile cuda-oxide kernel in draft
                // mode, both 16-row tiles of the 24 block rows in one CTA.
                let a = super::simt_attn::AttnI8 {
                    part_acc: dptr(&*d.attn_acc),
                    part_m: dptr(&*d.attn_m),
                    part_l: dptr(&*d.attn_l),
                    bmp: 0,
                    q: dptr(&*d.q16),
                    k8: dptr(&*k8.k),
                    ks: dptr(&*k8.ks),
                    v8: dptr(&*k8.v),
                    vs: dptr(&*k8.vs),
                    rows_cap: k8.k.shape()[1] as usize,
                    ring_rows: usize::MAX,
                    window: 0,
                    rel: 0,
                    pos: dptr(&*self.b.spec) + 4 * SPEC_ANCHOR_POS as u64,
                    t_len: MTP_BLOCK,
                    group: NUM_HEADS / NUM_KV_HEADS,
                    // `q16` rows hold every head slot head_norm_rope writes
                    // (`NUM_HEADS + 2 * NUM_KV_HEADS`): its row stride in heads.
                    num_heads: NUM_HEADS + 2 * NUM_KV_HEADS,
                    kv_heads: NUM_KV_HEADS,
                    rel_extent: 0,
                    min_tiles: 1,
                    scale,
                    splits: ATTN_SPLITS,
                    kend_off: MTP_BLOCK,
                    list: 0,
                    cnt: 0,
                    list_cap: 0,
                };
                unsafe { super::simt_attn::attn_decode_i8_mt(ctx, &a, 2, false) }?;
            } else if super::simt_attn::attn_mode().draft {
                // The cuda-oxide f16 kernel in draft mode (same partials).
                let a = super::simt_attn::AttnI8 {
                    part_acc: dptr(&*d.attn_acc),
                    part_m: dptr(&*d.attn_m),
                    part_l: dptr(&*d.attn_l),
                    bmp: 3 * Q_ROWS,
                    q: dptr(&*d.q16),
                    k8: dptr(&**kc),
                    ks: 0,
                    v8: dptr(&**vc),
                    vs: 0,
                    rows_cap: kc.shape()[1] as usize,
                    ring_rows: if ring_tiles == NO_RING { usize::MAX } else { ring_tiles as usize * ATTN_BN },
                    window: d.window[l],
                    rel: 0,
                    pos: dptr(&*self.b.spec) + 4 * SPEC_ANCHOR_POS as u64,
                    t_len: MTP_BLOCK,
                    group: NUM_HEADS / NUM_KV_HEADS,
                    num_heads: NUM_HEADS + 2 * NUM_KV_HEADS,
                    kv_heads: NUM_KV_HEADS,
                    rel_extent: 0,
                    min_tiles: 1,
                    scale,
                    splits: ATTN_SPLITS,
                    kend_off: MTP_BLOCK,
                    list: 0,
                    cnt: 0,
                    list_cap: 0,
                };
                unsafe { super::simt_attn::attn_decode_f16(ctx, &a, false) }?;
            } else {
            unsafe {
                draft_attn_split(
                    &*d.attn_acc,
                    &*d.attn_m,
                    &*d.attn_l,
                    &*d.q16,
                    &**kc,
                    &**vc,
                    &*self.b.spec,
                    SPEC_ANCHOR_POS as i32,
                    d.window[l] as i32,
                    ring_tiles,
                    (NUM_HEADS / NUM_KV_HEADS) as i32,
                    scale,
                )
                .generics(vec![ATTN_BN.to_string(), ATTN_SPLITS.to_string()])
                .grid((NUM_HEADS as u32, ATTN_SPLITS as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("draft_attn_split"))?;
            }
            unsafe {
                draft_attn_merge(&*d.attn16, &*d.attn_acc, &*d.attn_m, &*d.attn_l)
                    .generics(vec![ATTN_SPLITS.to_string()])
                    .grid((NUM_HEADS as u32, 1, 1))
                    .execute(ctx)
            }
            .map_err(kerr("draft_attn_merge"))?;
            if let Some(q) = wq8 {
                self.dense(ctx, &q[1], &d.attn16, 0, MTP_BLOCK, &d.dx, 0, true)?;
            } else {
            self.gemm(ctx, lw.o_proj.as_ref().context("draft f16 weights")?, HIDDEN, Q_DIM, &d.attn16, 0, MTP_BLOCK, dptr(&d.dx))?;
            }
            add_norm(&lw.post_attn_norm, &d.y16, true, 0)?;
            if let Some(q) = wq8 {
                self.dense(ctx, &q[2], &d.y16, 0, MTP_BLOCK, &d.gu, 0, true)?;
            } else {
            self.gemm(
                ctx,
                lw.gate_up.as_ref().context("draft f16 weights")?,
                2 * MTP_INTERMEDIATE,
                HIDDEN,
                &d.y16,
                0,
                MTP_BLOCK,
                dptr(&d.gu),
            )?;
            }
            unsafe {
                silu_mul(&*d.act16, &*d.gu, (MTP_INTERMEDIATE / CH) as i32)
                    .generics(vec![CH.to_string()])
                    .grid((rows, (MTP_INTERMEDIATE / CH) as u32, 1))
                    .execute(ctx)
            }
            .map_err(kerr("silu_mul"))?;
            if let Some(q) = wq8 {
                self.dense(ctx, &q[3], &d.act16, 0, MTP_BLOCK, &d.dx, 0, true)?;
            } else {
            self.gemm(
                ctx,
                lw.down.as_ref().context("draft f16 weights")?,
                HIDDEN,
                MTP_INTERMEDIATE,
                &d.act16,
                0,
                MTP_BLOCK,
                dptr(&d.dx),
            )?;
            }
        }
        // Final norm into the first half of `hcat`.
        add_norm(&d.w.norm, &d.hcat, true, 0)?;

        // Base logits of the 7 mask rows (hcat rows 1..8, the first H
        // columns): all 8 rows in one Q8_0 pass, `base` views rows 1.. .
        debug_assert_eq!(Q8_ROWS, MTP_BLOCK);
        self.gemm_q8_rows(ctx, &self.w.unembed, &d.hcat, 0, &d.base8, 0)?;
        self.gemm(
            ctx,
            &d.w.rnn_wb,
            3 * MTP_RANK,
            2 * HIDDEN,
            &d.hcat,
            1,
            DRAFT_TOKENS,
            dptr(&d.rctx),
        )?;
        let nb = vocab.div_ceil(LOGITS_BR);
        // The int8 head, or (f16 head) views of the f16 head's memory with
        // the extents the kernel's launch checks expect (never read).
        let (wq_t, ws_t) = if d.wq_on {
            (unsafe { borrow::<i8>(&self.stream, dptr(&d.wq.0), &[vocab, MTP_RANK]) }, unsafe {
                borrow::<f32>(&self.stream, dptr(&d.wq.1), &[vocab])
            })
        } else {
            (unsafe { borrow::<i8>(&self.stream, dptr(&d.wf), &[vocab, MTP_RANK]) }, unsafe {
                borrow::<f32>(&self.stream, dptr(&d.bf), &[vocab])
            })
        };
        let simt_markov = d.wq_on && super::simt_draft::draft_mode().markov;
        let mk = super::simt_draft::MarkovArgs {
            ids: dptr(&*self.b.ids),
            conf: dptr(&*d.conf),
            part: dptr(&*d.mk_part),
            cnt: dptr(&*d.mk_cnt),
            wq: dptr(&*d.wq.0),
            wqs: dptr(&*d.wq.1),
            latent: dptr(&*d.latent),
            base: dptr(&*d.base8),
            bf: dptr(&*d.bf),
            spec: dptr(&*self.b.spec),
            samp: dptr(&*self.b.samp),
            vocab,
            cap: tc.final_logit_softcapping,
            gumbel: d.gumbel_draft,
        };
        for i in 0..steps {
            if simt_markov {
                unsafe {
                    super::simt_draft::markov_step(
                        ctx,
                        dptr(&*d.state),
                        dptr(&*d.latent),
                        dptr(&*d.rctx),
                        dptr(&*d.w.rnn_bias),
                        dptr(&*d.w.rnn_wa),
                        dptr(&*d.w.markov_w1),
                        dptr(&*self.b.ids),
                        i,
                        pdl_on(),
                    )?;
                    super::simt_draft::markov_logits(ctx, &mk, i, pdl_on())?;
                }
                continue;
            }
            unsafe {
                markov_step(
                    &*d.state,
                    &*d.latent,
                    &*d.rctx,
                    &*d.w.rnn_bias,
                    &*d.w.rnn_wa,
                    &*d.w.markov_w1,
                    &*self.b.ids,
                    i as i32,
                    (i % 2) as i32,
                    ((i + 1) % 2) as i32,
                )
                .generics(vec![MARKOV_R.to_string()])
                .grid(((MTP_RANK / MARKOV_R) as u32, 1, 1))
                .execute(ctx)
            }
            .map_err(kerr("markov_step"))?;
            unsafe {
                markov_logits_argmax(
                    &*d.mp_v,
                    &*d.mp_i,
                    &*d.mp_c,
                    &*d.wf,
                    &wq_t,
                    &ws_t,
                    d.wq_on as i32,
                    &*d.latent,
                    &*d.base8,
                    &*d.bf,
                    &*self.b.ids,
                    &*self.b.spec,
                    &*self.b.samp,
                    i as i32,
                    vocab as i32,
                    tc.final_logit_softcapping,
                    d.gumbel_draft as i32,
                )
                .generics(vec![LOGITS_BR.to_string()])
                .grid((nb as u32, 1, 1))
                .execute(ctx)
            }
            .map_err(kerr("markov_logits_argmax"))?;
            unsafe {
                argmax_final(&*self.b.ids, &*d.mp_v, &*d.mp_i, nb as i32, (i + 1) as i32)
                    .generics(vec![ARGMAX_NP.to_string()])
                    .grid((1, 1, 1))
                    .execute(ctx)
            }
            .map_err(kerr("argmax_final"))?;
            if d.conf_on {
                unsafe {
                    markov_conf(&*d.conf, &*d.mp_v, &*d.mp_c, nb as i32, i as i32)
                        .generics(vec![nb.next_power_of_two().to_string()])
                        .grid((1, 1, 1))
                        .execute(ctx)
                }
                .map_err(kerr("markov_conf"))?;
            }
        }
        Ok(())
    }

    /// `rows`: the verify block size (for Commit, the last verify's).
    fn phase_body(&self, ctx: &ExecutionContext, phase: Phase, rows: usize) -> Result<()> {
        match phase {
            Phase::Commit => {
                self.conv_commit(ctx)?;
                self.write_ctx_body(ctx, rows, SPEC_CTX_POS, 0)
            }
            Phase::Draft => self.draft_body(ctx, rows),
            Phase::Verify => self.forward_body(
                ctx,
                rows,
                FwdMode {
                    taps: true,
                    verify: true,
                },
                None,
            ),
            Phase::Step => {
                self.forward_body(
                    ctx,
                    1,
                    FwdMode {
                        taps: true,
                        verify: false,
                    },
                    None,
                )?;
                self.write_ctx_body(ctx, 1, SPEC_STEP_POS, 0)
            }
        }
    }

    /// Runs a phase eagerly (and synchronized) the first time, JIT-compiling
    /// its kernels, then as a CUDA graph captured per conv parity, enqueued
    /// without synchronizing.
    fn run_phase(&mut self, phase: Phase, rows: usize) -> Result<()> {
        let (p, r) = (phase as usize, rows_idx(rows));
        if !self.use_cuda_graphs || !self.spec_graphs.warm[p][r] {
            let cold = self.use_cuda_graphs.then(Instant::now);
            self.spec_graphs.warm[p][r] = true;
            self.eager(|ctx| self.phase_body(ctx, phase, rows))?;
            if let Some(t) = cold {
                self.spec_graphs.cold.0 += 1;
                self.spec_graphs.cold.1 += t.elapsed().as_secs_f64();
            }
            return Ok(());
        }
        if self.spec_graphs.graphs[p][r][self.parity].is_none() {
            let t = Instant::now();
            let graph = self
                .capture_graph(|ctx| self.phase_body(ctx, phase, rows))
                .with_context(|| format!("{phase:?} graph capture failed"))?;
            self.spec_graphs.graphs[p][r][self.parity] = Some(graph);
            self.spec_graphs.cold.0 += 1;
            self.spec_graphs.cold.1 += t.elapsed().as_secs_f64();
        }
        // Enqueue only: the round's readback synchronizes, so the phases run
        // back to back on the GPU.
        let graph = self.spec_graphs.graphs[p][r][self.parity]
            .as_ref()
            .expect("captured above");
        // SAFETY: the graph only references engine- and draft-owned buffers.
        unsafe { graph.launch(&self.stream) }
            .with_context(|| format!("{phase:?} graph launch failed"))
    }

    /// Reads `n` u32 from `src`.
    fn read_u32(&self, src: &Tensor<u32>, n: usize) -> Result<Vec<u32>> {
        let mut out = vec![0u32; n];
        unsafe {
            memcpy_dtoh_async(out.as_mut_ptr(), dptr(src), n, &self.stream)
                .map_err(|e| anyhow!("ids D2H failed: {e:?}"))?;
        }
        self.sync()?;
        Ok(out)
    }

    /// Runs `tokens` (1..=`VERIFY_ROWS` of them) through the
    /// target at the current position without advancing it, and returns
    /// each row's argmax. Follow with `commit`. Eager; for tests and tools.
    pub fn verify(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let rows = tokens.len();
        ensure!((1..=VERIFY_ROWS).contains(&rows), "verify takes 1..={VERIFY_ROWS} tokens");
        self.upload_inputs(tokens)?;
        self.note_kv_write(self.pos + rows);
        self.pending_verify = tokens.to_vec();
        self.eager(|ctx| self.phase_body(ctx, Phase::Verify, rows))?;
        self.read_u32(&self.b.vids, rows)
    }

    /// Softcapped logits of every row of the last `verify`.
    pub fn verify_logits(&self) -> Result<Vec<Vec<f32>>> {
        let vocab = self.cfg.text.unpadded_vocab_size;
        let mut all = vec![0f32; self.pending_verify.len().max(1) * vocab];
        unsafe {
            memcpy_dtoh_async(all.as_mut_ptr(), dptr(&self.b.logits), all.len(), &self.stream)
                .map_err(|e| anyhow!("logits D2H failed: {e:?}"))?;
        }
        self.sync()?;
        let cap = self.cfg.text.final_logit_softcapping;
        Ok(all
            .chunks_exact(vocab)
            .map(|r| r.iter().map(|&x| (x / cap).tanh() * cap).collect())
            .collect())
    }

    /// Keeps the first `n` tokens of the last `verify` (`1..=` its length):
    /// rolls the conv states to the one after token `n - 1`, writes the draft
    /// context for those tokens (when the draft is loaded) and advances the
    /// position. Eager.
    pub fn commit(&mut self, n: usize) -> Result<()> {
        ensure!((1..=VERIFY_ROWS).contains(&n), "commit of {n} tokens");
        let mut spec = [0i32; 4];
        spec.copy_from_slice(&self.spec_host[..4]);
        spec[SPEC_COMMIT_N] = n as i32;
        spec[SPEC_CTX_POS] = self.pos as i32;
        self.upload_spec(spec, None, None)?;
        self.eager(|ctx| {
            self.conv_commit(ctx)?;
            if self.dspark.is_some() {
                self.write_ctx_body(ctx, n, SPEC_CTX_POS, 0)?;
            }
            Ok(())
        })?;
        self.pos += n;
        ensure!(self.pending_verify.len() >= n, "commit without a verified block");
        self.history.extend_from_slice(&self.pending_verify[..n]);
        self.pending_verify.clear();
        Ok(())
    }

    /// Drafts 7 tokens after `anchor` at the current position (the context
    /// must be written up to it) with `f_rnn` from taps row `frnn_row`. Eager;
    /// for tests and tools.
    pub fn draft(&mut self, anchor: u32, frnn_row: usize) -> Result<Vec<u32>> {
        ensure!(self.pos + MTP_BLOCK <= self.max_seq, "draft block past max_seq");
        let mut spec = [0i32; 4];
        spec.copy_from_slice(&self.spec_host[..4]);
        spec[SPEC_FRNN_ROW] = frnn_row as i32;
        spec[SPEC_ANCHOR_POS] = self.pos as i32;
        self.upload_spec(spec, Some(&[anchor]), Some(self.pos))?;
        self.eager(|ctx| self.draft_body(ctx, DRAFT_TOKENS))?;
        Ok(self.read_u32(&self.b.ids, MTP_BLOCK)?[1..].to_vec())
    }

    /// Debug readback of the last draft: `hN` rows (f16 -> f32, `[8, H]`)
    /// and the base logits of the mask rows (`[7, vocab]`).
    pub fn draft_debug(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        let d = self.dsp()?;
        let mut hcat = vec![f16::from_f32(0.0); MTP_BLOCK * 2 * HIDDEN];
        let vocab = self.cfg.text.unpadded_vocab_size;
        let mut base = vec![0f32; DRAFT_TOKENS * vocab];
        unsafe {
            memcpy_dtoh_async(hcat.as_mut_ptr(), dptr(&d.hcat), hcat.len(), &self.stream)
                .map_err(|e| anyhow!("D2H failed: {e:?}"))?;
            let base_ptr = dptr(&d.base8) + (vocab * size_of::<f32>()) as u64;
            memcpy_dtoh_async(base.as_mut_ptr(), base_ptr, base.len(), &self.stream)
                .map_err(|e| anyhow!("D2H failed: {e:?}"))?;
        }
        self.sync()?;
        let hn = hcat
            .chunks_exact(2 * HIDDEN)
            .flat_map(|r| r[..HIDDEN].iter().map(|x| x.to_f32()))
            .collect();
        Ok((hn, base))
    }

    /// The taps of the last forward, `[MTP_TAPS][rows * H]`.
    pub fn read_taps(&self, rows: usize) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(MTP_TAPS);
        for j in 0..MTP_TAPS {
            let mut v = vec![0f32; rows * HIDDEN];
            unsafe {
                memcpy_dtoh_async(
                    v.as_mut_ptr(),
                    dptr(&self.b.taps) + (j * self.t_max * HIDDEN * 4) as u64,
                    v.len(),
                    &self.stream,
                )
                .map_err(|e| anyhow!("taps D2H failed: {e:?}"))?;
            }
            self.sync()?;
            out.push(v);
        }
        Ok(out)
    }

    /// Generation with DSpark speculative decoding, greedy or at the plain
    /// temperature of `SamplingParams` (no top-k / top-p / min-p). The
    /// output matches plain decoding (greedy, or sampled with the same seed)
    /// up to kernel-path numerics (verify runs 8 or 16 tokens per forward).
    pub fn generate_ids_speculative(
        &mut self,
        ids: &[u32],
        max_new_tokens: usize,
    ) -> Result<InklingOutput> {
        self.generate_ids_speculative_streaming(ids, max_new_tokens, &mut |_| true)
    }

    /// [`Self::generate_ids_speculative`] with a per-token callback (see
    /// `generate_ids_streaming`).
    pub fn generate_ids_speculative_streaming(
        &mut self,
        ids: &[u32],
        max_new_tokens: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<InklingOutput> {
        ensure!(max_new_tokens > 0, "max_new_tokens must be positive");
        self.dsp()?;
        ensure!(
            !self.sampling.is_some_and(|sp| sp.needs_host()),
            "speculative decoding supports greedy and plain temperature sampling"
        );
        let eos = self.cfg.eos_token_id;
        // Device selection for the prompt's next token, every verify row and
        // plain decode steps near max_seq: greedy, or a temperature sample
        // keyed by (seed, position), so a verify row samples exactly what
        // plain decoding would at its position (see `verify_select`).
        let (mut rng, inv_temp) = self.selection_rng();
        self.upload_selection(inv_temp, rand::Rng::r#gen(&mut rng))?;
        let t0 = Instant::now();
        let (cached, last_feed) = self.prefill_prompt(ids)?;
        let fed = ids.len() - cached;
        let tb = Instant::now();
        let mut anchor = self.next_token()?;
        if std::env::var("GROUT_PROMPT_TIMING").is_ok_and(|v| v == "1") {
            eprintln!(
                "prompt timing: {fed} fed at {cached}{}: resume+feed+snapshot {:.2} ms, next {:.2} ms",
                if last_feed > cached { format!(" (prefix snapshot at {last_feed})") } else { String::new() },
                (tb - t0).as_secs_f64() * 1e3,
                tb.elapsed().as_secs_f64() * 1e3
            );
        }
        if let Some(&r0) = self.spec_reference.as_ref().and_then(|r| r.first()) {
            anchor = r0;
        }
        let prompt_elapsed = t0.elapsed();
        let t1 = Instant::now();
        let mut out = Vec::with_capacity(max_new_tokens + MTP_BLOCK);
        out.push(anchor);
        // The n-gram drafter's index covers `ids` then `out`.
        let (ngram_min, ngram_long) = (self.ngram_min, self.ngram_long);
        let use_ngram = ngram_min.is_some() || ngram_long.is_some();
        if use_ngram {
            self.ngram.sync(ids);
            self.ngram.push(anchor);
        }
        let mut block = Vec::with_capacity(VERIFY_ROWS);
        let mut stopped = !on_token(anchor);
        // Taps row of the last prompt token within the last prefill chunk.
        let mut frnn_row = (ids.len() - last_feed - 1) % self.t_max;
        let (mut rounds, mut accepted) = (0usize, 0usize);
        let (mut ng_rounds, mut ng_accepted) = (0usize, 0usize);
        let mut st = super::engine::SpecStats::default();
        let cold0 = self.spec_graphs.cold;
        // Tokens per recent `VERIFY_ROWS` n-gram round (optimistic start).
        let mut ng_ema = VERIFY_ROWS as f64;
        // (verify pos, commit n, verify rows)
        let mut pending: Option<(usize, usize, usize)> = None;
        let done = |out: &Vec<u32>, stopped: bool| {
            stopped || out.last() == Some(&eos) || out.len() >= max_new_tokens
        };
        // GROUT_MTP_TIMING=1: host-side wall time per round phase.
        let timing = std::env::var("GROUT_MTP_TIMING").is_ok_and(|v| v == "1");
        // GROUT_MTP_TRACE=1: one stderr line per round, `mtp-round <anchor
        // pos> <forced drafts> <accepted drafts> <wall ms>`.
        let trace = std::env::var("GROUT_MTP_TRACE").is_ok_and(|v| v == "1");
        // GROUT_MTP_CONF=trace: one stderr line per DSpark round with the
        // drafts' confidences (`mtp-conf <pos> <drafts> <accepted> q .. m ..`).
        let conf_trace = std::env::var("GROUT_MTP_CONF").is_ok_and(|v| v == "trace");
        let conf_mode = self.draft_policy.conf;
        let mut conf_bins: Vec<usize> = Vec::with_capacity(DRAFT_TOKENS);
        // Draft length per round (`draft_policy.rs`). `GROUT_INKLING_SPEC_K`
        // fixes it instead (0..=7; 7 is the whole block every round).
        let fixed_k = std::env::var("GROUT_INKLING_SPEC_K").ok().and_then(|v| v.parse::<usize>().ok()).map(|k| k.min(DRAFT_TOKENS));
        self.draft_policy.new_request();
        // Rounds since the last exploration round; plain steps left in the
        // current run, its length, and probe rounds left.
        let (mut since_explore, mut plain_left, mut plain_run, mut probe_left) = (0usize, 0usize, PLAIN_MIN, 0usize);
        let mut since_plain = 0usize;
        let mut in_plain = false;
        let mut plain_tokens = 0usize;
        let mut tm = [0f64; 5];
        let mut tick = Instant::now();
        let mut lap = |i: usize| {
            if timing {
                tm[i] += tick.elapsed().as_secs_f64();
                tick = Instant::now();
            }
        };
        while !done(&out, stopped) {
            let p = self.pos;
            if p + MTP_BLOCK > self.max_seq {
                // No room for a block: finish with plain decode steps.
                if let Some((vp, n, _)) = pending.take() {
                    self.pos = vp;
                    self.commit(n)?;
                }
                let t_tail = Instant::now();
                while !done(&out, stopped) {
                    if self.pos >= self.max_seq {
                        bail!("reached max_seq {} during generation", self.max_seq);
                    }
                    let next = self.decode_step(*out.last().unwrap())?;
                    out.push(next);
                    st.tail_tokens += 1;
                    stopped |= !on_token(next);
                }
                st.tail_secs += t_tail.elapsed().as_secs_f64();
                break;
            }
            self.draft_policy.at_depth(p);
            let k_spec = self.draft_policy.best_spec().0;
            let spec_rate = self.draft_policy.spec_rate();
            let best_rate = spec_rate.max(self.draft_policy.plain_rate());
            // Long n-gram copies take a 16-row round while recent ones commit
            // more per second than the best alternative; otherwise only
            // `NGRAM_MAX_MATCH`-token (near-exact) matches do.
            let ng_ok = self.draft_policy.ngram_rate(ng_ema) >= best_rate;
            let long_min = ngram_long.map(|l| if ng_ok { l } else { NGRAM_MAX_MATCH });
            let long_match = |ng: &super::ngram::NgramIndex| {
                long_min.and_then(|long| ng.lookup().filter(|m| m.len >= long && ng.seq().len() - m.start >= VERIFY_ROWS - 1))
            };
            let mut probing = false;
            let k = if let Some(k) = fixed_k {
                k
            } else if plain_left > 0 {
                plain_left -= 1;
                if plain_left == 0 {
                    // The run ends with this step; probe next.
                    probe_left = PROBE_ROUNDS;
                    self.draft_policy.forget(PROBE_KEEP);
                }
                0
            } else if probe_left > 0 {
                probe_left -= 1;
                if probe_left == 0 && self.draft_policy.plain_rate() > spec_rate {
                    // The probe lost (counting its own rounds but this
                    // one): a longer run.
                    plain_run = (plain_run * 2).min(PLAIN_MAX);
                    plain_left = plain_run;
                }
                probing = true;
                DRAFT_TOKENS
            } else if self.draft_policy.plain_rate() > spec_rate * PLAIN_MARGIN {
                plain_run = PLAIN_MIN;
                plain_left = plain_run - 1;
                if plain_left == 0 {
                    probe_left = PROBE_ROUNDS;
                }
                0
            } else if since_plain >= PLAIN_REFRESH
                && !self.draft_policy.deterministic()
                && self.draft_policy.plain_rate() > spec_rate * PLAIN_REFRESH_NEAR
            {
                since_plain = 0;
                0
            } else {
                since_explore += 1;
                since_plain += 1;
                if since_explore >= EXPLORE_ROUNDS && k_spec < DRAFT_TOKENS {
                    // Positions past the window are never observed.
                    since_explore = 0;
                    (k_spec + 2).min(DRAFT_TOKENS)
                } else {
                    k_spec
                }
            };
            let copy = (p + VERIFY_ROWS <= self.max_seq).then(|| long_match(&self.ngram)).flatten();
            if k == 0 && copy.is_none() {
                // A plain step (`Phase::Step`), after the last round's commit.
                let step_t0 = Instant::now();
                let (ctx_pos, n, prev_rows) = pending.unwrap_or((0, 0, MTP_BLOCK));
                self.spec_host[SPEC_STEP_POS] = p as i32;
                self.upload_spec([ctx_pos as i32, frnn_row as i32, p as i32, n as i32], Some(&[anchor]), Some(p))?;
                if pending.take().is_some() {
                    self.run_phase(Phase::Commit, commit_rows(prev_rows))?;
                    self.history.extend_from_slice(&self.pending_verify[..n]);
                }
                self.note_kv_write(p + 1);
                self.run_phase(Phase::Step, 1)?;
                let next = self.read_u32(&self.b.next, 1)?[0];
                self.pos = p + 1;
                self.history.push(anchor);
                self.parity ^= 1;
                out.push(next);
                if use_ngram {
                    self.ngram.push(next);
                }
                stopped |= !on_token(next);
                anchor = next;
                // The anchor's predecessor is the step's only taps row.
                frnn_row = 0;
                let dt = step_t0.elapsed().as_secs_f64();
                self.draft_policy.observe_cost(0, dt);
                if trace {
                    eprintln!("mtp-plain {p} 1 {:.3}", dt * 1e3);
                }
                st.plain_runs += usize::from(!in_plain);
                in_plain = true;
                st.plain_tokens += 1;
                st.plain_secs += dt;
                since_plain = 0;
                plain_tokens += 1;
                continue;
            }
            if in_plain && copy.is_some() {
                // Copying resumed: end the run with a probe.
                (plain_left, probe_left) = (0, PROBE_ROUNDS);
            }
            in_plain = false;
            let round_t0 = Instant::now();
            let (ctx_pos, n, prev_rows) = pending.unwrap_or((0, 0, MTP_BLOCK));
            // A long n-gram match verifies `VERIFY_ROWS` copied tokens and
            // skips the draft. Otherwise DSpark drafts a block, its leading
            // drafts optionally forced by a shorter n-gram match.
            block.clear();
            block.push(anchor);
            let mut rows = k.max(1) + 1;
            if let Some(m) = copy {
                block.extend_from_slice(&self.ngram.seq()[m.start..m.start + VERIFY_ROWS - 1]);
                rows = VERIFY_ROWS;
            } else if let Some(min) = ngram_min {
                block.extend_from_slice(self.ngram.propose(DRAFT_TOKENS, min));
                rows = rows.max(block.len());
            }
            let forced = block.len() - 1;
            // Draft-confidence windows: draft the whole block, then verify
            // the window the drafts' confidences favor.
            // (Probes verify the whole block, but their confidences are
            // still observed.)
            let use_conf = conf_mode != super::draft_policy::ConfWindow::Off && forced == 0 && fixed_k.is_none();
            let draft_rows = if use_conf { MTP_BLOCK } else { rows };
            lap(4);
            self.upload_spec(
                [ctx_pos as i32, frnn_row as i32, p as i32, n as i32],
                Some(&block),
                Some(p),
            )?;
            lap(0);
            if pending.is_some() {
                self.run_phase(Phase::Commit, commit_rows(prev_rows))?;
                self.history.extend_from_slice(&self.pending_verify[..n]);
            }
            lap(1);
            if forced < DRAFT_TOKENS {
                self.run_phase(Phase::Draft, draft_steps(draft_rows))?;
            }
            if use_conf {
                let mut c = [0f32; 16];
                unsafe {
                    memcpy_dtoh_async(c.as_mut_ptr(), dptr(&self.dsp()?.conf), 16, &self.stream)
                        .map_err(|e| anyhow!("conf D2H failed: {e:?}"))?;
                }
                self.sync()?;
                conf_bins.clear();
                conf_bins.extend((0..DRAFT_TOKENS).map(|j| conf_mode.bin(c[j], c[8 + j])));
                if !probing {
                    // No exploration rounds: the bins are shared by all
                    // positions, so short windows observe them too.
                    let (kc, rate) = self.draft_policy.best_conf(&conf_bins);
                    self.draft_policy.note_conf_rate(rate);
                    rows = kc + 1;
                }
            }
            lap(2);
            self.note_kv_write(p + rows);
            self.run_phase(Phase::Verify, rows)?;
            lap(3);
            let (ids_t, vids_t) = (self.b.ids.clone(), self.b.vids.clone());
            let mut both = self.read_u32_pair(&ids_t, &vids_t, rows)?;
            lap(0);
            let (drafts, target) = both.split_at_mut(rows);
            if let Some(r) = &self.spec_reference {
                // Teacher forcing: score the drafts against the reference
                // reply instead of the target's argmaxes.
                let at = p + 1 - ids.len();
                if at + rows > r.len() {
                    // This round's commit already ran; drop the verify.
                    pending = None;
                    break;
                }
                target.copy_from_slice(&r[at..at + rows]);
            }
            let (drafts, target) = (&*drafts, &*target);
            // `drafts` is the verified block: the anchor, then the drafts.
            self.pending_verify.clear();
            self.pending_verify.extend_from_slice(drafts);
            let mut k = 0;
            while k < rows - 1 && drafts[k + 1] == target[k] {
                k += 1;
            }
            if trace {
                eprintln!("mtp-round {p} {forced} {k} {:.3}", round_t0.elapsed().as_secs_f64() * 1e3);
            }
            if conf_trace && forced == 0 {
                let mut c = [0f32; 16];
                let d = self.dsp()?;
                unsafe {
                    memcpy_dtoh_async(c.as_mut_ptr(), dptr(&d.conf), 16, &self.stream)
                        .map_err(|e| anyhow!("conf D2H failed: {e:?}"))?;
                }
                self.sync()?;
                let n = rows - 1;
                let q: Vec<String> = c[..n].iter().map(|x| format!("{x:.4}")).collect();
                let m: Vec<String> = c[8..8 + n].iter().map(|x| format!("{x:.3}")).collect();
                eprintln!("mtp-conf {p} {n} {k} q {} m {}", q.join(","), m.join(","));
            }
            rounds += 1;
            accepted += k;
            if forced > 0 {
                ng_rounds += 1;
                ng_accepted += k;
            }
            let round_secs = round_t0.elapsed().as_secs_f64();
            if rows == VERIFY_ROWS && forced > 0 {
                ng_ema += NGRAM_EMA * ((k + 1) as f64 - ng_ema);
                self.draft_policy.observe_cost(super::draft_policy::NGRAM, round_secs);
            } else if forced == 0 {
                if use_conf {
                    self.draft_policy.observe_conf(&conf_bins[..rows - 1], k);
                }
                self.draft_policy.observe_accept(rows - 1, k);
                self.draft_policy.observe_cost(rows - 1, round_secs);
                st.drafts[rows - 1] += 1;
            }
            let before = out.len();
            for &tok in drafts[1..=k].iter().chain(std::iter::once(&target[k])) {
                if done(&out, stopped) {
                    break;
                }
                out.push(tok);
                if use_ngram {
                    self.ngram.push(tok);
                }
                stopped |= !on_token(tok);
            }
            let (emitted, dt) = (out.len() - before, round_t0.elapsed().as_secs_f64());
            if forced > 0 {
                (st.ngram_rounds, st.ngram_tokens, st.ngram_secs) =
                    (st.ngram_rounds + 1, st.ngram_tokens + emitted, st.ngram_secs + dt);
            } else {
                (st.dspark_rounds, st.dspark_tokens, st.dspark_secs) =
                    (st.dspark_rounds + 1, st.dspark_tokens + emitted, st.dspark_secs + dt);
            }
            anchor = target[k];
            pending = Some((p, k + 1, rows));
            frnn_row = k;
            self.pos = p + k + 1;
        }
        // Commit the last round so the target state matches `self.pos`.
        // Commit only block tokens that made it into `out` (the round may
        // have stopped mid-block at EOS or max tokens), so the caches hold
        // the prompt plus a prefix of `out` and the next turn, whose prompt
        // contains this reply, extends them instead of rolling back.
        if let Some((vp, n, _)) = pending {
            self.pos = vp;
            self.commit(n.min(out.len() - (vp - ids.len())))?;
        }
        debug_assert_eq!(self.history.len(), self.pos);
        let decode_elapsed = t1.elapsed();
        st.cold_phases = self.spec_graphs.cold.0 - cold0.0;
        st.cold_secs = self.spec_graphs.cold.1 - cold0.1;
        if trace && plain_tokens > 0 {
            eprintln!("mtp-fallback {plain_tokens} plain tokens");
        }
        if timing && rounds > 0 {
            let ms = |x: f64| x * 1e3 / rounds as f64;
            eprintln!(
                "mtp timing per round: io {:.2} ms, commit {:.2}, draft {:.2}, verify {:.2}, host {:.2}",
                ms(tm[0]),
                ms(tm[1]),
                ms(tm[2]),
                ms(tm[3]),
                ms(tm[4])
            );
        }
        let text = self
            .tokenizer
            .decode_ids(&out, false)
            .map_err(|e| anyhow!("decode failed: {e}"))?;
        Ok(InklingOutput {
            text,
            token_ids: out,
            prompt_tokens: ids.len(),
            cached_tokens: cached,
            prompt_elapsed,
            decode_elapsed,
            spec_rounds: rounds,
            spec_accepted: accepted,
            spec_ngram_rounds: ng_rounds,
            spec_ngram_accepted: ng_accepted,
            spec: st,
        })
    }
}
