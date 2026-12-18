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
//! # Number formats
//! - Dense projections (q/k/v/o, output head) are Q8_0. Decode multiplies
//!   them with the `gemv_q8` cuTile kernel and chunks of up to 8 tokens
//!   (speculative verify) with `gemm_q8_rows`; longer chunks dequantize each
//!   matrix to f16 and use cuBLAS (f32 accumulate). See `dense`.
//! - Routed experts keep the checkpoint's NVFP4 / MXFP8 bits. Decode and
//!   speculative verify run per-assignment GEMVs (`experts`); prefill runs
//!   the experts on the block-scaled FP4 / FP8 tensor cores with two-term
//!   activations (`experts_grouped`), planned on the device so a prefill
//!   chunk never waits on the host.
//! - The router stays f16 on cuBLAS. The message-gate down projection is a
//!   fused cuTile kernel for short chunks and f16 cuBLAS for long ones.
//!   Activations, norms and the attention-residual mixes are f32.
//!
//! Everything else is a cuTile kernel from `kernels.rs`.

use crate::tok::{Tokenizer, TokenizerExt};
use super::config::{
    CONV_K, HEAD_DIM, HIDDEN, INTERMEDIATE, InklingConfig, KV_DIM, MAX_BLOCK_SLOTS, MTP_BLOCK, VERIFY_ROWS,
    MTP_TAPS, NUM_EXPERTS, NUM_HEADS, NUM_KV_HEADS, Q_DIM, REL_EXTENT, TOP_K,
};
use super::dspark::Dspark;
use super::dspark_kernels::{
    argmax_final, conv_commit, conv_history, rms_norm_f32out, sample_partial,
};
use super::kernels::{
    attention_far_merge, attention_merge_grouped, attention_prefill, attention_prefill_far, attention_prefill_far_split, attention_split_grouped, depth_attn_rows, depth_attn_ns, embed_norm, q_post_tb, kv_conv_cache_tb,
    gemm_q8_rows, gemv_q8, hidden_conv, kv_conv_cache, logits_select, moe_combine, moe_count,
    moe_down_fp4, moe_down_mx8, moe_down_mxfp8, moe_down_nvfp4, moe_pack_fp4, moe_pack_mx8,
    moe_plan, moe_quant_fp4_rb, moe_quant_mx8, moe_up_fp4, moe_up_mx8, moe_up_mxfp8, moe_up_nvfp4,
    moe_dedup_pos, moe_down_nvfp4_dedup, moe_up_nvfp4_dedup,
    msg_gate_apply, msg_gate_apply_rows, msg_gate_apply_rows_n, msg_gate_down_rows, msg_gate_prep, q8_dequant, q_post,
    rel_table, rms_norm_f16out, route_topk, select_reduce, kv_dequant_kv,
};
use super::weights::{
    self, DTensor, ExpertWeights, KV_SIDE_ROWS_MAX, LayerWeights, MessageGate, ModelWeights, Q8Weight,
    Q_SIDE_ROWS, QS_GATE, QS_REL, QS_SINK,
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
use cutile::cuda_core::{f4e2m1fnx2, f8e4m3fn, f8e8m0fnu};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use rand::{Rng, SeedableRng};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// 256-wide chunks for kernels that parallelize over the hidden dimension.
const CHUNK: usize = 256;
const NCH: i32 = (HIDDEN / CHUNK) as i32;
/// Single-tile row width (>= H) for per-row RMS norms: one load per row.
const ROW_CH: usize = weights::MESSAGE_GATE_HALF;
/// Chunk width for depth attention, which holds 8 block states per chunk.
const DEPTH_CH: usize = 1024;
/// Tokens per CTA of the token-blocked prefill kernels (`rel_table`, the
/// message gate, `q_post_tb`, `kv_conv_cache_tb`).
const TOKEN_BLOCK: usize = 16;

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
    /// `moe_*_nvfp4_dedup` (verify) weight rows per CTA and K step (both
    /// projections).
    dedup_br: usize,
    dedup_bk: usize,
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
            dedup_br: get("GROUT_INKLING_MOE_DEDUP_BR", DEDUP_BR)?,
            dedup_bk: get("GROUT_INKLING_MOE_DEDUP_BK", DEDUP_BK)?,
        };
        ensure!(
            (1..=10).contains(&tiles.latency),
            "GROUT_INKLING_MOE_LATENCY must be in 1..=10"
        );
        for (what, br, bk, rows, k) in [
            ("up", tiles.up_br, tiles.up_bk, 2 * INTERMEDIATE, HIDDEN),
            ("down", tiles.down_br, tiles.down_bk, HIDDEN, INTERMEDIATE),
            ("dedup up", tiles.dedup_br, tiles.dedup_bk, 2 * INTERMEDIATE, HIDDEN),
            ("dedup down", tiles.dedup_br, tiles.dedup_bk, HIDDEN, INTERMEDIATE),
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
/// shorter ones use split-K `attention_split_grouped` + `attention_merge_grouped`
/// (or the cuda-oxide flash-decode kernels), as decode and verify do. 22 is
/// the most the 64-row grouped tile takes (`t * 3` rows); 16-21-token
/// chunks were 1.9 ms (16K) to 12 ms (197K) slower on the prefill path
/// (2026-11-30).
const PREFILL_ATTN_MIN_TOKENS: usize = 22;
const PREFILL_ATTN_BM: usize = 64;
/// Context length from which `short_attn_tokens` applies. Below it the
/// prefill path's fixed costs are small (gains <= 1 ms at 16K), and keeping
/// it keeps a resumed short prompt's tail rounding like a fresh prefill's:
/// the decode kernel's split-K boundaries depend on the chunk's last
/// position (a snapshot resume at ~30 tokens moved from cosine 0.99996 to
/// 0.99981 against a fresh prefill, KL 2e-9, `tests/inkling_prefix_cache.rs`).
const SHORT_ATTN_MIN_POS: usize = 8192;
/// Prefill chunks of `prefill_attn_min_tokens()` to this many tokens, from
/// `SHORT_ATTN_MIN_POS` keys on, run their int8 global-layer attention on
/// the decode / verify flash-decode kernel (`simt_attn::attn_decode_i8`,
/// reading the int8 cache directly in 16-row tiles) instead of the
/// segmented dequantize + tensor-core prefill path, whose fixed cost per
/// chunk (every key dequantized to f16, 64-row query blocks) grows with
/// depth: at 197K a 32-token chunk 36 -> 26 ms, 64 tokens 39 -> 33.5, 128
/// tokens 50 -> 47 (2026-11-30). `GROUT_INKLING_SHORT_ATTN` sets the limit
/// (0 = off); needs the PTX.
fn short_attn_tokens() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("GROUT_INKLING_SHORT_ATTN").ok().and_then(|v| v.parse().ok()).unwrap_or(128))
}

/// `PREFILL_ATTN_MIN_TOKENS`, or `GROUT_INKLING_PREFILL_ATTN_MIN` (at most
/// 22: `t * group` rows must fit the largest grouped row tile).
fn prefill_attn_min_tokens() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let max = ATTN_GROUP_BMS[ATTN_GROUP_BMS.len() - 1] / (NUM_HEADS / NUM_KV_HEADS) + 1;
        std::env::var("GROUT_INKLING_PREFILL_ATTN_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(PREFILL_ATTN_MIN_TOKENS).clamp(1, max)
    })
}
const PREFILL_ATTN_BN: usize = 64;
/// An int8 KV cache pair: codes `[kv_heads, rows, 128]` and an f16 scale
/// per 64-channel group `[kv_heads, rows, 2]` (see `kv_conv_cache`).
#[derive(Clone)]
struct Kv8 {
    k: DTensor<i8>,
    ks: DTensor<f16>,
    v: DTensor<i8>,
    vs: DTensor<f16>,
    /// Whether this is a real cache (false: the placeholder).
    on: bool,
    /// Block-sparse decode (`GROUT_INKLING_SPARSE`): per 64-key block the
    /// channel max / min of the keys, `[kv_heads, blocks, 256]` f16.
    sum: Option<DTensor<f16>>,
}

/// One global-layer visit's attention inputs (`InklingEngine::attn_dump_take`).
pub struct AttnDump {
    /// Cache index.
    pub ci: usize,
    /// First query position.
    pub pos: usize,
    /// Queries `[t, num_heads, 128]` f16 bits (all scaling but `1/sqrt(128)`).
    pub q: Vec<u16>,
    /// Sink logits `[t, num_heads]` (natural-log units).
    pub sink: Vec<f32>,
    /// Relative bias `[t, num_heads, rel_extent]`.
    pub rel: Vec<f32>,
}

/// Block-sparse decode scratch shared by the global layers (see
/// `simt_attn::SparseCfg`): block scores, the selected tile lists and their
/// lengths per KV head.
struct SparseBufs {
    cfg: super::simt_attn::SparseCfg,
    nblk_cap: usize,
    score: DTensor<f32>,
    list: DTensor<i32>,
    cnt: DTensor<i32>,
}

/// Keys per `attention_prefill` segment of an int8 global cache: the size of
/// the f16 scratch each segment is dequantized into (K + V for all 8 KV
/// heads: 64 MiB), once instead of once per (query block, head) CTA.
/// (Segmenting f16 caches the same way measured ~1% slower, so they run in
/// one pass.)
/// `GROUT_INKLING_KV_SEG_KEYS` overrides it (a multiple of 64), e.g. to test
/// many segments at short context.
const KV_SEG_KEYS: usize = 16384;

fn kv_seg_keys() -> Result<usize> {
    let keys = match std::env::var("GROUT_INKLING_KV_SEG_KEYS") {
        Ok(v) => v.parse().with_context(|| format!("GROUT_INKLING_KV_SEG_KEYS={v} is not a number"))?,
        Err(_) => KV_SEG_KEYS,
    };
    ensure!(keys > 0 && keys % ATTN_BN == 0, "GROUT_INKLING_KV_SEG_KEYS must be a positive multiple of {ATTN_BN}");
    Ok(keys)
}

/// See `InklingEngine::kv_seg`. The scratch is a placeholder when every
/// cache is f16; the softmax state (`[t_max, heads(, 128)]`, ~51 MiB at a
/// 4096-token chunk) always exists.
struct KvSegments {
    k: DTensor<f16>,
    v: DTensor<f16>,
    /// Two sets of running online-softmax state `(m, l, acc)`.
    st: [(DTensor<f32>, DTensor<f32>, DTensor<f32>); 2],
    /// Key tiles per segment.
    tiles: usize,
    /// Split-K far attention (`attention_prefill_far_split` +
    /// `attention_far_merge` per segment); `GROUT_INKLING_FAR_SPLIT=0`
    /// chains `attention_prefill_far` through the segments instead.
    far_split: bool,
    /// Partial states of the far splits (`part_rows` rows of
    /// `[heads(, 128)]`): splits x query blocks x `PREFILL_ATTN_BM` rows
    /// must fit. `part_acc` (and `st[1]`'s accumulator) are views of
    /// `b.expert_out`.
    part_m: DTensor<f32>,
    part_l: DTensor<f32>,
    part_acc: DTensor<f32>,
    part_rows: usize,
    /// Resident far-attention CTAs the GPU holds at once (2 per SM).
    far_slots: usize,
    /// `GROUT_INKLING_FAR_Z`: a fixed split count (tests, tuning).
    force_splits: Option<usize>,
}

/// Host copy of `kernels::far_end`: far key tiles of a query block starting
/// at position `p_min`.
fn far_end_tiles(p_min: usize) -> usize {
    (p_min + 1).saturating_sub(REL_EXTENT) / PREFILL_ATTN_BN
}

/// Splits for the far attention of `nqb` query blocks over at most
/// `far_tiles` key tiles: the count that minimizes (waves of `slots`
/// resident CTAs) x (tiles per CTA + ~2 tiles of fixed cost), within
/// `max_splits`.
fn far_splits(nqb: usize, far_tiles: usize, slots: usize, max_splits: usize) -> usize {
    let ctas = nqb * NUM_HEADS;
    let cost = |z: usize| ctas.saturating_mul(z).div_ceil(slots) * (far_tiles.div_ceil(z) + 2);
    (1..=max_splits.min(far_tiles).max(1)).min_by_key(|&z| (cost(z), z)).unwrap_or(1)
}

fn ngram_from_env(var: &str, default: Option<usize>) -> Result<Option<usize>> {
    match std::env::var(var) {
        Err(_) => Ok(default),
        Ok(v) => {
            let n: usize = v
                .parse()
                .with_context(|| format!("{var}={v}: expected a match length, 0 for off"))?;
            Ok((n > 0).then_some(n))
        }
    }
}

/// Global KV cache format. `Int8` (the default) stores int8 codes plus an
/// f16 scale per 64 channels: 16.5 KiB per token for the 8 global layer
/// visits instead of 32 KiB, at no measurable accuracy cost on top of the
/// Q8_0 attention weights (see `NUMERICS.md`). Sliding rings always stay
/// f16: quantizing them roughly doubles int8's accuracy cost for ~0.8 GiB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDtype {
    F16,
    Int8,
}

impl std::str::FromStr for KvDtype {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "f16" => Ok(Self::F16),
            "int8" | "q8" | "q8_0" => Ok(Self::Int8),
            other => bail!("KV dtype {other:?}: expected f16 or int8"),
        }
    }
}

impl KvDtype {
    /// `explicit` if given, else `GROUT_INKLING_KV` (`f16` or `int8`), else
    /// int8.
    pub fn resolve(explicit: Option<KvDtype>) -> Result<KvDtype> {
        if let Some(k) = explicit {
            return Ok(k);
        }
        match std::env::var("GROUT_INKLING_KV") {
            Err(_) => Ok(Self::Int8),
            Ok(v) => v.parse().with_context(|| format!("GROUT_INKLING_KV={v}")),
        }
    }

    /// Bytes per token of one global cache (K + V, all KV heads).
    pub fn bytes_per_token(self) -> usize {
        match self {
            Self::F16 => 2 * NUM_KV_HEADS * HEAD_DIM * 2,
            Self::Int8 => 2 * NUM_KV_HEADS * (HEAD_DIM + 2 * 2),
        }
    }
}

/// `ring` / `ring_tiles` for caches that never wrap.
const NO_RING: i32 = 1 << 30;
/// Conv-state snapshots kept for rolling a session back (`resume`),
/// besides the pinned shared-prefix one.
const MAX_SNAPSHOTS: usize = 4;
/// A prefix mark this far past the cached tokens splits the prompt's
/// prefill to snapshot there (shorter prefixes are cheaper to re-prefill
/// than the extra chunk costs).
const PREFIX_MARK_MIN: usize = 512;

/// The current-parity half of `conv_kv` / `conv_hid` after `pos` tokens:
/// with the position-indexed KV caches, all the state needed to continue a
/// sequence from `pos` (the KV rows past `pos` are simply overwritten).
struct ConvSnapshot {
    pos: usize,
    parity: usize,
    kv: DTensor<f32>,
    hid: DTensor<f32>,
    /// The sliding rings' rows this snapshot needs, saved to the host
    /// before they were overwritten (`note_kv_write`); `None` while they
    /// are still in the rings.
    backup: Option<RingBackup>,
    /// The end of a prompt's shared prefix (`set_prefix_mark`): kept until
    /// a prompt diverges before it, outside the `MAX_SNAPSHOTS` /
    /// backup limits, so the next session with the same system prompt and
    /// tools resumes there.
    pinned: bool,
    /// The same ring rows, copied on the backup stream after the reply
    /// (`eager_backup`) while they are still in the rings; becomes `backup`
    /// (after the main stream waits on the event) if the rings wrap past
    /// the snapshot, so that copy is off the critical path.
    eager: Option<(RingBackup, cutile::cuda_core::Event)>,
}

/// Sliding-window ring rows for positions `lo..pos` of a snapshot at `pos`,
/// for every ring in `InklingEngine::ring_buffers` order (per ring: K then V,
/// each `[NUM_KV_HEADS, pos - lo, HEAD_DIM]` f16), in pinned host memory.
struct RingBackup {
    lo: usize,
    host: PinnedHostBuffer<u8>,
}

/// Snapshots whose ring rows may be backed up at once (`RingBackup`, ~165
/// MiB of pinned host memory each). `GROUT_INKLING_SNAPSHOT_BACKUPS`
/// overrides; 0 restores the old behavior (a snapshot is dropped once
/// generation runs about `t_max` tokens past it).
fn max_ring_backups() -> usize {
    std::env::var("GROUT_INKLING_SNAPSHOT_BACKUPS").ok().and_then(|v| v.parse().ok()).unwrap_or(2)
}

/// `GROUT_INKLING_EAGER_BACKUP=0`: take ring backups only when the rings
/// are about to wrap past a snapshot (on the main stream, ~7 ms), not
/// ahead of time on a side stream after the reply (`eager_backup`).
fn eager_backups_on() -> bool {
    std::env::var("GROUT_INKLING_EAGER_BACKUP").map_or(true, |v| v != "0")
}

/// Rows of a sliding-window KV ring. A chunk of `t` tokens writes all its
/// keys before attending, so its first query still needs keys `window - 1`
/// back while its last key is `t - 1` ahead: the ring needs
/// `window + t - 1` rows, rounded up to whole key tiles (both attention
/// kernels read `ATTN_BN`-row tiles, which must not straddle the wrap).
fn sliding_ring_rows(window: usize, t_max: usize) -> usize {
    const _: () = assert!(ATTN_BN == PREFILL_ATTN_BN);
    (window + t_max).next_multiple_of(ATTN_BN)
}

/// Chunks of at least this many tokens use the expert-grouped tensor-core
/// MoE kernels; smaller ones (decode) use the per-assignment GEMVs.
const GROUPED_MOE_MIN_TOKENS: usize = 8;
/// Visit slots of the expert guess (`GROUT_INKLING_GUESS`); 48 visits now.
const GUESS_VISITS: usize = 64;
/// Most tokens the per-assignment GEMV path sees: decode chunks below
/// `GROUPED_MOE_MIN_TOKENS` and speculative verify blocks. Sizes its buffers.
const GEMV_MOE_TOKENS: usize = VERIFY_ROWS;
const _: () = assert!(GROUPED_MOE_MIN_TOKENS <= GEMV_MOE_TOKENS + 1);
/// Assignment rows per expert tile (the MMA's N dimension). Narrower tiles
/// waste less padding on short chunks, but cuTile's block-scaled MMA runs
/// them 2-3x slower per FLOP, so even a 512-token chunk is faster at 64.
const MOE_TG: usize = 64;
/// Grouped-MoE weight rows per CTA and K step (block-scaled MMA).
const MOE_BR: usize = 128;
const MOE_BK: usize = 128;
/// MXFP8 K step (128 spills registers with two activation terms).
const MOE_MX8_BK: usize = 64;
/// Rows per CTA of `moe_quant_fp4_rb` (divides `MOE_TG`).
const QUANT_RB: usize = 16;

/// Upper bound on the tiles of `n_assign` assignments in `tg`-row tiles.
fn moe_max_tiles(n_assign: usize, tg: usize) -> usize {
    n_assign.div_ceil(tg) + NUM_EXPERTS
}

/// `moe_*_nvfp4_dedup` weight rows per CTA and K step.
const DEDUP_BR: usize = 128;
const DEDUP_BK: usize = 128;

/// `GROUT_INKLING_MOE_DEDUP=0` runs multi-token verify MoE on the
/// per-assignment GEMVs instead of the expert-deduplicated kernels.
fn moe_dedup() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GROUT_INKLING_MOE_DEDUP").map_or(true, |v| v != "0"))
}

/// `GROUT_INKLING_PDL=0` launches every kernel normally. Otherwise the
/// kernels that start with `gdc_wait_tko` (every cuTile kernel of the t = 1
/// decode step but `attention_split_grouped`; see `inkling_kernels`) are
/// launched with programmatic
/// dependent launch, so each one's CTAs are scheduled, and its weight loads
/// issued, while the kernel before it finishes.
pub(super) fn pdl_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GROUT_INKLING_PDL").map_or(true, |v| v != "0"))
}

/// `pdl!(launcher)`: the launcher with programmatic dependent launch when
/// `pdl_on()`. Only for kernels whose every activation access is
/// token-ordered after their `gdc_wait_tko`.
macro_rules! pdl {
    ($l:expr) => {{
        let l = $l;
        // SAFETY: the kernel orders every predecessor-dependent access after
        // its `gdc_wait_tko` (see `inkling_kernels`).
        #[allow(unused_unsafe)]
        let l = if pdl_on() { unsafe { l.programmatic_dependent_launch() } } else { l };
        l
    }};
}

/// The aligned run of block slots a depth attention reads: `(ns, blk,
/// mask >> (blk * ns))` for the smallest `ns` in 1, 2, 4, 8 with every set
/// bit of `mask` in slots `blk * ns..(blk + 1) * ns`.
pub fn depth_slots(mask: u32) -> (usize, usize, u32) {
    if mask == 0 {
        return (1, 0, 0);
    }
    let (lo, hi) = (mask.trailing_zeros() as usize, 31 - mask.leading_zeros() as usize);
    let ns = [1usize, 2, 4, 8].into_iter().find(|&n| lo / n == hi / n).unwrap_or(8);
    let blk = lo / ns;
    (ns, blk, mask >> (blk * ns))
}

/// Token blocks per CTA of the prefill `msg_gate_apply` (each CTA splits its
/// gate weights into f16 hi + lo once for all of them).
const MSG_NSUB: usize = 8;

/// Channels per `attention_far_merge` CTA (`HEAD_DIM / CW` CTAs per query
/// block and head): the merge walks every partial-state slot in sequence,
/// so a short chunk's few (block, head) CTAs (120 for 300 tokens) ran it
/// at ~130 us a launch. The slices run the same recurrence, so the result
/// is unchanged. `GROUT_INKLING_MERGE_CW` (32, 64 or 128) overrides it.
fn merge_cw() -> usize {
    static CW: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CW.get_or_init(|| match std::env::var("GROUT_INKLING_MERGE_CW").ok().and_then(|v| v.parse().ok()) {
        Some(cw @ (32 | 64 | 128)) => cw,
        _ => 32,
    })
}

/// Token blocks per `msg_gate_apply` CTA for a `t`-token chunk: `MSG_NSUB`,
/// halved (to 1) while the grid would hold fewer than `MSG_MIN_CTAS` CTAs,
/// so short chunks spread over the SMs instead of running a few CTAs
/// through 8 blocks each (300 tokens: 27 CTAs, 32 us a launch). Every
/// token block computes the same either way, so the result is unchanged.
/// `GROUT_INKLING_MSG_MIN_CTAS` overrides the target (0: always `MSG_NSUB`).
fn msg_nsub(t: usize) -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let min = *MIN.get_or_init(|| {
        std::env::var("GROUT_INKLING_MSG_MIN_CTAS").ok().and_then(|v| v.parse().ok()).unwrap_or(MSG_MIN_CTAS)
    });
    let mut nsub = MSG_NSUB;
    // From ~1K tokens up the split weights' reuse wins again (2048: +1%
    // per chunk with smaller blocks).
    if t >= 1024 {
        return nsub;
    }
    while nsub > 1 && t.div_ceil(TOKEN_BLOCK * nsub) * (NCH as usize) < min {
        nsub /= 2;
    }
    nsub
}
const MSG_MIN_CTAS: usize = 340;

/// cuTile compile options for the prefill (long-chunk) launches of a few
/// memory-bound row kernels: `occupancy = 2` (tileiras' default gives them
/// 255 registers and one CTA per SM). Per 4096-row chunk on an RTX 5090:
/// `moe_combine` 16.0 -> 10.6 ms, `depth_attn_ns` 27.0 -> 21.7,
/// `rms_norm_f16out` 10.5 -> 9.0-9.3, `msg_gate_prep` 9.5 -> 7.3; no gain on
/// `rel_table` or `hidden_conv`. (The same hint on the FP4 quantizers made
/// the JIT run for 8+ minutes.)
fn occ2(t: usize) -> cutile::tile_kernel::CompileOptions {
    let o = cutile::tile_kernel::CompileOptions::new();
    if row_path(t) { o } else { o.occupancy(2) }
}

/// `gemv_q8` K step (divides every Q8_0 weight's K) and load latency hint.
const Q8_BK: usize = 256;
const Q8_LATENCY: usize = 2;
/// `gemm_q8_rows`: rows per call (the MMA's N; `dense` also runs it at
/// `2 * Q8_ROWS` for 16-row verifies) and weight rows per CTA.
pub(super) const Q8_ROWS: usize = MTP_BLOCK;
const Q8_ROWS_BR: usize = 64;

/// Vocabulary entries per CTA in the first next-token selection stage.
const SELECT_BS: usize = 1024;

/// A length or row index passed to a kernel as f32 instead of i32. cuTile
/// keys each compiled kernel on the power-of-two divisibility (1..16) of
/// every integer scalar argument, so a length-derived i32 JIT-compiles up
/// to five copies of the kernel, each paid on first use of that length
/// class. f32 arguments carry no such hint; the kernel converts back.
pub(crate) fn hint_free(x: usize) -> f32 {
    debug_assert!(x < 1 << 24, "{x} is not exact in f32");
    x as f32
}

pub(super) fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

pub(super) fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("kernel `{name}` failed: {e:?}")
}

/// Side streams and events for concurrent branches in the t = 1 decode graph
/// (`GROUT_INKLING_BRANCHES=0` turns them off): the key and value projection
/// + conv chains of each layer visit fork off the main stream and join
/// before the attention; on loop visits the message depth attention runs
/// beside the attention-input one, and message gates 1 and 2 (+ their norms)
/// beside gate 0. Only the graph capture uses them (`side_ctx`).
pub(super) struct Branches {
    side: [Arc<Stream>; 2],
    fork: cutile::cuda_core::Event,
    join: [cutile::cuda_core::Event; 2],
    /// The expert-guess prefetch stream (`GROUT_INKLING_GUESS`): forked
    /// after each visit's projections, joined once at the end of the step.
    pf: Arc<Stream>,
    pf_fork: cutile::cuda_core::Event,
    pf_join: cutile::cuda_core::Event,
}

/// `GROUT_INKLING_MIX_NORM=1` runs the input norms inside the short-chunk
/// depth attention (`depth_attn_rows` with a norm). Off by default: each CTA
/// re-reads the whole mixed row after the PDL wait for its sum of squares,
/// and decode got 4.4% slower (163.6 -> 156.5 tok/s, 2026-11-27).
fn mix_norm_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GROUT_INKLING_MIX_NORM").is_ok_and(|v| v == "1"))
}

/// Whether a `t`-token chunk runs the per-row (decode-style) kernels rather
/// than the `TOKEN_BLOCK`-tiled prefill ones: chunks shorter than a block,
/// and 16-row chunks (the n-gram verify) with `GROUT_INKLING_SIMT_VERIFY=rows16`.
fn row_path(t: usize) -> bool {
    t < TOKEN_BLOCK || (t == VERIFY_ROWS && super::simt_verify::verify_mode().rows16)
}

/// Rank rows per CTA of `msg_gate_down_rows` for 2-4 rows with
/// `GROUT_INKLING_SIMT_VERIFY=gate` (`GROUT_INKLING_GATE_RB`, default 1).
fn gate_rb_small() -> usize {
    static RB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *RB.get_or_init(|| std::env::var("GROUT_INKLING_GATE_RB").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

fn gate_chain() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GROUT_INKLING_GATE_CHAIN").map_or(true, |v| v != "0"))
}

fn branches_on() -> bool {
    std::env::var("GROUT_INKLING_BRANCHES").map_or(true, |v| v != "0")
}

/// A CUDA graph captured and replayed through the driver API directly.
///
/// `cuda_async`'s `CudaGraph::launch` re-acquires an access lease on every
/// buffer the graph touches on each replay (about a thousand allocations
/// here: activations plus every weight tensor), which cost ~0.3 ms of host
/// time per decode step. The engine owns all of those buffers for its whole
/// lifetime and runs everything on one stream, so it does not need that
/// tracking.
pub(crate) struct RawGraph {
    graph: cu_sys::CUgraph,
    exec: cu_sys::CUgraphExec,
}

// SAFETY: opaque driver handles; the driver API is thread safe.
unsafe impl Send for RawGraph {}
unsafe impl Sync for RawGraph {}

impl RawGraph {
    /// Captures the work `record` enqueues on `stream`. The work does not run.
    pub(crate) fn capture(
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

    /// Nodes in the graph (kernels, memsets, ...): launches per replay.
    pub(crate) fn node_count(&self) -> usize {
        let mut n: usize = 0;
        // SAFETY: valid graph; a null node array returns the count only.
        let _ = unsafe { cu_sys::cuGraphGetNodes(self.graph, std::ptr::null_mut(), &mut n) };
        n
    }

    /// # Safety
    /// Every buffer the graph references must still be alive.
    pub(crate) unsafe fn launch(&self, stream: &Stream) -> Result<()> {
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
pub(super) const HIST_ROWS: usize = CONV_K - 1 + VERIFY_ROWS;
/// Vocabulary columns per `sample_partial` block.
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

/// An image's LM-token rows: positions are indices into the next prompt's
/// ids (session-absolute, since `history` is the session's token stream).
/// `embeds` holds `len` rows of `HIDDEN` f32 values (the vision pooler
/// output), injected into slot 0 of the residual stream during prefill.
#[derive(Clone)]
pub struct ImageSpan {
    /// First token position of this image in the prompt (session-absolute).
    pub start: usize,
    /// Number of LM tokens (patches) of this image.
    pub len: usize,
    /// Hash of the image (`vision::hash_image`), for the prefix-cache cut.
    pub hash: u64,
    /// `[len, HIDDEN]` f32 pooler output rows. `None` for an image the
    /// caches already hold (see [`InklingEngine::resume_point`]): prefill
    /// fails rather than feed raw placeholder rows if it is needed after all.
    pub embeds: Option<DTensor<f32>>,
}

/// The longest common prefix of `ids` and `hist` such that no image token is
/// resumed across a change: the cut lands at the start of the leftmost
/// committed image (position `start`) that does not appear in the new request
/// with the same `(start, len, hash)`.
///
/// `hist_imgs` is the `committed_images` list of `history` (ascending by
/// position, in feed order); `req_imgs` the spans of the new prompt.
pub(super) fn image_aware_lcp(
    hist: &[u32],
    hist_imgs: &[(usize, usize, u64)],
    ids: &[u32],
    req_imgs: &[(usize, usize, u64)],
) -> usize {
    let mut lcp = hist.iter().zip(ids).take_while(|(a, b)| a == b).count();
    let mut cut: Option<usize> = None;
    for &(start, len, hash) in hist_imgs {
        if start >= lcp {
            continue;
        }
        let matches = req_imgs
            .iter()
            .any(|&(s, l, h)| s == start && l == len && h == hash);
        if !matches && cut.is_none_or(|c| start < c) {
            cut = Some(start);
        }
    }
    if let Some(c) = cut {
        lcp = lcp.min(c);
    }
    lcp
}

/// Device-side expert plan and the quantized activation planes of the
/// prefill MoE path, in padded per-expert row order (see `kernels::moe_plan`).
struct MoePlanes {
    counts: DTensor<i32>,
    /// `[t_max, TOP_K]` rank of each assignment within its expert.
    rank: DTensor<i32>,
    /// `[3, NUM_EXPERTS]`: first tile, end tile, count.
    plan: DTensor<i32>,
    /// `[t_max, TOP_K]` padded row of each assignment.
    pos: DTensor<i32>,
    /// `[rows, I]` f16 SwiGLU output, and the same as `[rows, I / 128, 128]`.
    h: DTensor<f16>,
    h3: DTensor<f16>,
    /// `xin` as `[3 * t_max, H / 128, 128]`.
    xin3: DTensor<f16>,
    fp4_up: Fp4Planes,
    fp4_down: Fp4Planes,
    mx8_up: Mx8Planes,
    mx8_down: Mx8Planes,
}

/// Two-term NVFP4 activation rows: codes, e4m3 scales per 16, f32 row scale.
struct Fp4Planes {
    a1: DTensor<f4e2m1fnx2>,
    s1: DTensor<f8e4m3fn>,
    a2: DTensor<f4e2m1fnx2>,
    s2: DTensor<f8e4m3fn>,
    gs: DTensor<f32>,
    /// The same planes as `[rows, K / 128, 64 | 8]` (written per 128 columns).
    a1_3: DTensor<f4e2m1fnx2>,
    s1_3: DTensor<f8e4m3fn>,
    a2_3: DTensor<f4e2m1fnx2>,
    s2_3: DTensor<f8e4m3fn>,
}

/// Two-term MXFP8 activation rows: e4m3 codes, e8m0 scales per 32.
struct Mx8Planes {
    a1: DTensor<f8e4m3fn>,
    s1: DTensor<f8e8m0fnu>,
    a2: DTensor<f8e4m3fn>,
    s2: DTensor<f8e8m0fnu>,
    /// The same planes as `[rows, K / 128, 128 | 4]`.
    a1_3: DTensor<f8e4m3fn>,
    s1_3: DTensor<f8e8m0fnu>,
    a2_3: DTensor<f8e4m3fn>,
    s2_3: DTensor<f8e8m0fnu>,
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
    /// Identity assignment order for the decode GEMVs (`GEMV_MOE_TOKENS *
    /// TOP_K` rows), and the same as `[GEMV_MOE_TOKENS, TOP_K]` (the decode
    /// `moe_combine` row of each assignment).
    order: DTensor<i32>,
    order2: DTensor<i32>,
    /// `moe_dedup_pos` output, flat `[VERIFY_ROWS * TOP_K]` and as
    /// `[VERIFY_ROWS, TOP_K]`.
    dedup_pos: DTensor<i32>,
    dedup_pos2: DTensor<i32>,
    act16: DTensor<f16>,
    moe: MoePlanes,
    expert_out: DTensor<f32>,
    /// `[t_max, 2 * ROW_CH]` f16 message-gate GEMM input (prefill): `rms(h)`
    /// and `rms(message)` each zero-padded to `ROW_CH` columns.
    gcat: DTensor<f16>,
    g64: DTensor<f32>,
    /// Rank-64 scratch of message gates 1 and 2 when they run on branch
    /// streams beside gate 0 (which uses `g64`).
    g64_side: [DTensor<f32>; 2],
    /// `msg_gate_k` scratch for `g64`, `g64_side[0]`, `g64_side[1]`.
    gate_scr: [super::simt::GateScratch; 3],
    /// `router_k` row counters (`GROUT_INKLING_FUSE=route`).
    route_cnt: DTensor<i32>,
    /// `GROUT_INKLING_GUESS`: each decode visit's guessed experts (`[visit,
    /// 8]`, written by the visit before's `router2_k`), and that guess's
    /// scratch weights / logits / counter.
    guess_idx: DTensor<i32>,
    guess_w: DTensor<f32>,
    guess_logits: DTensor<f32>,
    guess_cnt: DTensor<i32>,
    /// f16 scratch for each dequantized Q8_0 weight shape `(rows, cols)`
    /// used by prefill GEMMs.
    wdq: Vec<(usize, usize, DTensor<f16>)>,
    pub(super) ids: DTensor<u32>,
    /// `[1]` position of the chunk's first token (read by the kernels).
    pub(super) pos: DTensor<i32>,
    /// `[VERIFY_ROWS, vocab]` logits. Outside verify only row 0 is written, and
    /// `logits_select` softcaps it in place; verify rows stay raw. `logits1`
    /// is row 0 as `[vocab]`.
    pub(super) logits: DTensor<f32>,
    logits1: DTensor<f32>,
    /// Next-token selection: per-block winners, `[inv_temp bits, seed]`, and
    /// the selected token id.
    sel_val: DTensor<f32>,
    sel_idx: DTensor<i32>,
    pub(super) samp: DTensor<i32>,
    pub(super) next: DTensor<u32>,
    /// Device argmax of each verify row.
    pub(super) vids: DTensor<u32>,
    /// `sample_partial` per-block maxima `[VERIFY_ROWS, nb]`.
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
    /// A speculative round's drafts and verify picks (`read_u32_pair`).
    pair: PinnedHostBuffer<u32>,
}

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// Drop tokens whose probability (at `temperature`) is below `min_p`
    /// times the top token's; 0 disables.
    pub min_p: f32,
    /// Seeds the sampler for a reproducible stream; `None` draws from the OS.
    pub seed: Option<u64>,
}

impl SamplingParams {
    /// Whether selection needs the logits on the host (any truncation
    /// beyond plain temperature).
    pub(super) fn needs_host(&self) -> bool {
        self.temperature > 0.0 && (self.top_k > 0 || self.top_p < 1.0 || self.min_p > 0.0)
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        // generation_config.json: do_sample with temperature 1.0.
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: None,
        }
    }
}

pub struct InklingOutput {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    /// Leading prompt tokens already in the caches from earlier calls.
    pub cached_tokens: usize,
    pub prompt_elapsed: Duration,
    pub decode_elapsed: Duration,
    /// Speculative decoding: verify rounds run and draft tokens accepted.
    pub spec_rounds: usize,
    pub spec_accepted: usize,
    /// Of those, rounds whose leading drafts came from the n-gram drafter
    /// and the drafts they accepted.
    pub spec_ngram_rounds: usize,
    pub spec_ngram_accepted: usize,
    /// Where speculative decoding's tokens and wall time went.
    pub spec: SpecStats,
}

/// Per-generation accounting of speculative decoding: tokens emitted and
/// host wall time by kind of step. Tokens exclude the first one (selected
/// from the prefill logits), so the kinds sum to `token_ids.len() - 1` and
/// the seconds to about `decode_elapsed`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpecStats {
    /// DSpark rounds (draft + verify of 2..=8 rows).
    pub dspark_rounds: usize,
    pub dspark_tokens: usize,
    pub dspark_secs: f64,
    /// N-gram rounds (a 16-row verify of a copied span, or DSpark rounds
    /// whose leading drafts the n-gram drafter forced).
    pub ngram_rounds: usize,
    pub ngram_tokens: usize,
    pub ngram_secs: f64,
    /// Runs of plain steps the draft policy chose (`draft_policy.rs`) and
    /// their steps (one token each).
    pub plain_runs: usize,
    pub plain_tokens: usize,
    pub plain_secs: f64,
    /// Plain steps near `max_seq`, where no verify block fits.
    pub tail_tokens: usize,
    pub tail_secs: f64,
    /// First-use eager runs (JIT) and CUDA-graph captures of the round
    /// phases; included in the kinds above.
    pub cold_phases: usize,
    pub cold_secs: f64,
    /// DSpark rounds by drafts verified (index 1..=7; 0 unused: plain steps
    /// are `plain_tokens`).
    pub drafts: [usize; 8],
}

impl SpecStats {
    pub fn rounds(&self) -> usize {
        self.dspark_rounds + self.ngram_rounds
    }

    pub fn tokens(&self) -> usize {
        self.dspark_tokens + self.ngram_tokens + self.plain_tokens + self.tail_tokens
    }

    /// Generated tokens per forward of the target (rounds and plain steps
    /// alike): the speedup over plain decoding, before per-forward cost.
    pub fn tokens_per_forward(&self) -> Option<f64> {
        let fwd = self.rounds() + self.plain_tokens + self.tail_tokens;
        (fwd > 0).then(|| self.tokens() as f64 / fwd as f64)
    }

    /// One line: overall tokens per forward and the share decoded plainly,
    /// then count / tokens / ms per item for each kind, and the part of
    /// `decode_secs` outside them.
    pub fn summary(&self, decode_secs: f64) -> String {
        let ms = |s: f64, n: usize| if n > 0 { s * 1e3 / n as f64 } else { 0.0 };
        let plain = self.plain_tokens + self.tail_tokens;
        let mut s = format!(
            "mtp {:.2} tok/fwd, {:.0}% plain; dspark {} rounds {:.2} tok/r {:.1} ms/r",
            self.tokens_per_forward().unwrap_or(0.0),
            100.0 * plain as f64 / self.tokens().max(1) as f64,
            self.dspark_rounds,
            self.dspark_tokens as f64 / self.dspark_rounds.max(1) as f64,
            ms(self.dspark_secs, self.dspark_rounds),
        );
        if self.ngram_rounds > 0 {
            s += &format!(
                "; ngram {} rounds {:.2} tok/r {:.1} ms/r",
                self.ngram_rounds,
                self.ngram_tokens as f64 / self.ngram_rounds as f64,
                ms(self.ngram_secs, self.ngram_rounds)
            );
        }
        if self.plain_tokens > 0 {
            s += &format!(
                "; plain {} runs {} tok {:.1} ms/tok",
                self.plain_runs,
                self.plain_tokens,
                ms(self.plain_secs, self.plain_tokens)
            );
        }
        if self.tail_tokens > 0 {
            s += &format!("; tail {} tok {:.1} ms/tok", self.tail_tokens, ms(self.tail_secs, self.tail_tokens));
        }
        if self.dspark_rounds > 0 {
            let k: Vec<String> = (1..8).map(|k| self.drafts[k].to_string()).collect();
            s += &format!("; k1-7 {}", k.join("/"));
        }
        if self.cold_phases > 0 {
            s += &format!("; cold {} phases {:.0} ms", self.cold_phases, self.cold_secs * 1e3);
        }
        let counted = self.dspark_secs + self.ngram_secs + self.plain_secs + self.tail_secs;
        s += &format!("; other {:.0} ms", (decode_secs - counted) * 1e3);
        s
    }
}

impl InklingOutput {
    /// Prompt tokens actually fed (not already cached) per second.
    pub fn prompt_tps(&self) -> f64 {
        (self.prompt_tokens - self.cached_tokens) as f64 / self.prompt_elapsed.as_secs_f64().max(1e-9)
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
    /// Rows of each sliding-window KV ring (`sliding_ring_rows`); `None`
    /// when `max_seq` is short enough that sliding caches never wrap.
    sliding_ring: Option<usize>,
    pub(super) b: Buffers,
    /// f16 K / V per cache; a shared placeholder where the cache is int8.
    kv: Vec<(DTensor<f16>, DTensor<f16>)>,
    /// int8 K / V caches (`GROUT_INKLING_KV=int8`, global caches only): one
    /// placeholder set for the f16 caches.
    kv8: Vec<Kv8>,
    sparse: Option<SparseBufs>,
    /// Attention analysis (`attn_dump_begin`): the queries, sink logits and
    /// relative bias of every global-layer visit of eager forward calls.
    attn_dump: std::sync::Mutex<Option<Vec<AttnDump>>>,
    /// Prefill attention over an int8 cache: f16 scratch for one segment of
    /// keys and the online-softmax state carried between segments.
    kv_seg: KvSegments,
    /// Split-K partials of the short-chunk global attention
    /// (`short_attn_tokens`): views of the far-split partials when they fit
    /// (both live only inside a global layer's attention, never together).
    short_parts: Option<AttnParts>,
    conv: Vec<ConvStates>,
    pub(super) parity: usize,
    /// Tokens already in the caches.
    pub(super) pos: usize,
    pub(super) sampling: Option<SamplingParams>,
    reasoning_effort: f32,
    chat_template: bool,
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
    /// Concurrent decode-graph branches (`Branches`), if enabled.
    branches: Option<Branches>,
    /// Execution contexts of the branch streams while a decode graph is
    /// being captured (kept outside the capture so their leases are
    /// released with the streams idle).
    side_ctx: std::sync::Mutex<Option<[ExecutionContext; 2]>>,
    /// The prefetch stream's context during capture, and whether a prefetch
    /// was forked onto it since the last join.
    pf_ctx: std::sync::Mutex<Option<ExecutionContext>>,
    pf_pending: std::sync::atomic::AtomicBool,
    attn_splits: AttnSplits,
    /// Layer visits whose input `h` is tapped for the draft (the fourth tap
    /// is the final-norm output).
    tap_visits: [usize; MTP_TAPS - 1],
    /// The DSpark draft head, when loaded (`load_mtp`).
    pub(super) dspark: Option<Dspark>,
    /// Lazily captured speculative-round graphs (see `dspark.rs`).
    pub(super) spec_graphs: super::dspark::SpecGraphs,
    /// Per-round draft length: measured round costs (kept across requests)
    /// and running acceptance.
    pub(super) draft_policy: super::draft_policy::DraftPolicy,
    /// Host staging for `b.spec` and readbacks.
    pub(super) spec_host: Vec<i32>,
    /// The tokens in the caches (`history.len() == pos` between calls).
    pub(super) history: Vec<u32>,
    /// The images of the next prompt (set with `set_images`): injected into
    /// slot 0 during prefill, recorded into `committed_images` after the
    /// feed, then dropped.
    pub(super) pending_images: Vec<ImageSpan>,
    /// Images already in the caches (`history`), with positions: the prefix
    /// cache consults this to avoid resuming across a different image.
    pub(super) committed_images: Vec<(usize, usize, u64)>,
    /// The block of the last speculative verify; `commit(n)` moves its
    /// first `n` tokens into `history`.
    pub(super) pending_verify: Vec<u32>,
    /// Speculative decoding's n-gram drafter (`None`: off). A suffix match
    /// of `ngram_long` tokens verifies a `VERIFY_ROWS` copy instead of a
    /// DSpark block (`GROUT_INKLING_NGRAM_LONG`, default 12); one of
    /// `ngram_min` forces the block's leading drafts (`GROUT_INKLING_NGRAM`,
    /// default off). 0 turns either off.
    pub(super) ngram: super::ngram::NgramIndex,
    pub(super) ngram_min: Option<usize>,
    pub(super) ngram_long: Option<usize>,
    /// Benchmarking: a reply speculative decoding is teacher-forced to.
    pub(super) spec_reference: Option<Vec<u32>>,
    /// With the draft loaded, `generate_ids*` decodes speculatively (off:
    /// plain decoding, for A/B tests).
    speculative: bool,
    /// Conv-state snapshots in increasing `pos` order, and spare buffers.
    snapshots: Vec<ConvSnapshot>,
    spare_snapshots: Vec<(DTensor<f32>, DTensor<f32>)>,
    /// Spare `RingBackup` host buffers.
    spare_backups: Vec<PinnedHostBuffer<u8>>,
    /// Stream for eager ring backups (`eager_backup`), made on first use.
    backup_stream: Option<Arc<Stream>>,
    /// The next prompt's shared-prefix length (`set_prefix_mark`).
    prefix_mark: Option<usize>,
    /// Writes the JIT prewarm manifest when the engine is dropped.
    _jit_record: crate::jit_prewarm::RecordOnDrop,
}

impl InklingEngine {
    /// Loads the model. `t_max` bounds the prefill chunk (and activation
    /// buffers); `max_seq` sizes the KV caches. The global KV format comes
    /// from `KvDtype::resolve(None)` (`GROUT_INKLING_KV`, else int8).
    pub fn load(model_dir: &Path, max_seq: usize, t_max: usize) -> Result<Self> {
        Self::load_with_kv(model_dir, max_seq, t_max, KvDtype::resolve(None)?)
    }

    /// `load` with an explicit global KV cache format.
    pub fn load_with_kv(model_dir: &Path, max_seq: usize, t_max: usize, kv_dtype: KvDtype) -> Result<Self> {
        crate::model::enable_jit_disk_cache();
        // Compile the kernels the last Inkling run of this tree recorded on a
        // thread pool while the weights load (once per process).
        crate::jit_prewarm::start(crate::jit_prewarm::Model::Inkling);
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
        // Activation buffers come in whole `gemm_q8_rows` row tiles, and
        // hold a verify block.
        let t_max = t_max.next_multiple_of(2 * Q8_ROWS).max(VERIFY_ROWS);

        let tokenizer = crate::tok::load(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("failed to load tokenizer.json: {e}"))?;

        let device = Context::new(0).map_err(|e| anyhow!("CUDA init failed: {e:?}"))?;
        let stream = device
            .new_stream()
            .map_err(|e| anyhow!("stream creation failed: {e:?}"))?;

        let branches = if branches_on() {
            let ns = || device.new_stream().map_err(|e| anyhow!("stream creation failed: {e:?}"));
            let ne = || device.new_event().map_err(|e| anyhow!("event creation failed: {e:?}"));
            Some(Branches { side: [ns()?, ns()?], fork: ne()?, join: [ne()?, ne()?], pf: ns()?, pf_fork: ne()?, pf_join: ne()? })
        } else {
            None
        };

        let t0 = Instant::now();
        let w = weights::load(model_dir, &cfg, &stream)?;
        eprintln!(
            "inkling: weights loaded in {:.1}s",
            t0.elapsed().as_secs_f64()
        );
        eprintln!("{}", super::simt::describe_path());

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
            (PREFILL_ATTN_MIN_TOKENS - 1).max(VERIFY_ROWS) * (NUM_HEADS / NUM_KV_HEADS) <= bm_max,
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
        let logits = zeros_f32(&[VERIFY_ROWS, vocab])?;
        // Row 0 as `[vocab]`; `b.logits` owns the storage for the view's life.
        let logits1 = Arc::new(unsafe {
            Tensor::<f32>::borrow_raw_parts(
                dptr(&logits),
                logits.context().clone(),
                vec![vocab as i32],
                vec![1],
            )
        });
        let zeros_bytes = |shape: &[usize]| -> Result<DTensor<u8>> {
            Ok(Arc::new(
                api::zeros::<u8>(shape)
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("alloc: {e:?}"))?,
            ))
        };
        let moe_rows = MOE_TG * moe_max_tiles(t_max * TOP_K, MOE_TG);
        // The dedup verify kernels write a `VERIFY_ROWS`-row region per
        // assignment into `moe.h` and `expert_out`.
        ensure!(moe_rows >= GEMV_MOE_TOKENS * TOP_K * VERIFY_ROWS, "MoE buffers too small for dedup verify");
        let dedup_pos = zeros_i32(&[VERIFY_ROWS * TOP_K])?;
        let fp4_planes = |k: usize| -> Result<Fp4Planes> {
            let codes = |k: usize| -> Result<DTensor<f4e2m1fnx2>> {
                zeros_bytes(&[moe_rows, k / 2])?
                    .reinterpret::<f4e2m1fnx2>(&[moe_rows, k / 2])
                    .map_err(|e| anyhow!("{e:?}"))
            };
            let scales = |k: usize| -> Result<DTensor<f8e4m3fn>> {
                zeros_bytes(&[moe_rows, k / 16])?
                    .reinterpret::<f8e4m3fn>(&[moe_rows, k / 16])
                    .map_err(|e| anyhow!("{e:?}"))
            };
            let (a1, s1, a2, s2) = (codes(k)?, scales(k)?, codes(k)?, scales(k)?);
            let v3 = |t: &DTensor<f4e2m1fnx2>| t.reinterpret::<f4e2m1fnx2>(&[moe_rows, k / 128, 64]);
            let w3 = |t: &DTensor<f8e4m3fn>| t.reinterpret::<f8e4m3fn>(&[moe_rows, k / 128, 8]);
            Ok(Fp4Planes {
                a1_3: v3(&a1).map_err(|e| anyhow!("{e:?}"))?,
                s1_3: w3(&s1).map_err(|e| anyhow!("{e:?}"))?,
                a2_3: v3(&a2).map_err(|e| anyhow!("{e:?}"))?,
                s2_3: w3(&s2).map_err(|e| anyhow!("{e:?}"))?,
                a1,
                s1,
                a2,
                s2,
                gs: zeros_f32(&[moe_rows])?,
            })
        };
        let mx8_planes = |k: usize| -> Result<Mx8Planes> {
            let codes = |k: usize| -> Result<DTensor<f8e4m3fn>> {
                zeros_bytes(&[moe_rows, k])?
                    .reinterpret::<f8e4m3fn>(&[moe_rows, k])
                    .map_err(|e| anyhow!("{e:?}"))
            };
            let scales = |k: usize| -> Result<DTensor<f8e8m0fnu>> {
                zeros_bytes(&[moe_rows, k / 32])?
                    .reinterpret::<f8e8m0fnu>(&[moe_rows, k / 32])
                    .map_err(|e| anyhow!("{e:?}"))
            };
            let (a1, s1, a2, s2) = (codes(k)?, scales(k)?, codes(k)?, scales(k)?);
            let v3 = |t: &DTensor<f8e4m3fn>| t.reinterpret::<f8e4m3fn>(&[moe_rows, k / 128, 128]);
            let w3 = |t: &DTensor<f8e8m0fnu>| t.reinterpret::<f8e8m0fnu>(&[moe_rows, k / 128, 4]);
            Ok(Mx8Planes {
                a1_3: v3(&a1).map_err(|e| anyhow!("{e:?}"))?,
                s1_3: w3(&s1).map_err(|e| anyhow!("{e:?}"))?,
                a2_3: v3(&a2).map_err(|e| anyhow!("{e:?}"))?,
                s2_3: w3(&s2).map_err(|e| anyhow!("{e:?}"))?,
                a1,
                s1,
                a2,
                s2,
            })
        };
        let order = zeros_i32(&[GEMV_MOE_TOKENS * TOP_K])?;
        let xin = zeros_f16(&[3 * t_max, HIDDEN])?;
        let moe_h = zeros_f16(&[moe_rows, INTERMEDIATE])?;
        let b = Buffers {
            st,
            st3,
            qs: zeros_f32(&[t_max, Q_SIDE_ROWS])?,
            ks_static: zeros_f32(&[t_max, KV_DIM])?,
            vs_static: zeros_f32(&[t_max, KV_DIM])?,
            ks_dynamic: zeros_f32(&[t_max, KV_SIDE_ROWS_MAX])?,
            vs_dynamic: zeros_f32(&[t_max, KV_SIDE_ROWS_MAX])?,
            xin: xin.clone(),
            q16: zeros_f16(&[t_max, NUM_HEADS, HEAD_DIM])?,
            rel: zeros_f32(&[t_max, NUM_HEADS, REL_EXTENT])?,
            attn16: zeros_f16(&[t_max, Q_DIM])?,
            attn_parts,
            router_logits: zeros_f32(&[t_max, NUM_EXPERTS])?,
            topk_idx,
            topk_idx_flat,
            topk_w: zeros_f32(&[t_max, TOP_K])?,
            order2: order
                .reinterpret::<i32>(&[GEMV_MOE_TOKENS, TOP_K])
                .map_err(|e| anyhow!("{e:?}"))?,
            order,
            dedup_pos2: dedup_pos
                .reinterpret::<i32>(&[VERIFY_ROWS, TOP_K])
                .map_err(|e| anyhow!("{e:?}"))?,
            dedup_pos,
            moe: MoePlanes {
                counts: zeros_i32(&[NUM_EXPERTS])?,
                rank: zeros_i32(&[t_max, TOP_K])?,
                plan: zeros_i32(&[3, NUM_EXPERTS])?,
                pos: zeros_i32(&[t_max, TOP_K])?,
                h3: moe_h
                    .reinterpret::<f16>(&[moe_rows, INTERMEDIATE / 128, 128])
                    .map_err(|e| anyhow!("{e:?}"))?,
                h: moe_h,
                xin3: xin
                    .reinterpret::<f16>(&[3 * t_max, HIDDEN / 128, 128])
                    .map_err(|e| anyhow!("{e:?}"))?,
                fp4_up: fp4_planes(HIDDEN)?,
                fp4_down: fp4_planes(INTERMEDIATE)?,
                mx8_up: mx8_planes(HIDDEN)?,
                mx8_down: mx8_planes(INTERMEDIATE)?,
            },
            act16: zeros_f16(&[GEMV_MOE_TOKENS * TOP_K, INTERMEDIATE])?,
            expert_out: zeros_f32(&[moe_rows, HIDDEN])?,
            gcat: zeros_f16(&[t_max, 2 * ROW_CH])?,
            g64: zeros_f32(&[t_max, super::config::GATE_RANK])?,
            g64_side: [zeros_f32(&[t_max, super::config::GATE_RANK])?, zeros_f32(&[t_max, super::config::GATE_RANK])?],
            gate_scr: [
                super::simt::GateScratch::new(&stream, t_max)?,
                super::simt::GateScratch::new(&stream, t_max)?,
                super::simt::GateScratch::new(&stream, t_max)?,
            ],
            route_cnt: zeros_i32(&[t_max])?,
            guess_idx: zeros_i32(&[GUESS_VISITS * VERIFY_ROWS * TOP_K])?,
            guess_w: zeros_f32(&[VERIFY_ROWS * TOP_K])?,
            guess_logits: zeros_f32(&[VERIFY_ROWS * NUM_EXPERTS])?,
            guess_cnt: zeros_i32(&[VERIFY_ROWS])?,
            wdq: [
                (Q_SIDE_ROWS, HIDDEN),
                (KV_DIM, HIDDEN),
                (KV_SIDE_ROWS_MAX, HIDDEN),
                (HIDDEN, Q_DIM),
            ]
            .into_iter()
            .map(|(m, k)| Ok((m, k, zeros_f16(&[m, k])?)))
            .collect::<Result<_>>()?,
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
                api::zeros::<u32>(&[VERIFY_ROWS])
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("alloc: {e:?}"))?,
            ),
            am_v: zeros_f32(&[VERIFY_ROWS, vocab.div_ceil(ARGMAX_BR)])?,
            am_i: zeros_i32(&[VERIFY_ROWS, vocab.div_ceil(ARGMAX_BR)])?,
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
            pair: PinnedHostBuffer::zeroed(cu, 64).map_err(pinned_err)?,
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
        // Sliding-window visits keep a ring of `sliding_ring` rows; see
        // `sliding_ring_rows`. Global visits keep every position.
        // (No ring when it would not be shorter than `max_seq`, or with
        // `GROUT_INKLING_KV_RING=0`.)
        let ring_enabled = std::env::var("GROUT_INKLING_KV_RING").as_deref() != Ok("0");
        let sliding_ring = Some(sliding_ring_rows(cfg.text.sliding_window_size, t_max))
            .filter(|&r| ring_enabled && r < max_seq);
        let mut cache_rows = vec![0usize; n_cache];
        let mut cache_sliding = vec![false; n_cache];
        for l in 0..cfg.text.num_hidden_layers {
            let passes = if cfg.is_loop_layer(l) { lc.num_passes } else { 1 };
            for pass in 0..passes {
                let ci = cfg.cache_index(l, pass);
                cache_sliding[ci] = cfg.is_sliding(l);
                cache_rows[ci] =
                    if cfg.is_sliding(l) { sliding_ring.unwrap_or(max_seq) } else { max_seq };
            }
        }
        ensure!(cache_rows.iter().all(|&r| r > 0), "unmapped KV cache slot");
        let kv_int8 = kv_dtype == KvDtype::Int8;
        let zeros_i8 = |shape: &[usize]| -> Result<DTensor<i8>> {
            Ok(Arc::new(
                api::zeros::<i8>(shape)
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("alloc: {e:?}"))?,
            ))
        };
        let sparse_cfg = if kv_int8 { super::simt_attn::sparse_cfg() } else { None };
        let nblk_cap = max_seq.div_ceil(ATTN_BN) + 1;
        let kv8_set = |rows: usize, on: bool| -> Result<Kv8> {
            Ok(Kv8 {
                k: zeros_i8(&[NUM_KV_HEADS, rows, HEAD_DIM])?,
                ks: zeros_f16(&[NUM_KV_HEADS, rows, 2])?,
                v: zeros_i8(&[NUM_KV_HEADS, rows, HEAD_DIM])?,
                vs: zeros_f16(&[NUM_KV_HEADS, rows, 2])?,
                on,
                sum: if on && sparse_cfg.is_some() { Some(zeros_f16(&[NUM_KV_HEADS, nblk_cap, 256])?) } else { None },
            })
        };
        let sparse = match sparse_cfg {
            Some(cfg) => {
                let list_cap = nblk_cap.max(cfg.budget + cfg.local + 1);
                eprintln!(
                    "inkling: block-sparse global attention: top max({}, {:.1}%) far blocks of 64 keys + the last {} blocks (lossy)",
                    cfg.budget,
                    cfg.frac as f64 / 10.24,
                    cfg.local
                );
                Some(SparseBufs {
                    cfg,
                    nblk_cap,
                    score: zeros_f32(&[NUM_KV_HEADS, nblk_cap])?,
                    list: zeros_i32(&[NUM_KV_HEADS, list_cap])?,
                    cnt: zeros_i32(&[NUM_KV_HEADS])?,
                })
            }
            None => None,
        };
        // One key tile of each format stands in for the format a cache lacks.
        let f16_stub = (
            zeros_f16(&[NUM_KV_HEADS, ATTN_BN, HEAD_DIM])?,
            zeros_f16(&[NUM_KV_HEADS, ATTN_BN, HEAD_DIM])?,
        );
        let kv8_stub = kv8_set(ATTN_BN, false)?;
        let kv_seg = {
            let far_split = std::env::var("GROUT_INKLING_FAR_SPLIT").map_or(true, |v| v != "0");
            let seg_keys = kv_seg_keys()?;
            let keys = if kv_int8 { seg_keys.min(max_seq.next_multiple_of(ATTN_BN)) } else { ATTN_BN };
            // cuTile checks every partition against the grid, so the state
            // is full size even when no segment ever spills into it.
            let rows = t_max.next_multiple_of(PREFILL_ATTN_BM);
            // The far splits' partial accumulators and the second running
            // state's accumulator live in `b.expert_out` (only live inside
            // the MoE, never during attention): at least `6 * t_max` rows
            // of `[heads, 128]` f32, `rows` of them for the state.
            let eo_rows = b.expert_out.size() / (NUM_HEADS * HEAD_DIM);
            let part_rows = if far_split { (eo_rows - rows) / PREFILL_ATTN_BM * PREFILL_ATTN_BM } else { PREFILL_ATTN_BM };
            ensure!(!far_split || part_rows >= rows, "far-split partials do not fit in expert_out");
            // SAFETY: `b.expert_out` outlives the views (both owned by the
            // engine), and `part_rows + rows <= eo_rows`.
            let eo_view = |row0: usize, n: usize| -> DTensor<f32> {
                Arc::new(unsafe {
                    Tensor::<f32>::borrow_raw_parts(
                        dptr(&b.expert_out) + (row0 * NUM_HEADS * HEAD_DIM * 4) as u64,
                        b.expert_out.context().clone(),
                        vec![n as i32, NUM_HEADS as i32, HEAD_DIM as i32],
                        vec![(NUM_HEADS * HEAD_DIM) as i32, HEAD_DIM as i32, 1],
                    )
                })
            };
            let sms = Context::new(0)
                .and_then(|c| c.multiprocessor_count())
                .map_err(|e| anyhow!("SM count: {e:?}"))? as usize;
            KvSegments {
                k: zeros_f16(&[NUM_KV_HEADS, keys, HEAD_DIM])?,
                v: zeros_f16(&[NUM_KV_HEADS, keys, HEAD_DIM])?,
                st: [
                    (zeros_f32(&[rows, NUM_HEADS])?, zeros_f32(&[rows, NUM_HEADS])?, zeros_f32(&[rows, NUM_HEADS, HEAD_DIM])?),
                    (
                        zeros_f32(&[rows, NUM_HEADS])?,
                        zeros_f32(&[rows, NUM_HEADS])?,
                        if far_split { eo_view(part_rows, rows) } else { zeros_f32(&[rows, NUM_HEADS, HEAD_DIM])? },
                    ),
                ],
                tiles: seg_keys / ATTN_BN,
                far_split,
                part_m: zeros_f32(&[part_rows, NUM_HEADS])?,
                part_l: zeros_f32(&[part_rows, NUM_HEADS])?,
                part_acc: if far_split { eo_view(0, part_rows) } else { zeros_f32(&[part_rows, NUM_HEADS, HEAD_DIM])? },
                part_rows,
                far_slots: 2 * sms,
                force_splits: std::env::var("GROUT_INKLING_FAR_Z").ok().and_then(|v| v.parse().ok()),
            }
        };
        // Views of the far-split partials where they fit (chunk 2048: up to
        // 128 tokens); small-`t_max` engines (tests, the KL harness) have
        // little of `b.expert_out` to spare and get their own.
        let short_parts = match short_attn_tokens().min(t_max) {
            n if n >= prefill_attn_min_tokens() && kv_int8 && kv_seg.far_split => {
                let rows = NUM_KV_HEADS * ATTN_MAX_SPLITS;
                let bm = (n * (NUM_HEADS / NUM_KV_HEADS)).next_multiple_of(16);
                let fits = rows * bm * HEAD_DIM <= kv_seg.part_acc.size() && rows * bm <= kv_seg.part_m.size();
                // SAFETY: views of engine-owned buffers within their sizes
                // (`fits`); the engine owns both.
                let view = |t: &DTensor<f32>, shape: Vec<i32>, strides: Vec<i32>| -> DTensor<f32> {
                    Arc::new(unsafe { Tensor::<f32>::borrow_raw_parts(dptr(t), t.context().clone(), shape, strides) })
                };
                let (r, b, d) = (rows as i32, bm as i32, HEAD_DIM as i32);
                Some(if fits {
                    AttnParts {
                        bm,
                        acc: view(&kv_seg.part_acc, vec![r, b, d], vec![b * d, d, 1]),
                        m: view(&kv_seg.part_m, vec![r, b], vec![b, 1]),
                        l: view(&kv_seg.part_l, vec![r, b], vec![b, 1]),
                    }
                } else {
                    AttnParts {
                        bm,
                        acc: zeros_f32(&[rows, bm, HEAD_DIM])?,
                        m: zeros_f32(&[rows, bm])?,
                        l: zeros_f32(&[rows, bm])?,
                    }
                })
            }
            _ => None,
        };
        let mut kv = Vec::with_capacity(n_cache);
        let mut kv8 = Vec::with_capacity(n_cache);
        let mut kv_bytes = 0usize;
        let mut conv = Vec::with_capacity(n_cache);
        for ci in 0..n_cache {
            let rows = cache_rows[ci];
            if kv_int8 && rows == max_seq && !cache_sliding[ci] {
                kv.push(f16_stub.clone());
                kv8.push(kv8_set(rows, true)?);
                kv_bytes += rows * KvDtype::Int8.bytes_per_token();
            } else {
                kv.push((
                    zeros_f16(&[NUM_KV_HEADS, rows, HEAD_DIM])?,
                    zeros_f16(&[NUM_KV_HEADS, rows, HEAD_DIM])?,
                ));
                kv8.push(kv8_stub.clone());
                kv_bytes += rows * KvDtype::F16.bytes_per_token();
            }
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
        let n_ring = cache_rows.iter().filter(|&&r| r < max_seq).count();
        eprintln!(
            "inkling: KV caches for {max_seq} tokens ({} full {}, {n_ring} sliding rings of {} f16) = {:.2} GiB; prefill chunk {t_max}",
            n_cache - n_ring,
            if kv_int8 { "int8" } else { "f16" },
            sliding_ring.unwrap_or(max_seq),
            kv_bytes as f64 / (1u64 << 30) as f64
        );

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
            sliding_ring,
            b,
            kv,
            kv8,
            sparse,
            attn_dump: std::sync::Mutex::new(None),
            kv_seg,
            short_parts,
            conv,
            parity: 0,
            pos: 0,
            sampling: None,
            reasoning_effort: 0.9,
            chat_template: true,
            host,
            sel_blocks,
            sel_nb,
            decode_graphs: Vec::new(),
            decode_warm: false,
            use_cuda_graphs: true,
            moe_tiles: MoeTiles::from_env()?,
            branches,
            side_ctx: std::sync::Mutex::new(None),
            pf_ctx: std::sync::Mutex::new(None),
            pf_pending: std::sync::atomic::AtomicBool::new(false),
            attn_splits,
            tap_visits,
            dspark: None,
            spec_graphs: Default::default(),
            draft_policy: Default::default(),
            spec_host: vec![0; 8],
            history: Vec::new(),
            pending_images: Vec::new(),
            committed_images: Vec::new(),
            pending_verify: Vec::new(),
            ngram: Default::default(),
            ngram_min: ngram_from_env("GROUT_INKLING_NGRAM", None)?,
            ngram_long: ngram_from_env("GROUT_INKLING_NGRAM_LONG", Some(12))?,
            spec_reference: None,
            speculative: true,
            snapshots: Vec::new(),
            spare_snapshots: Vec::new(),
            prefix_mark: None,
            backup_stream: None,
            spare_backups: Vec::new(),
            _jit_record: crate::jit_prewarm::RecordOnDrop::new(),
        };
        let identity_order: Vec<i32> = (0..(GEMV_MOE_TOKENS * TOP_K) as i32).collect();
        engine.upload_order(&identity_order)?;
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

    /// Whether `generate_ids*` uses speculative decoding when the draft is
    /// loaded and the sampling allows it (default on).
    pub fn set_speculative(&mut self, on: bool) {
        self.speculative = on;
    }

    /// Shortest suffix matches the n-gram drafter drafts from during
    /// speculative decoding: `long` for a `VERIFY_ROWS` copy, `min` for
    /// forced leading drafts of a DSpark block (`None` turns either off).
    pub fn set_ngram(&mut self, min: Option<usize>, long: Option<usize>) {
        self.ngram_min = min.filter(|&m| m > 0);
        self.ngram_long = long.filter(|&m| m > 0);
    }

    /// Benchmarking: teacher-force speculative decoding to `reply` (the
    /// tokens after the prompt), so drafters can be compared on the same
    /// text. Rounds stop when the reference runs out.
    pub fn set_spec_reference(&mut self, reply: Option<Vec<u32>>) {
        self.spec_reference = reply;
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
            .encode_ids(text, false)
            .map_err(|e| anyhow!("tokenization failed: {e}"))?;
        Ok(enc)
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
        self.history.clear();
        self.pending_verify.clear();
        // Not `pending_images`: they belong to the prompt being prefilled,
        // and `resume` resets when no snapshot precedes a changed image.
        self.committed_images.clear();
        for s in std::mem::take(&mut self.snapshots) {
            self.recycle(s);
        }
        self.sync()
    }

    /// Reads `n` u32 from `a`, then `n` from `b`, with one sync (both
    /// copies into pinned memory, so the second doesn't wait for the
    /// first's round trip).
    pub(super) fn read_u32_pair(&mut self, a: &Tensor<u32>, b: &Tensor<u32>, n: usize) -> Result<Vec<u32>> {
        ensure!(2 * n <= self.host.pair.as_slice().len(), "read_u32_pair of {n}");
        let dst = self.host.pair.as_mut_ptr();
        unsafe {
            memcpy_dtoh_async(dst, dptr(a), n, &self.stream).map_err(|e| anyhow!("ids D2H failed: {e:?}"))?;
            memcpy_dtoh_async(dst.add(n), dptr(b), n, &self.stream).map_err(|e| anyhow!("ids D2H failed: {e:?}"))?;
        }
        self.sync()?;
        Ok(self.host.pair.as_slice()[..2 * n].to_vec())
    }

    /// Tokens currently in the caches.
    pub fn cached_tokens(&self) -> &[u32] {
        &self.history
    }

    /// Current sequence length (tokens in the caches).
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Rows of one parity half of `conv_kv` / `conv_hid`.
    fn conv_half_rows(&self) -> usize {
        self.cfg.num_cache_layers() * 2 * (CONV_K - 1)
    }

    /// Byte offset of parity half `parity` and its size, for a conv buffer
    /// with `cols` columns (see `conv_block`).
    fn conv_half(&self, parity: usize, cols: usize) -> (u64, usize) {
        let bytes = self.conv_half_rows() * cols * 4;
        ((parity * bytes) as u64, bytes)
    }

    /// Copies the current conv states, recording `pos`. Keeps the newest
    /// `MAX_SNAPSHOTS` besides the pinned one; a snapshot at the same
    /// position is replaced (keeping its pin).
    pub(super) fn take_snapshot(&mut self) -> Result<()> {
        let mut pinned = false;
        if self.snapshots.last().is_some_and(|s| s.pos == self.pos) {
            let s = self.snapshots.pop().expect("checked");
            pinned = s.pinned;
            self.recycle(s);
        }
        if self.snapshots.iter().filter(|s| !s.pinned).count() >= MAX_SNAPSHOTS {
            let i = self.snapshots.iter().position(|s| !s.pinned).expect("counted");
            let s = self.snapshots.remove(i);
            self.recycle(s);
        }
        let (kv, hid) = match self.spare_snapshots.pop() {
            Some(pair) => pair,
            None => {
                let rows = self.conv_half_rows();
                let alloc = |cols: usize| -> Result<DTensor<f32>> {
                    Ok(Arc::new(
                        api::zeros::<f32>(&[rows, cols])
                            .sync_on(&self.stream)
                            .map_err(|e| anyhow!("snapshot alloc: {e:?}"))?,
                    ))
                };
                (alloc(KV_DIM)?, alloc(HIDDEN)?)
            }
        };
        for (dst, src, cols) in [(&kv, &self.b.conv_kv, KV_DIM), (&hid, &self.b.conv_hid, HIDDEN)] {
            let (off, bytes) = self.conv_half(self.parity, cols);
            unsafe {
                memcpy_dtod_async::<u8>(dptr(dst), dptr(src) + off, bytes, &self.stream)
                    .map_err(|e| anyhow!("snapshot copy failed: {e:?}"))?;
            }
        }
        self.snapshots.push(ConvSnapshot { pos: self.pos, parity: self.parity, kv, hid, backup: None, pinned, eager: None });
        Ok(())
    }

    /// Sets where the next prompt's shared prefix ends (agent clients: the
    /// system prompt and tool declarations, the same in every session of a
    /// client and its sub-agents). When that prompt prefills past the mark
    /// from at least `PREFIX_MARK_MIN` tokens before it, the prefill stops
    /// there for a pinned snapshot, so a later prompt that shares the prefix
    /// but nothing after it (a new session) resumes at the mark instead of
    /// starting over. Applies to the next `generate_ids*` call only.
    pub fn set_prefix_mark(&mut self, mark: Option<usize>) {
        self.prefix_mark = mark;
    }

    /// Sets the images for the next prompt. Positions are indices into the
    /// next prompt's ids (session-absolute, since the prompt is a prefix of
    /// the session plus new tokens); the spans are injected into the
    /// residual stream during prefill, recorded into `committed_images`,
    /// then dropped when `prefill_prompt` returns.
    pub fn set_images(&mut self, spans: Vec<ImageSpan>) {
        self.pending_images = spans;
    }

    /// Overwrites slot 0 rows for the rows of this chunk that lie inside an
    /// image span: the vision pooler output rows replace the raw
    /// image-token rows embed_norm wrote. Spans are cut at the chunk
    /// boundary by absolute position.
    fn inject_images(&self, t: usize) -> Result<()> {
        if self.pending_images.is_empty() {
            return Ok(());
        }
        let first = self.pos;
        let last = first + t;
        for span in &self.pending_images {
            let start = span.start.max(first);
            let len = (span.start + span.len).min(last).saturating_sub(start);
            if len == 0 {
                continue;
            }
            let Some(embeds) = &span.embeds else {
                bail!("image at {} is re-fed from {first} but was not encoded (resume_point mismatch)", span.start);
            };
            let src = dptr(embeds) + ((start - span.start) * HIDDEN * 4) as u64;
            let dst = dptr(&self.b.st) + ((start - first) * HIDDEN * 4) as u64;
            unsafe {
                memcpy_dtod_async::<u8>(dst, src, len * HIDDEN * 4, &self.stream)
                    .map_err(|e| anyhow!("image embeds D2D failed: {e:?}"))?;
            }
        }
        Ok(())
    }

    /// `resume`, then feeds `ids` past the cached tokens, stopping at the
    /// prefix mark (if any) for a pinned snapshot, and snapshots the end.
    /// Returns (cached tokens, where the last `feed` started).
    ///
    /// The request's image spans are cleared when this returns: recorded into
    /// `committed_images` on success (their tokens are in `history`), dropped
    /// either way.
    pub(super) fn prefill_prompt(&mut self, ids: &[u32]) -> Result<(usize, usize)> {
        let result = self.prefill_prompt_inner(ids);
        let mut done = std::mem::take(&mut self.pending_images);
        if result.is_ok() {
            let pos = self.pos;
            for span in &done {
                let key = (span.start, span.len, span.hash);
                if span.start < pos && !self.committed_images.contains(&key) {
                    self.committed_images.push(key);
                }
            }
        }
        done.clear();
        result
    }

    /// The body of [`Self::prefill_prompt`] (the caller records/clears spans).
    fn prefill_prompt_inner(&mut self, ids: &[u32]) -> Result<(usize, usize)> {
        let cached = self.resume(ids)?;
        let mut start = cached;
        if let Some(m) = self.prefix_mark.take()
            && m >= cached + PREFIX_MARK_MIN
            && m < ids.len()
        {
            self.feed(&ids[cached..m])?;
            self.take_snapshot()?;
            for s in &mut self.snapshots {
                s.pinned = s.pos == m;
            }
            start = m;
        }
        self.feed(&ids[start..])?;
        self.take_snapshot()?;
        Ok((cached, start))
    }

    /// Starts copying the ring rows of the newest snapshot and the pinned
    /// one (if not backed up yet) to pinned host memory on the backup
    /// stream, after the work queued so far, and drops the eager copies of
    /// older snapshots. For servers, after a reply is sent: the GPU then
    /// idles while the client works (runs tools, the user types), and the
    /// next prompt's prefill, which usually wraps the rings past the last
    /// prompt's snapshot, finds the backup made instead of stopping for
    /// the ~165 MiB copy. (Right after the snapshot the copy would hold up
    /// the generation's own readbacks: one copy engine serves both.) The
    /// first calls allocate the pinned buffers (tens of ms). Errors are
    /// logged, not returned. `GROUT_INKLING_EAGER_BACKUP=0`: no-op.
    pub fn eager_backup(&mut self) {
        if let Err(e) = self.try_eager_backup() {
            eprintln!("inkling: eager ring backup failed: {e:#}");
        }
    }

    fn try_eager_backup(&mut self) -> Result<()> {
        if max_ring_backups() == 0 || !eager_backups_on() || self.ring_buffers().is_empty() {
            return Ok(());
        }
        let Some(last) = self.snapshots.len().checked_sub(1) else {
            return Ok(());
        };
        for i in 0..last {
            if !self.snapshots[i].pinned
                && let Some((b, ev)) = self.snapshots[i].eager.take()
            {
                self.release_eager(b, ev);
            }
        }
        let todo: Vec<usize> = (0..=last)
            .filter(|&i| {
                let s = &self.snapshots[i];
                (i == last || s.pinned) && s.backup.is_none() && s.eager.is_none()
            })
            .collect();
        if todo.is_empty() {
            return Ok(());
        }
        let side = match &self.backup_stream {
            Some(s) => s.clone(),
            None => {
                let s = self.stream.context().new_stream().map_err(|e| anyhow!("backup stream: {e:?}"))?;
                self.backup_stream = Some(s.clone());
                s
            }
        };
        let ctx = self.stream.context().clone();
        let ev = |e| anyhow!("backup event failed: {e:?}");
        let fork = ctx.new_event().map_err(ev)?;
        fork.record(&self.stream).map_err(ev)?;
        side.wait_event(&fork).map_err(ev)?;
        for i in todo {
            // Still in the rings: a snapshot whose rows were about to be
            // overwritten got its backup (or was dropped) in `note_kv_write`.
            let pos = self.snapshots[i].pos;
            let lo = pos.saturating_sub(self.ring_window());
            let mut host = self.backup_buffer(self.ring_backup_bytes(lo, pos))?;
            self.copy_ring_rows_on(&side, lo, pos, host.as_mut_slice().as_mut_ptr(), true)?;
            let done = ctx.new_event().map_err(ev)?;
            done.record(&side).map_err(ev)?;
            self.snapshots[i].eager = Some((RingBackup { lo, host }, done));
        }
        Ok(())
    }

    /// Returns an eager copy's buffer to the spares once its copy is done.
    fn release_eager(&mut self, b: RingBackup, done: cutile::cuda_core::Event) {
        if let Err(e) = done.synchronize() {
            eprintln!("inkling: eager ring backup failed: {e:?}");
        }
        self.spare_backups.push(b.host);
    }

    /// Positions before a snapshot that a resume needs from the rings.
    fn ring_window(&self) -> usize {
        self.ring_buffers().iter().map(|r| r.3).max().unwrap_or(0)
    }

    /// Bytes of a `RingBackup` of positions `lo..pos`.
    fn ring_backup_bytes(&self, lo: usize, pos: usize) -> usize {
        self.ring_buffers().len() * 2 * NUM_KV_HEADS * (pos - lo) * HEAD_DIM * 2
    }

    /// A spare pinned buffer of at least `bytes`, or a new one.
    fn backup_buffer(&mut self, bytes: usize) -> Result<PinnedHostBuffer<u8>> {
        Ok(match self.spare_backups.iter().position(|b| b.as_slice().len() >= bytes) {
            Some(k) => self.spare_backups.swap_remove(k),
            None => PinnedHostBuffer::zeroed(self.stream.context(), bytes.max(1))
                .map_err(|e| anyhow!("pinned ring backup alloc ({bytes} bytes) failed: {e:?}"))?,
        })
    }

    /// Returns a dropped snapshot's buffers to the spare pools.
    fn recycle(&mut self, s: ConvSnapshot) {
        self.spare_snapshots.push((s.kv, s.hid));
        if let Some(b) = s.backup {
            self.spare_backups.push(b.host);
        }
        if let Some((b, ev)) = s.eager {
            self.release_eager(b, ev);
        }
    }

    /// Every sliding-window KV ring: device base of the `[NUM_KV_HEADS,
    /// ring, HEAD_DIM]` f16 K / V buffers, ring rows, and how many positions
    /// before a snapshot a resume needs (the window).
    fn ring_buffers(&self) -> Vec<(u64, u64, usize, usize)> {
        let mut out = Vec::new();
        if let Some(ring) = self.sliding_ring {
            let window = self.cfg.text.sliding_window_size;
            for (ci, (k, v)) in self.kv.iter().enumerate() {
                if !self.kv8[ci].on && k.shape()[1] as usize == ring {
                    out.push((dptr(k), dptr(v), ring, window));
                }
            }
        }
        out.extend(self.draft_ring_buffers());
        out
    }

    /// Copies ring rows of positions `lo..pos` between the rings and `host`
    /// (`to_host`: rings -> host), on the stream. Positions map to ring row
    /// `p % ring`; a wrapped range is two 2D copies per buffer.
    fn copy_ring_rows(&self, lo: usize, pos: usize, host: *mut u8, to_host: bool) -> Result<()> {
        self.copy_ring_rows_on(&self.stream, lo, pos, host, to_host)
    }

    /// `copy_ring_rows` on `stream`.
    fn copy_ring_rows_on(&self, stream: &Stream, lo: usize, pos: usize, host: *mut u8, to_host: bool) -> Result<()> {
        let row = HEAD_DIM * 2;
        let n = pos - lo;
        let mut off = 0usize;
        for (k, v, ring, _) in self.ring_buffers() {
            for base in [k, v] {
                let mut p = lo;
                while p < pos {
                    let r0 = p % ring;
                    let len = (ring - r0).min(pos - p);
                    let (dev_pitch, host_pitch) = (ring * row, n * row);
                    let mut c: cu_sys::CUDA_MEMCPY2D = unsafe { std::mem::zeroed() };
                    let (dev_x, host_x) = (r0 * row, (p - lo) * row);
                    let host_ptr = unsafe { host.add(off) };
                    if to_host {
                        c.srcMemoryType = cu_sys::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE;
                        c.srcDevice = base;
                        c.srcXInBytes = dev_x;
                        c.srcPitch = dev_pitch;
                        c.dstMemoryType = cu_sys::CUmemorytype_enum_CU_MEMORYTYPE_HOST;
                        c.dstHost = host_ptr as *mut _;
                        c.dstXInBytes = host_x;
                        c.dstPitch = host_pitch;
                    } else {
                        c.srcMemoryType = cu_sys::CUmemorytype_enum_CU_MEMORYTYPE_HOST;
                        c.srcHost = host_ptr as *const _;
                        c.srcXInBytes = host_x;
                        c.srcPitch = host_pitch;
                        c.dstMemoryType = cu_sys::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE;
                        c.dstDevice = base;
                        c.dstXInBytes = dev_x;
                        c.dstPitch = dev_pitch;
                    }
                    c.WidthInBytes = len * row;
                    c.Height = NUM_KV_HEADS;
                    unsafe { cu_sys::cuMemcpy2DAsync_v2(&c, stream.cu_stream() as _) }
                        .result()
                        .map_err(|e| anyhow!("ring backup copy failed: {e:?}"))?;
                    p += len;
                }
                off += NUM_KV_HEADS * n * row;
            }
        }
        Ok(())
    }

    /// Saves the ring rows snapshot `i` needs to the host, so it survives
    /// the rings wrapping past it. Keeps at most `max_ring_backups()`
    /// backed-up snapshots, dropping the oldest. False when backups are off.
    fn backup_snapshot(&mut self, i: usize) -> Result<bool> {
        let max = max_ring_backups();
        if max == 0 {
            return Ok(false);
        }
        let pos = self.snapshots[i].pos;
        let lo = pos.saturating_sub(self.ring_window());
        // The pinned snapshot's backup is extra.
        let backed = self.snapshots.iter().filter(|s| s.backup.is_some() && !s.pinned).count();
        if !self.snapshots[i].pinned && backed >= max {
            let j = self.snapshots.iter().position(|s| s.backup.is_some() && !s.pinned).expect("counted");
            let s = self.snapshots.remove(j);
            self.recycle(s);
            return self.backup_snapshot(if j < i { i - 1 } else { i });
        }
        if let Some((b, done)) = self.snapshots[i].eager.take() {
            // Copied on the backup stream after the snapshot: the writes
            // that follow wait for it.
            debug_assert_eq!(b.lo, lo);
            self.stream.wait_event(&done).map_err(|e| anyhow!("backup event wait failed: {e:?}"))?;
            self.snapshots[i].backup = Some(b);
            return Ok(true);
        }
        let mut host = self.backup_buffer(self.ring_backup_bytes(lo, pos))?;
        self.copy_ring_rows(lo, pos, host.as_mut_slice().as_mut_ptr(), true)?;
        self.snapshots[i].backup = Some(RingBackup { lo, host });
        Ok(true)
    }

    fn drop_snapshots_after(&mut self, pos: usize) {
        while self.snapshots.last().is_some_and(|s| s.pos > pos) {
            let s = self.snapshots.pop().expect("checked");
            self.recycle(s);
        }
    }

    /// Called before writing KV rows up to (excluding) position `end`. A
    /// sliding ring holds the last `ring` positions, so resuming at a
    /// snapshot `pos` needs positions `pos - window + 1..pos` intact: once
    /// anything at or past `pos + ring - window + 1` is written, the
    /// snapshot can no longer be resumed and is dropped. The draft head's
    /// rings follow the same rule (`draft_ring_keeps`).
    ///
    /// Before dropping one, its ring rows are saved to the host
    /// (`backup_snapshot`) so agent clients that abort, retry or rewrite the
    /// last reply after a long generation still resume near the end.
    pub(super) fn note_kv_write(&mut self, end: usize) {
        let window = self.cfg.text.sliding_window_size;
        let ring = self.sliding_ring;
        let mut i = 0;
        while i < self.snapshots.len() {
            let pos = self.snapshots[i].pos;
            let keep = self.snapshots[i].backup.is_some()
                || (ring.is_none_or(|r| end <= pos + r - window + 1) && self.draft_ring_keeps(pos, end));
            if keep {
                i += 1;
                continue;
            }
            let n = self.snapshots.len();
            match self.backup_snapshot(i) {
                // `backup_snapshot` may have dropped an older one.
                Ok(true) => i = i + 1 - (n - self.snapshots.len()),
                res => {
                    if let Err(e) = res {
                        eprintln!("inkling: snapshot ring backup failed, dropping it: {e:#}");
                    }
                    // `i` may have shifted if an older backup was dropped.
                    let k = self.snapshots.iter().position(|s| s.pos == pos).expect("not dropped yet");
                    let s = self.snapshots.remove(k);
                    self.recycle(s);
                    i = k;
                }
            }
        }
    }

    /// Puts the caches at the longest usable prefix of `ids` and returns how
    /// many leading tokens of `ids` are already in them (always fewer than
    /// `ids.len()`, so the last token is fed and its logits computed).
    ///
    /// Appending to the cached tokens needs nothing. Otherwise the session
    /// rolls back to the newest snapshot at or before the first differing
    /// token (KV rows are position-indexed, so only the conv states need
    /// restoring), or starts over when there is none.
    /// Device buffers that hold nothing between engine calls, as `(ptr,
    /// bytes)`: the MoE output and hidden planes and the attention-side
    /// projection buffers, written before they are read inside every
    /// prefill / decode step (`expert_out` already doubles as the far
    /// attention partials). Every public engine call ends synchronized, so
    /// work on this thread between calls may use them as scratch (the vision
    /// encoder, before a prefill) if it is finished before the next call.
    pub fn idle_scratch(&self) -> Vec<(u64, usize)> {
        let b = &self.b;
        let bytes = |t: &DTensor<f32>| t.size() * 4;
        let bytes16 = |t: &DTensor<f16>| t.size() * 2;
        vec![
            (dptr(&b.expert_out), bytes(&b.expert_out)),
            (dptr(&b.moe.h), bytes16(&b.moe.h)),
            (dptr(&b.qs), bytes(&b.qs)),
            (dptr(&b.xin), bytes16(&b.xin)),
            (dptr(&b.q16), bytes16(&b.q16)),
            (dptr(&b.attn16), bytes16(&b.attn16)),
        ]
    }

    /// Where [`Self::resume`] would put the caches for `ids` with images
    /// `req_imgs` (`(start, len, hash)`), without changing anything: the
    /// prompt is fed from here, so only images ending past it need encoding.
    pub fn resume_point(&self, ids: &[u32], req_imgs: &[(usize, usize, u64)]) -> usize {
        let lcp = image_aware_lcp(&self.history, &self.committed_images, ids, req_imgs);
        if lcp == self.history.len() && lcp < ids.len() {
            return lcp;
        }
        let target = lcp.min(ids.len().saturating_sub(1));
        // `resume` pops the snapshots past `target` and takes the last one.
        self.snapshots.iter().rev().find(|s| s.pos <= target).map_or(0, |s| s.pos)
    }

    pub(super) fn resume(&mut self, ids: &[u32]) -> Result<usize> {
        ensure!(!ids.is_empty(), "prompt needs at least one token");
        let req_imgs: Vec<(usize, usize, u64)> = self.pending_images.iter().map(|s| (s.start, s.len, s.hash)).collect();
        let lcp = image_aware_lcp(&self.history, &self.committed_images, ids, &req_imgs);
        if lcp == self.history.len() && lcp < ids.len() {
            return Ok(lcp);
        }
        let target = lcp.min(ids.len() - 1);
        self.drop_snapshots_after(target);
        let Some(snap) = self.snapshots.last() else {
            self.reset()?;
            return Ok(0);
        };
        let (pos, parity) = (snap.pos, snap.parity);
        for (src, dst, cols) in [(&snap.kv, &self.b.conv_kv, KV_DIM), (&snap.hid, &self.b.conv_hid, HIDDEN)] {
            let (off, bytes) = self.conv_half(parity, cols);
            unsafe {
                memcpy_dtod_async::<u8>(dptr(dst) + off, dptr(src), bytes, &self.stream)
                    .map_err(|e| anyhow!("snapshot restore failed: {e:?}"))?;
            }
        }
        if let Some(b) = &snap.backup {
            // The rings wrapped past this snapshot: put its window back.
            let host = b.host.as_slice().as_ptr() as *mut u8;
            self.copy_ring_rows(b.lo, pos, host, false)?;
        }
        self.pos = pos;
        self.parity = parity;
        self.history.truncate(pos);
        self.pending_verify.clear();
        self.committed_images.retain(|&(start, len, _)| start + len <= pos);
        Ok(pos)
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
        self.copy_rows(dptr(&self.b.st), dst, src, t)
    }

    /// Copies the first `t` rows of slot `src` of `b.st` to slot `dst` of the
    /// `[*, t_max, HIDDEN]` f32 buffer at `dst_base`.
    fn copy_rows(&self, dst_base: u64, dst: usize, src: usize, t: usize) -> Result<()> {
        let row_bytes = (HIDDEN * 4) as u64;
        unsafe {
            memcpy_dtod_async::<u8>(
                dst_base + (dst * self.t_max) as u64 * row_bytes,
                dptr(&self.b.st) + (src * self.t_max) as u64 * row_bytes,
                t * HIDDEN * 4,
                &self.stream,
            )
            .map_err(|e| anyhow!("slot copy failed: {e:?}"))
        }
    }

    fn slot_row0(&self, slot: usize) -> i32 {
        (slot * self.t_max) as i32
    }

    fn simt_slots(&self) -> super::simt::Slots<'_> {
        super::simt::Slots { st: &self.b.st, xin: &self.b.xin, t_max: self.t_max }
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

    /// `out[out_row0 + i, :] = x[x_row0 + i, :] · w^T` for `i < n`, f32 out
    /// (row stride `w.rows`): the Q8_0 GEMV for a single token (decode),
    /// `gemm_q8_rows` for up to `Q8_ROWS` tokens (`2 * Q8_ROWS` in verify; short
    /// prefill tails), and for longer chunks a dequantization of `w` to f16
    /// followed by cuBLAS. Keeping short chunks on Q8_0 arithmetic keeps
    /// verify numerically close to decode.
    ///
    /// `gemm_q8_rows` writes whole `Q8_ROWS`- or `2 * Q8_ROWS`-row tiles:
    /// rows past the chunk receive junk, so every `out` here is a per-chunk
    /// scratch buffer of at least `2 * Q8_ROWS` rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dense(
        &self,
        ctx: &ExecutionContext,
        w: &Q8Weight,
        x: &Tensor<f16>,
        x_row0: usize,
        n: usize,
        out: &Tensor<f32>,
        out_row0: usize,
        verify: bool,
    ) -> Result<()> {
        let (m, k) = (w.rows, w.cols);
        debug_assert_eq!(x.shape()[1] as usize, k);
        debug_assert_eq!(out.shape()[1] as usize, m);
        if n == 1 && super::simt_gemv::gemv_mode().0 {
            return self.dense_simt(ctx, w, x, x_row0, out, out_row0);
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
                pdl!(gemv_q8(
                    out,
                    x,
                    &*w.q,
                    &*w.s,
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
                ).grid((m.div_ceil(br) as u32, 1, 1))
                .execute(ctx)
            }
            .map_err(kerr("gemv_q8"))?;
            return Ok(());
        }
        if verify && n <= VERIFY_ROWS && super::simt_verify::verify_mode().q8 {
            use super::simt_verify::{Q8Verify, gemm_q8_mma, gemm_q8_rows, q8_verify_choice};
            let (o, xp, wq, ws) = (dptr(out), dptr(x), dptr(&*w.q), dptr(&*w.s));
            match q8_verify_choice(m, k, n) {
                Q8Verify::Mma(kern) => {
                    return unsafe { gemm_q8_mma(ctx, kern, o, xp, wq, ws, m, k, n, x_row0, out_row0, pdl_on()) };
                }
                Q8Verify::Fma(kern, warps) => {
                    return unsafe { gemm_q8_rows(ctx, kern, o, xp, wq, ws, m, k, n, x_row0, out_row0, warps, pdl_on()) };
                }
                Q8Verify::Tile => {}
            }
        }
        // 16-row tiles only for verify: prefill chunks stay on one path
        // (q8d / cuBLAS past 8 rows), so a resumed prompt's tail rounds like a
        // fresh prefill's.
        if n <= Q8_ROWS || (verify && n <= 2 * Q8_ROWS) {
            let nr = if n <= Q8_ROWS { Q8_ROWS } else { 2 * Q8_ROWS };
            ensure!(
                x_row0.is_multiple_of(nr) && out_row0.is_multiple_of(nr),
                "Q8_0 rows GEMM for {n} rows at x row {x_row0}, out row {out_row0}"
            );
            return self.gemm_q8_rows_n(ctx, w, x, x_row0 / nr, out, out_row0 / nr, nr);
        }
        // Short prefill chunks: the dequant-free tensor-core kernel (same
        // f16 weights as q8_dequant, only the f32 summation order differs).
        if !verify && let Some(kern) = super::simt_dense::q8d_choice(m, k, n) {
            let (o, xp, wq, ws) = (dptr(out), dptr(x), dptr(&*w.q), dptr(&*w.s));
            return unsafe { super::simt_dense::gemm_q8d(ctx, kern, o, xp, wq, ws, m, k, n, x_row0, out_row0, pdl_on()) };
        }
        let wdq = &self
            .b
            .wdq
            .iter()
            .find(|(r, c, _)| (*r, *c) == (m, k))
            .with_context(|| format!("no dequant scratch for a {m}x{k} weight"))?
            .2;
        let (br, bk) = (64usize, 128usize);
        unsafe {
            q8_dequant(&**wdq, &*w.q, &*w.s)
                .generics(vec![br.to_string(), bk.to_string(), (bk / 32).to_string()])
                .grid((m.div_ceil(br) as u32, (k / bk) as u32, 1))
                .execute(ctx)
        }
        .map_err(kerr("q8_dequant"))?;
        let out_ptr = dptr(out) + (out_row0 * m * 4) as u64;
        self.gemm(ctx, wdq, m, k, x, x_row0, n, out_ptr)
    }

    /// `dense` for one token on the whole-SIMT Q8_0 GEMV
    /// (`GROUT_INKLING_SIMT_GEMV=q8`).
    fn dense_simt(
        &self,
        ctx: &ExecutionContext,
        w: &Q8Weight,
        x: &Tensor<f16>,
        x_row0: usize,
        out: &Tensor<f32>,
        out_row0: usize,
    ) -> Result<()> {
        let (m, k) = (w.rows, w.cols);
        let (kern, warps) = super::simt_gemv::q8_choice(m, k);
        unsafe {
            super::simt_gemv::gemv_q8(
                ctx,
                kern,
                dptr(out),
                dptr(x),
                dptr(&*w.q),
                dptr(&*w.s),
                m,
                k,
                x_row0,
                out_row0,
                warps,
                pdl_on(),
            )
        }
    }

    /// `experts` on the whole-SIMT expert GEMVs (`GROUT_INKLING_SIMT_GEMV=moe`).
    fn experts_simt(&self, ctx: &ExecutionContext, ex: &ExpertWeights, n_assign: usize) -> Result<()> {
        use super::simt_gemv::{ExpertPtrs, moe_down, moe_up};
        let tc = &self.cfg.text;
        let (up, down) = match ex {
            ExpertWeights::Nvfp4 { w13, s13, g13, w2, s2, g2 } => (
                ExpertPtrs::Nvfp4 { w: dptr(&**w13), s: dptr(&**s13), g: dptr(&**g13) },
                ExpertPtrs::Nvfp4 { w: dptr(&**w2), s: dptr(&**s2), g: dptr(&**g2) },
            ),
            ExpertWeights::Mxfp8 { w13, s13, w2, s2 } => (
                ExpertPtrs::Mxfp8 { w: dptr(&**w13), s: dptr(&**s13) },
                ExpertPtrs::Mxfp8 { w: dptr(&**w2), s: dptr(&**s2) },
            ),
        };
        let (wu, wd) = super::simt_gemv::moe_warps();
        let idx = dptr(&*self.b.topk_idx_flat);
        unsafe {
            moe_up(
                ctx,
                up,
                dptr(&*self.b.act16),
                dptr(&*self.b.xin),
                idx,
                n_assign,
                TOP_K,
                2 * INTERMEDIATE,
                HIDDEN,
                tc.mlp_gate_softcap,
                tc.mlp_up_softcap,
                wu,
                pdl_on(),
            )?;
            moe_down(
                ctx,
                down,
                dptr(&*self.b.expert_out),
                dptr(&*self.b.act16),
                idx,
                n_assign,
                HIDDEN,
                INTERMEDIATE,
                wd,
                pdl_on(),
            )
        }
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
        self.gemm_q8_rows_n(ctx, q8, x, x_tile, out, out_tile, Q8_ROWS)
    }

    /// `gemm_q8_rows` with `nr`-row tiles.
    #[allow(clippy::too_many_arguments)]
    fn gemm_q8_rows_n(
        &self,
        ctx: &ExecutionContext,
        q8: &Q8Weight,
        x: &Tensor<f16>,
        x_tile: usize,
        out: &Tensor<f32>,
        out_tile: usize,
        nr: usize,
    ) -> Result<()> {
        let (m, k) = (q8.rows, q8.cols);
        unsafe {
            pdl!(gemm_q8_rows(out, x, &*q8.q, &*q8.s, x_tile as i32, out_tile as i32, (k / Q8_BK) as i32)
                .generics(vec![
                    Q8_ROWS_BR.to_string(),
                    Q8_BK.to_string(),
                    (Q8_BK / 32).to_string(),
                    nr.to_string(),
                ])
                ).grid((m.div_ceil(Q8_ROWS_BR) as u32, 1, 1))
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
        if row_path(t) && super::simt::fuse().mix {
            return unsafe {
                super::simt::mix_norm(
                    ctx, self.simt_slots(), queries, 0, nq, block_mask, partial, out_slot0, None, 0.0, t, pdl_on(),
                )
            };
        }
        if row_path(t) {
            return self.depth_attn_rows(ctx, queries, 0, nq, block_mask, partial, out_slot0, t, None);
        }
        // Decode spreads the output over CTAs; long chunks have parallelism.
        let (och, out_chunks, ctas) = if row_path(t) {
            (CHUNK, 1, NCH as usize)
        } else {
            (DEPTH_CH, chunks(DEPTH_CH) as usize, 1)
        };
        let (ns, blk, rel_mask) = depth_slots(block_mask);
        unsafe {
            pdl!(depth_attn_ns(
                &*self.b.st3,
                queries,
                rel_mask as i32,
                blk as i32,
                partial as i32,
                out_slot0 as i32,
                chunks(DEPTH_CH),
                1.0 / HIDDEN as f32,
                1.0e-6f32,
                1.0 / (HIDDEN as f32).sqrt(),
                out_chunks as i32,
            )
            .generics(vec![DEPTH_CH.to_string(), och.to_string(), ns.to_string()])
            ).compile_options(occ2(t)).grid((t as u32, nq as u32, ctas as u32))
            .execute(ctx)
        }
        .map_err(kerr("depth_attn_ns"))?;
        Ok(())
    }

    /// `depth_attn_rows` for queries `q0..q0 + nq` (chunks shorter than
    /// `TOKEN_BLOCK`). With `norm = Some((w, block))` (`nq == 1`) it also
    /// writes the weighted RMS norm of the output to `xin` row block `block`.
    #[allow(clippy::too_many_arguments)]
    fn depth_attn_rows(
        &self,
        ctx: &ExecutionContext,
        queries: &Tensor<f32>,
        q0: usize,
        nq: usize,
        block_mask: u32,
        partial: usize,
        out_slot0: usize,
        t: usize,
        norm: Option<(&Tensor<f16>, usize)>,
    ) -> Result<()> {
        debug_assert!(norm.is_none() || nq == 1);
        let (w, block, on) = match norm {
            Some((w, b)) => (w, b, 1i32),
            None => (&*self.w.final_norm, 0, 0i32),
        };
        unsafe {
            pdl!(depth_attn_rows(
                &*self.b.st3,
                &*self.b.st3,
                queries,
                block_mask as i32,
                partial as i32,
                out_slot0 as i32,
                chunks(DEPTH_CH),
                1.0 / HIDDEN as f32,
                1.0e-6f32,
                1.0 / (HIDDEN as f32).sqrt(),
                q0 as i32,
                &*self.b.xin,
                w,
                (block * self.t_max) as i32,
                self.cfg.text.rms_norm_eps,
                on,
            )
            .generics(vec![DEPTH_CH.to_string(), CHUNK.to_string()])
            ).grid((t as u32, nq as u32, NCH as u32))
            .execute(ctx)
        }
        .map_err(kerr("depth_attn_rows"))?;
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
        let (och, ctas) = if row_path(t) {
            (CHUNK, NCH as usize)
        } else {
            (ROW_CH, 1)
        };
        unsafe {
            pdl!(rms_norm_f16out(
                &*self.b.xin,
                &*self.b.st,
                w,
                hint_free(self.slot_row0(src_slot) as usize),
                (out_block * self.t_max) as i32,
                chunks(ROW_CH),
                1.0 / HIDDEN as f32,
                self.cfg.text.rms_norm_eps,
            )
            .generics(vec![ROW_CH.to_string(), och.to_string()])
            ).compile_options(occ2(t)).grid((t as u32, ctas as u32, 1))
            .execute(ctx)
        }
        .map_err(kerr("rms_norm_f16out"))?;
        Ok(())
    }

    /// `message_gate` then the input norm of `out_slot` into `xin` row block
    /// `blk` (one SIMT launch with `GROUT_INKLING_FUSE=gate`).
    #[allow(clippy::too_many_arguments)]
    fn message_gate_normed(
        &self,
        ctx: &ExecutionContext,
        gate: &MessageGate,
        h_slot: usize,
        m_slot: usize,
        out_slot: usize,
        t: usize,
        g64: &Tensor<f32>,
        w: &Tensor<f16>,
        blk: usize,
    ) -> Result<()> {
        if t <= super::simt::MSG_GATE_MAX_ROWS && super::simt::fuse().gate {
            return self.message_gate_simt(ctx, gate, h_slot, m_slot, out_slot, t, g64, Some((w, blk)));
        }
        if row_path(t) && super::simt::gate2_on() {
            return self.message_gate_simt2(ctx, gate, h_slot, m_slot, out_slot, t, g64, Some((w, blk)));
        }
        self.message_gate(ctx, gate, h_slot, m_slot, out_slot, t, g64)?;
        self.rms_norm(ctx, out_slot, w, blk, t)
    }

    /// The message gate as `gate_down_k` + `gate_apply_k` (+ its norm into
    /// `xin` block `norm.1`), `GROUT_INKLING_GATE2`.
    #[allow(clippy::too_many_arguments)]
    fn message_gate_simt2(
        &self,
        ctx: &ExecutionContext,
        gate: &MessageGate,
        h_slot: usize,
        m_slot: usize,
        out_slot: usize,
        t: usize,
        g64: &Tensor<f32>,
        norm: Option<(&Tensor<f16>, usize)>,
    ) -> Result<()> {
        let gp = dptr(g64);
        let i = if gp == dptr(&self.b.g64_side[0]) {
            1
        } else if gp == dptr(&self.b.g64_side[1]) {
            2
        } else {
            0
        };
        unsafe {
            super::simt::msg_gate2(
                ctx,
                self.simt_slots(),
                &gate.down,
                &gate.forget,
                &gate.gain,
                norm,
                g64,
                &self.b.gate_scr[i],
                h_slot,
                m_slot,
                out_slot,
                self.cfg.text.rms_norm_eps,
                t,
                pdl_on(),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn message_gate_simt(
        &self,
        ctx: &ExecutionContext,
        gate: &MessageGate,
        h_slot: usize,
        m_slot: usize,
        out_slot: usize,
        t: usize,
        g64: &Tensor<f32>,
        norm: Option<(&Tensor<f16>, usize)>,
    ) -> Result<()> {
        // The scratch of the stream that owns `g64`.
        let gp = dptr(g64);
        let i = if gp == dptr(&self.b.g64_side[0]) {
            1
        } else if gp == dptr(&self.b.g64_side[1]) {
            2
        } else {
            0
        };
        unsafe {
            super::simt::msg_gate(
                ctx,
                self.simt_slots(),
                &gate.down,
                &gate.forget,
                &gate.gain,
                norm,
                g64,
                &self.b.gate_scr[i],
                h_slot,
                m_slot,
                out_slot,
                self.cfg.text.rms_norm_eps,
                t,
                pdl_on(),
            )
        }
    }

    /// The first row of verify's conv history `conv` in `hist` (`[convs *
    /// HIST_ROWS, channels]` f32) for a fused SIMT kernel to write (0 = it
    /// does not: outside verify, or without `GROUT_INKLING_SIMT_VERIFY=hist`,
    /// when `conv_history` runs instead).
    fn hist_ptr(&self, verify: bool, hist: &Tensor<f32>, conv: usize, channels: usize) -> u64 {
        if verify && super::simt_verify::verify_mode().hist {
            dptr(hist) + (conv * HIST_ROWS * channels * 4) as u64
        } else {
            0
        }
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
        g64: &Tensor<f32>,
    ) -> Result<()> {
        let rank = super::config::GATE_RANK;
        if t <= super::simt::MSG_GATE_MAX_ROWS && super::simt::fuse().gate {
            return self.message_gate_simt(ctx, gate, h_slot, m_slot, out_slot, t, g64, None);
        }
        if row_path(t) && super::simt::gate2_on() {
            return self.message_gate_simt2(ctx, gate, h_slot, m_slot, out_slot, t, g64, None);
        }
        if !row_path(t) {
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
                .compile_options(occ2(t)).grid((t as u32, 1, 1))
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
                dptr(g64),
            )?;
        } else {
            // One rank row per CTA (64 CTAs) for decode, streaming 1024-wide
            // chunks; verify rows take 4 rank rows per CTA, so each CTA reads
            // its token's activations once for 4 outputs (8 rows: 11.7 ->
            // 8.0 us a call, about 0.36 ms of a 14.4 ms verify).
            let rb = match t {
                1 => 1usize,
                2..=4 if super::simt_verify::verify_mode().gate => gate_rb_small(),
                _ => 4,
            };
            let kc = 1024usize;
            unsafe {
                pdl!(msg_gate_down_rows(
                    g64,
                    &*self.b.st,
                    &*gate.down,
                    self.slot_row0(h_slot),
                    self.slot_row0(m_slot),
                    chunks(kc),
                    (ROW_CH / kc) as i32,
                    1.0 / HIDDEN as f32,
                    self.cfg.text.rms_norm_eps,
                )
                .generics(vec![rb.to_string(), kc.to_string()])
                ).grid((t as u32, (rank / rb) as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("msg_gate_down_rows"))?;
        }
        if !row_path(t) {
            unsafe {
                msg_gate_apply(
                    &*self.b.st3,
                    g64,
                    &*gate.forget,
                    &*gate.gain,
                    h_slot as i32,
                    m_slot as i32,
                    out_slot as i32,
                    hint_free(t),
                )
                .generics(vec![TOKEN_BLOCK.to_string(), msg_nsub(t).to_string()])
                .grid((t.div_ceil(TOKEN_BLOCK * msg_nsub(t)) as u32, NCH as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("msg_gate_apply"))?;
        } else if t > 1 && super::simt_verify::verify_mode().gate {
            // Verify: 4 tokens per CTA, so each CTA's gate weights load once
            // for all of them.
            const CW: usize = 32;
            const RT: usize = 4;
            unsafe {
                pdl!(msg_gate_apply_rows_n(
                    &*self.b.st,
                    g64,
                    &*gate.forget,
                    &*gate.gain,
                    self.slot_row0(h_slot),
                    self.slot_row0(m_slot),
                    self.slot_row0(out_slot),
                    t as i32,
                )
                .generics(vec![CW.to_string(), RT.to_string()])
                ).grid((t.div_ceil(RT) as u32, (HIDDEN / CW) as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("msg_gate_apply_rows_n"))?;
        } else {
            const CW: usize = 32;
            unsafe {
                pdl!(msg_gate_apply_rows(
                    &*self.b.st,
                    g64,
                    &*gate.forget,
                    &*gate.gain,
                    self.slot_row0(h_slot),
                    self.slot_row0(m_slot),
                    self.slot_row0(out_slot),
                )
                .generics(vec![CW.to_string()])
                ).grid((t as u32, (HIDDEN / CW) as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("msg_gate_apply_rows"))?;
        }
        Ok(())
    }

    /// Speculative verify: records conv history `hist_conv` (the conv index
    /// `ci * 2 + which`) of `hist` as `old` (the state before the chunk) plus
    /// the chunk's `t` inputs, so `conv_commit` can rebuild the state after
    /// any accepted prefix. The conv kernels still advance the ping-pong
    /// state into the other parity, but verify never flips the parity, so
    /// that write is scratch. No-op outside verify (`verify` is `None`).
    #[allow(clippy::too_many_arguments)]
    fn conv_history(
        &self,
        ctx: &ExecutionContext,
        old: &Tensor<f32>,
        src: &Tensor<f32>,
        src_row0: i32,
        channels: usize,
        t: usize,
        verify: Option<(&Tensor<f32>, usize)>,
    ) -> Result<()> {
        let Some((hist, hist_conv)) = verify else {
            return Ok(());
        };
        unsafe {
            pdl!(conv_history(
                hist,
                old,
                src,
                (hist_conv * HIST_ROWS) as i32,
                src_row0,
                t as i32,
            )
            ).grid(((channels / 128) as u32, 1, 1))
            .execute(ctx)
        }
        .map_err(kerr("conv_history"))?;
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
        let guess = super::simt::guess_mode() != super::simt::Guess::Off
            && super::simt::ptx().is_some()
            && ((t == 1 && !verify) || (verify && t <= super::simt::guess_verify_rows()));
        let (vi, next_l) = self.visit_index(l, pass);

        // Graph branches (decode graph capture, and verify graphs with
        // `GROUT_INKLING_SIMT_VERIFY=branch`): side-stream contexts.
        let side = if (t == 1 && !verify) || (verify && super::simt_verify::verify_mode().branch) {
            self.side_ctx.lock().unwrap_or_else(|e| e.into_inner()).clone()
        } else {
            None
        };
        let ev = |e: Result<(), cutile::cuda_core::DriverError>| {
            e.map_err(|e| anyhow!("branch event failed: {e:?}"))
        };
        let branch = side.as_ref().zip(self.branches.as_ref());

        // --- attention inputs: depth attention over block states (+ messages)
        if let (true, Some((sc, br))) = (messages, branch) {
            // The message depth attention reads only slots copied at the pass
            // start: on side 0, beside the attention-input depth attention.
            let j = l - tc.loop_config.core_start;
            ev(br.fork.record(&self.stream))?;
            ev(br.side[0].wait_event(&br.fork))?;
            self.depth_attn(&sc[0], &self.w.message_queries[j], 4, 1u32 << SLOT_PREV_BLOCK, SLOT_HPREV, SLOT_MSG, t)?;
            ev(br.join[0].record(&br.side[0]))?;
        }
        let (mut xq, mut xk, mut xv) = (h_slot, h_slot, h_slot);
        // mix_norm: with no message gate in between, the input norms run
        // inside the depth attention (one launch per query).
        let mut normed = false;
        // Loop visits with branches and `GROUT_INKLING_GATE_CHAIN` (default
        // on): gates 1 and 2 stay forked, so the k and v projections follow
        // them on their side streams (PDL-chained) instead of a join + fork.
        let mut sides_forked = false;
        if let Some(queries) = &lw.attn_queries {
            let nq = if sliding { 1 } else { 3 };
            if !messages && row_path(t) && super::simt::fuse().mix {
                let n = |q: usize| &*lw.input_norms[if sliding { 0 } else { q.min(lw.input_norms.len() - 1) }];
                unsafe {
                    super::simt::mix_norm(
                        ctx,
                        self.simt_slots(),
                        queries,
                        0,
                        nq,
                        block_mask,
                        h_slot,
                        SLOT_BAR,
                        Some([n(0), n(1), n(2)]),
                        tc.rms_norm_eps,
                        t,
                        pdl_on(),
                    )?;
                }
                normed = true;
            } else if !messages && row_path(t) && mix_norm_on() {
                for q in 0..nq {
                    let w = &lw.input_norms[if sliding { 0 } else { q }];
                    self.depth_attn_rows(ctx, queries, q, 1, block_mask, h_slot, SLOT_BAR, t, Some((w, q)))?;
                }
                normed = true;
            } else {
                self.depth_attn(ctx, queries, nq, block_mask, h_slot, SLOT_BAR, t)?;
            }
            if sliding {
                (xq, xk, xv) = (SLOT_BAR, SLOT_BAR, SLOT_BAR);
            } else {
                (xq, xk, xv) = (SLOT_BAR, SLOT_BAR + 1, SLOT_BAR + 2);
            }
        }
        if messages {
            let j = l - tc.loop_config.core_start;
            let prev_mask = 1u32 << SLOT_PREV_BLOCK;
            let gates = lw
                .message_gates
                .as_ref()
                .context("loop layer without message gates")?;
            let msg_attn = |c: &ExecutionContext| {
                self.depth_attn(c, &self.w.message_queries[j], 4, prev_mask, SLOT_HPREV, SLOT_MSG, t)
            };
            let norm_w = |i: usize| &lw.input_norms[if sliding { 0 } else { i }];
            if let Some((sc, br)) = branch {
                // The message depth attention (forked above) joins before the gates.
                ev(self.stream.wait_event(&br.join[0]))?;
                // Gates 1 and 2 (and their norms) on the side streams beside
                // gate 0, each with its own rank-64 scratch.
                ev(br.fork.record(&self.stream))?;
                let xs = [xq, xk, xv];
                for i in 0..2 {
                    ev(br.side[i].wait_event(&br.fork))?;
                    let g = &self.b.g64_side[i];
                    self.message_gate_normed(&sc[i], &gates[i + 1], xs[i + 1], SLOT_MSG + i + 1, SLOT_GATED + i + 1, t, g, norm_w(i + 1), i + 1)?;
                    ev(br.join[i].record(&br.side[i]))?;
                }
                self.message_gate_normed(ctx, &gates[0], xs[0], SLOT_MSG, SLOT_GATED, t, &self.b.g64, norm_w(0), 0)?;
                if gate_chain() {
                    sides_forked = true;
                } else {
                    for jn in &br.join {
                        ev(self.stream.wait_event(jn))?;
                    }
                }
                normed = true;
            } else {
                msg_attn(ctx)?;
                // Each gate with its input norm, as the branched path does
                // (the same kernels, so eager and captured steps keep the
                // same bits with the two-launch SIMT gate).
                for (i, x) in [xq, xk, xv].into_iter().enumerate() {
                    self.message_gate_normed(ctx, &gates[i], x, SLOT_MSG + i, SLOT_GATED + i, t, &self.b.g64, norm_w(i), i)?;
                }
                normed = true;
            }
            (xq, xk, xv) = (SLOT_GATED, SLOT_GATED + 1, SLOT_GATED + 2);
        }

        // --- input norms -> f16 GEMM inputs (row blocks 0/1/2 of xin)
        let shared_kv_input = xk == xq && xv == xq;
        if normed {
        } else if sliding {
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

        // --- projections, q post-processing, key/value short convs -> KV cache
        let a = &lw.attn;
        debug_assert_eq!(a.q_side.rows, Q_SIDE_ROWS);
        let (ks, vs) = if a.dynamic_conv {
            (&self.b.ks_dynamic, &self.b.vs_dynamic)
        } else {
            (&self.b.ks_static, &self.b.vs_static)
        };
        debug_assert_eq!(ks.shape()[1] as usize, a.kv_rows);
        let log_scale = if sliding { 0i32 } else { 1i32 };
        let inv_n_floor = 1.0 / tc.log_scaling_n_floor;
        let q_post_rel = |c: &ExecutionContext| -> Result<()> {
            if !row_path(t) {
                let bt = TOKEN_BLOCK;
                unsafe {
                    pdl!(q_post_tb(
                        &*self.b.q16,
                        &*self.b.qs,
                        &*a.q_scale,
                        &*self.b.pos,
                        log_scale,
                        tc.qk_l2_clip_threshold,
                        tc.log_scaling_alpha,
                        inv_n_floor,
                    )
                    .generics(vec![bt.to_string()])
                    ).grid((t.div_ceil(bt) as u32, NUM_HEADS as u32, 1))
                    .execute(c)
                }
                .map_err(kerr("q_post_tb"))?;
            } else {
            unsafe {
                pdl!(q_post(
                    &*self.b.q16,
                    &*self.b.qs,
                    &*a.q_scale,
                    &*self.b.pos,
                    log_scale,
                    tc.qk_l2_clip_threshold,
                    tc.log_scaling_alpha,
                    inv_n_floor,
                )
                ).grid((t as u32, NUM_HEADS as u32, 1))
                .execute(c)
            }
            .map_err(kerr("q_post"))?;
            }
            unsafe {
                pdl!(rel_table(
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
                .generics(vec![TOKEN_BLOCK.to_string()])
                ).grid((t.div_ceil(TOKEN_BLOCK) as u32, NUM_HEADS as u32, 1))
                .execute(c)
            }
            .map_err(kerr("rel_table"))?;
            Ok(())
        };
        let dynamic = a.dynamic_conv;
        let inv_div = if dynamic {
            1.0 / ((2 * CONV_K + 1) as f32).sqrt()
        } else {
            1.0 / ((CONV_K + 1) as f32).sqrt()
        };
        let (kc, vc) = (&self.kv[ci].0, &self.kv[ci].1);
        let k8 = &self.kv8[ci];
        let q8 = k8.on as i32;
        // Position p lives at row p % ring of a sliding layer's ring; global
        // caches never wrap.
        let (ring_rows, ring_tiles) = match self.sliding_ring {
            Some(r) if sliding => (r as i32, (r / ATTN_BN) as i32),
            _ => (NO_RING, NO_RING),
        };
        let cs = &self.conv[ci];
        // The key (`is_key == 1`) or value conv into the cache.
        let kv_conv = |c: &ExecutionContext, is_key: i32| -> Result<()> {
            let (src, state, wl, cache, cache8, scale8) = if is_key == 1 {
                (ks, &cs.k, &a.k_conv, kc, &k8.k, &k8.ks)
            } else {
                (vs, &cs.v, &a.v_conv, vc, &k8.v, &k8.vs)
            };
            if !row_path(t) {
                let bt = TOKEN_BLOCK;
                unsafe {
                    pdl!(kv_conv_cache_tb(
                        &**cache,
                        &**src,
                        &*state[par],
                        &**wl,
                        dynamic as i32,
                        (KV_DIM / CONV_K) as i32,
                        inv_div,
                        is_key,
                        tc.qk_l2_clip_threshold,
                        tc.rms_norm_eps,
                        &*self.b.pos,
                        &*state[1 - par],
                        hint_free(t),
                        ring_rows,
                        &**cache8,
                        &**scale8,
                        q8,
                        src.shape()[1] as i32,
                        state[par].shape()[1] as i32,
                        cache.shape()[1] as i32,
                        cache8.shape()[1] as i32,
                    )
                    .generics(vec![bt.to_string()])
                    ).grid((t.div_ceil(bt) as u32, NUM_KV_HEADS as u32, 1))
                    .execute(c)
                }
                .map_err(kerr("kv_conv_cache_tb"))?;
                let hist = verify.then(|| (&*self.b.hist_kv, ci * 2 + (1 - is_key as usize)));
                return self.conv_history(c, &state[par], src, 0, KV_DIM, t, hist);
            }
            unsafe {
                pdl!(kv_conv_cache(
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
                    &*state[1 - par],
                    hint_free(t),
                    ring_rows,
                    &**cache8,
                    &**scale8,
                    q8,
                )
                ).grid((t as u32, NUM_KV_HEADS as u32, 1))
                .execute(c)
            }
            .map_err(kerr("kv_conv_cache"))?;
            let hist = verify.then(|| (&*self.b.hist_kv, ci * 2 + (1 - is_key as usize)));
            self.conv_history(c, &state[par], src, 0, KV_DIM, t, hist)
        };
        // GROUT_INKLING_FUSE=prep: q post + relative bias + both k/v convs
        // in one SIMT launch after the three projections.
        let fuse_prep = row_path(t) && super::simt::fuse().prep;
        let prep = |c: &ExecutionContext| -> Result<()> {
            let kv = |is_key: bool| {
                let (src, state, wl, cache, codes, scales) = if is_key {
                    (ks, &cs.k, &a.k_conv, kc, &k8.k, &k8.ks)
                } else {
                    (vs, &cs.v, &a.v_conv, vc, &k8.v, &k8.vs)
                };
                super::simt::PrepKv {
                    src: &**src,
                    wl: &**wl,
                    old: &*state[par],
                    new: &*state[1 - par],
                    cache: &**cache,
                    codes: &**codes,
                    scales: &**scales,
                    hist: self.hist_ptr(verify, &self.b.hist_kv, ci * 2 + (!is_key) as usize, KV_DIM),
                }
            };
            unsafe {
                super::simt::prepare(
                    c,
                    &self.b.qs,
                    &a.q_scale,
                    &a.rel_scale,
                    &a.rel_proj,
                    &self.b.q16,
                    &self.b.rel,
                    &self.b.pos,
                    kv(true),
                    kv(false),
                    super::simt::PrepArgs {
                        dynamic,
                        q8: k8.on,
                        ring: ring_rows as u32,
                        log_scale: log_scale == 1,
                        inv_div,
                        eps: tc.rms_norm_eps,
                        qk_thr: tc.qk_l2_clip_threshold,
                        rel_thr: tc.rel_l2_clip_threshold,
                        alpha: tc.log_scaling_alpha,
                        inv_n_floor,
                    },
                    t,
                    pdl_on(),
                )?;
            }
            for (state, src, which) in [(&cs.k, ks, 0usize), (&cs.v, vs, 1)] {
                let folded = self.hist_ptr(verify, &self.b.hist_kv, 0, KV_DIM) != 0;
                let hist = (verify && !folded).then(|| (&*self.b.hist_kv, ci * 2 + which));
                self.conv_history(c, &state[par], src, 0, KV_DIM, t, hist)?;
            }
            Ok(())
        };
        if let Some((sc, br)) = branch {
            // Graph branches: the key and value chains run on side streams
            // beside the query chain, joined before the attention.
            if !sides_forked {
                ev(br.fork.record(&self.stream))?;
            }
            for (i, (w, blk, out)) in [(&a.k_side, k_block, ks), (&a.v_side, v_block, vs)]
                .into_iter()
                .enumerate()
            {
                if !sides_forked {
                    ev(br.side[i].wait_event(&br.fork))?;
                }
                self.dense(&sc[i], w, &self.b.xin, blk * self.t_max, t, out, 0, verify)?;
                if !fuse_prep {
                    kv_conv(&sc[i], 1 - i as i32)?;
                }
                ev(br.join[i].record(&br.side[i]))?;
            }
            self.dense(ctx, &a.q_side, &self.b.xin, 0, t, &self.b.qs, 0, verify)?;
            if guess && super::simt::guess_at() == 0 {
                self.prefetch_guess(ctx, &lw.experts, vi, t)?;
            }
            if !fuse_prep {
                q_post_rel(ctx)?;
            }
            for j in &br.join {
                ev(self.stream.wait_event(j))?;
            }
            if fuse_prep {
                prep(ctx)?;
            }
        } else {
            self.dense(ctx, &a.q_side, &self.b.xin, 0, t, &self.b.qs, 0, verify)?;
            self.dense(ctx, &a.k_side, &self.b.xin, k_block * self.t_max, t, ks, 0, verify)?;
            self.dense(ctx, &a.v_side, &self.b.xin, v_block * self.t_max, t, vs, 0, verify)?;
            if guess && super::simt::guess_at() == 0 {
                self.prefetch_guess(ctx, &lw.experts, vi, t)?;
            }
            if fuse_prep {
                prep(ctx)?;
            } else {
                q_post_rel(ctx)?;
                kv_conv(ctx, 1)?;
                kv_conv(ctx, 0)?;
            }
        }

        // --- attention (+ sinks, relative bias, output gate) and o_proj
        let window = if sliding {
            tc.sliding_window_size as i32
        } else {
            0
        };
        let group = (NUM_HEADS / NUM_KV_HEADS) as i32;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        if !sliding && !verify && k8.on {
            self.attn_dump_visit(ci, t)?;
        }
        // Block-sparse decode: refresh the key summaries of the blocks this
        // call wrote (prefill chunks too).
        if let (false, Some(sum), Some(sp)) = (sliding, &k8.sum, &self.sparse) {
            unsafe {
                super::simt_attn::ksum_update(
                    ctx,
                    dptr(&**sum),
                    dptr(&*k8.k),
                    dptr(&*k8.ks),
                    k8.k.shape()[1] as usize,
                    sp.nblk_cap,
                    dptr(&*self.b.pos),
                    t,
                    NUM_KV_HEADS,
                    pdl_on(),
                )
            }?;
        }
        // Verify (captured in graphs, at any position) always runs split-K.
        // Short chunks on an int8 global cache: the decode / verify
        // flash-decode kernel over the int8 codes (16-row tiles of `t *
        // group` rows), not the dequantize-then-tensor-core prefill path.
        let simt_short = !verify
            && !sliding
            && k8.on
            && super::simt_attn::attn_mode().i8
            && t >= prefill_attn_min_tokens()
            && t <= self.short_parts.as_ref().map_or(0, |p| p.bm / group as usize)
            && self.pos >= SHORT_ATTN_MIN_POS;
        if t >= prefill_attn_min_tokens() && !verify && !simt_short {
            // An int8 cache is read in segments of `seg.tiles` key tiles,
            // each first dequantized into f16 scratch (so every key is
            // dequantized once, not once per query-block CTA); f16 caches in
            // one pass. Prefill chunks run eagerly, so `self.pos` is this
            // chunk's first position.
            let seg = &self.kv_seg;
            let seg_tiles = seg.tiles;
            let nqb = t.div_ceil(PREFILL_ATTN_BM);
            // Global layers: the far key tiles (all visible, past the
            // relative-bias extent) in mask-free kernels first, split along
            // keys (`far_split`) or chained through each segment.
            let far_tiles = if sliding { 0 } else { far_end_tiles(self.pos + (nqb - 1) * PREFILL_ATTN_BM) };
            let near_lo = if sliding { 0 } else { far_end_tiles(self.pos) };
            let segments: Vec<(usize, usize)> = if k8.on {
                let tiles = (self.pos + t - 1) / PREFILL_ATTN_BN + 1;
                (0..tiles).step_by(seg_tiles).map(|s0| (s0, (s0 + seg_tiles).min(tiles))).collect()
            } else {
                vec![(0, 1 << 23)]
            };
            // The running state lives in one of two buffer sets (`cur`):
            // `attention_far_merge` reads one and writes the other. Far
            // splits fill partial-state slots, merged into the running
            // state only when the slots run out or a near kernel needs it
            // (fewer launches per segment, which short appends at depth
            // are bound by).
            let mut started = false;
            let mut cur = 0usize;
            let mut slots = 0usize;
            let max_slots = seg.part_rows / (nqb * PREFILL_ATTN_BM);
            let flush = |slots: &mut usize, cur: &mut usize, started: &mut bool| -> Result<()> {
                if *slots == 0 {
                    return Ok(());
                }
                let (i, o) = (&seg.st[*cur], &seg.st[1 - *cur]);
                unsafe {
                    attention_far_merge(
                        &*seg.part_m,
                        &*seg.part_l,
                        &*seg.part_acc,
                        hint_free(*slots),
                        hint_free(nqb),
                        &*i.0,
                        &*i.1,
                        &*i.2,
                        &*o.0,
                        &*o.1,
                        &*o.2,
                        (!*started) as i32,
                    )
                    .generics(vec![PREFILL_ATTN_BM.to_string(), merge_cw().to_string()])
                    .grid((nqb as u32, NUM_HEADS as u32, (HEAD_DIM / merge_cw()) as u32))
                    .execute(ctx)
                }
                .map_err(kerr("attention_far_merge"))?;
                *cur = 1 - *cur;
                *started = true;
                *slots = 0;
                Ok(())
            };
            // `GROUT_INKLING_FAR_I8`: every far tile of every query block
            // in one cuda-oxide launch straight from the int8 cache (no
            // dequantize pass); the segments below then only run the near
            // part.
            let far_i8 = k8.on
                && seg.far_split
                && far_tiles > 0
                && super::simt_far::far_mode() != super::simt_far::FarMode::Off;
            if far_i8 {
                let z = match seg.force_splits {
                    Some(z) => z.clamp(1, max_slots),
                    None => super::simt_far::splits(t, NUM_KV_HEADS, far_tiles, (seg.far_slots / 2).max(1), max_slots),
                };
                let per = far_tiles.div_ceil(z);
                let z = far_tiles.div_ceil(per);
                let a = super::simt_far::FarI8 {
                    part_acc: dptr(&*seg.part_acc),
                    part_m: dptr(&*seg.part_m),
                    part_l: dptr(&*seg.part_l),
                    q: dptr(&*self.b.q16),
                    k8: dptr(&*k8.k),
                    ks: dptr(&*k8.ks),
                    v8: dptr(&*k8.v),
                    vs: dptr(&*k8.vs),
                    rows_cap: k8.k.shape()[1] as usize,
                    pos: dptr(&*self.b.pos),
                    t_len: t,
                    num_heads: NUM_HEADS,
                    kv_heads: NUM_KV_HEADS,
                    rel_extent: REL_EXTENT,
                    scale,
                    nqb,
                    split_tiles: per,
                    splits: z,
                    slot0: 0,
                    hacc: super::simt_far::far_mode() == super::simt_far::FarMode::Qk8Hacc,
                };
                unsafe { super::simt_far::attn_far_i8(ctx, &a, pdl_on()) }?;
                slots = z;
            }
            for (i, &(s0, s1)) in segments.iter().enumerate() {
                let last = i + 1 == segments.len();
                let far = s0 < far_tiles && !far_i8;
                let near = s1 > near_lo || last;
                if !far && !near {
                    continue;
                }
                let (kd, vd, off) = if k8.on {
                    unsafe {
                        kv_dequant_kv(&*seg.k, &*seg.v, &*k8.k, &*k8.ks, &*k8.v, &*k8.vs, hint_free(s0))
                            .generics(vec![PREFILL_ATTN_BN.to_string()])
                            .grid((NUM_KV_HEADS as u32, (s1 - s0) as u32, 1))
                            .execute(ctx)
                    }
                    .map_err(kerr("kv_dequant_kv"))?;
                    (&seg.k, &seg.v, s0)
                } else {
                    (kc, vc, 0)
                };
                if far && seg.far_split {
                    let span = far_tiles.min(s1) - s0;
                    let z = match seg.force_splits {
                        Some(z) => z.clamp(1, max_slots),
                        None => far_splits(nqb, span, seg.far_slots, max_slots),
                    };
                    let per = span.div_ceil(z);
                    let z = span.div_ceil(per);
                    if slots + z > max_slots {
                        flush(&mut slots, &mut cur, &mut started)?;
                    }
                    unsafe {
                        attention_prefill_far_split(
                            &*self.b.q16,
                            &**kd,
                            &**vd,
                            &*self.b.pos,
                            group,
                            REL_EXTENT as i32,
                            scale,
                            hint_free(off),
                            hint_free(s0),
                            hint_free(s1),
                            hint_free(per),
                            hint_free(slots),
                            hint_free(nqb),
                            &*seg.part_m,
                            &*seg.part_l,
                            &*seg.part_acc,
                        )
                        .generics(vec![PREFILL_ATTN_BM.to_string(), PREFILL_ATTN_BN.to_string()])
                        .grid((nqb as u32, NUM_HEADS as u32, z as u32))
                        .execute(ctx)
                    }
                    .map_err(kerr("attention_prefill_far_split"))?;
                    slots += z;
                } else if far {
                    let st = &seg.st[cur];
                    unsafe {
                        attention_prefill_far(
                            &*self.b.q16,
                            &**kd,
                            &**vd,
                            &*self.b.pos,
                            group,
                            REL_EXTENT as i32,
                            scale,
                            hint_free(off),
                            hint_free(s0),
                            hint_free(s1),
                            &*st.0,
                            &*st.1,
                            &*st.2,
                            (!started) as i32,
                        )
                        .generics(vec![PREFILL_ATTN_BM.to_string(), PREFILL_ATTN_BN.to_string()])
                        .grid((nqb as u32, NUM_HEADS as u32, 1))
                        .execute(ctx)
                    }
                    .map_err(kerr("attention_prefill_far"))?;
                    started = true;
                }
                if near {
                    flush(&mut slots, &mut cur, &mut started)?;
                }
                if !near {
                    continue;
                }
                unsafe {
                    attention_prefill(
                        &*self.b.attn16,
                        &*self.b.q16,
                        &**kd,
                        &**vd,
                        &*self.b.rel,
                        &*self.b.qs,
                        &*self.b.pos,
                        hint_free(t),
                        window,
                        group,
                        NUM_HEADS as i32,
                        REL_EXTENT as i32,
                        (QS_GATE / HEAD_DIM) as i32,
                        QS_SINK as i32,
                        scale,
                        ring_tiles,
                        hint_free(off),
                        hint_free(s0),
                        hint_free(s1),
                        &*seg.st[cur].0,
                        &*seg.st[cur].1,
                        &*seg.st[cur].2,
                        (!started) as i32,
                        last as i32,
                        (!sliding) as i32,
                    )
                    .generics(vec![
                        PREFILL_ATTN_BM.to_string(),
                        PREFILL_ATTN_BN.to_string(),
                    ])
                    .grid((nqb as u32, NUM_HEADS as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("attention_prefill"))?;
                started = true;
            }
        } else {
            // Two 16-row tiles (6..=10 verify rows) of an int8 global cache:
            // one CTA per key block reads it for both (`attn_decode_i8_mt`;
            // three tiles, 16 rows, measured slower: 256-thread CTAs at 236
            // registers run one per SM).
            let (mtc, mt_splits) = super::simt_attn::mt_cfg();
            let use_mt = !sliding
                && k8.on
                && mtc > 1
                && (t * group as usize).div_ceil(16) == mtc
                && self.sparse.is_none()
                && super::simt_attn::attn_mode().i8;
            let splits = if sliding {
                self.attn_splits.sliding
            } else if use_mt {
                mt_splits
            } else {
                self.attn_splits.global
            };
            let parts = if simt_short {
                self.short_parts.as_ref().context("no short-chunk attention partials")?
            } else {
                self.b
                    .attn_parts
                    .iter()
                    .find(|p| p.bm >= t * group as usize)
                    .context("no grouped-attention row tile fits the chunk")?
            };
            let am = super::simt_attn::attn_mode();
            let simt_i8 = !sliding && k8.on && am.i8;
            let simt_f16 = (sliding || !k8.on) && am.f16;
            if simt_i8 || simt_f16 {
                // The cuda-oxide flash-decode kernels.
                let (kp, vp) = if simt_i8 { (dptr(&*k8.k), dptr(&*k8.v)) } else { (dptr(&**kc), dptr(&**vc)) };
                let rows_cap = if simt_i8 { k8.k.shape()[1] } else { kc.shape()[1] } as usize;
                let mut list = (0u64, 0u64, 0usize);
                // Block-sparse selection is for decode / verify only.
                if let (true, Some(sum), Some(sp)) = (simt_i8 && !simt_short, &k8.sum, &self.sparse) {
                    unsafe {
                        super::simt_attn::sparse_plan(
                            ctx,
                            sp.cfg,
                            dptr(&*sp.score),
                            dptr(&*sp.list),
                            dptr(&*sp.cnt),
                            sp.list.shape()[1] as usize,
                            dptr(&**sum),
                            sp.nblk_cap,
                            dptr(&*self.b.q16),
                            dptr(&*self.b.pos),
                            t,
                            group as usize,
                            NUM_HEADS,
                            NUM_KV_HEADS,
                            pdl_on(),
                        )
                    }?;
                    list = (dptr(&*sp.list), dptr(&*sp.cnt), sp.list.shape()[1] as usize);
                }
                let a = super::simt_attn::AttnI8 {
                    list: list.0,
                    cnt: list.1,
                    list_cap: list.2,
                    part_acc: dptr(&*parts.acc),
                    part_m: dptr(&*parts.m),
                    part_l: dptr(&*parts.l),
                    bmp: parts.bm,
                    q: dptr(&*self.b.q16),
                    k8: kp,
                    ks: dptr(&*k8.ks),
                    v8: vp,
                    vs: dptr(&*k8.vs),
                    rows_cap,
                    ring_rows: if ring_tiles == NO_RING { usize::MAX } else { ring_tiles as usize * ATTN_BN },
                    window: window as usize,
                    rel: dptr(&*self.b.rel),
                    pos: dptr(&*self.b.pos),
                    t_len: t,
                    group: group as usize,
                    num_heads: NUM_HEADS,
                    kv_heads: NUM_KV_HEADS,
                    rel_extent: REL_EXTENT,
                    min_tiles: self.attn_splits.min_tiles,
                    scale,
                    splits,
                    kend_off: 0,
                };
                if use_mt {
                    unsafe { super::simt_attn::attn_decode_i8_mt(ctx, &a, mtc, pdl_on()) }?;
                } else if simt_i8 {
                    unsafe { super::simt_attn::attn_decode_i8(ctx, &a, pdl_on()) }?;
                } else {
                    unsafe { super::simt_attn::attn_decode_f16(ctx, &a, pdl_on()) }?;
                }
            } else {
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
                    hint_free(t),
                    window,
                    group,
                    NUM_HEADS as i32,
                    REL_EXTENT as i32,
                    self.attn_splits.min_tiles as i32,
                    scale,
                    ring_tiles,
                    &*k8.k,
                    &*k8.ks,
                    &*k8.v,
                    &*k8.vs,
                    q8,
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
            }
            unsafe {
                pdl!(attention_merge_grouped(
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
                ).grid((t as u32, NUM_HEADS as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("attention_merge_grouped"))?;
        }
        if guess && super::simt::guess_at() == 1 {
            self.prefetch_guess(ctx, &lw.experts, vi, t)?;
        }
        self.dense(ctx, &a.o_proj, &self.b.attn16, 0, t, &self.b.st, SLOT_TMP * self.t_max, verify)?;
        if guess && super::simt::guess_at() == 2 {
            self.prefetch_guess(ctx, &lw.experts, vi, t)?;
        }

        // --- post-attention conv; boundary layers stash their input as a block
        let fuse_post = row_path(t) && super::simt::fuse().post;
        let mut mask = block_mask;
        let mut m_slot = SLOT_BAR;
        if fuse_post {
            // One whole-row SIMT kernel: conv + residual (or the boundary
            // block copy), the MLP depth attention, and its norm when no
            // message gate follows.
            let bslot = boundary.then(|| l / tc.n_layers_per_attn_res_block);
            if let Some(b) = bslot {
                mask |= 1 << b;
            }
            let hist = self.hist_ptr(verify, &self.b.hist_hid, ci * 2, HIDDEN);
            unsafe {
                super::simt::post_attn(
                    ctx,
                    self.simt_slots(),
                    &lw.mlp_query,
                    (!messages).then_some(&*lw.post_attn_norm),
                    &lw.post_attn_conv,
                    &cs.attn[par],
                    &cs.attn[1 - par],
                    mask,
                    bslot,
                    h_slot,
                    SLOT_TMP,
                    SLOT_RESID,
                    SLOT_BAR,
                    1.0 / ((CONV_K + 1) as f32).sqrt(),
                    tc.rms_norm_eps,
                    hist,
                    t,
                    pdl_on(),
                )?;
            }
            self.conv_history(
                ctx,
                &cs.attn[par],
                &self.b.st,
                self.slot_row0(SLOT_TMP),
                HIDDEN,
                t,
                (verify && hist == 0).then(|| (&*self.b.hist_hid, ci * 2)),
            )?;
            if messages {
                let gates = lw
                    .message_gates
                    .as_ref()
                    .context("loop layer without message gates")?;
                m_slot = SLOT_GATED + 3;
                self.message_gate_normed(ctx, &gates[3], SLOT_BAR, SLOT_MSG + 3, m_slot, t, &self.b.g64, &lw.post_attn_norm, 0)?;
            }
        } else {
            let resid = if boundary { -1 } else { self.slot_row0(h_slot) };
            unsafe {
                pdl!(hidden_conv(
                    &*self.b.st,
                    &*self.b.st,
                    &*cs.attn[par],
                    &*lw.post_attn_conv,
                    self.slot_row0(SLOT_TMP),
                    resid,
                    self.slot_row0(SLOT_RESID),
                    1.0 / ((CONV_K + 1) as f32).sqrt(),
                    &*cs.attn[1 - par],
                    hint_free(t),
                )
                ).grid((t as u32, NCH as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("hidden_conv"))?;
            self.conv_history(
                ctx,
                &cs.attn[par],
                &self.b.st,
                self.slot_row0(SLOT_TMP),
                HIDDEN,
                t,
                verify.then(|| (&*self.b.hist_hid, ci * 2)),
            )?;

            if boundary {
                let slot = l / tc.n_layers_per_attn_res_block;
                self.copy_slot(slot, h_slot, t)?;
                mask |= 1 << slot;
            }

            // --- MLP input: depth attention (+ message gate) -> norm
            let mlp_simt = !messages && row_path(t) && super::simt::fuse().mix;
            let mlp_fused = mlp_simt || (!messages && row_path(t) && mix_norm_on());
            if mlp_simt {
                unsafe {
                    super::simt::mix_norm(
                        ctx,
                        self.simt_slots(),
                        &lw.mlp_query,
                        0,
                        1,
                        mask,
                        SLOT_RESID,
                        SLOT_BAR,
                        Some([&*lw.post_attn_norm; 3]),
                        tc.rms_norm_eps,
                        t,
                        pdl_on(),
                    )?;
                }
            } else if mlp_fused {
                self.depth_attn_rows(ctx, &lw.mlp_query, 0, 1, mask, SLOT_RESID, SLOT_BAR, t, Some((&lw.post_attn_norm, 0)))?;
            } else {
                self.depth_attn(ctx, &lw.mlp_query, 1, mask, SLOT_RESID, SLOT_BAR, t)?;
            }
            if messages {
                let gates = lw
                    .message_gates
                    .as_ref()
                    .context("loop layer without message gates")?;
                self.message_gate(ctx, &gates[3], SLOT_BAR, SLOT_MSG + 3, SLOT_GATED + 3, t, &self.b.g64)?;
                m_slot = SLOT_GATED + 3;
            }
            if !mlp_fused {
                self.rms_norm(ctx, m_slot, &lw.post_attn_norm, 0, t)?;
            }
        }

        // --- router + experts
        if let (true, Some(nl)) = (guess && vi + 1 < GUESS_VISITS, next_l) {
            let nw = &self.w.layers[nl];
            unsafe {
                super::simt::router2(
                    ctx,
                    &self.b.topk_idx,
                    &self.b.topk_w,
                    &self.b.router_logits,
                    &lw.router,
                    &lw.router_bias,
                    &self.b.route_cnt,
                    dptr(&*self.b.guess_idx) + ((vi + 1) * VERIFY_ROWS * TOP_K * 4) as u64,
                    &self.b.guess_w,
                    &self.b.guess_logits,
                    &nw.router,
                    &nw.router_bias,
                    &self.b.guess_cnt,
                    &self.b.xin,
                    tc.route_scale,
                    t,
                    pdl_on(),
                )?;
            }
        } else if (row_path(t) && super::simt::fuse().route) || (verify && super::simt_verify::verify_mode().route) {
            unsafe {
                super::simt::router(
                    ctx,
                    &self.b.topk_idx,
                    &self.b.topk_w,
                    &self.b.router_logits,
                    &lw.router,
                    &lw.router_bias,
                    &self.b.xin,
                    &self.b.route_cnt,
                    tc.route_scale,
                    t,
                    pdl_on(),
                )?;
            }
        } else {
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
        if super::simt::simt_mode() == 2 {
            unsafe {
                super::simt::route_topk_warp(
                    ctx,
                    &self.b.topk_idx,
                    &self.b.topk_w,
                    &self.b.router_logits,
                    &lw.router_bias,
                    tc.route_scale,
                    t,
                )?;
            }
        } else if super::simt::simt_mode() == 1 {
            let opts = super::simt::with_tilelib()?;
            unsafe {
                super::simt::simt_kernels::route_topk_simt(
                    &*self.b.topk_idx,
                    &*self.b.topk_w,
                    &*self.b.router_logits,
                    &*lw.router_bias,
                    tc.route_scale,
                )
                .grid((t as u32, 1, 1))
                .compile_options(opts)
                .execute(ctx)
            }
            .map_err(kerr("route_topk_simt"))?;
        } else {
            unsafe {
                pdl!(route_topk(
                    &*self.b.topk_idx,
                    &*self.b.topk_w,
                    &*self.b.router_logits,
                    &*lw.router_bias,
                    tc.route_scale,
                ))
                .grid((t as u32, 1, 1))
                .execute(ctx)
            }
            .map_err(kerr("route_topk"))?;
        }
        }
        let n_assign = t * TOP_K;
        // The routed experts' down weights into L2 on the prefetch stream:
        // they stream while the gate/up GEMV reads the guessed experts from
        // L2 (`GROUT_INKLING_PF_DOWN`). Decode only: on 2-4 verify rows (the
        // dedup GEMVs) it cost 0.1 ms a round.
        if guess && t == 1 && super::simt::pf_down() {
            if let ExpertWeights::Nvfp4 { w2, s2, .. } = &lw.experts {
                let (h, i) = (HIDDEN as u64, INTERMEDIATE as u64);
                let ranges = [(dptr(&**w2), h * i / 2), (dptr(&**s2), h * i / 16), (0, 0), (0, 0)];
                self.prefetch_ranges(dptr(&*self.b.topk_idx), TOP_K, TOP_K, ranges)?;
            }
        }
        // Verify runs decode's per-assignment GEMVs, so verify logits track
        // decode's. (The block-scaled prefill kernels pad each expert's one or
        // two verify assignments to a full tile: ~25 vs ~19 ms per speculative
        // round on an RTX 5090.)
        let grouped = !verify && t >= GROUPED_MOE_MIN_TOKENS;
        let pos = if grouped {
            self.experts_grouped(ctx, &lw.experts, t)?;
            &self.b.moe.pos
        } else if verify && moe_dedup() && self.experts_dedup(ctx, &lw.experts, t)? {
            &self.b.dedup_pos2
        } else {
            self.experts(ctx, &lw.experts, n_assign)?;
            &self.b.order2
        };
        if row_path(t) && super::simt::fuse().finish {
            let hist = self.hist_ptr(verify, &self.b.hist_hid, ci * 2 + 1, HIDDEN);
            unsafe {
                super::simt::moe_finish(
                    ctx,
                    self.simt_slots(),
                    &self.b.expert_out,
                    &self.b.topk_w,
                    pos,
                    &lw.post_mlp_conv,
                    &cs.mlp[par],
                    &cs.mlp[1 - par],
                    SLOT_TMP,
                    SLOT_RESID,
                    out_slot,
                    1.0 / ((CONV_K + 1) as f32).sqrt(),
                    hist,
                    t,
                    pdl_on(),
                )?;
            }
            self.conv_history(
                ctx,
                &cs.mlp[par],
                &self.b.st,
                self.slot_row0(SLOT_TMP),
                HIDDEN,
                t,
                (verify && hist == 0).then(|| (&*self.b.hist_hid, ci * 2 + 1)),
            )?;
        } else {
            unsafe {
                pdl!(moe_combine(
                    &*self.b.st,
                    &*self.b.expert_out,
                    &*self.b.topk_w,
                    &**pos,
                    self.slot_row0(SLOT_TMP),
                    HIDDEN as i32,
                )
                ).compile_options(occ2(t)).grid((t as u32, NCH as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("moe_combine"))?;

            // --- post-MLP conv + residual
            unsafe {
                pdl!(hidden_conv(
                    &*self.b.st,
                    &*self.b.st,
                    &*cs.mlp[par],
                    &*lw.post_mlp_conv,
                    self.slot_row0(SLOT_TMP),
                    self.slot_row0(SLOT_RESID),
                    self.slot_row0(out_slot),
                    1.0 / ((CONV_K + 1) as f32).sqrt(),
                    &*cs.mlp[1 - par],
                    hint_free(t),
                )
                ).grid((t as u32, NCH as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("hidden_conv"))?;
            self.conv_history(
                ctx,
                &cs.mlp[par],
                &self.b.st,
                self.slot_row0(SLOT_TMP),
                HIDDEN,
                t,
                verify.then(|| (&*self.b.hist_hid, ci * 2 + 1)),
            )?;
        }
        Ok(mask)
    }

    /// Prefill experts on the block-scaled tensor cores. The expert plan is
    /// built on the device (no host round trip): assignments are ranked per
    /// expert, laid out in padded `tg`-row tiles, quantized once per
    /// assignment, multiplied, and scattered back to `expert_out`.
    fn experts_grouped(&self, ctx: &ExecutionContext, ex: &ExpertWeights, t: usize) -> Result<()> {
        let tc = &self.cfg.text;
        let mp = &self.b.moe;
        let tg = MOE_TG;
        let max_tiles = moe_max_tiles(t * TOP_K, tg);
        let (br, bk) = (MOE_BR, MOE_BK);
        let up_rows = 2 * INTERMEDIATE / br;
        let down_rows = HIDDEN / br;
        unsafe {
            cutile::cuda_core::memset_d8_async(dptr(&mp.counts), 0, NUM_EXPERTS * 4, &self.stream)
                .map_err(|e| anyhow!("memset failed: {e:?}"))?;
            moe_count(&*mp.rank, &*mp.counts, &*self.b.topk_idx)
                .grid((t as u32, 1, 1))
                .execute(ctx)
        }
        .map_err(kerr("moe_count"))?;
        unsafe {
            moe_plan(&*mp.plan, &*mp.counts)
                .generics(vec![tg.to_string()])
                .grid((1, 1, 1))
                .execute(ctx)
        }
        .map_err(kerr("moe_plan"))?;
        // Quantizers: 16 chunks of 128 columns per step.
        // Chunks per quantizer step; a step overhanging the row is zero-padded
        // on load and masked on store.
        let (nb_h, nb_i) = (16, 16);
        let q4 = |n: usize| vec![tg.to_string(), n.to_string(), (8 * n).to_string()];
        let q8 = |n: usize| vec![tg.to_string(), n.to_string(), (4 * n).to_string()];
        let (ch_h, ch_i) = ((HIDDEN / 128) as i32, (INTERMEDIATE / 128) as i32);
        match ex {
            ExpertWeights::Nvfp4 {
                w13,
                s13,
                g13,
                w2,
                s2,
                g2,
            } => {
                let (u, d) = (&mp.fp4_up, &mp.fp4_down);
                unsafe {
                    moe_pack_fp4(
                        &*u.a1_3, &*u.s1_3, &*u.a2_3, &*u.s2_3, &*u.gs, &*mp.pos, &*mp.xin3,
                        &*self.b.topk_idx, &*mp.rank, &*mp.plan, ch_h,
                    )
                    .generics(q4(nb_h))
                    .grid((t as u32, 1, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_pack_fp4"))?;
                unsafe {
                    moe_up_fp4(
                        &*mp.h, &*u.a1, &*u.s1, &*u.a2, &*u.s2, &*u.gs, &*mp.plan, &**w13, &**s13,
                        &**g13, up_rows as i32, (HIDDEN / bk) as i32, tc.mlp_gate_softcap,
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
                    .grid((max_tiles as u32, up_rows as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_up_fp4"))?;
                unsafe {
                    moe_quant_fp4_rb(&*d.a1_3, &*d.s1_3, &*d.a2_3, &*d.s2_3, &*d.gs, &*mp.h3, &*mp.plan, ch_i)
                        .generics(vec![tg.to_string(), QUANT_RB.to_string(), (8 * QUANT_RB).to_string()])
                        .grid(((max_tiles * tg / QUANT_RB) as u32, 1, 1))
                        .execute(ctx)
                }
                .map_err(kerr("moe_quant_fp4_rb"))?;
                unsafe {
                    moe_down_fp4(
                        &*self.b.expert_out, &*d.a1, &*d.s1, &*d.a2, &*d.s2, &*d.gs, &*mp.plan,
                        &**w2, &**s2, &**g2, down_rows as i32, (INTERMEDIATE / bk) as i32,
                    )
                    .generics(vec![
                        br.to_string(),
                        bk.to_string(),
                        (bk / 2).to_string(),
                        (bk / 16).to_string(),
                        tg.to_string(),
                    ])
                    .grid((max_tiles as u32, down_rows as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_down_fp4"))?;
            }
            ExpertWeights::Mxfp8 { w13, s13, w2, s2 } => {
                let (u, d) = (&mp.mx8_up, &mp.mx8_down);
                let bk = MOE_MX8_BK;
                unsafe {
                    moe_pack_mx8(
                        &*u.a1_3, &*u.s1_3, &*u.a2_3, &*u.s2_3, &*mp.pos, &*mp.xin3,
                        &*self.b.topk_idx, &*mp.rank, &*mp.plan, ch_h,
                    )
                    .generics(q8(nb_h))
                    .grid((t as u32, 1, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_pack_mx8"))?;
                unsafe {
                    moe_up_mx8(
                        &*mp.h, &*u.a1, &*u.s1, &*u.a2, &*u.s2, &*mp.plan, &**w13, &**s13,
                        up_rows as i32, (HIDDEN / bk) as i32, tc.mlp_gate_softcap,
                        tc.mlp_up_softcap,
                    )
                    .generics(vec![
                        br.to_string(),
                        (br / 2).to_string(),
                        bk.to_string(),
                        (bk / 32).to_string(),
                        tg.to_string(),
                    ])
                    .grid((max_tiles as u32, up_rows as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_up_mx8"))?;
                unsafe {
                    moe_quant_mx8(&*d.a1_3, &*d.s1_3, &*d.a2_3, &*d.s2_3, &*mp.h3, &*mp.plan, ch_i)
                        .generics(q8(nb_i))
                        .grid(((max_tiles * tg) as u32, 1, 1))
                        .execute(ctx)
                }
                .map_err(kerr("moe_quant_mx8"))?;
                unsafe {
                    moe_down_mx8(
                        &*self.b.expert_out, &*d.a1, &*d.s1, &*d.a2, &*d.s2, &*mp.plan, &**w2,
                        &**s2, down_rows as i32, (INTERMEDIATE / bk) as i32,
                    )
                    .generics(vec![
                        br.to_string(),
                        bk.to_string(),
                        (bk / 32).to_string(),
                        tg.to_string(),
                    ])
                    .grid((max_tiles as u32, down_rows as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_down_mx8"))?;
            }
        }
        Ok(())
    }

    /// Multi-token GEMV-path MoE (verify) with each expert's weights read
    /// once per block (`moe_up_nvfp4_dedup`); returns false (nothing run)
    /// for MXFP8 experts, which take the per-assignment GEMVs.
    fn experts_dedup(&self, ctx: &ExecutionContext, ex: &ExpertWeights, t: usize) -> Result<bool> {
        ensure!(t <= VERIFY_ROWS, "dedup MoE for {t} tokens");
        let tc = &self.cfg.text;
        let n_assign = t * TOP_K;
        let nt = if t <= MTP_BLOCK { MTP_BLOCK } else { VERIFY_ROWS };
        let na = GEMV_MOE_TOKENS * TOP_K;
        let ExpertWeights::Nvfp4 { w13, s13, g13, w2, s2, g2 } = ex else {
            return Ok(false);
        };
        if let Some((nb, wu, wd)) = super::simt_verify::moe_mma2_choice(t) {
            // Streaming tensor-core dedup GEMMs.
            use super::simt_gemv::ExpertPtrs;
            let up = ExpertPtrs::Nvfp4 { w: dptr(&**w13), s: dptr(&**s13), g: dptr(&**g13) };
            let down = ExpertPtrs::Nvfp4 { w: dptr(&**w2), s: dptr(&**s2), g: dptr(&**g2) };
            let (idx, act) = (dptr(&*self.b.topk_idx_flat), dptr(&*self.b.moe.h));
            let (gc, uc) = (tc.mlp_gate_softcap, tc.mlp_up_softcap);
            unsafe {
                super::simt_verify::moe_mma2(ctx, nb, wu, true, up, act, dptr(&*self.b.xin), idx, n_assign, TOP_K, nt, HIDDEN, INTERMEDIATE, gc, uc, pdl_on())?;
                super::simt_verify::moe_mma2(
                    ctx,
                    nb,
                    wd,
                    false,
                    down,
                    dptr(&*self.b.expert_out),
                    act,
                    idx,
                    n_assign,
                    TOP_K,
                    nt,
                    HIDDEN,
                    INTERMEDIATE,
                    0.0,
                    0.0,
                    pdl_on(),
                )?;
            }
        } else if t >= super::simt_verify::moe_mma_min_rows() {
            // Tensor-core dedup GEMMs (16 weight rows x 8 tokens per MMA).
            use super::simt_gemv::ExpertPtrs;
            let up = ExpertPtrs::Nvfp4 { w: dptr(&**w13), s: dptr(&**s13), g: dptr(&**g13) };
            let down = ExpertPtrs::Nvfp4 { w: dptr(&**w2), s: dptr(&**s2), g: dptr(&**g2) };
            let (idx, act) = (dptr(&*self.b.topk_idx_flat), dptr(&*self.b.moe.h));
            unsafe {
                super::simt_verify::moe_mma_up(
                    ctx,
                    up,
                    act,
                    dptr(&*self.b.xin),
                    idx,
                    n_assign,
                    TOP_K,
                    nt,
                    HIDDEN,
                    INTERMEDIATE,
                    tc.mlp_gate_softcap,
                    tc.mlp_up_softcap,
                    pdl_on(),
                )?;
                super::simt_verify::moe_mma_down(
                    ctx, down, dptr(&*self.b.expert_out), act, idx, n_assign, TOP_K, nt, HIDDEN, INTERMEDIATE, pdl_on(),
                )?;
            }
        } else if super::simt_verify::verify_mode().moe && t <= super::simt_verify::dedup_simt_max_rows() {
            // SIMT dedup GEMVs: each distinct expert read once, per token
            // the decode GEMV's arithmetic.
            use super::simt_gemv::ExpertPtrs;
            let up = ExpertPtrs::Nvfp4 { w: dptr(&**w13), s: dptr(&**s13), g: dptr(&**g13) };
            let down = ExpertPtrs::Nvfp4 { w: dptr(&**w2), s: dptr(&**s2), g: dptr(&**g2) };
            let (idx, act) = (dptr(&*self.b.topk_idx_flat), dptr(&*self.b.moe.h));
            unsafe {
                super::simt_verify::moe_dedup_up(
                    ctx,
                    up,
                    act,
                    dptr(&*self.b.xin),
                    idx,
                    n_assign,
                    TOP_K,
                    nt,
                    HIDDEN,
                    INTERMEDIATE,
                    tc.mlp_gate_softcap,
                    tc.mlp_up_softcap,
                    pdl_on(),
                )?;
                super::simt_verify::moe_dedup_down(
                    ctx, down, dptr(&*self.b.expert_out), act, idx, n_assign, TOP_K, nt, HIDDEN, INTERMEDIATE, pdl_on(),
                )?;
            }
        } else {
            let (br, bk) = (self.moe_tiles.dedup_br, self.moe_tiles.dedup_bk);
            let up_rows = 2 * INTERMEDIATE / br;
            unsafe {
                pdl!(moe_up_nvfp4_dedup(
                    &*self.b.moe.h,
                    &*self.b.xin,
                    &*self.b.topk_idx_flat,
                    &**w13,
                    &**s13,
                    &**g13,
                    n_assign as i32,
                    up_rows as i32,
                    (HIDDEN / bk) as i32,
                    tc.mlp_gate_softcap,
                    tc.mlp_up_softcap,
                )
                .generics(vec![
                    br.to_string(),
                    (br / 2).to_string(),
                    bk.to_string(),
                    (bk / 2).to_string(),
                    (bk / 16).to_string(),
                    nt.to_string(),
                    na.to_string(),
                    self.moe_tiles.latency.to_string(),
                ])
                ).grid((n_assign as u32, up_rows as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("moe_up_nvfp4_dedup"))?;
            let down_rows = HIDDEN / br;
            unsafe {
                pdl!(moe_down_nvfp4_dedup(
                    &*self.b.expert_out,
                    &*self.b.moe.h,
                    &*self.b.topk_idx_flat,
                    &**w2,
                    &**s2,
                    &**g2,
                    n_assign as i32,
                    down_rows as i32,
                    (INTERMEDIATE / bk) as i32,
                )
                .generics(vec![
                    br.to_string(),
                    bk.to_string(),
                    (bk / 2).to_string(),
                    (bk / 16).to_string(),
                    nt.to_string(),
                    na.to_string(),
                    self.moe_tiles.latency.to_string(),
                ])
                ).grid((n_assign as u32, down_rows as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("moe_down_nvfp4_dedup"))?;
        }
        unsafe {
            pdl!(moe_dedup_pos(&*self.b.dedup_pos, &*self.b.topk_idx_flat, n_assign as i32, TOP_K as i32)
                .generics(vec![nt.to_string(), na.to_string()])
                ).grid((n_assign as u32, 1, 1))
                .execute(ctx)
        }
        .map_err(kerr("moe_dedup_pos"))?;
        Ok(true)
    }

    fn experts(&self, ctx: &ExecutionContext, ex: &ExpertWeights, n_assign: usize) -> Result<()> {
        ensure!(n_assign <= GEMV_MOE_TOKENS * TOP_K, "{n_assign} assignments for the MoE GEMVs");
        if super::simt_gemv::gemv_mode().1 {
            return self.experts_simt(ctx, ex, n_assign);
        }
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
                    pdl!(moe_up_nvfp4(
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
                    ).grid((n_assign as u32, up_rows as u32, 1))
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
                    pdl!(moe_down_nvfp4(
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
                    ).grid((n_assign as u32, down_rows as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_down_nvfp4"))?;
            }
            ExpertWeights::Mxfp8 { w13, s13, w2, s2 } => {
                let mut gen_up = g_up.clone();
                gen_up.extend([(mt.up_bk / 32).to_string(), mt.latency.to_string()]);
                unsafe {
                    pdl!(moe_up_mxfp8(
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
                    ).grid((n_assign as u32, up_rows as u32, 1))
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
                    pdl!(moe_down_mxfp8(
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
                    ).grid((n_assign as u32, down_rows as u32, 1))
                    .execute(ctx)
                }
                .map_err(kerr("moe_down_mxfp8"))?;
            }
        }
        Ok(())
    }

    /// Copies the chunk's token ids and start position to the device
    /// (outside any captured graph, so a replay sees the current values).
    pub(super) fn upload_inputs(&mut self, tokens: &[u32]) -> Result<()> {
        let t = tokens.len();
        ensure!(
            t <= self.t_max,
            "chunk of {t} tokens exceeds t_max {}",
            self.t_max
        );
        self.host.ids[..t].copy_from_slice(tokens);
        self.host.pos[0] = self.pos as i32;
        // SAFETY: pinned sources, so the copies are truly asynchronous; the
        // staging buffers are not touched again until the step has
        // synchronized.
        unsafe { self.enqueue_inputs(&self.host.ids[..t], self.host.pos.as_ptr()) }
    }

    /// Stream-ordered copies of a chunk's token ids and `*pos` (its start
    /// position) to the device, without waiting.
    ///
    /// # Safety
    /// `tokens` and `*pos` must stay alive and unchanged until the stream
    /// has executed the copies.
    pub(super) unsafe fn enqueue_inputs(&self, tokens: &[u32], pos: *const i32) -> Result<()> {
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
        unsafe {
            memcpy_htod_async(dptr(&self.b.ids), tokens.as_ptr(), t, &self.stream)
                .map_err(|e| anyhow!("token H2D failed: {e:?}"))?;
            memcpy_htod_async(dptr(&self.b.pos), pos, 1, &self.stream)
                .map_err(|e| anyhow!("position H2D failed: {e:?}"))?;
        }
        Ok(())
    }

    /// The whole forward pass for `t` tokens already uploaded by
    /// `upload_inputs`: every op is enqueued on `ctx`'s stream with no host
    /// synchronization or allocation, so with `t == 1` it can be captured as
    /// a CUDA graph. Leaves the last token's raw logits in `b.logits`.
    /// Index of visit `(l, pass)` in the forward order and the layer of the
    /// visit after it (none for the last).
    fn visit_index(&self, l: usize, pass: usize) -> (usize, Option<usize>) {
        let tc = &self.cfg.text;
        let lc = &tc.loop_config;
        let core = lc.core_end - lc.core_start;
        let vi = if l < lc.core_start {
            l
        } else if l < lc.core_end {
            lc.core_start + pass * core + (l - lc.core_start)
        } else {
            lc.core_start + lc.num_passes * core + (l - lc.core_end)
        };
        let n = lc.core_start + lc.num_passes * core + (tc.num_hidden_layers - lc.core_end);
        let next = vi + 1;
        let nl = if next >= n {
            None
        } else if next < lc.core_start {
            Some(next)
        } else if next < lc.core_start + lc.num_passes * core {
            Some(lc.core_start + (next - lc.core_start) % core)
        } else {
            Some(lc.core_end + (next - lc.core_start - lc.num_passes * core))
        };
        (vi, nl)
    }

    /// `GROUT_INKLING_GUESS`: L2 prefetch of visit `vi`'s guessed experts
    /// (NVFP4 layers; decode only).
    fn prefetch_guess(&self, _ctx: &ExecutionContext, ex: &ExpertWeights, vi: usize, t: usize) -> Result<()> {
        let g = super::simt::guess_mode();
        if g == super::simt::Guess::Router || vi == 0 || vi >= GUESS_VISITS {
            return Ok(());
        }
        let up_rows = 2 * INTERMEDIATE as u64;
        let h = HIDDEN as u64;
        let i = INTERMEDIATE as u64;
        let down = g == super::simt::Guess::All;
        let ranges = match ex {
            ExpertWeights::Nvfp4 { w13, s13, w2, s2, .. } => [
                (dptr(&**w13), up_rows * h / 2),
                (dptr(&**s13), up_rows * h / 16),
                (dptr(&**w2), if down { h * i / 2 } else { 0 }),
                (dptr(&**s2), if down { h * i / 16 } else { 0 }),
            ],
            // MXFP8 (4 layers): prefetching their gate/up weights too (6 MB
            // an expert) measured +0.2% (noise), so they are left out.
            ExpertWeights::Mxfp8 { .. } => return Ok(()),
        };
        let gidx = dptr(&*self.b.guess_idx) + (vi * VERIFY_ROWS * TOP_K * 4) as u64;
        // Verify rows: each row's best `n / t` guesses (Basalt's window
        // guess), `n` = `GROUT_INKLING_GUESS_N` (default 8) experts in all.
        let kpr = if t == 1 { TOP_K } else { (super::simt::guess_n() / t).clamp(1, TOP_K) };
        self.prefetch_ranges(gidx, t * kpr, kpr, ranges)
    }

    /// Launches `expert_prefetch_k` on the prefetch stream, forked off the
    /// main stream here (graph capture only; a no-op otherwise).
    fn prefetch_ranges(&self, gidx: u64, n: usize, kpr: usize, ranges: [(u64, u64); 4]) -> Result<()> {
        // On the prefetch stream (graph capture only): the bulk prefetches
        // hold their CTAs until the data lands, so on the main stream the
        // kernel would stall the chain.
        let pf = self.pf_ctx.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let (Some(pf), Some(br)) = (pf, self.branches.as_ref()) else {
            return Ok(());
        };
        let ev = |e: Result<(), cutile::cuda_core::DriverError>| e.map_err(|e| anyhow!("prefetch event failed: {e:?}"));
        ev(br.pf_fork.record(&self.stream))?;
        ev(br.pf.wait_event(&br.pf_fork))?;
        self.pf_pending.store(true, std::sync::atomic::Ordering::Relaxed);
        unsafe { super::simt::expert_prefetch(&pf, gidx, n, kpr, ranges, false) }
    }

    /// Joins the prefetch stream back into the main one (before the end of a
    /// captured step).
    fn join_prefetch(&self) -> Result<()> {
        if !self.pf_pending.swap(false, std::sync::atomic::Ordering::Relaxed) {
            return Ok(());
        }
        let br = self.branches.as_ref().context("prefetch without branches")?;
        br.pf_join.record(&br.pf).map_err(|e| anyhow!("prefetch join failed: {e:?}"))?;
        self.stream.wait_event(&br.pf_join).map_err(|e| anyhow!("prefetch join failed: {e:?}"))
    }

    pub(super) fn forward_body(
        &self,
        ctx: &ExecutionContext,
        t: usize,
        mode: FwdMode,
        mut hidden_dump: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<()> {
        ensure!(!mode.verify || t <= VERIFY_ROWS, "verify of {t} > {VERIFY_ROWS} tokens");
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

        // Image rows: the vision pooler output replaces the raw image-token
        // rows embed_norm just wrote (raw image tokens have no embedding).
        // Never in verify mode (verify never contains image tokens).
        if !mode.verify {
            self.inject_images(t)?;
        }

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
                self.copy_rows(dptr(&self.b.taps), j, h, t)?;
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

        self.join_prefetch()?;
        // final_input depth attention -> norm -> unembed (last token, or every
        // token in verify mode)
        self.depth_attn(ctx, &self.w.final_query, 1, mask, h, SLOT_BAR, t)?;
        if mode.taps {
            unsafe {
                pdl!(rms_norm_f32out(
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
                ).grid((t as u32, 1, 1))
                .execute(ctx)
            }
            .map_err(kerr("rms_norm_f32out"))?;
        }
        let (row0, rows) = if verify { (0, t) } else { (t - 1, 1) };
        unsafe {
            pdl!(rms_norm_f16out(
                &*self.b.xin,
                &*self.b.st,
                &*self.w.final_norm,
                hint_free(self.slot_row0(SLOT_BAR) as usize + row0),
                0i32,
                chunks(ROW_CH),
                1.0 / HIDDEN as f32,
                tc.rms_norm_eps,
            )
            .generics(vec![ROW_CH.to_string(), CHUNK.to_string()])
            ).compile_options(occ2(rows)).grid((rows as u32, NCH as u32, 1))
            .execute(ctx)
        }
        .map_err(kerr("rms_norm_f16out"))?;
        if verify {
            // Every row's logits (raw) and their device selection: argmax, or
            // a sample at `b.samp`'s temperature (see `verify_select`).
            self.dense(ctx, &self.w.unembed, &self.b.xin, 0, rows, &self.b.logits, 0, verify)?;
            self.verify_select(ctx, rows)
        } else {
            self.dense(ctx, &self.w.unembed, &self.b.xin, 0, 1, &self.b.logits, 0, false)?;
            self.select_next(ctx)
        }
    }

    /// Device selection for each of the first `rows` verify rows of
    /// `b.logits` into `b.vids[row]`: the argmax of the raw logits when
    /// `b.samp` is greedy, else a Gumbel-max sample of the softcapped row
    /// with the noise plain decoding would use at that row's position, so
    /// accepting a draft iff it equals the sample is exact rejection
    /// sampling (`sample_partial`).
    pub(super) fn verify_select(&self, ctx: &ExecutionContext, rows: usize) -> Result<()> {
        let vocab = self.cfg.text.unpadded_vocab_size;
        let nb = vocab.div_ceil(ARGMAX_BR);
        unsafe {
            sample_partial(
                &*self.b.am_v,
                &*self.b.am_i,
                &*self.b.logits,
                &*self.b.samp,
                &*self.b.pos,
                vocab as i32,
                self.cfg.text.final_logit_softcapping,
            )
            .generics(vec![ARGMAX_BR.to_string()])
            .grid((rows as u32, nb as u32, 1))
            .execute(ctx)
        }
        .map_err(kerr("sample_partial"))?;
        unsafe {
            argmax_final(&*self.b.vids, &*self.b.am_v, &*self.b.am_i, nb as i32, 0i32)
                .generics(vec![ARGMAX_NP.to_string()])
                .grid((rows as u32, 1, 1))
                .execute(ctx)
        }
        .map_err(kerr("argmax_final"))?;
        Ok(())
    }

    /// Copies `t` rows of slot `src` to tap `j`.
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
            pdl!(logits_select(
                &*self.b.logits1,
                &*self.b.sel_val,
                &*self.b.sel_idx,
                &*self.b.samp,
                &*self.b.pos,
                self.cfg.text.unpadded_vocab_size as i32,
                self.cfg.text.final_logit_softcapping,
            )
            .generics(vec![SELECT_BS.to_string()])
            ).grid((self.sel_blocks as u32, 1, 1))
            .execute(ctx)
        }
        .map_err(kerr("logits_select"))?;
        unsafe {
            pdl!(select_reduce(
                &*self.b.next,
                &*self.b.sel_val,
                &*self.b.sel_idx,
                self.sel_blocks as i32,
            )
            .generics(vec![self.sel_nb.to_string()])
            ).grid((1, 1, 1))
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
        self.note_kv_write(self.pos + tokens.len());
        self.forward_body(&ctx, tokens.len(), mode, hidden_dump)?;
        self.sync()?;
        // Dropped with the stream idle, so the leases are released here.
        drop(ctx);
        self.pos += tokens.len();
        self.history.extend_from_slice(tokens);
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
            let graph = self.capture_graph(|ctx| self.forward_body(ctx, 1, FwdMode::default(), None));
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

    /// `RawGraph::capture` with the decode-graph branches (`Branches`)
    /// available, so a t = 1 forward in `record` (decode, the speculative
    /// loop's plain step) runs its side chains concurrently.
    pub(super) fn capture_graph(&self, record: impl FnOnce(&ExecutionContext) -> Result<()>) -> Result<RawGraph> {
        if let Some(br) = &self.branches {
            let sc = [ExecutionContext::new(br.side[0].clone()), ExecutionContext::new(br.side[1].clone())];
            *self.side_ctx.lock().unwrap_or_else(|e| e.into_inner()) = Some(sc);
            *self.pf_ctx.lock().unwrap_or_else(|e| e.into_inner()) = Some(ExecutionContext::new(br.pf.clone()));
        }
        let graph = RawGraph::capture(&self.stream, record);
        let pf = self.pf_ctx.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let (Some(pf), Some(br)) = (pf, &self.branches) {
            br.pf.synchronize().map_err(|e| anyhow!("stream sync failed: {e:?}"))?;
            drop(pf);
        }
        // The branch streams are idle (capture only records): dropping their
        // contexts releases the capture-time leases.
        let sc = self.side_ctx.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let (Some(sc), Some(br)) = (sc, &self.branches) {
            for s in &br.side {
                s.synchronize().map_err(|e| anyhow!("stream sync failed: {e:?}"))?;
            }
            drop(sc);
        }
        graph
    }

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
        self.note_kv_write(self.pos + 1);
        // SAFETY: the graph only references engine-owned buffers.
        unsafe { self.decode_graphs[self.parity].launch(&self.stream)? };
        self.enqueue_next_copy()?;
        self.sync()?;
        self.pos += 1;
        self.history.push(token);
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
        if self.dspark.is_some() {
            // The draft's context K/V is written from each chunk's taps.
            if std::env::var("GROUT_INKLING_FEED_SYNC").is_ok_and(|v| v == "1") {
                // The old path: a host sync after every chunk and draft write.
                let end = self.pos + tokens.len();
                for chunk in tokens.chunks(self.t_max) {
                    let pos0 = self.pos;
                    self.forward_chunk(chunk, None)?;
                    self.write_draft_context(pos0, chunk.len(), end)?;
                }
                return Ok(());
            }
            return self.feed_with_draft_context(tokens);
        }
        // Every chunk is enqueued without waiting on the host (the expert
        // plan is built on the device), so the GPU runs the chunks back to
        // back and the host synchronizes once at the end. One context for
        // the whole call, dropped once the stream is idle (see
        // `forward_chunk`).
        let starts: Vec<i32> = (0..tokens.len())
            .step_by(self.t_max)
            .map(|s| (self.pos + s) as i32)
            .collect();
        let ctx = ExecutionContext::new(self.stream.clone());
        let mut run = || -> Result<()> {
            for (chunk, start) in tokens.chunks(self.t_max).zip(&starts) {
                // SAFETY: `tokens` and `starts` outlive the sync below.
                unsafe { self.enqueue_inputs(chunk, start)? };
                self.note_kv_write(self.pos + chunk.len());
                self.forward_body(&ctx, chunk.len(), FwdMode::default(), None)?;
                self.pos += chunk.len();
                self.history.extend_from_slice(chunk);
                self.parity ^= 1;
            }
            Ok(())
        };
        let ran = run();
        let synced = self.sync();
        drop(ctx);
        ran?;
        synced?;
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

    /// Feeds `tokens` (chunked by `t_max`, through the prefill path) and
    /// calls `on_rows(pos, logits)` with the softcapped logits of every fed
    /// token, up to `FEED_HOST_ROWS` rows at a time: `logits` holds
    /// `n * vocab` values for positions `pos..pos + n`, in order. For
    /// numerics studies (`examples/inkling_kld.rs`); slow next to
    /// [`Self::feed`].
    ///
    /// The host side runs on its own thread: while it softcaps a batch (on
    /// the rayon pool) and runs `on_rows`, this thread already computes the
    /// next batch's logits on the GPU. Two batch buffers (~100 MB each at
    /// 128 rows) circulate between the threads.
    pub fn feed_all_logits(
        &mut self,
        tokens: &[u32],
        on_rows: &mut (dyn FnMut(usize, &[f32]) -> Result<()> + Send),
    ) -> Result<()> {
        use rayon::prelude::*;
        use std::sync::mpsc;
        const FEED_HOST_ROWS: usize = 128;
        ensure!(!tokens.is_empty(), "prefill needs at least one token");
        let tc = &self.cfg.text;
        let (vocab, cap, eps) = (tc.unpadded_vocab_size, tc.final_logit_softcapping, tc.rms_norm_eps);
        let (full_tx, full_rx) = mpsc::sync_channel::<(usize, usize, PinnedHostBuffer<f32>)>(1);
        let (empty_tx, empty_rx) = mpsc::channel::<PinnedHostBuffer<f32>>();
        for _ in 0..2 {
            // Pinned, so the D2H copies run at full PCIe speed.
            let b = PinnedHostBuffer::zeroed(self.stream.context(), FEED_HOST_ROWS * vocab)
                .map_err(|e| anyhow!("pinned alloc: {e:?}"))?;
            empty_tx.send(b).expect("receiver alive");
        }
        std::thread::scope(|scope| -> Result<()> {
            let worker = scope.spawn(move || -> Result<()> {
                for (pos, n, mut buf) in full_rx {
                    let rows = &mut buf.as_mut_slice()[..n * vocab];
                    rows.par_chunks_mut(vocab).for_each(|row| {
                        for x in row.iter_mut() {
                            *x = cap * (*x / cap).tanh();
                        }
                    });
                    on_rows(pos, rows)?;
                    // The GPU side may already have finished.
                    let _ = empty_tx.send(buf);
                }
                Ok(())
            });
            let gpu = (|| -> Result<()> {
                let take = || empty_rx.recv().map_err(|_| anyhow!("logits worker exited"));
                let (mut buf, mut batch_pos, mut filled) = (take()?, self.pos, 0usize);
                let end = self.pos + tokens.len();
                for chunk in tokens.chunks(self.t_max) {
                    let pos0 = self.pos;
                    self.forward_chunk(chunk, None)?;
                    if self.dspark.is_some() {
                        self.write_draft_context(pos0, chunk.len(), end)?;
                    }
                    // `forward_chunk` normalized only the last row; the final
                    // depth attention output of every row is still in
                    // `SLOT_BAR`.
                    let ctx = ExecutionContext::new(self.stream.clone());
                    unsafe {
                        rms_norm_f16out(
                            &*self.b.xin,
                            &*self.b.st,
                            &*self.w.final_norm,
                            hint_free(self.slot_row0(SLOT_BAR) as usize),
                            0i32,
                            chunks(ROW_CH),
                            1.0 / HIDDEN as f32,
                            eps,
                        )
                        .generics(vec![ROW_CH.to_string(), CHUNK.to_string()])
                        .compile_options(occ2(chunk.len())).grid((chunk.len() as u32, NCH as u32, 1))
                        .execute(&ctx)
                    }
                    .map_err(kerr("rms_norm_f16out"))?;
                    for r0 in (0..chunk.len()).step_by(MTP_BLOCK) {
                        let n = MTP_BLOCK.min(chunk.len() - r0);
                        if filled + n > FEED_HOST_ROWS {
                            full_tx.send((batch_pos, filled, buf)).map_err(|_| anyhow!("logits worker exited"))?;
                            (buf, batch_pos, filled) = (take()?, pos0 + r0, 0);
                        }
                        self.dense(&ctx, &self.w.unembed, &self.b.xin, r0, n, &self.b.logits, 0, false)?;
                        unsafe {
                            memcpy_dtoh_async(
                                buf.as_mut_slice()[filled * vocab..].as_mut_ptr(),
                                dptr(&self.b.logits),
                                n * vocab,
                                &self.stream,
                            )
                            .map_err(|e| anyhow!("logits D2H failed: {e:?}"))?;
                        }
                        self.sync()?;
                        filled += n;
                    }
                    drop(ctx);
                }
                if filled > 0 {
                    full_tx.send((batch_pos, filled, buf)).map_err(|_| anyhow!("logits worker exited"))?;
                }
                Ok(())
            })();
            drop(full_tx);
            let host = worker.join().map_err(|_| anyhow!("logits worker panicked"))?;
            // A worker error explains a GPU-side "worker exited".
            host.and(gpu)
        })
    }

    /// Starts recording the attention inputs of every global-layer visit of
    /// the following eager forward calls ([`Self::feed`] with chunks of 16+
    /// tokens). For attention analysis only (host syncs per layer).
    pub fn attn_dump_begin(&mut self) {
        *self.attn_dump.lock().unwrap() = Some(Vec::new());
    }

    /// Stops recording and returns what [`Self::attn_dump_begin`] recorded.
    pub fn attn_dump_take(&mut self) -> Vec<AttnDump> {
        self.attn_dump.lock().unwrap().take().unwrap_or_default()
    }

    fn attn_dump_visit(&self, ci: usize, t: usize) -> Result<()> {
        let mut g = self.attn_dump.lock().unwrap();
        let Some(list) = g.as_mut() else { return Ok(()) };
        self.sync()?;
        let mut q = vec![0u16; t * NUM_HEADS * HEAD_DIM];
        let mut qs = vec![0f32; t * Q_SIDE_ROWS];
        let mut rel = vec![0f32; t * NUM_HEADS * REL_EXTENT];
        unsafe {
            memcpy_dtoh_async(q.as_mut_ptr() as *mut f16, dptr(&self.b.q16), q.len(), &self.stream)
                .map_err(|e| anyhow!("dump D2H: {e:?}"))?;
            memcpy_dtoh_async(qs.as_mut_ptr(), dptr(&self.b.qs), qs.len(), &self.stream)
                .map_err(|e| anyhow!("dump D2H: {e:?}"))?;
            memcpy_dtoh_async(rel.as_mut_ptr(), dptr(&self.b.rel), rel.len(), &self.stream)
                .map_err(|e| anyhow!("dump D2H: {e:?}"))?;
        }
        self.sync()?;
        let sink = (0..t).flat_map(|r| (0..NUM_HEADS).map(move |h| (r, h))).map(|(r, h)| qs[r * Q_SIDE_ROWS + QS_SINK + h]).collect();
        list.push(AttnDump { ci, pos: self.pos, q, sink, rel });
        Ok(())
    }

    /// The int8 global cache `ci`'s rows `[0, rows)`: K codes, K scales, V
    /// codes, V scales (`[kv_heads, rows, 128]` / `[kv_heads, rows, 2]`).
    pub fn global_cache(&self, ci: usize, rows: usize) -> Result<(Vec<i8>, Vec<u16>, Vec<i8>, Vec<u16>)> {
        let k8 = &self.kv8[ci];
        ensure!(k8.on, "cache {ci} is not an int8 global cache");
        let cap = k8.k.shape()[1] as usize;
        ensure!(rows <= cap);
        let mut out = (vec![0i8; NUM_KV_HEADS * rows * HEAD_DIM], vec![0u16; NUM_KV_HEADS * rows * 2], vec![0i8; NUM_KV_HEADS * rows * HEAD_DIM], vec![0u16; NUM_KV_HEADS * rows * 2]);
        self.sync()?;
        for h in 0..NUM_KV_HEADS {
            unsafe {
                memcpy_dtoh_async(out.0[h * rows * HEAD_DIM..].as_mut_ptr(), dptr(&*k8.k) + (h * cap * HEAD_DIM) as u64, rows * HEAD_DIM, &self.stream)
                    .map_err(|e| anyhow!("dump D2H: {e:?}"))?;
                memcpy_dtoh_async(out.2[h * rows * HEAD_DIM..].as_mut_ptr(), dptr(&*k8.v) + (h * cap * HEAD_DIM) as u64, rows * HEAD_DIM, &self.stream)
                    .map_err(|e| anyhow!("dump D2H: {e:?}"))?;
                memcpy_dtoh_async(out.1[h * rows * 2..].as_mut_ptr() as *mut f16, dptr(&*k8.ks) + (h * cap * 4) as u64, rows * 2, &self.stream)
                    .map_err(|e| anyhow!("dump D2H: {e:?}"))?;
                memcpy_dtoh_async(out.3[h * rows * 2..].as_mut_ptr() as *mut f16, dptr(&*k8.vs) + (h * cap * 4) as u64, rows * 2, &self.stream)
                    .map_err(|e| anyhow!("dump D2H: {e:?}"))?;
            }
        }
        self.sync()?;
        Ok(out)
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

    /// The request's RNG (seeded by `SamplingParams::seed`, else from the
    /// OS) and the device selection's `inv_temp`: `1 / T` for plain
    /// temperature sampling, 0 for greedy and host-side sampling. The
    /// device seed is the RNG's first draw, so plain and speculative
    /// decoding with one seed use the same Gumbel noise.
    pub(super) fn selection_rng(&self) -> (rand::rngs::StdRng, f32) {
        let rng = match self.sampling.and_then(|sp| sp.seed) {
            Some(seed) => rand::rngs::StdRng::seed_from_u64(seed),
            None => rand::rngs::StdRng::from_entropy(),
        };
        let inv_temp = match self.sampling {
            Some(sp) if sp.temperature > 0.0 && !sp.needs_host() => 1.0 / sp.temperature,
            _ => 0.0,
        };
        (rng, inv_temp)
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
        self.generate_ids_streaming(ids, max_new_tokens, &mut |_| true)
    }

    /// Like [`Self::generate_ids`], calling `on_token` with each generated
    /// token as it is selected; generation stops early when it returns false.
    pub fn generate_ids_streaming(
        &mut self,
        ids: &[u32],
        max_new_tokens: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<InklingOutput> {
        ensure!(max_new_tokens > 0, "max_new_tokens must be positive");
        // Greedy and plain temperature sampling select on the device; top-k /
        // top-p / min-p sampling reads the logits back and picks on the host.
        let host_sampling = self.sampling.filter(SamplingParams::needs_host);
        if self.speculative && self.dspark.is_some() && host_sampling.is_none() {
            // Greedy, or plain temperature via rejection sampling.
            return self.generate_ids_speculative_streaming(ids, max_new_tokens, on_token);
        }
        let (mut rng, inv_temp) = self.selection_rng();
        self.upload_selection(inv_temp, rng.r#gen())?;
        let t0 = Instant::now();
        let (cached, _) = self.prefill_prompt(ids)?;
        let mut next = match host_sampling {
            Some(sp) => pick(sp, self.fetch_logits()?, &mut rng),
            None => self.next_token()?,
        };
        let prompt_elapsed = t0.elapsed();
        let t1 = Instant::now();
        let mut out = Vec::with_capacity(max_new_tokens);
        loop {
            out.push(next);
            let go_on = on_token(next);
            if !go_on || next == self.cfg.eos_token_id || out.len() >= max_new_tokens {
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
            .decode_ids(&out, false)
            .map_err(|e| anyhow!("decode failed: {e}"))?;
        debug_assert_eq!(self.history.len(), self.pos);
        Ok(InklingOutput {
            text,
            token_ids: out,
            prompt_tokens: ids.len(),
            cached_tokens: cached,
            prompt_elapsed,
            decode_elapsed,
            spec_rounds: 0,
            spec_accepted: 0,
            spec_ngram_rounds: 0,
            spec_ngram_accepted: 0,
            spec: SpecStats::default(),
        })
    }
}


/// Host-side sampling from softcapped logits: softmax at `temperature`, then
/// top-k, top-p and min-p truncation (transformers' warper order).
pub(crate) fn pick(sp: SamplingParams, logits: &[f32], rng: &mut impl Rng) -> u32 {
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
    // With top-k, select the k best before sorting: at T = 1 the floor
    // keeps ~100K of Qwen4's 248K logits, and sorting them all cost ~8 ms
    // per token.
    if sp.top_k > 0 && cand.len() > sp.top_k {
        cand.select_nth_unstable_by(sp.top_k - 1, |a, b| b.1.total_cmp(&a.1));
        cand.truncate(sp.top_k);
    }
    cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let mut probs: Vec<f64> = cand
        .iter()
        .map(|(_, l)| (((l - max) / sp.temperature) as f64).exp())
        .collect();
    let total: f64 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= total);
    // Each truncation keeps a prefix of the sorted candidates.
    let mut keep = probs.len();
    if sp.top_p < 1.0 {
        let mut acc = 0.0;
        for (i, p) in probs.iter().enumerate() {
            acc += p;
            if acc >= sp.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
    }
    if sp.min_p > 0.0 {
        let cut = sp.min_p as f64 * probs[0];
        keep = keep.min(probs.iter().take_while(|&&p| p >= cut).count().max(1));
    }
    probs.truncate(keep);
    let s: f64 = probs.iter().sum();
    let mut r: f64 = rng.r#gen::<f64>() * s;
    for (i, p) in probs.iter().enumerate() {
        r -= p;
        if r <= 0.0 {
            return cand[i].0 as u32;
        }
    }
    cand[probs.len() - 1].0 as u32
}

pub(crate) fn argmax(xs: &[f32]) -> usize {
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
    fn slot_layout_keeps_blocks_in_depth_attention_window() {
        assert!(SLOT_PREV_BLOCK < MAX_BLOCK_SLOTS);
        assert_eq!(SLOT_BAR, MAX_BLOCK_SLOTS);
        assert!(NUM_SLOTS <= 32);
        assert_eq!(HIDDEN % CHUNK, 0);
        assert_eq!(weights::KV_DYN_COLS, 32);
    }

    #[test]
    fn image_aware_lcp_keeps_matching_image() {
        // Same image at the same position: resume over it.
        let hist = vec![1, 2, 200054, 200054, 200054, 3];
        let hist_imgs = vec![(2, 3, 7)];
        let ids = vec![1, 2, 200054, 200054, 200054, 4];
        let req_imgs = vec![(2, 3, 7)];
        assert_eq!(image_aware_lcp(&hist, &hist_imgs, &ids, &req_imgs), 5);
    }

    #[test]
    fn image_aware_lcp_cuts_on_different_image_hash() {
        // Same shape and position, different image: never resume over it.
        let hist = vec![1, 2, 200054, 200054, 200054, 3];
        let hist_imgs = vec![(2, 3, 7)];
        let ids = vec![1, 2, 200054, 200054, 200054, 4];
        let req_imgs = vec![(2, 3, 8)];
        assert_eq!(image_aware_lcp(&hist, &hist_imgs, &ids, &req_imgs), 2);
    }

    #[test]
    fn image_aware_lcp_cuts_on_offset_image() {
        // The request's image is at a different position: the cached one
        // is not the image this prompt wants.
        let hist = vec![1, 2, 200054, 200054, 3];
        let hist_imgs = vec![(2, 2, 7)];
        let ids = vec![1, 2, 3, 200054, 200054, 4];
        // ids diverges at 2: lcp by tokens is 2 already.
        let req_imgs = vec![(3, 2, 7)];
        assert_eq!(image_aware_lcp(&hist, &hist_imgs, &ids, &req_imgs), 2);
    }

    #[test]
    fn image_aware_lcp_ignores_image_after_the_cut() {
        // The request diverges before any image: no cut needed.
        let hist = vec![1, 2, 3, 200054, 200054, 5];
        let hist_imgs = vec![(3, 2, 7)];
        let ids = vec![1, 9, 3, 200054, 200054, 4];
        let req_imgs = vec![(3, 2, 8)];
        assert_eq!(image_aware_lcp(&hist, &hist_imgs, &ids, &req_imgs), 1);
    }

    #[test]
    fn image_aware_lcp_cuts_mid_image() {
        // Token ids are identical inside an image, so the plain LCP can
        // land mid-image; the image-aware cut lands at its start.
        let hist = vec![1, 2, 200054, 200054, 200054, 200054, 9];
        let hist_imgs = vec![(2, 4, 7)];
        let ids = vec![1, 2, 200054, 200054, 200054, 200054, 8];
        let req_imgs = vec![(2, 4, 7)];
        // ids actually matches through 5 but the image is fine; the cut
        // only lands here if the image differs.
        assert_eq!(image_aware_lcp(&hist, &hist_imgs, &ids, &req_imgs), 6);

        let req_imgs = vec![(2, 4, 8)];
        assert_eq!(image_aware_lcp(&hist, &hist_imgs, &ids, &req_imgs), 2);
    }

    #[test]
    fn image_aware_lcp_leftmost_mismatch_wins() {
        // Two committed images inside the prefix; the later one matches but
        // the earlier one doesn't.
        let hist = vec![1, 200054, 200054, 2, 200054, 200054, 3];
        let hist_imgs = vec![(1, 2, 7), (4, 2, 7)];
        let ids = vec![1, 200054, 200054, 2, 200054, 200054, 4];
        let req_imgs = vec![(4, 2, 7)];
        assert_eq!(image_aware_lcp(&hist, &hist_imgs, &ids, &req_imgs), 1);
    }


    /// Exact truncated softmax for `pick`'s parameters, by brute force.
    fn exact(sp: SamplingParams, logits: &[f32]) -> Vec<f64> {
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let w: Vec<f64> = logits.iter().map(|&l| ((l as f64 - mx) / sp.temperature as f64).exp()).collect();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        if sp.top_k > 0 {
            order.truncate(sp.top_k);
        }
        let tot: f64 = order.iter().map(|&i| w[i]).sum();
        let mut keep = Vec::new();
        let mut acc = 0.0;
        for &i in &order {
            keep.push(i);
            acc += w[i] / tot;
            if sp.top_p < 1.0 && acc >= sp.top_p as f64 {
                break;
            }
        }
        let top = w[keep[0]];
        keep.retain(|&i| w[i] >= sp.min_p as f64 * top);
        let mut p = vec![0.0; logits.len()];
        let s: f64 = keep.iter().map(|&i| w[i]).sum();
        for &i in &keep {
            p[i] = w[i] / s;
        }
        p
    }

    /// `pick`'s empirical distribution against the exact one: chi-square
    /// over the tokens with expected count >= 5, the rest pooled, and no
    /// excluded token ever drawn.
    #[test]
    fn host_sampler_matches_exact_distribution() {
        let logits: Vec<f32> = (0..5000u32)
            .map(|i| {
                let h = i.wrapping_mul(2654435761) >> 8;
                (h % 1000) as f32 / 100.0 - 8.0 + if i % 97 == 0 { 6.0 } else { 0.0 }
            })
            .collect();
        let base = SamplingParams::default();
        let cases = [
            SamplingParams { temperature: 1.0, ..base },
            SamplingParams { temperature: 0.7, top_p: 0.9, ..base },
            SamplingParams { temperature: 1.0, top_k: 20, ..base },
            SamplingParams { temperature: 1.0, min_p: 0.05, ..base },
            SamplingParams { temperature: 0.6, top_p: 0.95, min_p: 0.1, top_k: 50, ..base },
        ];
        let n = 100_000usize;
        for (ci, sp) in cases.iter().enumerate() {
            let want = exact(*sp, &logits);
            let mut rng = rand::rngs::StdRng::seed_from_u64(ci as u64);
            let mut got = vec![0usize; logits.len()];
            for _ in 0..n {
                got[pick(*sp, &logits, &mut rng) as usize] += 1;
            }
            let (mut chi2, mut dof, mut pool_e, mut pool_o) = (0.0, 0usize, 0.0, 0.0);
            for (i, &p) in want.iter().enumerate() {
                let e = p * n as f64;
                if p == 0.0 {
                    assert_eq!(got[i], 0, "case {ci}: sampled excluded token {i}");
                } else if e >= 5.0 {
                    chi2 += (got[i] as f64 - e).powi(2) / e;
                    dof += 1;
                } else {
                    pool_e += e;
                    pool_o += got[i] as f64;
                }
            }
            if pool_e > 0.0 {
                chi2 += (pool_o - pool_e).powi(2) / pool_e;
                dof += 1;
            }
            // Chi-square has mean dof and sd sqrt(2 dof): allow 5 sd.
            let bound = dof as f64 + 5.0 * (2.0 * dof as f64).sqrt();
            eprintln!("case {ci}: chi2 {chi2:.1} over {dof} cells (bound {bound:.1})");
            assert!(chi2 < bound, "case {ci}: chi2 {chi2:.1} over {dof} cells");
        }
    }
}
