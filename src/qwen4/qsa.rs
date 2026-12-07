//! Qwen Sparse Attention (RESEARCH §5.5): gated GQA (16 q / 2 kv heads ×
//! 256, partial NeoX RoPE on dims 0..64) over the tokens a 4-head MQA indexer
//! picks: top-512 complete 4-token groups by `Σ_h relu(iq·pooled_k)/√128`,
//! plus the query's own unfinished group. Owner: workstream B.
//!
//! `linear_q8(proj)`, `linear_f16(indexer)` → `qsa_prep` (q/k norm + RoPE,
//! K/V write at `pos`, iq norm + RoPE) → `qsa_pool` (pooled key =
//! rope(norm(mean of 4 raw ik)) at the group's first position for every
//! group the chunk completes; raw ik of the unfinished group → tail) →
//! `qsa_scores` (groups `g < ⌊count_t/4⌋`) → `qsa_topk` (512 per row,
//! ascending group ids, −1 pads; all groups when ≤ 512) → `qsa_attend`
//! (scale 1/16, online softmax, × σ(gate) → f16 `[T, 4096]`) →
//! `linear_q8(o_proj)`. Up to 512 complete groups (≤ 2051 tokens) this is
//! plain causal attention, and a chunk whose last row sees ≤ 512 groups skips
//! the indexer scores entirely ("dense"; identical result). A query that
//! closes its group gets no tail and competes for its own group (reference
//! behaviour; RESEARCH §12.3).
//!
//! Semantics checked against transformers `modeling_qwen4_moe.py`
//! (`Qwen4MoeTextQSAIndexer`, `prepare_compression_groups`,
//! `select_compression_indices`, `apply_rotary_pos_emb`):
//! - RoPE pairs are NeoX `rotate_half` over the first 64 dims only (dims i
//!   and i + 32, i < 32; `cos = cat(freqs, freqs)`); dims 64.. untouched. The
//!   indexer query uses the same 64 dims of its 128.
//! - Pooled key = `k_layernorm(mean_f32(raw ik of the 4 tokens))`, roped with
//!   the cos/sin of the group's FIRST token (`cos_groups[:, :, 0]`).
//! - Scores: f32 matmul of normed+roped iq with pooled keys, relu, sum over
//!   the 4 heads, / √128. Visible: `g < count_t // 4`. `torch.topk` of
//!   `min(512, groups)`; ties are unspecified there, here the lowest group
//!   ids win. Scores are ≥ 0, so f32 bits order like the values.
//! - Tail: `4·(count_t//4) ..= t` (empty when t closes a group).
//!
//! Kernels (one `#[cutile::module]`, `qwen4_qsa_kernels`):
//! - `qsa_prep` grid (⌈T/16⌉, 22): 16 q heads | 2 kv heads (K norm+rope and V
//!   scattered into the cache at `pos0 + t`) | 4 indexer heads.
//! - `qsa_pool` grid (max(1, ⌈new groups/16⌉)): pooled keys of completed
//!   groups, raw ik gathered from the chunk or the old tail; CTA 0 writes the
//!   new tail (ping-pong).
//! - `qsa_scores` grid (⌈rows/16⌉, ⌈groups/128⌉): `mma` [64 = 16 tokens × 4
//!   heads, 128] × [128, 128 groups], relu, head sum. Rows run in sub-blocks
//!   of `QsaScratch::scores` rows (≤ `SCORE_BUDGET` bytes), so the score
//!   memory is bounded whatever `max_seq` is.
//! - `qsa_topk` grid (rows): exact radix select of the 512th largest key (8
//!   passes of 4 bits, 16 thresholds per pass), then an ordered compaction.
//! - `qsa_attend` grid (T, 2, splits): one token × one kv head (8 q heads)
//!   per CTA, 64 gathered keys per step (16 groups, or the tail), `S^T = K ·
//!   Q^T` as `[64, 8]` so the 8 query heads are the mma N; short chunks (T ≤
//!   4: decode) split the key list 16 ways and `qsa_merge` combines.

use super::config::{
    HEAD_DIM, IDX_DIM, IDX_HEADS, IDX_PROJ_ROWS, IDX_RATIO, IDX_TOPK, NUM_HEADS, NUM_KV_HEADS, QSA_PROJ_ROWS, ROPE_DIM,
    rope_inv_freq,
};
use super::dense::{linear_f16, linear_q8};
use super::weights::QsaWeights;
use super::{Alloc, D, hint_free, nbytes};
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::Stream;
use cutile::tensor::Tensor;
#[allow(unused_imports)]
use cutile::tile_kernel::TileKernel;
use std::sync::Arc;

#[path = "qsa_fa.rs"]
pub mod fa;
#[path = "qsa_idx.rs"]
pub mod idx;

pub use qwen4_qsa_kernels::{
    qsa_attend, qsa_merge, qsa_pool, qsa_pool_ring, qsa_prep, qsa_scores, qsa_topk, qsa_topk_local, qsa_topk_merge,
};

/// Token rows per CTA in `qsa_prep` and `qsa_scores` (also the score
/// sub-block granularity).
pub const PREP_BT: usize = 16;
/// Groups per CTA in `qsa_pool`.
pub const POOL_BG: usize = 16;
/// Groups per `qsa_scores` tile.
pub const SCORE_BN: usize = 128;
/// Scores per `qsa_topk` chunk.
pub const TOPK_BN: usize = 2048;
/// Groups per `qsa_attend` step (`ATTEND_BN = 4 × ATTEND_NG` keys).
pub const ATTEND_NG: usize = 16;
pub const ATTEND_BN: usize = IDX_RATIO * ATTEND_NG;
/// Key-list splits for short chunks (`t <= SHORT_T_MAX`), merged by `qsa_merge`.
pub const SPLITS: usize = 16;
/// Rows of the decode / verify selection path (`qsa_topk_local` + merge).
pub const SPLIT_T_MAX: usize = 4;
/// Verify-sized chunks (decode, MTP and n-gram blocks, agent M2): split
/// attend, 4-row prep tiles, 1-group pool tiles, and own K/V read back from
/// the cache, so every row equals a plain decode step at its position. At
/// t = 8 the unsplit prefill attend cost 213 us per layer vs 26 split.
pub const SHORT_T_MAX: usize = 16;
/// Decode / verify selection (`t <= SPLIT_T_MAX`): groups per
/// `qsa_topk_local` chunk and candidates kept per chunk.
pub const DTOPK_BN: usize = 2048;
pub const DTOPK_KC: usize = IDX_TOPK;

/// `GROUT_QWEN4_QSA_DTOPK=0`: decode rows use the single-CTA `qsa_topk`
/// (the pre-N.6 path) instead of `qsa_topk_local` + `qsa_topk_merge`.
fn dtopk_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GROUT_QWEN4_QSA_DTOPK").map_or(true, |v| v != "0"))
}

/// Chunks of `DTOPK_BN` groups for `max_seq`, and the `cand_tau` width.
fn dtopk_chunks(max_seq: usize) -> (usize, usize) {
    let nch = max_seq.div_ceil(IDX_RATIO).div_ceil(DTOPK_BN).max(1);
    (nch, nch.next_power_of_two().max(16))
}

/// Row width of the decode candidate buffers: `DTOPK_KC` per chunk,
/// rounded up to whole `TOPK_BN` tiles (the merge reads them in BN tiles).
fn dtopk_cstride(max_seq: usize) -> usize {
    (dtopk_chunks(max_seq).0 * DTOPK_KC).next_multiple_of(TOPK_BN)
}

/// Byte budget of the score sub-block (`QsaScratch::scores`): 2048 rows at
/// 64K context, 1024 at 128K.
pub const SCORE_BUDGET: usize = 128 << 20;

/// K/V cache storage (PLAN_NEXT §K.1, §K.3). Bytes per token per layer
/// (K + V, both kv heads): f16 2048, int8 1056, NVFP4 576.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    /// f16 K/V.
    F16,
    /// int8 codes + an f16 scale per 64 channels (`d = f16(amax/127)`,
    /// round half away from zero; Inkling's int8 KV).
    Int8,
    /// vLLM `qsa_nvfp4._store_qat_row`: E2M1 codes (low nibble = even dim) +
    /// one e4m3 scale per 16 values, `scale = e4m3(clamp(amax·(1/6), 2^-9,
    /// 448))`, codes by scaled-midpoint comparisons (RNE), no global scale.
    Nvfp4,
}

impl KvFormat {
    /// Bytes of one token's K + V in one QSA layer.
    pub const fn kv_bytes_per_token(self) -> usize {
        let per_row = match self {
            Self::F16 => 2 * HEAD_DIM,
            Self::Int8 => HEAD_DIM + 2 * (HEAD_DIM / 64),
            Self::Nvfp4 => HEAD_DIM / 2 + HEAD_DIM / 16,
        };
        2 * NUM_KV_HEADS * per_row
    }

    /// Kernel generic `KVF`.
    const fn code(self) -> i32 {
        match self {
            Self::F16 => 0,
            Self::Int8 => 1,
            Self::Nvfp4 => 2,
        }
    }
}

/// Storage formats of one QSA cache (CLI `--kv-dtype f16|int8|nvfp4[:own]`,
/// `--indexer-dtype f16|fp8`; env `GROUT_QWEN4_KV`, `GROUT_QWEN4_INDEXER`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaFormat {
    pub kv: KvFormat,
    /// Quantized K/V only. `true` (`:own`, vLLM): every key, the chunk's own
    /// rows included, is read back from the quantized cache. `false`: rows
    /// of the current chunk are attended from an exact f16 copy (only keys
    /// of earlier chunks are quantized); the reference's `--kv nvfp4`.
    pub own: bool,
    /// Pooled indexer keys as plain e4m3 (no scale; RNE from f32), as
    /// SGLang/vLLM `--qsa-indexer-dtype fp8_e4m3`. Else f16.
    pub indexer_fp8: bool,
}

/// The default (checkpoint N, user decision 2026-12-06): NVFP4 K/V + fp8
/// pooled indexer keys (`QsaFormat::NVFP4_FP8`); its KL cost over f16 is
/// accepted (TODO.md "B: QSA KV formats").
impl Default for QsaFormat {
    fn default() -> Self {
        Self::NVFP4_FP8
    }
}

impl QsaFormat {
    /// f16 K/V and f16 pooled indexer keys (exact; the KL gates' format).
    pub const F16: Self = Self { kv: KvFormat::F16, own: true, indexer_fp8: false };
    /// NVFP4 K/V (chunk's own rows from an exact copy) + fp8 pooled keys:
    /// the default.
    pub const NVFP4_FP8: Self = Self { kv: KvFormat::Nvfp4, own: false, indexer_fp8: true };

    /// `--kv-dtype` value: `f16`, `int8`, `nvfp4`, optionally `:own`.
    pub fn parse_kv(s: &str) -> Result<(KvFormat, bool)> {
        let (base, own) = match s.strip_suffix(":own") {
            Some(b) => (b, true),
            None => (s, false),
        };
        let kv = match base {
            "f16" => KvFormat::F16,
            "int8" | "q8" => KvFormat::Int8,
            "nvfp4" | "fp4" => KvFormat::Nvfp4,
            other => anyhow::bail!("KV dtype {other:?}: expected f16, int8 or nvfp4 (optionally :own)"),
        };
        Ok((kv, own || kv == KvFormat::F16))
    }

    /// `--indexer-dtype` value: `f16` or `fp8` (`fp8_e4m3`).
    pub fn parse_indexer(s: &str) -> Result<bool> {
        match s {
            "f16" | "bf16" => Ok(false),
            "fp8" | "fp8_e4m3" | "e4m3" => Ok(true),
            other => anyhow::bail!("indexer dtype {other:?}: expected f16 or fp8"),
        }
    }

    /// Explicit values if given, else `GROUT_QWEN4_KV` / `GROUT_QWEN4_INDEXER`,
    /// else the default (nvfp4 / fp8).
    pub fn resolve(kv: Option<&str>, indexer: Option<&str>) -> Result<Self> {
        Self::resolve_or(kv, indexer, Self::default())
    }

    /// [`Self::resolve`] with another fallback for unset values (tools that
    /// pin f16: `QsaFormat::F16`).
    pub fn resolve_or(kv: Option<&str>, indexer: Option<&str>, fallback: Self) -> Result<Self> {
        let env = |k: &str| std::env::var(k).ok();
        let (kv, own) = match kv.map(str::to_string).or_else(|| env("GROUT_QWEN4_KV")) {
            Some(s) => Self::parse_kv(&s)?,
            None => (fallback.kv, fallback.own),
        };
        let indexer_fp8 = match indexer.map(str::to_string).or_else(|| env("GROUT_QWEN4_INDEXER")) {
            Some(s) => Self::parse_indexer(&s)?,
            None => fallback.indexer_fp8,
        };
        Ok(Self { kv, own, indexer_fp8 })
    }

    /// Bytes per token of one layer's cache (K/V + pooled indexer key).
    pub const fn bytes_per_token(&self) -> usize {
        self.kv.kv_bytes_per_token() + if self.indexer_fp8 { IDX_DIM / IDX_RATIO } else { 2 * IDX_DIM / IDX_RATIO }
    }
}

impl std::fmt::Display for QsaFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kv = match self.kv {
            KvFormat::F16 => "f16",
            KvFormat::Int8 => "int8",
            KvFormat::Nvfp4 => "nvfp4",
        };
        let own = if self.kv != KvFormat::F16 && self.own { ":own" } else { "" };
        write!(f, "kv {kv}{own}, indexer {}", if self.indexer_fp8 { "fp8" } else { "f16" })
    }
}

/// One QSA layer's cache for positions `0..len` (`len == pos0` before a
/// chunk; the block sets `len = pos0 + t`). Sparsity is in compute only:
/// every position's K/V is kept. K/V tensors have 4 row blocks of
/// `max_seq` rows: block `w * 2 + kvh` (w = 0 K, 1 V; kv head kvh). Only the
/// tensors of `fmt` are sized by `max_seq`; the others are 1-row dummies
/// (the kernels take every format's tensors).
pub struct QsaCache {
    pub fmt: QsaFormat,
    /// f16: post-norm, post-RoPE keys and values `[4, max_seq, HEAD_DIM]`.
    pub kv: D<f16>,
    /// int8 codes `[4, max_seq, HEAD_DIM]` and f16 scales `[4, max_seq, 4]`.
    pub kv8: D<i8>,
    pub kv8s: D<f16>,
    /// NVFP4 packed E2M1 `[4, max_seq, HEAD_DIM / 2]` and e4m3 scale bytes
    /// `[4, max_seq, HEAD_DIM / 16]`.
    pub kv4: D<u8>,
    pub kv4s: D<u8>,
    /// Pooled indexer keys `[max_seq / 4, IDX_DIM]` (f16 in `pooled`, or
    /// e4m3 bytes in `pooled8`), normed + roped at the group's first
    /// position; valid for groups `< len / 4`.
    pub pooled: D<f16>,
    pub pooled8: D<u8>,
    /// Raw indexer keys of the unfinished group (`len % 4` rows valid)
    /// `[IDX_RATIO, IDX_DIM]` f32, ping-ponged (read `cur`, write `cur ^ 1`).
    pub ik_tail: [D<f32>; 2],
    pub cur: usize,
    pub len: usize,
    max_seq: usize,
}

impl QsaCache {
    pub fn new(stream: &Arc<Stream>, max_seq: usize, fmt: QsaFormat) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let rows = |f: KvFormat| if fmt.kv == f { max_seq } else { 1 };
        let groups = max_seq.div_ceil(IDX_RATIO);
        let s = Self {
            fmt,
            kv: a.zeros(&[4, rows(KvFormat::F16), HEAD_DIM])?,
            kv8: a.zeros(&[4, rows(KvFormat::Int8), HEAD_DIM])?,
            kv8s: a.zeros(&[4, rows(KvFormat::Int8), HEAD_DIM / 64])?,
            kv4: a.zeros(&[4, rows(KvFormat::Nvfp4), HEAD_DIM / 2])?,
            kv4s: a.zeros(&[4, rows(KvFormat::Nvfp4), HEAD_DIM / 16])?,
            pooled: a.zeros(&[if fmt.indexer_fp8 { 1 } else { groups }, IDX_DIM])?,
            pooled8: a.zeros(&[if fmt.indexer_fp8 { groups } else { 1 }, IDX_DIM])?,
            ik_tail: a.pair(&[IDX_RATIO, IDX_DIM])?,
            cur: 0,
            len: 0,
            max_seq,
        };
        debug_assert_eq!(a.bytes, Self::bytes(max_seq, fmt));
        Ok(s)
    }

    /// Device bytes of `new(_, max_seq, fmt)` (dummies included).
    pub fn bytes(max_seq: usize, fmt: QsaFormat) -> usize {
        let groups = max_seq.div_ceil(IDX_RATIO);
        let dummies = [KvFormat::F16, KvFormat::Int8, KvFormat::Nvfp4]
            .iter()
            .filter(|&&f| f != fmt.kv)
            .map(|f| f.kv_bytes_per_token())
            .sum::<usize>();
        max_seq * fmt.kv.kv_bytes_per_token()
            + dummies
            + if fmt.indexer_fp8 { groups * IDX_DIM + 2 * IDX_DIM } else { 2 * groups * IDX_DIM + IDX_DIM }
            + 2 * nbytes::<f32>(IDX_RATIO * IDX_DIM)
    }

    /// Positions the cache holds.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// This cache's storage with other indexer-key tails (`tails[0]` read,
    /// `tails[1]` written) and length: chained MTP draft steps attend it
    /// without moving the cache.
    pub fn view(&self, tails: [D<f32>; 2], len: usize) -> Self {
        Self {
            fmt: self.fmt,
            kv: self.kv.clone(),
            kv8: self.kv8.clone(),
            kv8s: self.kv8s.clone(),
            kv4: self.kv4.clone(),
            kv4s: self.kv4s.clone(),
            pooled: self.pooled.clone(),
            pooled8: self.pooled8.clone(),
            ik_tail: tails,
            cur: 0,
            len,
            max_seq: self.max_seq,
        }
    }

    /// Empties the cache (stale rows are never read past `len`).
    pub fn reset(&mut self) {
        self.cur = 0;
        self.len = 0;
    }
}

/// Rows of the score sub-block for `t_max` / `max_seq`: as many as fit in
/// `SCORE_BUDGET` (whole `PREP_BT` blocks, at least one), at most `t_max`
/// rounded up to a block.
pub fn score_rows(t_max: usize, max_seq: usize) -> usize {
    let groups = max_seq.div_ceil(IDX_RATIO);
    let fit = (SCORE_BUDGET / (groups * size_of::<f32>()) / PREP_BT * PREP_BT).max(PREP_BT);
    fit.min(t_max.next_multiple_of(PREP_BT))
}

const GQA: usize = NUM_HEADS / NUM_KV_HEADS;
const PART_ROWS: usize = SHORT_T_MAX * NUM_KV_HEADS * SPLITS;

/// Per-call scratch shared by the 10 QSA layers. Fields are B's to change;
/// keep `new` / `bytes`.
pub struct QsaScratch {
    /// Fused projection out `[t_max, QSA_PROJ_ROWS]` f32.
    pub proj: D<f32>,
    /// Indexer projection out `[t_max, IDX_PROJ_ROWS]` f32.
    pub idx: D<f32>,
    /// Normed + roped queries `[t_max, NUM_HEADS * HEAD_DIM]` f16.
    pub q: D<f16>,
    /// Normed + roped indexer queries `[t_max, IDX_HEADS * IDX_DIM]` f16.
    pub iq: D<f16>,
    /// Group scores of one row sub-block `[score_rows, max_seq / 4]` f32
    /// (row r = chunk row `row0 + r`).
    pub scores: D<f32>,
    /// Selected group ids `[t_max, IDX_TOPK]` i32 (ascending; −1 pads).
    /// Not written by a dense chunk.
    pub sel: D<i32>,
    /// Gated attention output `[t_max, NUM_HEADS * HEAD_DIM]` f16.
    pub o16: D<f16>,
    /// RoPE inverse frequencies `[ROPE_DIM / 2]` f32 (`config::rope_inv_freq`).
    pub inv_freq: D<f32>,
    /// M-RoPE table (`mrope_posf`, owner: vision agent V): i32 words 0..32 =
    /// the position axis of each rotary frequency (interleaved
    /// `mrope_section` [11, 11, 10]: j % 3 == 1 → H, j % 3 == 2 and j < 30
    /// → W, else T), then (T, H, W, 0) per cache slot below
    /// `StepParams::img_end`. Text only: just the 32 axis words + 1 slot
    /// ([`Self::enable_mrope`] sizes it for `max_seq` slots).
    pub rope: D<i32>,
    /// Split-K partials for `t <= SHORT_T_MAX`: row `(t * 2 + kvh) * SPLITS +
    /// s`; acc `[rows, 8, HEAD_DIM]`, running max / sum `[rows, 8]`.
    pub part_acc: D<f32>,
    pub part_m: D<f32>,
    pub part_l: D<f32>,
    /// Exact f16 K/V of the chunk's own rows `[4, t_max, HEAD_DIM]` (block
    /// `w * 2 + kvh`), written and read only for a quantized cache with
    /// `own == false`.
    pub kvc: D<f16>,
    /// Decode selection candidates (`qsa_topk_local`): keys / group ids
    /// `[SPLIT_T_MAX, chunks * DTOPK_KC]`, chunk lower bounds
    /// `[SPLIT_T_MAX, NT]`, and the merge's survivors (same shape as keys).
    pub cand_key: D<i32>,
    pub cand_id: D<i32>,
    pub cand_tau: D<i32>,
    pub surv_key: D<i32>,
    pub surv_id: D<i32>,
    /// `qsa_attend_fa` (sparse prefill): per BQ-row block, the union of the
    /// rows' selected groups and their row masks (`[t_max / BQ, BQ * 512]`
    /// flat), and the union sizes `[t_max / FA_BQ_MIN]` (`fa.rs`).
    pub ulist: D<i32>,
    pub umask: D<i32>,
    pub ucnt: D<i32>,
}

impl QsaScratch {
    pub fn new(stream: &Arc<Stream>, t_max: usize, max_seq: usize) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let nt = dtopk_chunks(max_seq).1;
        let s = Self {
            proj: a.zeros(&[t_max, QSA_PROJ_ROWS])?,
            idx: a.zeros(&[t_max, IDX_PROJ_ROWS])?,
            q: a.zeros(&[t_max, NUM_HEADS * HEAD_DIM])?,
            iq: a.zeros(&[t_max, IDX_HEADS * IDX_DIM])?,
            scores: a.zeros(&[score_rows(t_max, max_seq), max_seq.div_ceil(IDX_RATIO)])?,
            sel: a.zeros(&[t_max, IDX_TOPK])?,
            o16: a.zeros(&[t_max, NUM_HEADS * HEAD_DIM])?,
            inv_freq: a.upload(rope_inv_freq().to_vec(), &[ROPE_DIM / 2])?,
            rope: a.upload(mrope_table(1), &[MROPE_AXES + 4])?,
            part_acc: a.zeros(&[PART_ROWS, GQA, HEAD_DIM])?,
            part_m: a.zeros(&[PART_ROWS, GQA])?,
            part_l: a.zeros(&[PART_ROWS, GQA])?,
            kvc: a.zeros(&[4, t_max, HEAD_DIM])?,
            cand_key: a.zeros(&[SPLIT_T_MAX, dtopk_cstride(max_seq)])?,
            cand_id: a.zeros(&[SPLIT_T_MAX, dtopk_cstride(max_seq)])?,
            cand_tau: a.zeros(&[SPLIT_T_MAX, 2 * nt])?,
            surv_key: a.zeros(&[SPLIT_T_MAX, dtopk_cstride(max_seq)])?,
            surv_id: a.zeros(&[SPLIT_T_MAX, dtopk_cstride(max_seq)])?,
            ulist: a.zeros(&[fa::union_elems(t_max)])?,
            umask: a.zeros(&[fa::union_elems(t_max)])?,
            ucnt: a.zeros(&[t_max.next_multiple_of(16)])?,
        };
        debug_assert_eq!(a.bytes, Self::bytes(t_max, max_seq));
        Ok(s)
    }

    pub fn bytes(t_max: usize, max_seq: usize) -> usize {
        nbytes::<f32>(
            t_max * (QSA_PROJ_ROWS + IDX_PROJ_ROWS)
                + score_rows(t_max, max_seq) * max_seq.div_ceil(IDX_RATIO)
                + ROPE_DIM / 2
                + MROPE_AXES + 4
                + PART_ROWS * GQA * (HEAD_DIM + 2),
        ) + nbytes::<f16>(t_max * (2 * NUM_HEADS * HEAD_DIM + IDX_HEADS * IDX_DIM + 4 * HEAD_DIM))
            + nbytes::<i32>(t_max * IDX_TOPK)
            + nbytes::<i32>(SPLIT_T_MAX * (4 * dtopk_cstride(max_seq) + 2 * dtopk_chunks(max_seq).1))
            + nbytes::<i32>(2 * fa::union_elems(t_max) + t_max.next_multiple_of(16))
    }

    fn t_max(&self) -> usize {
        self.q.shape()[0] as usize
    }

    /// Sizes the M-RoPE table for `slots` cache slots (image input; the
    /// default holds 1). Device bytes added: [`Self::mrope_bytes`].
    pub fn enable_mrope(&mut self, stream: &Arc<Stream>, slots: usize) -> Result<()> {
        self.rope = Alloc::new(stream).upload(mrope_table(slots), &[MROPE_AXES + 4 * slots])?;
        Ok(())
    }

    /// Extra device bytes of `enable_mrope(slots)`.
    pub fn mrope_bytes(slots: usize) -> usize {
        nbytes::<i32>(4 * slots.saturating_sub(1))
    }
}

/// Words before the per-slot entries of `QsaScratch::rope`.
pub const MROPE_AXES: usize = ROPE_DIM / 2;

/// Position axis (0 T, 1 H, 2 W) of rotary frequency `j` (interleaved
/// M-RoPE, `mrope_section` [11, 11, 10]; transformers
/// `Qwen4MoeTextRotaryEmbedding.recomposition_frequencies`).
pub const fn mrope_axis(j: usize) -> i32 {
    match j % 3 {
        1 if j < 3 * 11 => 1,
        2 if j < 3 * 10 => 2,
        _ => 0,
    }
}

/// The axis words followed by `slots` zeroed slot entries.
fn mrope_table(slots: usize) -> Vec<i32> {
    let mut v = vec![0i32; MROPE_AXES + 4 * slots];
    for (j, a) in v[..MROPE_AXES].iter_mut().enumerate() {
        *a = mrope_axis(j);
    }
    v
}

/// The four norm weights QSA applies on the device (`+1` folded).
pub struct QsaNorms<'a> {
    pub q: &'a Tensor<f32>,
    pub k: &'a Tensor<f32>,
    pub iq: &'a Tensor<f32>,
    pub ik: &'a Tensor<f32>,
}

impl<'a> From<&'a QsaWeights> for QsaNorms<'a> {
    fn from(w: &'a QsaWeights) -> Self {
        Self { q: &w.q_norm, k: &w.k_norm, iq: &w.iq_norm, ik: &w.ik_norm }
    }
}

/// How `qsa_core` picks keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    /// Dense causal attention when every row sees ≤ 512 groups (identical
    /// result), indexer top-k otherwise.
    Auto,
    /// Always run the indexer scores and top-k (tests).
    Sparse,
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("kernel `{name}` failed: {e:?}")
}

/// `y = QSA(m)` for positions `pos0..pos0 + t` (`cache.len == pos0`): `m`
/// `[>= t, HIDDEN]` f16, `y` `[>= t, HIDDEN]` f32.
#[allow(clippy::too_many_arguments)]
pub fn qsa_block(
    ctx: &ExecutionContext,
    w: &QsaWeights,
    m: &Tensor<f16>,
    sp: &Tensor<i32>,
    pos0: usize,
    t: usize,
    cache: &mut QsaCache,
    sc: &QsaScratch,
    y: &Tensor<f32>,
) -> Result<()> {
    ensure!(cache.len == pos0, "qsa: cache holds {} positions, chunk starts at {pos0}", cache.len);
    linear_q8(ctx, &w.proj, m, t, &sc.proj)?;
    linear_f16(ctx, &w.indexer, IDX_PROJ_ROWS, m, t, &sc.idx)?;
    qsa_core(ctx, &QsaNorms::from(w), sp, pos0, t, cache, sc, Selection::Auto)?;
    linear_q8(ctx, &w.o_proj, &sc.o16, t, y)
}

/// Everything between the projections: from `sc.proj` / `sc.idx` (rows
/// `0..t`) to `sc.o16` (gated attention output, rows `0..t`), updating the
/// cache (K/V, pooled keys, tail; then `len = pos0 + t`, `cur` flipped).
#[allow(clippy::too_many_arguments)]
pub fn qsa_core(
    ctx: &ExecutionContext,
    n: &QsaNorms,
    sp: &Tensor<i32>,
    pos0: usize,
    t: usize,
    cache: &mut QsaCache,
    sc: &QsaScratch,
    selection: Selection,
) -> Result<()> {
    let max_seq = cache.max_seq();
    ensure!(cache.len == pos0, "qsa: cache holds {} positions, chunk starts at {pos0}", cache.len);
    ensure!(t >= 1 && t <= sc.t_max(), "qsa: chunk of {t} rows (t_max {})", sc.t_max());
    ensure!(pos0 + t <= max_seq, "qsa: positions up to {} exceed max_seq {max_seq}", pos0 + t);
    ensure!(sc.scores.shape()[1] as usize == max_seq.div_ceil(IDX_RATIO), "qsa: scratch built for another max_seq");
    qsa_prep_launch(ctx, n, sp, pos0, t, cache, sc)?;
    // Short chunks (decode, verify) always run the sparse chain, whose
    // launches do not depend on the position (scores grid sized for
    // max_seq; <= 512 visible groups select all), so one CUDA graph spans
    // the 2051-token boundary.
    let dense = selection == Selection::Auto && t > SPLIT_T_MAX && (pos0 + t) / IDX_RATIO <= IDX_TOPK;
    if !dense {
        qsa_select(ctx, sp, pos0, t, cache, sc)?;
    }
    if t > SHORT_T_MAX && fa::enabled() {
        fa::attend(ctx, sp, t, cache, sc, dense)?;
    } else {
        qsa_attend_launch(ctx, sp, pos0, t, cache, sc, dense)?;
    }
    cache.len = pos0 + t;
    cache.cur ^= 1;
    Ok(())
}

/// Rows of the indexer-key tail ring of speculative verify chunks
/// (`qsa_core_ring`): position `p`'s raw key in row `p % TAIL_RING`. A
/// multiple of 4, so a group's 4 rows are contiguous.
pub const TAIL_RING: usize = 20;
/// Most rows of a `qsa_core_ring` chunk (`t + 3 <= TAIL_RING`, rounded to the
/// GDN / PLE rings' 16).
pub const RING_T_MAX: usize = 16;
const _: () = assert!(TAIL_RING % IDX_RATIO == 0 && RING_T_MAX + IDX_RATIO - 1 <= TAIL_RING);

/// A zeroed `[TAIL_RING, IDX_DIM]` f32 tail ring.
pub fn tail_ring_new(stream: &Arc<Stream>) -> Result<D<f32>> {
    Alloc::new(stream).zeros(&[TAIL_RING, IDX_DIM])
}

pub fn tail_ring_bytes() -> usize {
    nbytes::<f32>(TAIL_RING * IDX_DIM)
}

/// The cache's ping-pong tail (`len % 4` raw keys of the unfinished group)
/// into `ring` at positions `4⌊len/4⌋ ..` (stream-ordered copy).
pub fn tail_ring_load(stream: &Arc<Stream>, cache: &QsaCache, ring: &Tensor<f32>) -> Result<()> {
    let r = (cache.len / IDX_RATIO * IDX_RATIO) % TAIL_RING;
    tail_copy(stream, super::dptr(ring) + (r * IDX_DIM * 4) as u64, super::dptr(&cache.ik_tail[cache.cur]))
}

/// `ring`'s unfinished group (positions `4⌊len/4⌋ ..`) back into the cache's
/// `ik_tail[cur]`.
pub fn tail_ring_store(stream: &Arc<Stream>, ring: &Tensor<f32>, cache: &QsaCache) -> Result<()> {
    let r = (cache.len / IDX_RATIO * IDX_RATIO) % TAIL_RING;
    tail_copy(stream, super::dptr(&cache.ik_tail[cache.cur]), super::dptr(ring) + (r * IDX_DIM * 4) as u64)
}

fn tail_copy(stream: &Arc<Stream>, dst: u64, src: u64) -> Result<()> {
    // SAFETY: both ranges are one group (IDX_RATIO rows) inside live tail
    // buffers; stream-ordered.
    unsafe { cutile::cuda_core::memcpy_dtod_async::<u8>(dst, src, IDX_RATIO * IDX_DIM * 4, stream) }
        .map_err(|e| anyhow!("qsa tail ring copy failed: {e:?}"))
}

/// `qsa_core` for a speculative verify chunk (`t <= RING_T_MAX`) at `pos0 =
/// cache.len` with the indexer-key tail in the position-indexed `ring`
/// (`qsa_pool_ring`): K/V rows, pooled keys and ring rows of positions
/// `pos0..pos0 + t`, selection + attention into `sc.o16` rows `< t`. The
/// cache does not move (`len`, `cur`): the commit of an accepted prefix
/// sets `len`; rejected rows are rewritten before anything reads them.
#[allow(clippy::too_many_arguments)]
pub fn qsa_core_ring(
    ctx: &ExecutionContext,
    n: &QsaNorms,
    sp: &Tensor<i32>,
    pos0: usize,
    t: usize,
    cache: &QsaCache,
    ring: &Tensor<f32>,
    sc: &QsaScratch,
) -> Result<()> {
    let max_seq = cache.max_seq();
    ensure!(cache.len == pos0, "qsa ring: cache holds {} positions, chunk starts at {pos0}", cache.len);
    ensure!(t >= 1 && t <= RING_T_MAX.min(sc.t_max()), "qsa ring: chunk of {t} rows");
    ensure!(pos0 + t <= max_seq, "qsa ring: positions up to {} exceed max_seq {max_seq}", pos0 + t);
    ensure!(ring.shape() == [TAIL_RING as i32, IDX_DIM as i32], "qsa ring: tail ring {:?}", ring.shape());
    prep_kernel(ctx, n, sp, t, cache, sc)?;
    let new_groups = (pos0 + t) / IDX_RATIO - pos0 / IDX_RATIO;
    let bg = if t <= SHORT_T_MAX { 1 } else { IDX_RATIO };
    unsafe {
        q4pdl!(qsa_pool_ring(&*cache.pooled, &*cache.pooled8, ring, &*sc.idx, n.ik, &*sc.inv_freq, &*sc.rope, sp, TAIL_RING as i32)
            .generics(vec![bg.to_string(), (IDX_RATIO * bg).to_string(), (cache.fmt.indexer_fp8 as i32).to_string()])
            .grid((new_groups.div_ceil(bg).max(1) as u32, 1, 1)))
            .execute(ctx)
    }
    .map_err(kerr("qsa_pool_ring"))?;
    super::verify::qsa_attend(ctx, sp, pos0, t, cache, sc)
}

/// `qsa_prep` + `qsa_pool`: q / iq, the cache's K/V rows and pooled keys, and
/// the new tail in `ik_tail[cur ^ 1]` (`cur` is not flipped here).
pub fn qsa_prep_launch(
    ctx: &ExecutionContext,
    n: &QsaNorms,
    sp: &Tensor<i32>,
    pos0: usize,
    t: usize,
    cache: &QsaCache,
    sc: &QsaScratch,
) -> Result<()> {
    prep_kernel(ctx, n, sp, t, cache, sc)?;
    let new_groups = (pos0 + t) / IDX_RATIO - pos0 / IDX_RATIO;
    // Verify chunks close at most 5 groups: 1-group tiles.
    let bg = if t <= SHORT_T_MAX { 1 } else { POOL_BG };
    unsafe {
        q4pdl!(qsa_pool(
            &*cache.pooled,
            &*cache.pooled8,
            &*cache.ik_tail[cache.cur ^ 1],
            &*cache.ik_tail[cache.cur],
            &*sc.idx,
            n.ik,
            &*sc.inv_freq,
            &*sc.rope,
            sp,
        )
        .generics(vec![bg.to_string(), (IDX_RATIO * bg).to_string(), (cache.fmt.indexer_fp8 as i32).to_string()])
        .grid((new_groups.div_ceil(bg).max(1) as u32, 1, 1)))
        .execute(ctx)
    }
    .map_err(kerr("qsa_pool"))?;
    Ok(())
}

/// `qsa_prep`: q / iq and the cache's K/V rows of the chunk.
fn prep_kernel(ctx: &ExecutionContext, n: &QsaNorms, sp: &Tensor<i32>, t: usize, cache: &QsaCache, sc: &QsaScratch) -> Result<()> {
    // Decode / verify rows (t <= 16) use a 4-row tile: the 16-row tile
    // spends 4-16x the work on masked rows (NVFP4 encode spills at 16).
    let bt = if t <= SHORT_T_MAX { SPLIT_T_MAX } else { PREP_BT };
    unsafe {
        q4pdl!(qsa_prep(
            &*sc.q,
            &*sc.iq,
            &*cache.kv,
            &*cache.kv8,
            &*cache.kv8s,
            &*cache.kv4,
            &*cache.kv4s,
            &*sc.kvc,
            &*sc.proj,
            &*sc.idx,
            n.q,
            n.k,
            n.iq,
            &*sc.inv_freq,
            &*sc.rope,
            sp,
            cache.max_seq() as i32,
            0,
        )
        .generics(vec![bt.to_string(), cache.fmt.kv.code().to_string(), (own_eff(cache, t) as i32).to_string()])
        .grid((t.div_ceil(bt) as u32, (NUM_HEADS + NUM_KV_HEADS + IDX_HEADS) as u32, 1)))
        .execute(ctx)
    }
    .map_err(kerr("qsa_prep"))?;

    Ok(())
}

/// Indexer scores + top-k for every row of the chunk, in score sub-blocks:
/// `sc.sel` rows `0..t`. Needs `qsa_prep_launch` first (pooled keys of the
/// chunk's own groups).
pub fn qsa_select(
    ctx: &ExecutionContext,
    sp: &Tensor<i32>,
    pos0: usize,
    t: usize,
    cache: &QsaCache,
    sc: &QsaScratch,
) -> Result<()> {
    if t <= SPLIT_T_MAX && dtopk_enabled() {
        // Decode / verify (PLAN_NEXT §N.6): scores, per-chunk local top-512,
        // merge. Launch shapes depend only on max_seq (graph capturable).
        qsa_scores_launch(ctx, sp, pos0, 0, t, cache, sc)?;
        let (nch, nt) = dtopk_chunks(cache.max_seq());
        let cstride = dtopk_cstride(cache.max_seq()) as i32;
        unsafe {
            q4pdl!(qsa_topk_local(&*sc.cand_key, &*sc.cand_id, &*sc.cand_tau, &*sc.scores, sp, cstride, nt as i32)
                .generics(vec![DTOPK_BN.to_string(), DTOPK_KC.to_string()])
                .grid((t as u32, nch as u32, 1)))
                .execute(ctx)
        }
        .map_err(kerr("qsa_topk_local"))?;
        unsafe {
            q4pdl!(qsa_topk_merge(&*sc.sel, &*sc.cand_key, &*sc.cand_id, &*sc.cand_tau, &*sc.surv_key, &*sc.surv_id, sp, cstride)
                .generics(vec![TOPK_BN.to_string(), DTOPK_KC.to_string(), nt.to_string()])
                .grid((t as u32, 1, 1)))
                .execute(ctx)
        }
        .map_err(kerr("qsa_topk_merge"))?;
        return Ok(());
    }
    if idx::applies(pos0, t) {
        return idx::select(ctx, sp, pos0, t, cache, sc);
    }
    qsa_select_scored(ctx, sp, pos0, t, cache, sc)
}

/// Prefill selection with materialized score rows: `qsa_scores` into the
/// score sub-block, then `qsa_topk` (8 radix passes over each row), per
/// sub-block of rows. `qsa_select` takes it for chunks the streaming path
/// (`idx`) does not cover; also the reference of `idx`'s exactness tests.
pub fn qsa_select_scored(
    ctx: &ExecutionContext,
    sp: &Tensor<i32>,
    pos0: usize,
    t: usize,
    cache: &QsaCache,
    sc: &QsaScratch,
) -> Result<()> {
    let sb = sc.scores.shape()[0] as usize;
    let mut row0 = 0;
    while row0 < t {
        let rows = sb.min(t - row0);
        qsa_scores_launch(ctx, sp, pos0, row0, rows, cache, sc)?;
        unsafe {
            q4pdl!(qsa_topk(&*sc.sel, &*sc.scores, sp, hint_free(row0))
                .generics(vec![TOPK_BN.to_string()])
                .grid((rows as u32, 1, 1)))
                .execute(ctx)
        }
        .map_err(kerr("qsa_topk"))?;
        row0 += rows;
    }
    Ok(())
}

/// Scores of chunk rows `row0..row0 + rows` (`rows <= sc.scores` rows,
/// `row0` a multiple of `PREP_BT`) into `sc.scores` rows `0..rows`; groups
/// past a row's visible count hold junk. Short blocks (`rows <=
/// SPLIT_T_MAX`) launch the grid for every group of `max_seq` (position
/// independent, for CUDA graphs); the kernel skips the invisible tiles.
pub fn qsa_scores_launch(
    ctx: &ExecutionContext,
    sp: &Tensor<i32>,
    pos0: usize,
    row0: usize,
    rows: usize,
    cache: &QsaCache,
    sc: &QsaScratch,
) -> Result<()> {
    ensure!(row0.is_multiple_of(PREP_BT) && rows <= sc.scores.shape()[0] as usize, "qsa_scores: rows {row0}+{rows}");
    let groups = if rows <= SPLIT_T_MAX { sc.scores.shape()[1] as usize } else { (pos0 + row0 + rows) / IDX_RATIO };
    if groups == 0 {
        return Ok(());
    }
    unsafe {
        q4pdl!(qsa_scores(&*sc.scores, &*sc.iq, &*cache.pooled, &*cache.pooled8, sp, hint_free(row0))
            .generics(vec![
                PREP_BT.to_string(),
                (IDX_HEADS * PREP_BT).to_string(),
                SCORE_BN.to_string(),
                (cache.fmt.indexer_fp8 as i32).to_string(),
            ])
            .grid((rows.div_ceil(PREP_BT) as u32, groups.div_ceil(SCORE_BN) as u32, 1)))
            .execute(ctx)
    }
    .map_err(kerr("qsa_scores"))?;
    Ok(())
}

/// Whether chunk rows read their own chunk's K/V from the (quantized)
/// cache. Decode / verify chunks (t <= SHORT_T_MAX) always do, as vLLM's
/// decode does (the ref's `kvnvfp4own` gate): the exact-copy path only
/// matters for prefill chunks and costs ~10 us/layer in decode attend.
/// (M2: with the exact copy, 8/16-row NVFP4 verify blocks differed from
/// decode by 1.5e-2 rel-L2.)
fn own_eff(cache: &QsaCache, t: usize) -> bool {
    cache.fmt.own || t <= SHORT_T_MAX
}

/// Gathered attention + output gate into `sc.o16` rows `0..t`. `dense`:
/// every key `<= pos` (only valid when no row sees more than 512 groups);
/// else the groups in `sc.sel` plus the tail.
pub fn qsa_attend_launch(
    ctx: &ExecutionContext,
    sp: &Tensor<i32>,
    _pos0: usize,
    t: usize,
    cache: &QsaCache,
    sc: &QsaScratch,
    dense: bool,
) -> Result<()> {
    let splits = if t <= SHORT_T_MAX { SPLITS } else { 1 };
    unsafe {
        q4pdl!(qsa_attend(
            &*sc.o16,
            &*sc.part_acc,
            &*sc.part_m,
            &*sc.part_l,
            &*sc.q,
            &*cache.kv,
            &*cache.kv8,
            &*cache.kv8s,
            &*cache.kv4,
            &*cache.kv4s,
            &*sc.kvc,
            &*sc.sel,
            &*sc.proj,
            sp,
            cache.max_seq() as i32,
            sc.t_max() as i32,
            dense as i32,
            splits as i32,
        )
        .generics(vec![
            ATTEND_BN.to_string(),
            ATTEND_NG.to_string(),
            cache.fmt.kv.code().to_string(),
            (own_eff(cache, t) as i32).to_string(),
        ])
        .grid((t as u32, NUM_KV_HEADS as u32, splits as u32)))
        .execute(ctx)
    }
    .map_err(kerr("qsa_attend"))?;
    if splits > 1 {
        unsafe {
            q4pdl!(qsa_merge(&*sc.o16, &*sc.part_acc, &*sc.part_m, &*sc.part_l, &*sc.proj)
                .generics(vec![SPLITS.to_string()])
                .grid((t as u32, NUM_HEADS as u32, 1)))
                .execute(ctx)
        }
        .map_err(kerr("qsa_merge"))?;
    }
    Ok(())
}

#[cutile::module]
pub mod qwen4_qsa_kernels {
    use cutile::core::*;

    /// Word `i` of the `StepParams` buffer (`super::super::StepParams`).
    fn sp_get(sp: &Tensor<i32, { [-1] }>, i: i32) -> i32 {
        let v: Tile<i32, { [1] }> = sp.partition(const_shape![1]).load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    fn imin(a: i32, b: i32) -> i32 {
        let t: Tile<i32, { [] }> = min_tile(scalar_to_tile(a), scalar_to_tile(b));
        tile_to_scalar(t)
    }

    fn sum_i32<const N: i32>(x: Tile<i32, { [N] }>) -> i32 {
        let s: Tile<i32, { [1] }> = reduce_sum(x, 0i32);
        tile_to_scalar(s.reshape(const_shape![]))
    }

    /// NeoX RoPE of one 64-dim block: `x1` = dims 0..32, `x2` = 32..64.
    /// `posf[r, 0, j]` is row r's position for frequency j (M-RoPE picks
    /// the T, H or W position per frequency; text rows have all three equal).
    fn rope_pair<const BT: i32>(
        x1: Tile<f32, { [BT, 1, 32] }>,
        x2: Tile<f32, { [BT, 1, 32] }>,
        posf: Tile<f32, { [BT, 1, 32] }>,
        invf: Tile<f32, { [1, 1, 32] }>,
    ) -> Tile<f32, { [BT, 2, 32] }> {
        let th: Tile<f32, { [BT, 1, 32] }> = posf * invf.broadcast(const_shape![BT, 1, 32]);
        let c: Tile<f32, { [BT, 1, 32] }> = cos(th);
        let s: Tile<f32, { [BT, 1, 32] }> = sin(th);
        let y1: Tile<f32, { [BT, 1, 32] }> = x1 * c - x2 * s;
        let y2: Tile<f32, { [BT, 1, 32] }> = x2 * c + x1 * s;
        let y: Tile<f32, { [BT, 2, 32] }> = cat(y1, y2, 1i32);
        y
    }

    /// `x · rsqrt(mean(x²) + 1e-6) · w` per row (`inv_w` = 1 / width).
    fn rms_rows<const BT: i32, const W: i32>(
        x: Tile<f32, { [BT, W] }>,
        w: Tile<f32, { [1, W] }>,
        inv_w: f32,
    ) -> Tile<f32, { [BT, W] }> {
        let ss: Tile<f32, { [BT] }> = reduce_sum(x * x, 1i32);
        let ss: Tile<f32, { [BT, 1] }> = ss.reshape(const_shape![BT, 1]);
        let iw: Tile<f32, { [BT, 1] }> = broadcast_scalar(inv_w, const_shape![BT, 1]);
        let eps: Tile<f32, { [BT, 1] }> = constant(1.0e-6f32, const_shape![BT, 1]);
        let r: Tile<f32, { [BT, 1] }> = rsqrt(ss * iw + eps, ftz::Disabled);
        x * r.broadcast(const_shape![BT, W]) * w.broadcast(const_shape![BT, W])
    }

    /// RMSNorm + partial RoPE of 256-wide rows (q / k heads).
    fn norm_rope_256<const BT: i32>(
        x: Tile<f32, { [BT, 256] }>,
        w: Tile<f32, { [1, 256] }>,
        posf: Tile<f32, { [BT, 1, 32] }>,
        invf: Tile<f32, { [1, 1, 32] }>,
    ) -> Tile<f32, { [BT, 256] }> {
        let xn: Tile<f32, { [BT, 256] }> = rms_rows::<BT, 256>(x, w, 0.00390625f32);
        let x3: Tile<f32, { [BT, 8, 32] }> = xn.reshape(const_shape![BT, 8, 32]);
        let z: Tile<i32, { [] }> = scalar_to_tile(0i32);
        let x1: Tile<f32, { [BT, 1, 32] }> = extract(x3, [z, scalar_to_tile(0i32), z]);
        let x2: Tile<f32, { [BT, 1, 32] }> = extract(x3, [z, scalar_to_tile(1i32), z]);
        let r0: Tile<f32, { [BT, 2, 32] }> = rope_pair::<BT>(x1, x2, posf, invf);
        let r1: Tile<f32, { [BT, 2, 32] }> = extract(x3, [z, scalar_to_tile(1i32), z]);
        let r2: Tile<f32, { [BT, 2, 32] }> = extract(x3, [z, scalar_to_tile(2i32), z]);
        let r3: Tile<f32, { [BT, 2, 32] }> = extract(x3, [z, scalar_to_tile(3i32), z]);
        let a: Tile<f32, { [BT, 4, 32] }> = cat(r0, r1, 1i32);
        let b: Tile<f32, { [BT, 4, 32] }> = cat(r2, r3, 1i32);
        let o: Tile<f32, { [BT, 8, 32] }> = cat(a, b, 1i32);
        o.reshape(const_shape![BT, 256])
    }

    /// RMSNorm + partial RoPE of 128-wide rows (indexer q heads, pooled keys).
    fn norm_rope_128<const BT: i32>(
        x: Tile<f32, { [BT, 128] }>,
        w: Tile<f32, { [1, 128] }>,
        posf: Tile<f32, { [BT, 1, 32] }>,
        invf: Tile<f32, { [1, 1, 32] }>,
    ) -> Tile<f32, { [BT, 128] }> {
        let xn: Tile<f32, { [BT, 128] }> = rms_rows::<BT, 128>(x, w, 0.0078125f32);
        let x3: Tile<f32, { [BT, 4, 32] }> = xn.reshape(const_shape![BT, 4, 32]);
        let z: Tile<i32, { [] }> = scalar_to_tile(0i32);
        let x1: Tile<f32, { [BT, 1, 32] }> = extract(x3, [z, scalar_to_tile(0i32), z]);
        let x2: Tile<f32, { [BT, 1, 32] }> = extract(x3, [z, scalar_to_tile(1i32), z]);
        let r0: Tile<f32, { [BT, 2, 32] }> = rope_pair::<BT>(x1, x2, posf, invf);
        let r1: Tile<f32, { [BT, 2, 32] }> = extract(x3, [z, scalar_to_tile(1i32), z]);
        let o: Tile<f32, { [BT, 4, 32] }> = cat(r0, r1, 1i32);
        o.reshape(const_shape![BT, 128])
    }

    fn load_invf(inv_freq: &Tensor<f32, { [-1] }>) -> Tile<f32, { [1, 1, 32] }> {
        let f: Tile<f32, { [32] }> = inv_freq.partition(const_shape![32]).load([0i32]);
        f.reshape(const_shape![1, 1, 32])
    }

    /// M-RoPE positions `[BT, 1, 32]` (f32) of the cache slots `p`, per
    /// rotary frequency (`QsaScratch::rope`: words 0..32 = the axis of each
    /// frequency, 0 T / 1 H / 2 W; slot s's (T, H, W) at word 32 + 4s).
    /// Slots below `StepParams::img_end` (word 18) read the table; later
    /// slots are text at `s + rope_delta` (word 19) on all three axes. With
    /// no image (both words 0) every frequency gets `itof(s)`: the plain
    /// RoPE, bit for bit.
    fn mrope_posf<const BT: i32>(
        rope: &Tensor<i32, { [-1] }>,
        step: &Tensor<i32, { [-1] }>,
        p: Tile<i32, { [BT] }>,
    ) -> Tile<f32, { [BT, 1, 32] }> {
        let img_end: i32 = sp_get(step, 18i32);
        let delta: i32 = sp_get(step, 19i32);
        let pt: Tile<i32, { [BT] }> = p + broadcast_scalar(delta, const_shape![BT]);
        let in_tab: Tile<bool, { [BT] }> = lt_tile(p, broadcast_scalar(img_end, const_shape![BT]));
        // Row r of the [*, 4] view is word 4r: slot s at row s + 8.
        let trow: Tile<i32, { [BT] }> = p + constant(8i32, const_shape![BT]);
        let tab: Tile<i32, { [BT, 4] }> = gather_rows::<i32, BT, 4>(rope.as_ptr(), trow, in_tab);
        let z: Tile<i32, { [] }> = scalar_to_tile(0i32);
        let ct: Tile<i32, { [BT, 1] }> = extract(tab, [z, scalar_to_tile(0i32)]);
        let ch: Tile<i32, { [BT, 1] }> = extract(tab, [z, scalar_to_tile(1i32)]);
        let cw: Tile<i32, { [BT, 1] }> = extract(tab, [z, scalar_to_tile(2i32)]);
        let pt2: Tile<i32, { [BT, 1] }> = pt.reshape(const_shape![BT, 1]);
        let in2: Tile<bool, { [BT, 1] }> = in_tab.reshape(const_shape![BT, 1]);
        let ft: Tile<f32, { [BT, 1] }> = itof(select(in2, ct, pt2), rounding::NearestEven);
        let fh: Tile<f32, { [BT, 1] }> = itof(select(in2, ch, pt2), rounding::NearestEven);
        let fw: Tile<f32, { [BT, 1] }> = itof(select(in2, cw, pt2), rounding::NearestEven);
        let axis: Tile<i32, { [32] }> = rope.partition(const_shape![32]).load([0i32]);
        let ax: Tile<i32, { [BT, 1, 32] }> = axis.reshape(const_shape![1, 1, 32]).broadcast(const_shape![BT, 1, 32]);
        let one: Tile<i32, { [BT, 1, 32] }> = constant(1i32, const_shape![BT, 1, 32]);
        let two: Tile<i32, { [BT, 1, 32] }> = constant(2i32, const_shape![BT, 1, 32]);
        let bt: Tile<f32, { [BT, 1, 32] }> = ft.reshape(const_shape![BT, 1, 1]).broadcast(const_shape![BT, 1, 32]);
        let bh: Tile<f32, { [BT, 1, 32] }> = fh.reshape(const_shape![BT, 1, 1]).broadcast(const_shape![BT, 1, 32]);
        let bw: Tile<f32, { [BT, 1, 32] }> = fw.reshape(const_shape![BT, 1, 1]).broadcast(const_shape![BT, 1, 32]);
        let th: Tile<f32, { [BT, 1, 32] }> = select(eq_tile(ax, one), bh, bt);
        select(eq_tile(ax, two), bw, th)
    }

    /// Masked scatter of a `[R, C]` tile to `base[row[r] * C + c]`.
    fn scatter_rows<E: ElementType, const R: i32, const C: i32>(
        base: *const E,
        x: Tile<E, { [R, C] }>,
        row: Tile<i32, { [R] }>,
        live: Tile<bool, { [R] }>,
    ) {
        let col: Tile<i32, { [C] }> = iota(const_shape![C]);
        let col2: Tile<i32, { [R, C] }> = col.reshape(const_shape![1, C]).broadcast(const_shape![R, C]);
        let row2: Tile<i32, { [R, C] }> = row.reshape(const_shape![R, 1]).broadcast(const_shape![R, C]);
        let cc: Tile<i32, { [R, C] }> = broadcast_scalar(C, const_shape![R, C]);
        let off: Tile<i32, { [R, C] }> = row2 * cc + col2;
        let live2: Tile<bool, { [R, C] }> = live.reshape(const_shape![R, 1]).broadcast(const_shape![R, C]);
        let b: PointerTile<*const E, { [] }> = pointer_to_tile(base);
        let b1: PointerTile<*const E, { [1, 1] }> = b.reshape(const_shape![1, 1]);
        let b2: PointerTile<*const E, { [R, C] }> = b1.broadcast(const_shape![R, C]);
        let pc: PointerTile<*const E, { [R, C] }> = addptr_tile(b2, off);
        let pm: PointerTile<*mut E, { [R, C] }> = cast_tile_mut(pc);
        // SAFETY: callers pass rows inside the tensor behind `base`.
        let _s: Token =
            unsafe { store_ptr_tko(pm, x, ordering::Relaxed, Some(scope::Device), Some(live2), None, Latency::<0>) };
    }

    /// Masked gather of a `[R, C]` tile from `base[row[r] * C + c]` (dead
    /// rows unspecified: callers select them away).
    fn gather_rows<E: ElementType, const R: i32, const C: i32>(
        base: *const E,
        row: Tile<i32, { [R] }>,
        live: Tile<bool, { [R] }>,
    ) -> Tile<E, { [R, C] }> {
        let col: Tile<i32, { [C] }> = iota(const_shape![C]);
        let col2: Tile<i32, { [R, C] }> = col.reshape(const_shape![1, C]).broadcast(const_shape![R, C]);
        let row2: Tile<i32, { [R, C] }> = row.reshape(const_shape![R, 1]).broadcast(const_shape![R, C]);
        let cc: Tile<i32, { [R, C] }> = broadcast_scalar(C, const_shape![R, C]);
        let off: Tile<i32, { [R, C] }> = row2 * cc + col2;
        let live2: Tile<bool, { [R, C] }> = live.reshape(const_shape![R, 1]).broadcast(const_shape![R, C]);
        let b: PointerTile<*const E, { [] }> = pointer_to_tile(base);
        let b1: PointerTile<*const E, { [1, 1] }> = b.reshape(const_shape![1, 1]);
        let b2: PointerTile<*const E, { [R, C] }> = b1.broadcast(const_shape![R, C]);
        let pc: PointerTile<*const E, { [R, C] }> = addptr_tile(b2, off);
        // SAFETY: live rows are inside the tensor behind `base`.
        let (x, _t): (Tile<E, { [R, C] }>, Token) =
            unsafe { load_ptr_tko(pc, ordering::Relaxed, Some(scope::Device), Some(live2), None, None, Latency::<0>) };
        x
    }

    /// int8 codes of `[R, 256]` f32 rows, one f16 scale per 64: `d =
    /// f16(amax / 127)`, code = round half away from zero of `|x| / d`
    /// computed exactly (no `true_div`, clamped before `ftoi`; Inkling's
    /// `kv_conv_cache` rule), sign applied after.
    fn int8_encode<const R: i32>(x: Tile<f32, { [R, 256] }>) -> (Tile<i8, { [R, 256] }>, Tile<f16, { [R, 4] }>) {
        let y3: Tile<f32, { [R, 4, 64] }> = x.reshape(const_shape![R, 4, 64]);
        let ay: Tile<f32, { [R, 4, 64] }> = absf(y3);
        let amax: Tile<f32, { [R, 4] }> = reduce_max(ay, 2i32);
        let c127: Tile<f32, { [R, 4] }> = constant(127.0f32, const_shape![R, 4]);
        let d16: Tile<f16, { [R, 4] }> = convert_tile(amax / c127);
        let d: Tile<f32, { [R, 4] }> = convert_tile(d16);
        let zero2: Tile<f32, { [R, 4] }> = constant(0.0f32, const_shape![R, 4]);
        let one2: Tile<f32, { [R, 4] }> = constant(1.0f32, const_shape![R, 4]);
        let d_safe: Tile<f32, { [R, 4] }> = select(gt_tile(d, zero2), d, one2);
        let db: Tile<f32, { [R, 4, 64] }> = d_safe.reshape(const_shape![R, 4, 1]).broadcast(const_shape![R, 4, 64]);
        let ax: Tile<f32, { [R, 4, 64] }> = ay / db;
        let zero3: Tile<f32, { [R, 4, 64] }> = constant(0.0f32, const_shape![R, 4, 64]);
        let one3: Tile<f32, { [R, 4, 64] }> = constant(1.0f32, const_shape![R, 4, 64]);
        let half3: Tile<f32, { [R, 4, 64] }> = constant(0.5f32, const_shape![R, 4, 64]);
        let max3: Tile<f32, { [R, 4, 64] }> = constant(127.0f32, const_shape![R, 4, 64]);
        let axc: Tile<f32, { [R, 4, 64] }> = min_tile(ax, max3);
        let ti: Tile<i32, { [R, 4, 64] }> = ftoi(axc, rounding::NearestIntToZero);
        let tr: Tile<f32, { [R, 4, 64] }> = itof(ti, rounding::NearestEven);
        let r: Tile<f32, { [R, 4, 64] }> = tr + select(ge_tile(axc - tr, half3), one3, zero3);
        let r: Tile<f32, { [R, 4, 64] }> = r - select(gt_tile((r - half3) * db, ay), one3, zero3);
        let up_ok: Tile<bool, { [R, 4, 64] }> = lt_tile(r, max3);
        let r: Tile<f32, { [R, 4, 64] }> = r + select(up_ok, select(ge_tile(ay, (r + half3) * db), one3, zero3), zero3);
        let dpos: Tile<bool, { [R, 4, 64] }> =
            gt_tile(d.reshape(const_shape![R, 4, 1]).broadcast(const_shape![R, 4, 64]), zero3);
        let r: Tile<f32, { [R, 4, 64] }> = select(dpos, r, zero3);
        let rs: Tile<f32, { [R, 4, 64] }> = select(lt_tile(y3, zero3), zero3 - r, r);
        let codes: Tile<i8, { [R, 4, 64] }> = ftoi(rs, rounding::NearestIntToZero);
        (codes.reshape(const_shape![R, 256]), d16)
    }

    /// NVFP4 QAT rows (vLLM `qsa_nvfp4._store_qat_row`): per 16 values
    /// `s = e4m3(clamp(amax * (1/6), 2^-9, 448))` (RNE), E2M1 code = number
    /// of midpoints passed (strict at 0.25/1.25/2.5/5, inclusive at
    /// 0.75/1.75/3.5: round to nearest even, saturating at 6), sign bit 3
    /// from the f32 sign bit. Returns packed bytes (even dim in the low
    /// nibble) `[R, 128]` and scale bytes `[R, 16]`.
    fn nvfp4_encode<const R: i32>(x: Tile<f32, { [R, 256] }>) -> (Tile<u8, { [R, 128] }>, Tile<u8, { [R, 16] }>) {
        let g: Tile<f32, { [R, 16, 16] }> = x.reshape(const_shape![R, 16, 16]);
        let a: Tile<f32, { [R, 16, 16] }> = absf(g);
        let amax: Tile<f32, { [R, 16] }> = reduce_max(a, 2i32);
        let sixth: Tile<f32, { [R, 16] }> = constant(0.16666667f32, const_shape![R, 16]);
        let lo: Tile<f32, { [R, 16] }> = constant(0.001953125f32, const_shape![R, 16]);
        let hi: Tile<f32, { [R, 16] }> = constant(448.0f32, const_shape![R, 16]);
        let s: Tile<f32, { [R, 16] }> = min_tile(max_tile(amax * sixth, lo), hi);
        let s8: Tile<f8e4m3fn, { [R, 16] }> = convert_tile(s);
        let sf: Tile<f32, { [R, 16] }> = convert_tile(s8);
        let sb: Tile<f32, { [R, 16, 16] }> = sf.reshape(const_shape![R, 16, 1]).broadcast(const_shape![R, 16, 16]);
        let one: Tile<i32, { [R, 16, 16] }> = constant(1i32, const_shape![R, 16, 16]);
        let zero: Tile<i32, { [R, 16, 16] }> = constant(0i32, const_shape![R, 16, 16]);
        let c025: Tile<f32, { [R, 16, 16] }> = constant(0.25f32, const_shape![R, 16, 16]);
        let c075: Tile<f32, { [R, 16, 16] }> = constant(0.75f32, const_shape![R, 16, 16]);
        let c125: Tile<f32, { [R, 16, 16] }> = constant(1.25f32, const_shape![R, 16, 16]);
        let c175: Tile<f32, { [R, 16, 16] }> = constant(1.75f32, const_shape![R, 16, 16]);
        let c250: Tile<f32, { [R, 16, 16] }> = constant(2.5f32, const_shape![R, 16, 16]);
        let c350: Tile<f32, { [R, 16, 16] }> = constant(3.5f32, const_shape![R, 16, 16]);
        let c500: Tile<f32, { [R, 16, 16] }> = constant(5.0f32, const_shape![R, 16, 16]);
        let code: Tile<i32, { [R, 16, 16] }> = select(gt_tile(a, c025 * sb), one, zero)
            + select(ge_tile(a, c075 * sb), one, zero)
            + select(gt_tile(a, c125 * sb), one, zero)
            + select(ge_tile(a, c175 * sb), one, zero)
            + select(gt_tile(a, c250 * sb), one, zero)
            + select(ge_tile(a, c350 * sb), one, zero)
            + select(gt_tile(a, c500 * sb), one, zero);
        let bits: Tile<i32, { [R, 16, 16] }> = bitcast(g);
        let eight: Tile<i32, { [R, 16, 16] }> = constant(8i32, const_shape![R, 16, 16]);
        let code: Tile<i32, { [R, 16, 16] }> = code + select(lt_tile(bits, zero), eight, zero);
        let c3: Tile<i32, { [R, 128, 2] }> = code.reshape(const_shape![R, 128, 2]);
        let z: Tile<i32, { [] }> = scalar_to_tile(0i32);
        let lo_n: Tile<i32, { [R, 128, 1] }> = extract(c3, [z, z, scalar_to_tile(0i32)]);
        let hi_n: Tile<i32, { [R, 128, 1] }> = extract(c3, [z, z, scalar_to_tile(1i32)]);
        let c16: Tile<i32, { [R, 128, 1] }> = constant(16i32, const_shape![R, 128, 1]);
        let byte: Tile<i32, { [R, 128, 1] }> = lo_n + hi_n * c16;
        let b8: Tile<u8, { [R, 128, 1] }> = trunci(byte, overflow::NoUnsignedWrap);
        let sbytes: Tile<u8, { [R, 16] }> = bitcast(s8);
        (b8.reshape(const_shape![R, 128]), sbytes)
    }

    /// Writes `[R, 256]` f32 rows to cache rows `row` (live rows only) in
    /// format KVF: 0 f16 → `kv`, 1 int8 → `kv8` + `kv8s`, 2 NVFP4 → `kv4` +
    /// `kv4s` (row r of every tensor is row `row[r]` of its `[4·max_seq, _]`
    /// view).
    fn store_kv<const R: i32, const KVF: i32>(
        kv: &Tensor<f16, { [-1, -1, -1] }>,
        kv8: &Tensor<i8, { [-1, -1, -1] }>,
        kv8s: &Tensor<f16, { [-1, -1, -1] }>,
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        x: Tile<f32, { [R, 256] }>,
        row: Tile<i32, { [R] }>,
        live: Tile<bool, { [R] }>,
    ) {
        if KVF == 0i32 {
            let x16: Tile<f16, { [R, 256] }> = convert_tile(x);
            scatter_rows::<f16, R, 256>(kv.as_ptr(), x16, row, live);
        }
        if KVF == 1i32 {
            let (c, d): (Tile<i8, { [R, 256] }>, Tile<f16, { [R, 4] }>) = int8_encode::<R>(x);
            scatter_rows::<i8, R, 256>(kv8.as_ptr(), c, row, live);
            scatter_rows::<f16, R, 4>(kv8s.as_ptr(), d, row, live);
        }
        if KVF == 2i32 {
            let (c, sc): (Tile<u8, { [R, 128] }>, Tile<u8, { [R, 16] }>) = nvfp4_encode::<R>(x);
            scatter_rows::<u8, R, 128>(kv4.as_ptr(), c, row, live);
            scatter_rows::<u8, R, 16>(kv4s.as_ptr(), sc, row, live);
        }
    }

    /// `[R, 256]` f16 K or V rows `row` (live rows; others zero) of a cache
    /// in format KVF. Dequantization is exact in f16: int8 code × f16 scale
    /// is rounded once (as a dequant in f32 then f16), E2M1 × e4m3 is
    /// representable.
    /// Packed e2m1 pairs (low nibble = even element) to f16 by integer bit
    /// assembly (exact: every e2m1 value is an f16).
    fn e2m1_to_f16<const R: i32>(c: Tile<u8, { [R, 128] }>) -> Tile<f16, { [R, 256] }> {
        let x: Tile<i32, { [R, 128] }> = exti(c);
        let c15: Tile<i32, { [R, 128] }> = constant(15i32, const_shape![R, 128]);
        let c4: Tile<i32, { [R, 128] }> = constant(4i32, const_shape![R, 128]);
        let lo: Tile<i32, { [R, 128] }> = x & c15;
        let hi: Tile<i32, { [R, 128] }> = (x >> c4) & c15;
        let n: Tile<i32, { [R, 128, 2] }> =
            cat(lo.reshape(const_shape![R, 128, 1]), hi.reshape(const_shape![R, 128, 1]), 2i32);
        let n: Tile<i32, { [R, 256] }> = n.reshape(const_shape![R, 256]);
        let k1: Tile<i32, { [R, 256] }> = constant(1i32, const_shape![R, 256]);
        let k2: Tile<i32, { [R, 256] }> = constant(2i32, const_shape![R, 256]);
        let k7: Tile<i32, { [R, 256] }> = constant(7i32, const_shape![R, 256]);
        let k8: Tile<i32, { [R, 256] }> = constant(8i32, const_shape![R, 256]);
        let k9: Tile<i32, { [R, 256] }> = constant(9i32, const_shape![R, 256]);
        let k10: Tile<i32, { [R, 256] }> = constant(10i32, const_shape![R, 256]);
        let k12: Tile<i32, { [R, 256] }> = constant(12i32, const_shape![R, 256]);
        let k14: Tile<i32, { [R, 256] }> = constant(14i32, const_shape![R, 256]);
        let half: Tile<i32, { [R, 256] }> = constant(14336i32, const_shape![R, 256]);
        let z: Tile<i32, { [R, 256] }> = constant(0i32, const_shape![R, 256]);
        let m: Tile<i32, { [R, 256] }> = n & k7;
        let norm: Tile<i32, { [R, 256] }> = (((m >> k1) + k14) << k10) + ((m & k1) << k9);
        let mag: Tile<i32, { [R, 256] }> = select(ge_tile(m, k2), norm, select(eq_tile(m, k1), half, z));
        let bits: Tile<i32, { [R, 256] }> = mag + ((n & k8) << k12);
        let b16: Tile<i16, { [R, 256] }> = trunci(bits, overflow::NoUnsignedWrap);
        bitcast(b16)
    }

    fn load_kv<const R: i32, const KVF: i32>(
        kv: &Tensor<f16, { [-1, -1, -1] }>,
        kv8: &Tensor<i8, { [-1, -1, -1] }>,
        kv8s: &Tensor<f16, { [-1, -1, -1] }>,
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        row: Tile<i32, { [R] }>,
        live: Tile<bool, { [R] }>,
    ) -> Tile<f16, { [R, 256] }> {
        let zf: Tile<f32, { [R, 256] }> = constant(0.0f32, const_shape![R, 256]);
        let zero: Tile<f16, { [R, 256] }> = convert_tile(zf);
        let mut x: Tile<f16, { [R, 256] }> = zero;
        if KVF == 0i32 {
            x = gather_rows::<f16, R, 256>(kv.as_ptr(), row, live);
        }
        if KVF == 1i32 {
            let c: Tile<i8, { [R, 256] }> = gather_rows::<i8, R, 256>(kv8.as_ptr(), row, live);
            let d: Tile<f16, { [R, 4] }> = gather_rows::<f16, R, 4>(kv8s.as_ptr(), row, live);
            let c3: Tile<i8, { [R, 4, 64] }> = c.reshape(const_shape![R, 4, 64]);
            let cf: Tile<f16, { [R, 4, 64] }> = convert_tile(c3);
            let v: Tile<f16, { [R, 4, 64] }> = cf * d.reshape(const_shape![R, 4, 1]).broadcast(const_shape![R, 4, 64]);
            x = v.reshape(const_shape![R, 256]);
        }
        if KVF == 2i32 {
            let c: Tile<u8, { [R, 128] }> = gather_rows::<u8, R, 128>(kv4.as_ptr(), row, live);
            let sb: Tile<u8, { [R, 16] }> = gather_rows::<u8, R, 16>(kv4s.as_ptr(), row, live);
            let cf: Tile<f16, { [R, 256] }> = e2m1_to_f16::<R>(c);
            let s8: Tile<f8e4m3fn, { [R, 16] }> = bitcast(sb);
            let sf: Tile<f16, { [R, 16] }> = convert_tile(s8);
            let c3: Tile<f16, { [R, 16, 16] }> = cf.reshape(const_shape![R, 16, 16]);
            let v: Tile<f16, { [R, 16, 16] }> = c3 * sf.reshape(const_shape![R, 16, 1]).broadcast(const_shape![R, 16, 16]);
            x = v.reshape(const_shape![R, 256]);
        }
        let live2: Tile<bool, { [R, 256] }> = live.reshape(const_shape![R, 1]).broadcast(const_shape![R, 256]);
        select(live2, x, zero)
    }

    /// q / k / v / iq for BT chunk rows. Grid: (⌈T/BT⌉, 22): j < 16 query
    /// head j → `q_out[t, j*256..]`; j = 16, 17 kv head j−16: normed + roped
    /// K and raw V (from f32) into cache rows `(w*2 + kvh)*max_seq + pos0 + t`
    /// (rows `t < t_len`) in format KVF (`store_kv`), plus exact f16 copies
    /// into `kvc[w*2 + kvh, t]` when KVF != 0 and OWN == 0; j = 18..21
    /// indexer head j−18 → `iq_out[t, (j−18)*128..]`. `proj` `[t_max,
    /// 9216]`, `idx` `[t_max, 640]`. `zero` = 0.
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_prep<const BT: i32, const KVF: i32, const OWN: i32>(
        q_out: &Tensor<f16, { [-1, -1] }>,
        iq_out: &Tensor<f16, { [-1, -1] }>,
        kv: &Tensor<f16, { [-1, -1, -1] }>,
        kv8: &Tensor<i8, { [-1, -1, -1] }>,
        kv8s: &Tensor<f16, { [-1, -1, -1] }>,
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        kvc: &Tensor<f16, { [-1, -1, -1] }>,
        proj: &Tensor<f32, { [-1, -1] }>,
        idx: &Tensor<f32, { [-1, -1] }>,
        q_norm: &Tensor<f32, { [-1] }>,
        k_norm: &Tensor<f32, { [-1] }>,
        iq_norm: &Tensor<f32, { [-1] }>,
        inv_freq: &Tensor<f32, { [-1] }>,
        rope: &Tensor<i32, { [-1] }>,
        step: &Tensor<i32, { [-1] }>,
        max_seq: i32,
        zero: i32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { q_out.set_token(gtok); iq_out.set_token(gtok); kv.set_token(gtok); kv8.set_token(gtok); kv8s.set_token(gtok); kv4.set_token(gtok); kv4s.set_token(gtok); kvc.set_token(gtok); proj.set_token(gtok); idx.set_token(gtok); rope.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        // `StepParams` words 0 (pos0) and 1 (t).
        let pos0: i32 = sp_get(step, 0i32);
        let t_len: i32 = sp_get(step, 1i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tb: i32 = pid.0;
        // `+ zero` (a runtime 0): the y grid spans q_out, the cache and
        // iq_out, so no launch check ties it to q_out's 16 column tiles.
        let j: i32 = pid.1 + zero;
        let rows: Tile<i32, { [BT] }> = iota(const_shape![BT]);
        let rows: Tile<i32, { [BT] }> = rows + broadcast_scalar(tb * BT, const_shape![BT]);
        let p: Tile<i32, { [BT] }> = rows + broadcast_scalar(pos0, const_shape![BT]);
        let posf: Tile<f32, { [BT, 1, 32] }> = mrope_posf::<BT>(rope, step, p);
        let invf: Tile<f32, { [1, 1, 32] }> = load_invf(inv_freq);
        if j < 16i32 {
            let x: Tile<f32, { [BT, 256] }> = proj.partition(const_shape![BT, 256]).load([tb, 2i32 * j]);
            let w: Tile<f32, { [256] }> = q_norm.partition(const_shape![256]).load([0i32]);
            let y: Tile<f32, { [BT, 256] }> = norm_rope_256::<BT>(x, w.reshape(const_shape![1, 256]), posf, invf);
            let y16: Tile<f16, { [BT, 256] }> = convert_tile(y);
            let mut op = unsafe { q_out.partition_full_mut(const_shape![BT, 256]) };
            op.store(y16, [tb, j]);
        } else {
            if j < 18i32 {
                let kh: i32 = j - 16i32;
                let x: Tile<f32, { [BT, 256] }> = proj.partition(const_shape![BT, 256]).load([tb, 32i32 + kh]);
                let w: Tile<f32, { [256] }> = k_norm.partition(const_shape![256]).load([0i32]);
                let y: Tile<f32, { [BT, 256] }> =
                    norm_rope_256::<BT>(x, w.reshape(const_shape![1, 256]), posf, invf);
                let xv: Tile<f32, { [BT, 256] }> = proj.partition(const_shape![BT, 256]).load([tb, 34i32 + kh]);
                let tl: Tile<i32, { [BT] }> = broadcast_scalar(t_len, const_shape![BT]);
                let live: Tile<bool, { [BT] }> = lt_tile(rows, tl);
                let krow: Tile<i32, { [BT] }> = p + broadcast_scalar(kh * max_seq, const_shape![BT]);
                let vrow: Tile<i32, { [BT] }> = p + broadcast_scalar((2i32 + kh) * max_seq, const_shape![BT]);
                store_kv::<BT, KVF>(kv, kv8, kv8s, kv4, kv4s, y, krow, live);
                store_kv::<BT, KVF>(kv, kv8, kv8s, kv4, kv4s, xv, vrow, live);
                if KVF != 0i32 {
                    if OWN == 0i32 {
                        let k16: Tile<f16, { [BT, 256] }> = convert_tile(y);
                        let v16: Tile<f16, { [BT, 256] }> = convert_tile(xv);
                        let mut cp = unsafe { kvc.partition_full_mut(const_shape![1, BT, 256]) };
                        cp.store(k16.reshape(const_shape![1, BT, 256]), [kh, tb, 0i32]);
                        cp.store(v16.reshape(const_shape![1, BT, 256]), [2i32 + kh, tb, 0i32]);
                    }
                }
            } else {
                let h: i32 = j - 18i32;
                let x: Tile<f32, { [BT, 128] }> = idx.partition(const_shape![BT, 128]).load([tb, h]);
                let w: Tile<f32, { [128] }> = iq_norm.partition(const_shape![128]).load([0i32]);
                let y: Tile<f32, { [BT, 128] }> =
                    norm_rope_128::<BT>(x, w.reshape(const_shape![1, 128]), posf, invf);
                let y16: Tile<f16, { [BT, 128] }> = convert_tile(y);
                let mut op = unsafe { iq_out.partition_full_mut(const_shape![BT, 128]) };
                op.store(y16, [tb, h]);
            }
        }
    }

    /// Raw indexer keys of positions `p` (`[BR]`, `ok` lanes only) as
    /// `[BR, 128]`: chunk row `p − pos0` of `idx` (cols 512..640) when `p >=
    /// pos0`, else row `p − tail0` of `tail` (the unfinished group the chunk
    /// continues). Other lanes are zero.
    fn raw_ik<const BR: i32>(
        idx: &Tensor<f32, { [-1, -1] }>,
        tail: &Tensor<f32, { [-1, -1] }>,
        p: Tile<i32, { [BR] }>,
        ok: Tile<bool, { [BR] }>,
        pos0: i32,
        tail0: i32,
    ) -> Tile<f32, { [BR, 128] }> {
        let pos0_t: Tile<i32, { [BR] }> = broadcast_scalar(pos0, const_shape![BR]);
        let in_chunk: Tile<bool, { [BR] }> = ok & ge_tile(p, pos0_t);
        let in_tail: Tile<bool, { [BR] }> = ok & lt_tile(p, pos0_t);
        let zero_r: Tile<i32, { [BR] }> = constant(0i32, const_shape![BR]);
        let rc: Tile<i32, { [BR] }> = select(in_chunk, p - pos0_t, zero_r);
        let tail0_t: Tile<i32, { [BR] }> = broadcast_scalar(tail0, const_shape![BR]);
        let rt: Tile<i32, { [BR] }> = select(in_tail, p - tail0_t, zero_r);
        let col: Tile<i32, { [128] }> = iota(const_shape![128]);
        let col2: Tile<i32, { [BR, 128] }> = col.reshape(const_shape![1, 128]).broadcast(const_shape![BR, 128]);
        let c640: Tile<i32, { [BR, 128] }> = constant(640i32, const_shape![BR, 128]);
        let c512: Tile<i32, { [BR, 128] }> = constant(512i32, const_shape![BR, 128]);
        let c128: Tile<i32, { [BR, 128] }> = constant(128i32, const_shape![BR, 128]);
        let mc: Tile<bool, { [BR, 128] }> = in_chunk.reshape(const_shape![BR, 1]).broadcast(const_shape![BR, 128]);
        let mt: Tile<bool, { [BR, 128] }> = in_tail.reshape(const_shape![BR, 1]).broadcast(const_shape![BR, 128]);
        let rc2: Tile<i32, { [BR, 128] }> = rc.reshape(const_shape![BR, 1]).broadcast(const_shape![BR, 128]);
        let offc: Tile<i32, { [BR, 128] }> = rc2 * c640 + c512 + col2;
        let rt2: Tile<i32, { [BR, 128] }> = rt.reshape(const_shape![BR, 1]).broadcast(const_shape![BR, 128]);
        let offt: Tile<i32, { [BR, 128] }> = rt2 * c128 + col2;
        let ib: PointerTile<*const f32, { [] }> = pointer_to_tile(idx.as_ptr());
        let ib1: PointerTile<*const f32, { [1, 1] }> = ib.reshape(const_shape![1, 1]);
        let ib2: PointerTile<*const f32, { [BR, 128] }> = ib1.broadcast(const_shape![BR, 128]);
        let ipc: PointerTile<*const f32, { [BR, 128] }> = addptr_tile(ib2, offc);
        // SAFETY: unmasked lanes address chunk rows 0 <= p - pos0 < t_len.
        let (xc, _t1): (Tile<f32, { [BR, 128] }>, Token) = unsafe {
            load_ptr_tko(ipc, ordering::Relaxed, Some(scope::Device), Some(mc), None, None, Latency::<0>)
        };
        let tbp: PointerTile<*const f32, { [] }> = pointer_to_tile(tail.as_ptr());
        let tb1: PointerTile<*const f32, { [1, 1] }> = tbp.reshape(const_shape![1, 1]);
        let tb2: PointerTile<*const f32, { [BR, 128] }> = tb1.broadcast(const_shape![BR, 128]);
        let tpc: PointerTile<*const f32, { [BR, 128] }> = addptr_tile(tb2, offt);
        // SAFETY: unmasked lanes address tail rows 0 <= p - tail0 < 4.
        let (xt, _t2): (Tile<f32, { [BR, 128] }>, Token) = unsafe {
            load_ptr_tko(tpc, ordering::Relaxed, Some(scope::Device), Some(mt), None, None, Latency::<0>)
        };
        let zero: Tile<f32, { [BR, 128] }> = constant(0.0f32, const_shape![BR, 128]);
        let xtz: Tile<f32, { [BR, 128] }> = select(mt, xt, zero);
        select(mc, xc, xtz)
    }

    /// Pooled indexer keys of the groups the chunk completes, `g` in
    /// `[pos0/4, (pos0+t)/4)`: mean of the 4 raw keys, RMSNorm (`ik_norm`),
    /// RoPE at position `4g`, into `pooled[g]` (f16) or `pooled8[g]` (e4m3,
    /// RNE, IX8 == 1). Raw keys of positions
    /// before `pos0` come from `tail_old`. CTA 0 also writes the new tail
    /// (positions `4⌊(pos0+t)/4⌋ .. pos0+t`) to `tail_new` (never the same
    /// tensor as `tail_old`). Grid: (max(1, ⌈groups/BG⌉),); BR = 4·BG.
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_pool<const BG: i32, const BR: i32, const IX8: i32>(
        pooled: &Tensor<f16, { [-1, -1] }>,
        pooled8: &Tensor<u8, { [-1, -1] }>,
        tail_new: &Tensor<f32, { [-1, -1] }>,
        tail_old: &Tensor<f32, { [-1, -1] }>,
        idx: &Tensor<f32, { [-1, -1] }>,
        ik_norm: &Tensor<f32, { [-1] }>,
        inv_freq: &Tensor<f32, { [-1] }>,
        rope: &Tensor<i32, { [-1] }>,
        step: &Tensor<i32, { [-1] }>,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { pooled.set_token(gtok); pooled8.set_token(gtok); tail_new.set_token(gtok); tail_old.set_token(gtok); idx.set_token(gtok); rope.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let t_len: i32 = sp_get(step, 1i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let cb: i32 = pid.0;
        let g_first: i32 = pos0 / 4i32;
        let g_end: i32 = (pos0 + t_len) / 4i32;
        let tail0: i32 = g_first * 4i32;
        let g0: i32 = g_first + cb * BG;
        let k: Tile<i32, { [BR] }> = iota(const_shape![BR]);
        let c4: Tile<i32, { [BR] }> = constant(4i32, const_shape![BR]);
        let g: Tile<i32, { [BR] }> = k / c4 + broadcast_scalar(g0, const_shape![BR]);
        let p: Tile<i32, { [BR] }> = g * c4 + k % c4;
        let gok: Tile<bool, { [BR] }> = lt_tile(g, broadcast_scalar(g_end, const_shape![BR]));
        let x: Tile<f32, { [BR, 128] }> = raw_ik::<BR>(idx, tail_old, p, gok, pos0, tail0);
        let x3: Tile<f32, { [BG, 4, 128] }> = x.reshape(const_shape![BG, 4, 128]);
        let xs: Tile<f32, { [BG, 128] }> = reduce_sum(x3, 1i32);
        let mean: Tile<f32, { [BG, 128] }> = xs * constant(0.25f32, const_shape![BG, 128]);
        let w: Tile<f32, { [128] }> = ik_norm.partition(const_shape![128]).load([0i32]);
        let gi: Tile<i32, { [BG] }> = iota(const_shape![BG]);
        let gg: Tile<i32, { [BG] }> = gi + broadcast_scalar(g0, const_shape![BG]);
        let gpos: Tile<i32, { [BG] }> = gg * constant(4i32, const_shape![BG]);
        let gposf: Tile<f32, { [BG, 1, 32] }> = mrope_posf::<BG>(rope, step, gpos);
        let y: Tile<f32, { [BG, 128] }> = norm_rope_128::<BG>(
            mean,
            w.reshape(const_shape![1, 128]),
            gposf,
            load_invf(inv_freq),
        );
        let gv: Tile<bool, { [BG] }> = lt_tile(gg, broadcast_scalar(g_end, const_shape![BG]));
        let zero_g: Tile<i32, { [BG] }> = constant(0i32, const_shape![BG]);
        let gs: Tile<i32, { [BG] }> = select(gv, gg, zero_g);
        // Valid lanes write pooled rows g < (pos0 + t) / 4 <= max_seq / 4.
        if IX8 == 0i32 {
            let y16: Tile<f16, { [BG, 128] }> = convert_tile(y);
            scatter_rows::<f16, BG, 128>(pooled.as_ptr(), y16, gs, gv);
        } else {
            let y8: Tile<f8e4m3fn, { [BG, 128] }> = convert_tile(y);
            let yb: Tile<u8, { [BG, 128] }> = bitcast(y8);
            scatter_rows::<u8, BG, 128>(pooled8.as_ptr(), yb, gs, gv);
        }

        if cb == 0i32 {
            let r4: Tile<i32, { [4] }> = iota(const_shape![4]);
            let p4: Tile<i32, { [4] }> = r4 + broadcast_scalar(g_end * 4i32, const_shape![4]);
            let end4: Tile<i32, { [4] }> = broadcast_scalar(pos0 + t_len, const_shape![4]);
            let ok4: Tile<bool, { [4] }> = lt_tile(p4, end4);
            let xt: Tile<f32, { [4, 128] }> = raw_ik::<4>(idx, tail_old, p4, ok4, pos0, tail0);
            let mut tp = unsafe { tail_new.partition_full_mut(const_shape![4, 128]) };
            tp.store(xt, [0i32, 0i32]);
        }
    }

    /// `raw_ik` with the earlier positions' raw keys in the position-indexed
    /// tail ring `ring` (`[rr, 128]`, position `p` in row `p % rr`), loads
    /// ordered after `tok` (the PDL wait).
    fn raw_ik_ring<const BR: i32>(
        idx: &Tensor<f32, { [-1, -1] }>,
        ring: &Tensor<f32, { [-1, -1] }>,
        p: Tile<i32, { [BR] }>,
        ok: Tile<bool, { [BR] }>,
        pos0: i32,
        rr: i32,
        tok: Token,
    ) -> Tile<f32, { [BR, 128] }> {
        let pos0_t: Tile<i32, { [BR] }> = broadcast_scalar(pos0, const_shape![BR]);
        let in_chunk: Tile<bool, { [BR] }> = ok & ge_tile(p, pos0_t);
        let in_tail: Tile<bool, { [BR] }> = ok & lt_tile(p, pos0_t);
        let zero_r: Tile<i32, { [BR] }> = constant(0i32, const_shape![BR]);
        let rc: Tile<i32, { [BR] }> = select(in_chunk, p - pos0_t, zero_r);
        let rr_t: Tile<i32, { [BR] }> = broadcast_scalar(rr, const_shape![BR]);
        let pm: Tile<i32, { [BR] }> = p % rr_t;
        let rt: Tile<i32, { [BR] }> = select(in_tail, pm, zero_r);
        let col: Tile<i32, { [128] }> = iota(const_shape![128]);
        let col2: Tile<i32, { [BR, 128] }> = col.reshape(const_shape![1, 128]).broadcast(const_shape![BR, 128]);
        let c640: Tile<i32, { [BR, 128] }> = constant(640i32, const_shape![BR, 128]);
        let c512: Tile<i32, { [BR, 128] }> = constant(512i32, const_shape![BR, 128]);
        let c128: Tile<i32, { [BR, 128] }> = constant(128i32, const_shape![BR, 128]);
        let mc: Tile<bool, { [BR, 128] }> = in_chunk.reshape(const_shape![BR, 1]).broadcast(const_shape![BR, 128]);
        let mt: Tile<bool, { [BR, 128] }> = in_tail.reshape(const_shape![BR, 1]).broadcast(const_shape![BR, 128]);
        let rc2: Tile<i32, { [BR, 128] }> = rc.reshape(const_shape![BR, 1]).broadcast(const_shape![BR, 128]);
        let offc: Tile<i32, { [BR, 128] }> = rc2 * c640 + c512 + col2;
        let rt2: Tile<i32, { [BR, 128] }> = rt.reshape(const_shape![BR, 1]).broadcast(const_shape![BR, 128]);
        let offt: Tile<i32, { [BR, 128] }> = rt2 * c128 + col2;
        let ib: PointerTile<*const f32, { [] }> = pointer_to_tile(idx.as_ptr());
        let ib1: PointerTile<*const f32, { [1, 1] }> = ib.reshape(const_shape![1, 1]);
        let ib2: PointerTile<*const f32, { [BR, 128] }> = ib1.broadcast(const_shape![BR, 128]);
        let ipc: PointerTile<*const f32, { [BR, 128] }> = addptr_tile(ib2, offc);
        // SAFETY: unmasked lanes address chunk rows 0 <= p - pos0 < t_len.
        let (xc, _t1): (Tile<f32, { [BR, 128] }>, Token) = unsafe {
            load_ptr_tko(ipc, ordering::Relaxed, Some(scope::Device), Some(mc), None, Some(tok), Latency::<0>)
        };
        let tbp: PointerTile<*const f32, { [] }> = pointer_to_tile(ring.as_ptr());
        let tb1: PointerTile<*const f32, { [1, 1] }> = tbp.reshape(const_shape![1, 1]);
        let tb2: PointerTile<*const f32, { [BR, 128] }> = tb1.broadcast(const_shape![BR, 128]);
        let tpc: PointerTile<*const f32, { [BR, 128] }> = addptr_tile(tb2, offt);
        // SAFETY: unmasked lanes address ring rows 0 <= p % rr < rr.
        let (xt, _t2): (Tile<f32, { [BR, 128] }>, Token) = unsafe {
            load_ptr_tko(tpc, ordering::Relaxed, Some(scope::Device), Some(mt), None, Some(tok), Latency::<0>)
        };
        let zero: Tile<f32, { [BR, 128] }> = constant(0.0f32, const_shape![BR, 128]);
        let xtz: Tile<f32, { [BR, 128] }> = select(mt, xt, zero);
        select(mc, xc, xtz)
    }

    /// `qsa_pool` for speculative verify chunks (`t <= 16`), with the
    /// unfinished group's raw keys in the position-indexed ring `ring`
    /// (`[rr, 128]` f32, position `p` in row `p % rr`) instead of the
    /// ping-pong tail: pooled keys of the groups the chunk completes (raw
    /// keys before `pos0` from the ring), and CTA 0 writes the raw key of
    /// every chunk row `r < t` into ring row `(pos0 + r) % rr`. Rows past an
    /// accepted prefix are junk but sit at positions the next chunk
    /// rewrites before any read, so a rollback only moves `pos0`. Needs `t +
    /// 3 <= rr` (no row the chunk writes aliases one it reads). Pooled keys
    /// of groups a rejected row completed are rewritten by the chunk that
    /// completes them again. Grid: (max(1, ⌈groups/BG⌉),); BR = 4·BG.
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_pool_ring<const BG: i32, const BR: i32, const IX8: i32>(
        pooled: &Tensor<f16, { [-1, -1] }>,
        pooled8: &Tensor<u8, { [-1, -1] }>,
        ring: &Tensor<f32, { [-1, -1] }>,
        idx: &Tensor<f32, { [-1, -1] }>,
        ik_norm: &Tensor<f32, { [-1] }>,
        inv_freq: &Tensor<f32, { [-1] }>,
        rope: &Tensor<i32, { [-1] }>,
        step: &Tensor<i32, { [-1] }>,
        rr: i32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { pooled.set_token(gtok); pooled8.set_token(gtok); ring.set_token(gtok); idx.set_token(gtok); rope.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let t_len: i32 = sp_get(step, 1i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let cb: i32 = pid.0;
        let g_first: i32 = pos0 / 4i32;
        let g_end: i32 = (pos0 + t_len) / 4i32;
        let g0: i32 = g_first + cb * BG;
        let k: Tile<i32, { [BR] }> = iota(const_shape![BR]);
        let c4: Tile<i32, { [BR] }> = constant(4i32, const_shape![BR]);
        let g: Tile<i32, { [BR] }> = k / c4 + broadcast_scalar(g0, const_shape![BR]);
        let p: Tile<i32, { [BR] }> = g * c4 + k % c4;
        let gok: Tile<bool, { [BR] }> = lt_tile(g, broadcast_scalar(g_end, const_shape![BR]));
        let x: Tile<f32, { [BR, 128] }> = raw_ik_ring::<BR>(idx, ring, p, gok, pos0, rr, gtok);
        let x3: Tile<f32, { [BG, 4, 128] }> = x.reshape(const_shape![BG, 4, 128]);
        let xs: Tile<f32, { [BG, 128] }> = reduce_sum(x3, 1i32);
        let mean: Tile<f32, { [BG, 128] }> = xs * constant(0.25f32, const_shape![BG, 128]);
        let w: Tile<f32, { [128] }> = ik_norm.partition(const_shape![128]).load([0i32]);
        let gi: Tile<i32, { [BG] }> = iota(const_shape![BG]);
        let gg: Tile<i32, { [BG] }> = gi + broadcast_scalar(g0, const_shape![BG]);
        let gpos: Tile<i32, { [BG] }> = gg * constant(4i32, const_shape![BG]);
        let gposf: Tile<f32, { [BG, 1, 32] }> = mrope_posf::<BG>(rope, step, gpos);
        let y: Tile<f32, { [BG, 128] }> = norm_rope_128::<BG>(
            mean,
            w.reshape(const_shape![1, 128]),
            gposf,
            load_invf(inv_freq),
        );
        let gv: Tile<bool, { [BG] }> = lt_tile(gg, broadcast_scalar(g_end, const_shape![BG]));
        let zero_g: Tile<i32, { [BG] }> = constant(0i32, const_shape![BG]);
        let gs: Tile<i32, { [BG] }> = select(gv, gg, zero_g);
        if IX8 == 0i32 {
            let y16: Tile<f16, { [BG, 128] }> = convert_tile(y);
            scatter_rows::<f16, BG, 128>(pooled.as_ptr(), y16, gs, gv);
        } else {
            let y8: Tile<f8e4m3fn, { [BG, 128] }> = convert_tile(y);
            let yb: Tile<u8, { [BG, 128] }> = bitcast(y8);
            scatter_rows::<u8, BG, 128>(pooled8.as_ptr(), yb, gs, gv);
        }
        if cb == 0i32 {
            // Every chunk row's raw key (cols 512..640 of `idx`) into the ring.
            let r16: Tile<i32, { [16] }> = iota(const_shape![16]);
            let live: Tile<bool, { [16] }> = lt_tile(r16, broadcast_scalar(t_len, const_shape![16]));
            let xr: Tile<f32, { [16, 128] }> = idx.partition(const_shape![16, 128]).load([0i32, 4i32]);
            let rr16: Tile<i32, { [16] }> = broadcast_scalar(rr, const_shape![16]);
            let rows: Tile<i32, { [16] }> = (r16 + broadcast_scalar(pos0, const_shape![16])) % rr16;
            let col: Tile<i32, { [128] }> = iota(const_shape![128]);
            let col2: Tile<i32, { [16, 128] }> = col.reshape(const_shape![1, 128]).broadcast(const_shape![16, 128]);
            let row2: Tile<i32, { [16, 128] }> = rows.reshape(const_shape![16, 1]).broadcast(const_shape![16, 128]);
            let c128: Tile<i32, { [16, 128] }> = constant(128i32, const_shape![16, 128]);
            let off: Tile<i32, { [16, 128] }> = row2 * c128 + col2;
            let live2: Tile<bool, { [16, 128] }> = live.reshape(const_shape![16, 1]).broadcast(const_shape![16, 128]);
            let b: PointerTile<*const f32, { [] }> = pointer_to_tile(ring.as_ptr());
            let b1: PointerTile<*const f32, { [1, 1] }> = b.reshape(const_shape![1, 1]);
            let b2: PointerTile<*const f32, { [16, 128] }> = b1.broadcast(const_shape![16, 128]);
            let pc: PointerTile<*const f32, { [16, 128] }> = addptr_tile(b2, off);
            let pm: PointerTile<*mut f32, { [16, 128] }> = cast_tile_mut(pc);
            // SAFETY: live rows are ring rows `(pos0 + r) % rr < rr`.
            let _s: Token = unsafe {
                store_ptr_tko(pm, xr, ordering::Relaxed, Some(scope::Device), Some(live2), Some(gtok), Latency::<0>)
            };
        }
    }

    /// Pooled-key tile j (`[BN, 128]`, f16; e4m3 converted exactly when
    /// IX8 == 1).
    fn load_pooled<const BN: i32, const IX8: i32>(
        pooled: &Tensor<f16, { [-1, -1] }>,
        pooled8: &Tensor<u8, { [-1, -1] }>,
        j: i32,
    ) -> Tile<f16, { [BN, 128] }> {
        let zf: Tile<f32, { [BN, 128] }> = constant(0.0f32, const_shape![BN, 128]);
        let mut k: Tile<f16, { [BN, 128] }> = convert_tile(zf);
        if IX8 == 0i32 {
            k = pooled.partition(const_shape![BN, 128]).load([j, 0i32]);
        } else {
            let kb: Tile<u8, { [BN, 128] }> = pooled8.partition(const_shape![BN, 128]).load([j, 0i32]);
            let k8: Tile<f8e4m3fn, { [BN, 128] }> = bitcast(kb);
            k = convert_tile(k8);
        }
        k
    }

    /// Indexer scores of chunk rows `row0 + tb*BT ..` (BT tokens × 4 heads =
    /// BM mma rows) against pooled-key tile j (BN groups):
    /// `Σ_h relu(iq[t,h] · pooled[g]) / √128` into `scores[row − row0, g]`.
    /// Tiles past the block's visible groups are skipped; groups past a
    /// row's own count hold junk (`qsa_topk` masks them). `row0` is a
    /// multiple of BT. Grid: (⌈rows/BT⌉, ⌈groups/BN⌉).
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_scores<const BT: i32, const BM: i32, const BN: i32, const IX8: i32>(
        scores: &Tensor<f32, { [-1, -1] }>,
        iq: &Tensor<f16, { [-1, -1] }>,
        pooled: &Tensor<f16, { [-1, -1] }>,
        pooled8: &Tensor<u8, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        row0: f32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { scores.set_token(gtok); iq.set_token(gtok); pooled.set_token(gtok); pooled8.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let row0: i32 = convert_scalar(row0);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tb: i32 = pid.0;
        let j: i32 = pid.1;
        let t0: i32 = row0 + tb * BT;
        let nvis_hi: i32 = (pos0 + t0 + BT) / 4i32;
        // Rows that see <= 512 groups select all of them (`qsa_topk`
        // ignores their scores), so a block whose last row does is skipped.
        if nvis_hi > 512i32 && j * BN < nvis_hi {
            let q: Tile<f16, { [BT, 512] }> = iq.partition(const_shape![BT, 512]).load([row0 / BT + tb, 0i32]);
            let q: Tile<f16, { [BM, 128] }> = q.reshape(const_shape![BM, 128]);
            let k: Tile<f16, { [BN, 128] }> = load_pooled::<BN, IX8>(pooled, pooled8, j);
            let zero: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
            let s: Tile<f32, { [BM, BN] }> = mma(q, k.transpose(), zero);
            let s: Tile<f32, { [BM, BN] }> = max_tile(s, zero);
            let s3: Tile<f32, { [BT, 4, BN] }> = s.reshape(const_shape![BT, 4, BN]);
            let ss: Tile<f32, { [BT, BN] }> = reduce_sum(s3, 1i32);
            let sc: Tile<f32, { [BT, BN] }> = ss * constant(0.08838834764831845f32, const_shape![BT, BN]);
            let mut sp = unsafe { scores.partition_full_mut(const_shape![BT, BN]) };
            sp.store(sc, [tb, j]);
        }
    }

    /// Integer keys of scores chunk `jc` of score row `r`: the f32 bits
    /// (scores are >= 0, so the bits order like the values; −0 → 0) for
    /// groups `< n_vis`, −1 for the rest.
    fn topk_keys<const BN: i32>(scores: &Tensor<f32, { [-1, -1] }>, r: i32, jc: i32, n_vis: i32) -> Tile<i32, { [BN] }> {
        let zero: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
        let neg1: Tile<i32, { [BN] }> = constant(-1i32, const_shape![BN]);
        let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let gid: Tile<i32, { [BN] }> = lane + broadcast_scalar(jc * BN, const_shape![BN]);
        let ok: Tile<bool, { [BN] }> = lt_tile(gid, broadcast_scalar(n_vis, const_shape![BN]));
        let mut pos: Tile<i32, { [BN] }> = zero;
        // <= 512 visible groups: all are selected, scores not read (and not
        // computed: `qsa_scores` skips such rows).
        if n_vis > 512i32 {
            let x: Tile<f32, { [1, BN] }> = scores.partition(const_shape![1, BN]).load([r, jc]);
            let x1: Tile<f32, { [BN] }> = x.reshape(const_shape![BN]);
            let xi: Tile<i32, { [BN] }> = bitcast(x1);
            pos = max_tile(xi, zero);
        }
        select(ok, pos, neg1)
    }

    /// Top-512 groups of score row `r` (chunk row `t = row0 + r`, position
    /// `pos0 + t`, visible groups `n_vis = (pos + 1) / 4`) into `sel[t, :]`,
    /// ascending, −1 padded. Exact: a radix search finds the 512th largest
    /// key τ (8 passes of 4 bits, 16 thresholds each), then every key > τ
    /// and the lowest-id keys == τ fill the 512 (all groups if n_vis ≤ 512).
    /// Grid: (rows,).
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_topk<const BN: i32>(
        sel: &Tensor<i32, { [-1, -1] }>,
        scores: &Tensor<f32, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        row0: f32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { sel.set_token(gtok); scores.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let row0: i32 = convert_scalar(row0);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let t: i32 = row0 + r;
        let n_vis: i32 = (pos0 + t + 1i32) / 4i32;
        let nch: i32 = (n_vis + BN - 1i32) / BN;
        let one: Tile<i32, { [BN] }> = constant(1i32, const_shape![BN]);
        let zero: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
        let mut tau: i32 = 0i32;
        let mut need: i32 = 512i32;
        if n_vis > 512i32 {
            let thr: Tile<i32, { [16] }> = iota(const_shape![16]);
            let one16: Tile<i32, { [16] }> = constant(1i32, const_shape![16]);
            let zero16: Tile<i32, { [16] }> = constant(0i32, const_shape![16]);
            let big16: Tile<i32, { [16] }> = constant(2147483647i32, const_shape![16]);
            let k16: Tile<i32, { [16] }> = constant(512i32, const_shape![16]);
            let one2: Tile<i32, { [BN, 16] }> = constant(1i32, const_shape![BN, 16]);
            let zero2: Tile<i32, { [BN, 16] }> = constant(0i32, const_shape![BN, 16]);
            let mut stride: i32 = 268435456i32;
            for _pass in 0i32..8i32 {
                // cand_i = tau + i * stride; wrapped (>= 2^31) candidates count 0.
                let cand: Tile<i32, { [16] }> =
                    broadcast_scalar(tau, const_shape![16]) + thr * broadcast_scalar(stride, const_shape![16]);
                let cand: Tile<i32, { [16] }> = select(lt_tile(cand, zero16), big16, cand);
                let cand2: Tile<i32, { [BN, 16] }> = cand.reshape(const_shape![1, 16]).broadcast(const_shape![BN, 16]);
                let mut cnt: Tile<i32, { [16] }> = zero16;
                for jc in 0i32..nch {
                    let key: Tile<i32, { [BN] }> = topk_keys::<BN>(scores, r, jc, n_vis);
                    let key2: Tile<i32, { [BN, 16] }> = key.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, 16]);
                    let ge: Tile<i32, { [BN, 16] }> = select(ge_tile(key2, cand2), one2, zero2);
                    let c: Tile<i32, { [16] }> = reduce_sum(ge, 0i32);
                    cnt = cnt + c;
                }
                let ok: Tile<bool, { [16] }> = ge_tile(cnt, k16) & ge_tile(thr, one16);
                let num: i32 = sum_i32::<16>(select(ok, one16, zero16));
                tau = tau + num * stride;
                stride = stride / 16i32;
            }
            let tau_g: Tile<i32, { [BN] }> = broadcast_scalar(tau, const_shape![BN]);
            let mut c_gt: i32 = 0i32;
            for jc in 0i32..nch {
                let key: Tile<i32, { [BN] }> = topk_keys::<BN>(scores, r, jc, n_vis);
                let gt: Tile<i32, { [BN] }> = select(gt_tile(key, tau_g), one, zero);
                c_gt = c_gt + sum_i32::<BN>(gt);
            }
            need = 512i32 - c_gt;
        }
        // Ordered compaction: a pick's slot = number of earlier picks.
        let sb: PointerTile<*const i32, { [] }> = pointer_to_tile(sel.as_ptr());
        let sb1: PointerTile<*const i32, { [1] }> = sb.reshape(const_shape![1]);
        let sbn: PointerTile<*const i32, { [BN] }> = sb1.broadcast(const_shape![BN]);
        let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let tau_t: Tile<i32, { [BN] }> = broadcast_scalar(tau, const_shape![BN]);
        let need_t: Tile<i32, { [BN] }> = broadcast_scalar(need, const_shape![BN]);
        let mut base: i32 = 0i32;
        let mut eq_seen: i32 = 0i32;
        for jc in 0i32..nch {
            let key: Tile<i32, { [BN] }> = topk_keys::<BN>(scores, r, jc, n_vis);
            let eqb: Tile<bool, { [BN] }> = eq_tile(key, tau_t);
            let eqi: Tile<i32, { [BN] }> = select(eqb, one, zero);
            let eq_incl: Tile<i32, { [BN] }> = scan_sum(eqi, 0i32, reverse::Forward, 0i32);
            let eq_rank: Tile<i32, { [BN] }> = eq_incl - eqi + broadcast_scalar(eq_seen, const_shape![BN]);
            let take: Tile<bool, { [BN] }> = gt_tile(key, tau_t) | (eqb & lt_tile(eq_rank, need_t));
            let fi: Tile<i32, { [BN] }> = select(take, one, zero);
            let f_incl: Tile<i32, { [BN] }> = scan_sum(fi, 0i32, reverse::Forward, 0i32);
            let dest: Tile<i32, { [BN] }> = f_incl - fi + broadcast_scalar(t * 512i32 + base, const_shape![BN]);
            let gid: Tile<i32, { [BN] }> = lane + broadcast_scalar(jc * BN, const_shape![BN]);
            let dest: Tile<i32, { [BN] }> = select(take, dest, zero);
            let pc: PointerTile<*const i32, { [BN] }> = addptr_tile(sbn, dest);
            let pm: PointerTile<*mut i32, { [BN] }> = cast_tile_mut(pc);
            // SAFETY: at most 512 picks per row; taken lanes write sel[t, < 512].
            let _s: Token =
                unsafe { store_ptr_tko(pm, gid, ordering::Relaxed, Some(scope::Device), Some(take), None, Latency::<0>) };
            base = base + sum_i32::<BN>(fi);
            eq_seen = eq_seen + sum_i32::<BN>(eqi);
        }
        // −1 in the slots past the picks (disjoint from the stores above).
        let l512: Tile<i32, { [512] }> = iota(const_shape![512]);
        let pad: Tile<bool, { [512] }> = ge_tile(l512, broadcast_scalar(base, const_shape![512]));
        let s5: PointerTile<*const i32, { [512] }> = sb1.broadcast(const_shape![512]);
        let o5: Tile<i32, { [512] }> = l512 + broadcast_scalar(t * 512i32, const_shape![512]);
        let pc5: PointerTile<*const i32, { [512] }> = addptr_tile(s5, o5);
        let pm5: PointerTile<*mut i32, { [512] }> = cast_tile_mut(pc5);
        let neg: Tile<i32, { [512] }> = constant(-1i32, const_shape![512]);
        // SAFETY: row t of sel.
        let _s5: Token =
            unsafe { store_ptr_tko(pm5, neg, ordering::Relaxed, Some(scope::Device), Some(pad), None, Latency::<0>) };
    }

    /// Radix search over one in-register key tile (keys < 0 never count):
    /// the 512th largest key τ (8 passes of 4 bits, 16 thresholds each) and
    /// how many keys == τ to take (`need`). Fewer than 512 keys >= 0 give
    /// τ = 0 and `need` >= every zero key (all non-negative keys taken).
    fn radix_select_tile<const BN: i32>(key: Tile<i32, { [BN] }>) -> (i32, i32) {
        let thr: Tile<i32, { [16] }> = iota(const_shape![16]);
        let one16: Tile<i32, { [16] }> = constant(1i32, const_shape![16]);
        let zero16: Tile<i32, { [16] }> = constant(0i32, const_shape![16]);
        let big16: Tile<i32, { [16] }> = constant(2147483647i32, const_shape![16]);
        let k16: Tile<i32, { [16] }> = constant(512i32, const_shape![16]);
        let one2: Tile<i32, { [BN, 16] }> = constant(1i32, const_shape![BN, 16]);
        let zero2: Tile<i32, { [BN, 16] }> = constant(0i32, const_shape![BN, 16]);
        let key2: Tile<i32, { [BN, 16] }> = key.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, 16]);
        let mut tau: i32 = 0i32;
        let mut step: i32 = 268435456i32;
        for _pass in 0i32..8i32 {
            let cand: Tile<i32, { [16] }> =
                broadcast_scalar(tau, const_shape![16]) + thr * broadcast_scalar(step, const_shape![16]);
            let cand: Tile<i32, { [16] }> = select(lt_tile(cand, zero16), big16, cand);
            let cand2: Tile<i32, { [BN, 16] }> = cand.reshape(const_shape![1, 16]).broadcast(const_shape![BN, 16]);
            let ge: Tile<i32, { [BN, 16] }> = select(ge_tile(key2, cand2), one2, zero2);
            let cnt: Tile<i32, { [16] }> = reduce_sum(ge, 0i32);
            let ok: Tile<bool, { [16] }> = ge_tile(cnt, k16) & ge_tile(thr, one16);
            let num: i32 = sum_i32::<16>(select(ok, one16, zero16));
            tau = tau + num * step;
            step = step / 16i32;
        }
        let one: Tile<i32, { [BN] }> = constant(1i32, const_shape![BN]);
        let zero: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
        let c_gt: i32 = sum_i32::<BN>(select(gt_tile(key, broadcast_scalar(tau, const_shape![BN])), one, zero));
        (tau, 512i32 - c_gt)
    }

    /// `radix_select_tile` plus, in the same passes, the k2-th largest key
    /// τ2 (k2 <= 512; 0 when fewer than k2 keys are >= 0, which is still a
    /// lower bound on every valid key). Returns (τ, need, τ2).
    fn radix_select2<const BN: i32>(key: Tile<i32, { [BN] }>, k2: i32) -> (i32, i32, i32) {
        let thr: Tile<i32, { [16] }> = iota(const_shape![16]);
        let one16: Tile<i32, { [16] }> = constant(1i32, const_shape![16]);
        let zero16: Tile<i32, { [16] }> = constant(0i32, const_shape![16]);
        let big16: Tile<i32, { [16] }> = constant(2147483647i32, const_shape![16]);
        let k16: Tile<i32, { [16] }> = constant(512i32, const_shape![16]);
        let k2t: Tile<i32, { [16] }> = broadcast_scalar(k2, const_shape![16]);
        let one2: Tile<i32, { [BN, 16] }> = constant(1i32, const_shape![BN, 16]);
        let zero2: Tile<i32, { [BN, 16] }> = constant(0i32, const_shape![BN, 16]);
        let key2: Tile<i32, { [BN, 16] }> = key.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, 16]);
        let mut tau: i32 = 0i32;
        let mut tau2: i32 = 0i32;
        let mut step: i32 = 268435456i32;
        for _pass in 0i32..8i32 {
            let ca: Tile<i32, { [16] }> =
                broadcast_scalar(tau, const_shape![16]) + thr * broadcast_scalar(step, const_shape![16]);
            let ca: Tile<i32, { [16] }> = select(lt_tile(ca, zero16), big16, ca);
            let cb: Tile<i32, { [16] }> =
                broadcast_scalar(tau2, const_shape![16]) + thr * broadcast_scalar(step, const_shape![16]);
            let cb: Tile<i32, { [16] }> = select(lt_tile(cb, zero16), big16, cb);
            let ca2: Tile<i32, { [BN, 16] }> = ca.reshape(const_shape![1, 16]).broadcast(const_shape![BN, 16]);
            let cb2: Tile<i32, { [BN, 16] }> = cb.reshape(const_shape![1, 16]).broadcast(const_shape![BN, 16]);
            let ca_n: Tile<i32, { [16] }> = reduce_sum(select(ge_tile(key2, ca2), one2, zero2), 0i32);
            let cb_n: Tile<i32, { [16] }> = reduce_sum(select(ge_tile(key2, cb2), one2, zero2), 0i32);
            let oka: Tile<bool, { [16] }> = ge_tile(ca_n, k16) & ge_tile(thr, one16);
            let okb: Tile<bool, { [16] }> = ge_tile(cb_n, k2t) & ge_tile(thr, one16);
            tau = tau + sum_i32::<16>(select(oka, one16, zero16)) * step;
            tau2 = tau2 + sum_i32::<16>(select(okb, one16, zero16)) * step;
            step = step / 16i32;
        }
        let one: Tile<i32, { [BN] }> = constant(1i32, const_shape![BN]);
        let zero: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
        let c_gt: i32 = sum_i32::<BN>(select(gt_tile(key, broadcast_scalar(tau, const_shape![BN])), one, zero));
        (tau, 512i32 - c_gt, tau2)
    }

    /// Second rank of the decode selection bound for a row with `nch`
    /// chunks: the smallest power of two r >= 1024 / nch in [16, 512]
    /// (about twice a chunk's expected share of the global top-512).
    fn dtopk_rank(nch: i32) -> i32 {
        let mut r: i32 = 512i32;
        for _i in 0i32..5i32 {
            if (r / 2i32) * nch >= 1024i32 {
                r = r / 2i32;
            }
        }
        r
    }

    /// Decode / verify selection, stage 1 (PLAN_NEXT §N.6): the exact local
    /// top-512 (ties to the lowest id) of score row r's group chunk c (BN
    /// groups) into `cand_key` / `cand_id[r, c*KC ..]` (ascending ids, key
    /// −1 pads) and the local 512th largest key into `cand_tau[r, c]` (a
    /// lower bound on the row's global τ; 0 when the chunk has < 512
    /// visible groups). The global top-512 is a subset of the union of the
    /// local ones. Rows that see <= 512 groups and chunks past the visible
    /// groups do nothing. Grid: (rows, ⌈max groups / BN⌉).
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_topk_local<const BN: i32, const KC: i32>(
        cand_key: &Tensor<i32, { [-1, -1] }>,
        cand_id: &Tensor<i32, { [-1, -1] }>,
        cand_tau: &Tensor<i32, { [-1, -1] }>,
        scores: &Tensor<f32, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        cstride: i32,
        ntau: i32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { cand_key.set_token(gtok); cand_id.set_token(gtok); cand_tau.set_token(gtok); scores.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let c: i32 = pid.1;
        let n_vis: i32 = (pos0 + r + 1i32) / 4i32;
        if n_vis > 512i32 && c * BN < n_vis {
            let key: Tile<i32, { [BN] }> = topk_keys::<BN>(scores, r, c, n_vis);
            let rk: i32 = dtopk_rank((n_vis + BN - 1i32) / BN);
            let (tau, need, tau2): (i32, i32, i32) = radix_select2::<BN>(key, rk);
            let one: Tile<i32, { [BN] }> = constant(1i32, const_shape![BN]);
            let zero: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
            let tau_t: Tile<i32, { [BN] }> = broadcast_scalar(tau, const_shape![BN]);
            let eqb: Tile<bool, { [BN] }> = eq_tile(key, tau_t);
            let eqi: Tile<i32, { [BN] }> = select(eqb, one, zero);
            let eq_incl: Tile<i32, { [BN] }> = scan_sum(eqi, 0i32, reverse::Forward, 0i32);
            let eq_rank: Tile<i32, { [BN] }> = eq_incl - eqi;
            let take: Tile<bool, { [BN] }> =
                gt_tile(key, tau_t) | (eqb & lt_tile(eq_rank, broadcast_scalar(need, const_shape![BN])));
            let fi: Tile<i32, { [BN] }> = select(take, one, zero);
            let f_incl: Tile<i32, { [BN] }> = scan_sum(fi, 0i32, reverse::Forward, 0i32);
            let count: i32 = sum_i32::<BN>(fi);
            let row0: i32 = r * cstride + c * KC;
            let dest: Tile<i32, { [BN] }> = select(take, f_incl - fi + broadcast_scalar(row0, const_shape![BN]), zero);
            let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
            let gid: Tile<i32, { [BN] }> = lane + broadcast_scalar(c * BN, const_shape![BN]);
            scatter_1d::<BN>(cand_key.as_ptr(), key, dest, take);
            scatter_1d::<BN>(cand_id.as_ptr(), gid, dest, take);
            let lk: Tile<i32, { [KC] }> = iota(const_shape![KC]);
            let pad: Tile<bool, { [KC] }> = ge_tile(lk, broadcast_scalar(count, const_shape![KC]));
            let neg: Tile<i32, { [KC] }> = constant(-1i32, const_shape![KC]);
            scatter_1d::<KC>(cand_key.as_ptr(), neg, lk + broadcast_scalar(row0, const_shape![KC]), pad);
            let tv: Tile<i32, { [1, 1] }> = broadcast_scalar(tau, const_shape![1, 1]);
            let tv2: Tile<i32, { [1, 1] }> = broadcast_scalar(tau2, const_shape![1, 1]);
            let mut tp = unsafe { cand_tau.partition_full_mut(const_shape![1, 1]) };
            tp.store(tv, [r, c]);
            tp.store(tv2, [r, c + ntau]);
        }
    }

    /// Masked scatter of an `[N]` i32 tile to `base[off[i]]`.
    fn scatter_1d<const N: i32>(base: *const i32, x: Tile<i32, { [N] }>, off: Tile<i32, { [N] }>, m: Tile<bool, { [N] }>) {
        let b: PointerTile<*const i32, { [] }> = pointer_to_tile(base);
        let b1: PointerTile<*const i32, { [1] }> = b.reshape(const_shape![1]);
        let bn: PointerTile<*const i32, { [N] }> = b1.broadcast(const_shape![N]);
        let pc: PointerTile<*const i32, { [N] }> = addptr_tile(bn, off);
        let pm: PointerTile<*mut i32, { [N] }> = cast_tile_mut(pc);
        // SAFETY: callers keep masked-in offsets inside the tensor.
        let _s: Token = unsafe { store_ptr_tko(pm, x, ordering::Relaxed, Some(scope::Device), Some(m), None, Latency::<0>) };
    }

    /// Survivor keys (or ids) `[BN]` tile jt of row r: lanes `< base` from
    /// `src[r*cstride + jt*BN ..]`, others `fill`; ordered after `tok`.
    fn surv_tile<const BN: i32>(
        src: &Tensor<i32, { [-1, -1] }>,
        r: i32,
        jt: i32,
        base: i32,
        cstride: i32,
        fill: i32,
        tok: Token,
    ) -> Tile<i32, { [BN] }> {
        let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let idx: Tile<i32, { [BN] }> = lane + broadcast_scalar(jt * BN, const_shape![BN]);
        let ok: Tile<bool, { [BN] }> = lt_tile(idx, broadcast_scalar(base, const_shape![BN]));
        let zero: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
        let off: Tile<i32, { [BN] }> = select(ok, idx + broadcast_scalar(r * cstride, const_shape![BN]), zero);
        let b: PointerTile<*const i32, { [] }> = pointer_to_tile(src.as_ptr());
        let b1: PointerTile<*const i32, { [1] }> = b.reshape(const_shape![1]);
        let bn: PointerTile<*const i32, { [BN] }> = b1.broadcast(const_shape![BN]);
        let pc: PointerTile<*const i32, { [BN] }> = addptr_tile(bn, off);
        // SAFETY: lanes < base address survivors written by this CTA.
        let (x, _t): (Tile<i32, { [BN] }>, Token) =
            unsafe { load_ptr_tko(pc, ordering::Relaxed, Some(scope::Device), Some(ok), None, Some(tok), Latency::<0>) };
        select(ok, x, broadcast_scalar(fill, const_shape![BN]))
    }

    /// Decode / verify selection, stage 2: row r's global top-512 from the
    /// chunk candidates of `qsa_topk_local`. L = max of the chunk lower
    /// bounds; candidates with key >= L (in id order) are compacted into
    /// `surv_*` (row stride `cstride`), then an exact radix select over
    /// them (usually one BN tile) writes `sel[r]` ascending, −1 padded.
    /// Rows that see <= 512 groups select all of them. NT >= chunks per
    /// row (`cand_tau` columns). Grid: (rows,).
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_topk_merge<const BN: i32, const KC: i32, const NT: i32>(
        sel: &Tensor<i32, { [-1, -1] }>,
        cand_key: &Tensor<i32, { [-1, -1] }>,
        cand_id: &Tensor<i32, { [-1, -1] }>,
        cand_tau: &Tensor<i32, { [-1, -1] }>,
        surv_key: &Tensor<i32, { [-1, -1] }>,
        surv_id: &Tensor<i32, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        cstride: i32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { sel.set_token(gtok); cand_key.set_token(gtok); cand_id.set_token(gtok); cand_tau.set_token(gtok); surv_key.set_token(gtok); surv_id.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let n_vis: i32 = (pos0 + r + 1i32) / 4i32;
        let l512: Tile<i32, { [512] }> = iota(const_shape![512]);
        let neg512: Tile<i32, { [512] }> = constant(-1i32, const_shape![512]);
        if n_vis <= 512i32 {
            let all: Tile<i32, { [512] }> = select(lt_tile(l512, broadcast_scalar(n_vis, const_shape![512])), l512, neg512);
            let mut op = unsafe { sel.partition_full_mut(const_shape![1, 512]) };
            op.store(all.reshape(const_shape![1, 512]), [r, 0i32]);
        } else {
            let nch: i32 = (n_vis + BN - 1i32) / BN;
            let lt: Tile<i32, { [NT] }> = iota(const_shape![NT]);
            let tv: Tile<i32, { [1, NT] }> = cand_tau.partition(const_shape![1, NT]).load([r, 0i32]);
            let negt: Tile<i32, { [NT] }> = constant(-1i32, const_shape![NT]);
            let tv: Tile<i32, { [NT] }> = select(lt_tile(lt, broadcast_scalar(nch, const_shape![NT])), tv.reshape(const_shape![NT]), negt);
            let lb: Tile<i32, { [1] }> = reduce_max(tv, 0i32);
            let lb1: i32 = tile_to_scalar(lb.reshape(const_shape![]));
            // Rank-rk bounds: if >= j = 512/rk chunks have τ2 >= v, at least
            // 512 keys are >= v, so the largest such v is a lower bound too.
            let rk: i32 = dtopk_rank(nch);
            let jneed: i32 = 512i32 / rk;
            let t2: Tile<i32, { [1, NT] }> = cand_tau.partition(const_shape![1, NT]).load([r, 1i32]);
            let t2: Tile<i32, { [NT] }> = select(lt_tile(lt, broadcast_scalar(nch, const_shape![NT])), t2.reshape(const_shape![NT]), negt);
            let ta: Tile<i32, { [NT, NT] }> = t2.reshape(const_shape![NT, 1]).broadcast(const_shape![NT, NT]);
            let tb: Tile<i32, { [NT, NT] }> = t2.reshape(const_shape![1, NT]).broadcast(const_shape![NT, NT]);
            let onet2: Tile<i32, { [NT, NT] }> = constant(1i32, const_shape![NT, NT]);
            let zerot2: Tile<i32, { [NT, NT] }> = constant(0i32, const_shape![NT, NT]);
            let cntv: Tile<i32, { [NT] }> = reduce_sum(select(ge_tile(tb, ta), onet2, zerot2), 1i32);
            let okv: Tile<bool, { [NT] }> = ge_tile(cntv, broadcast_scalar(jneed, const_shape![NT]));
            let lb2: Tile<i32, { [1] }> = reduce_max(select(okv, t2, negt), 0i32);
            let lb2: i32 = tile_to_scalar(lb2.reshape(const_shape![]));
            let lb: i32 = max(lb1, lb2);
            // Candidates of chunks 0..nch are contiguous (KC per chunk) in
            // row r: compact those >= lb in BN-wide tiles, in id order.
            let lb_b: Tile<i32, { [BN] }> = broadcast_scalar(lb, const_shape![BN]);
            let onec: Tile<i32, { [BN] }> = constant(1i32, const_shape![BN]);
            let zeroc: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
            let lanec: Tile<i32, { [BN] }> = iota(const_shape![BN]);
            let ncand: i32 = nch * KC;
            let sbk: PointerTile<*const i32, { [] }> = pointer_to_tile(surv_key.as_ptr());
            let sbk1: PointerTile<*const i32, { [1] }> = sbk.reshape(const_shape![1]);
            let sbkn: PointerTile<*const i32, { [BN] }> = sbk1.broadcast(const_shape![BN]);
            let sbi: PointerTile<*const i32, { [] }> = pointer_to_tile(surv_id.as_ptr());
            let sbi1: PointerTile<*const i32, { [1] }> = sbi.reshape(const_shape![1]);
            let sbin: PointerTile<*const i32, { [BN] }> = sbi1.broadcast(const_shape![BN]);
            let mut base: i32 = 0i32;
            let mut tok: Token = new_token_unordered();
            for jc in 0i32..(ncand + BN - 1i32) / BN {
                let k: Tile<i32, { [1, BN] }> = cand_key.partition(const_shape![1, BN]).load([r, jc]);
                let k: Tile<i32, { [BN] }> = k.reshape(const_shape![BN]);
                let id: Tile<i32, { [1, BN] }> = cand_id.partition(const_shape![1, BN]).load([r, jc]);
                let id: Tile<i32, { [BN] }> = id.reshape(const_shape![BN]);
                let inr: Tile<bool, { [BN] }> =
                    lt_tile(lanec + broadcast_scalar(jc * BN, const_shape![BN]), broadcast_scalar(ncand, const_shape![BN]));
                let take: Tile<bool, { [BN] }> = inr & ge_tile(k, lb_b) & ge_tile(k, zeroc);
                let fi: Tile<i32, { [BN] }> = select(take, onec, zeroc);
                let f_incl: Tile<i32, { [BN] }> = scan_sum(fi, 0i32, reverse::Forward, 0i32);
                let dest: Tile<i32, { [BN] }> =
                    select(take, f_incl - fi + broadcast_scalar(r * cstride + base, const_shape![BN]), zeroc);
                let pk: PointerTile<*const i32, { [BN] }> = addptr_tile(sbkn, dest);
                let pkm: PointerTile<*mut i32, { [BN] }> = cast_tile_mut(pk);
                // SAFETY: at most nch * KC survivors per row (row stride cstride).
                let t1: Token =
                    unsafe { store_ptr_tko(pkm, k, ordering::Relaxed, Some(scope::Device), Some(take), Some(tok), Latency::<0>) };
                let pi: PointerTile<*const i32, { [BN] }> = addptr_tile(sbin, dest);
                let pim: PointerTile<*mut i32, { [BN] }> = cast_tile_mut(pi);
                // SAFETY: as above.
                let t2: Token =
                    unsafe { store_ptr_tko(pim, id, ordering::Relaxed, Some(scope::Device), Some(take), Some(t1), Latency::<0>) };
                tok = t2;
                base = base + sum_i32::<BN>(fi);
            }
            let nt: i32 = (base + BN - 1i32) / BN;
            let one: Tile<i32, { [BN] }> = constant(1i32, const_shape![BN]);
            let zero: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
            let mut tau: i32 = 0i32;
            let mut need: i32 = 512i32;
            if nt == 1i32 {
                let key: Tile<i32, { [BN] }> = surv_tile::<BN>(surv_key, r, 0i32, base, cstride, -1i32, tok);
                let (t1, n1): (i32, i32) = radix_select_tile::<BN>(key);
                tau = t1;
                need = n1;
            } else {
                let thr: Tile<i32, { [16] }> = iota(const_shape![16]);
                let one16: Tile<i32, { [16] }> = constant(1i32, const_shape![16]);
                let zero16: Tile<i32, { [16] }> = constant(0i32, const_shape![16]);
                let big16: Tile<i32, { [16] }> = constant(2147483647i32, const_shape![16]);
                let k16: Tile<i32, { [16] }> = constant(512i32, const_shape![16]);
                let one2: Tile<i32, { [BN, 16] }> = constant(1i32, const_shape![BN, 16]);
                let zero2: Tile<i32, { [BN, 16] }> = constant(0i32, const_shape![BN, 16]);
                let mut stp: i32 = 268435456i32;
                for _pass in 0i32..8i32 {
                    let cand: Tile<i32, { [16] }> =
                        broadcast_scalar(tau, const_shape![16]) + thr * broadcast_scalar(stp, const_shape![16]);
                    let cand: Tile<i32, { [16] }> = select(lt_tile(cand, zero16), big16, cand);
                    let cand2: Tile<i32, { [BN, 16] }> = cand.reshape(const_shape![1, 16]).broadcast(const_shape![BN, 16]);
                    let mut cnt: Tile<i32, { [16] }> = zero16;
                    for jt in 0i32..nt {
                        let key: Tile<i32, { [BN] }> = surv_tile::<BN>(surv_key, r, jt, base, cstride, -1i32, tok);
                        let key2: Tile<i32, { [BN, 16] }> = key.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, 16]);
                        let ge: Tile<i32, { [BN, 16] }> = select(ge_tile(key2, cand2), one2, zero2);
                        let cc: Tile<i32, { [16] }> = reduce_sum(ge, 0i32);
                        cnt = cnt + cc;
                    }
                    let ok: Tile<bool, { [16] }> = ge_tile(cnt, k16) & ge_tile(thr, one16);
                    let num: i32 = sum_i32::<16>(select(ok, one16, zero16));
                    tau = tau + num * stp;
                    stp = stp / 16i32;
                }
                let mut c_gt: i32 = 0i32;
                for jt in 0i32..nt {
                    let key: Tile<i32, { [BN] }> = surv_tile::<BN>(surv_key, r, jt, base, cstride, -1i32, tok);
                    c_gt = c_gt + sum_i32::<BN>(select(gt_tile(key, broadcast_scalar(tau, const_shape![BN])), one, zero));
                }
                need = 512i32 - c_gt;
            }
            // Ordered compaction of the survivors (ascending ids).
            let sb: PointerTile<*const i32, { [] }> = pointer_to_tile(sel.as_ptr());
            let sb1: PointerTile<*const i32, { [1] }> = sb.reshape(const_shape![1]);
            let sbn: PointerTile<*const i32, { [BN] }> = sb1.broadcast(const_shape![BN]);
            let tau_t: Tile<i32, { [BN] }> = broadcast_scalar(tau, const_shape![BN]);
            let need_t: Tile<i32, { [BN] }> = broadcast_scalar(need, const_shape![BN]);
            let mut sbase: i32 = 0i32;
            let mut eq_seen: i32 = 0i32;
            for jt in 0i32..nt {
                let key: Tile<i32, { [BN] }> = surv_tile::<BN>(surv_key, r, jt, base, cstride, -1i32, tok);
                let gid: Tile<i32, { [BN] }> = surv_tile::<BN>(surv_id, r, jt, base, cstride, 0i32, tok);
                let eqb: Tile<bool, { [BN] }> = eq_tile(key, tau_t);
                let eqi: Tile<i32, { [BN] }> = select(eqb, one, zero);
                let eq_incl: Tile<i32, { [BN] }> = scan_sum(eqi, 0i32, reverse::Forward, 0i32);
                let eq_rank: Tile<i32, { [BN] }> = eq_incl - eqi + broadcast_scalar(eq_seen, const_shape![BN]);
                let take: Tile<bool, { [BN] }> = gt_tile(key, tau_t) | (eqb & lt_tile(eq_rank, need_t));
                let fi: Tile<i32, { [BN] }> = select(take, one, zero);
                let f_incl: Tile<i32, { [BN] }> = scan_sum(fi, 0i32, reverse::Forward, 0i32);
                let dest: Tile<i32, { [BN] }> = f_incl - fi + broadcast_scalar(r * 512i32 + sbase, const_shape![BN]);
                let dest: Tile<i32, { [BN] }> = select(take, dest, zero);
                let pc: PointerTile<*const i32, { [BN] }> = addptr_tile(sbn, dest);
                let pm: PointerTile<*mut i32, { [BN] }> = cast_tile_mut(pc);
                // SAFETY: at most 512 picks; taken lanes write sel[r, < 512].
                let _s: Token =
                    unsafe { store_ptr_tko(pm, gid, ordering::Relaxed, Some(scope::Device), Some(take), None, Latency::<0>) };
                sbase = sbase + sum_i32::<BN>(fi);
                eq_seen = eq_seen + sum_i32::<BN>(eqi);
            }
            let pad: Tile<bool, { [512] }> = ge_tile(l512, broadcast_scalar(sbase, const_shape![512]));
            let s5: PointerTile<*const i32, { [512] }> = sb1.broadcast(const_shape![512]);
            let o5: Tile<i32, { [512] }> = l512 + broadcast_scalar(r * 512i32, const_shape![512]);
            let pc5: PointerTile<*const i32, { [512] }> = addptr_tile(s5, o5);
            let pm5: PointerTile<*mut i32, { [512] }> = cast_tile_mut(pc5);
            // SAFETY: row r of sel.
            let _s5: Token =
                unsafe { store_ptr_tko(pm5, neg512, ordering::Relaxed, Some(scope::Device), Some(pad), None, Latency::<0>) };
        }
    }

    /// Gathered sparse attention for chunk row t, kv head `kvh` (query heads
    /// `8·kvh ..`), key-list split `s` of `splits`. K/V rows `(w*2 + kvh) *
    /// max_seq + pos` of a KVF-format cache (`load_kv`); with a quantized
    /// cache and OWN == 0, positions `>= pos0` from the chunk's f16 copy
    /// `kvc[w*2 + kvh, pos − pos0]` (`kvc` has `t_max` rows per block). Keys: `dense == 1`: every
    /// position `<= pos` in BN tiles; else the `min(n_vis, 512)` groups of
    /// `sel[t]` (NG per step, 4 keys each) then the tail `4·n_vis ..= pos`.
    /// `S^T = K · Q^T` is `[BN, 8]`, scale 1/16, online softmax, P rounded to
    /// f16 for `acc^T += V^T · P`. `splits == 1`: output × σ(gate) → f16
    /// `out[t, kvh*2048 ..]`; else partials to row `(t*2 + kvh)*splits + s`
    /// of `part_*` for `qsa_merge`. Grid: (T, 2, splits).
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_attend<const BN: i32, const NG: i32, const KVF: i32, const OWN: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        part_acc: &Tensor<f32, { [-1, -1, -1] }>,
        part_m: &Tensor<f32, { [-1, -1] }>,
        part_l: &Tensor<f32, { [-1, -1] }>,
        q: &Tensor<f16, { [-1, -1] }>,
        kv: &Tensor<f16, { [-1, -1, -1] }>,
        kv8: &Tensor<i8, { [-1, -1, -1] }>,
        kv8s: &Tensor<f16, { [-1, -1, -1] }>,
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        kvc: &Tensor<f16, { [-1, -1, -1] }>,
        sel: &Tensor<i32, { [-1, -1] }>,
        proj: &Tensor<f32, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        max_seq: i32,
        t_max: i32,
        dense: i32,
        splits: i32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(gtok); part_acc.set_token(gtok); part_m.set_token(gtok); part_l.set_token(gtok); q.set_token(gtok); kv.set_token(gtok); kv8.set_token(gtok); kv8s.set_token(gtok); kv4.set_token(gtok); kv4s.set_token(gtok); kvc.set_token(gtok); sel.set_token(gtok); proj.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let kvh: i32 = pid.1;
        let split: i32 = pid.2;
        let p: i32 = pos0 + t;
        let n_vis: i32 = (p + 1i32) / 4i32;
        let n_groups: i32 = imin(n_vis, 512i32);
        let n_main: i32 = (n_groups + NG - 1i32) / NG;
        let tail0: i32 = n_vis * 4i32;
        let mut n_steps: i32 = n_main;
        if tail0 <= p {
            n_steps = n_main + 1i32;
        }
        if dense == 1i32 {
            n_steps = (p + BN) / BN;
        }
        let per: i32 = (n_steps + splits - 1i32) / splits;
        let st0: i32 = split * per;
        let st1: i32 = imin(st0 + per, n_steps);

        let transpose_2d: Array<{ [1, 0] }> = Array::<{ [1, 0] }> { dims: &[1i32, 0i32] };
        let q2: Tile<f16, { [1, 2048] }> = q.partition(const_shape![1, 2048]).load([t, kvh]);
        let q8: Tile<f16, { [8, 256] }> = q2.reshape(const_shape![8, 256]);
        let qt: Tile<f16, { [256, 8] }> = permute(q8, transpose_2d);

        let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let zero_n: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
        let p_t: Tile<i32, { [BN] }> = broadcast_scalar(p, const_shape![BN]);
        let gl: Tile<i32, { [NG] }> = iota(const_shape![NG]);
        let r4: Tile<i32, { [4] }> = iota(const_shape![4]);
        let r4b: Tile<i32, { [NG, 4] }> = r4.reshape(const_shape![1, 4]).broadcast(const_shape![NG, 4]);
        let c4: Tile<i32, { [NG, 4] }> = constant(4i32, const_shape![NG, 4]);
        let neg_g: Tile<i32, { [NG] }> = constant(-1i32, const_shape![NG]);
        // Keys at positions >= cut come from the chunk's exact f16 copy
        // (quantized cache, OWN == 0); all others from the cache.
        let mut cut: i32 = 2147483647i32;
        if KVF != 0i32 {
            if OWN == 0i32 {
                cut = pos0;
            }
        }
        let cut_t: Tile<i32, { [BN] }> = broadcast_scalar(cut, const_shape![BN]);
        let zero_s: Tile<f32, { [BN, 8] }> = constant(0.0f32, const_shape![BN, 8]);
        let scale: Tile<f32, { [BN, 8] }> = constant(0.0625f32, const_shape![BN, 8]);
        let neg_s: Tile<f32, { [BN, 8] }> = constant(-1.0e30f32, const_shape![BN, 8]);
        let zero_pt: Tile<f32, { [8, BN] }> = constant(0.0f32, const_shape![8, BN]);

        let mut m: Tile<f32, { [8, 1] }> = constant(-1.0e30f32, const_shape![8, 1]);
        let mut l: Tile<f32, { [8, 1] }> = constant(0.0f32, const_shape![8, 1]);
        let mut acc: Tile<f32, { [256, 8] }> = constant(0.0f32, const_shape![256, 8]);
        for jj in st0..st1 {
            let mut kpos: Tile<i32, { [BN] }> = lane + broadcast_scalar(jj * BN, const_shape![BN]);
            if dense == 0i32 {
                if jj < n_main {
                    let ids: Tile<i32, { [1, NG] }> = sel.partition(const_shape![1, NG]).load([t, jj]);
                    let ids: Tile<i32, { [NG] }> = ids.reshape(const_shape![NG]);
                    let gi: Tile<i32, { [NG] }> = gl + broadcast_scalar(jj * NG, const_shape![NG]);
                    let gok: Tile<bool, { [NG] }> = lt_tile(gi, broadcast_scalar(n_groups, const_shape![NG]));
                    let ids: Tile<i32, { [NG] }> = select(gok, ids, neg_g);
                    let ids2: Tile<i32, { [NG, 4] }> = ids.reshape(const_shape![NG, 1]).broadcast(const_shape![NG, 4]);
                    let k4: Tile<i32, { [NG, 4] }> = ids2 * c4 + r4b;
                    kpos = k4.reshape(const_shape![BN]);
                } else {
                    kpos = lane + broadcast_scalar(tail0, const_shape![BN]);
                }
            }
            let valid: Tile<bool, { [BN] }> = ge_tile(kpos, zero_n) & le_tile(kpos, p_t);
            let kps: Tile<i32, { [BN] }> = select(valid, kpos, zero_n);
            let in_cache: Tile<bool, { [BN] }> = valid & lt_tile(kps, cut_t);
            let krow: Tile<i32, { [BN] }> = kps + broadcast_scalar(kvh * max_seq, const_shape![BN]);
            let vrow: Tile<i32, { [BN] }> = kps + broadcast_scalar((2i32 + kvh) * max_seq, const_shape![BN]);
            let mut kt: Tile<f16, { [BN, 256] }> = load_kv::<BN, KVF>(kv, kv8, kv8s, kv4, kv4s, krow, in_cache);
            let mut vt: Tile<f16, { [BN, 256] }> = load_kv::<BN, KVF>(kv, kv8, kv8s, kv4, kv4s, vrow, in_cache);
            if KVF != 0i32 {
                let in_chunk: Tile<bool, { [BN] }> = valid & ge_tile(kps, cut_t);
                let one_n: Tile<i32, { [BN] }> = constant(1i32, const_shape![BN]);
                let n_in: i32 = sum_i32::<BN>(select(in_chunk, one_n, zero_n));
                // Only tiles holding chunk positions read the exact copy.
                if OWN == 0i32 {
                    if n_in > 0i32 {
                        let crow: Tile<i32, { [BN] }> = kps - cut_t + broadcast_scalar(kvh * t_max, const_shape![BN]);
                        let cvrow: Tile<i32, { [BN] }> = kps - cut_t + broadcast_scalar((2i32 + kvh) * t_max, const_shape![BN]);
                        let crow: Tile<i32, { [BN] }> = select(in_chunk, crow, zero_n);
                        let cvrow: Tile<i32, { [BN] }> = select(in_chunk, cvrow, zero_n);
                        let kx: Tile<f16, { [BN, 256] }> = load_kv::<BN, 0>(kvc, kv8, kv8s, kv4, kv4s, crow, in_chunk);
                        let vx: Tile<f16, { [BN, 256] }> = load_kv::<BN, 0>(kvc, kv8, kv8s, kv4, kv4s, cvrow, in_chunk);
                        let ic2: Tile<bool, { [BN, 256] }> =
                            in_chunk.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, 256]);
                        kt = select(ic2, kx, kt);
                        vt = select(ic2, vx, vt);
                    }
                }
            }

            let s: Tile<f32, { [BN, 8] }> = mma(kt, qt, zero_s);
            let vs: Tile<bool, { [BN, 8] }> = valid.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, 8]);
            let s: Tile<f32, { [BN, 8] }> = select(vs, s * scale, neg_s);
            let s_t: Tile<f32, { [8, BN] }> = permute(s, transpose_2d);
            let smax: Tile<f32, { [8] }> = reduce_max(s_t, 1i32);
            let m_new: Tile<f32, { [8, 1] }> = max_tile(m, smax.reshape(const_shape![8, 1]));
            let pr: Tile<f32, { [8, BN] }> = exp(s_t - m_new.broadcast(const_shape![8, BN]));
            let vt8: Tile<bool, { [8, BN] }> = valid.reshape(const_shape![1, BN]).broadcast(const_shape![8, BN]);
            let pr: Tile<f32, { [8, BN] }> = select(vt8, pr, zero_pt);
            let alpha: Tile<f32, { [8, 1] }> = exp(m - m_new);
            let psum: Tile<f32, { [8] }> = reduce_sum(pr, 1i32);
            l = l * alpha + psum.reshape(const_shape![8, 1]);
            let pp: Tile<f32, { [BN, 8] }> = permute(pr, transpose_2d);
            let p16: Tile<f16, { [BN, 8] }> = convert_tile(pp);
            let v_tr: Tile<f16, { [256, BN] }> = permute(vt, transpose_2d);
            let a_row: Tile<f32, { [1, 8] }> = alpha.reshape(const_shape![1, 8]);
            acc = acc * a_row.broadcast(const_shape![256, 8]);
            acc = mma(v_tr, p16, acc);
            m = m_new;
        }
        if splits == 1i32 {
            let l_row: Tile<f32, { [1, 8] }> = l.reshape(const_shape![1, 8]);
            let o: Tile<f32, { [256, 8] }> = true_div(acc, l_row.broadcast(const_shape![256, 8]));
            let o8: Tile<f32, { [8, 256] }> = permute(o, transpose_2d);
            // Gate pre-activations proj[t, (8 kvh + i) * 512 + 256 + d].
            let hi: Tile<i32, { [8] }> = iota(const_shape![8]);
            let c512: Tile<i32, { [8] }> = constant(512i32, const_shape![8]);
            let hoff: Tile<i32, { [8] }> = (hi + broadcast_scalar(kvh * 8i32, const_shape![8])) * c512;
            let cg: Tile<i32, { [256] }> = iota(const_shape![256]);
            let hoff2: Tile<i32, { [8, 256] }> = hoff.reshape(const_shape![8, 1]).broadcast(const_shape![8, 256]);
            let cg2: Tile<i32, { [8, 256] }> = cg.reshape(const_shape![1, 256]).broadcast(const_shape![8, 256]);
            let goff: Tile<i32, { [8, 256] }> =
                hoff2 + cg2 + broadcast_scalar(t * 9216i32 + 256i32, const_shape![8, 256]);
            let gb: PointerTile<*const f32, { [] }> = pointer_to_tile(proj.as_ptr());
            let gb1: PointerTile<*const f32, { [1, 1] }> = gb.reshape(const_shape![1, 1]);
            let gb2: PointerTile<*const f32, { [8, 256] }> = gb1.broadcast(const_shape![8, 256]);
            let gp: PointerTile<*const f32, { [8, 256] }> = addptr_tile(gb2, goff);
            // SAFETY: row t < t_len of proj, gate columns of this kv head's query heads.
            let (gate, _tg): (Tile<f32, { [8, 256] }>, Token) = unsafe {
                load_ptr_tko(gp, ordering::Relaxed, Some(scope::Device), None, None, None, Latency::<0>)
            };
            let one: Tile<f32, { [8, 256] }> = constant(1.0f32, const_shape![8, 256]);
            let zero: Tile<f32, { [8, 256] }> = constant(0.0f32, const_shape![8, 256]);
            let sig: Tile<f32, { [8, 256] }> = true_div(one, one + exp(zero - gate));
            let y: Tile<f32, { [8, 256] }> = o8 * sig;
            let y16: Tile<f16, { [8, 256] }> = convert_tile(y);
            let mut op = unsafe { out.partition_full_mut(const_shape![1, 2048]) };
            op.store(y16.reshape(const_shape![1, 2048]), [t, kvh]);
        } else {
            let prow: i32 = (t * 2i32 + kvh) * splits + split;
            let acc8: Tile<f32, { [8, 256] }> = permute(acc, transpose_2d);
            let mut ap = unsafe { part_acc.partition_full_mut(const_shape![1, 8, 256]) };
            ap.store(acc8.reshape(const_shape![1, 8, 256]), [prow, 0i32, 0i32]);
            let mut mp = unsafe { part_m.partition_full_mut(const_shape![1, 8]) };
            mp.store(m.reshape(const_shape![1, 8]), [prow, 0i32]);
            let mut lp = unsafe { part_l.partition_full_mut(const_shape![1, 8]) };
            lp.store(l.reshape(const_shape![1, 8]), [prow, 0i32]);
        }
    }

    /// Combines the S `qsa_attend` splits of (token t, head h) and applies
    /// the output gate: `out[t, h*256..]`. Grid: (T, 16).
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_merge<const S: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        part_acc: &Tensor<f32, { [-1, -1, -1] }>,
        part_m: &Tensor<f32, { [-1, -1] }>,
        part_l: &Tensor<f32, { [-1, -1] }>,
        proj: &Tensor<f32, { [-1, -1] }>,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(gtok); part_acc.set_token(gtok); part_m.set_token(gtok); part_l.set_token(gtok); proj.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let h: i32 = pid.1;
        let blk: i32 = t * 2i32 + h / 8i32;
        let i: i32 = h % 8i32;
        let m2: Tile<f32, { [S, 1] }> = part_m.partition(const_shape![S, 1]).load([blk, i]);
        let ms: Tile<f32, { [S] }> = m2.reshape(const_shape![S]);
        let l2: Tile<f32, { [S, 1] }> = part_l.partition(const_shape![S, 1]).load([blk, i]);
        let ls: Tile<f32, { [S] }> = l2.reshape(const_shape![S]);
        let a3: Tile<f32, { [S, 1, 256] }> = part_acc.partition(const_shape![S, 1, 256]).load([blk, i, 0i32]);
        let accs: Tile<f32, { [S, 256] }> = a3.reshape(const_shape![S, 256]);
        let mmax: Tile<f32, { [1] }> = reduce_max(ms, 0i32);
        let mmax: f32 = tile_to_scalar(mmax.reshape(const_shape![]));
        let w: Tile<f32, { [S] }> = exp(ms - broadcast_scalar(mmax, const_shape![S]));
        let lw: Tile<f32, { [1] }> = reduce_sum(ls * w, 0i32);
        let lw: f32 = tile_to_scalar(lw.reshape(const_shape![]));
        let w2: Tile<f32, { [S, 1] }> = w.reshape(const_shape![S, 1]);
        let wacc: Tile<f32, { [S, 256] }> = accs * w2.broadcast(const_shape![S, 256]);
        let acc: Tile<f32, { [256] }> = reduce_sum(wacc, 0i32);
        let acc: Tile<f32, { [1, 256] }> = acc.reshape(const_shape![1, 256]);
        let gate: Tile<f32, { [1, 256] }> = proj.partition(const_shape![1, 256]).load([t, 2i32 * h + 1i32]);
        let one: Tile<f32, { [1, 256] }> = constant(1.0f32, const_shape![1, 256]);
        let zero: Tile<f32, { [1, 256] }> = constant(0.0f32, const_shape![1, 256]);
        let sig: Tile<f32, { [1, 256] }> = true_div(one, one + exp(zero - gate));
        let lb: Tile<f32, { [1, 256] }> = broadcast_scalar(lw, const_shape![1, 256]);
        let o: Tile<f32, { [1, 256] }> = true_div(acc, lb) * sig;
        let o16: Tile<f16, { [1, 256] }> = convert_tile(o);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 256]) };
        op.store(o16, [t, h]);
    }
}
