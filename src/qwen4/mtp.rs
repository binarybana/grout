//! The MTP (NEXTN) draft layer of Qwen4-35B-A3B (PLAN_NEXT §S.1/§S.2,
//! RESEARCH §5.8, REFERENCE "MTP (NEXTN) reference"). Agent M1, Phase S.
//!
//! ```text
//! e   = embed_tokens[x_{p+1}]                                (shared, f16)
//! eh  = fc_embedding(f16(rms(e) · (1 + pre_fc_norm_embedding)))          [2048]
//! hn  = f16(rms(H_p) · (1 + pre_fc_norm_hidden))       ONE RMS over 8192
//! X0  = fc_hidden(hn.view(4, 2048)) + eh               eh added to every stream
//! H'  = QSA + MoE decoder layer on X0                   own HC mixers, KV, indexer, 256 experts; no PLE
//! logits = lm_head(mtp.hyper_connection_mixer(H'))     final mixer without inject; lm_head shared
//! ```
//! Row j of the MTP cache is `(H_j, x_{j+1})` at the TARGET position j
//! (vLLM / SGLang; llama.cpp's +1 shift is not followed). `H_j` is the
//! trunk residual after layer 39 (before the final mixer).
//!
//! Weights (`load`): fc_embedding / fc_hidden, the layer's q/k/v/o, HC
//! mixers and shared expert Q8_0; router, indexer f16; norms f32 (+1
//! folded); the 256 routed experts are BF16 in the checkpoint and are
//! quantized at load on the GPU, to NVFP4 by default (`nvfp4_quant`, the
//! reference's `nvfp4_quantize_weight` bit for bit: per (expert,
//! projection) `gs = amax / (6·448)`, per 16 `s = e4m3(amax16 / (6·gs))`
//! (0 → 1), e2m1 RNE of `w / (s·gs)`), into the trunk's `Nvfp4Experts`
//! layout so every trunk MoE kernel runs them; `MtpExpertFmt::Q8` (Q8_0,
//! the reference's lossless format) runs the GEMVs of `mtp_kernels.rs`.
//!
//! Runtime API (the spec loop's; positions come from a device
//! `StepParams` block, so every launch sequence below is graph-capturable
//! at a fixed row count):
//! - [`Mtp::set_rows`] (host upload of the extend rows' `StepParams`) +
//!   [`Mtp::extend`]: the MTP layer over `n` rows `(H_j, x_{j+1})` at
//!   positions `pos0..pos0 + n` (prefill chunks, the draft extend after a
//!   verify). Writes the MTP layer's K/V, pooled indexer keys and tail,
//!   keeps the last row's `H'` (`hs` row 0) and its indexer query (index
//!   share), and drafts step 1 from the last row: `draft_ids[0]`,
//!   `draft_conf[0]`.
//! - [`Mtp::draft`]: chained steps 2..=k (`H'` of step i − 1 and token
//!   `d_{i−1}` at position `p + i − 1`), `IndexMode::Exact` (indexer per
//!   step, causal over the MTP cache incl. earlier draft rows and itself) or
//!   `IndexMode::Share` (vLLM `index_share_for_mtp_iteration`: exactly row
//!   p's selected groups and open-group tail). Draft rows write K/V and
//!   pooled keys beyond the cache's `len` (overwritten by the next extend)
//!   and their indexer tails into private buffers, so the cache is exactly
//!   the post-extend cache again afterwards (no rollback work).
//! - Draft tokens / confidences: device `draft_ids` / `draft_conf` (slot
//!   i − 1 for step i), and the same in pinned mapped host memory
//!   ([`Mtp::host_drafts`]).
//! - Head: full lm_head (`[VOCAB]`) or the hot-vocabulary head (§S.2: the
//!   `HOT_VOCAB` most frequent tokens' lm_head rows gathered at load,
//!   argmax over the subset; `hot_vocab.bits`).

use super::config::{HC, HIDDEN, IDX_DIM, IDX_HEADS, IDX_PROJ_ROWS, MOE_INTER, NUM_EXPERTS, RESID, RMS_EPS, ROUTER_ROWS, SHARED_INTER, TOP_K, VOCAB};
use super::dense::{linear_f16, linear_q8};
use super::hc::{HcScratch, hc_inject, hc_pre};
use super::moe::{self, MoeScratch, moe_block};
use super::qsa::{QsaCache, QsaFormat, QsaNorms, QsaScratch, Selection, qsa_attend_launch, qsa_core, qsa_prep_launch, qsa_select};
use super::sample::VOCAB_PAD;
use super::simt::{self, SimtScratch};
use super::weights::{Files, HcWeights, Loader, MoeWeights, Nvfp4Experts, QsaWeights};
use super::{Alloc, D, Q8Weight, SP_WORDS, StepParams, dptr, nbytes};
use crate::inkling::kernels::load_bf16_to_q8;
use crate::inkling::upload::{Dst, Job};
use crate::inkling::weights::{Q8_BLOCK, borrow};
use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::core::{bf16, f16};
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{PinnedHostBuffer, Stream, f4e2m1fnx2, f8e4m3fn, memcpy_dtod_async, memcpy_htod_async};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use safetensors::Dtype;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[path = "mtp_kernels.rs"]
pub mod kernels;
use kernels::{
    mtp_add_eh, mtp_argmax_cands, mtp_argmax_final, mtp_draft_sp, mtp_gather_q8, mtp_norm_e, mtp_norm_h, mtp_q8_down, mtp_q8_up,
    nvfp4_amax, nvfp4_quant,
};

/// Rows of the built-in hot-vocabulary draft head (§S.2; `hot_vocab.bits`):
/// 64K tokens ranked by the model's own replies, then the corpora (TODO.md
/// "S2: draft head"). The default draft head (`LoadOpts::hot_vocab`).
pub const HOT_VOCAB: usize = 65_536;
/// Deepest chained draft (steps 1..=K_MAX).
pub const K_MAX: usize = 3;
/// The hot-vocabulary token set: a bitmap over `VOCAB` (bit `i % 8` of byte
/// `i / 8`), `HOT_VOCAB` bits set. Written by `examples/qwen4_hot_vocab.rs`.
pub static HOT_VOCAB_BITS: &[u8] = include_bytes!("hot_vocab.bits");

/// Format of the MTP layer's routed experts (BF16 in the checkpoint).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpExpertFmt {
    /// NVFP4 at load (`nvfp4_quant`), the trunk's MoE kernels (0.45 GB).
    Nvfp4,
    /// Q8_0 at load (lossless in the reference), `mtp_q8_*` GEMVs (0.86 GB).
    Q8,
}

impl MtpExpertFmt {
    /// `GROUT_QWEN4_MTP_EXPERTS=q8|nvfp4` (default nvfp4).
    pub fn from_env() -> Self {
        match std::env::var("GROUT_QWEN4_MTP_EXPERTS").as_deref() {
            Ok("q8") | Ok("Q8") => Self::Q8,
            _ => Self::Nvfp4,
        }
    }
}

/// How draft steps >= 2 pick their keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexMode {
    /// Indexer per step, causal over the MTP cache, earlier draft rows and
    /// the row itself.
    Exact,
    /// The step-1 row's selected groups + its open-group tail (vLLM
    /// `index_share_for_mtp_iteration`).
    Share,
}

/// Q8_0 routed experts (fallback format).
pub struct Q8Experts {
    /// `[E·1024, 2048]`: expert e's gate rows `e·1024 + [0, 512)`, up rows
    /// `e·1024 + [512, 1024)` (the checkpoint's `gate_up_proj` order).
    pub w13: Q8Weight,
    /// `[E·2048, 512]`.
    pub w2: Q8Weight,
}

pub enum MtpMlp {
    Nvfp4(MoeWeights),
    Q8 { router: D<f16>, experts: Q8Experts, shared_gate_up: Q8Weight, shared_down: Q8Weight },
}

pub struct MtpWeights {
    /// `pre_fc_norm_embedding` `[HIDDEN]`, `pre_fc_norm_hidden` `[RESID]`
    /// f32, +1 folded (Gemma RMSNorm).
    pub norm_e: D<f32>,
    pub norm_h: D<f32>,
    /// `fc_embedding`, `fc_hidden` Q8_0 `[HIDDEN, HIDDEN]`.
    pub fc_e: Q8Weight,
    pub fc_h: Q8Weight,
    pub attn_hc: HcWeights,
    pub qsa: QsaWeights,
    pub mlp_hc: HcWeights,
    pub mlp: MtpMlp,
    /// `mtp.hyper_connection_mixer` (no inject rows).
    pub final_hc: HcWeights,
    pub fmt: MtpExpertFmt,
    /// Device bytes of all of the above / of the routed experts.
    pub bytes: usize,
    pub expert_bytes: usize,
}

/// Experts per upload job (scratch = one job's BF16 bytes: 64 MiB gate_up).
const EJ: usize = 16;

/// Loads the `mtp.*` tensors onto `stream`'s device.
pub fn load(model_dir: &Path, fmt: MtpExpertFmt, stream: &Arc<Stream>) -> Result<MtpWeights> {
    let t0 = Instant::now();
    let files = Files::open(model_dir)?;
    let mut ld = Loader::new(&files, stream, |n| n.starts_with("mtp."))?;
    let lp = "mtp.layers.0";
    let norm_e = ld.f32("mtp.pre_fc_norm_embedding.weight", HIDDEN, true)?;
    let norm_h = ld.f32("mtp.pre_fc_norm_hidden.weight", RESID, true)?;
    let fc_e = ld.q8(&["mtp.fc_embedding.weight"], HIDDEN, HIDDEN, false)?;
    let fc_h = ld.q8(&["mtp.fc_hidden.weight"], HIDDEN, HIDDEN, false)?;
    let attn_hc = ld.hc(&format!("{lp}.attn_hyper_connection"), true)?;
    let qsa = ld.qsa(lp)?;
    let mlp_hc = ld.hc(&format!("{lp}.mlp_hyper_connection"), true)?;
    let (gate, sg) = (format!("{lp}.mlp.gate.weight"), format!("{lp}.mlp.shared_expert_gate.weight"));
    ld.view(&gate, Dtype::BF16, &[NUM_EXPERTS, HIDDEN])?;
    ld.view(&sg, Dtype::BF16, &[1, HIDDEN])?;
    let router = ld.f16_host(&[&gate, &sg], ROUTER_ROWS, HIDDEN)?;
    let s = format!("{lp}.mlp.shared_expert");
    let shared_gate_up = ld.q8_interleaved(&format!("{s}.gate_proj.weight"), &format!("{s}.up_proj.weight"), SHARED_INTER, HIDDEN)?;
    let dn = format!("{s}.down_proj.weight");
    ld.view(&dn, Dtype::BF16, &[HIDDEN, SHARED_INTER])?;
    let shared_down = ld.q8(&[&dn], HIDDEN, SHARED_INTER, false)?;
    let ex = format!("{lp}.mlp.experts");
    let before = ld.bytes.experts;
    let mlp = match fmt {
        MtpExpertFmt::Nvfp4 => {
            let experts = nvfp4_experts(&mut ld, &ex)?;
            MtpMlp::Nvfp4(MoeWeights { router, experts, shared_gate_up, shared_down })
        }
        MtpExpertFmt::Q8 => {
            let experts = q8_experts(&mut ld, &ex)?;
            MtpMlp::Q8 { router, experts, shared_gate_up, shared_down }
        }
    };
    let expert_bytes = ld.bytes.experts - before;
    let final_hc = ld.hc("mtp.hyper_connection_mixer", false)?;
    let bytes = ld.finish(&format!("mtp ({fmt:?} experts)"), t0)?.total();
    Ok(MtpWeights { norm_e, norm_h, fc_e, fc_h, attn_hc, qsa, mlp_hc, mlp, final_hc, fmt, bytes, expert_bytes })
}

/// BF16 `[E, 1024, 2048]` gate_up / `[E, 2048, 512]` down → NVFP4 in the
/// trunk layout (w13 rows interleaved gate_i / up_i), per `EJ`-expert job.
fn nvfp4_experts(ld: &mut Loader, ex: &str) -> Result<Nvfp4Experts> {
    let (e, i, h) = (NUM_EXPERTS, MOE_INTER, HIDDEN);
    let rows13 = e * 2 * i;
    let rows2 = e * h;
    let w13 = ld.alloc::<f4e2m1fnx2>(&[rows13, h / 2])?;
    let s13 = ld.alloc::<f8e4m3fn>(&[rows13, h / 16])?;
    let g13 = ld.alloc::<f32>(&[e, 2])?;
    let w2 = ld.alloc::<f4e2m1fnx2>(&[rows2, i / 2])?;
    let s2 = ld.alloc::<f8e4m3fn>(&[rows2, i / 16])?;
    let g2 = ld.alloc::<f32>(&[e])?;
    // gate_up: P = 2·EJ projections of [512, 2048] per job (H = 2).
    let gu = format!("{ex}.gate_up_proj");
    let (file, off) = ld.locate(ld.view(&gu, Dtype::BF16, &[e, 2 * i, h])?)?;
    for e0 in (0..e).step_by(EJ) {
        let (pw, ps, pg) = (
            dptr(&w13) + (e0 * 2 * i * h / 2) as u64,
            dptr(&s13) + (e0 * 2 * i * h / 16) as u64,
            dptr(&g13) + (e0 * 2 * 4) as u64,
        );
        let st = ld.stream.clone();
        ld.jobs.push(Job {
            file,
            off: off + (e0 * 2 * i * h * 2) as u64,
            len: EJ * 2 * i * h * 2,
            dst: Dst::Convert(Box::new(move |ctx, scratch| {
                quant_launch::<2>(ctx, &st, scratch, pw, ps, pg, 2 * EJ, i, h)
            })),
        });
    }
    let dn = format!("{ex}.down_proj");
    let (file, off) = ld.locate(ld.view(&dn, Dtype::BF16, &[e, h, i])?)?;
    for e0 in (0..e).step_by(EJ) {
        let (pw, ps, pg) =
            (dptr(&w2) + (e0 * h * i / 2) as u64, dptr(&s2) + (e0 * h * i / 16) as u64, dptr(&g2) + (e0 * 4) as u64);
        let st = ld.stream.clone();
        ld.jobs.push(Job {
            file,
            off: off + (e0 * h * i * 2) as u64,
            len: EJ * h * i * 2,
            dst: Dst::Convert(Box::new(move |ctx, scratch| quant_launch::<1>(ctx, &st, scratch, pw, ps, pg, EJ, h, i))),
        });
    }
    ld.bytes.experts += rows13 * (h / 2 + h / 16) + rows2 * (i / 2 + i / 16) + 3 * e * 4;
    Ok(Nvfp4Experts { w13, s13, g13, w2, s2, g2 })
}

/// Rows per CTA of `nvfp4_quant` / `nvfp4_amax` for K (512 values of 16).
fn quant_br(k: usize) -> usize {
    8192 / k
}

/// `nvfp4_amax` + `nvfp4_quant` over `p` projections of `[r, k]` bf16 at
/// `src` into `w` / `s` (`[p / H · r, H · k / 2]` / `[.., H · k / 16]`) and
/// `g` (`[p]` f32). Public for the bit-exactness test.
#[allow(clippy::too_many_arguments)]
pub fn quant_launch<const H: usize>(
    ctx: &ExecutionContext,
    stream: &Stream,
    src: u64,
    w: u64,
    s: u64,
    g: u64,
    p: usize,
    r: usize,
    k: usize,
) -> Result<()> {
    ensure!(k == 2048 || k == 512, "nvfp4_quant: K = {k}");
    ensure!(p.is_multiple_of(H), "nvfp4_quant: {p} projections, H = {H}");
    let br = quant_br(k);
    ensure!(r.is_multiple_of(br), "nvfp4_quant: {r} rows");
    let rt = r / br;
    // SAFETY: the caller's ranges are live device memory of these sizes,
    // used on this stream only.
    let (x, wv, sv, gv) = unsafe {
        (
            borrow::<bf16>(stream, src, &[p * r, k]),
            borrow::<f4e2m1fnx2>(stream, w, &[p / H * r, H * k / 2]),
            borrow::<f8e4m3fn>(stream, s, &[p / H * r, H * k / 16]),
            borrow::<f32>(stream, g, &[p]),
        )
    };
    unsafe {
        nvfp4_amax(&gv, &x, rt as i32)
            .generics(vec![br.to_string(), k.to_string()])
            .grid((p as u32, 1, 1))
            .execute(ctx)
    }
    .map_err(|e| anyhow!("kernel `nvfp4_amax` failed: {e:?}"))?;
    let n16 = br * k / 16;
    unsafe {
        nvfp4_quant(&wv, &sv, &x, &gv, rt as i32)
            .generics(vec![br.to_string(), k.to_string(), (k / 2).to_string(), (k / 16).to_string(), n16.to_string(), H.to_string()])
            .grid((rt as u32, p as u32, 1))
            .execute(ctx)
    }
    .map_err(|e| anyhow!("kernel `nvfp4_quant` failed: {e:?}"))?;
    Ok(())
}

/// BF16 experts → Q8_0 (`load_bf16_to_q8`, bit-exact with the host
/// `quantize_q8_0`), as stored (gate rows then up rows per expert).
fn q8_experts(ld: &mut Loader, ex: &str) -> Result<Q8Experts> {
    let (e, i, h) = (NUM_EXPERTS, MOE_INTER, HIDDEN);
    let mut out = Vec::new();
    for (name, rows, cols) in [(format!("{ex}.gate_up_proj"), 2 * i, h), (format!("{ex}.down_proj"), h, i)] {
        let q = ld.alloc::<i8>(&[e * rows, cols])?;
        let s = ld.alloc::<f16>(&[e * rows, cols / Q8_BLOCK])?;
        let (file, off) = ld.locate(ld.view(&name, Dtype::BF16, &[e, rows, cols])?)?;
        for e0 in (0..e).step_by(EJ) {
            let nb = EJ * rows * cols / Q8_BLOCK;
            let (qp, sp) = (dptr(&q) + (e0 * rows * cols) as u64, dptr(&s) + (e0 * rows * cols / Q8_BLOCK * 2) as u64);
            let st = ld.stream.clone();
            ld.jobs.push(Job {
                file,
                off: off + (e0 * rows * cols * 2) as u64,
                len: EJ * rows * cols * 2,
                dst: Dst::Convert(Box::new(move |ctx, scratch| {
                    const BB: usize = 256;
                    // SAFETY: scratch holds this job's bf16 bytes; q/s ranges are live.
                    let (x, qv, sv) = unsafe {
                        (
                            borrow::<bf16>(&st, scratch, &[nb, Q8_BLOCK]),
                            borrow::<i8>(&st, qp, &[nb, Q8_BLOCK]),
                            borrow::<f16>(&st, sp, &[nb]),
                        )
                    };
                    unsafe { load_bf16_to_q8(&qv, &sv, &x).generics(vec![BB.to_string()]).grid((nb.div_ceil(BB) as u32, 1, 1)).execute(ctx) }
                        .map(|_| ())
                        .map_err(|e| anyhow!("load_bf16_to_q8 failed: {e:?}"))
                })),
            });
        }
        ld.bytes.experts += e * rows * (cols + cols / Q8_BLOCK * 2);
        out.push(Q8Weight { q, s, rows: e * rows, cols });
    }
    let w2 = out.pop().context("q8 experts")?;
    let w13 = out.pop().context("q8 experts")?;
    Ok(Q8Experts { w13, w2 })
}

// ---- Runtime ----------------------------------------------------------------

/// The engine buffers and scratch the MTP layer borrows (it runs on the
/// engine's stream between trunk chunks, never concurrently with them).
pub struct MtpIo<'a> {
    /// Residual ping-pong `[t_max, RESID]` f32 (the trunk's `b.x`).
    pub x: &'a [D<f32>; 2],
    /// Block input `[t_max, HIDDEN]` f16, output `[t_max, HIDDEN]` f32,
    /// inject weights `[t_max, HC]` f32.
    pub m: &'a D<f16>,
    pub y: &'a D<f32>,
    pub inj: &'a D<f32>,
    pub hc: &'a HcScratch,
    pub qsa: &'a QsaScratch,
    pub moe: &'a MoeScratch,
    pub simt: &'a SimtScratch,
    /// Shared embedding table `[VOCAB, HIDDEN]` f16 and lm_head.
    pub embed: &'a Tensor<f16>,
    pub lm_head: &'a Q8Weight,
}

/// Hot-vocabulary draft head: lm_head rows of `HOT_VOCAB` tokens (ascending
/// id, so argmax ties still go to the lowest token id).
pub struct HotHead {
    pub w: Q8Weight,
    /// `[HOT_VOCAB]` i32: head row → token id.
    pub map: D<i32>,
    pub ids: Vec<u32>,
}

impl HotHead {
    /// Device bytes of a head of `n` rows.
    pub fn bytes(n: usize) -> usize {
        n * (HIDDEN + HIDDEN / Q8_BLOCK * 2) + nbytes::<i32>(n)
    }
}

/// Token ids of the hot set, ascending: the bitmap `GROUT_QWEN4_MTP_HOT_FILE`
/// (any number of bits set) if given, else the built-in `hot_vocab.bits`.
pub fn hot_vocab_ids() -> Vec<u32> {
    let file = std::env::var("GROUT_QWEN4_MTP_HOT_FILE").ok().filter(|v| !v.is_empty());
    let bits = match file.as_deref().map(std::fs::read) {
        Some(Ok(b)) => std::borrow::Cow::Owned(b),
        Some(Err(e)) => panic!("GROUT_QWEN4_MTP_HOT_FILE: {e}"),
        None => std::borrow::Cow::Borrowed(HOT_VOCAB_BITS),
    };
    (0..VOCAB as u32).filter(|&i| bits.get(i as usize / 8).is_some_and(|b| b >> (i % 8) & 1 == 1)).collect()
}

/// Rows of the hot head [`hot_vocab_ids`] builds.
pub fn hot_vocab_len() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| hot_vocab_ids().len())
}

/// Argmax candidate slots (`VOCAB_PAD / 1024` = 243 blocks, padded).
const ARG_BS: usize = 1024;
const ARG_NBP: usize = 256;

/// One draft step's result on the host.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draft {
    pub token: u32,
    /// Probability of `token` under the draft head's softmax (over the hot
    /// subset with the hot head).
    pub conf: f32,
}

/// The MTP layer's default QSA cache format (`LoadOpts::mtp_qsa`;
/// `GROUT_QWEN4_MTP_KV` / `GROUT_QWEN4_MTP_INDEXER` override it): NVFP4 K/V
/// (the chunk's own rows from the exact copy) + fp8 pooled indexer keys,
/// the trunk's default, whatever the trunk's `--kv-dtype`. 608 B/token vs
/// 2112 for f16; acceptance unchanged (TODO.md "S2: draft cache").
pub const MTP_QSA: QsaFormat = QsaFormat::NVFP4_FP8;

pub struct Mtp {
    pub w: MtpWeights,
    /// The MTP layer's own QSA cache (K/V, pooled keys, indexer tail).
    pub cache: QsaCache,
    /// Indexer tails written by draft steps (the cache's stay untouched).
    tails: [D<f32>; 2],
    /// `[K_MAX + 1, RESID]` f32: row 0 = `H'` of the last extend row, row
    /// i − 1 = `H'` of draft step i.
    pub hs: D<f32>,
    /// `[4 · SP_WORDS]` i32: extend rows | step 2 | step 3 | share (row p).
    pub sp: D<i32>,
    /// Indexer query of the last extend row (index share) `[1, 512]` f16.
    last_iq: D<f16>,
    /// Full-vocab logits `[VOCAB_PAD]` (last head) and the hot head's
    /// `[hot rows]`.
    pub logits: D<f32>,
    pub hot_logits: D<f32>,
    pub hot: Option<HotHead>,
    use_hot: bool,
    cand_v: D<f32>,
    cand_i: D<i32>,
    cand_s: D<f32>,
    /// `[8]` i32 / f32: slot i − 1 = draft step i.
    pub draft_ids: D<i32>,
    pub draft_conf: D<f32>,
    /// Pinned mapped host words: tokens 0..8, confidence bits 8..16.
    host: PinnedHostBuffer<i32>,
    host_view: D<i32>,
    /// MTP rows in the cache (positions `0..len`); the last one is the
    /// draft start p.
    pub len: usize,
    /// Host mirror of the extend rows' `StepParams`.
    ext: StepParams,
    /// M-RoPE words (`StepParams::img_end`, `rope_delta`) the trunk's
    /// chunks carry, copied into the extend rows (`engine_vision.rs`).
    pub mrope: [i32; 2],
    /// Rows `a..b` of the next [`Self::extend`] whose next token is an image
    /// pad: their embedding input is the image feature row the caller put
    /// in `io.y` (`engine_vision.rs`; vLLM / SGLang feed the draft layer the
    /// multimodal embeddings). Taken by that extend.
    pub feat_rows: Vec<(usize, usize)>,
}

impl Mtp {
    pub fn new(stream: &Arc<Stream>, w: MtpWeights, lm_head: &Q8Weight, max_seq: usize, hot: bool, fmt: QsaFormat) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let host = PinnedHostBuffer::<i32>::zeroed(stream.context(), 16).map_err(|e| anyhow!("pinned host alloc failed: {e:?}"))?;
        let logits = a.zeros::<f32>(&[VOCAB_PAD])?;
        // SAFETY: page-locked host memory is device-accessible at the same
        // address (UVA); `host` lives in the struct next to the view.
        let host_view =
            Arc::new(unsafe { Tensor::<i32>::borrow_raw_parts(host.as_ptr() as u64, logits.context().clone(), vec![16], vec![1]) });
        let hot = if hot { Some(build_hot(stream, lm_head)?) } else { None };
        Ok(Self {
            w,
            cache: QsaCache::new(stream, max_seq, fmt)?,
            tails: a.pair(&[4, IDX_DIM])?,
            hs: a.zeros(&[K_MAX + 1, RESID])?,
            sp: a.zeros(&[4 * SP_WORDS])?,
            last_iq: a.zeros(&[1, IDX_HEADS * IDX_DIM])?,
            logits,
            hot_logits: a.zeros(&[hot.as_ref().map_or(1, |h| h.ids.len())])?,
            use_hot: hot.is_some(),
            hot,
            cand_v: a.zeros(&[ARG_NBP])?,
            cand_i: a.zeros(&[ARG_NBP])?,
            cand_s: a.zeros(&[ARG_NBP])?,
            draft_ids: a.zeros(&[8])?,
            draft_conf: a.zeros(&[8])?,
            host,
            host_view,
            len: 0,
            ext: StepParams::chunk(0, 0),
            mrope: [0, 0],
            feat_rows: Vec::new(),
        })
    }

    /// Device bytes the runtime allocates for `max_seq` (excluding the
    /// weights): the MTP QSA cache and the small buffers; `hot` adds the
    /// hot head (fit check).
    pub fn state_bytes(max_seq: usize, hot: bool, fmt: QsaFormat) -> usize {
        QsaCache::bytes(max_seq, fmt)
            + nbytes::<f32>(2 * 4 * IDX_DIM + (K_MAX + 1) * RESID + VOCAB_PAD + 2 * ARG_NBP + 8)
            + nbytes::<i32>(4 * SP_WORDS + ARG_NBP + 8)
            + nbytes::<f16>(IDX_HEADS * IDX_DIM)
            + if hot { HotHead::bytes(hot_vocab_len()) + nbytes::<f32>(hot_vocab_len()) } else { nbytes::<f32>(1) }
    }

    pub fn reset(&mut self) {
        self.cache.reset();
        self.len = 0;
    }

    /// Draft over the hot-vocabulary head (if built) or the full lm_head.
    pub fn set_hot(&mut self, on: bool) {
        self.use_hot = on && self.hot.is_some();
    }

    pub fn hot_on(&self) -> bool {
        self.use_hot
    }

    /// Whether `tok` is in the hot set (false without a hot head).
    pub fn hot_contains(&self, tok: u32) -> bool {
        self.hot.as_ref().is_some_and(|h| h.ids.binary_search(&tok).is_ok())
    }

    /// Uploads the extend rows' `StepParams` (`n` rows at `pos0`; host,
    /// stream-ordered, pageable source: not inside a capture).
    pub fn set_rows(&mut self, stream: &Arc<Stream>, pos0: usize, n: usize) -> Result<()> {
        let [img_end, rope_delta] = self.mrope;
        self.ext = StepParams { img_end, rope_delta, ..StepParams::chunk(pos0, n) };
        let w = self.ext.words();
        // SAFETY: `sp` holds 4 * SP_WORDS i32; pageable source staged.
        unsafe { memcpy_htod_async(dptr(&self.sp), w.as_ptr(), SP_WORDS, stream) }.map_err(|e| anyhow!("MTP StepParams H2D failed: {e:?}"))
    }

    /// Row `i` of `sp` as a `[SP_WORDS]` view.
    fn sp_row(&self, i: usize) -> D<i32> {
        // SAFETY: a view inside `sp`, used while `self` lives.
        Arc::new(unsafe {
            Tensor::borrow_raw_parts(dptr(&self.sp) + (i * SP_WORDS * 4) as u64, self.sp.context().clone(), vec![SP_WORDS as i32], vec![1])
        })
    }

    /// The MTP layer over `n` rows at `pos0..pos0 + n` (`set_rows(pos0, n)`
    /// first; `self.len == pos0`): `H` rows in `io.x[h]` (rows `0..n`), next
    /// tokens `ids` (`[>= n]` i32). Leaves `io.x` / `io.m` / `io.y` junk,
    /// `hs` row 0 = the last row's `H'`, and drafts step 1 (slot 0).
    /// Returns the `io.x` index holding the rows' `H'`.
    pub fn extend(&mut self, ctx: &ExecutionContext, io: &MtpIo, h: usize, ids: &Tensor<i32>, pos0: usize, n: usize) -> Result<usize> {
        ensure!(self.len == pos0 && self.cache.len == pos0, "mtp: cache holds {} rows, extend at {pos0}", self.len);
        ensure!(n >= 1 && n <= io.m.shape()[0] as usize, "mtp: extend of {n} rows");
        let sp = self.sp_row(0);
        let feat = std::mem::take(&mut self.feat_rows);
        self.fuse(ctx, io, &io.x[h], ids, n, &io.x[h ^ 1], &feat)?;
        let cur = self.layer(ctx, io, h ^ 1, pos0, n, &sp, Attn::Prefill)?;
        let stream = ctx.get_cuda_stream();
        let row = RESID * 4;
        // SAFETY: device ranges inside live buffers; stream-ordered.
        unsafe {
            memcpy_dtod_async::<u8>(dptr(&self.hs), dptr(&io.x[cur]) + ((n - 1) * row) as u64, row, stream)
                .map_err(|e| anyhow!("mtp H' copy failed: {e:?}"))?;
            let iq = IDX_HEADS * IDX_DIM * 2;
            memcpy_dtod_async::<u8>(dptr(&self.last_iq), dptr(&io.qsa.iq) + ((n - 1) * iq) as u64, iq, stream)
                .map_err(|e| anyhow!("mtp iq copy failed: {e:?}"))?;
        }
        self.len = pos0 + n;
        self.head(ctx, io, 0, 0)?;
        Ok(cur)
    }

    /// Chained draft steps 2..=k from the last extend row p (step 1 = the
    /// extend's head, slot 0): step i reads `hs` row i − 2 and `draft_ids[i
    /// − 2]` and runs at position p + i − 1. No host sync; graph-capturable
    /// (one capture per `cache.cur` parity).
    pub fn draft(&mut self, ctx: &ExecutionContext, io: &MtpIo, k: usize, mode: IndexMode) -> Result<()> {
        ensure!((1..=K_MAX).contains(&k), "mtp: draft depth {k}");
        self.draft_steps(ctx, io, 2, k, mode)
    }

    /// Draft steps `from..=to` of [`Self::draft`] (`from >= 2`; steps run
    /// in order, a later call continuing where an earlier one stopped, as
    /// one call would).
    pub fn draft_steps(&mut self, ctx: &ExecutionContext, io: &MtpIo, from: usize, to: usize, mode: IndexMode) -> Result<()> {
        ensure!(from >= 2 && to <= K_MAX, "mtp: draft steps {from}..={to}");
        ensure!(self.len > 0, "mtp: draft before any extend");
        if from > to {
            return Ok(());
        }
        if from == 2 {
            unsafe { mtp_draft_sp(&*self.sp).grid((1, 1, 1)).execute(ctx) }.map_err(|e| anyhow!("kernel `mtp_draft_sp` failed: {e:?}"))?;
        }
        let p = self.len - 1;
        let share = self.sp_row(3);
        for i in from..=to {
            let pos = p + i - 1;
            let sp = self.sp_row(i - 1);
            // SAFETY: views of live buffers, used inside this call.
            let (h_in, ids) = unsafe {
                (
                    super::rows_view(&self.hs, i - 2, 1),
                    Arc::new(Tensor::<i32>::borrow_raw_parts(
                        dptr(&self.draft_ids) + ((i - 2) * 4) as u64,
                        self.draft_ids.context().clone(),
                        vec![1],
                        vec![1],
                    )),
                )
            };
            self.fuse(ctx, io, &h_in, &ids, 1, &io.x[0], &[])?;
            // Tails: step 2 reads the cache's, then the private pair alternates.
            let read = if i == 2 { self.cache.ik_tail[self.cache.cur].clone() } else { self.tails[i % 2].clone() };
            let view = self.cache.view([read, self.tails[(i + 1) % 2].clone()], pos);
            let attn = match mode {
                IndexMode::Exact => Attn::Draft(view, None),
                IndexMode::Share => Attn::Draft(view, Some((&*share, p))),
            };
            let cur = self.layer(ctx, io, 0, pos, 1, &sp, attn)?;
            let row = RESID * 4;
            // SAFETY: as in `extend`.
            unsafe {
                memcpy_dtod_async::<u8>(dptr(&self.hs) + ((i - 1) * row) as u64, dptr(&io.x[cur]), row, ctx.get_cuda_stream())
                    .map_err(|e| anyhow!("mtp H' copy failed: {e:?}"))?;
            }
            self.head(ctx, io, i - 1, i - 1)?;
        }
        Ok(())
    }

    /// Marks draft slots `from..k` of the host words (tokens and
    /// confidences) unwritten (-1) before a round's drafting is enqueued
    /// ([`Self::poll_draft`], [`Self::poll_conf`]).
    pub fn clear_host_drafts_from(&mut self, from: usize, k: usize) {
        let h = self.host.as_mut_slice();
        for i in (from..k).chain(8 + from..8 + k) {
            // SAFETY: plain store to a pinned word the device writes later
            // in stream order (nothing in flight writes it now).
            unsafe { std::ptr::write_volatile(&mut h[i], -1) };
        }
    }

    /// Draft step `i + 1`'s confidence once the device has written it
    /// (mapped host word; -1 bits = unwritten), else `None`.
    pub fn poll_conf(&self, i: usize) -> Option<f32> {
        // SAFETY: a device-written pinned word.
        let v = unsafe { std::ptr::read_volatile(&self.host.as_slice()[8 + i]) };
        (v != -1).then(|| f32::from_bits(v as u32))
    }

    /// Draft step `i + 1`'s token once the device has written it (mapped
    /// host word), else `None`.
    pub fn poll_draft(&self, i: usize) -> Option<u32> {
        // SAFETY: a device-written pinned word.
        let v = unsafe { std::ptr::read_volatile(&self.host.as_slice()[i]) };
        (v >= 0).then_some(v as u32)
    }

    /// Draft tokens / confidences of steps 1..=k from the pinned host words
    /// (after the stream passed the launches).
    pub fn host_drafts(&self, k: usize) -> Vec<Draft> {
        let h = self.host.as_slice();
        (0..k)
            .map(|i| {
                // SAFETY: device-written pinned words, read after a sync.
                let (t, c) = unsafe { (std::ptr::read_volatile(&h[i]), std::ptr::read_volatile(&h[8 + i])) };
                Draft { token: t as u32, conf: f32::from_bits(c as u32) }
            })
            .collect()
    }

    /// `X0 = fc_hidden(rms(H)) + fc_embedding(rms(embed[ids]))` for `n`
    /// rows of `h` into `x0` (`[>= n, RESID]`, not aliasing `h`). Scratch:
    /// `io.m` (normed embedding), `io.y` (eh), `io.hc.xn` (normed H, as
    /// `[4n, HIDDEN]`), `io.hc.g` (fc_hidden out). Rows in `feat` take
    /// `e` from `io.y` (image features) instead of the table.
    #[allow(clippy::too_many_arguments)]
    fn fuse(&self, ctx: &ExecutionContext, io: &MtpIo, h: &Tensor<f32>, ids: &Tensor<i32>, n: usize, x0: &Tensor<f32>, feat: &[(usize, usize)]) -> Result<()> {
        let w = &self.w;
        unsafe { mtp_norm_e(&**io.m, ids, io.embed, &*w.norm_e, RMS_EPS).grid((n as u32, 1, 1)).execute(ctx) }
            .map_err(|e| anyhow!("kernel `mtp_norm_e` failed: {e:?}"))?;
        for &(a, b) in feat {
            super::vision_encoder::rms_rows(ctx, io.m, io.y, &w.norm_e, RMS_EPS, a, b)?;
        }
        linear_q8(ctx, &w.fc_e, io.m, n, io.y)?;
        unsafe { mtp_norm_h(&*io.hc.xn, h, &*w.norm_h, RMS_EPS).grid((n as u32, 1, 1)).execute(ctx) }
            .map_err(|e| anyhow!("kernel `mtp_norm_h` failed: {e:?}"))?;
        let rows = io.hc.xn.shape()[0] as usize * HC;
        // SAFETY: `[t_max, RESID]` buffers viewed as `[HC · t_max, HIDDEN]`.
        let (hn, g) = unsafe { (reshape_rows(&io.hc.xn, rows, HIDDEN), reshape_rows(&io.hc.g, rows, HIDDEN)) };
        linear_q8(ctx, &w.fc_h, &hn, HC * n, &g)?;
        const CH: usize = 512;
        unsafe {
            mtp_add_eh(x0, &*io.hc.g, &**io.y, (HIDDEN / CH) as i32)
                .generics(vec![CH.to_string()])
                .grid((n as u32, (HIDDEN / CH) as u32, 1))
                .execute(ctx)
        }
        .map_err(|e| anyhow!("kernel `mtp_add_eh` failed: {e:?}"))?;
        Ok(())
    }

    /// The decoder layer on `io.x[cur]` (`t` rows); returns the `io.x`
    /// index holding `H'`. Fused SIMT paths at t == 1 as in the trunk.
    #[allow(clippy::too_many_arguments)]
    fn layer(&mut self, ctx: &ExecutionContext, io: &MtpIo, mut cur: usize, pos0: usize, t: usize, sp: &Tensor<i32>, attn: Attn) -> Result<usize> {
        let fl = *simt::flags();
        let dec = t == 1;
        let w = &self.w;
        let (x, m, y, inj) = (io.x, io.m, io.y, io.inj);
        // Attention half.
        if dec && fl.hc {
            simt::hc_mix(ctx, &w.attn_hc, dptr(&x[cur]), io.hc, io.simt, m, Some(inj))?;
        } else {
            hc_pre(ctx, &w.attn_hc, &x[cur], t, io.hc, m, Some(inj))?;
        }
        let qw = &w.qsa;
        let sc = io.qsa;
        linear_q8(ctx, &qw.proj, m, t, &sc.proj)?;
        linear_f16(ctx, &qw.indexer, IDX_PROJ_ROWS, m, t, &sc.idx)?;
        let norms = QsaNorms::from(qw);
        match attn {
            Attn::Prefill => qsa_core(ctx, &norms, sp, pos0, t, &mut self.cache, sc, Selection::Auto)?,
            Attn::Draft(mut view, None) => qsa_core(ctx, &norms, sp, pos0, t, &mut view, sc, Selection::Auto)?,
            Attn::Draft(view, Some((ssp, p))) => {
                qsa_prep_launch(ctx, &norms, sp, pos0, t, &view, sc)?;
                // Row p's indexer query and causal count pick the keys.
                // SAFETY: 1 KiB into row 0 of `sc.iq`; stream-ordered.
                unsafe {
                    memcpy_dtod_async::<u8>(dptr(&sc.iq), dptr(&self.last_iq), IDX_HEADS * IDX_DIM * 2, ctx.get_cuda_stream())
                        .map_err(|e| anyhow!("mtp iq copy failed: {e:?}"))?;
                }
                qsa_select(ctx, ssp, p, 1, &self.cache, sc)?;
                qsa_attend_launch(ctx, ssp, p, 1, &self.cache, sc, false)?;
            }
        }
        if dec && fl.inject {
            simt::gemv_q8_inject(ctx, &qw.o_proj, &sc.o16, Some((dptr(&x[cur]), dptr(&x[cur ^ 1]), &**inj)), None)?;
        } else {
            linear_q8(ctx, &qw.o_proj, &sc.o16, t, y)?;
            hc_inject(ctx, &x[cur], &x[cur ^ 1], inj, y, t)?;
        }
        cur ^= 1;
        // MoE half.
        if dec && fl.hc {
            simt::hc_mix(ctx, &w.mlp_hc, dptr(&x[cur]), io.hc, io.simt, m, Some(inj))?;
        } else {
            hc_pre(ctx, &w.mlp_hc, &x[cur], t, io.hc, m, Some(inj))?;
        }
        let mut injected = false;
        match &w.mlp {
            MtpMlp::Nvfp4(mw) if dec && fl.moe => {
                let inject = fl.inject.then(|| (dptr(&x[cur]), dptr(&x[cur ^ 1]), &**inj));
                simt::moe_fused(ctx, mw, m, io.moe, io.simt, y, inject)?;
                injected = inject.is_some();
            }
            MtpMlp::Nvfp4(mw) => moe_block(ctx, mw, m, t, io.moe, y)?,
            MtpMlp::Q8 { router, experts, shared_gate_up, shared_down } => {
                moe_q8(ctx, router, experts, shared_gate_up, shared_down, m, t, io.moe, y)?
            }
        }
        if !injected {
            hc_inject(ctx, &x[cur], &x[cur ^ 1], inj, y, t)?;
        }
        Ok(cur ^ 1)
    }

    /// Final mixer of `hs` row `row`, the (hot) lm_head and the argmax into
    /// draft slot `slot`.
    fn head(&self, ctx: &ExecutionContext, io: &MtpIo, row: usize, slot: usize) -> Result<()> {
        let xr = dptr(&self.hs) + (row * RESID * 4) as u64;
        if simt::flags().hc {
            simt::hc_mix(ctx, &self.w.final_hc, xr, io.hc, io.simt, io.m, None)?;
        } else {
            // SAFETY: a row view of `hs`, used inside this call.
            let v = unsafe { super::rows_view(&self.hs, row, 1) };
            hc_pre(ctx, &self.w.final_hc, &v, 1, io.hc, io.m, None)?;
        }
        let (logits, n, map) = match (&self.hot, self.use_hot) {
            (Some(h), true) => (&self.hot_logits, h.ids.len(), Some(&h.map)),
            _ => (&self.logits, VOCAB, None),
        };
        // SAFETY: the first `n` logits as `[1, n]`.
        let lv = unsafe { reshape_rows(logits, 1, n) };
        let hw = match (&self.hot, self.use_hot) {
            (Some(h), true) => &h.w,
            _ => io.lm_head,
        };
        linear_q8(ctx, hw, io.m, 1, &lv)?;
        let nb = n.div_ceil(ARG_BS);
        unsafe {
            mtp_argmax_cands(&*self.cand_v, &*self.cand_i, &*self.cand_s, &**logits, n as i32)
                .generics(vec![ARG_BS.to_string()])
                .grid((nb as u32, 1, 1))
                .execute(ctx)
        }
        .map_err(|e| anyhow!("kernel `mtp_argmax_cands` failed: {e:?}"))?;
        let map_t = map.unwrap_or(&self.draft_ids);
        unsafe {
            mtp_argmax_final(
                &*self.draft_ids,
                &*self.draft_conf,
                &*self.host_view,
                &**map_t,
                &*self.cand_v,
                &*self.cand_i,
                &*self.cand_s,
                nb as i32,
                slot as i32,
                map.is_some() as i32,
            )
            .generics(vec![ARG_NBP.to_string()])
            .grid((1, 1, 1))
            .execute(ctx)
        }
        .map_err(|e| anyhow!("kernel `mtp_argmax_final` failed: {e:?}"))?;
        Ok(())
    }
}

/// Which keys the layer's QSA uses.
enum Attn<'a> {
    /// Extend rows: the MTP cache, causal (dense up to 2051 tokens).
    Prefill,
    /// A draft row on a cache view (`len` = its position, private tails);
    /// `Some((sp of row p, p))`: index share.
    Draft(QsaCache, Option<(&'a Tensor<i32>, usize)>),
}

/// A contiguous buffer viewed as `[rows, cols]` from its start.
///
/// SAFETY: `rows · cols` elements must fit in `t`; the view must not outlive it.
unsafe fn reshape_rows<T: cutile::DType>(t: &Tensor<T>, rows: usize, cols: usize) -> D<T> {
    Arc::new(unsafe { Tensor::borrow_raw_parts(dptr(t), t.context().clone(), vec![rows as i32, cols as i32], vec![cols as i32, 1]) })
}

/// The MoE block with Q8_0 routed experts (fallback): router, top-8,
/// `mtp_q8_up` / `mtp_q8_down`, shared expert, combine.
#[allow(clippy::too_many_arguments)]
fn moe_q8(
    ctx: &ExecutionContext,
    router: &Tensor<f16>,
    ex: &Q8Experts,
    shared_gate_up: &Q8Weight,
    shared_down: &Q8Weight,
    m: &Tensor<f16>,
    t: usize,
    sc: &MoeScratch,
    y: &Tensor<f32>,
) -> Result<()> {
    linear_f16(ctx, router, ROUTER_ROWS, m, t, &sc.logits)?;
    moe::route(ctx, sc, t)?;
    let n = t * TOP_K;
    // SAFETY: `[t_max, 8]` i32 as a flat `[8 t_max]` view.
    let idx = unsafe {
        Arc::new(Tensor::<i32>::borrow_raw_parts(dptr(&sc.topk_idx), sc.topk_idx.context().clone(), vec![sc.topk_idx.shape()[0] * TOP_K as i32], vec![1]))
    };
    const UBR: usize = 32;
    const DBR: usize = 64;
    const BK: usize = 256;
    unsafe {
        mtp_q8_up(&*sc.act, m, &*idx, &*ex.w13.q, &*ex.w13.s, (MOE_INTER / UBR) as i32, (HIDDEN / BK) as i32)
            .generics(vec![UBR.to_string(), BK.to_string(), (BK / 32).to_string(), "2".to_string()])
            .grid((n as u32, (MOE_INTER / UBR) as u32, 1))
            .execute(ctx)
    }
    .map_err(|e| anyhow!("kernel `mtp_q8_up` failed: {e:?}"))?;
    unsafe {
        mtp_q8_down(&*sc.expert_out, &*sc.act, &*idx, &*ex.w2.q, &*ex.w2.s, (HIDDEN / DBR) as i32, (MOE_INTER / BK) as i32)
            .generics(vec![DBR.to_string(), BK.to_string(), (BK / 32).to_string(), "2".to_string()])
            .grid((n as u32, (HIDDEN / DBR) as u32, 1))
            .execute(ctx)
    }
    .map_err(|e| anyhow!("kernel `mtp_q8_down` failed: {e:?}"))?;
    linear_q8(ctx, shared_gate_up, m, t, &sc.sh_gu)?;
    unsafe { moe::kernels::shared_swiglu(&*sc.sh_act, &*sc.sh_gu).grid((t as u32, 1, 1)).execute(ctx) }
        .map_err(|e| anyhow!("kernel `shared_swiglu` failed: {e:?}"))?;
    linear_q8(ctx, shared_down, &sc.sh_act, t, &sc.sh_out)?;
    moe::combine(ctx, sc, t, y)
}

/// The hot head: lm_head rows of `hot_vocab_ids()` gathered on the device.
fn build_hot(stream: &Arc<Stream>, lm_head: &Q8Weight) -> Result<HotHead> {
    let ids = hot_vocab_ids();
    let n = ids.len();
    ensure!(n > 0 && n % 1024 == 0 && n <= ARG_NBP * ARG_BS, "hot vocabulary of {n} tokens (a multiple of 1024 up to {})", ARG_NBP * ARG_BS);
    let mut a = Alloc::new(stream);
    let map = a.upload(ids.iter().map(|&i| i as i32).collect::<Vec<_>>(), &[n])?;
    let q = a.zeros::<i8>(&[n, HIDDEN])?;
    let s = a.zeros::<f16>(&[n, HIDDEN / Q8_BLOCK])?;
    let ctx = ExecutionContext::new(stream.clone());
    unsafe { mtp_gather_q8(&*q, &*s, &*lm_head.q, &*lm_head.s, &*map).grid((n as u32, 1, 1)).execute(&ctx) }
        .map_err(|e| anyhow!("kernel `mtp_gather_q8` failed: {e:?}"))?;
    stream.synchronize().map_err(|e| anyhow!("stream sync failed: {e:?}"))?;
    drop(ctx);
    Ok(HotHead { w: Q8Weight { q, s, rows: n, cols: HIDDEN }, map, ids })
}
