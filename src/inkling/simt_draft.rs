//! cuda-oxide kernels for the DSpark draft head (`oxide-kernels/src/draft.rs`,
//! `GROUT_INKLING_SIMT_DRAFT`): the Markov step's logits pass with its
//! argmax and confidence in one launch (`markov_logits_k`, replacing
//! `markov_logits_argmax` + `argmax_final` + `markov_conf`), and whole-row
//! RMS norms for the draft rows (`draft_add_norm_k`, `draft_mix_norm_k`).
//! They change draft numerics (summation order), so drafts may differ in
//! near-ties; outputs never do (every draft token is verified).

use std::sync::{Arc, OnceLock};

use anyhow::{Result, anyhow};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::Function;

/// Vocab rows per `markov_logits_k` CTA (`draft.rs` `MARKOV_ROWS_PER_CTA`).
pub const MARKOV_ROWS_PER_CTA: usize = 256;
/// f32 values per CTA partial in `markov_logits_k`'s scratch.
pub const MARKOV_PART: usize = 6;

/// Which draft launches use the cuda-oxide kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftMode {
    /// `markov_logits_k` (int8 Markov head only).
    pub markov: bool,
    /// `draft_add_norm_k` / `draft_mix_norm_k`.
    pub norm: bool,
}

/// `GROUT_INKLING_SIMT_DRAFT`: comma list of `markov`, `norm`; `all` / `1`
/// (the default with the PTX) or `0` / `off` (the tile kernels).
pub fn draft_mode() -> DraftMode {
    static M: OnceLock<DraftMode> = OnceLock::new();
    *M.get_or_init(|| {
        let all = DraftMode { markov: true, norm: true };
        let none = DraftMode { markov: false, norm: false };
        let v = std::env::var("GROUT_INKLING_SIMT_DRAFT").unwrap_or_default();
        let v = v.trim();
        let mut m = all;
        if !v.is_empty() {
            m = none;
            for w in v.split(',').map(str::trim) {
                match w {
                    "all" | "1" => m = all,
                    "0" | "off" | "none" => m = none,
                    "markov" => m.markov = true,
                    "norm" => m.norm = true,
                    _ => eprintln!("inkling: GROUT_INKLING_SIMT_DRAFT: unknown entry {w:?}"),
                }
            }
        }
        if super::simt::ptx().is_none() {
            m = none;
        }
        m
    })
}

struct Kernels {
    q8: Arc<Function>,
    markov: Arc<Function>,
    step: Arc<Function>,
    add_norm: Arc<Function>,
    mix_norm: Arc<Function>,
}

fn kernels() -> Result<&'static Kernels> {
    static K: OnceLock<std::result::Result<Kernels, String>> = OnceLock::new();
    K.get_or_init(|| {
        let load = || -> Result<Kernels> {
            let module = super::simt_gemv::module()?;
            let f = |n: &str| -> Result<Arc<Function>> {
                Ok(Arc::new(module.load_function(n).map_err(|e| anyhow!("{n}: {e:?}"))?))
            };
            Ok(Kernels { q8: f("q8_from_f16_k")?, markov: f("markov_logits_k")?, step: f("markov_step_k")?, add_norm: f("draft_add_norm_k")?, mix_norm: f("draft_mix_norm_k")? })
        };
        load().map_err(|e| format!("{e:#}"))
    })
    .as_ref()
    .map_err(|e| anyhow!("{e}"))
}

/// Pointers and sizes of one Markov logits launch (device addresses).
pub struct MarkovArgs {
    pub ids: u64,
    pub conf: u64,
    pub part: u64,
    pub cnt: u64,
    pub wq: u64,
    pub wqs: u64,
    pub latent: u64,
    pub base: u64,
    pub bf: u64,
    pub spec: u64,
    pub samp: u64,
    pub vocab: usize,
    pub cap: f32,
    pub gumbel: bool,
}

/// `GROUT_INKLING_MARKOV_L2`: the int8 Markov head (51 MB) loads with an L2
/// `evict_last` policy (default `last`), so a draft's later Markov steps
/// read it from L2 instead of DRAM (-0.1 ms a round at 2.6K-131K); `normal`
/// uses plain loads.
fn markov_l2_last() -> bool {
    static L: OnceLock<bool> = OnceLock::new();
    *L.get_or_init(|| std::env::var("GROUT_INKLING_MARKOV_L2").map_or(true, |v| v.trim() != "normal"))
}

/// CTAs of `markov_logits_k` for `vocab` rows (partials in `part`): one
/// wave (3 CTAs an SM; each grid-strides over 256-row chunks), at most one
/// a chunk.
pub fn markov_blocks(vocab: usize) -> usize {
    static SMS: OnceLock<usize> = OnceLock::new();
    let sms = *SMS.get_or_init(|| {
        cutile::cuda_core::Context::new(0).ok().and_then(|c| c.multiprocessor_count().ok()).map_or(170, |n| n as usize)
    });
    vocab.div_ceil(MARKOV_ROWS_PER_CTA).min(3 * sms)
}

/// Enqueues `markov_logits_k` for draft step `step`.
///
/// # Safety
/// `a` must describe live device buffers: `ids` `[>= 8]` u32, `conf` `[16]`,
/// `part` `[MARKOV_PART * markov_blocks(vocab)]` f32, `cnt` one zeroed u32,
/// the int8 head `wq` `[vocab, 256]` with `wqs` / `bf` `[vocab]`, `latent`
/// `[256]`, `base` `[8, vocab]`, `spec` `[>= 5]` and `samp` `[2]` i32.
pub unsafe fn markov_logits(ctx: &ExecutionContext, a: &MarkovArgs, step: usize, pdl: bool) -> Result<()> {
    let k = kernels()?;
    let grid = (markov_blocks(a.vocab) as u32, 1, 1);
    unsafe {
        super::simt_gemv::launch(ctx, &k.markov, grid, 256, pdl, |b| {
            b.push_args((
                a.ids,
                a.conf,
                a.part,
                a.cnt,
                a.wq,
                a.wqs,
                a.latent,
                a.base,
                a.bf,
                a.spec,
                a.samp,
                step as u32,
                a.vocab as u32,
                a.cap,
                a.gumbel as u32,
                markov_l2_last() as u32,
            ));
        })
    }
}

/// Enqueues `markov_step_k` (the `markov_step` contract, see `draft.rs`):
/// all device addresses; `wa` `[768, 512]` and `w1` `[vocab, 256]` f16.
///
/// # Safety
/// The buffers must be live: `state` `[2, 256]`, `latent` `[256]`, `rctx`
/// `[7, 768]`, `bias` `[768]` f32, `ids` `[>= 8]` u32.
#[allow(clippy::too_many_arguments)]
pub unsafe fn markov_step(
    ctx: &ExecutionContext,
    state: u64,
    latent: u64,
    rctx: u64,
    bias: u64,
    wa: u64,
    w1: u64,
    ids: u64,
    step: usize,
    pdl: bool,
) -> Result<()> {
    let k = kernels()?;
    let (inr, outr) = ((step % 2) as u32, ((step + 1) % 2) as u32);
    unsafe {
        super::simt_gemv::launch(ctx, &k.step, (32, 1, 1), 256, pdl, |b| {
            b.push_args((state, latent, rctx, bias, wa, w1, ids, step as u32, inr, outr));
        })
    }
}

/// Enqueues `q8_from_f16_k`: f16 `x` (`nblocks` blocks of 32) to Q8_0 codes
/// `q` and f16 scales `s`, rounded as `weights::quantize_q8_0`.
///
/// # Safety
/// Device buffers of `32 nblocks` f16 / i8 values and `nblocks` scales.
pub unsafe fn q8_from_f16(ctx: &ExecutionContext, q: u64, s: u64, x: u64, nblocks: usize) -> Result<()> {
    let k = kernels()?;
    unsafe {
        super::simt_gemv::launch(ctx, &k.q8, (nblocks.div_ceil(256) as u32, 1, 1), 256, false, |b| {
            b.push_args((q, s, x, nblocks as u32));
        })
    }
}

/// Enqueues `draft_add_norm_k` over `rows` rows: `x += d` when `add`, then
/// the weighted RMS norm of `x` to f16 `out[(out_row0 + t) * out_ld +
/// out_col0 ..]`.
///
/// # Safety
/// `x`, `d` `[rows, 2304]` f32, `w` `[2304]` f16 and `out` must be live
/// device buffers covering the rows written.
#[allow(clippy::too_many_arguments)]
pub unsafe fn add_norm(
    ctx: &ExecutionContext,
    x: u64,
    d: u64,
    w: u64,
    out: u64,
    add: bool,
    out_row0: usize,
    out_ld: usize,
    out_col0: usize,
    rows: usize,
    eps: f32,
    pdl: bool,
) -> Result<()> {
    let k = kernels()?;
    unsafe {
        super::simt_gemv::launch(ctx, &k.add_norm, (rows as u32, 1, 1), 768, pdl, |b| {
            b.push_args((x, d, w, out, add as u32, out_row0 as u32, out_ld as u32, out_col0 as u32, eps));
        })
    }
}

/// Enqueues `draft_mix_norm_k` over `rows` rows of the taps (`[4, t_max,
/// 2304]` f32): row `t` mixes taps row `src_row0 + t * src_step` (+
/// `spec[row_idx]` when `row_idx >= 0`) with `alpha`, normed to f16
/// `out[t * out_ld + out_col0 ..]`.
///
/// # Safety
/// The buffers must be live and cover the rows read and written.
#[allow(clippy::too_many_arguments)]
pub unsafe fn mix_norm(
    ctx: &ExecutionContext,
    out: u64,
    taps: u64,
    w: u64,
    alpha: [f32; 4],
    spec: u64,
    row_idx: i32,
    src_row0: usize,
    src_step: i32,
    t_max: usize,
    out_ld: usize,
    out_col0: usize,
    rows: usize,
    eps: f32,
    pdl: bool,
) -> Result<()> {
    let k = kernels()?;
    unsafe {
        super::simt_gemv::launch(ctx, &k.mix_norm, (rows as u32, 1, 1), 768, pdl, |b| {
            b.push_args((
                out,
                taps,
                w,
                alpha[0],
                alpha[1],
                alpha[2],
                alpha[3],
                spec,
                row_idx,
                src_row0 as u32,
                src_step as u32,
                t_max as u32,
                out_ld as u32,
                out_col0 as u32,
                eps,
            ));
        })
    }
}
