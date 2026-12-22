//! Next-token selection on the device, for 1..=16 logits rows at once. Owner: SPEC.
//!
//! # What is drawn
//! Same filters and order as transformers' warpers and `engine::sample`: temperature, top-k, top-p (the smallest
//! prefix of the sorted candidates whose mass reaches `top_p`; the best one always stays), min-p (relative to the best
//! one), then one draw from what is left. The draw is Gumbel-max: `argmax((z - z_max) / T + g)`, ties to the lowest id.
//! Greedy (`None` or `T <= 0`) is the argmax of the logits, ties to the lowest id.
//!
//! # Noise
//! `g(seed, position, token)` is a hash, not a stream: the token at logical position `p` (its index in the context)
//! depends on the logits row, the seed and `p` only. So plain decoding, a verify row, another block split or a replay
//! after a rollback all draw the same token from the same logits. Uniforms: `v = (h + 0.5) / 2^32` for a 32-bit hash
//! `h`, `e = -ln(1 - v)`, `g = -ln(e)`. Small `v` (large noise) keeps its full 32-bit resolution, so even tokens of
//! probability 1e-9 are drawn at about the right rate; `v` rounding up to 1.0 is clamped to `1 - 2^-24`, which is the
//! harmless end (`g = -2.8`). The Inkling bug was the mirror image: `u` rounding to 1.0 gave `g = +inf`.
//!
//! # Where it runs
//! [`device_ok`]: greedy, `1 <= top_k <= K_MAX` with any top-p / min-p, or the whole vocabulary (`top_k == 0`) without
//! top-p and min-p. Everything else (`top_k > K_MAX`, or a nucleus over the whole vocabulary) goes through
//! [`sample_host`]: the same definition with the same noise, on logits read back to the host. Nothing is silently
//! clamped to the device limit. [`Sampler::select`] picks the path.
//!
//! # Kernels
//! A tree of "best `k` of 1024" selections: `glm_cands` (198 blocks of 1024 tokens per row), `glm_merge` (16 lists into
//! one), `glm_pick` (the last 13 lists, filters, draw). Row `j` never looks at another row, and one row uses the same
//! kernels as sixteen. Parameters come from two small buffers (`SampleParams` words, and word 0 = `pos0` of the engine's
//! `StepBuf`), so a captured graph follows new requests and positions; the row count and `r0` are baked in.

// Kernels bind a value before a scalar `if` assigns it in both arms.
#![allow(unused_assignments)]

use super::config::VOCAB;
use super::engine::read_into;
use crate::inkling::engine::SamplingParams;
use crate::qwen4::{Alloc, D, StepBuf, StepParams, dptr, hint_free, nbytes};
use anyhow::{Result, anyhow, ensure};
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{PinnedHostBuffer, Stream};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use std::sync::Arc;

/// Most rows per launch.
pub const ROWS_MAX: usize = 16;
/// Largest top-k on the device (the checkpoint's default is 64).
pub const K_MAX: usize = 64;
/// Tokens per first-stage block.
pub const BLOCK: usize = 1024;
/// Candidate lists merged at once.
const FAN: usize = BLOCK / K_MAX;
const N1: usize = VOCAB.div_ceil(BLOCK);
const N2: usize = N1.div_ceil(FAN);
const _: () = assert!(N2 <= FAN);
const NEG: f32 = -3.0e38;
/// Temperatures below this draw like this one (a difference of 1e-4 in the logits is already decisive).
const T_MIN: f32 = 1e-6;

#[cutile::module]
pub mod glimmer_sample_kernels {
    use cutile::core::*;

    fn word(sp: &Tensor<i32, { [-1] }>, i: i32) -> i32 {
        let v: Tile<i32, { [1] }> = sp.partition(const_shape![1]).load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    fn wordf(sp: &Tensor<i32, { [-1] }>, i: i32) -> f32 {
        let v: Tile<i32, { [1] }> = sp.partition(const_shape![1]).load([i]);
        let f: Tile<f32, { [1] }> = bitcast(v);
        tile_to_scalar(f.reshape(const_shape![]))
    }

    /// `lowbias32` on i32 bits: masked arithmetic shifts act logically, multiplies wrap.
    fn hash<const N: i32>(x: Tile<i32, { [N] }>) -> Tile<i32, { [N] }> {
        let s16: Tile<i32, { [N] }> = constant(16i32, const_shape![N]);
        let s15: Tile<i32, { [N] }> = constant(15i32, const_shape![N]);
        let lo16: Tile<i32, { [N] }> = constant(0xffffi32, const_shape![N]);
        let lo17: Tile<i32, { [N] }> = constant(0x1ffffi32, const_shape![N]);
        let m1: Tile<i32, { [N] }> = constant(0x7feb352di32, const_shape![N]);
        let m2: Tile<i32, { [N] }> = constant(-2073254261i32, const_shape![N]);
        let x: Tile<i32, { [N] }> = xori(x, andi(shri(x, s16), lo16));
        let x: Tile<i32, { [N] }> = x * m1;
        let x: Tile<i32, { [N] }> = xori(x, andi(shri(x, s15), lo17));
        let x: Tile<i32, { [N] }> = x * m2;
        xori(x, andi(shri(x, s16), lo16))
    }

    /// Gumbel noise of tokens `idx` at position `p` (module docs of `sample.rs`; host twin: `gumbel_host`).
    fn gumbel<const N: i32>(idx: Tile<i32, { [N] }>, p: i32, lo: i32, hi: i32) -> Tile<f32, { [N] }> {
        let pb: Tile<i32, { [N] }> = broadcast_scalar(p, const_shape![N]);
        let lb: Tile<i32, { [N] }> = broadcast_scalar(lo, const_shape![N]);
        let hb: Tile<i32, { [N] }> = broadcast_scalar(hi, const_shape![N]);
        let h1: Tile<i32, { [N] }> = hash::<N>(pb);
        let h2: Tile<i32, { [N] }> = hash::<N>(xori(h1, lb));
        let h3: Tile<i32, { [N] }> = hash::<N>(xori(h2, hb));
        let h: Tile<i32, { [N] }> = hash::<N>(xori(h3, idx));
        let s16: Tile<i32, { [N] }> = constant(16i32, const_shape![N]);
        let m16: Tile<i32, { [N] }> = constant(0xffffi32, const_shape![N]);
        let top: Tile<f32, { [N] }> = itof(andi(shri(h, s16), m16), rounding::NearestEven);
        let bot: Tile<f32, { [N] }> = itof(andi(h, m16), rounding::NearestEven);
        let c16: Tile<f32, { [N] }> = constant(65536.0f32, const_shape![N]);
        let half: Tile<f32, { [N] }> = constant(0.5f32, const_shape![N]);
        let ulp: Tile<f32, { [N] }> = constant(2.3283064e-10f32, const_shape![N]);
        let vmax: Tile<f32, { [N] }> = constant(0.99999994f32, const_shape![N]);
        let sum: Tile<f32, { [N] }> = top * c16 + (bot + half);
        let v: Tile<f32, { [N] }> = min_tile(sum * ulp, vmax);
        let zero: Tile<f32, { [N] }> = constant(0.0f32, const_shape![N]);
        let one: Tile<f32, { [N] }> = constant(1.0f32, const_shape![N]);
        // -ln(1 - v): by its series where 1 - v would round.
        let c3: Tile<f32, { [N] }> = constant(0.33333334f32, const_shape![N]);
        let c4: Tile<f32, { [N] }> = constant(0.25f32, const_shape![N]);
        let cut: Tile<f32, { [N] }> = constant(0.015625f32, const_shape![N]);
        let ser: Tile<f32, { [N] }> = v * (one + v * (half + v * (c3 + v * c4)));
        let lg: Tile<f32, { [N] }> = zero - log(one - v);
        let e: Tile<f32, { [N] }> = select(lt_tile(v, cut), ser, lg);
        zero - log(e)
    }

    /// The `k` largest of `v` with their ids, best first, ties to the lowest id; the rest of the list is (NEG, -1).
    fn best<const N: i32, const KS: i32>(
        v: Tile<f32, { [N] }>,
        id: Tile<i32, { [N] }>,
        k: i32,
    ) -> (Tile<f32, { [KS] }>, Tile<i32, { [KS] }>) {
        let neg: Tile<f32, { [N] }> = constant(-3.0e38f32, const_shape![N]);
        let big: Tile<i32, { [N] }> = constant(2147483647i32, const_shape![N]);
        let kl: Tile<i32, { [KS] }> = iota(const_shape![KS]);
        let mut ov: Tile<f32, { [KS] }> = constant(-3.0e38f32, const_shape![KS]);
        let mut oi: Tile<i32, { [KS] }> = constant(-1i32, const_shape![KS]);
        let mut cur: Tile<f32, { [N] }> = v;
        for i in 0i32..k {
            let mx: Tile<f32, { [1] }> = reduce_max(cur, 0i32);
            let mx_s: f32 = tile_to_scalar(mx.reshape(const_shape![]));
            let mxb: Tile<f32, { [N] }> = broadcast_scalar(mx_s, const_shape![N]);
            let cand: Tile<i32, { [N] }> = select(eq_tile(cur, mxb), id, big);
            let ix: Tile<i32, { [1] }> = reduce_min(cand, 0i32);
            let ix_s: i32 = tile_to_scalar(ix.reshape(const_shape![]));
            let at: Tile<bool, { [KS] }> = eq_tile(kl, broadcast_scalar(i, const_shape![KS]));
            ov = select(at, broadcast_scalar(mx_s, const_shape![KS]), ov);
            oi = select(at, broadcast_scalar(ix_s, const_shape![KS]), oi);
            cur = select(eq_tile(id, broadcast_scalar(ix_s, const_shape![N])), neg, cur);
        }
        (ov, oi)
    }

    /// Stage 1, block `b` of row `j`: its best tokens by logit (greedy, top-k) or by logit / T + noise (whole
    /// vocabulary). Grid: (N1, rows).
    #[cutile::entry(print_ir = false)]
    unsafe fn glm_cands<const BS: i32, const KS: i32>(
        cand_v: &Tensor<f32, { [-1, -1] }>,
        cand_i: &Tensor<i32, { [-1, -1] }>,
        logits: &Tensor<f32, { [-1, -1] }>,
        par: &Tensor<i32, { [-1] }>,
        step: &Tensor<i32, { [-1] }>,
        shift: &Tensor<i32, { [-1] }>,
        r0: f32,
        vocab: f32,
        lists: f32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { cand_v.set_token(gtok); cand_i.set_token(gtok); logits.set_token(gtok); par.set_token(gtok); step.set_token(gtok); shift.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = pid.0;
        let j: i32 = pid.1;
        let r0: i32 = convert_scalar(r0);
        let vocab: i32 = convert_scalar(vocab);
        let lists: i32 = convert_scalar(lists);
        let sample: i32 = word(par, 0i32);
        let top_k: i32 = word(par, 1i32);
        let x: Tile<f32, { [1, BS] }> = logits.partition(const_shape![1, BS]).load([j, b]);
        let x: Tile<f32, { [BS] }> = x.reshape(const_shape![BS]);
        let lane: Tile<i32, { [BS] }> = iota(const_shape![BS]);
        let idx: Tile<i32, { [BS] }> = lane + broadcast_scalar(b * BS, const_shape![BS]);
        let valid: Tile<bool, { [BS] }> = lt_tile(idx, broadcast_scalar(vocab, const_shape![BS]));
        let mut score: Tile<f32, { [BS] }> = x;
        let mut k: i32 = 1i32;
        if sample == 1i32 {
            if top_k > 0i32 {
                k = top_k;
            } else {
                let inv_t: f32 = wordf(par, 2i32);
                let p: i32 = word(step, 0i32) + r0 + j + 1i32 + word(shift, r0 + j);
                let g: Tile<f32, { [BS] }> = gumbel::<BS>(idx, p, word(par, 5i32), word(par, 6i32));
                score = x * broadcast_scalar(inv_t, const_shape![BS]) + g;
            }
        }
        let neg: Tile<f32, { [BS] }> = constant(-3.0e38f32, const_shape![BS]);
        // A NaN (or infinite) logit wins its row with an id that is no token, which `Sampler::token` reports.
        let top: Tile<f32, { [BS] }> = constant(3.0e38f32, const_shape![BS]);
        let finite: Tile<bool, { [BS] }> = lt_tile(absf(x), top);
        let bad: Tile<i32, { [BS] }> = constant(1073741824i32, const_shape![BS]);
        let idx: Tile<i32, { [BS] }> = select(finite, idx, bad);
        let cur: Tile<f32, { [BS] }> = select(valid, select(finite, score, top), neg);
        let r: (Tile<f32, { [KS] }>, Tile<i32, { [KS] }>) = best::<BS, KS>(cur, idx, k);
        let mut vp = unsafe { cand_v.partition_full_mut(const_shape![1, KS]) };
        vp.store(r.0.reshape(const_shape![1, KS]), [j * lists + b, 0i32]);
        let mut ip = unsafe { cand_i.partition_full_mut(const_shape![1, KS]) };
        ip.store(r.1.reshape(const_shape![1, KS]), [j * lists + b, 0i32]);
    }

    /// Stage 2: lists `16 g .. 16 g + 16` of row `j` into one. Grid: (N2, rows).
    #[cutile::entry(print_ir = false)]
    unsafe fn glm_merge<const BS: i32, const FAN: i32, const KS: i32>(
        out_v: &Tensor<f32, { [-1, -1] }>,
        out_i: &Tensor<i32, { [-1, -1] }>,
        cand_v: &Tensor<f32, { [-1, -1] }>,
        cand_i: &Tensor<i32, { [-1, -1] }>,
        par: &Tensor<i32, { [-1] }>,
        groups: f32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out_v.set_token(gtok); out_i.set_token(gtok); cand_v.set_token(gtok); cand_i.set_token(gtok); par.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let g: i32 = pid.0;
        let j: i32 = pid.1;
        let groups: i32 = convert_scalar(groups);
        let mut k: i32 = 1i32;
        if word(par, 0i32) == 1i32 {
            let tk: i32 = word(par, 1i32);
            if tk > 0i32 {
                k = tk;
            }
        }
        let v2: Tile<f32, { [FAN, KS] }> = cand_v.partition(const_shape![FAN, KS]).load([j * groups + g, 0i32]);
        let i2: Tile<i32, { [FAN, KS] }> = cand_i.partition(const_shape![FAN, KS]).load([j * groups + g, 0i32]);
        let r: (Tile<f32, { [KS] }>, Tile<i32, { [KS] }>) =
            best::<BS, KS>(v2.reshape(const_shape![BS]), i2.reshape(const_shape![BS]), k);
        let mut vp = unsafe { out_v.partition_full_mut(const_shape![1, KS]) };
        vp.store(r.0.reshape(const_shape![1, KS]), [j * FAN + g, 0i32]);
        let mut ip = unsafe { out_i.partition_full_mut(const_shape![1, KS]) };
        ip.store(r.1.reshape(const_shape![1, KS]), [j * FAN + g, 0i32]);
    }

    /// Stage 3: row `j`'s last lists, the filters and the draw; the token into `out[j]` and `host[j]`. Grid: (rows,).
    #[cutile::entry(print_ir = false)]
    unsafe fn glm_pick<const BS: i32, const FAN: i32, const KS: i32>(
        out: &Tensor<i32, { [-1] }>,
        host: &Tensor<i32, { [-1] }>,
        cand_v: &Tensor<f32, { [-1, -1] }>,
        cand_i: &Tensor<i32, { [-1, -1] }>,
        par: &Tensor<i32, { [-1] }>,
        step: &Tensor<i32, { [-1] }>,
        shift: &Tensor<i32, { [-1] }>,
        r0: f32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(gtok); host.set_token(gtok); cand_v.set_token(gtok); cand_i.set_token(gtok); par.set_token(gtok); step.set_token(gtok); shift.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let j: i32 = pid.0;
        let r0: i32 = convert_scalar(r0);
        let mut top_k: i32 = 0i32;
        if word(par, 0i32) == 1i32 {
            top_k = word(par, 1i32);
        }
        let mut k: i32 = 1i32;
        if top_k > 0i32 {
            k = top_k;
        }
        let v2: Tile<f32, { [FAN, KS] }> = cand_v.partition(const_shape![FAN, KS]).load([j, 0i32]);
        let i2: Tile<i32, { [FAN, KS] }> = cand_i.partition(const_shape![FAN, KS]).load([j, 0i32]);
        let r: (Tile<f32, { [KS] }>, Tile<i32, { [KS] }>) =
            best::<BS, KS>(v2.reshape(const_shape![BS]), i2.reshape(const_shape![BS]), k);
        let sv: Tile<f32, { [KS] }> = r.0;
        let si: Tile<i32, { [KS] }> = r.1;
        let kl: Tile<i32, { [KS] }> = iota(const_shape![KS]);
        let zero: Tile<f32, { [KS] }> = constant(0.0f32, const_shape![KS]);
        let neg: Tile<f32, { [KS] }> = constant(-3.0e38f32, const_shape![KS]);
        let big: Tile<i32, { [KS] }> = constant(2147483647i32, const_shape![KS]);
        let zi: Tile<i32, { [KS] }> = constant(0i32, const_shape![KS]);
        // Without top-k the list holds one entry, already drawn.
        let mut score: Tile<f32, { [KS] }> = sv;
        if top_k > 0i32 {
            let itb: Tile<f32, { [KS] }> = broadcast_scalar(wordf(par, 2i32), const_shape![KS]);
            let top_p: f32 = wordf(par, 3i32);
            let min_p: f32 = wordf(par, 4i32);
            let valid: Tile<bool, { [KS] }> = lt_tile(kl, broadcast_scalar(top_k, const_shape![KS]));
            let v0t: Tile<f32, { [1] }> = reduce_max(sv, 0i32);
            let v0: f32 = tile_to_scalar(v0t.reshape(const_shape![]));
            let d: Tile<f32, { [KS] }> = (sv - broadcast_scalar(v0, const_shape![KS])) * itb;
            // Relative probabilities: 1 for the best.
            let ex: Tile<f32, { [KS] }> = exp(d);
            let e: Tile<f32, { [KS] }> = select(valid, ex, zero);
            let tot: Tile<f32, { [1] }> = reduce_sum(e, 0i32);
            let tot_s: f32 = tile_to_scalar(tot.reshape(const_shape![]));
            let incl: Tile<f32, { [KS] }> = scan_sum(e, 0i32, reverse::Forward, 0.0f32);
            let before: Tile<f32, { [KS] }> = incl - e;
            let first: Tile<bool, { [KS] }> = eq_tile(kl, zi);
            let in_p: Tile<bool, { [KS] }> = lt_tile(before, broadcast_scalar(top_p * tot_s, const_shape![KS]));
            let in_min: Tile<bool, { [KS] }> = ge_tile(e, broadcast_scalar(min_p, const_shape![KS]));
            let keep: Tile<bool, { [KS] }> = valid & (first | (in_p & in_min));
            let p: i32 = word(step, 0i32) + r0 + j + 1i32 + word(shift, r0 + j);
            let g: Tile<f32, { [KS] }> = gumbel::<KS>(si, p, word(par, 5i32), word(par, 6i32));
            score = select(keep, d + g, neg);
        }
        let smxt: Tile<f32, { [1] }> = reduce_max(score, 0i32);
        let smx: f32 = tile_to_scalar(smxt.reshape(const_shape![]));
        let hit: Tile<bool, { [KS] }> = eq_tile(score, broadcast_scalar(smx, const_shape![KS]));
        let live: Tile<bool, { [KS] }> = ge_tile(si, zi);
        let pick: Tile<i32, { [KS] }> = select(hit & live, si, big);
        let tkt: Tile<i32, { [1] }> = reduce_min(pick, 0i32);
        let tk_s: i32 = tile_to_scalar(tkt.reshape(const_shape![]));
        let tk: Tile<i32, { [1] }> = scalar_to_tile(tk_s).reshape(const_shape![1]);
        let mut op = unsafe { out.partition_full_mut(const_shape![1]) };
        op.store(tk, [j]);
        let mut hp = unsafe { host.partition_full_mut(const_shape![1]) };
        hp.store(tk, [j]);
    }
}

use glimmer_sample_kernels::{glm_cands, glm_merge, glm_pick};

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("kernel `{name}` failed: {e:?}")
}

/// The sampling request as the kernels read it (words of an i32 buffer).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleParams {
    /// 0 = greedy, 1 = draw.
    pub sample: i32,
    /// 0 = the whole vocabulary.
    pub top_k: i32,
    pub inv_temp: f32,
    /// `>= 1` is stored as 2 (no rounding of the total can cut the tail).
    pub top_p: f32,
    pub min_p: f32,
    pub seed_lo: i32,
    pub seed_hi: i32,
    pub pad: i32,
}

const PAR_WORDS: usize = size_of::<SampleParams>() / 4;

fn draws(sp: Option<&SamplingParams>) -> Option<&SamplingParams> {
    sp.filter(|s| s.temperature > 0.0)
}

impl SampleParams {
    /// `sp` with `top_k` as given (callers check [`device_ok`]). `seed` is the 64-bit noise key.
    pub fn new(sp: Option<&SamplingParams>, seed: u64) -> Self {
        let (seed_lo, seed_hi) = (seed as i32, (seed >> 32) as i32);
        match draws(sp) {
            None => Self { sample: 0, top_k: 0, inv_temp: 1.0, top_p: 2.0, min_p: 0.0, seed_lo, seed_hi, pad: 0 },
            Some(s) => Self {
                sample: 1,
                top_k: if s.top_k >= VOCAB { 0 } else { s.top_k as i32 },
                inv_temp: 1.0 / s.temperature.max(T_MIN),
                top_p: if s.top_p >= 1.0 { 2.0 } else { s.top_p.max(0.0) },
                min_p: s.min_p.clamp(0.0, 1.0),
                seed_lo,
                seed_hi,
                pad: 0,
            },
        }
    }
}

/// Whether the kernels can draw for `sp` (module docs, "Where it runs").
pub fn device_ok(sp: Option<&SamplingParams>) -> bool {
    let p = SampleParams::new(sp, 0);
    p.sample == 0 || (1..=K_MAX as i32).contains(&p.top_k) || (p.top_k == 0 && p.top_p >= 1.0 && p.min_p <= 0.0)
}

/// A temperature / top-p / min-p no distribution is defined for.
pub fn check_params(sp: Option<&SamplingParams>) -> Result<()> {
    if let Some(s) = sp {
        ensure!(s.temperature.is_finite() && s.temperature >= 0.0, "temperature {}", s.temperature);
        ensure!(!s.top_p.is_nan() && !s.min_p.is_nan(), "top_p {} / min_p {}", s.top_p, s.min_p);
    }
    Ok(())
}

fn hash_host(x: u32) -> u32 {
    let x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    let x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}

/// The 32 hash bits behind the noise of `token` at `position`.
pub fn noise_bits(seed: u64, position: usize, token: u32) -> u32 {
    let h = hash_host(position as u32);
    let h = hash_host(h ^ seed as u32);
    hash_host(hash_host(h ^ (seed >> 32) as u32) ^ token)
}

/// The kernels' `gumbel`, same f32 operations.
pub fn gumbel_host(h: u32) -> f32 {
    let sum = (h >> 16) as f32 * 65536.0 + ((h & 0xffff) as f32 + 0.5);
    let v = (sum * 2.328_306_4e-10).min(0.999_999_94);
    let e = if v < 0.015625 { v * (1.0 + v * (0.5 + v * (0.333_333_34 + v * 0.25))) } else { -(1.0 - v).ln() };
    -e.ln()
}

/// A host draw: the token, and how far (in score units: logits / T + noise; plain logits when greedy) the runner-up was
/// behind. The device may differ from it only where rounding decides.
#[derive(Debug, Clone, Copy)]
pub struct HostPick {
    pub token: u32,
    pub gap: f32,
}

/// The candidates left after the filters, best first, with their scores relative to the best one over T.
pub fn filtered(logits: &[f32], p: &SampleParams) -> Vec<(u32, f32)> {
    let by = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    let mut c: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
    if p.sample == 0 || (p.top_k > 0 && (p.top_k as usize) < c.len()) {
        // Greedy keeps two, so the caller sees the gap.
        let k = if p.sample == 0 { 2 } else { p.top_k as usize };
        c.select_nth_unstable_by(k - 1, by);
        c.truncate(k);
    }
    c.sort_unstable_by(by);
    let top = c[0].1;
    for x in &mut c {
        x.1 = (x.1 - top) * p.inv_temp;
    }
    if p.sample == 0 {
        return c;
    }
    let e: Vec<f64> = c.iter().map(|x| (x.1 as f64).exp()).collect();
    let limit = e.iter().sum::<f64>() * p.top_p as f64;
    let (mut before, mut keep) = (0.0, 0);
    for x in &e {
        if keep > 0 && !(before < limit && *x >= p.min_p as f64) {
            break;
        }
        before += x;
        keep += 1;
    }
    c.truncate(keep);
    c
}

/// Reference sampler with the device's definition and noise, for any parameters. `position` is the context index of
/// the token being drawn (the cache length once the row's input token is in it).
pub fn sample_host(logits: &[f32], p: &SampleParams, position: usize) -> HostPick {
    let c = filtered(logits, p);
    let seed = p.seed_lo as u32 as u64 | (p.seed_hi as u32 as u64) << 32;
    let (mut best, mut second) = ((f32::NEG_INFINITY, 0u32), f32::NEG_INFINITY);
    for &(id, d) in &c {
        let s = if p.sample == 0 { d } else { d + gumbel_host(noise_bits(seed, position, id)) };
        if s > best.0 || (s == best.0 && id < best.1) {
            second = best.0;
            best = (s, id);
        } else if s > second {
            second = s;
        }
    }
    HostPick { token: best.1, gap: best.0 - second }
}

/// Device buffers of the sampler and the current request's parameters.
pub struct Sampler {
    /// Positions of blocking selections ([`Sampler::select`]); graphs use the engine's buffer.
    step: StepBuf,
    par: D<i32>,
    params: SampleParams,
    on_device: bool,
    c1: (D<f32>, D<i32>),
    c2: (D<f32>, D<i32>),
    out: D<i32>,
    host: PinnedHostBuffer<i32>,
    host_view: D<i32>,
    /// Position of each row minus its index (draft trees), and the device copy's value.
    shift: D<i32>,
    shift_host: std::cell::Cell<Option<[i32; ROWS_MAX]>>,
}

impl Sampler {
    pub fn new(stream: &Arc<Stream>) -> Result<Self> {
        let mut a = Alloc::new(stream);
        // Lists no launch writes must read as empty.
        let mut lists = |n: usize| -> Result<(D<f32>, D<i32>)> {
            Ok((a.upload(vec![NEG; n * K_MAX], &[n, K_MAX])?, a.upload(vec![-1i32; n * K_MAX], &[n, K_MAX])?))
        };
        let c1 = lists(ROWS_MAX * N2 * FAN)?;
        let c2 = lists(ROWS_MAX * FAN)?;
        let out: D<i32> = a.zeros(&[ROWS_MAX])?;
        let shift: D<i32> = a.zeros(&[ROWS_MAX])?;
        let par = a.zeros(&[PAR_WORDS])?;
        let host = PinnedHostBuffer::<i32>::zeroed(stream.context(), ROWS_MAX).map_err(|e| anyhow!("pinned host alloc failed: {e:?}"))?;
        // SAFETY: page-locked host memory is device-accessible at the same address; `host` lives next to the view.
        let host_view =
            Arc::new(unsafe { Tensor::<i32>::borrow_raw_parts(host.as_ptr() as u64, out.context().clone(), vec![ROWS_MAX as i32], vec![1]) });
        let mut s = Self { step: StepBuf::new(stream)?, par, params: SampleParams::new(None, 0), on_device: true, shift, shift_host: std::cell::Cell::new(Some([0; ROWS_MAX])), c1, c2, out, host, host_view };
        s.set(stream, None, 0)?;
        Ok(s)
    }

    pub fn bytes() -> usize {
        2 * nbytes::<f32>(ROWS_MAX * (N2 + 1) * FAN * K_MAX) + 2 * nbytes::<i32>(ROWS_MAX) + nbytes::<i32>(PAR_WORDS) + StepBuf::bytes()
    }

    /// Parameters of the next launches (one stream-ordered upload per request).
    pub fn set(&mut self, stream: &Arc<Stream>, sp: Option<&SamplingParams>, seed: u64) -> Result<()> {
        check_params(sp)?;
        self.params = SampleParams::new(sp, seed);
        self.on_device = device_ok(sp);
        // SAFETY: repr(C), eight four-byte fields; the pageable source is staged before the call returns.
        let w: [i32; PAR_WORDS] = unsafe { std::mem::transmute(self.params) };
        unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&self.par), w.as_ptr(), PAR_WORDS, stream) }
            .map_err(|e| anyhow!("sampling parameters H2D: {e:?}"))
    }

    pub fn params(&self) -> &SampleParams {
        &self.params
    }

    /// Whether the current parameters can be drawn on the device ([`Self::launch`]).
    pub fn on_device(&self) -> bool {
        self.on_device
    }

    /// Enqueues the selection for `logits` rows `0..rows` (`[>= rows, VOCAB]`), which are rows `r0..` of the block whose
    /// position is in `step` (word 0). Tokens land in [`Self::ids`] and, once the stream passes, in [`Self::token`].
    /// Capturable. `pdl`: start while the previous kernel (the one writing `logits`) drains.
    pub fn launch(&self, ctx: &ExecutionContext, logits: &Tensor<f32>, rows: usize, step: &Tensor<i32>, r0: usize, pdl: bool) -> Result<()> {
        ensure!((1..=ROWS_MAX).contains(&rows), "sampling {rows} rows");
        ensure!(self.on_device, "{:?} needs the host sampler", self.params);
        let d = logits.shape();
        ensure!(d.len() == 2 && d[0] as usize >= rows && d[1] as usize == VOCAB, "sampling: logits {d:?} for {rows} rows");
        let (n, r0) = (rows as u32, hint_free(r0));
        // SAFETY (all launches): buffers owned by `self` / the caller outlive the stream's use; `pdl` kernels order every
        // access after `gdc_wait`.
        macro_rules! go {
            ($l:expr, $name:literal) => {{
                let l = $l;
                let l = if pdl { l.programmatic_dependent_launch() } else { l };
                l.execute(ctx).map_err(kerr($name))?;
            }};
        }
        let (bs, fan, ks) = (BLOCK.to_string(), FAN.to_string(), K_MAX.to_string());
        unsafe {
            go!(
                glm_cands(&*self.c1.0, &*self.c1.1, logits, &*self.par, step, &*self.shift, r0, hint_free(VOCAB), hint_free(N2 * FAN))
                    .generics(vec![bs.clone(), ks.clone()])
                    .grid((N1 as u32, n, 1)),
                "glm_cands"
            );
            go!(
                glm_merge(&*self.c2.0, &*self.c2.1, &*self.c1.0, &*self.c1.1, &*self.par, hint_free(N2))
                    .generics(vec![bs.clone(), fan.clone(), ks.clone()])
                    .grid((N2 as u32, n, 1)),
                "glm_merge"
            );
            go!(
                glm_pick(&*self.out, &*self.host_view, &*self.c2.0, &*self.c2.1, &*self.par, step, &*self.shift, r0)
                    .generics(vec![bs, fan, ks])
                    .grid((n, 1, 1)),
                "glm_pick"
            );
        }
        Ok(())
    }

    /// Device tokens `[ROWS_MAX]` i32 of the last launch.
    pub fn ids(&self) -> &D<i32> {
        &self.out
    }

    /// Row `j`'s token of the last launch, after a sync. An error means the row held a NaN or an infinity.
    pub fn token(&self, j: usize) -> Result<u32> {
        ensure!(j < ROWS_MAX, "row {j}");
        // SAFETY: written by the device, read after a sync.
        let t = unsafe { std::ptr::read_volatile(self.host.as_ptr().add(j)) };
        ensure!((0..VOCAB as i32).contains(&t), "no token could be selected for row {j} (NaN logits?)");
        Ok(t as u32)
    }

    /// Blocking selection for `logits` rows `0..rows`, row `j` being the output of the token at position `pos + j`, by
    /// whichever path the parameters need.
    pub fn select(&self, stream: &Arc<Stream>, logits: &Tensor<f32>, rows: usize, pos: usize) -> Result<Vec<u32>> {
        self.select_tree(stream, logits, rows, pos, None)
    }

    /// [`Self::select`] for the rows of a draft tree: row `j` is at position `pos + depth[j]`.
    pub fn select_tree(&self, stream: &Arc<Stream>, logits: &Tensor<f32>, rows: usize, pos: usize, depth: Option<&[u8]>) -> Result<Vec<u32>> {
        ensure!(depth.is_none_or(|d| d.len() == rows) && rows <= ROWS_MAX, "selection of {rows} rows");
        let at = |j: usize| pos + depth.map_or(j, |d| d[j] as usize);
        if self.on_device {
            let shift: [i32; ROWS_MAX] = std::array::from_fn(|j| depth.and_then(|d| d.get(j)).map_or(0, |&d| d as i32 - j as i32));
            self.set_shift(stream, shift)?;
            self.step.set(stream, &StepParams::chunk(pos, rows))?;
            let ctx = ExecutionContext::new(stream.clone());
            self.launch(&ctx, logits, rows, &self.step.dev, 0, false)?;
            stream.synchronize().map_err(|e| anyhow!("stream sync: {e:?}"))?;
            return (0..rows).map(|j| self.token(j)).collect();
        }
        let mut l = vec![0f32; rows * VOCAB];
        read_into(stream, logits, 0, &mut l)?;
        ensure!(l.iter().all(|x| !x.is_nan()), "NaN logits");
        Ok(l.chunks(VOCAB).enumerate().map(|(j, l)| sample_host(l, &self.params, at(j) + 1).token).collect())
    }

    /// Position of each row minus its index, as the kernels read it (stream-ordered; zeros outside tree blocks).
    fn set_shift(&self, stream: &Arc<Stream>, shift: [i32; ROWS_MAX]) -> Result<()> {
        if self.shift_host.get() == Some(shift) {
            return Ok(());
        }
        self.shift_host.set(None);
        // SAFETY: `shift` holds ROWS_MAX words; a pageable source is staged before the call returns.
        unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&self.shift), shift.as_ptr(), ROWS_MAX, stream) }
            .map_err(|e| anyhow!("shift H2D: {e:?}"))?;
        self.shift_host.set(Some(shift));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling::engine::RawGraph;
    use cutile::cuda_core::Context;

    /// A captured selection follows new logits, parameters and positions.
    #[test]
    fn graph_replay_matches_eager() -> Result<()> {
        if !matches!(Context::device_count(), Ok(n) if n > 0) {
            crate::glimmer::weights::skip("no CUDA device");
            return Ok(());
        }
        let s = Context::new(0).and_then(|c| c.new_stream()).map_err(|e| anyhow!("{e:?}"))?;
        let mut smp = Sampler::new(&s)?;
        let mut step = StepBuf::new(&s)?;
        let logits: D<f32> = Alloc::new(&s).zeros(&[ROWS_MAX, VOCAB])?;
        let sp = |t, k, p| SamplingParams { temperature: t, top_k: k, top_p: p, min_p: 0.0, seed: None };
        let put = |seed: u32| -> Result<()> {
            let l: Vec<f32> = (0..(ROWS_MAX * VOCAB) as u32).map(|i| (hash_host(i ^ seed) >> 8) as f32 * 6e-7).collect();
            unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&logits), l.as_ptr(), l.len(), &s) }.map_err(|e| anyhow!("{e:?}"))?;
            s.synchronize().map_err(|e| anyhow!("{e:?}"))
        };
        put(1)?;
        smp.set(&s, None, 0)?;
        for (rows, pdl) in [(1, false), (16, false), (16, true)] {
            // Compile outside the capture.
            smp.select(&s, &logits, rows, 0)?;
            let g = RawGraph::capture(&s, |ctx| smp.launch(ctx, &logits, rows, &step.dev, 0, pdl))?;
            for i in 0..12u32 {
                put(100 + i)?;
                let p = [None, Some(sp(1.0, 64, 0.95)), Some(sp(0.2, 0, 1.0)), Some(sp(0.7, 5, 0.8))][i as usize % 4];
                smp.set(&s, p.as_ref(), i as u64)?;
                let pos = 1000 * i as usize;
                let want = smp.select(&s, &logits, rows, pos)?;
                step.set_chunk(&s, pos, rows)?;
                for j in 0..rows {
                    // SAFETY: the stream is idle; the replay must write every word again.
                    unsafe { std::ptr::write_volatile(smp.host.as_ptr().add(j) as *mut i32, -1) };
                }
                // SAFETY: the sampler, logits and step buffer are alive.
                unsafe { g.launch(&s)? };
                s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
                let got = (0..rows).map(|j| smp.token(j)).collect::<Result<Vec<_>>>()?;
                assert_eq!(got, want, "{rows} rows, replay {i}");
            }
        }
        Ok(())
    }

    /// Every specialization [`Sampler::launch`] uses gets through the JIT compiler, on the CPU (no CUDA context, so no
    /// GPU lock). `cargo check` does not see these errors.
    #[test]
    fn kernels_compile() -> Result<()> {
        use cutile::cutile_compiler::compiler::{CUDATileFunctionCompiler, CUDATileModules};
        use cutile::cutile_compiler::cuda_tile_runtime_utils::{
            TileirasOptions, ToolkitCapabilities, compile_bytecode_cached_with_toolkit, serialize_tile_ir_bytecode_for_version,
        };
        use cutile::cutile_compiler::specialization::{SpecializationBits, compute_spec};
        use cutile::tile_kernel::CompileOptions;
        let caps = ToolkitCapabilities::for_device(0).map_err(|e| anyhow!("{e:?}"))?;
        let compile = |name: &str, generics: &[usize], tensors: &[(&str, Vec<i32>)]| -> Result<()> {
            let modules = CUDATileModules::from_kernel(glimmer_sample_kernels::__module_ast_self()).map_err(|e| anyhow!("{e:?}"))?;
            let generics: Vec<String> = generics.iter().map(|g| g.to_string()).collect();
            let strides: Vec<Vec<i32>> = tensors.iter().map(|(_, s)| (0..s.len()).map(|i| s[i + 1..].iter().product()).collect()).collect();
            let stride_args: Vec<(&str, &[i32])> = tensors.iter().zip(&strides).map(|((n, _), st)| (*n, st.as_slice())).collect();
            // All elements have four bytes.
            let specs: Vec<SpecializationBits> = tensors.iter().zip(&strides).map(|((_, s), st)| compute_spec(1 << 20, s, st, 4)).collect();
            let spec_args: Vec<(&str, &SpecializationBits)> = tensors.iter().zip(&specs).map(|((n, _), b)| (*n, b)).collect();
            let opts = CompileOptions::default();
            let c = CUDATileFunctionCompiler::new(
                &modules, "glimmer_sample_kernels", name, &generics, &stride_args, &spec_args, &[], None,
                caps.target.architecture.clone(), &opts,
            )
            .and_then(|c| c.with_target_capabilities(caps.target.clone()))
            .map_err(|e| anyhow!("{name}: {e}"))?;
            let m = c.compile().map_err(|e| anyhow!("{name}: {e}"))?;
            let (bc, _) = serialize_tile_ir_bytecode_for_version(&m, caps.target.bytecode_version).map_err(|e| anyhow!("{e:?}"))?;
            compile_bytecode_cached_with_toolkit(&bc, &TileirasOptions::from_compile_options(&opts), &caps).map_err(|e| anyhow!("{name}: {e:?}"))?;
            Ok(())
        };
        let k = K_MAX as i32;
        let c1 = vec![(ROWS_MAX * N2 * FAN) as i32, k];
        let c2 = vec![(ROWS_MAX * FAN) as i32, k];
        let (par, step, rows) = (vec![PAR_WORDS as i32], vec![8], vec![ROWS_MAX as i32]);
        let mut failed = vec![];
        let mut add = |r: Result<()>| failed.extend(r.err().map(|e| format!("{e:#}")));
        // The engine's logits hold 16 rows, tests and prefill may pass one.
        for n in [1, ROWS_MAX as i32] {
            add(compile("glm_cands", &[BLOCK, K_MAX], &[
                ("cand_v", c1.clone()), ("cand_i", c1.clone()), ("logits", vec![n, VOCAB as i32]), ("par", par.clone()), ("step", step.clone()), ("shift", rows.clone()),
            ]));
        }
        add(compile("glm_merge", &[BLOCK, FAN, K_MAX], &[
            ("out_v", c2.clone()), ("out_i", c2.clone()), ("cand_v", c1.clone()), ("cand_i", c1.clone()), ("par", par.clone()),
        ]));
        add(compile("glm_pick", &[BLOCK, FAN, K_MAX], &[
            ("out", rows.clone()), ("host", rows.clone()), ("cand_v", c2.clone()), ("cand_i", c2.clone()), ("par", par.clone()), ("step", step.clone()), ("shift", rows.clone()),
        ]));
        assert!(failed.is_empty(), "{}", failed.join("\n"));
        Ok(())
    }
}
