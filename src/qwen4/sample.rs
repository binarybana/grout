//! Next-token selection on the device (PLAN_NEXT §N.1.2). Owner: lead.
//!
//! Two launches over the last row's logits (`[VOCAB_PAD]` f32; entries past
//! `VOCAB` are masked):
//! - `sample_cands` (grid `NB` = 243 blocks of 1024 tokens): presence
//!   penalty from a per-token byte map, then the block's `k` best scores into
//!   `cand[b, 0..k]` (rest `NEG`), best first, ties to the lowest id.
//!   Greedy: `k = 1` on the logit. Top-k sampling: `k = top_k` on the logit.
//!   Full-vocabulary sampling (`top_k == 0`, top-p and min-p off): `k = 1`
//!   on `z / T + g` (Gumbel-max over the whole vocabulary).
//! - `sample_final` (one CTA): greedy / full: the best candidate. Top-k:
//!   the `k` best candidates in order (the global top-k is inside the
//!   union of the per-block top-k), softmax at temperature `T`, top-p
//!   (keep `i` iff the mass before it is `< top_p`), min-p (keep `p_i >=
//!   min_p · p_0`), then Gumbel-max over the kept ones. Same filters and
//!   order as the host sampler (`inkling::engine::pick`).
//!
//! Noise: `g = −log(−log u)` with `u` from a hash of (seed, position,
//! token id), so a token's noise at a position is fixed (Phase S rejection
//! sampling reuses it) and needs no RNG state. `u = (top 23 bits + 0.5) /
//! 2^23` lies strictly inside (0, 1): with 24 bits `u` rounded to 1.0 once
//! per 2^24 hashes, giving `g = +inf` (the Inkling Gumbel bug: ~1.2% random
//! tokens at full vocabulary).
//!
//! The chosen token goes to `ids[0]` (the next step's embedding input), to
//! the presence map (when the penalty is on) and to a pinned host word
//! (mapped; UVA), so the host reads 4 bytes instead of 1 MB of logits.
//! Every parameter is read from `StepParams` (words `SP_COUNT`,
//! `SP_SEED_*`, `SP_FLAGS`, `SP_TOP_K`, `SP_INV_TEMP`, `SP_TOP_P`, `SP_MIN_P`,
//! `SP_PRESENCE`), so a captured graph samples with whatever the host set.

// Kernels bind a value before a scalar `if` assigns it in both arms.
#![allow(unused_assignments)]

use super::config::VOCAB;
use super::{Alloc, D, SP_FLAG_PRESENCE, SP_FLAG_SAMPLE, StepParams, dptr, nbytes};
use crate::inkling::engine::SamplingParams;
use anyhow::{Result, anyhow};
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{PinnedHostBuffer, Stream};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use std::sync::Arc;

/// Tokens per `sample_cands` block.
pub const SAMPLE_BS: usize = 1024;
/// Blocks over the vocabulary (243) and the padded count `sample_final` loads.
pub const SAMPLE_NB: usize = VOCAB.div_ceil(SAMPLE_BS);
pub const SAMPLE_NB_PAD: usize = 256;
/// Logits buffer length (whole blocks).
pub const VOCAB_PAD: usize = SAMPLE_NB * SAMPLE_BS;
/// Largest top-k kept on the device (candidate slots per block).
pub const SAMPLE_K_MAX: usize = 32;
const NEG: f32 = -3.0e38;

#[cutile::module]
pub mod qwen4_sample_kernels {
    use cutile::core::*;

    fn sp_get(sp: &Tensor<i32, { [-1] }>, i: i32) -> i32 {
        let v: Tile<i32, { [1] }> = sp.partition(const_shape![1]).load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    fn sp_getf(sp: &Tensor<i32, { [-1] }>, i: i32) -> f32 {
        let v: Tile<i32, { [1] }> = sp.partition(const_shape![1]).load([i]);
        let f: Tile<f32, { [1] }> = bitcast(v);
        tile_to_scalar(f.reshape(const_shape![]))
    }

    /// `lowbias32` on i32 bits (Inkling's `hash_i32`): masked arithmetic
    /// shifts act logically, multiplies wrap.
    fn hash_i32<const BS: i32>(x: Tile<i32, { [BS] }>) -> Tile<i32, { [BS] }> {
        let s16: Tile<i32, { [BS] }> = constant(16i32, const_shape![BS]);
        let s15: Tile<i32, { [BS] }> = constant(15i32, const_shape![BS]);
        let lo16: Tile<i32, { [BS] }> = constant(0xffffi32, const_shape![BS]);
        let lo17: Tile<i32, { [BS] }> = constant(0x1ffffi32, const_shape![BS]);
        let m1: Tile<i32, { [BS] }> = constant(0x7feb352di32, const_shape![BS]);
        let m2: Tile<i32, { [BS] }> = constant(-2073254261i32, const_shape![BS]);
        let x: Tile<i32, { [BS] }> = xori(x, andi(shri(x, s16), lo16));
        let x: Tile<i32, { [BS] }> = x * m1;
        let x: Tile<i32, { [BS] }> = xori(x, andi(shri(x, s15), lo17));
        let x: Tile<i32, { [BS] }> = x * m2;
        xori(x, andi(shri(x, s16), lo16))
    }

    /// Gumbel noise of tokens `idx` at position `p` for seed (lo, hi):
    /// `u = hash(idx ^ hash(hi ^ hash(lo ^ hash(p))))`, 23 bits.
    fn gumbel<const BS: i32>(idx: Tile<i32, { [BS] }>, p: i32, lo: i32, hi: i32) -> Tile<f32, { [BS] }> {
        let pb: Tile<i32, { [BS] }> = broadcast_scalar(p, const_shape![BS]);
        let lb: Tile<i32, { [BS] }> = broadcast_scalar(lo, const_shape![BS]);
        let hb: Tile<i32, { [BS] }> = broadcast_scalar(hi, const_shape![BS]);
        let h1: Tile<i32, { [BS] }> = hash_i32::<BS>(pb);
        let h2: Tile<i32, { [BS] }> = hash_i32::<BS>(xori(h1, lb));
        let h3: Tile<i32, { [BS] }> = hash_i32::<BS>(xori(h2, hb));
        let h: Tile<i32, { [BS] }> = hash_i32::<BS>(xori(h3, idx));
        let s9: Tile<i32, { [BS] }> = constant(9i32, const_shape![BS]);
        let lo23: Tile<i32, { [BS] }> = constant(0x7fffffi32, const_shape![BS]);
        let h23: Tile<i32, { [BS] }> = andi(shri(h, s9), lo23);
        let h23f: Tile<f32, { [BS] }> = itof(h23, rounding::NearestEven);
        let half: Tile<f32, { [BS] }> = constant(0.5f32, const_shape![BS]);
        let ulp: Tile<f32, { [BS] }> = constant(1.1920929e-7f32, const_shape![BS]);
        let u: Tile<f32, { [BS] }> = (h23f + half) * ulp;
        let zero: Tile<f32, { [BS] }> = constant(0.0f32, const_shape![BS]);
        let e_min: Tile<f32, { [BS] }> = constant(1.4901161e-8f32, const_shape![BS]);
        let e: Tile<f32, { [BS] }> = max_tile(zero - log(u), e_min);
        zero - log(e)
    }

    /// First stage (module docs). `pres` `[VOCAB_PAD]` i8 (1 = penalize),
    /// `cand_v` / `cand_i` `[NB_PAD, KS]`. Grid: (NB,).
    #[cutile::entry(print_ir = false)]
    unsafe fn sample_cands<const KS: i32>(
        cand_v: &Tensor<f32, { [-1, -1] }>,
        cand_i: &Tensor<i32, { [-1, -1] }>,
        logits: &Tensor<f32, { [-1] }>,
        pres: &Tensor<i8, { [-1] }>,
        step: &Tensor<i32, { [-1] }>,
        vocab: i32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { cand_v.set_token(gtok); cand_i.set_token(gtok); logits.set_token(gtok); pres.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = pid.0;
        let flags: i32 = sp_get(step, 12i32);
        let sample: i32 = flags % 2i32;
        let pres_on: i32 = (flags / 2i32) % 2i32;
        let top_k: i32 = sp_get(step, 13i32);
        let x: Tile<f32, { [1024] }> = logits.partition(const_shape![1024]).load([b]);
        let lane: Tile<i32, { [1024] }> = iota(const_shape![1024]);
        let idx: Tile<i32, { [1024] }> = lane + broadcast_scalar(b * 1024i32, const_shape![1024]);
        let mut z: Tile<f32, { [1024] }> = x;
        if pres_on == 1i32 {
            let pen: f32 = sp_getf(step, 17i32);
            let m8: Tile<i8, { [1024] }> = pres.partition(const_shape![1024]).load([b]);
            let mf: Tile<f32, { [1024] }> = convert_tile(m8);
            z = x - mf * broadcast_scalar(pen, const_shape![1024]);
        }
        let mut score: Tile<f32, { [1024] }> = z;
        let mut k: i32 = 1i32;
        if sample == 1i32 {
            if top_k > 0i32 {
                k = top_k;
            } else {
                let inv_t: f32 = sp_getf(step, 14i32);
                let p: i32 = sp_get(step, 2i32);
                let g: Tile<f32, { [1024] }> =
                    gumbel::<1024>(idx, p, sp_get(step, 10i32), sp_get(step, 11i32));
                score = z * broadcast_scalar(inv_t, const_shape![1024]) + g;
            }
        }
        let valid: Tile<bool, { [1024] }> = lt_tile(idx, broadcast_scalar(vocab, const_shape![1024]));
        let neg: Tile<f32, { [1024] }> = constant(-3.0e38f32, const_shape![1024]);
        let big: Tile<i32, { [1024] }> = constant(2147483647i32, const_shape![1024]);
        let mut cur: Tile<f32, { [1024] }> = select(valid, score, neg);
        let kl: Tile<i32, { [KS] }> = iota(const_shape![KS]);
        let mut ov: Tile<f32, { [KS] }> = constant(-3.0e38f32, const_shape![KS]);
        let mut oi: Tile<i32, { [KS] }> = constant(-1i32, const_shape![KS]);
        for i in 0i32..k {
            let mx: Tile<f32, { [1] }> = reduce_max(cur, 0i32);
            let mx_s: f32 = tile_to_scalar(mx.reshape(const_shape![]));
            let mxb: Tile<f32, { [1024] }> = broadcast_scalar(mx_s, const_shape![1024]);
            let cand: Tile<i32, { [1024] }> = select(eq_tile(cur, mxb), idx, big);
            let ix: Tile<i32, { [1] }> = reduce_min(cand, 0i32);
            let ix_s: i32 = tile_to_scalar(ix.reshape(const_shape![]));
            let at: Tile<bool, { [KS] }> = eq_tile(kl, broadcast_scalar(i, const_shape![KS]));
            ov = select(at, broadcast_scalar(mx_s, const_shape![KS]), ov);
            oi = select(at, broadcast_scalar(ix_s, const_shape![KS]), oi);
            cur = select(eq_tile(idx, broadcast_scalar(ix_s, const_shape![1024])), neg, cur);
        }
        let mut vp = unsafe { cand_v.partition_full_mut(const_shape![1, KS]) };
        vp.store(ov.reshape(const_shape![1, KS]), [b, 0i32]);
        let mut ip = unsafe { cand_i.partition_full_mut(const_shape![1, KS]) };
        ip.store(oi.reshape(const_shape![1, KS]), [b, 0i32]);
    }

    /// Second stage (module docs): token into `ids[0]` and `host_tok[0]`,
    /// presence byte set when the penalty is on. Grid: (1,).
    #[cutile::entry(print_ir = false)]
    unsafe fn sample_final<const NBP: i32, const KS: i32, const NC: i32>(
        ids: &Tensor<i32, { [-1] }>,
        host_tok: &Tensor<i32, { [-1] }>,
        pres: &Tensor<i8, { [-1] }>,
        cand_v: &Tensor<f32, { [-1, -1] }>,
        cand_i: &Tensor<i32, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { ids.set_token(gtok); host_tok.set_token(gtok); pres.set_token(gtok); cand_v.set_token(gtok); cand_i.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let flags: i32 = sp_get(step, 12i32);
        let sample: i32 = flags % 2i32;
        let pres_on: i32 = (flags / 2i32) % 2i32;
        let top_k: i32 = sp_get(step, 13i32);
        let v2: Tile<f32, { [NBP, KS] }> = cand_v.partition(const_shape![NBP, KS]).load([0i32, 0i32]);
        let i2: Tile<i32, { [NBP, KS] }> = cand_i.partition(const_shape![NBP, KS]).load([0i32, 0i32]);
        let cv: Tile<f32, { [NC] }> = v2.reshape(const_shape![NC]);
        let ci: Tile<i32, { [NC] }> = i2.reshape(const_shape![NC]);
        let neg: Tile<f32, { [NC] }> = constant(-3.0e38f32, const_shape![NC]);
        let big: Tile<i32, { [NC] }> = constant(2147483647i32, const_shape![NC]);
        let mut tok: i32 = 0i32;
        let mut use_k: i32 = 0i32;
        if sample == 1i32 {
            if top_k > 0i32 {
                use_k = 1i32;
            }
        }
        if use_k == 1i32 {
            // The k best candidates, best first (ties to the lowest id).
            let kl: Tile<i32, { [KS] }> = iota(const_shape![KS]);
            let mut sv: Tile<f32, { [KS] }> = constant(-3.0e38f32, const_shape![KS]);
            let mut si: Tile<i32, { [KS] }> = constant(0i32, const_shape![KS]);
            let mut cur: Tile<f32, { [NC] }> = cv;
            for i in 0i32..top_k {
                let mx: Tile<f32, { [1] }> = reduce_max(cur, 0i32);
                let mx_s: f32 = tile_to_scalar(mx.reshape(const_shape![]));
                let mxb: Tile<f32, { [NC] }> = broadcast_scalar(mx_s, const_shape![NC]);
                let cand: Tile<i32, { [NC] }> = select(eq_tile(cur, mxb), ci, big);
                let ix: Tile<i32, { [1] }> = reduce_min(cand, 0i32);
                let ix_s: i32 = tile_to_scalar(ix.reshape(const_shape![]));
                let at: Tile<bool, { [KS] }> = eq_tile(kl, broadcast_scalar(i, const_shape![KS]));
                sv = select(at, broadcast_scalar(mx_s, const_shape![KS]), sv);
                si = select(at, broadcast_scalar(ix_s, const_shape![KS]), si);
                cur = select(eq_tile(ci, broadcast_scalar(ix_s, const_shape![NC])), neg, cur);
            }
            let inv_t: f32 = sp_getf(step, 14i32);
            let top_p: f32 = sp_getf(step, 15i32);
            let min_p: f32 = sp_getf(step, 16i32);
            let valid: Tile<bool, { [KS] }> = lt_tile(kl, broadcast_scalar(top_k, const_shape![KS]));
            let zero: Tile<f32, { [KS] }> = constant(0.0f32, const_shape![KS]);
            let v0t: Tile<f32, { [1] }> = reduce_max(sv, 0i32);
            let v0: f32 = tile_to_scalar(v0t.reshape(const_shape![]));
            let itb: Tile<f32, { [KS] }> = broadcast_scalar(inv_t, const_shape![KS]);
            let e: Tile<f32, { [KS] }> = exp((sv - broadcast_scalar(v0, const_shape![KS])) * itb);
            let e: Tile<f32, { [KS] }> = select(valid, e, zero);
            let tot: Tile<f32, { [1] }> = reduce_sum(e, 0i32);
            let tot_s: f32 = tile_to_scalar(tot.reshape(const_shape![]));
            let pr: Tile<f32, { [KS] }> = e / broadcast_scalar(tot_s, const_shape![KS]);
            let incl: Tile<f32, { [KS] }> = scan_sum(pr, 0i32, reverse::Forward, 0.0f32);
            let before: Tile<f32, { [KS] }> = incl - pr;
            let p0t: Tile<f32, { [1] }> = reduce_max(pr, 0i32);
            let p0: f32 = tile_to_scalar(p0t.reshape(const_shape![]));
            let zk: Tile<i32, { [KS] }> = constant(0i32, const_shape![KS]);
            let first: Tile<bool, { [KS] }> = eq_tile(kl, zk);
            let in_p: Tile<bool, { [KS] }> = lt_tile(before, broadcast_scalar(top_p, const_shape![KS]));
            let in_min: Tile<bool, { [KS] }> = ge_tile(pr, broadcast_scalar(min_p * p0, const_shape![KS]));
            let keep: Tile<bool, { [KS] }> = valid & (first | (in_p & in_min));
            let g: Tile<f32, { [KS] }> = gumbel::<KS>(si, sp_get(step, 2i32), sp_get(step, 10i32), sp_get(step, 11i32));
            let negk: Tile<f32, { [KS] }> = constant(-3.0e38f32, const_shape![KS]);
            let sc: Tile<f32, { [KS] }> = select(keep, sv * itb + g, negk);
            let smxt: Tile<f32, { [1] }> = reduce_max(sc, 0i32);
            let smx: f32 = tile_to_scalar(smxt.reshape(const_shape![]));
            let bigk: Tile<i32, { [KS] }> = constant(2147483647i32, const_shape![KS]);
            let hit: Tile<i32, { [KS] }> = select(eq_tile(sc, broadcast_scalar(smx, const_shape![KS])), kl, bigk);
            let wit: Tile<i32, { [1] }> = reduce_min(hit, 0i32);
            let wi: i32 = tile_to_scalar(wit.reshape(const_shape![]));
            let pick: Tile<i32, { [KS] }> = select(eq_tile(kl, broadcast_scalar(wi, const_shape![KS])), si, bigk);
            let tkt: Tile<i32, { [1] }> = reduce_min(pick, 0i32);
            tok = tile_to_scalar(tkt.reshape(const_shape![]));
        } else {
            let mx: Tile<f32, { [1] }> = reduce_max(cv, 0i32);
            let mx_s: f32 = tile_to_scalar(mx.reshape(const_shape![]));
            let cand: Tile<i32, { [NC] }> = select(eq_tile(cv, broadcast_scalar(mx_s, const_shape![NC])), ci, big);
            let tkt: Tile<i32, { [1] }> = reduce_min(cand, 0i32);
            tok = tile_to_scalar(tkt.reshape(const_shape![]));
        }
        let t1: Tile<i32, { [1] }> = scalar_to_tile(tok).reshape(const_shape![1]);
        let mut op = unsafe { ids.partition_full_mut(const_shape![1]) };
        op.store(t1, [0i32]);
        let mut hp = unsafe { host_tok.partition_full_mut(const_shape![1]) };
        hp.store(t1, [0i32]);
        if pres_on == 1i32 {
            let one: Tile<i8, { [1] }> = constant(1i8, const_shape![1]);
            let mut pp = unsafe { pres.partition_full_mut(const_shape![1]) };
            pp.store(one, [tok]);
        }
    }
}

pub use qwen4_sample_kernels::{sample_cands, sample_final};

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("kernel `{name}` failed: {e:?}")
}

/// Whether `sp` (None = greedy) runs on the device: greedy, top-k ≤
/// `SAMPLE_K_MAX` with any top-p / min-p, or the whole vocabulary with
/// top-p and min-p off.
pub fn device_ok(sp: Option<&SamplingParams>) -> bool {
    match sp {
        None => true,
        Some(s) if s.temperature <= 0.0 => true,
        Some(s) => {
            (1..=SAMPLE_K_MAX).contains(&s.top_k) || (s.top_k == 0 && s.top_p >= 1.0 && s.min_p <= 0.0)
        }
    }
}

/// Writes the sampling words of `p` for `sp` (None or T <= 0: greedy),
/// `seed` (64-bit noise key) and the presence penalty.
pub fn set_sampling_words(p: &mut StepParams, sp: Option<&SamplingParams>, seed: u64, presence: f32) {
    let sample = sp.is_some_and(|s| s.temperature > 0.0);
    p.flags = if sample { SP_FLAG_SAMPLE } else { 0 } | if presence != 0.0 { SP_FLAG_PRESENCE } else { 0 };
    p.seed_lo = seed as u32;
    p.seed_hi = (seed >> 32) as u32;
    p.presence = presence;
    match sp.filter(|_| sample) {
        Some(s) => {
            p.top_k = s.top_k as i32;
            p.inv_temp = 1.0 / s.temperature;
            p.top_p = if s.top_p >= 1.0 { 2.0 } else { s.top_p };
            p.min_p = s.min_p.max(0.0);
        }
        None => {
            p.top_k = 0;
            p.inv_temp = 1.0;
            p.top_p = 2.0;
            p.min_p = 0.0;
        }
    }
}

/// Device buffers of the sampler.
pub struct Sampler {
    /// Per-block candidates `[NB_PAD, K_MAX]` (rows `>= NB` stay `NEG`).
    pub cand_v: D<f32>,
    pub cand_i: D<i32>,
    /// Presence map `[VOCAB_PAD]` i8 (1 = generated in this reply).
    pub pres: D<i8>,
    /// Pinned host word the chosen token is written to (device-mapped).
    pub host_tok: PinnedHostBuffer<i32>,
    host_view: D<i32>,
}

impl Sampler {
    pub fn new(stream: &Arc<Stream>) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let cand_v = a.upload(vec![NEG; SAMPLE_NB_PAD * SAMPLE_K_MAX], &[SAMPLE_NB_PAD, SAMPLE_K_MAX])?;
        let cand_i = a.zeros(&[SAMPLE_NB_PAD, SAMPLE_K_MAX])?;
        let pres = a.zeros(&[VOCAB_PAD])?;
        let host_tok = PinnedHostBuffer::<i32>::zeroed(stream.context(), 4)
            .map_err(|e| anyhow!("pinned host alloc failed: {e:?}"))?;
        // SAFETY: page-locked host memory is device-accessible at the same
        // address under unified addressing; `host_tok` outlives the view.
        let host_view = Arc::new(unsafe {
            Tensor::<i32>::borrow_raw_parts(host_tok.as_ptr() as u64, cand_i.context().clone(), vec![4], vec![1])
        });
        Ok(Self { cand_v, cand_i, pres, host_tok, host_view })
    }

    pub fn bytes() -> usize {
        nbytes::<f32>(SAMPLE_NB_PAD * SAMPLE_K_MAX) + nbytes::<i32>(SAMPLE_NB_PAD * SAMPLE_K_MAX) + VOCAB_PAD
    }

    /// Clears the presence map (a new reply).
    pub fn clear_presence(&self, stream: &Arc<Stream>) -> Result<()> {
        super::zero(stream, &self.pres)
    }

    /// Enqueues both stages: `logits` `[VOCAB_PAD]` f32, the token into
    /// `ids[0]` and `host_tok[0]`.
    pub fn launch(&self, ctx: &ExecutionContext, logits: &Tensor<f32>, step: &Tensor<i32>, ids: &Tensor<i32>) -> Result<()> {
        self.launch_with(ctx, logits, step, ids, &self.host_view, &self.pres)
    }

    /// `launch` with another host word (`host_tok`, device-mapped) and
    /// presence map `pres` (`[VOCAB_PAD]` i8, read and the pick written when
    /// the penalty is on): verify rows (`verify::sample_rows`).
    pub fn launch_with(
        &self,
        ctx: &ExecutionContext,
        logits: &Tensor<f32>,
        step: &Tensor<i32>,
        ids: &Tensor<i32>,
        host_tok: &Tensor<i32>,
        pres: &Tensor<i8>,
    ) -> Result<()> {
        unsafe {
            q4pdl!(sample_cands(&*self.cand_v, &*self.cand_i, logits, pres, step, VOCAB as i32)
                .generics(vec![SAMPLE_K_MAX.to_string()])
                .grid((SAMPLE_NB as u32, 1, 1)))
                .execute(ctx)
        }
        .map_err(kerr("sample_cands"))?;
        unsafe {
            q4pdl!(sample_final(ids, host_tok, pres, &*self.cand_v, &*self.cand_i, step)
                .generics(vec![
                    SAMPLE_NB_PAD.to_string(),
                    SAMPLE_K_MAX.to_string(),
                    (SAMPLE_NB_PAD * SAMPLE_K_MAX).to_string(),
                ])
                .grid((1, 1, 1)))
                .execute(ctx)
        }
        .map_err(kerr("sample_final"))?;
        Ok(())
    }

    /// The token the last `launch` wrote (after the stream passed it).
    pub fn token(&self) -> u32 {
        // SAFETY: written by the device; read after a sync / event.
        unsafe { std::ptr::read_volatile(self.host_tok.as_ptr()) as u32 }
    }

    /// Device pointer of the presence map (tests).
    pub fn pres_ptr(&self) -> u64 {
        dptr(&self.pres)
    }
}
