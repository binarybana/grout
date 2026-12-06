//! Device sampling of every row of a verify block (Phase S, agent M2): the
//! lead's `sample.rs` (same two stages, same filters, same noise) with a row
//! dimension, so row `j` picks exactly the token a plain step would pick from
//! the same logits at the same position.
//!
//! - `sample_cands_rows` (grid `(NB, rows)`): row `j`'s logits are
//!   `logits[j * VOCAB_PAD ..]` (row stride `VOCAB_PAD`, entries past
//!   `VOCAB` masked); candidates to `cand[j * NB_PAD + b, ..]`.
//! - `sample_final_rows` (grid `(rows,)`): token of row `j` into `out[j]` and
//!   the pinned host word `j`.
//!
//! Noise position of row `j`: `pos0 + j + 1` (`StepParams` word 0; the
//! position of the token the row predicts, as a plain step's `count`), so a
//! verify row's Gumbel noise equals the plain step's at that position.
//! Presence penalty (when on): the map plus the chunk's own later tokens,
//! i.e. row `j` also penalizes `ids[1..=j]` (the drafts it follows); the
//! map is not updated here (the spec loop marks accepted tokens).
//! Every other parameter comes from `StepParams` as in `sample.rs`.

// Kernels bind a value before a scalar `if` assigns it in both arms.
#![allow(unused_assignments)]

use super::config::VOCAB;
use super::sample::{SAMPLE_K_MAX, SAMPLE_NB, SAMPLE_NB_PAD, VOCAB_PAD};
use super::simt_verify::ROWS_MAX;
use super::{Alloc, D, nbytes};
use anyhow::{Result, anyhow, ensure};
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{PinnedHostBuffer, Stream};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use std::sync::Arc;

const NEG: f32 = -3.0e38;

#[cutile::module]
pub mod qwen4_sample_rows_kernels {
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

    /// `sample.rs`'s `hash_i32` (lowbias32 on i32 bits).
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

    /// `sample.rs`'s `gumbel`.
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

    /// `sample_cands` for row `j = pid.1` (module docs). `logits`
    /// `[rows * VOCAB_PAD]`, `cand_*` `[rows * NB_PAD, KS]`, `ids` the
    /// chunk's tokens. Grid: (NB, rows).
    #[cutile::entry(print_ir = false)]
    unsafe fn sample_cands_rows<const KS: i32>(
        cand_v: &Tensor<f32, { [-1, -1] }>,
        cand_i: &Tensor<i32, { [-1, -1] }>,
        logits: &Tensor<f32, { [-1] }>,
        pres: &Tensor<i8, { [-1] }>,
        ids: &Tensor<i32, { [-1] }>,
        step: &Tensor<i32, { [-1] }>,
        vocab: i32,
        nb: i32,
        nb_pad: i32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { cand_v.set_token(gtok); cand_i.set_token(gtok); logits.set_token(gtok); pres.set_token(gtok); ids.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = pid.0;
        let j: i32 = pid.1;
        let flags: i32 = sp_get(step, 12i32);
        let sample: i32 = flags % 2i32;
        let pres_on: i32 = (flags / 2i32) % 2i32;
        let top_k: i32 = sp_get(step, 13i32);
        let x: Tile<f32, { [1024] }> = logits.partition(const_shape![1024]).load([j * nb + b]);
        let lane: Tile<i32, { [1024] }> = iota(const_shape![1024]);
        let idx: Tile<i32, { [1024] }> = lane + broadcast_scalar(b * 1024i32, const_shape![1024]);
        let mut z: Tile<f32, { [1024] }> = x;
        if pres_on == 1i32 {
            let pen: f32 = sp_getf(step, 17i32);
            let m8: Tile<i8, { [1024] }> = pres.partition(const_shape![1024]).load([b]);
            let mut mf: Tile<f32, { [1024] }> = convert_tile(m8);
            let one: Tile<f32, { [1024] }> = constant(1.0f32, const_shape![1024]);
            for d in 1i32..(j + 1i32) {
                let tv: Tile<i32, { [1] }> = ids.partition(const_shape![1]).load([d]);
                let tk: i32 = tile_to_scalar(tv.reshape(const_shape![]));
                mf = select(eq_tile(idx, broadcast_scalar(tk, const_shape![1024])), one, mf);
            }
            z = x - mf * broadcast_scalar(pen, const_shape![1024]);
        }
        let mut score: Tile<f32, { [1024] }> = z;
        let mut k: i32 = 1i32;
        if sample == 1i32 {
            if top_k > 0i32 {
                k = top_k;
            } else {
                let inv_t: f32 = sp_getf(step, 14i32);
                let p: i32 = sp_get(step, 0i32) + j + 1i32;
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
        vp.store(ov.reshape(const_shape![1, KS]), [j * nb_pad + b, 0i32]);
        let mut ip = unsafe { cand_i.partition_full_mut(const_shape![1, KS]) };
        ip.store(oi.reshape(const_shape![1, KS]), [j * nb_pad + b, 0i32]);
    }

    /// `sample_final` for row `j = pid.0`: token into `out[j]` and
    /// `host_tok[j]` (no presence-map update). Grid: (rows,).
    #[cutile::entry(print_ir = false)]
    unsafe fn sample_final_rows<const NBP: i32, const KS: i32, const NC: i32>(
        out: &Tensor<i32, { [-1] }>,
        host_tok: &Tensor<i32, { [-1] }>,
        cand_v: &Tensor<f32, { [-1, -1] }>,
        cand_i: &Tensor<i32, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(gtok); host_tok.set_token(gtok); cand_v.set_token(gtok); cand_i.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let j: i32 = pid.0;
        let flags: i32 = sp_get(step, 12i32);
        let sample: i32 = flags % 2i32;
        let top_k: i32 = sp_get(step, 13i32);
        let v2: Tile<f32, { [NBP, KS] }> = cand_v.partition(const_shape![NBP, KS]).load([j, 0i32]);
        let i2: Tile<i32, { [NBP, KS] }> = cand_i.partition(const_shape![NBP, KS]).load([j, 0i32]);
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
            let p: i32 = sp_get(step, 0i32) + j + 1i32;
            let g: Tile<f32, { [KS] }> = gumbel::<KS>(si, p, sp_get(step, 10i32), sp_get(step, 11i32));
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
        let mut op = unsafe { out.partition_full_mut(const_shape![1]) };
        op.store(t1, [j]);
        let mut hp = unsafe { host_tok.partition_full_mut(const_shape![1]) };
        hp.store(t1, [j]);
    }
}

pub use qwen4_sample_rows_kernels::{sample_cands_rows, sample_final_rows};

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("kernel `{name}` failed: {e:?}")
}

/// Device buffers of the multi-row sampler (up to `ROWS_MAX` rows).
pub struct RowsSampler {
    /// Per-row, per-block candidates `[ROWS_MAX * NB_PAD, K_MAX]` (blocks
    /// `>= NB` of every row stay `NEG`).
    pub cand_v: D<f32>,
    pub cand_i: D<i32>,
    /// Chosen tokens `[ROWS_MAX]` i32 (device).
    pub out: D<i32>,
    /// Pinned host words the tokens are written to (device-mapped).
    pub host_tok: PinnedHostBuffer<i32>,
    host_view: D<i32>,
}

impl RowsSampler {
    pub fn new(stream: &Arc<Stream>) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let n = ROWS_MAX * SAMPLE_NB_PAD;
        let cand_v = a.upload(vec![NEG; n * SAMPLE_K_MAX], &[n, SAMPLE_K_MAX])?;
        let cand_i = a.zeros(&[n, SAMPLE_K_MAX])?;
        let out = a.zeros(&[ROWS_MAX])?;
        let host_tok = PinnedHostBuffer::<i32>::zeroed(stream.context(), ROWS_MAX)
            .map_err(|e| anyhow!("pinned host alloc failed: {e:?}"))?;
        // SAFETY: page-locked host memory is device-accessible at the same
        // address under unified addressing; `host_tok` outlives the view.
        let host_view = Arc::new(unsafe {
            Tensor::<i32>::borrow_raw_parts(host_tok.as_ptr() as u64, cand_i.context().clone(), vec![ROWS_MAX as i32], vec![1])
        });
        Ok(Self { cand_v, cand_i, out, host_tok, host_view })
    }

    pub fn bytes() -> usize {
        let n = ROWS_MAX * SAMPLE_NB_PAD * SAMPLE_K_MAX;
        nbytes::<f32>(n) + nbytes::<i32>(n) + nbytes::<i32>(ROWS_MAX)
    }

    /// Enqueues both stages for rows `< t`: `logits` `[>= t, VOCAB_PAD]`
    /// f32 (flat `[>= t * VOCAB_PAD]` also works), `ids` the chunk's tokens
    /// (presence for the drafts), `pres` the sampler's presence map,
    /// `step` the chunk's `StepParams` (word 0 = `pos0`). Tokens to `out`
    /// and `host_tok` rows `< t`.
    pub fn launch(
        &self,
        ctx: &ExecutionContext,
        logits: &Tensor<f32>,
        t: usize,
        pres: &Tensor<i8>,
        ids: &Tensor<i32>,
        step: &Tensor<i32>,
    ) -> Result<()> {
        ensure!((1..=ROWS_MAX).contains(&t), "sample rows: t = {t}");
        let n: usize = logits.shape().iter().map(|&d| d as usize).product();
        ensure!(n >= t * VOCAB_PAD, "sample rows: logits {:?} for {t} rows", logits.shape());
        let flat = logits.view(&[n]).map_err(|e| anyhow!("logits view: {e:?}"))?;
        unsafe {
            q4pdl!(sample_cands_rows(
                &*self.cand_v,
                &*self.cand_i,
                &flat,
                pres,
                ids,
                step,
                VOCAB as i32,
                SAMPLE_NB as i32,
                SAMPLE_NB_PAD as i32
            )
            .generics(vec![SAMPLE_K_MAX.to_string()])
            .grid((SAMPLE_NB as u32, t as u32, 1)))
            .execute(ctx)
        }
        .map_err(kerr("sample_cands_rows"))?;
        unsafe {
            q4pdl!(sample_final_rows(&*self.out, &*self.host_view, &*self.cand_v, &*self.cand_i, step)
                .generics(vec![
                    SAMPLE_NB_PAD.to_string(),
                    SAMPLE_K_MAX.to_string(),
                    (SAMPLE_NB_PAD * SAMPLE_K_MAX).to_string(),
                ])
                .grid((t as u32, 1, 1)))
                .execute(ctx)
        }
        .map_err(kerr("sample_final_rows"))?;
        Ok(())
    }

    /// Row `j`'s token from the last `launch` (after the stream passed it).
    pub fn token(&self, j: usize) -> u32 {
        // SAFETY: written by the device; read after a sync / event.
        unsafe { std::ptr::read_volatile(self.host_tok.as_ptr().add(j)) as u32 }
    }
}
