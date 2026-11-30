//! cuTile kernels for the Inkling-2-Mini looped transformer.
//!
//! Layout conventions (see `engine.rs`):
//! - Every f32 activation lives in one slot buffer. `depth_attn_ns` sees it as
//!   `[slots, t_max, H]`; the other kernels see the same storage as a 2D
//!   `[slots * t_max, H]` view and take a row offset (`*_row0`).
//! - Row-wise ops walk the hidden dimension in `CH`-wide chunks (`nch =
//!   ceil(H / CH)` of them). When `CH` does not divide H the last chunk
//!   overhangs the row; checked loads zero-pad it and checked stores mask it.
//!   A few kernels with per-chunk parallelism keep 256-wide tiles
//!   (H = 2304 = 9 * 256).
//! - Outputs are written through `partition_full_mut` views of `&Tensor`
//!   parameters, with checked stores.
//!
//! Every kernel matches transformers' `modeling_inkling2_loop.py`; the
//! docstrings name the module each one implements.
#![allow(clippy::too_many_arguments)]
// Kernels bind a tile before a scalar `if`/`else` assigns it in both arms
// (the DSL needs the binding to exist before the branch), which rustc reports
// as a dead initial assignment.
#![allow(unused_assignments)]

#[cutile::module]
pub mod inkling_kernels {
    use cutile::core::*;

    /// 1 / sqrt(mean(x^2) + eps) from a running sum of squares.
    fn inv_rms(ss: Tile<f32, { [1] }>, inv_n: f32, eps: f32) -> f32 {
        let ss: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let m: f32 = ss * inv_n + eps;
        let r: Tile<f32, { [] }> = rsqrt(scalar_to_tile(m), ftz::Disabled);
        tile_to_scalar(r)
    }

    /// Sequence position of the chunk's first token, read from the device so
    /// a captured decode graph sees the current position on replay.
    fn load_pos(pos: &Tensor<i32, { [-1] }>) -> i32 {
        let p_t: Tile<i32, { [1] }> = pos.partition(const_shape![1]).load([0i32]);
        tile_to_scalar(p_t.reshape(const_shape![]))
    }

    /// One `[BN, 128]` tile of an int8 KV cache (`kv_conv_cache` with
    /// `q8 == 1`) as f16: code times the f16 scale of its 64-channel group.
    /// The product of two f16 values is exact in f32, so multiplying in f16
    /// rounds exactly like dequantizing in f32 and then rounding to f16.
    fn dequant_kv<const BN: i32>(
        c: Tile<i8, { [1, BN, 128] }>,
        s: Tile<f16, { [1, BN, 2] }>,
    ) -> Tile<f16, { [BN, 128] }> {
        let c3: Tile<i8, { [BN, 2, 64] }> = c.reshape(const_shape![BN, 2, 64]);
        let cf: Tile<f16, { [BN, 2, 64] }> = convert_tile(c3);
        let s3: Tile<f16, { [BN, 2, 1] }> = s.reshape(const_shape![BN, 2, 1]);
        let v: Tile<f16, { [BN, 2, 64] }> = cf * s3.broadcast(const_shape![BN, 2, 64]);
        v.reshape(const_shape![BN, 128])
    }

    /// `min(1, thr / (||x|| + 1e-6))` from a sum of squares (`Inkling2LoopL2Clip`).
    fn l2_clip_factor(ss: f32, thr: f32) -> f32 {
        let ss_t: Tile<f32, { [] }> = scalar_to_tile(ss);
        let n_t: Tile<f32, { [] }> = sqrt(ss_t, rounding::NearestEven, ftz::Disabled);
        let norm: f32 = tile_to_scalar(n_t);
        let one_t: Tile<f32, { [] }> = scalar_to_tile(1.0f32);
        let r_t: Tile<f32, { [] }> = scalar_to_tile(thr / (norm + 1.0e-6f32));
        let f_t: Tile<f32, { [] }> = min_tile(one_t, r_t);
        tile_to_scalar(f_t)
    }

    /// `1 + alpha * log(max((pos + 1) / n_floor, 1))` (`Inkling2LoopLogScale`).
    fn log_scale_factor(pos: i32, alpha: f32, inv_n_floor: f32) -> f32 {
        let p1: f32 = convert_scalar(pos + 1i32);
        let a_t: Tile<f32, { [] }> = scalar_to_tile(p1 * inv_n_floor);
        let one_t: Tile<f32, { [] }> = scalar_to_tile(1.0f32);
        let r_t: Tile<f32, { [] }> = max_tile(a_t, one_t);
        let l_t: Tile<f32, { [] }> = log(r_t);
        let l: f32 = tile_to_scalar(l_t);
        1.0f32 + alpha * l
    }

    /// `Inkling2LoopNormedEmbedding`: embedding row, then weighted RMSNorm.
    /// Grid: (T,). Writes f32 rows `out_row0 + t`.
    #[cutile::entry(print_ir = false)]
    unsafe fn embed_norm<const CH: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        ids: &Tensor<u32, { [-1] }>,
        table: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<f16, { [-1] }>,
        out_row0: i32,
        nch: i32,
        inv_n: f32,
        eps: f32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); ids.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let id_tile: Tile<u32, { [1] }> = ids.partition(const_shape![1]).load([t]);
        let id_i: Tile<i32, { [1] }> = bitcast(id_tile);
        let tok: i32 = tile_to_scalar(id_i.reshape(const_shape![]));
        let tab = table.partition(const_shape![1, CH]);
        let wp = w.partition(const_shape![CH]);
        let mut ss: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for c in 0i32..nch {
            let x16: Tile<f16, { [1, CH] }> = tab.load([tok, c]);
            let x: Tile<f32, { [1, CH] }> = convert_tile(x16);
            let s: Tile<f32, { [1] }> = reduce_sum(x * x, 1i32);
            ss = ss + s;
        }
        let inv: f32 = inv_rms(ss, inv_n, eps);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, CH]) };
        for c in 0i32..nch {
            let x16: Tile<f16, { [1, CH] }> = tab.load([tok, c]);
            let x: Tile<f32, { [1, CH] }> = convert_tile(x16);
            let w16: Tile<f16, { [CH] }> = wp.load([c]);
            let wv: Tile<f32, { [CH] }> = convert_tile(w16);
            let wv: Tile<f32, { [1, CH] }> = wv.reshape(const_shape![1, CH]);
            let invb: Tile<f32, { [1, CH] }> = inv.broadcast(const_shape![1, CH]);
            let y: Tile<f32, { [1, CH] }> = x * invb * wv;
            op.store(y, [out_row0 + t, c]);
        }
    }

    /// `depth_attn` for short chunks (decode, verify), one output chunk of OCH
    /// channels per CTA, split around the PDL wait: the finished blocks
    /// (`st_old`, slots written by slot copies at least two launches back) and
    /// the queries are read and reduced before `gdc_wait_tko`; only the partial
    /// state (`st`, the same buffer, written by the kernel just before) is
    /// read after it, then folded in. Same arithmetic order as `depth_attn_ns`.
    /// Grid: (T, NQ, ceil(H / OCH)).
    #[cutile::entry(print_ir = false)]
    unsafe fn depth_attn_rows<const CH: i32, const OCH: i32>(
        st: &Tensor<f32, { [-1, -1, -1] }>,
        st_old: &Tensor<f32, { [-1, -1, -1] }>,
        queries: &Tensor<f32, { [-1, -1] }>,
        block_mask: i32,
        partial_slot: i32,
        out_slot0: i32,
        nch: i32,
        inv_n: f32,
        eps: f32,
        scale: f32,
        q0: i32,
        xin: &Tensor<f16, { [-1, -1] }>,
        norm_w: &Tensor<f16, { [-1] }>,
        xin_row0: i32,
        norm_eps: f32,
        do_norm: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let q: i32 = q0 + pid.1;
        let c: i32 = pid.2;
        let p8 = st_old.partition(const_shape![8, 1, CH]);
        let qp = queries.partition(const_shape![1, CH]);
        let lane: Tile<i32, { [8] }> = iota(const_shape![8]);
        let mask_t: Tile<i32, { [8] }> = broadcast_scalar(block_mask, const_shape![8]);
        let one_i: Tile<i32, { [8] }> = constant(1i32, const_shape![8]);
        let bits: Tile<i32, { [8] }> = andi(shri(mask_t, lane), one_i);
        let valid: Tile<bool, { [8] }> = eq_tile(bits, one_i);
        let valid2: Tile<bool, { [8, 1] }> = valid.reshape(const_shape![8, 1]);
        let valid_b: Tile<bool, { [8, CH] }> = valid2.broadcast(const_shape![8, CH]);
        let zero_x: Tile<f32, { [8, CH] }> = constant(0.0f32, const_shape![8, CH]);
        // Before the wait: the blocks' sums of squares and scores, and this
        // CTA's output chunk of the blocks.
        let mut ss: Tile<f32, { [8] }> = constant(0.0f32, const_shape![8]);
        let mut dot: Tile<f32, { [8] }> = constant(0.0f32, const_shape![8]);
        for ci in 0i32..nch {
            let xb: Tile<f32, { [8, 1, CH] }> = p8.load([0i32, t, ci]);
            let xb: Tile<f32, { [8, CH] }> = xb.reshape(const_shape![8, CH]);
            let x: Tile<f32, { [8, CH] }> = select(valid_b, xb, zero_x);
            let qv: Tile<f32, { [1, CH] }> = qp.load([q, ci]);
            let qb: Tile<f32, { [8, CH] }> = qv.broadcast(const_shape![8, CH]);
            let s1: Tile<f32, { [8] }> = reduce_sum(x * x, 1i32);
            let d1: Tile<f32, { [8] }> = reduce_sum(x * qb, 1i32);
            ss = ss + s1;
            dot = dot + d1;
        }
        let valid_o: Tile<bool, { [8, OCH] }> = valid2.broadcast(const_shape![8, OCH]);
        let zero_o: Tile<f32, { [8, OCH] }> = constant(0.0f32, const_shape![8, OCH]);
        let xo: Tile<f32, { [8, 1, OCH] }> = st_old.partition(const_shape![8, 1, OCH]).load([0i32, t, c]);
        let xo: Tile<f32, { [8, OCH] }> = select(valid_o, xo.reshape(const_shape![8, OCH]), zero_o);

        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { st.set_token(tok); xin.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };

        // After the wait: the partial state.
        let p1 = st.partition(const_shape![1, 1, CH]);
        let mut ssp: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        let mut dotp: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for ci in 0i32..nch {
            let qv: Tile<f32, { [1, CH] }> = qp.load([q, ci]);
            let pv: Tile<f32, { [1, 1, CH] }> = p1.load([partial_slot, t, ci]);
            let pv: Tile<f32, { [1, CH] }> = pv.reshape(const_shape![1, CH]);
            let s2: Tile<f32, { [1] }> = reduce_sum(pv * pv, 1i32);
            let d2: Tile<f32, { [1] }> = reduce_sum(pv * qv, 1i32);
            ssp = ssp + s2;
            dotp = dotp + d2;
        }
        let inv_n8: Tile<f32, { [8] }> = broadcast_scalar(inv_n, const_shape![8]);
        let eps8: Tile<f32, { [8] }> = broadcast_scalar(eps, const_shape![8]);
        let inv: Tile<f32, { [8] }> = rsqrt(ss * inv_n8 + eps8, ftz::Disabled);
        let invp: f32 = inv_rms(ssp, inv_n, eps);
        let scale8: Tile<f32, { [8] }> = broadcast_scalar(scale, const_shape![8]);
        let neg: Tile<f32, { [8] }> = constant(-1.0e30f32, const_shape![8]);
        let logit: Tile<f32, { [8] }> = select(valid, dot * inv * scale8, neg);
        let dotp_s: f32 = tile_to_scalar(dotp.reshape(const_shape![]));
        let lp: f32 = dotp_s * invp * scale;
        let mx8: Tile<f32, { [1] }> = reduce_max(logit, 0i32);
        let mx8_s: f32 = tile_to_scalar(mx8.reshape(const_shape![]));
        let mx_t: Tile<f32, { [] }> = max_tile(scalar_to_tile(mx8_s), scalar_to_tile(lp));
        let mx: f32 = tile_to_scalar(mx_t);
        let mxb: Tile<f32, { [8] }> = broadcast_scalar(mx, const_shape![8]);
        let e: Tile<f32, { [8] }> = exp(logit - mxb);
        let ep_t: Tile<f32, { [] }> = exp(scalar_to_tile(lp - mx));
        let ep: f32 = tile_to_scalar(ep_t);
        let esum: Tile<f32, { [1] }> = reduce_sum(e, 0i32);
        let esum_s: f32 = tile_to_scalar(esum.reshape(const_shape![]));
        let denom: f32 = esum_s + ep;
        let denom8: Tile<f32, { [8] }> = broadcast_scalar(denom, const_shape![8]);
        let coef: Tile<f32, { [8] }> = true_div(e * inv, denom8);
        let coefp: f32 = ep * invp / denom;
        let coef2: Tile<f32, { [8, 1] }> = coef.reshape(const_shape![8, 1]);
        let coefb: Tile<f32, { [8, OCH] }> = coef2.broadcast(const_shape![8, OCH]);
        let coefpb: Tile<f32, { [1, OCH] }> = coefp.broadcast(const_shape![1, OCH]);
        let acc: Tile<f32, { [OCH] }> = reduce_sum(xo * coefb, 0i32);
        let acc: Tile<f32, { [1, OCH] }> = acc.reshape(const_shape![1, OCH]);
        let pv: Tile<f32, { [1, 1, OCH] }> = st.partition(const_shape![1, 1, OCH]).load([partial_slot, t, c]);
        let pv: Tile<f32, { [1, OCH] }> = pv.reshape(const_shape![1, OCH]);
        let y: Tile<f32, { [1, OCH] }> = acc + pv * coefpb;
        let mut op = unsafe { st.partition_full_mut(const_shape![1, 1, OCH]) };
        op.store(y.reshape(const_shape![1, 1, OCH]), [out_slot0 + q, t, c]);
        if do_norm == 1i32 {
            // mix_norm: the weighted RMS norm of the whole mixed row (every
            // chunk recomputed from L2 for its sum of squares) into the f16
            // GEMM input row `xin_row0 + t`.
            let p8o = st_old.partition(const_shape![8, 1, OCH]);
            let p1o = st.partition(const_shape![1, 1, OCH]);
            let mut ssy: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
            for cc in 0i32..9i32 {
                let x2: Tile<f32, { [8, 1, OCH] }> = p8o.load([0i32, t, cc]);
                let x2: Tile<f32, { [8, OCH] }> = select(valid_o, x2.reshape(const_shape![8, OCH]), zero_o);
                let a2: Tile<f32, { [OCH] }> = reduce_sum(x2 * coefb, 0i32);
                let a2: Tile<f32, { [1, OCH] }> = a2.reshape(const_shape![1, OCH]);
                let p2: Tile<f32, { [1, 1, OCH] }> = p1o.load([partial_slot, t, cc]);
                let y2: Tile<f32, { [1, OCH] }> = a2 + p2.reshape(const_shape![1, OCH]) * coefpb;
                let s3: Tile<f32, { [1] }> = reduce_sum(y2 * y2, 1i32);
                ssy = ssy + s3;
            }
            let invy: f32 = inv_rms(ssy, inv_n, norm_eps);
            let w16: Tile<f16, { [OCH] }> = norm_w.partition(const_shape![OCH]).load([c]);
            let wv: Tile<f32, { [OCH] }> = convert_tile(w16);
            let yn: Tile<f32, { [1, OCH] }> =
                y * invy.broadcast(const_shape![1, OCH]) * wv.reshape(const_shape![1, OCH]);
            let y16: Tile<f16, { [1, OCH] }> = convert_tile(yn);
            let mut xp = unsafe { xin.partition_full_mut(const_shape![1, OCH]) };
            xp.store(y16, [xin_row0 + t, c]);
        }
    }

    /// `Inkling2LoopBlockAttentionResidual` / `Inkling2LoopMessageAttentionResidual`:
    /// softmax attention over depth with learned queries. Keys and values are
    /// the unweighted-RMS-normalized states: the block slots selected by
    /// `block_mask` plus the partial state in slot `partial_slot`. Only the
    /// NS slots `slot_blk * NS..` are read (bit i of `block_mask` is slot
    /// `slot_blk * NS + i`; see `engine::depth_slots`): every visit's valid
    /// slots lie in one aligned run of 1, 2 or 4 (blocks 0-3, or the
    /// previous-block slot 7 for messages), and loading all 8 slots and
    /// masking them cost prefill ~2x. Query q writes slot `out_slot0 + q`; the
    /// output is written in OCH-wide chunks, `out_chunks` of them per CTA from
    /// `pid.2 * out_chunks` (decode spreads them over CTAs, each recomputing
    /// the softmax statistics). Grid: (T, NQ, ceil(H / OCH) / out_chunks).
    #[cutile::entry(print_ir = false)]
    unsafe fn depth_attn_ns<const CH: i32, const OCH: i32, const NS: i32>(
        st: &Tensor<f32, { [-1, -1, -1] }>,
        queries: &Tensor<f32, { [-1, -1] }>,
        block_mask: i32,
        slot_blk: i32,
        partial_slot: i32,
        out_slot0: i32,
        nch: i32,
        inv_n: f32,
        eps: f32,
        scale: f32,
        out_chunks: i32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { st.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let q: i32 = pid.1;
        let p8 = st.partition(const_shape![NS, 1, CH]);
        let p1 = st.partition(const_shape![1, 1, CH]);
        let qp = queries.partition(const_shape![1, CH]);

        let lane: Tile<i32, { [NS] }> = iota(const_shape![NS]);
        let mask_t: Tile<i32, { [NS] }> = broadcast_scalar(block_mask, const_shape![NS]);
        let one_i: Tile<i32, { [NS] }> = constant(1i32, const_shape![NS]);
        let bits: Tile<i32, { [NS] }> = andi(shri(mask_t, lane), one_i);
        let valid: Tile<bool, { [NS] }> = eq_tile(bits, one_i);
        let valid2: Tile<bool, { [NS, 1] }> = valid.reshape(const_shape![NS, 1]);
        let valid_b: Tile<bool, { [NS, CH] }> = valid2.broadcast(const_shape![NS, CH]);
        let zero_x: Tile<f32, { [NS, CH] }> = constant(0.0f32, const_shape![NS, CH]);

        let mut ss: Tile<f32, { [NS] }> = constant(0.0f32, const_shape![NS]);
        let mut dot: Tile<f32, { [NS] }> = constant(0.0f32, const_shape![NS]);
        let mut ssp: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        let mut dotp: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for c in 0i32..nch {
            let xb: Tile<f32, { [NS, 1, CH] }> = p8.load([slot_blk, t, c]);
            let xb: Tile<f32, { [NS, CH] }> = xb.reshape(const_shape![NS, CH]);
            let x: Tile<f32, { [NS, CH] }> = select(valid_b, xb, zero_x);
            let qv: Tile<f32, { [1, CH] }> = qp.load([q, c]);
            let qb: Tile<f32, { [NS, CH] }> = qv.broadcast(const_shape![NS, CH]);
            let s1: Tile<f32, { [NS] }> = reduce_sum(x * x, 1i32);
            let d1: Tile<f32, { [NS] }> = reduce_sum(x * qb, 1i32);
            ss = ss + s1;
            dot = dot + d1;
            let pv: Tile<f32, { [1, 1, CH] }> = p1.load([partial_slot, t, c]);
            let pv: Tile<f32, { [1, CH] }> = pv.reshape(const_shape![1, CH]);
            let s2: Tile<f32, { [1] }> = reduce_sum(pv * pv, 1i32);
            let d2: Tile<f32, { [1] }> = reduce_sum(pv * qv, 1i32);
            ssp = ssp + s2;
            dotp = dotp + d2;
        }
        let inv_n8: Tile<f32, { [NS] }> = broadcast_scalar(inv_n, const_shape![NS]);
        let eps8: Tile<f32, { [NS] }> = broadcast_scalar(eps, const_shape![NS]);
        let inv: Tile<f32, { [NS] }> = rsqrt(ss * inv_n8 + eps8, ftz::Disabled);
        let invp: f32 = inv_rms(ssp, inv_n, eps);
        let scale8: Tile<f32, { [NS] }> = broadcast_scalar(scale, const_shape![NS]);
        let neg: Tile<f32, { [NS] }> = constant(-1.0e30f32, const_shape![NS]);
        let logit: Tile<f32, { [NS] }> = select(valid, dot * inv * scale8, neg);
        let dotp_s: f32 = tile_to_scalar(dotp.reshape(const_shape![]));
        let lp: f32 = dotp_s * invp * scale;
        let mx8: Tile<f32, { [1] }> = reduce_max(logit, 0i32);
        let mx8_s: f32 = tile_to_scalar(mx8.reshape(const_shape![]));
        let mx_t: Tile<f32, { [] }> = max_tile(scalar_to_tile(mx8_s), scalar_to_tile(lp));
        let mx: f32 = tile_to_scalar(mx_t);
        let mxb: Tile<f32, { [NS] }> = broadcast_scalar(mx, const_shape![NS]);
        let e: Tile<f32, { [NS] }> = exp(logit - mxb);
        let ep_t: Tile<f32, { [] }> = exp(scalar_to_tile(lp - mx));
        let ep: f32 = tile_to_scalar(ep_t);
        let esum: Tile<f32, { [1] }> = reduce_sum(e, 0i32);
        let esum_s: f32 = tile_to_scalar(esum.reshape(const_shape![]));
        let denom: f32 = esum_s + ep;
        let denom8: Tile<f32, { [NS] }> = broadcast_scalar(denom, const_shape![NS]);
        let coef: Tile<f32, { [NS] }> = true_div(e * inv, denom8);
        let coefp: f32 = ep * invp / denom;
        let coef2: Tile<f32, { [NS, 1] }> = coef.reshape(const_shape![NS, 1]);
        let coefb: Tile<f32, { [NS, OCH] }> = coef2.broadcast(const_shape![NS, OCH]);
        let coefpb: Tile<f32, { [1, OCH] }> = coefp.broadcast(const_shape![1, OCH]);
        let valid_o: Tile<bool, { [NS, OCH] }> = valid2.broadcast(const_shape![NS, OCH]);
        let zero_o: Tile<f32, { [NS, OCH] }> = constant(0.0f32, const_shape![NS, OCH]);
        let p8o = st.partition(const_shape![NS, 1, OCH]);
        let p1o = st.partition(const_shape![1, 1, OCH]);

        let mut op = unsafe { st.partition_full_mut(const_shape![1, 1, OCH]) };
        let c0: i32 = pid.2 * out_chunks;
        for c in c0..(c0 + out_chunks) {
            let xb: Tile<f32, { [NS, 1, OCH] }> = p8o.load([slot_blk, t, c]);
            let xb: Tile<f32, { [NS, OCH] }> = xb.reshape(const_shape![NS, OCH]);
            let x: Tile<f32, { [NS, OCH] }> = select(valid_o, xb, zero_o);
            let acc: Tile<f32, { [OCH] }> = reduce_sum(x * coefb, 0i32);
            let acc: Tile<f32, { [1, OCH] }> = acc.reshape(const_shape![1, OCH]);
            let pv: Tile<f32, { [1, 1, OCH] }> = p1o.load([partial_slot, t, c]);
            let pv: Tile<f32, { [1, OCH] }> = pv.reshape(const_shape![1, OCH]);
            let y: Tile<f32, { [1, OCH] }> = acc + pv * coefpb;
            op.store(y.reshape(const_shape![1, 1, OCH]), [out_slot0 + q, t, c]);
        }
    }

    /// `Inkling2LoopRMSNorm` (weighted) from f32 rows to an f16 GEMM input.
    /// The sum of squares runs over CH-wide chunks; the output is written in
    /// OCH-wide chunks, `out_chunks` per CTA from `pid.1 * out_chunks`.
    /// Grid: (T, ceil(H / OCH) / out_chunks).
    #[cutile::entry(print_ir = false)]
    unsafe fn rms_norm_f16out<const CH: i32, const OCH: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        src: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f16, { [-1] }>,
        src_row0: f32,
        out_row0: i32,
        nch: i32,
        inv_n: f32,
        eps: f32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); src.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        // f32 so lengths don't each JIT their own copy (see `engine::hint_free`).
        let src_row0: i32 = convert_scalar(src_row0);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let sp = src.partition(const_shape![1, CH]);
        let mut ss: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for c in 0i32..nch {
            let x: Tile<f32, { [1, CH] }> = sp.load([src_row0 + t, c]);
            let s: Tile<f32, { [1] }> = reduce_sum(x * x, 1i32);
            ss = ss + s;
        }
        let inv: f32 = inv_rms(ss, inv_n, eps);
        let invb: Tile<f32, { [1, OCH] }> = inv.broadcast(const_shape![1, OCH]);
        let spo = src.partition(const_shape![1, OCH]);
        let wp = w.partition(const_shape![OCH]);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, OCH]) };
        let c: i32 = pid.1;
        let x: Tile<f32, { [1, OCH] }> = spo.load([src_row0 + t, c]);
        let w16: Tile<f16, { [OCH] }> = wp.load([c]);
        let wv: Tile<f32, { [OCH] }> = convert_tile(w16);
        let wv: Tile<f32, { [1, OCH] }> = wv.reshape(const_shape![1, OCH]);
        let y: Tile<f32, { [1, OCH] }> = x * invb * wv;
        let y16: Tile<f16, { [1, OCH] }> = convert_tile(y);
        op.store(y16, [out_row0 + t, c]);
    }

    /// First half of `Inkling2LoopMessageGate`: `cat(rms(h), rms(message))`
    /// as the f16 input of the rank-64 down projection GEMM (chunks of at least
    /// `TOKEN_BLOCK` tokens; shorter ones use `msg_gate_down_rows`). Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn msg_gate_prep<const CH: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        src: &Tensor<f32, { [-1, -1] }>,
        h_row0: i32,
        m_row0: i32,
        nch: i32,
        inv_n: f32,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let sp = src.partition(const_shape![1, CH]);
        let mut ssh: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        let mut ssm: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for c in 0i32..nch {
            let h: Tile<f32, { [1, CH] }> = sp.load([h_row0 + t, c]);
            let m: Tile<f32, { [1, CH] }> = sp.load([m_row0 + t, c]);
            let s1: Tile<f32, { [1] }> = reduce_sum(h * h, 1i32);
            let s2: Tile<f32, { [1] }> = reduce_sum(m * m, 1i32);
            ssh = ssh + s1;
            ssm = ssm + s2;
        }
        let invh: f32 = inv_rms(ssh, inv_n, eps);
        let invm: f32 = inv_rms(ssm, inv_n, eps);
        let invhb: Tile<f32, { [1, CH] }> = invh.broadcast(const_shape![1, CH]);
        let invmb: Tile<f32, { [1, CH] }> = invm.broadcast(const_shape![1, CH]);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, CH]) };
        for c in 0i32..nch {
            let h: Tile<f32, { [1, CH] }> = sp.load([h_row0 + t, c]);
            let m: Tile<f32, { [1, CH] }> = sp.load([m_row0 + t, c]);
            let h16: Tile<f16, { [1, CH] }> = convert_tile(h * invhb);
            let m16: Tile<f16, { [1, CH] }> = convert_tile(m * invmb);
            op.store(h16, [t, c]);
            op.store(m16, [t, nch + c]);
        }
    }

    /// `x ~= hi + lo` as two f16 tiles (about 22 significant bits).
    fn split_f16<const M: i32, const N: i32>(
        x: Tile<f32, { [M, N] }>,
    ) -> (Tile<f16, { [M, N] }>, Tile<f16, { [M, N] }>) {
        let hi: Tile<f16, { [M, N] }> = convert_tile(x);
        let hf: Tile<f32, { [M, N] }> = convert_tile(hi);
        let lo: Tile<f16, { [M, N] }> = convert_tile(x - hf);
        (hi, lo)
    }

    /// Near-f32 `a @ b` on the f16 tensor cores: both operands split into
    /// f16 hi + lo parts, three products (lo * lo dropped).
    fn mma_split3<const M: i32, const N: i32, const K: i32>(
        a: Tile<f32, { [M, K] }>,
        b: Tile<f32, { [K, N] }>,
    ) -> Tile<f32, { [M, N] }> {
        let (ah, al): (Tile<f16, { [M, K] }>, Tile<f16, { [M, K] }>) = split_f16::<M, K>(a);
        let (bh, bl): (Tile<f16, { [K, N] }>, Tile<f16, { [K, N] }>) = split_f16::<K, N>(b);
        let zero: Tile<f32, { [M, N] }> = constant(0.0f32, const_shape![M, N]);
        let acc: Tile<f32, { [M, N] }> = mma(al, bh, zero);
        let acc: Tile<f32, { [M, N] }> = mma(ah, bl, acc);
        mma(ah, bh, acc)
    }

    /// Second half of `Inkling2LoopMessageGate`:
    /// `(1 - tanh(Wf g)) * h + tanh(Wg g) * message` for BT tokens at a time
    /// (the rank-64 products as f16 hi + lo `mma`s, `mma_split3`'s products),
    /// NSUB token blocks per CTA so each CTA loads and splits its weights
    /// once; blocks past `t_len` are skipped. Slots index the
    /// `[slots, t_max, H]` view. Grid: (ceil(T / (BT * NSUB)), nch).
    #[cutile::entry(print_ir = false)]
    unsafe fn msg_gate_apply<const BT: i32, const NSUB: i32>(
        st: &Tensor<f32, { [-1, -1, -1] }>,
        g: &Tensor<f32, { [-1, -1] }>,
        wf: &Tensor<f32, { [-1, -1] }>,
        wg: &Tensor<f32, { [-1, -1] }>,
        h_slot: i32,
        m_slot: i32,
        out_slot: i32,
        t_len: f32,
    ) {
        let t_len: i32 = convert_scalar(t_len);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c: i32 = pid.1;
        // The weights are split into f16 hi + lo once per CTA and reused for
        // NSUB token blocks.
        let wft: Tile<f32, { [256, 64] }> = wf.partition(const_shape![256, 64]).load([c, 0i32]);
        let wgt: Tile<f32, { [256, 64] }> = wg.partition(const_shape![256, 64]).load([c, 0i32]);
        let (fh, fl): (Tile<f16, { [256, 64] }>, Tile<f16, { [256, 64] }>) = split_f16::<256, 64>(wft);
        let (gh, gl): (Tile<f16, { [256, 64] }>, Tile<f16, { [256, 64] }>) = split_f16::<256, 64>(wgt);
        let (fh, fl): (Tile<f16, { [64, 256] }>, Tile<f16, { [64, 256] }>) = (fh.transpose(), fl.transpose());
        let (gh, gl): (Tile<f16, { [64, 256] }>, Tile<f16, { [64, 256] }>) = (gh.transpose(), gl.transpose());
        let zero: Tile<f32, { [BT, 256] }> = constant(0.0f32, const_shape![BT, 256]);
        let one: Tile<f32, { [BT, 256] }> = constant(1.0f32, const_shape![BT, 256]);
        let sp = st.partition(const_shape![1, BT, 256]);
        let mut op = unsafe { st.partition_full_mut(const_shape![1, BT, 256]) };
        for j in 0i32..NSUB {
            let tb: i32 = pid.0 * NSUB + j;
            if tb * BT < t_len {
                let gv: Tile<f32, { [BT, 64] }> = g.partition(const_shape![BT, 64]).load([tb, 0i32]);
                let (ah, al): (Tile<f16, { [BT, 64] }>, Tile<f16, { [BT, 64] }>) = split_f16::<BT, 64>(gv);
                // Same products and order as `mma_split3`.
                let f: Tile<f32, { [BT, 256] }> = mma(al, fh, zero);
                let f: Tile<f32, { [BT, 256] }> = mma(ah, fl, f);
                let f: Tile<f32, { [BT, 256] }> = tanh(mma(ah, fh, f));
                let gn: Tile<f32, { [BT, 256] }> = mma(al, gh, zero);
                let gn: Tile<f32, { [BT, 256] }> = mma(ah, gl, gn);
                let gn: Tile<f32, { [BT, 256] }> = tanh(mma(ah, gh, gn));
                let h: Tile<f32, { [1, BT, 256] }> = sp.load([h_slot, tb, c]);
                let m: Tile<f32, { [1, BT, 256] }> = sp.load([m_slot, tb, c]);
                let h: Tile<f32, { [BT, 256] }> = h.reshape(const_shape![BT, 256]);
                let m: Tile<f32, { [BT, 256] }> = m.reshape(const_shape![BT, 256]);
                let y: Tile<f32, { [BT, 256] }> = (one - f) * h + gn * m;
                op.store(y.reshape(const_shape![1, BT, 256]), [out_slot, tb, c]);
            }
        }
    }

    /// Decode form of `msg_gate_prep` + the rank-64 down projection, fused:
    /// `g[t, r] = down[r] . cat(rms(h), rms(message))` for RB rank rows per
    /// CTA, f32 activations against the f16 weights. `down` is
    /// `[64, 2 * half]` (each half zero-padded), read in KC-wide chunks;
    /// `nch = ceil(H / KC)`. Grid: (T, 64 / RB).
    #[cutile::entry(print_ir = false)]
    unsafe fn msg_gate_down_rows<const RB: i32, const KC: i32>(
        g: &Tensor<f32, { [-1, -1] }>,
        src: &Tensor<f32, { [-1, -1] }>,
        down: &Tensor<f16, { [-1, -1] }>,
        h_row0: i32,
        m_row0: i32,
        nch: i32,
        half_chunks: i32,
        inv_n: f32,
        eps: f32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { g.set_token(tok); src.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let sp = src.partition(const_shape![1, KC]);
        let dp = down.partition(const_shape![RB, KC]);
        // One pass: the norms scale the two dot products afterwards, so the
        // activations are read once (with the sums of squares alongside).
        let mut ssh: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        let mut ssm: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        let mut acch: Tile<f32, { [RB, KC] }> = constant(0.0f32, const_shape![RB, KC]);
        let mut accm: Tile<f32, { [RB, KC] }> = constant(0.0f32, const_shape![RB, KC]);
        for c in 0i32..nch {
            let h: Tile<f32, { [1, KC] }> = sp.load([h_row0 + t, c]);
            let m: Tile<f32, { [1, KC] }> = sp.load([m_row0 + t, c]);
            let dh16: Tile<f16, { [RB, KC] }> = dp.load([pid.1, c]);
            let dm16: Tile<f16, { [RB, KC] }> = dp.load([pid.1, half_chunks + c]);
            let s1: Tile<f32, { [1] }> = reduce_sum(h * h, 1i32);
            let s2: Tile<f32, { [1] }> = reduce_sum(m * m, 1i32);
            ssh = ssh + s1;
            ssm = ssm + s2;
            let dh: Tile<f32, { [RB, KC] }> = convert_tile(dh16);
            let dm: Tile<f32, { [RB, KC] }> = convert_tile(dm16);
            acch = acch + dh * h.broadcast(const_shape![RB, KC]);
            accm = accm + dm * m.broadcast(const_shape![RB, KC]);
        }
        let invh: f32 = inv_rms(ssh, inv_n, eps);
        let invm: f32 = inv_rms(ssm, inv_n, eps);
        let yh: Tile<f32, { [RB] }> = reduce_sum(acch, 1i32);
        let ym: Tile<f32, { [RB] }> = reduce_sum(accm, 1i32);
        let y: Tile<f32, { [RB] }> =
            yh * invh.broadcast(const_shape![RB]) + ym * invm.broadcast(const_shape![RB]);
        let mut op = unsafe { g.partition_full_mut(const_shape![1, RB]) };
        op.store(y.reshape(const_shape![1, RB]), [t, pid.1]);
    }

    /// Decode form of `msg_gate_apply`: one token per CTA row and CW channels
    /// per CTA (enough CTAs to stream the f32 gate weights), CUDA-core f32.
    /// Grid: (T, H / CW).
    #[cutile::entry(print_ir = false)]
    unsafe fn msg_gate_apply_rows<const CW: i32>(
        st: &Tensor<f32, { [-1, -1] }>,
        g: &Tensor<f32, { [-1, -1] }>,
        wf: &Tensor<f32, { [-1, -1] }>,
        wg: &Tensor<f32, { [-1, -1] }>,
        h_row0: i32,
        m_row0: i32,
        out_row0: i32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { st.set_token(tok); g.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1;
        let gv: Tile<f32, { [1, 64] }> = g.partition(const_shape![1, 64]).load([t, 0i32]);
        let gb: Tile<f32, { [CW, 64] }> = gv.broadcast(const_shape![CW, 64]);
        let wft: Tile<f32, { [CW, 64] }> = wf.partition(const_shape![CW, 64]).load([c, 0i32]);
        let wgt: Tile<f32, { [CW, 64] }> = wg.partition(const_shape![CW, 64]).load([c, 0i32]);
        let f: Tile<f32, { [CW] }> = tanh(reduce_sum(wft * gb, 1i32));
        let gn: Tile<f32, { [CW] }> = tanh(reduce_sum(wgt * gb, 1i32));
        let sp = st.partition(const_shape![1, CW]);
        let h: Tile<f32, { [1, CW] }> = sp.load([h_row0 + t, c]);
        let m: Tile<f32, { [1, CW] }> = sp.load([m_row0 + t, c]);
        let h: Tile<f32, { [CW] }> = h.reshape(const_shape![CW]);
        let m: Tile<f32, { [CW] }> = m.reshape(const_shape![CW]);
        let one: Tile<f32, { [CW] }> = constant(1.0f32, const_shape![CW]);
        let y: Tile<f32, { [CW] }> = (one - f) * h + gn * m;
        let mut op = unsafe { st.partition_full_mut(const_shape![1, CW]) };
        op.store(y.reshape(const_shape![1, CW]), [out_row0 + t, c]);
    }

    /// `msg_gate_apply_rows` for RT tokens per CTA (verify): the CTA's gate
    /// weights load once for all of them instead of once per token.
    /// Grid: (ceil(T / RT), H / CW).
    #[cutile::entry(print_ir = false)]
    unsafe fn msg_gate_apply_rows_n<const CW: i32, const RT: i32>(
        st: &Tensor<f32, { [-1, -1] }>,
        g: &Tensor<f32, { [-1, -1] }>,
        wf: &Tensor<f32, { [-1, -1] }>,
        wg: &Tensor<f32, { [-1, -1] }>,
        h_row0: i32,
        m_row0: i32,
        out_row0: i32,
        t_len: i32,
    ) {
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { st.set_token(tok); g.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c: i32 = pid.1;
        let wft: Tile<f32, { [CW, 64] }> = wf.partition(const_shape![CW, 64]).load([c, 0i32]);
        let wgt: Tile<f32, { [CW, 64] }> = wg.partition(const_shape![CW, 64]).load([c, 0i32]);
        let gp = g.partition(const_shape![1, 64]);
        let sp = st.partition(const_shape![1, CW]);
        let mut op = unsafe { st.partition_full_mut(const_shape![1, CW]) };
        for r in 0i32..RT {
            let t: i32 = pid.0 * RT + r;
            if t < t_len {
                let gv: Tile<f32, { [1, 64] }> = gp.load([t, 0i32]);
                let gb: Tile<f32, { [CW, 64] }> = gv.broadcast(const_shape![CW, 64]);
                let f: Tile<f32, { [CW] }> = tanh(reduce_sum(wft * gb, 1i32));
                let gn: Tile<f32, { [CW] }> = tanh(reduce_sum(wgt * gb, 1i32));
                let h: Tile<f32, { [1, CW] }> = sp.load([h_row0 + t, c]);
                let m: Tile<f32, { [1, CW] }> = sp.load([m_row0 + t, c]);
                let h: Tile<f32, { [CW] }> = h.reshape(const_shape![CW]);
                let m: Tile<f32, { [CW] }> = m.reshape(const_shape![CW]);
                let one: Tile<f32, { [CW] }> = constant(1.0f32, const_shape![CW]);
                let y: Tile<f32, { [CW] }> = (one - f) * h + gn * m;
                op.store(y.reshape(const_shape![1, CW]), [out_row0 + t, c]);
            }
        }
    }

    /// `Inkling2LoopQueryProjection` post-processing: per-head learned scale,
    /// L2 clip, and (global layers) `Inkling2LoopLogScale`. Grid: (T, heads).
    #[cutile::entry(print_ir = false)]
    unsafe fn q_post(
        out: &Tensor<f16, { [-1, -1, -1] }>,
        qs: &Tensor<f32, { [-1, -1] }>,
        scale: &Tensor<f16, { [-1, -1] }>,
        pos: &Tensor<i32, { [-1] }>,
        log_scale: i32,
        thr: f32,
        alpha: f32,
        inv_n_floor: f32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); qs.set_token(tok); pos.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let h: i32 = pid.1;
        let x: Tile<f32, { [1, 128] }> = qs.partition(const_shape![1, 128]).load([t, h]);
        let s16: Tile<f16, { [1, 128] }> = scale.partition(const_shape![1, 128]).load([h, 0i32]);
        let s: Tile<f32, { [1, 128] }> = convert_tile(s16);
        let y: Tile<f32, { [1, 128] }> = x * s;
        let ss: Tile<f32, { [1] }> = reduce_sum(y * y, 1i32);
        let ss: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let mut f: f32 = l2_clip_factor(ss, thr);
        if log_scale == 1i32 {
            f = f * log_scale_factor(load_pos(pos) + t, alpha, inv_n_floor);
        }
        let fb: Tile<f32, { [1, 128] }> = f.broadcast(const_shape![1, 128]);
        let y16: Tile<f16, { [1, 128] }> = convert_tile(y * fb);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 1, 128]) };
        op.store(y16.reshape(const_shape![1, 1, 128]), [t, h, 0i32]);
    }

    /// `q_post` for BT tokens of one head per CTA (prefill chunks; the
    /// one-token CTAs ran at ~120 GB/s). Same per-row arithmetic.
    /// Grid: (ceil(T / BT), heads).
    #[cutile::entry(print_ir = false)]
    unsafe fn q_post_tb<const BT: i32>(
        out: &Tensor<f16, { [-1, -1, -1] }>,
        qs: &Tensor<f32, { [-1, -1] }>,
        scale: &Tensor<f16, { [-1, -1] }>,
        pos: &Tensor<i32, { [-1] }>,
        log_scale: i32,
        thr: f32,
        alpha: f32,
        inv_n_floor: f32,
    ) {
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); qs.set_token(tok); pos.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tb: i32 = pid.0;
        let h: i32 = pid.1;
        let x: Tile<f32, { [BT, 128] }> = qs.partition(const_shape![BT, 128]).load([tb, h]);
        let s16: Tile<f16, { [1, 128] }> = scale.partition(const_shape![1, 128]).load([h, 0i32]);
        let s: Tile<f32, { [1, 128] }> = convert_tile(s16);
        let y: Tile<f32, { [BT, 128] }> = x * s.broadcast(const_shape![BT, 128]);
        let ss: Tile<f32, { [BT] }> = reduce_sum(y * y, 1i32);
        let ss: Tile<f32, { [BT, 1] }> = ss.reshape(const_shape![BT, 1]);
        let nrm: Tile<f32, { [BT, 1] }> = sqrt(ss, rounding::NearestEven, ftz::Disabled);
        let one_t: Tile<f32, { [BT, 1] }> = constant(1.0f32, const_shape![BT, 1]);
        let eps_t: Tile<f32, { [BT, 1] }> = constant(1.0e-6f32, const_shape![BT, 1]);
        // `l2_clip_factor` per row (`thr / (norm + 1e-6)` with an IEEE divide).
        let thr_t: Tile<f32, { [BT, 1] }> = broadcast_scalar(thr, const_shape![BT, 1]);
        let mut f: Tile<f32, { [BT, 1] }> = min_tile(one_t, thr_t / (nrm + eps_t));
        if log_scale == 1i32 {
            let rows: Tile<i32, { [BT] }> = iota(const_shape![BT]);
            let base: Tile<i32, { [BT] }> = broadcast_scalar(load_pos(pos) + tb * BT + 1i32, const_shape![BT]);
            let p1: Tile<f32, { [BT] }> = convert_tile(rows + base);
            let p1: Tile<f32, { [BT, 1] }> = p1.reshape(const_shape![BT, 1]);
            let inf_t: Tile<f32, { [BT, 1] }> = broadcast_scalar(inv_n_floor, const_shape![BT, 1]);
            let al_t: Tile<f32, { [BT, 1] }> = broadcast_scalar(alpha, const_shape![BT, 1]);
            f = f * (one_t + al_t * log(max_tile(p1 * inf_t, one_t)));
        }
        let y16: Tile<f16, { [BT, 128] }> = convert_tile(y * f.broadcast(const_shape![BT, 128]));
        let mut op = unsafe { out.partition_full_mut(const_shape![BT, 1, 128]) };
        op.store(y16.reshape(const_shape![BT, 1, 128]), [tb, h, 0i32]);
    }

    /// `Inkling2LoopRelativePositionBias` up to the gather: per-head relative
    /// states (scale, L2 clip, optional log scale) times the profile bank
    /// `proj[d_rel, rel_extent]`, i.e. the bias for every backward distance,
    /// for BT tokens of one head at a time (`mma` over d_rel = 16).
    /// Grid: (ceil(T / BT), heads). `rel_chunk0` is the column offset of the
    /// relative states in `qs` divided by 16.
    #[cutile::entry(print_ir = false)]
    unsafe fn rel_table<const BT: i32>(
        out: &Tensor<f32, { [-1, -1, -1] }>,
        qs: &Tensor<f32, { [-1, -1] }>,
        scale: &Tensor<f16, { [-1, -1] }>,
        proj: &Tensor<f16, { [-1, -1] }>,
        rel_chunk0: i32,
        pos: &Tensor<i32, { [-1] }>,
        log_scale: i32,
        thr: f32,
        alpha: f32,
        inv_n_floor: f32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); qs.set_token(tok); pos.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tb: i32 = pid.0;
        let h: i32 = pid.1;
        let x: Tile<f32, { [BT, 16] }> = qs.partition(const_shape![BT, 16]).load([tb, rel_chunk0 + h]);
        let s16: Tile<f16, { [1, 16] }> = scale.partition(const_shape![1, 16]).load([h, 0i32]);
        let s: Tile<f32, { [1, 16] }> = convert_tile(s16);
        let y: Tile<f32, { [BT, 16] }> = x * s.broadcast(const_shape![BT, 16]);
        let ss: Tile<f32, { [BT] }> = reduce_sum(y * y, 1i32);
        let ss: Tile<f32, { [BT, 1] }> = ss.reshape(const_shape![BT, 1]);
        let nrm: Tile<f32, { [BT, 1] }> = sqrt(ss, rounding::NearestEven, ftz::Disabled);
        let thr_t: Tile<f32, { [BT, 1] }> = broadcast_scalar(thr, const_shape![BT, 1]);
        let eps_t: Tile<f32, { [BT, 1] }> = constant(1.0e-6f32, const_shape![BT, 1]);
        let one_t: Tile<f32, { [BT, 1] }> = constant(1.0f32, const_shape![BT, 1]);
        let mut f: Tile<f32, { [BT, 1] }> = min_tile(one_t, true_div(thr_t, nrm + eps_t));
        if log_scale == 1i32 {
            // 1 + alpha * log(max((pos + 1) / n_floor, 1)) per row.
            let rows: Tile<i32, { [BT] }> = iota(const_shape![BT]);
            let base: Tile<i32, { [BT] }> = broadcast_scalar(load_pos(pos) + tb * BT + 1i32, const_shape![BT]);
            let p1: Tile<f32, { [BT] }> = convert_tile(rows + base);
            let p1: Tile<f32, { [BT, 1] }> = p1.reshape(const_shape![BT, 1]);
            let inf_t: Tile<f32, { [BT, 1] }> = broadcast_scalar(inv_n_floor, const_shape![BT, 1]);
            let al_t: Tile<f32, { [BT, 1] }> = broadcast_scalar(alpha, const_shape![BT, 1]);
            let ls: Tile<f32, { [BT, 1] }> = one_t + al_t * log(max_tile(p1 * inf_t, one_t));
            f = f * ls;
        }
        let y: Tile<f32, { [BT, 16] }> = y * f.broadcast(const_shape![BT, 16]);
        let pr16: Tile<f16, { [16, 1024] }> =
            proj.partition(const_shape![16, 1024]).load([0i32, 0i32]);
        // proj is exact in f16, so only the states need a hi + lo split.
        let (yh, yl): (Tile<f16, { [BT, 16] }>, Tile<f16, { [BT, 16] }>) = split_f16::<BT, 16>(y);
        let zero: Tile<f32, { [BT, 1024] }> = constant(0.0f32, const_shape![BT, 1024]);
        let bias: Tile<f32, { [BT, 1024] }> = mma(yl, pr16, zero);
        let bias: Tile<f32, { [BT, 1024] }> = mma(yh, pr16, bias);
        let mut op = unsafe { out.partition_full_mut(const_shape![BT, 1, 1024]) };
        op.store(bias.reshape(const_shape![BT, 1, 1024]), [tb, h, 0i32]);
    }

    /// Key/value branch of `Inkling2LoopKeyValueProjection` after the linear:
    /// causal short convolution over the sequence (static
    /// `Inkling2LoopShortConvolution`, or `Inkling2LoopDynamicShortConvolution`
    /// when `dynamic == 1`), the residual and output scale, then L2 clip
    /// (keys) or unweighted RMSNorm (values), written to the KV cache.
    ///
    /// `src` rows `src_row0 + t` hold the linear output in columns
    /// `[0, 1024)` and, for dynamic convs, the per-token taps in columns
    /// `[1024, 1056)`. `state` holds the previous 3 linear outputs; `wl` is the
    /// static weight in lag-major layout (`wl[lag, ch]`, lag 0 = current token).
    /// Position p is stored at cache row `p % ring` (sliding layers keep a
    /// ring; global layers pass a `ring` past any position). With `q8 == 1`
    /// the row goes to the int8 cache `cache8` instead: per 64-channel group,
    /// an f16 scale `d = f16(amax / 127)` in `scale8[h, row, group]` and codes
    /// `round(x / d)` (half away from zero, clamped to 127), rounded exactly
    /// (`kv_int8_rounding_matches_exact_host`). Grid: (T, kv_heads).
    #[cutile::entry(print_ir = false)]
    unsafe fn kv_conv_cache(
        cache: &Tensor<f16, { [-1, -1, -1] }>,
        src: &Tensor<f32, { [-1, -1] }>,
        state: &Tensor<f32, { [-1, -1] }>,
        wl: &Tensor<f32, { [-1, -1] }>,
        src_row0: i32,
        dynamic: i32,
        dyn_chunk0: i32,
        inv_div: f32,
        is_key: i32,
        thr: f32,
        eps: f32,
        pos: &Tensor<i32, { [-1] }>,
        new_state: &Tensor<f32, { [-1, -1] }>,
        t_len: f32,
        ring: i32,
        cache8: &Tensor<i8, { [-1, -1, -1] }>,
        scale8: &Tensor<f16, { [-1, -1, -1] }>,
        q8: i32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { cache.set_token(tok); src.set_token(tok); state.set_token(tok); pos.set_token(tok); new_state.set_token(tok); cache8.set_token(tok); scale8.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        // f32 so lengths don't each JIT their own copy (see `engine::hint_free`).
        let t_len: i32 = convert_scalar(t_len);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let h: i32 = pid.1;
        let sp = src.partition(const_shape![1, 128]);
        let stp = state.partition(const_shape![1, 128]);
        let wp = wl.partition(const_shape![1, 128]);
        let x0: Tile<f32, { [1, 128] }> = sp.load([src_row0 + t, h]);
        let mut d4: Tile<f32, { [4] }> = constant(0.0f32, const_shape![4]);
        if dynamic == 1i32 {
            let d: Tile<f32, { [1, 4] }> = src
                .partition(const_shape![1, 4])
                .load([src_row0 + t, dyn_chunk0 + h]);
            d4 = d.reshape(const_shape![4]);
        }
        let lane4: Tile<i32, { [4] }> = iota(const_shape![4]);
        let zero4: Tile<f32, { [4] }> = constant(0.0f32, const_shape![4]);
        let mut acc: Tile<f32, { [1, 128] }> = constant(0.0f32, const_shape![1, 128]);
        for lag in 0i32..4i32 {
            let row: i32 = t - lag;
            let mut xr: Tile<f32, { [1, 128] }> = constant(0.0f32, const_shape![1, 128]);
            if row >= 0i32 {
                xr = sp.load([src_row0 + row, h]);
            } else {
                xr = stp.load([3i32 + row, h]);
            }
            let wv: Tile<f32, { [1, 128] }> = wp.load([lag, h]);
            let lag_t: Tile<i32, { [4] }> = broadcast_scalar(lag, const_shape![4]);
            let pick: Tile<bool, { [4] }> = eq_tile(lane4, lag_t);
            let dl: Tile<f32, { [1] }> = reduce_sum(select(pick, d4, zero4), 0i32);
            let dl: f32 = tile_to_scalar(dl.reshape(const_shape![]));
            let dlb: Tile<f32, { [1, 128] }> = dl.broadcast(const_shape![1, 128]);
            acc = acc + (wv + dlb) * xr;
        }
        let divb: Tile<f32, { [1, 128] }> = inv_div.broadcast(const_shape![1, 128]);
        let y: Tile<f32, { [1, 128] }> = (acc + x0) * divb;
        let ss: Tile<f32, { [1] }> = reduce_sum(y * y, 1i32);
        let ss: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let mut f: f32 = 1.0f32;
        if is_key == 1i32 {
            f = l2_clip_factor(ss, thr);
        } else {
            let ssv: Tile<f32, { [1] }> = scalar_to_tile(ss).reshape(const_shape![1]);
            f = inv_rms(ssv, 1.0f32 / 128.0f32, eps);
        }
        let fb: Tile<f32, { [1, 128] }> = f.broadcast(const_shape![1, 128]);
        let yo: Tile<f32, { [1, 128] }> = y * fb;
        let pos0: i32 = load_pos(pos);
        let row: i32 = (pos0 + t) % ring;
        if q8 == 1i32 {
            // Exact: d = f16(amax / 127) with IEEE division (`true_div` is
            // an approximate divide), codes round(|y| / d) half away from
            // zero and clamped to 127 (an f16-subnormal d can put amax / d
            // past 127.5, and an out-of-range ftoi corrupted the whole row).
            // The f32 quotient can land on a k + 0.5 tie or an integer it
            // is not on, so the rounded code r is checked against
            // (r -+ 0.5) * d, which is exact in f32 (9 x 11 bits).
            let y3: Tile<f32, { [1, 2, 64] }> = yo.reshape(const_shape![1, 2, 64]);
            let ay: Tile<f32, { [1, 2, 64] }> = absf(y3);
            let amax: Tile<f32, { [1, 2] }> = reduce_max(ay, 2i32);
            let c127: Tile<f32, { [1, 2] }> = constant(127.0f32, const_shape![1, 2]);
            let d16: Tile<f16, { [1, 2] }> = convert_tile(amax / c127);
            let d: Tile<f32, { [1, 2] }> = convert_tile(d16);
            let zero2: Tile<f32, { [1, 2] }> = constant(0.0f32, const_shape![1, 2]);
            let one2: Tile<f32, { [1, 2] }> = constant(1.0f32, const_shape![1, 2]);
            let d_safe: Tile<f32, { [1, 2] }> = select(gt_tile(d, zero2), d, one2);
            let db: Tile<f32, { [1, 2, 64] }> = d_safe.reshape(const_shape![1, 2, 1]).broadcast(const_shape![1, 2, 64]);
            let ax: Tile<f32, { [1, 2, 64] }> = ay / db;
            let zero3: Tile<f32, { [1, 2, 64] }> = constant(0.0f32, const_shape![1, 2, 64]);
            let one3: Tile<f32, { [1, 2, 64] }> = constant(1.0f32, const_shape![1, 2, 64]);
            let half3: Tile<f32, { [1, 2, 64] }> = constant(0.5f32, const_shape![1, 2, 64]);
            let max3: Tile<f32, { [1, 2, 64] }> = constant(127.0f32, const_shape![1, 2, 64]);
            let axc: Tile<f32, { [1, 2, 64] }> = min_tile(ax, max3);
            let ti: Tile<i32, { [1, 2, 64] }> = ftoi(axc, rounding::NearestIntToZero);
            let tr: Tile<f32, { [1, 2, 64] }> = itof(ti, rounding::NearestEven);
            let r: Tile<f32, { [1, 2, 64] }> = tr + select(ge_tile(axc - tr, half3), one3, zero3);
            let r: Tile<f32, { [1, 2, 64] }> = r - select(gt_tile((r - half3) * db, ay), one3, zero3);
            let up_ok: Tile<bool, { [1, 2, 64] }> = lt_tile(r, max3);
            let r: Tile<f32, { [1, 2, 64] }> =
                r + select(up_ok, select(ge_tile(ay, (r + half3) * db), one3, zero3), zero3);
            let dpos: Tile<bool, { [1, 2, 64] }> = gt_tile(d.reshape(const_shape![1, 2, 1]).broadcast(const_shape![1, 2, 64]), zero3);
            let r: Tile<f32, { [1, 2, 64] }> = select(dpos, r, zero3);
            let rs: Tile<f32, { [1, 2, 64] }> = select(lt_tile(y3, zero3), zero3 - r, r);
            let codes: Tile<i8, { [1, 2, 64] }> = ftoi(rs, rounding::NearestIntToZero);
            let mut cp = unsafe { cache8.partition_full_mut(const_shape![1, 1, 128]) };
            cp.store(codes.reshape(const_shape![1, 1, 128]), [h, row, 0i32]);
            let mut scp = unsafe { scale8.partition_full_mut(const_shape![1, 1, 2]) };
            scp.store(d16.reshape(const_shape![1, 1, 2]), [h, row, 0i32]);
        } else {
            let y16: Tile<f16, { [1, 128] }> = convert_tile(yo);
            let mut op = unsafe { cache.partition_full_mut(const_shape![1, 1, 128]) };
            op.store(y16.reshape(const_shape![1, 1, 128]), [h, row, 0i32]);
        }
        unsafe { advance_conv_state::<128>(new_state, state, x0, t, t_len, h) };
    }

    /// `kv_conv_cache` for BT tokens of one KV head per CTA (prefill chunks;
    /// the one-token CTAs ran at ~1/10 of the memory bandwidth). Same per-row
    /// arithmetic. Earlier rows (lags 1-3) are gathered (`src` row stride
    /// `src_ld`, `state` row stride `state_ld`), and the cache rows
    /// `(pos0 + t) % ring` are scattered (`cache` has `cache_rows` rows per
    /// head, `cache8` / `scale8` `cache8_rows`). `src_row0` is 0.
    /// Grid: (ceil(T / BT), kv_heads).
    #[cutile::entry(print_ir = false)]
    unsafe fn kv_conv_cache_tb<const BT: i32>(
        cache: &Tensor<f16, { [-1, -1, -1] }>,
        src: &Tensor<f32, { [-1, -1] }>,
        state: &Tensor<f32, { [-1, -1] }>,
        wl: &Tensor<f32, { [-1, -1] }>,
        dynamic: i32,
        dyn_chunk0: i32,
        inv_div: f32,
        is_key: i32,
        thr: f32,
        eps: f32,
        pos: &Tensor<i32, { [-1] }>,
        new_state: &Tensor<f32, { [-1, -1] }>,
        t_len: f32,
        ring: i32,
        cache8: &Tensor<i8, { [-1, -1, -1] }>,
        scale8: &Tensor<f16, { [-1, -1, -1] }>,
        q8: i32,
        src_ld: i32,
        state_ld: i32,
        cache_rows: i32,
        cache8_rows: i32,
    ) {
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { cache.set_token(tok); src.set_token(tok); state.set_token(tok); pos.set_token(tok); new_state.set_token(tok); cache8.set_token(tok); scale8.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let t_len: i32 = convert_scalar(t_len);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tb: i32 = pid.0;
        let h: i32 = pid.1;
        let t0: i32 = tb * BT;
        let rows: Tile<i32, { [BT] }> = iota(const_shape![BT]);
        let rows: Tile<i32, { [BT] }> = rows + broadcast_scalar(t0, const_shape![BT]);
        let rows2: Tile<i32, { [BT, 128] }> = rows.reshape(const_shape![BT, 1]).broadcast(const_shape![BT, 128]);
        let cols: Tile<i32, { [128] }> = iota(const_shape![128]);
        let cols: Tile<i32, { [128] }> = cols + broadcast_scalar(h * 128i32, const_shape![128]);
        let cols2: Tile<i32, { [BT, 128] }> = cols.reshape(const_shape![1, 128]).broadcast(const_shape![BT, 128]);
        let zero_i: Tile<i32, { [BT, 128] }> = constant(0i32, const_shape![BT, 128]);
        let tlen2: Tile<i32, { [BT, 128] }> = broadcast_scalar(t_len, const_shape![BT, 128]);
        let live: Tile<bool, { [BT, 128] }> = lt_tile(rows2, tlen2);
        let zero_x: Tile<f32, { [BT, 128] }> = constant(0.0f32, const_shape![BT, 128]);

        let x0: Tile<f32, { [BT, 128] }> = src.partition(const_shape![BT, 128]).load([tb, h]);
        let mut d4: Tile<f32, { [BT, 4] }> = constant(0.0f32, const_shape![BT, 4]);
        if dynamic == 1i32 {
            d4 = src.partition(const_shape![BT, 4]).load([tb, dyn_chunk0 + h]);
        }
        let src_base: PointerTile<*const f32, { [] }> = pointer_to_tile(src.as_ptr());
        let src_base_1: PointerTile<*const f32, { [1, 1] }> = src_base.reshape(const_shape![1, 1]);
        let src_base: PointerTile<*const f32, { [BT, 128] }> = src_base_1.broadcast(const_shape![BT, 128]);
        let st_base: PointerTile<*const f32, { [] }> = pointer_to_tile(state.as_ptr());
        let st_base_1: PointerTile<*const f32, { [1, 1] }> = st_base.reshape(const_shape![1, 1]);
        let st_base: PointerTile<*const f32, { [BT, 128] }> = st_base_1.broadcast(const_shape![BT, 128]);
        let src_ld2: Tile<i32, { [BT, 128] }> = broadcast_scalar(src_ld, const_shape![BT, 128]);
        let st_ld2: Tile<i32, { [BT, 128] }> = broadcast_scalar(state_ld, const_shape![BT, 128]);
        let three: Tile<i32, { [BT, 128] }> = constant(3i32, const_shape![BT, 128]);
        let mut acc: Tile<f32, { [BT, 128] }> = zero_x;
        for lag in 0i32..4i32 {
            let mut xr: Tile<f32, { [BT, 128] }> = x0;
            if lag > 0i32 {
                let r: Tile<i32, { [BT, 128] }> = rows2 - broadcast_scalar(lag, const_shape![BT, 128]);
                let in_src: Tile<bool, { [BT, 128] }> = ge_tile(r, zero_i) & live;
                let r_safe: Tile<i32, { [BT, 128] }> = select(in_src, r, zero_i);
                // SAFETY: masked lanes aside, rows 0 <= r < t_len of `src`.
                let pa_src_base: PointerTile<*const f32, { [BT, 128] }> = addptr_tile(src_base, r_safe * src_ld2 + cols2);
                let (xs, _t1): (Tile<f32, { [BT, 128] }>, Token) = unsafe {
                    load_ptr_tko(
                        pa_src_base,
                        ordering::Relaxed,
                        Some(scope::Device),
                        Some(in_src),
                        None,
                        Some(tok),
                        Latency::<0>,
                    )
                };
                xr = select(in_src, xs, zero_x);
                if t0 < 3i32 {
                    let in_st: Tile<bool, { [BT, 128] }> = lt_tile(r, zero_i) & live;
                    let rs: Tile<i32, { [BT, 128] }> = select(in_st, r + three, zero_i);
                    // SAFETY: rows 3 + r in [0, 3) of `state`.
                    let pa_st_base: PointerTile<*const f32, { [BT, 128] }> = addptr_tile(st_base, rs * st_ld2 + cols2);
                    let (xo, _t2): (Tile<f32, { [BT, 128] }>, Token) = unsafe {
                        load_ptr_tko(
                            pa_st_base,
                            ordering::Relaxed,
                            Some(scope::Device),
                            Some(in_st),
                            None,
                            Some(tok),
                            Latency::<0>,
                        )
                    };
                    xr = select(in_st, xo, xr);
                }
            }
            let wv: Tile<f32, { [1, 128] }> = wl.partition(const_shape![1, 128]).load([lag, h]);
            let dl: Tile<f32, { [BT, 1] }> = extract(d4, [scalar_to_tile(0i32), scalar_to_tile(lag)]);
            acc = acc + (wv.broadcast(const_shape![BT, 128]) + dl.broadcast(const_shape![BT, 128])) * xr;
        }
        let divb: Tile<f32, { [BT, 128] }> = broadcast_scalar(inv_div, const_shape![BT, 128]);
        let y: Tile<f32, { [BT, 128] }> = (acc + x0) * divb;
        let ss: Tile<f32, { [BT] }> = reduce_sum(y * y, 1i32);
        let ss: Tile<f32, { [BT, 1] }> = ss.reshape(const_shape![BT, 1]);
        let one_t: Tile<f32, { [BT, 1] }> = constant(1.0f32, const_shape![BT, 1]);
        let mut f: Tile<f32, { [BT, 1] }> = one_t;
        if is_key == 1i32 {
            let nrm: Tile<f32, { [BT, 1] }> = sqrt(ss, rounding::NearestEven, ftz::Disabled);
            let thr_t: Tile<f32, { [BT, 1] }> = broadcast_scalar(thr, const_shape![BT, 1]);
            let e6: Tile<f32, { [BT, 1] }> = constant(1.0e-6f32, const_shape![BT, 1]);
            f = min_tile(one_t, thr_t / (nrm + e6));
        } else {
            let invn: Tile<f32, { [BT, 1] }> = constant(0.0078125f32, const_shape![BT, 1]);
            let eps_t: Tile<f32, { [BT, 1] }> = broadcast_scalar(eps, const_shape![BT, 1]);
            f = rsqrt(ss * invn + eps_t, ftz::Disabled);
        }
        let yo: Tile<f32, { [BT, 128] }> = y * f.broadcast(const_shape![BT, 128]);
        let pos0: i32 = load_pos(pos);
        let ring_t: Tile<i32, { [BT] }> = broadcast_scalar(ring, const_shape![BT]);
        let crow: Tile<i32, { [BT] }> = remi(rows + broadcast_scalar(pos0, const_shape![BT]), ring_t);
        let crow2: Tile<i32, { [BT, 128] }> = crow.reshape(const_shape![BT, 1]).broadcast(const_shape![BT, 128]);
        let ccol: Tile<i32, { [BT, 128] }> = cols2 - broadcast_scalar(h * 128i32, const_shape![BT, 128]);
        if q8 == 1i32 {
            // As `kv_conv_cache` (exact rounding), on [BT, 2, 64] tiles.
            let y3: Tile<f32, { [BT, 2, 64] }> = yo.reshape(const_shape![BT, 2, 64]);
            let ay: Tile<f32, { [BT, 2, 64] }> = absf(y3);
            let amax: Tile<f32, { [BT, 2] }> = reduce_max(ay, 2i32);
            let c127: Tile<f32, { [BT, 2] }> = constant(127.0f32, const_shape![BT, 2]);
            let d16: Tile<f16, { [BT, 2] }> = convert_tile(amax / c127);
            let d: Tile<f32, { [BT, 2] }> = convert_tile(d16);
            let zero2: Tile<f32, { [BT, 2] }> = constant(0.0f32, const_shape![BT, 2]);
            let one2: Tile<f32, { [BT, 2] }> = constant(1.0f32, const_shape![BT, 2]);
            let d_safe: Tile<f32, { [BT, 2] }> = select(gt_tile(d, zero2), d, one2);
            let db: Tile<f32, { [BT, 2, 64] }> = d_safe.reshape(const_shape![BT, 2, 1]).broadcast(const_shape![BT, 2, 64]);
            let ax: Tile<f32, { [BT, 2, 64] }> = ay / db;
            let zero3: Tile<f32, { [BT, 2, 64] }> = constant(0.0f32, const_shape![BT, 2, 64]);
            let one3: Tile<f32, { [BT, 2, 64] }> = constant(1.0f32, const_shape![BT, 2, 64]);
            let half3: Tile<f32, { [BT, 2, 64] }> = constant(0.5f32, const_shape![BT, 2, 64]);
            let max3: Tile<f32, { [BT, 2, 64] }> = constant(127.0f32, const_shape![BT, 2, 64]);
            let axc: Tile<f32, { [BT, 2, 64] }> = min_tile(ax, max3);
            let ti: Tile<i32, { [BT, 2, 64] }> = ftoi(axc, rounding::NearestIntToZero);
            let tr: Tile<f32, { [BT, 2, 64] }> = itof(ti, rounding::NearestEven);
            let r: Tile<f32, { [BT, 2, 64] }> = tr + select(ge_tile(axc - tr, half3), one3, zero3);
            let r: Tile<f32, { [BT, 2, 64] }> = r - select(gt_tile((r - half3) * db, ay), one3, zero3);
            let up_ok: Tile<bool, { [BT, 2, 64] }> = lt_tile(r, max3);
            let r: Tile<f32, { [BT, 2, 64] }> =
                r + select(up_ok, select(ge_tile(ay, (r + half3) * db), one3, zero3), zero3);
            let dpos: Tile<bool, { [BT, 2, 64] }> =
                gt_tile(d.reshape(const_shape![BT, 2, 1]).broadcast(const_shape![BT, 2, 64]), zero3);
            let r: Tile<f32, { [BT, 2, 64] }> = select(dpos, r, zero3);
            let rs: Tile<f32, { [BT, 2, 64] }> = select(lt_tile(y3, zero3), zero3 - r, r);
            let codes: Tile<i8, { [BT, 2, 64] }> = ftoi(rs, rounding::NearestIntToZero);
            let codes: Tile<i8, { [BT, 128] }> = codes.reshape(const_shape![BT, 128]);
            let rows8: Tile<i32, { [BT, 128] }> = broadcast_scalar(cache8_rows, const_shape![BT, 128]);
            let hh: Tile<i32, { [BT, 128] }> = broadcast_scalar(h, const_shape![BT, 128]);
            let c128: Tile<i32, { [BT, 128] }> = constant(128i32, const_shape![BT, 128]);
            let off8: Tile<i32, { [BT, 128] }> = (hh * rows8 + crow2) * c128 + ccol;
            let b8: PointerTile<*const i8, { [] }> = pointer_to_tile(cache8.as_ptr());
            let b8_1: PointerTile<*const i8, { [1, 1] }> = b8.reshape(const_shape![1, 1]);
        let b8: PointerTile<*const i8, { [BT, 128] }> = b8_1.broadcast(const_shape![BT, 128]);
            // SAFETY: live rows write their own cache cells.
            let pm1c: PointerTile<*const i8, { [BT, 128] }> = addptr_tile(b8, off8);
            let pm1: PointerTile<*mut i8, { [BT, 128] }> = cast_tile_mut(pm1c);
            let _s1: Token = unsafe {
                store_ptr_tko(
                    pm1,
                    codes,
                    ordering::Relaxed,
                    Some(scope::Device),
                    Some(live),
                    Some(tok),
                    Latency::<0>,
                )
            };
            let crow_s: Tile<i32, { [BT, 2] }> = crow.reshape(const_shape![BT, 1]).broadcast(const_shape![BT, 2]);
            let g2: Tile<i32, { [2] }> = iota(const_shape![2]);
            let g2: Tile<i32, { [BT, 2] }> = g2.reshape(const_shape![1, 2]).broadcast(const_shape![BT, 2]);
            let rows8s: Tile<i32, { [BT, 2] }> = broadcast_scalar(cache8_rows, const_shape![BT, 2]);
            let hs: Tile<i32, { [BT, 2] }> = broadcast_scalar(h, const_shape![BT, 2]);
            let c2: Tile<i32, { [BT, 2] }> = constant(2i32, const_shape![BT, 2]);
            let offs: Tile<i32, { [BT, 2] }> = (hs * rows8s + crow_s) * c2 + g2;
            let tl2: Tile<i32, { [BT, 2] }> = broadcast_scalar(t_len, const_shape![BT, 2]);
            let live_s: Tile<bool, { [BT, 2] }> =
                lt_tile(rows.reshape(const_shape![BT, 1]).broadcast(const_shape![BT, 2]), tl2);
            let bs: PointerTile<*const f16, { [] }> = pointer_to_tile(scale8.as_ptr());
            let bs_1: PointerTile<*const f16, { [1, 1] }> = bs.reshape(const_shape![1, 1]);
        let bs: PointerTile<*const f16, { [BT, 2] }> = bs_1.broadcast(const_shape![BT, 2]);
            let pm2c: PointerTile<*const f16, { [BT, 2] }> = addptr_tile(bs, offs);
            let pm2: PointerTile<*mut f16, { [BT, 2] }> = cast_tile_mut(pm2c);
            let _s2: Token = unsafe {
                store_ptr_tko(
                    pm2,
                    d16,
                    ordering::Relaxed,
                    Some(scope::Device),
                    Some(live_s),
                    Some(tok),
                    Latency::<0>,
                )
            };
        } else {
            let y16: Tile<f16, { [BT, 128] }> = convert_tile(yo);
            let rowsc: Tile<i32, { [BT, 128] }> = broadcast_scalar(cache_rows, const_shape![BT, 128]);
            let hh: Tile<i32, { [BT, 128] }> = broadcast_scalar(h, const_shape![BT, 128]);
            let c128: Tile<i32, { [BT, 128] }> = constant(128i32, const_shape![BT, 128]);
            let off: Tile<i32, { [BT, 128] }> = (hh * rowsc + crow2) * c128 + ccol;
            let bc: PointerTile<*const f16, { [] }> = pointer_to_tile(cache.as_ptr());
            let bc_1: PointerTile<*const f16, { [1, 1] }> = bc.reshape(const_shape![1, 1]);
        let bc: PointerTile<*const f16, { [BT, 128] }> = bc_1.broadcast(const_shape![BT, 128]);
            // SAFETY: live rows write their own cache cells.
            let pm3c: PointerTile<*const f16, { [BT, 128] }> = addptr_tile(bc, off);
            let pm3: PointerTile<*mut f16, { [BT, 128] }> = cast_tile_mut(pm3c);
            let _s3: Token = unsafe {
                store_ptr_tko(
                    pm3,
                    y16,
                    ordering::Relaxed,
                    Some(scope::Device),
                    Some(live),
                    Some(tok),
                    Latency::<0>,
                )
            };
        }
        // Conv-state advance: the last three live rows, and (tb == 0, a chunk
        // shorter than 3) the old rows still in the window.
        let dst: Tile<i32, { [BT, 128] }> = rows2 - tlen2 + three;
        let keep: Tile<bool, { [BT, 128] }> = ge_tile(dst, zero_i) & live;
        let dst_safe: Tile<i32, { [BT, 128] }> = select(keep, dst, zero_i);
        let nb: PointerTile<*const f32, { [] }> = pointer_to_tile(new_state.as_ptr());
        let nb_1: PointerTile<*const f32, { [1, 1] }> = nb.reshape(const_shape![1, 1]);
        let nb: PointerTile<*const f32, { [BT, 128] }> = nb_1.broadcast(const_shape![BT, 128]);
        // SAFETY: rows [0, 3) of `new_state`, which never aliases `state`.
        let pm4c: PointerTile<*const f32, { [BT, 128] }> = addptr_tile(nb, dst_safe * st_ld2 + cols2);
        let pm4: PointerTile<*mut f32, { [BT, 128] }> = cast_tile_mut(pm4c);
        let _s4: Token = unsafe {
            store_ptr_tko(
                pm4,
                x0,
                ordering::Relaxed,
                Some(scope::Device),
                Some(keep),
                Some(tok),
                Latency::<0>,
            )
        };
        if tb == 0i32 {
            let op_ = state.partition(const_shape![1, 128]);
            let mut np = unsafe { new_state.partition_full_mut(const_shape![1, 128]) };
            for i in 0i32..(3i32 - t_len) {
                let v: Tile<f32, { [1, 128] }> = op_.load([i + t_len, h]);
                np.store(v, [i, h]);
            }
        }
    }

    /// The conv-state advance `new = cat(old, src[0..t_len])[-3:]` for column
    /// chunk `c`, done by the conv kernels themselves: the CTA of row t
    /// stores its input row `x` if it is among the last three, and row 0's
    /// CTA carries over the old rows still in the window. `new` and `old` are
    /// ping-pong buffers and never alias.
    unsafe fn advance_conv_state<const CW: i32>(
        new: &Tensor<f32, { [-1, -1] }>,
        old: &Tensor<f32, { [-1, -1] }>,
        x: Tile<f32, { [1, CW] }>,
        t: i32,
        t_len: i32,
        c: i32,
    ) {
        let mut np = unsafe { new.partition_full_mut(const_shape![1, CW]) };
        if t >= t_len - 3i32 {
            np.store(x, [t - t_len + 3i32, c]);
        }
        if t == 0i32 {
            let op_ = old.partition(const_shape![1, CW]);
            for i in 0i32..(3i32 - t_len) {
                let v: Tile<f32, { [1, CW] }> = op_.load([i + t_len, c]);
                np.store(v, [i, c]);
            }
        }
    }

    /// Hidden-size `Inkling2LoopShortConvolution` (post-attention and post-MLP
    /// convs): `(conv(x) + x) * inv_div`, plus an optional residual row
    /// (`resid_row0 < 0` disables it). Grid: (T, nch).
    #[cutile::entry(print_ir = false)]
    unsafe fn hidden_conv(
        out: &Tensor<f32, { [-1, -1] }>,
        src: &Tensor<f32, { [-1, -1] }>,
        state: &Tensor<f32, { [-1, -1] }>,
        wl: &Tensor<f32, { [-1, -1] }>,
        src_row0: i32,
        resid_row0: i32,
        out_row0: i32,
        inv_div: f32,
        new_state: &Tensor<f32, { [-1, -1] }>,
        t_len: f32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); src.set_token(tok); state.set_token(tok); new_state.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        // f32 so lengths don't each JIT their own copy (see `engine::hint_free`).
        let t_len: i32 = convert_scalar(t_len);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1;
        let sp = src.partition(const_shape![1, 256]);
        let stp = state.partition(const_shape![1, 256]);
        let wp = wl.partition(const_shape![1, 256]);
        let x0: Tile<f32, { [1, 256] }> = sp.load([src_row0 + t, c]);
        let mut acc: Tile<f32, { [1, 256] }> = constant(0.0f32, const_shape![1, 256]);
        for lag in 0i32..4i32 {
            let row: i32 = t - lag;
            let mut xr: Tile<f32, { [1, 256] }> = constant(0.0f32, const_shape![1, 256]);
            if row >= 0i32 {
                xr = sp.load([src_row0 + row, c]);
            } else {
                xr = stp.load([3i32 + row, c]);
            }
            let wv: Tile<f32, { [1, 256] }> = wp.load([lag, c]);
            acc = acc + wv * xr;
        }
        let divb: Tile<f32, { [1, 256] }> = inv_div.broadcast(const_shape![1, 256]);
        let mut y: Tile<f32, { [1, 256] }> = (acc + x0) * divb;
        if resid_row0 >= 0i32 {
            let r: Tile<f32, { [1, 256] }> = src
                .partition(const_shape![1, 256])
                .load([resid_row0 + t, c]);
            y = y + r;
        }
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 256]) };
        op.store(y, [out_row0 + t, c]);
        unsafe { advance_conv_state::<256>(new_state, state, x0, t, t_len, c) };
    }

    /// Split-K (flash-decoding) partial of `Inkling2LoopSlidingAttention` /
    /// `Inkling2LoopFullAttention` for decode and other short chunks. One CTA
    /// per (KV head, key split) handles every (token, query head) row of the
    /// GQA group, so each K/V tile is read once rather than once per query
    /// head, and QK^T / PV run on tensor cores (`mma`; P is rounded to f16 as
    /// in `attention_prefill`). Row `r < t_len * group` is token `r / group`,
    /// head `kvh * group + r % group`; rows are padded to BM.
    ///
    /// Split `s` covers the s-th run of `max(ceil(n / SPLITS), min_tiles)`
    /// of the `n` BN-key tiles in `[start, p_last]` (window start of the
    /// first token, or 0 for global layers): scaled dot products plus the
    /// relative position bias for distances `< rel_extent`, causal and window
    /// masks per row, and an online softmax.
    ///
    /// Partials go to `part_acc[kvh * SPLITS + s, r, :]` (`[kv_heads *
    /// SPLITS, BM, 128]`) and `part_m` / `part_l[kvh * SPLITS + s, r]`, for
    /// `attention_merge_grouped`. A split past the last key tile writes
    /// `m = -1e30, l = 0, acc = 0`. Key tile `jt` (logical positions
    /// `jt * BN..`) lives at cache tile `jt % ring_tiles`; masks use logical
    /// positions. Grid: (kv_heads, SPLITS).
    #[cutile::entry(print_ir = false)]
    unsafe fn attention_split_grouped<const BM: i32, const BN: i32, const SPLITS: i32>(
        part_acc: &Tensor<f32, { [-1, -1, -1] }>,
        part_m: &Tensor<f32, { [-1, -1] }>,
        part_l: &Tensor<f32, { [-1, -1] }>,
        q: &Tensor<f16, { [-1, -1, -1] }>,
        kc: &Tensor<f16, { [-1, -1, -1] }>,
        vc: &Tensor<f16, { [-1, -1, -1] }>,
        rel: &Tensor<f32, { [-1, -1, -1] }>,
        pos: &Tensor<i32, { [-1] }>,
        t_len: f32,
        window: i32,
        group: i32,
        num_heads: i32,
        rel_extent: i32,
        min_tiles_per_split: i32,
        scale: f32,
        ring_tiles: i32,
        kc8: &Tensor<i8, { [-1, -1, -1] }>,
        ks8: &Tensor<f16, { [-1, -1, -1] }>,
        vc8: &Tensor<i8, { [-1, -1, -1] }>,
        vs8: &Tensor<f16, { [-1, -1, -1] }>,
        kv_q8: i32,
    ) {
        // No PDL wait: token-ordering the KV cache loads after `gdc_wait_tko`
        // made this kernel 5-22% slower (worse load pipelining), more than the
        // overlap saves, so it is launched normally.
        // f32 so lengths don't each JIT their own copy (see `engine::hint_free`).
        let t_len: i32 = convert_scalar(t_len);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let kvh: i32 = pid.0;
        let split: i32 = pid.1;
        let pos0: i32 = load_pos(pos);
        let p_last: i32 = pos0 + t_len - 1i32;
        let mut start: i32 = 0i32;
        if window > 0i32 {
            let s_t: Tile<i32, { [] }> =
                max_tile(scalar_to_tile(pos0 - window + 1i32), scalar_to_tile(0i32));
            start = tile_to_scalar(s_t);
        }
        let tile0: i32 = start / BN;
        let tile_end: i32 = p_last / BN + 1i32;
        // Splits take at least `min_tiles_per_split` tiles; the rest idle.
        let per0: i32 = (tile_end - tile0 + SPLITS - 1i32) / SPLITS;
        let per_t: Tile<i32, { [] }> =
            max_tile(scalar_to_tile(per0), scalar_to_tile(min_tiles_per_split));
        let per: i32 = tile_to_scalar(per_t);
        let jt0: i32 = tile0 + split * per;
        let jt1_t: Tile<i32, { [] }> = min_tile(scalar_to_tile(jt0 + per), scalar_to_tile(tile_end));
        let jt1: i32 = tile_to_scalar(jt1_t);

        // Row -> (token, head); padded rows are masked out.
        let rows: Tile<i32, { [BM] }> = iota(const_shape![BM]);
        let g_t: Tile<i32, { [BM] }> = broadcast_scalar(group, const_shape![BM]);
        let tok: Tile<i32, { [BM] }> = rows / g_t;
        let kvh_t: Tile<i32, { [BM] }> = broadcast_scalar(kvh * group, const_shape![BM]);
        let head: Tile<i32, { [BM] }> = kvh_t + rows % g_t;
        let tlen_t: Tile<i32, { [BM] }> = broadcast_scalar(t_len, const_shape![BM]);
        let row_ok: Tile<bool, { [BM] }> = lt_tile(tok, tlen_t);
        let zero_r: Tile<i32, { [BM] }> = constant(0i32, const_shape![BM]);
        let tok_safe: Tile<i32, { [BM] }> = select(row_ok, tok, zero_r);
        let nh_t: Tile<i32, { [BM] }> = broadcast_scalar(num_heads, const_shape![BM]);
        let qrow: Tile<i32, { [BM] }> = tok_safe * nh_t + select(row_ok, head, zero_r);

        // Q rows gathered from q[token, head, :] (`[T, heads, 128]`).
        let c128: Tile<i32, { [BM] }> = constant(128i32, const_shape![BM]);
        let qoff: Tile<i32, { [BM, 1] }> = (qrow * c128).reshape(const_shape![BM, 1]);
        let col: Tile<i32, { [128] }> = iota(const_shape![128]);
        let col: Tile<i32, { [1, 128] }> = col.reshape(const_shape![1, 128]);
        let qoff: Tile<i32, { [BM, 128] }> =
            qoff.broadcast(const_shape![BM, 128]) + col.broadcast(const_shape![BM, 128]);
        let q_base: PointerTile<*const f16, { [] }> = pointer_to_tile(q.as_ptr());
        let q_base: PointerTile<*const f16, { [1, 1] }> = q_base.reshape(const_shape![1, 1]);
        let q_base: PointerTile<*const f16, { [BM, 128] }> = q_base.broadcast(const_shape![BM, 128]);
        let ok_q: Tile<bool, { [BM, 1] }> = row_ok.reshape(const_shape![BM, 1]);
        let ok_q: Tile<bool, { [BM, 128] }> = ok_q.broadcast(const_shape![BM, 128]);
        // SAFETY: unmasked lanes address q[token, head, c] with token < t_len.
        let (q_raw, _qtok): (Tile<f16, { [BM, 128] }>, Token) = unsafe {
            load_ptr_tko(
                addptr_tile(q_base, qoff),
                ordering::Relaxed,
                Some(scope::Device),
                Some(ok_q),
                None,
                None,
                Latency::<0>,
            )
        };
        let zero_qf: Tile<f32, { [BM, 128] }> = constant(0.0f32, const_shape![BM, 128]);
        let zero_q: Tile<f16, { [BM, 128] }> = convert_tile(zero_qf);
        let qt: Tile<f16, { [BM, 128] }> = select(ok_q, q_raw, zero_q);

        let pos0_t: Tile<i32, { [BM] }> = broadcast_scalar(pos0, const_shape![BM]);
        let prow: Tile<i32, { [BM, 1] }> = (pos0_t + tok_safe).reshape(const_shape![BM, 1]);
        let prow_b: Tile<i32, { [BM, BN] }> = prow.broadcast(const_shape![BM, BN]);
        let ok_r: Tile<bool, { [BM, 1] }> = row_ok.reshape(const_shape![BM, 1]);
        let ok_b: Tile<bool, { [BM, BN] }> = ok_r.broadcast(const_shape![BM, BN]);
        let ext_r: Tile<i32, { [BM] }> = broadcast_scalar(rel_extent, const_shape![BM]);
        let rel_off: Tile<i32, { [BM, 1] }> = (qrow * ext_r).reshape(const_shape![BM, 1]);
        let rel_off: Tile<i32, { [BM, BN] }> = rel_off.broadcast(const_shape![BM, BN]);
        let rel_base: PointerTile<*const f32, { [] }> = pointer_to_tile(rel.as_ptr());
        let rel_base: PointerTile<*const f32, { [1, 1] }> = rel_base.reshape(const_shape![1, 1]);
        let rel_base: PointerTile<*const f32, { [BM, BN] }> = rel_base.broadcast(const_shape![BM, BN]);

        let kp = kc.partition(const_shape![1, BN, 128]);
        let vp = vc.partition(const_shape![1, BN, 128]);
        let kp8 = kc8.partition(const_shape![1, BN, 128]);
        let ksp8 = ks8.partition(const_shape![1, BN, 2]);
        let vp8 = vc8.partition(const_shape![1, BN, 128]);
        let vsp8 = vs8.partition(const_shape![1, BN, 2]);
        let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let zero_i: Tile<i32, { [BM, BN] }> = constant(0i32, const_shape![BM, BN]);
        let win_t: Tile<i32, { [BM, BN] }> = broadcast_scalar(window, const_shape![BM, BN]);
        let ext_t: Tile<i32, { [BM, BN] }> = broadcast_scalar(rel_extent, const_shape![BM, BN]);
        let neg: Tile<f32, { [BM, BN] }> = constant(-1.0e30f32, const_shape![BM, BN]);
        let zero_s: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        let scale_t: Tile<f32, { [BM, BN] }> = broadcast_scalar(scale, const_shape![BM, BN]);
        let zero_o: Tile<f32, { [BM, 128] }> = constant(0.0f32, const_shape![BM, 128]);
        let zero_vf: Tile<f32, { [BN, 128] }> = constant(0.0f32, const_shape![BN, 128]);
        let zero_v: Tile<f16, { [BN, 128] }> = convert_tile(zero_vf);
        let kmax_t: Tile<i32, { [BN] }> = broadcast_scalar(p_last, const_shape![BN]);

        let mut m: Tile<f32, { [BM, 1] }> = constant(-1.0e30f32, const_shape![BM, 1]);
        let mut l: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]);
        let mut acc: Tile<f32, { [BM, 128] }> = constant(0.0f32, const_shape![BM, 128]);
        for jt in jt0..jt1 {
            let kv_tile: i32 = jt % ring_tiles;
            let mut kt: Tile<f16, { [BN, 128] }> = zero_v;
            let mut vt: Tile<f16, { [BN, 128] }> = zero_v;
            if kv_q8 == 1i32 {
                let kc_t: Tile<i8, { [1, BN, 128] }> = kp8.load([kvh, kv_tile, 0i32]);
                let ks_t: Tile<f16, { [1, BN, 2] }> = ksp8.load([kvh, kv_tile, 0i32]);
                kt = dequant_kv::<BN>(kc_t, ks_t);
                let vc_t: Tile<i8, { [1, BN, 128] }> = vp8.load([kvh, kv_tile, 0i32]);
                let vs_t: Tile<f16, { [1, BN, 2] }> = vsp8.load([kvh, kv_tile, 0i32]);
                vt = dequant_kv::<BN>(vc_t, vs_t);
            } else {
                let k16: Tile<f16, { [1, BN, 128] }> = kp.load([kvh, kv_tile, 0i32]);
                kt = k16.reshape(const_shape![BN, 128]);
                let v16: Tile<f16, { [1, BN, 128] }> = vp.load([kvh, kv_tile, 0i32]);
                vt = v16.reshape(const_shape![BN, 128]);
            }
            let sc: Tile<f32, { [BM, BN] }> = mma(qt, kt.transpose(), zero_s);
            let sc: Tile<f32, { [BM, BN] }> = sc * scale_t;
            let base_t: Tile<i32, { [BN] }> = broadcast_scalar(jt * BN, const_shape![BN]);
            let kpos: Tile<i32, { [BN] }> = base_t + lane;
            let kpos2: Tile<i32, { [1, BN] }> = kpos.reshape(const_shape![1, BN]);
            let d: Tile<i32, { [BM, BN] }> = prow_b - kpos2.broadcast(const_shape![BM, BN]);
            let mut valid: Tile<bool, { [BM, BN] }> = ge_tile(d, zero_i) & ok_b;
            if window > 0i32 {
                valid = valid & lt_tile(d, win_t);
            }
            let in_rel: Tile<bool, { [BM, BN] }> = valid & lt_tile(d, ext_t);
            let d_safe: Tile<i32, { [BM, BN] }> = select(in_rel, d, zero_i);
            // SAFETY: unmasked lanes address rel[token, head, d], d < rel_extent.
            let (bias_raw, _tok): (Tile<f32, { [BM, BN] }>, Token) = unsafe {
                load_ptr_tko(
                    addptr_tile(rel_base, rel_off + d_safe),
                    ordering::Relaxed,
                    Some(scope::Device),
                    Some(in_rel),
                    None,
                    None,
                    Latency::<0>,
                )
            };
            let bias: Tile<f32, { [BM, BN] }> = select(in_rel, bias_raw, zero_s);
            let sc: Tile<f32, { [BM, BN] }> = select(valid, sc + bias, neg);
            let smax: Tile<f32, { [BM] }> = reduce_max(sc, 1i32);
            let m_new: Tile<f32, { [BM, 1] }> = max_tile(m, smax.reshape(const_shape![BM, 1]));
            let alpha: Tile<f32, { [BM, 1] }> = exp(m - m_new);
            let p: Tile<f32, { [BM, BN] }> = exp(sc - m_new.broadcast(const_shape![BM, BN]));
            let p: Tile<f32, { [BM, BN] }> = select(valid, p, zero_s);
            let psum: Tile<f32, { [BM] }> = reduce_sum(p, 1i32);
            l = l * alpha + psum.reshape(const_shape![BM, 1]);
            // Keys past the last query position have not been written yet.
            let kv_ok: Tile<bool, { [BN, 1] }> = le_tile(kpos, kmax_t).reshape(const_shape![BN, 1]);
            let vt: Tile<f16, { [BN, 128] }> = select(kv_ok.broadcast(const_shape![BN, 128]), vt, zero_v);
            let p16: Tile<f16, { [BM, BN] }> = convert_tile(p);
            let pv: Tile<f32, { [BM, 128] }> = mma(p16, vt, zero_o);
            acc = acc * alpha.broadcast(const_shape![BM, 128]) + pv;
            m = m_new;
        }
        let prow_idx: i32 = kvh * SPLITS + split;
        let mut ap = unsafe { part_acc.partition_full_mut(const_shape![1, BM, 128]) };
        ap.store(acc.reshape(const_shape![1, BM, 128]), [prow_idx, 0i32, 0i32]);
        let mut mp = unsafe { part_m.partition_full_mut(const_shape![1, BM]) };
        mp.store(m.reshape(const_shape![1, BM]), [prow_idx, 0i32]);
        let mut lp = unsafe { part_l.partition_full_mut(const_shape![1, BM]) };
        lp.store(l.reshape(const_shape![1, BM]), [prow_idx, 0i32]);
    }

    /// Combines `attention_split_grouped` partials for one (token, head)
    /// with the per-token sink logit (zero value) and applies the sigmoid
    /// output gate. `qs` row t holds the gate pre-activations at column chunk
    /// `gate_chunk0 + h` (128 wide) and the sink logits at `sink_col + h`.
    /// Grid: (T, heads); SPLITS and BM must match the producer.
    #[cutile::entry(print_ir = false)]
    unsafe fn attention_merge_grouped<const SPLITS: i32, const BM: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        part_acc: &Tensor<f32, { [-1, -1, -1] }>,
        part_m: &Tensor<f32, { [-1, -1] }>,
        part_l: &Tensor<f32, { [-1, -1] }>,
        qs: &Tensor<f32, { [-1, -1] }>,
        group: i32,
        gate_chunk0: i32,
        sink_col: i32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); part_acc.set_token(tok); part_m.set_token(tok); part_l.set_token(tok); qs.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let h: i32 = pid.1;
        let kvh: i32 = h / group;
        let r: i32 = t * group + h % group;
        let m2: Tile<f32, { [SPLITS, 1] }> = part_m.partition(const_shape![SPLITS, 1]).load([kvh, r]);
        let ms: Tile<f32, { [SPLITS] }> = m2.reshape(const_shape![SPLITS]);
        let l2: Tile<f32, { [SPLITS, 1] }> = part_l.partition(const_shape![SPLITS, 1]).load([kvh, r]);
        let ls: Tile<f32, { [SPLITS] }> = l2.reshape(const_shape![SPLITS]);
        let a3: Tile<f32, { [SPLITS, 1, 128] }> =
            part_acc.partition(const_shape![SPLITS, 1, 128]).load([kvh, r, 0i32]);
        let accs: Tile<f32, { [SPLITS, 128] }> = a3.reshape(const_shape![SPLITS, 128]);

        let sk_t: Tile<f32, { [1, 1] }> = qs.partition(const_shape![1, 1]).load([t, sink_col + h]);
        let sk: f32 = tile_to_scalar(sk_t.reshape(const_shape![]));
        let mmax: Tile<f32, { [1] }> = reduce_max(ms, 0i32);
        let mmax: f32 = tile_to_scalar(mmax.reshape(const_shape![]));
        let mf_t: Tile<f32, { [] }> = max_tile(scalar_to_tile(mmax), scalar_to_tile(sk));
        let mf: f32 = tile_to_scalar(mf_t);
        let mfb: Tile<f32, { [SPLITS] }> = broadcast_scalar(mf, const_shape![SPLITS]);
        let w: Tile<f32, { [SPLITS] }> = exp(ms - mfb);
        let lw: Tile<f32, { [1] }> = reduce_sum(ls * w, 0i32);
        let lw: f32 = tile_to_scalar(lw.reshape(const_shape![]));
        let es_t: Tile<f32, { [] }> = exp(scalar_to_tile(sk - mf));
        let es: f32 = tile_to_scalar(es_t);
        let norm: f32 = 1.0f32 / (lw + es);
        let w2: Tile<f32, { [SPLITS, 1] }> = w.reshape(const_shape![SPLITS, 1]);
        let wacc: Tile<f32, { [SPLITS, 128] }> = accs * w2.broadcast(const_shape![SPLITS, 128]);
        let acc: Tile<f32, { [128] }> = reduce_sum(wacc, 0i32);
        let acc: Tile<f32, { [1, 128] }> = acc.reshape(const_shape![1, 128]);

        let gate: Tile<f32, { [1, 128] }> = qs.partition(const_shape![1, 128]).load([t, gate_chunk0 + h]);
        let one: Tile<f32, { [1, 128] }> = constant(1.0f32, const_shape![1, 128]);
        let zero: Tile<f32, { [1, 128] }> = constant(0.0f32, const_shape![1, 128]);
        let sig: Tile<f32, { [1, 128] }> = true_div(one, one + exp(zero - gate));
        let normb: Tile<f32, { [1, 128] }> = norm.broadcast(const_shape![1, 128]);
        let o: Tile<f32, { [1, 128] }> = acc * normb * sig;
        let o16: Tile<f16, { [1, 128] }> = convert_tile(o);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 128]) };
        op.store(o16, [t, h]);
    }

    /// Tensor-core attention for prefill: one CTA per (BM-query block, head)
    /// with `mma` for QK^T and PV and an online softmax. Semantics match
    /// `attention_split_grouped` + `attention_merge_grouped` (relative bias by distance,
    /// optional window, zero-value sink logit, sigmoid output gate); P is
    /// rounded to f16 for the PV product, as in standard flash attention.
    /// Key tiles wrap at `ring_tiles` as in `attention_split_grouped`.
    ///
    /// Segments: only logical key tiles `[seg_lo, seg_hi)` are visited, read
    /// from cache tile `jt % ring_tiles - tile_off` (an int8 global cache
    /// is dequantized one segment at a time into an f16 scratch, see
    /// `kv_dequant`). Unless `first`, the online-softmax state starts from
    /// `st_m` / `st_l` / `st_acc` (`[t, heads]`, `[t, heads]`,
    /// `[t, heads, 128]`); unless `last`, it is stored there instead of
    /// finishing the output. Grid: (ceil(T / BM), heads).
    #[cutile::entry(print_ir = false)]
    unsafe fn attention_prefill<const BM: i32, const BN: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        q: &Tensor<f16, { [-1, -1, -1] }>,
        kc: &Tensor<f16, { [-1, -1, -1] }>,
        vc: &Tensor<f16, { [-1, -1, -1] }>,
        rel: &Tensor<f32, { [-1, -1, -1] }>,
        qs: &Tensor<f32, { [-1, -1] }>,
        pos: &Tensor<i32, { [-1] }>,
        t_len: f32,
        window: i32,
        group: i32,
        num_heads: i32,
        rel_extent: i32,
        gate_chunk0: i32,
        sink_col: i32,
        scale: f32,
        ring_tiles: i32,
        tile_off: f32,
        seg_lo: f32,
        seg_hi: f32,
        st_m: &Tensor<f32, { [-1, -1] }>,
        st_l: &Tensor<f32, { [-1, -1] }>,
        st_acc: &Tensor<f32, { [-1, -1, -1] }>,
        first: i32,
        last: i32,
        skip_far: i32,
    ) {
        // f32 so lengths don't each JIT their own copy (see `engine::hint_free`).
        let t_len: i32 = convert_scalar(t_len);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let qb: i32 = pid.0;
        let h: i32 = pid.1;
        let kvh: i32 = h / group;
        let pos0: i32 = load_pos(pos);
        let t0: i32 = qb * BM;
        let t_last_t: Tile<i32, { [] }> =
            min_tile(scalar_to_tile(t0 + BM - 1i32), scalar_to_tile(t_len - 1i32));
        let t_last: i32 = tile_to_scalar(t_last_t);
        let mut start: i32 = 0i32;
        if window > 0i32 {
            let s_t: Tile<i32, { [] }> = max_tile(
                scalar_to_tile(pos0 + t0 - window + 1i32),
                scalar_to_tile(0i32),
            );
            start = tile_to_scalar(s_t);
        }
        // f32 like `t_len` (see `engine::hint_free`).
        let tile_off: i32 = convert_scalar(tile_off);
        let seg_lo: i32 = convert_scalar(seg_lo);
        let seg_hi: i32 = convert_scalar(seg_hi);
        let mut lo: i32 = seg_lo;
        if skip_far == 1i32 {
            // `attention_prefill_far` already covered the far key tiles.
            let f_t: Tile<i32, { [] }> = max_tile(scalar_to_tile(lo), scalar_to_tile(far_end(pos0 + t0, rel_extent, BN)));
            lo = tile_to_scalar(f_t);
        }
        let jt0_t: Tile<i32, { [] }> = max_tile(scalar_to_tile(start / BN), scalar_to_tile(lo));
        let jt0: i32 = tile_to_scalar(jt0_t);
        let jt1_t: Tile<i32, { [] }> =
            min_tile(scalar_to_tile((pos0 + t_last) / BN + 1i32), scalar_to_tile(seg_hi));
        let jt1: i32 = tile_to_scalar(jt1_t);

        let q16: Tile<f16, { [BM, 1, 128] }> =
            q.partition(const_shape![BM, 1, 128]).load([qb, h, 0i32]);
        let qt: Tile<f16, { [BM, 128] }> = q16.reshape(const_shape![BM, 128]);
        let kp = kc.partition(const_shape![1, BN, 128]);
        let vp = vc.partition(const_shape![1, BN, 128]);

        // Per-row query position p = pos0 + t and relative-bias row offset.
        let rows: Tile<i32, { [BM] }> = iota(const_shape![BM]);
        let t0_t: Tile<i32, { [BM] }> = broadcast_scalar(t0, const_shape![BM]);
        let trow: Tile<i32, { [BM] }> = t0_t + rows;
        let tlen_t: Tile<i32, { [BM] }> = broadcast_scalar(t_len, const_shape![BM]);
        let row_ok: Tile<bool, { [BM] }> = lt_tile(trow, tlen_t);
        let zero_r: Tile<i32, { [BM] }> = constant(0i32, const_shape![BM]);
        let trow_safe: Tile<i32, { [BM] }> = select(row_ok, trow, zero_r);
        let pos0_t: Tile<i32, { [BM] }> = broadcast_scalar(pos0, const_shape![BM]);
        let prow: Tile<i32, { [BM, 1] }> = (pos0_t + trow).reshape(const_shape![BM, 1]);
        let prow_b: Tile<i32, { [BM, BN] }> = prow.broadcast(const_shape![BM, BN]);
        let ok_b: Tile<bool, { [BM, 1] }> = row_ok.reshape(const_shape![BM, 1]);
        let ok_b: Tile<bool, { [BM, BN] }> = ok_b.broadcast(const_shape![BM, BN]);
        let nh_t: Tile<i32, { [BM] }> = broadcast_scalar(num_heads, const_shape![BM]);
        let h_t: Tile<i32, { [BM] }> = broadcast_scalar(h, const_shape![BM]);
        let ext_r: Tile<i32, { [BM] }> = broadcast_scalar(rel_extent, const_shape![BM]);
        let rel_off: Tile<i32, { [BM, 1] }> =
            ((trow_safe * nh_t + h_t) * ext_r).reshape(const_shape![BM, 1]);
        let rel_off: Tile<i32, { [BM, BN] }> = rel_off.broadcast(const_shape![BM, BN]);
        let rel_base: PointerTile<*const f32, { [] }> = pointer_to_tile(rel.as_ptr());
        let rel_base: PointerTile<*const f32, { [1, 1] }> = rel_base.reshape(const_shape![1, 1]);
        let rel_base: PointerTile<*const f32, { [BM, BN] }> =
            rel_base.broadcast(const_shape![BM, BN]);

        let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let zero_i: Tile<i32, { [BM, BN] }> = constant(0i32, const_shape![BM, BN]);
        let win_t: Tile<i32, { [BM, BN] }> = broadcast_scalar(window, const_shape![BM, BN]);
        let ext_t: Tile<i32, { [BM, BN] }> = broadcast_scalar(rel_extent, const_shape![BM, BN]);
        let neg: Tile<f32, { [BM, BN] }> = constant(-1.0e30f32, const_shape![BM, BN]);
        let zero_s: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        let scale_t: Tile<f32, { [BM, BN] }> = broadcast_scalar(scale, const_shape![BM, BN]);
        let zero_o: Tile<f32, { [BM, 128] }> = constant(0.0f32, const_shape![BM, 128]);
        let zero_vf: Tile<f32, { [BN, 128] }> = constant(0.0f32, const_shape![BN, 128]);
        let zero_v: Tile<f16, { [BN, 128] }> = convert_tile(zero_vf);
        let kmax_t: Tile<i32, { [BN] }> = broadcast_scalar(pos0 + t_last, const_shape![BN]);

        let mut m: Tile<f32, { [BM, 1] }> = constant(-1.0e30f32, const_shape![BM, 1]);
        let mut l: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]);
        let mut acc: Tile<f32, { [BM, 128] }> = constant(0.0f32, const_shape![BM, 128]);
        if first == 0i32 {
            m = st_m.partition(const_shape![BM, 1]).load([qb, h]);
            l = st_l.partition(const_shape![BM, 1]).load([qb, h]);
            let a3: Tile<f32, { [BM, 1, 128] }> =
                st_acc.partition(const_shape![BM, 1, 128]).load([qb, h, 0i32]);
            acc = a3.reshape(const_shape![BM, 128]);
        }
        for jt in jt0..jt1 {
            let k16: Tile<f16, { [1, BN, 128] }> = kp.load([kvh, jt % ring_tiles - tile_off, 0i32]);
            let kt: Tile<f16, { [BN, 128] }> = k16.reshape(const_shape![BN, 128]);
            let sc: Tile<f32, { [BM, BN] }> = mma(qt, kt.transpose(), zero_s);
            let sc: Tile<f32, { [BM, BN] }> = sc * scale_t;
            let base_t: Tile<i32, { [BN] }> = broadcast_scalar(jt * BN, const_shape![BN]);
            let kpos: Tile<i32, { [BN] }> = base_t + lane;
            let kpos2: Tile<i32, { [1, BN] }> = kpos.reshape(const_shape![1, BN]);
            let d: Tile<i32, { [BM, BN] }> = prow_b - kpos2.broadcast(const_shape![BM, BN]);
            let mut valid: Tile<bool, { [BM, BN] }> = ge_tile(d, zero_i) & ok_b;
            if window > 0i32 {
                valid = valid & lt_tile(d, win_t);
            }
            let in_rel: Tile<bool, { [BM, BN] }> = valid & lt_tile(d, ext_t);
            let d_safe: Tile<i32, { [BM, BN] }> = select(in_rel, d, zero_i);
            let addrs: PointerTile<*const f32, { [BM, BN] }> =
                addptr_tile(rel_base, rel_off + d_safe);
            // SAFETY: unmasked lanes address rel[t, h, d] with t < t_len and
            // 0 <= d < rel_extent. (No padding value: cuTile 0.5.0 mis-broadcasts
            // scalar padding for rank-2 masked pointer loads, so masked lanes
            // are zeroed with a select instead.)
            let (bias_raw, _tok): (Tile<f32, { [BM, BN] }>, Token) = unsafe {
                load_ptr_tko(
                    addrs,
                    ordering::Relaxed,
                    Some(scope::Device),
                    Some(in_rel),
                    None,
                    None,
                    Latency::<0>,
                )
            };
            let bias: Tile<f32, { [BM, BN] }> = select(in_rel, bias_raw, zero_s);
            let sc: Tile<f32, { [BM, BN] }> = select(valid, sc + bias, neg);
            let smax: Tile<f32, { [BM] }> = reduce_max(sc, 1i32);
            let m_new: Tile<f32, { [BM, 1] }> = max_tile(m, smax.reshape(const_shape![BM, 1]));
            let alpha: Tile<f32, { [BM, 1] }> = exp(m - m_new);
            let p: Tile<f32, { [BM, BN] }> = exp(sc - m_new.broadcast(const_shape![BM, BN]));
            let psum: Tile<f32, { [BM] }> = reduce_sum(p, 1i32);
            l = l * alpha + psum.reshape(const_shape![BM, 1]);
            let v16: Tile<f16, { [1, BN, 128] }> = vp.load([kvh, jt % ring_tiles - tile_off, 0i32]);
            let vt: Tile<f16, { [BN, 128] }> = v16.reshape(const_shape![BN, 128]);
            // Keys past the last query position have not been written yet.
            let kv_ok: Tile<bool, { [BN, 1] }> = le_tile(kpos, kmax_t).reshape(const_shape![BN, 1]);
            let vt: Tile<f16, { [BN, 128] }> =
                select(kv_ok.broadcast(const_shape![BN, 128]), vt, zero_v);
            let p16: Tile<f16, { [BM, BN] }> = convert_tile(p);
            let pv: Tile<f32, { [BM, 128] }> = mma(p16, vt, zero_o);
            acc = acc * alpha.broadcast(const_shape![BM, 128]) + pv;
            m = m_new;
        }
        if last == 1i32 {
            let sk: Tile<f32, { [BM, 1] }> = qs.partition(const_shape![BM, 1]).load([qb, sink_col + h]);
            let mf: Tile<f32, { [BM, 1] }> = max_tile(m, sk);
            let a: Tile<f32, { [BM, 1] }> = exp(m - mf);
            let lt: Tile<f32, { [BM, 1] }> = l * a + exp(sk - mf);
            let norm: Tile<f32, { [BM, 1] }> = true_div(a, lt);
            let gate: Tile<f32, { [BM, 128] }> = qs
                .partition(const_shape![BM, 128])
                .load([qb, gate_chunk0 + h]);
            let one: Tile<f32, { [BM, 128] }> = constant(1.0f32, const_shape![BM, 128]);
            let sig: Tile<f32, { [BM, 128] }> = true_div(one, one + exp(zero_o - gate));
            let o: Tile<f32, { [BM, 128] }> = acc * norm.broadcast(const_shape![BM, 128]) * sig;
            let o16: Tile<f16, { [BM, 128] }> = convert_tile(o);
            let mut op = unsafe { out.partition_full_mut(const_shape![BM, 128]) };
            op.store(o16, [qb, h]);
        } else {
            let mut mp = unsafe { st_m.partition_full_mut(const_shape![BM, 1]) };
            mp.store(m, [qb, h]);
            let mut lp = unsafe { st_l.partition_full_mut(const_shape![BM, 1]) };
            lp.store(l, [qb, h]);
            let mut ap = unsafe { st_acc.partition_full_mut(const_shape![BM, 1, 128]) };
            ap.store(acc.reshape(const_shape![BM, 1, 128]), [qb, h, 0i32]);
        }
    }

    /// End (exclusive) of the "far" key tiles of a query block whose first
    /// position is `p_min`: tiles `jt` with `jt * BN + BN - 1 <= p_min -
    /// rel_extent`, which every row of the block sees unmasked (causal) and
    /// past the relative-bias extent, on a global layer.
    fn far_end(p_min: i32, rel_extent: i32, bn: i32) -> i32 {
        let e_t: Tile<i32, { [] }> = max_tile(scalar_to_tile((p_min - rel_extent + 1i32) / bn), scalar_to_tile(0i32));
        tile_to_scalar(e_t)
    }

    /// The far part of global-layer `attention_prefill`: key tiles
    /// `[seg_lo, min(seg_hi, far_end))` of each query block, with no masks and
    /// no relative bias (all keys are visible and at least `rel_extent` back).
    /// Starts from `st_*` unless `first` and always stores the online-softmax
    /// state there; `attention_prefill` with `skip_far == 1` continues from
    /// it. (A separate kernel: a second, mask-free loop inside
    /// `attention_prefill` made tileiras' code for both loops ~1.7x slower.)
    /// `occupancy = 2`: tileiras' default (8 warps, 255 registers) ran at
    /// ~77 TFLOP/s; two CTAs per SM reach ~160 on an RTX 5090.
    /// Grid: (ceil(T / BM), heads).
    #[cutile::entry(print_ir = false, optimization_hints = (sm_120 = (occupancy = 2,),))]
    unsafe fn attention_prefill_far<const BM: i32, const BN: i32>(
        q: &Tensor<f16, { [-1, -1, -1] }>,
        kc: &Tensor<f16, { [-1, -1, -1] }>,
        vc: &Tensor<f16, { [-1, -1, -1] }>,
        pos: &Tensor<i32, { [-1] }>,
        group: i32,
        rel_extent: i32,
        scale: f32,
        tile_off: f32,
        seg_lo: f32,
        seg_hi: f32,
        st_m: &Tensor<f32, { [-1, -1] }>,
        st_l: &Tensor<f32, { [-1, -1] }>,
        st_acc: &Tensor<f32, { [-1, -1, -1] }>,
        first: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let qb: i32 = pid.0;
        let h: i32 = pid.1;
        let kvh: i32 = h / group;
        let pos0: i32 = load_pos(pos);
        let tile_off: i32 = convert_scalar(tile_off);
        let seg_lo: i32 = convert_scalar(seg_lo);
        let seg_hi: i32 = convert_scalar(seg_hi);
        let jt1_t: Tile<i32, { [] }> =
            min_tile(scalar_to_tile(far_end(pos0 + qb * BM, rel_extent, BN)), scalar_to_tile(seg_hi));
        let jt1: i32 = tile_to_scalar(jt1_t);
        let q16: Tile<f16, { [BM, 1, 128] }> =
            q.partition(const_shape![BM, 1, 128]).load([qb, h, 0i32]);
        let qt: Tile<f16, { [BM, 128] }> = q16.reshape(const_shape![BM, 128]);
        let kp = kc.partition(const_shape![1, BN, 128]);
        let vp = vc.partition(const_shape![1, BN, 128]);
        let zero_s: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        let zero_o: Tile<f32, { [BM, 128] }> = constant(0.0f32, const_shape![BM, 128]);
        let scale_t: Tile<f32, { [BM, BN] }> = broadcast_scalar(scale, const_shape![BM, BN]);
        let mut m: Tile<f32, { [BM, 1] }> = constant(-1.0e30f32, const_shape![BM, 1]);
        let mut l: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]);
        let mut acc: Tile<f32, { [BM, 128] }> = constant(0.0f32, const_shape![BM, 128]);
        if first == 0i32 {
            m = st_m.partition(const_shape![BM, 1]).load([qb, h]);
            l = st_l.partition(const_shape![BM, 1]).load([qb, h]);
            let a3: Tile<f32, { [BM, 1, 128] }> =
                st_acc.partition(const_shape![BM, 1, 128]).load([qb, h, 0i32]);
            acc = a3.reshape(const_shape![BM, 128]);
        }
        for jt in seg_lo..jt1 {
            let k16: Tile<f16, { [1, BN, 128] }> = kp.load([kvh, jt - tile_off, 0i32]);
            let kt: Tile<f16, { [BN, 128] }> = k16.reshape(const_shape![BN, 128]);
            let sc: Tile<f32, { [BM, BN] }> = mma(qt, kt.transpose(), zero_s);
            let sc: Tile<f32, { [BM, BN] }> = sc * scale_t;
            let smax: Tile<f32, { [BM] }> = reduce_max(sc, 1i32);
            let m_new: Tile<f32, { [BM, 1] }> = max_tile(m, smax.reshape(const_shape![BM, 1]));
            let alpha: Tile<f32, { [BM, 1] }> = exp(m - m_new);
            let p: Tile<f32, { [BM, BN] }> = exp(sc - m_new.broadcast(const_shape![BM, BN]));
            let psum: Tile<f32, { [BM] }> = reduce_sum(p, 1i32);
            l = l * alpha + psum.reshape(const_shape![BM, 1]);
            let v16: Tile<f16, { [1, BN, 128] }> = vp.load([kvh, jt - tile_off, 0i32]);
            let vt: Tile<f16, { [BN, 128] }> = v16.reshape(const_shape![BN, 128]);
            let p16: Tile<f16, { [BM, BN] }> = convert_tile(p);
            let pv: Tile<f32, { [BM, 128] }> = mma(p16, vt, zero_o);
            acc = acc * alpha.broadcast(const_shape![BM, 128]) + pv;
            m = m_new;
        }
        let mut mp = unsafe { st_m.partition_full_mut(const_shape![BM, 1]) };
        mp.store(m, [qb, h]);
        let mut lp = unsafe { st_l.partition_full_mut(const_shape![BM, 1]) };
        lp.store(l, [qb, h]);
        let mut ap = unsafe { st_acc.partition_full_mut(const_shape![BM, 1, 128]) };
        ap.store(acc.reshape(const_shape![BM, 1, 128]), [qb, h, 0i32]);
    }

    /// Split-K variant of `attention_prefill_far` for one segment: CTA
    /// `(qb, h, z)` covers far key tiles `[seg_lo + z * split_tiles, ...)`
    /// up to `seg_hi` and `far_end` of query block `qb` (cache tile
    /// `jt - tile_off`), and stores its partial online-softmax state (`m`,
    /// `l`, unnormalized `acc`) at row block `z * qb_stride + qb` of `part_*`
    /// (an empty range stores `m = -1e30, l = 0, acc = 0`), slot
    /// `slot0 + z` of `part_*` (row block `(slot0 + z) * qb_stride + qb`),
    /// so several segments can fill slots before one merge.
    /// `attention_far_merge` folds the slots into the running state.
    /// Splitting along keys keeps all SMs busy when few query blocks see a
    /// long context (an append at depth), and evens out the last wave of a
    /// long chunk. Grid: (ceil(T / BM), heads, splits).
    /// (Reading the int8 cache directly, dequantizing in registers, ran at
    /// 0.55-0.7x of this kernel's speed in cuTile 0.5, with or without
    /// moving the scales outside the MMAs; see src/inkling/TODO.md,
    /// "Long-context prefill".)
    #[cutile::entry(print_ir = false, optimization_hints = (sm_120 = (occupancy = 2,),))]
    unsafe fn attention_prefill_far_split<const BM: i32, const BN: i32>(
        q: &Tensor<f16, { [-1, -1, -1] }>,
        kc: &Tensor<f16, { [-1, -1, -1] }>,
        vc: &Tensor<f16, { [-1, -1, -1] }>,
        pos: &Tensor<i32, { [-1] }>,
        group: i32,
        rel_extent: i32,
        scale: f32,
        tile_off: f32,
        seg_lo: f32,
        seg_hi: f32,
        split_tiles: f32,
        slot0: f32,
        qb_stride: f32,
        part_m: &Tensor<f32, { [-1, -1] }>,
        part_l: &Tensor<f32, { [-1, -1] }>,
        part_acc: &Tensor<f32, { [-1, -1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let qb: i32 = pid.0;
        let h: i32 = pid.1;
        let z: i32 = pid.2;
        let kvh: i32 = h / group;
        let pos0: i32 = load_pos(pos);
        // f32 like `t_len` (see `engine::hint_free`).
        let tile_off: i32 = convert_scalar(tile_off);
        let seg_lo: i32 = convert_scalar(seg_lo);
        let seg_hi: i32 = convert_scalar(seg_hi);
        let split_tiles: i32 = convert_scalar(split_tiles);
        let qb_stride: i32 = convert_scalar(qb_stride);
        let slot0: i32 = convert_scalar(slot0);
        let lo: i32 = seg_lo + z * split_tiles;
        let e_t: Tile<i32, { [] }> =
            min_tile(scalar_to_tile(far_end(pos0 + qb * BM, rel_extent, BN)), scalar_to_tile(seg_hi));
        let hi_t: Tile<i32, { [] }> = min_tile(e_t, scalar_to_tile(lo + split_tiles));
        let hi: i32 = tile_to_scalar(hi_t);
        let q16: Tile<f16, { [BM, 1, 128] }> =
            q.partition(const_shape![BM, 1, 128]).load([qb, h, 0i32]);
        let qt: Tile<f16, { [BM, 128] }> = q16.reshape(const_shape![BM, 128]);
        let kp = kc.partition(const_shape![1, BN, 128]);
        let vp = vc.partition(const_shape![1, BN, 128]);
        let zero_s: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        let zero_o: Tile<f32, { [BM, 128] }> = constant(0.0f32, const_shape![BM, 128]);
        let scale_t: Tile<f32, { [BM, BN] }> = broadcast_scalar(scale, const_shape![BM, BN]);
        let mut m: Tile<f32, { [BM, 1] }> = constant(-1.0e30f32, const_shape![BM, 1]);
        let mut l: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]);
        let mut acc: Tile<f32, { [BM, 128] }> = constant(0.0f32, const_shape![BM, 128]);
        for jt in lo..hi {
            let k16: Tile<f16, { [1, BN, 128] }> = kp.load([kvh, jt - tile_off, 0i32]);
            let kt: Tile<f16, { [BN, 128] }> = k16.reshape(const_shape![BN, 128]);
            let sc: Tile<f32, { [BM, BN] }> = mma(qt, kt.transpose(), zero_s);
            let sc: Tile<f32, { [BM, BN] }> = sc * scale_t;
            let smax: Tile<f32, { [BM] }> = reduce_max(sc, 1i32);
            let m_new: Tile<f32, { [BM, 1] }> = max_tile(m, smax.reshape(const_shape![BM, 1]));
            let alpha: Tile<f32, { [BM, 1] }> = exp(m - m_new);
            let p: Tile<f32, { [BM, BN] }> = exp(sc - m_new.broadcast(const_shape![BM, BN]));
            let psum: Tile<f32, { [BM] }> = reduce_sum(p, 1i32);
            l = l * alpha + psum.reshape(const_shape![BM, 1]);
            let v16: Tile<f16, { [1, BN, 128] }> = vp.load([kvh, jt - tile_off, 0i32]);
            let vt: Tile<f16, { [BN, 128] }> = v16.reshape(const_shape![BN, 128]);
            let p16: Tile<f16, { [BM, BN] }> = convert_tile(p);
            let pv: Tile<f32, { [BM, 128] }> = mma(p16, vt, zero_o);
            acc = acc * alpha.broadcast(const_shape![BM, 128]) + pv;
            m = m_new;
        }
        let row: i32 = (slot0 + z) * qb_stride + qb;
        let mut mp = unsafe { part_m.partition_full_mut(const_shape![BM, 1]) };
        mp.store(m, [row, h]);
        let mut lp = unsafe { part_l.partition_full_mut(const_shape![BM, 1]) };
        lp.store(l, [row, h]);
        let mut ap = unsafe { part_acc.partition_full_mut(const_shape![BM, 1, 128]) };
        ap.store(acc.reshape(const_shape![BM, 1, 128]), [row, h, 0i32]);
    }


    /// Folds the `splits` partial states of `attention_prefill_far_split`
    /// (row block `z * qb_stride + qb`) and, unless `first`, the running
    /// state `in_*` into `st_*` (row block `qb`), for the next segment or
    /// `attention_prefill` to continue from. Grid: (ceil(T / BM), heads,
    /// 128 / CW).
    #[cutile::entry(print_ir = false)]
    unsafe fn attention_far_merge<const BM: i32, const CW: i32>(
        part_m: &Tensor<f32, { [-1, -1] }>,
        part_l: &Tensor<f32, { [-1, -1] }>,
        part_acc: &Tensor<f32, { [-1, -1, -1] }>,
        splits: f32,
        qb_stride: f32,
        in_m: &Tensor<f32, { [-1, -1] }>,
        in_l: &Tensor<f32, { [-1, -1] }>,
        in_acc: &Tensor<f32, { [-1, -1, -1] }>,
        st_m: &Tensor<f32, { [-1, -1] }>,
        st_l: &Tensor<f32, { [-1, -1] }>,
        st_acc: &Tensor<f32, { [-1, -1, -1] }>,
        first: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let qb: i32 = pid.0;
        let h: i32 = pid.1;
        // Channel slice `pid.2` of CW (the grid's z = 128 / CW): every CTA
        // runs the same m / l recurrence, so the slices merge exactly as one
        // CTA over all channels would; slice 0 stores m and l.
        let cz: i32 = pid.2;
        let splits: i32 = convert_scalar(splits);
        let qb_stride: i32 = convert_scalar(qb_stride);
        let pmp = part_m.partition(const_shape![BM, 1]);
        let plp = part_l.partition(const_shape![BM, 1]);
        let pap = part_acc.partition(const_shape![BM, 1, CW]);
        // The running state is read from `in_*` and written to `st_*`, two
        // different buffers: loading and storing the same state tensor in
        // this short kernel gave wrong accumulators now and then (a
        // read/write race inside the CTA; the long-running chained kernels
        // load and store theirs without trouble).
        let mut m: Tile<f32, { [BM] }> = constant(-1.0e30f32, const_shape![BM]);
        let mut l: Tile<f32, { [BM] }> = constant(0.0f32, const_shape![BM]);
        let mut acc: Tile<f32, { [BM, CW] }> = constant(0.0f32, const_shape![BM, CW]);
        if first == 0i32 {
            let m2: Tile<f32, { [BM, 1] }> = in_m.partition(const_shape![BM, 1]).load([qb, h]);
            let l2: Tile<f32, { [BM, 1] }> = in_l.partition(const_shape![BM, 1]).load([qb, h]);
            m = m2.reshape(const_shape![BM]);
            l = l2.reshape(const_shape![BM]);
            let s3: Tile<f32, { [BM, 1, CW] }> =
                in_acc.partition(const_shape![BM, 1, CW]).load([qb, h, cz]);
            acc = s3.reshape(const_shape![BM, CW]);
        }
        for z in 0i32..splits {
            let row: i32 = z * qb_stride + qb;
            let mz: Tile<f32, { [BM, 1] }> = pmp.load([row, h]);
            let lz: Tile<f32, { [BM, 1] }> = plp.load([row, h]);
            let mz: Tile<f32, { [BM] }> = mz.reshape(const_shape![BM]);
            let lz: Tile<f32, { [BM] }> = lz.reshape(const_shape![BM]);
            let a3: Tile<f32, { [BM, 1, CW] }> = pap.load([row, h, cz]);
            let az: Tile<f32, { [BM, CW] }> = a3.reshape(const_shape![BM, CW]);
            let m_new: Tile<f32, { [BM] }> = max_tile(m, mz);
            let a: Tile<f32, { [BM] }> = exp(m - m_new);
            let b: Tile<f32, { [BM] }> = exp(mz - m_new);
            l = l * a + lz * b;
            let a2: Tile<f32, { [BM, 1] }> = a.reshape(const_shape![BM, 1]);
            let b2: Tile<f32, { [BM, 1] }> = b.reshape(const_shape![BM, 1]);
            acc = acc * a2.broadcast(const_shape![BM, CW]) + az * b2.broadcast(const_shape![BM, CW]);
            m = m_new;
        }
        let m: Tile<f32, { [BM, 1] }> = m.reshape(const_shape![BM, 1]);
        let l: Tile<f32, { [BM, 1] }> = l.reshape(const_shape![BM, 1]);
        if cz == 0i32 {
            let mut mp = unsafe { st_m.partition_full_mut(const_shape![BM, 1]) };
            mp.store(m, [qb, h]);
            let mut lp = unsafe { st_l.partition_full_mut(const_shape![BM, 1]) };
            lp.store(l, [qb, h]);
        }
        let mut ap = unsafe { st_acc.partition_full_mut(const_shape![BM, 1, CW]) };
        ap.store(acc.reshape(const_shape![BM, 1, CW]), [qb, h, cz]);
    }

    /// `kv_dequant` for the key and the value cache in one launch.
    /// Grid: (kv_heads, tiles).
    #[cutile::entry(print_ir = false)]
    unsafe fn kv_dequant_kv<const BN: i32>(
        out_k: &Tensor<f16, { [-1, -1, -1] }>,
        out_v: &Tensor<f16, { [-1, -1, -1] }>,
        codes_k: &Tensor<i8, { [-1, -1, -1] }>,
        scales_k: &Tensor<f16, { [-1, -1, -1] }>,
        codes_v: &Tensor<i8, { [-1, -1, -1] }>,
        scales_v: &Tensor<f16, { [-1, -1, -1] }>,
        tile0: f32,
    ) {
        let tile0: i32 = convert_scalar(tile0);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let ck: Tile<i8, { [1, BN, 128] }> = codes_k.partition(const_shape![1, BN, 128]).load([pid.0, tile0 + pid.1, 0i32]);
        let sk: Tile<f16, { [1, BN, 2] }> = scales_k.partition(const_shape![1, BN, 2]).load([pid.0, tile0 + pid.1, 0i32]);
        let cv: Tile<i8, { [1, BN, 128] }> = codes_v.partition(const_shape![1, BN, 128]).load([pid.0, tile0 + pid.1, 0i32]);
        let sv: Tile<f16, { [1, BN, 2] }> = scales_v.partition(const_shape![1, BN, 2]).load([pid.0, tile0 + pid.1, 0i32]);
        let k: Tile<f16, { [BN, 128] }> = dequant_kv::<BN>(ck, sk);
        let v: Tile<f16, { [BN, 128] }> = dequant_kv::<BN>(cv, sv);
        let mut kp = unsafe { out_k.partition_full_mut(const_shape![1, BN, 128]) };
        kp.store(k.reshape(const_shape![1, BN, 128]), [pid.0, pid.1, 0i32]);
        let mut vp = unsafe { out_v.partition_full_mut(const_shape![1, BN, 128]) };
        vp.store(v.reshape(const_shape![1, BN, 128]), [pid.0, pid.1, 0i32]);
    }

    /// Dequantizes logical key tiles `[tile0, tile0 + grid.1)` of an int8
    /// cache pair (`kv_conv_cache` with `q8 == 1`) into the f16 scratch
    /// `out`, tile `jt - tile0`, for one segment of `attention_prefill`.
    /// Grid: (kv_heads, tiles).
    #[cutile::entry(print_ir = false)]
    unsafe fn kv_dequant<const BN: i32>(
        out: &Tensor<f16, { [-1, -1, -1] }>,
        codes: &Tensor<i8, { [-1, -1, -1] }>,
        scales: &Tensor<f16, { [-1, -1, -1] }>,
        tile0: f32,
    ) {
        // f32 like `t_len` (see `engine::hint_free`).
        let tile0: i32 = convert_scalar(tile0);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c: Tile<i8, { [1, BN, 128] }> = codes.partition(const_shape![1, BN, 128]).load([pid.0, tile0 + pid.1, 0i32]);
        let sc: Tile<f16, { [1, BN, 2] }> = scales.partition(const_shape![1, BN, 2]).load([pid.0, tile0 + pid.1, 0i32]);
        let v: Tile<f16, { [BN, 128] }> = dequant_kv::<BN>(c, sc);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BN, 128]) };
        op.store(v.reshape(const_shape![1, BN, 128]), [pid.0, pid.1, 0i32]);
    }

    /// `Inkling2LoopTopKRouter`: sigmoid scores, top-k over
    /// `score + e_score_correction_bias`, weights renormalized over the chosen
    /// experts and scaled by `route_scale`. Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn route_topk(
        idx_out: &Tensor<i32, { [-1, -1] }>,
        w_out: &Tensor<f32, { [-1, -1] }>,
        logits: &Tensor<f32, { [-1, -1] }>,
        bias: &Tensor<f32, { [-1] }>,
        route_scale: f32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { idx_out.set_token(tok); w_out.set_token(tok); logits.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let lg: Tile<f32, { [1, 128] }> = logits.partition(const_shape![1, 128]).load([t, 0i32]);
        let lg: Tile<f32, { [128] }> = lg.reshape(const_shape![128]);
        let one: Tile<f32, { [128] }> = constant(1.0f32, const_shape![128]);
        let zero: Tile<f32, { [128] }> = constant(0.0f32, const_shape![128]);
        let sc: Tile<f32, { [128] }> = true_div(one, one + exp(zero - lg));
        let b: Tile<f32, { [128] }> = bias.partition(const_shape![128]).load([0i32]);
        let sel: Tile<f32, { [128] }> = sc + b;
        // Rank of each expert in one step (no serial arg-max loop): the
        // number that beat it (higher score, or equal with a lower index),
        // so ranks 0..8 are the top 8 in the order the loop picked them.
        let lane: Tile<i32, { [128] }> = iota(const_shape![128]);
        let si: Tile<f32, { [128, 128] }> = sel.reshape(const_shape![128, 1]).broadcast(const_shape![128, 128]);
        let sj: Tile<f32, { [128, 128] }> = sel.reshape(const_shape![1, 128]).broadcast(const_shape![128, 128]);
        let li: Tile<i32, { [128, 128] }> = lane.reshape(const_shape![128, 1]).broadcast(const_shape![128, 128]);
        let lj: Tile<i32, { [128, 128] }> = lane.reshape(const_shape![1, 128]).broadcast(const_shape![128, 128]);
        let one2: Tile<i32, { [128, 128] }> = constant(1i32, const_shape![128, 128]);
        let zero2: Tile<i32, { [128, 128] }> = constant(0i32, const_shape![128, 128]);
        let gt: Tile<i32, { [128, 128] }> = select(gt_tile(sj, si), one2, zero2);
        let tie: Tile<i32, { [128, 128] }> = select(lt_tile(lj, li), one2, zero2);
        let tie: Tile<i32, { [128, 128] }> = select(eq_tile(sj, si), tie, zero2);
        let rank: Tile<i32, { [128] }> = reduce_sum(gt + tie, 1i32);
        let k1: Tile<i32, { [8] }> = iota(const_shape![8]);
        let k8: Tile<i32, { [8, 128] }> = k1.reshape(const_shape![8, 1]).broadcast(const_shape![8, 128]);
        let r8: Tile<i32, { [8, 128] }> = rank.reshape(const_shape![1, 128]).broadcast(const_shape![8, 128]);
        let hit8: Tile<bool, { [8, 128] }> = eq_tile(r8, k8);
        let l8: Tile<i32, { [8, 128] }> = lane.reshape(const_shape![1, 128]).broadcast(const_shape![8, 128]);
        let sc8: Tile<f32, { [8, 128] }> = sc.reshape(const_shape![1, 128]).broadcast(const_shape![8, 128]);
        let zi8: Tile<i32, { [8, 128] }> = constant(0i32, const_shape![8, 128]);
        let zf8: Tile<f32, { [8, 128] }> = constant(0.0f32, const_shape![8, 128]);
        let ids8: Tile<i32, { [8] }> = reduce_sum(select(hit8, l8, zi8), 1i32);
        let ws8: Tile<f32, { [8] }> = reduce_sum(select(hit8, sc8, zf8), 1i32);
        let wsum: Tile<f32, { [1] }> = reduce_sum(ws8, 0i32);
        let wsum_s: f32 = tile_to_scalar(wsum.reshape(const_shape![]));
        let wsum: f32 = wsum_s + 1.0e-20f32;
        let f: f32 = route_scale / wsum;
        let fb: Tile<f32, { [8] }> = broadcast_scalar(f, const_shape![8]);
        let ws8: Tile<f32, { [8] }> = ws8 * fb;
        let mut ip = unsafe { idx_out.partition_full_mut(const_shape![1, 8]) };
        let mut wp = unsafe { w_out.partition_full_mut(const_shape![1, 8]) };
        ip.store(ids8.reshape(const_shape![1, 8]), [t, 0i32]);
        wp.store(ws8.reshape(const_shape![1, 8]), [t, 0i32]);
    }

    /// `softcap(g, gate_cap) * sigmoid(g) * softcap(u, up_cap)` for the
    /// interleaved (gate, up) row pairs of a `[BR]` gate_up accumulator.
    fn softcapped_swiglu<const BR: i32, const HBR: i32>(
        acc: Tile<f32, { [BR] }>,
        gate_cap: f32,
        up_cap: f32,
    ) -> Tile<f32, { [HBR] }> {
        let acc2: Tile<f32, { [HBR, 2] }> = acc.reshape(const_shape![HBR, 2]);
        let col: Tile<i32, { [2] }> = iota(const_shape![2]);
        let col: Tile<i32, { [1, 2] }> = col.reshape(const_shape![1, 2]);
        let col: Tile<i32, { [HBR, 2] }> = col.broadcast(const_shape![HBR, 2]);
        let zero_i: Tile<i32, { [HBR, 2] }> = constant(0i32, const_shape![HBR, 2]);
        let zero2: Tile<f32, { [HBR, 2] }> = constant(0.0f32, const_shape![HBR, 2]);
        let is_gate: Tile<bool, { [HBR, 2] }> = eq_tile(col, zero_i);
        let g: Tile<f32, { [HBR] }> = reduce_sum(select(is_gate, acc2, zero2), 1i32);
        let u: Tile<f32, { [HBR] }> = reduce_sum(select(is_gate, zero2, acc2), 1i32);
        let gc: Tile<f32, { [HBR] }> = broadcast_scalar(gate_cap, const_shape![HBR]);
        let uc: Tile<f32, { [HBR] }> = broadcast_scalar(up_cap, const_shape![HBR]);
        let one: Tile<f32, { [HBR] }> = constant(1.0f32, const_shape![HBR]);
        let zero: Tile<f32, { [HBR] }> = constant(0.0f32, const_shape![HBR]);
        let sig: Tile<f32, { [HBR] }> = true_div(one, one + exp(zero - g));
        let gcap: Tile<f32, { [HBR] }> = tanh(true_div(g, gc)) * gc;
        let ucap: Tile<f32, { [HBR] }> = tanh(true_div(u, uc)) * uc;
        gcap * sig * ucap
    }

    /// Expert assignment `a = order[pid.0]` of token `a / top_k` and its expert.
    fn assignment(
        order: &Tensor<i32, { [-1] }>,
        idx: &Tensor<i32, { [-1] }>,
        slot: i32,
    ) -> (i32, i32) {
        let a_t: Tile<i32, { [1] }> = order.partition(const_shape![1]).load([slot]);
        let a: i32 = tile_to_scalar(a_t.reshape(const_shape![]));
        let e_t: Tile<i32, { [1] }> = idx.partition(const_shape![1]).load([a]);
        let e: i32 = tile_to_scalar(e_t.reshape(const_shape![]));
        (a, e)
    }

    /// NVFP4 expert gate_up GEMV + softcapped SwiGLU, one expert assignment
    /// per CTA row: dequantizes `E2M1 * e4m3 block scale (per 16) * per-expert
    /// factor` on the fly. Weight rows are the checkpoint's interleaved
    /// (gate_i, up_i) pairs. Grid: (assignments, rows_per_expert / BR).
    // occupancy = 4: 29 -> 22 us at decode shape (`inkling_gemv_bench --moe`).
    #[cutile::entry(print_ir = false, optimization_hints = (sm_120 = (occupancy = 4,),))]
    unsafe fn moe_up_nvfp4<
        const BR: i32,
        const HBR: i32,
        const BK: i32,
        const BKP: i32,
        const BKS: i32,
        const LAT: i32,
    >(
        act: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        order: &Tensor<i32, { [-1] }>,
        idx: &Tensor<i32, { [-1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g: &Tensor<f32, { [-1] }>,
        top_k: i32,
        row_tiles_per_expert: i32,
        k_tiles: i32,
        gate_cap: f32,
        up_cap: f32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { act.set_token(tok); x.set_token(tok); order.set_token(tok); idx.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let (a, e): (i32, i32) = assignment(order, idx, pid.0);
        let t: i32 = a / top_k;
        let rt: i32 = e * row_tiles_per_expert + pid.1;
        let wp = w.partition(const_shape![BR, BKP]);
        let sp = s.partition(const_shape![BR, BKS]);
        let xp = x.partition(const_shape![1, BK]);
        // Dot each 16-value block first, then apply its scale.
        let mut acc: Tile<f32, { [BR, BKS] }> = constant(0.0f32, const_shape![BR, BKS]);
        for kk in 0i32..k_tiles {
            let packed: Tile<f4e2m1fnx2, { [BR, BKP] }> = wp.load_pipelined::<LAT>([rt, kk]);
            let codes: Tile<f4e2m1fn, { [BR, BK] }> = packed.unpack(const_shape![BR, BK]);
            let wv: Tile<f32, { [BR, BK] }> = convert_tile(codes);
            let sc8: Tile<f8e4m3fn, { [BR, BKS] }> = sp.load_pipelined::<LAT>([rt, kk]);
            let sc: Tile<f32, { [BR, BKS] }> = convert_tile(sc8);
            let x16: Tile<f16, { [1, BK] }> = xp.load([t, kk]);
            let xv: Tile<f32, { [1, BK] }> = convert_tile(x16);
            let p: Tile<f32, { [BR, BK] }> = wv * xv.broadcast(const_shape![BR, BK]);
            let p3: Tile<f32, { [BR, BKS, 16] }> = p.reshape(const_shape![BR, BKS, 16]);
            let blk: Tile<f32, { [BR, BKS] }> = reduce_sum(p3, 2i32);
            acc = acc + blk * sc;
        }
        let acc: Tile<f32, { [BR] }> = reduce_sum(acc, 1i32);
        let gf_t: Tile<f32, { [1] }> = g.partition(const_shape![1]).load([e]);
        let gf: f32 = tile_to_scalar(gf_t.reshape(const_shape![]));
        let acc: Tile<f32, { [BR] }> = acc * broadcast_scalar(gf, const_shape![BR]);
        let y: Tile<f32, { [HBR] }> = softcapped_swiglu::<BR, HBR>(acc, gate_cap, up_cap);
        let y16: Tile<f16, { [HBR] }> = convert_tile(y);
        let mut op = unsafe { act.partition_full_mut(const_shape![1, HBR]) };
        op.store(y16.reshape(const_shape![1, HBR]), [a, pid.1]);
    }

    /// MXFP8 expert gate_up GEMV + softcapped SwiGLU: `e4m3 * 2^(e8m0 - 127)`
    /// per 32 values. Grid: (assignments, rows_per_expert / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_up_mxfp8<const BR: i32, const HBR: i32, const BK: i32, const BKS: i32, const LAT: i32>(
        act: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        order: &Tensor<i32, { [-1] }>,
        idx: &Tensor<i32, { [-1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        s: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        top_k: i32,
        row_tiles_per_expert: i32,
        k_tiles: i32,
        gate_cap: f32,
        up_cap: f32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { act.set_token(tok); x.set_token(tok); order.set_token(tok); idx.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let (a, e): (i32, i32) = assignment(order, idx, pid.0);
        let t: i32 = a / top_k;
        let rt: i32 = e * row_tiles_per_expert + pid.1;
        let wp = w.partition(const_shape![BR, BK]);
        let sp = s.partition(const_shape![BR, BKS]);
        let xp = x.partition(const_shape![1, BK]);
        let mut acc: Tile<f32, { [BR, BKS] }> = constant(0.0f32, const_shape![BR, BKS]);
        for kk in 0i32..k_tiles {
            let w8: Tile<f8e4m3fn, { [BR, BK] }> = wp.load_pipelined::<LAT>([rt, kk]);
            let wv: Tile<f32, { [BR, BK] }> = convert_tile(w8);
            let sc8: Tile<f8e8m0fnu, { [BR, BKS] }> = sp.load_pipelined::<LAT>([rt, kk]);
            let sc: Tile<f32, { [BR, BKS] }> = convert_tile(sc8);
            let x16: Tile<f16, { [1, BK] }> = xp.load([t, kk]);
            let xv: Tile<f32, { [1, BK] }> = convert_tile(x16);
            let p: Tile<f32, { [BR, BK] }> = wv * xv.broadcast(const_shape![BR, BK]);
            let p3: Tile<f32, { [BR, BKS, 32] }> = p.reshape(const_shape![BR, BKS, 32]);
            let blk: Tile<f32, { [BR, BKS] }> = reduce_sum(p3, 2i32);
            acc = acc + blk * sc;
        }
        let acc: Tile<f32, { [BR] }> = reduce_sum(acc, 1i32);
        let y: Tile<f32, { [HBR] }> = softcapped_swiglu::<BR, HBR>(acc, gate_cap, up_cap);
        let y16: Tile<f16, { [HBR] }> = convert_tile(y);
        let mut op = unsafe { act.partition_full_mut(const_shape![1, HBR]) };
        op.store(y16.reshape(const_shape![1, HBR]), [a, pid.1]);
    }

    /// NVFP4 expert down-projection GEMV (one assignment per CTA row), f32
    /// output per assignment. Grid: (assignments, hidden / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_down_nvfp4<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32, const LAT: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        act: &Tensor<f16, { [-1, -1] }>,
        order: &Tensor<i32, { [-1] }>,
        idx: &Tensor<i32, { [-1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g: &Tensor<f32, { [-1] }>,
        row_tiles_per_expert: i32,
        k_tiles: i32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); act.set_token(tok); order.set_token(tok); idx.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let (a, e): (i32, i32) = assignment(order, idx, pid.0);
        let rt: i32 = e * row_tiles_per_expert + pid.1;
        let wp = w.partition(const_shape![BR, BKP]);
        let sp = s.partition(const_shape![BR, BKS]);
        let xp = act.partition(const_shape![1, BK]);
        // Dot each 16-value block first, then apply its scale.
        let mut acc: Tile<f32, { [BR, BKS] }> = constant(0.0f32, const_shape![BR, BKS]);
        for kk in 0i32..k_tiles {
            let packed: Tile<f4e2m1fnx2, { [BR, BKP] }> = wp.load_pipelined::<LAT>([rt, kk]);
            let codes: Tile<f4e2m1fn, { [BR, BK] }> = packed.unpack(const_shape![BR, BK]);
            let wv: Tile<f32, { [BR, BK] }> = convert_tile(codes);
            let sc8: Tile<f8e4m3fn, { [BR, BKS] }> = sp.load_pipelined::<LAT>([rt, kk]);
            let sc: Tile<f32, { [BR, BKS] }> = convert_tile(sc8);
            let x16: Tile<f16, { [1, BK] }> = xp.load([a, kk]);
            let xv: Tile<f32, { [1, BK] }> = convert_tile(x16);
            let p: Tile<f32, { [BR, BK] }> = wv * xv.broadcast(const_shape![BR, BK]);
            let p3: Tile<f32, { [BR, BKS, 16] }> = p.reshape(const_shape![BR, BKS, 16]);
            let blk: Tile<f32, { [BR, BKS] }> = reduce_sum(p3, 2i32);
            acc = acc + blk * sc;
        }
        let acc: Tile<f32, { [BR] }> = reduce_sum(acc, 1i32);
        let gf_t: Tile<f32, { [1] }> = g.partition(const_shape![1]).load([e]);
        let gf: f32 = tile_to_scalar(gf_t.reshape(const_shape![]));
        let acc: Tile<f32, { [BR] }> = acc * broadcast_scalar(gf, const_shape![BR]);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BR]) };
        op.store(acc.reshape(const_shape![1, BR]), [a, pid.1]);
    }

    /// The first of the `n_assign` assignments (`idx`, padded to `NA`)
    /// that routes to expert `e`.
    fn first_assignment<const NA: i32>(idx: &Tensor<i32, { [-1] }>, e: i32, n_assign: i32) -> i32 {
        let ids: Tile<i32, { [NA] }> = idx.partition(const_shape![NA]).load([0i32]);
        let lane: Tile<i32, { [NA] }> = iota(const_shape![NA]);
        let n_t: Tile<i32, { [NA] }> = broadcast_scalar(n_assign, const_shape![NA]);
        let e_t: Tile<i32, { [NA] }> = broadcast_scalar(e, const_shape![NA]);
        let big: Tile<i32, { [NA] }> = constant(2147483647i32, const_shape![NA]);
        let cand: Tile<i32, { [NA] }> = select(lt_tile(lane, n_t) & eq_tile(ids, e_t), lane, big);
        let f: Tile<i32, { [1] }> = reduce_min(cand, 0i32);
        tile_to_scalar(f.reshape(const_shape![]))
    }

    /// `softcapped_swiglu` of every row of `acc` (`[NT, BR]`, interleaved
    /// gate/up columns).
    fn softcapped_swiglu_rows<const NT: i32, const BR: i32, const HBR: i32>(
        acc: Tile<f32, { [NT, BR] }>,
        gate_cap: f32,
        up_cap: f32,
    ) -> Tile<f32, { [NT, HBR] }> {
        let acc3: Tile<f32, { [NT, HBR, 2] }> = acc.reshape(const_shape![NT, HBR, 2]);
        let col: Tile<i32, { [2] }> = iota(const_shape![2]);
        let col: Tile<i32, { [1, 1, 2] }> = col.reshape(const_shape![1, 1, 2]);
        let col: Tile<i32, { [NT, HBR, 2] }> = col.broadcast(const_shape![NT, HBR, 2]);
        let zero_i: Tile<i32, { [NT, HBR, 2] }> = constant(0i32, const_shape![NT, HBR, 2]);
        let zero3: Tile<f32, { [NT, HBR, 2] }> = constant(0.0f32, const_shape![NT, HBR, 2]);
        let is_gate: Tile<bool, { [NT, HBR, 2] }> = eq_tile(col, zero_i);
        let g: Tile<f32, { [NT, HBR] }> = reduce_sum(select(is_gate, acc3, zero3), 2i32);
        let u: Tile<f32, { [NT, HBR] }> = reduce_sum(select(is_gate, zero3, acc3), 2i32);
        let gc: Tile<f32, { [NT, HBR] }> = broadcast_scalar(gate_cap, const_shape![NT, HBR]);
        let uc: Tile<f32, { [NT, HBR] }> = broadcast_scalar(up_cap, const_shape![NT, HBR]);
        let one: Tile<f32, { [NT, HBR] }> = constant(1.0f32, const_shape![NT, HBR]);
        let zero: Tile<f32, { [NT, HBR] }> = constant(0.0f32, const_shape![NT, HBR]);
        let sig: Tile<f32, { [NT, HBR] }> = true_div(one, one + exp(zero - g));
        let gcap: Tile<f32, { [NT, HBR] }> = tanh(true_div(g, gc)) * gc;
        let ucap: Tile<f32, { [NT, HBR] }> = tanh(true_div(u, uc)) * uc;
        gcap * sig * ucap
    }

    /// An NVFP4 weight tile `[BR, BK]` dequantized to f16 (exact: an E2M1
    /// code times an e4m3 scale fits f16's mantissa; the per-expert factor
    /// is applied to the result).
    fn nvfp4_tile_f16<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32, const LAT: i32>(
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        rt: i32,
        kk: i32,
    ) -> Tile<f16, { [BR, BK] }> {
        let packed: Tile<f4e2m1fnx2, { [BR, BKP] }> = w.partition(const_shape![BR, BKP]).load_pipelined::<LAT>([rt, kk]);
        let codes: Tile<f4e2m1fn, { [BR, BK] }> = packed.unpack(const_shape![BR, BK]);
        let wv: Tile<f32, { [BR, BK] }> = convert_tile(codes);
        let sc8: Tile<f8e4m3fn, { [BR, BKS] }> = s.partition(const_shape![BR, BKS]).load_pipelined::<LAT>([rt, kk]);
        let sc: Tile<f32, { [BR, BKS] }> = convert_tile(sc8);
        let sc3: Tile<f32, { [BR, BKS, 1] }> = sc.reshape(const_shape![BR, BKS, 1]);
        let w3: Tile<f32, { [BR, BKS, 16] }> = wv.reshape(const_shape![BR, BKS, 16]);
        let w3: Tile<f32, { [BR, BKS, 16] }> = w3 * sc3.broadcast(const_shape![BR, BKS, 16]);
        let wd: Tile<f32, { [BR, BK] }> = w3.reshape(const_shape![BR, BK]);
        convert_tile(wd)
    }

    /// Expert-deduplicated NVFP4 gate_up + softcapped SwiGLU for a verify
    /// block of `NT` tokens: the CTA of an expert's first assignment `f`
    /// dequantizes each weight tile once and multiplies it with every token
    /// row of `x` (tensor cores), writing all `NT` rows to region `f` of
    /// `act` (rows `f * NT ..`; rows of tokens not routed to the expert are
    /// unused). Other assignments' CTAs exit. Grid: (assignments, 2I / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_up_nvfp4_dedup<
        const BR: i32,
        const HBR: i32,
        const BK: i32,
        const BKP: i32,
        const BKS: i32,
        const NT: i32,
        const NA: i32,
        const LAT: i32,
    >(
        act: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        idx: &Tensor<i32, { [-1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g: &Tensor<f32, { [-1] }>,
        n_assign: i32,
        row_tiles_per_expert: i32,
        k_tiles: i32,
        gate_cap: f32,
        up_cap: f32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { act.set_token(tok); x.set_token(tok); idx.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let a: i32 = pid.0;
        let e_t: Tile<i32, { [1] }> = idx.partition(const_shape![1]).load([a]);
        let e: i32 = tile_to_scalar(e_t.reshape(const_shape![]));
        if first_assignment::<NA>(idx, e, n_assign) == a {
            let rt: i32 = e * row_tiles_per_expert + pid.1;
            let xp = x.partition(const_shape![NT, BK]);
            let mut acc: Tile<f32, { [BR, NT] }> = constant(0.0f32, const_shape![BR, NT]);
            for kk in 0i32..k_tiles {
                let wd16: Tile<f16, { [BR, BK] }> = nvfp4_tile_f16::<BR, BK, BKP, BKS, LAT>(w, s, rt, kk);
                let x16: Tile<f16, { [NT, BK] }> = xp.load([0i32, kk]);
                acc = mma(wd16, x16.transpose(), acc);
            }
            let gf_t: Tile<f32, { [1] }> = g.partition(const_shape![1]).load([e]);
            let gf: f32 = tile_to_scalar(gf_t.reshape(const_shape![]));
            let acc: Tile<f32, { [NT, BR] }> = acc.transpose() * broadcast_scalar(gf, const_shape![NT, BR]);
            let y: Tile<f32, { [NT, HBR] }> = softcapped_swiglu_rows::<NT, BR, HBR>(acc, gate_cap, up_cap);
            let y16: Tile<f16, { [NT, HBR] }> = convert_tile(y);
            let mut op = unsafe { act.partition_full_mut(const_shape![NT, HBR]) };
            op.store(y16, [a, pid.1]);
        }
    }

    /// The down projection of `moe_up_nvfp4_dedup`'s regions: region `f` of
    /// `act` times expert `idx[f]`'s weights into region `f` of `out`.
    /// Grid: (assignments, H / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_down_nvfp4_dedup<
        const BR: i32,
        const BK: i32,
        const BKP: i32,
        const BKS: i32,
        const NT: i32,
        const NA: i32,
        const LAT: i32,
    >(
        out: &Tensor<f32, { [-1, -1] }>,
        act: &Tensor<f16, { [-1, -1] }>,
        idx: &Tensor<i32, { [-1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g: &Tensor<f32, { [-1] }>,
        n_assign: i32,
        row_tiles_per_expert: i32,
        k_tiles: i32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); act.set_token(tok); idx.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let a: i32 = pid.0;
        let e_t: Tile<i32, { [1] }> = idx.partition(const_shape![1]).load([a]);
        let e: i32 = tile_to_scalar(e_t.reshape(const_shape![]));
        if first_assignment::<NA>(idx, e, n_assign) == a {
            let rt: i32 = e * row_tiles_per_expert + pid.1;
            let xp = act.partition(const_shape![NT, BK]);
            let mut acc: Tile<f32, { [BR, NT] }> = constant(0.0f32, const_shape![BR, NT]);
            for kk in 0i32..k_tiles {
                let wd16: Tile<f16, { [BR, BK] }> = nvfp4_tile_f16::<BR, BK, BKP, BKS, LAT>(w, s, rt, kk);
                let x16: Tile<f16, { [NT, BK] }> = xp.load([a, kk]);
                acc = mma(wd16, x16.transpose(), acc);
            }
            let gf_t: Tile<f32, { [1] }> = g.partition(const_shape![1]).load([e]);
            let gf: f32 = tile_to_scalar(gf_t.reshape(const_shape![]));
            let acc: Tile<f32, { [NT, BR] }> = acc.transpose() * broadcast_scalar(gf, const_shape![NT, BR]);
            let mut op = unsafe { out.partition_full_mut(const_shape![NT, BR]) };
            op.store(acc, [a, pid.1]);
        }
    }

    /// `pos[t, j]` for `moe_combine` after the dedup kernels: row
    /// `f * NT + t` of their output, `f` the first assignment of the
    /// expert of assignment `t * TOP_K + j`. Grid: (assignments,).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_dedup_pos<const NT: i32, const NA: i32>(
        pos: &Tensor<i32, { [-1] }>,
        idx: &Tensor<i32, { [-1] }>,
        n_assign: i32,
        top_k: i32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { pos.set_token(tok); idx.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let a: i32 = pid.0;
        let e_t: Tile<i32, { [1] }> = idx.partition(const_shape![1]).load([a]);
        let e: i32 = tile_to_scalar(e_t.reshape(const_shape![]));
        let f: i32 = first_assignment::<NA>(idx, e, n_assign);
        let row: Tile<i32, { [1] }> = broadcast_scalar(f * NT + a / top_k, const_shape![1]);
        let mut op = unsafe { pos.partition_full_mut(const_shape![1]) };
        op.store(row, [a]);
    }

    /// MXFP8 expert down-projection GEMV. Grid: (assignments, hidden / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_down_mxfp8<const BR: i32, const BK: i32, const BKS: i32, const LAT: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        act: &Tensor<f16, { [-1, -1] }>,
        order: &Tensor<i32, { [-1] }>,
        idx: &Tensor<i32, { [-1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        s: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        row_tiles_per_expert: i32,
        k_tiles: i32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); act.set_token(tok); order.set_token(tok); idx.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let (a, e): (i32, i32) = assignment(order, idx, pid.0);
        let rt: i32 = e * row_tiles_per_expert + pid.1;
        let wp = w.partition(const_shape![BR, BK]);
        let sp = s.partition(const_shape![BR, BKS]);
        let xp = act.partition(const_shape![1, BK]);
        let mut acc: Tile<f32, { [BR, BKS] }> = constant(0.0f32, const_shape![BR, BKS]);
        for kk in 0i32..k_tiles {
            let w8: Tile<f8e4m3fn, { [BR, BK] }> = wp.load_pipelined::<LAT>([rt, kk]);
            let wv: Tile<f32, { [BR, BK] }> = convert_tile(w8);
            let sc8: Tile<f8e8m0fnu, { [BR, BKS] }> = sp.load_pipelined::<LAT>([rt, kk]);
            let sc: Tile<f32, { [BR, BKS] }> = convert_tile(sc8);
            let x16: Tile<f16, { [1, BK] }> = xp.load([a, kk]);
            let xv: Tile<f32, { [1, BK] }> = convert_tile(x16);
            let p: Tile<f32, { [BR, BK] }> = wv * xv.broadcast(const_shape![BR, BK]);
            let p3: Tile<f32, { [BR, BKS, 32] }> = p.reshape(const_shape![BR, BKS, 32]);
            let blk: Tile<f32, { [BR, BKS] }> = reduce_sum(p3, 2i32);
            acc = acc + blk * sc;
        }
        let acc: Tile<f32, { [BR] }> = reduce_sum(acc, 1i32);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BR]) };
        op.store(acc.reshape(const_shape![1, BR]), [a, pid.1]);
    }

    /// Softcapped SwiGLU over interleaved (gate, up) rows of a `[BR, TG]`
    /// accumulator, transposed to `[TG, HBR]` for the per-assignment scatter.
    fn grouped_swiglu<const BR: i32, const HBR: i32, const TG: i32>(
        acc: Tile<f32, { [BR, TG] }>,
        gate_cap: f32,
        up_cap: f32,
    ) -> Tile<f32, { [TG, HBR] }> {
        let acc3: Tile<f32, { [HBR, 2, TG] }> = acc.reshape(const_shape![HBR, 2, TG]);
        let col: Tile<i32, { [2] }> = iota(const_shape![2]);
        let col: Tile<i32, { [1, 2, 1] }> = col.reshape(const_shape![1, 2, 1]);
        let col: Tile<i32, { [HBR, 2, TG] }> = col.broadcast(const_shape![HBR, 2, TG]);
        let zero_i: Tile<i32, { [HBR, 2, TG] }> = constant(0i32, const_shape![HBR, 2, TG]);
        let zero3: Tile<f32, { [HBR, 2, TG] }> = constant(0.0f32, const_shape![HBR, 2, TG]);
        let is_gate: Tile<bool, { [HBR, 2, TG] }> = eq_tile(col, zero_i);
        let g: Tile<f32, { [HBR, TG] }> = reduce_sum(select(is_gate, acc3, zero3), 1i32);
        let u: Tile<f32, { [HBR, TG] }> = reduce_sum(select(is_gate, zero3, acc3), 1i32);
        let gc: Tile<f32, { [HBR, TG] }> = broadcast_scalar(gate_cap, const_shape![HBR, TG]);
        let uc: Tile<f32, { [HBR, TG] }> = broadcast_scalar(up_cap, const_shape![HBR, TG]);
        let one: Tile<f32, { [HBR, TG] }> = constant(1.0f32, const_shape![HBR, TG]);
        let zero: Tile<f32, { [HBR, TG] }> = constant(0.0f32, const_shape![HBR, TG]);
        let sig: Tile<f32, { [HBR, TG] }> = true_div(one, one + exp(zero - g));
        let gcap: Tile<f32, { [HBR, TG] }> = tanh(true_div(g, gc)) * gc;
        let ucap: Tile<f32, { [HBR, TG] }> = tanh(true_div(u, uc)) * uc;
        let y: Tile<f32, { [HBR, TG] }> = gcap * sig * ucap;
        y.transpose()
    }

    // ---- Q8_0 dense projections ---------------------------------------------

    /// Q8_0 to f16 (`q * s`) for the prefill GEMMs. Grid: (ceil(M / BR), K / BK).
    #[cutile::entry(print_ir = false)]
    unsafe fn q8_dequant<const BR: i32, const BK: i32, const BKS: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<i8, { [-1, -1] }>,
        s: &Tensor<f16, { [-1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let w8: Tile<i8, { [BR, BK] }> = w.partition(const_shape![BR, BK]).load([pid.0, pid.1]);
        let wv: Tile<f32, { [BR, BK] }> = convert_tile(w8);
        let s16: Tile<f16, { [BR, BKS] }> = s.partition(const_shape![BR, BKS]).load([pid.0, pid.1]);
        let sc: Tile<f32, { [BR, BKS] }> = convert_tile(s16);
        let sc3: Tile<f32, { [BR, BKS, 1] }> = sc.reshape(const_shape![BR, BKS, 1]);
        let w3: Tile<f32, { [BR, BKS, 32] }> = wv.reshape(const_shape![BR, BKS, 32]);
        let y: Tile<f32, { [BR, BKS, 32] }> = w3 * sc3.broadcast(const_shape![BR, BKS, 32]);
        let y16: Tile<f16, { [BR, BK] }> = convert_tile(y.reshape(const_shape![BR, BK]));
        let mut op = unsafe { out.partition_full_mut(const_shape![BR, BK]) };
        op.store(y16, [pid.0, pid.1]);
    }

    // ---- Prefill MoE on the block-scaled tensor cores -----------------------
    //
    // The plan lives on the device, so a prefill chunk never waits on the host:
    // `moe_count` ranks every assignment within its expert, `moe_plan` lays the
    // experts out as runs of TG-row tiles (expert e owns tiles
    // `[plan[0, e], plan[1, e])`, i.e. padded rows `TG * plan[0, e] + rank`),
    // and `moe_pack_*` writes each assignment's quantized input row there. The
    // expert kernels then read plain contiguous tiles; a grid sized for the
    // worst case has its surplus tiles do no work.

    /// Lane `k` of an `[N]` tile as a scalar.
    fn pick_lane<const N: i32>(row: Tile<i32, { [N] }>, k: i32) -> i32 {
        let lane: Tile<i32, { [N] }> = iota(const_shape![N]);
        let kt: Tile<i32, { [N] }> = broadcast_scalar(k, const_shape![N]);
        let zero: Tile<i32, { [N] }> = constant(0i32, const_shape![N]);
        let v: Tile<i32, { [1] }> = reduce_sum(select(eq_tile(lane, kt), row, zero), 0i32);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    /// `rank[t, k]` = position of assignment (t, k) among its expert's
    /// assignments (atomic increments of `counts`, which must start at zero).
    /// Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_count(
        rank: &Tensor<i32, { [-1, -1] }>,
        counts: &Tensor<i32, { [-1] }>,
        idx: &Tensor<i32, { [-1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let e: Tile<i32, { [1, 8] }> = idx.partition(const_shape![1, 8]).load([t, 0i32]);
        let e: Tile<i32, { [8] }> = e.reshape(const_shape![8]);
        let base: PointerTile<*mut i32, { [] }> = pointer_to_tile(cast_mut(counts.as_ptr()));
        let base: PointerTile<*mut i32, { [1] }> = base.reshape(const_shape![1]);
        let base: PointerTile<*mut i32, { [8] }> = base.broadcast(const_shape![8]);
        let ptrs: PointerTile<*mut i32, { [8] }> = addptr_tile(base, e);
        let one: Tile<i32, { [8] }> = constant(1i32, const_shape![8]);
        // SAFETY: expert ids are in [0, 128), the length of `counts`; a token's
        // top-k experts are distinct.
        let (old, _tok): (Tile<i32, { [8] }>, Token) = unsafe {
            atomic_rmw_tko(
                ptrs,
                one,
                atomic::Add,
                ordering::Relaxed,
                scope::Device,
                None,
                None,
            )
        };
        let mut rp = unsafe { rank.partition_full_mut(const_shape![1, 8]) };
        rp.store(old.reshape(const_shape![1, 8]), [t, 0i32]);
    }

    /// Tile ranges of the 128 experts for TG-row tiles: `plan[0, e]` first
    /// tile, `plan[1, e]` one past the last, `plan[2, e]` assignment count.
    /// Grid: (1,).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_plan<const TG: i32>(plan: &Tensor<i32, { [-1, -1] }>, counts: &Tensor<i32, { [-1] }>) {
        let c: Tile<i32, { [128] }> = counts.partition(const_shape![128]).load([0i32]);
        let tg: Tile<i32, { [128] }> = broadcast_scalar(TG, const_shape![128]);
        let tg1: Tile<i32, { [128] }> = broadcast_scalar(TG - 1i32, const_shape![128]);
        let tiles: Tile<i32, { [128] }> = (c + tg1) / tg;
        let incl: Tile<i32, { [128] }> = scan_sum(tiles, 0i32, reverse::Forward, 0i32);
        let excl: Tile<i32, { [128] }> = incl - tiles;
        let mut pp = unsafe { plan.partition_full_mut(const_shape![1, 128]) };
        pp.store(excl.reshape(const_shape![1, 128]), [0i32, 0i32]);
        pp.store(incl.reshape(const_shape![1, 128]), [1i32, 0i32]);
        pp.store(c.reshape(const_shape![1, 128]), [2i32, 0i32]);
    }

    /// The expert owning tile `p`, its first tile and its assignment count;
    /// the expert is 128 when `p` is past the last tile.
    fn moe_tile_expert(plan: &Tensor<i32, { [-1, -1] }>, p: i32) -> (i32, i32, i32) {
        let pr = plan.partition(const_shape![1, 128]);
        let ex: Tile<i32, { [1, 128] }> = pr.load([0i32, 0i32]);
        let inc: Tile<i32, { [1, 128] }> = pr.load([1i32, 0i32]);
        let cnt: Tile<i32, { [1, 128] }> = pr.load([2i32, 0i32]);
        let ex: Tile<i32, { [128] }> = ex.reshape(const_shape![128]);
        let inc: Tile<i32, { [128] }> = inc.reshape(const_shape![128]);
        let cnt: Tile<i32, { [128] }> = cnt.reshape(const_shape![128]);
        let pb: Tile<i32, { [128] }> = broadcast_scalar(p, const_shape![128]);
        let one: Tile<i32, { [128] }> = constant(1i32, const_shape![128]);
        let zero: Tile<i32, { [128] }> = constant(0i32, const_shape![128]);
        let before: Tile<i32, { [128] }> = select(le_tile(inc, pb), one, zero);
        let e_t: Tile<i32, { [1] }> = reduce_sum(before, 0i32);
        let e: i32 = tile_to_scalar(e_t.reshape(const_shape![]));
        let ec_t: Tile<i32, { [] }> = min_tile(scalar_to_tile(e), scalar_to_tile(127i32));
        let ec: i32 = tile_to_scalar(ec_t);
        (e, pick_lane::<128>(ex, ec), pick_lane::<128>(cnt, ec))
    }

    /// One FP4 term of an `[R, 16]` block tile: an e4m3 scale per 16 values
    /// (block max -> 6), the E2M1 codes, and what the rounding leaves.
    fn fp4_term<const R: i32>(
        v: Tile<f32, { [R, 16] }>,
    ) -> (Tile<f4e2m1fn, { [R, 16] }>, Tile<f8e4m3fn, { [R, 1] }>, Tile<f32, { [R, 16] }>) {
        let sixth: Tile<f32, { [R, 1] }> = constant(0.16666667f32, const_shape![R, 1]);
        let zero_s: Tile<f32, { [R, 1] }> = constant(0.0f32, const_shape![R, 1]);
        let one_s: Tile<f32, { [R, 1] }> = constant(1.0f32, const_shape![R, 1]);
        let lim: Tile<f32, { [R, 16] }> = constant(6.0f32, const_shape![R, 16]);
        let nlim: Tile<f32, { [R, 16] }> = constant(-6.0f32, const_shape![R, 16]);
        let bm: Tile<f32, { [R] }> = reduce_max(absf(v), 1i32);
        let sc: Tile<f32, { [R, 1] }> = bm.reshape(const_shape![R, 1]) * sixth;
        let sc8: Tile<f8e4m3fn, { [R, 1] }> = convert_tile(sc);
        let scf: Tile<f32, { [R, 1] }> = convert_tile(sc8);
        let nz: Tile<bool, { [R, 1] }> = gt_tile(scf, zero_s);
        let inv: Tile<f32, { [R, 1] }> = select(nz, true_div(one_s, scf), zero_s);
        let y: Tile<f32, { [R, 16] }> = v * inv.broadcast(const_shape![R, 16]);
        let y: Tile<f32, { [R, 16] }> = min_tile(max_tile(y, nlim), lim);
        let code: Tile<f4e2m1fn, { [R, 16] }> = convert_tile(y);
        let cf: Tile<f32, { [R, 16] }> = convert_tile(code);
        let res: Tile<f32, { [R, 16] }> = v - cf * scf.broadcast(const_shape![R, 16]);
        (code, sc8, res)
    }

    /// One MXFP8 term of an `[R, 32]` block tile: a power-of-two (e8m0)
    /// scale per 32 values (block max -> <= 448), the e4m3 codes, and the
    /// residual.
    fn mx8_term<const R: i32>(
        v: Tile<f32, { [R, 32] }>,
    ) -> (Tile<f8e4m3fn, { [R, 32] }>, Tile<f8e8m0fnu, { [R, 1] }>, Tile<f32, { [R, 32] }>) {
        let tiny: Tile<f32, { [R, 1] }> = constant(1.0e-30f32, const_shape![R, 1]);
        let inv448: Tile<f32, { [R, 1] }> = constant(0.002232142857f32, const_shape![R, 1]);
        let one_s: Tile<f32, { [R, 1] }> = constant(1.0f32, const_shape![R, 1]);
        let lim: Tile<f32, { [R, 32] }> = constant(448.0f32, const_shape![R, 32]);
        let nlim: Tile<f32, { [R, 32] }> = constant(-448.0f32, const_shape![R, 32]);
        let bm: Tile<f32, { [R] }> = reduce_max(absf(v), 1i32);
        let bm: Tile<f32, { [R, 1] }> = max_tile(bm.reshape(const_shape![R, 1]), tiny);
        // Rounding up to a power of two keeps every code within e4m3's 448.
        let sc8: Tile<f8e8m0fnu, { [R, 1] }> = ftof(bm * inv448, rounding::PositiveInf);
        let scf: Tile<f32, { [R, 1] }> = convert_tile(sc8);
        let inv: Tile<f32, { [R, 1] }> = true_div(one_s, scf);
        let y: Tile<f32, { [R, 32] }> = v * inv.broadcast(const_shape![R, 32]);
        let y: Tile<f32, { [R, 32] }> = min_tile(max_tile(y, nlim), lim);
        let code: Tile<f8e4m3fn, { [R, 32] }> = convert_tile(y);
        let cf: Tile<f32, { [R, 32] }> = convert_tile(code);
        let res: Tile<f32, { [R, 32] }> = v - cf * scf.broadcast(const_shape![R, 32]);
        (code, sc8, res)
    }

    /// Rounds row `src_row` of `x` (`[rows, nch, 128]` f16) to two FP4 terms
    /// under one per-row scale `g = amax / (6 * 448)`:
    /// `x ~= g * (q1 * s1 + q2 * s2)`, each q an E2M1 code and each s an e4m3
    /// scale per 16 values. The planes go to the first `nd` rows of `dst`
    /// (`[rows, nch, 64]` codes, `[rows, nch, 8]` scales). NB 128-wide chunks
    /// per step (NB8 = 8 * NB blocks).
    unsafe fn quantize_rows_fp4<const NB: i32, const NB8: i32>(
        a1: &Tensor<f4e2m1fnx2, { [-1, -1, -1] }>,
        s1: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        a2: &Tensor<f4e2m1fnx2, { [-1, -1, -1] }>,
        s2: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        gs: &Tensor<f32, { [-1] }>,
        x: &Tensor<f16, { [-1, -1, -1] }>,
        src_row: i32,
        dst: Tile<i32, { [8] }>,
        nd: i32,
        nch: i32,
    ) {
        let xp = x.partition(const_shape![1, NB, 128]);
        let steps: i32 = (nch + NB - 1i32) / NB;
        let mut amax_t: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for i in 0i32..steps {
            let v16: Tile<f16, { [1, NB, 128] }> = xp.load([src_row, i, 0i32]);
            let v: Tile<f32, { [1, NB, 128] }> = convert_tile(v16);
            let v: Tile<f32, { [NB, 128] }> = v.reshape(const_shape![NB, 128]);
            let am_rows: Tile<f32, { [NB] }> = reduce_max(absf(v), 1i32);
            let am_rows: Tile<f32, { [1, NB] }> = am_rows.reshape(const_shape![1, NB]);
            let am: Tile<f32, { [1] }> = reduce_max(am_rows, 1i32);
            amax_t = max_tile(amax_t, am);
        }
        let amax: f32 = tile_to_scalar(amax_t.reshape(const_shape![]));
        let mut g: f32 = amax / (6.0f32 * 448.0f32);
        if amax == 0.0f32 {
            g = 1.0f32;
        }
        let invg: Tile<f32, { [NB8, 16] }> = broadcast_scalar(1.0f32 / g, const_shape![NB8, 16]);
        let mut a1p = unsafe { a1.partition_full_mut(const_shape![1, NB, 64]) };
        let mut a2p = unsafe { a2.partition_full_mut(const_shape![1, NB, 64]) };
        let mut s1p = unsafe { s1.partition_full_mut(const_shape![1, NB, 8]) };
        let mut s2p = unsafe { s2.partition_full_mut(const_shape![1, NB, 8]) };
        let mut gp = unsafe { gs.partition_full_mut(const_shape![1]) };
        let gt: Tile<f32, { [1] }> = scalar_to_tile(g).reshape(const_shape![1]);
        for i in 0i32..steps {
            let v16: Tile<f16, { [1, NB, 128] }> = xp.load([src_row, i, 0i32]);
            let v: Tile<f32, { [1, NB, 128] }> = convert_tile(v16);
            let v: Tile<f32, { [NB8, 16] }> = v.reshape(const_shape![NB8, 16]) * invg;
            let (c1, sc1, r1): (Tile<f4e2m1fn, { [NB8, 16] }>, Tile<f8e4m3fn, { [NB8, 1] }>, Tile<f32, { [NB8, 16] }>) =
                fp4_term::<NB8>(v);
            let (c2, sc2, _r2): (Tile<f4e2m1fn, { [NB8, 16] }>, Tile<f8e4m3fn, { [NB8, 1] }>, Tile<f32, { [NB8, 16] }>) =
                fp4_term::<NB8>(r1);
            let c1r: Tile<f4e2m1fn, { [1, NB, 128] }> = c1.reshape(const_shape![1, NB, 128]);
            let c2r: Tile<f4e2m1fn, { [1, NB, 128] }> = c2.reshape(const_shape![1, NB, 128]);
            let p1: Tile<f4e2m1fnx2, { [1, NB, 64] }> = c1r.pack(const_shape![1, NB, 64]);
            let p2: Tile<f4e2m1fnx2, { [1, NB, 64] }> = c2r.pack(const_shape![1, NB, 64]);
            let q1: Tile<f8e4m3fn, { [1, NB, 8] }> = sc1.reshape(const_shape![1, NB, 8]);
            let q2: Tile<f8e4m3fn, { [1, NB, 8] }> = sc2.reshape(const_shape![1, NB, 8]);
            for k in 0i32..nd {
                let row: i32 = pick_lane::<8>(dst, k);
                a1p.store(p1, [row, i, 0i32]);
                a2p.store(p2, [row, i, 0i32]);
                s1p.store(q1, [row, i, 0i32]);
                s2p.store(q2, [row, i, 0i32]);
            }
        }
        for k in 0i32..nd {
            let row: i32 = pick_lane::<8>(dst, k);
            gp.store(gt, [row]);
        }
    }

    /// Two-term MXFP8 rounding of an f16 row (`x ~= q1 * s1 + q2 * s2`, e4m3
    /// codes, e8m0 scales per 32) to the first `nd` rows of `dst`
    /// (`[rows, nch, 128]` codes, `[rows, nch, 4]` scales). NB4 = 4 * NB.
    unsafe fn quantize_rows_mx8<const NB: i32, const NB4: i32>(
        a1: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        s1: &Tensor<f8e8m0fnu, { [-1, -1, -1] }>,
        a2: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        s2: &Tensor<f8e8m0fnu, { [-1, -1, -1] }>,
        x: &Tensor<f16, { [-1, -1, -1] }>,
        src_row: i32,
        dst: Tile<i32, { [8] }>,
        nd: i32,
        nch: i32,
    ) {
        let xp = x.partition(const_shape![1, NB, 128]);
        let steps: i32 = (nch + NB - 1i32) / NB;
        let mut a1p = unsafe { a1.partition_full_mut(const_shape![1, NB, 128]) };
        let mut a2p = unsafe { a2.partition_full_mut(const_shape![1, NB, 128]) };
        let mut s1p = unsafe { s1.partition_full_mut(const_shape![1, NB, 4]) };
        let mut s2p = unsafe { s2.partition_full_mut(const_shape![1, NB, 4]) };
        for i in 0i32..steps {
            let v16: Tile<f16, { [1, NB, 128] }> = xp.load([src_row, i, 0i32]);
            let v: Tile<f32, { [1, NB, 128] }> = convert_tile(v16);
            let v: Tile<f32, { [NB4, 32] }> = v.reshape(const_shape![NB4, 32]);
            let (c1, sc1, r1): (Tile<f8e4m3fn, { [NB4, 32] }>, Tile<f8e8m0fnu, { [NB4, 1] }>, Tile<f32, { [NB4, 32] }>) =
                mx8_term::<NB4>(v);
            let (c2, sc2, _r2): (Tile<f8e4m3fn, { [NB4, 32] }>, Tile<f8e8m0fnu, { [NB4, 1] }>, Tile<f32, { [NB4, 32] }>) =
                mx8_term::<NB4>(r1);
            let c1r: Tile<f8e4m3fn, { [1, NB, 128] }> = c1.reshape(const_shape![1, NB, 128]);
            let c2r: Tile<f8e4m3fn, { [1, NB, 128] }> = c2.reshape(const_shape![1, NB, 128]);
            let q1: Tile<f8e8m0fnu, { [1, NB, 4] }> = sc1.reshape(const_shape![1, NB, 4]);
            let q2: Tile<f8e8m0fnu, { [1, NB, 4] }> = sc2.reshape(const_shape![1, NB, 4]);
            for k in 0i32..nd {
                let row: i32 = pick_lane::<8>(dst, k);
                a1p.store(c1r, [row, i, 0i32]);
                a2p.store(c2r, [row, i, 0i32]);
                s1p.store(q1, [row, i, 0i32]);
                s2p.store(q2, [row, i, 0i32]);
            }
        }
    }

    /// Padded rows of token t's top-k assignments:
    /// `TG * plan[0, idx[t, k]] + rank[t, k]`.
    fn moe_token_rows<const TG: i32>(
        idx: &Tensor<i32, { [-1, -1] }>,
        rank: &Tensor<i32, { [-1, -1] }>,
        plan: &Tensor<i32, { [-1, -1] }>,
        t: i32,
    ) -> Tile<i32, { [8] }> {
        let er: Tile<i32, { [1, 8] }> = idx.partition(const_shape![1, 8]).load([t, 0i32]);
        let rr: Tile<i32, { [1, 8] }> = rank.partition(const_shape![1, 8]).load([t, 0i32]);
        let base: PointerTile<*const i32, { [] }> = pointer_to_tile(plan.as_ptr());
        let base: PointerTile<*const i32, { [1] }> = base.reshape(const_shape![1]);
        let base: PointerTile<*const i32, { [8] }> = base.broadcast(const_shape![8]);
        let addrs: PointerTile<*const i32, { [8] }> = addptr_tile(base, er.reshape(const_shape![8]));
        // SAFETY: expert ids index row 0 of the `[3, 128]` plan.
        let (first, _tok): (Tile<i32, { [8] }>, Token) = unsafe {
            load_ptr_tko(addrs, ordering::Relaxed, Some(scope::Device), None, None, None, Latency::<0>)
        };
        let tg: Tile<i32, { [8] }> = broadcast_scalar(TG, const_shape![8]);
        tg * first + rr.reshape(const_shape![8])
    }

    /// Writes token t's FP4-rounded layer input (row t of `x`, as
    /// `[T, nch, 128]`) to the padded rows of its top-k assignments, and
    /// records each assignment's row in `pos`. Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_pack_fp4<const TG: i32, const NB: i32, const NB8: i32>(
        a1: &Tensor<f4e2m1fnx2, { [-1, -1, -1] }>,
        s1: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        a2: &Tensor<f4e2m1fnx2, { [-1, -1, -1] }>,
        s2: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        gs: &Tensor<f32, { [-1] }>,
        pos: &Tensor<i32, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1, -1] }>,
        idx: &Tensor<i32, { [-1, -1] }>,
        rank: &Tensor<i32, { [-1, -1] }>,
        plan: &Tensor<i32, { [-1, -1] }>,
        nch: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let rows: Tile<i32, { [8] }> = moe_token_rows::<TG>(idx, rank, plan, pid.0);
        unsafe { quantize_rows_fp4::<NB, NB8>(a1, s1, a2, s2, gs, x, pid.0, rows, 8i32, nch) };
        let mut pp = unsafe { pos.partition_full_mut(const_shape![1, 8]) };
        pp.store(rows.reshape(const_shape![1, 8]), [pid.0, 0i32]);
    }

    /// MXFP8 counterpart of `moe_pack_fp4`. Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_pack_mx8<const TG: i32, const NB: i32, const NB4: i32>(
        a1: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        s1: &Tensor<f8e8m0fnu, { [-1, -1, -1] }>,
        a2: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        s2: &Tensor<f8e8m0fnu, { [-1, -1, -1] }>,
        pos: &Tensor<i32, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1, -1] }>,
        idx: &Tensor<i32, { [-1, -1] }>,
        rank: &Tensor<i32, { [-1, -1] }>,
        plan: &Tensor<i32, { [-1, -1] }>,
        nch: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let rows: Tile<i32, { [8] }> = moe_token_rows::<TG>(idx, rank, plan, pid.0);
        unsafe { quantize_rows_mx8::<NB, NB4>(a1, s1, a2, s2, x, pid.0, rows, 8i32, nch) };
        let mut pp = unsafe { pos.partition_full_mut(const_shape![1, 8]) };
        pp.store(rows.reshape(const_shape![1, 8]), [pid.0, 0i32]);
    }

    /// 1 when padded row `r` holds an assignment, else 0.
    fn moe_row_live<const TG: i32>(plan: &Tensor<i32, { [-1, -1] }>, r: i32) -> i32 {
        let p: i32 = r / TG;
        let (e, first, cnt): (i32, i32, i32) = moe_tile_expert(plan, p);
        let mut live: i32 = 0i32;
        if e < 128i32 {
            if r - TG * first < cnt {
                live = 1i32;
            }
        }
        live
    }

    /// Rounds the live rows of the f16 SwiGLU output (`[rows, nch, 128]`) to
    /// FP4 planes for the down product. Grid: (max_tiles * TG,).
    /// `moe_quant_fp4` for RB rows per CTA, one 128-column chunk per step
    /// (`nch` of them, no overhang): the one-row CTAs with 16-chunk steps ran
    /// at ~250 GB/s and spent 7/16 of their arithmetic on padding for the
    /// 1152-wide expert activations. Blocks of dead (padding) rows are
    /// skipped; the rows of a live block past its tile's count are quantized
    /// too (the down GEMM ignores them). Grid: (rows / RB,).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_quant_fp4_rb<const TG: i32, const RB: i32, const RB8: i32>(
        a1: &Tensor<f4e2m1fnx2, { [-1, -1, -1] }>,
        s1: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        a2: &Tensor<f4e2m1fnx2, { [-1, -1, -1] }>,
        s2: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        gs: &Tensor<f32, { [-1] }>,
        h: &Tensor<f16, { [-1, -1, -1] }>,
        plan: &Tensor<i32, { [-1, -1] }>,
        nch: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let rb: i32 = pid.0;
        let live: i32 = moe_row_live::<TG>(plan, rb * RB);
        if live == 1i32 {
            let xp = h.partition(const_shape![RB, 1, 128]);
            let mut amax: Tile<f32, { [RB] }> = constant(0.0f32, const_shape![RB]);
            for i in 0i32..nch {
                let v16: Tile<f16, { [RB, 1, 128] }> = xp.load([rb, i, 0i32]);
                let v: Tile<f32, { [RB, 1, 128] }> = convert_tile(v16);
                let v: Tile<f32, { [RB, 128] }> = v.reshape(const_shape![RB, 128]);
                let am: Tile<f32, { [RB] }> = reduce_max(absf(v), 1i32);
                amax = max_tile(amax, am);
            }
            let k: Tile<f32, { [RB] }> = constant(2688.0f32, const_shape![RB]);
            let zero: Tile<f32, { [RB] }> = constant(0.0f32, const_shape![RB]);
            let one: Tile<f32, { [RB] }> = constant(1.0f32, const_shape![RB]);
            let g: Tile<f32, { [RB] }> = select(eq_tile(amax, zero), one, amax / k);
            let invg: Tile<f32, { [RB] }> = one / g;
            let invg: Tile<f32, { [RB, 1] }> = invg.reshape(const_shape![RB, 1]);
            let invg: Tile<f32, { [RB, 128] }> = invg.broadcast(const_shape![RB, 128]);
            let mut a1p = unsafe { a1.partition_full_mut(const_shape![RB, 1, 64]) };
            let mut a2p = unsafe { a2.partition_full_mut(const_shape![RB, 1, 64]) };
            let mut s1p = unsafe { s1.partition_full_mut(const_shape![RB, 1, 8]) };
            let mut s2p = unsafe { s2.partition_full_mut(const_shape![RB, 1, 8]) };
            for i in 0i32..nch {
                let v16: Tile<f16, { [RB, 1, 128] }> = xp.load([rb, i, 0i32]);
                let v: Tile<f32, { [RB, 1, 128] }> = convert_tile(v16);
                let v: Tile<f32, { [RB, 128] }> = v.reshape(const_shape![RB, 128]);
                let v: Tile<f32, { [RB8, 16] }> = (v * invg).reshape(const_shape![RB8, 16]);
                let (c1, sc1, r1): (Tile<f4e2m1fn, { [RB8, 16] }>, Tile<f8e4m3fn, { [RB8, 1] }>, Tile<f32, { [RB8, 16] }>) =
                    fp4_term::<RB8>(v);
                let (c2, sc2, _r2): (Tile<f4e2m1fn, { [RB8, 16] }>, Tile<f8e4m3fn, { [RB8, 1] }>, Tile<f32, { [RB8, 16] }>) =
                    fp4_term::<RB8>(r1);
                let c1r: Tile<f4e2m1fn, { [RB, 1, 128] }> = c1.reshape(const_shape![RB, 1, 128]);
                let c2r: Tile<f4e2m1fn, { [RB, 1, 128] }> = c2.reshape(const_shape![RB, 1, 128]);
                let p1: Tile<f4e2m1fnx2, { [RB, 1, 64] }> = c1r.pack(const_shape![RB, 1, 64]);
                let p2: Tile<f4e2m1fnx2, { [RB, 1, 64] }> = c2r.pack(const_shape![RB, 1, 64]);
                let q1: Tile<f8e4m3fn, { [RB, 1, 8] }> = sc1.reshape(const_shape![RB, 1, 8]);
                let q2: Tile<f8e4m3fn, { [RB, 1, 8] }> = sc2.reshape(const_shape![RB, 1, 8]);
                a1p.store(p1, [rb, i, 0i32]);
                a2p.store(p2, [rb, i, 0i32]);
                s1p.store(q1, [rb, i, 0i32]);
                s2p.store(q2, [rb, i, 0i32]);
            }
            let mut gp = unsafe { gs.partition_full_mut(const_shape![RB]) };
            gp.store(g, [rb]);
        }
    }

    #[cutile::entry(print_ir = false)]
    unsafe fn moe_quant_fp4<const TG: i32, const NB: i32, const NB8: i32>(
        a1: &Tensor<f4e2m1fnx2, { [-1, -1, -1] }>,
        s1: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        a2: &Tensor<f4e2m1fnx2, { [-1, -1, -1] }>,
        s2: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        gs: &Tensor<f32, { [-1] }>,
        h: &Tensor<f16, { [-1, -1, -1] }>,
        plan: &Tensor<i32, { [-1, -1] }>,
        nch: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let live: i32 = moe_row_live::<TG>(plan, r);
        let dst: Tile<i32, { [8] }> = broadcast_scalar(r, const_shape![8]);
        unsafe { quantize_rows_fp4::<NB, NB8>(a1, s1, a2, s2, gs, h, r, dst, live, nch) };
    }

    /// MXFP8 counterpart of `moe_quant_fp4`. Grid: (max_tiles * TG,).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_quant_mx8<const TG: i32, const NB: i32, const NB4: i32>(
        a1: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        s1: &Tensor<f8e8m0fnu, { [-1, -1, -1] }>,
        a2: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        s2: &Tensor<f8e8m0fnu, { [-1, -1, -1] }>,
        h: &Tensor<f16, { [-1, -1, -1] }>,
        plan: &Tensor<i32, { [-1, -1] }>,
        nch: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let live: i32 = moe_row_live::<TG>(plan, r);
        let dst: Tile<i32, { [8] }> = broadcast_scalar(r, const_shape![8]);
        unsafe { quantize_rows_mx8::<NB, NB4>(a1, s1, a2, s2, h, r, dst, live, nch) };
    }

    /// `[BR, TG]` product of an NVFP4 weight tile run with two-term FP4
    /// activation planes (rows `p * TG ..`), over `kt` BK-wide steps.
    fn fp4_tile_product<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32, const TG: i32>(
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        ws: &Tensor<f8e4m3fn, { [-1, -1] }>,
        a1: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s1: &Tensor<f8e4m3fn, { [-1, -1] }>,
        a2: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s2: &Tensor<f8e4m3fn, { [-1, -1] }>,
        rt: i32,
        p: i32,
        kt: i32,
    ) -> Tile<f32, { [BR, TG] }> {
        let wp = w.partition(const_shape![BR, BKP]);
        let wsp = ws.partition(const_shape![BR, BKS]);
        let a1p = a1.partition(const_shape![TG, BKP]);
        let a2p = a2.partition(const_shape![TG, BKP]);
        let s1p = s1.partition(const_shape![TG, BKS]);
        let s2p = s2.partition(const_shape![TG, BKS]);
        let mut acc: Tile<f32, { [BR, TG] }> = constant(0.0f32, const_shape![BR, TG]);
        for kk in 0i32..kt {
            let wr: Tile<f4e2m1fnx2, { [BR, BKP] }> = wp.load([rt, kk]);
            let wv: Tile<f4e2m1fn, { [BR, BK] }> = wr.unpack(const_shape![BR, BK]);
            let wsc: Tile<f8e4m3fn, { [BR, BKS] }> = wsp.load([rt, kk]);
            let x1r: Tile<f4e2m1fnx2, { [TG, BKP] }> = a1p.load([p, kk]);
            let x1: Tile<f4e2m1fn, { [TG, BK] }> = x1r.unpack(const_shape![TG, BK]);
            let xs1: Tile<f8e4m3fn, { [TG, BKS] }> = s1p.load([p, kk]);
            acc = mmaf_scaled(wv, x1.transpose(), acc, wsc, xs1.transpose());
            let x2r: Tile<f4e2m1fnx2, { [TG, BKP] }> = a2p.load([p, kk]);
            let x2: Tile<f4e2m1fn, { [TG, BK] }> = x2r.unpack(const_shape![TG, BK]);
            let xs2: Tile<f8e4m3fn, { [TG, BKS] }> = s2p.load([p, kk]);
            acc = mmaf_scaled(wv, x2.transpose(), acc, wsc, xs2.transpose());
        }
        acc
    }

    /// `[BR, TG]` product of an MXFP8 weight tile run with two-term MXFP8
    /// activation planes.
    fn mx8_tile_product<const BR: i32, const BK: i32, const BKS: i32, const TG: i32>(
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        ws: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        a1: &Tensor<f8e4m3fn, { [-1, -1] }>,
        s1: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        a2: &Tensor<f8e4m3fn, { [-1, -1] }>,
        s2: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        rt: i32,
        p: i32,
        kt: i32,
    ) -> Tile<f32, { [BR, TG] }> {
        let wp = w.partition(const_shape![BR, BK]);
        let wsp = ws.partition(const_shape![BR, BKS]);
        let a1p = a1.partition(const_shape![TG, BK]);
        let a2p = a2.partition(const_shape![TG, BK]);
        let s1p = s1.partition(const_shape![TG, BKS]);
        let s2p = s2.partition(const_shape![TG, BKS]);
        let mut acc: Tile<f32, { [BR, TG] }> = constant(0.0f32, const_shape![BR, TG]);
        for kk in 0i32..kt {
            let wv: Tile<f8e4m3fn, { [BR, BK] }> = wp.load([rt, kk]);
            let wsc: Tile<f8e8m0fnu, { [BR, BKS] }> = wsp.load([rt, kk]);
            let x1: Tile<f8e4m3fn, { [TG, BK] }> = a1p.load([p, kk]);
            let xs1: Tile<f8e8m0fnu, { [TG, BKS] }> = s1p.load([p, kk]);
            acc = mmaf_scaled(wv, x1.transpose(), acc, wsc, xs1.transpose());
            let x2: Tile<f8e4m3fn, { [TG, BK] }> = a2p.load([p, kk]);
            let xs2: Tile<f8e8m0fnu, { [TG, BKS] }> = s2p.load([p, kk]);
            acc = mmaf_scaled(wv, x2.transpose(), acc, wsc, xs2.transpose());
        }
        acc
    }

    /// Per-column (token) scale of a `[BR, TG]` accumulator from `gs` rows
    /// `p * TG ..`, times the scalar `f`.
    fn scale_cols<const BR: i32, const TG: i32>(
        acc: Tile<f32, { [BR, TG] }>,
        gs: &Tensor<f32, { [-1] }>,
        p: i32,
        f: f32,
    ) -> Tile<f32, { [BR, TG] }> {
        let g: Tile<f32, { [TG] }> = gs.partition(const_shape![TG]).load([p]);
        let fb: Tile<f32, { [TG] }> = broadcast_scalar(f, const_shape![TG]);
        let g: Tile<f32, { [1, TG] }> = (g * fb).reshape(const_shape![1, TG]);
        acc * g.broadcast(const_shape![BR, TG])
    }

    /// NVFP4 gate_up for tile `pid.0` on the FP4 tensor cores, softcapped
    /// SwiGLU, f16 output rows in padded order. Grid: (max_tiles, 2I / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_up_fp4<
        const BR: i32,
        const HBR: i32,
        const BK: i32,
        const BKP: i32,
        const BKS: i32,
        const TG: i32,
    >(
        h: &Tensor<f16, { [-1, -1] }>,
        a1: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s1: &Tensor<f8e4m3fn, { [-1, -1] }>,
        a2: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s2: &Tensor<f8e4m3fn, { [-1, -1] }>,
        gs: &Tensor<f32, { [-1] }>,
        plan: &Tensor<i32, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        ws: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g: &Tensor<f32, { [-1] }>,
        row_tiles_per_expert: i32,
        k_tiles: i32,
        gate_cap: f32,
        up_cap: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let p: i32 = pid.0;
        let (e, _first, _cnt): (i32, i32, i32) = moe_tile_expert(plan, p);
        let mut kt: i32 = 0i32;
        if e < 128i32 {
            kt = k_tiles;
        }
        let ec_t: Tile<i32, { [] }> = min_tile(scalar_to_tile(e), scalar_to_tile(127i32));
        let ec: i32 = tile_to_scalar(ec_t);
        let rt: i32 = ec * row_tiles_per_expert + pid.1;
        let acc: Tile<f32, { [BR, TG] }> =
            fp4_tile_product::<BR, BK, BKP, BKS, TG>(w, ws, a1, s1, a2, s2, rt, p, kt);
        let gf_t: Tile<f32, { [1] }> = g.partition(const_shape![1]).load([ec]);
        let gf: f32 = tile_to_scalar(gf_t.reshape(const_shape![]));
        let acc: Tile<f32, { [BR, TG] }> = scale_cols::<BR, TG>(acc, gs, p, gf);
        let y: Tile<f32, { [TG, HBR] }> = grouped_swiglu::<BR, HBR, TG>(acc, gate_cap, up_cap);
        let y16: Tile<f16, { [TG, HBR] }> = convert_tile(y);
        let mut hp = unsafe { h.partition_full_mut(const_shape![TG, HBR]) };
        hp.store(y16, [p, pid.1]);
    }

    /// NVFP4 down product of tile `pid.0` into `out` rows in padded order
    /// (`moe_combine` gathers them). Grid: (max_tiles, H / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_down_fp4<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32, const TG: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        a1: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s1: &Tensor<f8e4m3fn, { [-1, -1] }>,
        a2: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s2: &Tensor<f8e4m3fn, { [-1, -1] }>,
        gs: &Tensor<f32, { [-1] }>,
        plan: &Tensor<i32, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        ws: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g: &Tensor<f32, { [-1] }>,
        row_tiles_per_expert: i32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let p: i32 = pid.0;
        let (e, _first, _cnt): (i32, i32, i32) = moe_tile_expert(plan, p);
        let mut kt: i32 = 0i32;
        if e < 128i32 {
            kt = k_tiles;
        }
        let ec_t: Tile<i32, { [] }> = min_tile(scalar_to_tile(e), scalar_to_tile(127i32));
        let ec: i32 = tile_to_scalar(ec_t);
        let rt: i32 = ec * row_tiles_per_expert + pid.1;
        let acc: Tile<f32, { [BR, TG] }> =
            fp4_tile_product::<BR, BK, BKP, BKS, TG>(w, ws, a1, s1, a2, s2, rt, p, kt);
        let gf_t: Tile<f32, { [1] }> = g.partition(const_shape![1]).load([ec]);
        let gf: f32 = tile_to_scalar(gf_t.reshape(const_shape![]));
        let acc: Tile<f32, { [BR, TG] }> = scale_cols::<BR, TG>(acc, gs, p, gf);
        let y: Tile<f32, { [TG, BR] }> = acc.transpose();
        let mut op = unsafe { out.partition_full_mut(const_shape![TG, BR]) };
        op.store(y, [p, pid.1]);
    }

    /// MXFP8 gate_up on the block-scaled FP8 tensor cores. Grid: (max_tiles, 2I / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_up_mx8<const BR: i32, const HBR: i32, const BK: i32, const BKS: i32, const TG: i32>(
        h: &Tensor<f16, { [-1, -1] }>,
        a1: &Tensor<f8e4m3fn, { [-1, -1] }>,
        s1: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        a2: &Tensor<f8e4m3fn, { [-1, -1] }>,
        s2: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        plan: &Tensor<i32, { [-1, -1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        ws: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        row_tiles_per_expert: i32,
        k_tiles: i32,
        gate_cap: f32,
        up_cap: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let p: i32 = pid.0;
        let (e, _first, _cnt): (i32, i32, i32) = moe_tile_expert(plan, p);
        let mut kt: i32 = 0i32;
        if e < 128i32 {
            kt = k_tiles;
        }
        let ec_t: Tile<i32, { [] }> = min_tile(scalar_to_tile(e), scalar_to_tile(127i32));
        let ec: i32 = tile_to_scalar(ec_t);
        let rt: i32 = ec * row_tiles_per_expert + pid.1;
        let acc: Tile<f32, { [BR, TG] }> =
            mx8_tile_product::<BR, BK, BKS, TG>(w, ws, a1, s1, a2, s2, rt, p, kt);
        let y: Tile<f32, { [TG, HBR] }> = grouped_swiglu::<BR, HBR, TG>(acc, gate_cap, up_cap);
        let y16: Tile<f16, { [TG, HBR] }> = convert_tile(y);
        let mut hp = unsafe { h.partition_full_mut(const_shape![TG, HBR]) };
        hp.store(y16, [p, pid.1]);
    }

    /// MXFP8 down product. Grid: (max_tiles, H / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_down_mx8<const BR: i32, const BK: i32, const BKS: i32, const TG: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        a1: &Tensor<f8e4m3fn, { [-1, -1] }>,
        s1: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        a2: &Tensor<f8e4m3fn, { [-1, -1] }>,
        s2: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        plan: &Tensor<i32, { [-1, -1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        ws: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        row_tiles_per_expert: i32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let p: i32 = pid.0;
        let (e, _first, _cnt): (i32, i32, i32) = moe_tile_expert(plan, p);
        let mut kt: i32 = 0i32;
        if e < 128i32 {
            kt = k_tiles;
        }
        let ec_t: Tile<i32, { [] }> = min_tile(scalar_to_tile(e), scalar_to_tile(127i32));
        let ec: i32 = tile_to_scalar(ec_t);
        let rt: i32 = ec * row_tiles_per_expert + pid.1;
        let acc: Tile<f32, { [BR, TG] }> =
            mx8_tile_product::<BR, BK, BKS, TG>(w, ws, a1, s1, a2, s2, rt, p, kt);
        let y: Tile<f32, { [TG, BR] }> = acc.transpose();
        let mut op = unsafe { out.partition_full_mut(const_shape![TG, BR]) };
        op.store(y, [p, pid.1]);
    }

    /// Weighted sum of the top-k expert outputs of each token (fp32, as in
    /// `Inkling2LoopExperts`); assignment (t, k)'s output is row `pos[t, k]`
    /// of `expert_out`. Grid: (T, nch).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_combine(
        out: &Tensor<f32, { [-1, -1] }>,
        expert_out: &Tensor<f32, { [-1, -1] }>,
        weights: &Tensor<f32, { [-1, -1] }>,
        pos: &Tensor<i32, { [-1, -1] }>,
        out_row0: i32,
        hidden: i32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); expert_out.set_token(tok); weights.set_token(tok); pos.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1;
        let rows: Tile<i32, { [1, 8] }> = pos.partition(const_shape![1, 8]).load([t, 0i32]);
        let p: PointerTile<*const f32, { [] }> = pointer_to_tile(expert_out.as_ptr());
        let p: PointerTile<*const f32, { [1, 1] }> = p.reshape(const_shape![1, 1]);
        let p: PointerTile<*const f32, { [8, 256] }> = p.broadcast(const_shape![8, 256]);
        let r: Tile<i32, { [8, 1] }> = rows.reshape(const_shape![8, 1]);
        let ldt: Tile<i32, { [8, 1] }> = broadcast_scalar(hidden, const_shape![8, 1]);
        let cols: Tile<i32, { [256] }> = iota(const_shape![256]);
        let c0: Tile<i32, { [256] }> = broadcast_scalar(c * 256i32, const_shape![256]);
        let cols: Tile<i32, { [1, 256] }> = (cols + c0).reshape(const_shape![1, 256]);
        let off: Tile<i32, { [8, 256] }> =
            (r * ldt).broadcast(const_shape![8, 256]) + cols.broadcast(const_shape![8, 256]);
        let addrs: PointerTile<*const f32, { [8, 256] }> = addptr_tile(p, off);
        // SAFETY: `pos` holds rows of `expert_out` and `c * 256 + 256 <= hidden`.
        let (x, _tok): (Tile<f32, { [8, 256] }>, Token) = unsafe {
            load_ptr_tko(addrs, ordering::Relaxed, Some(scope::Device), None, None, None, Latency::<0>)
        };
        let w: Tile<f32, { [1, 8] }> = weights.partition(const_shape![1, 8]).load([t, 0i32]);
        let w: Tile<f32, { [8, 1] }> = w.reshape(const_shape![8, 1]);
        let y: Tile<f32, { [256] }> = reduce_sum(x * w.broadcast(const_shape![8, 256]), 0i32);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 256]) };
        op.store(y.reshape(const_shape![1, 256]), [out_row0 + t, c]);
    }

    /// Q8_0 dense GEMV for decode: `out[out_row, r] = sum_k w[r, k] *
    /// s[r, k / 32] * x[x_row, k]`, int8 `w` and f16 `s`, f32 accumulation.
    /// Grid: (ceil(M / BR),).
    #[cutile::entry(print_ir = false)]
    unsafe fn gemv_q8<const BR: i32, const BK: i32, const BKS: i32, const LAT: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<i8, { [-1, -1] }>,
        s: &Tensor<f16, { [-1, -1] }>,
        x_row: i32,
        out_row: i32,
        k_tiles: i32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); x.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let wp = w.partition(const_shape![BR, BK]);
        let sp = s.partition(const_shape![BR, BKS]);
        let xp = x.partition(const_shape![1, BK]);
        let mut acc: Tile<f32, { [BR, BKS] }> = constant(0.0f32, const_shape![BR, BKS]);
        for kk in 0i32..k_tiles {
            let w8: Tile<i8, { [BR, BK] }> = wp.load_pipelined::<LAT>([pid.0, kk]);
            let wv: Tile<f32, { [BR, BK] }> = convert_tile(w8);
            let x16: Tile<f16, { [1, BK] }> = xp.load([x_row, kk]);
            let xv: Tile<f32, { [1, BK] }> = convert_tile(x16);
            let p: Tile<f32, { [BR, BK] }> = wv * xv.broadcast(const_shape![BR, BK]);
            let p3: Tile<f32, { [BR, BKS, 32] }> = p.reshape(const_shape![BR, BKS, 32]);
            let blk: Tile<f32, { [BR, BKS] }> = reduce_sum(p3, 2i32);
            let s16: Tile<f16, { [BR, BKS] }> = sp.load_pipelined::<LAT>([pid.0, kk]);
            let sc: Tile<f32, { [BR, BKS] }> = convert_tile(s16);
            acc = acc + blk * sc;
        }
        let y: Tile<f32, { [BR] }> = reduce_sum(acc, 1i32);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BR]) };
        op.store(y.reshape(const_shape![1, BR]), [out_row, pid.0]);
    }

    /// Q8_0 GEMM for a few rows (speculative verify / draft unembedding):
    /// `out[r, m] = sum_k w[m, k] * s[m, k / 32] * x[r, k]` for NR rows,
    /// starting at row `x_tile * NR` of `x` and `out_tile * NR` of `out`,
    /// reading each weight tile once. The weight
    /// tile is dequantized to f16 and multiplied on tensor cores
    /// (`[BR, BK] x [BK, NR]`). Rows of `out` past its extent are masked;
    /// rows of `x` past the caller's row count produce ignored output rows.
    /// Grid: (ceil(M / BR),).
    #[cutile::entry(print_ir = false)]
    unsafe fn gemm_q8_rows<const BR: i32, const BK: i32, const BKS: i32, const NR: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<i8, { [-1, -1] }>,
        s: &Tensor<f16, { [-1, -1] }>,
        x_tile: i32,
        out_tile: i32,
        k_tiles: i32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); x.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let wp = w.partition(const_shape![BR, BK]);
        let sp = s.partition(const_shape![BR, BKS]);
        let xp = x.partition(const_shape![NR, BK]);
        let mut acc: Tile<f32, { [BR, NR] }> = constant(0.0f32, const_shape![BR, NR]);
        for kk in 0i32..k_tiles {
            let w8: Tile<i8, { [BR, BK] }> = wp.load_pipelined::<2>([pid.0, kk]);
            let wv: Tile<f32, { [BR, BK] }> = convert_tile(w8);
            let s16: Tile<f16, { [BR, BKS] }> = sp.load_pipelined::<2>([pid.0, kk]);
            let sc: Tile<f32, { [BR, BKS] }> = convert_tile(s16);
            let sc3: Tile<f32, { [BR, BKS, 1] }> = sc.reshape(const_shape![BR, BKS, 1]);
            let w3: Tile<f32, { [BR, BKS, 32] }> = wv.reshape(const_shape![BR, BKS, 32]);
            let w3: Tile<f32, { [BR, BKS, 32] }> = w3 * sc3.broadcast(const_shape![BR, BKS, 32]);
            let wd: Tile<f32, { [BR, BK] }> = w3.reshape(const_shape![BR, BK]);
            let wd16: Tile<f16, { [BR, BK] }> = convert_tile(wd);
            let x16: Tile<f16, { [NR, BK] }> = xp.load([x_tile, kk]);
            acc = mma(wd16, x16.transpose(), acc);
        }
        let mut op = unsafe { out.partition_full_mut(const_shape![NR, BR]) };
        op.store(acc.transpose(), [out_tile, pid.0]);
    }

    /// `lowbias32` integer hash (Chris Wellons), for counter-based noise, on
    /// i32 bits (u32 tile constants did not lower correctly in cuTile 0.5):
    /// right shifts are arithmetic, so they are masked to act logically, and
    /// the multiplies wrap.
    fn hash_i32<const BS: i32>(x: Tile<i32, { [BS] }>) -> Tile<i32, { [BS] }> {
        let s16: Tile<i32, { [BS] }> = constant(16i32, const_shape![BS]);
        let s15: Tile<i32, { [BS] }> = constant(15i32, const_shape![BS]);
        let lo16: Tile<i32, { [BS] }> = constant(0xffffi32, const_shape![BS]);
        let lo17: Tile<i32, { [BS] }> = constant(0x1ffffi32, const_shape![BS]);
        let m1: Tile<i32, { [BS] }> = constant(0x7feb352di32, const_shape![BS]);
        // 0x846ca68b as i32.
        let m2: Tile<i32, { [BS] }> = constant(-2073254261i32, const_shape![BS]);
        let x: Tile<i32, { [BS] }> = xori(x, andi(shri(x, s16), lo16));
        let x: Tile<i32, { [BS] }> = x * m1;
        let x: Tile<i32, { [BS] }> = xori(x, andi(shri(x, s15), lo17));
        let x: Tile<i32, { [BS] }> = x * m2;
        xori(x, andi(shri(x, s16), lo16))
    }

    /// `final_logit_softcapping` applied in place, then the first stage of
    /// next-token selection over the capped logits `z`: per-block argmax of
    /// `z` (greedy, `inv_temp == 0`) or of `z * inv_temp + gumbel` (the
    /// Gumbel-max trick, an exact sample from `softmax(z * inv_temp)`). The
    /// noise is a hash of (seed, position, token id), so it needs no RNG
    /// state. `samp = [inv_temp as f32 bits, seed]`. Ties go to the lowest
    /// token id. Grid: (ceil(vocab / BS),).
    #[cutile::entry(print_ir = false)]
    unsafe fn logits_select<const BS: i32>(
        logits: &Tensor<f32, { [-1] }>,
        block_val: &Tensor<f32, { [-1] }>,
        block_idx: &Tensor<i32, { [-1] }>,
        samp: &Tensor<i32, { [-1] }>,
        pos: &Tensor<i32, { [-1] }>,
        vocab: i32,
        cap: f32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { logits.set_token(tok); block_val.set_token(tok); block_idx.set_token(tok); samp.set_token(tok); pos.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = pid.0;
        let x: Tile<f32, { [BS] }> = logits.partition(const_shape![BS]).load([b]);
        let inv_cap: Tile<f32, { [BS] }> = broadcast_scalar(1.0f32 / cap, const_shape![BS]);
        let capb: Tile<f32, { [BS] }> = broadcast_scalar(cap, const_shape![BS]);
        let z: Tile<f32, { [BS] }> = tanh(x * inv_cap) * capb;
        let mut lp = unsafe { logits.partition_full_mut(const_shape![BS]) };
        lp.store(z, [b]);

        let sp = samp.partition(const_shape![1]);
        let it_i: Tile<i32, { [1] }> = sp.load([0i32]);
        let it_f: Tile<f32, { [1] }> = bitcast(it_i);
        let inv_t: f32 = tile_to_scalar(it_f.reshape(const_shape![]));
        let seed_t: Tile<i32, { [1] }> = sp.load([1i32]);
        let seed: i32 = tile_to_scalar(seed_t.reshape(const_shape![]));
        let p: i32 = load_pos(pos);

        let lane: Tile<i32, { [BS] }> = iota(const_shape![BS]);
        let base: Tile<i32, { [BS] }> = broadcast_scalar(b * BS, const_shape![BS]);
        let idx: Tile<i32, { [BS] }> = base + lane;
        // h = hash(idx ^ hash(seed ^ hash(pos)))
        let pb: Tile<i32, { [BS] }> = broadcast_scalar(p, const_shape![BS]);
        let sb: Tile<i32, { [BS] }> = broadcast_scalar(seed, const_shape![BS]);
        let hp: Tile<i32, { [BS] }> = hash_i32::<BS>(pb);
        let hs: Tile<i32, { [BS] }> = hash_i32::<BS>(xori(hp, sb));
        let h: Tile<i32, { [BS] }> = hash_i32::<BS>(xori(hs, idx));
        // u = (top 23 bits + 0.5) / 2^23, strictly inside (0, 1) in f32.
        // Not 24 bits: h + 0.5 needs 25 significant bits above 2^23 and
        // rounds, so u came out exactly 1.0 for one hash in 2^24, giving
        // g = +inf; over 200K vocabulary entries that replaced ~1.2% of all
        // sampled tokens with a uniformly random one. `e` is also clamped
        // above 0 in case `log` rounds 1 - 2^-24 to 0.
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
        let g: Tile<f32, { [BS] }> = zero - log(e);
        let itb: Tile<f32, { [BS] }> = broadcast_scalar(inv_t, const_shape![BS]);
        let sample: Tile<bool, { [BS] }> = gt_tile(itb, zero);
        let score: Tile<f32, { [BS] }> = select(sample, z * itb + g, z);

        let vb: Tile<i32, { [BS] }> = broadcast_scalar(vocab, const_shape![BS]);
        let valid: Tile<bool, { [BS] }> = lt_tile(idx, vb);
        let neg: Tile<f32, { [BS] }> = constant(-3.0e38f32, const_shape![BS]);
        let score: Tile<f32, { [BS] }> = select(valid, score, neg);
        let mx: Tile<f32, { [1] }> = reduce_max(score, 0i32);
        let mx_s: f32 = tile_to_scalar(mx.reshape(const_shape![]));
        let mxb: Tile<f32, { [BS] }> = broadcast_scalar(mx_s, const_shape![BS]);
        let big: Tile<i32, { [BS] }> = constant(2147483647i32, const_shape![BS]);
        let cand: Tile<i32, { [BS] }> = select(eq_tile(score, mxb), idx, big);
        let ix: Tile<i32, { [1] }> = reduce_min(cand, 0i32);
        let ix_s: i32 = tile_to_scalar(ix.reshape(const_shape![]));
        let mx_t: Tile<f32, { [] }> = scalar_to_tile(mx_s);
        let ix_t: Tile<i32, { [] }> = scalar_to_tile(ix_s);
        let mut vp = unsafe { block_val.partition_full_mut(const_shape![1]) };
        let mut ip = unsafe { block_idx.partition_full_mut(const_shape![1]) };
        vp.store(mx_t.reshape(const_shape![1]), [b]);
        ip.store(ix_t.reshape(const_shape![1]), [b]);
    }

    /// Second selection stage: the winning token over the `nblocks` block
    /// results of `logits_select` (lowest id on ties), written to `out[0]`.
    /// `NB` is a power of two >= `nblocks`. Grid: (1,).
    #[cutile::entry(print_ir = false)]
    unsafe fn select_reduce<const NB: i32>(
        out: &Tensor<u32, { [-1] }>,
        block_val: &Tensor<f32, { [-1] }>,
        block_idx: &Tensor<i32, { [-1] }>,
        nblocks: i32,
    ) {
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); block_val.set_token(tok); block_idx.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
        let v: Tile<f32, { [NB] }> = block_val.partition(const_shape![NB]).load([0i32]);
        let ix: Tile<i32, { [NB] }> = block_idx.partition(const_shape![NB]).load([0i32]);
        let lane: Tile<i32, { [NB] }> = iota(const_shape![NB]);
        let nb: Tile<i32, { [NB] }> = broadcast_scalar(nblocks, const_shape![NB]);
        let valid: Tile<bool, { [NB] }> = lt_tile(lane, nb);
        let neg: Tile<f32, { [NB] }> = constant(-3.0e38f32, const_shape![NB]);
        let v: Tile<f32, { [NB] }> = select(valid, v, neg);
        let mx: Tile<f32, { [1] }> = reduce_max(v, 0i32);
        let mx_s: f32 = tile_to_scalar(mx.reshape(const_shape![]));
        let mxb: Tile<f32, { [NB] }> = broadcast_scalar(mx_s, const_shape![NB]);
        let big: Tile<i32, { [NB] }> = constant(2147483647i32, const_shape![NB]);
        let hit: Tile<bool, { [NB] }> = eq_tile(v, mxb);
        let cand: Tile<i32, { [NB] }> = select(valid, select(hit, ix, big), big);
        let w: Tile<i32, { [1] }> = reduce_min(cand, 0i32);
        let w_s: i32 = tile_to_scalar(w.reshape(const_shape![]));
        let w_t: Tile<i32, { [] }> = scalar_to_tile(w_s);
        let w_t: Tile<i32, { [1] }> = w_t.reshape(const_shape![1]);
        let w: Tile<u32, { [1] }> = bitcast(w_t);
        let mut op = unsafe { out.partition_full_mut(const_shape![1]) };
        op.store(w, [0i32]);
    }

    // ---- Weight loading (`weights::load` converts bf16 on the device) -------
    //
    // Both take flat views (`[n / W, W]`), so one launch shape covers every
    // matrix and the JIT key barely varies with the weight's dimensions.

    /// bf16 -> f16, rounding like `f16::from_f32(bf16.to_f32())` (nearest
    /// even). `x` and `out` are `[n / BK, BK]`. Grid: (ceil(n / (BR * BK)),).
    #[cutile::entry(print_ir = false)]
    unsafe fn load_bf16_to_f16<const BR: i32, const BK: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<bf16, { [-1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let v: Tile<bf16, { [BR, BK] }> = x.partition(const_shape![BR, BK]).load([pid.0, 0i32]);
        let f: Tile<f32, { [BR, BK] }> = convert_tile(v);
        let h: Tile<f16, { [BR, BK] }> = convert_tile(f);
        let mut op = unsafe { out.partition_full_mut(const_shape![BR, BK]) };
        op.store(h, [pid.0, 0i32]);
    }

    /// bf16 -> Q8_0 over `[nb, 32]` blocks (`q` the same shape, `s` `[nb]`),
    /// bit-identical to `weights::quantize_q8_0`: `d16 = f16(amax / 127)`,
    /// `id = d > 0 ? 1 / d : 0` with IEEE division (`/`; `true_div` lowers
    /// to an approximate, flush-to-zero divide, which happened to match on
    /// the test data but is not guaranteed to), and
    /// `q = min(round(|x * id|), 127) * sign`, rounding half away from zero
    /// via the exact fraction (`x + 0.5` would round 0.49999997 up).
    /// BB blocks per CTA. Grid: (ceil(nb / BB),).
    #[cutile::entry(print_ir = false)]
    unsafe fn load_bf16_to_q8<const BB: i32>(
        q: &Tensor<i8, { [-1, -1] }>,
        s: &Tensor<f16, { [-1] }>,
        x: &Tensor<bf16, { [-1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let v: Tile<bf16, { [BB, 32] }> = x.partition(const_shape![BB, 32]).load([pid.0, 0i32]);
        let f: Tile<f32, { [BB, 32] }> = convert_tile(v);
        let amax: Tile<f32, { [BB] }> = reduce_max(absf(f), 1i32);
        let c127: Tile<f32, { [BB] }> = constant(127.0f32, const_shape![BB]);
        let d16: Tile<f16, { [BB] }> = convert_tile(amax / c127);
        let d: Tile<f32, { [BB] }> = convert_tile(d16);
        let zero: Tile<f32, { [BB] }> = constant(0.0f32, const_shape![BB]);
        let one: Tile<f32, { [BB] }> = constant(1.0f32, const_shape![BB]);
        let pos: Tile<bool, { [BB] }> = gt_tile(d, zero);
        let d_safe: Tile<f32, { [BB] }> = select(pos, d, one);
        let id: Tile<f32, { [BB] }> = select(pos, one / d_safe, zero);
        let id2: Tile<f32, { [BB, 1] }> = id.reshape(const_shape![BB, 1]);
        let xs: Tile<f32, { [BB, 32] }> = f * id2.broadcast(const_shape![BB, 32]);
        let ax: Tile<f32, { [BB, 32] }> = absf(xs);
        let ti: Tile<i32, { [BB, 32] }> = ftoi(ax, rounding::NearestIntToZero);
        let t: Tile<f32, { [BB, 32] }> = itof(ti, rounding::NearestEven);
        let fr: Tile<f32, { [BB, 32] }> = ax - t;
        let zero2: Tile<f32, { [BB, 32] }> = constant(0.0f32, const_shape![BB, 32]);
        let one2: Tile<f32, { [BB, 32] }> = constant(1.0f32, const_shape![BB, 32]);
        let half2: Tile<f32, { [BB, 32] }> = constant(0.5f32, const_shape![BB, 32]);
        let max2: Tile<f32, { [BB, 32] }> = constant(127.0f32, const_shape![BB, 32]);
        let up: Tile<f32, { [BB, 32] }> = select(ge_tile(fr, half2), one2, zero2);
        let r: Tile<f32, { [BB, 32] }> = min_tile(t + up, max2);
        let neg: Tile<bool, { [BB, 32] }> = lt_tile(xs, zero2);
        let rs: Tile<f32, { [BB, 32] }> = select(neg, zero2 - r, r);
        let codes: Tile<i8, { [BB, 32] }> = ftoi(rs, rounding::NearestIntToZero);
        let mut qp = unsafe { q.partition_full_mut(const_shape![BB, 32]) };
        qp.store(codes, [pid.0, 0i32]);
        let mut sp = unsafe { s.partition_full_mut(const_shape![BB]) };
        sp.store(d16, [pid.0]);
    }
}

pub use inkling_kernels::*;
