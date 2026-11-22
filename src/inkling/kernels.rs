//! cuTile kernels for the Inkling-2-Mini looped transformer.
//!
//! Layout conventions (see `engine.rs`):
//! - Every f32 activation lives in one slot buffer. `depth_attn` sees it as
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

    /// `Inkling2LoopBlockAttentionResidual` / `Inkling2LoopMessageAttentionResidual`:
    /// softmax attention over depth with learned queries. Keys and values are
    /// the unweighted-RMS-normalized states: the block slots selected by
    /// `block_mask` (bits over slots 0..8) plus the partial state in slot
    /// `partial_slot`. Grid: (T, NQ); query q writes slot `out_slot0 + q`.
    #[cutile::entry(print_ir = false)]
    unsafe fn depth_attn<const CH: i32>(
        st: &Tensor<f32, { [-1, -1, -1] }>,
        queries: &Tensor<f32, { [-1, -1] }>,
        block_mask: i32,
        partial_slot: i32,
        out_slot0: i32,
        nch: i32,
        inv_n: f32,
        eps: f32,
        scale: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let q: i32 = pid.1;
        let p8 = st.partition(const_shape![8, 1, CH]);
        let p1 = st.partition(const_shape![1, 1, CH]);
        let qp = queries.partition(const_shape![1, CH]);

        let lane: Tile<i32, { [8] }> = iota(const_shape![8]);
        let mask_t: Tile<i32, { [8] }> = broadcast_scalar(block_mask, const_shape![8]);
        let one_i: Tile<i32, { [8] }> = constant(1i32, const_shape![8]);
        let bits: Tile<i32, { [8] }> = andi(shri(mask_t, lane), one_i);
        let valid: Tile<bool, { [8] }> = eq_tile(bits, one_i);
        let valid2: Tile<bool, { [8, 1] }> = valid.reshape(const_shape![8, 1]);
        let valid_b: Tile<bool, { [8, CH] }> = valid2.broadcast(const_shape![8, CH]);
        let zero_x: Tile<f32, { [8, CH] }> = constant(0.0f32, const_shape![8, CH]);

        let mut ss: Tile<f32, { [8] }> = constant(0.0f32, const_shape![8]);
        let mut dot: Tile<f32, { [8] }> = constant(0.0f32, const_shape![8]);
        let mut ssp: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        let mut dotp: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for c in 0i32..nch {
            let xb: Tile<f32, { [8, 1, CH] }> = p8.load([0i32, t, c]);
            let xb: Tile<f32, { [8, CH] }> = xb.reshape(const_shape![8, CH]);
            let x: Tile<f32, { [8, CH] }> = select(valid_b, xb, zero_x);
            let qv: Tile<f32, { [1, CH] }> = qp.load([q, c]);
            let qb: Tile<f32, { [8, CH] }> = qv.broadcast(const_shape![8, CH]);
            let s1: Tile<f32, { [8] }> = reduce_sum(x * x, 1i32);
            let d1: Tile<f32, { [8] }> = reduce_sum(x * qb, 1i32);
            ss = ss + s1;
            dot = dot + d1;
            let pv: Tile<f32, { [1, 1, CH] }> = p1.load([partial_slot, t, c]);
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
        let coefb: Tile<f32, { [8, CH] }> = coef2.broadcast(const_shape![8, CH]);
        let coefpb: Tile<f32, { [1, CH] }> = coefp.broadcast(const_shape![1, CH]);

        let mut op = unsafe { st.partition_full_mut(const_shape![1, 1, CH]) };
        for c in 0i32..nch {
            let xb: Tile<f32, { [8, 1, CH] }> = p8.load([0i32, t, c]);
            let xb: Tile<f32, { [8, CH] }> = xb.reshape(const_shape![8, CH]);
            let x: Tile<f32, { [8, CH] }> = select(valid_b, xb, zero_x);
            let acc: Tile<f32, { [CH] }> = reduce_sum(x * coefb, 0i32);
            let acc: Tile<f32, { [1, CH] }> = acc.reshape(const_shape![1, CH]);
            let pv: Tile<f32, { [1, 1, CH] }> = p1.load([partial_slot, t, c]);
            let pv: Tile<f32, { [1, CH] }> = pv.reshape(const_shape![1, CH]);
            let y: Tile<f32, { [1, CH] }> = acc + pv * coefpb;
            op.store(y.reshape(const_shape![1, 1, CH]), [out_slot0 + q, t, c]);
        }
    }

    /// `Inkling2LoopRMSNorm` (weighted) from f32 rows to an f16 GEMM input.
    /// Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn rms_norm_f16out<const CH: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        src: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f16, { [-1] }>,
        src_row0: i32,
        out_row0: i32,
        nch: i32,
        inv_n: f32,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let sp = src.partition(const_shape![1, CH]);
        let wp = w.partition(const_shape![CH]);
        let mut ss: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for c in 0i32..nch {
            let x: Tile<f32, { [1, CH] }> = sp.load([src_row0 + t, c]);
            let s: Tile<f32, { [1] }> = reduce_sum(x * x, 1i32);
            ss = ss + s;
        }
        let inv: f32 = inv_rms(ss, inv_n, eps);
        let invb: Tile<f32, { [1, CH] }> = inv.broadcast(const_shape![1, CH]);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, CH]) };
        for c in 0i32..nch {
            let x: Tile<f32, { [1, CH] }> = sp.load([src_row0 + t, c]);
            let w16: Tile<f16, { [CH] }> = wp.load([c]);
            let wv: Tile<f32, { [CH] }> = convert_tile(w16);
            let wv: Tile<f32, { [1, CH] }> = wv.reshape(const_shape![1, CH]);
            let y: Tile<f32, { [1, CH] }> = x * invb * wv;
            let y16: Tile<f16, { [1, CH] }> = convert_tile(y);
            op.store(y16, [out_row0 + t, c]);
        }
    }

    /// First half of `Inkling2LoopMessageGate`: `cat(rms(h), rms(message))`
    /// as the f16 input of the rank-64 down projection. Grid: (T,).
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

    /// Second half of `Inkling2LoopMessageGate`:
    /// `(1 - tanh(Wf g)) * h + tanh(Wg g) * message`. Grid: (T, nch).
    #[cutile::entry(print_ir = false)]
    unsafe fn msg_gate_apply(
        out: &Tensor<f32, { [-1, -1] }>,
        src: &Tensor<f32, { [-1, -1] }>,
        g: &Tensor<f32, { [-1, -1] }>,
        wf: &Tensor<f32, { [-1, -1] }>,
        wg: &Tensor<f32, { [-1, -1] }>,
        h_row0: i32,
        m_row0: i32,
        out_row0: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1;
        let gv: Tile<f32, { [1, 64] }> = g.partition(const_shape![1, 64]).load([t, 0i32]);
        let gb: Tile<f32, { [256, 64] }> = gv.broadcast(const_shape![256, 64]);
        let wft: Tile<f32, { [256, 64] }> = wf.partition(const_shape![256, 64]).load([c, 0i32]);
        let wgt: Tile<f32, { [256, 64] }> = wg.partition(const_shape![256, 64]).load([c, 0i32]);
        let f: Tile<f32, { [256] }> = tanh(reduce_sum(wft * gb, 1i32));
        let gn: Tile<f32, { [256] }> = tanh(reduce_sum(wgt * gb, 1i32));
        let sp = src.partition(const_shape![1, 256]);
        let h: Tile<f32, { [1, 256] }> = sp.load([h_row0 + t, c]);
        let m: Tile<f32, { [1, 256] }> = sp.load([m_row0 + t, c]);
        let h: Tile<f32, { [256] }> = h.reshape(const_shape![256]);
        let m: Tile<f32, { [256] }> = m.reshape(const_shape![256]);
        let one: Tile<f32, { [256] }> = constant(1.0f32, const_shape![256]);
        let y: Tile<f32, { [256] }> = (one - f) * h + gn * m;
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 256]) };
        op.store(y.reshape(const_shape![1, 256]), [out_row0 + t, c]);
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

    /// `Inkling2LoopRelativePositionBias` up to the gather: per-head relative
    /// states (scale, L2 clip, optional log scale) times the profile bank
    /// `proj[d_rel, rel_extent]`, i.e. the bias for every backward distance.
    /// Grid: (T, heads). `rel_chunk0` is the column offset of the relative
    /// states in `qs` divided by 16.
    #[cutile::entry(print_ir = false)]
    unsafe fn rel_table(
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
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let h: i32 = pid.1;
        let x: Tile<f32, { [1, 16] }> = qs.partition(const_shape![1, 16]).load([t, rel_chunk0 + h]);
        let s16: Tile<f16, { [1, 16] }> = scale.partition(const_shape![1, 16]).load([h, 0i32]);
        let s: Tile<f32, { [1, 16] }> = convert_tile(s16);
        let y: Tile<f32, { [1, 16] }> = x * s;
        let ss: Tile<f32, { [1] }> = reduce_sum(y * y, 1i32);
        let ss: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let mut f: f32 = l2_clip_factor(ss, thr);
        if log_scale == 1i32 {
            f = f * log_scale_factor(load_pos(pos) + t, alpha, inv_n_floor);
        }
        let fb: Tile<f32, { [1, 16] }> = f.broadcast(const_shape![1, 16]);
        let y: Tile<f32, { [1, 16] }> = y * fb;
        let yc: Tile<f32, { [16, 1] }> = y.reshape(const_shape![16, 1]);
        let yb: Tile<f32, { [16, 1024] }> = yc.broadcast(const_shape![16, 1024]);
        let pr16: Tile<f16, { [16, 1024] }> =
            proj.partition(const_shape![16, 1024]).load([0i32, 0i32]);
        let pr: Tile<f32, { [16, 1024] }> = convert_tile(pr16);
        let bias: Tile<f32, { [1024] }> = reduce_sum(pr * yb, 0i32);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 1, 1024]) };
        op.store(bias.reshape(const_shape![1, 1, 1024]), [t, h, 0i32]);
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
    /// Grid: (T, kv_heads).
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
    ) {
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
        let y16: Tile<f16, { [1, 128] }> = convert_tile(y * fb);
        let mut op = unsafe { cache.partition_full_mut(const_shape![1, 1, 128]) };
        let pos0: i32 = load_pos(pos);
        op.store(y16.reshape(const_shape![1, 1, 128]), [h, pos0 + t, 0i32]);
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
    ) {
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
    }

    /// Advance a 3-row causal-conv state by `t_len` new rows:
    /// `new = cat(old, src[0..t_len])[-3:]`. `src` columns are read from chunk
    /// `src_chunk0 + pid.0`. Ping-pong buffers, so `old` and `new` never alias.
    /// Grid: (C / 128,).
    #[cutile::entry(print_ir = false)]
    unsafe fn conv_state_update(
        new: &Tensor<f32, { [-1, -1] }>,
        old: &Tensor<f32, { [-1, -1] }>,
        src: &Tensor<f32, { [-1, -1] }>,
        src_row0: i32,
        src_chunk0: i32,
        t_len: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c: i32 = pid.0;
        let op_ = old.partition(const_shape![1, 128]);
        let sp = src.partition(const_shape![1, 128]);
        let mut np = unsafe { new.partition_full_mut(const_shape![1, 128]) };
        for i in 0i32..3i32 {
            let j: i32 = t_len + i;
            let mut v: Tile<f32, { [1, 128] }> = constant(0.0f32, const_shape![1, 128]);
            if j < 3i32 {
                v = op_.load([j, c]);
            } else {
                v = sp.load([src_row0 + j - 3i32, src_chunk0 + c]);
            }
            np.store(v, [i, c]);
        }
    }

    /// Split-K (flash-decoding) partial for `Inkling2LoopSlidingAttention` /
    /// `Inkling2LoopFullAttention`, used for decode and other short chunks.
    /// Grid: (T, heads, SPLITS). Block (t, h, s) covers the s-th of SPLITS
    /// equal runs of the BN-key tiles in the query's range `[start, p]`
    /// (window start, or 0 for global layers): scaled dot products plus the
    /// relative position bias for distances `< rel_extent`, with a CUDA-core
    /// online softmax. It writes the unnormalized running max `m`, sum `l`
    /// and value accumulator to row `(t * heads + h) * SPLITS + s` of
    /// `part_acc` and to `[t * heads + h, s]` of `part_m` / `part_l`; a split
    /// with no tiles writes `m = -1e30, l = 0, acc = 0`. `attention_merge`
    /// combines the splits with the sink logit and output gate.
    #[cutile::entry(print_ir = false)]
    unsafe fn attention_split<const BN: i32, const SPLITS: i32>(
        part_acc: &Tensor<f32, { [-1, -1] }>,
        part_m: &Tensor<f32, { [-1, -1] }>,
        part_l: &Tensor<f32, { [-1, -1] }>,
        q: &Tensor<f16, { [-1, -1, -1] }>,
        kc: &Tensor<f16, { [-1, -1, -1] }>,
        vc: &Tensor<f16, { [-1, -1, -1] }>,
        rel: &Tensor<f32, { [-1, -1, -1] }>,
        pos: &Tensor<i32, { [-1] }>,
        window: i32,
        group: i32,
        num_heads: i32,
        rel_extent: i32,
        scale: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let h: i32 = pid.1;
        let split: i32 = pid.2;
        let kvh: i32 = h / group;
        let p: i32 = load_pos(pos) + t;
        let mut start: i32 = 0i32;
        if window > 0i32 {
            let s_t: Tile<i32, { [] }> =
                max_tile(scalar_to_tile(p - window + 1i32), scalar_to_tile(0i32));
            start = tile_to_scalar(s_t);
        }
        let tile0: i32 = start / BN;
        let tile_end: i32 = p / BN + 1i32;
        let per: i32 = (tile_end - tile0 + SPLITS - 1i32) / SPLITS;
        let jt0: i32 = tile0 + split * per;
        let jt1_t: Tile<i32, { [] }> =
            min_tile(scalar_to_tile(jt0 + per), scalar_to_tile(tile_end));
        let jt1: i32 = tile_to_scalar(jt1_t);

        let q16: Tile<f16, { [1, 1, 128] }> =
            q.partition(const_shape![1, 1, 128]).load([t, h, 0i32]);
        let qv: Tile<f32, { [1, 128] }> = convert_tile(q16.reshape(const_shape![1, 128]));
        let qb: Tile<f32, { [BN, 128] }> = qv.broadcast(const_shape![BN, 128]);
        let kp = kc.partition(const_shape![1, BN, 128]);
        let vp = vc.partition(const_shape![1, BN, 128]);

        let rel_base: PointerTile<*const f32, { [] }> = pointer_to_tile(rel.as_ptr());
        let rel_row: PointerTile<*const f32, { [] }> =
            rel_base.offset((t * num_heads + h) * rel_extent);
        let rel_row: PointerTile<*const f32, { [1] }> = rel_row.reshape(const_shape![1]);
        let rel_row: PointerTile<*const f32, { [BN] }> = rel_row.broadcast(const_shape![BN]);

        let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let p_t: Tile<i32, { [BN] }> = broadcast_scalar(p, const_shape![BN]);
        let start_t: Tile<i32, { [BN] }> = broadcast_scalar(start, const_shape![BN]);
        let ext_t: Tile<i32, { [BN] }> = broadcast_scalar(rel_extent, const_shape![BN]);
        let zero_i: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
        let neg: Tile<f32, { [BN] }> = constant(-1.0e30f32, const_shape![BN]);
        let scale_t: Tile<f32, { [BN] }> = broadcast_scalar(scale, const_shape![BN]);
        let zero_v: Tile<f32, { [BN, 128] }> = constant(0.0f32, const_shape![BN, 128]);

        let mut m: f32 = -1.0e30f32;
        let mut l: f32 = 0.0f32;
        let mut acc: Tile<f32, { [1, 128] }> = constant(0.0f32, const_shape![1, 128]);
        for jt in jt0..jt1 {
            let k16: Tile<f16, { [1, BN, 128] }> = kp.load([kvh, jt, 0i32]);
            let kt: Tile<f32, { [BN, 128] }> = convert_tile(k16.reshape(const_shape![BN, 128]));
            let s: Tile<f32, { [BN] }> = reduce_sum(kt * qb, 1i32);
            let s: Tile<f32, { [BN] }> = s * scale_t;
            let base_t: Tile<i32, { [BN] }> = broadcast_scalar(jt * BN, const_shape![BN]);
            let kpos: Tile<i32, { [BN] }> = base_t + lane;
            let d: Tile<i32, { [BN] }> = p_t - kpos;
            let valid: Tile<bool, { [BN] }> = ge_tile(kpos, start_t) & ge_tile(d, zero_i);
            let in_rel: Tile<bool, { [BN] }> = valid & lt_tile(d, ext_t);
            let d_safe: Tile<i32, { [BN] }> = select(in_rel, d, zero_i);
            let addrs: PointerTile<*const f32, { [BN] }> = addptr_tile(rel_row, d_safe);
            // SAFETY: masked lanes are not dereferenced; unmasked lanes address
            // `rel[t, h, d]` with `0 <= d < rel_extent`, inside the
            // `[T, num_heads, rel_extent]` table.
            let (bias, _tok): (Tile<f32, { [BN] }>, Token) = unsafe {
                load_ptr_tko(
                    addrs,
                    ordering::Relaxed,
                    Some(scope::Device),
                    Some(in_rel),
                    Some(0.0f32),
                    None,
                    Latency::<0>,
                )
            };
            let s: Tile<f32, { [BN] }> = select(valid, s + bias, neg);
            let smax: Tile<f32, { [1] }> = reduce_max(s, 0i32);
            let smax: f32 = tile_to_scalar(smax.reshape(const_shape![]));
            let mx_t: Tile<f32, { [] }> = max_tile(scalar_to_tile(m), scalar_to_tile(smax));
            let mx: f32 = tile_to_scalar(mx_t);
            let alpha_t: Tile<f32, { [] }> = exp(scalar_to_tile(m - mx));
            let alpha: f32 = tile_to_scalar(alpha_t);
            let mxb: Tile<f32, { [BN] }> = broadcast_scalar(mx, const_shape![BN]);
            let pe: Tile<f32, { [BN] }> = exp(s - mxb);
            let psum: Tile<f32, { [1] }> = reduce_sum(pe, 0i32);
            let psum_s: f32 = tile_to_scalar(psum.reshape(const_shape![]));
            l = l * alpha + psum_s;
            let v16: Tile<f16, { [1, BN, 128] }> = vp.load([kvh, jt, 0i32]);
            let vt: Tile<f32, { [BN, 128] }> = convert_tile(v16.reshape(const_shape![BN, 128]));
            let valid2: Tile<bool, { [BN, 1] }> = valid.reshape(const_shape![BN, 1]);
            let vt: Tile<f32, { [BN, 128] }> =
                select(valid2.broadcast(const_shape![BN, 128]), vt, zero_v);
            let pe2: Tile<f32, { [BN, 1] }> = pe.reshape(const_shape![BN, 1]);
            let pv: Tile<f32, { [128] }> =
                reduce_sum(vt * pe2.broadcast(const_shape![BN, 128]), 0i32);
            let alphab: Tile<f32, { [1, 128] }> = alpha.broadcast(const_shape![1, 128]);
            acc = acc * alphab + pv.reshape(const_shape![1, 128]);
            m = mx;
        }
        let row: i32 = t * num_heads + h;
        let mut ap = unsafe { part_acc.partition_full_mut(const_shape![1, 128]) };
        ap.store(acc, [row * SPLITS + split, 0i32]);
        let m_t: Tile<f32, { [1, 1] }> = scalar_to_tile(m).reshape(const_shape![1, 1]);
        let mut mp = unsafe { part_m.partition_full_mut(const_shape![1, 1]) };
        mp.store(m_t, [row, split]);
        let l_t: Tile<f32, { [1, 1] }> = scalar_to_tile(l).reshape(const_shape![1, 1]);
        let mut lp = unsafe { part_l.partition_full_mut(const_shape![1, 1]) };
        lp.store(l_t, [row, split]);
    }

    /// Combines `attention_split` partials for one (token, head) with the
    /// per-token sink logit (zero value) and applies the sigmoid output
    /// gate. Grid: (T, heads); SPLITS must match the producer.
    ///
    /// `qs` row t holds the gate pre-activations at column chunk
    /// `gate_chunk0 + h` (128 wide) and the sink logits at `sink_col + h`.
    #[cutile::entry(print_ir = false)]
    unsafe fn attention_merge<const SPLITS: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        part_acc: &Tensor<f32, { [-1, -1] }>,
        part_m: &Tensor<f32, { [-1, -1] }>,
        part_l: &Tensor<f32, { [-1, -1] }>,
        qs: &Tensor<f32, { [-1, -1] }>,
        num_heads: i32,
        gate_chunk0: i32,
        sink_col: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let h: i32 = pid.1;
        let row: i32 = t * num_heads + h;
        let m2: Tile<f32, { [1, SPLITS] }> =
            part_m.partition(const_shape![1, SPLITS]).load([row, 0i32]);
        let ms: Tile<f32, { [SPLITS] }> = m2.reshape(const_shape![SPLITS]);
        let l2: Tile<f32, { [1, SPLITS] }> =
            part_l.partition(const_shape![1, SPLITS]).load([row, 0i32]);
        let ls: Tile<f32, { [SPLITS] }> = l2.reshape(const_shape![SPLITS]);
        let accs: Tile<f32, { [SPLITS, 128] }> =
            part_acc.partition(const_shape![SPLITS, 128]).load([row, 0i32]);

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

        let gate: Tile<f32, { [1, 128] }> = qs
            .partition(const_shape![1, 128])
            .load([t, gate_chunk0 + h]);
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
    /// `attention_split` + `attention_merge` (relative bias by distance,
    /// optional window, zero-value sink logit, sigmoid output gate); P is
    /// rounded to f16 for the PV product, as in standard flash attention.
    /// Grid: (ceil(T / BM), heads).
    #[cutile::entry(print_ir = false)]
    unsafe fn attention_prefill<const BM: i32, const BN: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        q: &Tensor<f16, { [-1, -1, -1] }>,
        kc: &Tensor<f16, { [-1, -1, -1] }>,
        vc: &Tensor<f16, { [-1, -1, -1] }>,
        rel: &Tensor<f32, { [-1, -1, -1] }>,
        qs: &Tensor<f32, { [-1, -1] }>,
        pos: &Tensor<i32, { [-1] }>,
        t_len: i32,
        window: i32,
        group: i32,
        num_heads: i32,
        rel_extent: i32,
        gate_chunk0: i32,
        sink_col: i32,
        scale: f32,
    ) {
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
        let jt0: i32 = start / BN;
        let jt1: i32 = (pos0 + t_last) / BN + 1i32;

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
        for jt in jt0..jt1 {
            let k16: Tile<f16, { [1, BN, 128] }> = kp.load([kvh, jt, 0i32]);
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
            let v16: Tile<f16, { [1, BN, 128] }> = vp.load([kvh, jt, 0i32]);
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
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let lg: Tile<f32, { [1, 128] }> = logits.partition(const_shape![1, 128]).load([t, 0i32]);
        let lg: Tile<f32, { [128] }> = lg.reshape(const_shape![128]);
        let one: Tile<f32, { [128] }> = constant(1.0f32, const_shape![128]);
        let zero: Tile<f32, { [128] }> = constant(0.0f32, const_shape![128]);
        let sc: Tile<f32, { [128] }> = true_div(one, one + exp(zero - lg));
        let b: Tile<f32, { [128] }> = bias.partition(const_shape![128]).load([0i32]);
        let mut sel: Tile<f32, { [128] }> = sc + b;
        let lane: Tile<i32, { [128] }> = iota(const_shape![128]);
        let lane8: Tile<i32, { [8] }> = iota(const_shape![8]);
        let big: Tile<i32, { [128] }> = constant(100000i32, const_shape![128]);
        let neg: Tile<f32, { [128] }> = constant(-1.0e30f32, const_shape![128]);
        let mut ids8: Tile<i32, { [8] }> = constant(0i32, const_shape![8]);
        let mut ws8: Tile<f32, { [8] }> = constant(0.0f32, const_shape![8]);
        for k in 0i32..8i32 {
            let mx: Tile<f32, { [1] }> = reduce_max(sel, 0i32);
            let mx: f32 = tile_to_scalar(mx.reshape(const_shape![]));
            let mxb: Tile<f32, { [128] }> = broadcast_scalar(mx, const_shape![128]);
            let cand: Tile<i32, { [128] }> = select(eq_tile(sel, mxb), lane, big);
            let ix: Tile<i32, { [1] }> = reduce_min(cand, 0i32);
            let ix: i32 = tile_to_scalar(ix.reshape(const_shape![]));
            let ixb: Tile<i32, { [128] }> = broadcast_scalar(ix, const_shape![128]);
            let hit: Tile<bool, { [128] }> = eq_tile(lane, ixb);
            let wv: Tile<f32, { [1] }> = reduce_sum(select(hit, sc, zero), 0i32);
            let wv: f32 = tile_to_scalar(wv.reshape(const_shape![]));
            let kb: Tile<i32, { [8] }> = broadcast_scalar(k, const_shape![8]);
            let kmask: Tile<bool, { [8] }> = eq_tile(lane8, kb);
            let ix8: Tile<i32, { [8] }> = broadcast_scalar(ix, const_shape![8]);
            let wv8: Tile<f32, { [8] }> = broadcast_scalar(wv, const_shape![8]);
            ids8 = select(kmask, ix8, ids8);
            ws8 = select(kmask, wv8, ws8);
            sel = select(hit, neg, sel);
        }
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
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_up_nvfp4<
        const BR: i32,
        const HBR: i32,
        const BK: i32,
        const BKP: i32,
        const BKS: i32,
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
        let pid: (i32, i32, i32) = get_tile_block_id();
        let (a, e): (i32, i32) = assignment(order, idx, pid.0);
        let t: i32 = a / top_k;
        let rt: i32 = e * row_tiles_per_expert + pid.1;
        let wp = w.partition(const_shape![BR, BKP]);
        let sp = s.partition(const_shape![BR, BKS]);
        let xp = x.partition(const_shape![1, BK]);
        let mut acc: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        for kk in 0i32..k_tiles {
            let packed: Tile<f4e2m1fnx2, { [BR, BKP] }> = wp.load([rt, kk]);
            let codes: Tile<f4e2m1fn, { [BR, BK] }> = packed.unpack(const_shape![BR, BK]);
            let wv: Tile<f32, { [BR, BK] }> = convert_tile(codes);
            let sc8: Tile<f8e4m3fn, { [BR, BKS] }> = sp.load([rt, kk]);
            let sc: Tile<f32, { [BR, BKS] }> = convert_tile(sc8);
            let x16: Tile<f16, { [1, BK] }> = xp.load([t, kk]);
            let xv: Tile<f32, { [1, BK] }> = convert_tile(x16);
            let sc3: Tile<f32, { [BR, BKS, 1] }> = sc.reshape(const_shape![BR, BKS, 1]);
            let w3: Tile<f32, { [BR, BKS, 16] }> = wv.reshape(const_shape![BR, BKS, 16]);
            let w3: Tile<f32, { [BR, BKS, 16] }> = w3 * sc3.broadcast(const_shape![BR, BKS, 16]);
            let wd: Tile<f32, { [BR, BK] }> = w3.reshape(const_shape![BR, BK]);
            let part: Tile<f32, { [BR] }> =
                reduce_sum(wd * xv.broadcast(const_shape![BR, BK]), 1i32);
            acc = acc + part;
        }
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
    unsafe fn moe_up_mxfp8<const BR: i32, const HBR: i32, const BK: i32, const BKS: i32>(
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
        let pid: (i32, i32, i32) = get_tile_block_id();
        let (a, e): (i32, i32) = assignment(order, idx, pid.0);
        let t: i32 = a / top_k;
        let rt: i32 = e * row_tiles_per_expert + pid.1;
        let wp = w.partition(const_shape![BR, BK]);
        let sp = s.partition(const_shape![BR, BKS]);
        let xp = x.partition(const_shape![1, BK]);
        let mut acc: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        for kk in 0i32..k_tiles {
            let w8: Tile<f8e4m3fn, { [BR, BK] }> = wp.load([rt, kk]);
            let wv: Tile<f32, { [BR, BK] }> = convert_tile(w8);
            let sc8: Tile<f8e8m0fnu, { [BR, BKS] }> = sp.load([rt, kk]);
            let sc: Tile<f32, { [BR, BKS] }> = convert_tile(sc8);
            let x16: Tile<f16, { [1, BK] }> = xp.load([t, kk]);
            let xv: Tile<f32, { [1, BK] }> = convert_tile(x16);
            let sc3: Tile<f32, { [BR, BKS, 1] }> = sc.reshape(const_shape![BR, BKS, 1]);
            let w3: Tile<f32, { [BR, BKS, 32] }> = wv.reshape(const_shape![BR, BKS, 32]);
            let w3: Tile<f32, { [BR, BKS, 32] }> = w3 * sc3.broadcast(const_shape![BR, BKS, 32]);
            let wd: Tile<f32, { [BR, BK] }> = w3.reshape(const_shape![BR, BK]);
            let part: Tile<f32, { [BR] }> =
                reduce_sum(wd * xv.broadcast(const_shape![BR, BK]), 1i32);
            acc = acc + part;
        }
        let y: Tile<f32, { [HBR] }> = softcapped_swiglu::<BR, HBR>(acc, gate_cap, up_cap);
        let y16: Tile<f16, { [HBR] }> = convert_tile(y);
        let mut op = unsafe { act.partition_full_mut(const_shape![1, HBR]) };
        op.store(y16.reshape(const_shape![1, HBR]), [a, pid.1]);
    }

    /// NVFP4 expert down-projection GEMV (one assignment per CTA row), f32
    /// output per assignment. Grid: (assignments, hidden / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_down_nvfp4<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32>(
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
        let pid: (i32, i32, i32) = get_tile_block_id();
        let (a, e): (i32, i32) = assignment(order, idx, pid.0);
        let rt: i32 = e * row_tiles_per_expert + pid.1;
        let wp = w.partition(const_shape![BR, BKP]);
        let sp = s.partition(const_shape![BR, BKS]);
        let xp = act.partition(const_shape![1, BK]);
        let mut acc: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        for kk in 0i32..k_tiles {
            let packed: Tile<f4e2m1fnx2, { [BR, BKP] }> = wp.load([rt, kk]);
            let codes: Tile<f4e2m1fn, { [BR, BK] }> = packed.unpack(const_shape![BR, BK]);
            let wv: Tile<f32, { [BR, BK] }> = convert_tile(codes);
            let sc8: Tile<f8e4m3fn, { [BR, BKS] }> = sp.load([rt, kk]);
            let sc: Tile<f32, { [BR, BKS] }> = convert_tile(sc8);
            let x16: Tile<f16, { [1, BK] }> = xp.load([a, kk]);
            let xv: Tile<f32, { [1, BK] }> = convert_tile(x16);
            let sc3: Tile<f32, { [BR, BKS, 1] }> = sc.reshape(const_shape![BR, BKS, 1]);
            let w3: Tile<f32, { [BR, BKS, 16] }> = wv.reshape(const_shape![BR, BKS, 16]);
            let w3: Tile<f32, { [BR, BKS, 16] }> = w3 * sc3.broadcast(const_shape![BR, BKS, 16]);
            let wd: Tile<f32, { [BR, BK] }> = w3.reshape(const_shape![BR, BK]);
            let part: Tile<f32, { [BR] }> =
                reduce_sum(wd * xv.broadcast(const_shape![BR, BK]), 1i32);
            acc = acc + part;
        }
        let gf_t: Tile<f32, { [1] }> = g.partition(const_shape![1]).load([e]);
        let gf: f32 = tile_to_scalar(gf_t.reshape(const_shape![]));
        let acc: Tile<f32, { [BR] }> = acc * broadcast_scalar(gf, const_shape![BR]);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BR]) };
        op.store(acc.reshape(const_shape![1, BR]), [a, pid.1]);
    }

    /// MXFP8 expert down-projection GEMV. Grid: (assignments, hidden / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_down_mxfp8<const BR: i32, const BK: i32, const BKS: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        act: &Tensor<f16, { [-1, -1] }>,
        order: &Tensor<i32, { [-1] }>,
        idx: &Tensor<i32, { [-1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        s: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        row_tiles_per_expert: i32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let (a, e): (i32, i32) = assignment(order, idx, pid.0);
        let rt: i32 = e * row_tiles_per_expert + pid.1;
        let wp = w.partition(const_shape![BR, BK]);
        let sp = s.partition(const_shape![BR, BKS]);
        let xp = act.partition(const_shape![1, BK]);
        let mut acc: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        for kk in 0i32..k_tiles {
            let w8: Tile<f8e4m3fn, { [BR, BK] }> = wp.load([rt, kk]);
            let wv: Tile<f32, { [BR, BK] }> = convert_tile(w8);
            let sc8: Tile<f8e8m0fnu, { [BR, BKS] }> = sp.load([rt, kk]);
            let sc: Tile<f32, { [BR, BKS] }> = convert_tile(sc8);
            let x16: Tile<f16, { [1, BK] }> = xp.load([a, kk]);
            let xv: Tile<f32, { [1, BK] }> = convert_tile(x16);
            let sc3: Tile<f32, { [BR, BKS, 1] }> = sc.reshape(const_shape![BR, BKS, 1]);
            let w3: Tile<f32, { [BR, BKS, 32] }> = wv.reshape(const_shape![BR, BKS, 32]);
            let w3: Tile<f32, { [BR, BKS, 32] }> = w3 * sc3.broadcast(const_shape![BR, BKS, 32]);
            let wd: Tile<f32, { [BR, BK] }> = w3.reshape(const_shape![BR, BK]);
            let part: Tile<f32, { [BR] }> =
                reduce_sum(wd * xv.broadcast(const_shape![BR, BK]), 1i32);
            acc = acc + part;
        }
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BR]) };
        op.store(acc.reshape(const_shape![1, BR]), [a, pid.1]);
    }

    /// Scalar `row[k]` of a `[4]` tile.
    fn pick4(row: Tile<i32, { [4] }>, k: i32) -> i32 {
        let lane: Tile<i32, { [4] }> = iota(const_shape![4]);
        let kt: Tile<i32, { [4] }> = broadcast_scalar(k, const_shape![4]);
        let zero: Tile<i32, { [4] }> = constant(0i32, const_shape![4]);
        let v: Tile<i32, { [1] }> = reduce_sum(select(eq_tile(lane, kt), row, zero), 0i32);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    /// One expert group from `groups[g] = (expert, start, count, _)`: the
    /// expert id, the group's assignment ids `order[start..start + count]`
    /// (lanes past `count` read assignment 0), and the lane mask.
    unsafe fn load_group<const TG: i32>(
        groups: &Tensor<i32, { [-1, -1] }>,
        order: &Tensor<i32, { [-1] }>,
        g: i32,
    ) -> (i32, Tile<i32, { [TG] }>, Tile<bool, { [TG] }>) {
        let row: Tile<i32, { [1, 4] }> = groups.partition(const_shape![1, 4]).load([g, 0i32]);
        let row: Tile<i32, { [4] }> = row.reshape(const_shape![4]);
        let e: i32 = pick4(row, 0i32);
        let start: i32 = pick4(row, 1i32);
        let count: i32 = pick4(row, 2i32);
        let lane: Tile<i32, { [TG] }> = iota(const_shape![TG]);
        let count_t: Tile<i32, { [TG] }> = broadcast_scalar(count, const_shape![TG]);
        let valid: Tile<bool, { [TG] }> = lt_tile(lane, count_t);
        let start_t: Tile<i32, { [TG] }> = broadcast_scalar(start, const_shape![TG]);
        let base: PointerTile<*const i32, { [] }> = pointer_to_tile(order.as_ptr());
        let base: PointerTile<*const i32, { [1] }> = base.reshape(const_shape![1]);
        let base: PointerTile<*const i32, { [TG] }> = base.broadcast(const_shape![TG]);
        let addrs: PointerTile<*const i32, { [TG] }> = addptr_tile(base, start_t + lane);
        // SAFETY: unmasked lanes address order[start + j] for j < count, inside
        // the group's segment of `order`.
        let (a, _tok): (Tile<i32, { [TG] }>, Token) = unsafe {
            load_ptr_tko(
                addrs,
                ordering::Relaxed,
                Some(scope::Device),
                Some(valid),
                Some(0i32),
                None,
                Latency::<0>,
            )
        };
        (e, a, valid)
    }

    /// `out[j, c] = base[rows[j] * ld + col0 + c]` for a `[TG, BK]` tile.
    unsafe fn gather_rows_f16<const TG: i32, const BK: i32>(
        base: &Tensor<f16, { [-1, -1] }>,
        rows: Tile<i32, { [TG] }>,
        ld: i32,
        col0: i32,
    ) -> Tile<f16, { [TG, BK] }> {
        let p: PointerTile<*const f16, { [] }> = pointer_to_tile(base.as_ptr());
        let p: PointerTile<*const f16, { [1, 1] }> = p.reshape(const_shape![1, 1]);
        let p: PointerTile<*const f16, { [TG, BK] }> = p.broadcast(const_shape![TG, BK]);
        let r: Tile<i32, { [TG, 1] }> = rows.reshape(const_shape![TG, 1]);
        let ldt: Tile<i32, { [TG, 1] }> = broadcast_scalar(ld, const_shape![TG, 1]);
        let roff: Tile<i32, { [TG, 1] }> = r * ldt;
        let cols: Tile<i32, { [BK] }> = iota(const_shape![BK]);
        let c0: Tile<i32, { [BK] }> = broadcast_scalar(col0, const_shape![BK]);
        let cols: Tile<i32, { [1, BK] }> = (cols + c0).reshape(const_shape![1, BK]);
        let off: Tile<i32, { [TG, BK] }> =
            roff.broadcast(const_shape![TG, BK]) + cols.broadcast(const_shape![TG, BK]);
        let addrs: PointerTile<*const f16, { [TG, BK] }> = addptr_tile(p, off);
        // SAFETY: callers pass row ids of `base` (padding lanes use row 0) and
        // `col0 + BK <= ld`, so every lane is in bounds.
        let (v, _tok): (Tile<f16, { [TG, BK] }>, Token) = unsafe {
            load_ptr_tko(
                addrs,
                ordering::Relaxed,
                Some(scope::Device),
                None,
                None,
                None,
                Latency::<0>,
            )
        };
        v
    }

    /// Masked scatter of a `[TG, BC]` tile to rows `rows[j]` (columns
    /// `col0..col0 + BC`) of a row-major `[_, ld]` tensor.
    unsafe fn scatter_rows<E: ElementType, const TG: i32, const BC: i32>(
        out: &Tensor<E, { [-1, -1] }>,
        value: Tile<E, { [TG, BC] }>,
        rows: Tile<i32, { [TG] }>,
        valid: Tile<bool, { [TG] }>,
        ld: i32,
        col0: i32,
    ) {
        let p: PointerTile<*mut E, { [] }> = pointer_to_tile(cast_mut(out.as_ptr()));
        let p: PointerTile<*mut E, { [1, 1] }> = p.reshape(const_shape![1, 1]);
        let p: PointerTile<*mut E, { [TG, BC] }> = p.broadcast(const_shape![TG, BC]);
        let r: Tile<i32, { [TG, 1] }> = rows.reshape(const_shape![TG, 1]);
        let ldt: Tile<i32, { [TG, 1] }> = broadcast_scalar(ld, const_shape![TG, 1]);
        let roff: Tile<i32, { [TG, 1] }> = r * ldt;
        let cols: Tile<i32, { [BC] }> = iota(const_shape![BC]);
        let c0: Tile<i32, { [BC] }> = broadcast_scalar(col0, const_shape![BC]);
        let cols: Tile<i32, { [1, BC] }> = (cols + c0).reshape(const_shape![1, BC]);
        let off: Tile<i32, { [TG, BC] }> =
            roff.broadcast(const_shape![TG, BC]) + cols.broadcast(const_shape![TG, BC]);
        let addrs: PointerTile<*mut E, { [TG, BC] }> = addptr_tile(p, off);
        let m: Tile<bool, { [TG, 1] }> = valid.reshape(const_shape![TG, 1]);
        let m: Tile<bool, { [TG, BC] }> = m.broadcast(const_shape![TG, BC]);
        // SAFETY: valid lanes address distinct assignment rows (each
        // assignment belongs to exactly one group) inside `out`.
        let _tok: Token = unsafe {
            store_ptr_tko(
                addrs,
                value,
                ordering::Weak,
                None::<scope::TileBlock>,
                Some(m),
                None::<Token>,
                Latency::<0>,
            )
        };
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

    /// NVFP4 dequantized to f16. Exact: an E2M1 code times an e4m3 scale has
    /// at most 5 significant bits and magnitude <= 6 * 448.
    fn dequant_nvfp4_f16<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32>(
        packed: Tile<f4e2m1fnx2, { [BR, BKP] }>,
        scales: Tile<f8e4m3fn, { [BR, BKS] }>,
    ) -> Tile<f16, { [BR, BK] }> {
        let codes: Tile<f4e2m1fn, { [BR, BK] }> = packed.unpack(const_shape![BR, BK]);
        let wv: Tile<f16, { [BR, BK] }> = convert_tile(codes);
        let sc: Tile<f16, { [BR, BKS] }> = convert_tile(scales);
        let sc3: Tile<f16, { [BR, BKS, 1] }> = sc.reshape(const_shape![BR, BKS, 1]);
        let w3: Tile<f16, { [BR, BKS, 16] }> = wv.reshape(const_shape![BR, BKS, 16]);
        let w3: Tile<f16, { [BR, BKS, 16] }> = w3 * sc3.broadcast(const_shape![BR, BKS, 16]);
        w3.reshape(const_shape![BR, BK])
    }

    /// Prefill path for NVFP4 gate_up: one CTA per (expert group, row tile)
    /// multiplies the dequantized weight tile against up to TG gathered
    /// token rows on the tensor cores, then applies the softcapped SwiGLU and
    /// scatters each assignment's row. Grid: (groups, 2I / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_up_grouped_nvfp4<
        const BR: i32,
        const HBR: i32,
        const BK: i32,
        const BKP: i32,
        const BKS: i32,
        const TG: i32,
    >(
        act: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        groups: &Tensor<i32, { [-1, -1] }>,
        order: &Tensor<i32, { [-1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g: &Tensor<f32, { [-1] }>,
        top_k: i32,
        row_tiles_per_expert: i32,
        k_tiles: i32,
        hidden: i32,
        inter: i32,
        gate_cap: f32,
        up_cap: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let (e, a, valid): (i32, Tile<i32, { [TG] }>, Tile<bool, { [TG] }>) =
            unsafe { load_group::<TG>(groups, order, pid.0) };
        let topk_t: Tile<i32, { [TG] }> = broadcast_scalar(top_k, const_shape![TG]);
        let tok: Tile<i32, { [TG] }> = a / topk_t;
        let rt: i32 = e * row_tiles_per_expert + pid.1;
        let wp = w.partition(const_shape![BR, BKP]);
        let sp = s.partition(const_shape![BR, BKS]);
        let mut acc: Tile<f32, { [BR, TG] }> = constant(0.0f32, const_shape![BR, TG]);
        for kk in 0i32..k_tiles {
            let packed: Tile<f4e2m1fnx2, { [BR, BKP] }> = wp.load([rt, kk]);
            let sc8: Tile<f8e4m3fn, { [BR, BKS] }> = sp.load([rt, kk]);
            let wd: Tile<f16, { [BR, BK] }> = dequant_nvfp4_f16::<BR, BK, BKP, BKS>(packed, sc8);
            let xg: Tile<f16, { [TG, BK] }> =
                unsafe { gather_rows_f16::<TG, BK>(x, tok, hidden, kk * BK) };
            acc = mma(wd, xg.transpose(), acc);
        }
        let gf_t: Tile<f32, { [1] }> = g.partition(const_shape![1]).load([e]);
        let gf: f32 = tile_to_scalar(gf_t.reshape(const_shape![]));
        let acc: Tile<f32, { [BR, TG] }> = acc * broadcast_scalar(gf, const_shape![BR, TG]);
        let y: Tile<f32, { [TG, HBR] }> = grouped_swiglu::<BR, HBR, TG>(acc, gate_cap, up_cap);
        let y16: Tile<f16, { [TG, HBR] }> = convert_tile(y);
        unsafe { scatter_rows::<f16, TG, HBR>(act, y16, a, valid, inter, pid.1 * HBR) };
    }

    /// Prefill path for NVFP4 down projection (see `moe_up_grouped_nvfp4`).
    /// Grid: (groups, H / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_down_grouped_nvfp4<
        const BR: i32,
        const BK: i32,
        const BKP: i32,
        const BKS: i32,
        const TG: i32,
    >(
        out: &Tensor<f32, { [-1, -1] }>,
        act: &Tensor<f16, { [-1, -1] }>,
        groups: &Tensor<i32, { [-1, -1] }>,
        order: &Tensor<i32, { [-1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g: &Tensor<f32, { [-1] }>,
        row_tiles_per_expert: i32,
        k_tiles: i32,
        hidden: i32,
        inter: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let (e, a, valid): (i32, Tile<i32, { [TG] }>, Tile<bool, { [TG] }>) =
            unsafe { load_group::<TG>(groups, order, pid.0) };
        let rt: i32 = e * row_tiles_per_expert + pid.1;
        let wp = w.partition(const_shape![BR, BKP]);
        let sp = s.partition(const_shape![BR, BKS]);
        let mut acc: Tile<f32, { [BR, TG] }> = constant(0.0f32, const_shape![BR, TG]);
        for kk in 0i32..k_tiles {
            let packed: Tile<f4e2m1fnx2, { [BR, BKP] }> = wp.load([rt, kk]);
            let sc8: Tile<f8e4m3fn, { [BR, BKS] }> = sp.load([rt, kk]);
            let wd: Tile<f16, { [BR, BK] }> = dequant_nvfp4_f16::<BR, BK, BKP, BKS>(packed, sc8);
            let xg: Tile<f16, { [TG, BK] }> =
                unsafe { gather_rows_f16::<TG, BK>(act, a, inter, kk * BK) };
            acc = mma(wd, xg.transpose(), acc);
        }
        let gf_t: Tile<f32, { [1] }> = g.partition(const_shape![1]).load([e]);
        let gf: f32 = tile_to_scalar(gf_t.reshape(const_shape![]));
        let acc: Tile<f32, { [BR, TG] }> = acc * broadcast_scalar(gf, const_shape![BR, TG]);
        unsafe { scatter_rows::<f32, TG, BR>(out, acc.transpose(), a, valid, hidden, pid.1 * BR) };
    }

    /// MXFP8 `[BR, 32] x [32, TG]` block product scaled per row by
    /// `2^(e8m0 - 127)` in f32 (e4m3 -> f16 is exact; the power-of-two scale
    /// is applied after the MMA so small scales cannot underflow f16).
    fn mxfp8_block<const BR: i32, const TG: i32>(
        w8: Tile<f8e4m3fn, { [BR, 32] }>,
        sc8: Tile<f8e8m0fnu, { [BR, 1] }>,
        xg: Tile<f16, { [TG, 32] }>,
    ) -> Tile<f32, { [BR, TG] }> {
        let w16: Tile<f16, { [BR, 32] }> = convert_tile(w8);
        let zero: Tile<f32, { [BR, TG] }> = constant(0.0f32, const_shape![BR, TG]);
        let prod: Tile<f32, { [BR, TG] }> = mma(w16, xg.transpose(), zero);
        let sc: Tile<f32, { [BR, 1] }> = convert_tile(sc8);
        prod * sc.broadcast(const_shape![BR, TG])
    }

    /// Prefill path for MXFP8 gate_up. Grid: (groups, 2I / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_up_grouped_mxfp8<const BR: i32, const HBR: i32, const TG: i32>(
        act: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        groups: &Tensor<i32, { [-1, -1] }>,
        order: &Tensor<i32, { [-1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        s: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        top_k: i32,
        row_tiles_per_expert: i32,
        k_tiles: i32,
        hidden: i32,
        inter: i32,
        gate_cap: f32,
        up_cap: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let (e, a, valid): (i32, Tile<i32, { [TG] }>, Tile<bool, { [TG] }>) =
            unsafe { load_group::<TG>(groups, order, pid.0) };
        let topk_t: Tile<i32, { [TG] }> = broadcast_scalar(top_k, const_shape![TG]);
        let tok: Tile<i32, { [TG] }> = a / topk_t;
        let rt: i32 = e * row_tiles_per_expert + pid.1;
        let wp = w.partition(const_shape![BR, 32]);
        let sp = s.partition(const_shape![BR, 1]);
        let mut acc: Tile<f32, { [BR, TG] }> = constant(0.0f32, const_shape![BR, TG]);
        for kk in 0i32..k_tiles {
            let w8: Tile<f8e4m3fn, { [BR, 32] }> = wp.load([rt, kk]);
            let sc8: Tile<f8e8m0fnu, { [BR, 1] }> = sp.load([rt, kk]);
            let xg: Tile<f16, { [TG, 32] }> =
                unsafe { gather_rows_f16::<TG, 32>(x, tok, hidden, kk * 32i32) };
            acc = acc + mxfp8_block::<BR, TG>(w8, sc8, xg);
        }
        let y: Tile<f32, { [TG, HBR] }> = grouped_swiglu::<BR, HBR, TG>(acc, gate_cap, up_cap);
        let y16: Tile<f16, { [TG, HBR] }> = convert_tile(y);
        unsafe { scatter_rows::<f16, TG, HBR>(act, y16, a, valid, inter, pid.1 * HBR) };
    }

    /// Prefill path for MXFP8 down projection. Grid: (groups, H / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_down_grouped_mxfp8<const BR: i32, const TG: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        act: &Tensor<f16, { [-1, -1] }>,
        groups: &Tensor<i32, { [-1, -1] }>,
        order: &Tensor<i32, { [-1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        s: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        row_tiles_per_expert: i32,
        k_tiles: i32,
        hidden: i32,
        inter: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let (e, a, valid): (i32, Tile<i32, { [TG] }>, Tile<bool, { [TG] }>) =
            unsafe { load_group::<TG>(groups, order, pid.0) };
        let rt: i32 = e * row_tiles_per_expert + pid.1;
        let wp = w.partition(const_shape![BR, 32]);
        let sp = s.partition(const_shape![BR, 1]);
        let mut acc: Tile<f32, { [BR, TG] }> = constant(0.0f32, const_shape![BR, TG]);
        for kk in 0i32..k_tiles {
            let w8: Tile<f8e4m3fn, { [BR, 32] }> = wp.load([rt, kk]);
            let sc8: Tile<f8e8m0fnu, { [BR, 1] }> = sp.load([rt, kk]);
            let xg: Tile<f16, { [TG, 32] }> =
                unsafe { gather_rows_f16::<TG, 32>(act, a, inter, kk * 32i32) };
            acc = acc + mxfp8_block::<BR, TG>(w8, sc8, xg);
        }
        unsafe { scatter_rows::<f32, TG, BR>(out, acc.transpose(), a, valid, hidden, pid.1 * BR) };
    }

    /// Weighted sum of the top-k expert outputs of each token (fp32, as in
    /// `Inkling2LoopExperts`). Grid: (T, nch).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_combine(
        out: &Tensor<f32, { [-1, -1] }>,
        expert_out: &Tensor<f32, { [-1, -1] }>,
        weights: &Tensor<f32, { [-1, -1] }>,
        out_row0: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1;
        let x: Tile<f32, { [8, 256] }> = expert_out.partition(const_shape![8, 256]).load([t, c]);
        let w: Tile<f32, { [1, 8] }> = weights.partition(const_shape![1, 8]).load([t, 0i32]);
        let w: Tile<f32, { [8, 1] }> = w.reshape(const_shape![8, 1]);
        let y: Tile<f32, { [256] }> = reduce_sum(x * w.broadcast(const_shape![8, 256]), 0i32);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 256]) };
        op.store(y.reshape(const_shape![1, 256]), [out_row0 + t, c]);
    }
}

pub use inkling_kernels::*;
