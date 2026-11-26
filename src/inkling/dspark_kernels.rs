//! cuTile kernels for speculative decoding with the DSpark draft head
//! (`dspark.rs`): target-side verify support (conv-state history and commit,
//! f32 final norm for the taps, device argmax) and the draft's own ops.
//!
//! Positions and other per-round scalars are read from a small device
//! `spec` vector so the draft and commit work can be captured as CUDA
//! graphs; see `dspark.rs` for the slot meanings.
#![allow(clippy::too_many_arguments)]
#![allow(unused_assignments)]

#[cutile::module]
pub mod dspark_kernels {
    use cutile::core::*;

    fn inv_rms(ss: Tile<f32, { [1] }>, inv_n: f32, eps: f32) -> f32 {
        let ss: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let m: f32 = ss * inv_n + eps;
        let r: Tile<f32, { [] }> = rsqrt(scalar_to_tile(m), ftz::Disabled);
        tile_to_scalar(r)
    }

    fn load_i32_at(t: &Tensor<i32, { [-1] }>, i: i32) -> i32 {
        let v: Tile<i32, { [1] }> = t.partition(const_shape![1]).load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    fn load_u32_as_i32(t: &Tensor<u32, { [-1] }>, i: i32) -> i32 {
        let v: Tile<u32, { [1] }> = t.partition(const_shape![1]).load([i]);
        let v: Tile<i32, { [1] }> = bitcast(v);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    /// Weighted RMSNorm from f32 rows to f32 rows (the target's final norm
    /// for the draft's last tap). Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn rms_norm_f32out<const CH: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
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
            op.store(x * invb * wv, [out_row0 + t, c]);
        }
    }

    /// Verify mode's replacement for `conv_state_update`: records the conv
    /// input history `cat(old[0..3], src[0..t_len])` in rows
    /// `hist_row0 ..` of `hist`, so `conv_commit` can later rebuild the state
    /// after any accepted prefix. Grid: (C / 128,).
    #[cutile::entry(print_ir = false)]
    unsafe fn conv_history(
        hist: &Tensor<f32, { [-1, -1] }>,
        old: &Tensor<f32, { [-1, -1] }>,
        src: &Tensor<f32, { [-1, -1] }>,
        hist_row0: i32,
        src_row0: i32,
        t_len: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c: i32 = pid.0;
        let op_ = old.partition(const_shape![1, 128]);
        let sp = src.partition(const_shape![1, 128]);
        let mut hp = unsafe { hist.partition_full_mut(const_shape![1, 128]) };
        for i in 0i32..3i32 {
            let v: Tile<f32, { [1, 128] }> = op_.load([i, c]);
            hp.store(v, [hist_row0 + i, c]);
        }
        for j in 0i32..t_len {
            let v: Tile<f32, { [1, 128] }> = sp.load([src_row0 + j, c]);
            hp.store(v, [hist_row0 + 3i32 + j, c]);
        }
    }

    /// After a verify of `t` tokens, sets every conv state to the one after
    /// the first `n = spec[n_idx]` tokens: `state = hist[n .. n + 3]`.
    /// `state` is `[(parities * convs) * 3, C]` and `hist`
    /// `[convs * hist_rows, C]`; `state_block0` selects the parity.
    /// Grid: (convs, C / 128).
    #[cutile::entry(print_ir = false)]
    unsafe fn conv_commit(
        state: &Tensor<f32, { [-1, -1] }>,
        hist: &Tensor<f32, { [-1, -1] }>,
        spec: &Tensor<i32, { [-1] }>,
        n_idx: i32,
        state_block0: i32,
        hist_rows: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let conv: i32 = pid.0;
        let c: i32 = pid.1;
        let n: i32 = load_i32_at(spec, n_idx);
        let hp = hist.partition(const_shape![1, 128]);
        let mut sp = unsafe { state.partition_full_mut(const_shape![1, 128]) };
        for i in 0i32..3i32 {
            let v: Tile<f32, { [1, 128] }> = hp.load([conv * hist_rows + n + i, c]);
            sp.store(v, [(state_block0 + conv) * 3i32 + i, c]);
        }
    }

    /// Per-block argmax of `logits[row, :vocab]`: the max and the smallest
    /// index attaining it. Grid: (rows, ceil(vocab / BR)).
    #[cutile::entry(print_ir = false)]
    unsafe fn argmax_partial<const BR: i32>(
        part_v: &Tensor<f32, { [-1, -1] }>,
        part_i: &Tensor<i32, { [-1, -1] }>,
        logits: &Tensor<f32, { [-1, -1] }>,
        vocab: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let b: i32 = pid.1;
        let x: Tile<f32, { [1, BR] }> = logits.partition(const_shape![1, BR]).load([r, b]);
        let x: Tile<f32, { [BR] }> = x.reshape(const_shape![BR]);
        let lane: Tile<i32, { [BR] }> = iota(const_shape![BR]);
        let base: Tile<i32, { [BR] }> = broadcast_scalar(b * BR, const_shape![BR]);
        let idx: Tile<i32, { [BR] }> = base + lane;
        let v_t: Tile<i32, { [BR] }> = broadcast_scalar(vocab, const_shape![BR]);
        let ok: Tile<bool, { [BR] }> = lt_tile(idx, v_t);
        let neg: Tile<f32, { [BR] }> = constant(-3.0e38f32, const_shape![BR]);
        let x: Tile<f32, { [BR] }> = select(ok, x, neg);
        let mx: Tile<f32, { [1] }> = reduce_max(x, 0i32);
        let mx_s: f32 = tile_to_scalar(mx.reshape(const_shape![]));
        let mxb: Tile<f32, { [BR] }> = broadcast_scalar(mx_s, const_shape![BR]);
        let big: Tile<i32, { [BR] }> = constant(2147483647i32, const_shape![BR]);
        let cand: Tile<i32, { [BR] }> = select(eq_tile(x, mxb), idx, big);
        let ix: Tile<i32, { [1] }> = reduce_min(cand, 0i32);
        let mut vp = unsafe { part_v.partition_full_mut(const_shape![1, 1]) };
        let mut ip = unsafe { part_i.partition_full_mut(const_shape![1, 1]) };
        vp.store(mx.reshape(const_shape![1, 1]), [r, b]);
        ip.store(ix.reshape(const_shape![1, 1]), [r, b]);
    }

    /// Reduces `nb` per-block maxima of each row to the row's argmax and
    /// writes it to `ids[out0 + row]`. Grid: (rows,).
    #[cutile::entry(print_ir = false)]
    unsafe fn argmax_final<const NP: i32>(
        ids: &Tensor<u32, { [-1] }>,
        part_v: &Tensor<f32, { [-1, -1] }>,
        part_i: &Tensor<i32, { [-1, -1] }>,
        nb: i32,
        out0: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let vp = part_v.partition(const_shape![1, NP]);
        let ip = part_i.partition(const_shape![1, NP]);
        let lane: Tile<i32, { [NP] }> = iota(const_shape![NP]);
        let nb_t: Tile<i32, { [NP] }> = broadcast_scalar(nb, const_shape![NP]);
        let neg: Tile<f32, { [NP] }> = constant(-3.0e38f32, const_shape![NP]);
        let big: Tile<i32, { [NP] }> = constant(2147483647i32, const_shape![NP]);
        let mut best: f32 = -3.0e38f32;
        let mut best_i: i32 = 0i32;
        let nchunks: i32 = (nb + NP - 1i32) / NP;
        for c in 0i32..nchunks {
            let v: Tile<f32, { [1, NP] }> = vp.load([r, c]);
            let v: Tile<f32, { [NP] }> = v.reshape(const_shape![NP]);
            let ix: Tile<i32, { [1, NP] }> = ip.load([r, c]);
            let ix: Tile<i32, { [NP] }> = ix.reshape(const_shape![NP]);
            let base: Tile<i32, { [NP] }> = broadcast_scalar(c * NP, const_shape![NP]);
            let ok: Tile<bool, { [NP] }> = lt_tile(base + lane, nb_t);
            let v: Tile<f32, { [NP] }> = select(ok, v, neg);
            let mx: Tile<f32, { [1] }> = reduce_max(v, 0i32);
            let mx_s: f32 = tile_to_scalar(mx.reshape(const_shape![]));
            let mxb: Tile<f32, { [NP] }> = broadcast_scalar(mx_s, const_shape![NP]);
            let cand: Tile<i32, { [NP] }> = select(ok & eq_tile(v, mxb), ix, big);
            let ci: Tile<i32, { [1] }> = reduce_min(cand, 0i32);
            let ci_s: i32 = tile_to_scalar(ci.reshape(const_shape![]));
            if mx_s > best {
                best = mx_s;
                best_i = ci_s;
            }
        }
        let bi: Tile<i32, { [1] }> = scalar_to_tile(best_i).reshape(const_shape![1]);
        let bu: Tile<u32, { [1] }> = bitcast(bi);
        let mut op = unsafe { ids.partition_full_mut(const_shape![1]) };
        op.store(bu, [out0 + r]);
    }

    /// DFlare tap mix: `RMSNorm(sum_j alpha_j * taps[j, row], w)` with fp32
    /// math, to f16 `out[out_row0 + t, out_chunk0 * CH ..]`. The source row
    /// is `src_row0 + t * src_step`, plus `spec[row_idx]` when
    /// `row_idx >= 0`. `taps` is `[4, t_max, H]`. Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn mix_rmsnorm<const CH: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        taps: &Tensor<f32, { [-1, -1, -1] }>,
        w: &Tensor<f16, { [-1] }>,
        a0: f32,
        a1: f32,
        a2: f32,
        a3: f32,
        spec: &Tensor<i32, { [-1] }>,
        row_idx: i32,
        src_row0: i32,
        src_step: i32,
        out_row0: i32,
        out_chunk0: i32,
        nch: i32,
        inv_n: f32,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let mut row: i32 = src_row0 + t * src_step;
        if row_idx >= 0i32 {
            row = row + load_i32_at(spec, row_idx);
        }
        let tp = taps.partition(const_shape![1, 1, CH]);
        let wp = w.partition(const_shape![CH]);
        let a0b: Tile<f32, { [1, CH] }> = a0.broadcast(const_shape![1, CH]);
        let a1b: Tile<f32, { [1, CH] }> = a1.broadcast(const_shape![1, CH]);
        let a2b: Tile<f32, { [1, CH] }> = a2.broadcast(const_shape![1, CH]);
        let a3b: Tile<f32, { [1, CH] }> = a3.broadcast(const_shape![1, CH]);
        let mut ss: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for c in 0i32..nch {
            let x0: Tile<f32, { [1, 1, CH] }> = tp.load([0i32, row, c]);
            let x1: Tile<f32, { [1, 1, CH] }> = tp.load([1i32, row, c]);
            let x2: Tile<f32, { [1, 1, CH] }> = tp.load([2i32, row, c]);
            let x3: Tile<f32, { [1, 1, CH] }> = tp.load([3i32, row, c]);
            let m: Tile<f32, { [1, CH] }> = x0.reshape(const_shape![1, CH]) * a0b
                + x1.reshape(const_shape![1, CH]) * a1b
                + x2.reshape(const_shape![1, CH]) * a2b
                + x3.reshape(const_shape![1, CH]) * a3b;
            let s: Tile<f32, { [1] }> = reduce_sum(m * m, 1i32);
            ss = ss + s;
        }
        let inv: f32 = inv_rms(ss, inv_n, eps);
        let invb: Tile<f32, { [1, CH] }> = inv.broadcast(const_shape![1, CH]);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, CH]) };
        for c in 0i32..nch {
            let x0: Tile<f32, { [1, 1, CH] }> = tp.load([0i32, row, c]);
            let x1: Tile<f32, { [1, 1, CH] }> = tp.load([1i32, row, c]);
            let x2: Tile<f32, { [1, 1, CH] }> = tp.load([2i32, row, c]);
            let x3: Tile<f32, { [1, 1, CH] }> = tp.load([3i32, row, c]);
            let m: Tile<f32, { [1, CH] }> = x0.reshape(const_shape![1, CH]) * a0b
                + x1.reshape(const_shape![1, CH]) * a1b
                + x2.reshape(const_shape![1, CH]) * a2b
                + x3.reshape(const_shape![1, CH]) * a3b;
            let w16: Tile<f16, { [CH] }> = wp.load([c]);
            let wv: Tile<f32, { [CH] }> = convert_tile(w16);
            let wv: Tile<f32, { [1, CH] }> = wv.reshape(const_shape![1, CH]);
            let y16: Tile<f16, { [1, CH] }> = convert_tile(m * invb * wv);
            op.store(y16, [out_row0 + t, out_chunk0 + c]);
        }
    }

    /// Per-head post-processing of a fused projection `src[t, h * 128 ..]`
    /// at position `p = spec[pos_idx] + t`: heads `h < nq` are queries
    /// (RMSNorm with `qw`, neox RoPE, to `q_out[t, h]`), the next 8 are keys
    /// (RMSNorm with `kw`, RoPE, to `kc[h - nq, p]`) and the next 8 values
    /// (as is, to `vc[h - nq - 8, p]`). `cosb`/`sinb` are `[max_seq, 64]`.
    /// Grid: (T, nq + 16).
    #[cutile::entry(print_ir = false)]
    unsafe fn head_norm_rope(
        q_out: &Tensor<f16, { [-1, -1, -1] }>,
        kc: &Tensor<f16, { [-1, -1, -1] }>,
        vc: &Tensor<f16, { [-1, -1, -1] }>,
        src: &Tensor<f32, { [-1, -1] }>,
        qw: &Tensor<f16, { [-1] }>,
        kw: &Tensor<f16, { [-1] }>,
        cosb: &Tensor<f32, { [-1, -1] }>,
        sinb: &Tensor<f32, { [-1, -1] }>,
        spec: &Tensor<i32, { [-1] }>,
        pos_idx: i32,
        nq: i32,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let h: i32 = pid.1;
        let p: i32 = load_i32_at(spec, pos_idx) + t;
        let sp = src.partition(const_shape![1, 64]);
        let x1: Tile<f32, { [1, 64] }> = sp.load([t, 2i32 * h]);
        let x2: Tile<f32, { [1, 64] }> = sp.load([t, 2i32 * h + 1i32]);
        if h < nq + 8i32 {
            let s1: Tile<f32, { [1] }> = reduce_sum(x1 * x1, 1i32);
            let s2: Tile<f32, { [1] }> = reduce_sum(x2 * x2, 1i32);
            let inv: f32 = inv_rms(s1 + s2, 1.0f32 / 128.0f32, eps);
            let invb: Tile<f32, { [1, 64] }> = inv.broadcast(const_shape![1, 64]);
            let mut w1: Tile<f32, { [1, 64] }> = constant(0.0f32, const_shape![1, 64]);
            let mut w2: Tile<f32, { [1, 64] }> = constant(0.0f32, const_shape![1, 64]);
            if h < nq {
                let a: Tile<f16, { [64] }> = qw.partition(const_shape![64]).load([0i32]);
                let b: Tile<f16, { [64] }> = qw.partition(const_shape![64]).load([1i32]);
                let af: Tile<f32, { [64] }> = convert_tile(a);
                let bf: Tile<f32, { [64] }> = convert_tile(b);
                w1 = af.reshape(const_shape![1, 64]);
                w2 = bf.reshape(const_shape![1, 64]);
            } else {
                let a: Tile<f16, { [64] }> = kw.partition(const_shape![64]).load([0i32]);
                let b: Tile<f16, { [64] }> = kw.partition(const_shape![64]).load([1i32]);
                let af: Tile<f32, { [64] }> = convert_tile(a);
                let bf: Tile<f32, { [64] }> = convert_tile(b);
                w1 = af.reshape(const_shape![1, 64]);
                w2 = bf.reshape(const_shape![1, 64]);
            }
            let y1: Tile<f32, { [1, 64] }> = x1 * invb * w1;
            let y2: Tile<f32, { [1, 64] }> = x2 * invb * w2;
            let c: Tile<f32, { [1, 64] }> = cosb.partition(const_shape![1, 64]).load([p, 0i32]);
            let s: Tile<f32, { [1, 64] }> = sinb.partition(const_shape![1, 64]).load([p, 0i32]);
            let o1: Tile<f32, { [1, 64] }> = y1 * c - y2 * s;
            let o2: Tile<f32, { [1, 64] }> = y2 * c + y1 * s;
            let o1h: Tile<f16, { [1, 64] }> = convert_tile(o1);
            let o2h: Tile<f16, { [1, 64] }> = convert_tile(o2);
            if h < nq {
                let mut qp = unsafe { q_out.partition_full_mut(const_shape![1, 1, 64]) };
                qp.store(o1h.reshape(const_shape![1, 1, 64]), [t, h, 0i32]);
                qp.store(o2h.reshape(const_shape![1, 1, 64]), [t, h, 1i32]);
            } else {
                let mut kp = unsafe { kc.partition_full_mut(const_shape![1, 1, 64]) };
                kp.store(o1h.reshape(const_shape![1, 1, 64]), [h - nq, p, 0i32]);
                kp.store(o2h.reshape(const_shape![1, 1, 64]), [h - nq, p, 1i32]);
            }
        } else {
            let v1: Tile<f16, { [1, 64] }> = convert_tile(x1);
            let v2: Tile<f16, { [1, 64] }> = convert_tile(x2);
            let mut vp = unsafe { vc.partition_full_mut(const_shape![1, 1, 64]) };
            vp.store(v1.reshape(const_shape![1, 1, 64]), [h - nq - 8i32, p, 0i32]);
            vp.store(v2.reshape(const_shape![1, 1, 64]), [h - nq - 8i32, p, 1i32]);
        }
    }

    /// Split-K draft block attention: the 8 block queries of head `h` (rows
    /// 0..8 of a zero-padded 16-row tile) attend, with no mask inside the
    /// block, to every key in `[start, p + 8)` where `p = spec[pos_idx]` and
    /// `start = max(0, p - window)` (`window = 0`: from 0). Split `s` covers
    /// the s-th run of BN-key tiles and writes its unnormalized max, sum and
    /// value accumulator. Grid: (heads, SPLITS).
    #[cutile::entry(print_ir = false)]
    unsafe fn draft_attn_split<const BN: i32, const SPLITS: i32>(
        part_acc: &Tensor<f32, { [-1, -1, -1] }>,
        part_m: &Tensor<f32, { [-1, -1] }>,
        part_l: &Tensor<f32, { [-1, -1] }>,
        q: &Tensor<f16, { [-1, -1, -1] }>,
        kc: &Tensor<f16, { [-1, -1, -1] }>,
        vc: &Tensor<f16, { [-1, -1, -1] }>,
        spec: &Tensor<i32, { [-1] }>,
        pos_idx: i32,
        window: i32,
        group: i32,
        scale: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let h: i32 = pid.0;
        let split: i32 = pid.1;
        let kvh: i32 = h / group;
        let p: i32 = load_i32_at(spec, pos_idx);
        let kend: i32 = p + 8i32;
        let mut start: i32 = 0i32;
        if window > 0i32 {
            let s_t: Tile<i32, { [] }> = max_tile(scalar_to_tile(p - window), scalar_to_tile(0i32));
            start = tile_to_scalar(s_t);
        }
        let tile0: i32 = start / BN;
        let tile_end: i32 = (kend + BN - 1i32) / BN;
        let per: i32 = (tile_end - tile0 + SPLITS - 1i32) / SPLITS;
        let jt0: i32 = tile0 + split * per;
        let jt1_t: Tile<i32, { [] }> = min_tile(scalar_to_tile(jt0 + per), scalar_to_tile(tile_end));
        let jt1: i32 = tile_to_scalar(jt1_t);

        let q16: Tile<f16, { [16, 1, 128] }> =
            q.partition(const_shape![16, 1, 128]).load([0i32, h, 0i32]);
        let qt: Tile<f16, { [16, 128] }> = q16.reshape(const_shape![16, 128]);
        let kp = kc.partition(const_shape![1, BN, 128]);
        let vp = vc.partition(const_shape![1, BN, 128]);
        let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let start_t: Tile<i32, { [BN] }> = broadcast_scalar(start, const_shape![BN]);
        let kend_t: Tile<i32, { [BN] }> = broadcast_scalar(kend, const_shape![BN]);
        let zero_s: Tile<f32, { [16, BN] }> = constant(0.0f32, const_shape![16, BN]);
        let neg: Tile<f32, { [16, BN] }> = constant(-1.0e30f32, const_shape![16, BN]);
        let scale_t: Tile<f32, { [16, BN] }> = broadcast_scalar(scale, const_shape![16, BN]);
        let zero_o: Tile<f32, { [16, 128] }> = constant(0.0f32, const_shape![16, 128]);
        let zero_vf: Tile<f32, { [BN, 128] }> = constant(0.0f32, const_shape![BN, 128]);
        let zero_v: Tile<f16, { [BN, 128] }> = convert_tile(zero_vf);

        let mut m: Tile<f32, { [16, 1] }> = constant(-1.0e30f32, const_shape![16, 1]);
        let mut l: Tile<f32, { [16, 1] }> = constant(0.0f32, const_shape![16, 1]);
        let mut acc: Tile<f32, { [16, 128] }> = constant(0.0f32, const_shape![16, 128]);
        for jt in jt0..jt1 {
            let k16: Tile<f16, { [1, BN, 128] }> = kp.load([kvh, jt, 0i32]);
            let kt: Tile<f16, { [BN, 128] }> = k16.reshape(const_shape![BN, 128]);
            let sc: Tile<f32, { [16, BN] }> = mma(qt, kt.transpose(), zero_s);
            let sc: Tile<f32, { [16, BN] }> = sc * scale_t;
            let base_t: Tile<i32, { [BN] }> = broadcast_scalar(jt * BN, const_shape![BN]);
            let kpos: Tile<i32, { [BN] }> = base_t + lane;
            let ok: Tile<bool, { [BN] }> = ge_tile(kpos, start_t) & lt_tile(kpos, kend_t);
            let ok2: Tile<bool, { [1, BN] }> = ok.reshape(const_shape![1, BN]);
            let okb: Tile<bool, { [16, BN] }> = ok2.broadcast(const_shape![16, BN]);
            let sc: Tile<f32, { [16, BN] }> = select(okb, sc, neg);
            let smax: Tile<f32, { [16] }> = reduce_max(sc, 1i32);
            let m_new: Tile<f32, { [16, 1] }> = max_tile(m, smax.reshape(const_shape![16, 1]));
            let alpha: Tile<f32, { [16, 1] }> = exp(m - m_new);
            let pr: Tile<f32, { [16, BN] }> = exp(sc - m_new.broadcast(const_shape![16, BN]));
            let psum: Tile<f32, { [16] }> = reduce_sum(pr, 1i32);
            l = l * alpha + psum.reshape(const_shape![16, 1]);
            let v16: Tile<f16, { [1, BN, 128] }> = vp.load([kvh, jt, 0i32]);
            let vt: Tile<f16, { [BN, 128] }> = v16.reshape(const_shape![BN, 128]);
            let okv: Tile<bool, { [BN, 1] }> = ok.reshape(const_shape![BN, 1]);
            let vt: Tile<f16, { [BN, 128] }> = select(okv.broadcast(const_shape![BN, 128]), vt, zero_v);
            let p16: Tile<f16, { [16, BN] }> = convert_tile(pr);
            let pv: Tile<f32, { [16, 128] }> = mma(p16, vt, zero_o);
            acc = acc * alpha.broadcast(const_shape![16, 128]) + pv;
            m = m_new;
        }
        let mut ap = unsafe { part_acc.partition_full_mut(const_shape![1, 16, 128]) };
        ap.store(acc.reshape(const_shape![1, 16, 128]), [h * SPLITS + split, 0i32, 0i32]);
        let mut mp = unsafe { part_m.partition_full_mut(const_shape![16, 1]) };
        mp.store(m, [h, split]);
        let mut lp = unsafe { part_l.partition_full_mut(const_shape![16, 1]) };
        lp.store(l, [h, split]);
    }

    /// Combines `draft_attn_split` partials of head `h` into f16
    /// `out[0..16, h * 128 ..]` (rows 8..16 are padding). Grid: (heads,).
    #[cutile::entry(print_ir = false)]
    unsafe fn draft_attn_merge<const SPLITS: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        part_acc: &Tensor<f32, { [-1, -1, -1] }>,
        part_m: &Tensor<f32, { [-1, -1] }>,
        part_l: &Tensor<f32, { [-1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let h: i32 = pid.0;
        let mt: Tile<f32, { [16, SPLITS] }> =
            part_m.partition(const_shape![16, SPLITS]).load([h, 0i32]);
        let lt: Tile<f32, { [16, SPLITS] }> =
            part_l.partition(const_shape![16, SPLITS]).load([h, 0i32]);
        let mmax: Tile<f32, { [16] }> = reduce_max(mt, 1i32);
        let mmax: Tile<f32, { [16, 1] }> = mmax.reshape(const_shape![16, 1]);
        let w: Tile<f32, { [16, SPLITS] }> = exp(mt - mmax.broadcast(const_shape![16, SPLITS]));
        let lsum: Tile<f32, { [16] }> = reduce_sum(lt * w, 1i32);
        let lsum: Tile<f32, { [16, 1] }> = lsum.reshape(const_shape![16, 1]);
        let lane: Tile<i32, { [SPLITS] }> = iota(const_shape![SPLITS]);
        let lane: Tile<i32, { [1, SPLITS] }> = lane.reshape(const_shape![1, SPLITS]);
        let lane: Tile<i32, { [16, SPLITS] }> = lane.broadcast(const_shape![16, SPLITS]);
        let zero_w: Tile<f32, { [16, SPLITS] }> = constant(0.0f32, const_shape![16, SPLITS]);
        let ap = part_acc.partition(const_shape![1, 16, 128]);
        let mut acc: Tile<f32, { [16, 128] }> = constant(0.0f32, const_shape![16, 128]);
        for s in 0i32..SPLITS {
            let a: Tile<f32, { [1, 16, 128] }> = ap.load([h * SPLITS + s, 0i32, 0i32]);
            let a: Tile<f32, { [16, 128] }> = a.reshape(const_shape![16, 128]);
            let s_t: Tile<i32, { [16, SPLITS] }> = broadcast_scalar(s, const_shape![16, SPLITS]);
            let ws: Tile<f32, { [16] }> = reduce_sum(select(eq_tile(lane, s_t), w, zero_w), 1i32);
            let ws: Tile<f32, { [16, 1] }> = ws.reshape(const_shape![16, 1]);
            acc = acc + a * ws.broadcast(const_shape![16, 128]);
        }
        let o: Tile<f32, { [16, 128] }> = true_div(acc, lsum.broadcast(const_shape![16, 128]));
        let o16: Tile<f16, { [16, 128] }> = convert_tile(o);
        let mut op = unsafe { out.partition_full_mut(const_shape![16, 128]) };
        op.store(o16, [0i32, h]);
    }

    /// Pre-norm residual step: `x += d` (when `add == 1`, in place), then
    /// weighted RMSNorm of `x` to f16 `out[out_row0 + t, out_chunk0 * CH ..]`.
    /// Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn add_rms_norm<const CH: i32>(
        x: &Tensor<f32, { [-1, -1] }>,
        d: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f16, { [-1] }>,
        out: &Tensor<f16, { [-1, -1] }>,
        add: i32,
        out_row0: i32,
        out_chunk0: i32,
        nch: i32,
        inv_n: f32,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let xp = x.partition(const_shape![1, CH]);
        let dp = d.partition(const_shape![1, CH]);
        let wp = w.partition(const_shape![CH]);
        let mut ss: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for c in 0i32..nch {
            let mut v: Tile<f32, { [1, CH] }> = xp.load([t, c]);
            if add == 1i32 {
                let dv: Tile<f32, { [1, CH] }> = dp.load([t, c]);
                v = v + dv;
            }
            let s: Tile<f32, { [1] }> = reduce_sum(v * v, 1i32);
            ss = ss + s;
        }
        let inv: f32 = inv_rms(ss, inv_n, eps);
        let invb: Tile<f32, { [1, CH] }> = inv.broadcast(const_shape![1, CH]);
        let mut xo = unsafe { x.partition_full_mut(const_shape![1, CH]) };
        let mut op = unsafe { out.partition_full_mut(const_shape![1, CH]) };
        for c in 0i32..nch {
            let mut v: Tile<f32, { [1, CH] }> = xp.load([t, c]);
            if add == 1i32 {
                let dv: Tile<f32, { [1, CH] }> = dp.load([t, c]);
                v = v + dv;
                xo.store(v, [t, c]);
            }
            let w16: Tile<f16, { [CH] }> = wp.load([c]);
            let wv: Tile<f32, { [CH] }> = convert_tile(w16);
            let wv: Tile<f32, { [1, CH] }> = wv.reshape(const_shape![1, CH]);
            let y16: Tile<f16, { [1, CH] }> = convert_tile(v * invb * wv);
            op.store(y16, [out_row0 + t, out_chunk0 + c]);
        }
    }

    /// `silu(gate) * up` for `gu = [gate | up]` (`half_chunks` CH-chunks
    /// each), to f16. Grid: (T, half_chunks).
    #[cutile::entry(print_ir = false)]
    unsafe fn silu_mul<const CH: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        gu: &Tensor<f32, { [-1, -1] }>,
        half_chunks: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1;
        let gp = gu.partition(const_shape![1, CH]);
        let g: Tile<f32, { [1, CH] }> = gp.load([t, c]);
        let u: Tile<f32, { [1, CH] }> = gp.load([t, half_chunks + c]);
        let one: Tile<f32, { [1, CH] }> = constant(1.0f32, const_shape![1, CH]);
        let zero: Tile<f32, { [1, CH] }> = constant(0.0f32, const_shape![1, CH]);
        let silu: Tile<f32, { [1, CH] }> = true_div(g, one + exp(zero - g));
        let y16: Tile<f16, { [1, CH] }> = convert_tile(silu * u);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, CH]) };
        op.store(y16, [t, c]);
    }

    /// Rows `1 + t` of the draft block input are `mask_embed`.
    /// Grid: (7, H / 256).
    #[cutile::entry(print_ir = false)]
    unsafe fn fill_mask(x: &Tensor<f32, { [-1, -1] }>, mask: &Tensor<f16, { [-1] }>) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1;
        let m16: Tile<f16, { [256] }> = mask.partition(const_shape![256]).load([c]);
        let m: Tile<f32, { [256] }> = convert_tile(m16);
        let mut op = unsafe { x.partition_full_mut(const_shape![1, 256]) };
        op.store(m.reshape(const_shape![1, 256]), [1i32 + t, c]);
    }

    /// One step of the recurrent (`rnn_hidden`) Markov head. CTA `j` owns
    /// state lanes `32j .. 32j + 32`:
    /// `raw = rctx[step] + bias + wa @ [s ; w1[prev]]` (fp32), then
    /// `s' = sigmoid(g) * s + (1 - sigmoid(g)) * tanh(c)`, `latent = tanh(o)`
    /// for `raw = [g | c | o]`. `prev = ids[step]`; `s` is row `in_row` of
    /// `state` (zero at step 0) and `s'` goes to row `out_row`. Grid: (8,).
    #[cutile::entry(print_ir = false)]
    unsafe fn markov_step(
        state: &Tensor<f32, { [-1, -1] }>,
        latent: &Tensor<f32, { [-1, -1] }>,
        rctx: &Tensor<f32, { [-1, -1] }>,
        bias: &Tensor<f32, { [-1] }>,
        wa: &Tensor<f16, { [-1, -1] }>,
        w1: &Tensor<f16, { [-1, -1] }>,
        ids: &Tensor<u32, { [-1] }>,
        step: i32,
        in_row: i32,
        out_row: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let j: i32 = pid.0;
        let prev: i32 = load_u32_as_i32(ids, step);
        let mut sv: Tile<f32, { [1, 256] }> = constant(0.0f32, const_shape![1, 256]);
        let mut s_old: Tile<f32, { [1, 32] }> = constant(0.0f32, const_shape![1, 32]);
        if step > 0i32 {
            sv = state.partition(const_shape![1, 256]).load([in_row, 0i32]);
            s_old = state.partition(const_shape![1, 32]).load([in_row, j]);
        }
        let e16: Tile<f16, { [1, 256] }> = w1.partition(const_shape![1, 256]).load([prev, 0i32]);
        let ev: Tile<f32, { [1, 256] }> = convert_tile(e16);
        let svb: Tile<f32, { [32, 256] }> = sv.broadcast(const_shape![32, 256]);
        let evb: Tile<f32, { [32, 256] }> = ev.broadcast(const_shape![32, 256]);
        let wp = wa.partition(const_shape![32, 256]);
        let cp = rctx.partition(const_shape![1, 32]);
        let bp = bias.partition(const_shape![32]);

        let ws16: Tile<f16, { [32, 256] }> = wp.load([j, 0i32]);
        let we16: Tile<f16, { [32, 256] }> = wp.load([j, 1i32]);
        let ws: Tile<f32, { [32, 256] }> = convert_tile(ws16);
        let we: Tile<f32, { [32, 256] }> = convert_tile(we16);
        let c0: Tile<f32, { [1, 32] }> = cp.load([step, j]);
        let b0: Tile<f32, { [32] }> = bp.load([j]);
        let rgs: Tile<f32, { [32] }> = reduce_sum(ws * svb, 1i32);
        let rge: Tile<f32, { [32] }> = reduce_sum(we * evb, 1i32);
        let rg: Tile<f32, { [32] }> = rgs + rge + c0.reshape(const_shape![32]) + b0;

        let ws16: Tile<f16, { [32, 256] }> = wp.load([8i32 + j, 0i32]);
        let we16: Tile<f16, { [32, 256] }> = wp.load([8i32 + j, 1i32]);
        let ws: Tile<f32, { [32, 256] }> = convert_tile(ws16);
        let we: Tile<f32, { [32, 256] }> = convert_tile(we16);
        let c1: Tile<f32, { [1, 32] }> = cp.load([step, 8i32 + j]);
        let b1: Tile<f32, { [32] }> = bp.load([8i32 + j]);
        let rcs: Tile<f32, { [32] }> = reduce_sum(ws * svb, 1i32);
        let rce: Tile<f32, { [32] }> = reduce_sum(we * evb, 1i32);
        let rc: Tile<f32, { [32] }> = rcs + rce + c1.reshape(const_shape![32]) + b1;

        let ws16: Tile<f16, { [32, 256] }> = wp.load([16i32 + j, 0i32]);
        let we16: Tile<f16, { [32, 256] }> = wp.load([16i32 + j, 1i32]);
        let ws: Tile<f32, { [32, 256] }> = convert_tile(ws16);
        let we: Tile<f32, { [32, 256] }> = convert_tile(we16);
        let c2: Tile<f32, { [1, 32] }> = cp.load([step, 16i32 + j]);
        let b2: Tile<f32, { [32] }> = bp.load([16i32 + j]);
        let ros: Tile<f32, { [32] }> = reduce_sum(ws * svb, 1i32);
        let roe: Tile<f32, { [32] }> = reduce_sum(we * evb, 1i32);
        let ro: Tile<f32, { [32] }> = ros + roe + c2.reshape(const_shape![32]) + b2;

        let one: Tile<f32, { [32] }> = constant(1.0f32, const_shape![32]);
        let zero: Tile<f32, { [32] }> = constant(0.0f32, const_shape![32]);
        let gate: Tile<f32, { [32] }> = true_div(one, one + exp(zero - rg));
        let cand: Tile<f32, { [32] }> = tanh(rc);
        let s_new: Tile<f32, { [32] }> = gate * s_old.reshape(const_shape![32]) + (one - gate) * cand;
        let lat: Tile<f32, { [32] }> = tanh(ro);
        let mut sp = unsafe { state.partition_full_mut(const_shape![1, 32]) };
        sp.store(s_new.reshape(const_shape![1, 32]), [out_row, j]);
        let mut lp = unsafe { latent.partition_full_mut(const_shape![1, 32]) };
        lp.store(lat.reshape(const_shape![1, 32]), [0i32, j]);
    }

    /// Markov-corrected draft logits for one step and their per-block
    /// argmax: `base[step] + bf + wf @ latent` over BR vocab rows (the
    /// final softcap is monotonic, so it is skipped). Grid: (ceil(V / BR),).
    #[cutile::entry(print_ir = false)]
    unsafe fn markov_logits_argmax<const BR: i32>(
        part_v: &Tensor<f32, { [-1, -1] }>,
        part_i: &Tensor<i32, { [-1, -1] }>,
        wf: &Tensor<f16, { [-1, -1] }>,
        latent: &Tensor<f32, { [-1, -1] }>,
        base: &Tensor<f32, { [-1, -1] }>,
        bf: &Tensor<f32, { [-1] }>,
        step: i32,
        vocab: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = pid.0;
        let w16: Tile<f16, { [BR, 256] }> = wf.partition(const_shape![BR, 256]).load([b, 0i32]);
        let w: Tile<f32, { [BR, 256] }> = convert_tile(w16);
        let lat: Tile<f32, { [1, 256] }> = latent.partition(const_shape![1, 256]).load([0i32, 0i32]);
        let dot: Tile<f32, { [BR] }> = reduce_sum(w * lat.broadcast(const_shape![BR, 256]), 1i32);
        let bs: Tile<f32, { [1, BR] }> = base.partition(const_shape![1, BR]).load([step, b]);
        let bv: Tile<f32, { [BR] }> = bf.partition(const_shape![BR]).load([b]);
        let x: Tile<f32, { [BR] }> = dot + bs.reshape(const_shape![BR]) + bv;
        let lane: Tile<i32, { [BR] }> = iota(const_shape![BR]);
        let base_t: Tile<i32, { [BR] }> = broadcast_scalar(b * BR, const_shape![BR]);
        let idx: Tile<i32, { [BR] }> = base_t + lane;
        let v_t: Tile<i32, { [BR] }> = broadcast_scalar(vocab, const_shape![BR]);
        let ok: Tile<bool, { [BR] }> = lt_tile(idx, v_t);
        let neg: Tile<f32, { [BR] }> = constant(-3.0e38f32, const_shape![BR]);
        let x: Tile<f32, { [BR] }> = select(ok, x, neg);
        let mx: Tile<f32, { [1] }> = reduce_max(x, 0i32);
        let mx_s: f32 = tile_to_scalar(mx.reshape(const_shape![]));
        let mxb: Tile<f32, { [BR] }> = broadcast_scalar(mx_s, const_shape![BR]);
        let big: Tile<i32, { [BR] }> = constant(2147483647i32, const_shape![BR]);
        let cand: Tile<i32, { [BR] }> = select(eq_tile(x, mxb), idx, big);
        let ix: Tile<i32, { [1] }> = reduce_min(cand, 0i32);
        let mut vp = unsafe { part_v.partition_full_mut(const_shape![1, 1]) };
        let mut ip = unsafe { part_i.partition_full_mut(const_shape![1, 1]) };
        vp.store(mx.reshape(const_shape![1, 1]), [0i32, b]);
        ip.store(ix.reshape(const_shape![1, 1]), [0i32, b]);
    }

    /// Device-side `group_by_expert` for verify-sized chunks (at most `NA`
    /// assignments, at most `t <= TG` per expert so no expert needs two
    /// groups): `order` gets the assignment ids stably sorted by expert, and
    /// `groups[g] = (expert, start, count, 0)` one row per distinct expert in
    /// ascending order, then `count = 0` rows up to `NA`. Grid: (1,).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_group_device<const NA: i32>(
        order: &Tensor<i32, { [-1] }>,
        groups: &Tensor<i32, { [-1, -1] }>,
        idx: &Tensor<i32, { [-1] }>,
        n_assign: i32,
    ) {
        let lane: Tile<i32, { [NA] }> = iota(const_shape![NA]);
        let n_t: Tile<i32, { [NA] }> = broadcast_scalar(n_assign, const_shape![NA]);
        let valid: Tile<bool, { [NA] }> = lt_tile(lane, n_t);
        let e_raw: Tile<i32, { [NA] }> = idx.partition(const_shape![NA]).load([0i32]);
        let big: Tile<i32, { [NA] }> = constant(1000000i32, const_shape![NA]);
        let e: Tile<i32, { [NA] }> = select(valid, e_raw, big);

        // [a, b] matrices: row a, column b.
        let ea: Tile<i32, { [NA, NA] }> = e.reshape(const_shape![NA, 1]).broadcast(const_shape![NA, NA]);
        let eb: Tile<i32, { [NA, NA] }> = e.reshape(const_shape![1, NA]).broadcast(const_shape![NA, NA]);
        let ia: Tile<i32, { [NA, NA] }> = lane.reshape(const_shape![NA, 1]).broadcast(const_shape![NA, NA]);
        let ib: Tile<i32, { [NA, NA] }> = lane.reshape(const_shape![1, NA]).broadcast(const_shape![NA, NA]);
        let one: Tile<i32, { [NA, NA] }> = constant(1i32, const_shape![NA, NA]);
        let zero: Tile<i32, { [NA, NA] }> = constant(0i32, const_shape![NA, NA]);
        let less: Tile<bool, { [NA, NA] }> = lt_tile(eb, ea);
        let same: Tile<bool, { [NA, NA] }> = eq_tile(eb, ea);
        let same_before: Tile<bool, { [NA, NA] }> = same & lt_tile(ib, ia);
        let rank: Tile<i32, { [NA] }> = reduce_sum(select(less | same_before, one, zero), 1i32);
        let start: Tile<i32, { [NA] }> = reduce_sum(select(less, one, zero), 1i32);
        let count: Tile<i32, { [NA] }> = reduce_sum(select(same, one, zero), 1i32);
        let dup: Tile<i32, { [NA] }> = reduce_sum(select(same_before, one, zero), 1i32);
        let zero1: Tile<i32, { [NA] }> = constant(0i32, const_shape![NA]);
        let first: Tile<bool, { [NA] }> = eq_tile(dup, zero1) & valid;
        // Distinct experts below e[a]: first occurrences b with e[b] < e[a].
        let first_b: Tile<bool, { [NA, NA] }> =
            first.reshape(const_shape![1, NA]).broadcast(const_shape![NA, NA]);
        let gid: Tile<i32, { [NA] }> = reduce_sum(select(less & first_b, one, zero), 1i32);

        // order[r] = a with rank[a] == r ([r, a] matrix).
        let rank_b: Tile<i32, { [NA, NA] }> = rank.reshape(const_shape![1, NA]).broadcast(const_shape![NA, NA]);
        let valid_b: Tile<bool, { [NA, NA] }> =
            valid.reshape(const_shape![1, NA]).broadcast(const_shape![NA, NA]);
        let hit: Tile<bool, { [NA, NA] }> = eq_tile(rank_b, ia) & valid_b;
        let ord: Tile<i32, { [NA] }> = reduce_sum(select(hit, ib, zero), 1i32);
        let mut op = unsafe { order.partition_full_mut(const_shape![NA]) };
        op.store(ord, [0i32]);

        // groups[g] from the first occurrence a with gid[a] == g ([g, a]).
        let gid_b: Tile<i32, { [NA, NA] }> = gid.reshape(const_shape![1, NA]).broadcast(const_shape![NA, NA]);
        let m: Tile<bool, { [NA, NA] }> = eq_tile(gid_b, ia) & first_b;
        let ge: Tile<i32, { [NA] }> = reduce_sum(select(m, eb, zero), 1i32);
        let st_b: Tile<i32, { [NA, NA] }> = start.reshape(const_shape![1, NA]).broadcast(const_shape![NA, NA]);
        let gs: Tile<i32, { [NA] }> = reduce_sum(select(m, st_b, zero), 1i32);
        let ct_b: Tile<i32, { [NA, NA] }> = count.reshape(const_shape![1, NA]).broadcast(const_shape![NA, NA]);
        let gc: Tile<i32, { [NA] }> = reduce_sum(select(m, ct_b, zero), 1i32);
        let col: Tile<i32, { [4] }> = iota(const_shape![4]);
        let col: Tile<i32, { [NA, 4] }> = col.reshape(const_shape![1, 4]).broadcast(const_shape![NA, 4]);
        let z4: Tile<i32, { [NA, 4] }> = constant(0i32, const_shape![NA, 4]);
        let c0: Tile<i32, { [NA, 4] }> = constant(0i32, const_shape![NA, 4]);
        let c1: Tile<i32, { [NA, 4] }> = constant(1i32, const_shape![NA, 4]);
        let c2: Tile<i32, { [NA, 4] }> = constant(2i32, const_shape![NA, 4]);
        let ge4: Tile<i32, { [NA, 4] }> = ge.reshape(const_shape![NA, 1]).broadcast(const_shape![NA, 4]);
        let gs4: Tile<i32, { [NA, 4] }> = gs.reshape(const_shape![NA, 1]).broadcast(const_shape![NA, 4]);
        let gc4: Tile<i32, { [NA, 4] }> = gc.reshape(const_shape![NA, 1]).broadcast(const_shape![NA, 4]);
        let v: Tile<i32, { [NA, 4] }> = select(
            eq_tile(col, c0),
            ge4,
            select(eq_tile(col, c1), gs4, select(eq_tile(col, c2), gc4, z4)),
        );
        let mut gp = unsafe { groups.partition_full_mut(const_shape![NA, 4]) };
        gp.store(v, [0i32, 0i32]);
    }
}

pub use dspark_kernels::*;
