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
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(tok); src.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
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

    /// Verify mode's conv-state path: instead of updating the state in place,
    /// records the conv input history `cat(old[0..3], src[0..t_len])` in rows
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
        // PDL: every access to an activation buffer is token-ordered after
        // the wait; weights are not, so their loads may start early.
        let tok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { hist.set_token(tok); old.set_token(tok); src.set_token(tok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(tok)) };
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

    /// `lowbias32` on i32 bits; the same hash as `inkling_kernels::hash_i32`
    /// (see there for why i32).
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

    /// `z * inv_t + gumbel(seed, p, idx)`: the Gumbel-max sampling score of
    /// capped logits `z`, with exactly the noise `logits_select` uses when
    /// the token at position `p` is fed (keep the two in sync: equal noise
    /// makes speculative sampling reproduce plain sampling's tokens).
    fn gumbel_score<const BS: i32>(
        z: Tile<f32, { [BS] }>,
        idx: Tile<i32, { [BS] }>,
        p: i32,
        seed: i32,
        inv_t: f32,
    ) -> Tile<f32, { [BS] }> {
        let pb: Tile<i32, { [BS] }> = broadcast_scalar(p, const_shape![BS]);
        let sb: Tile<i32, { [BS] }> = broadcast_scalar(seed, const_shape![BS]);
        let hp: Tile<i32, { [BS] }> = hash_i32::<BS>(pb);
        let hs: Tile<i32, { [BS] }> = hash_i32::<BS>(xori(hp, sb));
        let h: Tile<i32, { [BS] }> = hash_i32::<BS>(xori(hs, idx));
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
        z * itb + g
    }

    /// `inv_temp` from `samp = [inv_temp as f32 bits, seed]` (`Buffers::samp`).
    fn load_inv_temp(samp: &Tensor<i32, { [-1] }>) -> f32 {
        let it_i: Tile<i32, { [1] }> = samp.partition(const_shape![1]).load([0i32]);
        let it_f: Tile<f32, { [1] }> = bitcast(it_i);
        tile_to_scalar(it_f.reshape(const_shape![]))
    }

    /// Verify selection, first stage: per-block argmax of raw `logits[row]`
    /// (the max and the smallest index attaining it) when `inv_temp == 0`
    /// (greedy), otherwise of the Gumbel-max score of
    /// the softcapped row, keyed like plain decoding of the row's input
    /// token at position `pos[0] + row`. One sample per row is exact
    /// rejection sampling for a deterministic draft: the draft token is
    /// accepted iff the sample equals it (probability `p(x)`), and a
    /// different sample is then a draw from `p` with `x` removed.
    /// Grid: (rows, ceil(vocab / BR)).
    #[cutile::entry(print_ir = false)]
    unsafe fn sample_partial<const BR: i32>(
        part_v: &Tensor<f32, { [-1, -1] }>,
        part_i: &Tensor<i32, { [-1, -1] }>,
        logits: &Tensor<f32, { [-1, -1] }>,
        samp: &Tensor<i32, { [-1] }>,
        pos: &Tensor<i32, { [-1] }>,
        vocab: i32,
        cap: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let b: i32 = pid.1;
        let x: Tile<f32, { [1, BR] }> = logits.partition(const_shape![1, BR]).load([r, b]);
        let mut x: Tile<f32, { [BR] }> = x.reshape(const_shape![BR]);
        let lane: Tile<i32, { [BR] }> = iota(const_shape![BR]);
        let base: Tile<i32, { [BR] }> = broadcast_scalar(b * BR, const_shape![BR]);
        let idx: Tile<i32, { [BR] }> = base + lane;
        let inv_t: f32 = load_inv_temp(samp);
        if inv_t > 0.0f32 {
            let seed: i32 = load_i32_at(samp, 1i32);
            let p: i32 = load_i32_at(pos, 0i32) + r;
            let inv_cap: Tile<f32, { [BR] }> = broadcast_scalar(1.0f32 / cap, const_shape![BR]);
            let capb: Tile<f32, { [BR] }> = broadcast_scalar(cap, const_shape![BR]);
            let z: Tile<f32, { [BR] }> = tanh(x * inv_cap) * capb;
            x = gumbel_score::<BR>(z, idx, p, seed, inv_t);
        }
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
        src_row0: f32,
        src_step: i32,
        out_row0: i32,
        out_chunk0: i32,
        nch: i32,
        inv_n: f32,
        eps: f32,
    ) {
        // f32 so row offsets don't each JIT their own copy (`engine::hint_free`).
        let src_row0: i32 = convert_scalar(src_row0);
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

    /// One 64-channel group of a K or V row into an int8 cache
    /// (`kv_conv_cache`'s format and exact rounding): `d = f16(amax / 127)`
    /// to `s8[h, row, grp]`, codes `round(|y| / d)` half away from zero,
    /// clamped to 127, to `c8[h, row, 64 grp ..]`.
    fn store_q8_group(
        c8: &Tensor<i8, { [-1, -1, -1] }>,
        s8: &Tensor<f16, { [-1, -1, -1] }>,
        y: Tile<f32, { [1, 64] }>,
        h: i32,
        row: i32,
        grp: i32,
    ) {
        let ay: Tile<f32, { [1, 64] }> = absf(y);
        let amax: Tile<f32, { [1] }> = reduce_max(ay, 1i32);
        let c127: Tile<f32, { [1] }> = constant(127.0f32, const_shape![1]);
        let d16: Tile<f16, { [1] }> = convert_tile(amax / c127);
        let d: Tile<f32, { [1] }> = convert_tile(d16);
        let zero1: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        let one1: Tile<f32, { [1] }> = constant(1.0f32, const_shape![1]);
        let d_safe: Tile<f32, { [1] }> = select(gt_tile(d, zero1), d, one1);
        let db: Tile<f32, { [1, 64] }> = d_safe.reshape(const_shape![1, 1]).broadcast(const_shape![1, 64]);
        let ax: Tile<f32, { [1, 64] }> = ay / db;
        let zero3: Tile<f32, { [1, 64] }> = constant(0.0f32, const_shape![1, 64]);
        let one3: Tile<f32, { [1, 64] }> = constant(1.0f32, const_shape![1, 64]);
        let half3: Tile<f32, { [1, 64] }> = constant(0.5f32, const_shape![1, 64]);
        let max3: Tile<f32, { [1, 64] }> = constant(127.0f32, const_shape![1, 64]);
        let axc: Tile<f32, { [1, 64] }> = min_tile(ax, max3);
        let ti: Tile<i32, { [1, 64] }> = ftoi(axc, rounding::NearestIntToZero);
        let tr: Tile<f32, { [1, 64] }> = itof(ti, rounding::NearestEven);
        let r: Tile<f32, { [1, 64] }> = tr + select(ge_tile(axc - tr, half3), one3, zero3);
        let r: Tile<f32, { [1, 64] }> = r - select(gt_tile((r - half3) * db, ay), one3, zero3);
        let up_ok: Tile<bool, { [1, 64] }> = lt_tile(r, max3);
        let r: Tile<f32, { [1, 64] }> = r + select(up_ok, select(ge_tile(ay, (r + half3) * db), one3, zero3), zero3);
        let dpos: Tile<bool, { [1, 64] }> = gt_tile(d.reshape(const_shape![1, 1]).broadcast(const_shape![1, 64]), zero3);
        let r: Tile<f32, { [1, 64] }> = select(dpos, r, zero3);
        let rs: Tile<f32, { [1, 64] }> = select(lt_tile(y, zero3), zero3 - r, r);
        let codes: Tile<i8, { [1, 64] }> = ftoi(rs, rounding::NearestIntToZero);
        let mut cp = unsafe { c8.partition_full_mut(const_shape![1, 1, 64]) };
        cp.store(codes.reshape(const_shape![1, 1, 64]), [h, row, grp]);
        let mut scp = unsafe { s8.partition_full_mut(const_shape![1, 1, 1]) };
        scp.store(d16.reshape(const_shape![1, 1, 1]), [h, row, grp]);
    }

    /// Per-head post-processing of a fused projection `src[t, h * 128 ..]`
    /// at position `p = spec[pos_idx] + t_off + t`: heads `h < nq` are
    /// queries (RMSNorm with `qw`, neox RoPE, to `q_out[t, h]`), the next 8
    /// are keys (RMSNorm with `kw`, RoPE, to `kc[h - nq, p % ring]`) and the
    /// next 8 values (as is, to `vc[h - nq - 8, p % ring]`). `ring` is the
    /// cache's rows (a sliding layer's ring; past any position for a global
    /// layer). `cosb`/`sinb` are `[max_seq, 64]`. Grid: (T, nq + 16).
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
        t_off: f32,
        ring: i32,
        nq: i32,
        eps: f32,
        k8: &Tensor<i8, { [-1, -1, -1] }>,
        ks8: &Tensor<f16, { [-1, -1, -1] }>,
        v8: &Tensor<i8, { [-1, -1, -1] }>,
        vs8: &Tensor<f16, { [-1, -1, -1] }>,
        q8: i32,
    ) {
        // f32 so row offsets don't each JIT their own copy (`engine::hint_free`).
        let t_off: i32 = convert_scalar(t_off);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let h: i32 = pid.1;
        let p: i32 = load_i32_at(spec, pos_idx) + t_off + t;
        let row: i32 = p % ring;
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
            } else if q8 == 1i32 {
                // The int8 cache quantizes the f16-rounded values (as the
                // f16 cache would store them).
                let o1r: Tile<f32, { [1, 64] }> = convert_tile(o1h);
                let o2r: Tile<f32, { [1, 64] }> = convert_tile(o2h);
                store_q8_group(k8, ks8, o1r, h - nq, row, 0i32);
                store_q8_group(k8, ks8, o2r, h - nq, row, 1i32);
            } else {
                let mut kp = unsafe { kc.partition_full_mut(const_shape![1, 1, 64]) };
                kp.store(o1h.reshape(const_shape![1, 1, 64]), [h - nq, row, 0i32]);
                kp.store(o2h.reshape(const_shape![1, 1, 64]), [h - nq, row, 1i32]);
            }
        } else if q8 == 1i32 {
            let v1: Tile<f16, { [1, 64] }> = convert_tile(x1);
            let v2: Tile<f16, { [1, 64] }> = convert_tile(x2);
            let v1r: Tile<f32, { [1, 64] }> = convert_tile(v1);
            let v2r: Tile<f32, { [1, 64] }> = convert_tile(v2);
            store_q8_group(v8, vs8, v1r, h - nq - 8i32, row, 0i32);
            store_q8_group(v8, vs8, v2r, h - nq - 8i32, row, 1i32);
        } else {
            let v1: Tile<f16, { [1, 64] }> = convert_tile(x1);
            let v2: Tile<f16, { [1, 64] }> = convert_tile(x2);
            let mut vp = unsafe { vc.partition_full_mut(const_shape![1, 1, 64]) };
            vp.store(v1.reshape(const_shape![1, 1, 64]), [h - nq - 8i32, row, 0i32]);
            vp.store(v2.reshape(const_shape![1, 1, 64]), [h - nq - 8i32, row, 1i32]);
        }
    }

    /// Split-K draft block attention: the 8 block queries of head `h` (rows
    /// 0..8 of a zero-padded 16-row tile) attend, with no mask inside the
    /// block, to every key in `[start, p + 8)` where `p = spec[pos_idx]` and
    /// `start = max(0, p - window)` (`window = 0`: from 0). Key tile `jt`
    /// (positions `jt * BN..`) lives at cache tile `jt % ring_tiles` (a
    /// sliding layer's ring; global layers pass a count past any tile); the
    /// masks use logical positions. Split `s` covers the s-th run of BN-key
    /// tiles and writes its unnormalized max, sum and value accumulator.
    /// Grid: (heads, SPLITS).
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
        ring_tiles: i32,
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
            let k16: Tile<f16, { [1, BN, 128] }> = kp.load([kvh, jt % ring_tiles, 0i32]);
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
            let v16: Tile<f16, { [1, BN, 128] }> = vp.load([kvh, jt % ring_tiles, 0i32]);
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
    /// state lanes `R j .. R j + R`:
    /// `raw = rctx[step] + bias + wa @ [s ; w1[prev]]` (fp32), then
    /// `s' = sigmoid(g) * s + (1 - sigmoid(g)) * tanh(c)`, `latent = tanh(o)`
    /// for `raw = [g | c | o]`. `prev = ids[step]`; `s` is row `in_row` of
    /// `state` (zero at step 0) and `s'` goes to row `out_row`. Grid:
    /// (256 / R,).
    #[cutile::entry(print_ir = false)]
    unsafe fn markov_step<const R: i32>(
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
        let nbk: i32 = 256i32 / R;
        let prev: i32 = load_u32_as_i32(ids, step);
        let mut sv: Tile<f32, { [1, 256] }> = constant(0.0f32, const_shape![1, 256]);
        let mut s_old: Tile<f32, { [1, R] }> = constant(0.0f32, const_shape![1, R]);
        if step > 0i32 {
            sv = state.partition(const_shape![1, 256]).load([in_row, 0i32]);
            s_old = state.partition(const_shape![1, R]).load([in_row, j]);
        }
        let e16: Tile<f16, { [1, 256] }> = w1.partition(const_shape![1, 256]).load([prev, 0i32]);
        let ev: Tile<f32, { [1, 256] }> = convert_tile(e16);
        let svb: Tile<f32, { [R, 256] }> = sv.broadcast(const_shape![R, 256]);
        let evb: Tile<f32, { [R, 256] }> = ev.broadcast(const_shape![R, 256]);
        let wp = wa.partition(const_shape![R, 256]);
        let cp = rctx.partition(const_shape![1, R]);
        let bp = bias.partition(const_shape![R]);

        let ws16: Tile<f16, { [R, 256] }> = wp.load([j, 0i32]);
        let we16: Tile<f16, { [R, 256] }> = wp.load([j, 1i32]);
        let ws: Tile<f32, { [R, 256] }> = convert_tile(ws16);
        let we: Tile<f32, { [R, 256] }> = convert_tile(we16);
        let c0: Tile<f32, { [1, R] }> = cp.load([step, j]);
        let b0: Tile<f32, { [R] }> = bp.load([j]);
        let rgs: Tile<f32, { [R] }> = reduce_sum(ws * svb, 1i32);
        let rge: Tile<f32, { [R] }> = reduce_sum(we * evb, 1i32);
        let rg: Tile<f32, { [R] }> = rgs + rge + c0.reshape(const_shape![R]) + b0;

        let ws16: Tile<f16, { [R, 256] }> = wp.load([nbk + j, 0i32]);
        let we16: Tile<f16, { [R, 256] }> = wp.load([nbk + j, 1i32]);
        let ws: Tile<f32, { [R, 256] }> = convert_tile(ws16);
        let we: Tile<f32, { [R, 256] }> = convert_tile(we16);
        let c1: Tile<f32, { [1, R] }> = cp.load([step, nbk + j]);
        let b1: Tile<f32, { [R] }> = bp.load([nbk + j]);
        let rcs: Tile<f32, { [R] }> = reduce_sum(ws * svb, 1i32);
        let rce: Tile<f32, { [R] }> = reduce_sum(we * evb, 1i32);
        let rc: Tile<f32, { [R] }> = rcs + rce + c1.reshape(const_shape![R]) + b1;

        let ws16: Tile<f16, { [R, 256] }> = wp.load([2i32 * nbk + j, 0i32]);
        let we16: Tile<f16, { [R, 256] }> = wp.load([2i32 * nbk + j, 1i32]);
        let ws: Tile<f32, { [R, 256] }> = convert_tile(ws16);
        let we: Tile<f32, { [R, 256] }> = convert_tile(we16);
        let c2: Tile<f32, { [1, R] }> = cp.load([step, 2i32 * nbk + j]);
        let b2: Tile<f32, { [R] }> = bp.load([2i32 * nbk + j]);
        let ros: Tile<f32, { [R] }> = reduce_sum(ws * svb, 1i32);
        let roe: Tile<f32, { [R] }> = reduce_sum(we * evb, 1i32);
        let ro: Tile<f32, { [R] }> = ros + roe + c2.reshape(const_shape![R]) + b2;

        let one: Tile<f32, { [R] }> = constant(1.0f32, const_shape![R]);
        let zero: Tile<f32, { [R] }> = constant(0.0f32, const_shape![R]);
        let gate: Tile<f32, { [R] }> = true_div(one, one + exp(zero - rg));
        let cand: Tile<f32, { [R] }> = tanh(rc);
        let s_new: Tile<f32, { [R] }> = gate * s_old.reshape(const_shape![R]) + (one - gate) * cand;
        let lat: Tile<f32, { [R] }> = tanh(ro);
        let mut sp = unsafe { state.partition_full_mut(const_shape![1, R]) };
        sp.store(s_new.reshape(const_shape![1, R]), [out_row, j]);
        let mut lp = unsafe { latent.partition_full_mut(const_shape![1, R]) };
        lp.store(lat.reshape(const_shape![1, R]), [0i32, j]);
    }

    /// Markov-corrected draft logits for one step and their per-block
    /// argmax: `base[step + 1] + bf + wf @ latent` over BR vocab rows (the
    /// final softcap is monotonic, so it is skipped), or with `gumbel` set
    /// and `inv_temp > 0`, their per-block Gumbel-max sample (see below).
    /// Grid: (ceil(V / BR),).
    #[cutile::entry(print_ir = false)]
    unsafe fn markov_logits_argmax<const BR: i32>(
        part_v: &Tensor<f32, { [-1, -1] }>,
        part_i: &Tensor<i32, { [-1, -1] }>,
        part_c: &Tensor<f32, { [-1, -1] }>,
        wf: &Tensor<f16, { [-1, -1] }>,
        wq: &Tensor<i8, { [-1, -1] }>,
        wqs: &Tensor<f32, { [-1] }>,
        q8: i32,
        latent: &Tensor<f32, { [-1, -1] }>,
        base: &Tensor<f32, { [-1, -1] }>,
        bf: &Tensor<f32, { [-1] }>,
        ids: &Tensor<u32, { [-1] }>,
        spec: &Tensor<i32, { [-1] }>,
        samp: &Tensor<i32, { [-1] }>,
        step: i32,
        vocab: i32,
        cap: f32,
        gumbel: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = pid.0;
        let mut mx: Tile<f32, { [1] }> = constant(-3.0e38f32, const_shape![1]);
        let mut ix: Tile<i32, { [1] }> = constant(0i32, const_shape![1]);
        // Confidence partials (`markov_conf`): the block's second-best score,
        // max and sum of exp of the tempered capped logits `z`, and `z` at
        // the block's best score. Forced drafts: probability 1.
        let mut c_sec: Tile<f32, { [1] }> = constant(-3.0e38f32, const_shape![1]);
        let mut c_zmax: Tile<f32, { [1] }> = constant(-3.0e38f32, const_shape![1]);
        let mut c_zsum: Tile<f32, { [1] }> = constant(1.0f32, const_shape![1]);
        let mut c_zsel: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        // Draft `step + 1` is forced (an n-gram token already in `ids`):
        // block 0 reports it as the maximum and the rest report nothing.
        let forced_n: i32 = load_i32_at(spec, 4i32);
        if step + 1i32 <= forced_n {
            let tok: i32 = load_u32_as_i32(ids, step + 1i32);
            ix = broadcast_scalar(tok, const_shape![1]);
            if b == 0i32 {
                mx = constant(3.0e38f32, const_shape![1]);
                c_zmax = constant(0.0f32, const_shape![1]);
            }
        } else {
            let lat: Tile<f32, { [1, 256] }> = latent.partition(const_shape![1, 256]).load([0i32, 0i32]);
            let mut dot: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
            if q8 != 0i32 {
                let w8: Tile<i8, { [BR, 256] }> = wq.partition(const_shape![BR, 256]).load([b, 0i32]);
                let w: Tile<f32, { [BR, 256] }> = convert_tile(w8);
                let sc: Tile<f32, { [BR] }> = wqs.partition(const_shape![BR]).load([b]);
                let d0: Tile<f32, { [BR] }> = reduce_sum(w * lat.broadcast(const_shape![BR, 256]), 1i32);
                dot = d0 * sc;
            } else {
                let w16: Tile<f16, { [BR, 256] }> = wf.partition(const_shape![BR, 256]).load([b, 0i32]);
                let w: Tile<f32, { [BR, 256] }> = convert_tile(w16);
                dot = reduce_sum(w * lat.broadcast(const_shape![BR, 256]), 1i32);
            }
            // Row 0 of `base` is the anchor; the mask rows' base logits start at 1.
            let bs: Tile<f32, { [1, BR] }> = base.partition(const_shape![1, BR]).load([step + 1i32, b]);
            let bv: Tile<f32, { [BR] }> = bf.partition(const_shape![BR]).load([b]);
            let mut x: Tile<f32, { [BR] }> = dot + bs.reshape(const_shape![BR]) + bv;
            let lane: Tile<i32, { [BR] }> = iota(const_shape![BR]);
            let base_t: Tile<i32, { [BR] }> = broadcast_scalar(b * BR, const_shape![BR]);
            let idx: Tile<i32, { [BR] }> = base_t + lane;
            // Tempered capped logits for the confidence (T = 1 when greedy).
            let inv_t0: f32 = load_inv_temp(samp);
            let tz: f32 = if inv_t0 > 0.0f32 { inv_t0 } else { 1.0f32 };
            let inv_cap0: Tile<f32, { [BR] }> = broadcast_scalar(1.0f32 / cap, const_shape![BR]);
            let capt: Tile<f32, { [BR] }> = broadcast_scalar(cap * tz, const_shape![BR]);
            let zc: Tile<f32, { [BR] }> = tanh(x * inv_cap0) * capt;
            // Gumbel drafting at T > 0: sample the draft from its own
            // softmax(softcap(x) / T) with the noise the target's verify row
            // uses for the same position (anchor `p`: this step's token sits
            // at `p + step + 1`, sampled when `p + step` is fed). Shared
            // noise couples draft and target samples: they agree with
            // probability >= (1 - TV) / (1 + TV), against p(argmax q) for
            // an argmax draft. The output distribution doesn't depend on it.
            let inv_t: f32 = load_inv_temp(samp);
            if gumbel != 0i32 && inv_t > 0.0f32 {
                let seed: i32 = load_i32_at(samp, 1i32);
                let p: i32 = load_i32_at(spec, 2i32) + step;
                let inv_cap: Tile<f32, { [BR] }> = broadcast_scalar(1.0f32 / cap, const_shape![BR]);
                let capb: Tile<f32, { [BR] }> = broadcast_scalar(cap, const_shape![BR]);
                let z: Tile<f32, { [BR] }> = tanh(x * inv_cap) * capb;
                x = gumbel_score::<BR>(z, idx, p, seed, inv_t);
            }
            let v_t: Tile<i32, { [BR] }> = broadcast_scalar(vocab, const_shape![BR]);
            let ok: Tile<bool, { [BR] }> = lt_tile(idx, v_t);
            let neg: Tile<f32, { [BR] }> = constant(-3.0e38f32, const_shape![BR]);
            let x: Tile<f32, { [BR] }> = select(ok, x, neg);
            let mx1: Tile<f32, { [1] }> = reduce_max(x, 0i32);
            let mx_s: f32 = tile_to_scalar(mx1.reshape(const_shape![]));
            mx = broadcast_scalar(mx_s, const_shape![1]);
            let mxb: Tile<f32, { [BR] }> = broadcast_scalar(mx_s, const_shape![BR]);
            let big: Tile<i32, { [BR] }> = constant(2147483647i32, const_shape![BR]);
            let cand: Tile<i32, { [BR] }> = select(eq_tile(x, mxb), idx, big);
            let ix1: Tile<i32, { [1] }> = reduce_min(cand, 0i32);
            let ix_s: i32 = tile_to_scalar(ix1.reshape(const_shape![]));
            ix = broadcast_scalar(ix_s, const_shape![1]);
            let ixb: Tile<i32, { [BR] }> = broadcast_scalar(ix_s, const_shape![BR]);
            let at: Tile<bool, { [BR] }> = eq_tile(idx, ixb);
            let xs: Tile<f32, { [BR] }> = select(at, neg, x);
            let sec1: Tile<f32, { [1] }> = reduce_max(xs, 0i32);
            let sec_s: f32 = tile_to_scalar(sec1.reshape(const_shape![]));
            c_sec = broadcast_scalar(sec_s, const_shape![1]);
            let zv: Tile<f32, { [BR] }> = select(ok, zc, neg);
            let zm1: Tile<f32, { [1] }> = reduce_max(zv, 0i32);
            let zm_s: f32 = tile_to_scalar(zm1.reshape(const_shape![]));
            c_zmax = broadcast_scalar(zm_s, const_shape![1]);
            let zmb: Tile<f32, { [BR] }> = broadcast_scalar(zm_s, const_shape![BR]);
            let ez: Tile<f32, { [BR] }> = exp(zv - zmb);
            let zsum1: Tile<f32, { [1] }> = reduce_sum(ez, 0i32);
            let zsum_s: f32 = tile_to_scalar(zsum1.reshape(const_shape![]));
            c_zsum = broadcast_scalar(zsum_s, const_shape![1]);
            let zs: Tile<f32, { [BR] }> = select(at, zv, neg);
            let zsel1: Tile<f32, { [1] }> = reduce_max(zs, 0i32);
            let zsel_s: f32 = tile_to_scalar(zsel1.reshape(const_shape![]));
            c_zsel = broadcast_scalar(zsel_s, const_shape![1]);
        }
        let mut vp = unsafe { part_v.partition_full_mut(const_shape![1, 1]) };
        let mut ip = unsafe { part_i.partition_full_mut(const_shape![1, 1]) };
        vp.store(mx.reshape(const_shape![1, 1]), [0i32, b]);
        ip.store(ix.reshape(const_shape![1, 1]), [0i32, b]);
        let mut cp = unsafe { part_c.partition_full_mut(const_shape![1, 1]) };
        cp.store(c_sec.reshape(const_shape![1, 1]), [0i32, b]);
        cp.store(c_zmax.reshape(const_shape![1, 1]), [1i32, b]);
        cp.store(c_zsum.reshape(const_shape![1, 1]), [2i32, b]);
        cp.store(c_zsel.reshape(const_shape![1, 1]), [3i32, b]);
    }

    /// The confidence of draft `step + 1` from `markov_logits_argmax`'s
    /// partials: `conf[step]` = the draft's probability under the draft
    /// head's own softmax (at the sampling temperature, T = 1 when greedy),
    /// `conf[8 + step]` = its score margin over the runner-up (logits when
    /// greedy, Gumbel scores when sampling). Grid: (1,).
    #[cutile::entry(print_ir = false)]
    unsafe fn markov_conf<const NP: i32>(
        conf: &Tensor<f32, { [-1] }>,
        part_v: &Tensor<f32, { [-1, -1] }>,
        part_c: &Tensor<f32, { [-1, -1] }>,
        nb: i32,
        step: i32,
    ) {
        // One shot over all `nb <= NP` partials (no chunk loop).
        let bi: Tile<i32, { [NP] }> = iota(const_shape![NP]);
        let nb_t: Tile<i32, { [NP] }> = broadcast_scalar(nb, const_shape![NP]);
        let ok: Tile<bool, { [NP] }> = lt_tile(bi, nb_t);
        let neg: Tile<f32, { [NP] }> = constant(-3.0e38f32, const_shape![NP]);
        let big: Tile<i32, { [NP] }> = constant(2147483647i32, const_shape![NP]);
        let zero: Tile<f32, { [NP] }> = constant(0.0f32, const_shape![NP]);
        let v: Tile<f32, { [1, NP] }> = part_v.partition(const_shape![1, NP]).load([0i32, 0i32]);
        let v: Tile<f32, { [NP] }> = select(ok, v.reshape(const_shape![NP]), neg);
        let cpp = part_c.partition(const_shape![1, NP]);
        let z: Tile<f32, { [1, NP] }> = cpp.load([1i32, 0i32]);
        let z: Tile<f32, { [NP] }> = select(ok, z.reshape(const_shape![NP]), neg);
        let sm: Tile<f32, { [1, NP] }> = cpp.load([2i32, 0i32]);
        let sm: Tile<f32, { [NP] }> = select(ok, sm.reshape(const_shape![NP]), zero);
        let mx1: Tile<f32, { [1] }> = reduce_max(v, 0i32);
        let best: f32 = tile_to_scalar(mx1.reshape(const_shape![]));
        let bestb: Tile<f32, { [NP] }> = broadcast_scalar(best, const_shape![NP]);
        let cand: Tile<i32, { [NP] }> = select(eq_tile(v, bestb), bi, big);
        let cb1: Tile<i32, { [1] }> = reduce_min(cand, 0i32);
        let best_b: i32 = tile_to_scalar(cb1.reshape(const_shape![]));
        let bb: Tile<i32, { [NP] }> = broadcast_scalar(best_b, const_shape![NP]);
        let vo: Tile<f32, { [NP] }> = select(eq_tile(bi, bb), neg, v);
        let mo1: Tile<f32, { [1] }> = reduce_max(vo, 0i32);
        let other: f32 = tile_to_scalar(mo1.reshape(const_shape![]));
        let zm1: Tile<f32, { [1] }> = reduce_max(z, 0i32);
        let zm: f32 = tile_to_scalar(zm1.reshape(const_shape![]));
        let zmb: Tile<f32, { [NP] }> = broadcast_scalar(zm, const_shape![NP]);
        let e: Tile<f32, { [NP] }> = sm * exp(z - zmb);
        let es1: Tile<f32, { [1] }> = reduce_sum(e, 0i32);
        let ssum: f32 = tile_to_scalar(es1.reshape(const_shape![]));
        let c1 = part_c.partition(const_shape![1, 1]);
        let sec_t: Tile<f32, { [1, 1] }> = c1.load([0i32, best_b]);
        let sel_t: Tile<f32, { [1, 1] }> = c1.load([3i32, best_b]);
        let sec: f32 = tile_to_scalar(sec_t.reshape(const_shape![]));
        let zsel: f32 = tile_to_scalar(sel_t.reshape(const_shape![]));
        let top2: f32 = if sec > other { sec } else { other };
        let margin: f32 = best - top2;
        let q_t: Tile<f32, { [] }> = exp(scalar_to_tile(zsel - zm));
        let qe: f32 = tile_to_scalar(q_t);
        let q: f32 = qe / ssum;
        let mut op = unsafe { conf.partition_full_mut(const_shape![1]) };
        op.store(scalar_to_tile(q).reshape(const_shape![1]), [step]);
        op.store(scalar_to_tile(margin).reshape(const_shape![1]), [8i32 + step]);
    }

    /// f32 -> f16 rows (nearest even, like `f16::from_f32`) of the folded
    /// Markov head, and each row block's max |x| (rows past `m` count as 0)
    /// for the f16 overflow check. `x` and `out` are `[m, N]`, `amax` holds
    /// one value per block. Grid: (ceil(m / BR),).
    #[cutile::entry(print_ir = false)]
    unsafe fn f32_to_f16_amax<const BR: i32, const N: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        amax: &Tensor<f32, { [-1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        m: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let v: Tile<f32, { [BR, N] }> = x.partition(const_shape![BR, N]).load([pid.0, 0i32]);
        let lane: Tile<i32, { [BR] }> = iota(const_shape![BR]);
        let row: Tile<i32, { [BR] }> = lane + broadcast_scalar(pid.0 * BR, const_shape![BR]);
        let valid: Tile<bool, { [BR] }> = lt_tile(row, broadcast_scalar(m, const_shape![BR]));
        let row_max: Tile<f32, { [BR] }> = reduce_max(absf(v), 1i32);
        let zero: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        let blk_max: Tile<f32, { [1] }> = reduce_max(select(valid, row_max, zero), 0i32);
        let y: Tile<f16, { [BR, N] }> = convert_tile(v);
        let mut op = unsafe { out.partition_full_mut(const_shape![BR, N]) };
        op.store(y, [pid.0, 0i32]);
        let mut ap = unsafe { amax.partition_full_mut(const_shape![1]) };
        let blk_s: f32 = tile_to_scalar(blk_max.reshape(const_shape![]));
        let blk_t: Tile<f32, { [] }> = scalar_to_tile(blk_s);
        ap.store(blk_t.reshape(const_shape![1]), [pid.0]);
    }

    /// Rows of the folded Markov head `wf` (`[m, N]` f16) to int8 codes
    /// with an f32 scale per row: `s = amax / 127`, codes `round(x / s)`
    /// (half away from zero). The int8 head (half the bytes) stays in L2
    /// across a draft's Markov steps. Grid: (ceil(m / BR),).
    #[cutile::entry(print_ir = false)]
    unsafe fn rows_to_q8<const BR: i32, const N: i32>(
        q: &Tensor<i8, { [-1, -1] }>,
        sc: &Tensor<f32, { [-1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let v16: Tile<f16, { [BR, N] }> = x.partition(const_shape![BR, N]).load([pid.0, 0i32]);
        let v: Tile<f32, { [BR, N] }> = convert_tile(v16);
        let row_max: Tile<f32, { [BR] }> = reduce_max(absf(v), 1i32);
        let c127: Tile<f32, { [BR] }> = constant(127.0f32, const_shape![BR]);
        let zero: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        let one: Tile<f32, { [BR] }> = constant(1.0f32, const_shape![BR]);
        let d: Tile<f32, { [BR] }> = row_max / c127;
        let d_safe: Tile<f32, { [BR] }> = select(gt_tile(d, zero), d, one);
        let db: Tile<f32, { [BR, N] }> = d_safe.reshape(const_shape![BR, 1]).broadcast(const_shape![BR, N]);
        let ax: Tile<f32, { [BR, N] }> = absf(v) / db;
        let half: Tile<f32, { [BR, N] }> = constant(0.5f32, const_shape![BR, N]);
        let max127: Tile<f32, { [BR, N] }> = constant(127.0f32, const_shape![BR, N]);
        let r: Tile<f32, { [BR, N] }> = min_tile(ax + half, max127);
        let ti: Tile<i32, { [BR, N] }> = ftoi(r, rounding::NearestIntToZero);
        let rf: Tile<f32, { [BR, N] }> = itof(ti, rounding::NearestEven);
        let z3: Tile<f32, { [BR, N] }> = constant(0.0f32, const_shape![BR, N]);
        let rs: Tile<f32, { [BR, N] }> = select(lt_tile(v, z3), z3 - rf, rf);
        let codes: Tile<i8, { [BR, N] }> = ftoi(rs, rounding::NearestIntToZero);
        let mut qp = unsafe { q.partition_full_mut(const_shape![BR, N]) };
        qp.store(codes, [pid.0, 0i32]);
        let mut sp = unsafe { sc.partition_full_mut(const_shape![BR]) };
        sp.store(d, [pid.0]);
    }
}

pub use dspark_kernels::*;
