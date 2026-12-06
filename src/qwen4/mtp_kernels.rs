//! cuTile kernels of the MTP draft layer (`mtp.rs`, agent M1, Phase S):
//! the NVFP4-at-load expert quantizer, the MTP input fusion (embedding /
//! hidden RMS norms, `eh` broadcast add), the draft argmax, the draft-step
//! `StepParams` derivation, the Q8_0 expert GEMVs of the fallback format
//! and the hot-vocabulary row gather. No PDL attribute on any of them (a PDL
//! kernel after one of these waits for its completion as usual).
#![allow(clippy::too_many_arguments)]
#![allow(unused_assignments)]

#[cutile::module]
pub mod qwen4_mtp_kernels {
    use cutile::core::*;

    /// Word `i` of a `StepParams` buffer.
    fn sp_get(sp: &Tensor<i32, { [-1] }>, i: i32) -> i32 {
        let v: Tile<i32, { [1] }> = sp.partition(const_shape![1]).load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    /// Per-projection global scale of the NVFP4 quantizer: `gs[p] =
    /// max|x[p]| / 2688` (= amax / (6 · 448), IEEE division) over the `R`
    /// rows of projection `p` (`x` `[P * R, K]` bf16, `R = row_tiles · BR`).
    /// Grid: (P,).
    #[cutile::entry(print_ir = false)]
    unsafe fn nvfp4_amax<const BR: i32, const K: i32>(
        gs: &Tensor<f32, { [-1] }>,
        x: &Tensor<bf16, { [-1, -1] }>,
        row_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let p: i32 = pid.0;
        let xp = x.partition(const_shape![BR, K]);
        let mut amax: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for rt in 0i32..row_tiles {
            let v: Tile<bf16, { [BR, K] }> = xp.load([p * row_tiles + rt, 0i32]);
            let f: Tile<f32, { [BR, K] }> = convert_tile(v);
            let m1: Tile<f32, { [BR] }> = reduce_max(absf(f), 1i32);
            let m0: Tile<f32, { [1] }> = reduce_max(m1.reshape(const_shape![1, BR]), 1i32);
            amax = max_tile(amax, m0);
        }
        let k: Tile<f32, { [1] }> = constant(2688.0f32, const_shape![1]);
        let g: Tile<f32, { [1] }> = amax / k;
        let mut op = unsafe { gs.partition_full_mut(const_shape![1]) };
        op.store(g, [p]);
    }

    /// NVFP4 rounding of `BR` rows of projection `p` (ModelOpt's weight
    /// quantizer, the reference's `nvfp4_quantize_weight`): per 16 values
    /// `s = e4m3(amax16 / (6 · gs))` (0 → 1), `code = e2m1 RNE(x / (s · gs))`
    /// with the reference's midpoint rule, saturating at 6, sign from the
    /// sign bit. Output rows: projection `p` → output row block `p / H`,
    /// column half `p % H` of `w` `[P / H * R, H * KP]` (packed, low nibble =
    /// even element) and `s` `[P / H * R, H * KS]` (`H = 2`: the gate|up pair
    /// of one expert interleaved row by row; `H = 1`: plain). Grid:
    /// (row_tiles, P).
    #[cutile::entry(print_ir = false)]
    unsafe fn nvfp4_quant<const BR: i32, const K: i32, const KP: i32, const KS: i32, const N16: i32, const H: i32>(
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        x: &Tensor<bf16, { [-1, -1] }>,
        gs: &Tensor<f32, { [-1] }>,
        row_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let rb: i32 = pid.0;
        let p: i32 = pid.1;
        let gt: Tile<f32, { [1] }> = gs.partition(const_shape![1]).load([p]);
        let g: f32 = tile_to_scalar(gt.reshape(const_shape![]));
        let v16: Tile<bf16, { [BR, K] }> = x.partition(const_shape![BR, K]).load([p * row_tiles + rb, 0i32]);
        let vf: Tile<f32, { [BR, K] }> = convert_tile(v16);
        let v: Tile<f32, { [N16, 16] }> = vf.reshape(const_shape![N16, 16]);
        let a16: Tile<f32, { [N16] }> = reduce_max(absf(v), 1i32);
        let gb: Tile<f32, { [N16] }> = broadcast_scalar(g, const_shape![N16]);
        let six: Tile<f32, { [N16] }> = constant(6.0f32, const_shape![N16]);
        let ratio: Tile<f32, { [N16] }> = a16 / (gb * six);
        let s8: Tile<f8e4m3fn, { [N16] }> = convert_tile(ratio);
        let sf: Tile<f32, { [N16] }> = convert_tile(s8);
        let zero1: Tile<f32, { [N16] }> = constant(0.0f32, const_shape![N16]);
        let one1: Tile<f32, { [N16] }> = constant(1.0f32, const_shape![N16]);
        let sf: Tile<f32, { [N16] }> = select(eq_tile(sf, zero1), one1, sf);
        let s8: Tile<f8e4m3fn, { [N16] }> = convert_tile(sf);
        let den: Tile<f32, { [N16] }> = sf * gb;
        let den2: Tile<f32, { [N16, 16] }> = den.reshape(const_shape![N16, 1]).broadcast(const_shape![N16, 16]);
        let q: Tile<f32, { [N16, 16] }> = v / den2;
        let a: Tile<f32, { [N16, 16] }> = absf(q);
        let mut mag: Tile<f32, { [N16, 16] }> = constant(0.0f32, const_shape![N16, 16]);
        let t0: Tile<f32, { [N16, 16] }> = constant(0.25f32, const_shape![N16, 16]);
        let v0: Tile<f32, { [N16, 16] }> = constant(0.5f32, const_shape![N16, 16]);
        mag = select(gt_tile(a, t0), v0, mag);
        let t1: Tile<f32, { [N16, 16] }> = constant(0.75f32, const_shape![N16, 16]);
        let v1: Tile<f32, { [N16, 16] }> = constant(1.0f32, const_shape![N16, 16]);
        mag = select(ge_tile(a, t1), v1, mag);
        let t2: Tile<f32, { [N16, 16] }> = constant(1.25f32, const_shape![N16, 16]);
        let v2: Tile<f32, { [N16, 16] }> = constant(1.5f32, const_shape![N16, 16]);
        mag = select(gt_tile(a, t2), v2, mag);
        let t3: Tile<f32, { [N16, 16] }> = constant(1.75f32, const_shape![N16, 16]);
        let v3: Tile<f32, { [N16, 16] }> = constant(2.0f32, const_shape![N16, 16]);
        mag = select(ge_tile(a, t3), v3, mag);
        let t4: Tile<f32, { [N16, 16] }> = constant(2.5f32, const_shape![N16, 16]);
        let v4: Tile<f32, { [N16, 16] }> = constant(3.0f32, const_shape![N16, 16]);
        mag = select(gt_tile(a, t4), v4, mag);
        let t5: Tile<f32, { [N16, 16] }> = constant(3.5f32, const_shape![N16, 16]);
        let v5: Tile<f32, { [N16, 16] }> = constant(4.0f32, const_shape![N16, 16]);
        mag = select(ge_tile(a, t5), v5, mag);
        let t6: Tile<f32, { [N16, 16] }> = constant(5.0f32, const_shape![N16, 16]);
        let v6: Tile<f32, { [N16, 16] }> = constant(6.0f32, const_shape![N16, 16]);
        mag = select(gt_tile(a, t6), v6, mag);
        let bits: Tile<i32, { [N16, 16] }> = bitcast(q);
        let izero: Tile<i32, { [N16, 16] }> = constant(0i32, const_shape![N16, 16]);
        let neg: Tile<bool, { [N16, 16] }> = lt_tile(bits, izero);
        let mone: Tile<f32, { [N16, 16] }> = constant(-1.0f32, const_shape![N16, 16]);
        let signed: Tile<f32, { [N16, 16] }> = select(neg, mag * mone, mag);
        let code: Tile<f4e2m1fn, { [N16, 16] }> = convert_tile(signed);
        let code: Tile<f4e2m1fn, { [BR, K] }> = code.reshape(const_shape![BR, K]);
        let packed: Tile<f4e2m1fnx2, { [BR, KP] }> = code.pack(const_shape![BR, KP]);
        let sc: Tile<f8e4m3fn, { [BR, KS] }> = s8.reshape(const_shape![BR, KS]);
        let orow: i32 = (p / H) * row_tiles + rb;
        let half: i32 = p - (p / H) * H;
        let mut wp = unsafe { w.partition_full_mut(const_shape![BR, KP]) };
        wp.store(packed, [orow, half]);
        let mut sp = unsafe { s.partition_full_mut(const_shape![BR, KS]) };
        sp.store(sc, [orow, half]);
    }

    /// `out[r] = f16(rms(e) · w)` with `e = table[ids[r]]` (f16 `[V, 2048]`,
    /// f32 math), `w` `[2048]` with `+1` folded. Grid: (n,).
    #[cutile::entry(print_ir = false)]
    unsafe fn mtp_norm_e(
        out: &Tensor<f16, { [-1, -1] }>,
        ids: &Tensor<i32, { [-1] }>,
        table: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<f32, { [-1] }>,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let id_t: Tile<i32, { [1] }> = ids.partition(const_shape![1]).load([r]);
        let tok: i32 = tile_to_scalar(id_t.reshape(const_shape![]));
        let v16: Tile<f16, { [1, 2048] }> = table.partition(const_shape![1, 2048]).load([tok, 0i32]);
        let xv: Tile<f32, { [1, 2048] }> = convert_tile(v16);
        let ss: Tile<f32, { [1] }> = reduce_sum(xv * xv, 1i32);
        let ss_s: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let ms: f32 = ss_s * 0.00048828125f32 + eps;
        let inv_t: Tile<f32, { [] }> = rsqrt(scalar_to_tile(ms), ftz::Disabled);
        let inv: f32 = tile_to_scalar(inv_t);
        let wv: Tile<f32, { [2048] }> = w.partition(const_shape![2048]).load([0i32]);
        let y: Tile<f32, { [1, 2048] }> = xv * inv.broadcast(const_shape![1, 2048]) * wv.reshape(const_shape![1, 2048]);
        let y16: Tile<f16, { [1, 2048] }> = convert_tile(y);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 2048]) };
        op.store(y16, [r, 0i32]);
    }

    /// `out[r] = f16(rms(x[r]) · w)` over the whole 8192-wide residual row
    /// (one RMS, not per stream; `w` `[8192]`, `+1` folded). Grid: (n,).
    #[cutile::entry(print_ir = false)]
    unsafe fn mtp_norm_h(out: &Tensor<f16, { [-1, -1] }>, x: &Tensor<f32, { [-1, -1] }>, w: &Tensor<f32, { [-1] }>, eps: f32) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let xv: Tile<f32, { [1, 8192] }> = x.partition(const_shape![1, 8192]).load([r, 0i32]);
        let ss: Tile<f32, { [1] }> = reduce_sum(xv * xv, 1i32);
        let ss_s: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let ms: f32 = ss_s * 0.0001220703125f32 + eps;
        let inv_t: Tile<f32, { [] }> = rsqrt(scalar_to_tile(ms), ftz::Disabled);
        let inv: f32 = tile_to_scalar(inv_t);
        let wv: Tile<f32, { [8192] }> = w.partition(const_shape![8192]).load([0i32]);
        let y: Tile<f32, { [1, 8192] }> = xv * inv.broadcast(const_shape![1, 8192]) * wv.reshape(const_shape![1, 8192]);
        let y16: Tile<f16, { [1, 8192] }> = convert_tile(y);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 8192]) };
        op.store(y16, [r, 0i32]);
    }

    /// `out[r, s·2048 + c] = g[r, s·2048 + c] + eh[r, c]` for the 4 streams
    /// (`fc_hidden` per stream plus `fc_embedding` broadcast). Grid: (n,
    /// 2048 / CH); `nc = 2048 / CH`.
    #[cutile::entry(print_ir = false)]
    unsafe fn mtp_add_eh<const CH: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        g: &Tensor<f32, { [-1, -1] }>,
        eh: &Tensor<f32, { [-1, -1] }>,
        nc: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let c: i32 = pid.1;
        let e: Tile<f32, { [1, CH] }> = eh.partition(const_shape![1, CH]).load([r, c]);
        let gp = g.partition(const_shape![1, CH]);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, CH]) };
        for s in 0i32..4i32 {
            let v: Tile<f32, { [1, CH] }> = gp.load([r, s * nc + c]);
            op.store(v + e, [r, s * nc + c]);
        }
    }

    /// First argmax stage over BS-wide blocks of `logits` (`n` valid):
    /// block max, its lowest index, and `Σ exp(x − max)`. Grid: (blocks,).
    #[cutile::entry(print_ir = false)]
    unsafe fn mtp_argmax_cands<const BS: i32>(
        cand_v: &Tensor<f32, { [-1] }>,
        cand_i: &Tensor<i32, { [-1] }>,
        cand_s: &Tensor<f32, { [-1] }>,
        logits: &Tensor<f32, { [-1] }>,
        n: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = pid.0;
        let x: Tile<f32, { [BS] }> = logits.partition(const_shape![BS]).load([b]);
        let lane: Tile<i32, { [BS] }> = iota(const_shape![BS]);
        let idx: Tile<i32, { [BS] }> = lane + broadcast_scalar(b * BS, const_shape![BS]);
        let valid: Tile<bool, { [BS] }> = lt_tile(idx, broadcast_scalar(n, const_shape![BS]));
        let neg: Tile<f32, { [BS] }> = constant(-3.0e38f32, const_shape![BS]);
        let xv: Tile<f32, { [BS] }> = select(valid, x, neg);
        let mx: Tile<f32, { [1] }> = reduce_max((xv).reshape(const_shape![1, BS]), 1i32);
        let mx_s: f32 = tile_to_scalar(mx.reshape(const_shape![]));
        let mxb: Tile<f32, { [BS] }> = broadcast_scalar(mx_s, const_shape![BS]);
        let big: Tile<i32, { [BS] }> = constant(2147483647i32, const_shape![BS]);
        let cand: Tile<i32, { [BS] }> = select(eq_tile(xv, mxb), idx, big);
        let ix: Tile<i32, { [1] }> = reduce_min((cand).reshape(const_shape![1, BS]), 1i32);
        let zero: Tile<f32, { [BS] }> = constant(0.0f32, const_shape![BS]);
        let e: Tile<f32, { [BS] }> = select(valid, exp(xv - mxb), zero);
        let sm: Tile<f32, { [1] }> = reduce_sum((e).reshape(const_shape![1, BS]), 1i32);
        let mut vp = unsafe { cand_v.partition_full_mut(const_shape![1]) };
        vp.store(mx, [b]);
        let mut ip = unsafe { cand_i.partition_full_mut(const_shape![1]) };
        ip.store(ix, [b]);
        let mut sp = unsafe { cand_s.partition_full_mut(const_shape![1]) };
        sp.store(sm, [b]);
    }

    /// Second argmax stage (one CTA): the best of `nb` block candidates
    /// (lowest index on ties), mapped through `map` when `use_map == 1`
    /// (hot-vocabulary head), into `ids[slot]` and `host[slot]`; its
    /// probability `1 / Σ_b s_b·exp(v_b − max)` into `conf[slot]` and the
    /// f32 bits into `host[8 + slot]`.
    #[cutile::entry(print_ir = false)]
    unsafe fn mtp_argmax_final<const NBP: i32>(
        ids: &Tensor<i32, { [-1] }>,
        conf: &Tensor<f32, { [-1] }>,
        host: &Tensor<i32, { [-1] }>,
        map: &Tensor<i32, { [-1] }>,
        cand_v: &Tensor<f32, { [-1] }>,
        cand_i: &Tensor<i32, { [-1] }>,
        cand_s: &Tensor<f32, { [-1] }>,
        nb: i32,
        slot: i32,
        use_map: i32,
    ) {
        let v: Tile<f32, { [NBP] }> = cand_v.partition(const_shape![NBP]).load([0i32]);
        let ci: Tile<i32, { [NBP] }> = cand_i.partition(const_shape![NBP]).load([0i32]);
        let cs: Tile<f32, { [NBP] }> = cand_s.partition(const_shape![NBP]).load([0i32]);
        let lane: Tile<i32, { [NBP] }> = iota(const_shape![NBP]);
        let valid: Tile<bool, { [NBP] }> = lt_tile(lane, broadcast_scalar(nb, const_shape![NBP]));
        let neg: Tile<f32, { [NBP] }> = constant(-3.0e38f32, const_shape![NBP]);
        let zero: Tile<f32, { [NBP] }> = constant(0.0f32, const_shape![NBP]);
        let v: Tile<f32, { [NBP] }> = select(valid, v, neg);
        let cs: Tile<f32, { [NBP] }> = select(valid, cs, zero);
        let mx: Tile<f32, { [1] }> = reduce_max((v).reshape(const_shape![1, NBP]), 1i32);
        let mx_s: f32 = tile_to_scalar(mx.reshape(const_shape![]));
        let mxb: Tile<f32, { [NBP] }> = broadcast_scalar(mx_s, const_shape![NBP]);
        let big: Tile<i32, { [NBP] }> = constant(2147483647i32, const_shape![NBP]);
        let cand: Tile<i32, { [NBP] }> = select(eq_tile(v, mxb), ci, big);
        let ix: Tile<i32, { [1] }> = reduce_min((cand).reshape(const_shape![1, NBP]), 1i32);
        let mut tok: i32 = tile_to_scalar(ix.reshape(const_shape![]));
        let ev: Tile<f32, { [NBP] }> = cs * exp(v - mxb);
        let tot: Tile<f32, { [1] }> = reduce_sum(ev.reshape(const_shape![1, NBP]), 1i32);
        let one: Tile<f32, { [1] }> = constant(1.0f32, const_shape![1]);
        let p: Tile<f32, { [1] }> = one / tot;
        if use_map == 1i32 {
            let mt: Tile<i32, { [1] }> = map.partition(const_shape![1]).load([tok]);
            tok = tile_to_scalar(mt.reshape(const_shape![]));
        }
        let t1: Tile<i32, { [1] }> = scalar_to_tile(tok).reshape(const_shape![1]);
        let mut op = unsafe { ids.partition_full_mut(const_shape![1]) };
        op.store(t1, [slot]);
        let mut hp = unsafe { host.partition_full_mut(const_shape![1]) };
        hp.store(t1, [slot]);
        let pb: Tile<i32, { [1] }> = bitcast(p);
        hp.store(pb, [8i32 + slot]);
        let mut cp = unsafe { conf.partition_full_mut(const_shape![1]) };
        cp.store(p, [slot]);
    }

    /// Draft-step `StepParams` from the extend rows' (row 0 of `sp`
    /// `[4, 32]`, `count = p + 1` after the last extend row p): row k − 1
    /// (k = 2, 3) = one row at `p + k − 1`; row 3 = one row at `p` (index
    /// share: the attended set of row p). Other words copied. One CTA.
    #[cutile::entry(print_ir = false)]
    unsafe fn mtp_draft_sp(sp: &Tensor<i32, { [-1] }>) {
        let w: Tile<i32, { [32] }> = sp.partition(const_shape![32]).load([0i32]);
        let count: i32 = sp_get(sp, 2i32);
        let lane: Tile<i32, { [32] }> = iota(const_shape![32]);
        let k0: Tile<i32, { [32] }> = constant(0i32, const_shape![32]);
        let c0: Tile<bool, { [32] }> = eq_tile(lane, k0);
        let k1: Tile<i32, { [32] }> = constant(1i32, const_shape![32]);
        let c1: Tile<bool, { [32] }> = eq_tile(lane, k1);
        let k2: Tile<i32, { [32] }> = constant(2i32, const_shape![32]);
        let c2: Tile<bool, { [32] }> = eq_tile(lane, k2);
        let k9: Tile<i32, { [32] }> = constant(9i32, const_shape![32]);
        let c9: Tile<bool, { [32] }> = eq_tile(lane, k9);
        let one: Tile<i32, { [32] }> = constant(1i32, const_shape![32]);
        let m1: Tile<i32, { [32] }> = constant(-1i32, const_shape![32]);
        let mut op = unsafe { sp.partition_full_mut(const_shape![32]) };
        for r in 1i32..4i32 {
            let mut pos: i32 = count + r - 1i32;
            if r == 3i32 {
                pos = count - 1i32;
            }
            let x: Tile<i32, { [32] }> = select(c0, broadcast_scalar(pos, const_shape![32]), w);
            let x: Tile<i32, { [32] }> = select(c1, one, x);
            let x: Tile<i32, { [32] }> = select(c2, broadcast_scalar(pos + 1i32, const_shape![32]), x);
            let x: Tile<i32, { [32] }> = select(c9, m1, x);
            op.store(x, [r]);
        }
    }

    /// Q8_0 routed-expert up GEMV + SwiGLU (fallback format): assignment
    /// `a = 8t + k` of expert `e = idx[a]`, gate rows `e·1024 + j`, up rows
    /// `e·1024 + 512 + j` (`w` `[E·1024, 2048]` as stored), `act[a, j] =
    /// f16(silu(g) · u)`. Grid: (8T, 512 / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn mtp_q8_up<const BR: i32, const BK: i32, const BKB: i32, const LAT: i32>(
        act: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        idx: &Tensor<i32, { [-1] }>,
        wq: &Tensor<i8, { [-1, -1] }>,
        ws: &Tensor<f16, { [-1, -1] }>,
        half_tiles: i32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let a: i32 = pid.0;
        let t: i32 = a / 8i32;
        let et: Tile<i32, { [1] }> = idx.partition(const_shape![1]).load([a]);
        let e: i32 = tile_to_scalar(et.reshape(const_shape![]));
        let rg: i32 = e * 2i32 * half_tiles + pid.1;
        let ru: i32 = rg + half_tiles;
        let wp = wq.partition(const_shape![BR, BK]);
        let sp = ws.partition(const_shape![BR, BKB]);
        let xp = x.partition(const_shape![1, BK]);
        let mut ag: Tile<f32, { [BR, BKB] }> = constant(0.0f32, const_shape![BR, BKB]);
        let mut au: Tile<f32, { [BR, BKB] }> = constant(0.0f32, const_shape![BR, BKB]);
        for kk in 0i32..k_tiles {
            let x16: Tile<f16, { [1, BK] }> = xp.load([t, kk]);
            let xv: Tile<f32, { [1, BK] }> = convert_tile(x16);
            let xb: Tile<f32, { [BR, BK] }> = xv.broadcast(const_shape![BR, BK]);
            let g8: Tile<i8, { [BR, BK] }> = wp.load_pipelined::<LAT>([rg, kk]);
            let gv: Tile<f32, { [BR, BK] }> = convert_tile(g8);
            let gs16: Tile<f16, { [BR, BKB] }> = sp.load_pipelined::<LAT>([rg, kk]);
            let gsc: Tile<f32, { [BR, BKB] }> = convert_tile(gs16);
            let pg: Tile<f32, { [BR, BKB, 32] }> = (gv * xb).reshape(const_shape![BR, BKB, 32]);
            let bg: Tile<f32, { [BR, BKB] }> = reduce_sum(pg, 2i32);
            ag = ag + bg * gsc;
            let u8t: Tile<i8, { [BR, BK] }> = wp.load_pipelined::<LAT>([ru, kk]);
            let uv: Tile<f32, { [BR, BK] }> = convert_tile(u8t);
            let us16: Tile<f16, { [BR, BKB] }> = sp.load_pipelined::<LAT>([ru, kk]);
            let usc: Tile<f32, { [BR, BKB] }> = convert_tile(us16);
            let pu: Tile<f32, { [BR, BKB, 32] }> = (uv * xb).reshape(const_shape![BR, BKB, 32]);
            let bu: Tile<f32, { [BR, BKB] }> = reduce_sum(pu, 2i32);
            au = au + bu * usc;
        }
        let g: Tile<f32, { [BR] }> = reduce_sum(ag, 1i32);
        let u: Tile<f32, { [BR] }> = reduce_sum(au, 1i32);
        let one: Tile<f32, { [BR] }> = constant(1.0f32, const_shape![BR]);
        let zero: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        let sig: Tile<f32, { [BR] }> = true_div(one, one + exp(zero - g));
        let y: Tile<f32, { [BR] }> = g * sig * u;
        let y16: Tile<f16, { [BR] }> = convert_tile(y);
        let mut op = unsafe { act.partition_full_mut(const_shape![1, BR]) };
        op.store(y16.reshape(const_shape![1, BR]), [a, pid.1]);
    }

    /// Q8_0 routed-expert down GEMV (fallback format): `out[a, :] =
    /// w2[e] · act[a]` (`w` `[E·2048, 512]`). Grid: (8T, 2048 / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn mtp_q8_down<const BR: i32, const BK: i32, const BKB: i32, const LAT: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        act: &Tensor<f16, { [-1, -1] }>,
        idx: &Tensor<i32, { [-1] }>,
        wq: &Tensor<i8, { [-1, -1] }>,
        ws: &Tensor<f16, { [-1, -1] }>,
        row_tiles: i32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let a: i32 = pid.0;
        let et: Tile<i32, { [1] }> = idx.partition(const_shape![1]).load([a]);
        let e: i32 = tile_to_scalar(et.reshape(const_shape![]));
        let rt: i32 = e * row_tiles + pid.1;
        let wp = wq.partition(const_shape![BR, BK]);
        let sp = ws.partition(const_shape![BR, BKB]);
        let xp = act.partition(const_shape![1, BK]);
        let mut acc: Tile<f32, { [BR, BKB] }> = constant(0.0f32, const_shape![BR, BKB]);
        for kk in 0i32..k_tiles {
            let x16: Tile<f16, { [1, BK] }> = xp.load([a, kk]);
            let xv: Tile<f32, { [1, BK] }> = convert_tile(x16);
            let w8: Tile<i8, { [BR, BK] }> = wp.load_pipelined::<LAT>([rt, kk]);
            let wv: Tile<f32, { [BR, BK] }> = convert_tile(w8);
            let s16: Tile<f16, { [BR, BKB] }> = sp.load_pipelined::<LAT>([rt, kk]);
            let sc: Tile<f32, { [BR, BKB] }> = convert_tile(s16);
            let p: Tile<f32, { [BR, BKB, 32] }> = (wv * xv.broadcast(const_shape![BR, BK])).reshape(const_shape![BR, BKB, 32]);
            let blk: Tile<f32, { [BR, BKB] }> = reduce_sum(p, 2i32);
            acc = acc + blk * sc;
        }
        let y: Tile<f32, { [BR] }> = reduce_sum(acc, 1i32);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BR]) };
        op.store(y.reshape(const_shape![1, BR]), [a, pid.1]);
    }

    /// Hot-vocabulary head rows: `dq[r] = sq[map[r]]`, `ds[r] = ss[map[r]]`
    /// (Q8_0 lm_head rows; `HIDDEN = 2048`, 64 scales). Grid: (rows,).
    #[cutile::entry(print_ir = false)]
    unsafe fn mtp_gather_q8(
        dq: &Tensor<i8, { [-1, -1] }>,
        ds: &Tensor<f16, { [-1, -1] }>,
        sq: &Tensor<i8, { [-1, -1] }>,
        ss: &Tensor<f16, { [-1, -1] }>,
        map: &Tensor<i32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let mt: Tile<i32, { [1] }> = map.partition(const_shape![1]).load([r]);
        let tok: i32 = tile_to_scalar(mt.reshape(const_shape![]));
        let q: Tile<i8, { [1, 2048] }> = sq.partition(const_shape![1, 2048]).load([tok, 0i32]);
        let s: Tile<f16, { [1, 64] }> = ss.partition(const_shape![1, 64]).load([tok, 0i32]);
        let mut qp = unsafe { dq.partition_full_mut(const_shape![1, 2048]) };
        qp.store(q, [r, 0i32]);
        let mut sp = unsafe { ds.partition_full_mut(const_shape![1, 64]) };
        sp.store(s, [r, 0i32]);
    }
}

pub use qwen4_mtp_kernels::*;
