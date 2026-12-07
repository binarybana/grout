//! cuTile kernels of the Qwen4 MoE block (workstream C), generalized from
//! Inkling's (`inkling::kernels`: `route_topk`, `moe_up_nvfp4`,
//! `moe_down_nvfp4`, `moe_count`, `moe_plan`, `quantize_rows_fp4`,
//! `moe_pack_fp4`, `moe_quant_fp4_rb`, `moe_up_fp4`, `moe_down_fp4`,
//! `moe_combine`), which stay untouched. Differences from Inkling:
//! - 256 experts (Inkling 128); softmax top-8 with renormalization instead of
//!   sigmoid + bias + route_scale;
//! - plain SwiGLU `silu(g) * u` (Inkling softcaps both);
//! - the per-expert gate/up `weight_scale_2` is `g13 [E, 2]`: interleaved
//!   w13 row r uses `g13[e, r & 1]`;
//! - the grouped down kernel stores its padded rows as bf16 (the GEMV path's
//!   f32 per-assignment rows and the padded bf16 rows share one buffer), and
//!   `moe_combine_padded` gathers them with scalar-indexed tile loads;
//! - both combines add the shared expert, gated by `sigmoid(router row 256)`.
//!
//! Layouts: `x`/`m` `[T, 2048]` f16; `idx`/`w` `[T, 8]`; per-assignment rows
//! `a = t * 8 + k`. No PDL (Qwen4 basic).
#![allow(clippy::too_many_arguments)]
#![allow(unused_assignments)]

#[cutile::module]
pub mod qwen4_moe_kernels {
    use cutile::core::*;

    /// `silu(g) * u` for the interleaved (gate, up) row pairs of a `[BR]`
    /// accumulator already scaled by its per-expert factors.
    fn swiglu<const BR: i32, const HBR: i32>(acc: Tile<f32, { [BR] }>) -> Tile<f32, { [HBR] }> {
        let acc2: Tile<f32, { [HBR, 2] }> = acc.reshape(const_shape![HBR, 2]);
        let col: Tile<i32, { [2] }> = iota(const_shape![2]);
        let col: Tile<i32, { [1, 2] }> = col.reshape(const_shape![1, 2]);
        let col: Tile<i32, { [HBR, 2] }> = col.broadcast(const_shape![HBR, 2]);
        let zero_i: Tile<i32, { [HBR, 2] }> = constant(0i32, const_shape![HBR, 2]);
        let zero2: Tile<f32, { [HBR, 2] }> = constant(0.0f32, const_shape![HBR, 2]);
        let is_gate: Tile<bool, { [HBR, 2] }> = eq_tile(col, zero_i);
        let g: Tile<f32, { [HBR] }> = reduce_sum(select(is_gate, acc2, zero2), 1i32);
        let u: Tile<f32, { [HBR] }> = reduce_sum(select(is_gate, zero2, acc2), 1i32);
        let one: Tile<f32, { [HBR] }> = constant(1.0f32, const_shape![HBR]);
        let zero: Tile<f32, { [HBR] }> = constant(0.0f32, const_shape![HBR]);
        let sig: Tile<f32, { [HBR] }> = true_div(one, one + exp(zero - g));
        g * sig * u
    }

    /// Expert of assignment `a = t * 8 + k`.
    fn assignment_expert(idx: &Tensor<i32, { [-1, -1] }>, t: i32, k: i32) -> i32 {
        let e_t: Tile<i32, { [1, 1] }> = idx.partition(const_shape![1, 1]).load([t, k]);
        tile_to_scalar(e_t.reshape(const_shape![]))
    }

    /// `Qwen4MoeTextTopKRouter`: `softmax(logits)` (fp32) over the 256 routed
    /// experts, top 8, renormalized. Renormalized top-8 softmax probabilities
    /// equal a softmax over the 8 chosen logits (the full denominator
    /// cancels), so only those are exponentiated. Selection is by logit,
    /// which orders exactly like the probabilities; exact ties go to the
    /// lower expert id, picked in descending order (8 arg-max steps).
    /// `logits` is `[T, >= 256]` f32. Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn route_top8(
        idx_out: &Tensor<i32, { [-1, -1] }>,
        w_out: &Tensor<f32, { [-1, -1] }>,
        logits: &Tensor<f32, { [-1, -1] }>,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { idx_out.set_token(gtok); w_out.set_token(gtok); logits.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let lg: Tile<f32, { [1, 256] }> = logits.partition(const_shape![1, 256]).load([t, 0i32]);
        let mut cur: Tile<f32, { [256] }> = lg.reshape(const_shape![256]);
        let lane: Tile<i32, { [256] }> = iota(const_shape![256]);
        let big: Tile<i32, { [256] }> = constant(2147483647i32, const_shape![256]);
        let gone: Tile<f32, { [256] }> = constant(-3.0e38f32, const_shape![256]);
        let k8: Tile<i32, { [8] }> = iota(const_shape![8]);
        let mut ids: Tile<i32, { [8] }> = constant(0i32, const_shape![8]);
        let mut vals: Tile<f32, { [8] }> = constant(0.0f32, const_shape![8]);
        for k in 0i32..8i32 {
            let mx: Tile<f32, { [1] }> = reduce_max(cur, 0i32);
            let mxs: f32 = tile_to_scalar(mx.reshape(const_shape![]));
            let mxb: Tile<f32, { [256] }> = broadcast_scalar(mxs, const_shape![256]);
            let cand: Tile<i32, { [256] }> = select(eq_tile(cur, mxb), lane, big);
            let id_t: Tile<i32, { [1] }> = reduce_min(cand, 0i32);
            let id_raw: i32 = tile_to_scalar(id_t.reshape(const_shape![]));
            // NaN logits match nothing; keep the id in range regardless.
            let id_c: Tile<i32, { [] }> = min_tile(scalar_to_tile(id_raw), scalar_to_tile(255i32));
            let id: i32 = tile_to_scalar(id_c);
            let kb: Tile<i32, { [8] }> = broadcast_scalar(k, const_shape![8]);
            let hit: Tile<bool, { [8] }> = eq_tile(k8, kb);
            let idb8: Tile<i32, { [8] }> = broadcast_scalar(id, const_shape![8]);
            let mxb8: Tile<f32, { [8] }> = broadcast_scalar(mxs, const_shape![8]);
            ids = select(hit, idb8, ids);
            vals = select(hit, mxb8, vals);
            let idb: Tile<i32, { [256] }> = broadcast_scalar(id, const_shape![256]);
            cur = select(eq_tile(lane, idb), gone, cur);
        }
        let m0_t: Tile<f32, { [1] }> = reduce_max(vals, 0i32);
        let m0: f32 = tile_to_scalar(m0_t.reshape(const_shape![]));
        let m0b: Tile<f32, { [8] }> = broadcast_scalar(m0, const_shape![8]);
        let ev: Tile<f32, { [8] }> = exp(vals - m0b);
        let s_t: Tile<f32, { [1] }> = reduce_sum(ev, 0i32);
        let s: f32 = tile_to_scalar(s_t.reshape(const_shape![]));
        let sb: Tile<f32, { [8] }> = broadcast_scalar(s, const_shape![8]);
        let w: Tile<f32, { [8] }> = true_div(ev, sb);
        let mut ip = unsafe { idx_out.partition_full_mut(const_shape![1, 8]) };
        let mut wp = unsafe { w_out.partition_full_mut(const_shape![1, 8]) };
        ip.store(ids.reshape(const_shape![1, 8]), [t, 0i32]);
        wp.store(w.reshape(const_shape![1, 8]), [t, 0i32]);
    }

    /// NVFP4 expert gate_up GEMV + SwiGLU, one expert assignment per CTA row:
    /// dequantizes `E2M1 * e4m3 (per 16) * g13[e, row & 1]` on the fly.
    /// Weight rows are the interleaved (gate_i, up_i) pairs. Writes f16
    /// `act[a, pid.1 * HBR ..]`. Grid: (8 * T, 1024 / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_up_gemv<
        const BR: i32,
        const HBR: i32,
        const BK: i32,
        const BKP: i32,
        const BKS: i32,
        const LAT: i32,
    >(
        act: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        idx: &Tensor<i32, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g13: &Tensor<f32, { [-1, -1] }>,
        row_tiles_per_expert: i32,
        k_tiles: i32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { act.set_token(gtok); x.set_token(gtok); idx.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let a: i32 = pid.0;
        let t: i32 = a / 8i32;
        let e: i32 = assignment_expert(idx, t, a - t * 8i32);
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
        let acc2: Tile<f32, { [HBR, 2] }> = acc.reshape(const_shape![HBR, 2]);
        let g2: Tile<f32, { [1, 2] }> = g13.partition(const_shape![1, 2]).load([e, 0i32]);
        let acc2: Tile<f32, { [HBR, 2] }> = acc2 * g2.broadcast(const_shape![HBR, 2]);
        let y: Tile<f32, { [HBR] }> = swiglu::<BR, HBR>(acc2.reshape(const_shape![BR]));
        let y16: Tile<f16, { [HBR] }> = convert_tile(y);
        let mut op = unsafe { act.partition_full_mut(const_shape![1, HBR]) };
        op.store(y16.reshape(const_shape![1, HBR]), [a, pid.1]);
    }

    /// NVFP4 expert down GEMV, one assignment per CTA row, f32 output row
    /// `a` of `out`. Grid: (8 * T, 2048 / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_down_gemv<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32, const LAT: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        act: &Tensor<f16, { [-1, -1] }>,
        idx: &Tensor<i32, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g: &Tensor<f32, { [-1] }>,
        row_tiles_per_expert: i32,
        k_tiles: i32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(gtok); act.set_token(gtok); idx.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let a: i32 = pid.0;
        let t: i32 = a / 8i32;
        let e: i32 = assignment_expert(idx, t, a - t * 8i32);
        let rt: i32 = e * row_tiles_per_expert + pid.1;
        let wp = w.partition(const_shape![BR, BKP]);
        let sp = s.partition(const_shape![BR, BKS]);
        let xp = act.partition(const_shape![1, BK]);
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

    /// Shared expert activation: `silu(g) * u` of the interleaved
    /// `[T, 2 * 512]` f32 gate|up projection, f16 out. Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn shared_swiglu(act: &Tensor<f16, { [-1, -1] }>, gu: &Tensor<f32, { [-1, -1] }>) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { act.set_token(gtok); gu.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let v: Tile<f32, { [1, 1024] }> = gu.partition(const_shape![1, 1024]).load([t, 0i32]);
        let y: Tile<f32, { [512] }> = swiglu::<1024, 512>(v.reshape(const_shape![1024]));
        let y16: Tile<f16, { [512] }> = convert_tile(y);
        let mut op = unsafe { act.partition_full_mut(const_shape![1, 512]) };
        op.store(y16.reshape(const_shape![1, 512]), [t, 0i32]);
    }

    /// `y[t] = sum_k w[t, k] * expert_out[8 t + k] + sigmoid(logits[t, gate_col])
    /// * shared[t]` (fp32), CH columns per CTA. Grid: (T, 2048 / CH).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_combine<const CH: i32>(
        y: &Tensor<f32, { [-1, -1] }>,
        expert_out: &Tensor<f32, { [-1, -1] }>,
        weights: &Tensor<f32, { [-1, -1] }>,
        shared: &Tensor<f32, { [-1, -1] }>,
        logits: &Tensor<f32, { [-1, -1] }>,
        gate_col: i32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { y.set_token(gtok); expert_out.set_token(gtok); weights.set_token(gtok); shared.set_token(gtok); logits.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1;
        let x: Tile<f32, { [8, CH] }> = expert_out.partition(const_shape![8, CH]).load([t, c]);
        let w: Tile<f32, { [1, 8] }> = weights.partition(const_shape![1, 8]).load([t, 0i32]);
        let w: Tile<f32, { [8, 1] }> = w.reshape(const_shape![8, 1]);
        let r: Tile<f32, { [CH] }> = reduce_sum(x * w.broadcast(const_shape![8, CH]), 0i32);
        let gl: Tile<f32, { [1, 1] }> = logits.partition(const_shape![1, 1]).load([t, gate_col]);
        let gl: f32 = tile_to_scalar(gl.reshape(const_shape![]));
        let gl_t: Tile<f32, { [] }> = scalar_to_tile(0.0f32 - gl);
        let ex: Tile<f32, { [] }> = exp(gl_t);
        let ex: f32 = tile_to_scalar(ex);
        let gate: f32 = 1.0f32 / (1.0f32 + ex);
        let sh: Tile<f32, { [1, CH] }> = shared.partition(const_shape![1, CH]).load([t, c]);
        let sh: Tile<f32, { [CH] }> = sh.reshape(const_shape![CH]);
        let out: Tile<f32, { [CH] }> = r + sh * broadcast_scalar(gate, const_shape![CH]);
        let mut op = unsafe { y.partition_full_mut(const_shape![1, CH]) };
        op.store(out.reshape(const_shape![1, CH]), [t, c]);
    }

    // ---- Prefill MoE on the block-scaled tensor cores -----------------------
    //
    // As Inkling's: `moe_count` ranks every assignment within its expert,
    // `moe_plan` lays the 256 experts out as runs of TG-row tiles (expert e
    // owns tiles `[plan[0, e], plan[1, e])`, padded rows `TG * plan[0, e] +
    // rank`), and `moe_pack_fp4` writes each assignment's two-term FP4 input
    // row there and the row to `pos[t, k]`. The expert kernels read
    // contiguous tiles; a worst-case grid's surplus tiles do no work.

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
        // SAFETY: expert ids are in [0, 256), the length of `counts`; a token's
        // top-8 experts are distinct.
        let (old, _tok): (Tile<i32, { [8] }>, Token) = unsafe {
            atomic_rmw_tko(ptrs, one, atomic::Add, ordering::Relaxed, scope::Device, None, None)
        };
        let mut rp = unsafe { rank.partition_full_mut(const_shape![1, 8]) };
        rp.store(old.reshape(const_shape![1, 8]), [t, 0i32]);
    }

    /// Tile ranges of the 256 experts for TG-row tiles: `plan[0, e]` first
    /// tile, `plan[1, e]` one past the last, `plan[2, e]` assignment count.
    /// Grid: (1,).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_plan<const TG: i32>(plan: &Tensor<i32, { [-1, -1] }>, counts: &Tensor<i32, { [-1] }>) {
        let c: Tile<i32, { [256] }> = counts.partition(const_shape![256]).load([0i32]);
        let tg: Tile<i32, { [256] }> = broadcast_scalar(TG, const_shape![256]);
        let tg1: Tile<i32, { [256] }> = broadcast_scalar(TG - 1i32, const_shape![256]);
        let tiles: Tile<i32, { [256] }> = (c + tg1) / tg;
        let incl: Tile<i32, { [256] }> = scan_sum(tiles, 0i32, reverse::Forward, 0i32);
        let excl: Tile<i32, { [256] }> = incl - tiles;
        let mut pp = unsafe { plan.partition_full_mut(const_shape![1, 256]) };
        pp.store(excl.reshape(const_shape![1, 256]), [0i32, 0i32]);
        pp.store(incl.reshape(const_shape![1, 256]), [1i32, 0i32]);
        pp.store(c.reshape(const_shape![1, 256]), [2i32, 0i32]);
    }

    /// The expert owning tile `p`, its first tile and its assignment count;
    /// the expert is 256 when `p` is past the last tile.
    fn moe_tile_expert(plan: &Tensor<i32, { [-1, -1] }>, p: i32) -> (i32, i32, i32) {
        let pr = plan.partition(const_shape![1, 256]);
        let ex: Tile<i32, { [1, 256] }> = pr.load([0i32, 0i32]);
        let inc: Tile<i32, { [1, 256] }> = pr.load([1i32, 0i32]);
        let cnt: Tile<i32, { [1, 256] }> = pr.load([2i32, 0i32]);
        let ex: Tile<i32, { [256] }> = ex.reshape(const_shape![256]);
        let inc: Tile<i32, { [256] }> = inc.reshape(const_shape![256]);
        let cnt: Tile<i32, { [256] }> = cnt.reshape(const_shape![256]);
        let pb: Tile<i32, { [256] }> = broadcast_scalar(p, const_shape![256]);
        let one: Tile<i32, { [256] }> = constant(1i32, const_shape![256]);
        let zero: Tile<i32, { [256] }> = constant(0i32, const_shape![256]);
        let before: Tile<i32, { [256] }> = select(le_tile(inc, pb), one, zero);
        let e_t: Tile<i32, { [1] }> = reduce_sum(before, 0i32);
        let e: i32 = tile_to_scalar(e_t.reshape(const_shape![]));
        let ec_t: Tile<i32, { [] }> = min_tile(scalar_to_tile(e), scalar_to_tile(255i32));
        let ec: i32 = tile_to_scalar(ec_t);
        (e, pick_lane::<256>(ex, ec), pick_lane::<256>(cnt, ec))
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

    /// Padded rows of token t's top-8 assignments:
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
        // SAFETY: expert ids index row 0 of the `[3, 256]` plan.
        let (first, _tok): (Tile<i32, { [8] }>, Token) = unsafe {
            load_ptr_tko(addrs, ordering::Relaxed, Some(scope::Device), None, None, None, Latency::<0>)
        };
        let tg: Tile<i32, { [8] }> = broadcast_scalar(TG, const_shape![8]);
        tg * first + rr.reshape(const_shape![8])
    }

    /// Writes token t's two-term FP4 rounding of row t of `x` (as
    /// `[T, nch, 128]` f16) to the padded rows of its 8 assignments, under
    /// one per-row scale `g = amax / (6 * 448)`: `x ~= g * (q1 s1 + q2 s2)`,
    /// E2M1 codes with e4m3 scales per 16. Records the rows in `pos[t, k]`.
    /// NB 128-wide chunks per step (NB8 = 8 NB). Grid: (T,).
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
        let t: i32 = pid.0;
        let dst: Tile<i32, { [8] }> = moe_token_rows::<TG>(idx, rank, plan, t);
        let xp = x.partition(const_shape![1, NB, 128]);
        let steps: i32 = (nch + NB - 1i32) / NB;
        let mut amax_t: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for i in 0i32..steps {
            let v16: Tile<f16, { [1, NB, 128] }> = xp.load([t, i, 0i32]);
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
            let v16: Tile<f16, { [1, NB, 128] }> = xp.load([t, i, 0i32]);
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
            for k in 0i32..8i32 {
                let row: i32 = pick_lane::<8>(dst, k);
                a1p.store(p1, [row, i, 0i32]);
                a2p.store(p2, [row, i, 0i32]);
                s1p.store(q1, [row, i, 0i32]);
                s2p.store(q2, [row, i, 0i32]);
            }
        }
        for k in 0i32..8i32 {
            let row: i32 = pick_lane::<8>(dst, k);
            gp.store(gt, [row]);
        }
        let mut pp = unsafe { pos.partition_full_mut(const_shape![1, 8]) };
        pp.store(dst.reshape(const_shape![1, 8]), [t, 0i32]);
    }

    /// 1 when padded row `r` holds an assignment, else 0.
    fn moe_row_live<const TG: i32>(plan: &Tensor<i32, { [-1, -1] }>, r: i32) -> i32 {
        let p: i32 = r / TG;
        let (e, first, cnt): (i32, i32, i32) = moe_tile_expert(plan, p);
        let mut live: i32 = 0i32;
        if e < 256i32 {
            if r - TG * first < cnt {
                live = 1i32;
            }
        }
        live
    }

    /// Two-term FP4 rounding (as `moe_pack_fp4`) of the live rows of the f16
    /// SwiGLU output (`[rows, nch, 128]`) for the down product, RB rows per
    /// CTA (RB8 = 8 RB). Blocks of dead (padding) rows are skipped; rows of a
    /// live block past its tile's count are quantized too (the down kernel
    /// masks them). Grid: (rows / RB,).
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

    /// Per-column (token) activation scale of a `[BR, TG]` accumulator from
    /// `gs` rows `p * TG ..`.
    fn scale_cols<const BR: i32, const TG: i32>(
        acc: Tile<f32, { [BR, TG] }>,
        gs: &Tensor<f32, { [-1] }>,
        p: i32,
    ) -> Tile<f32, { [BR, TG] }> {
        let g: Tile<f32, { [TG] }> = gs.partition(const_shape![TG]).load([p]);
        let g: Tile<f32, { [1, TG] }> = g.reshape(const_shape![1, TG]);
        acc * g.broadcast(const_shape![BR, TG])
    }

    /// NVFP4 gate_up for tile `pid.0` on the FP4 tensor cores, `g13[e, r & 1]`
    /// per weight row, SwiGLU, f16 rows in padded order. Grid: (max_tiles,
    /// 1024 / BR).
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
        g13: &Tensor<f32, { [-1, -1] }>,
        row_tiles_per_expert: i32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let p: i32 = pid.0;
        let (e, _first, _cnt): (i32, i32, i32) = moe_tile_expert(plan, p);
        let mut kt: i32 = 0i32;
        if e < 256i32 {
            kt = k_tiles;
        }
        let ec_t: Tile<i32, { [] }> = min_tile(scalar_to_tile(e), scalar_to_tile(255i32));
        let ec: i32 = tile_to_scalar(ec_t);
        let rt: i32 = ec * row_tiles_per_expert + pid.1;
        let acc: Tile<f32, { [BR, TG] }> =
            fp4_tile_product::<BR, BK, BKP, BKS, TG>(w, ws, a1, s1, a2, s2, rt, p, kt);
        let acc: Tile<f32, { [BR, TG] }> = scale_cols::<BR, TG>(acc, gs, p);
        let acc3: Tile<f32, { [HBR, 2, TG] }> = acc.reshape(const_shape![HBR, 2, TG]);
        let g2: Tile<f32, { [1, 2] }> = g13.partition(const_shape![1, 2]).load([ec, 0i32]);
        let g3: Tile<f32, { [1, 2, 1] }> = g2.reshape(const_shape![1, 2, 1]);
        let acc3: Tile<f32, { [HBR, 2, TG] }> = acc3 * g3.broadcast(const_shape![HBR, 2, TG]);
        let col: Tile<i32, { [2] }> = iota(const_shape![2]);
        let col: Tile<i32, { [1, 2, 1] }> = col.reshape(const_shape![1, 2, 1]);
        let col: Tile<i32, { [HBR, 2, TG] }> = col.broadcast(const_shape![HBR, 2, TG]);
        let zero_i: Tile<i32, { [HBR, 2, TG] }> = constant(0i32, const_shape![HBR, 2, TG]);
        let zero3: Tile<f32, { [HBR, 2, TG] }> = constant(0.0f32, const_shape![HBR, 2, TG]);
        let is_gate: Tile<bool, { [HBR, 2, TG] }> = eq_tile(col, zero_i);
        let gg: Tile<f32, { [HBR, TG] }> = reduce_sum(select(is_gate, acc3, zero3), 1i32);
        let uu: Tile<f32, { [HBR, TG] }> = reduce_sum(select(is_gate, zero3, acc3), 1i32);
        let one: Tile<f32, { [HBR, TG] }> = constant(1.0f32, const_shape![HBR, TG]);
        let zero: Tile<f32, { [HBR, TG] }> = constant(0.0f32, const_shape![HBR, TG]);
        let sig: Tile<f32, { [HBR, TG] }> = true_div(one, one + exp(zero - gg));
        let y: Tile<f32, { [HBR, TG] }> = gg * sig * uu;
        let y: Tile<f32, { [TG, HBR] }> = y.transpose();
        let y16: Tile<f16, { [TG, HBR] }> = convert_tile(y);
        let mut hp = unsafe { h.partition_full_mut(const_shape![TG, HBR]) };
        hp.store(y16, [p, pid.1]);
    }

    /// NVFP4 down product of tile `pid.0` into `out` rows in padded order
    /// (`[rows, hidden]` bf16: f32 range, and the rounding is ~1/15 of the
    /// two-term FP4 activation error); `moe_combine_padded` gathers them.
    /// Tiles past the last expert's do nothing. Grid: (max_tiles, hidden / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_down_fp4<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32, const TG: i32>(
        out: &Tensor<bf16, { [-1, -1] }>,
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
        if e < 256i32 {
            let rt: i32 = e * row_tiles_per_expert + pid.1;
            let acc: Tile<f32, { [BR, TG] }> =
                fp4_tile_product::<BR, BK, BKP, BKS, TG>(w, ws, a1, s1, a2, s2, rt, p, k_tiles);
            let gf_t: Tile<f32, { [1] }> = g.partition(const_shape![1]).load([e]);
            let gf: f32 = tile_to_scalar(gf_t.reshape(const_shape![]));
            let acc: Tile<f32, { [BR, TG] }> = scale_cols::<BR, TG>(acc, gs, p);
            let acc: Tile<f32, { [BR, TG] }> = acc * broadcast_scalar(gf, const_shape![BR, TG]);
            let y: Tile<f32, { [TG, BR] }> = acc.transpose();
            let yb: Tile<bf16, { [TG, BR] }> = convert_tile(y);
            let mut op = unsafe { out.partition_full_mut(const_shape![TG, BR]) };
            op.store(yb, [p, pid.1]);
        }
    }

    /// `moe_combine` for the grouped path: assignment (t, k)'s output is the
    /// bf16 row `pos[t, k]` of `pad` (scalar-indexed tile loads; pointer
    /// gathers / scatters of these rows were ~4x slower than the MMA).
    /// Grid: (T, 2048 / CH).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_combine_padded<const CH: i32>(
        y: &Tensor<f32, { [-1, -1] }>,
        pad: &Tensor<bf16, { [-1, -1] }>,
        weights: &Tensor<f32, { [-1, -1] }>,
        pos: &Tensor<i32, { [-1, -1] }>,
        shared: &Tensor<f32, { [-1, -1] }>,
        logits: &Tensor<f32, { [-1, -1] }>,
        gate_col: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1;
        let rows: Tile<i32, { [1, 8] }> = pos.partition(const_shape![1, 8]).load([t, 0i32]);
        let rows: Tile<i32, { [8] }> = rows.reshape(const_shape![8]);
        let w: Tile<f32, { [1, 8] }> = weights.partition(const_shape![1, 8]).load([t, 0i32]);
        let w: Tile<f32, { [8] }> = w.reshape(const_shape![8]);
        let lane: Tile<i32, { [8] }> = iota(const_shape![8]);
        let zf: Tile<f32, { [8] }> = constant(0.0f32, const_shape![8]);
        let pp = pad.partition(const_shape![1, CH]);
        let mut r: Tile<f32, { [CH] }> = constant(0.0f32, const_shape![CH]);
        for k in 0i32..8i32 {
            let row: i32 = pick_lane::<8>(rows, k);
            let kb: Tile<i32, { [8] }> = broadcast_scalar(k, const_shape![8]);
            let wk_t: Tile<f32, { [1] }> = reduce_sum(select(eq_tile(lane, kb), w, zf), 0i32);
            let wk: f32 = tile_to_scalar(wk_t.reshape(const_shape![]));
            let v: Tile<bf16, { [1, CH] }> = pp.load([row, c]);
            let v: Tile<f32, { [1, CH] }> = convert_tile(v);
            r = r + v.reshape(const_shape![CH]) * broadcast_scalar(wk, const_shape![CH]);
        }
        let gl: Tile<f32, { [1, 1] }> = logits.partition(const_shape![1, 1]).load([t, gate_col]);
        let gl: f32 = tile_to_scalar(gl.reshape(const_shape![]));
        let gl_t: Tile<f32, { [] }> = scalar_to_tile(0.0f32 - gl);
        let ex: Tile<f32, { [] }> = exp(gl_t);
        let ex: f32 = tile_to_scalar(ex);
        let gate: f32 = 1.0f32 / (1.0f32 + ex);
        let sh: Tile<f32, { [1, CH] }> = shared.partition(const_shape![1, CH]).load([t, c]);
        let sh: Tile<f32, { [CH] }> = sh.reshape(const_shape![CH]);
        let out: Tile<f32, { [CH] }> = r + sh * broadcast_scalar(gate, const_shape![CH]);
        let mut op = unsafe { y.partition_full_mut(const_shape![1, CH]) };
        op.store(out.reshape(const_shape![1, CH]), [t, c]);
    }

    // ---- W4A16 grouped path (PLAN_NEXT §P.2 (b), agent P) ----------------

    /// Padded-row map of token t's 8 assignments: `rowmap[pos[t, k]] = 8t + k`
    /// (dead padded rows keep the −1 the host memset), and `pos[t, k]`.
    /// Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_rowmap<const TG: i32>(
        rowmap: &Tensor<i32, { [-1] }>,
        pos: &Tensor<i32, { [-1, -1] }>,
        idx: &Tensor<i32, { [-1, -1] }>,
        rank: &Tensor<i32, { [-1, -1] }>,
        plan: &Tensor<i32, { [-1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let dst: Tile<i32, { [8] }> = moe_token_rows::<TG>(idx, rank, plan, t);
        let lane: Tile<i32, { [8] }> = iota(const_shape![8]);
        let a: Tile<i32, { [8] }> = lane + broadcast_scalar(t * 8i32, const_shape![8]);
        let b: PointerTile<*mut i32, { [] }> = pointer_to_tile(cast_mut(rowmap.as_ptr()));
        let b1: PointerTile<*mut i32, { [1] }> = b.reshape(const_shape![1]);
        let b8: PointerTile<*mut i32, { [8] }> = b1.broadcast(const_shape![8]);
        let pc: PointerTile<*mut i32, { [8] }> = addptr_tile(b8, dst);
        // SAFETY: padded rows < pad_rows, distinct per assignment.
        let _s: Token = unsafe { store_ptr_tko(pc, a, ordering::Relaxed, Some(scope::Device), None, None, Latency::<0>) };
        let mut pp = unsafe { pos.partition_full_mut(const_shape![1, 8]) };
        pp.store(dst.reshape(const_shape![1, 8]), [t, 0i32]);
    }

    /// NVFP4 weight tile `[BR, BK]` (row tile `rt`, K step `kk`) dequantized
    /// to f16 without the per-expert global scale (exact: e2m1 × e4m3 fits f16).
    fn w4_tile_f16<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32, const DQ: i32>(
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        wb: &Tensor<u8, { [-1, -1] }>,
        ws: &Tensor<f8e4m3fn, { [-1, -1] }>,
        rt: i32,
        kk: i32,
    ) -> Tile<f16, { [BR, BK] }> {
        let zf: Tile<f32, { [BR, BK] }> = constant(0.0f32, const_shape![BR, BK]);
        let mut w16: Tile<f16, { [BR, BK] }> = convert_tile(zf);
        if DQ == 0i32 {
            let wr: Tile<f4e2m1fnx2, { [BR, BKP] }> = w.partition(const_shape![BR, BKP]).load([rt, kk]);
            let wv: Tile<f4e2m1fn, { [BR, BK] }> = wr.unpack(const_shape![BR, BK]);
            let wf: Tile<f32, { [BR, BK] }> = convert_tile(wv);
            w16 = convert_tile(wf);
        }
        if DQ == 1i32 {
            let wr: Tile<f4e2m1fnx2, { [BR, BKP] }> = w.partition(const_shape![BR, BKP]).load([rt, kk]);
            let wv: Tile<f4e2m1fn, { [BR, BK] }> = wr.unpack(const_shape![BR, BK]);
            w16 = convert_tile(wv);
        }
        if DQ == 2i32 {
            // Nibble n = s e e m as f16 bits ((n & 7) << 9) | ((n & 8) << 12)
            // is the E2M1 value x 2^-14 (exact; subnormal for e = 0).
            let c: Tile<u8, { [BR, BKP] }> = wb.partition(const_shape![BR, BKP]).load([rt, kk]);
            let x: Tile<i32, { [BR, BKP] }> = exti(c);
            let c15: Tile<i32, { [BR, BKP] }> = constant(15i32, const_shape![BR, BKP]);
            let c4: Tile<i32, { [BR, BKP] }> = constant(4i32, const_shape![BR, BKP]);
            let lo: Tile<i32, { [BR, BKP] }> = x & c15;
            let hi: Tile<i32, { [BR, BKP] }> = (x >> c4) & c15;
            let n: Tile<i32, { [BR, BKP, 2] }> =
                cat(lo.reshape(const_shape![BR, BKP, 1]), hi.reshape(const_shape![BR, BKP, 1]), 2i32);
            let n: Tile<i32, { [BR, BK] }> = n.reshape(const_shape![BR, BK]);
            let k7: Tile<i32, { [BR, BK] }> = constant(7i32, const_shape![BR, BK]);
            let k8: Tile<i32, { [BR, BK] }> = constant(8i32, const_shape![BR, BK]);
            let k9: Tile<i32, { [BR, BK] }> = constant(9i32, const_shape![BR, BK]);
            let k12: Tile<i32, { [BR, BK] }> = constant(12i32, const_shape![BR, BK]);
            let bits: Tile<i32, { [BR, BK] }> = ((n & k7) << k9) | ((n & k8) << k12);
            let b16: Tile<i16, { [BR, BK] }> = trunci(bits, overflow::NoUnsignedWrap);
            let tiny: Tile<f16, { [BR, BK] }> = bitcast(b16);
            let p14f: Tile<f32, { [BR, BK] }> = constant(16384.0f32, const_shape![BR, BK]);
            let p14: Tile<f16, { [BR, BK] }> = convert_tile(p14f);
            w16 = tiny * p14;
        }
        let sc: Tile<f8e4m3fn, { [BR, BKS] }> = ws.partition(const_shape![BR, BKS]).load([rt, kk]);
        let sf: Tile<f32, { [BR, BKS] }> = convert_tile(sc);
        let s16: Tile<f16, { [BR, BKS] }> = convert_tile(sf);
        let w3: Tile<f16, { [BR, BKS, 16] }> = w16.reshape(const_shape![BR, BKS, 16]);
        let s3: Tile<f16, { [BR, BKS, 16] }> = s16.reshape(const_shape![BR, BKS, 1]).broadcast(const_shape![BR, BKS, 16]);
        (w3 * s3).reshape(const_shape![BR, BK])
    }

    /// Token ids (`rowmap >> 3`) of padded rows `p·TG ..` and their liveness.
    fn tile_tokens<const TG: i32>(rowmap: &Tensor<i32, { [-1] }>, p: i32) -> (Tile<i32, { [TG] }>, Tile<bool, { [TG] }>) {
        let a: Tile<i32, { [TG] }> = rowmap.partition(const_shape![TG]).load([p]);
        let zero: Tile<i32, { [TG] }> = constant(0i32, const_shape![TG]);
        let c3: Tile<i32, { [TG] }> = constant(3i32, const_shape![TG]);
        let live: Tile<bool, { [TG] }> = ge_tile(a, zero);
        (select(live, a >> c3, zero), live)
    }

    /// NVFP4 gate_up × f16 activations (rows gathered from `m` by
    /// `rowmap`) on the f16 tensor cores, f32 accumulate, `g13[e, r & 1]`,
    /// SwiGLU, f16 rows in padded order (as `moe_up_fp4`).
    /// Grid: (max_tiles, 1024 / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_up_w4a16<const BR: i32, const HBR: i32, const BK: i32, const BKP: i32, const BKS: i32, const TG: i32, const DQ: i32>(
        h: &Tensor<f16, { [-1, -1] }>,
        m: &Tensor<f16, { [-1, -1] }>,
        rowmap: &Tensor<i32, { [-1] }>,
        plan: &Tensor<i32, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        wb: &Tensor<u8, { [-1, -1] }>,
        ws: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g13: &Tensor<f32, { [-1, -1] }>,
        row_tiles_per_expert: i32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let p: i32 = pid.0;
        let (e, _first, _cnt): (i32, i32, i32) = moe_tile_expert(plan, p);
        if e < 256i32 {
            let rt: i32 = e * row_tiles_per_expert + pid.1;
            let (tok, live): (Tile<i32, { [TG] }>, Tile<bool, { [TG] }>) = tile_tokens::<TG>(rowmap, p);
            let col: Tile<i32, { [BK] }> = iota(const_shape![BK]);
            let col2: Tile<i32, { [TG, BK] }> = col.reshape(const_shape![1, BK]).broadcast(const_shape![TG, BK]);
            let row2: Tile<i32, { [TG, BK] }> =
                (tok * broadcast_scalar(2048i32, const_shape![TG])).reshape(const_shape![TG, 1]).broadcast(const_shape![TG, BK]);
            let live2: Tile<bool, { [TG, BK] }> = live.reshape(const_shape![TG, 1]).broadcast(const_shape![TG, BK]);
            let mb: PointerTile<*const f16, { [] }> = pointer_to_tile(m.as_ptr());
            let mb1: PointerTile<*const f16, { [1, 1] }> = mb.reshape(const_shape![1, 1]);
            let mb2: PointerTile<*const f16, { [TG, BK] }> = mb1.broadcast(const_shape![TG, BK]);
            let zf: Tile<f32, { [TG, BK] }> = constant(0.0f32, const_shape![TG, BK]);
            let z16: Tile<f16, { [TG, BK] }> = convert_tile(zf);
            let mut acc: Tile<f32, { [BR, TG] }> = constant(0.0f32, const_shape![BR, TG]);
            for kk in 0i32..k_tiles {
                let wt: Tile<f16, { [BR, BK] }> = w4_tile_f16::<BR, BK, BKP, BKS, DQ>(w, wb, ws, rt, kk);
                let off: Tile<i32, { [TG, BK] }> = row2 + col2 + broadcast_scalar(kk * BK, const_shape![TG, BK]);
                let pc: PointerTile<*const f16, { [TG, BK] }> = addptr_tile(mb2, off);
                // SAFETY: live rows are tokens < T of `m`.
                let (x, _t): (Tile<f16, { [TG, BK] }>, Token) =
                    unsafe { load_ptr_tko(pc, ordering::Relaxed, Some(scope::Device), Some(live2), None, None, Latency::<0>) };
                let x: Tile<f16, { [TG, BK] }> = select(live2, x, z16);
                acc = mma(wt, x.transpose(), acc);
            }
            let acc3: Tile<f32, { [HBR, 2, TG] }> = acc.reshape(const_shape![HBR, 2, TG]);
            let g2: Tile<f32, { [1, 2] }> = g13.partition(const_shape![1, 2]).load([e, 0i32]);
            let g3: Tile<f32, { [1, 2, 1] }> = g2.reshape(const_shape![1, 2, 1]);
            let acc3: Tile<f32, { [HBR, 2, TG] }> = acc3 * g3.broadcast(const_shape![HBR, 2, TG]);
            let colg: Tile<i32, { [2] }> = iota(const_shape![2]);
            let colg: Tile<i32, { [1, 2, 1] }> = colg.reshape(const_shape![1, 2, 1]);
            let colg: Tile<i32, { [HBR, 2, TG] }> = colg.broadcast(const_shape![HBR, 2, TG]);
            let zero_i: Tile<i32, { [HBR, 2, TG] }> = constant(0i32, const_shape![HBR, 2, TG]);
            let zero3: Tile<f32, { [HBR, 2, TG] }> = constant(0.0f32, const_shape![HBR, 2, TG]);
            let is_gate: Tile<bool, { [HBR, 2, TG] }> = eq_tile(colg, zero_i);
            let gg: Tile<f32, { [HBR, TG] }> = reduce_sum(select(is_gate, acc3, zero3), 1i32);
            let uu: Tile<f32, { [HBR, TG] }> = reduce_sum(select(is_gate, zero3, acc3), 1i32);
            let one: Tile<f32, { [HBR, TG] }> = constant(1.0f32, const_shape![HBR, TG]);
            let zero: Tile<f32, { [HBR, TG] }> = constant(0.0f32, const_shape![HBR, TG]);
            let sig: Tile<f32, { [HBR, TG] }> = true_div(one, one + exp(zero - gg));
            let y: Tile<f32, { [HBR, TG] }> = gg * sig * uu;
            let y: Tile<f32, { [TG, HBR] }> = y.transpose();
            let y16: Tile<f16, { [TG, HBR] }> = convert_tile(y);
            let mut hp = unsafe { h.partition_full_mut(const_shape![TG, HBR]) };
            hp.store(y16, [p, pid.1]);
        }
    }

    /// NVFP4 down × the f16 SwiGLU rows (padded order) on the f16 tensor
    /// cores, × `g2[e]`, f32 rows scattered to `out[8t + k]` (the GEMV path's
    /// layout, for `moe_combine`). Grid: (max_tiles, hidden / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn moe_down_w4a16<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32, const TG: i32, const DQ: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        h: &Tensor<f16, { [-1, -1] }>,
        rowmap: &Tensor<i32, { [-1] }>,
        plan: &Tensor<i32, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        wb: &Tensor<u8, { [-1, -1] }>,
        ws: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g: &Tensor<f32, { [-1] }>,
        row_tiles_per_expert: i32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let p: i32 = pid.0;
        let (e, _first, _cnt): (i32, i32, i32) = moe_tile_expert(plan, p);
        if e < 256i32 {
            let rt: i32 = e * row_tiles_per_expert + pid.1;
            let hp = h.partition(const_shape![TG, BK]);
            let mut acc: Tile<f32, { [BR, TG] }> = constant(0.0f32, const_shape![BR, TG]);
            for kk in 0i32..k_tiles {
                let wt: Tile<f16, { [BR, BK] }> = w4_tile_f16::<BR, BK, BKP, BKS, DQ>(w, wb, ws, rt, kk);
                let x: Tile<f16, { [TG, BK] }> = hp.load([p, kk]);
                acc = mma(wt, x.transpose(), acc);
            }
            let gf_t: Tile<f32, { [1] }> = g.partition(const_shape![1]).load([e]);
            let gf: f32 = tile_to_scalar(gf_t.reshape(const_shape![]));
            let acc: Tile<f32, { [BR, TG] }> = acc * broadcast_scalar(gf, const_shape![BR, TG]);
            let y: Tile<f32, { [TG, BR] }> = acc.transpose();
            let a: Tile<i32, { [TG] }> = rowmap.partition(const_shape![TG]).load([p]);
            let zero: Tile<i32, { [TG] }> = constant(0i32, const_shape![TG]);
            let live: Tile<bool, { [TG] }> = ge_tile(a, zero);
            let a: Tile<i32, { [TG] }> = select(live, a, zero);
            let col: Tile<i32, { [BR] }> = iota(const_shape![BR]);
            let off: Tile<i32, { [TG, BR] }> = (a * broadcast_scalar(2048i32, const_shape![TG]))
                .reshape(const_shape![TG, 1])
                .broadcast(const_shape![TG, BR])
                + (col + broadcast_scalar(pid.1 * BR, const_shape![BR])).reshape(const_shape![1, BR]).broadcast(const_shape![TG, BR]);
            let live2: Tile<bool, { [TG, BR] }> = live.reshape(const_shape![TG, 1]).broadcast(const_shape![TG, BR]);
            let ob: PointerTile<*mut f32, { [] }> = pointer_to_tile(cast_mut(out.as_ptr()));
            let ob1: PointerTile<*mut f32, { [1, 1] }> = ob.reshape(const_shape![1, 1]);
            let ob2: PointerTile<*mut f32, { [TG, BR] }> = ob1.broadcast(const_shape![TG, BR]);
            let pc: PointerTile<*mut f32, { [TG, BR] }> = addptr_tile(ob2, off);
            // SAFETY: live rows are assignments 8t + k < 8T of `out`.
            let _s: Token =
                unsafe { store_ptr_tko(pc, y, ordering::Relaxed, Some(scope::Device), Some(live2), None, Latency::<0>) };
        }
    }
}

pub use qwen4_moe_kernels::*;
