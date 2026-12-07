//! QSA prefill attention on the tensor cores, token-blocked (PLAN_NEXT §P.4,
//! agent P). `qsa_attend` runs one token × one kv head per CTA (the 8 query
//! heads are the mma N), so every token re-reads (and re-dequantizes) its
//! whole key list: 8.6 ms per layer for a dense 2048-token chunk and 16.8 ms
//! for a sparse one (nsys, 2026-12-06), 40-56% of a prefill chunk.
//!
//! `qsa_attend_fa` takes `BQ` consecutive tokens × one kv head per CTA: the
//! `M = 8 BQ` query rows (token-major, head-minor) share each `[BN, 256]` K/V
//! tile, `S = Q Kᵀ` is `[M, BN]`, scale 1/16, online softmax, P rounded to f16
//! for `acc += P V` (as `qsa_attend`), output × σ(gate) → f16.
//! - Dense (every row sees ≤ 512 groups): key tiles `0..=p_last / BN`, causal
//!   mask per row.
//! - Sparse: the union of the block's selected groups (`qsa_union_scatter`
//!   ORs bit `t % BQ` of a per-block bitmap over groups for every group in
//!   `sel[t]`; `qsa_union_compact` lists the set groups in ascending order with
//!   their row masks), NG = BN / 4 groups per step, each row masked to its own
//!   selection; then one step over the block's tails (`4·n_vis(row) ..= pos`).
//!   The bitmap lives in the (then dead) indexer score sub-block.
//!
//! Keys below `cut` (= pos0 for a quantized cache without `own`, else none)
//! come from the cache in its format; the chunk's own keys from the exact f16
//! copy `kvc`, as in `qsa_attend`. Same math as `qsa_attend`, other tiling:
//! not bit-identical (gated by the host-reference tests and KL).
//!
//! `GROUT_QWEN4_QSA_FA=0` keeps `qsa_attend` for prefill chunks.
#![allow(unused_assignments)]
#![allow(clippy::too_many_arguments)]

use super::super::config::{IDX_RATIO, IDX_TOPK, NUM_KV_HEADS};
use super::super::hint_free;
use super::{QsaCache, QsaScratch, kerr, own_eff};
use anyhow::{Result, anyhow};
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::tensor::Tensor;
use cutile::tile_kernel::{CompileOptions, TileKernel};

pub use qwen4_qsa_fa_kernels::{qsa_attend_fa, qsa_union_compact, qsa_union_scatter};

/// Tokens per `qsa_attend_fa` CTA (M = 8 BQ query rows).
pub const FA_BQ: usize = 8;
/// Keys per step.
pub const FA_BN: usize = 64;
/// Groups per `qsa_union_compact` step.
pub const UNION_BN: usize = 1024;

/// Whether prefill chunks (`t > SHORT_T_MAX`) use `qsa_attend_fa`
/// (`GROUT_QWEN4_QSA_FA=0`: `qsa_attend`).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GROUT_QWEN4_QSA_FA").map_or(true, |v| v != "0"))
}

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// Tile config (tuning: `GROUT_QWEN4_QSA_FA_BQ` / `_BN` / `_OPT=occ[,warps]`).
fn cfg() -> (usize, usize, CompileOptions) {
    static C: std::sync::OnceLock<(usize, usize, i32, i32)> = std::sync::OnceLock::new();
    let &(bq, bn, occ, warps) = C.get_or_init(|| {
        let (mut occ, mut warps) = (0, 0);
        if let Ok(v) = std::env::var("GROUT_QWEN4_QSA_FA_OPT") {
            let mut it = v.split(',').map(|x| x.trim().parse::<i32>().unwrap_or(0));
            occ = it.next().unwrap_or(0);
            warps = it.next().unwrap_or(0);
        }
        (env_usize("GROUT_QWEN4_QSA_FA_BQ", FA_BQ), env_usize("GROUT_QWEN4_QSA_FA_BN", FA_BN), occ, warps)
    });
    let mut o = CompileOptions::default();
    if occ > 0 {
        o = o.occupancy(occ);
    }
    if warps > 0 {
        o = o.num_worker_warps_per_cta(warps);
    }
    (bq, bn, o)
}

/// Union list capacity per block (`BQ × 512` groups, any BQ).
pub fn union_cap(bq: usize) -> usize {
    bq * IDX_TOPK
}

/// Elements of `QsaScratch::{ulist, umask}` (`[t_max / BQ, BQ × 512]`, the
/// same for every BQ that divides 16).
pub fn union_elems(t_max: usize) -> usize {
    t_max.next_multiple_of(16) * IDX_TOPK
}

/// The prefill attention of rows `0..t` into `sc.o16`: `dense` = every key
/// `<= pos`; else the selected groups in `sc.sel` (all rows written) plus
/// the tails.
pub fn attend(ctx: &ExecutionContext, sp: &Tensor<i32>, t: usize, cache: &QsaCache, sc: &QsaScratch, dense: bool) -> Result<()> {
    let (bq, bn, opts) = cfg();
    let nblk = t.div_ceil(bq);
    if !dense {
        union(ctx, sp, t, cache, sc, bq)?;
    }
    unsafe {
        q4pdl!(qsa_attend_fa(
            &*sc.o16,
            &*sc.q,
            &*cache.kv,
            &*cache.kv8,
            &*cache.kv8s,
            &*cache.kv4,
            &*cache.kv4s,
            &*sc.kvc,
            &*sc.ulist,
            &*sc.umask,
            &*sc.ucnt,
            &*sc.proj,
            sp,
            cache.max_seq() as i32,
            sc.t_max() as i32,
            dense as i32,
            union_cap(bq) as i32,
        )
        .generics(vec![
            bq.to_string(),
            (8 * bq).to_string(),
            bn.to_string(),
            (bn / IDX_RATIO).to_string(),
            cache.fmt.kv.code().to_string(),
            (own_eff(cache, t) as i32).to_string(),
        ])
        .compile_options(opts)
        .grid((nblk as u32, NUM_KV_HEADS as u32, 1)))
        .execute(ctx)
    }
    .map_err(kerr("qsa_attend_fa"))?;
    Ok(())
}

/// Union lists of every BQ-row block of `sel` rows `0..t`, in sub-blocks of
/// the score buffer's rows (the bitmap `[rows / BQ, groups]` reuses it).
fn union(ctx: &ExecutionContext, sp: &Tensor<i32>, t: usize, cache: &QsaCache, sc: &QsaScratch, bq: usize) -> Result<()> {
    let (sb, groups) = (sc.scores.shape()[0] as usize, sc.scores.shape()[1] as usize);
    debug_assert!(sb.is_multiple_of(bq) && groups == cache.max_seq().div_ceil(IDX_RATIO));
    let stream = ctx.get_cuda_stream();
    // SAFETY: an i32 view of the score buffer (same size, 4-byte elements);
    // it lives inside this call, `sc.scores` outlives it.
    let bm: Tensor<i32> = unsafe {
        Tensor::borrow_raw_parts(super::super::dptr(&sc.scores), sc.scores.context().clone(), vec![sb as i32, groups as i32], vec![groups as i32, 1])
    };
    let mut row0 = 0;
    while row0 < t {
        let rows = sb.min(t - row0);
        let blocks = rows.div_ceil(bq);
        // SAFETY: the scores of the last sub-block are dead (top-k ran);
        // `blocks * groups <= sb * groups` i32.
        unsafe { cutile::cuda_core::memset_d8_async(super::super::dptr(&sc.scores), 0, blocks * groups * 4, stream) }
            .map_err(|e| anyhow!("memset failed: {e:?}"))?;
        unsafe {
            q4pdl!(qsa_union_scatter(&bm, &*sc.sel, sp, hint_free(row0), groups as i32)
                .generics(vec![bq.to_string()])
                .grid((rows as u32, 1, 1)))
            .execute(ctx)
        }
        .map_err(kerr("qsa_union_scatter"))?;
        unsafe {
            q4pdl!(qsa_union_compact(
                &*sc.ulist,
                &*sc.umask,
                &*sc.ucnt,
                &bm,
                sp,
                hint_free(row0),
                groups as i32,
                union_cap(bq) as i32,
            )
            .generics(vec![bq.to_string(), UNION_BN.to_string()])
            .grid((blocks as u32, 1, 1)))
            .execute(ctx)
        }
        .map_err(kerr("qsa_union_compact"))?;
        row0 += rows;
    }
    Ok(())
}

#[cutile::module]
pub mod qwen4_qsa_fa_kernels {
    use cutile::core::*;

    fn sp_get(sp: &Tensor<i32, { [-1] }>, i: i32) -> i32 {
        let v: Tile<i32, { [1] }> = sp.partition(const_shape![1]).load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    fn imin(a: i32, b: i32) -> i32 {
        let t: Tile<i32, { [] }> = min_tile(scalar_to_tile(a), scalar_to_tile(b));
        tile_to_scalar(t)
    }

    fn sum_i32<const N: i32>(x: Tile<i32, { [N] }>) -> i32 {
        let s: Tile<i32, { [1] }> = reduce_sum(x, 0i32);
        tile_to_scalar(s.reshape(const_shape![]))
    }

    /// Masked gather of `[R, C]` from `base[row[r] * C + c]`, ordered after
    /// `tok` (PDL); dead rows zero.
    fn gather_rows_t<E: ElementType, const R: i32, const C: i32>(
        base: *const E,
        row: Tile<i32, { [R] }>,
        live: Tile<bool, { [R] }>,
        tok: Token,
    ) -> Tile<E, { [R, C] }> {
        let col: Tile<i32, { [C] }> = iota(const_shape![C]);
        let col2: Tile<i32, { [R, C] }> = col.reshape(const_shape![1, C]).broadcast(const_shape![R, C]);
        let row2: Tile<i32, { [R, C] }> = row.reshape(const_shape![R, 1]).broadcast(const_shape![R, C]);
        let cc: Tile<i32, { [R, C] }> = broadcast_scalar(C, const_shape![R, C]);
        let off: Tile<i32, { [R, C] }> = row2 * cc + col2;
        let live2: Tile<bool, { [R, C] }> = live.reshape(const_shape![R, 1]).broadcast(const_shape![R, C]);
        let b: PointerTile<*const E, { [] }> = pointer_to_tile(base);
        let b1: PointerTile<*const E, { [1, 1] }> = b.reshape(const_shape![1, 1]);
        let b2: PointerTile<*const E, { [R, C] }> = b1.broadcast(const_shape![R, C]);
        let pc: PointerTile<*const E, { [R, C] }> = addptr_tile(b2, off);
        // SAFETY: live rows are inside the tensor behind `base`.
        let (x, _t): (Tile<E, { [R, C] }>, Token) =
            unsafe { load_ptr_tko(pc, ordering::Relaxed, Some(scope::Device), Some(live2), None, Some(tok), Latency::<0>) };
        x
    }

    /// Packed e2m1 pairs (low nibble = even element) to f16 (exact), as
    /// `qwen4_qsa_kernels::e2m1_to_f16`.
    fn e2m1_to_f16<const R: i32>(c: Tile<u8, { [R, 128] }>) -> Tile<f16, { [R, 256] }> {
        let x: Tile<i32, { [R, 128] }> = exti(c);
        let c15: Tile<i32, { [R, 128] }> = constant(15i32, const_shape![R, 128]);
        let c4: Tile<i32, { [R, 128] }> = constant(4i32, const_shape![R, 128]);
        let lo: Tile<i32, { [R, 128] }> = x & c15;
        let hi: Tile<i32, { [R, 128] }> = (x >> c4) & c15;
        let n: Tile<i32, { [R, 128, 2] }> =
            cat(lo.reshape(const_shape![R, 128, 1]), hi.reshape(const_shape![R, 128, 1]), 2i32);
        let n: Tile<i32, { [R, 256] }> = n.reshape(const_shape![R, 256]);
        let k1: Tile<i32, { [R, 256] }> = constant(1i32, const_shape![R, 256]);
        let k2: Tile<i32, { [R, 256] }> = constant(2i32, const_shape![R, 256]);
        let k7: Tile<i32, { [R, 256] }> = constant(7i32, const_shape![R, 256]);
        let k8: Tile<i32, { [R, 256] }> = constant(8i32, const_shape![R, 256]);
        let k9: Tile<i32, { [R, 256] }> = constant(9i32, const_shape![R, 256]);
        let k10: Tile<i32, { [R, 256] }> = constant(10i32, const_shape![R, 256]);
        let k12: Tile<i32, { [R, 256] }> = constant(12i32, const_shape![R, 256]);
        let k14: Tile<i32, { [R, 256] }> = constant(14i32, const_shape![R, 256]);
        let half: Tile<i32, { [R, 256] }> = constant(14336i32, const_shape![R, 256]);
        let z: Tile<i32, { [R, 256] }> = constant(0i32, const_shape![R, 256]);
        let m: Tile<i32, { [R, 256] }> = n & k7;
        let norm: Tile<i32, { [R, 256] }> = (((m >> k1) + k14) << k10) + ((m & k1) << k9);
        let mag: Tile<i32, { [R, 256] }> = select(ge_tile(m, k2), norm, select(eq_tile(m, k1), half, z));
        let bits: Tile<i32, { [R, 256] }> = mag + ((n & k8) << k12);
        let b16: Tile<i16, { [R, 256] }> = trunci(bits, overflow::NoUnsignedWrap);
        bitcast(b16)
    }

    /// `[R, 256]` f16 K or V rows `row` (live rows; others zero) of a cache
    /// in format KVF (as `qwen4_qsa_kernels::load_kv`, token-ordered).
    fn load_kv_t<const R: i32, const KVF: i32>(
        kv: &Tensor<f16, { [-1, -1, -1] }>,
        kv8: &Tensor<i8, { [-1, -1, -1] }>,
        kv8s: &Tensor<f16, { [-1, -1, -1] }>,
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        row: Tile<i32, { [R] }>,
        live: Tile<bool, { [R] }>,
        tok: Token,
    ) -> Tile<f16, { [R, 256] }> {
        let zf: Tile<f32, { [R, 256] }> = constant(0.0f32, const_shape![R, 256]);
        let zero: Tile<f16, { [R, 256] }> = convert_tile(zf);
        let mut x: Tile<f16, { [R, 256] }> = zero;
        if KVF == 0i32 {
            x = gather_rows_t::<f16, R, 256>(kv.as_ptr(), row, live, tok);
        }
        if KVF == 1i32 {
            let c: Tile<i8, { [R, 256] }> = gather_rows_t::<i8, R, 256>(kv8.as_ptr(), row, live, tok);
            let d: Tile<f16, { [R, 4] }> = gather_rows_t::<f16, R, 4>(kv8s.as_ptr(), row, live, tok);
            let c3: Tile<i8, { [R, 4, 64] }> = c.reshape(const_shape![R, 4, 64]);
            let cf: Tile<f16, { [R, 4, 64] }> = convert_tile(c3);
            let v: Tile<f16, { [R, 4, 64] }> = cf * d.reshape(const_shape![R, 4, 1]).broadcast(const_shape![R, 4, 64]);
            x = v.reshape(const_shape![R, 256]);
        }
        if KVF == 2i32 {
            let c: Tile<u8, { [R, 128] }> = gather_rows_t::<u8, R, 128>(kv4.as_ptr(), row, live, tok);
            let sb: Tile<u8, { [R, 16] }> = gather_rows_t::<u8, R, 16>(kv4s.as_ptr(), row, live, tok);
            let cf: Tile<f16, { [R, 256] }> = e2m1_to_f16::<R>(c);
            let s8: Tile<f8e4m3fn, { [R, 16] }> = bitcast(sb);
            let sf: Tile<f16, { [R, 16] }> = convert_tile(s8);
            let c3: Tile<f16, { [R, 16, 16] }> = cf.reshape(const_shape![R, 16, 16]);
            let v: Tile<f16, { [R, 16, 16] }> = c3 * sf.reshape(const_shape![R, 16, 1]).broadcast(const_shape![R, 16, 16]);
            x = v.reshape(const_shape![R, 256]);
        }
        let live2: Tile<bool, { [R, 256] }> = live.reshape(const_shape![R, 1]).broadcast(const_shape![R, 256]);
        select(live2, x, zero)
    }

    /// K or V (`w` = 0 / 1) of kv head `kvh` at positions `kpos` (`valid`
    /// lanes): positions `< cut` from the cache, the rest from the chunk's
    /// exact copy `kvc` (rows `pos − cut`).
    fn load_keys<const BN: i32, const KVF: i32, const OWN: i32>(
        kv: &Tensor<f16, { [-1, -1, -1] }>,
        kv8: &Tensor<i8, { [-1, -1, -1] }>,
        kv8s: &Tensor<f16, { [-1, -1, -1] }>,
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        kvc: &Tensor<f16, { [-1, -1, -1] }>,
        kps: Tile<i32, { [BN] }>,
        valid: Tile<bool, { [BN] }>,
        blk: i32,
        cut: i32,
        max_seq: i32,
        t_max: i32,
        tok: Token,
    ) -> Tile<f16, { [BN, 256] }> {
        let zero_n: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
        let cut_t: Tile<i32, { [BN] }> = broadcast_scalar(cut, const_shape![BN]);
        let one_n: Tile<i32, { [BN] }> = constant(1i32, const_shape![BN]);
        let in_cache: Tile<bool, { [BN] }> = valid & lt_tile(kps, cut_t);
        let n_cache: i32 = sum_i32::<BN>(select(in_cache, one_n, zero_n));
        let zf: Tile<f32, { [BN, 256] }> = constant(0.0f32, const_shape![BN, 256]);
        let mut x: Tile<f16, { [BN, 256] }> = convert_tile(zf);
        if n_cache > 0i32 {
            let row: Tile<i32, { [BN] }> = kps + broadcast_scalar(blk * max_seq, const_shape![BN]);
            x = load_kv_t::<BN, KVF>(kv, kv8, kv8s, kv4, kv4s, row, in_cache, tok);
        }
        if KVF != 0i32 {
            if OWN == 0i32 {
                let in_chunk: Tile<bool, { [BN] }> = valid & ge_tile(kps, cut_t);
                let n_in: i32 = sum_i32::<BN>(select(in_chunk, one_n, zero_n));
                if n_in > 0i32 {
                    let crow: Tile<i32, { [BN] }> = kps - cut_t + broadcast_scalar(blk * t_max, const_shape![BN]);
                    let crow: Tile<i32, { [BN] }> = select(in_chunk, crow, zero_n);
                    let xc: Tile<f16, { [BN, 256] }> = gather_rows_t::<f16, BN, 256>(kvc.as_ptr(), crow, in_chunk, tok);
                    let ic2: Tile<bool, { [BN, 256] }> = in_chunk.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, 256]);
                    x = select(ic2, xc, x);
                }
            }
        }
        x
    }

    /// K or V of the aligned key tile `jt` (positions `jt·BN ..`): partition
    /// loads when the tile lies wholly in the cache (`< cut`) or wholly in
    /// the chunk with `pos0 % BN == 0` (`kvc` tile `(jt·BN − pos0) / BN`),
    /// else `load_keys`. Positions past `p_last` may hold stale (finite)
    /// rows: the caller masks them.
    fn load_tile<const BN: i32, const KVF: i32, const OWN: i32>(
        kv: &Tensor<f16, { [-1, -1, -1] }>,
        kv8: &Tensor<i8, { [-1, -1, -1] }>,
        kv8s: &Tensor<f16, { [-1, -1, -1] }>,
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        kvc: &Tensor<f16, { [-1, -1, -1] }>,
        jt: i32,
        kps: Tile<i32, { [BN] }>,
        valid: Tile<bool, { [BN] }>,
        blk: i32,
        pos0: i32,
        cut: i32,
        max_seq: i32,
        t_max: i32,
        tok: Token,
    ) -> Tile<f16, { [BN, 256] }> {
        let lo: i32 = jt * BN;
        let zf: Tile<f32, { [BN, 256] }> = constant(0.0f32, const_shape![BN, 256]);
        let mut x: Tile<f16, { [BN, 256] }> = convert_tile(zf);
        let mut done: i32 = 0i32;
        if lo + BN <= cut {
            if KVF == 0i32 {
                let k3: Tile<f16, { [1, BN, 256] }> = kv.partition(const_shape![1, BN, 256]).load([blk, jt, 0i32]);
                x = k3.reshape(const_shape![BN, 256]);
            }
            if KVF == 1i32 {
                let c3: Tile<i8, { [1, BN, 256] }> = kv8.partition(const_shape![1, BN, 256]).load([blk, jt, 0i32]);
                let d3: Tile<f16, { [1, BN, 4] }> = kv8s.partition(const_shape![1, BN, 4]).load([blk, jt, 0i32]);
                let c: Tile<i8, { [BN, 4, 64] }> = c3.reshape(const_shape![BN, 4, 64]);
                let cf: Tile<f16, { [BN, 4, 64] }> = convert_tile(c);
                let d: Tile<f16, { [BN, 4, 1] }> = d3.reshape(const_shape![BN, 4, 1]);
                let v: Tile<f16, { [BN, 4, 64] }> = cf * d.broadcast(const_shape![BN, 4, 64]);
                x = v.reshape(const_shape![BN, 256]);
            }
            if KVF == 2i32 {
                let c3: Tile<u8, { [1, BN, 128] }> = kv4.partition(const_shape![1, BN, 128]).load([blk, jt, 0i32]);
                let s3: Tile<u8, { [1, BN, 16] }> = kv4s.partition(const_shape![1, BN, 16]).load([blk, jt, 0i32]);
                let cf: Tile<f16, { [BN, 256] }> = e2m1_to_f16::<BN>(c3.reshape(const_shape![BN, 128]));
                let s8: Tile<f8e4m3fn, { [BN, 16] }> = bitcast(s3.reshape(const_shape![BN, 16]));
                let sf: Tile<f16, { [BN, 16] }> = convert_tile(s8);
                let c3f: Tile<f16, { [BN, 16, 16] }> = cf.reshape(const_shape![BN, 16, 16]);
                let v: Tile<f16, { [BN, 16, 16] }> =
                    c3f * sf.reshape(const_shape![BN, 16, 1]).broadcast(const_shape![BN, 16, 16]);
                x = v.reshape(const_shape![BN, 256]);
            }
            done = 1i32;
        }
        if KVF != 0i32 {
            if OWN == 0i32 {
                if lo >= cut {
                    if pos0 % BN == 0i32 {
                        let k3: Tile<f16, { [1, BN, 256] }> =
                            kvc.partition(const_shape![1, BN, 256]).load([blk, (lo - pos0) / BN, 0i32]);
                        x = k3.reshape(const_shape![BN, 256]);
                        done = 1i32;
                    }
                }
            }
        }
        if done == 0i32 {
            x = load_keys::<BN, KVF, OWN>(kv, kv8, kv8s, kv4, kv4s, kvc, kps, valid, blk, cut, max_seq, t_max, tok);
        }
        x
    }

    /// Token-blocked prefill attention (module doc). Grid: (⌈T/BQ⌉, 2).
    /// `M = 8 BQ`, `NG = BN / 4`.
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_attend_fa<const BQ: i32, const M: i32, const BN: i32, const NG: i32, const KVF: i32, const OWN: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        q: &Tensor<f16, { [-1, -1] }>,
        kv: &Tensor<f16, { [-1, -1, -1] }>,
        kv8: &Tensor<i8, { [-1, -1, -1] }>,
        kv8s: &Tensor<f16, { [-1, -1, -1] }>,
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        kvc: &Tensor<f16, { [-1, -1, -1] }>,
        ulist: &Tensor<i32, { [-1] }>,
        umask: &Tensor<i32, { [-1] }>,
        ucnt: &Tensor<i32, { [-1] }>,
        proj: &Tensor<f32, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        max_seq: i32,
        t_max: i32,
        dense: i32,
        cap: i32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(gtok); q.set_token(gtok); kv.set_token(gtok); kv8.set_token(gtok); kv8s.set_token(gtok); kv4.set_token(gtok); kv4s.set_token(gtok); kvc.set_token(gtok); ulist.set_token(gtok); umask.set_token(gtok); ucnt.set_token(gtok); proj.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let t_len: i32 = sp_get(step, 1i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let qb: i32 = pid.0;
        let kvh: i32 = pid.1;
        let t0: i32 = qb * BQ;
        let t_last: i32 = imin(t0 + BQ - 1i32, t_len - 1i32);
        let p_last: i32 = pos0 + t_last;
        let mut cut: i32 = 2147483647i32;
        if KVF != 0i32 {
            if OWN == 0i32 {
                cut = pos0;
            }
        }

        let q2: Tile<f16, { [BQ, 2048] }> = q.partition(const_shape![BQ, 2048]).load([qb, kvh]);
        let qm: Tile<f16, { [M, 256] }> = q2.reshape(const_shape![M, 256]);

        // Row r = token r / 8, head r % 8.
        let ri: Tile<i32, { [M] }> = iota(const_shape![M]);
        let c3: Tile<i32, { [M] }> = constant(3i32, const_shape![M]);
        let rtok: Tile<i32, { [M] }> = ri >> c3;
        let prow: Tile<i32, { [M] }> = rtok + broadcast_scalar(pos0 + t0, const_shape![M]);
        let live: Tile<bool, { [M] }> = lt_tile(rtok + broadcast_scalar(t0, const_shape![M]), broadcast_scalar(t_len, const_shape![M]));
        let prow2: Tile<i32, { [M, BN] }> = prow.reshape(const_shape![M, 1]).broadcast(const_shape![M, BN]);
        let live2: Tile<bool, { [M, BN] }> = live.reshape(const_shape![M, 1]).broadcast(const_shape![M, BN]);
        let rtok2: Tile<i32, { [M, BN] }> = rtok.reshape(const_shape![M, 1]).broadcast(const_shape![M, BN]);
        // First tail position of each row: 4 · n_vis(row).
        let c2: Tile<i32, { [M] }> = constant(2i32, const_shape![M]);
        let one_m: Tile<i32, { [M] }> = constant(1i32, const_shape![M]);
        let tail0: Tile<i32, { [M] }> = ((prow + one_m) >> c2) << c2;
        let tail02: Tile<i32, { [M, BN] }> = tail0.reshape(const_shape![M, 1]).broadcast(const_shape![M, BN]);

        let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let zero_n: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
        let plast_n: Tile<i32, { [BN] }> = broadcast_scalar(p_last, const_shape![BN]);
        let zero_s: Tile<f32, { [M, BN] }> = constant(0.0f32, const_shape![M, BN]);
        let scale: Tile<f32, { [M, BN] }> = constant(0.0625f32, const_shape![M, BN]);
        let neg_s: Tile<f32, { [M, BN] }> = constant(-1.0e30f32, const_shape![M, BN]);
        let one_s: Tile<i32, { [M, BN] }> = constant(1i32, const_shape![M, BN]);
        let zero_si: Tile<i32, { [M, BN] }> = constant(0i32, const_shape![M, BN]);
        let gl: Tile<i32, { [NG] }> = iota(const_shape![NG]);
        let r4: Tile<i32, { [4] }> = iota(const_shape![4]);
        let r4b: Tile<i32, { [NG, 4] }> = r4.reshape(const_shape![1, 4]).broadcast(const_shape![NG, 4]);
        let c4g: Tile<i32, { [NG, 4] }> = constant(4i32, const_shape![NG, 4]);
        let neg_g: Tile<i32, { [NG] }> = constant(-1i32, const_shape![NG]);
        let zero_g: Tile<i32, { [NG] }> = constant(0i32, const_shape![NG]);

        let mut m: Tile<f32, { [M, 1] }> = constant(-1.0e30f32, const_shape![M, 1]);
        let mut l: Tile<f32, { [M, 1] }> = constant(0.0f32, const_shape![M, 1]);
        let mut acc: Tile<f32, { [M, 256] }> = constant(0.0f32, const_shape![M, 256]);

        let mut n_steps: i32 = p_last / BN + 1i32;
        let mut nu: i32 = 0i32;
        let mut n_main: i32 = 0i32;
        if dense == 0i32 {
            let uc: Tile<i32, { [1] }> = ucnt.partition(const_shape![1]).load([qb]);
            nu = tile_to_scalar(uc.reshape(const_shape![]));
            n_main = (nu + NG - 1i32) / NG;
            n_steps = n_main + 1i32;
        }
        if t0 >= t_len {
            n_steps = 0i32;
        }
        for js in 0i32..n_steps {
            let mut kpos: Tile<i32, { [BN] }> = lane + broadcast_scalar(js * BN, const_shape![BN]);
            let mut vis: Tile<bool, { [M, BN] }> = le_tile(kpos.reshape(const_shape![1, BN]).broadcast(const_shape![M, BN]), prow2);
            if dense == 0i32 {
                if js < n_main {
                    let gi: Tile<i32, { [NG] }> = gl + broadcast_scalar(js * NG, const_shape![NG]);
                    let gok: Tile<bool, { [NG] }> = lt_tile(gi, broadcast_scalar(nu, const_shape![NG]));
                    let uoff: Tile<i32, { [NG] }> = select(gok, gi + broadcast_scalar(qb * cap, const_shape![NG]), zero_g);
                    let ub: PointerTile<*const i32, { [] }> = pointer_to_tile(ulist.as_ptr());
                    let ub1: PointerTile<*const i32, { [1] }> = ub.reshape(const_shape![1]);
                    let ubn: PointerTile<*const i32, { [NG] }> = ub1.broadcast(const_shape![NG]);
                    let up: PointerTile<*const i32, { [NG] }> = addptr_tile(ubn, uoff);
                    // SAFETY: entries < nu of this block's list.
                    let (ids, _t1): (Tile<i32, { [NG] }>, Token) =
                        unsafe { load_ptr_tko(up, ordering::Relaxed, Some(scope::Device), Some(gok), None, Some(gtok), Latency::<0>) };
                    let mb: PointerTile<*const i32, { [] }> = pointer_to_tile(umask.as_ptr());
                    let mb1: PointerTile<*const i32, { [1] }> = mb.reshape(const_shape![1]);
                    let mbn: PointerTile<*const i32, { [NG] }> = mb1.broadcast(const_shape![NG]);
                    let mp: PointerTile<*const i32, { [NG] }> = addptr_tile(mbn, uoff);
                    let (msk, _t2): (Tile<i32, { [NG] }>, Token) =
                        unsafe { load_ptr_tko(mp, ordering::Relaxed, Some(scope::Device), Some(gok), None, Some(gtok), Latency::<0>) };
                    let ids: Tile<i32, { [NG] }> = select(gok, ids, neg_g);
                    let msk: Tile<i32, { [NG] }> = select(gok, msk, zero_g);
                    let ids2: Tile<i32, { [NG, 4] }> = ids.reshape(const_shape![NG, 1]).broadcast(const_shape![NG, 4]);
                    kpos = (ids2 * c4g + r4b).reshape(const_shape![BN]);
                    let msk_k: Tile<i32, { [BN] }> =
                        msk.reshape(const_shape![NG, 1]).broadcast(const_shape![NG, 4]).reshape(const_shape![BN]);
                    let msk2: Tile<i32, { [M, BN] }> = msk_k.reshape(const_shape![1, BN]).broadcast(const_shape![M, BN]);
                    let bit: Tile<i32, { [M, BN] }> = (msk2 >> rtok2) & one_s;
                    vis = ne_tile(bit, zero_si);
                } else {
                    // Tails: 4·n_vis(row) ..= pos(row), within the block's span.
                    let lo: i32 = ((pos0 + t0 + 1i32) / 4i32) * 4i32;
                    kpos = lane + broadcast_scalar(lo, const_shape![BN]);
                    let kp2: Tile<i32, { [M, BN] }> = kpos.reshape(const_shape![1, BN]).broadcast(const_shape![M, BN]);
                    vis = ge_tile(kp2, tail02) & le_tile(kp2, prow2);
                }
            }
            let valid: Tile<bool, { [BN] }> = ge_tile(kpos, zero_n) & le_tile(kpos, plast_n);
            let kps: Tile<i32, { [BN] }> = select(valid, kpos, zero_n);
            let vis: Tile<bool, { [M, BN] }> = vis & live2 & valid.reshape(const_shape![1, BN]).broadcast(const_shape![M, BN]);
            let zf: Tile<f32, { [BN, 256] }> = constant(0.0f32, const_shape![BN, 256]);
            let z16: Tile<f16, { [BN, 256] }> = convert_tile(zf);
            let mut kt: Tile<f16, { [BN, 256] }> = z16;
            let mut vt: Tile<f16, { [BN, 256] }> = z16;
            if dense == 1i32 {
                kt = load_tile::<BN, KVF, OWN>(kv, kv8, kv8s, kv4, kv4s, kvc, js, kps, valid, kvh, pos0, cut, max_seq, t_max, gtok);
                let v0: Tile<f16, { [BN, 256] }> =
                    load_tile::<BN, KVF, OWN>(kv, kv8, kv8s, kv4, kv4s, kvc, js, kps, valid, 2i32 + kvh, pos0, cut, max_seq, t_max, gtok);
                // Stale rows past p_last: zero (P is 0 there, but 0 · inf is NaN).
                let v2: Tile<bool, { [BN, 256] }> = valid.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, 256]);
                vt = select(v2, v0, z16);
            } else {
                kt = load_keys::<BN, KVF, OWN>(kv, kv8, kv8s, kv4, kv4s, kvc, kps, valid, kvh, cut, max_seq, t_max, gtok);
                vt = load_keys::<BN, KVF, OWN>(kv, kv8, kv8s, kv4, kv4s, kvc, kps, valid, 2i32 + kvh, cut, max_seq, t_max, gtok);
            }
            let s: Tile<f32, { [M, BN] }> = mma(qm, kt.transpose(), zero_s);
            let s: Tile<f32, { [M, BN] }> = select(vis, s * scale, neg_s);
            let smax: Tile<f32, { [M] }> = reduce_max(s, 1i32);
            let m_new: Tile<f32, { [M, 1] }> = max_tile(m, smax.reshape(const_shape![M, 1]));
            let pr: Tile<f32, { [M, BN] }> = exp(s - m_new.broadcast(const_shape![M, BN]));
            let pr: Tile<f32, { [M, BN] }> = select(vis, pr, zero_s);
            let alpha: Tile<f32, { [M, 1] }> = exp(m - m_new);
            let psum: Tile<f32, { [M] }> = reduce_sum(pr, 1i32);
            l = l * alpha + psum.reshape(const_shape![M, 1]);
            let p16: Tile<f16, { [M, BN] }> = convert_tile(pr);
            acc = acc * alpha.broadcast(const_shape![M, 256]);
            acc = mma(p16, vt, acc);
            m = m_new;
        }
        // Output × σ(gate): gate of (token t0 + r / 8, head 8 kvh + r % 8) at
        // proj[t, (8 kvh + h) * 512 + 256 + d].
        let zero_l: Tile<f32, { [M, 1] }> = constant(0.0f32, const_shape![M, 1]);
        let one_l: Tile<f32, { [M, 1] }> = constant(1.0f32, const_shape![M, 1]);
        let l: Tile<f32, { [M, 1] }> = select(gt_tile(l, zero_l), l, one_l);
        let o: Tile<f32, { [M, 256] }> = true_div(acc, l.broadcast(const_shape![M, 256]));
        let c7: Tile<i32, { [M] }> = constant(7i32, const_shape![M]);
        let hh: Tile<i32, { [M] }> = ri & c7;
        let c512: Tile<i32, { [M] }> = constant(512i32, const_shape![M]);
        let c9216: Tile<i32, { [M] }> = constant(9216i32, const_shape![M]);
        let trow: Tile<i32, { [M] }> = rtok + broadcast_scalar(t0, const_shape![M]);
        let roff: Tile<i32, { [M] }> =
            trow * c9216 + (hh + broadcast_scalar(kvh * 8i32, const_shape![M])) * c512 + broadcast_scalar(256i32, const_shape![M]);
        let cg: Tile<i32, { [256] }> = iota(const_shape![256]);
        let goff: Tile<i32, { [M, 256] }> = roff.reshape(const_shape![M, 1]).broadcast(const_shape![M, 256])
            + cg.reshape(const_shape![1, 256]).broadcast(const_shape![M, 256]);
        let gb: PointerTile<*const f32, { [] }> = pointer_to_tile(proj.as_ptr());
        let gb1: PointerTile<*const f32, { [1, 1] }> = gb.reshape(const_shape![1, 1]);
        let gb2: PointerTile<*const f32, { [M, 256] }> = gb1.broadcast(const_shape![M, 256]);
        let gp: PointerTile<*const f32, { [M, 256] }> = addptr_tile(gb2, goff);
        // SAFETY: rows < t_max (the grid covers ⌈t/BQ⌉·BQ ≤ t_max rows).
        let (gate, _tg): (Tile<f32, { [M, 256] }>, Token) =
            unsafe { load_ptr_tko(gp, ordering::Relaxed, Some(scope::Device), None, None, Some(gtok), Latency::<0>) };
        let one: Tile<f32, { [M, 256] }> = constant(1.0f32, const_shape![M, 256]);
        let zero: Tile<f32, { [M, 256] }> = constant(0.0f32, const_shape![M, 256]);
        let sig: Tile<f32, { [M, 256] }> = true_div(one, one + exp(zero - gate));
        let y16: Tile<f16, { [M, 256] }> = convert_tile(o * sig);
        let mut op = unsafe { out.partition_full_mut(const_shape![BQ, 2048]) };
        op.store(y16.reshape(const_shape![BQ, 2048]), [qb, kvh]);
    }

    /// Union bitmap: chunk row `t = row0 + r` sets bit `t % BQ` of
    /// `bm[r / BQ, g]` for every group `g` of `sel[t]` (`bm` zeroed first).
    /// Grid: (rows,).
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_union_scatter<const BQ: i32>(
        bm: &Tensor<i32, { [-1, -1] }>,
        sel: &Tensor<i32, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        row0: f32,
        groups: i32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { bm.set_token(gtok); sel.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let t_len: i32 = sp_get(step, 1i32);
        let row0: i32 = convert_scalar(row0);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let t: i32 = row0 + r;
        if t < t_len {
            let n_vis: i32 = (pos0 + t + 1i32) / 4i32;
            let n: i32 = imin(n_vis, 512i32);
            let ids: Tile<i32, { [1, 512] }> = sel.partition(const_shape![1, 512]).load([t, 0i32]);
            let ids: Tile<i32, { [512] }> = ids.reshape(const_shape![512]);
            let lane: Tile<i32, { [512] }> = iota(const_shape![512]);
            let zero: Tile<i32, { [512] }> = constant(0i32, const_shape![512]);
            let ok: Tile<bool, { [512] }> = lt_tile(lane, broadcast_scalar(n, const_shape![512])) & ge_tile(ids, zero);
            let off: Tile<i32, { [512] }> = select(ok, ids + broadcast_scalar((r / BQ) * groups, const_shape![512]), zero);
            let one: Tile<i32, { [512] }> = constant(1i32, const_shape![512]);
            let bit: Tile<i32, { [512] }> = one << broadcast_scalar(t % BQ, const_shape![512]);
            let b: PointerTile<*mut i32, { [] }> = pointer_to_tile(cast_mut(bm.as_ptr()));
            let b1: PointerTile<*mut i32, { [1] }> = b.reshape(const_shape![1]);
            let bn: PointerTile<*mut i32, { [512] }> = b1.broadcast(const_shape![512]);
            let ptrs: PointerTile<*mut i32, { [512] }> = addptr_tile(bn, off);
            // SAFETY: groups < n_vis <= `groups` columns of this block's row.
            let (_old, _t): (Tile<i32, { [512] }>, Token) =
                unsafe { atomic_rmw_tko(ptrs, bit, atomic::Or, ordering::Relaxed, scope::Device, Some(ok), Some(gtok)) };
        }
    }

    /// Ordered compaction of the union bitmap of block `b` (chunk rows
    /// `row0 + b·BQ ..`): set groups (ascending) → `ulist`, their row masks →
    /// `umask` (block `row0 / BQ + b`, `cap` per block), count → `ucnt`.
    /// Grid: (blocks,).
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_union_compact<const BQ: i32, const BN: i32>(
        ulist: &Tensor<i32, { [-1] }>,
        umask: &Tensor<i32, { [-1] }>,
        ucnt: &Tensor<i32, { [-1] }>,
        bm: &Tensor<i32, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        row0: f32,
        groups: i32,
        cap: i32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { ulist.set_token(gtok); umask.set_token(gtok); ucnt.set_token(gtok); bm.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let t_len: i32 = sp_get(step, 1i32);
        let row0: i32 = convert_scalar(row0);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = pid.0;
        let gb: i32 = row0 / BQ + b;
        let t_first: i32 = row0 + b * BQ;
        let mut n_vis: i32 = 0i32;
        if t_first < t_len {
            let t_last: i32 = imin(t_first + BQ - 1i32, t_len - 1i32);
            n_vis = (pos0 + t_last + 1i32) / 4i32;
        }
        let nch: i32 = (n_vis + BN - 1i32) / BN;
        let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let zero: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
        let one: Tile<i32, { [BN] }> = constant(1i32, const_shape![BN]);
        let bb: PointerTile<*const i32, { [] }> = pointer_to_tile(bm.as_ptr());
        let bb1: PointerTile<*const i32, { [1] }> = bb.reshape(const_shape![1]);
        let bbn: PointerTile<*const i32, { [BN] }> = bb1.broadcast(const_shape![BN]);
        let lb: PointerTile<*const i32, { [] }> = pointer_to_tile(ulist.as_ptr());
        let lb1: PointerTile<*const i32, { [1] }> = lb.reshape(const_shape![1]);
        let lbn: PointerTile<*const i32, { [BN] }> = lb1.broadcast(const_shape![BN]);
        let mb: PointerTile<*const i32, { [] }> = pointer_to_tile(umask.as_ptr());
        let mb1: PointerTile<*const i32, { [1] }> = mb.reshape(const_shape![1]);
        let mbn: PointerTile<*const i32, { [BN] }> = mb1.broadcast(const_shape![BN]);
        let mut base: i32 = 0i32;
        for jc in 0i32..nch {
            let gid: Tile<i32, { [BN] }> = lane + broadcast_scalar(jc * BN, const_shape![BN]);
            let inb: Tile<bool, { [BN] }> = lt_tile(gid, broadcast_scalar(n_vis, const_shape![BN]));
            let off: Tile<i32, { [BN] }> = select(inb, gid + broadcast_scalar(b * groups, const_shape![BN]), zero);
            let pc: PointerTile<*const i32, { [BN] }> = addptr_tile(bbn, off);
            // SAFETY: columns < n_vis <= groups of bitmap row b.
            let (x, _t): (Tile<i32, { [BN] }>, Token) =
                unsafe { load_ptr_tko(pc, ordering::Relaxed, Some(scope::Device), Some(inb), None, Some(gtok), Latency::<0>) };
            let nz: Tile<bool, { [BN] }> = inb & ne_tile(x, zero);
            let fi: Tile<i32, { [BN] }> = select(nz, one, zero);
            let incl: Tile<i32, { [BN] }> = scan_sum(fi, 0i32, reverse::Forward, 0i32);
            let dest: Tile<i32, { [BN] }> = incl - fi + broadcast_scalar(gb * cap + base, const_shape![BN]);
            let dest: Tile<i32, { [BN] }> = select(nz, dest, zero);
            let lp: PointerTile<*const i32, { [BN] }> = addptr_tile(lbn, dest);
            let lpm: PointerTile<*mut i32, { [BN] }> = cast_tile_mut(lp);
            // SAFETY: at most BQ·512 = cap set groups per block.
            let _s1: Token =
                unsafe { store_ptr_tko(lpm, gid, ordering::Relaxed, Some(scope::Device), Some(nz), Some(gtok), Latency::<0>) };
            let mp: PointerTile<*const i32, { [BN] }> = addptr_tile(mbn, dest);
            let mpm: PointerTile<*mut i32, { [BN] }> = cast_tile_mut(mp);
            let _s2: Token =
                unsafe { store_ptr_tko(mpm, x, ordering::Relaxed, Some(scope::Device), Some(nz), Some(gtok), Latency::<0>) };
            base = base + sum_i32::<BN>(fi);
        }
        let c: Tile<i32, { [1] }> = broadcast_scalar(base, const_shape![1]);
        let mut cp = unsafe { ucnt.partition_full_mut(const_shape![1]) };
        cp.store(c, [gb]);
    }
}
