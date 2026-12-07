//! Streaming QSA indexer selection for prefill chunks at depth (PLAN_NEXT
//! §P.4, agent I). The materialized path (`qsa_scores` → `[rows, groups]`
//! f32 → `qsa_topk`, 8 radix passes re-reading every score row) took 55 ms
//! of a 242 ms prefill chunk at 256K. This path never writes score rows:
//!
//! 1. `qsa_idx_smax` grid (⌈rows/BT⌉, splits): the scores of BT rows against
//!    the split's pooled-key tiles (exactly `qsa_scores`'s ops, so the same
//!    f32 bits), reduced to the max key of every S consecutive groups
//!    ("sub-maxima", `[rows, ≤ SW]`).
//! 2. `qsa_idx_bound` grid (rows): L = the 512th largest sub-maximum (exact
//!    radix select in registers). Sub-maxima are actual keys, so at least 512
//!    keys are ≥ L: L ≤ τ (the row's 512th largest key). Keys > L lie in the
//!    ≤ 511 sub-blocks whose maximum is > L, so at most 511·S of them; keys ==
//!    L are capped at 512 per split (the lowest ids win ties, and a split's
//!    first 512 ties in id order contain every tie the row can need). Per
//!    split k the survivors are bounded by `u_k = S·#(sub-max > L) +
//!    min(512, S·#(sub-max ≥ L))`; the exclusive prefix of `u_k` gives each
//!    split a disjoint segment of the row's `512·(S + splits)` slots.
//! 3. `qsa_idx_filter` grid (⌈rows/BT⌉, splits): recomputes the same keys
//!    (the same function as stage 1) and
//!    writes the survivors (key > L, or key == L within the split's first 512
//!    ties) in id order into the split's segment, then the count.
//! 4. `qsa_idx_select` grid (rows): exact radix select over the survivors
//!    (segments read in split order = id order) and the ordered compaction
//!    of `qsa_topk`: every key > τ plus the lowest-id keys == τ, ascending,
//!    into `sel`. The survivors hold every key > τ and the lowest-id ties,
//!    so the selection equals `qsa_topk`'s on the same scores, ties included.
//!
//! The work buffers live in `QsaScratch::scores` (the score sub-block's
//! memory, dead in this path); rows run in sub-blocks that fit it. Used for
//! chunks with more than `SHORT_T_MAX` rows whose last row sees more than
//! `SW / 2` groups (`qsa_select`); shorter or shallower chunks keep the
//! materialized path (`qsa_select_scored`). `GROUT_QWEN4_QSA_STREAM=0` turns it off.
//!
//! Tuning (RTX 5090, 256K, 2048 rows, nsys PDL off, per 512-row sub-block):
//! occupancy 2 on all four kernels (128 regs) took smax / filter from 445 /
//! 468 us to 265 / 310 (bound 38, select 27); 16 splits beat 8 (more CTAs);
//! BT 32 or BN 64 / 256 and occupancy 3 / 4 were slower. The transposed
//! product `K · Qᵀ` (`[BN, BM]`, then transposed back or reduced in place)
//! was 25% faster but NOT bit-identical to `qsa_scores` (1-ulp key
//! differences; 2 changed rows in a 16K wikitext KL run): rejected, and the
//! exactness test checks every survivor's key bits. Skipping filter tiles whose sub-maxima are all < L
//! (sub-maxima kept apart from the survivors) was slower (349 us): the
//! per-tile check costs more than the mma it saves at 16 rows per tile.
//! The bound / select kernels avoid `[4096, 16]` and `[2048, 16]` compare
//! tiles: those made ptxas take > 7.6 GiB host RAM per variant.
#![allow(clippy::too_many_arguments)]

use super::super::config::{IDX_RATIO, IDX_TOPK};
use super::super::hint_free;
use super::{PREP_BT, QsaCache, QsaScratch, SCORE_BN, kerr};
use anyhow::{Result, ensure};
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::tensor::Tensor;
use cutile::tile_kernel::CompileOptions;
#[allow(unused_imports)]
use cutile::tile_kernel::TileKernel;

pub use qwen4_qsa_idx_kernels::{qsa_idx_bound, qsa_idx_filter, qsa_idx_select, qsa_idx_smax};

/// Sub-maxima per row (one `qsa_idx_bound` tile): S is the smallest power of
/// two >= 2 with `⌈groups / S⌉ <= SW`.
pub const SW: usize = 4096;
/// Largest split count (the `off` / `cnt` row width).
pub const NS: usize = 16;
/// Survivors per `qsa_idx_select` tile.
const SEL_BN: usize = 2048;

/// Tile config of `qsa_idx_smax` / `qsa_idx_filter` (tuning: env
/// `GROUT_QWEN4_IDX_BT` rows per CTA, `_BN` groups per score tile, `_NS`
/// most splits, `_OCC` occupancy hint; `_OCC_SEL` that of bound / select).
#[derive(Clone, Copy, Debug)]
struct Tune {
    bt: usize,
    bn: usize,
    ns: usize,
    occ: i32,
    occ_sel: i32,
}

fn tune() -> Tune {
    static T: std::sync::OnceLock<Tune> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        let e = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        Tune {
            bt: e("GROUT_QWEN4_IDX_BT", PREP_BT),
            bn: e("GROUT_QWEN4_IDX_BN", SCORE_BN),
            ns: e("GROUT_QWEN4_IDX_NS", 16).clamp(1, NS),
            occ: e("GROUT_QWEN4_IDX_OCC", 2) as i32,
            occ_sel: e("GROUT_QWEN4_IDX_OCC_SEL", 2) as i32,
        }
    })
}

/// `GROUT_QWEN4_QSA_STREAM=0`: prefill chunks keep `qsa_scores` + `qsa_topk`.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GROUT_QWEN4_QSA_STREAM").map_or(true, |v| v != "0"))
}

/// Whether `qsa_select` takes this path for a `t`-row chunk at `pos0`.
pub fn applies(pos0: usize, t: usize) -> bool {
    enabled() && t > super::SHORT_T_MAX && (pos0 + t) / IDX_RATIO > SW / 2
}

/// Launch plan of one chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Groups per sub-maximum.
    pub s: usize,
    /// Splits of the group tiles, and score tiles per split.
    pub nsplit: usize,
    pub tps: usize,
    /// Survivor slots per row: `512 · (s + nsplit)`, at least SW (the
    /// sub-maxima alias the survivor keys).
    pub cap: usize,
    /// Rows per sub-block (a multiple of 32).
    pub rows_sb: usize,
}

/// i32 words per row besides the survivors: L, then `off` and `cnt`.
const ROW_HDR: usize = 1 + 2 * NS;

/// The plan for a chunk whose last row sees `nvis_max` groups, with `words`
/// i32 words of work memory and `t` rows.
pub fn plan(nvis_max: usize, t: usize, words: usize) -> Plan {
    let tu = tune();
    let s = nvis_max.div_ceil(SW).next_power_of_two().max(2);
    let ntiles = nvis_max.div_ceil(tu.bn);
    let nsplit = tu.ns.min(ntiles.div_ceil(8)).max(1);
    let tps = ntiles.div_ceil(nsplit);
    let cap = (IDX_TOPK * (s + nsplit)).max(SW);
    // Survivor keys + ids (the sub-maxima alias the key block).
    let per_row = ROW_HDR + 2 * cap;
    let rows_sb = (words / per_row / 32 * 32).max(32).min(t.next_multiple_of(32));
    Plan {
        s,
        nsplit,
        tps,
        cap,
        rows_sb,
    }
}

/// Words a `rows_sb`-row sub-block of `p` takes (must fit the score buffer).
fn words_needed(p: &Plan) -> usize {
    p.rows_sb * (ROW_HDR + 2 * p.cap)
}

/// An i32 view of `len` words of the score buffer at word `at`.
///
/// # Safety
/// The view aliases `sc.scores`; callers keep it inside this module's calls.
unsafe fn view(sc: &QsaScratch, at: usize, shape: &[usize]) -> Tensor<i32> {
    let n: usize = shape.iter().product();
    debug_assert!(at + n <= sc.scores.shape().iter().map(|&x| x as usize).product::<usize>());
    let strides: Vec<i32> = match shape.len() {
        1 => vec![1],
        _ => vec![shape[1] as i32, 1],
    };
    unsafe {
        Tensor::borrow_raw_parts(
            super::super::dptr(&sc.scores) + (at * 4) as u64,
            sc.scores.context().clone(),
            shape.iter().map(|&x| x as i32).collect(),
            strides,
        )
    }
}

/// `sc.sel` rows `0..t` by the streaming path (module doc).
pub fn select(
    ctx: &ExecutionContext,
    sp: &Tensor<i32>,
    pos0: usize,
    t: usize,
    cache: &QsaCache,
    sc: &QsaScratch,
) -> Result<()> {
    select_stages(ctx, sp, pos0, t, cache, sc, 4)
}

/// `select` up to stage `upto` (1..=4; tests inspect the work buffers).
#[doc(hidden)]
pub fn select_stages(
    ctx: &ExecutionContext,
    sp: &Tensor<i32>,
    pos0: usize,
    t: usize,
    cache: &QsaCache,
    sc: &QsaScratch,
    upto: usize,
) -> Result<()> {
    let words = sc.scores.shape().iter().map(|&x| x as usize).product::<usize>();
    let p = plan((pos0 + t) / IDX_RATIO, t, words);
    ensure!(
        words_needed(&p) <= words,
        "qsa idx: plan {p:?} needs {} words, have {words}",
        words_needed(&p)
    );
    let ix8 = (cache.fmt.indexer_fp8 as i32).to_string();
    let tu = tune();
    let (bt, bn) = (tu.bt, tu.bn);
    ensure!(bn >= p.s && bt <= 32, "qsa idx: tile config {tu:?} for {p:?}");
    let mut opts = CompileOptions::default();
    if tu.occ > 0 {
        opts = opts.occupancy(tu.occ);
    }
    let mut opts_sel = CompileOptions::default();
    if tu.occ_sel > 0 {
        opts_sel = opts_sel.occupancy(tu.occ_sel);
    }
    ensure!(p.cap >= SW, "qsa idx: cap {} < {SW}", p.cap);
    let rs = p.rows_sb;
    // SAFETY: disjoint views of the score buffer, used only in this call.
    let (lb, off, cnt, skey, sid, smax) = unsafe {
        (
            view(sc, 0, &[rs]),
            view(sc, rs, &[rs, NS]),
            view(sc, rs * (1 + NS), &[rs, NS]),
            view(sc, rs * ROW_HDR, &[rs, p.cap]),
            view(sc, rs * (ROW_HDR + p.cap), &[rs, p.cap]),
            view(sc, rs * ROW_HDR, &[rs, SW]),
        )
    };
    let mut row0 = 0;
    // Equal sub-blocks (multiples of 32): a short last one idles the GPU.
    let nsb = t.div_ceil(rs);
    let even = t.div_ceil(nsb).next_multiple_of(32).min(rs);
    while row0 < t {
        let rows = even.min(t - row0);
        let blocks = rows.div_ceil(bt) as u32;
        unsafe {
            q4pdl!(
                qsa_idx_smax(
                    &smax,
                    &*sc.iq,
                    &*cache.pooled,
                    &*cache.pooled8,
                    sp,
                    hint_free(row0),
                    hint_free(rows),
                    hint_free(p.tps)
                )
                .generics(vec![
                    bt.to_string(),
                    (4 * bt).to_string(),
                    bn.to_string(),
                    p.s.to_string(),
                    (bn / p.s).to_string(),
                    ix8.clone()
                ])
                .compile_options(opts.clone())
                .grid((blocks, p.nsplit as u32, 1))
            )
            .execute(ctx)
        }
        .map_err(kerr("qsa_idx_smax"))?;
        if upto < 2 {
            return Ok(());
        }
        unsafe {
            q4pdl!(
                qsa_idx_bound(
                    &lb,
                    &off,
                    &cnt,
                    &smax,
                    sp,
                    hint_free(row0),
                    hint_free(p.s),
                    hint_free(p.tps * bn / p.s)
                )
                .generics(vec![SW.to_string(), (SW / 2).to_string(), NS.to_string()])
                .compile_options(opts_sel.clone())
                .grid((rows as u32, 1, 1))
            )
            .execute(ctx)
        }
        .map_err(kerr("qsa_idx_bound"))?;
        if upto < 3 {
            return Ok(());
        }
        unsafe {
            q4pdl!(
                qsa_idx_filter(
                    &skey,
                    &sid,
                    &cnt,
                    &lb,
                    &off,
                    &*sc.iq,
                    &*cache.pooled,
                    &*cache.pooled8,
                    sp,
                    hint_free(row0),
                    hint_free(rows),
                    hint_free(p.tps),
                    hint_free(p.cap),
                )
                .generics(vec![
                    bt.to_string(),
                    (4 * bt).to_string(),
                    bn.to_string(),
                    ix8.clone(),
                    NS.to_string()
                ])
                .compile_options(opts.clone())
                .grid((blocks, p.nsplit as u32, 1))
            )
            .execute(ctx)
        }
        .map_err(kerr("qsa_idx_filter"))?;
        if upto < 4 {
            return Ok(());
        }
        unsafe {
            q4pdl!(
                qsa_idx_select(&*sc.sel, &skey, &sid, &cnt, &off, sp, hint_free(row0), hint_free(p.cap))
                    .generics(vec![SEL_BN.to_string(), NS.to_string()])
                    .compile_options(opts_sel.clone())
                    .grid((rows as u32, 1, 1))
            )
            .execute(ctx)
        }
        .map_err(kerr("qsa_idx_select"))?;
        row0 += rows;
    }
    Ok(())
}

#[cutile::module]
pub mod qwen4_qsa_idx_kernels {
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

    /// Pooled-key tile j (`[BN, 128]`, f16; e4m3 converted exactly when
    /// IX8 == 1), as `qwen4_qsa_kernels::load_pooled`.
    fn load_pooled<const BN: i32, const IX8: i32>(
        pooled: &Tensor<f16, { [-1, -1] }>,
        pooled8: &Tensor<u8, { [-1, -1] }>,
        j: i32,
    ) -> Tile<f16, { [BN, 128] }> {
        let zf: Tile<f32, { [BN, 128] }> = constant(0.0f32, const_shape![BN, 128]);
        let mut k: Tile<f16, { [BN, 128] }> = convert_tile(zf);
        if IX8 == 0i32 {
            k = pooled.partition(const_shape![BN, 128]).load([j, 0i32]);
        } else {
            let kb: Tile<u8, { [BN, 128] }> = pooled8.partition(const_shape![BN, 128]).load([j, 0i32]);
            let k8: Tile<f8e4m3fn, { [BN, 128] }> = bitcast(kb);
            k = convert_tile(k8);
        }
        k
    }

    /// Chunk rows `row0 + tb*BT ..` of a block: visible groups per row and
    /// whether the row is live (inside the sub-block, sees > 512 groups).
    fn rows_of<const BT: i32>(pos0: i32, row0: i32, tb: i32, rows: i32) -> (Tile<i32, { [BT] }>, Tile<bool, { [BT] }>) {
        let rl: Tile<i32, { [BT] }> = iota(const_shape![BT]);
        let rl: Tile<i32, { [BT] }> = rl + broadcast_scalar(tb * BT, const_shape![BT]);
        let p1: Tile<i32, { [BT] }> = rl + broadcast_scalar(row0 + pos0 + 1i32, const_shape![BT]);
        let c4: Tile<i32, { [BT] }> = constant(4i32, const_shape![BT]);
        let c512: Tile<i32, { [BT] }> = constant(512i32, const_shape![BT]);
        let nvis: Tile<i32, { [BT] }> = p1 / c4;
        let live: Tile<bool, { [BT] }> = lt_tile(rl, broadcast_scalar(rows, const_shape![BT])) & gt_tile(nvis, c512);
        (nvis, live)
    }

    /// Integer keys `[BT, BN]` of row tile `[BT]` x group tile j: exactly
    /// `qsa_scores`'s ops (`Q · Kᵀ` mma, relu, `[BT, 4, BN]` head sum over
    /// dim 1, scale), so the same f32 bits (≥ 0; −0 → 0); −1 for groups
    /// past the row's visible count and for dead rows.
    fn idx_keys<const BT: i32, const BM: i32, const BN: i32, const IX8: i32>(
        q: Tile<f16, { [BM, 128] }>,
        pooled: &Tensor<f16, { [-1, -1] }>,
        pooled8: &Tensor<u8, { [-1, -1] }>,
        j: i32,
        nvis: Tile<i32, { [BT] }>,
        live: Tile<bool, { [BT] }>,
    ) -> Tile<i32, { [BT, BN] }> {
        let k: Tile<f16, { [BN, 128] }> = load_pooled::<BN, IX8>(pooled, pooled8, j);
        let zero: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        let s: Tile<f32, { [BM, BN] }> = mma(q, k.transpose(), zero);
        let s: Tile<f32, { [BM, BN] }> = max_tile(s, zero);
        let s3: Tile<f32, { [BT, 4, BN] }> = s.reshape(const_shape![BT, 4, BN]);
        let ss: Tile<f32, { [BT, BN] }> = reduce_sum(s3, 1i32);
        let sc: Tile<f32, { [BT, BN] }> = ss * constant(0.08838834764831845f32, const_shape![BT, BN]);
        let xi: Tile<i32, { [BT, BN] }> = bitcast(sc);
        let zi: Tile<i32, { [BT, BN] }> = constant(0i32, const_shape![BT, BN]);
        let key: Tile<i32, { [BT, BN] }> = max_tile(xi, zi);
        let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let gid: Tile<i32, { [BN] }> = lane + broadcast_scalar(j * BN, const_shape![BN]);
        let gid2: Tile<i32, { [BT, BN] }> = gid.reshape(const_shape![1, BN]).broadcast(const_shape![BT, BN]);
        let nv2: Tile<i32, { [BT, BN] }> = nvis.reshape(const_shape![BT, 1]).broadcast(const_shape![BT, BN]);
        let ok: Tile<bool, { [BT, BN] }> = lt_tile(gid2, nv2);
        let neg: Tile<i32, { [BT, BN] }> = constant(-1i32, const_shape![BT, BN]);
        let kk: Tile<i32, { [BT, BN] }> = select(ok, key, neg);
        let z1: Tile<i32, { [BT] }> = constant(0i32, const_shape![BT]);
        let m1: Tile<i32, { [BT] }> = constant(-1i32, const_shape![BT]);
        let lv: Tile<i32, { [BT] }> = select(live, z1, m1);
        let lv2: Tile<i32, { [BT, BN] }> = lv.reshape(const_shape![BT, 1]).broadcast(const_shape![BT, BN]);
        // Dead rows: −1.
        select(lt_tile(lv2, zi), neg, kk)
    }

    /// Stage 1: sub-maxima (max key of every S groups, −1 when none is
    /// visible) of chunk rows `row0 + tb*BT ..` over score tiles `k*tps ..`
    /// into `smax[r, j*NSUB ..]` (NSUB = BN / S). Blocks whose last row sees
    /// <= 512 groups do nothing. Grid: (⌈rows/BT⌉, splits).
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_idx_smax<
        const BT: i32,
        const BM: i32,
        const BN: i32,
        const S: i32,
        const NSUB: i32,
        const IX8: i32,
    >(
        smax: &Tensor<i32, { [-1, -1] }>,
        iq: &Tensor<f16, { [-1, -1] }>,
        pooled: &Tensor<f16, { [-1, -1] }>,
        pooled8: &Tensor<u8, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        row0: f32,
        rows: f32,
        tps: f32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe {
            smax.set_token(gtok);
            iq.set_token(gtok);
            pooled.set_token(gtok);
            pooled8.set_token(gtok);
            step.set_token(gtok);
        }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let row0: i32 = convert_scalar(row0);
        let rows: i32 = convert_scalar(rows);
        let tps: i32 = convert_scalar(tps);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tb: i32 = pid.0;
        let ks: i32 = pid.1;
        let nvis_hi: i32 = (pos0 + row0 + tb * BT + BT) / 4i32;
        if nvis_hi > 512i32 {
            let (nvis, live): (Tile<i32, { [BT] }>, Tile<bool, { [BT] }>) = rows_of::<BT>(pos0, row0, tb, rows);
            let ntl: i32 = (nvis_hi + BN - 1i32) / BN;
            let jlo: i32 = ks * tps;
            let jhi: i32 = imin(jlo + tps, ntl);
            let q: Tile<f16, { [BT, 512] }> = iq.partition(const_shape![BT, 512]).load([row0 / BT + tb, 0i32]);
            let q: Tile<f16, { [BM, 128] }> = q.reshape(const_shape![BM, 128]);
            let mut out = unsafe { smax.partition_full_mut(const_shape![BT, NSUB]) };
            for j in jlo..jhi {
                let key: Tile<i32, { [BT, BN] }> = idx_keys::<BT, BM, BN, IX8>(q, pooled, pooled8, j, nvis, live);
                let k3: Tile<i32, { [BT, NSUB, S] }> = key.reshape(const_shape![BT, NSUB, S]);
                let m: Tile<i32, { [BT, NSUB] }> = reduce_max(k3, 2i32);
                out.store(m, [tb, j]);
            }
        }
    }

    /// Radix search over one in-register key tile (keys < 0 never count):
    /// the 512th largest key τ (8 passes of 4 bits, 16 thresholds each);
    /// 0 when fewer than 512 keys are >= 0. As `qwen4_qsa_kernels::
    /// radix_select_tile`.
    fn radix_tau<const BN: i32>(key: Tile<i32, { [BN] }>) -> i32 {
        let thr: Tile<i32, { [16] }> = iota(const_shape![16]);
        let one16: Tile<i32, { [16] }> = constant(1i32, const_shape![16]);
        let zero16: Tile<i32, { [16] }> = constant(0i32, const_shape![16]);
        let big16: Tile<i32, { [16] }> = constant(2147483647i32, const_shape![16]);
        let k16: Tile<i32, { [16] }> = constant(512i32, const_shape![16]);
        let one2: Tile<i32, { [BN, 16] }> = constant(1i32, const_shape![BN, 16]);
        let zero2: Tile<i32, { [BN, 16] }> = constant(0i32, const_shape![BN, 16]);
        let key2: Tile<i32, { [BN, 16] }> = key.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, 16]);
        let mut tau: i32 = 0i32;
        let mut step: i32 = 268435456i32;
        for _pass in 0i32..8i32 {
            let cand: Tile<i32, { [16] }> =
                broadcast_scalar(tau, const_shape![16]) + thr * broadcast_scalar(step, const_shape![16]);
            let cand: Tile<i32, { [16] }> = select(lt_tile(cand, zero16), big16, cand);
            let cand2: Tile<i32, { [BN, 16] }> = cand.reshape(const_shape![1, 16]).broadcast(const_shape![BN, 16]);
            let ge: Tile<i32, { [BN, 16] }> = select(ge_tile(key2, cand2), one2, zero2);
            let cnt: Tile<i32, { [16] }> = reduce_sum(ge, 0i32);
            let ok: Tile<bool, { [16] }> = ge_tile(cnt, k16) & ge_tile(thr, one16);
            let num: i32 = sum_i32::<16>(select(ok, one16, zero16));
            tau = tau + num * step;
            step = step / 16i32;
        }
        tau
    }

    /// `radix_tau` over the two halves `a`, `b` of a key row.
    fn radix_tau2<const HB: i32>(a: Tile<i32, { [HB] }>, b: Tile<i32, { [HB] }>) -> i32 {
        let thr: Tile<i32, { [16] }> = iota(const_shape![16]);
        let one16: Tile<i32, { [16] }> = constant(1i32, const_shape![16]);
        let zero16: Tile<i32, { [16] }> = constant(0i32, const_shape![16]);
        let big16: Tile<i32, { [16] }> = constant(2147483647i32, const_shape![16]);
        let k16: Tile<i32, { [16] }> = constant(512i32, const_shape![16]);
        let one2: Tile<i32, { [HB, 16] }> = constant(1i32, const_shape![HB, 16]);
        let zero2: Tile<i32, { [HB, 16] }> = constant(0i32, const_shape![HB, 16]);
        let a2: Tile<i32, { [HB, 16] }> = a.reshape(const_shape![HB, 1]).broadcast(const_shape![HB, 16]);
        let b2: Tile<i32, { [HB, 16] }> = b.reshape(const_shape![HB, 1]).broadcast(const_shape![HB, 16]);
        let mut tau: i32 = 0i32;
        let mut step: i32 = 268435456i32;
        for _pass in 0i32..8i32 {
            let cand: Tile<i32, { [16] }> =
                broadcast_scalar(tau, const_shape![16]) + thr * broadcast_scalar(step, const_shape![16]);
            let cand: Tile<i32, { [16] }> = select(lt_tile(cand, zero16), big16, cand);
            let cand2: Tile<i32, { [HB, 16] }> = cand.reshape(const_shape![1, 16]).broadcast(const_shape![HB, 16]);
            let ca: Tile<i32, { [16] }> = reduce_sum(select(ge_tile(a2, cand2), one2, zero2), 0i32);
            let cb: Tile<i32, { [16] }> = reduce_sum(select(ge_tile(b2, cand2), one2, zero2), 0i32);
            let ok: Tile<bool, { [16] }> = ge_tile(ca + cb, k16) & ge_tile(thr, one16);
            let num: i32 = sum_i32::<16>(select(ok, one16, zero16));
            tau = tau + num * step;
            step = step / 16i32;
        }
        tau
    }

    /// Stage 2: row r's bound L (512th largest sub-maximum; ≤ the row's τ)
    /// into `lb[r]`, and each split's survivor segment start (exclusive
    /// prefix of `u_k = s·#(sub-max > L) + min(512, s·#(sub-max ≥ L))`,
    /// splits of `sps` sub-maxima) into `off[r, :]`; zeroes `cnt[r, :]`
    /// (splits past the launch's count stay 0). Rows that see <= 512 groups
    /// do nothing. Grid: (rows,).
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_idx_bound<const BN: i32, const HB: i32, const NS: i32>(
        lb: &Tensor<i32, { [-1] }>,
        off: &Tensor<i32, { [-1, -1] }>,
        cnt: &Tensor<i32, { [-1, -1] }>,
        smax: &Tensor<i32, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        row0: f32,
        s: f32,
        sps: f32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe {
            lb.set_token(gtok);
            off.set_token(gtok);
            cnt.set_token(gtok);
            smax.set_token(gtok);
            step.set_token(gtok);
        }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let row0: i32 = convert_scalar(row0);
        let s: i32 = convert_scalar(s);
        let sps: i32 = convert_scalar(sps);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let n_vis: i32 = (pos0 + row0 + r + 1i32) / 4i32;
        if n_vis > 512i32 {
            let n_sub: i32 = (n_vis + s - 1i32) / s;
            let x: Tile<i32, { [1, BN] }> = smax.partition(const_shape![1, BN]).load([r, 0i32]);
            let x: Tile<i32, { [BN] }> = x.reshape(const_shape![BN]);
            let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
            let neg: Tile<i32, { [BN] }> = constant(-1i32, const_shape![BN]);
            let key: Tile<i32, { [BN] }> = select(lt_tile(lane, broadcast_scalar(n_sub, const_shape![BN])), x, neg);
            let k2: Tile<i32, { [2, HB] }> = key.reshape(const_shape![2, HB]);
            let z: Tile<i32, { [] }> = scalar_to_tile(0i32);
            let ka: Tile<i32, { [1, HB] }> = extract(k2, [z, z]);
            let kb: Tile<i32, { [1, HB] }> = extract(k2, [scalar_to_tile(1i32), z]);
            let l: i32 = radix_tau2::<HB>(ka.reshape(const_shape![HB]), kb.reshape(const_shape![HB]));
            let seg: Tile<i32, { [BN] }> = lane / broadcast_scalar(sps, const_shape![BN]);
            let l1: Tile<i32, { [BN] }> = broadcast_scalar(l, const_shape![BN]);
            let one: Tile<i32, { [BN] }> = constant(1i32, const_shape![BN]);
            let zero: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
            let gt: Tile<bool, { [BN] }> = gt_tile(key, l1);
            let ge: Tile<bool, { [BN] }> = ge_tile(key, l1);
            let mut op = unsafe { off.partition_full_mut(const_shape![1, 1]) };
            let mut cp = unsafe { cnt.partition_full_mut(const_shape![1, 1]) };
            let z11: Tile<i32, { [1, 1] }> = constant(0i32, const_shape![1, 1]);
            let mut acc: i32 = 0i32;
            for k in 0i32..NS {
                let in_k: Tile<bool, { [BN] }> = eq_tile(seg, broadcast_scalar(k, const_shape![BN]));
                let cg: i32 = sum_i32::<BN>(select(in_k & gt, one, zero));
                let ce: i32 = sum_i32::<BN>(select(in_k & ge, one, zero));
                let u: i32 = s * cg + imin(s * ce, 512i32);
                op.store(broadcast_scalar(acc, const_shape![1, 1]), [r, k]);
                cp.store(z11, [r, k]);
                acc = acc + u;
            }
            let mut lp = unsafe { lb.partition_full_mut(const_shape![1]) };
            lp.store(broadcast_scalar(l, const_shape![1]), [r]);
        }
    }

    /// Row-wise inclusive prefix sums of `[R, C]`: a `scan_sum` along dim 0
    /// of the transpose (`scan_sum(x, 1, ..)` on the `[R, C]` tile scanned
    /// along dim 0).
    fn row_incl<const R: i32, const C: i32>(x: Tile<i32, { [R, C] }>) -> Tile<i32, { [R, C] }> {
        let xt: Tile<i32, { [C, R] }> = x.transpose();
        let st: Tile<i32, { [C, R] }> = scan_sum(xt, 0i32, reverse::Forward, 0i32);
        st.transpose()
    }

    /// Masked scatter of `[R, C]` i32 to `base[off]`, ordered after `tok`.
    fn scatter_2d<const R: i32, const C: i32>(
        base: *const i32,
        x: Tile<i32, { [R, C] }>,
        off: Tile<i32, { [R, C] }>,
        m: Tile<bool, { [R, C] }>,
        tok: Token,
    ) -> Token {
        let b: PointerTile<*const i32, { [] }> = pointer_to_tile(base);
        let b1: PointerTile<*const i32, { [1, 1] }> = b.reshape(const_shape![1, 1]);
        let bn: PointerTile<*const i32, { [R, C] }> = b1.broadcast(const_shape![R, C]);
        let pc: PointerTile<*const i32, { [R, C] }> = addptr_tile(bn, off);
        let pm: PointerTile<*mut i32, { [R, C] }> = cast_tile_mut(pc);
        // SAFETY: callers keep masked-in offsets inside the tensor.
        unsafe {
            store_ptr_tko(
                pm,
                x,
                ordering::Relaxed,
                Some(scope::Device),
                Some(m),
                Some(tok),
                Latency::<0>,
            )
        }
    }

    /// Masked scatter of `[N]` i32 to `base[off]`, ordered after `tok`.
    fn scatter_1d<const N: i32>(
        base: *const i32,
        x: Tile<i32, { [N] }>,
        off: Tile<i32, { [N] }>,
        m: Tile<bool, { [N] }>,
        tok: Token,
    ) -> Token {
        let b: PointerTile<*const i32, { [] }> = pointer_to_tile(base);
        let b1: PointerTile<*const i32, { [1] }> = b.reshape(const_shape![1]);
        let bn: PointerTile<*const i32, { [N] }> = b1.broadcast(const_shape![N]);
        let pc: PointerTile<*const i32, { [N] }> = addptr_tile(bn, off);
        let pm: PointerTile<*mut i32, { [N] }> = cast_tile_mut(pc);
        // SAFETY: callers keep masked-in offsets inside the tensor.
        unsafe {
            store_ptr_tko(
                pm,
                x,
                ordering::Relaxed,
                Some(scope::Device),
                Some(m),
                Some(tok),
                Latency::<0>,
            )
        }
    }

    /// Masked gather of `[N]` i32 from `base[off]` (others `fill`), ordered
    /// after `tok`.
    fn gather_1d<const N: i32>(
        base: *const i32,
        off: Tile<i32, { [N] }>,
        m: Tile<bool, { [N] }>,
        fill: i32,
        tok: Token,
    ) -> Tile<i32, { [N] }> {
        let b: PointerTile<*const i32, { [] }> = pointer_to_tile(base);
        let b1: PointerTile<*const i32, { [1] }> = b.reshape(const_shape![1]);
        let bn: PointerTile<*const i32, { [N] }> = b1.broadcast(const_shape![N]);
        let pc: PointerTile<*const i32, { [N] }> = addptr_tile(bn, off);
        // SAFETY: callers keep masked-in offsets inside the tensor.
        let (x, _t): (Tile<i32, { [N] }>, Token) = unsafe {
            load_ptr_tko(
                pc,
                ordering::Relaxed,
                Some(scope::Device),
                Some(m),
                None,
                Some(tok),
                Latency::<0>,
            )
        };
        select(m, x, broadcast_scalar(fill, const_shape![N]))
    }

    /// Stage 3: the survivors of chunk rows `row0 + tb*BT ..` over score
    /// tiles `k*tps ..` (keys > L, and keys == L while the split has taken
    /// fewer than 512 of them), in id order, into `skey` / `sid[r, off[r, k]
    /// ..]`; their count into `cnt[r, k]`. Grid: (⌈rows/BT⌉, splits).
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_idx_filter<const BT: i32, const BM: i32, const BN: i32, const IX8: i32, const NS: i32>(
        skey: &Tensor<i32, { [-1, -1] }>,
        sid: &Tensor<i32, { [-1, -1] }>,
        cnt: &Tensor<i32, { [-1, -1] }>,
        lb: &Tensor<i32, { [-1] }>,
        off: &Tensor<i32, { [-1, -1] }>,
        iq: &Tensor<f16, { [-1, -1] }>,
        pooled: &Tensor<f16, { [-1, -1] }>,
        pooled8: &Tensor<u8, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        row0: f32,
        rows: f32,
        tps: f32,
        cap: f32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe {
            skey.set_token(gtok);
            sid.set_token(gtok);
            cnt.set_token(gtok);
            lb.set_token(gtok);
            off.set_token(gtok);
            iq.set_token(gtok);
            pooled.set_token(gtok);
            pooled8.set_token(gtok);
            step.set_token(gtok);
        }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let row0: i32 = convert_scalar(row0);
        let rows: i32 = convert_scalar(rows);
        let tps: i32 = convert_scalar(tps);
        let cap: i32 = convert_scalar(cap);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tb: i32 = pid.0;
        let ks: i32 = pid.1;
        let nvis_hi: i32 = (pos0 + row0 + tb * BT + BT) / 4i32;
        if nvis_hi > 512i32 {
            let (nvis, live): (Tile<i32, { [BT] }>, Tile<bool, { [BT] }>) = rows_of::<BT>(pos0, row0, tb, rows);
            let ntl: i32 = (nvis_hi + BN - 1i32) / BN;
            let jlo: i32 = ks * tps;
            let jhi: i32 = imin(jlo + tps, ntl);
            let q: Tile<f16, { [BT, 512] }> = iq.partition(const_shape![BT, 512]).load([row0 / BT + tb, 0i32]);
            let q: Tile<f16, { [BM, 128] }> = q.reshape(const_shape![BM, 128]);
            let l: Tile<i32, { [BT] }> = lb.partition(const_shape![BT]).load([tb]);
            let o: Tile<i32, { [BT, NS] }> = off.partition(const_shape![BT, NS]).load([tb, 0i32]);
            let ksel: Tile<i32, { [NS] }> = iota(const_shape![NS]);
            let ksel2: Tile<i32, { [BT, NS] }> = ksel.reshape(const_shape![1, NS]).broadcast(const_shape![BT, NS]);
            let zns: Tile<i32, { [BT, NS] }> = constant(0i32, const_shape![BT, NS]);
            let o_k: Tile<i32, { [BT] }> = reduce_sum(
                select(eq_tile(ksel2, broadcast_scalar(ks, const_shape![BT, NS])), o, zns),
                1i32,
            );
            let rl: Tile<i32, { [BT] }> = iota(const_shape![BT]);
            let rl: Tile<i32, { [BT] }> = rl + broadcast_scalar(tb * BT, const_shape![BT]);
            // Segment start of each row: r * cap + off[r, k].
            let seg0: Tile<i32, { [BT] }> = rl * broadcast_scalar(cap, const_shape![BT]) + o_k;
            let l2: Tile<i32, { [BT, BN] }> = l.reshape(const_shape![BT, 1]).broadcast(const_shape![BT, BN]);
            let one: Tile<i32, { [BT, BN] }> = constant(1i32, const_shape![BT, BN]);
            let zero: Tile<i32, { [BT, BN] }> = constant(0i32, const_shape![BT, BN]);
            let k512: Tile<i32, { [BT, BN] }> = constant(512i32, const_shape![BT, BN]);
            let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
            let lane2: Tile<i32, { [BT, BN] }> = lane.reshape(const_shape![1, BN]).broadcast(const_shape![BT, BN]);
            let mut base: Tile<i32, { [BT] }> = constant(0i32, const_shape![BT]);
            let mut eqs: Tile<i32, { [BT] }> = constant(0i32, const_shape![BT]);
            let mut tok: Token = gtok;
            for j in jlo..jhi {
                // The same key computation as stage 1 (bit-identical keys).
                let key: Tile<i32, { [BT, BN] }> = idx_keys::<BT, BM, BN, IX8>(q, pooled, pooled8, j, nvis, live);
                let eqb: Tile<bool, { [BT, BN] }> = eq_tile(key, l2);
                let eqi: Tile<i32, { [BT, BN] }> = select(eqb, one, zero);
                let eq_incl: Tile<i32, { [BT, BN] }> = row_incl::<BT, BN>(eqi);
                let eqs2: Tile<i32, { [BT, BN] }> = eqs.reshape(const_shape![BT, 1]).broadcast(const_shape![BT, BN]);
                let eq_rank: Tile<i32, { [BT, BN] }> = eq_incl - eqi + eqs2;
                let take: Tile<bool, { [BT, BN] }> = gt_tile(key, l2) | (eqb & lt_tile(eq_rank, k512));
                let fi: Tile<i32, { [BT, BN] }> = select(take, one, zero);
                let f_incl: Tile<i32, { [BT, BN] }> = row_incl::<BT, BN>(fi);
                let sb: Tile<i32, { [BT] }> = seg0 + base;
                let b2: Tile<i32, { [BT, BN] }> = sb.reshape(const_shape![BT, 1]).broadcast(const_shape![BT, BN]);
                let dest: Tile<i32, { [BT, BN] }> = select(take, f_incl - fi + b2, zero);
                let gid: Tile<i32, { [BT, BN] }> = lane2 + broadcast_scalar(j * BN, const_shape![BT, BN]);
                let t1: Token = scatter_2d::<BT, BN>(skey.as_ptr(), key, dest, take, tok);
                let t2: Token = scatter_2d::<BT, BN>(sid.as_ptr(), gid, dest, take, t1);
                tok = t2;
                let nt: Tile<i32, { [BT] }> = reduce_sum(fi, 1i32);
                let ne: Tile<i32, { [BT] }> = reduce_sum(eqi, 1i32);
                base = base + nt;
                eqs = eqs + ne;
            }
            let ns_t: Tile<i32, { [BT] }> = broadcast_scalar(NS, const_shape![BT]);
            let coff: Tile<i32, { [BT] }> = rl * ns_t + broadcast_scalar(ks, const_shape![BT]);
            let inb: Tile<bool, { [BT] }> = lt_tile(rl, broadcast_scalar(rows, const_shape![BT]));
            let _c: Token = scatter_1d::<BT>(cnt.as_ptr(), base, coff, inb, tok);
        }
    }

    /// Survivor keys and ids of compacted tile jt of row r: compacted index
    /// i lives in split segment k (the last k with `ccum[k] <= i`) at `r*cap
    /// + off[k] + i − ccum[k]`. Lanes `>= total` get key −1.
    fn surv_load<const BN: i32, const NS: i32>(
        skey: &Tensor<i32, { [-1, -1] }>,
        sid: &Tensor<i32, { [-1, -1] }>,
        cnt: &Tensor<i32, { [-1, -1] }>,
        off: &Tensor<i32, { [-1, -1] }>,
        r: i32,
        jt: i32,
        total: i32,
        cap: i32,
        tok: Token,
    ) -> (Tile<i32, { [BN] }>, Tile<i32, { [BN] }>) {
        let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let idx: Tile<i32, { [BN] }> = lane + broadcast_scalar(jt * BN, const_shape![BN]);
        let ok: Tile<bool, { [BN] }> = lt_tile(idx, broadcast_scalar(total, const_shape![BN]));
        let zero: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
        let mut d: Tile<i32, { [BN] }> = zero;
        let mut ccum: i32 = 0i32;
        for k in 0i32..NS {
            let c: Tile<i32, { [1, 1] }> = cnt.partition(const_shape![1, 1]).load([r, k]);
            let o: Tile<i32, { [1, 1] }> = off.partition(const_shape![1, 1]).load([r, k]);
            let c: i32 = tile_to_scalar(c.reshape(const_shape![]));
            let o: i32 = tile_to_scalar(o.reshape(const_shape![]));
            d = select(
                ge_tile(idx, broadcast_scalar(ccum, const_shape![BN])),
                broadcast_scalar(o - ccum, const_shape![BN]),
                d,
            );
            ccum = ccum + c;
        }
        let addr: Tile<i32, { [BN] }> = select(ok, idx + d + broadcast_scalar(r * cap, const_shape![BN]), zero);
        let k: Tile<i32, { [BN] }> = gather_1d::<BN>(skey.as_ptr(), addr, ok, -1i32, tok);
        let id: Tile<i32, { [BN] }> = gather_1d::<BN>(sid.as_ptr(), addr, ok, 0i32, tok);
        (k, id)
    }

    /// Stage 4: row r's top-512 from its survivors (exact radix select, then
    /// every key > τ and the lowest-id keys == τ, ascending) into
    /// `sel[row0 + r]`, −1 padded; rows that see <= 512 groups select all of
    /// them. Grid: (rows,).
    #[cutile::entry(print_ir = false)]
    unsafe fn qsa_idx_select<const BN: i32, const NS: i32>(
        sel: &Tensor<i32, { [-1, -1] }>,
        skey: &Tensor<i32, { [-1, -1] }>,
        sid: &Tensor<i32, { [-1, -1] }>,
        cnt: &Tensor<i32, { [-1, -1] }>,
        off: &Tensor<i32, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        row0: f32,
        cap: f32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe {
            sel.set_token(gtok);
            skey.set_token(gtok);
            sid.set_token(gtok);
            cnt.set_token(gtok);
            off.set_token(gtok);
            step.set_token(gtok);
        }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let row0: i32 = convert_scalar(row0);
        let cap: i32 = convert_scalar(cap);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let t: i32 = row0 + r;
        let n_vis: i32 = (pos0 + t + 1i32) / 4i32;
        let l512: Tile<i32, { [512] }> = iota(const_shape![512]);
        let neg512: Tile<i32, { [512] }> = constant(-1i32, const_shape![512]);
        if n_vis <= 512i32 {
            let all: Tile<i32, { [512] }> =
                select(lt_tile(l512, broadcast_scalar(n_vis, const_shape![512])), l512, neg512);
            let mut op = unsafe { sel.partition_full_mut(const_shape![1, 512]) };
            op.store(all.reshape(const_shape![1, 512]), [t, 0i32]);
        } else {
            let c: Tile<i32, { [1, NS] }> = cnt.partition(const_shape![1, NS]).load([r, 0i32]);
            let c: Tile<i32, { [NS] }> = c.reshape(const_shape![NS]);
            let total: i32 = sum_i32::<NS>(c);
            let nt: i32 = (total + BN - 1i32) / BN;
            let one: Tile<i32, { [BN] }> = constant(1i32, const_shape![BN]);
            let zero: Tile<i32, { [BN] }> = constant(0i32, const_shape![BN]);
            let mut tau: i32 = 0i32;
            if nt == 1i32 {
                let (key, _id): (Tile<i32, { [BN] }>, Tile<i32, { [BN] }>) =
                    surv_load::<BN, NS>(skey, sid, cnt, off, r, 0i32, total, cap, gtok);
                tau = radix_tau::<BN>(key);
            } else {
                let thr: Tile<i32, { [16] }> = iota(const_shape![16]);
                let one16: Tile<i32, { [16] }> = constant(1i32, const_shape![16]);
                let zero16: Tile<i32, { [16] }> = constant(0i32, const_shape![16]);
                let big16: Tile<i32, { [16] }> = constant(2147483647i32, const_shape![16]);
                let k16: Tile<i32, { [16] }> = constant(512i32, const_shape![16]);
                let one2: Tile<i32, { [BN, 16] }> = constant(1i32, const_shape![BN, 16]);
                let zero2: Tile<i32, { [BN, 16] }> = constant(0i32, const_shape![BN, 16]);
                let mut stp: i32 = 268435456i32;
                for _pass in 0i32..8i32 {
                    let cand: Tile<i32, { [16] }> =
                        broadcast_scalar(tau, const_shape![16]) + thr * broadcast_scalar(stp, const_shape![16]);
                    let cand: Tile<i32, { [16] }> = select(lt_tile(cand, zero16), big16, cand);
                    let cand2: Tile<i32, { [BN, 16] }> =
                        cand.reshape(const_shape![1, 16]).broadcast(const_shape![BN, 16]);
                    let mut cn: Tile<i32, { [16] }> = zero16;
                    for jt in 0i32..nt {
                        let (key, _id): (Tile<i32, { [BN] }>, Tile<i32, { [BN] }>) =
                            surv_load::<BN, NS>(skey, sid, cnt, off, r, jt, total, cap, gtok);
                        let key2: Tile<i32, { [BN, 16] }> =
                            key.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, 16]);
                        let ge: Tile<i32, { [BN, 16] }> = select(ge_tile(key2, cand2), one2, zero2);
                        let cc: Tile<i32, { [16] }> = reduce_sum(ge, 0i32);
                        cn = cn + cc;
                    }
                    let ok: Tile<bool, { [16] }> = ge_tile(cn, k16) & ge_tile(thr, one16);
                    let num: i32 = sum_i32::<16>(select(ok, one16, zero16));
                    tau = tau + num * stp;
                    stp = stp / 16i32;
                }
            }
            let tau_t: Tile<i32, { [BN] }> = broadcast_scalar(tau, const_shape![BN]);
            let mut c_gt: i32 = 0i32;
            for jt in 0i32..nt {
                let (key, _id): (Tile<i32, { [BN] }>, Tile<i32, { [BN] }>) =
                    surv_load::<BN, NS>(skey, sid, cnt, off, r, jt, total, cap, gtok);
                c_gt = c_gt + sum_i32::<BN>(select(gt_tile(key, tau_t), one, zero));
            }
            let need_t: Tile<i32, { [BN] }> = broadcast_scalar(512i32 - c_gt, const_shape![BN]);
            // Ordered compaction of the survivors (ascending ids).
            let mut sbase: i32 = 0i32;
            let mut eq_seen: i32 = 0i32;
            let mut tok: Token = gtok;
            for jt in 0i32..nt {
                let (key, gid): (Tile<i32, { [BN] }>, Tile<i32, { [BN] }>) =
                    surv_load::<BN, NS>(skey, sid, cnt, off, r, jt, total, cap, gtok);
                let eqb: Tile<bool, { [BN] }> = eq_tile(key, tau_t);
                let eqi: Tile<i32, { [BN] }> = select(eqb, one, zero);
                let eq_incl: Tile<i32, { [BN] }> = scan_sum(eqi, 0i32, reverse::Forward, 0i32);
                let eq_rank: Tile<i32, { [BN] }> = eq_incl - eqi + broadcast_scalar(eq_seen, const_shape![BN]);
                let take: Tile<bool, { [BN] }> = gt_tile(key, tau_t) | (eqb & lt_tile(eq_rank, need_t));
                let fi: Tile<i32, { [BN] }> = select(take, one, zero);
                let f_incl: Tile<i32, { [BN] }> = scan_sum(fi, 0i32, reverse::Forward, 0i32);
                let dest: Tile<i32, { [BN] }> = f_incl - fi + broadcast_scalar(t * 512i32 + sbase, const_shape![BN]);
                let dest: Tile<i32, { [BN] }> = select(take, dest, zero);
                // SAFETY: at most 512 picks; taken lanes write sel[t, < 512].
                tok = scatter_1d::<BN>(sel.as_ptr(), gid, dest, take, tok);
                sbase = sbase + sum_i32::<BN>(fi);
                eq_seen = eq_seen + sum_i32::<BN>(eqi);
            }
            let pad: Tile<bool, { [512] }> = ge_tile(l512, broadcast_scalar(sbase, const_shape![512]));
            let o5: Tile<i32, { [512] }> = l512 + broadcast_scalar(t * 512i32, const_shape![512]);
            // SAFETY: row t of sel.
            let _s5: Token = scatter_1d::<512>(sel.as_ptr(), neg512, o5, pad, tok);
        }
    }
}
