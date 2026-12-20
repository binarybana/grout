//! FP8 prefill of trellis MLPs: e4m3 activations times trellis weights unpacked to e4m3, on the FP8 tensor cores (f32
//! accumulate). FP4 ([`super::fp4x2`]) cannot hold the decoded weights, integers of -30..=30 times a block scale; e4m3 holds
//! those up to 16 and the even ones exactly where the block scale is a power of two, and rounds by 2% rms otherwise.
//!
//! `a[r] ~= gs[r] · c[r]`, `c = e4m3(a · (1 / gs))`, `gs = amax|a| / 448` (1 for a zero row). One scale per row is enough: e4m3
//! has full precision down to 1 / 28672 of its largest value. Weights likewise with one scale per matrix
//! ([`super::trellis::PackedTrellisWeight::fp8_alpha`]).

use super::kernels::{BC, BR};
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::f8e4m3fn;
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;

#[cutile::module]
pub mod glimmer_fp8_kernels {
    use cutile::core::*;

    /// Quantizes f16 `x [rows, NCH · BC]`. Grid: (ceil(rows / BR), 1, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn glm_quant_fp8<const BR: i32, const BC: i32, const NCH: i32>(
        codes: &Tensor<f8e4m3fn, { [-1, -1] }>,
        gs: &Tensor<f32, { [-1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let xp = x.partition(const_shape![BR, BC]);
        let mut am: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        for c in 0i32..NCH {
            let xh: Tile<f16, { [BR, BC] }> = xp.load([r, c]);
            let xf: Tile<f32, { [BR, BC] }> = convert_tile(xh);
            let m: Tile<f32, { [BR] }> = reduce_max(absf(xf), 1i32);
            am = max_tile(am, m);
        }
        let den: Tile<f32, { [BR] }> = constant(448.0f32, const_shape![BR]);
        let zero: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        let one: Tile<f32, { [BR] }> = constant(1.0f32, const_shape![BR]);
        let g0: Tile<f32, { [BR] }> = am / den;
        let g: Tile<f32, { [BR] }> = select(gt_tile(g0, zero), g0, one);
        let mut gp = unsafe { gs.partition_full_mut(const_shape![BR]) };
        gp.store(g, [r]);
        let ig: Tile<f32, { [BR] }> = one / g;
        let ig2: Tile<f32, { [BR, 1] }> = ig.reshape(const_shape![BR, 1]);
        let igb: Tile<f32, { [BR, BC] }> = ig2.broadcast(const_shape![BR, BC]);
        let hi: Tile<f32, { [BR, BC] }> = constant(448.0f32, const_shape![BR, BC]);
        let lo: Tile<f32, { [BR, BC] }> = constant(-448.0f32, const_shape![BR, BC]);
        let mut cp = unsafe { codes.partition_full_mut(const_shape![BR, BC]) };
        for c in 0i32..NCH {
            let xh: Tile<f16, { [BR, BC] }> = xp.load([r, c]);
            let xf: Tile<f32, { [BR, BC] }> = convert_tile(xh);
            let v: Tile<f32, { [BR, BC] }> = min_tile(max_tile(xf * igb, lo), hi);
            let q: Tile<f8e4m3fn, { [BR, BC] }> = convert_tile(v);
            cp.store(q, [r, c]);
        }
    }

    /// `(m tile, n tile)` of this CTA in groups of `GM` m tiles, as `glimmer_fp4x2_kernels::coords`.
    fn coords<const GM: i32>() -> (i32, i32) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let nb: (i32, i32, i32) = get_num_tile_blocks();
        let n_n: i32 = nb.0;
        let lin: i32 = pid.1 * n_n + pid.0;
        let per_group: i32 = GM * n_n;
        let g: i32 = lin / per_group;
        let first_m: i32 = g * GM;
        let gsz: i32 = min(nb.1 - first_m, GM);
        let r: i32 = lin - g * per_group;
        let nt: i32 = r / gsz;
        let mt: i32 = first_m + (r - nt * gsz);
        (mt, nt)
    }

    /// `out[m, n] = alpha · gs[m] · sum_k a[m, k] w[n, k]`. Grid: (N / BN, ceil(rows / BM), 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn glm_gemm_fp8<const BM: i32, const BN: i32, const BK: i32, const BKS: i32, const LAT: i32, const GM: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        a: &Tensor<f8e4m3fn, { [-1, -1] }>,
        gs: &Tensor<f32, { [-1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        alpha: f32,
        k_tiles: i32,
    ) {
        let (mt, nt): (i32, i32) = coords::<GM>();
        let ap = a.partition(const_shape![BM, BK]);
        let wp = w.partition(const_shape![BN, BK]);
        // The MXFP8 block-scaled MMA with unit scales: exact products.
        let one_a: Tile<f32, { [BM, BKS] }> = constant(1.0f32, const_shape![BM, BKS]);
        let one_w: Tile<f32, { [BKS, BN] }> = constant(1.0f32, const_shape![BKS, BN]);
        let sa: Tile<f8e8m0fnu, { [BM, BKS] }> = ftof(one_a, rounding::PositiveInf);
        let sw: Tile<f8e8m0fnu, { [BKS, BN] }> = ftof(one_w, rounding::PositiveInf);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        for kk in 0i32..k_tiles {
            let av: Tile<f8e4m3fn, { [BM, BK] }> = ap.load_pipelined::<LAT>([mt, kk]);
            let wv: Tile<f8e4m3fn, { [BN, BK] }> = wp.load_pipelined::<LAT>([nt, kk]);
            let wt: Tile<f8e4m3fn, { [BK, BN] }> = wv.transpose();
            acc = mmaf_scaled(av, wt, acc, sa, sw);
        }
        let al: Tile<f32, { [BM, BN] }> = broadcast_scalar(alpha, const_shape![BM, BN]);
        let g: Tile<f32, { [BM] }> = gs.partition(const_shape![BM]).load([mt]);
        let g: Tile<f32, { [BM, 1] }> = g.reshape(const_shape![BM, 1]);
        let y: Tile<f32, { [BM, BN] }> = acc * (g.broadcast(const_shape![BM, BN]) * al);
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, BN]) };
        op.store(y, [mt, nt]);
    }
}

use glimmer_fp8_kernels::*;

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("glimmer kernel `{name}` failed: {e:?}")
}

/// GEMM tile: rows, weight rows, K columns, load pipeline depth, m tiles per CTA group. The MMA adds up K in order, so every
/// choice gives the same bits, and so does every cut of the weight rows into slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiles {
    pub bm: usize,
    pub bn: usize,
    pub bk: usize,
    pub lat: usize,
    pub gm: usize,
}

/// What [`plan`] knows about a tile, fitted to profiled prefills of 48-2048 rows on an RTX 5090.
#[derive(Clone, Copy, Debug)]
pub struct Cost {
    /// us of a CTA per K column, and the rest of it.
    k: f64,
    fixed: f64,
    /// Most MB per us that all CTAs together read (from L2).
    bw: f64,
}

/// The tiles [`plan`] chooses from. At its slices 64 x 32 and 128 x 64 were no faster (64 x 32 was at `down` slices of 33-46 MB);
/// 256 in either direction is 3x slower.
pub const TILES: [(Tiles, Cost); 3] = [
    (Tiles { bm: 128, bn: 128, bk: 64, lat: 6, gm: 16 }, Cost { k: 0.49 / 64.0, fixed: 7.0, bw: 12.0 }),
    (Tiles { bm: 64, bn: 128, bk: 64, lat: 6, gm: 16 }, Cost { k: 0.24 / 64.0, fixed: 11.0, bw: 4.6 }),
    (Tiles { bm: 64, bn: 64, bk: 128, lat: 4, gm: 16 }, Cost { k: 0.13 / 64.0, fixed: 6.0, bw: 4.6 }),
];

/// A slice's rows are a multiple of this (the largest tile).
pub const SLICE_ROWS: usize = 128;
/// us per slice for two launches, per MB to unpack, and per MB above [`SLICE_MB`] (written back to DRAM).
const LAUNCHES: f64 = 10.0;
const UNPACK: f64 = 0.4;
const SPILL: f64 = 0.8;
const SLICE_MB: f64 = 66.5;

/// Estimated us to unpack `rows` weight rows of `k` columns and multiply `t` rows by them. Mostly a matter of filling whole waves
/// of CTAs: 170 SMs take as long for 100 CTAs as for 170.
fn slice_us(t: usize, rows: usize, k: usize, tl: Tiles, c: Cost) -> f64 {
    let (ctas, mb) = (t.div_ceil(tl.bm) * rows.div_ceil(tl.bn), (rows * k) as f64 / 1e6);
    let waves = ctas.div_ceil(crate::dense_fp4::sm_count()) as f64 * (c.k * k as f64 + c.fixed);
    let reads = (ctas * (tl.bm + tl.bn) * k) as f64 / 1e6 / c.bw;
    waves.max(reads) + LAUNCHES + UNPACK * mb + SPILL * (mb - SLICE_MB).max(0.0)
}

/// The tile for `t` rows and a slice of `rows` weight rows.
pub fn tile(t: usize, rows: usize, k: usize) -> Tiles {
    let us = |x: &(Tiles, Cost)| slice_us(t, rows, k, x.0, x.1);
    TILES.iter().min_by(|a, b| us(a).total_cmp(&us(b))).unwrap().0
}

/// How to multiply `t` rows by an `n x k` matrix: weight rows per slice (the last may be shorter), at most `stage` bytes, and the
/// tile.
pub fn plan(t: usize, n: usize, k: usize, stage: usize) -> (usize, Tiles) {
    let mut best = (f64::MAX, SLICE_ROWS, TILES[0].0);
    for (tl, c) in TILES {
        for rows in (SLICE_ROWS..=(stage / k).min(n)).step_by(SLICE_ROWS) {
            let rest = n % rows;
            let us = (n / rows) as f64 * slice_us(t, rows, k, tl, c) + if rest > 0 { slice_us(t, rest, k, tl, c) } else { 0.0 };
            if us < best.0 {
                best = (us, rows, tl);
            }
        }
    }
    (best.1, best.2)
}

/// A quantized input of `cap` rows and `k` columns (see the module docs).
pub struct Codes {
    pub codes: Tensor<f8e4m3fn>,
    pub gs: Tensor<f32>,
    pub cap: usize,
    pub k: usize,
}

impl Codes {
    fn check(&self, t: usize) -> Result<()> {
        let (c, k) = (self.cap, self.k);
        ensure!(t >= 1 && t.next_multiple_of(BR) <= c && k % BC == 0, "fp8: {t} rows in {c} x {k}");
        ensure!(
            self.codes.shape() == [c as i32, k as i32] && self.gs.shape() == [c as i32],
            "fp8 codes {:?}, row scales {:?} for {c} x {k}",
            self.codes.shape(),
            self.gs.shape()
        );
        Ok(())
    }
}

/// Quantizes `t` rows of f16 `x [cap, K]`.
pub fn quantize(ctx: &ExecutionContext, q: &Codes, x: &Tensor<f16>, t: usize) -> Result<()> {
    q.check(t)?;
    ensure!(x.shape() == [q.cap as i32, q.k as i32], "fp8 input {:?}, want {} x {}", x.shape(), q.cap, q.k);
    let gens = [BR, BC, q.k / BC].iter().map(|x| x.to_string()).collect();
    unsafe { glm_quant_fp8(&q.codes, &q.gs, x).generics(gens).grid((t.div_ceil(BR) as u32, 1, 1)).execute(ctx) }.map_err(kerr("glm_quant_fp8"))?;
    Ok(())
}

/// `out[r, j] = alpha · a[r] · w[j]` for `t` rows; `w [n, K]`, `out [cap, n]` may be strided.
pub fn gemm(ctx: &ExecutionContext, out: &Tensor<f32>, q: &Codes, w: &Tensor<f8e4m3fn>, alpha: f32, t: usize, tl: Tiles) -> Result<()> {
    q.check(t)?;
    let n = w.shape()[0] as usize;
    ensure!(w.shape() == [n as i32, q.k as i32] && out.shape() == [q.cap as i32, n as i32], "fp8 gemm: out {:?}, w {:?}, K {}", out.shape(), w.shape(), q.k);
    ensure!(q.k % tl.bk == 0 && n % tl.bn == 0, "fp8 gemm: {n} x {} in tiles {tl:?}", q.k);
    let gens = [tl.bm, tl.bn, tl.bk, tl.bk / 32, tl.lat, tl.gm].iter().map(|x| x.to_string()).collect();
    unsafe {
        glm_gemm_fp8(out, &q.codes, &q.gs, w, alpha, (q.k / tl.bk) as i32).generics(gens).grid(((n / tl.bn) as u32, t.div_ceil(tl.bm) as u32, 1)).execute(ctx)
    }
    .map_err(kerr("glm_gemm_fp8"))?;
    Ok(())
}
