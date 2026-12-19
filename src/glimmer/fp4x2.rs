//! Two-term FP4 activations for prefill (`--arith w4a4x2`): `a ~= a1 + a2`, `a1 = NVFP4(a)`, `a2 = NVFP4(a - a1)`, times the
//! checkpoint's packed NVFP4 weights on the block-scaled FP4 tensor cores (`mmaf_scaled`, f32 accumulate).
//!
//! Layout of a quantized input `[cap, K]` ([`Codes`]): `codes [cap, K]` (packed pairs: term 1 in columns `0..K/2`, term 2
//! in `K/2..K`), `scales [cap, K/8]` (e4m3 per 16 values, term 1 then term 2) and the row scales `gs [cap]`:
//! `a ~= gs · (c1 · S1 + c2 · S2)`. One row scale for both terms, so both go through one accumulator.
//!
//! Recipe (`fp4x2_shared_fake_quant` in `scripts/glimmer_ref_lib.py`), f32 throughout, per row: `g = amax|a| / 2688` (1 for a
//! zero row), `v = a · (1 / g)`; per 16 values `S1 = e4m3(min(amax|v| · 0.16666667, 448))` (may be 0: codes 0),
//! `c1 = e2m1(clamp(v · (1 / S1), ±6))`, `r = v - c1 · S1`; term 2 = the same steps on `r`. Divisions are IEEE (`/`).

use super::config::{POST_NORM_EPS, RMS_EPS};
use super::kernels::{BC, BR};
use crate::dense_fp4::Nvfp4Weight;
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::Tensor;
use cutile::tile_kernel::{CompileOptions, TileKernel};

#[cutile::module]
pub mod glimmer_fp4x2_kernels {
    use cutile::core::*;

    /// One NVFP4 term of `v`: codes, block scales and the residual `v - term`.
    fn term<const BR: i32, const BC: i32, const BCS: i32>(
        v: Tile<f32, { [BR, BCS, 16] }>,
    ) -> (Tile<f4e2m1fn, { [BR, BC] }>, Tile<f8e4m3fn, { [BR, BCS] }>, Tile<f32, { [BR, BCS, 16] }>) {
        let sixth: Tile<f32, { [BR, BCS] }> = constant(0.16666667f32, const_shape![BR, BCS]);
        let hi: Tile<f32, { [BR, BCS] }> = constant(448.0f32, const_shape![BR, BCS]);
        let zero: Tile<f32, { [BR, BCS] }> = constant(0.0f32, const_shape![BR, BCS]);
        let one: Tile<f32, { [BR, BCS] }> = constant(1.0f32, const_shape![BR, BCS]);
        let p6: Tile<f32, { [BR, BCS, 16] }> = constant(6.0f32, const_shape![BR, BCS, 16]);
        let n6: Tile<f32, { [BR, BCS, 16] }> = constant(-6.0f32, const_shape![BR, BCS, 16]);
        let am: Tile<f32, { [BR, BCS] }> = reduce_max(absf(v), 2i32);
        let s8: Tile<f8e4m3fn, { [BR, BCS] }> = convert_tile(min_tile(am * sixth, hi));
        let sf: Tile<f32, { [BR, BCS] }> = convert_tile(s8);
        let nz: Tile<bool, { [BR, BCS] }> = gt_tile(sf, zero);
        // `/` is IEEE division. No division by a zero scale: its codes are 0.
        let safe: Tile<f32, { [BR, BCS] }> = select(nz, sf, one);
        let inv: Tile<f32, { [BR, BCS] }> = select(nz, one / safe, zero);
        let sf3: Tile<f32, { [BR, BCS, 1] }> = sf.reshape(const_shape![BR, BCS, 1]);
        let inv3: Tile<f32, { [BR, BCS, 1] }> = inv.reshape(const_shape![BR, BCS, 1]);
        let y: Tile<f32, { [BR, BCS, 16] }> = v * inv3.broadcast(const_shape![BR, BCS, 16]);
        let a: Tile<f32, { [BR, BCS, 16] }> = min_tile(max_tile(y, n6), p6);
        let c: Tile<f4e2m1fn, { [BR, BCS, 16] }> = convert_tile(a);
        let cf: Tile<f32, { [BR, BCS, 16] }> = convert_tile(c);
        let r: Tile<f32, { [BR, BCS, 16] }> = v - cf * sf3.broadcast(const_shape![BR, BCS, 16]);
        let c2: Tile<f4e2m1fn, { [BR, BC] }> = c.reshape(const_shape![BR, BC]);
        (c2, s8, r)
    }

    /// Row scale `amax / 2688` (1 for a zero row).
    fn row_scale<const BR: i32>(amax: Tile<f32, { [BR] }>) -> Tile<f32, { [BR] }> {
        let den: Tile<f32, { [BR] }> = constant(2688.0f32, const_shape![BR]);
        let zero: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        let one: Tile<f32, { [BR] }> = constant(1.0f32, const_shape![BR]);
        let g: Tile<f32, { [BR] }> = amax / den;
        select(gt_tile(g, zero), g, one)
    }

    /// Both terms of columns `c · BC ..` of rows `r · BR ..`: `x` under the inverse row scale `ig`.
    fn store_terms<const BR: i32, const BC: i32, const BCP: i32, const BCS: i32, const NCH: i32>(
        codes: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
        x: Tile<f32, { [BR, BC] }>,
        ig: Tile<f32, { [BR, BC] }>,
        r: i32,
        c: i32,
    ) {
        let v: Tile<f32, { [BR, BC] }> = x * ig;
        let v3: Tile<f32, { [BR, BCS, 16] }> = v.reshape(const_shape![BR, BCS, 16]);
        let (c1, q1, r1): (Tile<f4e2m1fn, { [BR, BC] }>, Tile<f8e4m3fn, { [BR, BCS] }>, Tile<f32, { [BR, BCS, 16] }>) =
            term::<BR, BC, BCS>(v3);
        let (c2, q2, _r2): (Tile<f4e2m1fn, { [BR, BC] }>, Tile<f8e4m3fn, { [BR, BCS] }>, Tile<f32, { [BR, BCS, 16] }>) =
            term::<BR, BC, BCS>(r1);
        let p1: Tile<f4e2m1fnx2, { [BR, BCP] }> = c1.pack(const_shape![BR, BCP]);
        let p2: Tile<f4e2m1fnx2, { [BR, BCP] }> = c2.pack(const_shape![BR, BCP]);
        let mut cp = unsafe { codes.partition_full_mut(const_shape![BR, BCP]) };
        let mut sp = unsafe { scales.partition_full_mut(const_shape![BR, BCS]) };
        cp.store(p1, [r, c]);
        cp.store(p2, [r, c + NCH]);
        sp.store(q1, [r, c]);
        sp.store(q2, [r, c + NCH]);
    }

    /// Quantizes f16 `x [rows, NCH · BC]`. Grid: (ceil(rows / BR), 1, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn glm_quant2<const BR: i32, const BC: i32, const BCP: i32, const BCS: i32, const NCH: i32>(
        codes: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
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
        let g: Tile<f32, { [BR] }> = row_scale::<BR>(am);
        let mut gp = unsafe { gs.partition_full_mut(const_shape![BR]) };
        gp.store(g, [r]);
        let one: Tile<f32, { [BR] }> = constant(1.0f32, const_shape![BR]);
        let ig: Tile<f32, { [BR] }> = one / g;
        let ig2: Tile<f32, { [BR, 1] }> = ig.reshape(const_shape![BR, 1]);
        let igb: Tile<f32, { [BR, BC] }> = ig2.broadcast(const_shape![BR, BC]);
        for c in 0i32..NCH {
            let xh: Tile<f16, { [BR, BC] }> = xp.load([r, c]);
            let xf: Tile<f32, { [BR, BC] }> = convert_tile(xh);
            store_terms::<BR, BC, BCP, BCS, NCH>(codes, scales, xf, igb, r, c);
        }
    }

    /// `h0 + w_post · (y · ib)` of tile `(r, c)`.
    fn resid_tile<const BR: i32, const BC: i32>(
        h0: &Tensor<f32, { [-1, -1] }>,
        y: &Tensor<f32, { [-1, -1] }>,
        w_post: &Tensor<f32, { [-1] }>,
        ib: Tile<f32, { [BR, BC] }>,
        r: i32,
        c: i32,
    ) -> Tile<f32, { [BR, BC] }> {
        let v: Tile<f32, { [BR, BC] }> = y.partition(const_shape![BR, BC]).load([r, c]);
        let h: Tile<f32, { [BR, BC] }> = h0.partition(const_shape![BR, BC]).load([r, c]);
        let w: Tile<f32, { [BC] }> = w_post.partition(const_shape![BC]).load([c]);
        let w2: Tile<f32, { [1, BC] }> = w.reshape(const_shape![1, BC]);
        let d: Tile<f32, { [BR, BC] }> = (v * ib) * w2.broadcast(const_shape![BR, BC]);
        h + d
    }

    /// `f32(f16(w_pre · (hn · jb)))`.
    fn norm_tile<const BR: i32, const BC: i32>(hn: Tile<f32, { [BR, BC] }>, w_pre: &Tensor<f32, { [-1] }>, jb: Tile<f32, { [BR, BC] }>, c: i32) -> Tile<f32, { [BR, BC] }> {
        let p: Tile<f32, { [BC] }> = w_pre.partition(const_shape![BC]).load([c]);
        let p2: Tile<f32, { [1, BC] }> = p.reshape(const_shape![1, BC]);
        let z16: Tile<f16, { [BR, BC] }> = convert_tile((hn * jb) * p2.broadcast(const_shape![BR, BC]));
        let z: Tile<f32, { [BR, BC] }> = convert_tile(z16);
        z
    }

    /// `glm_post_add_pre` (unit row scales) with its f16 output quantized instead of stored. Grid: (ceil(rows / BR), 1, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn glm_post_add_pre_quant2<const BR: i32, const BC: i32, const BCP: i32, const BCS: i32, const NCH: i32>(
        codes: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
        gs: &Tensor<f32, { [-1] }>,
        h1: &Tensor<f32, { [-1, -1] }>,
        h0: &Tensor<f32, { [-1, -1] }>,
        y: &Tensor<f32, { [-1, -1] }>,
        w_post: &Tensor<f32, { [-1] }>,
        w_pre: &Tensor<f32, { [-1] }>,
        inv_n: f32,
        eps_post: f32,
        eps_pre: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let nt: Tile<f32, { [BR] }> = broadcast_scalar(inv_n, const_shape![BR]);
        let e0: Tile<f32, { [BR] }> = broadcast_scalar(eps_post, const_shape![BR]);
        let e1: Tile<f32, { [BR] }> = broadcast_scalar(eps_pre, const_shape![BR]);
        let yp = y.partition(const_shape![BR, BC]);
        let mut ss: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        for c in 0i32..NCH {
            let v: Tile<f32, { [BR, BC] }> = yp.load([r, c]);
            let part: Tile<f32, { [BR] }> = reduce_sum(v * v, 1i32);
            ss = ss + part;
        }
        let inv: Tile<f32, { [BR] }> = rsqrt(ss * nt + e0, ftz::Disabled);
        let inv2: Tile<f32, { [BR, 1] }> = inv.reshape(const_shape![BR, 1]);
        let ib: Tile<f32, { [BR, BC] }> = inv2.broadcast(const_shape![BR, BC]);
        let mut st: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        let mut op = unsafe { h1.partition_full_mut(const_shape![BR, BC]) };
        for c in 0i32..NCH {
            let hn: Tile<f32, { [BR, BC] }> = resid_tile::<BR, BC>(h0, y, w_post, ib, r, c);
            let part: Tile<f32, { [BR] }> = reduce_sum(hn * hn, 1i32);
            st = st + part;
            op.store(hn, [r, c]);
        }
        let jnv: Tile<f32, { [BR] }> = rsqrt(st * nt + e1, ftz::Disabled);
        let jnv2: Tile<f32, { [BR, 1] }> = jnv.reshape(const_shape![BR, 1]);
        let jb: Tile<f32, { [BR, BC] }> = jnv2.broadcast(const_shape![BR, BC]);
        let mut am: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        for c in 0i32..NCH {
            let hn: Tile<f32, { [BR, BC] }> = resid_tile::<BR, BC>(h0, y, w_post, ib, r, c);
            let z: Tile<f32, { [BR, BC] }> = norm_tile::<BR, BC>(hn, w_pre, jb, c);
            let m: Tile<f32, { [BR] }> = reduce_max(absf(z), 1i32);
            am = max_tile(am, m);
        }
        let g: Tile<f32, { [BR] }> = row_scale::<BR>(am);
        let mut gp = unsafe { gs.partition_full_mut(const_shape![BR]) };
        gp.store(g, [r]);
        let one: Tile<f32, { [BR] }> = constant(1.0f32, const_shape![BR]);
        let ig: Tile<f32, { [BR] }> = one / g;
        let ig2: Tile<f32, { [BR, 1] }> = ig.reshape(const_shape![BR, 1]);
        let igb: Tile<f32, { [BR, BC] }> = ig2.broadcast(const_shape![BR, BC]);
        for c in 0i32..NCH {
            let hn: Tile<f32, { [BR, BC] }> = resid_tile::<BR, BC>(h0, y, w_post, ib, r, c);
            let z: Tile<f32, { [BR, BC] }> = norm_tile::<BR, BC>(hn, w_pre, jb, c);
            store_terms::<BR, BC, BCP, BCS, NCH>(codes, scales, z, igb, r, c);
        }
    }

    /// `(m tile, n tile)` of this CTA in groups of `GM` m tiles, as `dense_fp4`'s `gemm_tile_coords`.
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

    /// `out[m, n] = alpha · sum_k (a1 + a2)[m, k] w[n, k]`. Grid: (N / BN, ceil(rows / BM), 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn glm_gemm_fp4x2<
        const BM: i32,
        const BN: i32,
        const BK: i32,
        const BKP: i32,
        const BKS: i32,
        const LAT: i32,
        const GM: i32,
    >(
        out: &Tensor<f32, { [-1, -1] }>,
        a: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        asc: &Tensor<f8e4m3fn, { [-1, -1] }>,
        gs: &Tensor<f32, { [-1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        ws: &Tensor<f8e4m3fn, { [-1, -1] }>,
        alpha: f32,
        k_tiles: i32,
    ) {
        let (mt, nt): (i32, i32) = coords::<GM>();
        let ap = a.partition(const_shape![BM, BKP]);
        let asp = asc.partition(const_shape![BM, BKS]);
        let wp = w.partition(const_shape![BN, BKP]);
        let wsp = ws.partition(const_shape![BN, BKS]);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        for kk in 0i32..k_tiles {
            let wr: Tile<f4e2m1fnx2, { [BN, BKP] }> = wp.load_pipelined::<LAT>([nt, kk]);
            let wv: Tile<f4e2m1fn, { [BN, BK] }> = wr.unpack(const_shape![BN, BK]);
            let w_s: Tile<f8e4m3fn, { [BN, BKS] }> = wsp.load_pipelined::<LAT>([nt, kk]);
            let wt: Tile<f4e2m1fn, { [BK, BN] }> = wv.transpose();
            let wst: Tile<f8e4m3fn, { [BKS, BN] }> = w_s.transpose();
            let r1: Tile<f4e2m1fnx2, { [BM, BKP] }> = ap.load_pipelined::<LAT>([mt, kk]);
            let a1: Tile<f4e2m1fn, { [BM, BK] }> = r1.unpack(const_shape![BM, BK]);
            let s1: Tile<f8e4m3fn, { [BM, BKS] }> = asp.load_pipelined::<LAT>([mt, kk]);
            let r2: Tile<f4e2m1fnx2, { [BM, BKP] }> = ap.load_pipelined::<LAT>([mt, kk + k_tiles]);
            let a2: Tile<f4e2m1fn, { [BM, BK] }> = r2.unpack(const_shape![BM, BK]);
            let s2: Tile<f8e4m3fn, { [BM, BKS] }> = asp.load_pipelined::<LAT>([mt, kk + k_tiles]);
            acc = mmaf_scaled(a1, wt, acc, s1, wst);
            acc = mmaf_scaled(a2, wt, acc, s2, wst);
        }
        let al: Tile<f32, { [BM, BN] }> = broadcast_scalar(alpha, const_shape![BM, BN]);
        let g: Tile<f32, { [BM] }> = gs.partition(const_shape![BM]).load([mt]);
        let g: Tile<f32, { [BM, 1] }> = g.reshape(const_shape![BM, 1]);
        let y: Tile<f32, { [BM, BN] }> = acc * (g.broadcast(const_shape![BM, BN]) * al);
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, BN]) };
        op.store(y, [mt, nt]);
    }
}

use glimmer_fp4x2_kernels::*;

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("glimmer kernel `{name}` failed: {e:?}")
}

fn dims<T: cutile::DType>(t: &Tensor<T>) -> (usize, usize) {
    let s = t.shape();
    if s.len() == 2 { (s[0] as usize, s[1] as usize) } else { (0, 0) }
}

/// GEMM tile: rows, weight rows, K, load pipeline depth, m tiles per CTA group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiles {
    pub bm: usize,
    pub bn: usize,
    pub bk: usize,
    pub lat: usize,
    pub gm: usize,
}

/// The K tile is the same for all, so every choice gives the same bits.
pub const LARGE: Tiles = Tiles { bm: 128, bn: 128, bk: 256, lat: 3, gm: 16 };
/// Tiles for few rows, with their cost per CTA relative to [`LARGE`].
pub const SMALL: [(Tiles, f32); 2] = [
    (Tiles { bm: 64, bn: 128, bk: 256, lat: 3, gm: 16 }, 0.55),
    (Tiles { bm: 64, bn: 64, bk: 256, lat: 4, gm: 16 }, 0.35),
];
/// Above this many rows always [`LARGE`].
const SMALL_ROWS: usize = 1024;

/// The GEMM tile for `t` rows and `n` weight rows: the fewest waves of CTAs, weighted by their cost.
pub fn tiles(t: usize, n: usize) -> Tiles {
    if t > SMALL_ROWS {
        return LARGE;
    }
    let cost = |x: Tiles, c: f32| (t.div_ceil(x.bm) * (n / x.bn)).div_ceil(crate::dense_fp4::sm_count()) as f32 * c;
    SMALL.iter().fold((LARGE, cost(LARGE, 1.0)), |b, &(x, c)| if cost(x, c) < b.1 { (x, cost(x, c)) } else { b }).0
}

/// A quantized input of `cap` rows and `k` columns (see the module docs).
pub struct Codes {
    pub codes: Tensor<f4e2m1fnx2>,
    pub scales: Tensor<f8e4m3fn>,
    pub gs: Tensor<f32>,
    pub cap: usize,
    pub k: usize,
}

impl Codes {
    fn check(&self, t: usize) -> Result<()> {
        let (c, k) = (self.cap, self.k);
        ensure!(t >= 1 && t.next_multiple_of(BR) <= c && k % BC == 0, "fp4x2: {t} rows in {c} x {k}");
        ensure!(
            dims(&self.codes) == (c, k) && dims(&self.scales) == (c, k / 8) && self.gs.shape() == [c as i32],
            "fp4x2 codes {:?}, scales {:?}, row scales {:?} for {c} x {k}",
            self.codes.shape(),
            self.scales.shape(),
            self.gs.shape()
        );
        Ok(())
    }
}

fn quant_gens(br: usize, k: usize) -> Vec<String> {
    [br, BC, BC / 2, BC / 16, k / BC].iter().map(|x| x.to_string()).collect()
}

/// Rows per CTA and occupancy hint (0: none) of a quantizer kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowTile {
    pub br: usize,
    pub occ: i32,
}

impl RowTile {
    fn options(self) -> CompileOptions {
        if self.occ > 0 { CompileOptions::default().occupancy(self.occ) } else { CompileOptions::default() }
    }

    fn grid(self, t: usize) -> (u32, u32, u32) {
        (t.div_ceil(self.br) as u32, 1, 1)
    }
}

pub const QUANT: RowTile = RowTile { br: 8, occ: 0 };
/// 8192 rows: 715 us against 896 for the plain norm and [`QUANT`]; 2048 rows: equal. A fused SwiGLU does not pay (TODO.md).
pub const NORM_QUANT: RowTile = RowTile { br: 4, occ: 0 };

/// Quantizes `t` rows of f16 `x [cap, K]`.
pub fn quantize(ctx: &ExecutionContext, q: &Codes, x: &Tensor<f16>, t: usize, rt: RowTile) -> Result<()> {
    q.check(t)?;
    ensure!(dims(x) == (q.cap, q.k), "fp4x2 input {:?}, want {} x {}", x.shape(), q.cap, q.k);
    unsafe { glm_quant2(&q.codes, &q.scales, &q.gs, x).generics(quant_gens(rt.br, q.k)).grid(rt.grid(t)).compile_options(rt.options()).execute(ctx) }
        .map_err(kerr("glm_quant2"))?;
    Ok(())
}

/// `kernels::post_add_pre` with unit row scales, its f16 output only as codes: the same `h1` and the codes of [`quantize`].
#[allow(clippy::too_many_arguments)]
pub fn post_add_pre_quantize(
    ctx: &ExecutionContext,
    h1: &Tensor<f32>,
    q: &Codes,
    h0: &Tensor<f32>,
    y: &Tensor<f32>,
    w_post: &Tensor<f32>,
    w_pre: &Tensor<f32>,
    t: usize,
    rt: RowTile,
) -> Result<()> {
    q.check(t)?;
    for a in [h1, h0, y] {
        ensure!(dims(a) == (q.cap, q.k), "fp4x2 norm: {:?}, want {} x {}", a.shape(), q.cap, q.k);
    }
    ensure!(w_post.shape() == [q.k as i32] && w_pre.shape() == [q.k as i32], "fp4x2 norm weights");
    ensure!(super::weights::dptr(h0) != super::weights::dptr(h1), "fp4x2 norm: h0 and h1 must be different buffers");
    unsafe {
        glm_post_add_pre_quant2(&q.codes, &q.scales, &q.gs, h1, h0, y, w_post, w_pre, 1.0f32 / q.k as f32, POST_NORM_EPS, RMS_EPS)
            .generics(quant_gens(rt.br, q.k))
            .grid(rt.grid(t))
            .compile_options(rt.options())
            .execute(ctx)
    }
    .map_err(kerr("glm_post_add_pre_quant2"))?;
    Ok(())
}

/// `out[r, j] = alpha · (a1 + a2)[r] · w[j]` for `t` rows; `out [cap, w.n]` may be strided.
#[allow(clippy::too_many_arguments)]
pub fn gemm(ctx: &ExecutionContext, out: &Tensor<f32>, q: &Codes, w: &Nvfp4Weight, alpha: f32, t: usize, tl: Tiles) -> Result<()> {
    q.check(t)?;
    ensure!(w.k == q.k && dims(out) == (q.cap, w.n), "fp4x2 gemm: out {:?}, K {} vs {}, N {}", out.shape(), w.k, q.k, w.n);
    ensure!(w.k % tl.bk == 0 && w.n % tl.bn == 0, "fp4x2 gemm: {} x {} in tiles {tl:?}", w.n, w.k);
    let gens = [tl.bm, tl.bn, tl.bk, tl.bk / 2, tl.bk / 16, tl.lat, tl.gm].iter().map(|x| x.to_string()).collect();
    unsafe {
        glm_gemm_fp4x2(out, &q.codes, &q.scales, &q.gs, &w.codes, &w.scales, alpha, (w.k / tl.bk) as i32)
            .generics(gens)
            .grid(((w.n / tl.bn) as u32, t.div_ceil(tl.bm) as u32, 1))
            .execute(ctx)
    }
    .map_err(kerr("glm_gemm_fp4x2"))?;
    Ok(())
}
