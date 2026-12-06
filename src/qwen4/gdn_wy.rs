//! Chunked gated delta rule for GDN prefill (WY / UT form, as in
//! flash-linear-attention's `chunk_gated_delta_rule`), chunk 64. Owner: A.
//!
//! Per v-head j (qk head j / 2) and chunk of rows `i = 0..64` with
//! log-decays `g_i`, `G_i = Σ_{s≤i} g_s`, the recurrence
//! `S_i = e^{g_i} S_{i-1} + k_i δ_iᵀ`, `δ_i = β_i (v_i − e^{g_i} S_{i-1}ᵀ k_i)`
//! unrolls from the incoming state `S_0` to
//!
//! ```text
//! (I + A) Δ = diag(β) V − diag(β e^G) K S_0,   A_ij = β_i (k_i·k_j) e^{G_i−G_j}  (i > j)
//! o_i       = e^{G_i} S_0ᵀ q_i + Σ_{j≤i} e^{G_i−G_j} (q_i·k_j) δ_j
//! S_64      = e^{G_63} S_0 + Σ_j e^{G_63−G_j} k_j δ_jᵀ
//! ```
//!
//! `gdn_wy_chunk` (parallel over chunks × qk heads) builds `Inv = (I + A)⁻¹`
//! (16-row blocks by forward substitution in f32, then two block-merge levels)
//! and `Pm = (Q Kᵀ) ⊙ e^{G_i−G_j}` (i ≥ j) for both v-heads of a qk head.
//! `gdn_wy_state` (one CTA per v-head × BV state columns, sequential over the
//! chunks, `S` slice in registers) applies them:
//! `Δ = Inv (βV − (βe^G K) S)`, `o = (e^G Q) S + Pm Δ`,
//! `S ← e^{G_63} S + (e^{G_63−G} K)ᵀ Δ`.
//!
//! Every product runs on the f16 tensor cores with both operands split into
//! f16 hi + lo (three products, lo·lo dropped; f32 `mma` is slow in cuTile).
//! Operands are scaled before the split (fixed 2^12 / 2^15 for the unit-norm
//! k / q, else 1024 / max|x|) so neither part overflows and lo stays normal.
//!
//! Rows past `t` in the last chunk are zeroed (g = 0, β = 0, k = q = v = 0),
//! which leaves every real row and the state exact. `g` is clamped at −80
//! (e^−80 ≈ 2e−35): the scan's `exp(−inf) = 0` would otherwise make
//! `G_i − G_j = −inf − (−inf)` NaN.
#![allow(clippy::too_many_arguments)]
#![allow(unused_assignments)]

use super::super::config::{
    GDN_A0, GDN_B0, GDN_DK, GDN_DV, GDN_K0, GDN_QK_HEADS, GDN_QKV, GDN_V_HEADS, GDN_V0, GDN_Z, GDN_Z0, RMS_EPS,
};
use super::super::{Alloc, D, hint_free, nbytes, rows_view};
use super::{GdnCoreWeights, GdnScratch, kerr};
use anyhow::Result;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::tensor::Tensor;
use cutile::tile_kernel::{CompileOptions, TileKernel};

/// Chunk length (rows per WY block).
pub const WY_C: usize = 64;
/// State columns per `gdn_wy_state` CTA (grid 32 × 128 / `WY_BV`).
pub const WY_BV: usize = 32;
/// Output columns per `gdn_wy_out` CTA.
pub const WY_OUT_BV: usize = 64;
/// Default rows per WY sub-batch (scratch bound; `GROUT_QWEN4_GDN_WY_SUB`).
pub const WY_SUB: usize = 1024;

/// WY scratch for sub-batches of up to `rows` rows (a multiple of 64).
pub struct WyScratch {
    pub rows: usize,
    /// `w`, `u`, `Δ`: `[rows, 4096]` f32 (v-head j at columns 128 j..).
    pub w: D<f32>,
    pub u: D<f32>,
    pub d: D<f32>,
    /// Chunk start states `[rows / 64 * 32, 128, 128]` f32.
    pub h: D<f32>,
    /// `e^{G_63 − G}` `[rows, 32]`, `e^{G_63}` `[rows / 64, 32]`.
    pub kd: D<f32>,
    pub egl: D<f32>,
    /// State between sub-batches `[32, 128, 128]`.
    pub s: D<f32>,
}

impl WyScratch {
    /// Sub-batch rows for chunks of up to `t_max` rows.
    pub fn rows_for(t_max: usize) -> usize {
        let sub = std::env::var("GROUT_QWEN4_GDN_WY_SUB").ok().and_then(|v| v.parse().ok()).unwrap_or(WY_SUB);
        wy_rows(t_max).min(wy_rows(sub.max(WY_C)))
    }

    pub fn new(a: &mut Alloc<'_>, t_max: usize) -> Result<Self> {
        let rows = Self::rows_for(t_max);
        let nch = rows / WY_C;
        Ok(Self {
            rows,
            w: a.zeros(&[rows, GDN_Z])?,
            u: a.zeros(&[rows, GDN_Z])?,
            d: a.zeros(&[rows, GDN_Z])?,
            h: a.zeros(&[nch * GDN_V_HEADS, GDN_DK, GDN_DV])?,
            kd: a.zeros(&[rows, GDN_V_HEADS])?,
            egl: a.zeros(&[nch, GDN_V_HEADS])?,
            s: a.zeros(&[GDN_V_HEADS, GDN_DK, GDN_DV])?,
        })
    }

    pub fn bytes(t_max: usize) -> usize {
        let rows = Self::rows_for(t_max);
        let nch = rows / WY_C;
        nbytes::<f32>(
            3 * rows * GDN_Z + (nch + 1) * GDN_V_HEADS * GDN_DK * GDN_DV + rows * GDN_V_HEADS + nch * GDN_V_HEADS,
        )
    }
}

#[cutile::module]
pub mod qwen4_gdn_wy_kernels {
    use cutile::core::*;

    /// Word `i` of the `StepParams` buffer (`super::super::StepParams`).
    fn sp_get(sp: &Tensor<i32, { [-1] }>, i: i32) -> i32 {
        let v: Tile<i32, { [1] }> = sp.partition(const_shape![1]).load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    /// `x ≈ hi + lo` as two f16 tiles (about 22 significant bits).
    /// `x · s` rounded to f16 (the high part).
    fn hi16<const HA: i32, const HB: i32>(x: Tile<f32, { [HA, HB] }>, s: f32) -> Tile<f16, { [HA, HB] }> {
        let sb: Tile<f32, { [HA, HB] }> = s.broadcast(const_shape![HA, HB]);
        convert_tile(x * sb)
    }

    /// `x · s − hi` in f16 (the low part of `x · s ≈ hi + lo`, ~22 bits in all).
    fn lo16<const LA: i32, const LB: i32>(
        x: Tile<f32, { [LA, LB] }>,
        s: f32,
        hi: Tile<f16, { [LA, LB] }>,
    ) -> Tile<f16, { [LA, LB] }> {
        let sb: Tile<f32, { [LA, LB] }> = s.broadcast(const_shape![LA, LB]);
        let hf: Tile<f32, { [LA, LB] }> = convert_tile(hi);
        convert_tile(x * sb - hf)
    }

    /// `1024 / max|x|` (max|x| floored at 1e-20).
    fn dyn_scale<const DA: i32, const DB: i32>(x: Tile<f32, { [DA, DB] }>) -> f32 {
        let r: Tile<f32, { [DA] }> = reduce_max(absf(x), 1i32);
        let r2: Tile<f32, { [1, DA] }> = r.reshape(const_shape![1, DA]);
        let r1: Tile<f32, { [1] }> = reduce_max(r2, 1i32);
        let m: Tile<f32, { [] }> = max_tile(r1.reshape(const_shape![]), scalar_to_tile(1.0e-20f32));
        let mv: f32 = tile_to_scalar(m);
        1024.0f32 / mv
    }

    /// `(ah + al) @ (bh + bl)` without `al @ bl`, small terms first.
    fn mma3p<const PM: i32, const PN: i32, const PK: i32>(
        ah: Tile<f16, { [PM, PK] }>,
        al: Tile<f16, { [PM, PK] }>,
        bh: Tile<f16, { [PK, PN] }>,
        bl: Tile<f16, { [PK, PN] }>,
    ) -> Tile<f32, { [PM, PN] }> {
        let zero: Tile<f32, { [PM, PN] }> = constant(0.0f32, const_shape![PM, PN]);
        let acc: Tile<f32, { [PM, PN] }> = mma(al, bh, zero);
        let acc: Tile<f32, { [PM, PN] }> = mma(ah, bl, acc);
        mma(ah, bh, acc)
    }

    /// Near-f32 `a @ b`, both operands dynamically scaled and split.
    fn mm3<const QM: i32, const QN: i32, const QK: i32>(
        a: Tile<f32, { [QM, QK] }>,
        b: Tile<f32, { [QK, QN] }>,
    ) -> Tile<f32, { [QM, QN] }> {
        let sa: f32 = dyn_scale::<QM, QK>(a);
        let sb: f32 = dyn_scale::<QK, QN>(b);
        let ah: Tile<f16, { [QM, QK] }> = hi16::<QM, QK>(a, sa);
        let al: Tile<f16, { [QM, QK] }> = lo16::<QM, QK>(a, sa, ah);
        let bh: Tile<f16, { [QK, QN] }> = hi16::<QK, QN>(b, sb);
        let bl: Tile<f16, { [QK, QN] }> = lo16::<QK, QN>(b, sb, bh);
        let r: Tile<f32, { [QM, QN] }> = mma3p::<QM, QN, QK>(ah, al, bh, bl);
        let u: f32 = (1.0f32 / sa) * (1.0f32 / sb);
        let ub: Tile<f32, { [QM, QN] }> = u.broadcast(const_shape![QM, QN]);
        r * ub
    }

    /// Inclusive prefix sum over the 64 rows (a masked row reduction:
    /// `scan` inside the state kernel's chunk loop made tileiras fail).
    fn prefix64(x: Tile<f32, { [64, 1] }>) -> Tile<f32, { [64, 1] }> {
        let lane: Tile<i32, { [64] }> = iota(const_shape![64]);
        let lr: Tile<i32, { [64, 1] }> = lane.reshape(const_shape![64, 1]);
        let lc: Tile<i32, { [1, 64] }> = lane.reshape(const_shape![1, 64]);
        let lower: Tile<bool, { [64, 64] }> =
            ge_tile(lr.broadcast(const_shape![64, 64]), lc.broadcast(const_shape![64, 64]));
        let xr: Tile<f32, { [1, 64] }> = x.reshape(const_shape![1, 64]);
        let z64: Tile<f32, { [64, 64] }> = constant(0.0f32, const_shape![64, 64]);
        let xm: Tile<f32, { [64, 64] }> = select(lower, xr.broadcast(const_shape![64, 64]), z64);
        let xs: Tile<f32, { [64] }> = reduce_sum(xm, 1i32);
        xs.reshape(const_shape![64, 1])
    }

    /// Masked, clamped log-decays of v-head `j` for the 64 rows of chunk
    /// `c`, split `g = gh + gl` with `gh` a multiple of 2^-10, and the
    /// inclusive prefix sums `(H, L)` of the two parts. H sums are exact
    /// (|H| <= 64 * 80 needs 23 bits), so `G_i − G_j = (H_i − H_j) +
    /// (L_i − L_j)` keeps f32 precision even when |G| is large (a plain f32
    /// cumsum loses ulp(|G|) in every difference: 2e-5 S error at t = 63).
    fn chunk_decay(
        g: &Tensor<f32, { [-1, -1] }>,
        c: i32,
        j: i32,
        ok: Tile<bool, { [64, 1] }>,
    ) -> (Tile<f32, { [64, 1] }>, Tile<f32, { [64, 1] }>) {
        let z: Tile<f32, { [64, 1] }> = constant(0.0f32, const_shape![64, 1]);
        let lo: Tile<f32, { [64, 1] }> = constant(-80.0f32, const_shape![64, 1]);
        let gt: Tile<f32, { [64, 1] }> = g.partition(const_shape![64, 1]).load([c, j]);
        let gt: Tile<f32, { [64, 1] }> = max_tile(select(ok, gt, z), lo);
        let gt: Tile<f32, { [64, 1] }> = select(ok, gt, z);
        let s10: Tile<f32, { [64, 1] }> = constant(1024.0f32, const_shape![64, 1]);
        let i10: Tile<f32, { [64, 1] }> = constant(0.0009765625f32, const_shape![64, 1]);
        let gi: Tile<i32, { [64, 1] }> = ftoi(gt * s10, rounding::NearestIntToZero);
        let gf: Tile<f32, { [64, 1] }> = itof(gi, rounding::NearestEven);
        let gh: Tile<f32, { [64, 1] }> = gf * i10;
        let gl: Tile<f32, { [64, 1] }> = gt - gh;
        (prefix64(gh), prefix64(gl))
    }

    /// Rows `< t_len` of chunk `c` as a `[64, 1]` mask.
    fn row_mask(c: i32, t_len: i32) -> Tile<bool, { [64, 1] }> {
        let lane: Tile<i32, { [64] }> = iota(const_shape![64]);
        let r0: Tile<i32, { [64] }> = broadcast_scalar(c * 64i32, const_shape![64]);
        let tl: Tile<i32, { [64] }> = broadcast_scalar(t_len, const_shape![64]);
        let ok: Tile<bool, { [64] }> = lt_tile(r0 + lane, tl);
        ok.reshape(const_shape![64, 1])
    }

    /// Chunk totals from `chunk_decay`'s prefix sums: `(e^{G_63},
    /// e^{G}, e^{G_63 − G})` (row 63 holds the totals; padded rows add 0).
    fn chunk_exps(
        hc: Tile<f32, { [64, 1] }>,
        lc: Tile<f32, { [64, 1] }>,
    ) -> (f32, Tile<f32, { [64, 1] }>, Tile<f32, { [64, 1] }>) {
        let hl_t: Tile<f32, { [1, 1] }> = extract(hc, [scalar_to_tile(63i32), scalar_to_tile(0i32)]);
        let ll_t: Tile<f32, { [1, 1] }> = extract(lc, [scalar_to_tile(63i32), scalar_to_tile(0i32)]);
        let hl: f32 = tile_to_scalar(hl_t.reshape(const_shape![]));
        let ll: f32 = tile_to_scalar(ll_t.reshape(const_shape![]));
        let egl_t: Tile<f32, { [] }> = exp(scalar_to_tile(hl + ll));
        let egl: f32 = tile_to_scalar(egl_t);
        let hlb: Tile<f32, { [64, 1] }> = hl.broadcast(const_shape![64, 1]);
        let llb: Tile<f32, { [64, 1] }> = ll.broadcast(const_shape![64, 1]);
        let eg: Tile<f32, { [64, 1] }> = exp(hc + lc);
        let kd: Tile<f32, { [64, 1] }> = exp((hlb - hc) + (llb - lc));
        (egl, eg, kd)
    }

    /// `e^{G_i − G_j}` for i >= j (0 above the diagonal) from
    /// `chunk_decay`'s prefix sums.
    fn decay_matrix(hc: Tile<f32, { [64, 1] }>, lc: Tile<f32, { [64, 1] }>) -> Tile<f32, { [64, 64] }> {
        let lane: Tile<i32, { [64] }> = iota(const_shape![64]);
        let lr: Tile<i32, { [64, 1] }> = lane.reshape(const_shape![64, 1]);
        let lcj: Tile<i32, { [1, 64] }> = lane.reshape(const_shape![1, 64]);
        let lower: Tile<bool, { [64, 64] }> =
            ge_tile(lr.broadcast(const_shape![64, 64]), lcj.broadcast(const_shape![64, 64]));
        let z64: Tile<f32, { [64, 64] }> = constant(0.0f32, const_shape![64, 64]);
        let hi_: Tile<f32, { [64, 64] }> = hc.broadcast(const_shape![64, 64]);
        let hr: Tile<f32, { [1, 64] }> = hc.reshape(const_shape![1, 64]);
        let hj: Tile<f32, { [64, 64] }> = hr.broadcast(const_shape![64, 64]);
        let li_: Tile<f32, { [64, 64] }> = lc.broadcast(const_shape![64, 64]);
        let lr_: Tile<f32, { [1, 64] }> = lc.reshape(const_shape![1, 64]);
        let lj: Tile<f32, { [64, 64] }> = lr_.broadcast(const_shape![64, 64]);
        let d: Tile<f32, { [64, 64] }> = select(lower, (hi_ - hj) + (li_ - lj), z64);
        select(lower, exp(d), z64)
    }

    /// `a @ b`, `a` scaled by the fixed `sa` before the split, `b` dynamically.
    fn mm3a<const AM: i32, const AN: i32, const AK: i32>(
        a: Tile<f32, { [AM, AK] }>,
        sa: f32,
        b: Tile<f32, { [AK, AN] }>,
    ) -> Tile<f32, { [AM, AN] }> {
        let sb: f32 = dyn_scale::<AK, AN>(b);
        let ah: Tile<f16, { [AM, AK] }> = hi16::<AM, AK>(a, sa);
        let al: Tile<f16, { [AM, AK] }> = lo16::<AM, AK>(a, sa, ah);
        let bh: Tile<f16, { [AK, AN] }> = hi16::<AK, AN>(b, sb);
        let bl: Tile<f16, { [AK, AN] }> = lo16::<AK, AN>(b, sb, bh);
        let r: Tile<f32, { [AM, AN] }> = mma3p::<AM, AN, AK>(ah, al, bh, bl);
        let u: f32 = (1.0f32 / sa) * (1.0f32 / sb);
        r * u.broadcast(const_shape![AM, AN])
    }

    /// The four diagonal 16 × 16 blocks of `a`, stacked.
    fn diag_blocks(a: Tile<f32, { [64, 64] }>) -> Tile<f32, { [4, 16, 16] }> {
        let t0: Tile<i32, { [] }> = scalar_to_tile(0i32);
        let t1: Tile<i32, { [] }> = scalar_to_tile(1i32);
        let t2: Tile<i32, { [] }> = scalar_to_tile(2i32);
        let t3: Tile<i32, { [] }> = scalar_to_tile(3i32);
        let a0: Tile<f32, { [16, 16] }> = extract(a, [t0, t0]);
        let a1: Tile<f32, { [16, 16] }> = extract(a, [t1, t1]);
        let a2: Tile<f32, { [16, 16] }> = extract(a, [t2, t2]);
        let a3: Tile<f32, { [16, 16] }> = extract(a, [t3, t3]);
        let a01: Tile<f32, { [2, 16, 16] }> =
            cat(a0.reshape(const_shape![1, 16, 16]), a1.reshape(const_shape![1, 16, 16]), 0i32);
        let a23: Tile<f32, { [2, 16, 16] }> =
            cat(a2.reshape(const_shape![1, 16, 16]), a3.reshape(const_shape![1, 16, 16]), 0i32);
        cat(a01, a23, 0i32)
    }

    /// `(I + A)⁻¹` from strictly lower `a` (|a| <= 1) and the inverses of
    /// its unit-lower diagonal blocks `bd` (`[4, 16, 16]`): two merge levels
    /// `[[L1, 0], [A21, L2]]⁻¹ = [[L1⁻¹, 0], [−L2⁻¹ A21 L1⁻¹, L2⁻¹]]`.
    fn merge_inv(a: Tile<f32, { [64, 64] }>, bd: Tile<f32, { [4, 16, 16] }>) -> Tile<f32, { [64, 64] }> {
        let t0: Tile<i32, { [] }> = scalar_to_tile(0i32);
        let t1: Tile<i32, { [] }> = scalar_to_tile(1i32);
        let t2: Tile<i32, { [] }> = scalar_to_tile(2i32);
        let t3: Tile<i32, { [] }> = scalar_to_tile(3i32);
        let z16: Tile<f32, { [16, 16] }> = constant(0.0f32, const_shape![16, 16]);
        let z32: Tile<f32, { [32, 32] }> = constant(0.0f32, const_shape![32, 32]);
        let b0: Tile<f32, { [1, 16, 16] }> = extract(bd, [t0, t0, t0]);
        let b1: Tile<f32, { [1, 16, 16] }> = extract(bd, [t1, t0, t0]);
        let b2: Tile<f32, { [1, 16, 16] }> = extract(bd, [t2, t0, t0]);
        let b3: Tile<f32, { [1, 16, 16] }> = extract(bd, [t3, t0, t0]);
        let b0: Tile<f32, { [16, 16] }> = b0.reshape(const_shape![16, 16]);
        let b1: Tile<f32, { [16, 16] }> = b1.reshape(const_shape![16, 16]);
        let b2: Tile<f32, { [16, 16] }> = b2.reshape(const_shape![16, 16]);
        let b3: Tile<f32, { [16, 16] }> = b3.reshape(const_shape![16, 16]);
        let a10: Tile<f32, { [16, 16] }> = extract(a, [t1, t0]);
        let a32: Tile<f32, { [16, 16] }> = extract(a, [t3, t2]);
        let x10: Tile<f32, { [16, 16] }> = mm3a::<16, 16, 16>(a10, 1024.0f32, b0);
        let x10: Tile<f32, { [16, 16] }> = z16 - mm3::<16, 16, 16>(b1, x10);
        let x32: Tile<f32, { [16, 16] }> = mm3a::<16, 16, 16>(a32, 1024.0f32, b2);
        let x32: Tile<f32, { [16, 16] }> = z16 - mm3::<16, 16, 16>(b3, x32);
        let d1t: Tile<f32, { [16, 32] }> = cat(b0, z16, 1i32);
        let d1b: Tile<f32, { [16, 32] }> = cat(x10, b1, 1i32);
        let d1: Tile<f32, { [32, 32] }> = cat(d1t, d1b, 0i32);
        let d2t: Tile<f32, { [16, 32] }> = cat(b2, z16, 1i32);
        let d2b: Tile<f32, { [16, 32] }> = cat(x32, b3, 1i32);
        let d2: Tile<f32, { [32, 32] }> = cat(d2t, d2b, 0i32);
        let a21: Tile<f32, { [32, 32] }> = extract(a, [t1, t0]);
        let y: Tile<f32, { [32, 32] }> = mm3a::<32, 32, 32>(a21, 1024.0f32, d1);
        let y: Tile<f32, { [32, 32] }> = z32 - mm3::<32, 32, 32>(d2, y);
        let it: Tile<f32, { [32, 64] }> = cat(d1, z32, 1i32);
        let ib: Tile<f32, { [32, 64] }> = cat(y, d2, 1i32);
        cat(it, ib, 0i32)
    }

    /// One v-head's per-chunk WY data: `a` (strictly lower A), the decay
    /// factors, and β.
    fn head_a(
        g: &Tensor<f32, { [-1, -1] }>,
        beta: &Tensor<f32, { [-1, -1] }>,
        kk: Tile<f32, { [64, 64] }>,
        c: i32,
        j: i32,
        ok: Tile<bool, { [64, 1] }>,
    ) -> (Tile<f32, { [64, 64] }>, Tile<f32, { [64, 1] }>, Tile<f32, { [64, 1] }>, Tile<f32, { [64, 1] }>, f32) {
        let (hc, lc_): (Tile<f32, { [64, 1] }>, Tile<f32, { [64, 1] }>) = chunk_decay(g, c, j, ok);
        let (eglv, eg, kdv): (f32, Tile<f32, { [64, 1] }>, Tile<f32, { [64, 1] }>) = chunk_exps(hc, lc_);
        let z1: Tile<f32, { [64, 1] }> = constant(0.0f32, const_shape![64, 1]);
        let bt: Tile<f32, { [64, 1] }> = beta.partition(const_shape![64, 1]).load([c, j]);
        let bt: Tile<f32, { [64, 1] }> = select(ok, bt, z1);
        let mdec: Tile<f32, { [64, 64] }> = decay_matrix(hc, lc_);
        let lane: Tile<i32, { [64] }> = iota(const_shape![64]);
        let lr: Tile<i32, { [64, 1] }> = lane.reshape(const_shape![64, 1]);
        let lcj: Tile<i32, { [1, 64] }> = lane.reshape(const_shape![1, 64]);
        let strict: Tile<bool, { [64, 64] }> =
            gt_tile(lr.broadcast(const_shape![64, 64]), lcj.broadcast(const_shape![64, 64]));
        let z64: Tile<f32, { [64, 64] }> = constant(0.0f32, const_shape![64, 64]);
        let bb: Tile<f32, { [64, 64] }> = bt.broadcast(const_shape![64, 64]);
        let a: Tile<f32, { [64, 64] }> = select(strict, bb * kk * mdec, z64);
        (a, bt, eg, kdv, eglv)
    }

    /// Per chunk c and v-head j (qk head j / 2): `Inv = (I + A)⁻¹` (the 4
    /// diagonal 16 × 16 blocks by one forward substitution, then two block
    /// merges), `w = Inv
    /// (βe^G ⊙ K)` and `u = Inv (β ⊙ V)` (`[64, 128]` blocks `[c, j]` of `w` /
    /// `u`, `[>= ceil64(t), 4096]`), `kd = e^{G_63 − G}` (`[c, j]` 64 × 1
    /// blocks of `kd`, `[>= ceil64(t), 32]`) and `e^{G_63}` (`egl[c, j]`).
    /// `qkv` `[>= ceil64(t), 8192]` normalized q | k | v, `beta` / `g`
    /// `[>= ceil64(t), 32]`; `k_tile` / `v_tile0` = first k / v head's
    /// 128-tile. Grid: (ceil(t / 64), 32).
    #[cutile::entry(print_ir = false)]
    unsafe fn gdn_wy_chunk(
        w: &Tensor<f32, { [-1, -1] }>,
        u: &Tensor<f32, { [-1, -1] }>,
        kd: &Tensor<f32, { [-1, -1] }>,
        egl: &Tensor<f32, { [-1, -1] }>,
        qkv: &Tensor<f32, { [-1, -1] }>,
        beta: &Tensor<f32, { [-1, -1] }>,
        g: &Tensor<f32, { [-1, -1] }>,
        k_tile: i32,
        v_tile0: i32,
        t_len: f32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { w.set_token(gtok); u.set_token(gtok); kd.set_token(gtok); egl.set_token(gtok); qkv.set_token(gtok); beta.set_token(gtok); g.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let t_len: i32 = convert_scalar(t_len);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c: i32 = pid.0;
        let j: i32 = pid.1;
        let hk: i32 = j / 2i32;
        let ok: Tile<bool, { [64, 1] }> = row_mask(c, t_len);
        let okk: Tile<bool, { [64, 128] }> = ok.broadcast(const_shape![64, 128]);
        let z128: Tile<f32, { [64, 128] }> = constant(0.0f32, const_shape![64, 128]);
        let qp = qkv.partition(const_shape![64, 128]);
        let k: Tile<f32, { [64, 128] }> = qp.load([c, k_tile + hk]);
        let k: Tile<f32, { [64, 128] }> = select(okk, k, z128);
        // |k_i| <= 1 (l2-normalized): fixed power-of-two scale.
        let kh: Tile<f16, { [64, 128] }> = hi16::<64, 128>(k, 4096.0f32);
        let kl: Tile<f16, { [64, 128] }> = lo16::<64, 128>(k, 4096.0f32, kh);
        let kht: Tile<f16, { [128, 64] }> = kh.transpose();
        let klt: Tile<f16, { [128, 64] }> = kl.transpose();
        let kk: Tile<f32, { [64, 64] }> = mma3p::<64, 64, 128>(kh, kl, kht, klt);
        let s_kk: Tile<f32, { [64, 64] }> = constant(5.9604645e-8f32, const_shape![64, 64]); // 2^-24
        let kk: Tile<f32, { [64, 64] }> = kk * s_kk;

        let (a0, bt0, eg0, kd0, egl0): (
            Tile<f32, { [64, 64] }>,
            Tile<f32, { [64, 1] }>,
            Tile<f32, { [64, 1] }>,
            Tile<f32, { [64, 1] }>,
            f32,
        ) = head_a(g, beta, kk, c, j, ok);

        // Diagonal 16 × 16 blocks of (I + A)⁻¹ by forward substitution, side
        // by side: row i of block b is e_i − Σ_{k<i} A_b[i, k] Inv_b[k, :].
        let ad: Tile<f32, { [4, 16, 16] }> = diag_blocks(a0);
        let l16: Tile<i32, { [16] }> = iota(const_shape![16]);
        let r16: Tile<i32, { [1, 16, 1] }> = l16.reshape(const_shape![1, 16, 1]);
        let c16: Tile<i32, { [1, 1, 16] }> = l16.reshape(const_shape![1, 1, 16]);
        let r3: Tile<i32, { [4, 16, 16] }> = r16.broadcast(const_shape![4, 16, 16]);
        let c3: Tile<i32, { [4, 16, 16] }> = c16.broadcast(const_shape![4, 16, 16]);
        let z3: Tile<f32, { [4, 16, 16] }> = constant(0.0f32, const_shape![4, 16, 16]);
        let one3: Tile<f32, { [4, 16, 16] }> = constant(1.0f32, const_shape![4, 16, 16]);
        let t0: Tile<i32, { [] }> = scalar_to_tile(0i32);
        let mut v3: Tile<f32, { [4, 16, 16] }> = constant(0.0f32, const_shape![4, 16, 16]);
        for i in 0i32..16i32 {
            let it: Tile<i32, { [4, 16, 16] }> = broadcast_scalar(i, const_shape![4, 16, 16]);
            let rsel: Tile<bool, { [4, 16, 16] }> = eq_tile(r3, it);
            let arow: Tile<f32, { [4, 1, 16] }> = extract(ad, [t0, scalar_to_tile(i), t0]);
            let acol: Tile<f32, { [4, 16, 1] }> = arow.reshape(const_shape![4, 16, 1]);
            let ab: Tile<f32, { [4, 16, 16] }> = acol.broadcast(const_shape![4, 16, 16]);
            let pr: Tile<f32, { [4, 16] }> = reduce_sum(ab * v3, 1i32);
            let pr3: Tile<f32, { [4, 1, 16] }> = pr.reshape(const_shape![4, 1, 16]);
            let prb: Tile<f32, { [4, 16, 16] }> = pr3.broadcast(const_shape![4, 16, 16]);
            let e: Tile<f32, { [4, 16, 16] }> = select(eq_tile(c3, it), one3, z3);
            v3 = select(rsel, e - prb, v3);
        }
        let inv0: Tile<f32, { [64, 64] }> = merge_inv(a0, v3);

        let mut wp = unsafe { w.partition_full_mut(const_shape![64, 128]) };
        let mut up = unsafe { u.partition_full_mut(const_shape![64, 128]) };
        let mut kp = unsafe { kd.partition_full_mut(const_shape![64, 1]) };
        let mut ep = unsafe { egl.partition_full_mut(const_shape![1, 1]) };
        let si: f32 = dyn_scale::<64, 64>(inv0);
        let ih: Tile<f16, { [64, 64] }> = hi16::<64, 64>(inv0, si);
        let il: Tile<f16, { [64, 64] }> = lo16::<64, 64>(inv0, si, ih);
        let x: Tile<f32, { [64, 128] }> = (bt0 * eg0).broadcast(const_shape![64, 128]) * k;
        let xh: Tile<f16, { [64, 128] }> = hi16::<64, 128>(x, 4096.0f32);
        let xl: Tile<f16, { [64, 128] }> = lo16::<64, 128>(x, 4096.0f32, xh);
        let uw: f32 = (1.0f32 / si) * (1.0f32 / 4096.0f32);
        let wv: Tile<f32, { [64, 128] }> = mma3p::<64, 128, 64>(ih, il, xh, xl);
        wp.store(wv * uw.broadcast(const_shape![64, 128]), [c, j]);
        let v: Tile<f32, { [64, 128] }> = qp.load([c, v_tile0 + j]);
        let bv: Tile<f32, { [64, 128] }> = bt0.broadcast(const_shape![64, 128]) * select(okk, v, z128);
        let sv: f32 = dyn_scale::<64, 128>(bv);
        let vh: Tile<f16, { [64, 128] }> = hi16::<64, 128>(bv, sv);
        let vl: Tile<f16, { [64, 128] }> = lo16::<64, 128>(bv, sv, vh);
        let uu: f32 = (1.0f32 / si) * (1.0f32 / sv);
        let uv: Tile<f32, { [64, 128] }> = mma3p::<64, 128, 64>(ih, il, vh, vl);
        up.store(uv * uu.broadcast(const_shape![64, 128]), [c, j]);
        kp.store(kd0, [c, j]);
        ep.store(egl0.broadcast(const_shape![1, 1]), [c, j]);
    }

    /// The sequential part: one CTA per (v-head j, BV-column slice cv) keeps
    /// `S[j][:, cv*BV..]` (`[128, BV]` f32) in registers across the chunks;
    /// per chunk it stores `S` (the chunk's start state) to `h[c * 32 + j]`,
    /// forms `Δ = u − w S` (stored to `dl`, `[>= ceil64(t), 4096]`) and
    /// advances `S ← e^{G_63} S + (kd ⊙ K)ᵀ Δ`. Reads `s_old` once, writes
    /// `s_new` once. Grid: (32, 128 / BV).
    #[cutile::entry(print_ir = false)]
    unsafe fn gdn_wy_state<const BV: i32>(
        h: &Tensor<f32, { [-1, -1, -1] }>,
        dl: &Tensor<f32, { [-1, -1] }>,
        s_new: &Tensor<f32, { [-1, -1, -1] }>,
        s_old: &Tensor<f32, { [-1, -1, -1] }>,
        qkv: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f32, { [-1, -1] }>,
        u: &Tensor<f32, { [-1, -1] }>,
        kd: &Tensor<f32, { [-1, -1] }>,
        egl: &Tensor<f32, { [-1, -1] }>,
        k_tile: i32,
        nvc: i32,
        t_len: f32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { h.set_token(gtok); dl.set_token(gtok); s_new.set_token(gtok); s_old.set_token(gtok); qkv.set_token(gtok); w.set_token(gtok); u.set_token(gtok); kd.set_token(gtok); egl.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let t_len: i32 = convert_scalar(t_len);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let j: i32 = pid.0;
        let cv: i32 = pid.1;
        let hk: i32 = j / 2i32;
        let s3: Tile<f32, { [1, 128, BV] }> = s_old.partition(const_shape![1, 128, BV]).load([j, 0i32, cv]);
        let mut s: Tile<f32, { [128, BV] }> = s3.reshape(const_shape![128, BV]);
        let qp = qkv.partition(const_shape![64, 128]);
        let wpp = w.partition(const_shape![64, 128]);
        let upp = u.partition(const_shape![64, BV]);
        let kdp = kd.partition(const_shape![64, 1]);
        let egp = egl.partition(const_shape![1, 1]);
        let mut hp = unsafe { h.partition_full_mut(const_shape![1, 128, BV]) };
        let mut dp = unsafe { dl.partition_full_mut(const_shape![64, BV]) };
        let col: i32 = j * nvc + cv;
        let nch: i32 = (t_len + 63i32) / 64i32;
        for c in 0i32..nch {
            // Everything but `S` first (independent of the chain).
            let k: Tile<f32, { [64, 128] }> = qp.load([c, k_tile + hk]);
            let wt: Tile<f32, { [64, 128] }> = wpp.load([c, j]);
            let ut: Tile<f32, { [64, BV] }> = upp.load([c, col]);
            let kdt: Tile<f32, { [64, 1] }> = kdp.load([c, j]);
            let e1: Tile<f32, { [1, 1] }> = egp.load([c, j]);
            let ev: f32 = tile_to_scalar(e1.reshape(const_shape![]));
            // Rows past t: k is junk but kd and Δ are 0 there (w = u = 0).
            let ok: Tile<bool, { [64, 1] }> = row_mask(c, t_len);
            let z1: Tile<f32, { [64, 1] }> = constant(0.0f32, const_shape![64, 1]);
            let z128: Tile<f32, { [64, 128] }> = constant(0.0f32, const_shape![64, 128]);
            let okk: Tile<bool, { [64, 128] }> = ok.broadcast(const_shape![64, 128]);
            let kdt: Tile<f32, { [64, 1] }> = select(ok, kdt, z1);
            let kdm: Tile<f32, { [64, 128] }> = kdt.broadcast(const_shape![64, 128]) * k;
            let kdm: Tile<f32, { [64, 128] }> = select(okk, kdm, z128);
            let kh: Tile<f16, { [64, 128] }> = hi16::<64, 128>(kdm, 4096.0f32);
            let kl: Tile<f16, { [64, 128] }> = lo16::<64, 128>(kdm, 4096.0f32, kh);
            let kht: Tile<f16, { [128, 64] }> = kh.transpose();
            let klt: Tile<f16, { [128, 64] }> = kl.transpose();
            let sw: f32 = dyn_scale::<64, 128>(wt);
            let wh: Tile<f16, { [64, 128] }> = hi16::<64, 128>(wt, sw);
            let wl: Tile<f16, { [64, 128] }> = lo16::<64, 128>(wt, sw, wh);

            hp.store(s.reshape(const_shape![1, 128, BV]), [c * 32i32 + j, 0i32, cv]);
            let ss: f32 = dyn_scale::<128, BV>(s);
            let sh: Tile<f16, { [128, BV] }> = hi16::<128, BV>(s, ss);
            let sl: Tile<f16, { [128, BV] }> = lo16::<128, BV>(s, ss, sh);
            let ws: Tile<f32, { [64, BV] }> = mma3p::<64, BV, 128>(wh, wl, sh, sl);
            let uw: f32 = (1.0f32 / sw) * (1.0f32 / ss);
            let dn: Tile<f32, { [64, BV] }> = ut - ws * uw.broadcast(const_shape![64, BV]);
            dp.store(dn, [c, col]);
            let sd: f32 = dyn_scale::<64, BV>(dn);
            let dh: Tile<f16, { [64, BV] }> = hi16::<64, BV>(dn, sd);
            let dlo: Tile<f16, { [64, BV] }> = lo16::<64, BV>(dn, sd, dh);
            let ku: Tile<f32, { [128, BV] }> = mma3p::<128, BV, 64>(kht, klt, dh, dlo);
            let uk: f32 = (1.0f32 / 4096.0f32) * (1.0f32 / sd);
            s = s * ev.broadcast(const_shape![128, BV]) + ku * uk.broadcast(const_shape![128, BV]);
        }
        let s3o: Tile<f32, { [1, 128, BV] }> = s.reshape(const_shape![1, 128, BV]);
        let mut spm = unsafe { s_new.partition_full_mut(const_shape![1, 128, BV]) };
        spm.store(s3o, [j, 0i32, cv]);
    }

    /// Outputs, parallel over chunks: `o = (e^G ⊙ Q) h_c + ((Q Kᵀ) ⊙
    /// e^{G_i − G_j}) Δ` for chunk c, v-head j, BV columns cv (rows of the
    /// last chunk past `t` are junk). `o` `[>= ceil64(t), 4096]`.
    /// Grid: (ceil(t / 64), 32, 128 / BV).
    #[cutile::entry(print_ir = false)]
    unsafe fn gdn_wy_out<const BV: i32>(
        o: &Tensor<f32, { [-1, -1] }>,
        qkv: &Tensor<f32, { [-1, -1] }>,
        g: &Tensor<f32, { [-1, -1] }>,
        h: &Tensor<f32, { [-1, -1, -1] }>,
        dl: &Tensor<f32, { [-1, -1] }>,
        k_tile: i32,
        nvc: i32,
        t_len: f32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { o.set_token(gtok); qkv.set_token(gtok); g.set_token(gtok); h.set_token(gtok); dl.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let t_len: i32 = convert_scalar(t_len);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c: i32 = pid.0;
        let j: i32 = pid.1;
        let cv: i32 = pid.2;
        let hk: i32 = j / 2i32;
        let col: i32 = j * nvc + cv;
        let ok: Tile<bool, { [64, 1] }> = row_mask(c, t_len);
        let okk: Tile<bool, { [64, 128] }> = ok.broadcast(const_shape![64, 128]);
        let z128: Tile<f32, { [64, 128] }> = constant(0.0f32, const_shape![64, 128]);
        let qp = qkv.partition(const_shape![64, 128]);
        let q: Tile<f32, { [64, 128] }> = qp.load([c, hk]);
        let k: Tile<f32, { [64, 128] }> = qp.load([c, k_tile + hk]);
        let q: Tile<f32, { [64, 128] }> = select(okk, q, z128);
        let k: Tile<f32, { [64, 128] }> = select(okk, k, z128);
        let (hc, lc_): (Tile<f32, { [64, 1] }>, Tile<f32, { [64, 1] }>) = chunk_decay(g, c, j, ok);
        let (_egl, eg, _kd): (f32, Tile<f32, { [64, 1] }>, Tile<f32, { [64, 1] }>) = chunk_exps(hc, lc_);
        let mdec: Tile<f32, { [64, 64] }> = decay_matrix(hc, lc_);
        let kh: Tile<f16, { [64, 128] }> = hi16::<64, 128>(k, 4096.0f32);
        let kl: Tile<f16, { [64, 128] }> = lo16::<64, 128>(k, 4096.0f32, kh);
        let qh: Tile<f16, { [64, 128] }> = hi16::<64, 128>(q, 32768.0f32);
        let ql: Tile<f16, { [64, 128] }> = lo16::<64, 128>(q, 32768.0f32, qh);
        let kht: Tile<f16, { [128, 64] }> = kh.transpose();
        let klt: Tile<f16, { [128, 64] }> = kl.transpose();
        let qk: Tile<f32, { [64, 64] }> = mma3p::<64, 64, 128>(qh, ql, kht, klt);
        let s_qk: Tile<f32, { [64, 64] }> = constant(7.4505806e-9f32, const_shape![64, 64]); // 2^-27
        let pmt: Tile<f32, { [64, 64] }> = qk * s_qk * mdec;
        let qd: Tile<f32, { [64, 128] }> = eg.broadcast(const_shape![64, 128]) * q;
        let qdh: Tile<f16, { [64, 128] }> = hi16::<64, 128>(qd, 32768.0f32);
        let qdl: Tile<f16, { [64, 128] }> = lo16::<64, 128>(qd, 32768.0f32, qdh);
        let h3: Tile<f32, { [1, 128, BV] }> = h.partition(const_shape![1, 128, BV]).load([c * 32i32 + j, 0i32, cv]);
        let ht: Tile<f32, { [128, BV] }> = h3.reshape(const_shape![128, BV]);
        let sh_: f32 = dyn_scale::<128, BV>(ht);
        let hh: Tile<f16, { [128, BV] }> = hi16::<128, BV>(ht, sh_);
        let hl: Tile<f16, { [128, BV] }> = lo16::<128, BV>(ht, sh_, hh);
        let o1: Tile<f32, { [64, BV] }> = mma3p::<64, BV, 128>(qdh, qdl, hh, hl);
        let uq: f32 = (1.0f32 / 32768.0f32) * (1.0f32 / sh_);
        let dt: Tile<f32, { [64, BV] }> = dl.partition(const_shape![64, BV]).load([c, col]);
        let o2: Tile<f32, { [64, BV] }> = mm3::<64, BV, 64>(pmt, dt);
        let mut op = unsafe { o.partition_full_mut(const_shape![64, BV]) };
        op.store(o1 * uq.broadcast(const_shape![64, BV]) + o2, [c, col]);
    }

    /// `src[row * ld + col]` for the lanes of `ok` (0 elsewhere).
    fn gather16(
        src: &Tensor<f32, { [-1, -1] }>,
        rows: Tile<i32, { [16, 128] }>,
        cols: Tile<i32, { [16, 128] }>,
        ld: i32,
        ok: Tile<bool, { [16, 128] }>,
    ) -> Tile<f32, { [16, 128] }> {
        let zi: Tile<i32, { [16, 128] }> = constant(0i32, const_shape![16, 128]);
        let ldt: Tile<i32, { [16, 128] }> = broadcast_scalar(ld, const_shape![16, 128]);
        let off: Tile<i32, { [16, 128] }> = select(ok, rows * ldt + cols, zi);
        let base: PointerTile<*const f32, { [] }> = pointer_to_tile(src.as_ptr());
        let base1: PointerTile<*const f32, { [1, 1] }> = base.reshape(const_shape![1, 1]);
        let base2: PointerTile<*const f32, { [16, 128] }> = base1.broadcast(const_shape![16, 128]);
        let pa: PointerTile<*const f32, { [16, 128] }> = addptr_tile(base2, off);
        // SAFETY: unmasked lanes address rows the caller proved in range.
        let (x, _t): (Tile<f32, { [16, 128] }>, Token) =
            unsafe { load_ptr_tko(pa, ordering::Relaxed, Some(scope::Device), Some(ok), None, None, Latency::<0>) };
        let z: Tile<f32, { [16, 128] }> = constant(0.0f32, const_shape![16, 128]);
        select(ok, x, z)
    }

    /// `gdn_prep` for 16 rows per CTA (the one-row CTAs ran at ~140 GB/s:
    /// 1.2 ms at T = 2048). Same per-row arithmetic. With `fast == 1`
    /// (`proj` holds `ceil16(t)` rows, `p1..p3` = `proj` viewed from rows
    /// 15, 14, 13 — i.e. 16 − lag) the conv lags of blocks past the first are
    /// aligned tile loads; otherwise (and for block 0, which reads
    /// `conv_old`) they are masked gathers (row stride `proj_ld`, `conv_old`
    /// row stride `st_ld`), so `proj` may hold exactly `t` rows.
    /// `qkv` / `beta` / `g` need `ceil16(t)` rows. The CTAs of the last row block also write
    /// the conv-state advance. Grid: (ceil(t / 16), nqkv + 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn gdn_prep_tb(
        qkv: &Tensor<f32, { [-1, -1] }>,
        beta: &Tensor<f32, { [-1, -1] }>,
        g: &Tensor<f32, { [-1, -1] }>,
        conv_new: &Tensor<f32, { [-1, -1] }>,
        proj: &Tensor<f32, { [-1, -1] }>,
        p1: &Tensor<f32, { [-1, -1] }>,
        p2: &Tensor<f32, { [-1, -1] }>,
        p3: &Tensor<f32, { [-1, -1] }>,
        conv_old: &Tensor<f32, { [-1, -1] }>,
        wl: &Tensor<f32, { [-1, -1] }>,
        a_log: &Tensor<f32, { [-1] }>,
        dt_bias: &Tensor<f32, { [-1] }>,
        nq: i32,
        nqk: i32,
        nqkv: i32,
        b_col0: i32,
        a_col0: i32,
        eps: f32,
        q_scale: f32,
        c0: i32,
        proj_ld: i32,
        st_ld: i32,
        fast: i32,
        step: &Tensor<i32, { [-1] }>,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { qkv.set_token(gtok); beta.set_token(gtok); g.set_token(gtok); conv_new.set_token(gtok); proj.set_token(gtok); p1.set_token(gtok); p2.set_token(gtok); p3.set_token(gtok); conv_old.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let t_len: i32 = sp_get(step, 1i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tb: i32 = pid.0;
        let c: i32 = pid.1 + c0;
        let t0: i32 = tb * 16i32;
        let l16: Tile<i32, { [16] }> = iota(const_shape![16]);
        let r16: Tile<i32, { [16] }> = l16 + broadcast_scalar(t0, const_shape![16]);
        let rows: Tile<i32, { [16, 128] }> = r16.reshape(const_shape![16, 1]).broadcast(const_shape![16, 128]);
        let tl: Tile<i32, { [16, 128] }> = broadcast_scalar(t_len, const_shape![16, 128]);
        let live: Tile<bool, { [16, 128] }> = lt_tile(rows, tl);
        let zi: Tile<i32, { [16, 128] }> = constant(0i32, const_shape![16, 128]);
        if c < nqkv {
            let l128: Tile<i32, { [128] }> = iota(const_shape![128]);
            let c128: Tile<i32, { [128] }> = l128 + broadcast_scalar(c * 128i32, const_shape![128]);
            let cols: Tile<i32, { [16, 128] }> = c128.reshape(const_shape![1, 128]).broadcast(const_shape![16, 128]);
            let three: Tile<i32, { [16, 128] }> = constant(3i32, const_shape![16, 128]);
            let wp = wl.partition(const_shape![1, 128]);
            let mut acc: Tile<f32, { [16, 128] }> = constant(0.0f32, const_shape![16, 128]);
            for lag in 0i32..4i32 {
                let mut xr: Tile<f32, { [16, 128] }> = constant(0.0f32, const_shape![16, 128]);
                if fast == 1i32 && (tb > 0i32 || lag == 0i32) {
                    // Aligned tiles: `p<lag>` is `proj` from row 16 − lag, so
                    // its block tb − 1 holds rows t0 − lag .. t0 + 15 − lag.
                    if lag == 0i32 {
                        xr = proj.partition(const_shape![16, 128]).load([tb, c]);
                    } else if lag == 1i32 {
                        xr = p1.partition(const_shape![16, 128]).load([tb - 1i32, c]);
                    } else if lag == 2i32 {
                        xr = p2.partition(const_shape![16, 128]).load([tb - 1i32, c]);
                    } else {
                        xr = p3.partition(const_shape![16, 128]).load([tb - 1i32, c]);
                    }
                } else {
                    let r: Tile<i32, { [16, 128] }> = rows - broadcast_scalar(lag, const_shape![16, 128]);
                    let in_src: Tile<bool, { [16, 128] }> = ge_tile(r, zi) & live;
                    let in_st: Tile<bool, { [16, 128] }> = lt_tile(r, zi) & live;
                    let xs: Tile<f32, { [16, 128] }> = gather16(proj, r, cols, proj_ld, in_src);
                    let xo: Tile<f32, { [16, 128] }> = gather16(conv_old, r + three, cols, st_ld, in_st);
                    xr = select(in_src, xs, xo);
                }
                let wv: Tile<f32, { [1, 128] }> = wp.load([lag, c]);
                acc = acc + wv.broadcast(const_shape![16, 128]) * xr;
            }
            let one: Tile<f32, { [16, 128] }> = constant(1.0f32, const_shape![16, 128]);
            let zero: Tile<f32, { [16, 128] }> = constant(0.0f32, const_shape![16, 128]);
            let sig: Tile<f32, { [16, 128] }> = true_div(one, one + exp(zero - acc));
            let mut y: Tile<f32, { [16, 128] }> = acc * sig;
            if c < nqk {
                let ss: Tile<f32, { [16] }> = reduce_sum(y * y, 1i32);
                let ss2: Tile<f32, { [16, 1] }> = ss.reshape(const_shape![16, 1]);
                let epst: Tile<f32, { [16, 1] }> = broadcast_scalar(eps, const_shape![16, 1]);
                let mut inv: Tile<f32, { [16, 1] }> = rsqrt(ss2 + epst, ftz::Disabled);
                if c < nq {
                    inv = inv * broadcast_scalar(q_scale, const_shape![16, 1]);
                }
                y = y * inv.broadcast(const_shape![16, 128]);
            }
            let mut op = unsafe { qkv.partition_full_mut(const_shape![16, 128]) };
            op.store(y, [tb, c]);
            // Conv-state advance `new = cat(old, x[0..t_len])[-3:]`.
            if tb == (t_len - 1i32) / 16i32 {
                let sp = proj.partition(const_shape![1, 128]);
                let stp = conv_old.partition(const_shape![1, 128]);
                let mut np = unsafe { conv_new.partition_full_mut(const_shape![1, 128]) };
                for i in 0i32..3i32 {
                    let r: i32 = t_len - 3i32 + i;
                    let mut v: Tile<f32, { [1, 128] }> = constant(0.0f32, const_shape![1, 128]);
                    if r >= 0i32 {
                        v = sp.load([r, c]);
                    } else {
                        v = stp.load([3i32 + r, c]);
                    }
                    np.store(v, [i, c]);
                }
            }
        } else {
            let l32: Tile<i32, { [32] }> = iota(const_shape![32]);
            let rows32: Tile<i32, { [16, 32] }> = r16.reshape(const_shape![16, 1]).broadcast(const_shape![16, 32]);
            let c32: Tile<i32, { [16, 32] }> = l32.reshape(const_shape![1, 32]).broadcast(const_shape![16, 32]);
            let tl32: Tile<i32, { [16, 32] }> = broadcast_scalar(t_len, const_shape![16, 32]);
            let ok: Tile<bool, { [16, 32] }> = lt_tile(rows32, tl32);
            let z32i: Tile<i32, { [16, 32] }> = constant(0i32, const_shape![16, 32]);
            let ld: Tile<i32, { [16, 32] }> = broadcast_scalar(proj_ld, const_shape![16, 32]);
            let base: PointerTile<*const f32, { [] }> = pointer_to_tile(proj.as_ptr());
            let base1: PointerTile<*const f32, { [1, 1] }> = base.reshape(const_shape![1, 1]);
            let base2: PointerTile<*const f32, { [16, 32] }> = base1.broadcast(const_shape![16, 32]);
            let offb: Tile<i32, { [16, 32] }> =
                select(ok, rows32 * ld + c32 + broadcast_scalar(b_col0, const_shape![16, 32]), z32i);
            let offa: Tile<i32, { [16, 32] }> =
                select(ok, rows32 * ld + c32 + broadcast_scalar(a_col0, const_shape![16, 32]), z32i);
            let pb: PointerTile<*const f32, { [16, 32] }> = addptr_tile(base2, offb);
            let pa: PointerTile<*const f32, { [16, 32] }> = addptr_tile(base2, offa);
            // SAFETY: unmasked lanes are rows < t_len of `proj`.
            let (b, _t1): (Tile<f32, { [16, 32] }>, Token) =
                unsafe { load_ptr_tko(pb, ordering::Relaxed, Some(scope::Device), Some(ok), None, None, Latency::<0>) };
            let (a, _t2): (Tile<f32, { [16, 32] }>, Token) =
                unsafe { load_ptr_tko(pa, ordering::Relaxed, Some(scope::Device), Some(ok), None, None, Latency::<0>) };
            let zero: Tile<f32, { [16, 32] }> = constant(0.0f32, const_shape![16, 32]);
            let b: Tile<f32, { [16, 32] }> = select(ok, b, zero);
            let a: Tile<f32, { [16, 32] }> = select(ok, a, zero);
            let al: Tile<f32, { [32] }> = a_log.partition(const_shape![32]).load([0i32]);
            let dt: Tile<f32, { [32] }> = dt_bias.partition(const_shape![32]).load([0i32]);
            let al: Tile<f32, { [16, 32] }> = al.reshape(const_shape![1, 32]).broadcast(const_shape![16, 32]);
            let dt: Tile<f32, { [16, 32] }> = dt.reshape(const_shape![1, 32]).broadcast(const_shape![16, 32]);
            let one: Tile<f32, { [16, 32] }> = constant(1.0f32, const_shape![16, 32]);
            let bt: Tile<f32, { [16, 32] }> = true_div(one, one + exp(zero - b));
            let x: Tile<f32, { [16, 32] }> = a + dt;
            let ax: Tile<f32, { [16, 32] }> = absf(x);
            let spl: Tile<f32, { [16, 32] }> = max_tile(x, zero) + log(one + exp(zero - ax));
            let gt: Tile<f32, { [16, 32] }> = zero - exp(al) * spl;
            let mut bp = unsafe { beta.partition_full_mut(const_shape![16, 32]) };
            bp.store(bt, [tb, 0i32]);
            let mut gp = unsafe { g.partition_full_mut(const_shape![16, 32]) };
            gp.store(gt, [tb, 0i32]);
        }
    }

    /// `gdn_out` for 16 rows per CTA: `w · o · rsqrt(mean(o²) + eps) · σ(z)`
    /// → f16, `z` gathered from `proj` (row stride `proj_ld`, column
    /// `z_col0 + 128 h`; may hold exactly `t` rows). `o` / `o16` need
    /// `ceil16(t)` rows. Grid: (ceil(t / 16), 32).
    #[cutile::entry(print_ir = false)]
    unsafe fn gdn_out_tb(
        o16: &Tensor<f16, { [-1, -1] }>,
        o: &Tensor<f32, { [-1, -1] }>,
        proj: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f32, { [-1] }>,
        z_col0: i32,
        proj_ld: i32,
        eps: f32,
        step: &Tensor<i32, { [-1] }>,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { o16.set_token(gtok); o.set_token(gtok); proj.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let t_len: i32 = sp_get(step, 1i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tb: i32 = pid.0;
        let h: i32 = pid.1;
        let l16: Tile<i32, { [16] }> = iota(const_shape![16]);
        let r16: Tile<i32, { [16] }> = l16 + broadcast_scalar(tb * 16i32, const_shape![16]);
        let rows: Tile<i32, { [16, 128] }> = r16.reshape(const_shape![16, 1]).broadcast(const_shape![16, 128]);
        let tl: Tile<i32, { [16, 128] }> = broadcast_scalar(t_len, const_shape![16, 128]);
        let live: Tile<bool, { [16, 128] }> = lt_tile(rows, tl);
        let l128: Tile<i32, { [128] }> = iota(const_shape![128]);
        let c128: Tile<i32, { [128] }> = l128 + broadcast_scalar(z_col0 + h * 128i32, const_shape![128]);
        let cols: Tile<i32, { [16, 128] }> = c128.reshape(const_shape![1, 128]).broadcast(const_shape![16, 128]);
        let x: Tile<f32, { [16, 128] }> = o.partition(const_shape![16, 128]).load([tb, h]);
        let z: Tile<f32, { [16, 128] }> = gather16(proj, rows, cols, proj_ld, live);
        let wv: Tile<f32, { [128] }> = w.partition(const_shape![128]).load([0i32]);
        let wv: Tile<f32, { [16, 128] }> = wv.reshape(const_shape![1, 128]).broadcast(const_shape![16, 128]);
        let ss: Tile<f32, { [16] }> = reduce_sum(x * x, 1i32);
        let ss2: Tile<f32, { [16, 1] }> = ss.reshape(const_shape![16, 1]);
        let k: Tile<f32, { [16, 1] }> = constant(0.0078125f32, const_shape![16, 1]);
        let epst: Tile<f32, { [16, 1] }> = broadcast_scalar(eps, const_shape![16, 1]);
        let inv: Tile<f32, { [16, 1] }> = rsqrt(ss2 * k + epst, ftz::Disabled);
        let one: Tile<f32, { [16, 128] }> = constant(1.0f32, const_shape![16, 128]);
        let zero: Tile<f32, { [16, 128] }> = constant(0.0f32, const_shape![16, 128]);
        let sig: Tile<f32, { [16, 128] }> = true_div(one, one + exp(zero - z));
        let y: Tile<f32, { [16, 128] }> = wv * (x * inv.broadcast(const_shape![16, 128])) * sig;
        let y16: Tile<f16, { [16, 128] }> = convert_tile(y);
        let mut op = unsafe { o16.partition_full_mut(const_shape![16, 128]) };
        op.store(y16, [tb, h]);
    }
}

pub use qwen4_gdn_wy_kernels::{gdn_out_tb, gdn_prep_tb, gdn_wy_chunk, gdn_wy_out, gdn_wy_state};

/// Smallest chunk length that takes the WY path in `gdn_core`'s `Auto`
/// mode: `GROUT_QWEN4_GDN_WY=0` disables it (sequential scan always),
/// `GROUT_QWEN4_GDN_WY_MIN=<t>` sets the threshold (default 128: the bench crossover);
/// `set_wy_min_t` overrides both (A/B runs in one process).
pub fn wy_min_t() -> usize {
    use std::sync::atomic::Ordering;
    let v = WY_MIN.load(Ordering::Relaxed);
    if v != 0 {
        return v;
    }
    let v = if std::env::var("GROUT_QWEN4_GDN_WY").is_ok_and(|v| v == "0") {
        usize::MAX
    } else {
        std::env::var("GROUT_QWEN4_GDN_WY_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(128).max(1)
    };
    WY_MIN.store(v, Ordering::Relaxed);
    v
}

/// Sets `wy_min_t` (`usize::MAX` = sequential scan only).
pub fn set_wy_min_t(t: usize) {
    WY_MIN.store(t.max(1), std::sync::atomic::Ordering::Relaxed);
}

static WY_MIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `t_max` rounded up to whole 64-row chunks.
pub fn wy_rows(t_max: usize) -> usize {
    t_max.div_ceil(WY_C) * WY_C
}

/// Whether `t` rows fit the WY path's 64-row chunk loads in `sc`.
pub fn wy_fits(sc: &GdnScratch, t: usize) -> bool {
    wy_rows(t) <= sc.qkv.shape()[0] as usize
}

/// The chunked scan: same contract as `gdn_scan` (reads `s_old`, `sc.qkv`,
/// `sc.beta`, `sc.g` rows `< t`; writes `sc.o` rows `< t` and `s_new`), in
/// sub-batches of `sc.wy.rows` rows. Needs `wy_fits(sc, t)`.
pub(super) fn gdn_wy_scan(
    ctx: &ExecutionContext,
    sc: &GdnScratch,
    s_old: &Tensor<f32>,
    s_new: &Tensor<f32>,
    t: usize,
) -> Result<()> {
    let wy = &sc.wy;
    let nsub = t.div_ceil(wy.rows);
    let mut src: &Tensor<f32> = s_old;
    for i in 0..nsub {
        let r0 = i * wy.rows;
        let n = wy.rows.min(t - r0);
        let pad = wy_rows(n);
        let dst: &Tensor<f32> = if (nsub - 1 - i) % 2 == 0 { s_new } else { &wy.s };
        // SAFETY: r0 + pad <= wy_rows(t) <= the scratch rows (`wy_fits`);
        // the views don't outlive `sc`.
        let (qkv, beta, g, o) = unsafe {
            (
                rows_view(&sc.qkv, r0, pad),
                rows_view(&sc.beta, r0, pad),
                rows_view(&sc.g, r0, pad),
                rows_view(&sc.o, r0, pad),
            )
        };
        wy_sub(ctx, wy, &qkv, &beta, &g, &o, src, dst, n)?;
        src = dst;
    }
    Ok(())
}

/// One sub-batch of `n <= wy.rows` rows.
fn wy_sub(
    ctx: &ExecutionContext,
    wy: &WyScratch,
    qkv: &Tensor<f32>,
    beta: &Tensor<f32>,
    g: &Tensor<f32>,
    o: &Tensor<f32>,
    s_old: &Tensor<f32>,
    s_new: &Tensor<f32>,
    n: usize,
) -> Result<()> {
    let nch = n.div_ceil(WY_C);
    unsafe {
        q4pdl!(gdn_wy_chunk(
            &*wy.w,
            &*wy.u,
            &*wy.kd,
            &*wy.egl,
            qkv,
            beta,
            g,
            GDN_QK_HEADS as i32,
            (GDN_V0 / GDN_DV) as i32,
            hint_free(n),
        )
        .compile_options(opts("CHUNK", 2, 0))
        .grid((nch as u32, GDN_V_HEADS as u32, 1)))
        .execute(ctx)
    }
    .map_err(kerr("gdn_wy_chunk"))?;
    let nvc = GDN_DV / WY_BV;
    unsafe {
        q4pdl!(gdn_wy_state(
            &*wy.h,
            &*wy.d,
            s_new,
            s_old,
            qkv,
            &*wy.w,
            &*wy.u,
            &*wy.kd,
            &*wy.egl,
            GDN_QK_HEADS as i32,
            nvc as i32,
            hint_free(n),
        )
        .generics(vec![WY_BV.to_string()])
        .compile_options(opts("STATE", 0, 8))
        .grid((GDN_V_HEADS as u32, nvc as u32, 1)))
        .execute(ctx)
    }
    .map_err(kerr("gdn_wy_state"))?;
    let nvo = GDN_DV / WY_OUT_BV;
    unsafe {
        q4pdl!(gdn_wy_out(o, qkv, g, &*wy.h, &*wy.d, GDN_QK_HEADS as i32, nvo as i32, hint_free(n))
            .generics(vec![WY_OUT_BV.to_string()])
            .compile_options(opts("WOUT", 0, 0))
            .grid((nch as u32, GDN_V_HEADS as u32, nvo as u32)))
            .execute(ctx)
    }
    .map_err(kerr("gdn_wy_out"))?;
    Ok(())
}

/// Rows per `gdn_prep_tb` / `gdn_out_tb` CTA.
pub const TB: usize = 16;

/// Whether `gdn_core` uses the 16-row prep / out kernels for `t` rows
/// (`GROUT_QWEN4_GDN_TB=0` keeps the one-row kernels).
pub fn tb_ok(sc: &GdnScratch, t: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("GROUT_QWEN4_GDN_TB").is_ok_and(|v| v == "0"))
        && t.div_ceil(TB) * TB <= sc.qkv.shape()[0] as usize
}

/// `gdn_prep_tb` launch (same outputs as `gdn_prep`).
pub(super) fn prep_tb(
    ctx: &ExecutionContext,
    w: GdnCoreWeights<'_>,
    proj: &Tensor<f32>,
    sp: &Tensor<i32>,
    t: usize,
    conv_old: &Tensor<f32>,
    conv_new: &Tensor<f32>,
    sc: &GdnScratch,
) -> Result<()> {
    let nqkv = GDN_QKV / GDN_DK;
    let prow = proj.shape()[0] as usize;
    let pad = t.div_ceil(TB) * TB;
    let fast = prow >= pad && pad > TB;
    // SAFETY: with `fast`, rows 16 - lag + (pad - 16) <= pad <= prow; the
    // views are only read when `fast`, and don't outlive `proj`.
    let p: [D<f32>; 3] = std::array::from_fn(|i| unsafe {
        if fast { rows_view(proj, TB - 1 - i, pad - TB) } else { rows_view(proj, 0, prow.min(1)) }
    });
    unsafe {
        q4pdl!(gdn_prep_tb(
            &*sc.qkv,
            &*sc.beta,
            &*sc.g,
            conv_new,
            proj,
            &p[0],
            &p[1],
            &p[2],
            conv_old,
            w.conv,
            w.a_log,
            w.dt_bias,
            (GDN_K0 / GDN_DK) as i32,
            (GDN_V0 / GDN_DK) as i32,
            nqkv as i32,
            GDN_B0 as i32,
            GDN_A0 as i32,
            1e-6f32,
            1.0 / (GDN_DK as f32).sqrt(),
            0,
            proj.shape()[1],
            conv_old.shape()[1],
            fast as i32,
            sp,
        )
        .compile_options(opts("PREP_TB", 2, 0))
        .grid((t.div_ceil(TB) as u32, nqkv as u32 + 1, 1)))
        .execute(ctx)
    }
    .map_err(kerr("gdn_prep_tb"))?;
    Ok(())
}

/// `gdn_out_tb` launch (same output as `gdn_out`).
pub(super) fn out_tb(
    ctx: &ExecutionContext,
    w: GdnCoreWeights<'_>,
    proj: &Tensor<f32>,
    sp: &Tensor<i32>,
    t: usize,
    sc: &GdnScratch,
) -> Result<()> {
    unsafe {
        q4pdl!(gdn_out_tb(&*sc.o16, &*sc.o, proj, w.norm, GDN_Z0 as i32, proj.shape()[1], RMS_EPS, sp)
            .compile_options(opts("OUT_TB", 2, 0))
            .grid((t.div_ceil(TB) as u32, GDN_V_HEADS as u32, 1)))
            .execute(ctx)
    }
    .map_err(kerr("gdn_out_tb"))?;
    Ok(())
}

/// Compile options for one of this file's kernels: built-in defaults,
/// overridden by `GROUT_QWEN4_GDN_OPT_<KERNEL>=<occupancy>[,<warps>]`
/// (0 = compiler default), e.g. `GROUT_QWEN4_GDN_OPT_PREP_TB=2,4`.
fn opts(name: &str, occ: i32, warps: i32) -> CompileOptions {
    let (mut occ, mut warps) = (occ, warps);
    if let Ok(v) = std::env::var(format!("GROUT_QWEN4_GDN_OPT_{name}")) {
        let mut it = v.split(',').map(|x| x.trim().parse::<i32>().unwrap_or(0));
        occ = it.next().unwrap_or(0);
        warps = it.next().unwrap_or(0);
    }
    let mut o = CompileOptions::default();
    if occ > 0 {
        o = o.occupancy(occ);
    }
    if warps > 0 {
        o = o.num_worker_warps_per_cta(warps);
    }
    o
}
