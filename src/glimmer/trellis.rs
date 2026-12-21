//! Weight-only block-Viterbi trellis quantizer (QTIP-style, no RHT / no Hessian) in Rust cuTile.
//!
//! Each row of a weight matrix `[N, K]` is split into independent blocks of `BLOCK_LEN = 128` weights
//! (matching `oxide-kernels/src/glimmer.rs`'s 128-element K-spans). With `V = 2` weights per trellis
//! transition (`T = 64` transitions per block), shifting `R` bits per transition gives `R / 2` bits per
//! weight (`R = 4, 5, 6, 7` => `2.0, 2.5, 3.0, 3.5` bpw) plus one `f16` block scale (`0.125` bpw).
//!
//! Two-pass GPU pipeline (strictly disjoint read/write buffers per kernel launch):
//! 1. Forward-only Viterbi over `num_cands` candidate block scales (top-k magnitudes and/or RMS grid)
//!    with zero backpointer memory; picks the exact minimum-MSE candidate `s^2 * min_state(cost)`.
//! 2. Winning-scale Viterbi with `u8` backpointers + GPU traceback + optional closed-form L2 scale
//!    refinement `s* = (w · q) / (q · q)` rounded to `f16`.

use super::trellis_quant::FusedViterbi;
use anyhow::{Context, Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::Stream;
use cutile::prelude::{Reshape, ToHostVec};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use rayon::prelude::*;
use std::cell::RefCell;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const BLOCK_LEN: usize = 128;
/// `1 / sqrt(85)`: the `3inst` codebook has unit variance.
pub(crate) const INV_SQRT_85: f32 = 0.108_465_23;
pub const V_DIM: usize = 2;
pub const STEPS: usize = BLOCK_LEN / V_DIM; // 64

/// Codebook mapping an `L`-bit trellis edge to `V = 2` unit-variance Gaussian-like values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodebookKind {
    /// Exact inverse normal CDF on a bijective hash of the `L`-bit edge (ideal Gaussian reference).
    Gaussian,
    /// QTIP-style register-only compute codebook: 1MAD hash + Irwin-Hall sum of 4x4-bit nibbles
    /// per weight (zero LUT, zero SMEM bank conflicts).
    ThreeInst,
}

/// Trellis geometry `(L, R)` for `V = 2` (`K = R / 2` bpw).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrellisSpec {
    /// Shift-register window width in bits (`12`, `14`, or `16`).
    pub l: usize,
    /// Bits shifted in per `V = 2` transition (`4` = 2.0 bpw, `5` = 2.5 bpw, `6` = 3.0 bpw, `7` = 3.5 bpw).
    pub r: usize,
}

impl TrellisSpec {
    pub fn new(l: usize, r: usize) -> Result<Self> {
        ensure!(matches!(l, 12 | 14 | 16), "unsupported L={l} (expected 12, 14, or 16)");
        ensure!(matches!(r, 4 | 5 | 6 | 7), "unsupported R={r} (expected 4..=7)");
        ensure!(l >= 2 * r, "need L >= 2*R, got L={l}, R={r}");
        Ok(Self { l, r })
    }

    pub fn deg(&self) -> usize {
        1 << self.r
    }

    pub fn states(&self) -> usize {
        1 << (self.l - self.r)
    }

    pub fn kept(&self) -> usize {
        1 << (self.l - 2 * self.r)
    }

    pub fn edges(&self) -> usize {
        1 << self.l
    }

    pub fn bpw_codes(&self) -> f64 {
        self.r as f64 / V_DIM as f64
    }

    /// Effective bits/weight including 1 `f16` scale per 128 weights (and optional initial state).
    pub fn bpw_total(&self, free_init: bool) -> f64 {
        let scale_bits = 16.0;
        let init_bits = if free_init { (self.l - self.r) as f64 } else { 0.0 };
        self.bpw_codes() + (scale_bits + init_bits) / BLOCK_LEN as f64
    }
}

/// Scale-candidate generation strategy for a 128-element block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScaleMode {
    /// Single candidate: `max(|w|) / c_max` (naive amax scaling).
    Amax,
    /// Single candidate: `rms(w)` (standard deviation scaling).
    Rms,
    /// Search over `k` candidates: top-`k` magnitudes `/ c_max`.
    TopK(usize),
    /// Hybrid search: top-`k` magnitudes `/ c_max` plus RMS-anchored multipliers (`0.7, 0.85, 1.0, 1.15, 1.35 * rms`).
    TopKPlusRms(usize),
    /// Fast 5-candidate search: `[0.85, 1.00, 1.15] * rms` plus `[top1, top4] / 2.5`.
    Smart5,
}

/// Acklam's rational approximation to the inverse standard normal CDF `Phi^{-1}(p)`, accurate to < 1.2e-9.
fn inv_norm_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[inline]
fn splitmix32(mut x: u32) -> u32 {
    x = x.wrapping_add(0x9E37_79B9);
    x = (x ^ (x >> 16)).wrapping_mul(0x85EB_CA6B);
    x = (x ^ (x >> 13)).wrapping_mul(0xC2B2_AE35);
    x ^ (x >> 16)
}

/// Evaluate the codebook for a single `L`-bit edge -> `(c0, c1)`.
#[inline]
pub fn decode_edge(edge: u32, kind: CodebookKind) -> (f32, f32) {
    match kind {
        CodebookKind::Gaussian => {
            let h = splitmix32(edge);
            let u0 = ((h & 0xFFFF) as f64 + 0.5) / 65536.0;
            let u1 = (((h >> 16) & 0xFFFF) as f64 + 0.5) / 65536.0;
            (inv_norm_cdf(u0) as f32, inv_norm_cdf(u1) as f32)
        }
        CodebookKind::ThreeInst => {
            // 1MAD hash + Irwin-Hall sum of 4x4-bit nibbles (mean = 30, var = 85, std = sqrt(85)).
            let h = edge.wrapping_mul(0x27D4_EB2D).wrapping_add(0x1656_67B1);
            let a = h & 0xFFFF;
            let b = h >> 16;
            let s0 = ((a & 0xF) + ((a >> 4) & 0xF) + ((a >> 8) & 0xF) + ((a >> 12) & 0xF)) as i32 - 30;
            let s1 = ((b & 0xF) + ((b >> 4) & 0xF) + ((b >> 8) & 0xF) + ((b >> 12) & 0xF)) as i32 - 30;
            const INV_STD: f32 = 0.108_465_23; // 1 / sqrt(85)
            (s0 as f32 * INV_STD, s1 as f32 * INV_STD)
        }
    }
}

/// Build the host codebook tables `(cb0, cb1)` of length `2^L` and return `(cb0, cb1, c_max)`.
pub fn build_codebook(spec: TrellisSpec, kind: CodebookKind) -> (Vec<f32>, Vec<f32>, f32) {
    let n = spec.edges();
    let mut cb0 = Vec::with_capacity(n);
    let mut cb1 = Vec::with_capacity(n);
    let mut c_max = 0.0f32;
    for e in 0..n as u32 {
        let (v0, v1) = decode_edge(e, kind);
        c_max = c_max.max(v0.abs()).max(v1.abs());
        cb0.push(v0);
        cb1.push(v1);
    }
    (cb0, cb1, c_max)
}

/// Importance weights of the unweighted search.
pub const ONES: [f32; BLOCK_LEN] = [1.0; BLOCK_LEN];

/// Generate `num_cands` candidate scales for one 128-weight block with importance weights `h`: the rms is weighted, and the
/// top magnitudes are those of the largest `h w^2`.
pub fn make_block_candidates(block: &[f32], h: &[f32], mode: ScaleMode, c_max: f32, out: &mut [f32]) {
    // `(h w^2, |w|)`.
    let mut abs_vals = [(0.0f64, 0.0f32); BLOCK_LEN];
    let mut ss = 0.0f64;
    let mut sh = 0.0f64;
    for i in 0..BLOCK_LEN {
        let a = block[i].abs();
        let e = h[i] as f64 * ((a as f64) * (a as f64));
        abs_vals[i] = (e, a);
        ss += e;
        sh += h[i] as f64;
    }
    let rms = ((ss / sh).sqrt() as f32).max(1e-7);
    let inv_cmax = 1.0 / c_max.max(1e-6);

    match mode {
        ScaleMode::Amax => {
            let amax = abs_vals.iter().fold(0.0f32, |m, v| m.max(v.1));
            out[0] = (amax * inv_cmax).max(1e-7);
        }
        ScaleMode::Rms => {
            out[0] = rms;
        }
        ScaleMode::TopK(k) => {
            abs_vals.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            for j in 0..k {
                let v = abs_vals[j.min(BLOCK_LEN - 1)].1;
                out[j] = (v * inv_cmax).max(1e-7);
            }
        }
        ScaleMode::TopKPlusRms(k) => {
            abs_vals.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            const RMS_MULTS: [f32; 5] = [0.70, 0.85, 1.00, 1.15, 1.35];
            for j in 0..k {
                let v = abs_vals[j.min(BLOCK_LEN - 1)].1;
                out[j] = (v * inv_cmax).max(1e-7);
            }
            for (i, &m) in RMS_MULTS.iter().enumerate() {
                out[k + i] = (rms * m).max(1e-7);
            }
        }
        ScaleMode::Smart5 => {
            abs_vals.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            out[0] = (rms * 0.85).max(1e-7);
            out[1] = rms;
            out[2] = (rms * 1.15).max(1e-7);
            out[3] = (abs_vals[0].1 / 2.5).max(1e-7);
            out[4] = (abs_vals[3].1 / 2.5).max(1e-7);
        }
    }
}

pub fn num_candidates(mode: ScaleMode) -> usize {
    match mode {
        ScaleMode::Amax | ScaleMode::Rms => 1,
        ScaleMode::TopK(k) => k,
        ScaleMode::TopKPlusRms(k) => k + 5,
        ScaleMode::Smart5 => 5,
    }
}

/// CPU reference Viterbi for one block and one scale (used for exact verification against GPU cuTile).
pub fn viterbi_block_cpu(
    block: &[f32],
    scale: f32,
    spec: TrellisSpec,
    cb0: &[f32],
    cb1: &[f32],
    free_init: bool,
    refine_scale: bool,
) -> (f32, Vec<u8>, u16, f16, Vec<f16>) {
    let s_cnt = spec.states();
    let deg = spec.deg();
    let kept = spec.kept();
    let l_minus_r = spec.l - spec.r;
    let inv_s = if scale > 0.0 { 1.0 / scale } else { 1.0 };

    let mut cost = vec![if free_init { 0.0f32 } else { 1.0e30f32 }; s_cnt];
    if !free_init {
        cost[0] = 0.0;
    }
    let mut next_cost = vec![0.0f32; s_cnt];
    let mut backptr = vec![0u8; STEPS * s_cnt];

    for t in 0..STEPS {
        let x0 = block[2 * t] * inv_s;
        let x1 = block[2 * t + 1] * inv_s;
        next_cost.fill(1.0e30f32);
        let bp_row = &mut backptr[t * s_cnt..(t + 1) * s_cnt];
        for d in 0..deg {
            for k in 0..kept {
                let prev = cost[d * kept + k];
                let row_off = d * s_cnt + k * deg;
                let st_base = k * deg;
                for u in 0..deg {
                    let edge = row_off + u;
                    let d0 = x0 - cb0[edge];
                    let d1 = x1 - cb1[edge];
                    let cand = prev + d0 * d0 + d1 * d1;
                    let st = st_base + u;
                    if cand < next_cost[st] {
                        next_cost[st] = cand;
                        bp_row[st] = d as u8;
                    }
                }
            }
        }
        std::mem::swap(&mut cost, &mut next_cost);
    }

    let mut best_st = 0usize;
    let mut best_c = 1.0e30f32;
    for st in 0..s_cnt {
        if cost[st] < best_c {
            best_c = cost[st];
            best_st = st;
        }
    }
    let mse = best_c * scale * scale;

    let mut syms = vec![0u8; STEPS];
    let mut q = vec![0.0f32; BLOCK_LEN];
    let mut st = best_st;
    let mut dot_wq = 0.0f32;
    let mut dot_qq = 0.0f32;
    let sym_mask = deg - 1;
    for t in (0..STEPS).rev() {
        let d = backptr[t * s_cnt + st] as usize;
        let sym = st & sym_mask;
        let edge = (d << l_minus_r) | st;
        syms[t] = sym as u8;
        let q0 = cb0[edge];
        let q1 = cb1[edge];
        q[2 * t] = q0;
        q[2 * t + 1] = q1;
        dot_wq += block[2 * t] * q0 + block[2 * t + 1] * q1;
        dot_qq += q0 * q0 + q1 * q1;
        st = (d << (l_minus_r - spec.r)) | (st >> spec.r);
    }
    let s_final = if refine_scale && dot_qq > 0.0 {
        f16::from_f32(dot_wq / dot_qq)
    } else {
        f16::from_f32(scale)
    };
    let sf = s_final.to_f32();
    let recon: Vec<f16> = q.iter().map(|&v| f16::from_f32(v * sf)).collect();
    (mse, syms, st as u16, s_final, recon)
}

#[cutile::module]
pub mod glimmer_trellis_kernels {
    use cutile::core::*;

    /// Initialize `cost_out[cta, :, :]` to 0 (if `FREE_INIT == 1`) or `state == 0 ? 0 : 1e30`.
    /// Grid: `(num_ctas, 1, 1)`.
    #[cutile::entry(print_ir = false)]
    unsafe fn trellis_init_cost<const DEG: i32, const KEPT: i32, const S: i32, const FREE_INIT: i32>(
        cost_out: &Tensor<f32, { [-1, -1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let cta: i32 = pid.0;
        let mut co = unsafe { cost_out.partition_full_mut(const_shape![1, DEG, KEPT]) };
        if FREE_INIT == 1 {
            let z: Tile<f32, { [1, DEG, KEPT] }> = constant(0.0f32, const_shape![1, DEG, KEPT]);
            co.store(z, [cta, 0, 0]);
        } else {
            let idx: Tile<i32, { [S] }> = iota(const_shape![S]);
            let z0: Tile<i32, { [S] }> = constant(0i32, const_shape![S]);
            let zero_f: Tile<f32, { [S] }> = constant(0.0f32, const_shape![S]);
            let inf_f: Tile<f32, { [S] }> = constant(1.0e30f32, const_shape![S]);
            let init: Tile<f32, { [S] }> = select(eq_tile(idx, z0), zero_f, inf_f);
            co.store(init.reshape(const_shape![1, DEG, KEPT]), [cta, 0, 0]);
        }
    }

    /// One Viterbi DP step `t`: reads `cost_in`, writes `cost_out` (and optionally `backptr[b, t, :]`).
    /// Strictly disjoint read/write buffers. Grid: `(num_blocks, num_cands, 1)`.
    #[cutile::entry(print_ir = false)]
    unsafe fn trellis_viterbi_step<const DEG: i32, const KEPT: i32, const S: i32, const WRITE_BP: i32>(
        w_blocks: &Tensor<f32, { [-1, -1] }>,
        scales: &Tensor<f32, { [-1, -1] }>,
        cb0: &Tensor<f32, { [-1, -1] }>,
        cb1: &Tensor<f32, { [-1, -1] }>,
        cost_in: &Tensor<f32, { [-1, -1, -1] }>,
        cost_out: &Tensor<f32, { [-1, -1, -1] }>,
        backptr: &Tensor<u8, { [-1, -1, -1] }>,
        t: i32,
        num_cands: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = pid.0;
        let c: i32 = pid.1;
        let cta: i32 = b * num_cands + c;

        let s: f32 = tile_to_scalar(scales.partition(const_shape![1, 1]).load([b, c]).reshape(const_shape![]));
        let inv_s: f32 = 1.0f32 / s;

        let wp = w_blocks.partition(const_shape![1, 1]);
        let w0_r: f32 = tile_to_scalar(wp.load([b, t * 2i32]).reshape(const_shape![]));
        let w1_r: f32 = tile_to_scalar(wp.load([b, t * 2i32 + 1i32]).reshape(const_shape![]));
        let x0: Tile<f32, { [KEPT, DEG] }> = broadcast_scalar(w0_r * inv_s, const_shape![KEPT, DEG]);
        let x1: Tile<f32, { [KEPT, DEG] }> = broadcast_scalar(w1_r * inv_s, const_shape![KEPT, DEG]);

        let cin_p = cost_in.partition(const_shape![1, 1, KEPT]);
        let cb0_p = cb0.partition(const_shape![1, S]);
        let cb1_p = cb1.partition(const_shape![1, S]);

        let mut best: Tile<f32, { [KEPT, DEG] }> = constant(1.0e30f32, const_shape![KEPT, DEG]);
        let mut drop: Tile<i32, { [KEPT, DEG] }> = constant(0i32, const_shape![KEPT, DEG]);

        for d in 0i32..DEG {
            let prev: Tile<f32, { [1, 1, KEPT] }> = cin_p.load([cta, d, 0]);
            let prev_b: Tile<f32, { [KEPT, DEG] }> =
                prev.reshape(const_shape![KEPT, 1]).broadcast(const_shape![KEPT, DEG]);
            let c0: Tile<f32, { [KEPT, DEG] }> = cb0_p.load([d, 0]).reshape(const_shape![KEPT, DEG]);
            let c1: Tile<f32, { [KEPT, DEG] }> = cb1_p.load([d, 0]).reshape(const_shape![KEPT, DEG]);
            let d0: Tile<f32, { [KEPT, DEG] }> = x0 - c0;
            let d1: Tile<f32, { [KEPT, DEG] }> = x1 - c1;
            let cand: Tile<f32, { [KEPT, DEG] }> = prev_b + (d0 * d0 + d1 * d1);
            let better: Tile<bool, { [KEPT, DEG] }> = lt_tile(cand, best);
            best = select(better, cand, best);
            if WRITE_BP == 1 {
                let dt: Tile<i32, { [KEPT, DEG] }> = broadcast_scalar(d, const_shape![KEPT, DEG]);
                drop = select(better, dt, drop);
            }
        }

        let mut co = unsafe { cost_out.partition_full_mut(const_shape![1, DEG, KEPT]) };
        co.store(best.reshape(const_shape![1, DEG, KEPT]), [cta, 0, 0]);

        if WRITE_BP == 1 {
            let mut bp = unsafe { backptr.partition_full_mut(const_shape![1, 1, S]) };
            let drop_u8: Tile<u8, { [1, 1, S] }> =
                trunci(drop.reshape(const_shape![1, 1, S]), overflow::NoUnsignedWrap);
            bp.store(drop_u8, [b, t, 0]);
        }
    }

    /// Pass 1 finish: `out_mse[b, c] = s^2 * min_state(cost_in[cta])`. Grid: `(num_blocks, num_cands, 1)`.
    #[cutile::entry(print_ir = false)]
    unsafe fn trellis_finish_mse<const DEG: i32, const KEPT: i32, const S: i32>(
        scales: &Tensor<f32, { [-1, -1] }>,
        cost_in: &Tensor<f32, { [-1, -1, -1] }>,
        out_mse: &Tensor<f32, { [-1, -1] }>,
        num_cands: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = pid.0;
        let c: i32 = pid.1;
        let cta: i32 = b * num_cands + c;

        let s: f32 = tile_to_scalar(scales.partition(const_shape![1, 1]).load([b, c]).reshape(const_shape![]));
        let final_c: Tile<f32, { [S] }> =
            cost_in.partition(const_shape![1, DEG, KEPT]).load([cta, 0, 0]).reshape(const_shape![S]);
        let min_c: Tile<f32, { [] }> = reduce_min(final_c, 0i32);
        let min_s: f32 = tile_to_scalar(min_c);
        let mse: f32 = min_s * (s * s);
        let mut op = unsafe { out_mse.partition_full_mut(const_shape![1, 1]) };
        let mse_t: Tile<f32, { [1, 1] }> = scalar_to_tile(mse).reshape(const_shape![1, 1]);
        op.store(mse_t, [b, c]);
    }

    /// Pass 2 finish: `out_end_state[b] = argmin_state(cost_in[b])`. Grid: `(num_blocks, 1, 1)`.
    #[cutile::entry(print_ir = false)]
    unsafe fn trellis_finish_argmin<const DEG: i32, const KEPT: i32, const S: i32>(
        cost_in: &Tensor<f32, { [-1, -1, -1] }>,
        out_end_state: &Tensor<i32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = pid.0;

        let final_c: Tile<f32, { [S] }> =
            cost_in.partition(const_shape![1, DEG, KEPT]).load([b, 0, 0]).reshape(const_shape![S]);
        let min_c: Tile<f32, { [] }> = reduce_min(final_c, 0i32);
        let min_s: f32 = tile_to_scalar(min_c);
        let min_b: Tile<f32, { [S] }> = broadcast_scalar(min_s, const_shape![S]);
        let idx: Tile<i32, { [S] }> = iota(const_shape![S]);
        let big: Tile<i32, { [S] }> = constant(1_000_000i32, const_shape![S]);
        let win: Tile<i32, { [] }> = reduce_min(select(eq_tile(final_c, min_b), idx, big), 0i32);
        let mut ep = unsafe { out_end_state.partition_full_mut(const_shape![1]) };
        ep.store(win.reshape(const_shape![1]), [b]);
    }

    /// Pass 2b: traceback -> writes `out_syms`, `out_init`, `out_scales` (`f16`), and unit-scale `q_out` (`f32`).
    /// Grid: `(num_blocks, 1, 1)`.
    #[cutile::entry(print_ir = false)]
    unsafe fn trellis_traceback<const L_MINUS_R: i32, const R: i32, const T: i32, const REFINE: i32>(
        w_blocks: &Tensor<f32, { [-1, -1] }>,
        best_scales: &Tensor<f32, { [-1] }>,
        cb0_flat: &Tensor<f32, { [-1] }>,
        cb1_flat: &Tensor<f32, { [-1] }>,
        backptr: &Tensor<u8, { [-1, -1, -1] }>,
        end_state: &Tensor<i32, { [-1] }>,
        q_out: &Tensor<f32, { [-1, -1] }>,
        out_syms: &Tensor<u8, { [-1, -1] }>,
        out_init: &Tensor<i32, { [-1] }>,
        out_scales: &Tensor<f16, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = pid.0;

        let s_cand: f32 = tile_to_scalar(best_scales.partition(const_shape![1]).load([b]).reshape(const_shape![]));
        let mut st: i32 = tile_to_scalar(end_state.partition(const_shape![1]).load([b]).reshape(const_shape![]));

        let bp_p = backptr.partition(const_shape![1, 1, 1]);
        let cb0_p = cb0_flat.partition(const_shape![1]);
        let cb1_p = cb1_flat.partition(const_shape![1]);
        let wp = w_blocks.partition(const_shape![1, 1]);
        let mut qp_mut = unsafe { q_out.partition_full_mut(const_shape![1, 1]) };
        let mut sp_mut = unsafe { out_syms.partition_full_mut(const_shape![1, 1]) };

        let sym_mask: i32 = (1i32 << R) - 1i32;
        let shift_hi: i32 = L_MINUS_R - R;

        let mut dot_wq: f32 = 0.0f32;
        let mut dot_qq: f32 = 0.0f32;

        for rev in 0i32..T {
            let t: i32 = T - 1i32 - rev;
            let d_u8: Tile<u8, { [1, 1, 1] }> = bp_p.load([b, t, st]);
            let d_i32: Tile<i32, { [1, 1, 1] }> = exti(d_u8);
            let d: i32 = tile_to_scalar(d_i32.reshape(const_shape![]));
            let sym: i32 = st & sym_mask;
            let edge: i32 = (d << L_MINUS_R) | st;

            let sym_i32: Tile<i32, { [1, 1] }> = scalar_to_tile(sym).reshape(const_shape![1, 1]);
            let sym_u8: Tile<u8, { [1, 1] }> = trunci(sym_i32, overflow::NoUnsignedWrap);
            sp_mut.store(sym_u8, [b, t]);

            let q0: f32 = tile_to_scalar(cb0_p.load([edge]).reshape(const_shape![]));
            let q1: f32 = tile_to_scalar(cb1_p.load([edge]).reshape(const_shape![]));
            let q0_t: Tile<f32, { [1, 1] }> = scalar_to_tile(q0).reshape(const_shape![1, 1]);
            let q1_t: Tile<f32, { [1, 1] }> = scalar_to_tile(q1).reshape(const_shape![1, 1]);
            qp_mut.store(q0_t, [b, t * 2i32]);
            qp_mut.store(q1_t, [b, t * 2i32 + 1i32]);

            let w0: f32 = tile_to_scalar(wp.load([b, t * 2i32]).reshape(const_shape![]));
            let w1: f32 = tile_to_scalar(wp.load([b, t * 2i32 + 1i32]).reshape(const_shape![]));
            dot_wq = dot_wq + (w0 * q0 + w1 * q1);
            dot_qq = dot_qq + (q0 * q0 + q1 * q1);

            st = (d << shift_hi) | (st >> R);
        }

        let mut ip = unsafe { out_init.partition_full_mut(const_shape![1]) };
        let st_t: Tile<i32, { [1] }> = scalar_to_tile(st).reshape(const_shape![1]);
        ip.store(st_t, [b]);

        let mut s_f32: f32 = s_cand;
        if REFINE == 1 {
            if dot_qq > 0.0f32 {
                s_f32 = dot_wq / dot_qq;
            }
        }
        let s_f32_t: Tile<f32, { [1] }> = scalar_to_tile(s_f32).reshape(const_shape![1]);
        let s_f16: Tile<f16, { [1] }> = convert_tile(s_f32_t);
        let mut sc_mut = unsafe { out_scales.partition_full_mut(const_shape![1]) };
        sc_mut.store(s_f16, [b]);
    }

    /// Pass 2c: `out_recon[b, :] = f16(q_in[b, :] * f32(scales[b]))`. Grid: `(num_blocks, 1, 1)`.
    #[cutile::entry(print_ir = false)]
    unsafe fn trellis_apply_scale<const B: i32>(
        q_in: &Tensor<f32, { [-1, -1] }>,
        scales: &Tensor<f16, { [-1] }>,
        out_recon: &Tensor<f16, { [-1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = pid.0;
        let s16: Tile<f16, { [1] }> = scales.partition(const_shape![1]).load([b]);
        let s32: Tile<f32, { [1] }> = convert_tile(s16);
        let sf: f32 = tile_to_scalar(s32.reshape(const_shape![]));
        let q_row: Tile<f32, { [1, B] }> = q_in.partition(const_shape![1, B]).load([b, 0]);
        let recon_f16: Tile<f16, { [1, B] }> = convert_tile(q_row * broadcast_scalar(sf, const_shape![1, B]));
        let mut rp = unsafe { out_recon.partition_full_mut(const_shape![1, B]) };
        rp.store(recon_f16, [b, 0]);
    }

    /// On-device `3inst` trellis -> f16 dequantization for staged cuBLAS GEMM (`linear_staged`).
    /// `syms`: `[total_blocks, 64]` u8, `init_states`: `[total_blocks]` i32, `scales`: `[total_blocks]` f16,
    /// `out`: `[num_blocks, 128]` f16 starting at block `blk0`. Grid: `(num_blocks, 1, 1)`.
    #[cutile::entry(print_ir = false)]
    unsafe fn trellis_3inst_to_f16<const L_MINUS_R: i32, const R: i32, const T: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        syms: &Tensor<u8, { [-1, -1] }>,
        init_states: &Tensor<i32, { [-1] }>,
        scales: &Tensor<f16, { [-1] }>,
        blk0: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let bo: i32 = pid.0;
        let b: i32 = blk0 + bo;

        let s16: Tile<f16, { [1] }> = scales.partition(const_shape![1]).load([b]);
        let s32: Tile<f32, { [1] }> = convert_tile(s16);
        let sf: f32 = tile_to_scalar(s32.reshape(const_shape![]));
        let mut st: i32 = tile_to_scalar(init_states.partition(const_shape![1]).load([b]).reshape(const_shape![]));

        let sp = syms.partition(const_shape![1, 1]);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 1]) };
        let state_mask: i32 = (1i32 << L_MINUS_R) - 1i32;

        for t in 0i32..T {
            let sym_u8: Tile<u8, { [1, 1] }> = sp.load([b, t]);
            let sym_i32: Tile<i32, { [1, 1] }> = exti(sym_u8);
            let sym: i32 = tile_to_scalar(sym_i32.reshape(const_shape![]));
            let edge: i32 = (st << R) | sym;

            // 1MAD + Irwin-Hall 4x4-bit nibbles per weight (exact match to CodebookKind::ThreeInst).
            let h: i32 = edge * 668_265_261i32 + 374_761_393i32;
            let n0: i32 = (h & 15i32) + ((h >> 4i32) & 15i32) + ((h >> 8i32) & 15i32) + ((h >> 12i32) & 15i32) - 30i32;
            let n1: i32 =
                ((h >> 16i32) & 15i32) + ((h >> 20i32) & 15i32) + ((h >> 24i32) & 15i32) + ((h >> 28i32) & 15i32) - 30i32;

            let f0_t: Tile<i32, { [1, 1] }> = scalar_to_tile(n0).reshape(const_shape![1, 1]);
            let f1_t: Tile<i32, { [1, 1] }> = scalar_to_tile(n1).reshape(const_shape![1, 1]);
            let q0_t: Tile<f32, { [1, 1] }> = convert_tile(f0_t);
            let q1_t: Tile<f32, { [1, 1] }> = convert_tile(f1_t);
            let mult: Tile<f32, { [1, 1] }> = broadcast_scalar(0.108_465_23f32 * sf, const_shape![1, 1]);
            let w0: Tile<f16, { [1, 1] }> = convert_tile(q0_t * mult);
            let w1: Tile<f16, { [1, 1] }> = convert_tile(q1_t * mult);
            op.store(w0, [bo, t * 2i32]);
            op.store(w1, [bo, t * 2i32 + 1i32]);

            st = edge & state_mask;
        }
    }
}

use glimmer_trellis_kernels::{
    trellis_3inst_to_f16, trellis_apply_scale, trellis_finish_argmin, trellis_finish_mse, trellis_init_cost,
    trellis_traceback, trellis_viterbi_step,
};

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("{name}: {e:?}")
}

/// Output of quantizing a chunk of `num_blocks` 128-element weight blocks.
pub struct QuantChunkOut {
    pub syms: Vec<u8>,
    pub init_states: Vec<i32>,
    pub scales: Vec<f16>,
    pub recon: Vec<f16>,
}

/// Reusable GPU workspace for quantizing weight blocks: the fused kernels (`trellis_quant.rs`) for `3inst` formats that have
/// them, else the cuTile Viterbi.
pub struct TrellisQuantizer {
    pub spec: TrellisSpec,
    pub kind: CodebookKind,
    pub free_init: bool,
    pub refine_scale: bool,
    pub c_max: f32,
    pub chunk_blocks: usize,
    pub max_cands: usize,
    stream: Arc<Stream>,
    path: ViterbiPath,
}

enum ViterbiPath {
    Fused(RefCell<FusedViterbi>),
    Tile(TileBuffers),
}

struct TileBuffers {
    cb0: Arc<Tensor<f32>>,
    cb1: Arc<Tensor<f32>>,
    cb0_flat: Arc<Tensor<f32>>,
    cb1_flat: Arc<Tensor<f32>>,
    cost_a: Arc<Tensor<f32>>,
    cost_b: Arc<Tensor<f32>>,
    backptr: Arc<Tensor<u8>>,
    q_scratch: Arc<Tensor<f32>>,
}

/// A quantized matrix in the packed layout.
pub struct PackedMatrix {
    /// [`PackedTrellisWeight::pack_host`]'s words.
    pub words: Vec<u32>,
    /// Largest block scale.
    pub smax: f32,
    /// Signal to error, plain and with the importance weights.
    pub snr_db: f64,
    pub weighted_snr_db: f64,
    pub max_abs_err: f32,
}

impl TrellisQuantizer {
    pub fn new(
        stream: Arc<Stream>,
        spec: TrellisSpec,
        kind: CodebookKind,
        free_init: bool,
        refine_scale: bool,
        chunk_blocks: usize,
        max_cands: usize,
    ) -> Result<Self> {
        let fused = kind == CodebookKind::ThreeInst && FusedViterbi::available(spec);
        Self::with_path(stream, spec, kind, free_init, refine_scale, chunk_blocks, max_cands, fused)
    }

    /// [`Self::new`] with the choice between the fused kernels and the cuTile ones given.
    #[allow(clippy::too_many_arguments)]
    pub fn with_path(
        stream: Arc<Stream>,
        spec: TrellisSpec,
        kind: CodebookKind,
        free_init: bool,
        refine_scale: bool,
        chunk_blocks: usize,
        max_cands: usize,
        fused: bool,
    ) -> Result<Self> {
        let (cb0_h, cb1_h, c_max) = build_codebook(spec, kind);
        if fused {
            ensure!(kind == CodebookKind::ThreeInst && FusedViterbi::available(spec), "no fused quantizer for {spec:?} {kind:?}");
            let v = FusedViterbi::new(stream.clone(), spec, free_init, refine_scale, chunk_blocks, max_cands)?;
            let path = ViterbiPath::Fused(RefCell::new(v));
            return Ok(Self { spec, kind, free_init, refine_scale, c_max, chunk_blocks, max_cands, stream, path });
        }
        let deg = spec.deg();
        let kept = spec.kept();
        let s_cnt = spec.states();

        let cb0_h = Arc::new(cb0_h);
        let cb1_h = Arc::new(cb1_h);
        let cb0_flat =
            Arc::new(cutile::api::copy_host_vec_to_device(&cb0_h).sync_on(&stream).map_err(kerr("cb0_flat"))?);
        let cb1_flat =
            Arc::new(cutile::api::copy_host_vec_to_device(&cb1_h).sync_on(&stream).map_err(kerr("cb1_flat"))?);
        let cb0 = Arc::new(
            cutile::api::copy_host_vec_to_device(&cb0_h)
                .sync_on(&stream)
                .map_err(kerr("cb0"))?
                .reshape(&[deg, s_cnt])
                .map_err(kerr("cb0 reshape"))?,
        );
        let cb1 = Arc::new(
            cutile::api::copy_host_vec_to_device(&cb1_h)
                .sync_on(&stream)
                .map_err(kerr("cb1"))?
                .reshape(&[deg, s_cnt])
                .map_err(kerr("cb1 reshape"))?,
        );

        let max_ctas = chunk_blocks * max_cands;
        let cost_a = Arc::new(
            cutile::api::zeros::<f32>(&[max_ctas, deg, kept]).sync_on(&stream).map_err(kerr("cost_a"))?,
        );
        let cost_b = Arc::new(
            cutile::api::zeros::<f32>(&[max_ctas, deg, kept]).sync_on(&stream).map_err(kerr("cost_b"))?,
        );
        let backptr = Arc::new(
            cutile::api::zeros::<u8>(&[chunk_blocks, STEPS, s_cnt]).sync_on(&stream).map_err(kerr("backptr"))?,
        );
        let q_scratch = Arc::new(
            cutile::api::zeros::<f32>(&[chunk_blocks, BLOCK_LEN]).sync_on(&stream).map_err(kerr("q_scratch"))?,
        );

        Ok(Self {
            spec,
            kind,
            free_init,
            refine_scale,
            c_max,
            chunk_blocks,
            max_cands,
            stream,
            path: ViterbiPath::Tile(TileBuffers { cb0, cb1, cb0_flat, cb1_flat, cost_a, cost_b, backptr, q_scratch }),
        })
    }

    fn geom(&self) -> (i32, i32, i32) {
        (self.spec.deg() as i32, self.spec.kept() as i32, self.spec.states() as i32)
    }

    /// Quantize `num_blocks <= self.chunk_blocks` contiguous 128-element weight blocks.
    pub fn quantize_chunk(&self, w_host: &[f32], mode: ScaleMode) -> Result<QuantChunkOut> {
        ensure!(w_host.len() % BLOCK_LEN == 0, "w_host len {} not multiple of {BLOCK_LEN}", w_host.len());
        let nb = w_host.len() / BLOCK_LEN;
        ensure!(nb > 0 && nb <= self.chunk_blocks, "nb={nb} exceeds chunk_blocks={}", self.chunk_blocks);
        let nc = num_candidates(mode);
        ensure!(nc <= self.max_cands, "nc={nc} exceeds max_cands={}", self.max_cands);
        let bufs = match &self.path {
            ViterbiPath::Tile(b) => b,
            ViterbiPath::Fused(f) => {
                let mut out = None;
                f.borrow_mut().run(
                    1,
                    &|_| nb,
                    &|_| None,
                    &|_, b, w| w.copy_from_slice(&w_host[b * BLOCK_LEN..(b + 1) * BLOCK_LEN]),
                    mode,
                    self.c_max,
                    true,
                    &mut |_, o| {
                        out = Some(QuantChunkOut {
                            syms: o.syms.to_vec(),
                            init_states: o.init.to_vec(),
                            scales: o.scales.to_vec(),
                            recon: o.recon.to_vec(),
                        })
                    },
                )?;
                return out.context("no output");
            }
        };

        let mut cands_host = vec![0.0f32; nb * nc];
        let c_max = self.c_max;
        cands_host.par_chunks_mut(nc).enumerate().for_each(|(b, dst)| {
            make_block_candidates(&w_host[b * BLOCK_LEN..(b + 1) * BLOCK_LEN], &ONES, mode, c_max, dst);
        });

        let w_arc = Arc::new(w_host.to_vec());
        let w_dev = cutile::api::copy_host_vec_to_device(&w_arc)
            .sync_on(&self.stream)
            .map_err(kerr("w_dev"))?
            .reshape(&[nb, BLOCK_LEN])
            .map_err(kerr("w_dev reshape"))?;

        let ctx = ExecutionContext::new(self.stream.clone());
        let (deg, kept, s_cnt) = self.geom();
        let fi = if self.free_init { 1i32 } else { 0i32 };

        // Pass 1: scale search (skip if nc == 1).
        let best_scales_host: Vec<f32> = if nc == 1 {
            cands_host
        } else {
            let cands_arc = Arc::new(cands_host.clone());
            let cands_dev = cutile::api::copy_host_vec_to_device(&cands_arc)
                .sync_on(&self.stream)
                .map_err(kerr("cands_dev"))?
                .reshape(&[nb, nc])
                .map_err(kerr("cands reshape"))?;
            let out_mse = cutile::api::zeros::<f32>(&[nb, nc]).sync_on(&self.stream).map_err(kerr("out_mse"))?;

            unsafe {
                trellis_init_cost(&bufs.cost_a)
                    .generics(vec![deg.to_string(), kept.to_string(), s_cnt.to_string(), fi.to_string()])
                    .grid(((nb * nc) as u32, 1, 1))
                    .execute(&ctx)
            }
            .map_err(kerr("trellis_init_cost p1"))?;

            let step_gen = vec![deg.to_string(), kept.to_string(), s_cnt.to_string(), "0".to_string()];
            for t in 0..STEPS {
                let (cin, cout) = if t % 2 == 0 { (&bufs.cost_a, &bufs.cost_b) } else { (&bufs.cost_b, &bufs.cost_a) };
                unsafe {
                    trellis_viterbi_step(
                        &w_dev,
                        &cands_dev,
                        &bufs.cb0,
                        &bufs.cb1,
                        cin,
                        cout,
                        &bufs.backptr,
                        t as i32,
                        nc as i32,
                    )
                    .generics(step_gen.clone())
                    .grid((nb as u32, nc as u32, 1))
                    .execute(&ctx)
                }
                .map_err(kerr("trellis_viterbi_step p1"))?;
            }

            // STEPS = 64 is even, so final cost is in cost_a.
            unsafe {
                trellis_finish_mse(&cands_dev, &bufs.cost_a, &out_mse, nc as i32)
                    .generics(vec![deg.to_string(), kept.to_string(), s_cnt.to_string()])
                    .grid((nb as u32, nc as u32, 1))
                    .execute(&ctx)
            }
            .map_err(kerr("trellis_finish_mse"))?;

            let mse_host: Vec<f32> = out_mse.to_host_vec().sync_on(&self.stream).map_err(kerr("mse d2h"))?;
            let mut best = Vec::with_capacity(nb);
            for b in 0..nb {
                let row = &mse_host[b * nc..(b + 1) * nc];
                let mut best_c = 0usize;
                let mut best_m = f32::INFINITY;
                for c in 0..nc {
                    if row[c] < best_m {
                        best_m = row[c];
                        best_c = c;
                    }
                }
                best.push(cands_host[b * nc + best_c]);
            }
            best
        };

        // Pass 2a: winning-scale Viterbi with backpointers.
        let best_scales_arc = Arc::new(best_scales_host);
        let best_scales_1d = cutile::api::copy_host_vec_to_device(&best_scales_arc)
            .sync_on(&self.stream)
            .map_err(kerr("best_scales_1d"))?;
        let best_scales_2d = cutile::api::copy_host_vec_to_device(&best_scales_arc)
            .sync_on(&self.stream)
            .map_err(kerr("best_scales_2d"))?
            .reshape(&[nb, 1])
            .map_err(kerr("best_scales_2d reshape"))?;
        let end_state_dev = cutile::api::zeros::<i32>(&[nb]).sync_on(&self.stream).map_err(kerr("end_state"))?;

        unsafe {
            trellis_init_cost(&bufs.cost_a)
                .generics(vec![deg.to_string(), kept.to_string(), s_cnt.to_string(), fi.to_string()])
                .grid((nb as u32, 1, 1))
                .execute(&ctx)
        }
        .map_err(kerr("trellis_init_cost p2"))?;

        let step_gen_bp = vec![deg.to_string(), kept.to_string(), s_cnt.to_string(), "1".to_string()];
        for t in 0..STEPS {
            let (cin, cout) = if t % 2 == 0 { (&bufs.cost_a, &bufs.cost_b) } else { (&bufs.cost_b, &bufs.cost_a) };
            unsafe {
                trellis_viterbi_step(
                    &w_dev,
                    &best_scales_2d,
                    &bufs.cb0,
                    &bufs.cb1,
                    cin,
                    cout,
                    &bufs.backptr,
                    t as i32,
                    1i32,
                )
                .generics(step_gen_bp.clone())
                .grid((nb as u32, 1, 1))
                .execute(&ctx)
            }
            .map_err(kerr("trellis_viterbi_step p2"))?;
        }

        unsafe {
            trellis_finish_argmin(&bufs.cost_a, &end_state_dev)
                .generics(vec![deg.to_string(), kept.to_string(), s_cnt.to_string()])
                .grid((nb as u32, 1, 1))
                .execute(&ctx)
        }
        .map_err(kerr("trellis_finish_argmin"))?;

        // Pass 2b: traceback -> unit-scale q_scratch, symbols, refined f16 scale.
        let out_syms = cutile::api::zeros::<u8>(&[nb, STEPS]).sync_on(&self.stream).map_err(kerr("out_syms"))?;
        let out_init = cutile::api::zeros::<i32>(&[nb]).sync_on(&self.stream).map_err(kerr("out_init"))?;
        let out_scales = cutile::api::zeros::<f16>(&[nb]).sync_on(&self.stream).map_err(kerr("out_scales"))?;
        let out_recon =
            cutile::api::zeros::<f16>(&[nb, BLOCK_LEN]).sync_on(&self.stream).map_err(kerr("out_recon"))?;

        let refine = if self.refine_scale { 1i32 } else { 0i32 };
        unsafe {
            trellis_traceback(
                &w_dev,
                &best_scales_1d,
                &bufs.cb0_flat,
                &bufs.cb1_flat,
                &bufs.backptr,
                &end_state_dev,
                &bufs.q_scratch,
                &out_syms,
                &out_init,
                &out_scales,
            )
            .generics(vec![
                (self.spec.l - self.spec.r).to_string(),
                self.spec.r.to_string(),
                (STEPS as i32).to_string(),
                refine.to_string(),
            ])
            .grid((nb as u32, 1, 1))
            .execute(&ctx)
        }
        .map_err(kerr("trellis_traceback"))?;

        // Pass 2c: scale q_scratch -> f16 recon (disjoint read/write).
        unsafe {
            trellis_apply_scale(&bufs.q_scratch, &out_scales, &out_recon)
                .generics(vec![(BLOCK_LEN as i32).to_string()])
                .grid((nb as u32, 1, 1))
                .execute(&ctx)
        }
        .map_err(kerr("trellis_apply_scale"))?;

        let syms: Vec<u8> = out_syms.to_host_vec().sync_on(&self.stream).map_err(kerr("syms d2h"))?;
        let init_states: Vec<i32> = out_init.to_host_vec().sync_on(&self.stream).map_err(kerr("init d2h"))?;
        let scales: Vec<f16> = out_scales.to_host_vec().sync_on(&self.stream).map_err(kerr("scales d2h"))?;
        let recon: Vec<f16> = out_recon.to_host_vec().sync_on(&self.stream).map_err(kerr("recon d2h"))?;

        Ok(QuantChunkOut { syms, init_states, scales, recon })
    }

    /// Quantizes row-major `w` `[n, k]` into the packed layout. `h` (`[k]`) weights the squared error of each column, as
    /// `E[x^2]` of the projection's input does for its output error. Fused kernels only.
    pub fn quantize_matrix(&self, w: &[f32], n: usize, k: usize, h: Option<&[f32]>, mode: ScaleMode) -> Result<PackedMatrix> {
        let ViterbiPath::Fused(f) = &self.path else { anyhow::bail!("{:?} has no fused quantizer", self.spec) };
        ensure!(w.len() == n * k && k % BLOCK_LEN == 0 && n % (2 * TILE_ROWS) == 0, "[{n}, {k}] with {} weights", w.len());
        ensure!(h.is_none_or(|h| h.len() == k), "importance weights: {:?} for {k} columns", h.map(|h| h.len()));
        let (spec, ww, bpr) = (self.spec, packed_words_per_block(self.spec)?, k / BLOCK_LEN);
        // A chunk is `rows` rows of one block column, which share their importance weights.
        let rows = (self.chunk_blocks / TILE_ROWS * TILE_ROWS).min(n);
        ensure!(rows > 0, "chunks of {} blocks", self.chunk_blocks);
        let per_col = n.div_ceil(rows);
        let at = |i: usize| (i / per_col, i % per_col * rows);
        let col_h = |c: usize| h.map(|h| &h[c * BLOCK_LEN..(c + 1) * BLOCK_LEN]);
        let mut words = vec![0u32; n * bpr * ww];
        let (mut smax, mut max_abs_err, mut sum) = (0f32, 0f32, [0f64; 4]);
        f.borrow_mut().run(
            per_col * bpr,
            &|i| rows.min(n - at(i).1),
            &|i| col_h(at(i).0),
            &|i, b, dst| {
                let (c, r0) = at(i);
                let j = (r0 + b) * k + c * BLOCK_LEN;
                dst.copy_from_slice(&w[j..j + BLOCK_LEN]);
            },
            mode,
            self.c_max,
            false,
            &mut |i, o| {
                let (c, r0) = at(i);
                // The search had `h` with mean 1.
                let mean = col_h(c).map_or(1.0, |h| h.iter().map(|&v| v as f64).sum::<f64>() / BLOCK_LEN as f64);
                for (s, st) in o.scales.iter().zip(o.stats) {
                    smax = smax.max(s.to_f32().abs());
                    max_abs_err = max_abs_err.max(st[3]);
                    sum[0] += mean * st[0] as f64;
                    sum[1] += mean * st[1] as f64;
                    sum[2] += st[2] as f64;
                }
                // Every `bpr`-th tile from the chunk's first on.
                let tiles = words[r0 * bpr * ww..].par_chunks_exact_mut(TILE_ROWS * ww).skip(c).step_by(bpr);
                tiles.zip(o.init.par_chunks_exact(TILE_ROWS)).enumerate().for_each(|(t, (dst, init))| {
                    let mut blocks = [0u32; TILE_ROWS * 15];
                    let blocks = &mut blocks[..TILE_ROWS * ww];
                    for (row, b) in blocks.chunks_exact_mut(ww).enumerate() {
                        let j = t * TILE_ROWS + row;
                        pack_block_3inst(&o.syms[j * STEPS..(j + 1) * STEPS], init[row], o.scales[j], spec, b);
                    }
                    pack_tile(blocks, spec.r, dst);
                });
            },
        )?;
        sum[3] = w.par_iter().map(|&v| v as f64 * v as f64).sum();
        let db = |s: f64, e: f64| 10.0 * (s / e.max(1e-300)).log10();
        Ok(PackedMatrix { words, smax, snr_db: db(sum[3], sum[2]), weighted_snr_db: db(sum[0], sum[1]), max_abs_err })
    }
}

/// Randomized Hadamard Transform (RHT) mode for incoherence processing (orthonormal, `H^T H = I`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RhtMode {
    /// No transform (direct weight-space trellis quantization).
    None,
    /// 1-sided block-128 RHT along K (`W' = W D_R H_128`).
    K128,
    /// 1-sided block-512 RHT along K (`W' = W D_R H_512`; 512 divides 6656, 19968, and 4096).
    K512,
    /// 2-sided block-256 RHT along both N and K (`W' = H_256 D_L W D_R H_256`).
    TwoD256,
}

/// In-place normalized Walsh-Hadamard transform on a power-of-2 slice (`H^T = H`, `H^2 = I`).
pub fn fwht_inplace(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut len = 1usize;
    while len < n {
        let step = len * 2;
        for base in (0..n).step_by(step) {
            for i in 0..len {
                let a = x[base + i];
                let b = x[base + i + len];
                x[base + i] = a + b;
                x[base + i + len] = a - b;
            }
        }
        len = step;
    }
    let scale = 1.0f32 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

fn rht_signs(len: usize, seed: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let h = splitmix32((i as u32).wrapping_add(seed as u32));
        out.push(if (h & 1) == 0 { 1.0f32 } else { -1.0f32 });
    }
    out
}

/// Apply forward RHT to row-major `[rows, cols]` matrix `w` (returns a new `Vec<f32>`).
pub fn apply_rht_forward(w: &[f32], rows: usize, cols: usize, mode: RhtMode) -> Result<Vec<f32>> {
    ensure!(w.len() == rows * cols, "shape mismatch");
    let mut out = w.to_vec();
    match mode {
        RhtMode::None => {}
        RhtMode::K128 | RhtMode::K512 => {
            let blk = if mode == RhtMode::K128 { 128 } else { 512 };
            ensure!(cols % blk == 0, "cols={cols} not divisible by RHT block {blk}");
            let s_col = rht_signs(cols, 0xA5A5_1234);
            for r in 0..rows {
                let row = &mut out[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    row[c] *= s_col[c];
                }
                for chunk in row.chunks_exact_mut(blk) {
                    fwht_inplace(chunk);
                }
            }
        }
        RhtMode::TwoD256 => {
            const BLK: usize = 256;
            ensure!(rows % BLK == 0 && cols % BLK == 0, "2D RHT needs rows={rows}, cols={cols} divisible by {BLK}");
            let s_col = rht_signs(cols, 0xA5A5_1234);
            let s_row = rht_signs(rows, 0x5A5A_5678);
            // Right transform along K: W <- W D_R H
            for r in 0..rows {
                let row = &mut out[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    row[c] *= s_col[c];
                }
                for chunk in row.chunks_exact_mut(BLK) {
                    fwht_inplace(chunk);
                }
            }
            // Left transform along N: W <- H D_L W
            let mut col_buf = [0.0f32; BLK];
            for rb in (0..rows).step_by(BLK) {
                for c in 0..cols {
                    for i in 0..BLK {
                        col_buf[i] = out[(rb + i) * cols + c] * s_row[rb + i];
                    }
                    fwht_inplace(&mut col_buf);
                    for i in 0..BLK {
                        out[(rb + i) * cols + c] = col_buf[i];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Apply inverse RHT to row-major `[rows, cols]` `f16` reconstructed weights, returning `f16` in original weight space.
pub fn apply_rht_inverse_f16(recon: &[f16], rows: usize, cols: usize, mode: RhtMode) -> Result<Vec<f16>> {
    ensure!(recon.len() == rows * cols, "shape mismatch");
    if mode == RhtMode::None {
        return Ok(recon.to_vec());
    }
    let mut buf: Vec<f32> = recon.iter().map(|v| v.to_f32()).collect();
    match mode {
        RhtMode::None => unreachable!(),
        RhtMode::K128 | RhtMode::K512 => {
            let blk = if mode == RhtMode::K128 { 128 } else { 512 };
            let s_col = rht_signs(cols, 0xA5A5_1234);
            for r in 0..rows {
                let row = &mut buf[r * cols..(r + 1) * cols];
                for chunk in row.chunks_exact_mut(blk) {
                    fwht_inplace(chunk);
                }
                for c in 0..cols {
                    row[c] *= s_col[c];
                }
            }
        }
        RhtMode::TwoD256 => {
            const BLK: usize = 256;
            let s_col = rht_signs(cols, 0xA5A5_1234);
            let s_row = rht_signs(rows, 0x5A5A_5678);
            // Undo left transform: W <- D_L H W
            let mut col_buf = [0.0f32; BLK];
            for rb in (0..rows).step_by(BLK) {
                for c in 0..cols {
                    for i in 0..BLK {
                        col_buf[i] = buf[(rb + i) * cols + c];
                    }
                    fwht_inplace(&mut col_buf);
                    for i in 0..BLK {
                        buf[(rb + i) * cols + c] = col_buf[i] * s_row[rb + i];
                    }
                }
            }
            // Undo right transform: W <- W H D_R
            for r in 0..rows {
                let row = &mut buf[r * cols..(r + 1) * cols];
                for chunk in row.chunks_exact_mut(BLK) {
                    fwht_inplace(chunk);
                }
                for c in 0..cols {
                    row[c] *= s_col[c];
                }
            }
        }
    }
    Ok(buf.into_iter().map(f16::from_f32).collect())
}

/// Summary metrics for quantized weight reconstruction.
#[derive(Clone, Copy, Debug)]
pub struct ReconStats {
    pub num_weights: usize,
    pub snr_db: f64,
    pub rel_l2: f64,
    pub max_abs_err: f32,
    pub shannon_db: f64,
}

impl ReconStats {
    pub fn compute(orig: &[f32], recon: &[f16], bpw_total: f64) -> Self {
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        let mut max_e = 0.0f32;
        for (&w, &r) in orig.iter().zip(recon.iter()) {
            let rf = r.to_f32();
            let d = w - rf;
            sig += (w as f64) * (w as f64);
            err += (d as f64) * (d as f64);
            max_e = max_e.max(d.abs());
        }
        let snr_db = 10.0 * (sig / err.max(1e-30)).log10();
        let rel_l2 = (err / sig.max(1e-30)).sqrt();
        // Shannon Gaussian rate-distortion bound: D(R) = sigma^2 * 2^(-2R) => SNR_max = 6.0206 * R dB.
        let shannon_db = 20.0 * (2.0f64).log10() * bpw_total;
        Self { num_weights: orig.len(), snr_db, rel_l2, max_abs_err: max_e, shannon_db }
    }
}

/// One device-resident `3inst` trellis-quantized linear projection `[n, k]`.
pub struct TrellisWeight {
    pub n: usize,
    pub k: usize,
    pub spec: TrellisSpec,
    /// `[total_blocks, 64]` u8 (one `R`-bit symbol per byte).
    pub syms: Arc<Tensor<u8>>,
    /// `[total_blocks]` i32 initial trellis state per 128-weight block.
    pub init_states: Arc<Tensor<i32>>,
    /// `[total_blocks]` f16 block scale per 128-weight block.
    pub scales: Arc<Tensor<f16>>,
}

impl TrellisWeight {
    pub fn from_host(
        stream: &Arc<Stream>,
        n: usize,
        k: usize,
        spec: TrellisSpec,
        syms: Vec<u8>,
        init_states: Vec<i32>,
        scales: Vec<f16>,
    ) -> Result<Self> {
        ensure!(k % BLOCK_LEN == 0, "k={k} not multiple of {BLOCK_LEN}");
        let nb = n * (k / BLOCK_LEN);
        ensure!(syms.len() == nb * STEPS && init_states.len() == nb && scales.len() == nb, "trellis length mismatch");
        let syms_t = cutile::api::copy_host_vec_to_device(&Arc::new(syms))
            .sync_on(stream)
            .map_err(kerr("trellis syms h2d"))?
            .reshape(&[nb, STEPS])
            .map_err(kerr("trellis syms reshape"))?;
        let init_t = cutile::api::copy_host_vec_to_device(&Arc::new(init_states))
            .sync_on(stream)
            .map_err(kerr("trellis init h2d"))?;
        let sc_t = cutile::api::copy_host_vec_to_device(&Arc::new(scales))
            .sync_on(stream)
            .map_err(kerr("trellis scales h2d"))?;
        Ok(Self {
            n,
            k,
            spec,
            syms: Arc::new(syms_t),
            init_states: Arc::new(init_t),
            scales: Arc::new(sc_t),
        })
    }

    /// Dequantize rows `row0..row0 + nrows` into `out` (`[nrows * (k / 128), 128]` f16).
    pub fn dequant_rows_to_f16(&self, ctx: &ExecutionContext, out: &Tensor<f16>, row0: usize, nrows: usize) -> Result<()> {
        let bpr = self.k / BLOCK_LEN;
        let blk0 = (row0 * bpr) as i32;
        let nb = (nrows * bpr) as u32;
        unsafe {
            trellis_3inst_to_f16(out, &self.syms, &self.init_states, &self.scales, blk0)
                .generics(vec![(self.spec.l - self.spec.r).to_string(), self.spec.r.to_string(), (STEPS as i32).to_string()])
                .grid((nb, 1, 1))
                .execute(ctx)
        }
        .map_err(kerr("trellis_3inst_to_f16"))?;
        Ok(())
    }
}

/// Trellis-quantized MLP weights for one decoder layer (`gate_up` fused + `down`).
pub struct TrellisMlpLayer {
    pub gate_up: TrellisWeight,
    pub down: TrellisWeight,
}

/// Trellis-quantized MLP weights for all 52 Glimmer 1.5 layers.
pub struct TrellisMlpWeights {
    pub spec: TrellisSpec,
    pub layers: Vec<TrellisMlpLayer>,
}

const TRELLIS_MAGIC: &[u8; 8] = b"GRTREL01";

/// Host-side writer for streaming quantized layers to disk.
pub struct TrellisFileWriter {
    w: BufWriter<File>,
}

impl TrellisFileWriter {
    pub fn create(path: &Path, spec: TrellisSpec, num_layers: usize) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut w = BufWriter::new(File::create(path).with_context(|| format!("create {}", path.display()))?);
        w.write_all(TRELLIS_MAGIC)?;
        w.write_all(&(spec.l as u32).to_le_bytes())?;
        w.write_all(&(spec.r as u32).to_le_bytes())?;
        w.write_all(&(num_layers as u32).to_le_bytes())?;
        Ok(Self { w })
    }

    pub fn write_matrix(&mut self, n: usize, k: usize, syms: &[u8], init_states: &[i32], scales: &[f16]) -> Result<()> {
        let nb = n * (k / BLOCK_LEN);
        ensure!(syms.len() == nb * STEPS && init_states.len() == nb && scales.len() == nb);
        self.w.write_all(&(n as u32).to_le_bytes())?;
        self.w.write_all(&(k as u32).to_le_bytes())?;
        self.w.write_all(syms)?;
        for &st in init_states {
            self.w.write_all(&(st as u16).to_le_bytes())?;
        }
        for &sc in scales {
            self.w.write_all(&sc.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        self.w.flush()?;
        Ok(())
    }
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

/// One matrix of a trellis file on the host.
struct HostMatrix {
    n: usize,
    k: usize,
    syms: Vec<u8>,
    init_states: Vec<i32>,
    scales: Vec<f16>,
}

fn read_matrix(r: &mut impl Read) -> Result<HostMatrix> {
    let n = read_u32(r)? as usize;
    let k = read_u32(r)? as usize;
    let nb = n * (k / BLOCK_LEN);
    let mut syms = vec![0u8; nb * STEPS];
    r.read_exact(&mut syms)?;
    let mut init_raw = vec![0u8; nb * 2];
    r.read_exact(&mut init_raw)?;
    let init_states: Vec<i32> =
        init_raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as i32).collect();
    let mut sc_raw = vec![0u8; nb * 2];
    r.read_exact(&mut sc_raw)?;
    let scales: Vec<f16> = sc_raw.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]])).collect();
    Ok(HostMatrix { n, k, syms, init_states, scales })
}

/// Opens a trellis file after its header: `(reader, spec, layers)`.
fn open_trellis(path: &Path) -> Result<(BufReader<File>, TrellisSpec, usize)> {
    let mut r = BufReader::new(File::open(path).with_context(|| format!("open {}", path.display()))?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    ensure!(&magic == TRELLIS_MAGIC, "bad trellis magic in {}", path.display());
    let (l, bits, layers) = (read_u32(&mut r)? as usize, read_u32(&mut r)? as usize, read_u32(&mut r)? as usize);
    Ok((r, TrellisSpec::new(l, bits)?, layers))
}

/// A file of packed matrices ([`PackedTrellisWeight::pack_host`]), read straight into device memory: the magic, u32 `L`, `R`,
/// layers and matrices; per matrix u32 `n`, `k`, f32 largest block scale and u32 0; then the matrices' words, each at the
/// next multiple of 4096 bytes. Little endian.
const PACKED_MAGIC: &[u8; 8] = b"GRTREL02";
/// The same with a format per matrix: `L` and `R` of the header are 0, the last u32 of a matrix is `L << 16 | R`.
const MIXED_MAGIC: &[u8; 8] = b"GRTREL03";
const PACKED_ALIGN: u64 = 4096;

/// One matrix of a packed file.
#[derive(Clone, Debug, PartialEq)]
struct PackedEntry {
    n: usize,
    k: usize,
    smax: f32,
    spec: TrellisSpec,
    /// The file it is in, and where.
    path: Arc<Path>,
    off: u64,
}

impl PackedEntry {
    fn words(&self) -> Result<usize> {
        Ok(self.n * (self.k / BLOCK_LEN) * packed_words_per_block(self.spec)?)
    }
}

/// Fills in the offsets; returns the file's length.
fn packed_layout(entries: &mut [PackedEntry]) -> Result<u64> {
    let mut end = 24 + 16 * entries.len() as u64;
    for e in entries {
        e.off = end.next_multiple_of(PACKED_ALIGN);
        end = e.off + 4 * e.words()? as u64;
    }
    Ok(end)
}

/// The bytes before the matrices; `spec`: the one of all matrices, for the older format.
fn packed_head(spec: Option<TrellisSpec>, entries: &[PackedEntry]) -> Vec<u8> {
    let mut head = if spec.is_some() { PACKED_MAGIC } else { MIXED_MAGIC }.to_vec();
    let (l, r) = spec.map_or((0, 0), |s| (s.l, s.r));
    for v in [l, r, entries.len() / 2, entries.len()] {
        head.extend((v as u32).to_le_bytes());
    }
    for e in entries {
        let own = if spec.is_some() { 0 } else { e.spec.l << 16 | e.spec.r };
        for v in [e.n as u32, e.k as u32, e.smax.to_bits(), own as u32] {
            head.extend(v.to_le_bytes());
        }
    }
    head
}

/// Largest block scale of a matrix.
fn max_scale(scales: &[f16]) -> f32 {
    scales.iter().fold(0f32, |m, s| m.max(s.to_f32().abs()))
}

/// Writes a packed file matrix by matrix; the file has its name once it is complete.
pub struct PackedTrellisWriter {
    f: File,
    path: PathBuf,
    spec: TrellisSpec,
    layers: usize,
    entries: Vec<PackedEntry>,
    end: u64,
}

impl PackedTrellisWriter {
    /// For `2 * layers` matrices.
    pub fn create(path: &Path, spec: TrellisSpec, layers: usize) -> Result<Self> {
        ensure!(!path.exists(), "{} exists", path.display());
        let tmp = path.with_extension("part");
        let f = File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        // The table's length is known, so a matrix's place depends only on those before it.
        Ok(Self { f, path: path.into(), spec, layers, entries: Vec::new(), end: 24 + 32 * layers as u64 })
    }

    /// `words` of [`PackedTrellisWeight::pack_host`].
    pub fn write_matrix(&mut self, n: usize, k: usize, words: &[u32], smax: f32) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let e = PackedEntry { n, k, smax, spec: self.spec, path: self.path.as_path().into(), off: self.end.next_multiple_of(PACKED_ALIGN) };
        ensure!(e.words()? == words.len(), "{} words for [{n}, {k}]", words.len());
        // SAFETY: plain words; the format is little endian, like the machines with these GPUs.
        self.f.write_all_at(unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) }, e.off)?;
        self.end = e.off + 4 * words.len() as u64;
        self.entries.push(e);
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        use std::os::unix::fs::FileExt;
        ensure!(self.entries.len() == 2 * self.layers, "{} matrices for {} layers", self.entries.len(), self.layers);
        self.f.write_all_at(&packed_head(Some(self.spec), &self.entries), 0)?;
        self.f.sync_all()?;
        ensure!(packed_layout(&mut self.entries)? == self.end && self.f.metadata()?.len() == self.end, "packed file layout");
        std::fs::rename(self.path.with_extension("part"), &self.path)?;
        Ok(())
    }
}

/// Rewrites the quantizer's file `src` as a packed one. Needs no GPU.
pub fn pack_file(src: &Path, dst: &Path) -> Result<()> {
    let (mut r, spec, layers) = open_trellis(src)?;
    let mut w = PackedTrellisWriter::create(dst, spec, layers)?;
    for _ in 0..2 * layers {
        let m = read_matrix(&mut r)?;
        w.write_matrix(m.n, m.k, &PackedTrellisWeight::pack_host(m.n, m.k, spec, &m.syms, &m.init_states, &m.scales)?, max_scale(&m.scales))?;
    }
    w.finish()
}

/// The words and largest scale of matrix `i` of a packed file, on the host.
pub fn read_packed_matrix(path: &Path, i: usize) -> Result<(Vec<u32>, f32)> {
    use std::os::unix::fs::FileExt;
    let t = PackedTrellisReader::open(path)?;
    let e = t.entries().with_context(|| path.display().to_string())?.get(i).with_context(|| format!("{}: no matrix {i}", path.display()))?;
    let mut words = vec![0u32; e.words()?];
    // SAFETY: plain words, little endian.
    let b = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, words.len() * 4) };
    File::open(&e.path)?.read_exact_at(b, e.off)?;
    Ok((words, e.smax))
}

/// `FILE@MATRIX:LAYERS`: some matrices of a packed file, e.g. `r6.trellis@gate_up:5-47`, `r5.trellis@down:0,3-7`, `r6.trellis@mlp:*`.
#[derive(Clone, Debug, PartialEq)]
pub struct Take {
    path: PathBuf,
    /// Gate|up, down.
    which: [bool; 2],
    /// `None`: all.
    layers: Option<Vec<std::ops::RangeInclusive<usize>>>,
}

impl std::str::FromStr for Take {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let parse = || {
            let (path, sel) = s.rsplit_once('@')?;
            let (m, layers) = sel.split_once(':')?;
            let which = match m {
                "gate_up" => [true, false],
                "down" => [false, true],
                "mlp" => [true, true],
                _ => return None,
            };
            let range = |x: &str| {
                let (a, b) = x.split_once('-').unwrap_or((x, x));
                let r = a.parse().ok()?..=b.parse().ok()?;
                (!r.is_empty()).then_some(r)
            };
            let layers = if layers == "*" { None } else { Some(layers.split(',').map(range).collect::<Option<Vec<_>>>()?) };
            (!path.is_empty()).then(|| Self { path: path.into(), which, layers })
        };
        parse().with_context(|| format!("`{s}`: expected FILE@gate_up|down|mlp:LAYERS, layers such as 0-4,48 or *"))
    }
}

enum Source {
    /// The quantizer's format; packed on the host while loading.
    Symbols(BufReader<File>, TrellisSpec),
    /// The matrices, and how many were read.
    Packed(Vec<PackedEntry>, usize),
}

/// Reads a trellis file's MLP matrices in layer order, so that the device only ever holds the packed form.
pub struct PackedTrellisReader {
    src: Source,
    /// Layers in the file.
    pub layers: usize,
}

/// What a trellis file holds.
pub struct TrellisInfo {
    /// Format and packed bytes of every matrix, in file order (gate|up and down of each layer).
    pub matrices: Vec<(TrellisSpec, usize)>,
}

impl TrellisInfo {
    /// Device bytes of the packed matrices.
    pub fn bytes(&self) -> usize {
        self.matrices.iter().map(|m| m.1).sum()
    }

    /// The format of all matrices, if it is the same.
    pub fn uniform(&self) -> Option<TrellisSpec> {
        let first = self.matrices.first()?.0;
        self.matrices.iter().all(|m| m.0 == first).then_some(first)
    }
}

impl PackedTrellisReader {
    /// Any of the formats.
    pub fn open(path: &Path) -> Result<Self> {
        let mut f = BufReader::new(File::open(path).with_context(|| format!("open {}", path.display()))?);
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).with_context(|| format!("{}: no trellis header", path.display()))?;
        let mixed = &magic == MIXED_MAGIC;
        if !mixed && &magic != PACKED_MAGIC {
            let (r, spec, layers) = open_trellis(path)?;
            packed_words_per_block(spec)?;
            return Ok(Self { src: Source::Symbols(r, spec), layers });
        }
        let mut next = || read_u32(&mut f).with_context(|| format!("{}: header cut short", path.display()));
        let (l, r, layers, count) = (next()? as usize, next()? as usize, next()? as usize, next()? as usize);
        ensure!(count == 2 * layers && (1..=1024).contains(&layers), "{}: {count} matrices for {layers} layers", path.display());
        ensure!(!mixed || (l, r) == (0, 0), "{}: L={l} R={r} for a file with a format per matrix", path.display());
        let file: Arc<Path> = path.into();
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            let (n, k, smax, own) = (next()? as usize, next()? as usize, f32::from_bits(next()?), next()? as usize);
            ensure!(k % BLOCK_LEN == 0 && smax.is_finite() && smax > 0.0, "{}: bad matrix [{n}, {k}], scale {smax}", path.display());
            let (l, r) = if mixed { (own >> 16, own & 0xffff) } else { (l, r) };
            let spec = TrellisSpec::new(l, r).with_context(|| path.display().to_string())?;
            entries.push(PackedEntry { n, k, smax, spec, path: file.clone(), off: 0 });
        }
        let (want, have) = (packed_layout(&mut entries)?, std::fs::metadata(path)?.len());
        ensure!(have == want, "{}: {have} bytes, a complete trellis file has {want}", path.display());
        Ok(Self { src: Source::Packed(entries, 0), layers })
    }

    fn entries(&self) -> Result<&[PackedEntry]> {
        match &self.src {
            Source::Packed(e, _) => Ok(e),
            Source::Symbols(..) => anyhow::bail!("not a packed trellis file (`glimmer_trellis --pack` makes one)"),
        }
    }

    /// The matrices of `base`, except those named by `takes`, which come from other packed files; later ones win.
    pub fn splice(base: &Path, takes: &[Take]) -> Result<Self> {
        let mut entries = Self::open(base)?.entries().with_context(|| base.display().to_string())?.to_vec();
        let layers = entries.len() / 2;
        for t in takes {
            let from = Self::open(&t.path)?;
            let from = from.entries().with_context(|| t.path.display().to_string())?;
            ensure!(from.len() == entries.len(), "{}: {} layers, {} has {layers}", t.path.display(), from.len() / 2, base.display());
            let all = [0..=layers - 1];
            for l in t.layers.as_deref().unwrap_or(&all).iter().cloned().flatten() {
                ensure!(l < layers, "{}: layer {l} of {layers}", t.path.display());
                for i in (0..2).filter(|&i| t.which[i]).map(|i| 2 * l + i) {
                    let (a, b) = (&entries[i], &from[i]);
                    ensure!((a.n, a.k) == (b.n, b.k), "{}: matrix {i} is [{}, {}], not [{}, {}]", t.path.display(), b.n, b.k, a.n, a.k);
                    entries[i] = b.clone();
                }
            }
        }
        Ok(Self { src: Source::Packed(entries, 0), layers })
    }

    /// Copies the matrices, byte for byte, into a new file with a format per matrix. Needs no GPU and little memory.
    pub fn write(&self, dst: &Path) -> Result<()> {
        use std::io::{Seek, SeekFrom};
        ensure!(!dst.exists(), "{} exists", dst.display());
        let src = self.entries()?;
        let mut entries = src.to_vec();
        let end = packed_layout(&mut entries)?;
        let tmp = dst.with_extension("part");
        let mut f = File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        f.write_all(&packed_head(None, &entries))?;
        for (a, b) in src.iter().zip(&entries) {
            let len = 4 * a.words()? as u64;
            let mut r = File::open(&a.path).with_context(|| format!("open {}", a.path.display()))?;
            r.seek(SeekFrom::Start(a.off))?;
            f.seek(SeekFrom::Start(b.off))?;
            let n = std::io::copy(&mut r.take(len), &mut f)?;
            ensure!(n == len, "{}: {n} of {len} bytes at {}", a.path.display(), a.off);
        }
        f.sync_all()?;
        ensure!(f.metadata()?.len() == end, "packed file layout");
        std::fs::rename(&tmp, dst)?;
        Ok(())
    }

    /// The matrices' formats and sizes, for a file of this model's MLPs ([`Self::probe`] checks that it is one).
    pub fn info(&self) -> Result<TrellisInfo> {
        use super::config::{HIDDEN, INTER};
        let matrices = match &self.src {
            Source::Symbols(_, spec) => {
                let bytes = |n: usize, k: usize| Ok::<_, anyhow::Error>((*spec, n * (k / BLOCK_LEN) * 4 * packed_words_per_block(*spec)?));
                [bytes(2 * INTER, HIDDEN)?, bytes(HIDDEN, INTER)?].repeat(self.layers)
            }
            Source::Packed(e, _) => e.iter().map(|e| Ok((e.spec, 4 * e.words()?))).collect::<Result<_>>()?,
        };
        Ok(TrellisInfo { matrices })
    }

    /// The contents of a file that holds all MLPs of the model: header and length are checked, nothing else is read.
    pub fn probe(path: &Path) -> Result<TrellisInfo> {
        use super::config::{HIDDEN, INTER, LAYERS};
        let t = Self::open(path)?;
        ensure!(t.layers == LAYERS, "{}: trellis file with {} layers, the model has {LAYERS}", path.display(), t.layers);
        let shapes = [(2 * INTER, HIDDEN), (HIDDEN, INTER)];
        match &t.src {
            Source::Symbols(..) => {
                let blocks = shapes.iter().map(|(n, k)| n * (k / BLOCK_LEN)).sum::<usize>();
                // Per block: its symbols, the initial state (u16) and the scale (f16). Two matrices with an 8-byte header each.
                let want = 20 + LAYERS * (2 * 8 + blocks * (STEPS + 4));
                let have = std::fs::metadata(path)?.len();
                ensure!(have == want as u64, "{}: {have} bytes, a complete trellis file has {want}", path.display());
            }
            Source::Packed(entries, _) => {
                ensure!(entries.iter().enumerate().all(|(i, e)| (e.n, e.k) == shapes[i % 2]), "{}: not this model's MLPs", path.display());
            }
        }
        t.info()
    }

    /// The next matrix, which must be `[n, k]`. Those of a packed file are queued in `pl` and there after its `run`.
    pub fn next(&mut self, pl: &mut super::weights::Planner, n: usize, k: usize) -> Result<PackedTrellisWeight> {
        let check = |a: usize, b: usize| {
            ensure!((a, b) == (n, k), "trellis matrix [{a}, {b}], expected [{n}, {k}]");
            Ok(())
        };
        match &mut self.src {
            Source::Symbols(r, spec) => {
                let m = read_matrix(r).context("trellis file")?;
                check(m.n, m.k)?;
                PackedTrellisWeight::from_host_unpacked(pl.stream, n, k, *spec, &m.syms, &m.init_states, &m.scales)
            }
            Source::Packed(entries, at) => {
                let e = entries.get(*at).context("trellis file: no more matrices")?;
                *at += 1;
                check(e.n, e.k)?;
                let data = super::weights::alloc::<u32>(pl.stream, &[e.words()?])?;
                pl.read_file(&e.path, e.off, 4 * e.words()?, super::weights::dptr(&data));
                Ok(PackedTrellisWeight { n, k, spec: e.spec, w_words: packed_words_per_block(e.spec)?, smax: e.smax, data: Arc::new(data) })
            }
        }
    }

    /// Passes over the next matrix if it is the same one, of the same file, as in `other`.
    pub fn skip_same(&mut self, other: &Self) -> bool {
        match (&mut self.src, &other.src) {
            (Source::Packed(a, at), Source::Packed(b, _)) if a.get(*at).is_some() && a.get(*at) == b.get(*at) => {
                *at += 1;
                true
            }
            _ => false,
        }
    }
}

impl TrellisMlpWeights {
    pub fn load(path: &Path, stream: &Arc<Stream>) -> Result<Self> {
        let (mut r, spec, num_layers) = open_trellis(path)?;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let mut next = || -> Result<TrellisWeight> {
                let m = read_matrix(&mut r)?;
                TrellisWeight::from_host(stream, m.n, m.k, spec, m.syms, m.init_states, m.scales)
            };
            let (gate_up, down) = (next()?, next()?);
            layers.push(TrellisMlpLayer { gate_up, down });
        }
        Ok(Self { spec, layers })
    }
}

/// Number of packed `u32` words per 128-weight block (including `init_state` and `f16` scale in top 16 bits of last word).
pub fn packed_words_per_block(spec: TrellisSpec) -> Result<usize> {
    match (spec.l, spec.r) {
        (14, 5) => Ok(11),
        (12 | 16, 6) => Ok(13),
        (16, 7) => Ok(15),
        _ => anyhow::bail!("unsupported packed 3inst trellis spec L={} R={}", spec.l, spec.r),
    }
}

/// Rows of one tile of the packed layout.
pub const TILE_ROWS: usize = 8;

/// Moves the words of 8 rows' blocks ([`pack_block_3inst`], `[8, w_words]`) into the order the kernels load them in.
/// One tile is `8 * w_words` words, whole 32-byte sectors that no other tile shares. MMA lane `l = 4 row + t` decodes
/// the `16 R` symbol bits from `16 R t` on, and the tile holds, for `l` in `0..32`:
/// - bytes `0..256`: the lane's first 64 bits;
/// - `R >= 6`, the next 128 bytes: its next 32 bits;
/// - `R` odd, the next 64 bytes: its last 16 bits;
/// - the last 32 bytes: per row, word `2 R` of the block: initial state, and the f16 scale in the top half.
fn pack_tile(blocks: &[u32], r: usize, out: &mut [u32]) {
    let ww = blocks.len() / TILE_ROWS;
    out.fill(0);
    for (row, b) in blocks.chunks_exact(ww).enumerate() {
        let half = |i: usize| b[i / 2] >> (16 * (i % 2)) & 0xffff;
        let word = |i: usize| half(i) | half(i + 1) << 16;
        for t in 0..4 {
            let (l, h0) = (4 * row + t, r * t);
            out[2 * l] = word(h0);
            out[2 * l + 1] = word(h0 + 2);
            if r >= 6 {
                out[64 + l] = word(h0 + 4);
            }
            if r % 2 == 1 {
                out[32 * (r / 2) + l / 2] |= half(h0 + r - 1) << (16 * (l % 2));
            }
        }
        out[16 * r + row] = b[2 * r];
    }
}

/// The 8 rows' `(syms, initial state, scale)` of one tile: undoes [`pack_tile`] and [`pack_block_3inst`].
pub fn unpack_tile(tile: &[u32], spec: TrellisSpec) -> [([u8; STEPS], i32, f16); TILE_ROWS] {
    let r = spec.r;
    let half = |i: usize| (tile[i / 2] >> (16 * (i % 2)) & 0xffff) as u16;
    std::array::from_fn(|row| {
        let mut bits = [0u16; 2 * 15];
        for t in 0..4 {
            let (l, h0) = (4 * row + t, r * t);
            (0..4).for_each(|i| bits[h0 + i] = half(4 * l + i));
            if r >= 6 {
                (0..2).for_each(|i| bits[h0 + 4 + i] = half(128 + 2 * l + i));
            }
            if r % 2 == 1 {
                bits[h0 + r - 1] = half(64 * (r / 2) + l);
            }
        }
        let get = |at: usize| ((bits[at / 16] as u32 | (bits[at / 16 + 1] as u32) << 16) >> (at % 16)) & ((1 << r) - 1);
        let last = tile[16 * r + row];
        (std::array::from_fn(|s| get((STEPS - 1 - s) * r) as u8), (last & ((1 << (spec.l - r)) - 1)) as i32, f16::from_bits((last >> 16) as u16))
    })
}

/// Pack one 128-weight block (`syms[64]`, `init_state`, `scale`) into `out[w_words]`.
pub fn pack_block_3inst(syms: &[u8], init_state: i32, scale: f16, spec: TrellisSpec, out: &mut [u32]) {
    out.fill(0);
    let r = spec.r;
    let put = |buf: &mut [u32], bit_off: usize, val: u32, nbits: usize| {
        let v = (val as u64) & ((1u64 << nbits) - 1);
        let wi = bit_off / 32;
        let bi = bit_off % 32;
        buf[wi] |= (v << bi) as u32;
        if bi + nbits > 32 {
            buf[wi + 1] |= (v >> (32 - bi)) as u32;
        }
    };
    for s in 0..STEPS {
        put(out, (STEPS - 1 - s) * r, syms[s] as u32, r);
    }
    put(out, STEPS * r, init_state as u32, spec.l - r);
    let last = out.len() - 1;
    out[last] |= (scale.to_bits() as u32) << 16;
}

/// Geometry of a fused FP8 kernel (`oxide-kernels/src/glimmer_fused.rs`): `rn` tiles of 8 weight rows per warp, `mt` tiles of
/// 16 rows per CTA, `warps` per CTA, `stages` of activations in shared memory, `nb` weight blocks in flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusedGeom {
    pub rn: usize,
    pub mt: usize,
    pub warps: usize,
    pub stages: usize,
    pub nb: usize,
}

impl FusedGeom {
    pub fn smem(&self) -> usize {
        144 * (self.stages * 16 * self.mt + 2 * self.warps * 8 * self.rn)
    }

    /// `n{rn}_m{mt}_w{warps}_s{stages}_b{nb}`.
    pub fn parse(s: &str) -> Result<Self> {
        let f = |tag: char| -> Result<usize> {
            s.split('_').find_map(|p| p.strip_prefix(tag).and_then(|v| v.parse().ok())).with_context(|| format!("fused geometry {s}: no {tag}"))
        };
        Ok(Self { rn: f('n')?, mt: f('m')?, warps: f('w')?, stages: f('s')?, nb: f('b')? })
    }
}

/// Most rows of a fused block and the geometry override: `GROUT_GLIMMER_TRELLIS_FUSED=<rows>` (0: never fused),
/// `GROUT_GLIMMER_FUSED_GEOM=<gate_up>:<down>` (as [`FusedGeom::parse`]).
fn fused_cfg() -> (usize, Option<[FusedGeom; 2]>) {
    static CFG: std::sync::OnceLock<(usize, Option<[FusedGeom; 2]>)> = std::sync::OnceLock::new();
    *CFG.get_or_init(|| {
        let max = std::env::var("GROUT_GLIMMER_TRELLIS_FUSED").ok().map_or(FUSED_MAX_ROWS, |v| v.trim().parse().unwrap_or(FUSED_MAX_ROWS));
        let geo = std::env::var("GROUT_GLIMMER_FUSED_GEOM").ok().and_then(|v| {
            let (a, b) = v.split_once(':')?;
            Some([FusedGeom::parse(a).ok()?, FusedGeom::parse(b).ok()?])
        });
        (max, geo)
    })
}

/// Most rows of a block whose FP8 trellis MLPs run fused (formats of [`FUSED_FORMATS`]).
pub fn fused_rows() -> usize {
    fused_cfg().0
}

/// Formats `(L, R)` with fused kernels (`oxide-kernels/src/glimmer_fused.rs`); others stage.
pub const FUSED_FORMATS: [(usize, usize); 4] = [(14, 5), (12, 6), (16, 6), (16, 7)];

/// The fused geometries built for every format: `gate_up` up to 64 rows and above, `down` likewise.
pub const FUSED: [(&str, FusedGeom); 4] = [
    ("gate_up 64", FusedGeom { rn: 2, mt: 4, warps: 8, stages: 2, nb: 2 }),
    ("gate_up", FusedGeom { rn: 2, mt: 8, warps: 8, stages: 2, nb: 2 }),
    ("down 64", FusedGeom { rn: 1, mt: 4, warps: 8, stages: 2, nb: 4 }),
    ("down", FusedGeom { rn: 1, mt: 8, warps: 8, stages: 2, nb: 4 }),
];

/// Prefill blocks up to this many rows multiply trellis MLPs fused (FP8), longer ones unpack them first
/// ([`PackedTrellisWeight::fused_for`]). R6 whole blocks, fused vs staged: -1.0 ms at 129 rows, -0.2..-0.6 at 160,
/// -0.1..+0.3 at 192, +0.8 at 224.
pub const FUSED_MAX_ROWS: usize = 160;

/// The fused geometry of `gate_up` or `down` for `t` rows (RTX 5090, `glimmer_trellis_bench --fused`).
fn fused_choice(down: bool, t: usize) -> FusedGeom {
    FUSED[2 * down as usize + (t > 64) as usize].1
}

/// Device-resident bit-packed `3inst` trellis matrix `[n, k]` for the `oxide-kernels` MMA GEMV.
pub struct PackedTrellisWeight {
    pub n: usize,
    pub k: usize,
    pub spec: TrellisSpec,
    pub w_words: usize,
    /// Largest block scale.
    pub smax: f32,
    /// `[n * (k / 128) * w_words]` u32, see [`Self::pack_host`].
    pub data: Arc<Tensor<u32>>,
}

impl PackedTrellisWeight {
    /// The packed words of a whole matrix: row tiles of `k / 128` block tiles ([`pack_tile`]).
    pub fn pack_host(n: usize, k: usize, spec: TrellisSpec, syms: &[u8], init_states: &[i32], scales: &[f16]) -> Result<Vec<u32>> {
        ensure!(k % BLOCK_LEN == 0, "k={k} not multiple of {BLOCK_LEN}");
        let w_words = packed_words_per_block(spec)?;
        let nb = n * (k / BLOCK_LEN);
        ensure!(syms.len() == nb * STEPS && init_states.len() == nb && scales.len() == nb);
        // The GEMV pairs two tiles per m-tile: rows `i, i + 8` (plain), or tile `i` of each half (SwiGLU).
        ensure!(n % (2 * TILE_ROWS) == 0, "{n} rows not a multiple of {}", 2 * TILE_ROWS);
        let bpr = k / BLOCK_LEN;
        let mut packed = vec![0u32; nb * w_words];
        packed.par_chunks_exact_mut(TILE_ROWS * w_words).enumerate().for_each(|(i, dst)| {
            let mut blocks = [0u32; TILE_ROWS * 15];
            let blocks = &mut blocks[..TILE_ROWS * w_words];
            for (row, b) in blocks.chunks_exact_mut(w_words).enumerate() {
                let j = (i / bpr * TILE_ROWS + row) * bpr + i % bpr;
                pack_block_3inst(&syms[j * STEPS..(j + 1) * STEPS], init_states[j], scales[j], spec, b);
            }
            pack_tile(blocks, spec.r, dst);
        });
        Ok(packed)
    }

    pub fn from_host_unpacked(
        stream: &Arc<Stream>,
        n: usize,
        k: usize,
        spec: TrellisSpec,
        syms: &[u8],
        init_states: &[i32],
        scales: &[f16],
    ) -> Result<Self> {
        let packed = Self::pack_host(n, k, spec, syms, init_states, scales)?;
        let data = cutile::api::copy_host_vec_to_device(&Arc::new(packed))
            .sync_on(stream)
            .map_err(kerr("packed trellis h2d"))?;
        Ok(Self { n, k, spec, w_words: packed_words_per_block(spec)?, smax: max_scale(scales), data: Arc::new(data) })
    }

    pub fn byte_len(&self) -> usize {
        self.n * (self.k / BLOCK_LEN) * self.w_words * 4
    }

    pub fn effective_bpw(&self) -> f64 {
        (self.w_words * 32) as f64 / BLOCK_LEN as f64
    }

    /// Kernel name and geometry for `nr` rows, measured with `glimmer_trellis_bench` on an RTX 5090 (table in
    /// `TRELLIS.md`). `w` does not depend on `nr`, so a verify row has a decode row's bits. More m-tiles per warp (`r`)
    /// read the activations fewer times from L2, which matters most at 9-16 rows; `down`'s 416 tiles then make 139 CTAs of
    /// 3, as many on the busiest SM as one tile per CTA puts there.
    fn kernel(&self, swiglu: bool, nr: usize) -> (String, super::simt_gemv::Geometry) {
        use super::simt_gemv::Geometry;
        let (kstr, g) = match (swiglu, nr <= 8) {
            (true, true) => ("swiglu", Geometry { w: 4, nt: 1, nb: 1, r: 2, warps: 8 }),
            (true, false) => ("swiglu", Geometry { w: 4, nt: 2, nb: 1, r: 4, warps: 8 }),
            (false, true) => ("plain", Geometry { w: 8, nt: 1, nb: 1, r: 1, warps: 8 }),
            (false, false) => ("plain", Geometry { w: 8, nt: 2, nb: 3, r: 3, warps: 8 }),
        };
        let rstr = if g.r == 1 { String::new() } else { format!("_r{}", g.r) };
        (format!("glm_t3_l{}_r{}_{kstr}_w{}_n{}_b{}{rstr}", self.spec.l, self.spec.r, g.w, g.nt, g.nb), g)
    }

    fn dequant_name(&self) -> String {
        format!("glm_t3_l{}_r{}_dequant", self.spec.l, self.spec.r)
    }

    /// Loads every kernel [`Self::project`] (with this epilogue) and [`Self::dequant_rows`] can launch: none may load
    /// inside a graph capture.
    pub fn preload(&self, swiglu: bool) -> Result<()> {
        use super::simt_gemv::{MAX_ROWS, function};
        for nr in [1, MAX_ROWS] {
            function(&self.kernel(swiglu, nr).0)?;
        }
        function(&self.dequant_name())?;
        function(&format!("{}8", self.dequant_name()))?;
        Ok(())
    }

    /// f16 weights of rows `row0..row0 + nrows` into `out` (`[nrows, k]`, contiguous), with the rounding of
    /// [`TrellisWeight::dequant_rows_to_f16`].
    ///
    /// # Safety
    /// `out` holds `nrows * k` f16 on the device until the launch is done, and so does `self`.
    pub unsafe fn dequant_rows(&self, ctx: &ExecutionContext, out: u64, row0: usize, nrows: usize) -> Result<()> {
        unsafe { self.launch_dequant(ctx, out, row0, nrows, None) }
    }

    /// What an e4m3 code of [`Self::dequant_rows_fp8`] is worth: the largest possible weight is code 448.
    pub fn fp8_alpha(&self) -> f32 {
        30.0 * INV_SQRT_85 * self.smax / 448.0
    }

    /// [`Self::dequant_rows`] to e4m3 codes `[nrows, k]`, the weights divided by [`Self::fp8_alpha`].
    ///
    /// # Safety
    /// As there, with `nrows * k` bytes.
    pub unsafe fn dequant_rows_fp8(&self, ctx: &ExecutionContext, out: u64, row0: usize, nrows: usize) -> Result<()> {
        unsafe { self.launch_dequant(ctx, out, row0, nrows, Some(INV_SQRT_85 / self.fp8_alpha())) }
    }

    unsafe fn launch_dequant(&self, ctx: &ExecutionContext, out: u64, row0: usize, nrows: usize, fp8: Option<f32>) -> Result<()> {
        ensure!(row0 + nrows <= self.n, "trellis rows {row0}+{nrows} of {}", self.n);
        // 8 warps, each one tile.
        const WARPS: usize = 8;
        let bpr = self.k / BLOCK_LEN;
        let (tiles, w) = ((row0 % TILE_ROWS + nrows).div_ceil(TILE_ROWS) * bpr, self.data.device_pointer().cu_deviceptr());
        let f = super::simt_gemv::function(&format!("{}{}", self.dequant_name(), if fp8.is_some() { "8" } else { "" }))?;
        unsafe {
            crate::inkling::simt_gemv::launch(ctx, &f, (tiles.div_ceil(WARPS) as u32, 1, 1), 32 * WARPS as u32, false, |b| {
                b.push_args((out, w, row0 as u32, bpr as u32, nrows as u32));
                if let Some(f) = fp8 {
                    b.push_args((f,));
                }
            })
        }
    }

    /// The fused geometry for `t` rows, or `None`: the staged path. Up to [`FUSED_MAX_ROWS`] rows, which
    /// `GROUT_GLIMMER_TRELLIS_FUSED=<rows>` changes (`=0`: never); `GROUT_GLIMMER_FUSED_GEOM=<gate_up>:<down>` (as
    /// [`FusedGeom::parse`]) replaces the choice below for tuning.
    pub fn fused_for(&self, t: usize) -> Option<FusedGeom> {
        let (max, geo) = fused_cfg();
        if t > max || !FUSED_FORMATS.contains(&(self.spec.l, self.spec.r)) {
            return None;
        }
        let down = self.n < self.k;
        Some(match geo {
            Some(g) => g[down as usize],
            None => fused_choice(down, t),
        })
    }

    /// Name of the fused FP8 kernel of geometry `g`.
    pub fn fused_name(&self, g: FusedGeom) -> String {
        format!("glm_t3f_l{}_r{}_n{}_m{}_w{}_s{}_b{}", self.spec.l, self.spec.r, g.rn, g.mt, g.warps, g.stages, g.nb)
    }

    /// Loads the fused kernel of `g` and allows its shared memory (none may load inside a graph capture).
    pub fn preload_fused(&self, g: FusedGeom) -> Result<()> {
        static DONE: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
        let name = self.fused_name(g);
        if DONE.lock().unwrap().contains(&name) {
            return Ok(());
        }
        let f = super::simt_gemv::function(&name)?;
        let a = cutile::cuda_core::sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
        // SAFETY: a live function handle.
        let r = unsafe { cutile::cuda_core::sys::cuFuncSetAttribute(f.cu_function(), a, g.smem() as i32) };
        ensure!(r == 0, "{name}: {} bytes of shared memory: CUDA error {r}", g.smem());
        DONE.lock().unwrap().push(name);
        Ok(())
    }

    /// Fused FP8 product, without unpacking: `out[r, j] = alpha · gs[r] · sum_k a[r, k] w[j, k]` for `t` rows, the codes of
    /// [`Self::dequant_rows_fp8`] decoded in registers. The arithmetic of [`super::fp8::gemm`] on those codes.
    ///
    /// # Safety
    /// Device pointers: `a [>= t, k]` e4m3, `gs [>= t]` f32, `out` f32 `[t, ldo]` (`ldo >= n`); alive until the launch is done.
    pub unsafe fn fused_fp8(&self, ctx: &ExecutionContext, out: u64, ldo: usize, a: u64, gs: u64, t: usize, g: FusedGeom) -> Result<()> {
        use cutile::cuda_async::launch::AsyncKernelLaunchBuilder;
        use cutile::cuda_core::LaunchConfig;
        ensure!(t >= 1 && ldo >= self.n && self.k % BLOCK_LEN == 0, "fused fp8: {t} rows, ldo {ldo}, {} x {}", self.n, self.k);
        self.preload_fused(g)?;
        let f = super::simt_gemv::function(&self.fused_name(g))?;
        let grid = (self.n.div_ceil(8 * g.rn * g.warps) as u32, t.div_ceil(16 * g.mt) as u32, 1);
        let mut b = AsyncKernelLaunchBuilder::new(f);
        let w = self.data.device_pointer().cu_deviceptr();
        b.push_args((out, a, gs, w, self.n as u32, self.k as u32, t as u32, ldo as u32, INV_SQRT_85 / self.fp8_alpha(), self.fp8_alpha()));
        b.set_launch_config(LaunchConfig { grid_dim: grid, block_dim: (32 * g.warps as u32, 1, 1), shared_mem_bytes: g.smem() as u32 });
        unsafe { b.execute(ctx) }.map_err(|e| anyhow!("{} launch: {e:?}", self.fused_name(g)))
    }

    /// The packed `3inst` MMA GEMV (`Plain` or `SwiGlu`), the contract of [`super::simt_gemv::project`].
    pub fn project(&self, ctx: &ExecutionContext, x: &Tensor<f16>, nr: usize, out: super::simt_gemv::Out, pdl: bool) -> Result<()> {
        use super::simt_gemv::{MAX_ROWS, Out, launch_trellis_raw, pdl_on};
        ensure!((1..=MAX_ROWS).contains(&nr), "trellis GEMV: {nr} rows (1..={MAX_ROWS})");
        let fits = |shape: &[i32], cols: usize| shape.len() == 2 && shape[0] as usize >= nr && shape[1] as usize == cols;
        ensure!(fits(x.shape(), self.k), "trellis GEMV: x {:?} for {nr} rows of {}", x.shape(), self.k);
        let (swiglu, op, ok) = match out {
            Out::Plain(o) => (false, o.device_pointer().cu_deviceptr(), fits(o.shape(), self.n)),
            Out::SwiGlu(o) => (true, o.device_pointer().cu_deviceptr(), fits(o.shape(), self.n / 2)),
            Out::Logits { .. } => anyhow::bail!("trellis SIMT GEMV does not support Logits epilogue"),
        };
        ensure!(ok, "trellis GEMV: output shape for {nr} rows of [{}, {}]", self.n, self.k);
        let (name, g) = self.kernel(swiglu, nr);
        let (x, w) = (x.device_pointer().cu_deviceptr(), self.data.device_pointer().cu_deviceptr());
        // SAFETY: shapes checked above; the caller keeps the tensors alive as for any asynchronous launch on `ctx`.
        unsafe { launch_trellis_raw(ctx, &name, op, x, w, self.n, self.k, nr, g.ctas(self.n), g.warps, pdl && pdl_on()) }
    }
}

#[cfg(test)]
mod packed_file_tests {
    use super::*;

    /// A packed file holds `pack_host` of every matrix at the place the reader computes, and incomplete files are refused.
    #[test]
    fn pack_file_roundtrip() -> Result<()> {
        use std::os::unix::fs::FileExt;
        let dir = std::env::temp_dir().join(format!("grout-trellis-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let (src, dst) = (dir.join("a.bin"), dir.join("a.trellis"));
        for (l, r) in [(14, 5), (12, 6), (16, 7)] {
            let spec = TrellisSpec::new(l, r)?;
            let _ = std::fs::remove_file(&dst);
            let shapes = [(32usize, 256usize), (16, 384), (32, 256), (16, 384)];
            let mut w = TrellisFileWriter::create(&src, spec, 2)?;
            let mut want = Vec::new();
            for (i, &(n, k)) in shapes.iter().enumerate() {
                let nb = n * k / BLOCK_LEN;
                let syms: Vec<u8> = (0..nb * STEPS).map(|j| ((j * 37 + i * 11) % (1 << r)) as u8).collect();
                let init: Vec<i32> = (0..nb).map(|j| ((j * 13 + i) % (1 << (l - r))) as i32).collect();
                let scales: Vec<f16> = (0..nb).map(|j| f16::from_f32(0.01 + 0.001 * ((j * 7 + i) % 29) as f32)).collect();
                w.write_matrix(n, k, &syms, &init, &scales)?;
                want.push((PackedTrellisWeight::pack_host(n, k, spec, &syms, &init, &scales)?, max_scale(&scales)));
            }
            w.finish()?;
            pack_file(&src, &dst)?;
            let t = PackedTrellisReader::open(&dst)?;
            ensure!(t.info()?.uniform() == Some(spec) && t.layers == 2);
            let entries = t.entries()?;
            ensure!(entries.len() == 4);
            let f = File::open(&dst)?;
            for (e, ((words, smax), &(n, k))) in entries.iter().zip(want.iter().zip(&shapes)) {
                ensure!((e.n, e.k) == (n, k) && e.smax == *smax && e.off % PACKED_ALIGN == 0 && e.words()? == words.len());
                let mut b = vec![0u8; 4 * words.len()];
                f.read_exact_at(&mut b, e.off)?;
                ensure!(b.chunks_exact(4).zip(words).all(|(b, w)| u32::from_le_bytes(b.try_into().unwrap()) == *w), "words differ");
            }
            let len = f.metadata()?.len();
            std::fs::OpenOptions::new().write(true).open(&dst)?.set_len(len - 1)?;
            ensure!(PackedTrellisReader::open(&dst).is_err(), "a truncated file was accepted");
        }
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// A spliced file holds each matrix of its source, byte for byte, with its format; a damaged header or length is refused.
    #[test]
    fn splice_roundtrip() -> Result<()> {
        use std::os::unix::fs::FileExt;
        let dir = std::env::temp_dir().join(format!("grout-splice-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let shapes = [(32usize, 256usize), (16, 384)];
        let file = |l: usize, r: usize, layers: usize| -> Result<PathBuf> {
            let (raw, out) = (dir.join("raw"), dir.join(format!("r{r}_{layers}.trellis")));
            let mut w = TrellisFileWriter::create(&raw, TrellisSpec::new(l, r)?, layers)?;
            for i in 0..2 * layers {
                let (n, k) = shapes[i % 2];
                let nb = n * k / BLOCK_LEN;
                let syms: Vec<u8> = (0..nb * STEPS).map(|j| ((j * 37 + i * 11 + r) % (1 << r)) as u8).collect();
                let init: Vec<i32> = (0..nb).map(|j| ((j * 13 + i) % (1 << (l - r))) as i32).collect();
                let scales: Vec<f16> = (0..nb).map(|j| f16::from_f32(0.01 * r as f32 + 0.001 * ((j * 7 + i) % 29) as f32)).collect();
                w.write_matrix(n, k, &syms, &init, &scales)?;
            }
            w.finish()?;
            pack_file(&raw, &out)?;
            Ok(out)
        };
        let (r7, r6, r5) = (file(16, 7, 4)?, file(16, 6, 4)?, file(14, 5, 4)?);
        let take = |f: &Path, sel: &str| format!("{}@{sel}", f.display()).parse::<Take>();
        let words = |e: &PackedEntry| -> Result<Vec<u8>> {
            let mut b = vec![0u8; 4 * e.words()?];
            File::open(&e.path)?.read_exact_at(&mut b, e.off)?;
            Ok(b)
        };
        let takes = [take(&r6, "gate_up:1-2")?, take(&r5, "mlp:2,3")?, take(&r7, "down:3")?];
        let want = [7, 7, 6, 7, 5, 5, 5, 7];
        let dst = dir.join("mixed.trellis");
        PackedTrellisReader::splice(&r7, &takes)?.write(&dst)?;
        let t = PackedTrellisReader::open(&dst)?;
        let info = t.info()?;
        ensure!(info.matrices.iter().map(|m| m.0.r).eq(want) && info.uniform().is_none() && t.layers == 4);
        for (i, e) in t.entries()?.iter().enumerate() {
            let src = PackedTrellisReader::open([&r5, &r6, &r7][want[i] - 5])?;
            let s = &src.entries()?[i];
            ensure!((e.n, e.k, e.smax, e.spec) == (s.n, s.k, s.smax, s.spec) && words(e)? == words(s)?, "matrix {i} differs");
        }
        ensure!(info.bytes() == t.entries()?.iter().map(|e| e.words().unwrap() * 4).sum::<usize>());
        // A spliced file is itself a source, and one of a single source has that format throughout.
        let again = dir.join("again.trellis");
        PackedTrellisReader::splice(&r6, &[take(&dst, "mlp:*")?])?.write(&again)?;
        ensure!(std::fs::read(&again)? == std::fs::read(&dst)?, "a copy of a spliced file differs");
        let one = dir.join("one.trellis");
        PackedTrellisReader::splice(&r5, &[])?.write(&one)?;
        ensure!(PackedTrellisReader::open(&one)?.info()?.uniform() == Some(TrellisSpec::new(14, 5)?));

        // Refused: other layer counts and layers, bad selections, an existing target.
        ensure!(PackedTrellisReader::splice(&r7, &[take(&file(16, 6, 2)?, "mlp:*")?]).is_err());
        ensure!(PackedTrellisReader::splice(&r7, &[take(&r6, "down:4")?]).is_err());
        ensure!(PackedTrellisReader::splice(&r7, &[])?.write(&dst).is_err());
        for bad in ["f", "f@up:1", "f@mlp", "f@mlp:", "f@mlp:3-1", "f@mlp:a", "@mlp:*"] {
            ensure!(bad.parse::<Take>().is_err(), "{bad} accepted");
        }
        // Refused: damaged copies. Header words: 2 L, 3 R, 4 layers, 5 matrices, then 4 per matrix.
        let good = std::fs::read(&dst)?;
        let bad = dir.join("bad.trellis");
        let refused = |b: &[u8]| -> Result<bool> {
            std::fs::write(&bad, b)?;
            Ok(PackedTrellisReader::open(&bad).is_err())
        };
        ensure!(!refused(&good)?);
        for len in [0, 7, 12, 24, 30, 24 + 16 * 7, good.len() - 1] {
            ensure!(refused(&good[..len])?, "{len} bytes accepted");
        }
        ensure!(refused(&[&good[..], &[0u8]].concat())?, "a longer file was accepted");
        for (word, v) in [(2, 16), (3, 7), (4, 3), (4, 0), (5, 7), (6, 48), (7, 100), (8, 0), (9, 0), (9, 16 << 16 | 5), (9, 12 << 16 | 7), (9, 6)] {
            let mut b = good.clone();
            b[4 * word..4 * word + 4].copy_from_slice(&u32::to_le_bytes(v));
            ensure!(refused(&b)?, "header word {word} = {v} accepted");
        }
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
