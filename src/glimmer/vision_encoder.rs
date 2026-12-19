//! Muse-Glimmer-1.5 vision tower on the device (Perception Encoder G/14 + adapter; owner: VISION). Semantics:
//! `REFERENCE.md` §5. Host side (pixels, row order, windows, position and rotary tables): `vision.rs`.
//!
//! ```text
//! x  = ln_pre(patches · W_patch + pos)                                   f32 stream
//! 50 x { x += proj(attn(rope(q, k), v)) ;  x += fc2(gelu(fc1(ln2 x))) }  window (32 x 32) or full attention
//! t  = ln_post(x) as [N, 4 · 1536]                                       four consecutive rows = one token
//! f  = rms_norm(proj(gelu(fc2(gelu(fc1 t)))))                            [N, 6656] f32, raster token order
//! ```
//!
//! - **Weights** stay in checkpoint form in one device arena (MXFP8 attention / fc2, NVFP4 fc1: 1.6 GiB) and are expanded
//!   to f16 per layer into a staging buffer, then multiplied with cuBLAS (f16 operands, f32 accumulation and output).
//! - **Biases of `proj` and `fc2`**: the GEMMs accumulate straight into the f32 stream (`beta = 1`), and the constant
//!   sum of all biases added so far is applied inside the next LayerNorm (`off`). No add kernels, one stream buffer.
//! - **Pixel shuffle**: upstream interleaves the four patches channel-major; the columns of the adapter's fc1 are permuted
//!   at load instead, so the concatenation of the rows is its input.
//! - **Attention** pads the head dim from 96 to 128 with zero lanes (scale stays `1 / sqrt(96)`). One kernel serves windows
//!   and full attention through a per-tile key-range table, so all windows run in one launch.
//! - **Precision**: the stream, LayerNorms, rope, softmax and GELU run in f32. f16 casts happen only at GEMM and MMA
//!   operands: LayerNorm outputs, q / k / v, attention output, GELU outputs. The final fc2 output, which exceeds the f16
//!   range, is never cast.
//! - **Memory**: activations are allocated per image and freed after it. Everything except the stream, q / k / v and the
//!   attention output is processed in chunks of [`CHUNK`] rows. [`VisionEncoder::peak_bytes`] gives the total.

use super::vision::{ImageGrid, PATCH_LEN, POS_SIDE, PreparedImage, ROPE_LANES, WindowPlan};
use crate::nemotron_decision::dequant::nvfp4_to_f16;
use crate::qwen4::{Alloc, D, dptr, nbytes};
use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::core::{bf16, f16};
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Stream, f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::Tensor;
use cutile::tile_kernel::{CompileOptions, TileKernel};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

pub const DEPTH: usize = 50;
pub const HEADS: usize = 16;
pub const VHIDDEN: usize = 1536;
pub const VHEAD_DIM: usize = 96;
pub const INTER: usize = 8960;
/// Adapter width.
pub const ADAPTER: usize = 4096;
/// Adapter input: 2 x 2 patches.
pub const MERGED: usize = 4 * VHIDDEN;
/// Text hidden size.
pub const OUT_HIDDEN: usize = 6656;
/// Rows per chunk of the GEMM intermediates.
pub const CHUNK: usize = 1024;
const HPAD: usize = 128;
const QKV: usize = 3 * VHIDDEN;
const LN_EPS: f32 = 1e-5;
const RMS_EPS: f32 = 1e-5;

/// Layers attending over the whole image.
pub fn is_full(layer: usize) -> bool {
    (layer + 1) % 4 == 0 || layer == DEPTH - 1
}

#[cutile::module]
pub mod glimmer_vision_kernels {
    use cutile::core::*;

    /// MXFP8 `[N, K]` (e4m3 codes, one exponent byte `b` per 32 columns, value `code · 2^(b − 127)`) → f16, rounded
    /// once. Grid: (N / 32, K / 128).
    #[cutile::entry(print_ir = false)]
    unsafe fn vis_mxfp8_to_f16(out: &Tensor<f16, { [-1, -1] }>, w: &Tensor<f8e4m3fn, { [-1, -1] }>, s: &Tensor<u8, { [-1, -1] }>) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c8: Tile<f8e4m3fn, { [32, 128] }> = w.partition(const_shape![32, 128]).load([pid.0, pid.1]);
        let c: Tile<f32, { [32, 128] }> = convert_tile(c8);
        let sb: Tile<u8, { [32, 4] }> = s.partition(const_shape![32, 4]).load([pid.0, pid.1]);
        let e: Tile<i32, { [32, 4] }> = exti(sb);
        let sh: Tile<i32, { [32, 4] }> = constant(23i32, const_shape![32, 4]);
        let bits: Tile<i32, { [32, 4] }> = e << sh;
        let p: Tile<f32, { [32, 4] }> = bitcast(bits);
        let p3: Tile<f32, { [32, 4, 1] }> = p.reshape(const_shape![32, 4, 1]);
        let y: Tile<f32, { [32, 4, 32] }> = c.reshape(const_shape![32, 4, 32]) * p3.broadcast(const_shape![32, 4, 32]);
        let y16: Tile<f16, { [32, 128] }> = convert_tile(y.reshape(const_shape![32, 128]));
        let mut op = unsafe { out.partition_full_mut(const_shape![32, 128]) };
        op.store(y16, [pid.0, pid.1]);
    }

    /// `out = e + Σ_t w[r, t] · table[idx[r, t]]` (four bilinear taps). Grid: (rows, 3).
    #[cutile::entry(print_ir = false)]
    unsafe fn vis_pos_add(
        out: &Tensor<f32, { [-1, -1] }>,
        e: &Tensor<f32, { [-1, -1] }>,
        table: &Tensor<f32, { [-1, -1] }>,
        idx: &Tensor<i32, { [-1, -1] }>,
        w: &Tensor<f32, { [-1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let ip = idx.partition(const_shape![1, 1]);
        let wp = w.partition(const_shape![1, 1]);
        let tp = table.partition(const_shape![1, 512]);
        let mut x: Tile<f32, { [1, 512] }> = e.partition(const_shape![1, 512]).load([pid.0, pid.1]);
        let mut pos: Tile<f32, { [1, 512] }> = constant(0.0f32, const_shape![1, 512]);
        for t in 0i32..4i32 {
            let it: Tile<i32, { [1, 1] }> = ip.load([pid.0, t]);
            let row: i32 = tile_to_scalar(it.reshape(const_shape![]));
            let wt: Tile<f32, { [1, 1] }> = wp.load([pid.0, t]);
            let v: Tile<f32, { [1, 512] }> = tp.load([row, pid.1]);
            pos = pos + v * wt.broadcast(const_shape![1, 512]);
        }
        x = x + pos;
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 512]) };
        op.store(x, [pid.0, pid.1]);
    }

    /// `1 / sqrt(var + eps)` and mean of the 1536 values in three `[BR, 512]` tiles, per row.
    fn ln_stats<const BR: i32>(
        a: Tile<f32, { [BR, 512] }>,
        b: Tile<f32, { [BR, 512] }>,
        c: Tile<f32, { [BR, 512] }>,
        eps: f32,
    ) -> (Tile<f32, { [BR, 512] }>, Tile<f32, { [BR, 512] }>) {
        let n: Tile<f32, { [BR] }> = constant(0.00065104166666666666f32, const_shape![BR]);
        let s0: Tile<f32, { [BR] }> = reduce_sum(a, 1i32);
        let s1: Tile<f32, { [BR] }> = reduce_sum(b, 1i32);
        let s2: Tile<f32, { [BR] }> = reduce_sum(c, 1i32);
        let mean1: Tile<f32, { [BR] }> = (s0 + s1 + s2) * n;
        let mean: Tile<f32, { [BR, 512] }> = mean1.reshape(const_shape![BR, 1]).broadcast(const_shape![BR, 512]);
        let da: Tile<f32, { [BR, 512] }> = a - mean;
        let db: Tile<f32, { [BR, 512] }> = b - mean;
        let dc: Tile<f32, { [BR, 512] }> = c - mean;
        let v0: Tile<f32, { [BR] }> = reduce_sum(da * da, 1i32);
        let v1: Tile<f32, { [BR] }> = reduce_sum(db * db, 1i32);
        let v2: Tile<f32, { [BR] }> = reduce_sum(dc * dc, 1i32);
        let var: Tile<f32, { [BR] }> = (v0 + v1 + v2) * n + eps.broadcast(const_shape![BR]);
        let inv1: Tile<f32, { [BR] }> = rsqrt(var, ftz::Disabled);
        let inv: Tile<f32, { [BR, 512] }> = inv1.reshape(const_shape![BR, 1]).broadcast(const_shape![BR, 512]);
        (mean, inv)
    }

    /// LayerNorm over 1536 columns of `x + off`: `(v − mean) · rsqrt(var + eps) · w + b`. Writes f16 `o16`
    /// (`F32OUT = 0`) or f32 `o32` (1); the other output is not touched. Grid: (rows / BR).
    #[cutile::entry(print_ir = false)]
    unsafe fn vis_ln1536<const BR: i32, const F32OUT: i32>(
        o16: &Tensor<f16, { [-1, -1] }>,
        o32: &Tensor<f32, { [-1, -1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        off: &Tensor<f32, { [-1] }>,
        w: &Tensor<f32, { [-1] }>,
        b: &Tensor<f32, { [-1] }>,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let xp = x.partition(const_shape![BR, 512]);
        let fp = off.partition(const_shape![512]);
        let f0: Tile<f32, { [512] }> = fp.load([0i32]);
        let f1: Tile<f32, { [512] }> = fp.load([1i32]);
        let f2: Tile<f32, { [512] }> = fp.load([2i32]);
        let r0: Tile<f32, { [BR, 512] }> = xp.load([r, 0i32]);
        let r1: Tile<f32, { [BR, 512] }> = xp.load([r, 1i32]);
        let r2: Tile<f32, { [BR, 512] }> = xp.load([r, 2i32]);
        let x0: Tile<f32, { [BR, 512] }> = r0 + f0.reshape(const_shape![1, 512]).broadcast(const_shape![BR, 512]);
        let x1: Tile<f32, { [BR, 512] }> = r1 + f1.reshape(const_shape![1, 512]).broadcast(const_shape![BR, 512]);
        let x2: Tile<f32, { [BR, 512] }> = r2 + f2.reshape(const_shape![1, 512]).broadcast(const_shape![BR, 512]);
        let (mean, inv) = ln_stats::<BR>(x0, x1, x2, eps);
        let wp = w.partition(const_shape![512]);
        let bp = b.partition(const_shape![512]);
        for c in 0i32..3i32 {
            let mut v: Tile<f32, { [BR, 512] }> = x0;
            if c == 1i32 {
                v = x1;
            }
            if c == 2i32 {
                v = x2;
            }
            let wt: Tile<f32, { [512] }> = wp.load([c]);
            let bt: Tile<f32, { [512] }> = bp.load([c]);
            let y: Tile<f32, { [BR, 512] }> = (v - mean) * inv * wt.reshape(const_shape![1, 512]).broadcast(const_shape![BR, 512])
                + bt.reshape(const_shape![1, 512]).broadcast(const_shape![BR, 512]);
            if F32OUT == 1i32 {
                let mut op = unsafe { o32.partition_full_mut(const_shape![BR, 512]) };
                op.store(y, [r, c]);
            } else {
                let y16: Tile<f16, { [BR, 512] }> = convert_tile(y);
                let mut op = unsafe { o16.partition_full_mut(const_shape![BR, 512]) };
                op.store(y16, [r, c]);
            }
        }
    }

    /// Bias, 2D rope and f16 cast of one chunk of fused projections. `qkv` `[rows, 4608]` holds q | k | v, each 16 heads
    /// of 96; `out` `[48, rows, 128]` (head + 16 s) gets lanes 0..96. One CTA handles lanes `16 t ..` and `48 + 16 t ..`
    /// of one head, the two members of the rotary pairs. Grid: (rows / 64, 48, 3).
    #[cutile::entry(print_ir = false)]
    unsafe fn vis_qkv_rope(
        out: &Tensor<f16, { [-1, -1, -1] }>,
        qkv: &Tensor<f32, { [-1, -1] }>,
        bias: &Tensor<f32, { [-1] }>,
        cos: &Tensor<f32, { [-1, -1] }>,
        sin: &Tensor<f32, { [-1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let rb: i32 = pid.0;
        let h: i32 = pid.1;
        let t: i32 = pid.2;
        let c1: i32 = h * 6i32 + t;
        let c2: i32 = c1 + 3i32;
        let xp = qkv.partition(const_shape![64, 16]);
        let bp = bias.partition(const_shape![16]);
        let b1: Tile<f32, { [16] }> = bp.load([c1]);
        let b2: Tile<f32, { [16] }> = bp.load([c2]);
        let r1: Tile<f32, { [64, 16] }> = xp.load([rb, c1]);
        let r2: Tile<f32, { [64, 16] }> = xp.load([rb, c2]);
        let x1: Tile<f32, { [64, 16] }> = r1 + b1.reshape(const_shape![1, 16]).broadcast(const_shape![64, 16]);
        let x2: Tile<f32, { [64, 16] }> = r2 + b2.reshape(const_shape![1, 16]).broadcast(const_shape![64, 16]);
        let mut y1: Tile<f32, { [64, 16] }> = x1;
        let mut y2: Tile<f32, { [64, 16] }> = x2;
        if h < 32i32 {
            let c: Tile<f32, { [64, 16] }> = cos.partition(const_shape![64, 16]).load([rb, t]);
            let s: Tile<f32, { [64, 16] }> = sin.partition(const_shape![64, 16]).load([rb, t]);
            y1 = x1 * c - x2 * s;
            y2 = x2 * c + x1 * s;
        }
        let z1: Tile<f16, { [64, 16] }> = convert_tile(y1);
        let z2: Tile<f16, { [64, 16] }> = convert_tile(y2);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 64, 16]) };
        op.store(z1.reshape(const_shape![1, 64, 16]), [h, rb, t]);
        op.store(z2.reshape(const_shape![1, 64, 16]), [h, rb, t + 3i32]);
    }

    /// Non-causal attention of 64 query rows of one head over the key range of their window. `qkv` `[48, rows, 128]`
    /// (lanes 96.. zero), `win` `[tiles, 3]` = first key tile, end key tile, end key row; `out` `[rows, 1536]`.
    /// The softmax is `fmha_prefill_causal_mapped`'s. Grid: (rows / 64, 16).
    #[cutile::entry(print_ir = false,
                       optimization_hints = (
                         sm_100 = (occupancy=2, max_divisibility=16,),
                         sm_120 = (occupancy=2, max_divisibility=16,),
                       ))]
    unsafe fn vis_attn<const LATENCY: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        qkv: &Tensor<f16, { [-1, -1, 128] }>,
        win: &Tensor<i32, { [-1, -1] }>,
        qk_scale: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let qt: i32 = pid.0;
        let h: i32 = pid.1;
        let wp = win.partition(const_shape![1, 1]);
        let w0: Tile<i32, { [1, 1] }> = wp.load([qt, 0i32]);
        let w1: Tile<i32, { [1, 1] }> = wp.load([qt, 1i32]);
        let w2: Tile<i32, { [1, 1] }> = wp.load([qt, 2i32]);
        let j0: i32 = tile_to_scalar(w0.reshape(const_shape![]));
        let j1: i32 = tile_to_scalar(w1.reshape(const_shape![]));
        let kend: i32 = tile_to_scalar(w2.reshape(const_shape![]));

        let two: Tile<f32, { [] }> = constant(2.0f32, const_shape![]);
        let log2: f32 = tile_to_scalar(log(two));
        let sl: f32 = qk_scale / log2;
        let scale: Tile<f32, { [64, 64] }> = sl.broadcast(const_shape![64, 64]);
        let scale_col: Tile<f32, { [64, 1] }> = sl.broadcast(const_shape![64, 1]);
        let lane1: Tile<i32, { [64] }> = iota(const_shape![64]);
        let lane: Tile<i32, { [64, 64] }> = lane1.reshape(const_shape![1, 64]).broadcast(const_shape![64, 64]);
        let kend_t: Tile<i32, { [64, 64] }> = kend.broadcast(const_shape![64, 64]);
        let neg: Tile<f32, { [64, 64] }> = constant(-1.0e30f32, const_shape![64, 64]);
        let perm: Array<{ [1, 0] }> = Array::<{ [1, 0] }> { dims: &[1i32, 0i32] };

        let part = qkv.partition(const_shape![1, 64, 128]);
        let tq3: Tile<f16, { [1, 64, 128] }> = part.load([h, qt, 0i32]);
        let tq: Tile<f16, { [64, 128] }> = tq3.reshape(const_shape![64, 128]);
        let mut m_i: Tile<f32, { [64, 1] }> = constant(-1.0e30f32, const_shape![64, 1]);
        let mut l_i: Tile<f32, { [64, 1] }> = constant(0.0f32, const_shape![64, 1]);
        let mut acc: Tile<f32, { [64, 128] }> = constant(0.0f32, const_shape![64, 128]);
        for j in j0..j1 {
            let k3: Tile<f16, { [1, 64, 128] }> = part.load_pipelined::<LATENCY>([h + 16i32, j, 0i32]);
            let k2: Tile<f16, { [64, 128] }> = k3.reshape(const_shape![64, 128]);
            let kt: Tile<f16, { [128, 64] }> = permute(k2, perm);
            let mut qk: Tile<f32, { [64, 64] }> = constant(0.0f32, const_shape![64, 64]);
            qk = mma(tq, kt, qk);
            if (j + 1i32) * 64i32 > kend {
                let pos: Tile<i32, { [64, 64] }> = broadcast_scalar(j * 64i32, const_shape![64, 64]) + lane;
                let live: Tile<bool, { [64, 64] }> = lt_tile(pos, kend_t);
                qk = select(live, qk, neg);
            }
            let mx: Tile<f32, { [64] }> = reduce_max(qk, 1i32);
            let mx_col: Tile<f32, { [64, 1] }> = mx.reshape(const_shape![64, 1]);
            let m_ij: Tile<f32, { [64, 1] }> = max_tile(m_i, mx_col * scale_col);
            let e: Tile<f32, { [64, 64] }> = qk * scale - m_ij.broadcast(const_shape![64, 64]);
            let p: Tile<f32, { [64, 64] }> = exp2(e, ftz::Disabled);
            let ls: Tile<f32, { [64] }> = reduce_sum(p, 1i32);
            let alpha: Tile<f32, { [64, 1] }> = exp2(m_i - m_ij, ftz::Disabled);
            l_i = l_i * alpha + ls.reshape(const_shape![64, 1]);
            acc = acc * alpha.broadcast(const_shape![64, 128]);
            let v3: Tile<f16, { [1, 64, 128] }> = part.load_pipelined::<LATENCY>([h + 32i32, j, 0i32]);
            let v2: Tile<f16, { [64, 128] }> = v3.reshape(const_shape![64, 128]);
            let p16: Tile<f16, { [64, 64] }> = convert_tile(p);
            acc = mma(p16, v2, acc);
            m_i = m_ij;
        }
        let y: Tile<f32, { [64, 128] }> = true_div(acc, l_i.broadcast(const_shape![64, 128]));
        let y16: Tile<f16, { [64, 128] }> = convert_tile(y);
        let z: Tile<i32, { [] }> = scalar_to_tile(0i32);
        let a0: Tile<f16, { [64, 32] }> = extract(y16, [z, scalar_to_tile(0i32)]);
        let a1: Tile<f16, { [64, 32] }> = extract(y16, [z, scalar_to_tile(1i32)]);
        let a2: Tile<f16, { [64, 32] }> = extract(y16, [z, scalar_to_tile(2i32)]);
        let mut op = unsafe { out.partition_full_mut(const_shape![64, 32]) };
        op.store(a0, [qt, h * 3i32]);
        op.store(a1, [qt, h * 3i32 + 1i32]);
        op.store(a2, [qt, h * 3i32 + 2i32]);
    }

    /// `out = gelu(x + b)` (exact GELU, f16 out; `HASB = 0`: no bias). Grid: (rows / 8, cols / 256).
    #[cutile::entry(print_ir = false)]
    unsafe fn vis_gelu<const HASB: i32>(out: &Tensor<f16, { [-1, -1] }>, x: &Tensor<f32, { [-1, -1] }>, b: &Tensor<f32, { [-1] }>) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let mut v: Tile<f32, { [8, 256] }> = x.partition(const_shape![8, 256]).load([pid.0, pid.1]);
        if HASB == 1i32 {
            let bt: Tile<f32, { [256] }> = b.partition(const_shape![256]).load([pid.1]);
            v = v + bt.reshape(const_shape![1, 256]).broadcast(const_shape![8, 256]);
        }
        let one: Tile<f32, { [8, 256] }> = constant(1.0f32, const_shape![8, 256]);
        let half: Tile<f32, { [8, 256] }> = constant(0.5f32, const_shape![8, 256]);
        let zero: Tile<f32, { [8, 256] }> = constant(0.0f32, const_shape![8, 256]);
        // erf by Abramowitz-Stegun 7.1.26 (|err| <= 1.5e-7), as `qwen4_vision_kernels::vis_bias_act`.
        let u: Tile<f32, { [8, 256] }> = v * constant(0.7071067811865475f32, const_shape![8, 256]);
        let neg: Tile<bool, { [8, 256] }> = lt_tile(u, zero);
        let ax: Tile<f32, { [8, 256] }> = select(neg, zero - u, u);
        let t: Tile<f32, { [8, 256] }> = true_div(one, one + constant(0.3275911f32, const_shape![8, 256]) * ax);
        let poly: Tile<f32, { [8, 256] }> = t
            * (constant(0.254829592f32, const_shape![8, 256])
                + t * (constant(-0.284496736f32, const_shape![8, 256])
                    + t * (constant(1.421413741f32, const_shape![8, 256])
                        + t * (constant(-1.453152027f32, const_shape![8, 256]) + t * constant(1.061405429f32, const_shape![8, 256])))));
        let erf_ax: Tile<f32, { [8, 256] }> = one - poly * exp(zero - ax * ax);
        let erf_u: Tile<f32, { [8, 256] }> = select(neg, zero - erf_ax, erf_ax);
        let y: Tile<f32, { [8, 256] }> = half * v * (one + erf_u);
        let y16: Tile<f16, { [8, 256] }> = convert_tile(y);
        let mut op = unsafe { out.partition_full_mut(const_shape![8, 256]) };
        op.store(y16, [pid.0, pid.1]);
    }

    /// `out[dst[r]] = x[r] · rsqrt(mean(x[r]²) + eps)` over 6656 columns. Grid: (rows).
    #[cutile::entry(print_ir = false)]
    unsafe fn vis_rms_scatter(out: &Tensor<f32, { [-1, -1] }>, x: &Tensor<f32, { [-1, -1] }>, dst: &Tensor<i32, { [-1] }>, eps: f32) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let xp = x.partition(const_shape![1, 512]);
        let mut ss: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for c in 0i32..13i32 {
            let v: Tile<f32, { [1, 512] }> = xp.load([pid.0, c]);
            let s: Tile<f32, { [1] }> = reduce_sum(v * v, 1i32);
            ss = ss + s;
        }
        let ms: Tile<f32, { [1] }> = ss * constant(0.00015024038461538462f32, const_shape![1]) + eps.broadcast(const_shape![1]);
        let inv: Tile<f32, { [1] }> = rsqrt(ms, ftz::Disabled);
        let inv2: Tile<f32, { [1, 512] }> = inv.reshape(const_shape![1, 1]).broadcast(const_shape![1, 512]);
        let dt: Tile<i32, { [1] }> = dst.partition(const_shape![1]).load([pid.0]);
        let d: i32 = tile_to_scalar(dt.reshape(const_shape![]));
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 512]) };
        for c in 0i32..13i32 {
            let v: Tile<f32, { [1, 512] }> = xp.load([pid.0, c]);
            op.store(v * inv2, [d, c]);
        }
    }
}

use glimmer_vision_kernels::{vis_attn, vis_gelu, vis_ln1536, vis_mxfp8_to_f16, vis_pos_add, vis_qkv_rope, vis_rms_scatter};

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("glimmer vision kernel `{name}` failed: {e:?}")
}

// ---- Weights -------------------------------------------------------------

/// A weight's place in the arena (byte offset).
type Off = usize;

/// MXFP8 `[n, k]`: codes `[n, k]`, exponents `[n, k / 32]`.
struct Mx {
    w: Off,
    s: Off,
    n: usize,
    k: usize,
}

struct Block {
    ln1: [Off; 3],
    /// Fused q | k | v, `[4608, 1536]`.
    qkv: Mx,
    qkv_b: Off,
    proj: Mx,
    ln2: [Off; 3],
    /// NVFP4 `[8960, 1536]`: codes, block scales, `weight_scale_2`.
    fc1_w: Off,
    fc1_s: Off,
    fc1_g: f32,
    fc1_b: Off,
    fc2: Mx,
    /// Host copy for [`VisionDump::max_abs`] (the device uses the running offset).
    fc2_b: Vec<f32>,
}

enum Src<'a> {
    Bytes(&'a [u8]),
    Own(Vec<u8>),
}

/// Collects the arena layout, then allocates and copies once.
#[derive(Default)]
struct Plan<'a> {
    items: Vec<(Off, Src<'a>)>,
    next: usize,
}

impl<'a> Plan<'a> {
    fn push(&mut self, s: Src<'a>) -> Off {
        let off = self.next.next_multiple_of(256);
        self.next = off + match &s {
            Src::Bytes(b) => b.len(),
            Src::Own(v) => v.len(),
        };
        self.items.push((off, s));
        off
    }

    /// Consecutive byte ranges as one tensor.
    fn concat(&mut self, parts: &[&'a [u8]]) -> Off {
        let off = self.push(Src::Bytes(parts[0]));
        for p in &parts[1..] {
            let o = self.next;
            self.next += p.len();
            self.items.push((o, Src::Bytes(p)));
        }
        off
    }

    fn f32s(&mut self, v: &[f32]) -> Off {
        self.push(Src::Own(v.iter().flat_map(|x| x.to_le_bytes()).collect()))
    }

    fn f16s(&mut self, name: &str, v: impl Iterator<Item = f32>) -> Result<Off> {
        let mut out = Vec::new();
        for x in v {
            ensure!(x.abs() < 65504.0, "vision weight `{name}` exceeds the f16 range ({x})");
            out.extend(f16::from_f32(x).to_le_bytes());
        }
        Ok(self.push(Src::Own(out)))
    }
}

struct Views<'a> {
    map: HashMap<String, TensorView<'a>>,
}

impl<'a> Views<'a> {
    fn raw(&self, name: &str, shape: &[usize], dtypes: &[Dtype]) -> Result<&'a [u8]> {
        let v = self.map.get(name).with_context(|| format!("vision weight `{name}` missing"))?;
        ensure!(v.shape() == shape, "vision weight `{name}`: shape {:?}, expected {shape:?}", v.shape());
        ensure!(dtypes.contains(&v.dtype()), "vision weight `{name}`: dtype {:?}, expected {dtypes:?}", v.dtype());
        // SAFETY-free lifetime copy: `TensorView::data` borrows the mmap for 'a.
        let d: &'a [u8] = v.data();
        Ok(d)
    }

    fn f32s(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let d = self.raw(name, shape, &[Dtype::BF16, Dtype::F32])?;
        Ok(if d.len() == 2 * shape.iter().product::<usize>() {
            d.chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect()
        } else {
            d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
        })
    }

    fn mx(&self, plan: &mut Plan<'a>, mods: &[String], n: usize, k: usize) -> Result<Mx> {
        let w = mods.iter().map(|m| self.raw(&format!("{m}.weight"), &[n, k], &[Dtype::F8_E4M3])).collect::<Result<Vec<_>>>()?;
        let s = mods
            .iter()
            .map(|m| self.raw(&format!("{m}.weight_scale_inv"), &[n, k / 32], &[Dtype::U8]))
            .collect::<Result<Vec<_>>>()?;
        for (m, s) in mods.iter().zip(&s) {
            // 0 and 255 are the non-finite / subnormal patterns of the f32 exponent the kernel builds.
            ensure!(s.iter().all(|&b| b != 0 && b != 255), "vision weight `{m}`: exponent byte out of range");
        }
        Ok(Mx { w: plan.concat(&w), s: plan.concat(&s), n: n * mods.len(), k })
    }
}

struct Weights {
    /// One allocation for everything.
    arena: D<u8>,
    /// f16 `[1536, 588]`: temporal axis folded, `256 / 255` folded.
    patch: Off,
    /// What rounding `patch` to f16 lost.
    patch_lo: Off,
    pos: Off,
    ln_pre: [Off; 3],
    blocks: Vec<Block>,
    ln_post: [Off; 3],
    /// f16 `[4096, 6144]`, columns permuted from channel-major to patch-major.
    ad1: Off,
    ad2: Off,
    out: Off,
}

const V: &str = "model.vision_tower";

fn load_weights(model_dir: &Path, stream: &Arc<Stream>) -> Result<Weights> {
    let index_path = model_dir.join("model.safetensors.index.json");
    let index: crate::config::SafetensorsIndex = serde_json::from_str(
        &std::fs::read_to_string(&index_path).with_context(|| format!("failed to read {}", index_path.display()))?,
    )
    .with_context(|| format!("failed to parse {}", index_path.display()))?;
    let mut files: Vec<String> =
        index.weight_map.iter().filter(|(k, _)| k.starts_with("model.vision_")).map(|(_, v)| v.clone()).collect();
    files.sort();
    files.dedup();
    ensure!(!files.is_empty(), "checkpoint has no vision tower (model.vision_*): image input is unavailable");
    let maps: Vec<Mmap> = files
        .iter()
        .map(|n| {
            let p = model_dir.join(n);
            let f = std::fs::File::open(&p).with_context(|| format!("failed to open {}", p.display()))?;
            // SAFETY: checkpoint files are not modified while mapped.
            unsafe { Mmap::map(&f) }.with_context(|| format!("failed to mmap {}", p.display()))
        })
        .collect::<Result<_>>()?;
    let mut map = HashMap::new();
    for (m, n) in maps.iter().zip(&files) {
        let st = SafeTensors::deserialize(m).with_context(|| format!("failed to parse {n}"))?;
        map.extend(st.tensors().into_iter().filter(|(k, _)| k.starts_with("model.vision_")));
    }
    let vw = Views { map };
    let mut plan = Plan::default();

    // Patch embedding: the two identical frames fold into summed columns; pixels are `(2 v - 255) / 256`.
    let pw = vw.f32s(&format!("{V}.patch_embedder.patch_embedding.weight"), &[VHIDDEN, 2 * PATCH_LEN])?;
    // The folded weight is no longer exact in f16, and an error here passes through all blocks: the remainder is a
    // second f16 weight.
    let folded = || pw.chunks_exact(2 * PATCH_LEN).flat_map(|r| (0..PATCH_LEN).map(|j| (r[j] + r[PATCH_LEN + j]) * (256.0 / 255.0)));
    let patch = plan.f16s("patch_embedding", folded())?;
    let patch_lo = plan.f16s("patch_embedding", folded().map(|x| x - f16::from_f32(x).to_f32()))?;
    let pos = plan.f32s(&vw.f32s(&format!("{V}.patch_embedder.position_embedding_table.weight"), &[POS_SIDE * POS_SIDE, VHIDDEN])?);

    // Sum of the proj / fc2 biases not yet in the stream.
    let mut off = vec![0f32; VHIDDEN];
    let ln = |plan: &mut Plan, name: &str, off: &[f32]| -> Result<[Off; 3]> {
        Ok([
            plan.f32s(off),
            plan.f32s(&vw.f32s(&format!("{name}.weight"), &[VHIDDEN])?),
            plan.f32s(&vw.f32s(&format!("{name}.bias"), &[VHIDDEN])?),
        ])
    };
    let ln_pre = ln(&mut plan, &format!("{V}.ln_pre"), &off)?;
    let mut blocks = Vec::with_capacity(DEPTH);
    for l in 0..DEPTH {
        let p = format!("{V}.layers.{l}");
        let mods: Vec<String> = ["q", "k", "v"].iter().map(|x| format!("{p}.attn.{x}_proj")).collect();
        let ln1 = ln(&mut plan, &format!("{p}.norm1"), &off)?;
        let qkv = vw.mx(&mut plan, &mods, VHIDDEN, VHIDDEN)?;
        let mut qb = Vec::with_capacity(QKV);
        for m in &mods {
            qb.extend(vw.f32s(&format!("{m}.bias"), &[VHIDDEN])?);
        }
        let qkv_b = plan.f32s(&qb);
        let proj = vw.mx(&mut plan, &[format!("{p}.attn.proj")], VHIDDEN, VHIDDEN)?;
        for (o, b) in off.iter_mut().zip(vw.f32s(&format!("{p}.attn.proj.bias"), &[VHIDDEN])?) {
            *o += b;
        }
        let ln2 = ln(&mut plan, &format!("{p}.norm2"), &off)?;
        let f1 = format!("{p}.mlp.fc1");
        let fc1_w = plan.push(Src::Bytes(vw.raw(&format!("{f1}.weight"), &[INTER, VHIDDEN / 2], &[Dtype::U8])?));
        let fc1_s = plan.push(Src::Bytes(vw.raw(&format!("{f1}.weight_scale"), &[INTER, VHIDDEN / 16], &[Dtype::F8_E4M3])?));
        let fc1_g = vw.f32s(&format!("{f1}.weight_scale_2"), &[1]).or_else(|_| vw.f32s(&format!("{f1}.weight_scale_2"), &[]))?[0];
        let fc1_b = plan.f32s(&vw.f32s(&format!("{f1}.bias"), &[INTER])?);
        let fc2 = vw.mx(&mut plan, &[format!("{p}.mlp.fc2")], VHIDDEN, INTER)?;
        let fc2_b = vw.f32s(&format!("{p}.mlp.fc2.bias"), &[VHIDDEN])?;
        for (o, b) in off.iter_mut().zip(&fc2_b) {
            *o += b;
        }
        blocks.push(Block { ln1, qkv, qkv_b, proj, ln2, fc1_w, fc1_s, fc1_g, fc1_b, fc2, fc2_b });
    }
    let ln_post = ln(&mut plan, &format!("{V}.ln_post"), &off)?;
    let a1 = vw.f32s("model.vision_adapter.fc1.weight", &[ADAPTER, MERGED])?;
    let ad1 = plan.f16s(
        "vision_adapter.fc1",
        a1.chunks_exact(MERGED).flat_map(|r| (0..4).flat_map(move |j| (0..VHIDDEN).map(move |d| r[d * 4 + j]))),
    )?;
    let ad2 = plan.f16s("vision_adapter.fc2", vw.f32s("model.vision_adapter.fc2.weight", &[ADAPTER, ADAPTER])?.into_iter())?;
    let out = plan.f16s("vision_projection", vw.f32s("model.vision_projection.weight", &[OUT_HIDDEN, ADAPTER])?.into_iter())?;

    let arena = Alloc::new(stream).zeros::<u8>(&[plan.next.next_multiple_of(256)])?;
    for (o, s) in &plan.items {
        let b: &[u8] = match s {
            Src::Bytes(b) => b,
            Src::Own(v) => v,
        };
        // SAFETY: inside the arena; the sources outlive the synchronize below.
        unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&arena) + *o as u64, b.as_ptr(), b.len(), stream) }
            .map_err(|e| anyhow!("vision weight upload failed: {e:?}"))?;
    }
    stream.synchronize().map_err(|e| anyhow!("vision weight upload sync failed: {e:?}"))?;
    Ok(Weights { arena, patch, patch_lo, pos, ln_pre, blocks, ln_post, ad1, ad2, out })
}

// ---- Activations ---------------------------------------------------------

/// Device buffers of one encode, for `p` padded patch rows.
struct Scratch {
    patches: D<f16>,
    cos: D<f32>,
    sin: D<f32>,
    tap_idx: D<i32>,
    tap_w: D<f32>,
    window: D<i32>,
    full: D<i32>,
    token_dst: D<i32>,
    /// f32 stream `[p, 1536]`.
    x: D<f32>,
    /// `[48, p, 128]`: q, k, v heads.
    qkv: D<f16>,
    /// `[p, 1536]` attention output.
    att: D<f16>,
    /// LayerNorm output of one chunk.
    y: D<f16>,
    /// GEMM output of one chunk.
    h32: D<f32>,
    /// GELU output of one chunk.
    h16: D<f16>,
    /// Expanded weights of one half layer.
    wdq: D<f16>,
}

const WDQ_ELEMS: usize = 2 * INTER * VHIDDEN;

impl Scratch {
    fn new(stream: &Arc<Stream>, p: usize) -> Result<Self> {
        let c = CHUNK.min(p);
        let t = p / 64;
        let mut a = Alloc::new(stream);
        let s = Self {
            patches: a.zeros(&[p * PATCH_LEN])?,
            cos: a.zeros(&[p * ROPE_LANES])?,
            sin: a.zeros(&[p * ROPE_LANES])?,
            tap_idx: a.zeros(&[p * 4])?,
            tap_w: a.zeros(&[p * 4])?,
            window: a.zeros(&[t * 3])?,
            full: a.zeros(&[t * 3])?,
            token_dst: a.zeros(&[p / 4])?,
            x: a.zeros(&[p * VHIDDEN])?,
            qkv: a.zeros(&[3 * HEADS * p * HPAD])?,
            att: a.zeros(&[p * VHIDDEN])?,
            y: a.zeros(&[c * VHIDDEN])?,
            h32: a.zeros(&[c * INTER])?,
            h16: a.zeros(&[c * INTER])?,
            wdq: a.zeros(&[WDQ_ELEMS])?,
        };
        debug_assert_eq!(a.bytes, scratch_bytes(p));
        Ok(s)
    }
}

fn scratch_bytes(p: usize) -> usize {
    let c = CHUNK.min(p);
    nbytes::<f16>(p * PATCH_LEN + 3 * HEADS * p * HPAD + p * VHIDDEN + c * VHIDDEN + c * INTER + WDQ_ELEMS)
        + nbytes::<f32>(2 * p * ROPE_LANES + 2 * p * 4 + 2 * (p / 64) * 3 + p / 4 + p * VHIDDEN + c * INTER)
}

/// A contiguous `shape` view at device address `ptr`.
///
/// SAFETY: the memory must be live and large enough while the view is used.
unsafe fn at<T: cutile::DType>(like: &Tensor<impl cutile::DType>, ptr: u64, shape: &[usize]) -> Tensor<T> {
    let mut strides = vec![1i32; shape.len()];
    for i in (0..shape.len() - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1] as i32;
    }
    unsafe { Tensor::borrow_raw_parts(ptr, like.context().clone(), shape.iter().map(|&d| d as i32).collect(), strides) }
}

/// Host copies of intermediate results in upstream's order (reference gates).
pub struct VisionDump {
    /// Stream after ln_pre, then after each block, then ln_post: `[patches, 1536]`, raster order.
    pub stages: Vec<Vec<f32>>,
    /// `(what, layer, max |x|)` at every f16 cast (infinite if one overflowed), plus `fc2 f32` = the fc2 output, which is
    /// never cast. Layers `DEPTH ..` are the adapter's.
    pub max_abs: Vec<(&'static str, usize, f32)>,
}

/// The vision tower's weights. Activations live only during an encode.
pub struct VisionEncoder {
    stream: Arc<Stream>,
    w: Weights,
}

impl VisionEncoder {
    /// Loads the tower. Meant to be called on the first image and kept, as the server does (it never unloads the tower).
    ///
    /// Dropping it returns all device memory, but **not at once**: cuda-core frees on its retirement thread and offers no way
    /// to wait for it. A reading of free memory, or a large allocation, right after the drop may still find the 1.7 GB taken.
    /// Code that starts to unload the tower has to poll the free memory until `WEIGHT_BYTES` are back.
    pub fn load(model_dir: &Path, stream: &Arc<Stream>) -> Result<Self> {
        Ok(Self { stream: stream.clone(), w: load_weights(model_dir, stream)? })
    }

    /// Device bytes of the weights.
    pub fn resident_bytes(&self) -> usize {
        self.w.arena.shape()[0] as usize
    }

    /// Device bytes of the weights, known without loading them.
    pub const WEIGHT_BYTES: usize = 1_736_218_624;

    /// Transient device bytes while encoding one image (on top of the weights and of the output rows).
    pub fn peak_bytes(grid: &ImageGrid) -> usize {
        scratch_bytes(grid.padded_patches())
    }

    /// All device bytes an `encode_all` of these images needs, weights included (0 without images): what to leave free
    /// when sizing the engine (`EngineOptions::reserve`).
    pub fn total_bytes(grids: &[ImageGrid]) -> usize {
        let Some(peak) = grids.iter().map(Self::peak_bytes).max() else { return 0 };
        Self::WEIGHT_BYTES + peak + grids.iter().map(|g| nbytes::<f32>(g.tokens() * OUT_HIDDEN)).sum::<usize>()
    }

    /// The embeddings of all `images`, concatenated in order: f32 `[Σ tokens, 6656]` on the device, each image in raster
    /// token order, after `perception_emb_norm` (the rows that replace the `<|patch|>` embeddings).
    pub fn encode_all(&self, images: &[PreparedImage]) -> Result<Tensor<f32>> {
        let total: usize = images.iter().map(|i| i.grid.tokens()).sum();
        ensure!(total > 0, "no images to encode");
        let out = cutile::api::zeros::<f32>(&[total, OUT_HIDDEN])
            .sync_on(&self.stream)
            .map_err(|e| anyhow!("vision output of {total} tokens failed to allocate: {e:?}"))?;
        let mut at_row = 0;
        for i in images {
            self.run(i, dptr(&out) + nbytes::<f32>(at_row * OUT_HIDDEN) as u64, None)?;
            at_row += i.grid.tokens();
        }
        Ok(out)
    }

    /// [`VisionEncoder::encode_all`] of one image, on the host.
    pub fn encode(&self, img: &PreparedImage) -> Result<Vec<f32>> {
        let out = self.encode_all(std::slice::from_ref(img))?;
        self.read(dptr(&out), img.grid.tokens() * OUT_HIDDEN)
    }

    /// Host copy of a device tensor of this stream.
    pub fn to_host(&self, t: &Tensor<f32>) -> Result<Vec<f32>> {
        self.read(dptr(t), t.shape().iter().map(|&d| d as usize).product())
    }

    /// `encode` plus every stage (reference gates; slow).
    pub fn encode_dump(&self, img: &PreparedImage) -> Result<(Vec<f32>, VisionDump)> {
        let mut d = VisionDump { stages: vec![], max_abs: vec![] };
        let out = Alloc::new(&self.stream).zeros::<f32>(&[img.grid.tokens(), OUT_HIDDEN])?;
        self.run(img, dptr(&out), Some(&mut d))?;
        Ok((self.read(dptr(&out), img.grid.tokens() * OUT_HIDDEN)?, d))
    }

    fn read<T: cutile::DType + Default + Clone>(&self, ptr: u64, n: usize) -> Result<Vec<T>> {
        let mut out = vec![T::default(); n];
        self.stream.synchronize().map_err(|e| anyhow!("vision sync failed: {e:?}"))?;
        // SAFETY: `ptr` holds at least n values; the copy is awaited.
        unsafe { cutile::cuda_core::memcpy_dtoh_async(out.as_mut_ptr(), ptr, n, &self.stream) }
            .map_err(|e| anyhow!("vision D2H failed: {e:?}"))?;
        self.stream.synchronize().map_err(|e| anyhow!("vision sync failed: {e:?}"))?;
        Ok(out)
    }

    fn max16(&self, ptr: u64, n: usize) -> Result<f32> {
        Ok(self.read::<f16>(ptr, n)?.iter().fold(0f32, |m, v| if v.is_finite() { m.max(v.to_f32().abs()) } else { f32::INFINITY }))
    }

    fn run(&self, img: &PreparedImage, out_ptr: u64, mut dump: Option<&mut VisionDump>) -> Result<()> {
        let g = img.grid;
        let (live, p, n) = (g.patches(), g.padded_patches(), g.tokens());
        ensure!(img.patches.len() == p * PATCH_LEN, "image patches {} != {}", img.patches.len(), p * PATCH_LEN);
        let (s, w) = (&self.stream, &self.w);
        let plan = WindowPlan::new(&g);
        let sc = Scratch::new(s, p)?;
        fn up<T: cutile::DType>(s: &Arc<Stream>, t: &Tensor<T>, host: &[T]) -> Result<()> {
            ensure!(host.len() == t.shape()[0] as usize, "vision upload of {} into {}", host.len(), t.shape()[0]);
            // SAFETY: equal lengths; the host data outlives the synchronize below.
            unsafe { cutile::cuda_core::memcpy_htod_async(dptr(t), host.as_ptr(), host.len(), s) }
                .map_err(|e| anyhow!("vision H2D failed: {e:?}"))
        }
        up(s, &sc.patches, &img.patches)?;
        up(s, &sc.cos, &plan.cos)?;
        up(s, &sc.sin, &plan.sin)?;
        up(s, &sc.tap_idx, &plan.tap_idx)?;
        up(s, &sc.tap_w, &plan.tap_w)?;
        up(s, &sc.window, &plan.window)?;
        up(s, &sc.full, &plan.full)?;
        up(s, &sc.token_dst, &plan.token_dst)?;
        s.synchronize().map_err(|e| anyhow!("vision upload sync failed: {e:?}"))?;

        // A fresh context per encode (long-lived ones accumulate leases).
        let ctx = ExecutionContext::new(s.clone());
        let ar = &*w.arena;
        let base = dptr(ar);
        let wp = |o: Off| base + o as u64;
        // SAFETY (all views below): inside the arena / scratch, which outlive the synchronize at the end of `run`; every
        // row count is a multiple of 64 (16 tokens), so shapes do not multiply JIT variants.
        let wf = |o: Off, n: usize| unsafe { at::<f32>(ar, wp(o), &[n]) };
        let x_at = |r0: usize, rows: usize| unsafe { at::<f32>(ar, dptr(&sc.x) + nbytes::<f32>(r0 * VHIDDEN) as u64, &[rows, VHIDDEN]) };
        let f32s = |ptr: u64, r: usize, c: usize| unsafe { at::<f32>(ar, ptr, &[r, c]) };
        let f16s = |ptr: u64, r: usize, c: usize| unsafe { at::<f16>(ar, ptr, &[r, c]) };
        let (y, h32, h16) = (dptr(&sc.y), dptr(&sc.h32), dptr(&sc.h16));
        let gemm = |a: u64, b: u64, c: u64, m: usize, rows: usize, k: usize, acc: bool| unsafe {
            crate::cublas::gemm_f16_f32out_beta_raw(&ctx, a, b, c, m, rows, k, k, m, acc)
        };
        let norm = |off: &[Off; 3], src: &Tensor<f32>, o16: u64, o32: Option<u64>, rows: usize| -> Result<()> {
            let (t16, t32) = (f16s(o16, rows, VHIDDEN), f32s(o32.unwrap_or(h32), rows, VHIDDEN));
            let [a, b, c] = off.map(|o| wf(o, VHIDDEN));
            unsafe {
                vis_ln1536(&t16, &t32, src, &a, &b, &c, LN_EPS)
                    .generics(vec!["4".into(), (o32.is_some() as i32).to_string()])
                    .grid((rows as u32 / 4, 1, 1))
                    .execute(&ctx)
            }
            .map(|_| ())
            .map_err(kerr("vis_ln1536"))
        };
        let mx = |m: &Mx, dst: u64| -> Result<()> {
            let (cw, cs) = unsafe { (at::<f8e4m3fn>(ar, wp(m.w), &[m.n, m.k]), at::<u8>(ar, wp(m.s), &[m.n, m.k / 32])) };
            let dq = f16s(dst, m.n, m.k);
            unsafe { vis_mxfp8_to_f16(&dq, &cw, &cs).grid(((m.n / 32) as u32, (m.k / 128) as u32, 1)).execute(&ctx) }
                .map(|_| ())
                .map_err(kerr("vis_mxfp8_to_f16"))
        };
        let gelu = |src: u64, bias: Option<Off>, rows: usize, cols: usize| -> Result<()> {
            let b = wf(bias.unwrap_or(w.ln_pre[0]), if bias.is_some() { cols } else { VHIDDEN });
            let (o, x) = (f16s(h16, rows, cols), f32s(src, rows, cols));
            unsafe {
                vis_gelu(&o, &x, &b)
                    .generics(vec![(bias.is_some() as i32).to_string()])
                    .grid((rows as u32 / 8, cols as u32 / 256, 1))
                    .execute(&ctx)
            }
            .map(|_| ())
            .map_err(kerr("vis_gelu"))
        };
        let chunks = || (0..p).step_by(CHUNK).map(|r0| (r0, CHUNK.min(p - r0)));
        let wdq = dptr(&sc.wdq);
        let wdq2 = wdq + nbytes::<f16>(INTER * VHIDDEN) as u64;

        // Patch embedding + position + ln_pre.
        for (r0, rows) in chunks() {
            let src = dptr(&sc.patches) + nbytes::<f16>(r0 * PATCH_LEN) as u64;
            gemm(wp(w.patch), src, h32, VHIDDEN, rows, PATCH_LEN, false)?;
            gemm(wp(w.patch_lo), src, h32, VHIDDEN, rows, PATCH_LEN, true)?;
            let sum = h32 + nbytes::<f32>(rows * VHIDDEN) as u64;
            let (table, idx, tw) = unsafe {
                (
                    at::<f32>(ar, wp(w.pos), &[POS_SIDE * POS_SIDE, VHIDDEN]),
                    at::<i32>(ar, dptr(&sc.tap_idx) + (r0 * 16) as u64, &[rows, 4]),
                    at::<f32>(ar, dptr(&sc.tap_w) + (r0 * 16) as u64, &[rows, 4]),
                )
            };
            let (emb, sum) = (f32s(h32, rows, VHIDDEN), f32s(sum, rows, VHIDDEN));
            unsafe { vis_pos_add(&sum, &emb, &table, &idx, &tw).grid((rows as u32, 3, 1)).execute(&ctx) }
            .map_err(kerr("vis_pos_add"))?;
            norm(&w.ln_pre, &sum, y, Some(dptr(&sc.x) + nbytes::<f32>(r0 * VHIDDEN) as u64), rows)?;
        }
        // Stream + bias offset as f32 rows in raster order.
        let stage = |off: Off| -> Result<Vec<f32>> {
            let x: Vec<f32> = self.read(dptr(&sc.x), live * VHIDDEN)?;
            let o: Vec<f32> = self.read(wp(off), VHIDDEN)?;
            let mut v = vec![0f32; live * VHIDDEN];
            for (row, &(r, c)) in x.chunks_exact(VHIDDEN).zip(&plan.order) {
                for ((d, a), b) in v[(r * g.gw + c) * VHIDDEN..][..VHIDDEN].iter_mut().zip(row).zip(&o) {
                    *d = a + b;
                }
            }
            Ok(v)
        };
        if let Some(d) = dump.as_deref_mut() {
            d.stages.push(stage(w.ln_pre[0])?);
        }

        let scale = 1.0 / (VHEAD_DIM as f32).sqrt();
        for (l, b) in w.blocks.iter().enumerate() {
            // Attention.
            mx(&b.qkv, wdq)?;
            for (r0, rows) in chunks() {
                norm(&b.ln1, &x_at(r0, rows), y, None, rows)?;
                gemm(wdq, y, h32, QKV, rows, VHIDDEN, false)?;
                let lanes = |t: &D<f32>| f32s(dptr(t) + nbytes::<f32>(r0 * ROPE_LANES) as u64, rows, ROPE_LANES);
                let dst = unsafe {
                    Tensor::<f16>::borrow_raw_parts(
                        dptr(&sc.qkv) + nbytes::<f16>(r0 * HPAD) as u64,
                        ar.context().clone(),
                        vec![(3 * HEADS) as i32, rows as i32, HPAD as i32],
                        vec![(p * HPAD) as i32, HPAD as i32, 1],
                    )
                };
                let (src, bias, cos, sin) = (f32s(h32, rows, QKV), wf(b.qkv_b, QKV), lanes(&sc.cos), lanes(&sc.sin));
                unsafe {
                    vis_qkv_rope(&dst, &src, &bias, &cos, &sin)
                        .grid((rows as u32 / 64, 3 * HEADS as u32, 3))
                        .execute(&ctx)
                }
                .map_err(kerr("vis_qkv_rope"))?;
                if let Some(d) = dump.as_deref_mut() {
                    d.max_abs.push(("ln1", l, self.max16(y, rows * VHIDDEN)?));
                }
            }
            if let Some(d) = dump.as_deref_mut() {
                d.max_abs.push(("qkv weight", l, self.max16(wdq, QKV * VHIDDEN)?));
            }
            let win = if is_full(l) { &sc.full } else { &sc.window };
            let (qkv, win) = unsafe { (at::<f16>(ar, dptr(&sc.qkv), &[3 * HEADS, p, HPAD]), at::<i32>(ar, dptr(win), &[p / 64, 3])) };
            let att = f16s(dptr(&sc.att), p, VHIDDEN);
            unsafe {
                vis_attn(&att, &qkv, &win, scale)
                    .generics(vec!["2".into()])
                    .compile_options(CompileOptions::default().occupancy(2))
                    .grid(((p / 64) as u32, HEADS as u32, 1))
                    .execute(&ctx)
            }
            .map_err(kerr("vis_attn"))?;
            if let Some(d) = dump.as_deref_mut() {
                d.max_abs.push(("qkv", l, self.max16(dptr(&sc.qkv), 3 * HEADS * p * HPAD)?));
                d.max_abs.push(("attn out", l, self.max16(dptr(&sc.att), p * VHIDDEN)?));
            }
            mx(&b.proj, wdq)?;
            for (r0, rows) in chunks() {
                let a = dptr(&sc.att) + nbytes::<f16>(r0 * VHIDDEN) as u64;
                gemm(wdq, a, dptr(&x_at(r0, rows)), VHIDDEN, rows, VHIDDEN, true)?;
            }
            if let Some(d) = dump.as_deref_mut() {
                d.max_abs.push(("proj weight", l, self.max16(wdq, VHIDDEN * VHIDDEN)?));
            }
            // MLP.
            let (cw, cs) = unsafe {
                (at::<f4e2m1fnx2>(ar, wp(b.fc1_w), &[INTER, VHIDDEN / 2]), at::<f8e4m3fn>(ar, wp(b.fc1_s), &[INTER, VHIDDEN / 16]))
            };
            nvfp4_to_f16(&ctx, &f16s(wdq, INTER, VHIDDEN), &cw, &cs, b.fc1_g)?;
            mx(&b.fc2, wdq2)?;
            for (r0, rows) in chunks() {
                norm(&b.ln2, &x_at(r0, rows), y, None, rows)?;
                gemm(wdq, y, h32, INTER, rows, VHIDDEN, false)?;
                gelu(h32, Some(b.fc1_b), rows, INTER)?;
                gemm(wdq2, h16, dptr(&x_at(r0, rows)), VHIDDEN, rows, INTER, true)?;
                if let Some(d) = dump.as_deref_mut() {
                    d.max_abs.push(("ln2", l, self.max16(y, rows * VHIDDEN)?));
                    d.max_abs.push(("gelu", l, self.max16(h16, rows * INTER)?));
                    // The fc2 output alone (the stream already holds it), bias included as upstream.
                    gemm(wdq2, h16, h32, VHIDDEN, rows, INTER, false)?;
                    let (o, b) = (self.read::<f32>(h32, rows * VHIDDEN)?, b.fc2_b.as_slice());
                    let m = o.chunks_exact(VHIDDEN).flat_map(|r| r.iter().zip(b)).fold(0f32, |m, (v, b)| m.max((v + b).abs()));
                    d.max_abs.push(("fc2 f32", l, m));
                }
            }
            if let Some(d) = dump.as_deref_mut() {
                d.max_abs.push(("fc1 / fc2 weight", l, self.max16(wdq, WDQ_ELEMS)?));
            }
            if let Some(d) = dump.as_deref_mut() {
                d.stages.push(stage(w.blocks.get(l + 1).map_or(w.ln_post[0], |b| b.ln1[0]))?);
            }
        }

        // ln_post, adapter, projection, perception_emb_norm.
        let rows_out = n.next_multiple_of(16);
        // The view is rounded up to 16 rows to keep one JIT variant; only the `n` live rows are written.
        let out = f32s(out_ptr, rows_out, OUT_HIDDEN);
        let mut post = Vec::new();
        for (r0, rows) in chunks() {
            norm(&w.ln_post, &x_at(r0, rows), y, None, rows)?;
            let (t0, t) = (r0 / 4, rows / 4);
            if let Some(d) = dump.as_deref_mut() {
                post.extend(self.read::<f16>(y, rows * VHIDDEN)?);
                d.max_abs.push(("ln_post", DEPTH, self.max16(y, rows * VHIDDEN)?));
            }
            gemm(wp(w.ad1), y, h32, ADAPTER, t, MERGED, false)?;
            gelu(h32, None, t, ADAPTER)?;
            if let Some(d) = dump.as_deref_mut() {
                d.max_abs.push(("adapter gelu 1", DEPTH, self.max16(h16, t * ADAPTER)?));
            }
            gemm(wp(w.ad2), h16, h32, ADAPTER, t, ADAPTER, false)?;
            gelu(h32, None, t, ADAPTER)?;
            if let Some(d) = dump.as_deref_mut() {
                d.max_abs.push(("adapter gelu 2", DEPTH, self.max16(h16, t * ADAPTER)?));
            }
            gemm(wp(w.out), h16, h32, OUT_HIDDEN, t, ADAPTER, false)?;
            let dst = unsafe { at::<i32>(ar, dptr(&sc.token_dst) + (t0 * 4) as u64, &[t]) };
            let x = f32s(h32, t, OUT_HIDDEN);
            unsafe { vis_rms_scatter(&out, &x, &dst, RMS_EPS).grid((t.min(n - t0) as u32, 1, 1)).execute(&ctx) }
                .map_err(kerr("vis_rms_scatter"))?;
        }
        if let Some(d) = dump {
            let mut v = vec![0f32; live * VHIDDEN];
            for (row, &(r, c)) in post.chunks_exact(VHIDDEN).zip(&plan.order) {
                for (d, a) in v[(r * g.gw + c) * VHIDDEN..][..VHIDDEN].iter_mut().zip(row) {
                    *d = a.to_f32();
                }
            }
            d.stages.push(v);
        }
        s.synchronize().map_err(|e| anyhow!("vision encode sync failed: {e:?}"))?;
        Ok(())
    }
}
