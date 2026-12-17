//! Dense block-scaled low-precision GEMMs for prefill (shared; first user:
//! Nemotron-Decision `ArithMode::Native`, PLAN_NEMOTRON_DECISION.md §3 P4).
//!
//! # NVFP4 W4A4 ([`Nvfp4Weight`], [`quantize_nvfp4`], [`gemm_nvfp4`])
//! `out[m, n] (+)= alpha * sum_k a[m, k] * w[n, k]` where both operands are
//! NVFP4: E2M1 codes with one e4m3 scale per 16 consecutive K elements, and
//! `alpha` = the product of the two static global scales
//! (`input_scale * weight_scale_2` for a ModelOpt checkpoint). One
//! `mmaf_scaled` (block-scaled tensor-core MMA, f32 accumulate) per K tile;
//! the f32 epilogue scales by `alpha` and either stores or adds to `out`
//! (beta = 1, for the residual-stream projections O and down).
//!
//! Layouts (no repack: the checkpoint layout is what the MMA wants):
//! - weights: ModelOpt `weight` U8 `[N, K/2]` (byte j of a row = elements 2j
//!   (low nibble) and 2j+1 (high nibble)) read as `f4e2m1fnx2 [N, K/2]`, and
//!   `weight_scale` F8_E4M3 `[N, K/16]`;
//! - activations: the same layout, `[M, K/2]` codes + `[M, K/16]` scales, as
//!   written by [`quantize_nvfp4`];
//! - out: f32 `[M, N]`, any row stride (pass a strided view to write a column
//!   block of a wider matrix).
//!
//! Requirements: `K % 128 == 0`, `N % BN == 0`; any `M` (the last token tile
//! is masked: loads past `M` read zeros, stores past `M` are dropped).
//!
//! # Activation quantizer (frozen contract `src/nemotron_decision/REFERENCE_QUANT.md` §3.1)
//! Per row, per 16-block of the f16 input `x`, with static `s = input_scale`:
//! `S = e4m3_rne(min(amax / f32(6 s), 448))` (IEEE division),
//! `scale = f32(S) * s`, codes `e2m1_rne_satfinite(x / scale)` (IEEE
//! division), zero codes when `scale == 0`. The MMA multiplies `code * S` on
//! both operands and the epilogue applies `s * weight_scale_2`, so the result
//! equals the emulated `f16(code * scale) · f16(w)` GEMM up to the f16
//! roundings of the emulated operands and the accumulation order
//! (`tests/nemo_fp4_gemm.rs`).
//!
//! # FP8 W8A8 per-tensor ([`Fp8Weight`], [`quantize_fp8`], [`gemm_fp8`])
//! e4m3 weights `[N, K]` (checkpoint layout) and e4m3 activations
//! `q = e4m3_rne(clamp(x / s, ±448))` on the block-scaled MXFP8 MMA with unit
//! (e8m0 = 1.0) block scales: an exact e4m3 x e4m3 -> f32 product, at twice
//! the rate of plain e4m3 `mma.sync` on sm_120. Epilogue
//! `alpha = input_scale * weight_scale`.

use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;

#[cutile::module]
pub mod dense_fp4_kernels {
    use cutile::core::*;

    /// NVFP4 codes + e4m3 block scales of one `[BR, BK]` f32 tile (values of
    /// an f16 input), static global scale `s` (`six_s = f32(6 * s)`).
    fn nvfp4_quant_tile<const BR: i32, const BK: i32, const BKS: i32>(
        xf: Tile<f32, { [BR, BK] }>,
        s: f32,
        six_s: f32,
    ) -> (Tile<f4e2m1fn, { [BR, BK] }>, Tile<f8e4m3fn, { [BR, BKS] }>) {
        let x3: Tile<f32, { [BR, BKS, 16] }> = xf.reshape(const_shape![BR, BKS, 16]);
        let amax: Tile<f32, { [BR, BKS] }> = reduce_max(absf(x3), 2i32);
        let d6: Tile<f32, { [BR, BKS] }> = broadcast_scalar(six_s, const_shape![BR, BKS]);
        let lim: Tile<f32, { [BR, BKS] }> = constant(448.0f32, const_shape![BR, BKS]);
        // `/` is IEEE division (cuTile `true_div` is approximate).
        let d: Tile<f32, { [BR, BKS] }> = min_tile(amax / d6, lim);
        let s8: Tile<f8e4m3fn, { [BR, BKS] }> = convert_tile(d);
        let s8f: Tile<f32, { [BR, BKS] }> = convert_tile(s8);
        let g: Tile<f32, { [BR, BKS] }> = broadcast_scalar(s, const_shape![BR, BKS]);
        let sc: Tile<f32, { [BR, BKS] }> = s8f * g;
        let zero: Tile<f32, { [BR, BKS] }> = constant(0.0f32, const_shape![BR, BKS]);
        let one: Tile<f32, { [BR, BKS] }> = constant(1.0f32, const_shape![BR, BKS]);
        let is_zero: Tile<bool, { [BR, BKS] }> = eq_tile(sc, zero);
        let safe: Tile<f32, { [BR, BKS] }> = select(is_zero, one, sc);
        let safe3: Tile<f32, { [BR, BKS, 16] }> =
            safe.reshape(const_shape![BR, BKS, 1]).broadcast(const_shape![BR, BKS, 16]);
        let sc3: Tile<f32, { [BR, BKS, 16] }> =
            sc.reshape(const_shape![BR, BKS, 1]).broadcast(const_shape![BR, BKS, 16]);
        let z16: Tile<f32, { [BR, BKS, 16] }> = constant(0.0f32, const_shape![BR, BKS, 16]);
        let is_zero3: Tile<bool, { [BR, BKS, 16] }> = eq_tile(sc3, z16);
        let lim6: Tile<f32, { [BR, BKS, 16] }> = constant(6.0f32, const_shape![BR, BKS, 16]);
        let nlim6: Tile<f32, { [BR, BKS, 16] }> = constant(-6.0f32, const_shape![BR, BKS, 16]);
        let a: Tile<f32, { [BR, BKS, 16] }> = min_tile(max_tile(x3 / safe3, nlim6), lim6);
        // Zero-scale blocks: all codes +0 (contract step 5).
        let a: Tile<f32, { [BR, BKS, 16] }> = select(is_zero3, z16, a);
        // -0 inputs get code +0 (contract: sign bit = `x < 0`).
        let a: Tile<f32, { [BR, BKS, 16] }> = select(eq_tile(x3, z16), z16, a);
        let c: Tile<f4e2m1fn, { [BR, BKS, 16] }> = convert_tile(a);
        let c2: Tile<f4e2m1fn, { [BR, BK] }> = c.reshape(const_shape![BR, BK]);
        (c2, s8)
    }

    /// NVFP4 activation quantization of f16 `x [rows, K]` into packed codes
    /// `[rows, K/2]` + e4m3 scales `[rows, K/16]`. Grid: (ceil(rows / BR), K / BK).
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_quant_nvfp4_f16<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32>(
        codes: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        s: f32,
        six_s: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let xh: Tile<f16, { [BR, BK] }> = x.partition(const_shape![BR, BK]).load([pid.0, pid.1]);
        let xf: Tile<f32, { [BR, BK] }> = convert_tile(xh);
        let (c, s8): (Tile<f4e2m1fn, { [BR, BK] }>, Tile<f8e4m3fn, { [BR, BKS] }>) =
            nvfp4_quant_tile::<BR, BK, BKS>(xf, s, six_s);
        let packed: Tile<f4e2m1fnx2, { [BR, BKP] }> = c.pack(const_shape![BR, BKP]);
        let mut cp = unsafe { codes.partition_full_mut(const_shape![BR, BKP]) };
        cp.store(packed, [pid.0, pid.1]);
        let mut sp = unsafe { scales.partition_full_mut(const_shape![BR, BKS]) };
        sp.store(s8, [pid.0, pid.1]);
    }

    /// As `dense_quant_nvfp4_f16` for an f32 input, rounded to f16 first (the
    /// contract quantizes the f16 projection input).
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_quant_nvfp4_f32<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32>(
        codes: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        s: f32,
        six_s: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let x32: Tile<f32, { [BR, BK] }> = x.partition(const_shape![BR, BK]).load([pid.0, pid.1]);
        let xh: Tile<f16, { [BR, BK] }> = convert_tile(x32);
        let xf: Tile<f32, { [BR, BK] }> = convert_tile(xh);
        let (c, s8): (Tile<f4e2m1fn, { [BR, BK] }>, Tile<f8e4m3fn, { [BR, BKS] }>) =
            nvfp4_quant_tile::<BR, BK, BKS>(xf, s, six_s);
        let packed: Tile<f4e2m1fnx2, { [BR, BKP] }> = c.pack(const_shape![BR, BKP]);
        let mut cp = unsafe { codes.partition_full_mut(const_shape![BR, BKP]) };
        cp.store(packed, [pid.0, pid.1]);
        let mut sp = unsafe { scales.partition_full_mut(const_shape![BR, BKS]) };
        sp.store(s8, [pid.0, pid.1]);
    }

    /// `f32(f16(silu(g) * u))` of the `[BR, BK]` gate tile `(r, c)` and up
    /// tile `(r, c + up_tiles)` of an f32 gate|up GEMM output (the same
    /// arithmetic as the Nemotron-Decision engine's `nemo_silu_mul`).
    fn silu_mul_tile<const BR: i32, const BK: i32>(
        gu: &Tensor<f32, { [-1, -1] }>,
        r: i32,
        c: i32,
        up_tiles: i32,
    ) -> Tile<f32, { [BR, BK] }> {
        let gp = gu.partition(const_shape![BR, BK]);
        let g: Tile<f32, { [BR, BK] }> = gp.load([r, c]);
        let u: Tile<f32, { [BR, BK] }> = gp.load([r, c + up_tiles]);
        let one: Tile<f32, { [BR, BK] }> = constant(1.0f32, const_shape![BR, BK]);
        let zero: Tile<f32, { [BR, BK] }> = constant(0.0f32, const_shape![BR, BK]);
        let e: Tile<f32, { [BR, BK] }> = exp(zero - g);
        let sg: Tile<f32, { [BR, BK] }> = true_div(g, one + e);
        let y: Tile<f32, { [BR, BK] }> = sg * u;
        let y16: Tile<f16, { [BR, BK] }> = convert_tile(y);
        let yf: Tile<f32, { [BR, BK] }> = convert_tile(y16);
        yf
    }

    /// SwiGLU of an f32 gate|up GEMM output `gu [rows, 2I]` fused with the
    /// NVFP4 quantization of its f16 result (the down projection input):
    /// codes `[rows, I/2]`, scales `[rows, I/16]`. `up_tiles = I / BK`.
    /// Grid: (ceil(rows / BR), I / BK).
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_silu_mul_quant_nvfp4<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32>(
        codes: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
        gu: &Tensor<f32, { [-1, -1] }>,
        s: f32,
        six_s: f32,
        up_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let xf: Tile<f32, { [BR, BK] }> = silu_mul_tile::<BR, BK>(gu, pid.0, pid.1, up_tiles);
        let (c, s8): (Tile<f4e2m1fn, { [BR, BK] }>, Tile<f8e4m3fn, { [BR, BKS] }>) =
            nvfp4_quant_tile::<BR, BK, BKS>(xf, s, six_s);
        let packed: Tile<f4e2m1fnx2, { [BR, BKP] }> = c.pack(const_shape![BR, BKP]);
        let mut cp = unsafe { codes.partition_full_mut(const_shape![BR, BKP]) };
        cp.store(packed, [pid.0, pid.1]);
        let mut sp = unsafe { scales.partition_full_mut(const_shape![BR, BKS]) };
        sp.store(s8, [pid.0, pid.1]);
    }

    /// As `dense_silu_mul_quant_nvfp4` with per-tensor FP8 output codes
    /// `[rows, I]`.
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_silu_mul_quant_fp8<const BR: i32, const BK: i32>(
        codes: &Tensor<f8e4m3fn, { [-1, -1] }>,
        gu: &Tensor<f32, { [-1, -1] }>,
        s: f32,
        up_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let xf: Tile<f32, { [BR, BK] }> = silu_mul_tile::<BR, BK>(gu, pid.0, pid.1, up_tiles);
        let st: Tile<f32, { [BR, BK] }> = broadcast_scalar(s, const_shape![BR, BK]);
        let lim: Tile<f32, { [BR, BK] }> = constant(448.0f32, const_shape![BR, BK]);
        let nlim: Tile<f32, { [BR, BK] }> = constant(-448.0f32, const_shape![BR, BK]);
        let v: Tile<f32, { [BR, BK] }> = min_tile(max_tile(xf / st, nlim), lim);
        let c8: Tile<f8e4m3fn, { [BR, BK] }> = convert_tile(v);
        let mut cp = unsafe { codes.partition_full_mut(const_shape![BR, BK]) };
        cp.store(c8, [pid.0, pid.1]);
    }

    /// `[BM, BN]` NVFP4 product of activation tile `mt` and weight tile `nt`.
    fn nvfp4_tile_product<const BM: i32, const BN: i32, const BK: i32, const BKP: i32, const BKS: i32, const LAT: i32>(
        a: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        asc: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        ws: &Tensor<f8e4m3fn, { [-1, -1] }>,
        mt: i32,
        nt: i32,
        k_tiles: i32,
    ) -> Tile<f32, { [BM, BN] }> {
        let ap = a.partition(const_shape![BM, BKP]);
        let asp = asc.partition(const_shape![BM, BKS]);
        let wp = w.partition(const_shape![BN, BKP]);
        let wsp = ws.partition(const_shape![BN, BKS]);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        for kk in 0i32..k_tiles {
            let ar: Tile<f4e2m1fnx2, { [BM, BKP] }> = ap.load_pipelined::<LAT>([mt, kk]);
            let av: Tile<f4e2m1fn, { [BM, BK] }> = ar.unpack(const_shape![BM, BK]);
            let a_s: Tile<f8e4m3fn, { [BM, BKS] }> = asp.load_pipelined::<LAT>([mt, kk]);
            let wr: Tile<f4e2m1fnx2, { [BN, BKP] }> = wp.load_pipelined::<LAT>([nt, kk]);
            let wv: Tile<f4e2m1fn, { [BN, BK] }> = wr.unpack(const_shape![BN, BK]);
            let w_s: Tile<f8e4m3fn, { [BN, BKS] }> = wsp.load_pipelined::<LAT>([nt, kk]);
            let wt: Tile<f4e2m1fn, { [BK, BN] }> = wv.transpose();
            let wst: Tile<f8e4m3fn, { [BKS, BN] }> = w_s.transpose();
            acc = mmaf_scaled(av, wt, acc, a_s, wst);
        }
        acc
    }

    /// `out[m, n] = alpha * sum_k a[m, k] w[n, k]` (NVFP4 x NVFP4, f32 out).
    /// Grid: (N / BN, ceil(M / BM)): weight tiles vary fastest, so a wave of
    /// CTAs shares activation tiles and the weights stay in L2.
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_gemm_nvfp4<const BM: i32, const BN: i32, const BK: i32, const BKP: i32, const BKS: i32, const LAT: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        a: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        asc: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        ws: &Tensor<f8e4m3fn, { [-1, -1] }>,
        alpha: f32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let acc: Tile<f32, { [BM, BN] }> =
            nvfp4_tile_product::<BM, BN, BK, BKP, BKS, LAT>(a, asc, w, ws, pid.1, pid.0, k_tiles);
        let al: Tile<f32, { [BM, BN] }> = broadcast_scalar(alpha, const_shape![BM, BN]);
        let y: Tile<f32, { [BM, BN] }> = acc * al;
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, BN]) };
        op.store(y, [pid.1, pid.0]);
    }

    /// `out[m, n] += alpha * sum_k a[m, k] w[n, k]` (beta = 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_gemm_nvfp4_acc<const BM: i32, const BN: i32, const BK: i32, const BKP: i32, const BKS: i32, const LAT: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        a: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        asc: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        ws: &Tensor<f8e4m3fn, { [-1, -1] }>,
        alpha: f32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let acc: Tile<f32, { [BM, BN] }> =
            nvfp4_tile_product::<BM, BN, BK, BKP, BKS, LAT>(a, asc, w, ws, pid.1, pid.0, k_tiles);
        let al: Tile<f32, { [BM, BN] }> = broadcast_scalar(alpha, const_shape![BM, BN]);
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, BN]) };
        let prev: Tile<f32, { [BM, BN] }> = unsafe { op.load([pid.1, pid.0]) };
        let y: Tile<f32, { [BM, BN] }> = prev + acc * al;
        op.store(y, [pid.1, pid.0]);
    }

    /// FP8 per-tensor activation quantization: `e4m3(clamp(x / s, ±448))`.
    /// Grid: (ceil(rows / BR), K / BK).
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_quant_fp8_f16<const BR: i32, const BK: i32>(
        codes: &Tensor<f8e4m3fn, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        s: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let xh: Tile<f16, { [BR, BK] }> = x.partition(const_shape![BR, BK]).load([pid.0, pid.1]);
        let xf: Tile<f32, { [BR, BK] }> = convert_tile(xh);
        let st: Tile<f32, { [BR, BK] }> = broadcast_scalar(s, const_shape![BR, BK]);
        let lim: Tile<f32, { [BR, BK] }> = constant(448.0f32, const_shape![BR, BK]);
        let nlim: Tile<f32, { [BR, BK] }> = constant(-448.0f32, const_shape![BR, BK]);
        let v: Tile<f32, { [BR, BK] }> = min_tile(max_tile(xf / st, nlim), lim);
        let c8: Tile<f8e4m3fn, { [BR, BK] }> = convert_tile(v);
        let mut cp = unsafe { codes.partition_full_mut(const_shape![BR, BK]) };
        cp.store(c8, [pid.0, pid.1]);
    }

    /// `[BM, BN]` e4m3 x e4m3 product on the MXFP8 block-scaled MMA with unit
    /// e8m0 scales (exact products, f32 accumulate).
    fn fp8_tile_product<const BM: i32, const BN: i32, const BK: i32, const BKS: i32, const LAT: i32>(
        a: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        mt: i32,
        nt: i32,
        k_tiles: i32,
    ) -> Tile<f32, { [BM, BN] }> {
        let ap = a.partition(const_shape![BM, BK]);
        let wp = w.partition(const_shape![BN, BK]);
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
        acc
    }

    /// `out[m, n] = alpha * sum_k a[m, k] w[n, k]` (e4m3 x e4m3, f32 out).
    /// Grid: (N / BN, ceil(M / BM)).
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_gemm_fp8<const BM: i32, const BN: i32, const BK: i32, const BKS: i32, const LAT: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        a: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        alpha: f32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let acc: Tile<f32, { [BM, BN] }> = fp8_tile_product::<BM, BN, BK, BKS, LAT>(a, w, pid.1, pid.0, k_tiles);
        let al: Tile<f32, { [BM, BN] }> = broadcast_scalar(alpha, const_shape![BM, BN]);
        let y: Tile<f32, { [BM, BN] }> = acc * al;
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, BN]) };
        op.store(y, [pid.1, pid.0]);
    }

    /// `out[m, n] += alpha * sum_k a[m, k] w[n, k]` (beta = 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_gemm_fp8_acc<const BM: i32, const BN: i32, const BK: i32, const BKS: i32, const LAT: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        a: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        alpha: f32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let acc: Tile<f32, { [BM, BN] }> = fp8_tile_product::<BM, BN, BK, BKS, LAT>(a, w, pid.1, pid.0, k_tiles);
        let al: Tile<f32, { [BM, BN] }> = broadcast_scalar(alpha, const_shape![BM, BN]);
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, BN]) };
        let prev: Tile<f32, { [BM, BN] }> = unsafe { op.load([pid.1, pid.0]) };
        let y: Tile<f32, { [BM, BN] }> = prev + acc * al;
        op.store(y, [pid.1, pid.0]);
    }
}

pub use dense_fp4_kernels::{
    dense_gemm_fp8, dense_gemm_fp8_acc, dense_gemm_nvfp4, dense_gemm_nvfp4_acc, dense_quant_fp8_f16,
    dense_quant_nvfp4_f16, dense_quant_nvfp4_f32, dense_silu_mul_quant_fp8, dense_silu_mul_quant_nvfp4,
};

/// GEMM tile shape (`bm` tokens x `bn` weight rows x `bk` along K) and load
/// pipeline depth `lat` (>= 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiles {
    pub bm: usize,
    pub bn: usize,
    pub bk: usize,
    pub lat: usize,
}

/// Default NVFP4 GEMM tiles (sweep: `examples/dense_fp4_bench.rs`).
pub const NVFP4_TILES: Tiles = Tiles { bm: 128, bn: 128, bk: 128, lat: 3 };
/// Default FP8 GEMM tiles.
pub const FP8_TILES: Tiles = Tiles { bm: 128, bn: 128, bk: 64, lat: 4 };
/// Quantizer tile: `QBR` rows x `QBK` columns per CTA (`K % QBK == 0`).
pub const QBR: usize = 64;
pub const QBK: usize = 256;

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("{name} failed: {e:?}")
}

fn dims2<T: cutile::DType>(t: &Tensor<T>) -> Result<(usize, usize)> {
    let s = t.shape();
    ensure!(s.len() == 2, "expected a 2-D tensor, got shape {s:?}");
    Ok((s[0] as usize, s[1] as usize))
}

/// An NVFP4 weight in the checkpoint layout. The per-tensor scale
/// (`weight_scale_2`) is not stored here: the caller folds it into the GEMM's
/// `alpha` (`input_scale * weight_scale_2`).
pub struct Nvfp4Weight {
    /// `[N, K/2]` packed E2M1 codes.
    pub codes: Tensor<f4e2m1fnx2>,
    /// `[N, K/16]` e4m3 block scales.
    pub scales: Tensor<f8e4m3fn>,
    pub n: usize,
    pub k: usize,
}

/// An FP8 per-tensor weight `[N, K]` e4m3. Its `weight_scale` goes into the
/// GEMM's `alpha` (`input_scale * weight_scale`).
pub struct Fp8Weight {
    pub codes: Tensor<f8e4m3fn>,
    pub n: usize,
    pub k: usize,
}

fn check_act_nvfp4(m: usize, k: usize, codes: &Tensor<f4e2m1fnx2>, scales: &Tensor<f8e4m3fn>) -> Result<()> {
    ensure!(k % QBK == 0, "NVFP4: K = {k} not a multiple of {QBK}");
    let (cm, ck) = dims2(codes)?;
    let (sm, sk) = dims2(scales)?;
    ensure!(cm == m && ck == k / 2, "NVFP4 codes {cm}x{ck}, want {m}x{}", k / 2);
    ensure!(sm == m && sk == k / 16, "NVFP4 scales {sm}x{sk}, want {m}x{}", k / 16);
    Ok(())
}

fn qgen() -> Vec<String> {
    vec![QBR.to_string(), QBK.to_string(), (QBK / 2).to_string(), (QBK / 16).to_string()]
}

/// Quantizes f16 `x [M, K]` (pass a view for a chunk) to NVFP4 into
/// `codes [M, K/2]` and `scales [M, K/16]` with static global scale
/// `input_scale`. Asynchronous on `ctx`.
pub fn quantize_nvfp4(
    ctx: &ExecutionContext,
    x: &Tensor<f16>,
    input_scale: f32,
    codes: &Tensor<f4e2m1fnx2>,
    scales: &Tensor<f8e4m3fn>,
) -> Result<()> {
    quantize_nvfp4_tiles(ctx, x, input_scale, codes, scales, QBR, QBK)
}

/// [`quantize_nvfp4`] with an explicit `[br, bk]` CTA tile (benchmarks).
pub fn quantize_nvfp4_tiles(
    ctx: &ExecutionContext,
    x: &Tensor<f16>,
    input_scale: f32,
    codes: &Tensor<f4e2m1fnx2>,
    scales: &Tensor<f8e4m3fn>,
    br: usize,
    bk: usize,
) -> Result<()> {
    let (m, k) = dims2(x)?;
    check_act_nvfp4(m, k, codes, scales)?;
    ensure!(k % bk == 0 && bk % 16 == 0, "NVFP4 quantize: K = {k} vs tile {bk}");
    if m == 0 {
        return Ok(());
    }
    let grid = (m.div_ceil(br) as u32, (k / bk) as u32, 1);
    let gens = vec![br.to_string(), bk.to_string(), (bk / 2).to_string(), (bk / 16).to_string()];
    unsafe { dense_quant_nvfp4_f16(codes, scales, x, input_scale, 6.0f32 * input_scale).generics(gens).grid(grid).execute(ctx) }
        .map_err(kerr("dense_quant_nvfp4_f16"))?;
    Ok(())
}

/// As [`quantize_nvfp4`] for an f32 input (rounded to f16 first).
pub fn quantize_nvfp4_f32(
    ctx: &ExecutionContext,
    x: &Tensor<f32>,
    input_scale: f32,
    codes: &Tensor<f4e2m1fnx2>,
    scales: &Tensor<f8e4m3fn>,
) -> Result<()> {
    let (m, k) = dims2(x)?;
    check_act_nvfp4(m, k, codes, scales)?;
    if m == 0 {
        return Ok(());
    }
    let grid = (m.div_ceil(QBR) as u32, (k / QBK) as u32, 1);
    unsafe { dense_quant_nvfp4_f32(codes, scales, x, input_scale, 6.0f32 * input_scale).generics(qgen()).grid(grid).execute(ctx) }
        .map_err(kerr("dense_quant_nvfp4_f32"))?;
    Ok(())
}

/// Quantizes f16 `x [M, K]` to per-tensor FP8 `codes [M, K]`.
pub fn quantize_fp8(ctx: &ExecutionContext, x: &Tensor<f16>, input_scale: f32, codes: &Tensor<f8e4m3fn>) -> Result<()> {
    let (m, k) = dims2(x)?;
    ensure!(k % QBK == 0, "FP8 quantize: K = {k} not a multiple of {QBK}");
    ensure!(dims2(codes)? == (m, k), "FP8 codes {:?}, want {m}x{k}", codes.shape());
    if m == 0 {
        return Ok(());
    }
    let grid = (m.div_ceil(QBR) as u32, (k / QBK) as u32, 1);
    unsafe { dense_quant_fp8_f16(codes, x, input_scale).generics(vec![QBR.to_string(), QBK.to_string()]).grid(grid).execute(ctx) }
        .map_err(kerr("dense_quant_fp8_f16"))?;
    Ok(())
}

/// Fused SwiGLU + NVFP4 quantization: `gu [M, 2I]` f32 (gate | up) ->
/// codes `[M, I/2]` + scales `[M, I/16]` of `f16(silu(gate) * up)` (the
/// value the unfused path would quantize, bit for bit).
pub fn silu_mul_quantize_nvfp4(
    ctx: &ExecutionContext,
    gu: &Tensor<f32>,
    input_scale: f32,
    codes: &Tensor<f4e2m1fnx2>,
    scales: &Tensor<f8e4m3fn>,
) -> Result<()> {
    let (m, i2) = dims2(gu)?;
    let k = i2 / 2;
    ensure!(i2 % 2 == 0 && k % QBK == 0, "silu-mul quantize: 2I = {i2} (I must be a multiple of {QBK})");
    check_act_nvfp4(m, k, codes, scales)?;
    if m == 0 {
        return Ok(());
    }
    let grid = (m.div_ceil(QBR) as u32, (k / QBK) as u32, 1);
    unsafe {
        dense_silu_mul_quant_nvfp4(codes, scales, gu, input_scale, 6.0f32 * input_scale, (k / QBK) as i32)
            .generics(qgen())
            .grid(grid)
            .execute(ctx)
    }
    .map_err(kerr("dense_silu_mul_quant_nvfp4"))?;
    Ok(())
}

/// Fused SwiGLU + per-tensor FP8 quantization: `gu [M, 2I]` -> codes `[M, I]`.
pub fn silu_mul_quantize_fp8(ctx: &ExecutionContext, gu: &Tensor<f32>, input_scale: f32, codes: &Tensor<f8e4m3fn>) -> Result<()> {
    let (m, i2) = dims2(gu)?;
    let k = i2 / 2;
    ensure!(i2 % 2 == 0 && k % QBK == 0, "silu-mul quantize: 2I = {i2} (I must be a multiple of {QBK})");
    ensure!(dims2(codes)? == (m, k), "FP8 codes {:?}, want {m}x{k}", codes.shape());
    if m == 0 {
        return Ok(());
    }
    let grid = (m.div_ceil(QBR) as u32, (k / QBK) as u32, 1);
    unsafe {
        dense_silu_mul_quant_fp8(codes, gu, input_scale, (k / QBK) as i32)
            .generics(vec![QBR.to_string(), QBK.to_string()])
            .grid(grid)
            .execute(ctx)
    }
    .map_err(kerr("dense_silu_mul_quant_fp8"))?;
    Ok(())
}

/// `out[M, N] (+)= alpha * a · wᵀ` with NVFP4 activation `a` (`codes [M, K/2]`,
/// `scales [M, K/16]`, M = rows of `out`) and NVFP4 weight `w`.
/// `alpha = input_scale * weight_scale_2` for checkpoint scales.
pub fn gemm_nvfp4(
    ctx: &ExecutionContext,
    out: &Tensor<f32>,
    a_codes: &Tensor<f4e2m1fnx2>,
    a_scales: &Tensor<f8e4m3fn>,
    w: &Nvfp4Weight,
    alpha: f32,
    accumulate: bool,
) -> Result<()> {
    gemm_nvfp4_tiles(ctx, out, a_codes, a_scales, w, alpha, accumulate, NVFP4_TILES)
}

/// [`gemm_nvfp4`] with explicit tiles (benchmarks).
#[allow(clippy::too_many_arguments)]
pub fn gemm_nvfp4_tiles(
    ctx: &ExecutionContext,
    out: &Tensor<f32>,
    a_codes: &Tensor<f4e2m1fnx2>,
    a_scales: &Tensor<f8e4m3fn>,
    w: &Nvfp4Weight,
    alpha: f32,
    accumulate: bool,
    t: Tiles,
) -> Result<()> {
    let (m, n) = dims2(out)?;
    let k = w.k;
    ensure!(n == w.n, "NVFP4 gemm: out has {n} columns, weight {} rows", w.n);
    ensure!(k % t.bk == 0 && n % t.bn == 0, "NVFP4 gemm: N = {n} / K = {k} vs tiles {t:?}");
    check_act_nvfp4(m, k, a_codes, a_scales)?;
    ensure!(dims2(&w.codes)? == (n, k / 2) && dims2(&w.scales)? == (n, k / 16), "NVFP4 weight shape mismatch");
    if m == 0 {
        return Ok(());
    }
    let grid = ((n / t.bn) as u32, m.div_ceil(t.bm) as u32, 1);
    let gens = vec![
        t.bm.to_string(),
        t.bn.to_string(),
        t.bk.to_string(),
        (t.bk / 2).to_string(),
        (t.bk / 16).to_string(),
        t.lat.to_string(),
    ];
    let kt = (k / t.bk) as i32;
    if accumulate {
        unsafe { dense_gemm_nvfp4_acc(out, a_codes, a_scales, &w.codes, &w.scales, alpha, kt).generics(gens).grid(grid).execute(ctx) }
            .map_err(kerr("dense_gemm_nvfp4_acc"))?;
    } else {
        unsafe { dense_gemm_nvfp4(out, a_codes, a_scales, &w.codes, &w.scales, alpha, kt).generics(gens).grid(grid).execute(ctx) }
            .map_err(kerr("dense_gemm_nvfp4"))?;
    }
    Ok(())
}

/// `out[M, N] (+)= alpha * a · wᵀ` with e4m3 activation codes `a [M, K]`.
/// `alpha = input_scale * weight_scale` for checkpoint scales.
pub fn gemm_fp8(ctx: &ExecutionContext, out: &Tensor<f32>, a: &Tensor<f8e4m3fn>, w: &Fp8Weight, alpha: f32, accumulate: bool) -> Result<()> {
    gemm_fp8_tiles(ctx, out, a, w, alpha, accumulate, FP8_TILES)
}

/// [`gemm_fp8`] with explicit tiles (benchmarks).
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp8_tiles(
    ctx: &ExecutionContext,
    out: &Tensor<f32>,
    a: &Tensor<f8e4m3fn>,
    w: &Fp8Weight,
    alpha: f32,
    accumulate: bool,
    t: Tiles,
) -> Result<()> {
    let (m, n) = dims2(out)?;
    let k = w.k;
    ensure!(n == w.n, "FP8 gemm: out has {n} columns, weight {} rows", w.n);
    ensure!(k % t.bk == 0 && n % t.bn == 0 && t.bk % 32 == 0, "FP8 gemm: N = {n} / K = {k} vs tiles {t:?}");
    ensure!(dims2(a)? == (m, k), "FP8 gemm: activation {:?}, want {m}x{k}", a.shape());
    ensure!(dims2(&w.codes)? == (n, k), "FP8 weight shape mismatch");
    if m == 0 {
        return Ok(());
    }
    let grid = ((n / t.bn) as u32, m.div_ceil(t.bm) as u32, 1);
    let gens = vec![t.bm.to_string(), t.bn.to_string(), t.bk.to_string(), (t.bk / 32).to_string(), t.lat.to_string()];
    let kt = (k / t.bk) as i32;
    if accumulate {
        unsafe { dense_gemm_fp8_acc(out, a, &w.codes, alpha, kt).generics(gens).grid(grid).execute(ctx) }
            .map_err(kerr("dense_gemm_fp8_acc"))?;
    } else {
        unsafe { dense_gemm_fp8(out, a, &w.codes, alpha, kt).generics(gens).grid(grid).execute(ctx) }.map_err(kerr("dense_gemm_fp8"))?;
    }
    Ok(())
}

/// Reference for tests and benchmarks: cuBLAS `out[M, N] = x[M, K] · w[N, K]ᵀ`
/// with f16 operands and f32 accumulate/output (`gemm_f16_f32out_*`,
/// CUBLAS_COMPUTE_32F); `ldc` is the row stride of `out`.
///
/// # Safety
/// `w_ptr` / `x_ptr` / `out_ptr` are device pointers to `n*k` f16, `m*k` f16
/// and `(m-1)*ldc + n` f32 elements, alive until the GEMM completes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn cublas_f16_f32out(
    ctx: &ExecutionContext,
    w_ptr: u64,
    x_ptr: u64,
    out_ptr: u64,
    n: usize,
    m: usize,
    k: usize,
    ldc: usize,
) -> Result<()> {
    unsafe { crate::cublas::gemm_f16_f32out_ldbc_raw(ctx, w_ptr, x_ptr, out_ptr, n, m, k, k, ldc) }
}
