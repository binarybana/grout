//! Dense block-scaled low-precision GEMMs for prefill (shared; first user:
//! Nemotron-Decision `ArithMode::Native`, plans/done/PLAN_NEMOTRON_DECISION.md §3 P4).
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
//!
//! # CTA order
//! Wide GEMMs (>= [`WIDE_N_TILES`] n tiles, i.e. gate_up) walk m tiles in
//! groups of [`WIDE_GM`] so a wave of CTAs reuses weight tiles from L2
//! (`Tiles::gm`; review 2.7.1). The order does not change any output bit.
//!
//! # Beta = 1 epilogue
//! `dense_gemm_*_acc` load and store the CTA's own output tile in one kernel
//! (the same-tensor pattern that once corrupted an unrelated cuTile kernel).
//! Kept (separate in/out buffers would cost a second residual stream or an
//! extra pass); guarded by `tests/nemo_fp4_gemm.rs::acc_epilogue_stress`.
//!
//! # Row bound (`d_t`, PLAN_ZERO_WARMUP_GRAPHS)
//! Every kernel except `dense_quant_nvfp4_f32` takes a device `[1]` i32
//! `d_t`: a CTA whose first row is at or past `d_t[0]` does nothing. With
//! [`RowLimit`] the caller passes fixed-capacity views (shapes, so the cuTile
//! JIT key, independent of the read length), a grid over the capacity
//! (CUDA-graph bodies) and the real length on the device; the exact-shape
//! API passes a per-device `i32::MAX` word. The guard only skips whole row
//! tiles, so rows below the bound are bit-identical either way.
//!
//! # Fused input quantizers
//! [`silu_mul_quantize_nvfp4`] / `_fp8` (down input) and
//! [`rms_quantize_nvfp4`] / `_fp8` (RMSNorm -> qkv / gate_up input) produce
//! the codes of the unfused f16 path bit for bit.

use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;

/// Autotuned tile tables (records), consulted by the dispatch functions.
#[path = "dense_fp4_tuned.rs"]
pub mod tuned;

#[cutile::module]
pub mod dense_fp4_kernels {
    use cutile::core::*;

    /// The device row bound `d_t[0]` (PLAN_ZERO_WARMUP_GRAPHS §2.2): tensors
    /// are fixed-capacity views, rows at or past the bound are padding and a
    /// CTA whose first row is there exits before any load (`i32::MAX` = no
    /// bound, the exact-shape callers).
    fn row_limit(d_t: &Tensor<i32, { [-1] }>) -> i32 {
        let tt: Tile<i32, { [1] }> = d_t.partition(const_shape![1]).load([0i32]);
        let t: i32 = tile_to_scalar(tt.reshape(const_shape![]));
        t
    }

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
        let z16: Tile<f32, { [BR, BKS, 16] }> = constant(0.0f32, const_shape![BR, BKS, 16]);
        let is_zero3: Tile<bool, { [BR, BKS, 16] }> =
            is_zero.reshape(const_shape![BR, BKS, 1]).broadcast(const_shape![BR, BKS, 16]);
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
        d_t: &Tensor<i32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        if pid.0 * BR < row_limit(d_t) {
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

    /// `f32(f16(w · (x[r] · rsqrt(mean(x[r]²) + eps))))` of f32 row `r`
    /// (the arithmetic of the Nemotron-Decision engine's `nemo_rms_f16`).
    fn rms_row_tile<const H: i32>(x: &Tensor<f32, { [-1, -1] }>, w: &Tensor<f32, { [-1] }>, r: i32, inv_n: f32, eps: f32) -> Tile<f32, { [1, H] }> {
        let xv: Tile<f32, { [1, H] }> = x.partition(const_shape![1, H]).load([r, 0i32]);
        let ss: Tile<f32, { [1] }> = reduce_sum(xv * xv, 1i32);
        let ss_s: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let ms: f32 = ss_s * inv_n + eps;
        let inv_t: Tile<f32, { [] }> = rsqrt(scalar_to_tile(ms), ftz::Disabled);
        let inv: f32 = tile_to_scalar(inv_t);
        let wv: Tile<f32, { [H] }> = w.partition(const_shape![H]).load([0i32]);
        let xh: Tile<f32, { [1, H] }> = xv * inv.broadcast(const_shape![1, H]);
        let y: Tile<f32, { [1, H] }> = xh * wv.reshape(const_shape![1, H]);
        let y16: Tile<f16, { [1, H] }> = convert_tile(y);
        let yf: Tile<f32, { [1, H] }> = convert_tile(y16);
        yf
    }

    /// RMSNorm of f32 `x [rows, H]` (weight `w [H]`) fused with the NVFP4
    /// quantization of its f16 result: codes `[rows, H/2]`, scales
    /// `[rows, H/16]`. Grid: (rows, 1, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_rms_quant_nvfp4<const H: i32, const HP: i32, const HS: i32>(
        codes: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f32, { [-1] }>,
        inv_n: f32,
        eps: f32,
        s: f32,
        six_s: f32,
        d_t: &Tensor<i32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        if pid.0 < row_limit(d_t) {
            let xf: Tile<f32, { [1, H] }> = rms_row_tile::<H>(x, w, pid.0, inv_n, eps);
            let (c, s8): (Tile<f4e2m1fn, { [1, H] }>, Tile<f8e4m3fn, { [1, HS] }>) = nvfp4_quant_tile::<1, H, HS>(xf, s, six_s);
            let packed: Tile<f4e2m1fnx2, { [1, HP] }> = c.pack(const_shape![1, HP]);
            let mut cp = unsafe { codes.partition_full_mut(const_shape![1, HP]) };
            cp.store(packed, [pid.0, 0i32]);
            let mut sp = unsafe { scales.partition_full_mut(const_shape![1, HS]) };
            sp.store(s8, [pid.0, 0i32]);
        }
    }

    /// As `dense_rms_quant_nvfp4` with per-tensor FP8 codes `[rows, H]`.
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_rms_quant_fp8<const H: i32>(
        codes: &Tensor<f8e4m3fn, { [-1, -1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f32, { [-1] }>,
        inv_n: f32,
        eps: f32,
        s: f32,
        d_t: &Tensor<i32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        if pid.0 < row_limit(d_t) {
            let xf: Tile<f32, { [1, H] }> = rms_row_tile::<H>(x, w, pid.0, inv_n, eps);
            let st: Tile<f32, { [1, H] }> = broadcast_scalar(s, const_shape![1, H]);
            let lim: Tile<f32, { [1, H] }> = constant(448.0f32, const_shape![1, H]);
            let nlim: Tile<f32, { [1, H] }> = constant(-448.0f32, const_shape![1, H]);
            let v: Tile<f32, { [1, H] }> = min_tile(max_tile(xf / st, nlim), lim);
            let c8: Tile<f8e4m3fn, { [1, H] }> = convert_tile(v);
            let mut cp = unsafe { codes.partition_full_mut(const_shape![1, H]) };
            cp.store(c8, [pid.0, 0i32]);
        }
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
        d_t: &Tensor<i32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        if pid.0 * BR < row_limit(d_t) {
            let xf: Tile<f32, { [BR, BK] }> = silu_mul_tile::<BR, BK>(gu, pid.0, pid.1, up_tiles);
            let (c, s8): (Tile<f4e2m1fn, { [BR, BK] }>, Tile<f8e4m3fn, { [BR, BKS] }>) =
                nvfp4_quant_tile::<BR, BK, BKS>(xf, s, six_s);
            let packed: Tile<f4e2m1fnx2, { [BR, BKP] }> = c.pack(const_shape![BR, BKP]);
            let mut cp = unsafe { codes.partition_full_mut(const_shape![BR, BKP]) };
            cp.store(packed, [pid.0, pid.1]);
            let mut sp = unsafe { scales.partition_full_mut(const_shape![BR, BKS]) };
            sp.store(s8, [pid.0, pid.1]);
        }
    }

    /// As `dense_silu_mul_quant_nvfp4` with per-tensor FP8 output codes
    /// `[rows, I]`.
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_silu_mul_quant_fp8<const BR: i32, const BK: i32>(
        codes: &Tensor<f8e4m3fn, { [-1, -1] }>,
        gu: &Tensor<f32, { [-1, -1] }>,
        s: f32,
        up_tiles: i32,
        d_t: &Tensor<i32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        if pid.0 * BR < row_limit(d_t) {
            let xf: Tile<f32, { [BR, BK] }> = silu_mul_tile::<BR, BK>(gu, pid.0, pid.1, up_tiles);
            let st: Tile<f32, { [BR, BK] }> = broadcast_scalar(s, const_shape![BR, BK]);
            let lim: Tile<f32, { [BR, BK] }> = constant(448.0f32, const_shape![BR, BK]);
            let nlim: Tile<f32, { [BR, BK] }> = constant(-448.0f32, const_shape![BR, BK]);
            let v: Tile<f32, { [BR, BK] }> = min_tile(max_tile(xf / st, nlim), lim);
            let c8: Tile<f8e4m3fn, { [BR, BK] }> = convert_tile(v);
            let mut cp = unsafe { codes.partition_full_mut(const_shape![BR, BK]) };
            cp.store(c8, [pid.0, pid.1]);
        }
    }

    /// `(m tile, n tile)` of this CTA. The grid is `(N / BN, M tiles)`;
    /// CTAs are numbered in launch order (x fastest) and walk groups of `GM`
    /// m tiles column by column, so a wave of resident CTAs shares about
    /// `GM` activation tiles and `waves / GM` weight tiles (L2 reuse of the
    /// weights on wide-N GEMMs). `GM = 1` is the plain row-major order.
    fn gemm_tile_coords<const GM: i32>() -> (i32, i32) {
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
    unsafe fn dense_gemm_nvfp4<const BM: i32, const BN: i32, const BK: i32, const BKP: i32, const BKS: i32, const LAT: i32, const GM: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        a: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        asc: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        ws: &Tensor<f8e4m3fn, { [-1, -1] }>,
        alpha: f32,
        k_tiles: i32,
    ) {
        let (mt, nt): (i32, i32) = gemm_tile_coords::<GM>();
        let acc: Tile<f32, { [BM, BN] }> =
            nvfp4_tile_product::<BM, BN, BK, BKP, BKS, LAT>(a, asc, w, ws, mt, nt, k_tiles);
        let al: Tile<f32, { [BM, BN] }> = broadcast_scalar(alpha, const_shape![BM, BN]);
        let y: Tile<f32, { [BM, BN] }> = acc * al;
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, BN]) };
        op.store(y, [mt, nt]);
    }

    /// `out[m, n] += alpha * sum_k a[m, k] w[n, k]` (beta = 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_gemm_nvfp4_acc<const BM: i32, const BN: i32, const BK: i32, const BKP: i32, const BKS: i32, const LAT: i32, const GM: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        a: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        asc: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        ws: &Tensor<f8e4m3fn, { [-1, -1] }>,
        alpha: f32,
        k_tiles: i32,
    ) {
        let (mt, nt): (i32, i32) = gemm_tile_coords::<GM>();
        let acc: Tile<f32, { [BM, BN] }> =
            nvfp4_tile_product::<BM, BN, BK, BKP, BKS, LAT>(a, asc, w, ws, mt, nt, k_tiles);
        let al: Tile<f32, { [BM, BN] }> = broadcast_scalar(alpha, const_shape![BM, BN]);
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, BN]) };
        let prev: Tile<f32, { [BM, BN] }> = unsafe { op.load([mt, nt]) };
        let y: Tile<f32, { [BM, BN] }> = prev + acc * al;
        op.store(y, [mt, nt]);
    }

    /// FP8 per-tensor activation quantization: `e4m3(clamp(x / s, ±448))`.
    /// Grid: (ceil(rows / BR), K / BK).
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_quant_fp8_f16<const BR: i32, const BK: i32>(
        codes: &Tensor<f8e4m3fn, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        s: f32,
        d_t: &Tensor<i32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        if pid.0 * BR < row_limit(d_t) {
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
    unsafe fn dense_gemm_fp8<const BM: i32, const BN: i32, const BK: i32, const BKS: i32, const LAT: i32, const GM: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        a: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        alpha: f32,
        k_tiles: i32,
    ) {
        let (mt, nt): (i32, i32) = gemm_tile_coords::<GM>();
        let acc: Tile<f32, { [BM, BN] }> = fp8_tile_product::<BM, BN, BK, BKS, LAT>(a, w, mt, nt, k_tiles);
        let al: Tile<f32, { [BM, BN] }> = broadcast_scalar(alpha, const_shape![BM, BN]);
        let y: Tile<f32, { [BM, BN] }> = acc * al;
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, BN]) };
        op.store(y, [mt, nt]);
    }

    /// `out[m, n] += alpha * sum_k a[m, k] w[n, k]` (beta = 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn dense_gemm_fp8_acc<const BM: i32, const BN: i32, const BK: i32, const BKS: i32, const LAT: i32, const GM: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        a: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        alpha: f32,
        k_tiles: i32,
    ) {
        let (mt, nt): (i32, i32) = gemm_tile_coords::<GM>();
        let acc: Tile<f32, { [BM, BN] }> = fp8_tile_product::<BM, BN, BK, BKS, LAT>(a, w, mt, nt, k_tiles);
        let al: Tile<f32, { [BM, BN] }> = broadcast_scalar(alpha, const_shape![BM, BN]);
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, BN]) };
        let prev: Tile<f32, { [BM, BN] }> = unsafe { op.load([mt, nt]) };
        let y: Tile<f32, { [BM, BN] }> = prev + acc * al;
        op.store(y, [mt, nt]);
    }
}

pub use dense_fp4_kernels::{
    dense_gemm_fp8, dense_gemm_fp8_acc, dense_gemm_nvfp4, dense_gemm_nvfp4_acc, dense_quant_fp8_f16,
    dense_quant_nvfp4_f16, dense_quant_nvfp4_f32, dense_rms_quant_fp8, dense_rms_quant_nvfp4, dense_silu_mul_quant_fp8,
    dense_silu_mul_quant_nvfp4,
};

/// GEMM tile shape (`bm` tokens x `bn` weight rows x `bk` along K), load
/// pipeline depth `lat` (>= 1) and CTA order group `gm` (m tiles per group,
/// see `gemm_tile_coords`; 1 = row-major, 0 = auto: [`WIDE_GM`] when the
/// GEMM has at least [`WIDE_N_TILES`] n tiles, else 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiles {
    pub bm: usize,
    pub bn: usize,
    pub bk: usize,
    pub lat: usize,
    pub gm: usize,
}

/// Default NVFP4 GEMM tiles (sweep: `examples/dense_fp4_bench.rs`).
pub const NVFP4_TILES: Tiles = Tiles { bm: 128, bn: 128, bk: 128, lat: 3, gm: 0 };
/// Default FP8 GEMM tiles.
pub const FP8_TILES: Tiles = Tiles { bm: 128, bn: 128, bk: 64, lat: 4, gm: 0 };
/// Auto CTA order: m-tile group of wide GEMMs. Review 2.7.1 sweep
/// (`dense_fp4_bench`, 128x128 tiles, 8192 rows): gate_up 28672x4096 (224 n
/// tiles) FP8 375 -> 569 TF/s, NVFP4 813 -> 869 at `gm` 16 (the row-major
/// wave of ~170 CTAs streams the whole 117 MB FP8 weight through the 96 MB
/// L2 once per m tile). Narrow GEMMs (32-48 n tiles: o, down, qkv) keep the
/// weight resident anyway and lost 1-5% with grouping.
pub const WIDE_GM: usize = 16;
/// See [`WIDE_GM`].
pub const WIDE_N_TILES: usize = 128;

/// Small NVFP4 GEMM tiles of the built-in wave rule ([`gemm_tiles`]) with
/// their per-CTA cost relative to [`NVFP4_TILES`] (zw tunegemm sweep,
/// `examples/nemo_autotune_gemm.rs`, 2026-12-17). BK 256 halves the K
/// loop's trip count: 64x64 / 64x128 at BK 256 ran 8-26% faster than at
/// BK 128 at every row count <= 2048.
pub const NVFP4_SMALL: [(Tiles, f32); 2] = [
    (Tiles { bm: 64, bn: 64, bk: 256, lat: 4, gm: 0 }, 0.35),
    (Tiles { bm: 64, bn: 128, bk: 256, lat: 3, gm: 0 }, 0.55),
];
/// Small FP8 GEMM tiles of the wave rule (lat 5; lat 2 is 1.5-1.7x slower
/// on FP8).
pub const FP8_SMALL: [(Tiles, f32); 2] = [
    (Tiles { bm: 64, bn: 64, bk: 128, lat: 5, gm: 0 }, 0.4),
    (Tiles { bm: 64, bn: 128, bk: 64, lat: 5, gm: 0 }, 0.6),
];

/// Streaming multiprocessors of device 0 (170 on the RTX 5090).
pub fn sm_count() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        cutile::cuda_core::Context::new(0).ok().and_then(|c| c.multiprocessor_count().ok()).map_or(170, |n| n as usize)
    })
}

/// `GROUT_DENSE_FP4_SMALL=0` turns the small-`M` tiles off (A/B switch).
fn small_enabled() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("GROUT_DENSE_FP4_SMALL").map_or(true, |v| v.trim() != "0"))
}

/// Tiles [`gemm_nvfp4`] (`fp4`) / [`gemm_fp8`] use for an `[m, n]` output
/// with `k` reduction: the tuning record's entry for this shape and row
/// bucket ([`tuned`]), else [`builtin_gemm_tiles`].
///
/// Every choice only re-tiles the output: each element is the same K-tile
/// chain of MMAs, so the result is bit-identical to 128x128
/// (`tests/nemo_fp4_gemm.rs::small_m_tiles_bit_identical`).
pub fn gemm_tiles(fp4: bool, m: usize, n: usize, k: usize) -> Tiles {
    if !small_enabled() {
        return if fp4 { NVFP4_TILES } else { FP8_TILES };
    }
    if let Some(t) = tuned::table().gemm(fp4, m, n, k) {
        return t;
    }
    builtin_gemm_tiles(fp4, m, n, k)
}

/// Above this many rows the built-in rule keeps 128x128: small tiles still
/// win the odd wave-quantization case there, but by <= ~1% end to end, and
/// every switch is one more tile-choice run (server prewarm read; 41 instead
/// of 8 accuracy prewarm reads, 17.5 s instead of 2.6 s, without this cap).
pub const SMALL_MAX_M: usize = 2048;

/// The built-in tile rule (no records): the default 128x128 tile or one of
/// the small tiles ([`NVFP4_SMALL`] / [`FP8_SMALL`]), whichever has the
/// lowest wave-quantized cost `ceil(CTAs / SMs) * w` (ties: the larger tile).
///
/// The CTAs of a wave run concurrently, so a GEMM costs about its number of
/// waves times one CTA's K loop; a small tile's CTA costs `w` of a 128x128
/// one. So 64x64 wins only while it fits one wave (o / down to 128 rows on
/// 170 SMs), 64x128 while one wave of it beats one wave of 128x128 (o /
/// down to 320 rows, qkv to 192) and again wherever 128x128's last wave is
/// mostly empty (o / down at 641..1024 and 1281..1344 rows, qkv at
/// 385..640, ...: 3 waves of 64x128 cost 1.65 vs 2 of 128x128). Weights
/// fitted to the zw tunegemm sweep (cold-L2 back-to-back GPU time, all
/// four projections, 64-row buckets to 2048): summed over the buckets NVFP4
/// -4.7% vs the G1 rule (one-wave small tiles at BK 128; per-bucket best
/// -6.1%), FP8 -0.9% (best -2.0%). Before 2026-12-17 (G1) small tiles were
/// only used within one wave; at T = 384 / 512 they lost there (two waves of
/// 64-row tiles vs one of 128x128), which this cost model reproduces.
/// `GROUT_DENSE_FP4_SMALL=0` keeps 128x128 everywhere, records included
/// (A/B switch).
pub fn builtin_gemm_tiles(fp4: bool, m: usize, n: usize, k: usize) -> Tiles {
    let (def, small) = if fp4 { (NVFP4_TILES, &NVFP4_SMALL) } else { (FP8_TILES, &FP8_SMALL) };
    if !small_enabled() || n % def.bn != 0 || k % def.bk != 0 || m > SMALL_MAX_M {
        return def;
    }
    let sms = sm_count().max(1);
    let cost = |t: &Tiles, w: f32| ((n / t.bn) * m.div_ceil(t.bm)).div_ceil(sms) as f32 * w;
    let mut best = (cost(&def, 1.0), def);
    for &(t, w) in small.iter().rev() {
        if n % t.bn == 0 && k % t.bk == 0 && cost(&t, w) < best.0 {
            best = (cost(&t, w), t);
        }
    }
    best.1
}

/// The CTA order group for an `n`-wide GEMM with tiles `t`.
fn group_m(t: &Tiles, n: usize) -> usize {
    match t.gm {
        0 if n / t.bn >= WIDE_N_TILES => WIDE_GM,
        0 => 1,
        g => g,
    }
}
/// Quantizer tile: `QBR` rows x `QBK` columns per CTA (`K % QBK == 0`, the
/// contract on every quantizer input; the default tile of the large-`M`
/// paths, see [`quant_tile`] / [`silu_quant_tile`]).
pub const QBR: usize = 64;
pub const QBK: usize = 256;

/// Which quantizer a tile choice is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantKind {
    Nvfp4,
    Fp8,
}

/// `[rows, cols]` CTA tile of [`quantize_nvfp4`] / [`quantize_fp8`] for an
/// `m`-row input (PLAN_SHORT_READ_LATENCY G2). The tile only partitions the
/// work: every 16-block (NVFP4) or element (FP8) is quantized the same way,
/// so all tiles give the same bytes. `dense_fp4_bench --qtiles`, K = 4096,
/// us/call (2026-12-17): NVFP4 64x256 -> 16x256 at M = 128 / 140 / 256:
/// 7.9 -> 5.8, 9.8 -> 3.5, 5.0 -> 4.6 (64x256 wins from 384 rows on: 5.1 vs
/// 6.2, 8192 rows 50 vs 86); FP8 64x256 -> 16x128: 9.1 -> 2.4 (M = 128),
/// 9.7 -> 4.5 (1024), 40 -> 23 (8192).
pub fn quant_tile(kind: QuantKind, m: usize) -> (usize, usize) {
    quant_tile_k(kind, m, 4096)
}

/// [`quant_tile`] for a `k`-wide input (the tuning records are per width;
/// Nemotron-Decision's standalone quantizer input, the O input, is 4096 wide).
pub fn quant_tile_k(kind: QuantKind, m: usize, k: usize) -> (usize, usize) {
    tuned::table().quant(kind == QuantKind::Nvfp4, m, k).unwrap_or_else(|| builtin_quant_tile(kind, m))
}

/// [`quant_tile`] without the tuning records.
pub fn builtin_quant_tile(kind: QuantKind, m: usize) -> (usize, usize) {
    match kind {
        QuantKind::Nvfp4 if m <= 256 => (16, QBK),
        QuantKind::Nvfp4 => (QBR, QBK),
        // (8, 128) was -4% summed to 2048 rows in the zw tunegemm sweep (a
        // few us); kept at (16, 128) so the server prewarm stays complete.
        QuantKind::Fp8 => (16, 128),
    }
}

/// `[rows, cols]` CTA tile of the fused SwiGLU quantizers
/// ([`silu_mul_quantize_nvfp4`] / `_fp8`) for `m` rows (G2, same bytes for
/// any tile). `dense_fp4_bench --silu --sqtiles`, I = 14336, us/call: NVFP4
/// 64x256 -> 32x256 13.6 -> 10.4 (M = 128), 27.7 -> 15.1 (256), 43.9 -> 27.5
/// (512), 115 -> 89 (1024), 768 -> 630 (8192); FP8 64x256 -> 16x128 9.6 ->
/// 4.5 (128), 11.1 -> 6.7 (256), 13.6 -> 11.0 (512); in the engine (nsys)
/// FP8 16x128 lost at T = 1024 (355 -> 530 us per forward), so it stops at
/// 512 rows.
pub fn silu_quant_tile(kind: QuantKind, m: usize) -> (usize, usize) {
    silu_quant_tile_i(kind, m, 14336)
}

/// [`silu_quant_tile`] for output width `i` (Nemotron-Decision: 14336).
pub fn silu_quant_tile_i(kind: QuantKind, m: usize, i: usize) -> (usize, usize) {
    tuned::table().silu(kind == QuantKind::Nvfp4, m, i).unwrap_or_else(|| builtin_silu_quant_tile(kind, m))
}

/// [`silu_quant_tile`] without the tuning records.
pub fn builtin_silu_quant_tile(kind: QuantKind, _m: usize) -> (usize, usize) {
    match kind {
        // zw tunegemm sweep (cold-L2, row counts that are multiples of 64):
        // NVFP4 (16, 1024) looked 5-10% faster for 65..896 rows, but at odd
        // row counts it was 1.4x slower than (32, 256) (dense_fp4_bench, M =
        // 193 / 197), so NVFP4 keeps (32, 256). FP8 (8, 256) ties or beats
        // (16, 128) / (64, 256) at every row count tried, odd ones included
        // (-2.0% summed in the sweep).
        QuantKind::Nvfp4 => (32, QBK),
        QuantKind::Fp8 => (8, QBK),
    }
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("{name} failed: {e:?}")
}

fn dims2<T: cutile::DType>(t: &Tensor<T>) -> Result<(usize, usize)> {
    let s = t.shape();
    ensure!(s.len() == 2, "expected a 2-D tensor, got shape {s:?}");
    Ok((s[0] as usize, s[1] as usize))
}

/// Row bound of a length-independent launch (PLAN_ZERO_WARMUP_GRAPHS §2.1-2.2).
///
/// The tensors passed with it are fixed-capacity views (`cap` rows, a
/// multiple of 16, so the cuTile variant does not depend on the read
/// length); the grid covers `grid_m` rows (`<=` the views' rows); every CTA
/// whose first row is at or past the device value `d_t[0]` exits before
/// loading anything; tiles are chosen for `m` rows (the real length). Rows
/// in `d_t[0]..cap` of the outputs hold garbage from stale inputs (row
/// independent: rows below the bound are bit-identical to an exact-shape
/// launch over them).
#[derive(Clone, Copy)]
pub struct RowLimit<'a> {
    /// `[1]` i32 on the device: the number of valid rows.
    pub d_t: &'a Tensor<i32>,
    /// Rows the tile dispatch is chosen for.
    pub m: usize,
    /// Rows the grid covers.
    pub grid_m: usize,
}

/// A per-device `[1]` i32 tensor holding `i32::MAX` (no row bound): the
/// exact-shape API's `d_t`. Allocated once per device and leaked (its
/// context reference keeps the primary context, and so the pointer, alive).
fn unbounded_ptr(ctx: &ExecutionContext) -> Result<u64> {
    use cutile::cuda_async::device_operation::DeviceOp;
    static P: std::sync::Mutex<Vec<(usize, u64)>> = std::sync::Mutex::new(Vec::new());
    let dev = ctx.get_device_id();
    let mut p = P.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, ptr)) = p.iter().find(|(d, _)| *d == dev) {
        return Ok(ptr);
    }
    let t = cutile::api::copy_host_vec_to_device(&std::sync::Arc::new(vec![i32::MAX]))
        .sync_on(ctx.get_cuda_stream())
        .map_err(|e| anyhow!("dense_fp4: row-bound alloc failed: {e:?}"))?;
    let ptr = t.device_pointer().cu_deviceptr();
    std::mem::forget(t);
    p.push((dev, ptr));
    Ok(ptr)
}

/// A borrowed handle of a `d_t` tensor (for a kernel launch).
pub fn borrow_d_t(d_t: &Tensor<i32>) -> Tensor<i32> {
    unsafe { Tensor::<i32>::borrow_raw_parts(d_t.device_pointer().cu_deviceptr(), d_t.context().clone(), vec![1], vec![1]) }
}

/// The no-bound `d_t` (`[1]` = `i32::MAX`) of `like`'s device, for
/// exact-shape launches of kernels that take a row bound.
pub fn unbounded_d_t<T: cutile::DType>(ctx: &ExecutionContext, like: &Tensor<T>) -> Result<Tensor<i32>> {
    let p = unbounded_ptr(ctx)?;
    Ok(unsafe { Tensor::<i32>::borrow_raw_parts(p, like.context().clone(), vec![1], vec![1]) })
}

/// The `d_t` tensor, grid rows and tile rows of a launch over `m` view rows
/// (`like`: any tensor of the launch, for its context).
fn resolve<T: cutile::DType>(ctx: &ExecutionContext, like: &Tensor<T>, lim: Option<RowLimit>, m: usize) -> Result<(Tensor<i32>, usize, usize)> {
    match lim {
        Some(l) => {
            ensure!(l.grid_m <= m && l.m <= m, "dense_fp4: row limit (m {}, grid {}) past the {m}-row views", l.m, l.grid_m);
            ensure!(l.d_t.shape().iter().product::<i32>() >= 1, "dense_fp4: empty d_t");
            Ok((borrow_d_t(l.d_t), l.grid_m, l.m))
        }
        None => Ok((unbounded_d_t(ctx, like)?, m, m)),
    }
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
    quantize_nvfp4_lim(ctx, x, input_scale, codes, scales, None)
}

/// [`quantize_nvfp4`] with a [`RowLimit`] (`None` = exact shapes).
pub fn quantize_nvfp4_lim(
    ctx: &ExecutionContext,
    x: &Tensor<f16>,
    input_scale: f32,
    codes: &Tensor<f4e2m1fnx2>,
    scales: &Tensor<f8e4m3fn>,
    lim: Option<RowLimit>,
) -> Result<()> {
    let m = lim.map_or_else(|| x.shape().first().map_or(0, |&d| d as usize), |l| l.m);
    let (br, bk) = quant_tile_k(QuantKind::Nvfp4, m, x.shape().get(1).map_or(0, |&d| d as usize));
    quantize_nvfp4_tiles_lim(ctx, x, input_scale, codes, scales, br, bk, lim)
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
    quantize_nvfp4_tiles_lim(ctx, x, input_scale, codes, scales, br, bk, None)
}

/// [`quantize_nvfp4_tiles`] with a [`RowLimit`].
#[allow(clippy::too_many_arguments)]
pub fn quantize_nvfp4_tiles_lim(
    ctx: &ExecutionContext,
    x: &Tensor<f16>,
    input_scale: f32,
    codes: &Tensor<f4e2m1fnx2>,
    scales: &Tensor<f8e4m3fn>,
    br: usize,
    bk: usize,
    lim: Option<RowLimit>,
) -> Result<()> {
    let (m, k) = dims2(x)?;
    check_act_nvfp4(m, k, codes, scales)?;
    ensure!(k % bk == 0 && bk % 16 == 0, "NVFP4 quantize: K = {k} vs tile {bk}");
    let (dt, gm, _) = resolve(ctx, x, lim, m)?;
    if gm == 0 {
        return Ok(());
    }
    let grid = (gm.div_ceil(br) as u32, (k / bk) as u32, 1);
    let gens = vec![br.to_string(), bk.to_string(), (bk / 2).to_string(), (bk / 16).to_string()];
    unsafe { dense_quant_nvfp4_f16(codes, scales, x, input_scale, 6.0f32 * input_scale, &dt).generics(gens).grid(grid).execute(ctx) }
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
    quantize_fp8_lim(ctx, x, input_scale, codes, None)
}

/// [`quantize_fp8`] with a [`RowLimit`].
pub fn quantize_fp8_lim(ctx: &ExecutionContext, x: &Tensor<f16>, input_scale: f32, codes: &Tensor<f8e4m3fn>, lim: Option<RowLimit>) -> Result<()> {
    let m = lim.map_or_else(|| x.shape().first().map_or(0, |&d| d as usize), |l| l.m);
    let (br, bk) = quant_tile_k(QuantKind::Fp8, m, x.shape().get(1).map_or(0, |&d| d as usize));
    quantize_fp8_tiles_lim(ctx, x, input_scale, codes, br, bk, lim)
}

/// [`quantize_fp8`] with an explicit `[br, bk]` CTA tile (benchmarks).
pub fn quantize_fp8_tiles(ctx: &ExecutionContext, x: &Tensor<f16>, input_scale: f32, codes: &Tensor<f8e4m3fn>, br: usize, bk: usize) -> Result<()> {
    quantize_fp8_tiles_lim(ctx, x, input_scale, codes, br, bk, None)
}

/// [`quantize_fp8_tiles`] with a [`RowLimit`].
pub fn quantize_fp8_tiles_lim(
    ctx: &ExecutionContext,
    x: &Tensor<f16>,
    input_scale: f32,
    codes: &Tensor<f8e4m3fn>,
    br: usize,
    bk: usize,
    lim: Option<RowLimit>,
) -> Result<()> {
    let (m, k) = dims2(x)?;
    ensure!(k % QBK == 0, "FP8 quantize: K = {k} not a multiple of {QBK}");
    ensure!(k % bk == 0, "FP8 quantize: K = {k} vs tile {bk}");
    ensure!(dims2(codes)? == (m, k), "FP8 codes {:?}, want {m}x{k}", codes.shape());
    let (dt, gm, _) = resolve(ctx, x, lim, m)?;
    if gm == 0 {
        return Ok(());
    }
    let grid = (gm.div_ceil(br) as u32, (k / bk) as u32, 1);
    unsafe { dense_quant_fp8_f16(codes, x, input_scale, &dt).generics(vec![br.to_string(), bk.to_string()]).grid(grid).execute(ctx) }
        .map_err(kerr("dense_quant_fp8_f16"))?;
    Ok(())
}

/// Occupancy hint of the one-row-per-CTA fused RMSNorm quantizers for `m`
/// rows of width `h` (record, else 3): the default (1 CTA/SM, 255
/// registers) ran at 145 us for 8192 x 4096 NVFP4, occupancy 2 at 99 us
/// (4: 96-103 us); unfused RMSNorm + quantizer 182 us.
pub fn rms_occ(kind: QuantKind, m: usize, h: usize) -> i32 {
    // Occupancy 3 beat 2 at every row count of the zw tunegemm sweep
    // (64..8192 rows, H = 4096): NVFP4 -8% / FP8 -3% summed, -3..-18% per bucket.
    tuned::table().rms(kind == QuantKind::Nvfp4, m, h).unwrap_or(3)
}

/// Fused RMSNorm + NVFP4 quantization: f32 `x [M, H]`, weight `w [H]` ->
/// codes `[M, H/2]` + scales `[M, H/16]` of
/// `f16(w · x · rsqrt(mean(x²) + eps))` (one row per CTA).
pub fn rms_quantize_nvfp4(
    ctx: &ExecutionContext,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    eps: f32,
    input_scale: f32,
    codes: &Tensor<f4e2m1fnx2>,
    scales: &Tensor<f8e4m3fn>,
) -> Result<()> {
    rms_quantize_nvfp4_lim(ctx, x, w, eps, input_scale, codes, scales, None)
}

/// [`rms_quantize_nvfp4`] with a [`RowLimit`].
#[allow(clippy::too_many_arguments)]
pub fn rms_quantize_nvfp4_lim(
    ctx: &ExecutionContext,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    eps: f32,
    input_scale: f32,
    codes: &Tensor<f4e2m1fnx2>,
    scales: &Tensor<f8e4m3fn>,
    lim: Option<RowLimit>,
) -> Result<()> {
    let (m, h) = dims2(x)?;
    let occ = rms_occ(QuantKind::Nvfp4, lim.as_ref().map_or(m, |l| l.m), h);
    rms_quantize_nvfp4_occ_lim(ctx, x, w, eps, input_scale, codes, scales, occ, lim)
}

/// [`rms_quantize_nvfp4`] with an explicit occupancy hint (benchmarks / tuner).
#[allow(clippy::too_many_arguments)]
pub fn rms_quantize_nvfp4_occ(
    ctx: &ExecutionContext,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    eps: f32,
    input_scale: f32,
    codes: &Tensor<f4e2m1fnx2>,
    scales: &Tensor<f8e4m3fn>,
    occ: i32,
) -> Result<()> {
    rms_quantize_nvfp4_occ_lim(ctx, x, w, eps, input_scale, codes, scales, occ, None)
}

#[allow(clippy::too_many_arguments)]
fn rms_quantize_nvfp4_occ_lim(
    ctx: &ExecutionContext,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    eps: f32,
    input_scale: f32,
    codes: &Tensor<f4e2m1fnx2>,
    scales: &Tensor<f8e4m3fn>,
    occ: i32,
    lim: Option<RowLimit>,
) -> Result<()> {
    let (m, h) = dims2(x)?;
    check_act_nvfp4(m, h, codes, scales)?;
    ensure!(w.shape() == [h as i32], "RMSNorm weight {:?}, want [{h}]", w.shape());
    let (dt, gm, _) = resolve(ctx, x, lim, m)?;
    if gm == 0 {
        return Ok(());
    }
    let gens = vec![h.to_string(), (h / 2).to_string(), (h / 16).to_string()];
    unsafe {
        dense_rms_quant_nvfp4(codes, scales, x, w, 1.0f32 / h as f32, eps, input_scale, 6.0f32 * input_scale, &dt)
            .generics(gens)
            .grid((gm as u32, 1, 1))
            .compile_options(cutile::tile_kernel::CompileOptions::default().occupancy(occ))
            .execute(ctx)
    }
    .map_err(kerr("dense_rms_quant_nvfp4"))?;
    Ok(())
}

/// Fused RMSNorm + per-tensor FP8 quantization: `x [M, H]` -> codes `[M, H]`.
pub fn rms_quantize_fp8(ctx: &ExecutionContext, x: &Tensor<f32>, w: &Tensor<f32>, eps: f32, input_scale: f32, codes: &Tensor<f8e4m3fn>) -> Result<()> {
    rms_quantize_fp8_lim(ctx, x, w, eps, input_scale, codes, None)
}

/// [`rms_quantize_fp8`] with a [`RowLimit`].
pub fn rms_quantize_fp8_lim(
    ctx: &ExecutionContext,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    eps: f32,
    input_scale: f32,
    codes: &Tensor<f8e4m3fn>,
    lim: Option<RowLimit>,
) -> Result<()> {
    let (m, h) = dims2(x)?;
    let occ = rms_occ(QuantKind::Fp8, lim.as_ref().map_or(m, |l| l.m), h);
    rms_quantize_fp8_occ_lim(ctx, x, w, eps, input_scale, codes, occ, lim)
}

/// [`rms_quantize_fp8`] with an explicit occupancy hint (benchmarks / tuner).
pub fn rms_quantize_fp8_occ(ctx: &ExecutionContext, x: &Tensor<f32>, w: &Tensor<f32>, eps: f32, input_scale: f32, codes: &Tensor<f8e4m3fn>, occ: i32) -> Result<()> {
    rms_quantize_fp8_occ_lim(ctx, x, w, eps, input_scale, codes, occ, None)
}

#[allow(clippy::too_many_arguments)]
fn rms_quantize_fp8_occ_lim(
    ctx: &ExecutionContext,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    eps: f32,
    input_scale: f32,
    codes: &Tensor<f8e4m3fn>,
    occ: i32,
    lim: Option<RowLimit>,
) -> Result<()> {
    let (m, h) = dims2(x)?;
    ensure!(h % QBK == 0, "FP8 RMSNorm quantize: H = {h} not a multiple of {QBK}");
    ensure!(dims2(codes)? == (m, h), "FP8 codes {:?}, want {m}x{h}", codes.shape());
    ensure!(w.shape() == [h as i32], "RMSNorm weight {:?}, want [{h}]", w.shape());
    let (dt, gm, _) = resolve(ctx, x, lim, m)?;
    if gm == 0 {
        return Ok(());
    }
    unsafe {
        dense_rms_quant_fp8(codes, x, w, 1.0f32 / h as f32, eps, input_scale, &dt)
            .generics(vec![h.to_string()])
            .grid((gm as u32, 1, 1))
            .compile_options(cutile::tile_kernel::CompileOptions::default().occupancy(occ))
            .execute(ctx)
    }
    .map_err(kerr("dense_rms_quant_fp8"))?;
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
    silu_mul_quantize_nvfp4_lim(ctx, gu, input_scale, codes, scales, None)
}

/// [`silu_mul_quantize_nvfp4`] with a [`RowLimit`].
pub fn silu_mul_quantize_nvfp4_lim(
    ctx: &ExecutionContext,
    gu: &Tensor<f32>,
    input_scale: f32,
    codes: &Tensor<f4e2m1fnx2>,
    scales: &Tensor<f8e4m3fn>,
    lim: Option<RowLimit>,
) -> Result<()> {
    let m = lim.map_or_else(|| gu.shape().first().map_or(0, |&d| d as usize), |l| l.m);
    let (br, bk) = silu_quant_tile_i(QuantKind::Nvfp4, m, gu.shape().get(1).map_or(0, |&d| d as usize) / 2);
    silu_mul_quantize_nvfp4_tiles_lim(ctx, gu, input_scale, codes, scales, br, bk, lim)
}

/// [`silu_mul_quantize_nvfp4`] with an explicit `[br, bk]` CTA tile.
#[allow(clippy::too_many_arguments)]
pub fn silu_mul_quantize_nvfp4_tiles(
    ctx: &ExecutionContext,
    gu: &Tensor<f32>,
    input_scale: f32,
    codes: &Tensor<f4e2m1fnx2>,
    scales: &Tensor<f8e4m3fn>,
    br: usize,
    bk: usize,
) -> Result<()> {
    silu_mul_quantize_nvfp4_tiles_lim(ctx, gu, input_scale, codes, scales, br, bk, None)
}

/// [`silu_mul_quantize_nvfp4_tiles`] with a [`RowLimit`].
#[allow(clippy::too_many_arguments)]
pub fn silu_mul_quantize_nvfp4_tiles_lim(
    ctx: &ExecutionContext,
    gu: &Tensor<f32>,
    input_scale: f32,
    codes: &Tensor<f4e2m1fnx2>,
    scales: &Tensor<f8e4m3fn>,
    br: usize,
    bk: usize,
    lim: Option<RowLimit>,
) -> Result<()> {
    let (m, i2) = dims2(gu)?;
    let k = i2 / 2;
    ensure!(i2 % 2 == 0 && k % QBK == 0, "silu-mul quantize: 2I = {i2} (I must be a multiple of {QBK})");
    ensure!(k % bk == 0 && bk % 16 == 0, "silu-mul quantize: I = {k} vs tile {bk}");
    check_act_nvfp4(m, k, codes, scales)?;
    let (dt, gm, _) = resolve(ctx, gu, lim, m)?;
    if gm == 0 {
        return Ok(());
    }
    let grid = (gm.div_ceil(br) as u32, (k / bk) as u32, 1);
    let gens = vec![br.to_string(), bk.to_string(), (bk / 2).to_string(), (bk / 16).to_string()];
    unsafe {
        dense_silu_mul_quant_nvfp4(codes, scales, gu, input_scale, 6.0f32 * input_scale, (k / bk) as i32, &dt)
            .generics(gens)
            .grid(grid)
            .execute(ctx)
    }
    .map_err(kerr("dense_silu_mul_quant_nvfp4"))?;
    Ok(())
}

/// Fused SwiGLU + per-tensor FP8 quantization: `gu [M, 2I]` -> codes `[M, I]`.
pub fn silu_mul_quantize_fp8(ctx: &ExecutionContext, gu: &Tensor<f32>, input_scale: f32, codes: &Tensor<f8e4m3fn>) -> Result<()> {
    silu_mul_quantize_fp8_lim(ctx, gu, input_scale, codes, None)
}

/// [`silu_mul_quantize_fp8`] with a [`RowLimit`].
pub fn silu_mul_quantize_fp8_lim(ctx: &ExecutionContext, gu: &Tensor<f32>, input_scale: f32, codes: &Tensor<f8e4m3fn>, lim: Option<RowLimit>) -> Result<()> {
    let m = lim.map_or_else(|| gu.shape().first().map_or(0, |&d| d as usize), |l| l.m);
    let (br, bk) = silu_quant_tile_i(QuantKind::Fp8, m, gu.shape().get(1).map_or(0, |&d| d as usize) / 2);
    silu_mul_quantize_fp8_tiles_lim(ctx, gu, input_scale, codes, br, bk, lim)
}

/// [`silu_mul_quantize_fp8`] with an explicit `[br, bk]` CTA tile.
pub fn silu_mul_quantize_fp8_tiles(ctx: &ExecutionContext, gu: &Tensor<f32>, input_scale: f32, codes: &Tensor<f8e4m3fn>, br: usize, bk: usize) -> Result<()> {
    silu_mul_quantize_fp8_tiles_lim(ctx, gu, input_scale, codes, br, bk, None)
}

/// [`silu_mul_quantize_fp8_tiles`] with a [`RowLimit`].
pub fn silu_mul_quantize_fp8_tiles_lim(
    ctx: &ExecutionContext,
    gu: &Tensor<f32>,
    input_scale: f32,
    codes: &Tensor<f8e4m3fn>,
    br: usize,
    bk: usize,
    lim: Option<RowLimit>,
) -> Result<()> {
    let (m, i2) = dims2(gu)?;
    let k = i2 / 2;
    ensure!(i2 % 2 == 0 && k % QBK == 0, "silu-mul quantize: 2I = {i2} (I must be a multiple of {QBK})");
    ensure!(k % bk == 0, "silu-mul quantize: I = {k} vs tile {bk}");
    ensure!(dims2(codes)? == (m, k), "FP8 codes {:?}, want {m}x{k}", codes.shape());
    let (dt, gm, _) = resolve(ctx, gu, lim, m)?;
    if gm == 0 {
        return Ok(());
    }
    let grid = (gm.div_ceil(br) as u32, (k / bk) as u32, 1);
    unsafe {
        dense_silu_mul_quant_fp8(codes, gu, input_scale, (k / bk) as i32, &dt)
            .generics(vec![br.to_string(), bk.to_string()])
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
    gemm_nvfp4_lim(ctx, out, a_codes, a_scales, w, alpha, accumulate, None)
}

/// [`gemm_nvfp4`] with a [`RowLimit`].
#[allow(clippy::too_many_arguments)]
pub fn gemm_nvfp4_lim(
    ctx: &ExecutionContext,
    out: &Tensor<f32>,
    a_codes: &Tensor<f4e2m1fnx2>,
    a_scales: &Tensor<f8e4m3fn>,
    w: &Nvfp4Weight,
    alpha: f32,
    accumulate: bool,
    lim: Option<RowLimit>,
) -> Result<()> {
    let m = lim.map_or_else(|| out.shape().first().map_or(0, |&d| d as usize), |l| l.m);
    gemm_nvfp4_tiles_lim(ctx, out, a_codes, a_scales, w, alpha, accumulate, gemm_tiles(true, m, w.n, w.k), lim)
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
    gemm_nvfp4_tiles_lim(ctx, out, a_codes, a_scales, w, alpha, accumulate, t, None)
}

/// [`gemm_nvfp4_tiles`] with a [`RowLimit`].
#[allow(clippy::too_many_arguments)]
pub fn gemm_nvfp4_tiles_lim(
    ctx: &ExecutionContext,
    out: &Tensor<f32>,
    a_codes: &Tensor<f4e2m1fnx2>,
    a_scales: &Tensor<f8e4m3fn>,
    w: &Nvfp4Weight,
    alpha: f32,
    accumulate: bool,
    t: Tiles,
    lim: Option<RowLimit>,
) -> Result<()> {
    let (m, n) = dims2(out)?;
    let k = w.k;
    ensure!(n == w.n, "NVFP4 gemm: out has {n} columns, weight {} rows", w.n);
    ensure!(k % t.bk == 0 && n % t.bn == 0, "NVFP4 gemm: N = {n} / K = {k} vs tiles {t:?}");
    check_act_nvfp4(m, k, a_codes, a_scales)?;
    ensure!(dims2(&w.codes)? == (n, k / 2) && dims2(&w.scales)? == (n, k / 16), "NVFP4 weight shape mismatch");
    let (_, gm, _) = resolve(ctx, out, lim, m)?;
    if gm == 0 {
        return Ok(());
    }
    let grid = ((n / t.bn) as u32, gm.div_ceil(t.bm) as u32, 1);
    let gens = vec![
        t.bm.to_string(),
        t.bn.to_string(),
        t.bk.to_string(),
        (t.bk / 2).to_string(),
        (t.bk / 16).to_string(),
        t.lat.to_string(),
        group_m(&t, n).to_string(),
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
    gemm_fp8_lim(ctx, out, a, w, alpha, accumulate, None)
}

/// [`gemm_fp8`] with a [`RowLimit`].
pub fn gemm_fp8_lim(
    ctx: &ExecutionContext,
    out: &Tensor<f32>,
    a: &Tensor<f8e4m3fn>,
    w: &Fp8Weight,
    alpha: f32,
    accumulate: bool,
    lim: Option<RowLimit>,
) -> Result<()> {
    let m = lim.map_or_else(|| out.shape().first().map_or(0, |&d| d as usize), |l| l.m);
    gemm_fp8_tiles_lim(ctx, out, a, w, alpha, accumulate, gemm_tiles(false, m, w.n, w.k), lim)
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
    gemm_fp8_tiles_lim(ctx, out, a, w, alpha, accumulate, t, None)
}

/// [`gemm_fp8_tiles`] with a [`RowLimit`].
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp8_tiles_lim(
    ctx: &ExecutionContext,
    out: &Tensor<f32>,
    a: &Tensor<f8e4m3fn>,
    w: &Fp8Weight,
    alpha: f32,
    accumulate: bool,
    t: Tiles,
    lim: Option<RowLimit>,
) -> Result<()> {
    let (m, n) = dims2(out)?;
    let k = w.k;
    ensure!(n == w.n, "FP8 gemm: out has {n} columns, weight {} rows", w.n);
    ensure!(k % t.bk == 0 && n % t.bn == 0 && t.bk % 32 == 0, "FP8 gemm: N = {n} / K = {k} vs tiles {t:?}");
    ensure!(dims2(a)? == (m, k), "FP8 gemm: activation {:?}, want {m}x{k}", a.shape());
    ensure!(dims2(&w.codes)? == (n, k), "FP8 weight shape mismatch");
    let (_, gm, _) = resolve(ctx, out, lim, m)?;
    if gm == 0 {
        return Ok(());
    }
    let grid = ((n / t.bn) as u32, gm.div_ceil(t.bm) as u32, 1);
    let gens = vec![t.bm.to_string(), t.bn.to_string(), t.bk.to_string(), (t.bk / 32).to_string(), t.lat.to_string(), group_m(&t, n).to_string()];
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
