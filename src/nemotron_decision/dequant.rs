//! Load-time weight dequantization to f16 (PLAN §3 P1 item 3). Owner: loader
//! agent (P1 A).
//!
//! Device kernels:
//! - [`nvfp4_to_f16`]: ModelOpt NVFP4 (`weight` U8 `[N, K/2]`, two E2M1 codes
//!   per byte, low nibble = even column; `weight_scale` e4m3 `[N, K/16]`;
//!   f32 `weight_scale_2`) → f16 `[N, K]`, rounded once:
//!   `f16(f32(code * e4m3_scale) * weight_scale_2)`. `code * e4m3_scale` is
//!   exact in f32 (2 + 4 significant bits), so this is the plan's
//!   `f16(code * e4m3_scale * weight_scale_2)` evaluated left to right with a
//!   single f32 rounding before the f16 one. This is also ModelOpt's
//!   `fp4_dequantize` (Triton `fast=True`) order. ModelOpt's eager
//!   `NVFP4QTensor.dequantize` instead forms `f32(e4m3_scale * weight_scale_2)`
//!   first; the orders differ in f32 but give bit-identical f16 for every
//!   element of this checkpoint (P0 `REFERENCE_QUANT.md` §2.1, measured on all
//!   139 modules; `tests/nemo_dequant.rs` re-checks sampled rows).
//!   [`NVFP4_SCALE_FIRST`] selects the order.
//! - [`fp8_to_f16`]: e4m3 `[N, K]` × f32 per-tensor `weight_scale` →
//!   `f16(f32(code) * weight_scale)` (one rounding), the frozen P0 contract
//!   (`REFERENCE_QUANT.md` §2.2; 0.46% of FP8 weights become f16 subnormals,
//!   none flush to zero). ModelOpt's eager `FP8QTensor.dequantize(f16)` would
//!   round the scale to f16 first; that differs in ~22-61% of values and is not
//!   what the oracle does.
//!
//! Host references ([`nvfp4_row_host`], [`fp8_row_host`], [`e4m3_to_f32`],
//! [`f32_to_e4m3`], [`E2M1`]) decode straight from checkpoint bytes with the
//! same rounding order; tests compare bit-exactly.

// The DSL needs a tile bound before a scalar `if` assigns it in both arms.
#![allow(unused_assignments)]

use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;

#[cutile::module]
pub mod nemo_dequant_kernels {
    use cutile::core::*;

    /// NVFP4 `[N, K]` → f16, `f16((code * e4m3) * g2)`, or with
    /// `SCALE_FIRST == 1` `f16(code * (e4m3 * g2))`. Grid: (N / BR, K / BK).
    #[cutile::entry(print_ir = false)]
    unsafe fn nemo_nvfp4_to_f16<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32, const SCALE_FIRST: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g2: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let packed: Tile<f4e2m1fnx2, { [BR, BKP] }> = w.partition(const_shape![BR, BKP]).load([pid.0, pid.1]);
        let codes: Tile<f4e2m1fn, { [BR, BK] }> = packed.unpack(const_shape![BR, BK]);
        let wv: Tile<f32, { [BR, BK] }> = convert_tile(codes);
        let sc8: Tile<f8e4m3fn, { [BR, BKS] }> = s.partition(const_shape![BR, BKS]).load([pid.0, pid.1]);
        let sc: Tile<f32, { [BR, BKS] }> = convert_tile(sc8);
        let g: Tile<f32, { [BR, BKS] }> = broadcast_scalar(g2, const_shape![BR, BKS]);
        let w3: Tile<f32, { [BR, BKS, 16] }> = wv.reshape(const_shape![BR, BKS, 16]);
        let mut y: Tile<f32, { [BR, BKS, 16] }> = constant(0.0f32, const_shape![BR, BKS, 16]);
        if SCALE_FIRST == 1 {
            let sg: Tile<f32, { [BR, BKS] }> = sc * g;
            let sg3: Tile<f32, { [BR, BKS, 1] }> = sg.reshape(const_shape![BR, BKS, 1]);
            y = w3 * sg3.broadcast(const_shape![BR, BKS, 16]);
        } else {
            let sc3: Tile<f32, { [BR, BKS, 1] }> = sc.reshape(const_shape![BR, BKS, 1]);
            let g3: Tile<f32, { [BR, BKS, 1] }> = g.reshape(const_shape![BR, BKS, 1]);
            let cs: Tile<f32, { [BR, BKS, 16] }> = w3 * sc3.broadcast(const_shape![BR, BKS, 16]);
            y = cs * g3.broadcast(const_shape![BR, BKS, 16]);
        }
        let y16: Tile<f16, { [BR, BK] }> = convert_tile(y.reshape(const_shape![BR, BK]));
        let mut op = unsafe { out.partition_full_mut(const_shape![BR, BK]) };
        op.store(y16, [pid.0, pid.1]);
    }

    /// FP8 e4m3 `[N, K]` → f16, `f16(f32(code) * ws)`. Grid: (N / BR, K / BK).
    #[cutile::entry(print_ir = false)]
    unsafe fn nemo_fp8_to_f16<const BR: i32, const BK: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        ws: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c8: Tile<f8e4m3fn, { [BR, BK] }> = w.partition(const_shape![BR, BK]).load([pid.0, pid.1]);
        let c: Tile<f32, { [BR, BK] }> = convert_tile(c8);
        let s: Tile<f32, { [BR, BK] }> = broadcast_scalar(ws, const_shape![BR, BK]);
        let y16: Tile<f16, { [BR, BK] }> = convert_tile(c * s);
        let mut op = unsafe { out.partition_full_mut(const_shape![BR, BK]) };
        op.store(y16, [pid.0, pid.1]);
    }
}

pub use nemo_dequant_kernels::{nemo_fp8_to_f16, nemo_nvfp4_to_f16};

/// `false`: `f16((code * e4m3) * weight_scale_2)` (plan / Triton order);
/// `true`: `f16(code * (e4m3 * weight_scale_2))` (ModelOpt eager order).
pub const NVFP4_SCALE_FIRST: bool = false;

/// Tile rows / columns of the dequant kernels: N must be a multiple of
/// [`DQ_BR`] and K of [`DQ_BK`] (every projection of this model: N in
/// {1024, 4096, 14336}, K in {4096, 14336}).
pub const DQ_BR: usize = 32;
pub const DQ_BK: usize = 128;

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("{name} failed: {e:?}")
}

fn dims<T: cutile::DType>(t: &Tensor<T>) -> Vec<usize> {
    t.shape().iter().map(|&d| d as usize).collect()
}

/// NVFP4 → f16 into `out` `[n, k]` (any device view, e.g. a row slice of a
/// fused weight). `w` `[n, k/2]`, `s` `[n, k/16]`. Asynchronous on `ctx`.
pub fn nvfp4_to_f16(
    ctx: &ExecutionContext,
    out: &Tensor<f16>,
    w: &Tensor<f4e2m1fnx2>,
    s: &Tensor<f8e4m3fn>,
    weight_scale_2: f32,
) -> Result<()> {
    nvfp4_to_f16_order(ctx, out, w, s, weight_scale_2, NVFP4_SCALE_FIRST)
}

/// [`nvfp4_to_f16`] with an explicit rounding order (tests compare both).
pub fn nvfp4_to_f16_order(
    ctx: &ExecutionContext,
    out: &Tensor<f16>,
    w: &Tensor<f4e2m1fnx2>,
    s: &Tensor<f8e4m3fn>,
    weight_scale_2: f32,
    scale_first: bool,
) -> Result<()> {
    let od = dims(out);
    ensure!(od.len() == 2, "nvfp4_to_f16: out must be 2-D, got {od:?}");
    let (n, k) = (od[0], od[1]);
    ensure!(dims(w) == [n, k / 2], "nvfp4_to_f16: w {:?} for out [{n}, {k}]", dims(w));
    ensure!(dims(s) == [n, k / 16], "nvfp4_to_f16: s {:?} for out [{n}, {k}]", dims(s));
    ensure!(n % DQ_BR == 0 && k % DQ_BK == 0, "nvfp4_to_f16: [{n}, {k}] not a multiple of [{DQ_BR}, {DQ_BK}]");
    unsafe {
        nemo_nvfp4_to_f16(out, w, s, weight_scale_2)
            .generics(vec![
                DQ_BR.to_string(),
                DQ_BK.to_string(),
                (DQ_BK / 2).to_string(),
                (DQ_BK / 16).to_string(),
                (scale_first as i32).to_string(),
            ])
            .grid(((n / DQ_BR) as u32, (k / DQ_BK) as u32, 1))
            .execute(ctx)
    }
    .map(|_| ())
    .map_err(kerr("nemo_nvfp4_to_f16"))
}

/// FP8 e4m3 → f16 into `out` `[n, k]`; `w` `[n, k]`. Asynchronous on `ctx`.
pub fn fp8_to_f16(ctx: &ExecutionContext, out: &Tensor<f16>, w: &Tensor<f8e4m3fn>, weight_scale: f32) -> Result<()> {
    let od = dims(out);
    ensure!(od.len() == 2, "fp8_to_f16: out must be 2-D, got {od:?}");
    let (n, k) = (od[0], od[1]);
    ensure!(dims(w) == [n, k], "fp8_to_f16: w {:?} for out [{n}, {k}]", dims(w));
    ensure!(n % DQ_BR == 0 && k % DQ_BK == 0, "fp8_to_f16: [{n}, {k}] not a multiple of [{DQ_BR}, {DQ_BK}]");
    unsafe {
        nemo_fp8_to_f16(out, w, weight_scale)
            .generics(vec![DQ_BR.to_string(), DQ_BK.to_string()])
            .grid(((n / DQ_BR) as u32, (k / DQ_BK) as u32, 1))
            .execute(ctx)
    }
    .map(|_| ())
    .map_err(kerr("nemo_fp8_to_f16"))
}

// ---- Host references ---------------------------------------------------------

/// E2M1 code (4 bits, sign in bit 3) → value.
pub const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// OCP e4m3fn (bias 7, no infinities, 0x7f/0xff NaN, max 448) → f32.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f32;
    if e == 15 && b & 7 == 7 {
        return f32::NAN;
    }
    if e == 0 {
        sign * m / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

/// The 127 non-negative finite e4m3 values, ascending (index = code).
fn e4m3_table() -> &'static [f32; 127] {
    static T: std::sync::OnceLock<[f32; 127]> = std::sync::OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| e4m3_to_f32(i as u8)))
}

/// f32 → e4m3fn, round to nearest even, saturating to ±448 (PTX
/// `cvt.rn.satfinite.e4m3x2.f32`, torch `.to(float8_e4m3fn)` after a clamp).
/// NaN → 0x7f.
pub fn f32_to_e4m3(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    let t = e4m3_table();
    if a >= 448.0 {
        return sign | 0x7e;
    }
    // First code with value >= a.
    let hi = t.partition_point(|&v| v < a);
    if hi == 0 {
        return sign;
    }
    let lo = hi - 1;
    if t[hi] == a {
        return sign | hi as u8;
    }
    let (dl, dh) = (a - t[lo], t[hi] - a);
    let code = if dl < dh {
        lo
    } else if dh < dl {
        hi
    } else if lo % 2 == 0 {
        lo
    } else {
        hi
    };
    sign | code as u8
}

/// One NVFP4 row (`packed` `K/2` bytes, `scales` `K/16` e4m3 bytes) → f16,
/// same rounding as the device kernel for `scale_first`.
pub fn nvfp4_row_host(packed: &[u8], scales: &[u8], weight_scale_2: f32, scale_first: bool) -> Vec<f16> {
    let k = packed.len() * 2;
    assert_eq!(scales.len() * 16, k);
    (0..k)
        .map(|j| {
            let b = packed[j / 2];
            let code = if j % 2 == 0 { b & 0xf } else { b >> 4 };
            let s = e4m3_to_f32(scales[j / 16]);
            let c = E2M1[code as usize];
            let v = if scale_first { c * (s * weight_scale_2) } else { (c * s) * weight_scale_2 };
            f16::from_f32(v)
        })
        .collect()
}

/// One FP8 row (e4m3 bytes) → f16 `f16(f32(code) * weight_scale)`.
pub fn fp8_row_host(codes: &[u8], weight_scale: f32) -> Vec<f16> {
    codes.iter().map(|&b| f16::from_f32(e4m3_to_f32(b) * weight_scale)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_roundtrip_and_rounding() {
        for b in 0u8..=0xff {
            let v = e4m3_to_f32(b);
            if v.is_nan() {
                continue;
            }
            let back = f32_to_e4m3(v);
            // -0 and +0 both decode to 0.
            if v == 0.0 {
                assert_eq!(back & 0x7f, 0);
            } else {
                assert_eq!(back, b, "code {b:#x} value {v}");
            }
        }
        assert_eq!(e4m3_to_f32(0x7e), 448.0);
        assert_eq!(e4m3_to_f32(0x01), 2f32.powi(-9));
        assert_eq!(f32_to_e4m3(1e6), 0x7e);
        assert_eq!(f32_to_e4m3(-1e6), 0xfe);
        // Ties to even: 1.0625 is halfway between 1.0 (0x38) and 1.125 (0x39).
        assert_eq!(f32_to_e4m3(1.0625), 0x38);
        assert_eq!(f32_to_e4m3(1.1875), 0x3a);
        // Below half the smallest subnormal -> 0; exactly half -> 0 (even).
        assert_eq!(f32_to_e4m3(2f32.powi(-10)), 0);
        assert_eq!(f32_to_e4m3(2f32.powi(-10) * 1.01), 1);
        assert_eq!(f32_to_e4m3(3.0 * 2f32.powi(-10)), 2);
    }
}
