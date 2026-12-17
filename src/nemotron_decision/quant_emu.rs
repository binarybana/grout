//! Activation fake-quantization for the checkpoint-emulated arithmetic mode
//! (PLAN §2b/§2d: W4A4 / W8A8 emulated as quantize → dequantize of each
//! projection input before the f16 GEMM). Owner: loader agent (P1 A).
//!
//! Semantics (ModelOpt 0.48 QAT fake-quant, the arithmetic the checkpoint was
//! distilled with; re-checked against the P0 contract `REFERENCE_QUANT.md`):
//!
//! NVFP4 (`fp4_fake_quant_block` + `nvfp4_scalar_quant`), block of 16
//! consecutive input features of one row, static global
//! `gs = input_scale` (= `global_amax / (6 * 448)`):
//! 1. `amax = max |x|` over the block (f32 of the f16 input);
//! 2. `s8 = e4m3_rne(min(amax / f32(6 * gs), 448))` (IEEE divide);
//!    `scale = f32(s8) * gs`;
//! 3. `scale == 0` (all-zero block, or e4m3 underflow) → the block is +0;
//! 4. `a = |x| / scale` (IEEE divide), rounded to E2M1 magnitudes with
//!    ModelOpt's thresholds — ties to even: `a <= 0.25 → 0`, `< 0.75 → 0.5`,
//!    `<= 1.25 → 1`, `< 1.75 → 1.5`, `<= 2.5 → 2`, `< 3.5 → 3`, `<= 5 → 4`,
//!    else 6 (saturation);
//! 5. `y = q * scale` in f32, sign restored by `x >= 0 ? y : -y`, rounded to f16.
//!
//! FP8 per-tensor, static `s = input_scale`: `q = e4m3_rne(clamp(x / s, -448,
//! 448))` (IEEE divide), `y = f16(f32(q) * s)`. This is the frozen P0 division
//! form; ModelOpt's training form `x * (448 / amax)`, `amax = 448 s`, differs
//! in ~4e-6 of codes on real activations.
//!
//! Both match `REFERENCE_QUANT.md` §3 (agent Q, frozen 2026-12-16) exactly;
//! the NVFP4 steps above are its §3.1 steps 1-7.
//!
//! Kernels never write their input (cuTile same-tensor load+store hazard):
//! `out` must be a different buffer of the same shape as `x`.

use super::dequant::{E2M1, e4m3_to_f32, f32_to_e4m3};
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;

#[cutile::module]
pub mod nemo_quant_emu_kernels {
    use cutile::core::*;

    /// NVFP4 fake-quant of `[BR, BK]` tiles (16-wide blocks along K).
    /// Grid: (ceil(rows / BR), K / BK).
    #[cutile::entry(print_ir = false)]
    unsafe fn nemo_fake_quant_nvfp4<const BR: i32, const BK: i32, const BKS: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        gs: f32,
        six_gs: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let xh: Tile<f16, { [BR, BK] }> = x.partition(const_shape![BR, BK]).load([pid.0, pid.1]);
        let xf: Tile<f32, { [BR, BK] }> = convert_tile(xh);
        let x3: Tile<f32, { [BR, BKS, 16] }> = xf.reshape(const_shape![BR, BKS, 16]);
        let ax: Tile<f32, { [BR, BKS, 16] }> = absf(x3);
        let amax: Tile<f32, { [BR, BKS] }> = reduce_max(ax, 2i32);
        let d6: Tile<f32, { [BR, BKS] }> = broadcast_scalar(six_gs, const_shape![BR, BKS]);
        let lim: Tile<f32, { [BR, BKS] }> = constant(448.0f32, const_shape![BR, BKS]);
        let sraw: Tile<f32, { [BR, BKS] }> = min_tile(amax / d6, lim);
        let s8: Tile<f8e4m3fn, { [BR, BKS] }> = convert_tile(sraw);
        let s8f: Tile<f32, { [BR, BKS] }> = convert_tile(s8);
        let g: Tile<f32, { [BR, BKS] }> = broadcast_scalar(gs, const_shape![BR, BKS]);
        let sc: Tile<f32, { [BR, BKS] }> = s8f * g;
        let sc3: Tile<f32, { [BR, BKS, 16] }> = sc.reshape(const_shape![BR, BKS, 1]).broadcast(const_shape![BR, BKS, 16]);
        let zero3f: Tile<f32, { [BR, BKS, 16] }> = constant(0.0f32, const_shape![BR, BKS, 16]);
        let one3: Tile<f32, { [BR, BKS, 16] }> = constant(1.0f32, const_shape![BR, BKS, 16]);
        let is_zero3: Tile<bool, { [BR, BKS, 16] }> = eq_tile(sc3, zero3f);
        let safe3: Tile<f32, { [BR, BKS, 16] }> = select(is_zero3, one3, sc3);
        let a: Tile<f32, { [BR, BKS, 16] }> = ax / safe3;
        let c025: Tile<f32, { [BR, BKS, 16] }> = constant(0.25f32, const_shape![BR, BKS, 16]);
        let c075: Tile<f32, { [BR, BKS, 16] }> = constant(0.75f32, const_shape![BR, BKS, 16]);
        let c125: Tile<f32, { [BR, BKS, 16] }> = constant(1.25f32, const_shape![BR, BKS, 16]);
        let c175: Tile<f32, { [BR, BKS, 16] }> = constant(1.75f32, const_shape![BR, BKS, 16]);
        let c250: Tile<f32, { [BR, BKS, 16] }> = constant(2.5f32, const_shape![BR, BKS, 16]);
        let c350: Tile<f32, { [BR, BKS, 16] }> = constant(3.5f32, const_shape![BR, BKS, 16]);
        let c500: Tile<f32, { [BR, BKS, 16] }> = constant(5.0f32, const_shape![BR, BKS, 16]);
        let v0: Tile<f32, { [BR, BKS, 16] }> = constant(0.0f32, const_shape![BR, BKS, 16]);
        let v05: Tile<f32, { [BR, BKS, 16] }> = constant(0.5f32, const_shape![BR, BKS, 16]);
        let v1: Tile<f32, { [BR, BKS, 16] }> = constant(1.0f32, const_shape![BR, BKS, 16]);
        let v15: Tile<f32, { [BR, BKS, 16] }> = constant(1.5f32, const_shape![BR, BKS, 16]);
        let v2: Tile<f32, { [BR, BKS, 16] }> = constant(2.0f32, const_shape![BR, BKS, 16]);
        let v3: Tile<f32, { [BR, BKS, 16] }> = constant(3.0f32, const_shape![BR, BKS, 16]);
        let v4: Tile<f32, { [BR, BKS, 16] }> = constant(4.0f32, const_shape![BR, BKS, 16]);
        let v6: Tile<f32, { [BR, BKS, 16] }> = constant(6.0f32, const_shape![BR, BKS, 16]);
        // Innermost first: a <= 5 → 4 else 6, ..., a <= 0.25 → 0.
        let q: Tile<f32, { [BR, BKS, 16] }> = select(le_tile(a, c500), v4, v6);
        let q: Tile<f32, { [BR, BKS, 16] }> = select(lt_tile(a, c350), v3, q);
        let q: Tile<f32, { [BR, BKS, 16] }> = select(le_tile(a, c250), v2, q);
        let q: Tile<f32, { [BR, BKS, 16] }> = select(lt_tile(a, c175), v15, q);
        let q: Tile<f32, { [BR, BKS, 16] }> = select(le_tile(a, c125), v1, q);
        let q: Tile<f32, { [BR, BKS, 16] }> = select(lt_tile(a, c075), v05, q);
        let q: Tile<f32, { [BR, BKS, 16] }> = select(le_tile(a, c025), v0, q);
        let y: Tile<f32, { [BR, BKS, 16] }> = q * safe3;
        let y: Tile<f32, { [BR, BKS, 16] }> = select(ge_tile(x3, v0), y, negf(y));
        let y: Tile<f32, { [BR, BKS, 16] }> = select(is_zero3, v0, y);
        let y16: Tile<f16, { [BR, BK] }> = convert_tile(y.reshape(const_shape![BR, BK]));
        let mut op = unsafe { out.partition_full_mut(const_shape![BR, BK]) };
        op.store(y16, [pid.0, pid.1]);
    }

    /// FP8 per-tensor fake-quant: `f16(f32(e4m3(clamp(x / s))) * s)`.
    /// Grid: (ceil(rows / BR), K / BK).
    #[cutile::entry(print_ir = false)]
    unsafe fn nemo_fake_quant_fp8<const BR: i32, const BK: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        input_scale: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let xh: Tile<f16, { [BR, BK] }> = x.partition(const_shape![BR, BK]).load([pid.0, pid.1]);
        let xf: Tile<f32, { [BR, BK] }> = convert_tile(xh);
        let s: Tile<f32, { [BR, BK] }> = broadcast_scalar(input_scale, const_shape![BR, BK]);
        let lim: Tile<f32, { [BR, BK] }> = constant(448.0f32, const_shape![BR, BK]);
        let nlim: Tile<f32, { [BR, BK] }> = constant(-448.0f32, const_shape![BR, BK]);
        let v: Tile<f32, { [BR, BK] }> = min_tile(max_tile(xf / s, nlim), lim);
        let c8: Tile<f8e4m3fn, { [BR, BK] }> = convert_tile(v);
        let cf: Tile<f32, { [BR, BK] }> = convert_tile(c8);
        let y16: Tile<f16, { [BR, BK] }> = convert_tile(cf * s);
        let mut op = unsafe { out.partition_full_mut(const_shape![BR, BK]) };
        op.store(y16, [pid.0, pid.1]);
    }
}

pub use nemo_quant_emu_kernels::{nemo_fake_quant_fp8, nemo_fake_quant_nvfp4};

/// One projection input's activation quantization (static scale from the
/// checkpoint), shared by the loader, the engine (emulated and native modes)
/// and the fake-quant kernels.
///
/// Equality compares `input_scale` bit for bit (`to_bits`): two inputs
/// share one quantized copy only if their scales are bit-identical (no
/// `0.0 == -0.0` / NaN surprises).
#[derive(Clone, Copy, Debug)]
pub enum ActQuant {
    /// BF16 module: no activation quantization.
    None,
    /// NVFP4 W4A4: block-16 e4m3 scales under the static global `input_scale`.
    Nvfp4 { input_scale: f32 },
    /// FP8 W8A8 per-tensor e4m3 with the static `input_scale`.
    Fp8 { input_scale: f32 },
}

impl PartialEq for ActQuant {
    fn eq(&self, o: &Self) -> bool {
        match (self, o) {
            (ActQuant::None, ActQuant::None) => true,
            (ActQuant::Nvfp4 { input_scale: a }, ActQuant::Nvfp4 { input_scale: b }) => a.to_bits() == b.to_bits(),
            (ActQuant::Fp8 { input_scale: a }, ActQuant::Fp8 { input_scale: b }) => a.to_bits() == b.to_bits(),
            _ => false,
        }
    }
}

impl Eq for ActQuant {}

impl ActQuant {
    /// The static input scale (`None` for BF16).
    pub fn input_scale(&self) -> Option<f32> {
        match *self {
            ActQuant::None => None,
            ActQuant::Nvfp4 { input_scale } | ActQuant::Fp8 { input_scale } => Some(input_scale),
        }
    }

    /// Checks that a quantized input has a usable scale (finite and > 0;
    /// a zero scale divides by zero in the quantizers).
    pub fn validate(&self) -> Result<()> {
        if let Some(s) = self.input_scale() {
            ensure!(s.is_finite() && s > 0.0, "input_scale {s} must be finite and positive ({self:?})");
        }
        Ok(())
    }
}

/// Row tile of the fake-quant kernels: rows are processed in multiples of
/// [`EMU_BR`] (rows past `rows` up to the next multiple, and within `x`'s
/// extent, are also written). K must be a multiple of [`EMU_BK`].
pub const EMU_BR: usize = 16;
pub const EMU_BK: usize = 64;

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("{name} failed: {e:?}")
}

/// Fake-quantizes rows `0..rows` of `x` (`[>= rows, k]` f16) into `out`
/// (same shape, a different buffer). Asynchronous on `ctx`.
pub fn fake_quant(ctx: &ExecutionContext, q: ActQuant, x: &Tensor<f16>, out: &Tensor<f16>, rows: usize) -> Result<()> {
    let xs: Vec<usize> = x.shape().iter().map(|&d| d as usize).collect();
    let os: Vec<usize> = out.shape().iter().map(|&d| d as usize).collect();
    ensure!(xs.len() == 2 && xs == os, "fake_quant: x {xs:?} / out {os:?} must be equal 2-D shapes");
    ensure!(rows <= xs[0], "fake_quant: {rows} rows > x rows {}", xs[0]);
    let k = xs[1];
    ensure!(k % EMU_BK == 0, "fake_quant: K = {k} not a multiple of {EMU_BK}");
    ensure!(
        x.device_pointer().cu_deviceptr() != out.device_pointer().cu_deviceptr(),
        "fake_quant: in-place is not supported (out must differ from x)"
    );
    q.validate()?;
    if rows == 0 {
        return Ok(());
    }
    let grid = (rows.div_ceil(EMU_BR) as u32, (k / EMU_BK) as u32, 1);
    match q {
        ActQuant::None => anyhow::bail!("fake_quant: called for a BF16 (unquantized) input"),
        ActQuant::Nvfp4 { input_scale } => unsafe {
            nemo_fake_quant_nvfp4(out, x, input_scale, 6.0f32 * input_scale)
                .generics(vec![EMU_BR.to_string(), EMU_BK.to_string(), (EMU_BK / 16).to_string()])
                .grid(grid)
                .execute(ctx)
                .map(|_| ())
                .map_err(kerr("nemo_fake_quant_nvfp4"))
        },
        ActQuant::Fp8 { input_scale } => {
            unsafe {
                nemo_fake_quant_fp8(out, x, input_scale)
                    .generics(vec![EMU_BR.to_string(), EMU_BK.to_string()])
                    .grid(grid)
                    .execute(ctx)
                    .map(|_| ())
                    .map_err(kerr("nemo_fake_quant_fp8"))
            }
        }
    }
}

// ---- Host references -----------------------------------------------------------

/// ModelOpt's E2M1 magnitude rounding of `a = |x| / scale` (ties to even,
/// saturating at 6). Returns the E2M1 magnitude code 0..=7.
pub fn e2m1_round_code(a: f32) -> u8 {
    if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    }
}

/// One quantized NVFP4 activation block: the e4m3 scale byte, the signed
/// E2M1 codes (bit 3 = sign, ModelOpt packing order), and the f16 fake-quant
/// output.
#[derive(Clone, Debug, PartialEq)]
pub struct Nvfp4Block {
    pub scale_e4m3: u8,
    pub codes: [u8; 16],
    pub y: [f16; 16],
}

/// Host NVFP4 activation quantization of one 16-value block.
pub fn nvfp4_block_host(x: &[f32], input_scale: f32) -> Nvfp4Block {
    assert_eq!(x.len(), 16);
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let s8 = f32_to_e4m3((amax / (6.0f32 * input_scale)).min(448.0));
    let scale = e4m3_to_f32(s8) * input_scale;
    let mut codes = [0u8; 16];
    let mut y = [f16::from_f32(0.0); 16];
    if scale == 0.0 {
        return Nvfp4Block { scale_e4m3: s8, codes, y };
    }
    for i in 0..16 {
        let c = e2m1_round_code(x[i].abs() / scale);
        let v = E2M1[c as usize] * scale;
        let neg = !(x[i] >= 0.0);
        codes[i] = c | if neg { 8 } else { 0 };
        y[i] = f16::from_f32(if neg { -v } else { v });
    }
    Nvfp4Block { scale_e4m3: s8, codes, y }
}

/// Host NVFP4 fake-quant of row-major `x` (`k` columns).
pub fn fake_quant_nvfp4_host(x: &[f16], k: usize, input_scale: f32) -> Vec<f16> {
    assert_eq!(k % 16, 0);
    let mut out = Vec::with_capacity(x.len());
    let mut buf = [0f32; 16];
    for blk in x.chunks_exact(16) {
        for (b, v) in buf.iter_mut().zip(blk) {
            *b = v.to_f32();
        }
        out.extend_from_slice(&nvfp4_block_host(&buf, input_scale).y);
    }
    out
}

/// Host FP8 fake-quant: the e4m3 code and f16 output of one value.
pub fn fp8_value_host(x: f32, input_scale: f32) -> (u8, f16) {
    let c = f32_to_e4m3((x / input_scale).clamp(-448.0, 448.0));
    (c, f16::from_f32(e4m3_to_f32(c) * input_scale))
}

pub fn fake_quant_fp8_host(x: &[f16], input_scale: f32) -> Vec<f16> {
    x.iter().map(|v| fp8_value_host(v.to_f32(), input_scale).1).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e2m1_ties_to_even() {
        let want = [(0.25, 0.0), (0.2500001, 0.5), (0.75, 1.0), (1.25, 1.0), (1.75, 2.0), (2.5, 2.0), (3.5, 4.0), (5.0, 4.0), (5.01, 6.0), (100.0, 6.0)];
        for (a, q) in want {
            assert_eq!(E2M1[e2m1_round_code(a) as usize], q, "a = {a}");
        }
    }

    #[test]
    fn zero_block_and_saturation() {
        let b = nvfp4_block_host(&[0.0; 16], 0.01);
        assert_eq!(b.scale_e4m3, 0);
        assert!(b.y.iter().all(|v| v.to_f32() == 0.0));
        // A block whose amax maps above 448 * 6 * gs saturates the scale at
        // 448 and the codes at 6.
        let mut x = [1.0f32; 16];
        x[0] = 1e4;
        let b = nvfp4_block_host(&x, 1e-3);
        assert_eq!(b.scale_e4m3, 0x7e);
        assert_eq!(b.codes[0], 7);
        assert_eq!(b.y[0].to_f32(), f16::from_f32(6.0 * 448.0 * 1e-3).to_f32());
    }
}
