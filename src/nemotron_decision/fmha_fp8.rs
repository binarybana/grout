//! FP8 (e4m3) attention (review 2.7.3; opt-in: `--attn fp8` /
//! `GROUT_NEMO_ATTN=fp8`, meant for native mode's long reads).
//!
//! Non-causal GQA attention with both products on the sm_120 block-scaled
//! (MXFP8) tensor-core MMA, f32 accumulation, and the same online softmax
//! as the f16 kernel (`kernels::fmha_prefill_causal_mapped`, CAUSAL = 0):
//!
//! - **QKᵀ**: Q and K are e4m3 with one power-of-two (e8m0) scale per token
//!   per 32 head dims (the MX block layout, so the scales ride in the MMA for
//!   free), both rotated by the 128 x 128 Hadamard matrix `H` first
//!   (`(qH)·(kH)ᵀ = 128 q·k`, the 1/128 is folded into the score scale;
//!   `GROUT_NEMO_ATTN_ROT=0` turns it off). The rotation spreads the few
//!   large RoPE channels over all 128 dims, so a 32-dim block no longer has
//!   one outlier setting the scale for 31 small values. Q, K and V are
//!   quantized once per layer ([`launch_quant`], 0.16 ms at 8K).
//! - **PV**: `P · 2^8` as e4m3 (P ≤ 1, so codes ≤ 256 and values down to
//!   2^-14 stay normal) with a constant 2^-8 block scale; V e4m3 with one
//!   e8m0 scale per (32 keys, channel).
//!
//! Scale choice: an e8m0 scale is `2^ceil(log2(amax / 448))` per block, so
//! every code is within e4m3's ±448 and the relative rounding error is that
//! of e4m3 itself (2^-4) for all values above `amax · 2^-15`; finer or
//! non-power-of-two scales would only move the saturation / subnormal
//! edges. The row sum `l` uses the f32 `p` (as FA3).
//!
//! Variants measured (dequant mode, 59 questions, KL vs the f16 kernel; see
//! `TODO.md` "Review round, FP8 attention"): this kernel 9.0e-4 at 412
//! TFLOP/s (f16: 220); without the rotation 1.21e-3 (and clearly worse in
//! native mode). Dropped: f16 P·V (1.28e-3, 269 TFLOP/s), a second e4m3
//! term for Q (1.23e-3, 343 TFLOP/s) or K (8.0e-4, 288 TFLOP/s), K
//! smoothing (subtracting the per-channel K mean: 4.0e-3, worse), Q
//! quantized inside each attention CTA (the rotation MMA there: 308
//! TFLOP/s).
//!
//! Layouts: Q f16 `[T, nq, D]`; K/V f16 `[nkv, T, D]` (the engine arena);
//! Q codes `[T, nq, D]` + scales `[T, nq, D/32]`; K codes `[nkv, T, D]` +
//! scales `[nkv, T, D/32]`; V codes `[nkv, T, D]` + scales
//! `[nkv, ceil(T/32), D]`.

use anyhow::{Result, anyhow, bail, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext, value};
use cutile::cuda_core::{f8e4m3fn, f8e8m0fnu};
use cutile::tensor::{IntoPartition, Tensor};
use cutile::tile_kernel::{CompileOptions, TileKernel};

/// Attention arithmetic (engine option).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnPrecision {
    /// f16 Q/K/V, f16 MMAs.
    F16,
    /// e4m3 QKᵀ and PV (block-scaled MMA, this module).
    Fp8,
    /// FP8 for reads of at least `min_tokens` tokens (the longest single read of a packed batch), f16 below
    /// (the default, with [`AUTO_MIN_TOKENS`]): long reads are attention-bound and FP8 attention makes them
    /// 1.2x (8K) to 1.75x (128K) faster at native-noise accuracy; short reads gain ~2% and keep f16.
    Auto { min_tokens: usize },
}

/// Default threshold of [`AttnPrecision::Auto`] (`GROUT_NEMO_ATTN_FP8_MIN`).
pub const AUTO_MIN_TOKENS: usize = 8192;

impl Default for AttnPrecision {
    fn default() -> Self {
        Self::Auto { min_tokens: auto_min_from_env() }
    }
}

/// `GROUT_NEMO_ATTN_FP8_MIN` (tokens; unset = [`AUTO_MIN_TOKENS`]).
pub fn auto_min_from_env() -> usize {
    std::env::var("GROUT_NEMO_ATTN_FP8_MIN").ok().and_then(|s| s.parse().ok()).unwrap_or(AUTO_MIN_TOKENS)
}

impl AttnPrecision {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "f16" => Ok(Self::F16),
            "fp8" => Ok(Self::Fp8),
            "auto" => Ok(Self::default()),
            _ => Err(anyhow!("unknown attention precision `{s}` (auto, f16 or fp8)")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Fp8 => "fp8",
            Self::Auto { .. } => "auto",
        }
    }

    /// `GROUT_NEMO_ATTN` (unset or empty = auto).
    pub fn from_env() -> Result<Self> {
        match std::env::var("GROUT_NEMO_ATTN") {
            Ok(s) if !s.is_empty() => Self::parse(&s),
            _ => Ok(Self::default()),
        }
    }

    /// The precision an engine in `mode` runs: `Auto` means f16 outside native mode (dequant-f16 is the
    /// closest-to-BF16 mode, emulated the native reference); explicit `F16` / `Fp8` are kept.
    pub fn for_mode(self, mode: crate::nemotron_decision::config::ArithMode) -> Self {
        match self {
            Self::Auto { .. } if mode != crate::nemotron_decision::config::ArithMode::Native => Self::F16,
            a => a,
        }
    }

    /// Whether a forward whose longest single read has `span` tokens uses FP8 attention.
    pub fn fp8_for(self, span: usize) -> bool {
        match self {
            Self::F16 => false,
            Self::Fp8 => true,
            Self::Auto { min_tokens } => span >= min_tokens,
        }
    }

    /// Whether any read of up to `cap` tokens can use FP8 attention (sizes the FP8 arena buffers).
    pub fn may_use_fp8(self, cap: usize) -> bool {
        self.fp8_for(cap)
    }

    /// Display form, with the auto threshold.
    pub fn describe(self) -> String {
        match self {
            Self::Auto { min_tokens } => format!("auto (fp8 for reads >= {min_tokens} tokens)"),
            _ => self.name().to_string(),
        }
    }
}

pub const D: usize = 128;
/// Head-dim blocks per scale (MX block = 32).
pub const DS: usize = D / 32;
/// Query rows / key columns per tile.
pub const BM: usize = 64;
pub const BN: usize = 64;
/// K/V load pipeline depth.
pub const LAT: usize = 2;

#[cutile::module]
pub mod nemo_fmha_fp8_kernels {
    use cutile::core::*;

    /// e4m3 codes and e8m0 scales of `R` blocks of 32 values (one per row):
    /// `scale = 2^ceil(log2(amax / 448))`, `code = e4m3(clamp(x / scale))`.
    fn mx8_rows<const R: i32>(v: Tile<f32, { [R, 32] }>) -> (Tile<f8e4m3fn, { [R, 32] }>, Tile<f8e8m0fnu, { [R, 1] }>) {
        let tiny: Tile<f32, { [R, 1] }> = constant(1.0e-30f32, const_shape![R, 1]);
        let inv448: Tile<f32, { [R, 1] }> = constant(0.002232142857f32, const_shape![R, 1]);
        let one_s: Tile<f32, { [R, 1] }> = constant(1.0f32, const_shape![R, 1]);
        let lim: Tile<f32, { [R, 32] }> = constant(448.0f32, const_shape![R, 32]);
        let nlim: Tile<f32, { [R, 32] }> = constant(-448.0f32, const_shape![R, 32]);
        let bm: Tile<f32, { [R] }> = reduce_max(absf(v), 1i32);
        let bm: Tile<f32, { [R, 1] }> = max_tile(bm.reshape(const_shape![R, 1]), tiny);
        let sc8: Tile<f8e8m0fnu, { [R, 1] }> = ftof(bm * inv448, rounding::PositiveInf);
        let scf: Tile<f32, { [R, 1] }> = convert_tile(sc8);
        let inv: Tile<f32, { [R, 1] }> = one_s / scf;
        let y: Tile<f32, { [R, 32] }> = v * inv.broadcast(const_shape![R, 32]);
        let y: Tile<f32, { [R, 32] }> = min_tile(max_tile(y, nlim), lim);
        let code: Tile<f8e4m3fn, { [R, 32] }> = convert_tile(y);
        (code, sc8)
    }

    /// K and V of one `[BT]`-token block of one kv head to e4m3:
    /// K scales per (token, 32 dims), V scales per (32 tokens, channel).
    /// Grid: (ceil(T / BT), nkv). `R = BT·D/32`, `DS = D/32`, `VB = BT/32`.
    /// `t_len` = T as f32 (no divisibility hint: one variant for every
    /// length): `k`/`v` may be capacity views whose rows past T hold stale
    /// data; those rows are quantized as zeros (what an out-of-bounds load of
    /// an exact-length view reads), so the codes and scales are those of the
    /// exact-length launch.
    #[cutile::entry(print_ir = false)]
    unsafe fn nemo_kv_quant_fp8<const BT: i32, const D: i32, const R: i32, const DS: i32, const VB: i32, const ROT: i32>(
        k8: &Tensor<f8e4m3fn, { [-1, -1, D] }>,
        ks: &Tensor<f8e8m0fnu, { [-1, -1, DS] }>,
        v8: &Tensor<f8e4m3fn, { [-1, -1, D] }>,
        vs: &Tensor<f8e8m0fnu, { [-1, -1, D] }>,
        k: &Tensor<f16, { [-1, -1, D] }>,
        v: &Tensor<f16, { [-1, -1, D] }>,
        had: &Tensor<f16, { [D, D] }>,
        t_len: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t_len: i32 = convert_scalar(t_len);
        // Row mask of the last block (built only there, see the two branches).
        let rows: Tile<i32, { [BT] }> = iota(const_shape![BT]);
        let rows: Tile<i32, { [1, BT, 1] }> =
            broadcast_scalar(pid.0 * BT, const_shape![1, BT, 1]) + rows.reshape(const_shape![1, BT, 1]);
        let t_col: Tile<i32, { [1, BT, 1] }> = t_len.broadcast(const_shape![1, BT, 1]);
        let live_col: Tile<bool, { [1, BT, 1] }> = lt_tile(rows, t_col);
        let kt: Tile<f16, { [1, BT, D] }> = k.partition(const_shape![1, BT, D]).load([pid.1, pid.0, 0i32]);
        let mut kf: Tile<f32, { [1, BT, D] }> = convert_tile(kt);
        if ROT == 1i32 {
            let ht: Tile<f16, { [D, D] }> = had.partition(const_shape![D, D]).load([0i32, 0i32]);
            let k16: Tile<f16, { [BT, D] }> = kt.reshape(const_shape![BT, D]);
            let z: Tile<f32, { [BT, D] }> = constant(0.0f32, const_shape![BT, D]);
            let kr: Tile<f32, { [BT, D] }> = mma(k16, ht, z);
            kf = kr.reshape(const_shape![1, BT, D]);
        }
        if (pid.0 + 1i32) * BT > t_len {
            let live: Tile<bool, { [1, BT, D] }> = live_col.broadcast(const_shape![1, BT, D]);
            let zero_f: Tile<f32, { [1, BT, D] }> = constant(0.0f32, const_shape![1, BT, D]);
            kf = select(live, kf, zero_f);
        }
        let kf: Tile<f32, { [R, 32] }> = kf.reshape(const_shape![R, 32]);
        let (kc, ksc): (Tile<f8e4m3fn, { [R, 32] }>, Tile<f8e8m0fnu, { [R, 1] }>) = mx8_rows::<R>(kf);
        let kc: Tile<f8e4m3fn, { [1, BT, D] }> = kc.reshape(const_shape![1, BT, D]);
        let ksc: Tile<f8e8m0fnu, { [1, BT, DS] }> = ksc.reshape(const_shape![1, BT, DS]);
        let mut k8p = unsafe { k8.partition_full_mut(const_shape![1, BT, D]) };
        k8p.store(kc, [pid.1, pid.0, 0i32]);
        let mut ksp = unsafe { ks.partition_full_mut(const_shape![1, BT, DS]) };
        ksp.store(ksc, [pid.1, pid.0, 0i32]);

        let vt: Tile<f16, { [1, BT, D] }> = v.partition(const_shape![1, BT, D]).load([pid.1, pid.0, 0i32]);
        let mut vf: Tile<f32, { [1, BT, D] }> = convert_tile(vt);
        if (pid.0 + 1i32) * BT > t_len {
            let live: Tile<bool, { [1, BT, D] }> = live_col.broadcast(const_shape![1, BT, D]);
            let zero_f: Tile<f32, { [1, BT, D] }> = constant(0.0f32, const_shape![1, BT, D]);
            vf = select(live, vf, zero_f);
        }
        let vf: Tile<f32, { [VB, 32, D] }> = vf.reshape(const_shape![VB, 32, D]);
        let tiny: Tile<f32, { [VB, D] }> = constant(1.0e-30f32, const_shape![VB, D]);
        let inv448: Tile<f32, { [VB, D] }> = constant(0.002232142857f32, const_shape![VB, D]);
        let one_s: Tile<f32, { [VB, D] }> = constant(1.0f32, const_shape![VB, D]);
        let lim: Tile<f32, { [VB, 32, D] }> = constant(448.0f32, const_shape![VB, 32, D]);
        let nlim: Tile<f32, { [VB, 32, D] }> = constant(-448.0f32, const_shape![VB, 32, D]);
        let am: Tile<f32, { [VB, D] }> = reduce_max(absf(vf), 1i32);
        let am: Tile<f32, { [VB, D] }> = max_tile(am, tiny);
        let vsc: Tile<f8e8m0fnu, { [VB, D] }> = ftof(am * inv448, rounding::PositiveInf);
        let vscf: Tile<f32, { [VB, D] }> = convert_tile(vsc);
        let inv: Tile<f32, { [VB, D] }> = one_s / vscf;
        let inv3: Tile<f32, { [VB, 1, D] }> = inv.reshape(const_shape![VB, 1, D]);
        let y: Tile<f32, { [VB, 32, D] }> = vf * inv3.broadcast(const_shape![VB, 32, D]);
        let y: Tile<f32, { [VB, 32, D] }> = min_tile(max_tile(y, nlim), lim);
        let vc: Tile<f8e4m3fn, { [VB, 32, D] }> = convert_tile(y);
        let vc: Tile<f8e4m3fn, { [1, BT, D] }> = vc.reshape(const_shape![1, BT, D]);
        let vsc: Tile<f8e8m0fnu, { [1, VB, D] }> = vsc.reshape(const_shape![1, VB, D]);
        let mut v8p = unsafe { v8.partition_full_mut(const_shape![1, BT, D]) };
        v8p.store(vc, [pid.1, pid.0, 0i32]);
        let mut vsp = unsafe { vs.partition_full_mut(const_shape![1, VB, D]) };
        vsp.store(vsc, [pid.1, pid.0, 0i32]);
    }

    /// Q of one `[BT]`-token block of one q head to e4m3 (scales per token
    /// per 32 dims), rotated by the Hadamard matrix first with `ROT = 1`.
    /// Grid: (ceil(T / BT), nq). `R = BT·D/32`.
    #[cutile::entry(print_ir = false)]
    unsafe fn nemo_q_quant_fp8<const BT: i32, const D: i32, const R: i32, const DS: i32, const ROT: i32>(
        q8: &Tensor<f8e4m3fn, { [-1, -1, D] }>,
        qs: &Tensor<f8e8m0fnu, { [-1, -1, DS] }>,
        q: &Tensor<f16, { [-1, -1, D] }>,
        had: &Tensor<f16, { [D, D] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let qt: Tile<f16, { [BT, 1, D] }> = q.partition(const_shape![BT, 1, D]).load([pid.0, pid.1, 0i32]);
        let mut qf: Tile<f32, { [BT, 1, D] }> = convert_tile(qt);
        if ROT == 1i32 {
            let ht: Tile<f16, { [D, D] }> = had.partition(const_shape![D, D]).load([0i32, 0i32]);
            let q16: Tile<f16, { [BT, D] }> = qt.reshape(const_shape![BT, D]);
            let z: Tile<f32, { [BT, D] }> = constant(0.0f32, const_shape![BT, D]);
            let qr: Tile<f32, { [BT, D] }> = mma(q16, ht, z);
            qf = qr.reshape(const_shape![BT, 1, D]);
        }
        let qf: Tile<f32, { [R, 32] }> = qf.reshape(const_shape![R, 32]);
        let (qc, qsc): (Tile<f8e4m3fn, { [R, 32] }>, Tile<f8e8m0fnu, { [R, 1] }>) = mx8_rows::<R>(qf);
        let qc: Tile<f8e4m3fn, { [BT, 1, D] }> = qc.reshape(const_shape![BT, 1, D]);
        let qsc: Tile<f8e8m0fnu, { [BT, 1, DS] }> = qsc.reshape(const_shape![BT, 1, DS]);
        let mut q8p = unsafe { q8.partition_full_mut(const_shape![BT, 1, D]) };
        q8p.store(qc, [pid.0, pid.1, 0i32]);
        let mut qsp = unsafe { qs.partition_full_mut(const_shape![BT, 1, DS]) };
        qsp.store(qsc, [pid.0, pid.1, 0i32]);
    }

    /// Non-causal GQA attention, e4m3 QKᵀ and PV on the MXFP8 MMA. One CTA
    /// = BM query rows of one q head (mapped output `[BM, 1, D]` over
    /// (q_tiles, q_heads)). `BNS = BN/32`.
    #[cutile::entry(print_ir=false,
                       unchecked_accesses=false,
                       optimization_hints = (
                         sm_120 = (max_divisibility=16,),
                       ))]
    fn nemo_fmha_fp8<
        const BM: i32,
        const BN: i32,
        const D: i32,
        const DS: i32,
        const BNS: i32,
        const EVEN_K: i32,
        const LATENCY: i32,
        const MAP_SHAPE: [i32; 3],
    >(
        mut out: MappedPartitionMut<f16, { [BM, 1, D] }, MAP_SHAPE>,
        q8: &Tensor<f8e4m3fn, { [-1, -1, D] }>,
        qs: &Tensor<f8e8m0fnu, { [-1, -1, DS] }>,
        k8: &Tensor<f8e4m3fn, { [-1, -1, D] }>,
        ks: &Tensor<f8e8m0fnu, { [-1, -1, DS] }>,
        v8: &Tensor<f8e4m3fn, { [-1, -1, D] }>,
        vs: &Tensor<f8e8m0fnu, { [-1, -1, D] }>,
        qk_scale: f32,
        query_group_size: i32,
        kv_len: f32,
    ) {
        // f32: no divisibility hint (one variant for every length).
        let kv_len: i32 = convert_scalar(kv_len);
        let two: Tile<f32, { [] }> = constant(2.0f32, const_shape![]);
        let log2: f32 = tile_to_scalar(log(two));
        let qk_scale_log2: f32 = qk_scale / log2;
        let qk_scale_tile: Tile<f32, { [BM, BN] }> = qk_scale_log2.broadcast(const_shape![BM, BN]);
        let qk_scale_col: Tile<f32, { [BM, 1] }> = qk_scale_log2.broadcast(const_shape![BM, 1]);
        let offs_n_tile: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let offs_n_tile: Tile<i32, { [BM, BN] }> = offs_n_tile.reshape(const_shape![1, BN]).broadcast(const_shape![BM, BN]);
        let kv_len_tile: Tile<i32, { [BM, BN] }> = kv_len.broadcast(const_shape![BM, BN]);
        let mask_false: Tile<f32, { [BM, BN] }> =
            constant(0.0f32, const_shape![BM, BN]) - constant(1.0e30f32, const_shape![BM, BN]);
        let mask_true: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        let max_mag: Tile<f32, { [BM, 1] }> = constant(1.0e30f32, const_shape![BM, 1]);
        let k_full_tiles: i32 = kv_len / BN;
        let p_mul: Tile<f32, { [BM, BN] }> = constant(256.0f32, const_shape![BM, BN]);
        let p_sc_f: Tile<f32, { [BM, BNS] }> = constant(0.00390625f32, const_shape![BM, BNS]);
        let p_sc: Tile<f8e8m0fnu, { [BM, BNS] }> = ftof(p_sc_f, rounding::PositiveInf);

        let q_part = q8.partition(const_shape![BM, 1, D]);
        let qs_part = qs.partition(const_shape![BM, 1, DS]);
        let k_part = k8.partition(const_shape![1, BN, D]);
        let ks_part = ks.partition(const_shape![1, BN, DS]);
        let v_part = v8.partition(const_shape![1, BN, D]);
        let vs_part = vs.partition(const_shape![1, BNS, D]);

        for index in out.iter_indices() {
            let [q_m_idx, q_head_idx, _d0] = index.coords();
            let kv_head_idx = q_head_idx / query_group_size;

            let mut m_i: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]) - max_mag;
            let mut l_i: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]);
            let mut acc: Tile<f32, { [BM, D] }> = constant(0.0f32, const_shape![BM, D]);

            let tq: Tile<f8e4m3fn, { [BM, 1, D] }> = q_part.load([q_m_idx, q_head_idx, 0i32]);
            let tq: Tile<f8e4m3fn, { [BM, D] }> = tq.reshape(const_shape![BM, D]);
            let tqs: Tile<f8e8m0fnu, { [BM, 1, DS] }> = qs_part.load([q_m_idx, q_head_idx, 0i32]);
            let tqs: Tile<f8e8m0fnu, { [BM, DS] }> = tqs.reshape(const_shape![BM, DS]);

            let tc: i32 = (kv_len + BN - 1i32) / BN;
            for j in 0i32..tc {
                let k_tile: Tile<f8e4m3fn, { [1, BN, D] }> = k_part.load_pipelined::<LATENCY>([kv_head_idx, j, 0i32]);
                let k_tile: Tile<f8e4m3fn, { [BN, D] }> = k_tile.reshape(const_shape![BN, D]);
                let k_t: Tile<f8e4m3fn, { [D, BN] }> = k_tile.transpose();
                let ks_tile: Tile<f8e8m0fnu, { [1, BN, DS] }> = ks_part.load_pipelined::<LATENCY>([kv_head_idx, j, 0i32]);
                let ks_tile: Tile<f8e8m0fnu, { [BN, DS] }> = ks_tile.reshape(const_shape![BN, DS]);
                let ks_t: Tile<f8e8m0fnu, { [DS, BN] }> = ks_tile.transpose();
                let mut qk: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
                qk = mmaf_scaled(tq, k_t, qk, tqs, ks_t);

                if EVEN_K == 0i32 && j >= k_full_tiles {
                    let offs_n: Tile<i32, { [BM, BN] }> = broadcast_scalar(j * BN, const_shape![BM, BN]) + offs_n_tile;
                    let mask: Tile<bool, { [BM, BN] }> = lt_tile(offs_n, kv_len_tile);
                    qk = qk + select(mask, mask_true, mask_false);
                }

                let qk_max: Tile<f32, { [BM] }> = reduce_max(qk, 1i32);
                let qk_max_col: Tile<f32, { [BM, 1] }> = qk_max.reshape(const_shape![BM, 1]);
                let qk_max_scaled: Tile<f32, { [BM, 1] }> = qk_max_col * qk_scale_col;
                let m_ij: Tile<f32, { [BM, 1] }> = max_tile(m_i, qk_max_scaled);
                let qk = qk * qk_scale_tile - m_ij.broadcast(const_shape![BM, BN]);
                let p: Tile<f32, { [BM, BN] }> = exp2(qk, ftz::Disabled);

                let l_ij: Tile<f32, { [BM] }> = reduce_sum(p, 1i32);
                let l_ij: Tile<f32, { [BM, 1] }> = l_ij.reshape(const_shape![BM, 1]);
                let alpha: Tile<f32, { [BM, 1] }> = exp2(m_i - m_ij, ftz::Disabled);
                l_i = l_i * alpha + l_ij;
                acc = acc * alpha.broadcast(const_shape![BM, D]);

                let v_tile: Tile<f8e4m3fn, { [1, BN, D] }> = v_part.load_pipelined::<LATENCY>([kv_head_idx, j, 0i32]);
                let v_tile: Tile<f8e4m3fn, { [BN, D] }> = v_tile.reshape(const_shape![BN, D]);
                let vs_tile: Tile<f8e8m0fnu, { [1, BNS, D] }> = vs_part.load_pipelined::<LATENCY>([kv_head_idx, j, 0i32]);
                let vs_tile: Tile<f8e8m0fnu, { [BNS, D] }> = vs_tile.reshape(const_shape![BNS, D]);
                let p8: Tile<f8e4m3fn, { [BM, BN] }> = convert_tile(p * p_mul);
                acc = mmaf_scaled(p8, v_tile, acc, p_sc, vs_tile);
                m_i = m_ij;
            }

            let eps: Tile<f32, { [BM, 1] }> = constant(1.0e-8f32, const_shape![BM, 1]);
            let l_safe: Tile<f32, { [BM, 1] }> = max_tile(l_i, eps);
            let acc_norm: Tile<f32, { [BM, D] }> = true_div(acc, l_safe.broadcast(const_shape![BM, D]));
            let out_tile: Tile<f16, { [BM, 1, D] }> = convert_tile(acc_norm.reshape(const_shape![BM, 1, D]));
            out.store(out_tile, index);
        }
    }

    /// [`nemo_fmha_fp8`] over a block mask (packed reads, P5): the walk,
    /// descriptor and metadata of `fmha_masked::fmha_block_masked_desc`
    /// (same running-max floor), FP8 products as in `nemo_fmha_fp8`.
    #[cutile::entry(print_ir=false,
                       unchecked_accesses=false,
                       optimization_hints = (
                         sm_120 = (max_divisibility=16,),
                       ))]
    fn nemo_fmha_fp8_masked<
        const BM: i32,
        const BN: i32,
        const D: i32,
        const DS: i32,
        const BNS: i32,
        const LATENCY: i32,
        const MAP_SHAPE: [i32; 3],
    >(
        mut out: MappedPartitionMut<f16, { [BM, 1, D] }, MAP_SHAPE>,
        q8: &Tensor<f8e4m3fn, { [-1, -1, D] }>,
        qs: &Tensor<f8e8m0fnu, { [-1, -1, DS] }>,
        k8: &Tensor<f8e4m3fn, { [-1, -1, D] }>,
        ks: &Tensor<f8e8m0fnu, { [-1, -1, DS] }>,
        v8: &Tensor<f8e4m3fn, { [-1, -1, D] }>,
        vs: &Tensor<f8e8m0fnu, { [-1, -1, D] }>,
        desc: &Tensor<i32, { [-1] }>,
        meta: &Tensor<i32, { [-1, -1] }>,
        qk_scale: f32,
        query_group_size: i32,
    ) {
        let two: Tile<f32, { [] }> = constant(2.0f32, const_shape![]);
        let log2: f32 = tile_to_scalar(log(two));
        let qk_scale_log2: f32 = qk_scale / log2;
        let qk_scale_tile: Tile<f32, { [BM, BN] }> = qk_scale_log2.broadcast(const_shape![BM, BN]);
        let qk_scale_col: Tile<f32, { [BM, 1] }> = qk_scale_log2.broadcast(const_shape![BM, 1]);
        let mask_false: Tile<f32, { [BM, BN] }> =
            constant(0.0f32, const_shape![BM, BN]) - constant(1.0e30f32, const_shape![BM, BN]);
        let mask_true: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        let zero_k: Tile<i32, { [BM, BN] }> = constant(0i32, const_shape![BM, BN]);
        let all_k: Tile<i32, { [BM, BN] }> = constant(-2i32, const_shape![BM, BN]);
        let m_floor: Tile<f32, { [BM, 1] }> = constant(1.0e20f32, const_shape![BM, 1]);
        let p_mul: Tile<f32, { [BM, BN] }> = constant(256.0f32, const_shape![BM, BN]);
        let p_sc_f: Tile<f32, { [BM, BNS] }> = constant(0.00390625f32, const_shape![BM, BNS]);
        let p_sc: Tile<f8e8m0fnu, { [BM, BNS] }> = ftof(p_sc_f, rounding::PositiveInf);

        let q_part = q8.partition(const_shape![BM, 1, D]);
        let qs_part = qs.partition(const_shape![BM, 1, DS]);
        let k_part = k8.partition(const_shape![1, BN, D]);
        let ks_part = ks.partition(const_shape![1, BN, DS]);
        let v_part = v8.partition(const_shape![1, BN, D]);
        let vs_part = vs.partition(const_shape![1, BNS, D]);
        let d_part = desc.partition(const_shape![1]);
        let mq_part = meta.partition(const_shape![1, BM]);
        let mk_part = meta.partition(const_shape![1, BN]);

        for index in out.iter_indices() {
            let [q_m_idx, q_head_idx, _d0] = index.coords();
            let kv_head_idx = q_head_idx / query_group_size;
            let base: i32 = q_m_idx * 16i32;
            let t0: Tile<i32, { [1] }> = d_part.load([base]);
            let t1: Tile<i32, { [1] }> = d_part.load([base + 1i32]);
            let t2: Tile<i32, { [1] }> = d_part.load([base + 2i32]);
            let t3: Tile<i32, { [1] }> = d_part.load([base + 3i32]);
            let t4: Tile<i32, { [1] }> = d_part.load([base + 4i32]);
            let t5: Tile<i32, { [1] }> = d_part.load([base + 5i32]);
            let t6: Tile<i32, { [1] }> = d_part.load([base + 6i32]);
            let t7: Tile<i32, { [1] }> = d_part.load([base + 7i32]);
            let t8: Tile<i32, { [1] }> = d_part.load([base + 8i32]);
            let a0: i32 = tile_to_scalar(t0.reshape(const_shape![]));
            let a1: i32 = tile_to_scalar(t1.reshape(const_shape![]));
            let b0: i32 = tile_to_scalar(t2.reshape(const_shape![]));
            let b1: i32 = tile_to_scalar(t3.reshape(const_shape![]));
            let pr0: i32 = tile_to_scalar(t4.reshape(const_shape![]));
            let pr1: i32 = tile_to_scalar(t5.reshape(const_shape![]));
            let p0: i32 = tile_to_scalar(t6.reshape(const_shape![]));
            let p1: i32 = tile_to_scalar(t7.reshape(const_shape![]));
            let p2: i32 = tile_to_scalar(t8.reshape(const_shape![]));
            let na: i32 = a1 - a0;
            let n: i32 = na + b1 - b0;
            let jump: i32 = b0 - a1;

            let mut m_i: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]) - m_floor;
            let mut l_i: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]);
            let mut acc: Tile<f32, { [BM, D] }> = constant(0.0f32, const_shape![BM, D]);

            let tq: Tile<f8e4m3fn, { [BM, 1, D] }> = q_part.load([q_m_idx, q_head_idx, 0i32]);
            let tq: Tile<f8e4m3fn, { [BM, D] }> = tq.reshape(const_shape![BM, D]);
            let tqs: Tile<f8e8m0fnu, { [BM, 1, DS] }> = qs_part.load([q_m_idx, q_head_idx, 0i32]);
            let tqs: Tile<f8e8m0fnu, { [BM, DS] }> = tqs.reshape(const_shape![BM, DS]);

            for it in 0i32..n {
                let in_b: i32 = min(max(it - na + 1i32, 0i32), 1i32);
                let j: i32 = a0 + it + jump * in_b;
                let k_tile: Tile<f8e4m3fn, { [1, BN, D] }> = k_part.load_pipelined::<LATENCY>([kv_head_idx, j, 0i32]);
                let k_tile: Tile<f8e4m3fn, { [BN, D] }> = k_tile.reshape(const_shape![BN, D]);
                let k_t: Tile<f8e4m3fn, { [D, BN] }> = k_tile.transpose();
                let ks_tile: Tile<f8e8m0fnu, { [1, BN, DS] }> = ks_part.load_pipelined::<LATENCY>([kv_head_idx, j, 0i32]);
                let ks_tile: Tile<f8e8m0fnu, { [BN, DS] }> = ks_tile.reshape(const_shape![BN, DS]);
                let ks_t: Tile<f8e8m0fnu, { [DS, BN] }> = ks_tile.transpose();
                let mut qk: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
                qk = mmaf_scaled(tq, k_t, qk, tqs, ks_t);

                let in_r: i32 = min(max(j - pr0 + 1i32, 0i32), 1i32) * min(max(pr1 - j, 0i32), 1i32);
                let dist: i32 = min(min(max(j - p0, p0 - j), max(j - p1, p1 - j)), max(j - p2, p2 - j));
                let masked: i32 = in_r + 1i32 - min(dist, 1i32);
                if masked > 0i32 {
                    let qg_row: Tile<i32, { [1, BM] }> = mq_part.load([0i32, q_m_idx]);
                    let qs_row: Tile<i32, { [1, BM] }> = mq_part.load([1i32, q_m_idx]);
                    let qg: Tile<i32, { [BM, BN] }> =
                        qg_row.reshape(const_shape![BM, 1]).broadcast(const_shape![BM, BN]);
                    let qs: Tile<i32, { [BM, BN] }> =
                        qs_row.reshape(const_shape![BM, 1]).broadcast(const_shape![BM, BN]);
                    let q_all: Tile<bool, { [BM, BN] }> = eq_tile(qs, all_k);
                    let kg: Tile<i32, { [1, BN] }> = mk_part.load([2i32, j]);
                    let ksg: Tile<i32, { [1, BN] }> = mk_part.load([3i32, j]);
                    let kg: Tile<i32, { [BM, BN] }> = kg.broadcast(const_shape![BM, BN]);
                    let ksg: Tile<i32, { [BM, BN] }> = ksg.broadcast(const_shape![BM, BN]);
                    let same_g: Tile<bool, { [BM, BN] }> = eq_tile(qg, kg);
                    let k_state: Tile<bool, { [BM, BN] }> = eq_tile(ksg, zero_k);
                    let same_s: Tile<bool, { [BM, BN] }> = eq_tile(qs, ksg);
                    let mask: Tile<bool, { [BM, BN] }> = same_g & (k_state | same_s | q_all);
                    qk = qk + select(mask, mask_true, mask_false);
                }

                let qk_max: Tile<f32, { [BM] }> = reduce_max(qk, 1i32);
                let qk_max_col: Tile<f32, { [BM, 1] }> = qk_max.reshape(const_shape![BM, 1]);
                let qk_max_scaled: Tile<f32, { [BM, 1] }> = qk_max_col * qk_scale_col;
                let m_ij: Tile<f32, { [BM, 1] }> = max_tile(m_i, qk_max_scaled);
                let qk = qk * qk_scale_tile - m_ij.broadcast(const_shape![BM, BN]);
                let p: Tile<f32, { [BM, BN] }> = exp2(qk, ftz::Disabled);

                let l_ij: Tile<f32, { [BM] }> = reduce_sum(p, 1i32);
                let l_ij: Tile<f32, { [BM, 1] }> = l_ij.reshape(const_shape![BM, 1]);
                let alpha: Tile<f32, { [BM, 1] }> = exp2(m_i - m_ij, ftz::Disabled);
                l_i = l_i * alpha + l_ij;
                acc = acc * alpha.broadcast(const_shape![BM, D]);

                let v_tile: Tile<f8e4m3fn, { [1, BN, D] }> = v_part.load_pipelined::<LATENCY>([kv_head_idx, j, 0i32]);
                let v_tile: Tile<f8e4m3fn, { [BN, D] }> = v_tile.reshape(const_shape![BN, D]);
                let vs_tile: Tile<f8e8m0fnu, { [1, BNS, D] }> = vs_part.load_pipelined::<LATENCY>([kv_head_idx, j, 0i32]);
                let vs_tile: Tile<f8e8m0fnu, { [BNS, D] }> = vs_tile.reshape(const_shape![BNS, D]);
                let p8: Tile<f8e4m3fn, { [BM, BN] }> = convert_tile(p * p_mul);
                acc = mmaf_scaled(p8, v_tile, acc, p_sc, vs_tile);
                m_i = m_ij;
            }

            let eps: Tile<f32, { [BM, 1] }> = constant(1.0e-8f32, const_shape![BM, 1]);
            let l_safe: Tile<f32, { [BM, 1] }> = max_tile(l_i, eps);
            let acc_norm: Tile<f32, { [BM, D] }> = true_div(acc, l_safe.broadcast(const_shape![BM, D]));
            let out_tile: Tile<f16, { [BM, 1, D] }> = convert_tile(acc_norm.reshape(const_shape![BM, 1, D]));
            out.store(out_tile, index);
        }
    }
}

pub use nemo_fmha_fp8_kernels::{nemo_fmha_fp8, nemo_fmha_fp8_masked, nemo_kv_quant_fp8, nemo_q_quant_fp8};

/// Device FP8 Q/K/V of one layer (views into the arena or owned buffers).
/// Row counts are at least `t` (exact-length views) or the capacity rows of
/// [`qkv8_shapes`] (the engine: every length-derived extent a multiple of 16,
/// so the JIT key does not depend on `t`).
pub struct Qkv8<'a> {
    /// Real tokens.
    pub t: usize,
    /// `[t, nq, D]`
    pub q8: &'a Tensor<f8e4m3fn>,
    /// `[t, nq, DS]`
    pub qs: &'a Tensor<f8e8m0fnu>,
    /// `[nkv, t, D]`
    pub k8: &'a Tensor<f8e4m3fn>,
    /// `[nkv, t, DS]`
    pub ks: &'a Tensor<f8e8m0fnu>,
    /// `[nkv, t, D]`
    pub v8: &'a Tensor<f8e4m3fn>,
    /// `[nkv, ceil(t/32), D]`
    pub vs: &'a Tensor<f8e8m0fnu>,
    /// `[D, D]` Sylvester Hadamard matrix (±1, [`hadamard`]); with `rotate`,
    /// Q and K are multiplied by it before quantization (`(qH)·(kH) =
    /// D·q·k`, the 1/D folds into the score scale).
    pub had: &'a Tensor<f16>,
    pub rotate: bool,
}

/// The `[D, D]` Sylvester Hadamard matrix, entries ±1 (symmetric,
/// `H·H = D·I`).
pub fn hadamard() -> Vec<f16> {
    (0..D * D).map(|i| f16::from_f32(if ((i / D) & (i % D)).count_ones() % 2 == 0 { 1.0 } else { -1.0 })).collect()
}

/// `GROUT_NEMO_ATTN_ROT` (default on; `0` = no Hadamard rotation).
pub fn rotate_from_env() -> bool {
    std::env::var("GROUT_NEMO_ATTN_ROT").as_deref() != Ok("0")
}

/// Token rows of the V scale buffer: [`V_SCALE_ALIGN`] tokens per 16 scale
/// rows, so its extent is a multiple of 16 for every length.
pub const V_SCALE_ALIGN: usize = 512;

/// Capacity shapes of the FP8 operands for `t` tokens (Q codes, Q scales,
/// K codes, K scales, V codes, V scales): `t` rounded up to
/// [`super::fmha_masked::CAP_ALIGN`] rows (the V scales to
/// [`V_SCALE_ALIGN`] tokens), so no extent or stride depends on `t`'s
/// divisibility (one cuTile variant per kernel for every length).
pub fn qkv8_shapes(t: usize, nq: usize, nkv: usize) -> [[usize; 3]; 6] {
    let r = t.next_multiple_of(super::fmha_masked::CAP_ALIGN);
    let rv = t.next_multiple_of(V_SCALE_ALIGN) / 32;
    [[r, nq, D], [r, nq, DS], [nkv, r, D], [nkv, r, DS], [nkv, r, D], [nkv, rv, D]]
}

/// Bytes of the FP8 operand buffers of [`qkv8_shapes`] for `t` tokens, each
/// rounded up to 256 bytes.
pub fn qkv8_bytes(t: usize, nq: usize, nkv: usize) -> [usize; 6] {
    qkv8_shapes(t, nq, nkv).map(|s| s.iter().product::<usize>().next_multiple_of(256))
}

/// Checks a `[a, b, c]` tensor whose `rows_dim` extent is at least `rows`.
fn check3<T: cutile::DType>(what: &str, x: &Tensor<T>, rows_dim: usize, rows: usize, other: [usize; 2]) -> Result<()> {
    let s = x.shape();
    let mut o = s.iter().enumerate().filter(|&(i, _)| i != rows_dim).map(|(_, &d)| d as usize);
    ensure!(
        s.len() == 3 && s[rows_dim] as usize >= rows && o.next() == Some(other[0]) && o.next() == Some(other[1]),
        "fmha fp8: {what} shape {s:?} (need {rows}+ rows in dim {rows_dim}, others {other:?})"
    );
    Ok(())
}

/// Quantizes Q (`[t.., nq, D]` f16) and K/V (`[nkv, t.., D]` f16; rows past
/// `ops.t` may be stale capacity rows, quantized as zeros) into `ops`.
/// Q rows past `t` (up to the next 64) are quantized as they are; their
/// attention outputs are unused.
pub fn launch_quant(ctx: &ExecutionContext, ops: &Qkv8, q: &Tensor<f16>, k: &Tensor<f16>, v: &Tensor<f16>, nq: usize, nkv: usize) -> Result<()> {
    let (qbt, kvbt) = super::tuned::fp8_quant_blocks(ops.t);
    launch_quant_blocks(ctx, ops, q, k, v, nq, nkv, qbt, kvbt)
}

/// [`launch_quant`] with explicit token blocks (multiples of 32) for the Q
/// and the K/V quantizer (the codes do not depend on them).
#[allow(clippy::too_many_arguments)]
pub fn launch_quant_blocks(ctx: &ExecutionContext, ops: &Qkv8, q: &Tensor<f16>, k: &Tensor<f16>, v: &Tensor<f16>, nq: usize, nkv: usize, qbt: usize, kvbt: usize) -> Result<()> {
    let t = ops.t;
    ensure!(t > 0, "quant: empty read");
    check3("Q", q, 0, t, [nq, D])?;
    check3("Q8", ops.q8, 0, t, [nq, D])?;
    check3("Q scales", ops.qs, 0, t, [nq, DS])?;
    for (what, x) in [("K", k), ("V", v)] {
        check3(what, x, 1, t, [nkv, D])?;
    }
    check3("K8", ops.k8, 1, t, [nkv, D])?;
    check3("V8", ops.v8, 1, t, [nkv, D])?;
    check3("K scales", ops.ks, 1, t, [nkv, DS])?;
    check3("V scales", ops.vs, 1, t.div_ceil(32), [nkv, D])?;
    ensure!(ops.had.shape() == [D as i32, D as i32], "quant: Hadamard shape {:?}", ops.had.shape());
    let rot = (ops.rotate as i32).to_string();
    ensure!(qbt % 32 == 0 && kvbt % 32 == 0, "quant: token blocks {qbt} / {kvbt} must be multiples of 32");
    unsafe {
        nemo_q_quant_fp8(ops.q8, ops.qs, q, ops.had)
            .generics(vec![qbt.to_string(), D.to_string(), (qbt * DS).to_string(), DS.to_string(), rot.clone()])
            .grid((t.div_ceil(qbt) as u32, nq as u32, 1))
            .execute(ctx)
    }
    .map_err(|e| anyhow!("nemo_q_quant_fp8 failed: {e:?}"))?;
    let gens = vec![kvbt.to_string(), D.to_string(), (kvbt * DS).to_string(), DS.to_string(), (kvbt / 32).to_string(), rot];
    unsafe {
        nemo_kv_quant_fp8(ops.k8, ops.ks, ops.v8, ops.vs, k, v, ops.had, super::fmha_masked::hint_free(t))
            .generics(gens)
            .grid((t.div_ceil(kvbt) as u32, nkv as u32, 1))
            .execute(ctx)
    }
    .map_err(|e| anyhow!("nemo_kv_quant_fp8 failed: {e:?}"))?;
    Ok(())
}

/// Kernel tile shape (`GROUT_NEMO_FMHA8_TILE=bm,bn,lat,occ` overrides the
/// default 64,64,2,2 for sweeps; occ 0 = no occupancy option).
#[derive(Clone, Copy, Debug)]
pub struct Fp8Tiles {
    pub bm: usize,
    pub bn: usize,
    pub lat: usize,
    pub occ: usize,
}

/// The tile at `t` tokens: `GROUT_NEMO_FMHA8_TILE` if set, else
/// [`super::tuned::attn_fp8`] (records / built-in defaults).
pub fn tiles(t: usize) -> Fp8Tiles {
    static ENV: std::sync::OnceLock<Option<Fp8Tiles>> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| {
        let v = std::env::var("GROUT_NEMO_FMHA8_TILE").ok()?;
        let x: Vec<usize> = v.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        if x.len() != 4 || x[0] % 64 != 0 || x[1] % 32 != 0 {
            return None;
        }
        Some(Fp8Tiles { bm: x[0], bn: x[1], lat: x[2], occ: x[3] })
    });
    env.unwrap_or_else(|| {
        let a = super::tuned::attn_fp8(t);
        Fp8Tiles { bm: a.bm, bn: a.bn, lat: a.lat, occ: a.occ }
    })
}

/// The kernel's score scale: `qk_scale / D` for rotated Q/K (exact).
fn eff_scale(kv: &Qkv8, qk_scale: f32) -> f32 {
    if kv.rotate { qk_scale / D as f32 } else { qk_scale }
}

/// FP8 attention: `out` `[t_pad, nq, D]` f16 (t_pad = t rounded up to
/// [`BM`]) from the operands quantized by [`launch_quant`].
pub fn launch_fmha_fp8(ctx: &ExecutionContext, out: &Tensor<f16>, kv: &Qkv8, nq: usize, nkv: usize, qk_scale: f32) -> Result<()> {
    let tl = tiles(kv.t);
    launch_fmha_fp8_tiles(ctx, out, kv, nq, nkv, qk_scale, tl)
}

/// [`launch_fmha_fp8`] with an explicit tile (`bm` <= [`BM`]).
pub fn launch_fmha_fp8_tiles(ctx: &ExecutionContext, out: &Tensor<f16>, kv: &Qkv8, nq: usize, nkv: usize, qk_scale: f32, tl: Fp8Tiles) -> Result<()> {
    let t = kv.t;
    let (bm, bn) = (tl.bm, tl.bn);
    let tp = t.next_multiple_of(BM);
    ensure!(out.shape() == [tp as i32, nq as i32, D as i32], "fmha fp8: out shape {:?}", out.shape());
    if nq % nkv != 0 {
        bail!("fmha fp8: {nq} q heads over {nkv} kv heads");
    }
    let ntb = (tp.div_ceil(bm) * nq) as u32;
    let o = unsafe { super::fmha_masked::alias(out) };
    let part = o.partition([bm, 1, D]).map([1, 1, 1], ntb);
    // Two variants by length (`t % bn`), not one: the masked-tail variant
    // (`EVEN_K = 0`) at aligned lengths measured +1-1.6% end to end at
    // T = 65536 / 131072 (ABBA, zw attn4), so aligned reads keep the mask-free
    // loop. The server prewarms both (`PREWARM_FP8_OFFSETS`).
    let even_k = (t % bn == 0) as i32;
    let opts = super::tuned::with_occ(CompileOptions::default(), tl.occ);
    let gens = vec![
        bm.to_string(),
        bn.to_string(),
        D.to_string(),
        DS.to_string(),
        (bn / 32).to_string(),
        even_k.to_string(),
        tl.lat.to_string(),
        "1".into(),
        "1".into(),
        "1".into(),
    ];
    let _ = unsafe {
        nemo_fmha_fp8(value(part), value(kv.q8), value(kv.qs), value(kv.k8), value(kv.ks), value(kv.v8), value(kv.vs), value(eff_scale(kv, qk_scale)), value((nq / nkv) as i32), value(super::fmha_masked::hint_free(t)))
            .generics(gens)
            .compile_options(opts)
            .execute(ctx)
            .map_err(|e| anyhow!("nemo_fmha_fp8 failed: {e:?}"))?
    };
    Ok(())
}

/// FP8 block-masked attention (packed reads): `out` `[mask.t_pad, nq, D]`
/// from the operands quantized by [`launch_quant`] (`mask.t` tokens), the
/// mask plan of `fmha_masked` (tiles of 64 = [`BM`] = [`BN`]).
pub fn launch_fmha_fp8_masked(
    ctx: &ExecutionContext,
    out: &Tensor<f16>,
    kv: &Qkv8,
    mask: &super::fmha_masked::DeviceMask,
    nq: usize,
    nkv: usize,
    qk_scale: f32,
) -> Result<()> {
    let (lat, occ) = super::tuned::masked_lat_occ(true, mask.t);
    launch_fmha_fp8_masked_lat_occ(ctx, out, kv, mask, nq, nkv, qk_scale, lat, occ)
}

/// [`launch_fmha_fp8_masked`] with an explicit K/V pipeline depth and occupancy.
#[allow(clippy::too_many_arguments)]
pub fn launch_fmha_fp8_masked_lat_occ(
    ctx: &ExecutionContext,
    out: &Tensor<f16>,
    kv: &Qkv8,
    mask: &super::fmha_masked::DeviceMask,
    nq: usize,
    nkv: usize,
    qk_scale: f32,
    lat: usize,
    occ: usize,
) -> Result<()> {
    use super::fmha_masked::TILE;
    const _: () = assert!(TILE == BM && TILE == BN);
    ensure!(kv.t == mask.t, "fp8 operands of {} tokens, plan t {}", kv.t, mask.t);
    ensure!(out.shape() == [mask.t_pad as i32, nq as i32, D as i32], "fmha fp8 masked: out shape {:?}", out.shape());
    // The running-max floor (-1e20) must sit above the masked score.
    ensure!(qk_scale.is_finite() && qk_scale > 1e-9, "qk_scale {qk_scale} out of range");
    ensure!(nq % nkv == 0, "fmha fp8 masked: {nq} q heads over {nkv} kv heads");
    let ntb = (mask.t_pad / TILE * nq) as u32;
    let o = unsafe { super::fmha_masked::alias(out) };
    let part = o.partition([TILE, 1, D]).map([1, 1, 1], ntb);
    let gens = vec![
        BM.to_string(),
        BN.to_string(),
        D.to_string(),
        DS.to_string(),
        (BN / 32).to_string(),
        lat.to_string(),
        "1".into(),
        "1".into(),
        "1".into(),
    ];
    let _ = unsafe {
        nemo_fmha_fp8_masked(
            value(part),
            value(kv.q8),
            value(kv.qs),
            value(kv.k8),
            value(kv.ks),
            value(kv.v8),
            value(kv.vs),
            value(&mask.desc),
            value(&mask.meta),
            value(eff_scale(kv, qk_scale)),
            value((nq / nkv) as i32),
        )
        .generics(gens)
        .compile_options(super::tuned::with_occ(CompileOptions::default(), occ))
        .execute(ctx)
        .map_err(|e| anyhow!("nemo_fmha_fp8_masked failed: {e:?}"))?
    };
    Ok(())
}
