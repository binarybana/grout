//! YaRN RoPE + Llama-4 query scale for Nemotron-3.5-Decision (owner: engine
//! agent P1 B), and the fused `qkv_rope_pack` kernel.
//!
//! Semantics (transformers 5.26 `ministral3` + `modeling_rope_utils`
//! `_compute_yarn_parameters`; `REFERENCE.md` "RoPE"):
//! - split-half layout: `y = x·cos + rotate_half(x)·sin`,
//!   `rotate_half(x) = cat(−x[64..], x[..64])`, `cos`/`sin` of
//!   `cat(freqs, freqs)`, so lane `i` and `i + 64` share frequency `i`;
//! - YaRN `inv_freq` with `truncate = true` (floor/ceil correction range),
//!   `attention_factor = mscale(16, 1) / mscale(16, 1) = 1` (cos/sin unscaled);
//! - after RoPE, `q *= bf16(1 + β·ln(1 + floor(pos / 16384)))` (β = 0.1,
//!   `get_llama_4_attn_scale`), applied to q only, identity below 16384. The
//!   reference casts the f32 scale to bf16 before multiplying (REFERENCE.md
//!   "Plan corrections" 2: the rounding is a systematic up-to-0.25% bias, so
//!   grout uses the bf16 constants; `RopeParams::qscale_bf16`);
//! - fmha keeps the scalar `1/sqrt(128)` softmax scale.
//!
//! Host tables mirror torch's f32 arithmetic: `inv_freq` in f32 ops, the
//! angle `f32(pos) · inv_freq` rounded to f32 (one f32 multiply, as
//! `position_ids.float() * inv_freq`), then cos/sin of that f32 angle
//! (computed in f64, rounded to f32). The f32 angle carries up to
//! `pos · 2⁻²⁴` rad of rounding at large positions, exactly as the reference.

use anyhow::{Result, anyhow, ensure};
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;

pub const HEAD_DIM: usize = 128;
pub const HALF: usize = HEAD_DIM / 2;
/// Rows per CTA of `qkv_rope_pack`.
pub const ROPE_BR: usize = 16;

/// YaRN + q-scale parameters (`config.json` `rope_parameters`).
#[derive(Clone, Debug)]
pub struct RopeParams {
    pub theta: f64,
    pub factor: f64,
    pub original_max: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub mscale: f64,
    pub mscale_all_dim: f64,
    /// `llama_4_scaling_beta`.
    pub qscale_beta: f64,
    /// Round the q-scale to bf16 as the reference does.
    pub qscale_bf16: bool,
    pub head_dim: usize,
}

impl Default for RopeParams {
    /// The checkpoint's values.
    fn default() -> Self {
        Self {
            theta: 5_000_000.0,
            factor: 16.0,
            original_max: 16384,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 1.0,
            qscale_beta: 0.1,
            qscale_bf16: true,
            head_dim: HEAD_DIM,
        }
    }
}

fn yarn_get_mscale(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 { 1.0 } else { 0.1 * mscale * scale.ln() + 1.0 }
}

impl RopeParams {
    /// `attention_factor` (cos/sin multiplier); 1.0 for this checkpoint.
    pub fn attention_factor(&self) -> f64 {
        if self.mscale != 0.0 && self.mscale_all_dim != 0.0 {
            yarn_get_mscale(self.factor, self.mscale) / yarn_get_mscale(self.factor, self.mscale_all_dim)
        } else {
            yarn_get_mscale(self.factor, 1.0)
        }
    }

    /// `(low, high)` of the YaRN correction range (truncated: floor / ceil).
    pub fn correction_range(&self) -> (f64, f64) {
        let dim = self.head_dim as f64;
        let corr = |rot: f64| {
            (dim * (self.original_max as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * self.theta.ln())
        };
        let low = corr(self.beta_fast).floor();
        let high = corr(self.beta_slow).ceil();
        (low.max(0.0), high.min(dim - 1.0))
    }

    /// `inv_freq` [head_dim / 2] in torch's f32 arithmetic.
    pub fn inv_freq_f32(&self) -> Vec<f32> {
        let half = self.head_dim / 2;
        let (low, mut high) = self.correction_range();
        if low == high {
            high += 0.001;
        }
        let (low, high) = (low as f32, high as f32);
        let base = self.theta as f32;
        let factor = self.factor as f32;
        (0..half)
            .map(|i| {
                let pos_freq = base.powf((2 * i) as f32 / self.head_dim as f32);
                let extra = 1.0f32 / pos_freq;
                let inter = 1.0f32 / (factor * pos_freq);
                let ramp = ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
                let ef = 1.0f32 - ramp;
                inter * (1.0f32 - ef) + extra * ef
            })
            .collect()
    }

    /// `inv_freq` in f64 (the exact formula; tests).
    pub fn inv_freq_f64(&self) -> Vec<f64> {
        let half = self.head_dim / 2;
        let (low, mut high) = self.correction_range();
        if low == high {
            high += 0.001;
        }
        (0..half)
            .map(|i| {
                let pos_freq = self.theta.powf((2 * i) as f64 / self.head_dim as f64);
                let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                let ef = 1.0 - ramp;
                (1.0 / (self.factor * pos_freq)) * (1.0 - ef) + (1.0 / pos_freq) * ef
            })
            .collect()
    }

    /// The per-position query scale `1 + β·ln(1 + floor(pos / original_max))`
    /// in f32 (torch: `floor(pos / n)` of an f32 division, f32 log), rounded
    /// to bf16 (nearest even) when `qscale_bf16`.
    pub fn q_scale(&self, pos: usize) -> f32 {
        let fl = ((pos as f32) / (self.original_max as f32)).floor();
        let s = 1.0f32 + (self.qscale_beta as f32) * (1.0f32 + fl).ln();
        if self.qscale_bf16 { cutile::core::bf16::from_f32(s).to_f32() } else { s }
    }

    /// Host tables for positions `0..n`: `cos`, `sin` `[n, half]` f32 and
    /// the q-scale `[n]` f32.
    pub fn tables(&self, n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let inv = self.inv_freq_f32();
        let half = inv.len();
        let af = self.attention_factor();
        let mut cos = vec![0f32; n * half];
        let mut sin = vec![0f32; n * half];
        // One thread for small tables (tests, short max_seq); otherwise up to
        // 16, capped at the available cores. Rows are independent, so the
        // split does not change any value.
        let threads = if n < 4096 { 1 } else { std::thread::available_parallelism().map_or(1, |p| p.get()).min(16) };
        let rows_per = n.div_ceil(threads).max(1);
        std::thread::scope(|sc| {
            for (ci, (cc, ss)) in cos.chunks_mut(rows_per * half).zip(sin.chunks_mut(rows_per * half)).enumerate() {
                let inv = &inv;
                sc.spawn(move || {
                    for (r, (crow, srow)) in cc.chunks_mut(half).zip(ss.chunks_mut(half)).enumerate() {
                        let pos = (ci * rows_per + r) as f32;
                        for i in 0..half {
                            let ang = (pos * inv[i]) as f64;
                            crow[i] = (ang.cos() * af) as f32;
                            srow[i] = (ang.sin() * af) as f32;
                        }
                    }
                });
            }
        });
        let qs = (0..n).map(|p| self.q_scale(p)).collect();
        (cos, sin, qs)
    }
}

#[cutile::module]
pub mod nemo_rope_kernels {
    use cutile::core::*;

    /// Fused RoPE + q-scale + pack of one chunk of fused QKV GEMM output.
    ///
    /// `qkv` `[C, (NQ + 2·NKV)·128]` f32 (cuBLAS output, rows q|k|v);
    /// `cos` / `sin` `[C, 64]` f32 and `qs` `[C]` f32 are the table rows of
    /// the chunk's positions (views offset by the host); `q` `[C, NQ, 128]`
    /// f16, `k` / `v` `[NKV, C, 128]` f16 (views of the chunk's rows of the
    /// full head-major buffers). Partial row tiles are masked by the views.
    /// `zero` must be 0. Fixed-capacity views (PLAN_ZERO_WARMUP_GRAPHS): the
    /// chunk starts at row `row0` of a read of `d_t[0]` rows (`i32::MAX` =
    /// no bound); K / V rows from `d_t[0]` up to the next multiple of 64 are
    /// written as zeros (what the attention's last key tile reads, so no
    /// stale value can reach it), row tiles past that do nothing.
    /// Grid: (⌈C / BR⌉, NQ + 2·NKV, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn qkv_rope_pack<const BR: i32, const NQ: i32, const NKV: i32>(
        q: &Tensor<f16, { [-1, -1, -1] }>,
        k: &Tensor<f16, { [-1, -1, -1] }>,
        v: &Tensor<f16, { [-1, -1, -1] }>,
        qkv: &Tensor<f32, { [-1, -1] }>,
        cos: &Tensor<f32, { [-1, -1] }>,
        sin: &Tensor<f32, { [-1, -1] }>,
        qs: &Tensor<f32, { [-1] }>,
        zero: i32,
        d_t: &Tensor<i32, { [-1] }>,
        row0: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tb: i32 = pid.0;
        let tt: Tile<i32, { [1] }> = d_t.partition(const_shape![1]).load([0i32]);
        let t_lim: i32 = tile_to_scalar(tt.reshape(const_shape![]));
        let t64: i32 = ((min(t_lim, 1073741824i32) + 63i32) / 64i32) * 64i32;
        if row0 + tb * BR < t64 {
            // Rows of this tile that belong to the read (K / V rows past it are zeroed).
            let r1: Tile<i32, { [BR] }> = iota(const_shape![BR]);
            let rows: Tile<i32, { [BR, 128] }> =
                broadcast_scalar(row0 + tb * BR, const_shape![BR, 128]) + r1.reshape(const_shape![BR, 1]).broadcast(const_shape![BR, 128]);
            let valid: Tile<bool, { [BR, 128] }> = lt_tile(rows, broadcast_scalar(t_lim, const_shape![BR, 128]));
            let zero16: Tile<f16, { [BR, 128] }> = constant(f16::ZERO, const_shape![BR, 128]);
            // `+ zero` (a runtime 0): the head axis spans q, k and v, so the
            // launch check must not tie it to one tensor's extent.
            let h: i32 = pid.1 + zero;
            let x: Tile<f32, { [BR, 128] }> = qkv.partition(const_shape![BR, 128]).load([tb, h]);
            if h >= NQ + NKV {
                let x16: Tile<f16, { [BR, 128] }> = convert_tile(x);
                let x16: Tile<f16, { [BR, 128] }> = select(valid, x16, zero16);
                let mut op = unsafe { v.partition_full_mut(const_shape![1, BR, 128]) };
                op.store(x16.reshape(const_shape![1, BR, 128]), [h - NQ - NKV, tb, 0i32]);
            } else {
                let x3: Tile<f32, { [BR, 2, 64] }> = x.reshape(const_shape![BR, 2, 64]);
                let z: Tile<i32, { [] }> = scalar_to_tile(0i32);
                let x1: Tile<f32, { [BR, 1, 64] }> = extract(x3, [z, scalar_to_tile(0i32), z]);
                let x2: Tile<f32, { [BR, 1, 64] }> = extract(x3, [z, scalar_to_tile(1i32), z]);
                let c: Tile<f32, { [BR, 64] }> = cos.partition(const_shape![BR, 64]).load([tb, 0i32]);
                let sn: Tile<f32, { [BR, 64] }> = sin.partition(const_shape![BR, 64]).load([tb, 0i32]);
                let c3: Tile<f32, { [BR, 1, 64] }> = c.reshape(const_shape![BR, 1, 64]);
                let s3: Tile<f32, { [BR, 1, 64] }> = sn.reshape(const_shape![BR, 1, 64]);
                // x·cos + rotate_half(x)·sin, rotate_half = cat(−x2, x1).
                let y1: Tile<f32, { [BR, 1, 64] }> = x1 * c3 - x2 * s3;
                let y2: Tile<f32, { [BR, 1, 64] }> = x2 * c3 + x1 * s3;
                let y: Tile<f32, { [BR, 2, 64] }> = cat(y1, y2, 1i32);
                let y2d: Tile<f32, { [BR, 128] }> = y.reshape(const_shape![BR, 128]);
                if h < NQ {
                    let sc: Tile<f32, { [BR] }> = qs.partition(const_shape![BR]).load([tb]);
                    let sc1: Tile<f32, { [BR, 1] }> = sc.reshape(const_shape![BR, 1]);
                    let sc2: Tile<f32, { [BR, 128] }> = sc1.broadcast(const_shape![BR, 128]);
                    let yq: Tile<f32, { [BR, 128] }> = y2d * sc2;
                    let y16: Tile<f16, { [BR, 128] }> = convert_tile(yq);
                    let mut op = unsafe { q.partition_full_mut(const_shape![BR, 1, 128]) };
                    op.store(y16.reshape(const_shape![BR, 1, 128]), [tb, h, 0i32]);
                } else {
                    let y16: Tile<f16, { [BR, 128] }> = convert_tile(y2d);
                    let y16: Tile<f16, { [BR, 128] }> = select(valid, y16, zero16);
                    let mut op = unsafe { k.partition_full_mut(const_shape![1, BR, 128]) };
                    op.store(y16.reshape(const_shape![1, BR, 128]), [h - NQ, tb, 0i32]);
                }
            }
        }
    }
}

pub use nemo_rope_kernels::qkv_rope_pack;

/// Launches `qkv_rope_pack` over `rows` rows. All tensors are views of the
/// chunk (see the kernel doc); `nq` / `nkv` are the head counts.
#[allow(clippy::too_many_arguments)]
pub fn launch_qkv_rope_pack(
    ctx: &ExecutionContext,
    q: &Tensor<cutile::core::f16>,
    k: &Tensor<cutile::core::f16>,
    v: &Tensor<cutile::core::f16>,
    qkv: &Tensor<f32>,
    cos: &Tensor<f32>,
    sin: &Tensor<f32>,
    qs: &Tensor<f32>,
    rows: usize,
    nq: usize,
    nkv: usize,
) -> Result<()> {
    launch_qkv_rope_pack_lim(ctx, q, k, v, qkv, cos, sin, qs, rows, nq, nkv, None, 0)
}

/// [`launch_qkv_rope_pack`] over fixed-capacity views with the device read
/// length `d_t` (`None` = no bound) for a chunk starting at read row `row0`;
/// the grid covers `rows` rows (cover up to the read length rounded up to 64
/// so the K / V tail rows are zeroed, see the kernel doc).
#[allow(clippy::too_many_arguments)]
pub fn launch_qkv_rope_pack_lim(
    ctx: &ExecutionContext,
    q: &Tensor<cutile::core::f16>,
    k: &Tensor<cutile::core::f16>,
    v: &Tensor<cutile::core::f16>,
    qkv: &Tensor<f32>,
    cos: &Tensor<f32>,
    sin: &Tensor<f32>,
    qs: &Tensor<f32>,
    rows: usize,
    nq: usize,
    nkv: usize,
    d_t: Option<&Tensor<i32>>,
    row0: usize,
) -> Result<()> {
    ensure!(rows > 0, "qkv_rope_pack: empty chunk");
    ensure!(qkv.shape()[1] as usize == (nq + 2 * nkv) * HEAD_DIM, "qkv_rope_pack: qkv width {:?}", qkv.shape());
    let br = super::tuned::rope_br(rows);
    ensure!(rows <= qkv.shape()[0] as usize, "qkv_rope_pack: grid of {rows} rows over {:?}", qkv.shape());
    let dt = match d_t {
        Some(t) => crate::dense_fp4::borrow_d_t(t),
        None => crate::dense_fp4::unbounded_d_t(ctx, qkv)?,
    };
    unsafe {
        qkv_rope_pack(q, k, v, qkv, cos, sin, qs, 0i32, &dt, row0 as i32)
            .generics(vec![br.to_string(), nq.to_string(), nkv.to_string()])
            .grid((rows.div_ceil(br) as u32, (nq + 2 * nkv) as u32, 1))
            .execute(ctx)
    }
    .map_err(|e| anyhow!("qkv_rope_pack failed: {e:?}"))?;
    Ok(())
}

/// Host f64 reference of one roped head vector (`x` [128]) at `pos` with
/// the given `cos` / `sin` rows (`[64]` each), times `scale` (q-scale for q,
/// 1 for k).
pub fn rope_ref_f64(x: &[f64], cos: &[f64], sin: &[f64], scale: f64) -> Vec<f64> {
    let half = cos.len();
    let mut y = vec![0f64; 2 * half];
    for i in 0..half {
        y[i] = (x[i] * cos[i] - x[i + half] * sin[i]) * scale;
        y[i + half] = (x[i + half] * cos[i] + x[i] * sin[i]) * scale;
    }
    y
}
