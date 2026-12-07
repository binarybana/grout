//! Qwen4 vision tower on the device (Qwen3-VL ViT, RESEARCH §5.9; owner:
//! vision agent V). One image per [`VisionEncoder::encode`] (attention is
//! per image, transformers' `cu_seqlens`):
//!
//! ```text
//! patches [P, 768] f16 --GEMM (Conv3d, temporal patch folded)--> + bias + pos  (f32 stream x)
//! 27 x { x += proj(attn(rope(qkv(LN1(x)))))   (qkv / proj on head dims padded 72 -> 128)
//!        x += fc2(gelu_tanh(fc1(LN2(x)))) }
//! merger: LN(x) as [N, 4608] f16 -> fc1 -> gelu (erf) -> fc2 (+ bias) -> [N, 2048] f32
//! ```
//!
//! Weights: bf16 in the checkpoint (model-00006), converted to f16 on the
//! host (GEMM operands; biases and norms f32). The attention runs
//! `fmha_prefill_causal_mapped` non-causal at head dim 128: q / k / v carry
//! each head's two rotary halves (36 dims each) at lanes 0..36 and 64..100,
//! zeros elsewhere, which leaves every dot product unchanged; the qkv weight
//! rows and the proj weight columns are laid out padded the same way, so no
//! gather / compaction kernel is needed (+0.11 GiB of weights).
//!
//! Precision posture = the LM's: f32 residual stream and LayerNorms, f16
//! GEMM operands with f32 accumulation (cuBLAS), f32 rope, f16 attention.

use super::vision::{
    ImageGrid, MERGE, PATCH, PATCH_LEN, POS_SIDE, PreparedImage, VHEAD_DIM, VHIDDEN, VROPE_LANES, pos_base, rope_tables,
};
use super::{Alloc, D, Q8Weight, dptr, nbytes};
use crate::inkling::weights::{Q8_BLOCK, quantize_q8_0};
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use cutile::core::{bf16, f16};
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext, value};
use cutile::cuda_core::Stream;
use cutile::tensor::{IntoPartition, Tensor};
use cutile::tile_kernel::TileKernel;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

pub const DEPTH: usize = 27;
pub const HEADS: usize = 16;
/// Padded head dim of q / k / v / attention out.
pub const HPAD: usize = 128;
/// Half of a head (one rotary half).
const HALF: usize = VHEAD_DIM / 2;
pub const INTER: usize = 4304;
/// Merger input width (2 x 2 patches).
pub const MHIDDEN: usize = VHIDDEN * MERGE * MERGE;
/// LM hidden size (merger output).
pub const OUT_HIDDEN: usize = 2048;
const LN_EPS: f32 = 1e-6;
/// Rows per chunk of the per-chunk buffers (qkv / fc1 activations).
const CHUNK: usize = 1024;
/// Rows per CTA of `vis_rope`.
const ROPE_BR: usize = 16;
/// Column tile of the elementwise kernels.
const EW_BC: usize = 1024;
/// Row tile of `vis_ln` (whole row up to 2048 wide).
const LN_BC: usize = 2048;
const FMHA_BM: usize = 64;
const FMHA_BN: usize = 64;
const FMHA_LAT: usize = 2;

#[cutile::module]
pub mod qwen4_vision_kernels {
    use cutile::core::*;

    /// LayerNorm of row `r` of `x` (`width` <= BC valid columns, f32) into
    /// `out` (f16): `(x − mean) · rsqrt(var + eps) · w + b`, biased variance.
    /// Grid: (rows, 1, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn vis_ln<const BC: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f32, { [-1] }>,
        b: &Tensor<f32, { [-1] }>,
        width: i32,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let xt: Tile<f32, { [1, BC] }> = x.partition(const_shape![1, BC]).load([r, 0i32]);
        let wt: Tile<f32, { [BC] }> = w.partition(const_shape![BC]).load([0i32]);
        let bt: Tile<f32, { [BC] }> = b.partition(const_shape![BC]).load([0i32]);
        let lane1: Tile<i32, { [BC] }> = iota(const_shape![BC]);
        let lane: Tile<i32, { [1, BC] }> = lane1.reshape(const_shape![1, BC]);
        let live: Tile<bool, { [1, BC] }> = lt_tile(lane, broadcast_scalar(width, const_shape![1, BC]));
        let n: f32 = convert_scalar(width);
        let s: Tile<f32, { [1] }> = reduce_sum(xt, 1i32);
        let mean: f32 = tile_to_scalar::<f32, f32>(s.reshape(const_shape![])) / n;
        let zero: Tile<f32, { [1, BC] }> = constant(0.0f32, const_shape![1, BC]);
        let dx: Tile<f32, { [1, BC] }> = select(live, xt - mean.broadcast(const_shape![1, BC]), zero);
        let v: Tile<f32, { [1] }> = reduce_sum(dx * dx, 1i32);
        let var: f32 = tile_to_scalar::<f32, f32>(v.reshape(const_shape![])) / n;
        let inv: Tile<f32, { [] }> = rsqrt(scalar_to_tile(var + eps), ftz::Disabled);
        let inv: f32 = tile_to_scalar::<f32, f32>(inv);
        let y: Tile<f32, { [1, BC] }> = dx * inv.broadcast(const_shape![1, BC]) * wt.reshape(const_shape![1, BC])
            + bt.reshape(const_shape![1, BC]);
        let y16: Tile<f16, { [1, BC] }> = convert_tile(y);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BC]) };
        op.store(y16, [r, 0i32]);
    }

    /// `out = act(x + b)` in f16; ACT 0: tanh GELU, 1: exact (erf) GELU.
    /// Grid: (rows, ⌈width / BC⌉, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn vis_bias_act<const BC: i32, const ACT: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        b: &Tensor<f32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let xt: Tile<f32, { [1, BC] }> = x.partition(const_shape![1, BC]).load([pid.0, pid.1]);
        let bt: Tile<f32, { [BC] }> = b.partition(const_shape![BC]).load([pid.1]);
        let v: Tile<f32, { [1, BC] }> = xt + bt.reshape(const_shape![1, BC]);
        let one: Tile<f32, { [1, BC] }> = constant(1.0f32, const_shape![1, BC]);
        let half: Tile<f32, { [1, BC] }> = constant(0.5f32, const_shape![1, BC]);
        let y: Tile<f32, { [1, BC] }> = if ACT == 0i32 {
            // torch gelu(approximate='tanh').
            let k0: Tile<f32, { [1, BC] }> = constant(0.7978845608028654f32, const_shape![1, BC]);
            let k1: Tile<f32, { [1, BC] }> = constant(0.044715f32, const_shape![1, BC]);
            let inner: Tile<f32, { [1, BC] }> = k0 * (v + k1 * v * v * v);
            half * v * (one + tanh(inner))
        } else {
            // erf by Abramowitz-Stegun 7.1.26 (|err| <= 1.5e-7; Inkling's merger GELU).
            let zero: Tile<f32, { [1, BC] }> = constant(0.0f32, const_shape![1, BC]);
            let neg_one: Tile<f32, { [1, BC] }> = constant(-1.0f32, const_shape![1, BC]);
            let u: Tile<f32, { [1, BC] }> = v * constant(0.7071067811865475f32, const_shape![1, BC]);
            let neg: Tile<bool, { [1, BC] }> = lt_tile(u, zero);
            let ax: Tile<f32, { [1, BC] }> = select(neg, neg_one * u, u);
            let t: Tile<f32, { [1, BC] }> = true_div(one, one + constant(0.3275911f32, const_shape![1, BC]) * ax);
            let poly: Tile<f32, { [1, BC] }> = t
                * (constant(0.254829592f32, const_shape![1, BC])
                    + t * (constant(-0.284496736f32, const_shape![1, BC])
                        + t * (constant(1.421413741f32, const_shape![1, BC])
                            + t * (constant(-1.453152027f32, const_shape![1, BC])
                                + t * constant(1.061405429f32, const_shape![1, BC])))));
            let erf_ax: Tile<f32, { [1, BC] }> = one - poly * exp(neg_one * ax * ax);
            let erf_u: Tile<f32, { [1, BC] }> = select(neg, neg_one * erf_ax, erf_ax);
            half * v * (one + erf_u)
        };
        let y16: Tile<f16, { [1, BC] }> = convert_tile(y);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BC]) };
        op.store(y16, [pid.0, pid.1]);
    }

    /// `out = x + (o + b)` (HASX = 1) or `o + b` (HASX = 0), f32. `out`
    /// never aliases `x` or `o` (ping-pong). Grid: (rows, ⌈width / BC⌉, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn vis_add<const BC: i32, const HASX: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        o: &Tensor<f32, { [-1, -1] }>,
        b: &Tensor<f32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let ot: Tile<f32, { [1, BC] }> = o.partition(const_shape![1, BC]).load([pid.0, pid.1]);
        let bt: Tile<f32, { [BC] }> = b.partition(const_shape![BC]).load([pid.1]);
        let y: Tile<f32, { [1, BC] }> = ot + bt.reshape(const_shape![1, BC]);
        let y: Tile<f32, { [1, BC] }> = if HASX == 1i32 {
            let xt: Tile<f32, { [1, BC] }> = x.partition(const_shape![1, BC]).load([pid.0, pid.1]);
            xt + y
        } else {
            y
        };
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BC]) };
        op.store(y, [pid.0, pid.1]);
    }

    /// `out[r] = f16(rms(x[r]) · w)` over 2048 f32 columns (`w` with the
    /// `+1` folded; `mtp_norm_e`'s arithmetic). Grid: (rows,).
    #[cutile::entry(print_ir = false)]
    unsafe fn vis_rms_rows(out: &Tensor<f16, { [-1, -1] }>, x: &Tensor<f32, { [-1, -1] }>, w: &Tensor<f32, { [-1] }>, eps: f32) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let xv: Tile<f32, { [1, 2048] }> = x.partition(const_shape![1, 2048]).load([r, 0i32]);
        let ss: Tile<f32, { [1] }> = reduce_sum(xv * xv, 1i32);
        let ss_s: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let ms: f32 = ss_s * 0.00048828125f32 + eps;
        let inv_t: Tile<f32, { [] }> = rsqrt(scalar_to_tile(ms), ftz::Disabled);
        let inv: f32 = tile_to_scalar(inv_t);
        let wv: Tile<f32, { [2048] }> = w.partition(const_shape![2048]).load([0i32]);
        let y: Tile<f32, { [1, 2048] }> = xv * inv.broadcast(const_shape![1, 2048]) * wv.reshape(const_shape![1, 2048]);
        let y16: Tile<f16, { [1, 2048] }> = convert_tile(y);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 2048]) };
        op.store(y16, [r, 0i32]);
    }

    /// Bias + 2D rope of one padded head for BR rows of a qkv chunk:
    /// `qkv` `[rows, 3 · 16 · 128]` f32 (block s · 16 + h; rotary halves at
    /// lanes 0..64 / 64..128), `bias` likewise. s = 0 → `q` `[P, 16, 128]`,
    /// 1 → `k` `[16, P, 128]` (both roped with the `cos` / `sin` rows of
    /// image rows `rb0 · BR + ...`), 2 → `v` `[16, P, 128]`. Grid:
    /// (⌈rows / BR⌉, 16, 3).
    #[cutile::entry(print_ir = false)]
    unsafe fn vis_rope<const BR: i32>(
        q: &Tensor<f16, { [-1, -1, -1] }>,
        k: &Tensor<f16, { [-1, -1, -1] }>,
        v: &Tensor<f16, { [-1, -1, -1] }>,
        qkv: &Tensor<f32, { [-1, -1] }>,
        bias: &Tensor<f32, { [-1] }>,
        cos: &Tensor<f32, { [-1, -1] }>,
        sin: &Tensor<f32, { [-1, -1] }>,
        rb0: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tb: i32 = pid.0;
        let h: i32 = pid.1;
        let s: i32 = pid.2;
        let blk: i32 = s * 16i32 + h;
        let xt: Tile<f32, { [BR, 128] }> = qkv.partition(const_shape![BR, 128]).load([tb, blk]);
        let bt: Tile<f32, { [128] }> = bias.partition(const_shape![128]).load([blk]);
        let x: Tile<f32, { [BR, 128] }> = xt + bt.reshape(const_shape![1, 128]).broadcast(const_shape![BR, 128]);
        let rb: i32 = rb0 + tb;
        if s == 2i32 {
            let x16: Tile<f16, { [BR, 128] }> = convert_tile(x);
            let mut op = unsafe { v.partition_full_mut(const_shape![1, BR, 128]) };
            op.store(x16.reshape(const_shape![1, BR, 128]), [h, rb, 0i32]);
        } else {
            let x3: Tile<f32, { [BR, 2, 64] }> = x.reshape(const_shape![BR, 2, 64]);
            let z: Tile<i32, { [] }> = scalar_to_tile(0i32);
            let x1: Tile<f32, { [BR, 1, 64] }> = extract(x3, [z, scalar_to_tile(0i32), z]);
            let x2: Tile<f32, { [BR, 1, 64] }> = extract(x3, [z, scalar_to_tile(1i32), z]);
            let c: Tile<f32, { [BR, 64] }> = cos.partition(const_shape![BR, 64]).load([rb, 0i32]);
            let sn: Tile<f32, { [BR, 64] }> = sin.partition(const_shape![BR, 64]).load([rb, 0i32]);
            let c3: Tile<f32, { [BR, 1, 64] }> = c.reshape(const_shape![BR, 1, 64]);
            let s3: Tile<f32, { [BR, 1, 64] }> = sn.reshape(const_shape![BR, 1, 64]);
            // q·cos + rotate_half(q)·sin, rotate_half = cat(−x2, x1).
            let y1: Tile<f32, { [BR, 1, 64] }> = x1 * c3 - x2 * s3;
            let y2: Tile<f32, { [BR, 1, 64] }> = x2 * c3 + x1 * s3;
            let y: Tile<f32, { [BR, 2, 64] }> = cat(y1, y2, 1i32);
            let y16: Tile<f16, { [BR, 128] }> = convert_tile(y.reshape(const_shape![BR, 128]));
            if s == 0i32 {
                let mut op = unsafe { q.partition_full_mut(const_shape![BR, 1, 128]) };
                op.store(y16.reshape(const_shape![BR, 1, 128]), [rb, h, 0i32]);
            } else {
                let mut op = unsafe { k.partition_full_mut(const_shape![1, BR, 128]) };
                op.store(y16.reshape(const_shape![1, BR, 128]), [h, rb, 0i32]);
            }
        }
    }
}

pub use qwen4_vision_kernels::{vis_add, vis_bias_act, vis_ln, vis_rms_rows, vis_rope};

/// `out[r] = f16(rms(x[r]) · w)` for rows `a..b` of `[*, 2048]` f32 `x`
/// into `out` (`w` with the `+1` folded): `mtp_norm_e`'s math on image
/// feature rows, for the MTP layer's embedding input (`Mtp::feat_rows`).
pub fn rms_rows(ctx: &ExecutionContext, out: &Tensor<f16>, x: &Tensor<f32>, w: &Tensor<f32>, eps: f32, a: usize, b: usize) -> Result<()> {
    ensure!(a < b && b <= out.shape()[0] as usize && b <= x.shape()[0] as usize, "rms_rows {a}..{b}");
    ensure!(out.shape()[1] as usize == OUT_HIDDEN && x.shape()[1] as usize == OUT_HIDDEN, "rms_rows width");
    // SAFETY: rows a..b of live buffers, used by the launch below.
    let (o, xv) = unsafe { (view(out, a * OUT_HIDDEN, &[b - a, OUT_HIDDEN]), view(x, a * OUT_HIDDEN, &[b - a, OUT_HIDDEN])) };
    unsafe { vis_rms_rows(&o, &xv, w, eps).grid(((b - a) as u32, 1, 1)).execute(ctx) }.map_err(kerr("vis_rms_rows"))?;
    Ok(())
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("vision kernel `{name}` failed: {e:?}")
}

// ---- Weights -------------------------------------------------------------

/// A GEMM weight `[rows, cols]`: f16, or Q8_0 with `cols` padded with
/// zeros to `kpad` (a multiple of 32; only fc2's 4304 needs it) and
/// dequantized to f16 into the dense dequant scratch before its GEMMs
/// (`GROUT_QWEN4_VISION_Q8`, [`q8_on`]).
enum Lin {
    F16(D<f16>),
    Q8(Q8Weight),
}

impl Lin {
    /// Columns as stored (the GEMM's K): `cols`, or Q8_0's padded K.
    fn k(&self) -> usize {
        match self {
            Lin::F16(t) => t.shape()[1] as usize,
            Lin::Q8(w) => w.cols,
        }
    }

    fn rows(&self) -> usize {
        match self {
            Lin::F16(t) => t.shape()[0] as usize,
            Lin::Q8(w) => w.rows,
        }
    }
}

struct Block {
    n1w: D<f32>,
    n1b: D<f32>,
    /// `[3 · 16 · 128, 1152]`, rows padded per head half.
    qkv_w: Lin,
    qkv_b: D<f32>,
    /// `[1152, 16 · 128]`, columns padded per head half.
    proj_w: Lin,
    proj_b: D<f32>,
    n2w: D<f32>,
    n2b: D<f32>,
    fc1_w: Lin,
    fc1_b: D<f32>,
    /// `[1152, 4304]` (Q8_0: K padded to [`INTER_PAD`]).
    fc2_w: Lin,
    fc2_b: D<f32>,
}

struct Weights {
    /// `[1152, 768]` f16: the Conv3d weight summed over the temporal patch.
    patch_w: D<f16>,
    patch_b: D<f32>,
    /// `[2304, 1152]` f32 on the host (interpolated per image).
    pos: Vec<f32>,
    blocks: Vec<Block>,
    mnw: D<f32>,
    mnb: D<f32>,
    mfc1_w: Lin,
    mfc1_b: D<f32>,
    mfc2_w: Lin,
    mfc2_b: D<f32>,
}

/// Padded position of unpadded head dim `i` (0..1152) in a `16 · 128` row.
fn pad_index(i: usize) -> usize {
    let (h, d) = (i / VHEAD_DIM, i % VHEAD_DIM);
    h * HPAD + if d < HALF { d } else { 64 + d - HALF }
}

/// Whether the tower's GEMM weights (blocks' qkv / proj / fc1 / fc2, the
/// merger's fc1 / fc2) are Q8_0 (`GROUT_QWEN4_VISION_Q8=1`; default f16:
/// Q8_0 saves 0.49 GiB but its image KL is outside the chunk-split noise,
/// TODO.md "V2"). The patch embedding stays f16.
pub fn q8_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GROUT_QWEN4_VISION_Q8").map_or(Q8_DEFAULT, |v| v != "0"))
}

/// [`q8_on`] without the environment variable.
const Q8_DEFAULT: bool = false;

/// fc2's K (4304) padded to the Q8_0 block.
pub const INTER_PAD: usize = INTER.next_multiple_of(Q8_BLOCK);

/// Device bytes of one `[rows, cols]` GEMM weight in the current format.
fn lin_bytes(rows: usize, cols: usize) -> usize {
    if q8_on() {
        let k = cols.next_multiple_of(Q8_BLOCK);
        rows * k + nbytes::<f16>(rows * k / Q8_BLOCK)
    } else {
        nbytes::<f16>(rows * cols)
    }
}

/// Device bytes of the vision weights.
pub fn weight_bytes() -> usize {
    let per_block = lin_bytes(3 * HEADS * HPAD, VHIDDEN)
        + lin_bytes(VHIDDEN, HEADS * HPAD)
        + lin_bytes(INTER, VHIDDEN)
        + lin_bytes(VHIDDEN, INTER)
        + nbytes::<f32>(4 * VHIDDEN + 3 * HEADS * HPAD + VHIDDEN + INTER + VHIDDEN);
    DEPTH * per_block
        + nbytes::<f16>(VHIDDEN * PATCH_LEN)
        + lin_bytes(MHIDDEN, MHIDDEN)
        + lin_bytes(OUT_HIDDEN, MHIDDEN)
        + nbytes::<f32>(VHIDDEN + 2 * VHIDDEN + MHIDDEN + OUT_HIDDEN)
}

fn to_f32(v: &TensorView) -> Result<Vec<f32>> {
    let d = v.data();
    Ok(match v.dtype() {
        Dtype::BF16 => d.chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
        Dtype::F32 => d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        Dtype::F16 => d.chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
        o => bail!("vision weight dtype {o:?} unsupported"),
    })
}

fn to_f16(x: &[f32]) -> Vec<f16> {
    x.iter().map(|&v| f16::from_f32(v)).collect()
}

struct Views<'a> {
    map: HashMap<String, TensorView<'a>>,
}

impl<'a> Views<'a> {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let v = self.map.get(name).with_context(|| format!("vision weight `{name}` missing"))?;
        ensure!(v.shape() == shape, "vision weight `{name}`: shape {:?}, expected {shape:?}", v.shape());
        to_f32(v)
    }
}

fn load_weights(model_dir: &Path, stream: &Arc<Stream>) -> Result<Weights> {
    let index_path = model_dir.join("model.safetensors.index.json");
    let index: crate::config::SafetensorsIndex = serde_json::from_str(
        &std::fs::read_to_string(&index_path).with_context(|| format!("failed to read {}", index_path.display()))?,
    )
    .with_context(|| format!("failed to parse {}", index_path.display()))?;
    let mut files: Vec<String> =
        index.weight_map.iter().filter(|(k, _)| k.starts_with("model.visual.")).map(|(_, v)| v.clone()).collect();
    files.sort();
    files.dedup();
    ensure!(!files.is_empty(), "checkpoint has no vision tower (model.visual.*): image input is unavailable");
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
        for (k, v) in st.tensors() {
            if k.starts_with("model.visual.") {
                map.insert(k, v);
            }
        }
    }
    let vw = Views { map };
    let mut a = Alloc::new(stream);
    let f32v = |a: &mut Alloc, x: Vec<f32>| -> Result<D<f32>> {
        let n = x.len();
        a.upload(x, &[n])
    };
    let checked_f16 = |name: &str, x: &[f32]| -> Result<Vec<f16>> {
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        ensure!(amax < 65000.0, "vision weight `{name}` exceeds the f16 range (|w| max {amax})");
        Ok(to_f16(x))
    };
    let q8 = q8_on();
    // A `[rows, cols]` GEMM weight in the current format (Q8_0: K padded
    // with zero columns to the block).
    let lin = |a: &mut Alloc, name: &str, x: Vec<f32>, rows: usize, cols: usize| -> Result<Lin> {
        debug_assert_eq!(x.len(), rows * cols);
        if !q8 {
            return Ok(Lin::F16(a.upload(checked_f16(name, &x)?, &[rows, cols])?));
        }
        let k = cols.next_multiple_of(Q8_BLOCK);
        let x = if k == cols {
            x
        } else {
            let mut p = vec![0f32; rows * k];
            for (d, s) in p.chunks_exact_mut(k).zip(x.chunks_exact(cols)) {
                d[..cols].copy_from_slice(s);
            }
            p
        };
        let (q, s) = quantize_q8_0(&x, k);
        Ok(Lin::Q8(Q8Weight { q: a.upload(q, &[rows, k])?, s: a.upload(s, &[rows, k / Q8_BLOCK])?, rows, cols: k }))
    };

    // Patch embed: Conv3d [1152, 3, 2, 16, 16] summed over the temporal axis.
    let pw = vw.get("model.visual.patch_embed.proj.weight", &[VHIDDEN, 3, 2, PATCH, PATCH])?;
    let mut folded = vec![0f32; VHIDDEN * PATCH_LEN];
    for o in 0..VHIDDEN {
        for c in 0..3 {
            for j in 0..PATCH * PATCH {
                let b = ((o * 3 + c) * 2) * PATCH * PATCH;
                folded[(o * 3 + c) * PATCH * PATCH + j] = pw[b + j] + pw[b + PATCH * PATCH + j];
            }
        }
    }
    let patch_w = a.upload(checked_f16("patch_embed", &folded)?, &[VHIDDEN, PATCH_LEN])?;
    let patch_b = f32v(&mut a, vw.get("model.visual.patch_embed.proj.bias", &[VHIDDEN])?)?;
    let pos = vw.get("model.visual.pos_embed.weight", &[POS_SIDE * POS_SIDE, VHIDDEN])?;

    let mut blocks = Vec::with_capacity(DEPTH);
    for l in 0..DEPTH {
        let p = format!("model.visual.blocks.{l}");
        let g = |n: &str, s: &[usize]| vw.get(&format!("{p}.{n}"), s);
        let qw = g("attn.qkv.weight", &[3 * VHIDDEN, VHIDDEN])?;
        let qb = g("attn.qkv.bias", &[3 * VHIDDEN])?;
        let mut qkv_w = vec![0f32; 3 * HEADS * HPAD * VHIDDEN];
        let mut qkv_b = vec![0f32; 3 * HEADS * HPAD];
        for s in 0..3 {
            for i in 0..VHIDDEN {
                let dst = s * HEADS * HPAD + pad_index(i);
                qkv_w[dst * VHIDDEN..(dst + 1) * VHIDDEN].copy_from_slice(&qw[(s * VHIDDEN + i) * VHIDDEN..][..VHIDDEN]);
                qkv_b[dst] = qb[s * VHIDDEN + i];
            }
        }
        let pw = g("attn.proj.weight", &[VHIDDEN, VHIDDEN])?;
        let mut proj_w = vec![0f32; VHIDDEN * HEADS * HPAD];
        for o in 0..VHIDDEN {
            for i in 0..VHIDDEN {
                proj_w[o * HEADS * HPAD + pad_index(i)] = pw[o * VHIDDEN + i];
            }
        }
        blocks.push(Block {
            n1w: f32v(&mut a, g("norm1.weight", &[VHIDDEN])?)?,
            n1b: f32v(&mut a, g("norm1.bias", &[VHIDDEN])?)?,
            qkv_w: lin(&mut a, &p, qkv_w, 3 * HEADS * HPAD, VHIDDEN)?,
            qkv_b: f32v(&mut a, qkv_b)?,
            proj_w: lin(&mut a, &p, proj_w, VHIDDEN, HEADS * HPAD)?,
            proj_b: f32v(&mut a, g("attn.proj.bias", &[VHIDDEN])?)?,
            n2w: f32v(&mut a, g("norm2.weight", &[VHIDDEN])?)?,
            n2b: f32v(&mut a, g("norm2.bias", &[VHIDDEN])?)?,
            fc1_w: lin(&mut a, &p, g("mlp.linear_fc1.weight", &[INTER, VHIDDEN])?, INTER, VHIDDEN)?,
            fc1_b: f32v(&mut a, g("mlp.linear_fc1.bias", &[INTER])?)?,
            fc2_w: lin(&mut a, &p, g("mlp.linear_fc2.weight", &[VHIDDEN, INTER])?, VHIDDEN, INTER)?,
            fc2_b: f32v(&mut a, g("mlp.linear_fc2.bias", &[VHIDDEN])?)?,
        });
    }
    let m = "model.visual.merger";
    let w = Weights {
        patch_w,
        patch_b,
        pos,
        blocks,
        mnw: f32v(&mut a, vw.get(&format!("{m}.norm.weight"), &[VHIDDEN])?)?,
        mnb: f32v(&mut a, vw.get(&format!("{m}.norm.bias"), &[VHIDDEN])?)?,
        mfc1_w: lin(&mut a, m, vw.get(&format!("{m}.linear_fc1.weight"), &[MHIDDEN, MHIDDEN])?, MHIDDEN, MHIDDEN)?,
        mfc1_b: f32v(&mut a, vw.get(&format!("{m}.linear_fc1.bias"), &[MHIDDEN])?)?,
        mfc2_w: lin(&mut a, m, vw.get(&format!("{m}.linear_fc2.weight"), &[OUT_HIDDEN, MHIDDEN])?, OUT_HIDDEN, MHIDDEN)?,
        mfc2_b: f32v(&mut a, vw.get(&format!("{m}.linear_fc2.bias"), &[OUT_HIDDEN])?)?,
    };
    debug_assert_eq!(a.bytes, weight_bytes());
    Ok(w)
}

// ---- Activations ---------------------------------------------------------

/// Activation buffers for images of up to `max_tokens` LM tokens.
struct Scratch {
    patches: D<f16>,
    pos: D<f32>,
    cos: D<f32>,
    sin: D<f32>,
    x: [D<f32>; 2],
    y16: D<f16>,
    o: D<f32>,
    q: D<f16>,
    k: D<f16>,
    v: D<f16>,
    att: D<f16>,
    qkv: D<f32>,
    h32: D<f32>,
    h16: D<f16>,
    m32: D<f32>,
    m16: D<f16>,
    feat: D<f32>,
}

fn round_up(n: usize, m: usize) -> usize {
    n.div_ceil(m) * m
}

/// Row stride of the fc2 input `h16`: fc2's K (Q8_0: padded, the pad
/// columns stay zero).
fn h16_width() -> usize {
    if q8_on() { INTER_PAD } else { INTER }
}

/// Device bytes of the activation buffers for `max_tokens`.
pub fn scratch_bytes(max_tokens: usize) -> usize {
    let p = round_up(max_tokens * MERGE * MERGE, ROPE_BR);
    let c = CHUNK.min(p);
    nbytes::<f16>(p * PATCH_LEN + p * VHIDDEN + 4 * p * HEADS * HPAD + c * h16_width() + max_tokens * MHIDDEN)
        + nbytes::<f32>(
            p * VHIDDEN * 4
                + 2 * p * VROPE_LANES
                + c * 3 * HEADS * HPAD
                + c * INTER
                + max_tokens * (MHIDDEN + OUT_HIDDEN),
        )
}

impl Scratch {
    fn new(stream: &Arc<Stream>, max_tokens: usize) -> Result<Self> {
        let p = round_up(max_tokens * MERGE * MERGE, ROPE_BR);
        let c = CHUNK.min(p);
        let n = max_tokens;
        let mut a = Alloc::new(stream);
        let s = Self {
            patches: a.zeros(&[p * PATCH_LEN])?,
            pos: a.zeros(&[p * VHIDDEN])?,
            cos: a.zeros(&[p * VROPE_LANES])?,
            sin: a.zeros(&[p * VROPE_LANES])?,
            x: a.pair(&[p * VHIDDEN])?,
            y16: a.zeros(&[p * VHIDDEN])?,
            o: a.zeros(&[p * VHIDDEN])?,
            q: a.zeros(&[p * HEADS * HPAD])?,
            k: a.zeros(&[p * HEADS * HPAD])?,
            v: a.zeros(&[p * HEADS * HPAD])?,
            att: a.zeros(&[p * HEADS * HPAD])?,
            qkv: a.zeros(&[c * 3 * HEADS * HPAD])?,
            h32: a.zeros(&[c * INTER])?,
            h16: a.zeros(&[c * h16_width()])?,
            m32: a.zeros(&[n * MHIDDEN])?,
            m16: a.zeros(&[n * MHIDDEN])?,
            feat: a.zeros(&[n * OUT_HIDDEN])?,
        };
        debug_assert_eq!(a.bytes, scratch_bytes(max_tokens));
        Ok(s)
    }
}

/// A contiguous `shape` view of the start of `t` (+ `off` elements).
///
/// SAFETY: the caller keeps `t` alive while the view is used; the view lies
/// inside `t`.
unsafe fn view<T: cutile::DType>(t: &Tensor<T>, off: usize, shape: &[usize]) -> Tensor<T> {
    let n: usize = shape.iter().product();
    let len = t.shape().iter().map(|&d| d as usize).product::<usize>();
    assert!(off + n <= len, "vision view out of range");
    let mut strides = vec![1i32; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1] as i32;
    }
    let ptr = dptr(t) + (off * size_of::<T>()) as u64;
    unsafe {
        Tensor::borrow_raw_parts(ptr, t.context().clone(), shape.iter().map(|&d| d as i32).collect(), strides)
    }
}

/// A `[rows, cols]` view of the start of `t` with row stride `ld`.
///
/// SAFETY: as [`view`].
unsafe fn view_ld<T: cutile::DType>(t: &Tensor<T>, rows: usize, cols: usize, ld: usize) -> Tensor<T> {
    let len = t.shape().iter().map(|&d| d as usize).product::<usize>();
    assert!(cols <= ld && rows * ld <= len, "vision view out of range");
    unsafe { Tensor::borrow_raw_parts(dptr(t), t.context().clone(), vec![rows as i32, cols as i32], vec![ld as i32, 1]) }
}

/// The f16 `A` operand of `w`'s GEMMs: the weight itself, or (Q8_0) its
/// dequantization into the dense dequant scratch (shared with the trunk's
/// prefill GEMMs on this stream, which orders the uses) at element `off`.
fn operand(ctx: &ExecutionContext, w: &Lin, off: usize) -> Result<u64> {
    let q = match w {
        Lin::F16(t) => return Ok(dptr(t)),
        Lin::Q8(q) => q,
    };
    let (m, k) = (q.rows, q.cols);
    ensure!(off + m * k <= super::dense::DEQUANT_ELEMS, "vision: {m}x{k} at {off} exceeds the dequant scratch");
    let base = super::dense::dequant_scratch(ctx)? + nbytes::<f16>(off) as u64;
    // SAFETY: inside the never-freed scratch; used by the launch below.
    let wdq = unsafe { crate::inkling::weights::borrow::<f16>(ctx.get_cuda_stream(), base, &[m, k]) };
    // Whole tiles (fc1 has 4304 rows, fc2's padded K is 4320).
    let br = [64usize, 32, 16].into_iter().find(|b| m % b == 0).ok_or_else(|| anyhow!("vision: {m} rows"))?;
    let bk = if k % 128 == 0 { 128 } else { Q8_BLOCK };
    unsafe {
        crate::inkling::kernels::q8_dequant(&wdq, &*q.q, &*q.s)
            .generics(vec![br.to_string(), bk.to_string(), (bk / Q8_BLOCK).to_string()])
            .grid(((m / br) as u32, (k / bk) as u32, 1))
            .execute(ctx)
    }
    .map_err(kerr("q8_dequant"))?;
    Ok(base)
}

/// Stream-ordered H2D copy of `host` into the start of `t`; the caller
/// keeps `host` alive until the stream passes it (synchronize).
fn upload_into<T: cutile::DType>(stream: &Arc<Stream>, t: &Tensor<T>, host: &[T]) -> Result<()> {
    let len = t.shape().iter().map(|&d| d as usize).product::<usize>();
    ensure!(host.len() <= len, "vision upload of {} into {len}", host.len());
    // SAFETY: `t` holds at least `host.len()` elements.
    unsafe { cutile::cuda_core::memcpy_htod_async(dptr(t), host.as_ptr(), host.len(), stream) }
        .map_err(|e| anyhow!("vision H2D failed: {e:?}"))
}

/// Per-stage host copies of one encode (reference gates).
pub struct VisionDump {
    pub embed: Vec<f32>,
    pub blocks: Vec<Vec<f32>>,
    pub merger: Vec<f32>,
}

/// The vision tower: weights plus activations for one image at a time.
pub struct VisionEncoder {
    stream: Arc<Stream>,
    w: Weights,
    sc: Scratch,
    max_tokens: usize,
}

impl VisionEncoder {
    /// Loads the tower from `model_dir` and allocates activations for images
    /// of up to `max_tokens` LM tokens.
    pub fn load(model_dir: &Path, stream: &Arc<Stream>, max_tokens: usize) -> Result<Self> {
        ensure!(max_tokens >= 64, "vision max tokens {max_tokens} < 64");
        let w = load_weights(model_dir, stream)?;
        let sc = Scratch::new(stream, max_tokens)?;
        Ok(Self { stream: stream.clone(), w, sc, max_tokens })
    }

    /// Weights + activations for `max_tokens` (the fit check).
    pub fn bytes(max_tokens: usize) -> usize {
        weight_bytes() + scratch_bytes(max_tokens)
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// The image's merged features `[tokens, 2048]` f32 on the host.
    pub fn encode(&self, img: &PreparedImage) -> Result<Vec<f32>> {
        self.run(img, None)?;
        self.read(&self.sc.feat, img.grid.tokens() * OUT_HIDDEN)
    }

    /// `encode` plus the embedding and every block's output (`[P, 1152]`).
    pub fn encode_dump(&self, img: &PreparedImage) -> Result<VisionDump> {
        let mut d = VisionDump { embed: vec![], blocks: vec![], merger: vec![] };
        self.run(img, Some(&mut d))?;
        d.merger = self.read(&self.sc.feat, img.grid.tokens() * OUT_HIDDEN)?;
        Ok(d)
    }

    fn read(&self, t: &Tensor<f32>, n: usize) -> Result<Vec<f32>> {
        let mut out = vec![0f32; n];
        self.stream.synchronize().map_err(|e| anyhow!("vision sync failed: {e:?}"))?;
        // SAFETY: `t` holds at least n f32; the stream is idle.
        unsafe { cutile::cuda_core::memcpy_dtoh_async(out.as_mut_ptr(), dptr(t), n, &self.stream) }
            .map_err(|e| anyhow!("vision D2H failed: {e:?}"))?;
        self.stream.synchronize().map_err(|e| anyhow!("vision sync failed: {e:?}"))?;
        Ok(out)
    }

    fn run(&self, img: &PreparedImage, mut dump: Option<&mut VisionDump>) -> Result<()> {
        let ImageGrid { gh, gw, .. } = img.grid;
        let n = img.grid.tokens();
        let p = img.grid.patches();
        ensure!(n <= self.max_tokens, "image of {n} tokens exceeds the vision max of {}", self.max_tokens);
        ensure!(img.patches.len() == p * PATCH_LEN, "image patches {} != {}", img.patches.len(), p * PATCH_LEN);
        let (s, w, sc) = (&self.stream, &self.w, &self.sc);
        // A fresh context per encode (long-lived ones accumulate leases).
        let ctx = ExecutionContext::new(s.clone());

        let pos = pos_base(&w.pos, gh, gw);
        let (cos, sin) = rope_tables(gh, gw);
        upload_into(s, &sc.patches, &img.patches)?;
        upload_into(s, &sc.pos, &pos)?;
        upload_into(s, &sc.cos, &cos)?;
        upload_into(s, &sc.sin, &sin)?;
        s.synchronize().map_err(|e| anyhow!("vision upload sync failed: {e:?}"))?;
        drop((pos, cos, sin));

        // SAFETY (every view): views of `self.sc` buffers, used on this
        // stream before `run` returns.
        let pr = round_up(p, ROPE_BR);
        let x = [unsafe { view(&sc.x[0], 0, &[p, VHIDDEN]) }, unsafe { view(&sc.x[1], 0, &[p, VHIDDEN]) }];
        let y16 = unsafe { view(&sc.y16, 0, &[p, VHIDDEN]) };
        let o = unsafe { view(&sc.o, 0, &[p, VHIDDEN]) };
        let posd = unsafe { view(&sc.pos, 0, &[p, VHIDDEN]) };
        let cosd = unsafe { view(&sc.cos, 0, &[pr, VROPE_LANES]) };
        let sind = unsafe { view(&sc.sin, 0, &[pr, VROPE_LANES]) };
        let q = unsafe { view(&sc.q, 0, &[p, HEADS, HPAD]) };
        let k = unsafe { view(&sc.k, 0, &[HEADS, p, HPAD]) };
        let v = unsafe { view(&sc.v, 0, &[HEADS, p, HPAD]) };
        let att = unsafe { view(&sc.att, 0, &[p, HEADS, HPAD]) };
        let ew = |cols: usize, rows: usize| (rows as u32, cols.div_ceil(EW_BC) as u32, 1u32);

        let ln = |out: &Tensor<f16>, inp: &Tensor<f32>, wt: &Tensor<f32>, bt: &Tensor<f32>, rows: usize| -> Result<()> {
            unsafe {
                vis_ln(out, inp, wt, bt, VHIDDEN as i32, LN_EPS)
                    .generics(vec![LN_BC.to_string()])
                    .grid((rows as u32, 1, 1))
                    .execute(&ctx)
            }
            .map_err(kerr("vis_ln")).map(|_| ())
        };
        let add = |out: &Tensor<f32>, xin: &Tensor<f32>, oin: &Tensor<f32>, b: &Tensor<f32>, hasx: bool, cols: usize, rows: usize| -> Result<()> {
            unsafe {
                vis_add(out, xin, oin, b)
                    .generics(vec![EW_BC.to_string(), (hasx as i32).to_string()])
                    .grid(ew(cols, rows))
                    .execute(&ctx)
            }
            .map_err(kerr("vis_add")).map(|_| ())
        };
        let act = |out: &Tensor<f16>, xin: &Tensor<f32>, b: &Tensor<f32>, erf: bool, cols: usize, rows: usize| -> Result<()> {
            unsafe {
                vis_bias_act(out, xin, b)
                    .generics(vec![EW_BC.to_string(), (erf as i32).to_string()])
                    .grid(ew(cols, rows))
                    .execute(&ctx)
            }
            .map_err(kerr("vis_bias_act")).map(|_| ())
        };

        // Patch embed (+ bias) + interpolated position embeddings.
        unsafe { crate::cublas::gemm_f16_f32out_raw(&ctx, dptr(&w.patch_w), dptr(&sc.patches), dptr(&o), VHIDDEN, p, PATCH_LEN)? };
        add(&x[0], &posd, &o, &w.patch_b, true, VHIDDEN, p)?;
        if let Some(d) = dump.as_deref_mut() {
            d.embed = self.read(&x[0], p * VHIDDEN)?;
        }

        let scale = 1.0f32 / (VHEAD_DIM as f32).sqrt();
        let even_k = (p % FMHA_BN == 0) as i32;
        let fmha_ntb = (p.div_ceil(FMHA_BM) * HEADS) as u32;
        let qkv_cols = 3 * HEADS * HPAD;
        // x[0] holds the stream between blocks, x[1] after the attention.
        for b in &w.blocks {
            let (xa, xb) = (&x[0], &x[1]);
            // Attention.
            ln(&y16, xa, &b.n1w, &b.n1b, p)?;
            let wqkv = operand(&ctx, &b.qkv_w, 0)?;
            for r0 in (0..p).step_by(CHUNK) {
                let rows = CHUNK.min(p - r0);
                let qkv = unsafe { view(&sc.qkv, 0, &[rows, qkv_cols]) };
                unsafe {
                    crate::cublas::gemm_f16_f32out_raw(
                        &ctx,
                        wqkv,
                        dptr(&y16) + (r0 * VHIDDEN * 2) as u64,
                        dptr(&qkv),
                        qkv_cols,
                        rows,
                        VHIDDEN,
                    )?
                };
                unsafe {
                    vis_rope(&q, &k, &v, &qkv, &b.qkv_b, &cosd, &sind, (r0 / ROPE_BR) as i32)
                        .generics(vec![ROPE_BR.to_string()])
                        .grid((rows.div_ceil(ROPE_BR) as u32, HEADS as u32, 3))
                        .execute(&ctx)
                }
                .map_err(kerr("vis_rope"))?;
            }
            {
                let att_v = unsafe { view(&sc.att, 0, &[p, HEADS, HPAD]) };
                let out_part = att_v.partition([FMHA_BM, 1, HPAD]).map([1, 1, 1], fmha_ntb);
                let _ = unsafe {
                    crate::kernels::fmha_prefill_causal_mapped(
                        value(out_part),
                        value(&q),
                        value(&k),
                        value(&v),
                        value(scale),
                        value(1i32),
                        value(p as i32),
                        value(0i32),
                    )
                    .generics(vec![
                        FMHA_BM.to_string(),
                        FMHA_BN.to_string(),
                        HPAD.to_string(),
                        "0".to_string(),
                        even_k.to_string(),
                        FMHA_LAT.to_string(),
                        "1".to_string(),
                        "1".to_string(),
                        "1".to_string(),
                    ])
                    .execute(&ctx)
                    .map_err(|e| anyhow!("vision attention failed: {e:?}"))?
                };
            }
            let wproj = operand(&ctx, &b.proj_w, 0)?;
            unsafe { crate::cublas::gemm_f16_f32out_raw(&ctx, wproj, dptr(&att), dptr(&o), VHIDDEN, p, HEADS * HPAD)? };
            add(xb, xa, &o, &b.proj_b, true, VHIDDEN, p)?;
            // MLP.
            ln(&y16, xb, &b.n2w, &b.n2b, p)?;
            let wfc1 = operand(&ctx, &b.fc1_w, 0)?;
            let wfc2 = operand(&ctx, &b.fc2_w, b.fc1_w.rows() * b.fc1_w.k())?;
            let k2 = b.fc2_w.k();
            for r0 in (0..p).step_by(CHUNK) {
                let rows = CHUNK.min(p - r0);
                let h32 = unsafe { view(&sc.h32, 0, &[rows, INTER]) };
                // Row stride k2: Q8_0's pad columns stay zero (fc2 K = k2).
                let h16 = unsafe { view_ld(&sc.h16, rows, INTER, k2) };
                unsafe {
                    crate::cublas::gemm_f16_f32out_raw(
                        &ctx,
                        wfc1,
                        dptr(&y16) + (r0 * VHIDDEN * 2) as u64,
                        dptr(&h32),
                        INTER,
                        rows,
                        VHIDDEN,
                    )?
                };
                act(&h16, &h32, &b.fc1_b, false, INTER, rows)?;
                unsafe {
                    crate::cublas::gemm_f16_f32out_raw(
                        &ctx,
                        wfc2,
                        dptr(&h16),
                        dptr(&o) + (r0 * VHIDDEN * 4) as u64,
                        VHIDDEN,
                        rows,
                        k2,
                    )?
                };
            }
            add(xa, xb, &o, &b.fc2_b, true, VHIDDEN, p)?;
            if let Some(d) = dump.as_deref_mut() {
                d.blocks.push(self.read(xa, p * VHIDDEN)?);
            }
        }

        // Merger.
        let xa = &x[0];
        ln(&y16, xa, &w.mnw, &w.mnb, p)?;
        let m32 = unsafe { view(&sc.m32, 0, &[n, MHIDDEN]) };
        let m16 = unsafe { view(&sc.m16, 0, &[n, MHIDDEN]) };
        let feat = unsafe { view(&sc.feat, 0, &[n, OUT_HIDDEN]) };
        let fo = unsafe { view(&sc.o, 0, &[n, OUT_HIDDEN]) };
        let wm1 = operand(&ctx, &w.mfc1_w, 0)?;
        unsafe { crate::cublas::gemm_f16_f32out_raw(&ctx, wm1, dptr(&y16), dptr(&m32), MHIDDEN, n, MHIDDEN)? };
        act(&m16, &m32, &w.mfc1_b, true, MHIDDEN, n)?;
        let wm2 = operand(&ctx, &w.mfc2_w, 0)?;
        unsafe { crate::cublas::gemm_f16_f32out_raw(&ctx, wm2, dptr(&m16), dptr(&fo), OUT_HIDDEN, n, MHIDDEN)? };
        add(&feat, &fo, &fo, &w.mfc2_b, false, OUT_HIDDEN, n)?;
        Ok(())
    }
}
