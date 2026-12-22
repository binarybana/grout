//! Text attention (owner: ATTN): weightless QK norm, RoPE (local layers), K/V write into the block's staged cache rows,
//! GQA 16:1 attention over committed + staged keys, sigmoid output gate. KV layout and invariants: [`super::kv`].
//!
//! Semantics (`REFERENCE.md` §1-2): `q = rms(q)`, `k = rms(k)` per 128-wide head (eps 1e-5 inside the root), half-split
//! RoPE at theta 500000 on local layers only, softmax scale `3.87 / sqrt(128)` (the reference multiplies Q by 3.87;
//! folding it keeps Q at unit RMS in f16), a local query sees `q - k <= 2047`, output times `sigmoid(gate)`.
//!
//! `AttnPath::Reference` is two cuTile launches at any block size:
//! - `gl_prep`: grid (token blocks, 36 head columns): Q heads → f16 `AttnScratch::q`, K / V heads → the cache;
//! - `gl_attend`: grid (query blocks, 32 heads): key tiles at absolute multiples of 64, online softmax, gate.
//!
//! Prefill chunks (more than [`BLOCK_MAX`] rows) over an NVFP4 global cache with exact own rows (`nvfp4,own`) run the f16
//! `gl_attend` on both paths: `gl_expand` decodes the layer's committed rows once into [`KvExpand`], `gl_prep` puts the
//! chunk's exact rows behind them. Plain `nvfp4` (experiments) and `GROUT_GLIMMER_KV_EXPAND=0` decode each tile where it is
//! used instead, at 0.43x the speed. A context longer than that scratch takes several passes over the keys, with the
//! softmax state saved in between; its output has the bits of a single pass.
//!
//! By default with `--arith w4a4x2` (`engine::kv_default`), the same chunks attend in MXFP8 (`attend_fp8`, 2.4x as fast, lossy): `gl_kv_fp8` turns the
//! committed NVFP4 rows and the chunk's exact ones into [`Fp8`], `gl_prep_q8` the queries, `gl_attend_fp8` runs both products on
//! the block-scaled MMA. A V scale covers 32 positions, so there a row's bits depend on up to 31 later rows of its chunk.
//!
//! `AttnPath::Fast` runs blocks of up to 16 rows on the cuda-oxide kernels (`oxide-kernels/src/glimmer_attn.rs`): K / V
//! streamed once per token and KV head, split over the keys.
//!
//! A key tile a row sees nothing of leaves its running (max, sum, acc) unchanged bit for bit, and tiles are visited in
//! ascending absolute position, so a row's output does not depend on which other rows share its block. Values of keys
//! no row of the CTA sees are zeroed before the MMA: their P is 0, but the rows may hold stale NaN / inf.

use super::tree::TreeBuf;
use super::kv::{GlimmerKv, KV_BLOCKS, KV_TILE, KvFormat, LayerKind, OwnBlock};
use crate::inkling::simt_gemv;
use crate::qwen4::{Alloc, D, dptr, hint_free, nbytes};
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Function, Stream, f8e4m3fn, f8e8m0fnu};
use cutile::tensor::Tensor;
use cutile::tile_kernel::{CompileOptions, TileKernel};
use std::sync::{Arc, OnceLock};

pub const NUM_HEADS: usize = 32;
pub const NUM_KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
/// Q width (and gate width, and the attention output's).
pub const Q_DIM: usize = NUM_HEADS * HEAD_DIM;
/// Rows of the fused projection: q `[0, 4096)`, k `[4096, 4352)`, v `[4352, 4608)`, gate `[4608, 8704)`.
pub const QKVG_ROWS: usize = 2 * Q_DIM + 2 * NUM_KV_HEADS * HEAD_DIM;
pub const ROPE_THETA: f32 = 500000.0;
pub const QK_SCALE: f32 = 3.87;
/// Row padding of `proj` and `out`.
pub const ROW_PAD: usize = 64;
/// Largest block that takes the decode / verify kernels.
pub const BLOCK_MAX: usize = 16;

/// Token rows per `gl_prep` CTA.
const PREP_BT: usize = 16;
/// Tiles of `gl_attend`: `bq` tokens x `hq` heads per CTA, `bn` keys per step, `occ`upancy hint (0: none).
#[derive(Debug, Clone, Copy)]
struct TileCfg {
    bq: usize,
    hq: usize,
    bn: usize,
    occ: i32,
    /// Latency hint of the K / V loads.
    lat: usize,
}

/// Blocks of up to [`BLOCK_MAX`] rows.
const SMALL: TileCfg = TileCfg { bq: 16, hq: 1, bn: 64, occ: 2, lat: 2 };

/// Prefill chunks; `GROUT_GLIMMER_ATTN_TILE=<bq>,<hq>,<bn>,<occ>,<lat>` overrides (tuning).
fn prefill_cfg() -> TileCfg {
    static C: OnceLock<TileCfg> = OnceLock::new();
    *C.get_or_init(|| {
        let v: Vec<usize> = std::env::var("GROUT_GLIMMER_ATTN_TILE")
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_default();
        match v[..] {
            [bq, hq, bn, occ, lat] => TileCfg { bq, hq, bn, occ: occ as i32, lat },
            _ => TileCfg { bq: 64, hq: 1, bn: 64, occ: 2, lat: 2 },
        }
    })
}
/// Keys per step of the MXFP8 kernel (64 cost 7-9%); its passes start at multiples of it.
pub const FP8_TILE: usize = 128;

/// MXFP8 prefill chunks; `GROUT_GLIMMER_ATTN_FP8_TILE=<bq>,<bn>,<occ>,<lat>` overrides (tuning).
fn fp8_cfg() -> TileCfg {
    static C: OnceLock<TileCfg> = OnceLock::new();
    *C.get_or_init(|| {
        let v: Vec<usize> = std::env::var("GROUT_GLIMMER_ATTN_FP8_TILE")
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_default();
        match v[..] {
            [bq, bn, occ, lat] => TileCfg { bq, hq: 1, bn, occ: occ as i32, lat },
            _ => TileCfg { bq: 64, hq: 1, bn: FP8_TILE, occ: 2, lat: 2 },
        }
    })
}
/// f32 values per partial row of `glm_attn_split_*`: 128 channels, max, sum.
const PART_ROW: usize = 130;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnPath {
    /// The plain cuTile kernels at every block size.
    Reference,
    Fast,
}

/// `1 / theta^(2i / 128)` with torch's f32 rounding (`theta ** (arange.float() / dim)`, then the reciprocal): at
/// position 1M one ulp of `inv_freq` is already 0.06 rad.
pub fn rope_inv_freq() -> [f32; HEAD_DIM / 2] {
    std::array::from_fn(|i| 1.0f32 / ROPE_THETA.powf((2 * i) as f32 / HEAD_DIM as f32))
}

/// The softmax scale, `3.87 / sqrt(128)`.
pub fn softmax_scale() -> f32 {
    (QK_SCALE as f64 / (HEAD_DIM as f64).sqrt()) as f32
}

/// Buffers shared by all layers.
pub struct AttnScratch {
    /// Normed (and, on local layers, rotated) queries `[t_max, 4096]`.
    pub q: D<f16>,
    pub inv_freq: D<f32>,
    /// Partials of the split kernels, `[BLOCK_MAX, 2, splits, 16, 130]`.
    part: D<f32>,
    /// Positions of the open block's rows, plain unless it is a draft tree.
    pub tree: TreeBuf,
    t_max: usize,
}

/// Most key splits of the fast block kernels `(local, global)` (a token at a low position uses fewer, see
/// `splits_at` in `oxide-kernels/src/glimmer_attn.rs`): `GROUT_GLIMMER_ATTN_SPLITS=<local>,<global>`. Constant for
/// the process: the split of a key tile must not depend on the block or the context length (row invariance).
pub fn splits() -> (usize, usize) {
    static S: OnceLock<(usize, usize)> = OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("GROUT_GLIMMER_ATTN_SPLITS")
            .ok()
            .and_then(|v| {
                let (a, b) = v.split_once(',')?;
                let f = |x: &str| x.trim().parse::<usize>().ok().filter(|n| (1..=128).contains(n));
                Some((f(a)?, f(b)?))
            })
            .unwrap_or((8, 64))
    })
}

impl AttnScratch {
    pub fn new(stream: &Arc<Stream>, t_max: usize) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let t_max = t_max.next_multiple_of(ROW_PAD);
        let s = Self {
            q: a.zeros(&[t_max, Q_DIM])?,
            inv_freq: a.upload(rope_inv_freq().to_vec(), &[HEAD_DIM / 2])?,
            part: a.zeros(&[Self::part_len()])?,
            tree: TreeBuf::new(&mut a, t_max)?,
            t_max,
        };
        ensure!(a.bytes == Self::bytes(t_max), "attention scratch accounting");
        Ok(s)
    }

    fn part_len() -> usize {
        BLOCK_MAX * NUM_HEADS * splits().0.max(splits().1) * PART_ROW
    }

    pub fn bytes(t_max: usize) -> usize {
        nbytes::<f16>(t_max.next_multiple_of(ROW_PAD) * Q_DIM) + nbytes::<f32>(HEAD_DIM / 2 + Self::part_len()) + TreeBuf::bytes(t_max.next_multiple_of(ROW_PAD))
    }
}

/// Scratch of the prefill attention over an NVFP4 cache with exact own rows: one layer's K / V in f16, as a window
/// `[4, rows, 128]` of consecutive positions, and the softmax state between passes. Nothing in it outlives one
/// [`attention`] call, so it may lie in memory that is only dead during those ([`KvExpand::over`]).
pub struct KvExpand {
    x: Tensor<f16>,
    /// Running sums `[R, 4096]` and (max, weight sum) `[R, 2 * 32]`: two copies, a pass reads one and writes the other
    /// (a cuTile kernel that loads and stores one tensor has lost state before).
    acc: [Tensor<f32>; 2],
    ml: [Tensor<f32>; 2],
    rows: usize,
    /// The same memory for the MXFP8 path.
    fp8: Option<Fp8>,
    /// Cut passes to this many rows.
    limit: Option<usize>,
    t_max: usize,
    _owned: Option<(D<f16>, D<f32>)>,
}

/// One layer's K / V window in MXFP8 (e4m3 codes, power-of-two e8m0 scales), 528 bytes per position for both heads, and
/// the f16 rows it is quantized from where they are not whole committed tiles.
pub struct Fp8 {
    /// `[2, rows, 128]`
    pub k8: Tensor<f8e4m3fn>,
    /// Per (token, 32 channels), `[2, rows, 4]`.
    pub ks: Tensor<f8e8m0fnu>,
    /// `[2, rows, 128]`
    pub v8: Tensor<f8e4m3fn>,
    /// Per (32 tokens at absolute positions, channel), `[2, rows / 32, 128]`.
    pub vs: Tensor<f8e8m0fnu>,
    /// The block's exact rows behind the committed ones of the tile that holds `pos0`, `[4, R + 128, 128]`.
    pub stage: Tensor<f16>,
    pub rows: usize,
}

impl Fp8 {
    /// Bytes of one position.
    pub const ROW_BYTES: usize = NUM_KV_HEADS * 2 * (HEAD_DIM + HEAD_DIM / 32);
    /// Windows are a multiple of this many rows, so that the kernels' specialization does not vary with the buffer.
    const ROWS_ALIGN: usize = 512;

    /// Bytes of the staging rows for blocks of `r` (a multiple of 64) rows.
    fn stage_bytes(r: usize) -> usize {
        (r + FP8_TILE) * KvExpand::ROW_BYTES
    }

    /// # Safety
    /// As [`KvExpand::over`].
    unsafe fn over(stream: &Arc<Stream>, x: (u64, usize), r: usize) -> Result<Self> {
        let rows = (x.1.saturating_sub(Self::stage_bytes(r)) / Self::ROW_BYTES / Self::ROWS_ALIGN * Self::ROWS_ALIGN).min(1 << 21);
        ensure!(rows >= r + FP8_TILE, "MXFP8 KV: {rows} rows for blocks of {r}");
        let h = NUM_KV_HEADS;
        let (code, ks) = (h * rows * HEAD_DIM, h * rows * HEAD_DIM / 32);
        let at = [0, code, code + ks, 2 * code + ks, 2 * (code + ks)].map(|o| x.0 + o as u64);
        // SAFETY: inside `x`, by the sizes above.
        unsafe {
            Ok(Self {
                k8: view3(stream, at[0], [h, rows, HEAD_DIM]),
                ks: view3(stream, at[1], [h, rows, HEAD_DIM / 32]),
                v8: view3(stream, at[2], [h, rows, HEAD_DIM]),
                vs: view3(stream, at[3], [h, rows / 32, HEAD_DIM]),
                stage: view3(stream, at[4], [KV_BLOCKS, r + FP8_TILE, HEAD_DIM]),
                rows,
            })
        }
    }
}

/// # Safety
/// `p` must point to `s` live elements that outlive the view.
unsafe fn view3<T: cutile::DType>(stream: &Arc<Stream>, p: u64, s: [usize; 3]) -> Tensor<T> {
    let strides = vec![(s[1] * s[2]) as i32, s[2] as i32, 1];
    unsafe { Tensor::borrow_raw_parts(p, stream.context().clone(), s.map(|d| d as i32).to_vec(), strides) }
}

impl KvExpand {
    /// Bytes of one expanded position.
    pub const ROW_BYTES: usize = KV_BLOCKS * KvFormat::F16.row_bytes();
    /// Bytes of softmax state per query row.
    pub const STATE_ROW_BYTES: usize = 2 * nbytes::<f32>(Q_DIM + 2 * NUM_HEADS);

    /// Positions a buffer of `bytes` holds.
    pub const fn rows_in(bytes: usize) -> usize {
        bytes / Self::ROW_BYTES / KV_TILE * KV_TILE
    }

    /// Over borrowed memory, `(device address, bytes)`: as many positions as `x` holds, and the state of `t_max` rows.
    /// `fp8`: also for the MXFP8 path.
    ///
    /// # Safety
    /// Both regions must outlive the result and hold nothing live whenever [`attention`] runs.
    pub unsafe fn over(stream: &Arc<Stream>, x: (u64, usize), state: (u64, usize), t_max: usize, fp8: bool) -> Result<Self> {
        let r = t_max.next_multiple_of(ROW_PAD);
        // i32 element offsets.
        let rows = Self::rows_in(x.1).min(1 << 21);
        ensure!(rows >= r + KV_TILE, "expanded KV: {rows} rows for blocks of {t_max}");
        ensure!(state.1 >= r * Self::STATE_ROW_BYTES, "expanded KV: {} bytes of state for blocks of {t_max}", state.1);
        let c = stream.context();
        let acc = |i: usize| state.0 + (i * nbytes::<f32>(r * Q_DIM)) as u64;
        let ml = |i: usize| acc(2) + (i * nbytes::<f32>(r * 2 * NUM_HEADS)) as u64;
        let f = |p: u64, w: usize| unsafe { Tensor::borrow_raw_parts(p, c.clone(), vec![r as i32, w as i32], vec![w as i32, 1]) };
        Ok(Self {
            x: unsafe {
                Tensor::borrow_raw_parts(
                    x.0,
                    c.clone(),
                    vec![KV_BLOCKS as i32, rows as i32, HEAD_DIM as i32],
                    vec![(rows * HEAD_DIM) as i32, HEAD_DIM as i32, 1],
                )
            },
            acc: [f(acc(0), Q_DIM), f(acc(1), Q_DIM)],
            ml: [f(ml(0), 2 * NUM_HEADS), f(ml(1), 2 * NUM_HEADS)],
            rows,
            fp8: if fp8 { Some(unsafe { Fp8::over(stream, x, r) }?) } else { None },
            limit: None,
            t_max,
            _owned: None,
        })
    }

    /// In its own memory, for callers without an engine: room for `rows` positions on either path.
    pub fn new(stream: &Arc<Stream>, rows: usize, t_max: usize, fp8: bool) -> Result<Self> {
        let r = t_max.next_multiple_of(ROW_PAD);
        let mut rows = rows.next_multiple_of(KV_TILE).max(r + KV_TILE);
        if fp8 {
            let b = rows.max(r + FP8_TILE).next_multiple_of(Fp8::ROWS_ALIGN) * Fp8::ROW_BYTES + Fp8::stage_bytes(r);
            rows = rows.max(b.div_ceil(Self::ROW_BYTES).next_multiple_of(KV_TILE));
        }
        let mut a = Alloc::new(stream);
        let x = a.zeros::<f16>(&[KV_BLOCKS * rows * HEAD_DIM])?;
        let st = a.zeros::<f32>(&[r * Self::STATE_ROW_BYTES / 4])?;
        // SAFETY: owned below, never handed out for anything else.
        let mut s = unsafe { Self::over(stream, (dptr(&x), rows * Self::ROW_BYTES), (dptr(&st), r * Self::STATE_ROW_BYTES), t_max, fp8) }?;
        s._owned = Some((x, st));
        Ok(s)
    }

    /// Positions one pass can hold, at long context.
    pub fn rows(&self) -> usize {
        self.fp8.as_ref().map_or(self.rows, |f| f.rows)
    }

    /// Makes every pass use at most `rows` positions, to reach the segmented variant with a short context (warmup,
    /// tests); `None`: all there are.
    pub fn set_limit(&mut self, rows: Option<usize>) -> Result<()> {
        let most = self.rows.min(self.rows());
        ensure!(rows.is_none_or(|n| n <= most && n % KV_TILE == 0 && n >= KV_TILE), "expanded KV: passes of {rows:?} rows, {most} allocated");
        self.limit = rows;
        Ok(())
    }

    /// The MXFP8 window (tests).
    pub fn fp8(&self) -> Option<&Fp8> {
        self.fp8.as_ref()
    }

    /// Bytes the attention may write from the start of the borrowed `x` region on.
    pub fn bytes(&self) -> usize {
        let b = |f: &Fp8| f.rows * Fp8::ROW_BYTES + f.stage.shape()[1] as usize * Self::ROW_BYTES;
        self.fp8.as_ref().map_or(0, b).max(self.rows * Self::ROW_BYTES)
    }

    /// The expanded positions (tests).
    pub fn tensor(&self) -> &Tensor<f16> {
        &self.x
    }
}

/// Key positions of each pass of a block `[pos0, pos0 + t)`, at most `limit` (a multiple of `tile`) rows each:
/// consecutive, starting at multiples of `tile`, as few as possible, the whole block in the last one. The last
/// range ends with the block.
fn passes(pos0: usize, t: usize, limit: usize, tile: usize) -> Result<Vec<std::ops::Range<usize>>> {
    let end = pos0 + t;
    let last = end.saturating_sub(limit).next_multiple_of(tile);
    ensure!(last <= pos0, "expanded KV: a block of {t} rows at {pos0} in passes of {limit}");
    let mut v: Vec<_> = (0..last).step_by(limit).map(|a| a..(a + limit).min(last)).collect();
    v.push(last..end);
    Ok(v)
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("kernel `{name}` failed: {e:?}")
}

/// Attention of the open block's `t` rows in `layer`: `proj` (fused q|k|v|gate, f32 `[R, 8704]`) → `out` (f16
/// `[R, 4096]`, gated, the input of `o_proj`), `R >= t` a multiple of 64. Writes the block's K / V into the layer's
/// staged rows. `sp` holds the block's `pos0` (word 0) and `t` (word 1). `x` is needed where [`KvConfig::expands`].
#[allow(clippy::too_many_arguments)]
pub fn attention(
    ctx: &ExecutionContext,
    sp: &Tensor<i32>,
    t: usize,
    kv: &GlimmerKv,
    layer: usize,
    proj: &Tensor<f32>,
    sc: &AttnScratch,
    x: Option<&KvExpand>,
    out: &Tensor<f16>,
    path: AttnPath,
) -> Result<()> {
    let (_, open) = kv.block().ok_or_else(|| anyhow!("attention outside a KV block"))?;
    ensure!(open == t, "attention over {t} rows in a block of {open}");
    ensure!(t <= sc.t_max, "attention: {t} rows, scratch for {}", sc.t_max);
    let rows = |s: &[i32], w: usize| s.len() == 2 && s[1] as usize == w && s[0] as usize >= t && s[0] as usize % ROW_PAD == 0;
    ensure!(rows(proj.shape(), QKVG_ROWS) && rows(out.shape(), Q_DIM), "attention: proj {:?}, out {:?}", proj.shape(), out.shape());
    ensure!(layer < kv.layers.len(), "attention: layer {layer}");
    if expanded(kv, layer, t) {
        if kv.config().fp8_prefill() {
            return attend_fp8(ctx, sp, t, kv, layer, proj, sc, need(x)?, out);
        }
        return attend_expanded(ctx, sp, t, kv, layer, proj, sc, need(x)?, out);
    }
    prep(ctx, sp, t, kv, layer, proj, sc, x)?;
    if path == AttnPath::Fast && t <= BLOCK_MAX && crate::inkling::simt::ptx().is_some() {
        return attend_block(ctx, sp, t, kv, layer, proj, sc, out);
    }
    attend(ctx, sp, t, kv, layer, proj, sc, out, None)
}

fn need(x: Option<&KvExpand>) -> Result<&KvExpand> {
    x.ok_or_else(|| anyhow!("attention over an NVFP4 cache with exact own rows needs the expansion scratch"))
}

/// Whether this block reads the layer's cache through [`KvExpand`].
fn expanded(kv: &GlimmerKv, layer: usize, t: usize) -> bool {
    kv.config().expands() && kv.layers[layer].kind == LayerKind::Global && t > BLOCK_MAX
}

/// Prefill attention over an NVFP4 cache, read as f16 (module doc). Per pass: the committed rows, then (last pass) the
/// block's exact ones, which overwrite the stale end of the tile that holds `pos0`, then the attention.
#[allow(clippy::too_many_arguments)]
fn attend_expanded(
    ctx: &ExecutionContext,
    sp: &Tensor<i32>,
    t: usize,
    kv: &GlimmerKv,
    layer: usize,
    proj: &Tensor<f32>,
    sc: &AttnScratch,
    x: &KvExpand,
    out: &Tensor<f16>,
) -> Result<()> {
    let (pos0, _) = kv.block().ok_or_else(|| anyhow!("attention outside a KV block"))?;
    ensure!(t <= x.t_max, "attention: {t} rows, expansion scratch for {}", x.t_max);
    let ps = passes(pos0, t, x.limit.unwrap_or(x.rows), KV_TILE)?;
    let (n, last) = (ps.len(), ps[ps.len() - 1].start);
    if n > 1 {
        // The queries alone: the block's K / V rows would be overwritten by the passes before the last.
        prep_cols(ctx, sp, t, kv, layer, proj, sc, Some((&x.x, last)), 0..NUM_HEADS)?;
    }
    for (i, p) in ps.iter().enumerate() {
        expand(ctx, kv, layer, x, p.start, p.end.min(pos0))?;
        if i + 1 == n {
            let first = if n > 1 { NUM_HEADS } else { 0 };
            prep_cols(ctx, sp, t, kv, layer, proj, sc, Some((&x.x, last)), first..PREP_COLS)?;
        }
        let pass = Pass { x, seg: (n > 1).then_some((i, p.clone())) };
        attend(ctx, sp, t, kv, layer, proj, sc, out, Some(pass))?;
    }
    Ok(())
}

/// [`attend_expanded`] with MXFP8 operands ([`KvConfig::fp8`](super::kv::KvConfig::fp8)). Whole committed tiles go from NVFP4 straight to MXFP8. The
/// tile that holds `pos0` and the block's rows behind it meet in f16 first, because a V scale covers 32 rows.
/// The quantized queries lie in the memory of the f16 ones.
#[allow(clippy::too_many_arguments)]
fn attend_fp8(
    ctx: &ExecutionContext,
    sp: &Tensor<i32>,
    t: usize,
    kv: &GlimmerKv,
    layer: usize,
    proj: &Tensor<f32>,
    sc: &AttnScratch,
    x: &KvExpand,
    out: &Tensor<f16>,
) -> Result<()> {
    let f = x.fp8.as_ref().ok_or_else(|| anyhow!("MXFP8 attention needs its scratch"))?;
    let (pos0, _) = kv.block().ok_or_else(|| anyhow!("attention outside a KV block"))?;
    ensure!(t <= x.t_max, "attention: {t} rows, expansion scratch for {}", x.t_max);
    let c = fp8_cfg();
    ensure!(FP8_TILE % c.bn == 0 && ROW_PAD % c.bq == 0, "MXFP8 tiles {c:?}");
    // SAFETY: `[t_max, 4096]` f16 hold 4096 codes and 128 scales per row; nothing else is in there.
    let (q8, qs): (Tensor<f8e4m3fn>, Tensor<f8e8m0fnu>) = unsafe {
        let v = |off: usize, w: usize| (dptr(&sc.q) + off as u64, proj.context().clone(), vec![sc.t_max as i32, w as i32], vec![w as i32, 1]);
        let (a, b) = (v(0, Q_DIM), v(sc.t_max * Q_DIM, Q_DIM / 32));
        (Tensor::borrow_raw_parts(a.0, a.1, a.2, a.3), Tensor::borrow_raw_parts(b.0, b.1, b.2, b.3))
    };
    unsafe {
        gl_prep_q8(&q8, &qs, proj)
            .generics(vec![PREP_BT.to_string(), (PREP_BT * 4).to_string()])
            .grid((t.div_ceil(PREP_BT) as u32, NUM_HEADS as u32, 1))
            .execute(ctx)
    }
    .map_err(kerr("gl_prep_q8"))?;
    // A limit fits blocks of `KV_TILE` less; here that takes another tile.
    let limit = x.limit.map_or(f.rows, |n| (n + KV_TILE).next_multiple_of(FP8_TILE).min(f.rows));
    let ps = passes(pos0, t, limit, FP8_TILE)?;
    let mixed = pos0 / KV_TILE * KV_TILE;
    for (i, p) in ps.iter().enumerate() {
        quant_fp8(ctx, kv, layer, f, p.start, p.end.min(mixed))?;
        if i + 1 == ps.len() {
            expand_to(ctx, kv, layer, &f.stage, mixed, pos0)?;
            prep_cols(ctx, sp, t, kv, layer, proj, sc, Some((&f.stage, mixed)), NUM_HEADS..PREP_COLS)?;
            // Zeros up to the end of the last key tile.
            let dst = mixed - p.start;
            kv_fp8(ctx, kv, layer, f, Some(pos0 + t - mixed), 0, dst, (pos0 + t - p.start).next_multiple_of(FP8_TILE) - dst)?;
        }
        let gate = gate_view(proj);
        let seg = ps.len() > 1;
        // `gate` stands in for the unused state tensors of a single pass.
        let (a0, ml0, a1, ml1) =
            if seg { (&x.acc[i % 2], &x.ml[i % 2], &x.acc[(i + 1) % 2], &x.ml[(i + 1) % 2]) } else { (&gate, &gate, &gate, &gate) };
        unsafe {
            gl_attend_fp8(
                out, &q8, &qs, &f.k8, &f.ks, &f.v8, &f.vs, &gate, sp, a0, ml0, a1, ml1,
                softmax_scale(),
                hint_free(p.start),
                hint_free(p.end),
            )
            .generics([c.bq, c.bn, c.bn / 32, c.lat, seg as usize].iter().map(|x| x.to_string()).collect())
            .compile_options(if c.occ > 0 { CompileOptions::default().occupancy(c.occ) } else { CompileOptions::default() })
            .grid((t.div_ceil(c.bq) as u32, NUM_HEADS as u32, 1))
            .execute(ctx)
        }
        .map_err(kerr("gl_attend_fp8"))?;
    }
    Ok(())
}

/// Committed rows `[from, to)`, both multiples of [`KV_TILE`], of a global NVFP4 layer as MXFP8 at the start of `f` (public
/// for tests and the benchmark).
pub fn quant_fp8(ctx: &ExecutionContext, kv: &GlimmerKv, layer: usize, f: &Fp8, from: usize, to: usize) -> Result<()> {
    if to <= from { Ok(()) } else { kv_fp8(ctx, kv, layer, f, None, from, 0, to - from) }
}

/// `n` rows to MXFP8 at row `dst`: from row `src` of the NVFP4 cache, or of the staged rows, of which `live` count.
#[allow(clippy::too_many_arguments)]
fn kv_fp8(ctx: &ExecutionContext, kv: &GlimmerKv, layer: usize, f: &Fp8, live: Option<usize>, src: usize, dst: usize, n: usize) -> Result<()> {
    let l = &kv.layers[layer];
    ensure!(l.format == KvFormat::Nvfp4 && src % KV_TILE == 0 && dst % KV_TILE == 0, "MXFP8 KV: rows {src} -> {dst}");
    ensure!(dst + n <= f.rows && (live.is_some() || src + n <= l.rows), "MXFP8 KV: {n} rows {src} -> {dst}");
    unsafe {
        gl_kv_fp8(
            &f.k8, &f.ks, &f.v8, &f.vs, &*l.kv4, &*l.kv4s, &f.stage,
            hint_free(src / KV_TILE),
            hint_free(dst / KV_TILE),
            hint_free(live.unwrap_or(0)),
        )
        .generics([KV_TILE, 4 * KV_TILE, KV_TILE / 32, live.is_some() as usize].iter().map(|x| x.to_string()).collect())
        .grid((KV_BLOCKS as u32, n.div_ceil(KV_TILE) as u32, 1))
        .execute(ctx)
    }
    .map_err(kerr("gl_kv_fp8"))?;
    Ok(())
}

/// Decodes committed rows `[from, to)` of a global NVFP4 layer to the start of `x` (public for tests and the benchmark).
/// `from` is a multiple of [`KV_TILE`]; whole tiles are written, so up to 63 rows past `to` hold junk.
pub fn expand(ctx: &ExecutionContext, kv: &GlimmerKv, layer: usize, x: &KvExpand, from: usize, to: usize) -> Result<()> {
    expand_to(ctx, kv, layer, &x.x, from, to)
}

fn expand_to(ctx: &ExecutionContext, kv: &GlimmerKv, layer: usize, x: &Tensor<f16>, from: usize, to: usize) -> Result<()> {
    let l = &kv.layers[layer];
    if to <= from {
        return Ok(());
    }
    ensure!(l.format == KvFormat::Nvfp4 && from % KV_TILE == 0 && to <= l.rows && to - from <= x.shape()[1] as usize, "expand: rows {from}..{to} of {}", l.rows);
    unsafe {
        gl_expand(x, &*l.kv4, &*l.kv4s, hint_free(from / KV_TILE))
            .generics(vec![KV_TILE.to_string()])
            .grid((KV_BLOCKS as u32, (to - from).div_ceil(KV_TILE) as u32, 1))
            .execute(ctx)
    }
    .map_err(kerr("gl_expand"))?;
    Ok(())
}

/// One pass of [`attend_expanded`].
struct Pass<'a> {
    x: &'a KvExpand,
    /// Pass number and key positions, if there are several.
    seg: Option<(usize, std::ops::Range<usize>)>,
}

/// Generics shared by the kernels: local, KV format code, exact own block (1: in `GlimmerKv::own`, 2: in [`KvExpand`]).
/// Only prefill chunks get exact own keys:
/// blocks of up to [`BLOCK_MAX`] rows read their own keys quantized, or a verified row would not equal a decoded one.
fn variant(kv: &GlimmerKv, layer: usize, t: usize) -> (i32, i32, i32) {
    let l = &kv.layers[layer];
    let nv = l.format == KvFormat::Nvfp4;
    let own = match nv && t > BLOCK_MAX && kv.config().own == OwnBlock::Exact {
        true if kv.config().expands() => 2,
        own => own as i32,
    };
    ((l.kind == LayerKind::Local) as i32, nv as i32, own)
}

/// Head columns of `gl_prep`: Q, K, V.
const PREP_COLS: usize = NUM_HEADS + 2 * NUM_KV_HEADS;

/// Norm, RoPE and the cache write: the first half of [`attention`] (public for the benchmark).
#[allow(clippy::too_many_arguments)]
pub fn prep(
    ctx: &ExecutionContext,
    sp: &Tensor<i32>,
    t: usize,
    kv: &GlimmerKv,
    layer: usize,
    proj: &Tensor<f32>,
    sc: &AttnScratch,
    x: Option<&KvExpand>,
) -> Result<()> {
    let x = if expanded(kv, layer, t) {
        let (x, pos0) = (need(x)?, kv.block().map_or(0, |b| b.0));
        Some((&x.x, passes(pos0, t, x.limit.unwrap_or(x.rows), KV_TILE)?.pop().map_or(0, |p| p.start)))
    } else {
        None
    };
    prep_cols(ctx, sp, t, kv, layer, proj, sc, x, 0..PREP_COLS)
}

/// [`prep`] for head columns `cols`; `x`: where the exact K / V rows go, and the position of its row 0.
#[allow(clippy::too_many_arguments)]
fn prep_cols(
    ctx: &ExecutionContext,
    sp: &Tensor<i32>,
    t: usize,
    kv: &GlimmerKv,
    layer: usize,
    proj: &Tensor<f32>,
    sc: &AttnScratch,
    x: Option<(&Tensor<f16>, usize)>,
    cols: std::ops::Range<usize>,
) -> Result<()> {
    let l = &kv.layers[layer];
    let (local, nv, own) = variant(kv, layer, t);
    let (f16_kv, x_rows, x_pos) = x.map_or((&*l.kv, 0, 0), |(x, p)| (x, x.shape()[1] as usize, p));
    unsafe {
        gl_prep(
            &*sc.q,
            f16_kv,
            &*l.kv4,
            &*l.kv4s,
            &*kv.own,
            proj,
            &*sc.inv_freq,
            sp,
            &*sc.tree.shift,
            hint_free(l.rows),
            hint_free(x_rows),
            hint_free(x_pos),
            hint_free(cols.start),
        )
        .generics(vec![PREP_BT.to_string(), local.to_string(), nv.to_string(), own.to_string()])
        .grid((t.div_ceil(PREP_BT) as u32, cols.len() as u32, 1))
        .execute(ctx)
    }
    .map_err(kerr("gl_prep"))?;
    Ok(())
}

struct Simt {
    split_f16: Arc<Function>,
    split_nvfp4: Arc<Function>,
    split_nvfp4_fp8: Arc<Function>,
    merge: Arc<Function>,
}

fn simt() -> Result<&'static Simt> {
    static K: OnceLock<std::result::Result<Simt, String>> = OnceLock::new();
    K.get_or_init(|| {
        let load = || -> Result<Simt> {
            let module = simt_gemv::module()?;
            let f = |n: &str| module.load_function(n).map(Arc::new).map_err(|e| anyhow!("{n}: {e:?}"));
            Ok(Simt { split_f16: f("glm_attn_split_f16")?, split_nvfp4: f("glm_attn_split_nvfp4")?, split_nvfp4_fp8: f("glm_attn_split_nvfp4_fp8")?, merge: f("glm_attn_merge")? })
        };
        load().map_err(|e| format!("{e:#}"))
    })
    .as_ref()
    .map_err(|e| anyhow!("{e}"))
}

/// Loads the cuda-oxide module, so that a first launch inside a graph capture does not.
pub fn preload() -> Result<()> {
    if crate::inkling::simt::ptx().is_some() { simt().map(|_| ()) } else { Ok(()) }
}

/// Decode / verify attention: split-K over the cache, then merge + gate.
#[allow(clippy::too_many_arguments)]
fn attend_block(
    ctx: &ExecutionContext,
    sp: &Tensor<i32>,
    t: usize,
    kv: &GlimmerKv,
    layer: usize,
    proj: &Tensor<f32>,
    sc: &AttnScratch,
    out: &Tensor<f16>,
) -> Result<()> {
    let l = &kv.layers[layer];
    let k = simt()?;
    let (window, splits) = match l.kind {
        LayerKind::Local => (kv.config().window, splits().0),
        LayerKind::Global => (0, splits().1),
    };
    let (f, codes) = match l.format {
        KvFormat::F16 => (&k.split_f16, dptr(&l.kv)),
        KvFormat::Nvfp4 if l.kind == LayerKind::Global && step_fp8() => (&k.split_nvfp4_fp8, dptr(&l.kv4)),
        KvFormat::Nvfp4 => (&k.split_nvfp4, dptr(&l.kv4)),
    };
    let args = (dptr(&sc.part), dptr(&sc.q), codes, dptr(&l.kv4s), dptr(sp), dptr(&sc.tree.words), l.rows as u32, window as u32, softmax_scale());
    let grid = (t as u32, splits as u32, NUM_KV_HEADS as u32);
    // SAFETY: the tensors outlive the launch (they belong to the caller's engine state); shapes checked in `attention`.
    unsafe { simt_gemv::launch(ctx, f, grid, 128, pdl(), |b| { b.push_args(args); }) }?;
    let gate = dptr(proj) + nbytes::<f32>(QKVG_ROWS - Q_DIM) as u64;
    let args = (dptr(out), dptr(&sc.part), gate, dptr(sp), dptr(&sc.tree.words), QKVG_ROWS as u32, splits as u32);
    // SAFETY: as above.
    unsafe { simt_gemv::launch(ctx, &k.merge, (t as u32, (NUM_HEADS / 4) as u32, 1), 128, pdl(), |b| { b.push_args(args); }) }
}

/// Decode and verify blocks attend the global NVFP4 layers with e4m3 operands (`glm_attn_split_nvfp4_fp8`, lossy).
/// On by default (user decision, 2026-12-22); `GROUT_GLIMMER_ATTN_STEP_FP8=0` keeps f16 operands. Fixed for the
/// process: a verified row must equal a decoded one.
pub fn step_fp8() -> bool {
    static P: OnceLock<bool> = OnceLock::new();
    *P.get_or_init(|| std::env::var("GROUT_GLIMMER_ATTN_STEP_FP8").map_or(true, |v| v != "0"))
}

/// Programmatic dependent launch of the fast path's kernels (`GROUT_GLIMMER_PDL=0`: off).
fn pdl() -> bool {
    static P: OnceLock<bool> = OnceLock::new();
    *P.get_or_init(|| std::env::var("GROUT_GLIMMER_PDL").map_or(true, |v| v != "0"))
}

/// The gate columns of `proj` as `[R, 4096]`.
fn gate_view(proj: &Tensor<f32>) -> Tensor<f32> {
    // SAFETY: a strided view inside `proj`, which outlives every launch that gets it.
    unsafe {
        Tensor::borrow_raw_parts(
            dptr(proj) + nbytes::<f32>(QKVG_ROWS - Q_DIM) as u64,
            proj.context().clone(),
            vec![proj.shape()[0], Q_DIM as i32],
            vec![QKVG_ROWS as i32, 1],
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn attend(
    ctx: &ExecutionContext,
    sp: &Tensor<i32>,
    t: usize,
    kv: &GlimmerKv,
    layer: usize,
    proj: &Tensor<f32>,
    sc: &AttnScratch,
    out: &Tensor<f16>,
    pass: Option<Pass>,
) -> Result<()> {
    let l = &kv.layers[layer];
    // An expanded cache is an f16 one.
    let (local, nv, own) = if pass.is_some() { (0, 0, 0) } else { variant(kv, layer, t) };
    let TileCfg { bq, hq, bn, occ, lat } = if t <= BLOCK_MAX { SMALL } else { prefill_cfg() };
    let gate = gate_view(proj);
    let f16_kv = pass.as_ref().map_or(&*l.kv, |p| &p.x.x);
    let seg = pass.as_ref().and_then(|p| p.seg.as_ref().map(|s| (p.x, s)));
    // `gate` stands in for the unused state tensors of a single pass.
    let (a0, ml0, a1, ml1, keys) = match seg {
        Some((x, (i, p))) => (&x.acc[i % 2], &x.ml[i % 2], &x.acc[(i + 1) % 2], &x.ml[(i + 1) % 2], p.clone()),
        None => (&gate, &gate, &gate, &gate, 0..0),
    };
    unsafe {
        gl_attend(
            out,
            &*sc.q,
            f16_kv,
            &*l.kv4,
            &*l.kv4s,
            &*kv.own,
            &gate,
            sp,
            a0,
            ml0,
            a1,
            ml1,
            hint_free(l.rows),
            hint_free(kv.config().window),
            softmax_scale(),
            hint_free(keys.start),
            hint_free(keys.end),
        )
        .generics([bq, hq, hq * HEAD_DIM, bq * hq, bn, local as usize, nv as usize, own as usize, lat, seg.is_some() as usize].iter().map(|x| x.to_string()).collect())
        .compile_options(if occ > 0 { CompileOptions::default().occupancy(occ) } else { CompileOptions::default() })
        .grid((t.div_ceil(bq) as u32, (NUM_HEADS / hq) as u32, 1))
        .execute(ctx)
    }
    .map_err(kerr("gl_attend"))?;
    Ok(())
}

pub use glimmer_attn_kernels::{gl_attend, gl_attend_fp8, gl_expand, gl_kv_fp8, gl_prep, gl_prep_q8};

#[cutile::module]
pub mod glimmer_attn_kernels {
    use cutile::core::*;

    fn sp_get(sp: &Tensor<i32, { [-1] }>, i: i32) -> i32 {
        let v: Tile<i32, { [1] }> = sp.partition(const_shape![1]).load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    fn imin(a: i32, b: i32) -> i32 {
        let t: Tile<i32, { [] }> = min_tile(scalar_to_tile(a), scalar_to_tile(b));
        tile_to_scalar(t)
    }

    fn imax(a: i32, b: i32) -> i32 {
        let t: Tile<i32, { [] }> = max_tile(scalar_to_tile(a), scalar_to_tile(b));
        tile_to_scalar(t)
    }

    /// Masked scatter of a `[R, C]` tile to `base[row[r] * C + c]`, after `tok`.
    fn scatter_rows<E: ElementType, const R: i32, const C: i32>(
        base: *const E,
        x: Tile<E, { [R, C] }>,
        row: Tile<i32, { [R] }>,
        live: Tile<bool, { [R] }>,
        tok: Token,
    ) {
        let col: Tile<i32, { [C] }> = iota(const_shape![C]);
        let col2: Tile<i32, { [R, C] }> = col.reshape(const_shape![1, C]).broadcast(const_shape![R, C]);
        let row2: Tile<i32, { [R, C] }> = row.reshape(const_shape![R, 1]).broadcast(const_shape![R, C]);
        let cc: Tile<i32, { [R, C] }> = broadcast_scalar(C, const_shape![R, C]);
        let off: Tile<i32, { [R, C] }> = row2 * cc + col2;
        let live2: Tile<bool, { [R, C] }> = live.reshape(const_shape![R, 1]).broadcast(const_shape![R, C]);
        let b: PointerTile<*const E, { [] }> = pointer_to_tile(base);
        let b1: PointerTile<*const E, { [1, 1] }> = b.reshape(const_shape![1, 1]);
        let b2: PointerTile<*const E, { [R, C] }> = b1.broadcast(const_shape![R, C]);
        let pc: PointerTile<*const E, { [R, C] }> = addptr_tile(b2, off);
        let pm: PointerTile<*mut E, { [R, C] }> = cast_tile_mut(pc);
        // SAFETY: callers pass rows inside the tensor behind `base`.
        let _s: Token =
            unsafe { store_ptr_tko(pm, x, ordering::Relaxed, Some(scope::Device), Some(live2), Some(tok), Latency::<0>) };
    }

    /// QAT NVFP4 rows at global scale 1: per 16 channels `s = e4m3(clamp(amax / 6, 2^-9, 448))`, code = e2m1
    /// round-to-nearest-even of `|x| / s` by counting midpoints passed (strict where the even code is below), sign from
    /// the f32 sign bit. Packed bytes (even channel in the low nibble) and scale bytes.
    fn nvfp4_encode<const R: i32>(x: Tile<f32, { [R, 128] }>) -> (Tile<u8, { [R, 64] }>, Tile<u8, { [R, 8] }>) {
        let g: Tile<f32, { [R, 8, 16] }> = x.reshape(const_shape![R, 8, 16]);
        let a: Tile<f32, { [R, 8, 16] }> = absf(g);
        let amax: Tile<f32, { [R, 8] }> = reduce_max(a, 2i32);
        let six: Tile<f32, { [R, 8] }> = constant(6.0f32, const_shape![R, 8]);
        let lo: Tile<f32, { [R, 8] }> = constant(0.001953125f32, const_shape![R, 8]);
        let hi: Tile<f32, { [R, 8] }> = constant(448.0f32, const_shape![R, 8]);
        let s: Tile<f32, { [R, 8] }> = min_tile(max_tile(amax / six, lo), hi);
        let s8: Tile<f8e4m3fn, { [R, 8] }> = convert_tile(s);
        let sf: Tile<f32, { [R, 8] }> = convert_tile(s8);
        let sb: Tile<f32, { [R, 8, 16] }> = sf.reshape(const_shape![R, 8, 1]).broadcast(const_shape![R, 8, 16]);
        let one: Tile<i32, { [R, 8, 16] }> = constant(1i32, const_shape![R, 8, 16]);
        let zero: Tile<i32, { [R, 8, 16] }> = constant(0i32, const_shape![R, 8, 16]);
        let c025: Tile<f32, { [R, 8, 16] }> = constant(0.25f32, const_shape![R, 8, 16]);
        let c075: Tile<f32, { [R, 8, 16] }> = constant(0.75f32, const_shape![R, 8, 16]);
        let c125: Tile<f32, { [R, 8, 16] }> = constant(1.25f32, const_shape![R, 8, 16]);
        let c175: Tile<f32, { [R, 8, 16] }> = constant(1.75f32, const_shape![R, 8, 16]);
        let c250: Tile<f32, { [R, 8, 16] }> = constant(2.5f32, const_shape![R, 8, 16]);
        let c350: Tile<f32, { [R, 8, 16] }> = constant(3.5f32, const_shape![R, 8, 16]);
        let c500: Tile<f32, { [R, 8, 16] }> = constant(5.0f32, const_shape![R, 8, 16]);
        let code: Tile<i32, { [R, 8, 16] }> = select(gt_tile(a, c025 * sb), one, zero)
            + select(ge_tile(a, c075 * sb), one, zero)
            + select(gt_tile(a, c125 * sb), one, zero)
            + select(ge_tile(a, c175 * sb), one, zero)
            + select(gt_tile(a, c250 * sb), one, zero)
            + select(ge_tile(a, c350 * sb), one, zero)
            + select(gt_tile(a, c500 * sb), one, zero);
        let bits: Tile<i32, { [R, 8, 16] }> = bitcast(g);
        let eight: Tile<i32, { [R, 8, 16] }> = constant(8i32, const_shape![R, 8, 16]);
        let code: Tile<i32, { [R, 8, 16] }> = code + select(lt_tile(bits, zero), eight, zero);
        let c3: Tile<i32, { [R, 64, 2] }> = code.reshape(const_shape![R, 64, 2]);
        let z: Tile<i32, { [] }> = scalar_to_tile(0i32);
        let lo_n: Tile<i32, { [R, 64, 1] }> = extract(c3, [z, z, scalar_to_tile(0i32)]);
        let hi_n: Tile<i32, { [R, 64, 1] }> = extract(c3, [z, z, scalar_to_tile(1i32)]);
        let c16: Tile<i32, { [R, 64, 1] }> = constant(16i32, const_shape![R, 64, 1]);
        let byte: Tile<i32, { [R, 64, 1] }> = lo_n + hi_n * c16;
        let b8: Tile<u8, { [R, 64, 1] }> = trunci(byte, overflow::NoUnsignedWrap);
        let sbytes: Tile<u8, { [R, 8] }> = bitcast(s8);
        (b8.reshape(const_shape![R, 64]), sbytes)
    }

    /// Encodes rows into the NVFP4 cache. Its own function because the DSL leaves the callee's generic name in a
    /// returned tuple's types: the caller's must be called `R` too.
    fn store_nvfp4<const R: i32>(
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        x: Tile<f32, { [R, 128] }>,
        row: Tile<i32, { [R] }>,
        live: Tile<bool, { [R] }>,
        tok: Token,
    ) {
        let (c, s): (Tile<u8, { [R, 64] }>, Tile<u8, { [R, 8] }>) = nvfp4_encode::<R>(x);
        scatter_rows::<u8, R, 64>(kv4.as_ptr(), c, row, live, tok);
        scatter_rows::<u8, R, 8>(kv4s.as_ptr(), s, row, live, tok);
    }

    /// Packed e2m1 pairs times their e4m3 block scales, exact in f16.
    fn nvfp4_decode<const R: i32>(c: Tile<u8, { [R, 64] }>, sb: Tile<u8, { [R, 8] }>) -> Tile<f16, { [R, 128] }> {
        // The 3 magnitude bits at f16 bit 9 are the e2m1 value times 2^-14, subnormals included.
        let x: Tile<i32, { [R, 64] }> = exti(c);
        let lm: Tile<i32, { [R, 64] }> = constant(7i32, const_shape![R, 64]);
        let ls: Tile<i32, { [R, 64] }> = constant(8i32, const_shape![R, 64]);
        let hm: Tile<i32, { [R, 64] }> = constant(112i32, const_shape![R, 64]);
        let hs: Tile<i32, { [R, 64] }> = constant(128i32, const_shape![R, 64]);
        let s5: Tile<i32, { [R, 64] }> = constant(5i32, const_shape![R, 64]);
        let s9: Tile<i32, { [R, 64] }> = constant(9i32, const_shape![R, 64]);
        let s12: Tile<i32, { [R, 64] }> = constant(12i32, const_shape![R, 64]);
        let lo: Tile<i32, { [R, 64] }> = ((x & lm) << s9) | ((x & ls) << s12);
        let hi: Tile<i32, { [R, 64] }> = ((x & hm) << s5) | ((x & hs) << ls);
        let lo: Tile<i16, { [R, 64] }> = trunci(lo, overflow::NoUnsignedWrap);
        let hi: Tile<i16, { [R, 64] }> = trunci(hi, overflow::NoUnsignedWrap);
        let n: Tile<i16, { [R, 64, 2] }> = cat(lo.reshape(const_shape![R, 64, 1]), hi.reshape(const_shape![R, 64, 1]), 2i32);
        let cf: Tile<f16, { [R, 128] }> = bitcast(n.reshape(const_shape![R, 128]));
        let up: Tile<f32, { [R, 128] }> = constant(16384.0f32, const_shape![R, 128]);
        let up: Tile<f16, { [R, 128] }> = convert_tile(up);
        let cf: Tile<f16, { [R, 128] }> = cf * up;
        let s8: Tile<f8e4m3fn, { [R, 8] }> = bitcast(sb);
        let sf: Tile<f16, { [R, 8] }> = convert_tile(s8);
        let v: Tile<f16, { [R, 8, 16] }> =
            cf.reshape(const_shape![R, 8, 16]) * sf.reshape(const_shape![R, 8, 1]).broadcast(const_shape![R, 8, 16]);
        v.reshape(const_shape![R, 128])
    }

    /// `x * rsqrt(mean(x^2) + 1e-5)` per row.
    fn rms_rows<const R: i32>(x: Tile<f32, { [R, 128] }>) -> Tile<f32, { [R, 128] }> {
        let ss: Tile<f32, { [R] }> = reduce_sum(x * x, 1i32);
        let ss: Tile<f32, { [R, 1] }> = ss.reshape(const_shape![R, 1]);
        let iw: Tile<f32, { [R, 1] }> = constant(0.0078125f32, const_shape![R, 1]);
        let eps: Tile<f32, { [R, 1] }> = constant(1.0e-5f32, const_shape![R, 1]);
        let r: Tile<f32, { [R, 1] }> = rsqrt(ss * iw + eps, ftz::Disabled);
        x * r.broadcast(const_shape![R, 128])
    }

    /// Half-split RoPE at positions `p`: pairs (i, i + 64).
    fn rope_rows<const R: i32>(
        x: Tile<f32, { [R, 128] }>,
        p: Tile<i32, { [R] }>,
        inv_freq: &Tensor<f32, { [-1] }>,
    ) -> Tile<f32, { [R, 128] }> {
        let pf: Tile<f32, { [R] }> = itof(p, rounding::NearestEven);
        let pf2: Tile<f32, { [R, 64] }> = pf.reshape(const_shape![R, 1]).broadcast(const_shape![R, 64]);
        let invf: Tile<f32, { [64] }> = inv_freq.partition(const_shape![64]).load([0i32]);
        let th: Tile<f32, { [R, 64] }> = pf2 * invf.reshape(const_shape![1, 64]).broadcast(const_shape![R, 64]);
        let c: Tile<f32, { [R, 64] }> = cos(th);
        let s: Tile<f32, { [R, 64] }> = sin(th);
        let z: Tile<i32, { [] }> = scalar_to_tile(0i32);
        let x1: Tile<f32, { [R, 64] }> = extract(x, [z, scalar_to_tile(0i32)]);
        let x2: Tile<f32, { [R, 64] }> = extract(x, [z, scalar_to_tile(1i32)]);
        let y1: Tile<f32, { [R, 64] }> = x1 * c - x2 * s;
        let y2: Tile<f32, { [R, 64] }> = x2 * c + x1 * s;
        let y: Tile<f32, { [R, 128] }> = cat(y1, y2, 1i32);
        y
    }

    /// Q / K / V heads of `BT` tokens (module doc of `attn.rs`). Grid: (⌈t / BT⌉, 36): columns 0..32 Q heads,
    /// 32..34 K, 34..36 V, from `col0` on (which also keeps the grid's y extent untied from `q_out`'s 32 column tiles).
    /// `OWN == 2`: the exact rows go to `kv`, `x_rows` rows per block, whose row 0 is position `x_pos`.
    #[cutile::entry(print_ir = false)]
    unsafe fn gl_prep<const BT: i32, const LOCAL: i32, const NV: i32, const OWN: i32>(
        q_out: &Tensor<f16, { [-1, -1] }>,
        kv: &Tensor<f16, { [-1, -1, -1] }>,
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        own: &Tensor<f16, { [-1, -1, -1] }>,
        proj: &Tensor<f32, { [-1, -1] }>,
        inv_freq: &Tensor<f32, { [-1] }>,
        step: &Tensor<i32, { [-1] }>,
        shift: &Tensor<i32, { [-1] }>,
        cache_rows: f32,
        x_rows: f32,
        x_pos: f32,
        col0: f32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { q_out.set_token(gtok); own.set_token(gtok); proj.set_token(gtok); step.set_token(gtok); shift.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let t_len: i32 = sp_get(step, 1i32);
        let cache_rows: i32 = convert_scalar(cache_rows);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tb: i32 = pid.0;
        let col0: i32 = convert_scalar(col0);
        let j: i32 = pid.1 + col0;
        let r: Tile<i32, { [BT] }> = iota(const_shape![BT]);
        let r: Tile<i32, { [BT] }> = r + broadcast_scalar(tb * BT, const_shape![BT]);
        let p: Tile<i32, { [BT] }> = r + broadcast_scalar(pos0, const_shape![BT]);
        let mut x: Tile<f32, { [BT, 128] }> = proj.partition(const_shape![BT, 128]).load([tb, j]);
        if j < 34i32 {
            x = rms_rows::<BT>(x);
            if LOCAL == 1i32 {
                // Rows of a draft tree share positions (`super::tree`).
                let d: Tile<i32, { [BT] }> = shift.partition(const_shape![BT]).load([tb]);
                x = rope_rows::<BT>(x, p + d, inv_freq);
            }
        }
        let x16: Tile<f16, { [BT, 128] }> = convert_tile(x);
        if j < 32i32 {
            let mut op = unsafe { q_out.partition_full_mut(const_shape![BT, 128]) };
            op.store(x16, [tb, j]);
        } else {
            let blk: i32 = j - 32i32;
            let live: Tile<bool, { [BT] }> = lt_tile(r, broadcast_scalar(t_len, const_shape![BT]));
            let mut row: Tile<i32, { [BT] }> = p;
            if LOCAL == 1i32 {
                row = p % broadcast_scalar(cache_rows, const_shape![BT]);
            }
            let row: Tile<i32, { [BT] }> = row + broadcast_scalar(blk * cache_rows, const_shape![BT]);
            if NV == 0i32 {
                scatter_rows::<f16, BT, 128>(kv.as_ptr(), x16, row, live, gtok);
            } else {
                store_nvfp4::<BT>(kv4, kv4s, x, row, live, gtok);
                if OWN == 1i32 {
                    let mut op = unsafe { own.partition_full_mut(const_shape![1, BT, 128]) };
                    op.store(x16.reshape(const_shape![1, BT, 128]), [blk, tb, 0i32]);
                }
                if OWN == 2i32 {
                    let x_rows: i32 = convert_scalar(x_rows);
                    let x_pos: i32 = convert_scalar(x_pos);
                    let xr: Tile<i32, { [BT] }> = p + broadcast_scalar(blk * x_rows - x_pos, const_shape![BT]);
                    scatter_rows::<f16, BT, 128>(kv.as_ptr(), x16, xr, live, gtok);
                }
            }
        }
    }

    /// Row tiles `tile0..` of an NVFP4 cache, decoded to f16 (the values `load_tile` gives). Grid: (4 blocks, tiles).
    #[cutile::entry(print_ir = false)]
    unsafe fn gl_expand<const BT: i32>(
        out: &Tensor<f16, { [-1, -1, -1] }>,
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        tile0: f32,
    ) {
        // `out` may alias buffers earlier kernels used.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(gtok); kv4.set_token(gtok); kv4s.set_token(gtok); }
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tile0: i32 = convert_scalar(tile0);
        let c: Tile<u8, { [1, BT, 64] }> = kv4.partition(const_shape![1, BT, 64]).load([pid.0, pid.1 + tile0, 0i32]);
        let s: Tile<u8, { [1, BT, 8] }> = kv4s.partition(const_shape![1, BT, 8]).load([pid.0, pid.1 + tile0, 0i32]);
        let x: Tile<f16, { [BT, 128] }> = nvfp4_decode::<BT>(c.reshape(const_shape![BT, 64]), s.reshape(const_shape![BT, 8]));
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BT, 128]) };
        op.store(x.reshape(const_shape![1, BT, 128]), [pid.0, pid.1, 0i32]);
    }

    /// K or V tile: `BN` rows of block `blk` at row tile `jt` of the cache.
    fn load_tile<const BN: i32, const NV: i32, const LAT: i32>(
        kv: &Tensor<f16, { [-1, -1, -1] }>,
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        blk: i32,
        jt: i32,
    ) -> Tile<f16, { [BN, 128] }> {
        if NV == 0i32 {
            let x3: Tile<f16, { [1, BN, 128] }> = kv.partition(const_shape![1, BN, 128]).load_pipelined::<LAT>([blk, jt, 0i32]);
            x3.reshape(const_shape![BN, 128])
        } else {
            let c: Tile<u8, { [1, BN, 64] }> = kv4.partition(const_shape![1, BN, 64]).load_pipelined::<LAT>([blk, jt, 0i32]);
            let s: Tile<u8, { [1, BN, 8] }> = kv4s.partition(const_shape![1, BN, 8]).load_pipelined::<LAT>([blk, jt, 0i32]);
            nvfp4_decode::<BN>(c.reshape(const_shape![BN, 64]), s.reshape(const_shape![BN, 8]))
        }
    }

    /// K or V tile `jt` of the block's exact copy.
    fn load_own<const BN: i32, const LAT: i32>(own: &Tensor<f16, { [-1, -1, -1] }>, blk: i32, jt: i32) -> Tile<f16, { [BN, 128] }> {
        let x3: Tile<f16, { [1, BN, 128] }> = own.partition(const_shape![1, BN, 128]).load_pipelined::<LAT>([blk, jt, 0i32]);
        x3.reshape(const_shape![BN, 128])
    }

    /// Attention of `BM = BQ * HQ` query rows (`BQ` tokens x `HQ` heads of one KV head, token-major) over committed +
    /// staged keys, times sigmoid(gate). Grid: (⌈t / BQ⌉, 32 / HQ). `HQD = 128 HQ`; `gate` is `[R, 4096]`; `scale` the
    /// softmax scale (natural-log units).
    ///
    /// `SEG == 1`: one of several passes, over key positions `[seg0, seg1)` (clipped to what each row sees), `kv` row 0 =
    /// `seg0`, a multiple of `BN`. The state comes from `acc_in` / `ml_in` unless `seg0` is 0, and goes to `acc_out` /
    /// `ml_out` unless this pass ends the block; `out` is right after that one only. A separate variant because it is slower:
    /// 155 against 192 TFLOP/s. Any load or store of `acc` makes tileiras give the CTA 4 warps instead of 8 (`m` and `l` cost
    /// nothing). No help: pointer loads and stores, half-width or transposed tiles, adding the state after the loop, a
    /// normalized `acc`, other occupancies and latencies; asking for 8 warps: 88 TFLOP/s.
    #[cutile::entry(print_ir = false)]
    unsafe fn gl_attend<
        const BQ: i32,
        const HQ: i32,
        const HQD: i32,
        const BM: i32,
        const BN: i32,
        const LOCAL: i32,
        const NV: i32,
        const OWN: i32,
        const LAT: i32,
        const SEG: i32,
    >(
        out: &Tensor<f16, { [-1, -1] }>,
        q: &Tensor<f16, { [-1, -1] }>,
        kv: &Tensor<f16, { [-1, -1, -1] }>,
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        own: &Tensor<f16, { [-1, -1, -1] }>,
        gate: &Tensor<f32, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        acc_in: &Tensor<f32, { [-1, -1] }>,
        ml_in: &Tensor<f32, { [-1, -1] }>,
        acc_out: &Tensor<f32, { [-1, -1] }>,
        ml_out: &Tensor<f32, { [-1, -1] }>,
        cache_rows: f32,
        window: f32,
        scale: f32,
        seg0: f32,
        seg1: f32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(gtok); q.set_token(gtok); kv.set_token(gtok); kv4.set_token(gtok); kv4s.set_token(gtok); own.set_token(gtok); gate.set_token(gtok); step.set_token(gtok); }
        unsafe { acc_in.set_token(gtok); ml_in.set_token(gtok); acc_out.set_token(gtok); ml_out.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let t_len: i32 = sp_get(step, 1i32);
        let cache_tiles: i32 = convert_scalar(cache_rows);
        let cache_tiles: i32 = cache_tiles / BN;
        let window: i32 = convert_scalar(window);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let qb: i32 = pid.0;
        let hb: i32 = pid.1;
        let kvh: i32 = hb * HQ / 16i32;
        let mut p_first: i32 = pos0 + qb * BQ;
        let mut p_last: i32 = pos0 + imin(qb * BQ + BQ, t_len) - 1i32;
        let seg0: i32 = convert_scalar(seg0);
        let seg1: i32 = convert_scalar(seg1);
        if SEG == 1i32 {
            // From here on positions count from `seg0`, so that the loop is the one of a single pass.
            p_last = imin(p_last, seg1 - 1i32) - seg0;
            p_first = p_first - seg0;
        }
        // Keys any row of this CTA sees: [k_first, p_last].
        let mut k_first: i32 = 0i32;
        if LOCAL == 1i32 {
            k_first = imax(p_first - window + 1i32, 0i32);
        }
        let j0: i32 = k_first / BN;
        // Tiles from the cache, then (exact own block) tiles of `own`, whose row 0 is position pos0.
        let mut n_cache: i32 = p_last / BN + 1i32 - j0;
        let mut n_own: i32 = 0i32;
        let mut cache_end: i32 = p_last + 1i32;
        if OWN == 1i32 {
            cache_end = pos0;
            n_cache = (pos0 + BN - 1i32) / BN;
            n_own = (p_last - pos0) / BN + 1i32;
        }

        let q2: Tile<f16, { [BQ, HQD] }> = q.partition(const_shape![BQ, HQD]).load([qb, hb]);
        let qm: Tile<f16, { [BM, 128] }> = q2.reshape(const_shape![BM, 128]);
        let log2e: Tile<f32, { [] }> = constant(1.4426950f32, const_shape![]);
        let log2e: f32 = tile_to_scalar(log2e);
        let sc: Tile<f32, { [BM, BN] }> = broadcast_scalar(scale * log2e, const_shape![BM, BN]);
        let zero_s: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);

        let mut m: Tile<f32, { [BM, 1] }> = constant(-1.0e30f32, const_shape![BM, 1]);
        let mut l: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]);
        let mut acc: Tile<f32, { [BM, 128] }> = constant(0.0f32, const_shape![BM, 128]);
        if SEG == 1i32 {
            if seg0 > 0i32 {
                let a2: Tile<f32, { [BQ, HQD] }> = acc_in.partition(const_shape![BQ, HQD]).load([qb, hb]);
                let m2: Tile<f32, { [BQ, HQ] }> = ml_in.partition(const_shape![BQ, HQ]).load([qb, hb]);
                let l2: Tile<f32, { [BQ, HQ] }> = ml_in.partition(const_shape![BQ, HQ]).load([qb, hb + 32i32 / HQ]);
                acc = a2.reshape(const_shape![BM, 128]);
                m = m2.reshape(const_shape![BM, 1]);
                l = l2.reshape(const_shape![BM, 1]);
            }
        }

        for it in 0i32..(n_cache + n_own) {
            let mut base: i32 = (j0 + it) * BN;
            let mut jt: i32 = j0 + it;
            let mut from_own: i32 = 0i32;
            let mut end: i32 = cache_end;
            if LOCAL == 1i32 {
                jt = jt % cache_tiles;
            }
            if OWN == 1i32 {
                if it >= n_cache {
                    from_own = 1i32;
                    jt = it - n_cache;
                    base = pos0 + jt * BN;
                    end = p_last + 1i32;
                }
            }
            // 0 when every row sees the whole tile.
            let mut partial: i32 = imax(base + BN - 1i32 - p_first, base + BN - end);
            if LOCAL == 1i32 {
                partial = imax(partial, p_last - window + 1i32 - base);
            }
            let mut s: Tile<f32, { [BM, BN] }> = zero_s;
            if from_own == 0i32 {
                let kt: Tile<f16, { [BN, 128] }> = load_tile::<BN, NV, LAT>(kv, kv4, kv4s, kvh, jt);
                s = mma(qm, kt.transpose(), zero_s);
            } else {
                if OWN == 1i32 {
                    let kt: Tile<f16, { [BN, 128] }> = load_own::<BN, LAT>(own, kvh, jt);
                    s = mma(qm, kt.transpose(), zero_s);
                }
            }
            s = s * sc;
            if partial > 0i32 {
                let rows: Tile<i32, { [BQ] }> = iota(const_shape![BQ]);
                let rows: Tile<i32, { [BQ] }> = rows + broadcast_scalar(p_first, const_shape![BQ]);
                let rows: Tile<i32, { [BM] }> =
                    rows.reshape(const_shape![BQ, 1]).broadcast(const_shape![BQ, HQ]).reshape(const_shape![BM]);
                let prow: Tile<i32, { [BM, BN] }> = rows.reshape(const_shape![BM, 1]).broadcast(const_shape![BM, BN]);
                let win2: Tile<i32, { [BM, BN] }> = broadcast_scalar(window, const_shape![BM, BN]);
                let neg_s: Tile<f32, { [BM, BN] }> = constant(-2.0e38f32, const_shape![BM, BN]);
                let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
                let kp: Tile<i32, { [BN] }> = lane + broadcast_scalar(base, const_shape![BN]);
                let kp2: Tile<i32, { [BM, BN] }> = kp.reshape(const_shape![1, BN]).broadcast(const_shape![BM, BN]);
                let mut vis: Tile<bool, { [BM, BN] }> = le_tile(kp2, prow) & lt_tile(kp2, broadcast_scalar(end, const_shape![BM, BN]));
                if LOCAL == 1i32 {
                    vis = vis & lt_tile(prow - kp2, win2);
                }
                s = select(vis, s, neg_s);
            }
            let smax: Tile<f32, { [BM] }> = reduce_max(s, 1i32);
            let m_new: Tile<f32, { [BM, 1] }> = max_tile(m, smax.reshape(const_shape![BM, 1]));
            // Masked scores lie 2e38 below even the initial maximum: P = 0 also in rows that have seen no key yet.
            let pr: Tile<f32, { [BM, BN] }> = exp2(s - m_new.broadcast(const_shape![BM, BN]), ftz::Disabled);
            let alpha: Tile<f32, { [BM, 1] }> = exp2(m - m_new, ftz::Disabled);
            let psum: Tile<f32, { [BM] }> = reduce_sum(pr, 1i32);
            l = l * alpha + psum.reshape(const_shape![BM, 1]);
            let p16: Tile<f16, { [BM, BN] }> = convert_tile(pr);
            acc = acc * alpha.broadcast(const_shape![BM, 128]);
            // V's load and MMA sit in each branch: a `select` result merging into the common path costs every tile ~25%.
            if partial > 0i32 {
                let mut vt: Tile<f16, { [BN, 128] }> = constant(f16::ZERO, const_shape![BN, 128]);
                if from_own == 0i32 {
                    vt = load_tile::<BN, NV, LAT>(kv, kv4, kv4s, 2i32 + kvh, jt);
                } else {
                    if OWN == 1i32 {
                        vt = load_own::<BN, LAT>(own, 2i32 + kvh, jt);
                    }
                }
                let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
                let kp: Tile<i32, { [BN] }> = lane + broadcast_scalar(base, const_shape![BN]);
                let ok: Tile<bool, { [BN] }> =
                    ge_tile(kp, broadcast_scalar(k_first, const_shape![BN])) & lt_tile(kp, broadcast_scalar(end, const_shape![BN]));
                let ok2: Tile<bool, { [BN, 128] }> = ok.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, 128]);
                let z16: Tile<f16, { [BN, 128] }> = constant(f16::ZERO, const_shape![BN, 128]);
                let vz: Tile<f16, { [BN, 128] }> = select(ok2, vt, z16);
                acc = mma(p16, vz, acc);
            } else {
                if from_own == 0i32 {
                    let vt: Tile<f16, { [BN, 128] }> = load_tile::<BN, NV, LAT>(kv, kv4, kv4s, 2i32 + kvh, jt);
                    acc = mma(p16, vt, acc);
                } else {
                    if OWN == 1i32 {
                        let vt: Tile<f16, { [BN, 128] }> = load_own::<BN, LAT>(own, 2i32 + kvh, jt);
                        acc = mma(p16, vt, acc);
                    }
                }
            }
            m = m_new;
        }
        if SEG == 1i32 {
            if seg1 < pos0 + t_len {
                let mut ap = unsafe { acc_out.partition_full_mut(const_shape![BQ, HQD]) };
                ap.store(acc.reshape(const_shape![BQ, HQD]), [qb, hb]);
                let mut mp = unsafe { ml_out.partition_full_mut(const_shape![BQ, HQ]) };
                mp.store(m.reshape(const_shape![BQ, HQ]), [qb, hb]);
                mp.store(l.reshape(const_shape![BQ, HQ]), [qb, hb + 32i32 / HQ]);
            }
        }

        // Rows >= t saw no key or stale ones: junk, as documented.
        let zero_l: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]);
        let one_l: Tile<f32, { [BM, 1] }> = constant(1.0f32, const_shape![BM, 1]);
        let l: Tile<f32, { [BM, 1] }> = select(gt_tile(l, zero_l), l, one_l);
        let o: Tile<f32, { [BM, 128] }> = true_div(acc, l.broadcast(const_shape![BM, 128]));
        let g2: Tile<f32, { [BQ, HQD] }> = gate.partition(const_shape![BQ, HQD]).load([qb, hb]);
        let gt: Tile<f32, { [BM, 128] }> = g2.reshape(const_shape![BM, 128]);
        let one: Tile<f32, { [BM, 128] }> = constant(1.0f32, const_shape![BM, 128]);
        let zero: Tile<f32, { [BM, 128] }> = constant(0.0f32, const_shape![BM, 128]);
        let sig: Tile<f32, { [BM, 128] }> = true_div(one, one + exp(zero - gt));
        let y: Tile<f16, { [BM, 128] }> = convert_tile(o * sig);
        let mut op = unsafe { out.partition_full_mut(const_shape![BQ, HQD]) };
        op.store(y.reshape(const_shape![BQ, HQD]), [qb, hb]);
    }

    /// e4m3 codes and e8m0 scales of `R` blocks of 32 values (one per row): `scale = 2^ceil(log2(amax / 448))`, the code
    /// rounds `x / scale` to nearest even (`mx8_rows` of `nemotron_decision/fmha_fp8.rs`). The caller's generic must be
    /// called `R` too, see `store_nvfp4`.
    fn mx8_rows<const R: i32>(v: Tile<f32, { [R, 32] }>) -> (Tile<f8e4m3fn, { [R, 32] }>, Tile<f8e8m0fnu, { [R, 1] }>) {
        let tiny: Tile<f32, { [R, 1] }> = constant(1.0e-30f32, const_shape![R, 1]);
        let inv448: Tile<f32, { [R, 1] }> = constant(0.002232142857f32, const_shape![R, 1]);
        let one: Tile<f32, { [R, 1] }> = constant(1.0f32, const_shape![R, 1]);
        let lim: Tile<f32, { [R, 32] }> = constant(448.0f32, const_shape![R, 32]);
        let nlim: Tile<f32, { [R, 32] }> = constant(-448.0f32, const_shape![R, 32]);
        let am: Tile<f32, { [R] }> = reduce_max(absf(v), 1i32);
        let am: Tile<f32, { [R, 1] }> = max_tile(am.reshape(const_shape![R, 1]), tiny);
        let sc: Tile<f8e8m0fnu, { [R, 1] }> = ftof(am * inv448, rounding::PositiveInf);
        let scf: Tile<f32, { [R, 1] }> = convert_tile(sc);
        let inv: Tile<f32, { [R, 1] }> = one / scf;
        let y: Tile<f32, { [R, 32] }> = v * inv.broadcast(const_shape![R, 32]);
        let y: Tile<f32, { [R, 32] }> = min_tile(max_tile(y, nlim), lim);
        let code: Tile<f8e4m3fn, { [R, 32] }> = convert_tile(y);
        (code, sc)
    }

    /// Q heads of `BT` tokens, normed as in `gl_prep`, as MXFP8 (from f32, without its f16 rounding). Grid: (⌈t / BT⌉, 32). Global layers:
    /// no RoPE. `R = 4 BT`.
    #[cutile::entry(print_ir = false)]
    unsafe fn gl_prep_q8<const BT: i32, const R: i32>(
        q8: &Tensor<f8e4m3fn, { [-1, -1] }>,
        qs: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        proj: &Tensor<f32, { [-1, -1] }>,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { q8.set_token(gtok); qs.set_token(gtok); proj.set_token(gtok); }
        let pid: (i32, i32, i32) = get_tile_block_id();
        let x: Tile<f32, { [BT, 128] }> = proj.partition(const_shape![BT, 128]).load([pid.0, pid.1]);
        let x: Tile<f32, { [BT, 128] }> = rms_rows::<BT>(x);
        let (c, s): (Tile<f8e4m3fn, { [R, 32] }>, Tile<f8e8m0fnu, { [R, 1] }>) = mx8_rows::<R>(x.reshape(const_shape![R, 32]));
        let mut cp = unsafe { q8.partition_full_mut(const_shape![BT, 128]) };
        cp.store(c.reshape(const_shape![BT, 128]), [pid.0, pid.1]);
        let mut sp = unsafe { qs.partition_full_mut(const_shape![BT, 4]) };
        sp.store(s.reshape(const_shape![BT, 4]), [pid.0, pid.1]);
    }

    /// K / V row tiles of one global layer to MXFP8: K scales per (token, 32 channels), V scales per (32 tokens, channel).
    /// `OWN == 0`: tiles `src0..` of the NVFP4 cache, every row of them live. `OWN == 1`: tiles of the f16 rows `stage`, of
    /// which those from `live` on count as zeros. Written from tile `dst0` on. Grid: (4 blocks, tiles). `R = 4 BT`, `VB = BT / 32`.
    #[cutile::entry(print_ir = false)]
    unsafe fn gl_kv_fp8<const BT: i32, const R: i32, const VB: i32, const OWN: i32>(
        k8: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        ks: &Tensor<f8e8m0fnu, { [-1, -1, -1] }>,
        v8: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        vs: &Tensor<f8e8m0fnu, { [-1, -1, -1] }>,
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        stage: &Tensor<f16, { [-1, -1, -1] }>,
        src0: f32,
        dst0: f32,
        live: f32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { k8.set_token(gtok); ks.set_token(gtok); v8.set_token(gtok); vs.set_token(gtok); kv4.set_token(gtok); kv4s.set_token(gtok); stage.set_token(gtok); }
        let pid: (i32, i32, i32) = get_tile_block_id();
        let src0: i32 = convert_scalar(src0);
        let dst0: i32 = convert_scalar(dst0);
        let dst: i32 = pid.1 + dst0;
        let x: Tile<f32, { [BT, 128] }> = if OWN == 0i32 {
            let c: Tile<u8, { [1, BT, 64] }> = kv4.partition(const_shape![1, BT, 64]).load([pid.0, pid.1 + src0, 0i32]);
            let s: Tile<u8, { [1, BT, 8] }> = kv4s.partition(const_shape![1, BT, 8]).load([pid.0, pid.1 + src0, 0i32]);
            let h: Tile<f16, { [BT, 128] }> = nvfp4_decode::<BT>(c.reshape(const_shape![BT, 64]), s.reshape(const_shape![BT, 8]));
            let f: Tile<f32, { [BT, 128] }> = convert_tile(h);
            f
        } else {
            let h: Tile<f16, { [1, BT, 128] }> = stage.partition(const_shape![1, BT, 128]).load([pid.0, pid.1 + src0, 0i32]);
            let f: Tile<f32, { [BT, 128] }> = convert_tile(h.reshape(const_shape![BT, 128]));
            let live: i32 = convert_scalar(live);
            let r: Tile<i32, { [BT] }> = iota(const_shape![BT]);
            let r: Tile<i32, { [BT] }> = r + broadcast_scalar(pid.1 * BT, const_shape![BT]);
            let ok: Tile<bool, { [BT] }> = lt_tile(r, broadcast_scalar(live, const_shape![BT]));
            let ok2: Tile<bool, { [BT, 128] }> = ok.reshape(const_shape![BT, 1]).broadcast(const_shape![BT, 128]);
            let z: Tile<f32, { [BT, 128] }> = constant(0.0f32, const_shape![BT, 128]);
            let f: Tile<f32, { [BT, 128] }> = select(ok2, f, z);
            f
        };
        // Not the bare `pid.0`: that would tie the grid's 4 blocks to the 2 heads of each tensor.
        let head: i32 = pid.0 % 2i32;
        if pid.0 < 2i32 {
            let (c, s): (Tile<f8e4m3fn, { [R, 32] }>, Tile<f8e8m0fnu, { [R, 1] }>) = mx8_rows::<R>(x.reshape(const_shape![R, 32]));
            let mut cp = unsafe { k8.partition_full_mut(const_shape![1, BT, 128]) };
            cp.store(c.reshape(const_shape![1, BT, 128]), [head, dst, 0i32]);
            let mut sp = unsafe { ks.partition_full_mut(const_shape![1, BT, 4]) };
            sp.store(s.reshape(const_shape![1, BT, 4]), [head, dst, 0i32]);
        } else {
            let vf: Tile<f32, { [VB, 32, 128] }> = x.reshape(const_shape![VB, 32, 128]);
            let tiny: Tile<f32, { [VB, 128] }> = constant(1.0e-30f32, const_shape![VB, 128]);
            let inv448: Tile<f32, { [VB, 128] }> = constant(0.002232142857f32, const_shape![VB, 128]);
            let one: Tile<f32, { [VB, 128] }> = constant(1.0f32, const_shape![VB, 128]);
            let lim: Tile<f32, { [VB, 32, 128] }> = constant(448.0f32, const_shape![VB, 32, 128]);
            let nlim: Tile<f32, { [VB, 32, 128] }> = constant(-448.0f32, const_shape![VB, 32, 128]);
            let am: Tile<f32, { [VB, 128] }> = reduce_max(absf(vf), 1i32);
            let am: Tile<f32, { [VB, 128] }> = max_tile(am, tiny);
            let s: Tile<f8e8m0fnu, { [VB, 128] }> = ftof(am * inv448, rounding::PositiveInf);
            let sf: Tile<f32, { [VB, 128] }> = convert_tile(s);
            let inv: Tile<f32, { [VB, 128] }> = one / sf;
            let y: Tile<f32, { [VB, 32, 128] }> = vf * inv.reshape(const_shape![VB, 1, 128]).broadcast(const_shape![VB, 32, 128]);
            let y: Tile<f32, { [VB, 32, 128] }> = min_tile(max_tile(y, nlim), lim);
            let c: Tile<f8e4m3fn, { [VB, 32, 128] }> = convert_tile(y);
            let mut cp = unsafe { v8.partition_full_mut(const_shape![1, BT, 128]) };
            cp.store(c.reshape(const_shape![1, BT, 128]), [head, dst, 0i32]);
            let mut sp = unsafe { vs.partition_full_mut(const_shape![1, VB, 128]) };
            sp.store(s.reshape(const_shape![1, VB, 128]), [head, dst, 0i32]);
        }
    }

    /// `gl_attend` of a global layer with both products on MXFP8 operands: `P` as `e4m3(256 P)` at the constant scale 2^-8, its
    /// row sum from the f32 values. One CTA: `BM` tokens of one head. `BNS = BN / 32`. Masks, state and passes as there.
    #[cutile::entry(print_ir = false)]
    unsafe fn gl_attend_fp8<const BM: i32, const BN: i32, const BNS: i32, const LAT: i32, const SEG: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        q8: &Tensor<f8e4m3fn, { [-1, -1] }>,
        qs: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        k8: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        ks: &Tensor<f8e8m0fnu, { [-1, -1, -1] }>,
        v8: &Tensor<f8e4m3fn, { [-1, -1, -1] }>,
        vs: &Tensor<f8e8m0fnu, { [-1, -1, -1] }>,
        gate: &Tensor<f32, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        acc_in: &Tensor<f32, { [-1, -1] }>,
        ml_in: &Tensor<f32, { [-1, -1] }>,
        acc_out: &Tensor<f32, { [-1, -1] }>,
        ml_out: &Tensor<f32, { [-1, -1] }>,
        scale: f32,
        seg0: f32,
        seg1: f32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(gtok); q8.set_token(gtok); qs.set_token(gtok); k8.set_token(gtok); ks.set_token(gtok); v8.set_token(gtok); vs.set_token(gtok); gate.set_token(gtok); step.set_token(gtok); }
        unsafe { acc_in.set_token(gtok); ml_in.set_token(gtok); acc_out.set_token(gtok); ml_out.set_token(gtok); }
        let pos0: i32 = sp_get(step, 0i32);
        let t_len: i32 = sp_get(step, 1i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let qb: i32 = pid.0;
        let h: i32 = pid.1;
        let kvh: i32 = h / 16i32;
        let mut p_first: i32 = pos0 + qb * BM;
        let mut p_last: i32 = pos0 + imin(qb * BM + BM, t_len) - 1i32;
        let seg0: i32 = convert_scalar(seg0);
        let seg1: i32 = convert_scalar(seg1);
        if SEG == 1i32 {
            p_last = imin(p_last, seg1 - 1i32) - seg0;
            p_first = p_first - seg0;
        }
        let end: i32 = p_last + 1i32;
        let n_tiles: i32 = p_last / BN + 1i32;

        let tq: Tile<f8e4m3fn, { [BM, 128] }> = q8.partition(const_shape![BM, 128]).load([qb, h]);
        let tqs: Tile<f8e8m0fnu, { [BM, 4] }> = qs.partition(const_shape![BM, 4]).load([qb, h]);
        let log2e: Tile<f32, { [] }> = constant(1.4426950f32, const_shape![]);
        let log2e: f32 = tile_to_scalar(log2e);
        let sc: Tile<f32, { [BM, BN] }> = broadcast_scalar(scale * log2e, const_shape![BM, BN]);
        let zero_s: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        let p_mul: Tile<f32, { [BM, BN] }> = constant(256.0f32, const_shape![BM, BN]);
        let ps_f: Tile<f32, { [BM, BNS] }> = constant(0.00390625f32, const_shape![BM, BNS]);
        let ps: Tile<f8e8m0fnu, { [BM, BNS] }> = ftof(ps_f, rounding::PositiveInf);

        let mut m: Tile<f32, { [BM, 1] }> = constant(-1.0e30f32, const_shape![BM, 1]);
        let mut l: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]);
        let mut acc: Tile<f32, { [BM, 128] }> = constant(0.0f32, const_shape![BM, 128]);
        if SEG == 1i32 {
            if seg0 > 0i32 {
                acc = acc_in.partition(const_shape![BM, 128]).load([qb, h]);
                m = ml_in.partition(const_shape![BM, 1]).load([qb, h]);
                l = ml_in.partition(const_shape![BM, 1]).load([qb, h + 32i32]);
            }
        }
        let kp_ = k8.partition(const_shape![1, BN, 128]);
        let ksp = ks.partition(const_shape![1, BN, 4]);
        let vp = v8.partition(const_shape![1, BN, 128]);
        let vsp = vs.partition(const_shape![1, BNS, 128]);

        for jt in 0i32..n_tiles {
            let base: i32 = jt * BN;
            // 0 when every row sees the whole tile.
            let partial: i32 = imax(base + BN - 1i32 - p_first, base + BN - end);
            let kt: Tile<f8e4m3fn, { [1, BN, 128] }> = kp_.load_pipelined::<LAT>([kvh, jt, 0i32]);
            let kt: Tile<f8e4m3fn, { [BN, 128] }> = kt.reshape(const_shape![BN, 128]);
            let kst: Tile<f8e8m0fnu, { [1, BN, 4] }> = ksp.load_pipelined::<LAT>([kvh, jt, 0i32]);
            let kst: Tile<f8e8m0fnu, { [BN, 4] }> = kst.reshape(const_shape![BN, 4]);
            let mut s: Tile<f32, { [BM, BN] }> = mmaf_scaled(tq, kt.transpose(), zero_s, tqs, kst.transpose());
            s = s * sc;
            if partial > 0i32 {
                let rows: Tile<i32, { [BM] }> = iota(const_shape![BM]);
                let rows: Tile<i32, { [BM] }> = rows + broadcast_scalar(p_first, const_shape![BM]);
                let prow: Tile<i32, { [BM, BN] }> = rows.reshape(const_shape![BM, 1]).broadcast(const_shape![BM, BN]);
                let neg_s: Tile<f32, { [BM, BN] }> = constant(-2.0e38f32, const_shape![BM, BN]);
                let lane: Tile<i32, { [BN] }> = iota(const_shape![BN]);
                let kpos: Tile<i32, { [BN] }> = lane + broadcast_scalar(base, const_shape![BN]);
                let kp2: Tile<i32, { [BM, BN] }> = kpos.reshape(const_shape![1, BN]).broadcast(const_shape![BM, BN]);
                let vis: Tile<bool, { [BM, BN] }> = le_tile(kp2, prow) & lt_tile(kp2, broadcast_scalar(end, const_shape![BM, BN]));
                s = select(vis, s, neg_s);
            }
            let smax: Tile<f32, { [BM] }> = reduce_max(s, 1i32);
            let m_new: Tile<f32, { [BM, 1] }> = max_tile(m, smax.reshape(const_shape![BM, 1]));
            let pr: Tile<f32, { [BM, BN] }> = exp2(s - m_new.broadcast(const_shape![BM, BN]), ftz::Disabled);
            let alpha: Tile<f32, { [BM, 1] }> = exp2(m - m_new, ftz::Disabled);
            let psum: Tile<f32, { [BM] }> = reduce_sum(pr, 1i32);
            l = l * alpha + psum.reshape(const_shape![BM, 1]);
            acc = acc * alpha.broadcast(const_shape![BM, 128]);
            // Every code in the window is finite (dead rows are quantized as zeros), so a key with P = 0 adds exactly 0.
            let vt: Tile<f8e4m3fn, { [1, BN, 128] }> = vp.load_pipelined::<LAT>([kvh, jt, 0i32]);
            let vt: Tile<f8e4m3fn, { [BN, 128] }> = vt.reshape(const_shape![BN, 128]);
            let vst: Tile<f8e8m0fnu, { [1, BNS, 128] }> = vsp.load_pipelined::<LAT>([kvh, jt, 0i32]);
            let vst: Tile<f8e8m0fnu, { [BNS, 128] }> = vst.reshape(const_shape![BNS, 128]);
            let p8: Tile<f8e4m3fn, { [BM, BN] }> = convert_tile(pr * p_mul);
            acc = mmaf_scaled(p8, vt, acc, ps, vst);
            m = m_new;
        }
        if SEG == 1i32 {
            if seg1 < pos0 + t_len {
                let mut ap = unsafe { acc_out.partition_full_mut(const_shape![BM, 128]) };
                ap.store(acc, [qb, h]);
                let mut mp = unsafe { ml_out.partition_full_mut(const_shape![BM, 1]) };
                mp.store(m, [qb, h]);
                mp.store(l, [qb, h + 32i32]);
            }
        }

        let zero_l: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]);
        let one_l: Tile<f32, { [BM, 1] }> = constant(1.0f32, const_shape![BM, 1]);
        let l: Tile<f32, { [BM, 1] }> = select(gt_tile(l, zero_l), l, one_l);
        let o: Tile<f32, { [BM, 128] }> = true_div(acc, l.broadcast(const_shape![BM, 128]));
        let gt: Tile<f32, { [BM, 128] }> = gate.partition(const_shape![BM, 128]).load([qb, h]);
        let one: Tile<f32, { [BM, 128] }> = constant(1.0f32, const_shape![BM, 128]);
        let zero: Tile<f32, { [BM, 128] }> = constant(0.0f32, const_shape![BM, 128]);
        let sig: Tile<f32, { [BM, 128] }> = true_div(one, one + exp(zero - gt));
        let y: Tile<f16, { [BM, 128] }> = convert_tile(o * sig);
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, 128]) };
        op.store(y, [qb, h]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cutile::cutile_compiler::compiler::{CUDATileFunctionCompiler, CUDATileModules};
    use cutile::cutile_compiler::cuda_tile_runtime_utils::{
        TileirasOptions, ToolkitCapabilities, compile_bytecode_cached_with_toolkit, serialize_tile_ir_bytecode_for_version,
    };
    use cutile::cutile_compiler::specialization::{SpecializationBits, compute_spec};

    /// Compiles one specialization down to a cubin on the CPU (no CUDA context, so no GPU lock).
    fn compile(name: &str, generics: &[usize], tensors: &[(&str, Vec<i32>, i32)], occ: i32) -> Result<f64> {
        let t0 = std::time::Instant::now();
        let caps = ToolkitCapabilities::for_device(0).map_err(|e| anyhow!("{e:?}"))?;
        let modules = CUDATileModules::from_kernel(glimmer_attn_kernels::__module_ast_self()).map_err(|e| anyhow!("{e:?}"))?;
        let generics: Vec<String> = generics.iter().map(|g| g.to_string()).collect();
        let dense = |shape: &[i32]| -> Vec<i32> {
            let mut s = vec![1i32; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                s[i] = s[i + 1].saturating_mul(shape[i + 1]);
            }
            s
        };
        let strides: Vec<(&str, Vec<i32>)> = tensors.iter().map(|(n, s, _)| (*n, dense(s))).collect();
        let stride_args: Vec<(&str, &[i32])> = strides.iter().map(|(n, s)| (*n, s.as_slice())).collect();
        let specs: Vec<(&str, SpecializationBits)> =
            tensors.iter().zip(&strides).map(|((n, s, b), (_, st))| (*n, compute_spec(1 << 20, s, st, *b))).collect();
        let spec_args: Vec<(&str, &SpecializationBits)> = specs.iter().map(|(n, s)| (*n, s)).collect();
        let opts = if occ > 0 { CompileOptions::default().occupancy(occ) } else { CompileOptions::default() };
        let c = CUDATileFunctionCompiler::new(
            &modules, "glimmer_attn_kernels", name, &generics, &stride_args, &spec_args, &[], None,
            caps.target.architecture.clone(), &opts,
        )
        .and_then(|c| c.with_target_capabilities(caps.target.clone()))
        .map_err(|e| anyhow!("{name} {generics:?}: {e}"))?;
        let m = c.compile().map_err(|e| anyhow!("{name} {generics:?}: {e}"))?;
        let (bc, _) = serialize_tile_ir_bytecode_for_version(&m, caps.target.bytecode_version).map_err(|e| anyhow!("{e:?}"))?;
        compile_bytecode_cached_with_toolkit(&bc, &TileirasOptions::from_compile_options(&opts), &caps).map_err(|e| anyhow!("{name} {generics:?}: {e:?}"))?;
        Ok(t0.elapsed().as_secs_f64())
    }

    /// The passes tile `[0, pos0 + t)` in order, at most `limit` rows each, as few as possible, the block in the last.
    #[test]
    fn passes_cover_the_keys() {
        for (tile, limit) in [(KV_TILE, 128usize), (KV_TILE, 192), (KV_TILE, 2112), (KV_TILE, 4096), (FP8_TILE, 256), (FP8_TILE, 2176)] {
            for t in [17usize, 64, 65, 100, 2047, 2048] {
                for pos0 in [0usize, 1, 63, 64, 65, 127, 128, 129, 2000, 4095, 4096, 4097, 8191, 50_000, 50_001] {
                    if t + tile > limit {
                        continue;
                    }
                    let v = passes(pos0, t, limit, tile).unwrap();
                    assert!(v[0].start == 0 && v[v.len() - 1].end == pos0 + t);
                    assert!(v.windows(2).all(|w| w[0].end == w[1].start));
                    assert!(v.iter().all(|p| p.start % tile == 0 && !p.is_empty() && p.len() <= limit));
                    assert!(v[v.len() - 1].start <= pos0);
                    assert_eq!(v.len(), (pos0 + t).div_ceil(limit), "{pos0} + {t} in {limit}");
                }
            }
        }
        assert!(passes(1, 128, 128, KV_TILE).is_err(), "the block has to fit behind an unaligned start");
        assert_eq!(passes(0, 128, 128, KV_TILE).unwrap(), vec![0..128]);
    }

    /// Every specialization the engine can launch gets through the JIT compiler.
    #[test]
    fn kernels_compile() -> Result<()> {
        let r = 2048i32;
        let cache = [("kv", vec![4, 4096, 128], 2), ("kv4", vec![4, 4096, 64], 1), ("kv4s", vec![4, 4096, 8], 1), ("own", vec![4, r, 128], 2)];
        let mut prep = vec![("q_out", vec![r, 4096], 2)];
        prep.extend(cache.clone());
        prep.extend([("proj", vec![r, 8704], 4), ("inv_freq", vec![64], 4), ("step", vec![8], 4), ("shift", vec![r], 4)]);
        let mut att = vec![("out", vec![r, 4096], 2), ("q", vec![r, 4096], 2)];
        att.extend(cache);
        att.extend([("gate", vec![r, 4096], 4), ("step", vec![8], 4)]);
        att.extend([("acc_in", vec![r, 4096], 4), ("ml_in", vec![r, 64], 4), ("acc_out", vec![r, 4096], 4), ("ml_out", vec![r, 64], 4)]);
        let exp = [("out", vec![4, 4096, 128], 2), ("kv4", vec![4, 4096, 64], 1), ("kv4s", vec![4, 4096, 8], 1)];
        let mut failed = vec![];
        match compile("gl_expand", &[KV_TILE], &exp, 0) {
            Ok(s) => println!("gl_expand: {s:.1} s"),
            Err(e) => failed.push(format!("{e:#}")),
        }
        for (local, nv, own, seg) in [(1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 1), (0, 1, 0, 0), (0, 1, 1, 0), (0, 1, 2, 0)] {
            match compile("gl_prep", &[16, local, nv, own], &prep, 0) {
                Ok(s) => println!("gl_prep {local}{nv}{own}: {s:.1} s"),
                Err(e) => failed.push(format!("{e:#}")),
            }
            // Own rows in the expansion are read by the f16 variants.
            for TileCfg { bq, hq, bn, occ, lat } in [SMALL, prefill_cfg()].into_iter().filter(|_| own < 2) {
                match compile("gl_attend", &[bq, hq, hq * HEAD_DIM, bq * hq, bn, local, nv, own, lat, seg], &att, occ) {
                    Ok(s) => println!("gl_attend {bq}x{hq} {bn} {local}{nv}{own}{seg}: {s:.1} s"),
                    Err(e) => failed.push(format!("{e:#}")),
                }
            }
        }
        let w = [("k8", vec![2, 4096, 128], 1), ("ks", vec![2, 4096, 4], 1), ("v8", vec![2, 4096, 128], 1), ("vs", vec![2, 128, 128], 1)];
        let q = [("q8", vec![r, 4096], 1), ("qs", vec![r, 128], 1)];
        let mut prep = q.to_vec();
        prep.push(("proj", vec![r, 8704], 4));
        let mut quant = w.to_vec();
        quant.extend([("kv4", vec![4, 4096, 64], 1), ("kv4s", vec![4, 4096, 8], 1), ("stage", vec![4, r + 128, 128], 2)]);
        let mut att = vec![("out", vec![r, 4096], 2)];
        att.extend(q);
        att.extend(w);
        att.extend([("gate", vec![r, 4096], 4), ("step", vec![8], 4)]);
        att.extend([("acc_in", vec![r, 4096], 4), ("ml_in", vec![r, 64], 4), ("acc_out", vec![r, 4096], 4), ("ml_out", vec![r, 64], 4)]);
        let c = fp8_cfg();
        for (name, generics, tensors, occ) in [
            ("gl_prep_q8", vec![16, 64], &prep, 0),
            ("gl_kv_fp8", vec![64, 256, 2, 0], &quant, 0),
            ("gl_kv_fp8", vec![64, 256, 2, 1], &quant, 0),
            ("gl_attend_fp8", vec![c.bq, c.bn, c.bn / 32, c.lat, 0], &att, c.occ),
            ("gl_attend_fp8", vec![c.bq, c.bn, c.bn / 32, c.lat, 1], &att, c.occ),
        ] {
            match compile(name, &generics, tensors, occ) {
                Ok(s) => println!("{name} {generics:?}: {s:.1} s"),
                Err(e) => failed.push(format!("{e:#}")),
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
        Ok(())
    }
}
