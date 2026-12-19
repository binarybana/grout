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
//! `AttnPath::Fast` runs blocks of up to 16 rows on the cuda-oxide kernels (`oxide-kernels/src/glimmer_attn.rs`): K / V
//! streamed once per token and KV head, split over the keys.
//!
//! A key tile a row sees nothing of leaves its running (max, sum, acc) unchanged bit for bit, and tiles are visited in
//! ascending absolute position, so a row's output does not depend on which other rows share its block. Values of keys
//! no row of the CTA sees are zeroed before the MMA: their P is 0, but the rows may hold stale NaN / inf.

use super::kv::{GlimmerKv, KvFormat, LayerKind, OwnBlock};
use crate::inkling::simt_gemv;
use crate::qwen4::{Alloc, D, dptr, hint_free, nbytes};
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Function, Stream};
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
            t_max,
        };
        ensure!(a.bytes == Self::bytes(t_max), "attention scratch accounting");
        Ok(s)
    }

    fn part_len() -> usize {
        BLOCK_MAX * NUM_HEADS * splits().0.max(splits().1) * PART_ROW
    }

    pub fn bytes(t_max: usize) -> usize {
        nbytes::<f16>(t_max.next_multiple_of(ROW_PAD) * Q_DIM) + nbytes::<f32>(HEAD_DIM / 2 + Self::part_len())
    }
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("kernel `{name}` failed: {e:?}")
}

/// Attention of the open block's `t` rows in `layer`: `proj` (fused q|k|v|gate, f32 `[R, 8704]`) → `out` (f16
/// `[R, 4096]`, gated, the input of `o_proj`), `R >= t` a multiple of 64. Writes the block's K / V into the layer's
/// staged rows. `sp` holds the block's `pos0` (word 0) and `t` (word 1).
#[allow(clippy::too_many_arguments)]
pub fn attention(
    ctx: &ExecutionContext,
    sp: &Tensor<i32>,
    t: usize,
    kv: &GlimmerKv,
    layer: usize,
    proj: &Tensor<f32>,
    sc: &AttnScratch,
    out: &Tensor<f16>,
    path: AttnPath,
) -> Result<()> {
    let (_, open) = kv.block().ok_or_else(|| anyhow!("attention outside a KV block"))?;
    ensure!(open == t, "attention over {t} rows in a block of {open}");
    ensure!(t <= sc.t_max, "attention: {t} rows, scratch for {}", sc.t_max);
    let rows = |s: &[i32], w: usize| s.len() == 2 && s[1] as usize == w && s[0] as usize >= t && s[0] as usize % ROW_PAD == 0;
    ensure!(rows(proj.shape(), QKVG_ROWS) && rows(out.shape(), Q_DIM), "attention: proj {:?}, out {:?}", proj.shape(), out.shape());
    ensure!(layer < kv.layers.len(), "attention: layer {layer}");
    prep(ctx, sp, t, kv, layer, proj, sc)?;
    if path == AttnPath::Fast && t <= BLOCK_MAX && crate::inkling::simt::ptx().is_some() {
        return attend_block(ctx, sp, t, kv, layer, proj, sc, out);
    }
    attend(ctx, sp, t, kv, layer, proj, sc, out)
}

/// Generics shared by the kernels: local, KV format code, exact own block. Only prefill chunks get exact own keys:
/// blocks of up to [`BLOCK_MAX`] rows read their own keys quantized, or a verified row would not equal a decoded one.
fn variant(kv: &GlimmerKv, layer: usize, t: usize) -> (i32, i32, i32) {
    let l = &kv.layers[layer];
    let nv = l.format == KvFormat::Nvfp4;
    ((l.kind == LayerKind::Local) as i32, nv as i32, (nv && t > BLOCK_MAX && kv.config().own == OwnBlock::Exact) as i32)
}

/// Norm, RoPE and the cache write: the first half of [`attention`] (public for the benchmark).
pub fn prep(ctx: &ExecutionContext, sp: &Tensor<i32>, t: usize, kv: &GlimmerKv, layer: usize, proj: &Tensor<f32>, sc: &AttnScratch) -> Result<()> {
    let l = &kv.layers[layer];
    let (local, nv, own) = variant(kv, layer, t);
    unsafe {
        gl_prep(&*sc.q, &*l.kv, &*l.kv4, &*l.kv4s, &*kv.own, proj, &*sc.inv_freq, sp, hint_free(l.rows), 0i32)
            .generics(vec![PREP_BT.to_string(), local.to_string(), nv.to_string(), own.to_string()])
            .grid((t.div_ceil(PREP_BT) as u32, (NUM_HEADS + 2 * NUM_KV_HEADS) as u32, 1))
            .execute(ctx)
    }
    .map_err(kerr("gl_prep"))?;
    Ok(())
}

struct Simt {
    split_f16: Arc<Function>,
    split_nvfp4: Arc<Function>,
    merge: Arc<Function>,
}

fn simt() -> Result<&'static Simt> {
    static K: OnceLock<std::result::Result<Simt, String>> = OnceLock::new();
    K.get_or_init(|| {
        let load = || -> Result<Simt> {
            let module = simt_gemv::module()?;
            let f = |n: &str| module.load_function(n).map(Arc::new).map_err(|e| anyhow!("{n}: {e:?}"));
            Ok(Simt { split_f16: f("glm_attn_split_f16")?, split_nvfp4: f("glm_attn_split_nvfp4")?, merge: f("glm_attn_merge")? })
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
        KvFormat::Nvfp4 => (&k.split_nvfp4, dptr(&l.kv4)),
    };
    let args = (dptr(&sc.part), dptr(&sc.q), codes, dptr(&l.kv4s), dptr(sp), l.rows as u32, window as u32, softmax_scale());
    let grid = (t as u32, splits as u32, NUM_KV_HEADS as u32);
    // SAFETY: the tensors outlive the launch (they belong to the caller's engine state); shapes checked in `attention`.
    unsafe { simt_gemv::launch(ctx, f, grid, 128, pdl(), |b| { b.push_args(args); }) }?;
    let gate = dptr(proj) + nbytes::<f32>(QKVG_ROWS - Q_DIM) as u64;
    let args = (dptr(out), dptr(&sc.part), gate, dptr(sp), QKVG_ROWS as u32, splits as u32);
    // SAFETY: as above.
    unsafe { simt_gemv::launch(ctx, &k.merge, (t as u32, (NUM_HEADS / 4) as u32, 1), 128, pdl(), |b| { b.push_args(args); }) }
}

/// Programmatic dependent launch of the fast path's kernels (`GROUT_GLIMMER_PDL=0`: off).
fn pdl() -> bool {
    static P: OnceLock<bool> = OnceLock::new();
    *P.get_or_init(|| std::env::var("GROUT_GLIMMER_PDL").map_or(true, |v| v != "0"))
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
) -> Result<()> {
    let l = &kv.layers[layer];
    let (local, nv, own) = variant(kv, layer, t);
    let TileCfg { bq, hq, bn, occ, lat } = if t <= BLOCK_MAX { SMALL } else { prefill_cfg() };
    // The gate columns of `proj` as `[R, 4096]`.
    // SAFETY: a strided view inside `proj`, which outlives it.
    let gate: Tensor<f32> = unsafe {
        Tensor::borrow_raw_parts(
            dptr(proj) + nbytes::<f32>(QKVG_ROWS - Q_DIM) as u64,
            proj.context().clone(),
            vec![proj.shape()[0], Q_DIM as i32],
            vec![QKVG_ROWS as i32, 1],
        )
    };
    unsafe {
        gl_attend(
            out,
            &*sc.q,
            &*l.kv,
            &*l.kv4,
            &*l.kv4s,
            &*kv.own,
            &gate,
            sp,
            hint_free(l.rows),
            hint_free(kv.config().window),
            softmax_scale(),
        )
        .generics([bq, hq, hq * HEAD_DIM, bq * hq, bn, local as usize, nv as usize, own as usize, lat].iter().map(|x| x.to_string()).collect())
        .compile_options(if occ > 0 { CompileOptions::default().occupancy(occ) } else { CompileOptions::default() })
        .grid((t.div_ceil(bq) as u32, (NUM_HEADS / hq) as u32, 1))
        .execute(ctx)
    }
    .map_err(kerr("gl_attend"))?;
    Ok(())
}

pub use glimmer_attn_kernels::{gl_attend, gl_prep};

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
    /// 32..34 K, 34..36 V. `zero` = 0 keeps the grid's y extent untied from `q_out`'s 32 column tiles.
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
        cache_rows: f32,
        zero: i32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { q_out.set_token(gtok); own.set_token(gtok); proj.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let t_len: i32 = sp_get(step, 1i32);
        let cache_rows: i32 = convert_scalar(cache_rows);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tb: i32 = pid.0;
        let j: i32 = pid.1 + zero;
        let r: Tile<i32, { [BT] }> = iota(const_shape![BT]);
        let r: Tile<i32, { [BT] }> = r + broadcast_scalar(tb * BT, const_shape![BT]);
        let p: Tile<i32, { [BT] }> = r + broadcast_scalar(pos0, const_shape![BT]);
        let mut x: Tile<f32, { [BT, 128] }> = proj.partition(const_shape![BT, 128]).load([tb, j]);
        if j < 34i32 {
            x = rms_rows::<BT>(x);
            if LOCAL == 1i32 {
                x = rope_rows::<BT>(x, p, inv_freq);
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
            }
        }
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
    >(
        out: &Tensor<f16, { [-1, -1] }>,
        q: &Tensor<f16, { [-1, -1] }>,
        kv: &Tensor<f16, { [-1, -1, -1] }>,
        kv4: &Tensor<u8, { [-1, -1, -1] }>,
        kv4s: &Tensor<u8, { [-1, -1, -1] }>,
        own: &Tensor<f16, { [-1, -1, -1] }>,
        gate: &Tensor<f32, { [-1, -1] }>,
        step: &Tensor<i32, { [-1] }>,
        cache_rows: f32,
        window: f32,
        scale: f32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(gtok); q.set_token(gtok); kv.set_token(gtok); kv4.set_token(gtok); kv4s.set_token(gtok); own.set_token(gtok); gate.set_token(gtok); step.set_token(gtok); }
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
        let p_first: i32 = pos0 + qb * BQ;
        let p_last: i32 = pos0 + imin(qb * BQ + BQ, t_len) - 1i32;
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

    /// Every specialization the engine can launch gets through the JIT compiler.
    #[test]
    fn kernels_compile() -> Result<()> {
        let r = 2048i32;
        let cache = [("kv", vec![4, 4096, 128], 2), ("kv4", vec![4, 4096, 64], 1), ("kv4s", vec![4, 4096, 8], 1), ("own", vec![4, r, 128], 2)];
        let mut prep = vec![("q_out", vec![r, 4096], 2)];
        prep.extend(cache.clone());
        prep.extend([("proj", vec![r, 8704], 4), ("inv_freq", vec![64], 4), ("step", vec![8], 4)]);
        let mut att = vec![("out", vec![r, 4096], 2), ("q", vec![r, 4096], 2)];
        att.extend(cache);
        att.extend([("gate", vec![r, 4096], 4), ("step", vec![8], 4)]);
        let mut failed = vec![];
        for (local, nv, own) in [(1, 0, 0), (0, 0, 0), (0, 1, 0), (0, 1, 1)] {
            match compile("gl_prep", &[16, local, nv, own], &prep, 0) {
                Ok(s) => println!("gl_prep {local}{nv}{own}: {s:.1} s"),
                Err(e) => failed.push(format!("{e:#}")),
            }
            for TileCfg { bq, hq, bn, occ, lat } in [SMALL, prefill_cfg()] {
                match compile("gl_attend", &[bq, hq, hq * HEAD_DIM, bq * hq, bn, local, nv, own, lat], &att, occ) {
                    Ok(s) => println!("gl_attend {bq}x{hq} {bn} {local}{nv}{own}: {s:.1} s"),
                    Err(e) => failed.push(format!("{e:#}")),
                }
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
        Ok(())
    }
}
