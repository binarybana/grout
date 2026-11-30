//! Long-context decode / verify attention over the int8 global KV cache as
//! a whole cuda-oxide kernel (`oxide-kernels/src/attn.rs`,
//! `attn_decode_i8`): replaces the tile `attention_split_grouped` for the
//! global layers when their cache is int8 (`GROUT_INKLING_SIMT_ATTN`, on by
//! default with the PTX; `0` turns it off). Same partial layout, so the
//! tile `attention_merge_grouped` combines the splits as before.

use std::sync::{Arc, OnceLock};

use anyhow::{Result, anyhow};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::Function;

/// Threads per CTA (four warps).
const THREADS: u32 = 128;

/// Which attention launches use the cuda-oxide kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttnMode {
    /// Int8 global caches (`attn_decode_i8`).
    pub i8: bool,
    /// f16 caches: the sliding-window rings and an f16 global cache
    /// (`attn_decode_f16`).
    pub f16: bool,
    /// The DSpark draft's block attention (`attn_decode_f16` in draft mode).
    pub draft: bool,
}

/// `GROUT_INKLING_SIMT_ATTN`: comma list of `i8`, `f16`, `draft`; `all` / `1`,
/// or `0` / `off` (the tile kernel everywhere). Default with the PTX: `i8`
/// only (the f16 sliding-window and draft variants measured slower than the
/// tile kernels, 2026-11-30; see src/inkling/TODO.md).
pub fn attn_mode() -> AttnMode {
    static M: OnceLock<AttnMode> = OnceLock::new();
    *M.get_or_init(|| {
        let v = std::env::var("GROUT_INKLING_SIMT_ATTN").unwrap_or_default();
        let mut m = AttnMode { i8: true, f16: false, draft: false };
        let v = v.trim();
        if !v.is_empty() {
            m = AttnMode { i8: false, f16: false, draft: false };
            for w in v.split(',').map(str::trim) {
                match w {
                    "all" | "1" => m = AttnMode { i8: true, f16: true, draft: true },
                    "0" | "off" | "none" => m = AttnMode { i8: false, f16: false, draft: false },
                    "i8" => m.i8 = true,
                    "f16" => m.f16 = true,
                    "draft" => m.draft = true,
                    _ => eprintln!("inkling: GROUT_INKLING_SIMT_ATTN: unknown entry {w:?}"),
                }
            }
        }
        if super::simt::ptx().is_none() {
            m = AttnMode { i8: false, f16: false, draft: false };
        }
        m
    })
}

fn kernels() -> Result<&'static [Arc<Function>; 6]> {
    static K: OnceLock<std::result::Result<[Arc<Function>; 6], String>> = OnceLock::new();
    K.get_or_init(|| {
        let load = || -> Result<[Arc<Function>; 6]> {
            let module = super::simt_gemv::module()?;
            let f = |n: &str| -> Result<Arc<Function>> {
                Ok(Arc::new(module.load_function(n).map_err(|e| anyhow!("{n}: {e:?}"))?))
            };
            Ok([
                f("attn_decode_i8")?,
                f("attn_decode_f16")?,
                f("ksum_update")?,
                f("sparse_score")?,
                f("sparse_select")?,
                f("attn_decode_i8_mt")?,
            ])
        };
        load().map_err(|e| format!("{e:#}"))
    })
    .as_ref()
    .map_err(|e| anyhow!("{e}"))
}

/// Loads the kernel (so a first launch inside graph capture does not).
pub fn preload() -> Result<()> {
    kernels().map(|_| ())
}

/// Device pointers and shapes of one `attn_decode_i8` launch.
pub struct AttnI8 {
    /// Partials `[kv_heads * splits.., bmp, 128]` f32, `[.., bmp]` m / l.
    pub part_acc: u64,
    pub part_m: u64,
    pub part_l: u64,
    pub bmp: usize,
    /// Queries `[t, num_heads, 128]` f16.
    pub q: u64,
    /// Cache codes `[kv_heads, rows_cap, 128]` i8 and scales `[.., 2]` f16
    /// ([`attn_decode_i8`]), or f16 K / V in `k8` / `v8` ([`attn_decode_f16`];
    /// `ks` / `vs` unused).
    pub k8: u64,
    pub ks: u64,
    pub v8: u64,
    pub vs: u64,
    pub rows_cap: usize,
    /// f16 only: key `p` at cache row `p % ring_rows`, and the window (0:
    /// none).
    pub ring_rows: usize,
    pub window: usize,
    /// Relative bias `[t, num_heads, rel_extent]` f32.
    pub rel: u64,
    /// First query position (i32 on the device).
    pub pos: u64,
    pub t_len: usize,
    pub group: usize,
    pub num_heads: usize,
    pub kv_heads: usize,
    pub rel_extent: usize,
    pub min_tiles: usize,
    pub scale: f32,
    pub splits: usize,
    /// f16 only: `> 0` = the DSpark draft's block attention
    /// (`draft_attn_split` semantics and partial layout: all `t_len` rows see
    /// keys `[max(p - window, 0), p + kend_off)`, no bias).
    pub kend_off: usize,
    /// i8 only: block-sparse tile list `[kv_heads, list_cap]` u32 and its
    /// lengths `[kv_heads]` (`sparse_select`); `list = 0`: every tile.
    pub list: u64,
    pub cnt: u64,
    pub list_cap: usize,
}

/// # Safety
/// The pointers must be valid for the shapes in `a` and outlive the launch
/// (or its graph).
pub unsafe fn attn_decode_i8(ctx: &ExecutionContext, a: &AttnI8, pdl: bool) -> Result<()> {
    let f = &kernels()?[0];
    let mts = (a.t_len * a.group).div_ceil(16) as u32;
    let grid = (mts, a.splits as u32, a.kv_heads as u32);
    unsafe {
        super::simt_gemv::launch(ctx, f, grid, THREADS, pdl, |b| {
            b.push_args((a.part_acc, a.part_m, a.part_l, a.bmp as u32, a.q, a.k8, a.ks, a.v8, a.vs, a.rows_cap as u32));
            b.push_args((
                a.rel,
                a.pos,
                a.t_len as u32,
                a.group as u32,
                a.num_heads as u32,
                a.rel_extent as u32,
                a.min_tiles as u32,
                a.scale,
                a.list,
                a.cnt,
                a.list_cap as u32,
                hi_emu().0,
                hi_emu().1,
            ));
        })
    }
}

/// Row tiles per CTA of [`attn_decode_i8_mt`] (`GROUT_INKLING_ATTN_MT`:
/// `0` / `1` off, default 2) and its split count
/// (`GROUT_INKLING_ATTN_MT_SPLITS`, a power of two, default 16).
pub fn mt_cfg() -> (usize, usize) {
    static C: OnceLock<(usize, usize)> = OnceLock::new();
    *C.get_or_init(|| {
        let get = |n: &str, d: usize| std::env::var(n).ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(d);
        let mtc = if super::simt::ptx().is_none() { 1 } else { get("GROUT_INKLING_ATTN_MT", 2).clamp(1, 2) };
        let splits = get("GROUT_INKLING_ATTN_MT_SPLITS", 16);
        (mtc, if splits.is_power_of_two() && splits <= 64 { splits } else { 16 })
    })
}

/// [`attn_decode_i8`] with `mtc` row tiles per CTA (each key block read
/// once per CTA), and the DSpark draft mode when `a.kend_off > 0`. No
/// block-sparse lists.
///
/// # Safety
/// As [`attn_decode_i8`].
pub unsafe fn attn_decode_i8_mt(ctx: &ExecutionContext, a: &AttnI8, mtc: usize, pdl: bool) -> Result<()> {
    let f = &kernels()?[5];
    let mts = (a.t_len * a.group).div_ceil(16);
    let grid = (mts.div_ceil(mtc) as u32, a.splits as u32, a.kv_heads as u32);
    unsafe {
        super::simt_gemv::launch(ctx, f, grid, THREADS * mtc as u32, pdl, |b| {
            b.push_args((a.part_acc, a.part_m, a.part_l, a.bmp as u32, a.q, a.k8, a.ks, a.v8, a.vs, a.rows_cap as u32));
            b.push_args((
                a.rel,
                a.pos,
                a.t_len as u32,
                a.group as u32,
                a.num_heads as u32,
                a.rel_extent as u32,
                a.min_tiles as u32,
                a.scale,
                a.kend_off as u32,
                mtc as u32,
            ));
        })
    }
}

/// Precision emulation (`GROUT_INKLING_HI_EMU=<mode>,<local tiles>`; study
/// only): `attn_decode_i8` reads key tiles older than the last `local` with
/// only the high nibble of the K (mode bit 0) / V (bit 1) codes.
pub fn hi_emu() -> (u32, u32) {
    static E: OnceLock<(u32, u32)> = OnceLock::new();
    *E.get_or_init(|| {
        let v = std::env::var("GROUT_INKLING_HI_EMU").unwrap_or_default();
        let mut it = v.split(',').map(|w| w.trim().parse::<u32>().unwrap_or(0));
        let mode = it.next().unwrap_or(0);
        let local = it.next().unwrap_or(32);
        if mode != 0 {
            eprintln!("inkling: precision emulation mode {mode}, last {local} tiles exact");
        }
        (mode, local)
    })
}

/// [`attn_decode_i8`] for f16 caches (`a.k8` / `a.v8` f16 K / V).
///
/// # Safety
/// As [`attn_decode_i8`].
pub unsafe fn attn_decode_f16(ctx: &ExecutionContext, a: &AttnI8, pdl: bool) -> Result<()> {
    let f = &kernels()?[1];
    let mts = (a.t_len * a.group).div_ceil(16) as u32;
    let grid = (mts, a.splits as u32, a.kv_heads as u32);
    let ring = a.ring_rows.min(u32::MAX as usize >> 1) as u32;
    unsafe {
        super::simt_gemv::launch(ctx, f, grid, THREADS, pdl, |b| {
            b.push_args((a.part_acc, a.part_m, a.part_l, a.bmp as u32, a.q, a.k8, a.v8, a.rows_cap as u32, ring, a.window as u32));
            b.push_args((
                a.rel,
                a.pos,
                a.t_len as u32,
                a.group as u32,
                a.num_heads as u32,
                a.rel_extent as u32,
                a.min_tiles as u32,
                a.scale,
                a.kend_off as u32,
            ));
        })
    }
}

/// Block-sparse long-context decode (`GROUT_INKLING_SPARSE=<budget>[,<local>]`,
/// off by default; lossy): global int8 layers attend to the `budget` 64-key
/// blocks with the highest score upper bound (Quest-style channel max / min
/// summaries) plus the last `local` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseCfg {
    pub budget: usize,
    pub local: usize,
    /// At least this fraction of the far blocks, in 1/1024 units
    /// (`GROUT_INKLING_SPARSE=<n>%` or `<budget>,<local>,<percent>`).
    pub frac: u32,
}

/// Far blocks `sparse_select` can rank (the summaries' block capacity is
/// capped there; contexts past 512K keep only the first 512K keys' far
/// blocks).
pub const SEL_MAX_BLOCKS: usize = 8192;

pub fn sparse_cfg() -> Option<SparseCfg> {
    static C: OnceLock<Option<SparseCfg>> = OnceLock::new();
    *C.get_or_init(|| {
        let v = std::env::var("GROUT_INKLING_SPARSE").ok()?;
        let mut words = v.split(',').map(str::trim);
        let first = words.next()?;
        let pct = |w: &str| -> Option<u32> { w.trim_end_matches('%').parse::<f64>().ok().map(|p| (p * 10.24).round() as u32) };
        let (budget, mut frac) = if first.ends_with('%') { (0, pct(first)?) } else { (first.parse::<usize>().ok()?, 0) };
        let local = words.next().and_then(|r| r.parse::<usize>().ok()).unwrap_or(32);
        if let Some(p) = words.next() {
            frac = pct(p)?;
        }
        if (budget == 0 && frac == 0) || super::simt::ptx().is_none() {
            return None;
        }
        Some(SparseCfg { budget, local: local.max(1), frac: frac.min(1024) })
    })
}

/// Updates the key summaries of the blocks holding `[pos, pos + t_len)`.
///
/// # Safety
/// `ksum` `[kv_heads, nblk_cap, 256]` f16, `k8` / `ks` the int8 cache
/// (`[kv_heads, rows_cap, ..]`), `pos` an i32 on the device.
pub unsafe fn ksum_update(
    ctx: &ExecutionContext,
    ksum: u64,
    k8: u64,
    ks: u64,
    rows_cap: usize,
    nblk_cap: usize,
    pos: u64,
    t_len: usize,
    kv_heads: usize,
    pdl: bool,
) -> Result<()> {
    let f = &kernels()?[2];
    let grid = ((t_len.div_ceil(64) + 1) as u32, kv_heads as u32, 1);
    unsafe {
        super::simt_gemv::launch(ctx, f, grid, 128, pdl, |b| {
            b.push_args((ksum, k8, ks, rows_cap as u32, nblk_cap as u32, pos, t_len as u32));
        })
    }
}

/// Scores and selects the block list of every KV head (see [`SparseCfg`]).
///
/// # Safety
/// Device buffers: `score` `[kv_heads, nblk_cap]` f32, `list`
/// `[kv_heads, list_cap]` u32 (`list_cap >= nblk_cap`), `cnt` `[kv_heads]`,
/// `ksum` as in [`ksum_update`], `q` `[t_len, num_heads, 128]` f16.
pub unsafe fn sparse_plan(
    ctx: &ExecutionContext,
    cfg: SparseCfg,
    score: u64,
    list: u64,
    cnt: u64,
    list_cap: usize,
    ksum: u64,
    nblk_cap: usize,
    q: u64,
    pos: u64,
    t_len: usize,
    group: usize,
    num_heads: usize,
    kv_heads: usize,
    pdl: bool,
) -> Result<()> {
    let ks = kernels()?;
    unsafe {
        super::simt_gemv::launch(ctx, &ks[3], (48, kv_heads as u32, 1), 256, pdl, |b| {
            b.push_args((
                score,
                ksum,
                nblk_cap as u32,
                q,
                pos,
                t_len as u32,
                group as u32,
                num_heads as u32,
                cfg.local as u32,
            ));
        })?;
        super::simt_gemv::launch(ctx, &ks[4], (kv_heads as u32, 1, 1), 1024, pdl, |b| {
            b.push_args((
                list,
                cnt,
                list_cap as u32,
                score,
                nblk_cap as u32,
                pos,
                t_len as u32,
                cfg.local as u32,
                cfg.budget as u32,
                cfg.frac,
            ));
        })
    }
}
