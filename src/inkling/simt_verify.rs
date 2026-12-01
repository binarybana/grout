//! Speculative-verify speedups (`GROUT_INKLING_SIMT_VERIFY`, see
//! [`verify_mode`]), mostly whole-SIMT multi-row kernels
//! (`oxide-kernels/src/verify.rs`, same PTX as `simt_gemv`): weights read
//! once for all 2-16 rows of a verify block.
#![allow(clippy::too_many_arguments)]

use std::sync::{Arc, OnceLock};

use anyhow::{Result, anyhow, ensure};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::Function;

/// `GROUT_INKLING_SIMT_VERIFY`: a comma-separated set of
/// - `q8`: dense Q8_0 projections and the unembedding for 2-16 rows on the
///   SIMT tensor-core / FMA kernels ([`q8_verify_choice`]),
/// - `route`: the SIMT router GEMV + top-k (`simt::router`) for verify rows
///   (cuBLAS picks a 10 us kernel for 2-4 rows),
/// - `rows16`: 16-row (n-gram) verifies on the per-row kernels (and the
///   fused glue) instead of the prefill tiles,
/// - `hist`: the fused glue kernels (`GROUT_INKLING_FUSE` prep / post /
///   finish) write verify's conv history themselves (no `conv_history`
///   launches),
/// - `draft`: the draft runs only the Markov steps of the drafts the round
///   verifies (`rows - 1`; one Draft graph per window),
/// - `gate`: the message gate's down projection one rank row per CTA for
///   2-4 rows, and `msg_gate_apply_rows_n` (4 rows per CTA, gate weights
///   read once per 4 rows),
/// - `moe`: expert-deduplicated NVFP4 expert kernels for verify blocks: the
///   streaming tensor-core GEMMs ([`moe_mma2`], [`moe_mma2_choice`]) for 2-16
///   rows, or with those off the SIMT GEMVs (`moe_dedup_up` /
///   `moe_dedup_down`) up to [`DEDUP_SIMT_MAX_ROWS`] rows,
/// - `branch`: the decode graph's concurrent branches (k / v chains,
///   message gates) in the verify graphs too,
///
/// `all`, or `0` / `none` / `off`. Default (unset or empty): `all` when the
/// cuda-oxide PTX is available ([`super::simt::ptx`]), else `draft,gate`
/// (the parts that are cuTile / engine changes only).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VerifyMode {
    pub q8: bool,
    pub route: bool,
    pub rows16: bool,
    pub hist: bool,
    pub draft: bool,
    pub gate: bool,
    pub moe: bool,
    pub branch: bool,
}

impl VerifyMode {
    pub const ALL: VerifyMode =
        VerifyMode { q8: true, route: true, rows16: true, hist: true, draft: true, gate: true, moe: true, branch: true };
    /// The default without the cuda-oxide PTX.
    pub const TILE: VerifyMode = VerifyMode { draft: true, gate: true, ..VerifyMode::NONE };
    pub const NONE: VerifyMode =
        VerifyMode { q8: false, route: false, rows16: false, hist: false, draft: false, gate: false, moe: false, branch: false };

    /// Parses a `GROUT_INKLING_SIMT_VERIFY` value; `None` for unset / empty.
    pub fn parse(v: &str) -> Option<VerifyMode> {
        let v = v.trim();
        if v.is_empty() {
            return None;
        }
        let mut m = VerifyMode::NONE;
        for w in v.split(',').map(str::trim) {
            match w {
                "all" | "1" => m = VerifyMode::ALL,
                "0" | "none" | "off" => m = VerifyMode::NONE,
                "q8" => m.q8 = true,
                "route" => m.route = true,
                "rows16" => m.rows16 = true,
                "hist" => m.hist = true,
                "draft" => m.draft = true,
                "gate" => m.gate = true,
                "moe" => m.moe = true,
                "branch" => m.branch = true,
                _ => eprintln!("inkling: GROUT_INKLING_SIMT_VERIFY: unknown entry {w:?}"),
            }
        }
        Some(m)
    }
}

/// Verify rows up to which the NVFP4 MoE runs the SIMT dedup kernels (nsys,
/// RTX 5090, us per layer up + down, tile -> SIMT): 2 rows 60 -> 40, 4
/// rows 76 -> 65, 8 rows 107 -> 119, 16 rows 188 -> 239 (tokens past 4 per
/// expert re-stream its rows). MXFP8 stays on the per-assignment GEMVs (SIMT
/// dedup was within 5% of them at every size).
pub const DEDUP_SIMT_MAX_ROWS: usize = 5;

/// [`DEDUP_SIMT_MAX_ROWS`], overridable with `GROUT_INKLING_MOE_SIMT_MAX`.
pub fn dedup_simt_max_rows() -> usize {
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("GROUT_INKLING_MOE_SIMT_MAX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(DEDUP_SIMT_MAX_ROWS)
    })
}

pub fn verify_mode() -> VerifyMode {
    static MODE: OnceLock<VerifyMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let v = std::env::var("GROUT_INKLING_SIMT_VERIFY").unwrap_or_default();
        let ptx = super::simt::ptx().is_some();
        let mut m = VerifyMode::parse(&v).unwrap_or(if ptx { VerifyMode::ALL } else { VerifyMode::TILE });
        if !ptx {
            // The SIMT parts need the PTX.
            (m.q8, m.route, m.hist, m.moe) = (false, false, false, false);
        }
        // `hist` writes the history from the fused glue kernels.
        let f = super::simt::fuse();
        m.hist &= f.prep && f.post && f.finish;
        m
    })
}

/// Multi-row Q8_0 kernel variants: lanes per weight row, 16-byte loads per
/// lane per batch, and the most rows one launch handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q8Rows {
    pub lpr: u32,
    pub nb: u32,
    pub mr: u32,
}

impl Q8Rows {
    pub const ALL: [Q8Rows; 10] = [
        Q8Rows { lpr: 16, nb: 4, mr: 4 },
        Q8Rows { lpr: 16, nb: 4, mr: 8 },
        Q8Rows { lpr: 16, nb: 4, mr: 16 },
        Q8Rows { lpr: 16, nb: 2, mr: 8 },
        Q8Rows { lpr: 16, nb: 2, mr: 16 },
        Q8Rows { lpr: 32, nb: 3, mr: 4 },
        Q8Rows { lpr: 32, nb: 3, mr: 8 },
        Q8Rows { lpr: 32, nb: 3, mr: 16 },
        Q8Rows { lpr: 8, nb: 4, mr: 8 },
        Q8Rows { lpr: 8, nb: 4, mr: 16 },
    ];

    pub fn name(self) -> String {
        format!("gemm_q8_rows_l{}_nb{}_r{}", self.lpr, self.nb, self.mr)
    }
}

/// Tensor-core multi-row Q8_0 variants (`gemm_q8_mma_w{w}_n{nt}`): `w`
/// warps per CTA splitting K, `nt` n-tiles of 8 rows (so `8 * nt` rows).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q8Mma {
    pub w: u32,
    pub nt: u32,
}

impl Q8Mma {
    pub const ALL: [Q8Mma; 8] = [
        Q8Mma { w: 1, nt: 1 },
        Q8Mma { w: 2, nt: 1 },
        Q8Mma { w: 4, nt: 1 },
        Q8Mma { w: 8, nt: 1 },
        Q8Mma { w: 1, nt: 2 },
        Q8Mma { w: 2, nt: 2 },
        Q8Mma { w: 4, nt: 2 },
        Q8Mma { w: 8, nt: 2 },
    ];

    pub fn name(self) -> String {
        format!("gemm_q8_mma_w{}_n{}", self.w, self.nt)
    }
}

struct Kernels {
    q8: Vec<Arc<Function>>,
    mma: Vec<Arc<Function>>,
    /// Dedup expert kernels: NVFP4 up, down, MXFP8 up, down.
    dedup: [Arc<Function>; 4],
    /// Tensor-core NVFP4 dedup kernels: up, down for one / two 8-token
    /// n-tiles.
    mma_moe: [[Arc<Function>; 2]; 2],
    /// Streaming tensor-core dedup kernels: [n-tiles 1, 2][NB 3, 6][up, down].
    mma2: Vec<[Arc<Function>; 2]>,
}

fn kernels() -> Result<&'static Kernels> {
    static K: OnceLock<std::result::Result<Kernels, String>> = OnceLock::new();
    K.get_or_init(|| {
        let load = || -> Result<Kernels> {
            let module = super::simt_gemv::module()?;
            let f = |n: &str| -> Result<Arc<Function>> {
                Ok(Arc::new(module.load_function(n).map_err(|e| anyhow!("{n}: {e:?}"))?))
            };
            Ok(Kernels {
                q8: Q8Rows::ALL.iter().map(|k| f(&k.name())).collect::<Result<_>>()?,
                mma: Q8Mma::ALL.iter().map(|k| f(&k.name())).collect::<Result<_>>()?,
                dedup: [
                    f("moe_up_nvfp4_dedup_simt")?,
                    f("moe_down_nvfp4_dedup_simt")?,
                    f("moe_up_mxfp8_dedup_simt")?,
                    f("moe_down_mxfp8_dedup_simt")?,
                ],
                mma_moe: [
                    [f("moe_up_nvfp4_dedup_mma_n1")?, f("moe_down_nvfp4_dedup_mma_n1")?],
                    [f("moe_up_nvfp4_dedup_mma_n2")?, f("moe_down_nvfp4_dedup_mma_n2")?],
                ],
                mma2: ["n1b3", "n1b6", "n2b3", "n2b6"]
                    .iter()
                    .map(|v| Ok([f(&format!("moe_up_nvfp4_dedup_mma2_{v}"))?, f(&format!("moe_down_nvfp4_dedup_mma2_{v}"))?]))
                    .collect::<Result<_>>()?,
            })
        };
        load().map_err(|e| format!("{e:#}"))
    })
    .as_ref()
    .map_err(|e| anyhow!("{e}"))
}

/// Loads the kernels (so a first launch inside graph capture does not).
pub fn preload() -> Result<()> {
    kernels().map(|_| ())
}

/// `out[out_row0 + j, r] = sum_k w[r, k] * s[r, k / 32] * x[x_row0 + j, k]`
/// for `j < nr` (`out` row stride `m`, `x` row stride `k`).
///
/// # Safety
/// Device pointers as `simt_gemv::gemv_q8`, with `nr` rows of `x` from
/// `x_row0` and of `out` from `out_row0`; `nr <= kern.mr`.
pub unsafe fn gemm_q8_rows(
    ctx: &ExecutionContext,
    kern: Q8Rows,
    out: u64,
    x: u64,
    w: u64,
    s: u64,
    m: usize,
    k: usize,
    nr: usize,
    x_row0: usize,
    out_row0: usize,
    warps: u32,
    pdl: bool,
) -> Result<()> {
    let ks = kernels()?;
    ensure!(k % (16 * kern.lpr as usize) == 0 && nr >= 1 && nr <= kern.mr as usize, "{}: K = {k}, {nr} rows", kern.name());
    let idx = Q8Rows::ALL.iter().position(|&v| v == kern).ok_or_else(|| anyhow!("no SIMT kernel {}", kern.name()))?;
    let rows_per_cta = (warps * 32 / kern.lpr) as usize;
    let grid = (m.div_ceil(rows_per_cta) as u32, 1, 1);
    unsafe {
        super::simt_gemv::launch(ctx, &ks.q8[idx], grid, warps * 32, pdl, |b| {
            b.push_args((out, x, w, s, m as u32, k as u32, nr as u32, x_row0 as u32, out_row0 as u32));
        })
    }
}

/// [`gemm_q8_rows`] on the tensor cores (`kern.nt * 8 >= nr`): 16 weight
/// rows a CTA, `kern.w` warps splitting K (`K / 32 % w == 0`).
///
/// # Safety
/// As [`gemm_q8_rows`].
pub unsafe fn gemm_q8_mma(
    ctx: &ExecutionContext,
    kern: Q8Mma,
    out: u64,
    x: u64,
    w: u64,
    s: u64,
    m: usize,
    k: usize,
    nr: usize,
    x_row0: usize,
    out_row0: usize,
    pdl: bool,
) -> Result<()> {
    let ks = kernels()?;
    ensure!(
        k % 32 == 0 && (k / 32) % kern.w as usize == 0 && nr >= 1 && nr <= 8 * kern.nt as usize,
        "{}: K = {k}, {nr} rows",
        kern.name()
    );
    let idx = Q8Mma::ALL.iter().position(|&v| v == kern).ok_or_else(|| anyhow!("no SIMT kernel {}", kern.name()))?;
    let grid = (m.div_ceil(16) as u32, 1, 1);
    unsafe {
        super::simt_gemv::launch(ctx, &ks.mma[idx], grid, kern.w * 32, pdl, |b| {
            b.push_args((out, x, w, s, m as u32, k as u32, nr as u32, x_row0 as u32, out_row0 as u32));
        })
    }
}

/// Which kernel a verify-sized (2-16 row) Q8_0 projection runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q8Verify {
    /// The cuTile `gemm_q8_rows` (8- or 16-row tiles).
    Tile,
    /// The SIMT FMA kernel (time grows with rows; wins at <= 4 rows on
    /// the unembedding) and its warps per CTA.
    Fma(Q8Rows, u32),
    /// The tensor-core kernel (time flat in rows).
    Mma(Q8Mma),
}

/// The kernel for an `m x k` weight and `nr` rows, from
/// `inkling_gemv_bench --rows N --pdl` on an RTX 5090 (us, tile -> this):
/// k/v 1056 x 2304 8.1 -> 3.8 (2-8 rows), 10.4 -> 4.5 (16); o_proj 2304 x
/// 3072 10.8-11.4 -> 7.2-8.1, 12.7 -> 8.3; q_side 6552 x 2304 12.2-13.8 ->
/// 10.8-11.5 (2-8 rows; 16 rows stay on the tile, 12.7 vs 13.4); the
/// unembedding 300-310 -> 277-281 at 2-4 rows on the FMA kernel (the MMA
/// one is slower there), else the tile. `GROUT_INKLING_SIMT_Q8V=tile`
/// forces the tile kernel.
pub fn q8_verify_choice(m: usize, k: usize, nr: usize) -> Q8Verify {
    static TILE: OnceLock<bool> = OnceLock::new();
    if *TILE.get_or_init(|| std::env::var("GROUT_INKLING_SIMT_Q8V").is_ok_and(|v| v == "tile")) {
        return Q8Verify::Tile;
    }
    let nt = if nr <= 8 { 1 } else { 2 };
    match m {
        0..=4095 if (k / 32) % 8 == 0 => Q8Verify::Mma(Q8Mma { w: 8, nt }),
        4096..=65535 if nr <= 8 && (k / 32) % 8 == 0 => Q8Verify::Mma(Q8Mma { w: 8, nt: 1 }),
        65536.. if nr <= 4 && k % 256 == 0 => Q8Verify::Fma(Q8Rows { lpr: 16, nb: 4, mr: 4 }, 1),
        _ => Q8Verify::Tile,
    }
}

/// Expert-deduplicated gate_up for a verify block
/// (`moe_up_{nvfp4,mxfp8}_dedup_simt`): the CTAs of each expert's first
/// assignment `f` stream the expert once for every token routed to it,
/// writing token `q`'s softcapped SwiGLU to row `f * nt + q` of `act` (row
/// stride `inter`), as the tile `moe_up_nvfp4_dedup`. `x` is `[tokens,
/// hidden]` f16; `ex` the gate_up weights.
///
/// # Safety
/// Device pointers as the tile dedup kernels; `act` holds `n_assign * nt`
/// rows.
pub unsafe fn moe_dedup_up(
    ctx: &ExecutionContext,
    ex: super::simt_gemv::ExpertPtrs,
    act: u64,
    x: u64,
    idx: u64,
    n_assign: usize,
    top_k: usize,
    nt: usize,
    hidden: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
    pdl: bool,
) -> Result<()> {
    use super::simt_gemv::{ExpertPtrs, UP_MXFP8_LPR, UP_NVFP4_LPR, launch, moe_warps};
    let ks = kernels()?;
    ensure!(n_assign / top_k <= 16 && nt <= 16, "moe_dedup: {n_assign} assignments, nt {nt}");
    let (wu, _) = moe_warps();
    let (i, lpr, w, s, g) = match ex {
        ExpertPtrs::Nvfp4 { w, s, g } => (0, UP_NVFP4_LPR, w, s, g),
        ExpertPtrs::Mxfp8 { w, s } => (2, UP_MXFP8_LPR, w, s, 0),
    };
    let up_rows = 2 * inter;
    let rpc = (wu * 32 / lpr) as usize;
    ensure!(up_rows % rpc == 0, "moe_dedup_up shape");
    let (na, tk, ntu) = (n_assign as u32, top_k as u32, nt as u32);
    unsafe {
        launch(ctx, &ks.dedup[i], (na, (up_rows / rpc) as u32, 1), wu * 32, pdl, |b| {
            b.push_args((act, x, idx, w, s, g, na, tk, ntu, up_rows as u32, hidden as u32, gate_cap, up_cap));
        })
    }
}

/// The down projection of [`moe_dedup_up`]'s regions into `out` (row
/// stride `hidden`, rows `f * nt + q`); `ex` the down weights.
///
/// # Safety
/// As [`moe_dedup_up`].
pub unsafe fn moe_dedup_down(
    ctx: &ExecutionContext,
    ex: super::simt_gemv::ExpertPtrs,
    out: u64,
    act: u64,
    idx: u64,
    n_assign: usize,
    top_k: usize,
    nt: usize,
    hidden: usize,
    inter: usize,
    pdl: bool,
) -> Result<()> {
    use super::simt_gemv::{DOWN_MXFP8_LPR, DOWN_NVFP4_LPR, ExpertPtrs, launch, moe_warps};
    let ks = kernels()?;
    let (_, wd) = moe_warps();
    let (i, ld, w, s, g) = match ex {
        ExpertPtrs::Nvfp4 { w, s, g } => (1, DOWN_NVFP4_LPR, w, s, g),
        ExpertPtrs::Mxfp8 { w, s } => (3, DOWN_MXFP8_LPR, w, s, 0),
    };
    let rpc = (wd * 32 / ld) as usize;
    ensure!(hidden % rpc == 0, "moe_dedup_down shape");
    let (na, tk, ntu) = (n_assign as u32, top_k as u32, nt as u32);
    unsafe {
        launch(ctx, &ks.dedup[i], (na, (hidden / rpc) as u32, 1), wd * 32, pdl, |b| {
            b.push_args((out, act, idx, w, s, g, na, tk, ntu, hidden as u32, inter as u32));
        })
    }
}

/// Verify rows from which the NVFP4 MoE runs the tensor-core dedup kernels
/// ([`moe_mma_up`] / [`moe_mma_down`]; opt-in `GROUT_INKLING_MOE_MMA=<rows>`,
/// unset / `0` off). Below it the SIMT dedup kernels (up to
/// [`DEDUP_SIMT_MAX_ROWS`]) or the tile ones. They lose at every size as
/// written (round cost at 10K, ms, SIMT / tile -> MMA: r2 6.55 -> 6.91, r4
/// 7.80 -> 8.29, r8 10.70 -> 12.05, r16 14.89 -> 16.37): one 16-row tile per
/// CTA of 4 (up) / 2 (down) warps is too little work per CTA; see
/// src/inkling/TODO.md.
pub fn moe_mma_min_rows() -> usize {
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| {
        if super::simt::ptx().is_none() {
            return usize::MAX;
        }
        match std::env::var("GROUT_INKLING_MOE_MMA").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
            Some(0) | None => usize::MAX,
            Some(r) => r,
        }
    })
}

/// The NVFP4 gate/up GEMM of every distinct expert of a verify block on the
/// tensor cores (`moe_up_nvfp4_dedup_mma_*`): same regions and arithmetic
/// contract as [`moe_dedup_up`] up to the summation order. `hidden` must be
/// 2304, `inter` 1152 (the kernels' K splits are compiled in).
///
/// # Safety
/// As [`moe_dedup_up`].
pub unsafe fn moe_mma_up(
    ctx: &ExecutionContext,
    ex: super::simt_gemv::ExpertPtrs,
    act: u64,
    x: u64,
    idx: u64,
    n_assign: usize,
    top_k: usize,
    nt: usize,
    hidden: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
    pdl: bool,
) -> Result<()> {
    use super::simt_gemv::{ExpertPtrs, launch};
    let ks = kernels()?;
    let ExpertPtrs::Nvfp4 { w, s, g } = ex else { anyhow::bail!("moe_mma_up: NVFP4 experts only") };
    ensure!(hidden == 2304 && inter == 1152 && n_assign / top_k <= 16 && nt <= 16, "moe_mma_up shape");
    let ni = usize::from(n_assign / top_k > 8);
    let up_rows = 2 * inter;
    let (na, tk, ntu) = (n_assign as u32, top_k as u32, nt as u32);
    unsafe {
        launch(ctx, &ks.mma_moe[ni][0], (na, (up_rows / 16) as u32, 1), 4 * 32, pdl, |b| {
            b.push_args((act, x, idx, w, s, g, na, tk, ntu, up_rows as u32, hidden as u32, gate_cap, up_cap));
        })
    }
}

/// The down GEMM of [`moe_mma_up`]'s regions (as [`moe_dedup_down`]).
///
/// # Safety
/// As [`moe_dedup_up`].
pub unsafe fn moe_mma_down(
    ctx: &ExecutionContext,
    ex: super::simt_gemv::ExpertPtrs,
    out: u64,
    act: u64,
    idx: u64,
    n_assign: usize,
    top_k: usize,
    nt: usize,
    hidden: usize,
    inter: usize,
    pdl: bool,
) -> Result<()> {
    use super::simt_gemv::{ExpertPtrs, launch};
    let ks = kernels()?;
    let ExpertPtrs::Nvfp4 { w, s, g } = ex else { anyhow::bail!("moe_mma_down: NVFP4 experts only") };
    ensure!(hidden == 2304 && inter == 1152 && n_assign / top_k <= 16 && nt <= 16, "moe_mma_down shape");
    let ni = usize::from(n_assign / top_k > 8);
    let (na, tk, ntu) = (n_assign as u32, top_k as u32, nt as u32);
    unsafe {
        launch(ctx, &ks.mma_moe[ni][1], (na, (hidden / 16) as u32, 1), 2 * 32, pdl, |b| {
            b.push_args((out, act, idx, w, s, g, na, tk, ntu, hidden as u32, inter as u32));
        })
    }
}

/// Streaming tensor-core dedup GEMMs for the NVFP4 verify MoE
/// (`GROUT_INKLING_MOE_MMA2`, [`moe_mma2`]): `None` for a verify of `rows`
/// rows that keeps the older kernels, else (loads in flight index: 0 = 3, 1
/// = 6 double spans per lane; up warps; down warps). Value: unset = on from
/// 2 rows (6 double spans up to 8 rows, 3 beyond, 4 warps per CTA); `off` /
/// `0`; or `<nb 3|6|auto>[,<up warps>,<down warps>[,<min rows>]]`.
///
/// Measured (RTX 5090, `inkling_verify_bench` round cost at 2.6K, ms, older
/// kernels -> these): r2 6.36 -> 6.22, r3 6.96 -> 6.64, r4 7.71 -> 7.24, r5
/// 8.60 -> 7.93, r6 9.30 -> 8.29, r8 10.18 -> 9.04, r16 13.59 -> 11.25.
pub fn moe_mma2_choice(rows: usize) -> Option<(usize, u32, u32)> {
    static C: OnceLock<Option<(Option<usize>, u32, u32, usize)>> = OnceLock::new();
    let c = C.get_or_init(|| {
        if super::simt::ptx().is_none() || !verify_mode().moe {
            return None;
        }
        let v = std::env::var("GROUT_INKLING_MOE_MMA2").unwrap_or_default();
        let v = v.trim();
        if v == "off" || v == "0" {
            return None;
        }
        let p: Vec<&str> = if v.is_empty() { vec![] } else { v.split(',').map(str::trim).collect() };
        let nb = match p.first().copied().unwrap_or("auto") {
            "3" => Some(0),
            "6" => Some(1),
            "auto" | "1" | "on" => None,
            o => {
                eprintln!("inkling: GROUT_INKLING_MOE_MMA2: nb {o:?} is not 3, 6 or auto");
                return None;
            }
        };
        let num = |i: usize, def: usize| p.get(i).and_then(|s| s.parse().ok()).unwrap_or(def);
        Some((nb, num(1, 4) as u32, num(2, 4) as u32, num(3, 2)))
    });
    c.filter(|c| rows >= c.3 && rows <= 16).map(|c| (c.0.unwrap_or(if rows <= 8 { 1 } else { 0 }), c.1, c.2))
}

/// The NVFP4 gate/up (`is_up`) or down GEMM of every distinct expert of a
/// verify block on the streaming tensor-core kernels
/// (`moe_*_nvfp4_dedup_mma2_*`): regions as [`moe_dedup_up`] /
/// [`moe_dedup_down`]; exact products, f32 sums in the MMA's order.
///
/// # Safety
/// As [`moe_dedup_up`].
pub unsafe fn moe_mma2(
    ctx: &ExecutionContext,
    nb: usize,
    warps: u32,
    is_up: bool,
    ex: super::simt_gemv::ExpertPtrs,
    out: u64,
    input: u64,
    idx: u64,
    n_assign: usize,
    top_k: usize,
    nt: usize,
    hidden: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
    pdl: bool,
) -> Result<()> {
    use super::simt_gemv::{ExpertPtrs, launch};
    let ks = kernels()?;
    let ExpertPtrs::Nvfp4 { w, s, g } = ex else { anyhow::bail!("moe_mma2: NVFP4 experts only") };
    ensure!(n_assign / top_k <= 16 && nt <= 16 && hidden % 128 == 0 && inter % 128 == 0, "moe_mma2 shape");
    let ni = usize::from(n_assign / top_k > 8);
    let f = &ks.mma2[ni * 2 + nb];
    let rc = 16 * warps as usize;
    let (na, tk, ntu) = (n_assign as u32, top_k as u32, nt as u32);
    if is_up {
        ensure!((2 * inter) % rc == 0, "moe_mma2 up rows");
        unsafe {
            launch(ctx, &f[0], (na, (2 * inter / rc) as u32, 1), warps * 32, pdl, |b| {
                b.push_args((out, input, idx, w, s, g, na, tk, ntu, (2 * inter) as u32, hidden as u32, gate_cap, up_cap));
            })
        }
    } else {
        ensure!(hidden % rc == 0, "moe_mma2 down rows");
        unsafe {
            launch(ctx, &f[1], (na, (hidden / rc) as u32, 1), warps * 32, pdl, |b| {
                b.push_args((out, input, idx, w, s, g, na, tk, ntu, hidden as u32, inter as u32));
            })
        }
    }
}
