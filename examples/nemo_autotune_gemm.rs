//! Autotuner for the `grout::dense_fp4` kernels as Nemotron-Decision's native
//! mode uses them (`cutile::tune` stack: declared spaces, resumable
//! `GridSearch`, provenance-checked `Record`s). See `dense_fp4::tuned` for the
//! record layout and loader.
//!
//! Sites: `gemm_nvfp4`, `gemm_fp8` (BM / BN / BK / LAT / GM per projection
//! shape qkv 6144x4096, o 4096x4096, gate_up 28672x4096, down 4096x14336 and
//! row bucket), `quant_nvfp4`, `quant_fp8` (standalone quantizer, the O
//! input, K = 4096), `silu_nvfp4`, `silu_fp8` (fused SwiGLU quantizer, I =
//! 14336), `rms_nvfp4`, `rms_fp8` (fused RMSNorm quantizer occupancy, H =
//! 4096). Row buckets: `dense_fp4::tuned::m_buckets()` (64-row steps to 2048,
//! 512 to 8192; MLP shapes stop at the engine's 4096-row MLP chunk), each
//! measured at its top row count.
//!
//! Objective (per trial): GPU time per call from CUDA events around 20-50
//! back-to-back launches queued behind a 1 GiB memset (so host launch cost
//! is hidden, as in the engine's CUDA graphs), weights rotated through
//! copies totalling >= 256 MiB (cold in L2, as in a 34-layer forward), the
//! engine's epilogue (accumulate for o / down). Median of 5. Correctness
//! gate: the output bytes must equal the built-in default tile's (128x128
//! GEMM, 64x256 quantizer, occupancy 2) bit for bit, else the trial is
//! Invalid. Trials append to `<trials-dir>/<source hash>/<site>/<bucket>.jsonl`
//! (resumable; a new kernel source starts fresh logs).
//!
//! ```text
//! cargo build --release --example nemo_autotune_gemm
//! # sweep (GPU; stops after --budget-s seconds, rerun to continue):
//! gpu-run -m "nemo tune" -M 8 -- target/release/examples/nemo_autotune_gemm sweep --site gemm_nvfp4 \
//!     [--shape qkv,o] [--m-max 2048] [--budget-s 300]
//! # records from the trial logs (host only):
//! target/release/examples/nemo_autotune_gemm emit [--tol 0.02] [--out-dir benchmarks/tuning/nemo_candidates] [--site ...]
//! # summary table of the logs vs the built-in rules:
//! target/release/examples/nemo_autotune_gemm show --site gemm_nvfp4
//! # tile kinds and tile-choice runs of the current dispatch (records per
//! # GROUT_NEMO_TUNED / GROUT_NEMO_TUNED_DIR; the engine's graph regimes and
//! # server prewarm reads also split on GEMM row-tile counts):
//! target/release/examples/nemo_autotune_gemm regimes --m-max 2048
//! ```
//! `emit` picks, per site, the fewest distinct configs that are within
//! `--tol` of each bucket's best (greedy set cover over the buckets, then
//! neighbour smoothing), so the dispatch uses few tile kinds (JIT variants,
//! CUDA-graph regimes).

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::{Reshape, Tensor};
use cutile::tune::{Config, GridSearch, Objective, ParamValue, Record, RecordEntry, Searcher, Trial, space_hash};
use grout::dense_fp4::{self as df, Fp8Weight, Nvfp4Weight, QuantKind, Tiles, tuned};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------- sites

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Gemm,
    Quant,
    Silu,
    Rms,
}

#[derive(Clone, Copy, Debug)]
struct Site {
    name: &'static str,
    record: &'static str,
    kind: Kind,
    fp4: bool,
}

const SITES: [Site; 8] = [
    Site { name: "gemm_nvfp4", record: tuned::GEMM_SITES[0], kind: Kind::Gemm, fp4: true },
    Site { name: "gemm_fp8", record: tuned::GEMM_SITES[1], kind: Kind::Gemm, fp4: false },
    Site { name: "quant_nvfp4", record: tuned::QUANT_SITES[0], kind: Kind::Quant, fp4: true },
    Site { name: "quant_fp8", record: tuned::QUANT_SITES[1], kind: Kind::Quant, fp4: false },
    Site { name: "silu_nvfp4", record: tuned::SILU_SITES[0], kind: Kind::Silu, fp4: true },
    Site { name: "silu_fp8", record: tuned::SILU_SITES[1], kind: Kind::Silu, fp4: false },
    Site { name: "rms_nvfp4", record: tuned::RMS_SITES[0], kind: Kind::Rms, fp4: true },
    Site { name: "rms_fp8", record: tuned::RMS_SITES[1], kind: Kind::Rms, fp4: false },
];

/// (name, n, k, accumulate, max rows) of the Nemotron-Decision projections.
/// Quantizer sites use one "shape" each (n = 0; k = the quantized width).
fn shapes(kind: Kind) -> Vec<(&'static str, usize, usize, bool, usize)> {
    match kind {
        Kind::Gemm => vec![
            ("qkv", 6144, 4096, false, 8192),
            ("o", 4096, 4096, true, 8192),
            ("gate_up", 28672, 4096, false, 4096),
            ("down", 4096, 14336, true, 4096),
        ],
        Kind::Quant => vec![("o_in", 0, 4096, false, 8192)],
        Kind::Silu => vec![("down_in", 0, 14336, false, 4096)],
        Kind::Rms => vec![("norm", 0, 4096, false, 8192)],
    }
}

fn int(c: &Config, k: &str) -> usize {
    c.int(k).unwrap_or(0) as usize
}

fn tiles_of(c: &Config) -> Tiles {
    Tiles { bm: int(c, "BM"), bn: int(c, "BN"), bk: int(c, "BK"), lat: int(c, "LAT"), gm: int(c, "GM") }
}

fn gemm_config(t: &Tiles) -> Config {
    Config::new([
        ("BM", ParamValue::Int(t.bm as i64)),
        ("BN", ParamValue::Int(t.bn as i64)),
        ("BK", ParamValue::Int(t.bk as i64)),
        ("LAT", ParamValue::Int(t.lat as i64)),
        ("GM", ParamValue::Int(t.gm as i64)),
    ])
}

fn quant_config(br: usize, bc: usize) -> Config {
    Config::new([("BR", ParamValue::Int(br as i64)), ("BC", ParamValue::Int(bc as i64))])
}

fn rms_config(occ: i32) -> Config {
    Config::new([("OCC", ParamValue::Int(occ as i64))])
}

/// `gm = 0` (auto) resolved as `dense_fp4` does.
fn resolve_gm(t: Tiles, n: usize) -> Tiles {
    let gm = match t.gm {
        0 if n / t.bn >= df::WIDE_N_TILES => df::WIDE_GM,
        0 => 1,
        g => g,
    };
    Tiles { gm, ..t }
}

/// The declared candidate space of a site (space_hash is over this list).
fn space(site: &Site) -> Vec<Config> {
    match site.kind {
        Kind::Gemm => {
            let mut v = Vec::new();
            let (bks, lats): (&[usize], &[usize]) = if site.fp4 { (&[128, 256], &[2, 3, 4]) } else { (&[64, 128], &[3, 4, 5]) };
            for bm in [64, 128] {
                for bn in [64, 128] {
                    for &bk in bks {
                        // BK 256 NVFP4 at 128x128 collapsed (~480 TF/s, P4 sweep).
                        if site.fp4 && bk == 256 && bm * bn > 64 * 128 {
                            continue;
                        }
                        for &lat in lats {
                            for gm in [1, 4, 8, 16] {
                                v.push(gemm_config(&Tiles { bm, bn, bk, lat, gm }));
                            }
                        }
                    }
                }
            }
            v
        }
        Kind::Quant | Kind::Silu => {
            let mut v = Vec::new();
            let bcs: &[usize] = if site.fp4 { &[128, 256, 512, 1024] } else { &[64, 128, 256, 512, 1024] };
            for br in [8, 16, 32, 64, 128] {
                for &bc in bcs {
                    if br * bc <= 64 * 512 && br * bc >= 1024 {
                        v.push(quant_config(br, bc));
                    }
                }
            }
            v
        }
        Kind::Rms => (1..=4).map(rms_config).collect(),
    }
}

/// The built-in choice at `m` rows (what ships without records).
fn builtin(site: &Site, n: usize, k: usize, m: usize) -> Config {
    let qk = if site.fp4 { QuantKind::Nvfp4 } else { QuantKind::Fp8 };
    match site.kind {
        Kind::Gemm => {
            // A single m tile walks the same CTA order for any group (pruned to GM = 1).
            let t = resolve_gm(df::builtin_gemm_tiles(site.fp4, m, n, k), n);
            gemm_config(&Tiles { gm: if m.div_ceil(t.bm) == 1 { 1 } else { t.gm }, ..t })
        }
        Kind::Quant => {
            let (r, c) = df::builtin_quant_tile(qk, m);
            quant_config(r, c)
        }
        Kind::Silu => {
            let (r, c) = df::builtin_silu_quant_tile(qk, m);
            quant_config(r, c)
        }
        Kind::Rms => rms_config(3),
    }
}

/// The reference config of the bit-identity gate (the pre-G1/G2 defaults).
fn reference(site: &Site, n: usize) -> Config {
    match site.kind {
        Kind::Gemm => gemm_config(&resolve_gm(if site.fp4 { df::NVFP4_TILES } else { df::FP8_TILES }, n)),
        Kind::Quant | Kind::Silu => quant_config(df::QBR, df::QBK),
        Kind::Rms => rms_config(2),
    }
}

/// Candidates for one bucket: launchable at this shape, minus duplicates
/// (`GM > 1` with a single m tile launches the same CTA order as `GM = 1`).
fn bucket_configs(site: &Site, n: usize, k: usize, m: usize, all: &[Config]) -> Vec<Config> {
    let ok = |c: &Config| match site.kind {
        Kind::Gemm => {
            let t = tiles_of(c);
            // Past 2048 rows 64x64 tiles lost everywhere at <= 2048 by 15-60%: not swept.
            tuned::gemm_fits(site.fp4, &t, n, k) && (t.gm == 1 || m.div_ceil(t.bm) > 1) && (m <= 2048 || t.bm * t.bn > 64 * 64)
        }
        Kind::Quant | Kind::Silu => tuned::quant_fits(site.fp4, int(c, "BR"), int(c, "BC"), k),
        Kind::Rms => true,
    };
    let mut v: Vec<Config> = all.iter().filter(|c| ok(c)).cloned().collect();
    // Incumbent (built-in) first, then the reference, then the grid.
    for first in [reference(site, n), builtin(site, n, k, m)] {
        if let Some(i) = v.iter().position(|c| c.id == first.id) {
            let c = v.remove(i);
            v.insert(0, c);
        }
    }
    v
}

// ---------------------------------------------------------------- device helpers

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn up<T: cutile::DType>(s: &Arc<Stream>, v: Vec<T>) -> Result<Arc<Tensor<T>>> {
    let n = v.len();
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(&[n]).map_err(|e| anyhow!("{e:?}"))?))
}

fn zeros_u8(s: &Arc<Stream>, n: usize) -> Result<Arc<Tensor<u8>>> {
    up(s, vec![0u8; n])
}

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

/// A `[rows, cols]` row-major view of `T` at byte offset `off` of `base`.
fn view<T: cutile::DType, B: cutile::DType>(s: &Arc<Stream>, base: &Tensor<B>, off: usize, rows: usize, cols: usize) -> Tensor<T> {
    unsafe { Tensor::borrow_raw_parts(dptr(base) + off as u64, s.context().clone(), vec![rows as i32, cols as i32], vec![cols as i32, 1]) }
}

fn sync(s: &Arc<Stream>) -> Result<()> {
    s.synchronize().map_err(|e| anyhow!("sync: {e:?}"))
}

fn d2h(s: &Arc<Stream>, ptr: u64, bytes: usize) -> Result<Vec<u8>> {
    let mut v = vec![0u8; bytes];
    unsafe { cutile::cuda_core::memcpy_dtoh_async(v.as_mut_ptr(), ptr, bytes, s) }.map_err(|e| anyhow!("D2H: {e:?}"))?;
    sync(s)?;
    Ok(v)
}

/// Number of bytes of device region `a` differing from host bytes `b`
/// (copied in pieces).
fn diff_bytes(s: &Arc<Stream>, a: u64, b: &[u8]) -> Result<usize> {
    const PIECE: usize = 64 << 20;
    let mut d = 0;
    let mut off = 0;
    while off < b.len() {
        let n = PIECE.min(b.len() - off);
        let x = d2h(s, a + off as u64, n)?;
        d += x.iter().zip(&b[off..off + n]).filter(|(p, q)| p != q).count();
        off += n;
    }
    Ok(d)
}

/// GPU-side timer: a 1 GiB memset keeps the GPU busy while the host queues
/// the timed launches, so CUDA events measure back-to-back kernel time.
struct Timer {
    s: Arc<Stream>,
    block: Arc<Tensor<u8>>,
}

impl Timer {
    fn new(s: &Arc<Stream>) -> Result<Self> {
        Ok(Self { s: s.clone(), block: zeros_u8(s, 1 << 30)? })
    }

    /// (median, min) ms per call of `f(i)` over `reps` batches of `iters`.
    fn time(&self, iters: usize, reps: usize, mut f: impl FnMut(usize) -> Result<()>) -> Result<(f32, f32)> {
        let flags = Some(cutile::cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT);
        let mut v = Vec::new();
        let mut i = 0;
        for _ in 0..reps {
            unsafe { cutile::cuda_core::memset_d8_async(dptr(&*self.block), 0, 1 << 30, &self.s) }.map_err(|e| anyhow!("memset: {e:?}"))?;
            let e0 = self.s.record_event(flags).map_err(|e| anyhow!("{e:?}"))?;
            for _ in 0..iters {
                f(i)?;
                i += 1;
            }
            let e1 = self.s.record_event(flags).map_err(|e| anyhow!("{e:?}"))?;
            v.push(e0.elapsed_ms(&e1).map_err(|e| anyhow!("{e:?}"))? / iters as f32);
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok((v[v.len() / 2], v[0]))
    }
}

// ---------------------------------------------------------------- per-shape benches

/// Device state of one (site, shape): weight copies, inputs, outputs, and the
/// reference output per row count.
struct Bench {
    s: Arc<Stream>,
    site: Site,
    n: usize,
    k: usize,
    acc: bool,
    mmax: usize,
    /// GEMM: weight copies (codes, scales | codes).
    w4: Vec<Nvfp4Weight>,
    w8: Vec<Fp8Weight>,
    _wbufs: Vec<Arc<Tensor<u8>>>,
    /// Input: GEMM activation codes (+ scales) / quantizer f16 x / silu f32 gu / rms f32 x.
    inp: Arc<Tensor<u8>>,
    /// RMSNorm weight (rms only).
    rw: Option<Arc<Tensor<f32>>>,
    out: Arc<Tensor<u8>>,
    /// Reference output bytes of `ref_m` rows.
    refo: Vec<u8>,
    out_bytes_per_row: usize,
    ref_m: usize,
}

impl Bench {
    fn new(s: &Arc<Stream>, site: Site, n: usize, k: usize, acc: bool, mmax: usize) -> Result<Self> {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15 ^ (n * 31 + k) as u64);
        let (mut w4, mut w8, mut wbufs) = (Vec::new(), Vec::new(), Vec::new());
        let inp;
        let mut rw = None;
        let out_bytes_per_row;
        match site.kind {
            Kind::Gemm => {
                let wbytes = if site.fp4 { n * k / 2 + n * k / 16 } else { n * k };
                let copies = (256usize << 20).div_ceil(wbytes).clamp(2, 32);
                for _ in 0..copies {
                    if site.fp4 {
                        let codes = up(s, (0..n * k / 2).map(|_| r.next() as u8).collect())?;
                        let scales = up(s, (0..n * k / 16).map(|_| 0x28 + (r.next() % 40) as u8).collect())?;
                        w4.push(Nvfp4Weight { codes: view(s, &codes, 0, n, k / 2), scales: view(s, &scales, 0, n, k / 16), n, k });
                        wbufs.extend([codes, scales]);
                    } else {
                        let codes = up(s, (0..n * k).map(|_| (r.next() as u8) & 0x77).collect())?;
                        w8.push(Fp8Weight { codes: view(s, &codes, 0, n, k), n, k });
                        wbufs.push(codes);
                    }
                }
                inp = if site.fp4 {
                    // codes [mmax, k/2] then scales [mmax, k/16] (views take the first m rows of each).
                    let mut v: Vec<u8> = (0..mmax * k / 2).map(|_| r.next() as u8).collect();
                    v.extend((0..mmax * k / 16).map(|_| 0x30 + (r.next() % 24) as u8));
                    up(s, v)?
                } else {
                    up(s, (0..mmax * k).map(|_| (r.next() as u8) & 0x77).collect())?
                };
                out_bytes_per_row = n * 4;
            }
            Kind::Quant => {
                let v: Vec<f16> = (0..mmax * k)
                    .map(|i| f16::from_f32(((r.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * (1.0 + (i / k % 5) as f32)))
                    .collect();
                inp = up(s, v.iter().flat_map(|h| h.to_bits().to_le_bytes()).collect())?;
                out_bytes_per_row = if site.fp4 { k / 2 + k / 16 } else { k };
            }
            Kind::Silu => {
                let v: Vec<f32> = (0..mmax * 2 * k).map(|_| (r.next() >> 40) as f32 / (1u64 << 24) as f32 * 8.0 - 4.0).collect();
                inp = up(s, v.iter().flat_map(|f| f.to_le_bytes()).collect())?;
                out_bytes_per_row = if site.fp4 { k / 2 + k / 16 } else { k };
            }
            Kind::Rms => {
                let v: Vec<f32> = (0..mmax * k)
                    .map(|i| ((r.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * (1.0 + (i / k % 7) as f32))
                    .collect();
                inp = up(s, v.iter().flat_map(|f| f.to_le_bytes()).collect())?;
                rw = Some(up(s, (0..k).map(|i| 0.5 + (i % 13) as f32 * 0.07).collect())?);
                out_bytes_per_row = if site.fp4 { k / 2 + k / 16 } else { k };
            }
        }
        let out = zeros_u8(s, mmax * out_bytes_per_row)?;
        Ok(Self { s: s.clone(), site, n, k, acc, mmax, w4, w8, _wbufs: wbufs, inp, rw, out, refo: Vec::new(), out_bytes_per_row, ref_m: 0 })
    }

    fn copies(&self) -> usize {
        self.w4.len().max(self.w8.len()).max(1)
    }

    /// One launch of config `c` at `m` rows into `dst` (weight copy `wi`).
    fn launch(&self, ctx: &ExecutionContext, c: &Config, m: usize, dst: &Tensor<u8>, wi: usize) -> Result<()> {
        let (s, k, n) = (&self.s, self.k, self.n);
        let is = 0.0123f32;
        match self.site.kind {
            Kind::Gemm => {
                let t = tiles_of(c);
                let o: Tensor<f32> = view(s, dst, 0, m, n);
                if self.site.fp4 {
                    let (a, sc): (Tensor<f4e2m1fnx2>, Tensor<f8e4m3fn>) = (view(s, &*self.inp, 0, m, k / 2), view(s, &*self.inp, self.mmax * k / 2, m, k / 16));
                    df::gemm_nvfp4_tiles(ctx, &o, &a, &sc, &self.w4[wi % self.w4.len()], 1.0, self.acc, t)
                } else {
                    let a: Tensor<f8e4m3fn> = view(s, &*self.inp, 0, m, k);
                    df::gemm_fp8_tiles(ctx, &o, &a, &self.w8[wi % self.w8.len()], 1.0, self.acc, t)
                }
            }
            Kind::Quant => {
                let x: Tensor<f16> = view(s, &*self.inp, 0, m, k);
                let (br, bc) = (int(c, "BR"), int(c, "BC"));
                if self.site.fp4 {
                    df::quantize_nvfp4_tiles(ctx, &x, is, &view(s, dst, 0, m, k / 2), &view(s, dst, m * k / 2, m, k / 16), br, bc)
                } else {
                    df::quantize_fp8_tiles(ctx, &x, is, &view(s, dst, 0, m, k), br, bc)
                }
            }
            Kind::Silu => {
                let gu: Tensor<f32> = view(s, &*self.inp, 0, m, 2 * k);
                let (br, bc) = (int(c, "BR"), int(c, "BC"));
                if self.site.fp4 {
                    df::silu_mul_quantize_nvfp4_tiles(ctx, &gu, is, &view(s, dst, 0, m, k / 2), &view(s, dst, m * k / 2, m, k / 16), br, bc)
                } else {
                    df::silu_mul_quantize_fp8_tiles(ctx, &gu, is, &view(s, dst, 0, m, k), br, bc)
                }
            }
            Kind::Rms => {
                let x: Tensor<f32> = view(s, &*self.inp, 0, m, k);
                let w = self.rw.as_ref().unwrap();
                let occ = int(c, "OCC") as i32;
                if self.site.fp4 {
                    df::rms_quantize_nvfp4_occ(ctx, &x, w, 1e-5, is, &view(s, dst, 0, m, k / 2), &view(s, dst, m * k / 2, m, k / 16), occ)
                } else {
                    df::rms_quantize_fp8_occ(ctx, &x, w, 1e-5, is, &view(s, dst, 0, m, k), occ)
                }
            }
        }
    }

    /// Zeroes `dst` (accumulating GEMMs start from 0 for the bit check) and
    /// runs `c` once with weight copy 0.
    fn run_once(&self, c: &Config, m: usize, dst: &Tensor<u8>) -> Result<()> {
        unsafe { cutile::cuda_core::memset_d8_async(dptr(dst), 0, m * self.out_bytes_per_row, &self.s) }.map_err(|e| anyhow!("memset: {e:?}"))?;
        let ctx = ExecutionContext::new(self.s.clone());
        self.launch(&ctx, c, m, dst, 0)?;
        sync(&self.s)?;
        drop(ctx);
        Ok(())
    }

    fn ensure_ref(&mut self, m: usize) -> Result<()> {
        if self.ref_m != m {
            let r = reference(&self.site, self.n);
            let out = self.out.clone();
            self.run_once(&r, m, &out)?;
            self.refo = d2h(&self.s, dptr(&*out), m * self.out_bytes_per_row)?;
            self.ref_m = m;
        }
        Ok(())
    }

    /// The trial: bit gate vs the reference, then timing.
    fn trial(&mut self, timer: &Timer, c: &Config, m: usize) -> Result<Trial> {
        self.ensure_ref(m)?;
        let out = self.out.clone();
        self.run_once(c, m, &out)?;
        let d = diff_bytes(&self.s, dptr(&*self.out), &self.refo)?;
        if d != 0 {
            return Ok(Trial::invalid(&c.id, format!("{d} output bytes differ from the reference config")));
        }
        // Size the batch for ~2 ms of GPU work (20..50 launches, >= one pass over the weight copies).
        let ctx = ExecutionContext::new(self.s.clone());
        let (one, _) = timer.time(3, 1, |i| self.launch(&ctx, c, m, &out, i))?;
        let iters = ((2.0 / one.max(1e-3)) as usize).clamp(20, 50).max(self.copies());
        let (med, min) = timer.time(iters, 5, |i| self.launch(&ctx, c, m, &out, i))?;
        drop(ctx);
        Ok(Trial::measured(&c.id, med, min, 5))
    }
}

// ---------------------------------------------------------------- trial logs

fn source_tag() -> String {
    df::dense_fp4_kernels::_SOURCE_HASH.chars().take(12).collect()
}

fn trials_path(dir: &Path, site: &Site, shape: &str, lo: usize, hi: usize) -> PathBuf {
    dir.join(source_tag()).join(site.name).join(format!("{shape}.m{lo}-{hi}.jsonl"))
}

fn load_trials(path: &Path) -> Vec<Trial> {
    std::fs::read_to_string(path).map_or_else(|_| Vec::new(), |c| c.lines().filter_map(|l| serde_json::from_str::<Trial>(l).ok()).collect())
}

/// The library `GridSearch` over one bucket's candidates.
struct BucketObjective<'a> {
    bench: &'a mut Bench,
    timer: &'a Timer,
    configs: Vec<Config>,
    m: usize,
    log: std::fs::File,
    deadline: Instant,
}

impl Objective for BucketObjective<'_> {
    fn configs(&self) -> &[Config] {
        &self.configs
    }

    fn measure(&mut self, index: usize) -> Trial {
        let c = self.configs[index].clone();
        let t = match self.bench.trial(self.timer, &c, self.m) {
            Ok(t) => t,
            Err(e) => {
                // A failed launch can leave the stream poisoned: resync and record.
                let _ = sync(&self.bench.s);
                Trial::invalid(&c.id, format!("{e:#}"))
            }
        };
        let _ = writeln!(self.log, "{}", serde_json::to_string(&t).unwrap_or_default());
        t
    }

    fn budget_remaining(&self) -> Option<Duration> {
        Some(self.deadline.saturating_duration_since(Instant::now()))
    }
}

// ---------------------------------------------------------------- commands

struct Args {
    cmd: String,
    sites: Vec<Site>,
    shapes: Option<Vec<String>>,
    m_min: usize,
    m_max: usize,
    budget_s: u64,
    trials_dir: PathBuf,
    out_dir: PathBuf,
    tol: f32,
    arch: Option<String>,
    sms: Option<usize>,
}

fn parse() -> Result<Args> {
    let mut it = std::env::args().skip(1);
    let cmd = it.next().context("usage: nemo_autotune_gemm sweep|emit|show [options]")?;
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let mut a = Args {
        cmd,
        sites: SITES.to_vec(),
        shapes: None,
        m_min: 1,
        m_max: 8192,
        budget_s: 300,
        trials_dir: PathBuf::from(home).join(".cache/grout-nemo/zw/tunegemm/trials"),
        out_dir: PathBuf::from("benchmarks/tuning/nemo_candidates"),
        tol: 0.02,
        arch: None,
        sms: None,
    };
    while let Some(k) = it.next() {
        let mut val = || it.next().with_context(|| format!("{k} needs a value"));
        match k.as_str() {
            "--site" => {
                let names: Vec<String> = val()?.split(',').map(String::from).collect();
                a.sites = SITES.iter().filter(|s| names.iter().any(|n| n == "all" || n == s.name)).copied().collect();
                ensure!(!a.sites.is_empty(), "--site: one of {:?}", SITES.map(|s| s.name));
            }
            "--shape" => a.shapes = Some(val()?.split(',').map(String::from).collect()),
            "--m-min" => a.m_min = val()?.parse()?,
            "--m-max" => a.m_max = val()?.parse()?,
            "--budget-s" => a.budget_s = val()?.parse()?,
            "--trials-dir" => a.trials_dir = PathBuf::from(val()?),
            "--out-dir" => a.out_dir = PathBuf::from(val()?),
            "--tol" => a.tol = val()?.parse()?,
            "--arch" => a.arch = Some(val()?),
            "--sms" => a.sms = Some(val()?.parse()?),
            o => bail!("unknown argument {o}"),
        }
    }
    Ok(a)
}

/// (site, shape name, n, k, acc, lo, hi) work items of the selection.
type Item = (Site, &'static str, usize, usize, bool, usize, usize);

fn items(a: &Args) -> Vec<Item> {
    let mut v = Vec::new();
    for site in &a.sites {
        for (name, n, k, acc, mmax) in shapes(site.kind) {
            if a.shapes.as_ref().is_some_and(|s| !s.iter().any(|x| x == name)) {
                continue;
            }
            for (lo, hi) in tuned::m_buckets() {
                if hi <= mmax && hi >= a.m_min && hi <= a.m_max {
                    v.push((*site, name, n, k, acc, lo, hi));
                }
            }
        }
    }
    v
}

fn sweep(a: &Args) -> Result<()> {
    grout::model::enable_jit_disk_cache();
    let dev = Context::new(0).map_err(|e| anyhow!("{e:?}"))?;
    let s = dev.new_stream().map_err(|e| anyhow!("{e:?}"))?;
    let timer = Timer::new(&s)?;
    let deadline = Instant::now() + Duration::from_secs(a.budget_s);
    let work = items(a);
    let mut cur: Option<(String, Bench)> = None;
    let (mut done, mut measured) = (0usize, 0usize);
    for (site, name, n, k, acc, lo, hi) in work {
        if Instant::now() >= deadline {
            println!("budget reached; rerun to continue");
            break;
        }
        let path = trials_path(&a.trials_dir, &site, name, lo, hi);
        let all = space(&site);
        let configs = bucket_configs(&site, n, k, hi, &all);
        let known = load_trials(&path);
        let have: BTreeSet<&str> = known.iter().filter(|t| t.median_ms().is_some() || is_final_invalid(t)).map(|t| t.config_id.as_str()).collect();
        if configs.iter().all(|c| have.contains(c.id.as_str())) {
            done += 1;
            continue;
        }
        let key = format!("{}:{name}", site.name);
        if cur.as_ref().is_none_or(|(k2, _)| *k2 != key) {
            drop(cur.take()); // free the previous shape's buffers first
            let mmax = shapes(site.kind).iter().find(|x| x.0 == name).unwrap().4.min(a.m_max.next_multiple_of(64));
            cur = Some((key.clone(), Bench::new(&s, site, n, k, acc, mmax)?));
        }
        let bench = &mut cur.as_mut().unwrap().1;
        std::fs::create_dir_all(path.parent().unwrap())?;
        let log = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
        // Invalid trials stay final (a bit mismatch or launch failure repeats).
        let skip: Vec<Trial> = known.iter().filter(|t| is_final_invalid(t)).cloned().collect();
        let todo: Vec<Config> = configs.iter().filter(|c| !skip.iter().any(|t| t.config_id == c.id)).cloned().collect();
        let t0 = Instant::now();
        let mut obj = BucketObjective { bench, timer: &timer, configs: todo, m: hi, log, deadline };
        let trials = GridSearch::new().resume(known).search(&mut obj);
        let best = trials.iter().filter_map(|t| t.median_ms().map(|m| (m, t.config_id.clone()))).min_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
        let inc = builtin(&site, n, k, hi);
        let inc_ms = trials.iter().find(|t| t.config_id == inc.id).and_then(|t| t.median_ms());
        measured += 1;
        println!(
            "{} {name} m {lo}-{hi}: {} trials ({:.1} s) best {:?} builtin {} {:?}",
            site.name,
            trials.len(),
            t0.elapsed().as_secs_f64(),
            best,
            inc.id,
            inc_ms
        );
    }
    println!("sweep: {measured} buckets visited, {done} already complete");
    Ok(())
}

fn is_final_invalid(t: &Trial) -> bool {
    t.median_ms().is_none()
}

/// Per-bucket measured candidates: bucket -> (config id -> median ms).
type Table = BTreeMap<(&'static str, usize, usize), BTreeMap<String, f32>>;

fn site_table(a: &Args, site: &Site) -> Table {
    let mut t = Table::new();
    for (s, name, _n, _k, _acc, lo, hi) in items(a) {
        if s.name != site.name {
            continue;
        }
        let mut m = BTreeMap::new();
        for tr in load_trials(&trials_path(&a.trials_dir, site, name, lo, hi)) {
            if let Some(ms) = tr.median_ms() {
                // Duplicates (a re-measured id): keep the smaller median.
                let e = m.entry(tr.config_id.clone()).or_insert(ms);
                *e = e.min(ms);
            }
        }
        if !m.is_empty() {
            t.insert((name, lo, hi), m);
        }
    }
    t
}

/// The fewest configs covering every bucket within `tol` of its best
/// (greedy set cover; ties: lower summed time), then per bucket the best
/// chosen config, with neighbour smoothing (keep the previous bucket's
/// config when it is also within `tol`).
fn choose(t: &Table, tol: f32) -> BTreeMap<(&'static str, usize, usize), (String, f32, f32)> {
    let ok = |b: &BTreeMap<String, f32>| {
        let best = b.values().cloned().fold(f32::INFINITY, f32::min);
        b.iter().filter(|(_, ms)| **ms <= best * (1.0 + tol)).map(|(id, _)| id.clone()).collect::<BTreeSet<String>>()
    };
    let accept: BTreeMap<_, _> = t.iter().map(|(k, b)| (*k, ok(b))).collect();
    let mut uncovered: BTreeSet<_> = t.keys().copied().collect();
    let mut chosen: Vec<String> = Vec::new();
    while !uncovered.is_empty() {
        let mut cands: BTreeMap<String, (usize, f32)> = BTreeMap::new();
        for key in &uncovered {
            for id in &accept[key] {
                let e = cands.entry(id.clone()).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += t[key][id];
            }
        }
        let (id, _) = cands.into_iter().max_by(|a, b| a.1.0.cmp(&b.1.0).then(b.1.1.partial_cmp(&a.1.1).unwrap())).unwrap();
        uncovered.retain(|key| !accept[key].contains(&id));
        chosen.push(id);
    }
    let mut out = BTreeMap::new();
    let mut prev: Option<(&'static str, String)> = None;
    for (key, b) in t {
        let best = b.values().cloned().fold(f32::INFINITY, f32::min);
        let mut pick = chosen.iter().filter(|id| accept[key].contains(*id)).min_by(|x, y| b[*x].partial_cmp(&b[*y]).unwrap()).unwrap().clone();
        if let Some((shape, p)) = &prev {
            if *shape == key.0 && accept[key].contains(p) && chosen.contains(p) {
                pick = p.clone();
            }
        }
        prev = Some((key.0, pick.clone()));
        out.insert(*key, (pick.clone(), b[&pick], best));
    }
    out
}

fn config_by_id(site: &Site, id: &str) -> Option<Config> {
    space(site).into_iter().find(|c| c.id == id)
}

fn emit(a: &Args, write: bool) -> Result<()> {
    let arch = a.arch.clone().unwrap_or_else(|| grout::model::device_arch(0));
    let sms = a.sms.unwrap_or_else(df::sm_count);
    for site in &a.sites {
        let t = site_table(a, site);
        if t.is_empty() {
            println!("{}: no trials", site.name);
            continue;
        }
        let pick = choose(&t, a.tol);
        let kinds: BTreeSet<&String> = pick.values().map(|p| &p.0).collect();
        let kinds_short: BTreeSet<&String> = pick.iter().filter(|(k, _)| k.2 <= 2048).map(|(_, p)| &p.0).collect();
        println!("== {} ({} buckets, {} kinds, {} for m <= 2048, tol {})", site.name, pick.len(), kinds.len(), kinds_short.len(), a.tol);
        let mut entries = Vec::new();
        let mut tot = (0.0f32, 0.0f32, 0.0f32);
        for ((shape, lo, hi), (id, ms, best)) in &pick {
            let (n, k) = shapes(site.kind).iter().find(|x| x.0 == *shape).map(|x| (x.1, x.2)).unwrap();
            let inc = builtin(site, n, k, *hi);
            let inc_ms = t[&(*shape, *lo, *hi)].get(&inc.id).copied();
            tot.0 += ms;
            tot.1 += inc_ms.unwrap_or(f32::NAN);
            tot.2 += best;
            println!(
                "  {shape:8} m {lo:5}-{hi:5}: {id:40} {:8.1} us (best {:8.1}) builtin {:40} {} {}",
                ms * 1e3,
                best * 1e3,
                inc.id,
                inc_ms.map_or("-".into(), |v| format!("{:8.1} us", v * 1e3)),
                inc_ms.map_or(String::new(), |v| format!("({:+.1}%)", (ms / v - 1.0) * 100.0))
            );
            let config = config_by_id(site, id).with_context(|| format!("{id} not in the space"))?;
            let bucket = if site.kind == Kind::Gemm { tuned::gemm_bucket(sms, n, k, *lo, *hi) } else { tuned::quant_bucket(sms, k, *lo, *hi) };
            entries.push(RecordEntry { bucket, config, median_ms: *ms, samples: 5, l2_key: None });
        }
        println!("  sum over buckets: chosen {:.1} us, builtin {:.1} us, per-bucket best {:.1} us", tot.0 * 1e3, tot.1 * 1e3, tot.2 * 1e3);
        if write {
            let mut ws = tuned::workspace(site.record, &arch);
            ws.space_hash = Some(space_hash(&space(site)));
            let mut rec = Record::new(&ws);
            rec.gate = Some("bytes-equal-128x128-v1".into());
            for e in entries {
                rec.insert(e);
            }
            let dir = a.out_dir.join(&arch);
            std::fs::create_dir_all(&dir)?;
            let path = dir.join(format!("{}.json", site.record));
            rec.save(&path).map_err(|e| anyhow!("{e:?}"))?;
            println!("  saved {}", path.display());
        }
    }
    Ok(())
}

/// The dispatch (records + built-in rules) over T = 1..=`m_max` rows: tile
/// kinds per site and the row counts where any choice changes (the
/// CUDA-graph regime boundaries for single reads, where every projection
/// runs T rows).
fn regimes(a: &Args) -> Result<()> {
    let t = tuned::table();
    println!("records: {:?} (GROUT_NEMO_TUNED / GROUT_NEMO_TUNED_DIR)", t.loaded);
    let mut prev: Option<Vec<String>> = None;
    let mut bounds = Vec::new();
    let mut kinds: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for m in 1..=a.m_max {
        let mut v = Vec::new();
        for fp4 in [true, false] {
            let f = if fp4 { "nvfp4" } else { "fp8" };
            let qk = if fp4 { QuantKind::Nvfp4 } else { QuantKind::Fp8 };
            for (name, n, k, _, _) in shapes(Kind::Gemm) {
                let g = df::gemm_tiles(fp4, m, n, k);
                let g = resolve_gm(g, n);
                let s = format!("{}x{}x{} l{} g{}", g.bm, g.bn, g.bk, g.lat, if m.div_ceil(g.bm) == 1 { 1 } else { g.gm });
                kinds.entry(format!("gemm_{f} {name}")).or_default().insert(s.clone());
                kinds.entry(format!("gemm_{f} (all shapes)")).or_default().insert(s.clone());
                v.push(s);
            }
            let q = df::quant_tile(qk, m);
            let sq = df::silu_quant_tile(qk, m);
            let r = df::rms_occ(qk, m, 4096);
            kinds.entry(format!("quant_{f}")).or_default().insert(format!("{q:?}"));
            kinds.entry(format!("silu_{f}")).or_default().insert(format!("{sq:?}"));
            kinds.entry(format!("rms_{f}")).or_default().insert(format!("occ {r}"));
            v.extend([format!("{q:?}"), format!("{sq:?}"), format!("{r}")]);
        }
        if prev.as_ref().is_some_and(|p| *p != v) {
            bounds.push(m - 1);
        }
        prev = Some(v);
    }
    for (k, v) in &kinds {
        println!("{k:24} {} kinds: {}", v.len(), v.iter().cloned().collect::<Vec<_>>().join(" | "));
    }
    println!("{} regimes for T <= {}: upper bounds {:?} + {}", bounds.len() + 1, a.m_max, bounds, a.m_max);
    Ok(())
}

fn main() -> Result<()> {
    let a = parse()?;
    match a.cmd.as_str() {
        "regimes" => regimes(&a),
        "sweep" => sweep(&a),
        "emit" => emit(&a, true),
        "show" => emit(&a, false),
        o => bail!("unknown command {o}: sweep | emit | show"),
    }
}
