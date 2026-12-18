//! Autotuned tile tables for [`crate::dense_fp4`] (Nemotron-Decision native
//! mode), loaded once from provenance-checked `cutile::tune::Record` files
//! (`benchmarks/tuning/<arch>/nemo_<site>.json`, written by
//! `examples/nemo_autotune_gemm.rs`).
//!
//! Sites and record layout (one file per site, one entry per bucket):
//! - `nemo_gemm_nvfp4` / `nemo_gemm_fp8`: bucket `n=<N>,k=<K>,m=<lo>-<hi>`,
//!   params `BM`, `BN`, `BK`, `LAT`, `GM` ([`super::Tiles`]; `GM` resolved,
//!   never 0);
//! - `nemo_quant_nvfp4` / `nemo_quant_fp8` (standalone activation
//!   quantizers) and `nemo_silu_quant_nvfp4` / `nemo_silu_quant_fp8` (fused
//!   SwiGLU quantizers): bucket `k=<K>,m=<lo>-<hi>`, params `BR`, `BC`;
//! - `nemo_rms_quant_nvfp4` / `nemo_rms_quant_fp8`: bucket `k=<H>,m=<lo>-<hi>`,
//!   param `OCC` (the one-row-per-CTA kernel's occupancy hint).
//!
//! Every tile choice only re-tiles outputs (each element keeps its K-tile
//! chain; quantizer tiles only partition rows / columns), so a record can
//! change speed but never bits; the tuner rejects any candidate whose bytes
//! differ from the built-in default's.
//!
//! Provenance (as `crate::model::TunedDefaults`): record kernel = site name,
//! `source_hash` = the `dense_fp4_kernels` module hash, arch, cutile crate
//! version; a refused or missing record falls back to the built-in rules in
//! [`super`] (never an error). `GROUT_NEMO_TUNED=0` disables the records;
//! `GROUT_NEMO_TUNED_DIR` (else `GROUT_TUNING_RECORD_DIR`) overrides the
//! record directory (default: `benchmarks/tuning` of the source tree this was
//! built from, else of the working directory). Read once per process
//! (`OnceLock`), so tile choice stays a pure function of the dispatch
//! arguments.
//!
//! No `nemo_*` records are shipped: the 2026-12-17 sweep's per-bucket
//! records beat the built-in wave rule by only ~1-2% (microbench) but used
//! 6-7 GEMM tile kinds per format (server prewarm misses / more prewarm
//! reads), and they went stale with the device-row-count (d_t) kernel
//! change. Regenerate with `examples/nemo_autotune_gemm.rs` (`sweep` +
//! `emit --out-dir <dir>`) and opt in with `GROUT_NEMO_TUNED_DIR=<dir>`.

use super::Tiles;
use cutile::tune::{ParamValue, Record, Workspace};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// GEMM record sites (`fp4 = true` first).
pub const GEMM_SITES: [&str; 2] = ["nemo_gemm_nvfp4", "nemo_gemm_fp8"];
/// Standalone quantizer sites.
pub const QUANT_SITES: [&str; 2] = ["nemo_quant_nvfp4", "nemo_quant_fp8"];
/// Fused SwiGLU quantizer sites.
pub const SILU_SITES: [&str; 2] = ["nemo_silu_quant_nvfp4", "nemo_silu_quant_fp8"];
/// Fused RMSNorm quantizer sites.
pub const RMS_SITES: [&str; 2] = ["nemo_rms_quant_nvfp4", "nemo_rms_quant_fp8"];

/// Row buckets `(lo, hi)` (inclusive) the tuner measures (at `hi`) and the
/// records are keyed by: 64-row steps to 2048 (with 64- and 128-row tiles
/// every row count of a bucket launches the same tiles), then 512-row steps
/// to 8192 (the engine's QKV / O chunk; MLP chunks are 4096 rows).
pub fn m_buckets() -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = (0..32).map(|i| (i * 64 + 1, (i + 1) * 64)).collect();
    v.extend((0..12).map(|i| (2048 + i * 512 + 1, 2048 + (i + 1) * 512)));
    v
}

/// Bucket label of a GEMM entry measured on a `sms`-SM device (tile optima
/// follow the wave count, so an entry only applies at the same SM count).
pub fn gemm_bucket(sms: usize, n: usize, k: usize, lo: usize, hi: usize) -> String {
    format!("sms={sms},n={n},k={k},m={lo}-{hi}")
}

/// Bucket label of a quantizer / RMSNorm-quantizer entry (`k` = the
/// quantized width: K, I or H).
pub fn quant_bucket(sms: usize, k: usize, lo: usize, hi: usize) -> String {
    format!("sms={sms},k={k},m={lo}-{hi}")
}

/// A parsed bucket label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bucket {
    pub sms: usize,
    /// 0 for quantizer buckets.
    pub n: usize,
    pub k: usize,
    pub lo: usize,
    pub hi: usize,
}

/// Parses `sms=<S>,[n=<N>,]k=<K>,m=<lo>-<hi>`.
pub fn parse_bucket(label: &str) -> Option<Bucket> {
    let (mut sms, mut n, mut k, mut m) = (None, 0usize, None, None);
    for part in label.split(',') {
        let (key, val) = part.split_once('=')?;
        match key {
            "sms" => sms = Some(val.parse().ok()?),
            "n" => n = val.parse().ok()?,
            "k" => k = Some(val.parse().ok()?),
            "m" => {
                let (lo, hi) = val.split_once('-')?;
                m = Some((lo.parse().ok()?, hi.parse().ok()?));
            }
            _ => return None,
        }
    }
    let (lo, hi) = m?;
    (lo >= 1 && lo <= hi).then_some(Bucket { sms: sms?, n, k: k?, lo, hi })
}

/// A record's provenance workspace for `site` on `arch`.
pub fn workspace(site: &str, arch: &str) -> Workspace {
    Workspace {
        kernel: site.to_string(),
        source_hash: super::dense_fp4_kernels::_SOURCE_HASH.to_string(),
        arch: arch.to_string(),
        tileiras_fingerprint: cutile::cutile_compiler::cuda_tile_runtime_utils::tileiras_fingerprint().to_string(),
        space_hash: None,
    }
}

/// Row-range entries of one key, sorted by `lo`.
type Ranges<T> = Vec<(usize, usize, T)>;

fn find<T: Copy>(v: Option<&Ranges<T>>, m: usize) -> Option<T> {
    v?.iter().find(|(lo, hi, _)| (*lo..=*hi).contains(&m)).map(|e| e.2)
}

/// The loaded tables (empty = built-in rules everywhere).
#[derive(Default, Debug)]
pub struct Table {
    /// `(fp4, n, k)` -> GEMM tiles per row range.
    gemm: HashMap<(bool, usize, usize), Ranges<Tiles>>,
    /// `(site index: 0 quant / 1 silu, fp4, k)` -> `(rows, cols)` per row range.
    quant: HashMap<(u8, bool, usize), Ranges<(usize, usize)>>,
    /// `(fp4, h)` -> occupancy per row range.
    rms: HashMap<(bool, usize), Ranges<i32>>,
    /// Loaded record files (for the one-line summary).
    pub loaded: Vec<String>,
}

impl Table {
    pub fn is_empty(&self) -> bool {
        self.gemm.is_empty() && self.quant.is_empty() && self.rms.is_empty()
    }

    /// Recorded GEMM tiles for an `[m, n]` output with `k` reduction.
    pub fn gemm(&self, fp4: bool, m: usize, n: usize, k: usize) -> Option<Tiles> {
        find(self.gemm.get(&(fp4, n, k)), m)
    }

    /// Recorded standalone quantizer tile (`fp4`: NVFP4) for `m` rows of width `k`.
    pub fn quant(&self, fp4: bool, m: usize, k: usize) -> Option<(usize, usize)> {
        find(self.quant.get(&(0, fp4, k)), m)
    }

    /// Recorded fused SwiGLU quantizer tile for `m` rows of output width `i`.
    pub fn silu(&self, fp4: bool, m: usize, i: usize) -> Option<(usize, usize)> {
        find(self.quant.get(&(1, fp4, i)), m)
    }

    /// Recorded RMSNorm quantizer occupancy for `m` rows of width `h`.
    pub fn rms(&self, fp4: bool, m: usize, h: usize) -> Option<i32> {
        find(self.rms.get(&(fp4, h)), m)
    }

    /// Loads every `nemo_*` dense_fp4 site record under `<dir>/<arch>/`.
    /// Refused records (provenance mismatch, unreadable) are skipped with a
    /// warning; entries for another SM count or that do not fit their shape
    /// are dropped.
    pub fn load(dir: &Path, arch: &str, sms: usize) -> Self {
        let mut t = Self::default();
        let current_cutile = Record::new(&workspace("x", arch)).cutile_version;
        let sites = GEMM_SITES.iter().chain(&QUANT_SITES).chain(&SILU_SITES).chain(&RMS_SITES);
        for (si, site) in sites.enumerate() {
            let path = dir.join(arch).join(format!("{site}.json"));
            if !path.exists() {
                continue;
            }
            let record = match Record::load_verified(&path, &workspace(site, arch), |_| Ok(None)) {
                Ok((r, _warnings)) if r.cutile_version == current_cutile => r,
                Ok((r, _)) => {
                    eprintln!("dense_fp4 tuning record {} refused (cutile {} vs linked {current_cutile}); built-in tiles", path.display(), r.cutile_version);
                    continue;
                }
                Err(e) => {
                    eprintln!("dense_fp4 tuning record {} refused ({e}); built-in tiles", path.display());
                    continue;
                }
            };
            let fp4 = si % 2 == 0;
            let int = |p: &std::collections::BTreeMap<String, ParamValue>, k: &str| match p.get(k) {
                Some(ParamValue::Int(v)) if *v > 0 => Some(*v as usize),
                _ => None,
            };
            for e in &record.entries {
                let Some(Bucket { sms: bs, n, k, lo, hi }) = parse_bucket(&e.bucket) else { continue };
                if bs != sms {
                    continue;
                }
                let p = &e.config.params;
                match si / 2 {
                    0 => {
                        let (Some(bm), Some(bn), Some(bk), Some(lat), Some(gm)) =
                            (int(p, "BM"), int(p, "BN"), int(p, "BK"), int(p, "LAT"), int(p, "GM"))
                        else {
                            continue;
                        };
                        let tiles = Tiles { bm, bn, bk, lat, gm };
                        if gemm_fits(fp4, &tiles, n, k) {
                            t.gemm.entry((fp4, n, k)).or_default().push((lo, hi, tiles));
                        }
                    }
                    s @ (1 | 2) => {
                        let (Some(br), Some(bc)) = (int(p, "BR"), int(p, "BC")) else { continue };
                        if quant_fits(fp4, br, bc, k) {
                            t.quant.entry((s as u8 - 1, fp4, k)).or_default().push((lo, hi, (br, bc)));
                        }
                    }
                    _ => {
                        if let Some(occ) = int(p, "OCC").filter(|o| (1..=8).contains(o)) {
                            t.rms.entry((fp4, k)).or_default().push((lo, hi, occ as i32));
                        }
                    }
                }
            }
            t.loaded.push(site.to_string());
        }
        for v in t.gemm.values_mut() {
            v.sort_by_key(|e| e.0);
        }
        for v in t.quant.values_mut() {
            v.sort_by_key(|e| e.0);
        }
        for v in t.rms.values_mut() {
            v.sort_by_key(|e| e.0);
        }
        t
    }
}

/// Whether GEMM tiles are launchable for `n x k` (`super::gemm_*_tiles` checks).
pub fn gemm_fits(fp4: bool, t: &Tiles, n: usize, k: usize) -> bool {
    let pow2 = |v: usize| v.is_power_of_two();
    pow2(t.bm)
        && pow2(t.bn)
        && pow2(t.bk)
        && (16..=256).contains(&t.bm)
        && (16..=256).contains(&t.bn)
        && t.bk >= if fp4 { 128 } else { 32 }
        && t.bk <= 512
        && (1..=8).contains(&t.lat)
        && (1..=64).contains(&t.gm)
        && n % t.bn == 0
        && k % t.bk == 0
}

/// Whether a quantizer tile is launchable for width `k`.
pub fn quant_fits(fp4: bool, br: usize, bc: usize, k: usize) -> bool {
    br.is_power_of_two() && bc.is_power_of_two() && (1..=256).contains(&br) && (if fp4 { 32 } else { 16 }..=1024).contains(&bc) && k % bc == 0
}

/// `GROUT_NEMO_TUNED=0` disables the records.
pub fn enabled() -> bool {
    std::env::var("GROUT_NEMO_TUNED").map_or(true, |v| v.trim() != "0")
}

/// The record directory (see the module docs).
pub fn record_dir() -> PathBuf {
    if let Ok(d) = std::env::var("GROUT_NEMO_TUNED_DIR").or_else(|_| std::env::var("GROUT_TUNING_RECORD_DIR")) {
        return PathBuf::from(d);
    }
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks/tuning");
    if src.is_dir() { src } else { PathBuf::from("benchmarks/tuning") }
}

/// The process-wide table (loaded on first use).
pub fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| {
        if !enabled() {
            return Table::default();
        }
        let dir = record_dir();
        let t = Table::load(&dir, &crate::model::device_arch(0), super::sm_count());
        if !t.loaded.is_empty() && std::env::var("GROUT_NEMO_TUNED_LOG").is_ok_and(|v| v == "1") {
            eprintln!("dense_fp4 tuned tiles from {}: {}", dir.display(), t.loaded.join(", "));
        }
        t
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_cover_contiguously() {
        let b = m_buckets();
        assert_eq!(b[0].0, 1);
        for w in b.windows(2) {
            assert_eq!(w[0].1 + 1, w[1].0);
        }
        assert_eq!(b.last().unwrap().1, 8192);
    }

    #[test]
    fn bucket_labels_round_trip() {
        let b = |sms, n, k, lo, hi| Some(Bucket { sms, n, k, lo, hi });
        assert_eq!(parse_bucket(&gemm_bucket(170, 6144, 4096, 129, 192)), b(170, 6144, 4096, 129, 192));
        assert_eq!(parse_bucket(&quant_bucket(84, 14336, 1, 64)), b(84, 0, 14336, 1, 64));
        assert_eq!(parse_bucket("sms=1,k=1,m=5-4"), None);
        assert_eq!(parse_bucket("k=1,m=1-4"), None);
        assert_eq!(parse_bucket("sms=1,x=1,m=1-4"), None);
    }
}
