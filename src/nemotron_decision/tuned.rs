//! Tuned launch parameters of the Nemotron-Decision attention and glue
//! kernels (agent T2, "Zero-warmup / autotune (tuneattn)" in `TODO.md`).
//!
//! Every launch site asks this module for its tile parameters instead of
//! using a constant. Precedence, per parameter:
//! 1. an env override `GROUT_NEMO_TILE_<SITE>=key=value,...` (all lengths;
//!    used by the tuner's engine confirmation runs), and for FP8 attention
//!    the older `GROUT_NEMO_FMHA8_TILE=bm,bn,lat,occ`;
//! 2. a provenance-checked `cutile::tune::Record` at
//!    `<dir>/<arch>/nemo_attn_<site>.json` / `nemo_glue_<site>.json`
//!    (dir = `GROUT_TUNING_RECORD_DIR`, else `benchmarks/tuning` under the
//!    working directory, else under the crate root), written by
//!    `examples/nemo_autotune_attn.rs`; entry buckets are `t=<n>` and apply
//!    from n tokens upward (the smallest bucket also covers shorter reads);
//!    a record whose kernel source, arch or cutile version changed is
//!    refused (built-in defaults apply). `GROUT_NEMO_TUNED=0` ignores all
//!    records;
//! 3. the built-in defaults below (which carry the tuned winners, so a
//!    refused record changes nothing until the kernels change).
//!
//! Records load once per process (`OnceLock`). `GROUT_NEMO_TUNED_LOG=1`
//! prints what was loaded.
//!
//! Invariants the tables must keep (the loader clamps violations back to the
//! built-in value): f16 / FP8 attention `bn` = the block-masked tile (64), so
//! a batched read walks the same key tiles as the read alone (packed
//! bit-identity); `bm` <= 64 (the arena pads attention rows to 64);
//! quantizer token blocks are multiples of 32 (V scale blocks).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The tuned sites. `name()` is the record's kernel / file stem.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Site {
    /// Non-causal f16 attention (`kernels::fmha_prefill_causal_mapped`, or
    /// any Nemotron f16 fmha with the same BM / BN / latency / occupancy).
    AttnF16,
    /// FP8 attention (`fmha_fp8::nemo_fmha_fp8`).
    AttnFp8,
    /// FP8 Q and K/V quantizers (`nemo_q_quant_fp8`, `nemo_kv_quant_fp8`).
    AttnFp8Quant,
    /// Block-masked f16 attention (`fmha_masked`), packed forwards.
    AttnMasked,
    /// Block-masked FP8 attention (`fmha_fp8::nemo_fmha_fp8_masked`).
    AttnFp8Masked,
    /// `rope::qkv_rope_pack`.
    GlueRope,
    /// `engine::nemo_embed_bf16`.
    GlueEmbed,
}

impl Site {
    pub const ALL: [Site; 7] =
        [Site::AttnF16, Site::AttnFp8, Site::AttnFp8Quant, Site::AttnMasked, Site::AttnFp8Masked, Site::GlueRope, Site::GlueEmbed];

    pub fn name(self) -> &'static str {
        match self {
            Site::AttnF16 => "nemo_attn_f16",
            Site::AttnFp8 => "nemo_attn_fp8",
            Site::AttnFp8Quant => "nemo_attn_fp8_quant",
            Site::AttnMasked => "nemo_attn_masked",
            Site::AttnFp8Masked => "nemo_attn_fp8_masked",
            Site::GlueRope => "nemo_glue_rope",
            Site::GlueEmbed => "nemo_glue_embed",
        }
    }

    pub fn from_name(s: &str) -> Option<Site> {
        Site::ALL.into_iter().find(|x| x.name() == s || x.name().trim_start_matches("nemo_") == s)
    }

    /// Env override variable: `GROUT_NEMO_TILE_ATTN_F16` etc.
    pub fn env_var(self) -> String {
        format!("GROUT_NEMO_TILE_{}", self.name().trim_start_matches("nemo_").to_uppercase())
    }

    /// `_SOURCE_HASH` of the cuTile module holding the site's kernel(s):
    /// a record tuned against other kernel source is refused.
    pub fn source_hash(self) -> &'static str {
        match self {
            Site::AttnF16 => crate::kernels::_SOURCE_HASH,
            Site::AttnFp8 | Site::AttnFp8Quant | Site::AttnFp8Masked => super::fmha_fp8::nemo_fmha_fp8_kernels::_SOURCE_HASH,
            Site::AttnMasked => super::fmha_masked::nemo_fmha_masked_kernels::_SOURCE_HASH,
            Site::GlueRope => super::rope::nemo_rope_kernels::_SOURCE_HASH,
            Site::GlueEmbed => super::engine::nemo_engine_kernels::_SOURCE_HASH,
        }
    }

    /// Built-in parameters at `t` tokens (the tuned winners; see TODO.md).
    pub fn builtin(self, t: usize) -> Params {
        let _ = t;
        let p: &[(&str, i64)] = match self {
            Site::AttnF16 => &[("bm", 64), ("bn", 64), ("lat", 2), ("occ", 2)],
            Site::AttnFp8 => &[("bm", 64), ("bn", 64), ("lat", 2), ("occ", 2)],
            // 64 / 64 before the T2 sweep: 128 / 128 is 30-33% faster (8K-128K), bit-identical.
            Site::AttnFp8Quant => &[("qbt", 128), ("kvbt", 128)],
            Site::AttnMasked => &[("lat", 2), ("occ", 2)],
            Site::AttnFp8Masked => &[("lat", 2), ("occ", 2)],
            Site::GlueRope => &[("br", 16)],
            Site::GlueEmbed => &[("bc", 1024)],
        };
        Params(p.iter().map(|&(k, v)| (k.to_string(), v)).collect())
    }

    /// Whether `p` is a legal launch for the site (see the module invariants).
    pub fn valid(self, p: &Params) -> bool {
        let g = |k: &str| p.0.get(k).copied().unwrap_or(-1);
        let pow2 = |v: i64| v > 0 && (v as u64).is_power_of_two();
        match self {
            Site::AttnF16 | Site::AttnFp8 => {
                pow2(g("bm")) && g("bm") >= 16 && g("bm") <= 64 && g("bn") == 64 && (1..=4).contains(&g("lat")) && (0..=4).contains(&g("occ"))
            }
            Site::AttnFp8Quant => [g("qbt"), g("kvbt")].iter().all(|&v| pow2(v) && (32..=256).contains(&v)),
            Site::AttnMasked | Site::AttnFp8Masked => (1..=4).contains(&g("lat")) && (0..=4).contains(&g("occ")),
            Site::GlueRope => pow2(g("br")) && (1..=128).contains(&g("br")),
            Site::GlueEmbed => pow2(g("bc")) && (64..=4096).contains(&g("bc")),
        }
    }
}

/// Named integer parameters of one launch.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Params(pub BTreeMap<String, i64>);

impl Params {
    pub fn get(&self, k: &str) -> usize {
        self.0.get(k).copied().unwrap_or_else(|| panic!("tuned: missing param {k}")) as usize
    }

    /// `k=v,k=v` (sorted keys).
    pub fn spec(&self) -> String {
        self.0.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(",")
    }

    /// Parses `k=v,k=v`; None on a malformed item.
    pub fn parse(s: &str) -> Option<Params> {
        let mut m = BTreeMap::new();
        for item in s.split(',').map(str::trim).filter(|x| !x.is_empty()) {
            let (k, v) = item.split_once('=')?;
            m.insert(k.trim().to_string(), v.trim().parse().ok()?);
        }
        Some(Params(m))
    }

    fn overlay(&mut self, o: &BTreeMap<String, i64>) {
        for (k, v) in o {
            if self.0.contains_key(k) {
                self.0.insert(k.clone(), *v);
            }
        }
    }
}

/// Attention tile of the f16 / FP8 (unmasked) kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnTile {
    pub bm: usize,
    pub bn: usize,
    pub lat: usize,
    /// `CompileOptions::occupancy`; 0 = no option (the entry's hint).
    pub occ: usize,
}

struct Table {
    /// site -> [(bucket tokens, params)], sorted by bucket.
    by_site: HashMap<Site, Vec<(usize, BTreeMap<String, i64>)>>,
    env: HashMap<Site, BTreeMap<String, i64>>,
}

fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(load)
}

/// The record directory (see the module doc).
pub fn record_dir() -> PathBuf {
    if let Ok(d) = std::env::var("GROUT_TUNING_RECORD_DIR") {
        return PathBuf::from(d);
    }
    let local = Path::new("benchmarks/tuning");
    if local.is_dir() {
        return local.to_path_buf();
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks/tuning")
}

fn log_on() -> bool {
    std::env::var("GROUT_NEMO_TUNED_LOG").as_deref() == Ok("1")
}

fn load() -> Table {
    let mut env = HashMap::new();
    for s in Site::ALL {
        if let Ok(v) = std::env::var(s.env_var()) {
            match Params::parse(&v) {
                Some(p) => {
                    env.insert(s, p.0);
                }
                None => eprintln!("nemo tuned: ignoring malformed {}={v}", s.env_var()),
            }
        }
    }
    let mut by_site = HashMap::new();
    if std::env::var("GROUT_NEMO_TUNED").as_deref() == Ok("0") {
        return Table { by_site, env };
    }
    let arch = crate::model::device_arch(0);
    let dir = record_dir().join(&arch);
    let tileiras = cutile::cutile_compiler::cuda_tile_runtime_utils::tileiras_fingerprint().to_string();
    for s in Site::ALL {
        let path = dir.join(format!("{}.json", s.name()));
        if !path.is_file() {
            continue;
        }
        match load_record(s, &path, &arch, &tileiras) {
            Ok(v) => {
                if log_on() {
                    let b: Vec<String> = v.iter().map(|(t, p)| format!("t>={t}: {}", Params(p.clone()).spec())).collect();
                    eprintln!("nemo tuned: {} <- {} [{}]", s.name(), path.display(), b.join("; "));
                }
                by_site.insert(s, v);
            }
            Err(e) => eprintln!("nemo tuned: record {} refused ({e}); using built-in defaults", path.display()),
        }
    }
    Table { by_site, env }
}

fn load_record(s: Site, path: &Path, arch: &str, tileiras: &str) -> Result<Vec<(usize, BTreeMap<String, i64>)>, String> {
    let ws = cutile::tune::Workspace {
        kernel: s.name().to_string(),
        source_hash: s.source_hash().to_string(),
        arch: arch.to_string(),
        tileiras_fingerprint: tileiras.to_string(),
        space_hash: None,
    };
    let (record, warnings) = cutile::tune::Record::load_verified(path, &ws, |_| Ok(None)).map_err(|e| format!("{e:?}"))?;
    // As `model::TunedDefaults`: refuse across cutile crate versions too.
    let current = cutile::tune::Record::new(&ws).cutile_version;
    if record.cutile_version != current {
        return Err(format!("cutile {} vs linked {current}", record.cutile_version));
    }
    for w in warnings.iter().filter(|w| log_on() || !w.contains("l2 key")) {
        eprintln!("nemo tuned: {}: {w}", path.display());
    }
    let mut out = Vec::new();
    for e in &record.entries {
        let t: usize = e.bucket.strip_prefix("t=").and_then(|v| v.parse().ok()).ok_or_else(|| format!("bucket {:?}", e.bucket))?;
        let mut p = BTreeMap::new();
        for (k, v) in &e.config.params {
            if let cutile::tune::ParamValue::Int(v) = v {
                p.insert(k.clone(), *v);
            }
        }
        // A record entry must be a complete, legal launch.
        let mut full = s.builtin(t);
        full.overlay(&p);
        if !s.valid(&full) || full.0.len() != s.builtin(t).0.len() {
            return Err(format!("bucket {} has an invalid config {}", e.bucket, full.spec()));
        }
        out.push((t, p));
    }
    out.sort_by_key(|(t, _)| *t);
    Ok(out)
}

/// The parameters of `site` at `t` tokens (env > record > built-in).
pub fn params(site: Site, t: usize) -> Params {
    let tb = table();
    let mut p = site.builtin(t);
    if let Some(v) = tb.by_site.get(&site) {
        if let Some((_, rec)) = v.iter().rev().find(|(b, _)| *b <= t).or_else(|| v.first()) {
            p.overlay(rec);
        }
    }
    if let Some(e) = tb.env.get(&site) {
        let mut q = p.clone();
        q.overlay(e);
        if site.valid(&q) {
            p = q;
        } else {
            static WARNED: OnceLock<()> = OnceLock::new();
            WARNED.get_or_init(|| eprintln!("nemo tuned: {} gives an invalid {} launch; ignored", site.env_var(), site.name()));
        }
    }
    p
}

fn attn(site: Site, t: usize) -> AttnTile {
    let p = params(site, t);
    AttnTile { bm: p.get("bm"), bn: p.get("bn"), lat: p.get("lat"), occ: p.get("occ") }
}

/// f16 non-causal attention tile at `t` keys / queries.
pub fn attn_f16(t: usize) -> AttnTile {
    attn(Site::AttnF16, t)
}

/// FP8 attention tile at `t` tokens.
pub fn attn_fp8(t: usize) -> AttnTile {
    attn(Site::AttnFp8, t)
}

/// FP8 quantizer token blocks (Q, K/V) at `t` tokens.
pub fn fp8_quant_blocks(t: usize) -> (usize, usize) {
    let p = params(Site::AttnFp8Quant, t);
    (p.get("qbt"), p.get("kvbt"))
}

/// (latency, occupancy) of the block-masked f16 (`fp8 = false`) or FP8 kernel.
pub fn masked_lat_occ(fp8: bool, t: usize) -> (usize, usize) {
    let p = params(if fp8 { Site::AttnFp8Masked } else { Site::AttnMasked }, t);
    (p.get("lat"), p.get("occ"))
}

/// `qkv_rope_pack` row tile at `rows` rows.
pub fn rope_br(rows: usize) -> usize {
    params(Site::GlueRope, rows).get("br")
}

/// Embedding gather column tile.
pub fn embed_bc(t: usize) -> usize {
    params(Site::GlueEmbed, t).get("bc")
}

/// `o` with an occupancy option (`occ` 0 = none: the entry's own hint).
pub fn with_occ(o: cutile::tile_kernel::CompileOptions, occ: usize) -> cutile::tile_kernel::CompileOptions {
    if occ > 0 { o.occupancy(occ as i32) } else { o }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_are_valid_and_parse_roundtrips() {
        for s in Site::ALL {
            for t in [1, 128, 2048, 8192, 131072] {
                assert!(s.valid(&s.builtin(t)), "{s:?} t={t}");
            }
            let p = s.builtin(1024);
            assert_eq!(Params::parse(&p.spec()), Some(p));
            assert_eq!(Site::from_name(s.name()), Some(s));
        }
        assert!(!Site::AttnF16.valid(&Params::parse("bm=64,bn=32,lat=2,occ=2").unwrap()));
        assert!(!Site::AttnF16.valid(&Params::parse("bm=128,bn=64,lat=2,occ=2").unwrap()));
        assert!(Params::parse("bm=x").is_none());
    }

    #[test]
    fn records_are_provenance_checked_and_validated() {
        use cutile::tune::{Config, ParamValue, Record, RecordEntry, Workspace};
        let dir = std::env::temp_dir().join(format!("nemo_tuned_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let s = Site::AttnFp8;
        let ws = |hash: &str| Workspace { kernel: s.name().into(), source_hash: hash.into(), arch: "sm_test".into(), tileiras_fingerprint: "x".into(), space_hash: None };
        let entry = |b: &str, lat: i64, bn: i64| RecordEntry {
            bucket: b.into(),
            config: Config::new([("bm", 64), ("bn", bn), ("lat", lat), ("occ", 2)].map(|(k, v)| (k.to_string(), ParamValue::Int(v)))),
            median_ms: 1.0,
            samples: 1,
            l2_key: None,
        };
        let save = |name: &str, hash: &str, entries: Vec<RecordEntry>| {
            let mut r = Record::new(&ws(hash));
            r.entries = entries;
            let p = dir.join(name);
            r.save(&p).unwrap();
            p
        };
        let good = save("good.json", s.source_hash(), vec![entry("t=32768", 1, 64), entry("t=8192", 3, 64)]);
        let v = load_record(s, &good, "sm_test", "x").unwrap();
        assert_eq!(v.iter().map(|x| (x.0, x.1["lat"])).collect::<Vec<_>>(), vec![(8192, 3), (32768, 1)]);
        let stale = save("stale.json", "other-source", vec![entry("t=8192", 1, 64)]);
        assert!(load_record(s, &stale, "sm_test", "x").is_err());
        assert!(load_record(s, &good, "sm_other", "x").is_err());
        let bad = save("bad.json", s.source_hash(), vec![entry("t=8192", 1, 128)]);
        assert!(load_record(s, &bad, "sm_test", "x").unwrap_err().contains("invalid config"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
