//! Device memory plan of the server: what everything costs, and the context / prefill chunk / KV format / optional
//! parts that fit next to it. Pure arithmetic on byte counts, so it is tested without a GPU. Owner: BACKEND.
//!
//! `free` is what CUDA reports (`cuMemGetInfo`), never the marketed size: the desktop and the CUDA context are already
//! taken off. The plan runs twice: before the weights are read (a request that cannot fit fails at once) and again on
//! the memory that is really left after them.
//!
//! What gives way, in this order ([`plan`]): the prefill chunk (speed only: at most ~14%), then an optional
//! drafter. Never the requested context, never the KV format (NVFP4 unless `--kv-dtype f16`: see
//! [`super::engine::KV_DEFAULT`]), and never anything the user asked for by name. An automatic context is the largest that
//! fits with [`AUTO_CHUNK`] rows in that format.

use super::attn::AttnScratch;
use super::config::*;
use super::engine::{CHUNKS, KV_DEFAULT, LOGIT_ROWS, Policy, activation_bytes, user_kv_format};
use super::dflash::ring_for;
use super::kv::{KvConfig, LayerKind};
use crate::qwen4::nbytes;
use anyhow::{Context as _, Result, anyhow, ensure};

const MIB: f64 = (1 << 20) as f64;
/// Largest chunk an automatic context leaves room for.
pub const AUTO_CHUNK: usize = 2048;
/// An optional drafter is dropped before an automatic context gets shorter than this.
pub const AUTO_MIN: usize = 32 * 1024;

/// The image encoder's share (loaded with the first image).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionBytes {
    pub resident: usize,
    /// While encoding the largest image, its output rows included.
    pub peak: usize,
}

/// The speculative drafter's share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrafterBytes {
    /// Weights, context rings, buffers.
    pub fixed: usize,
    /// Of one row of its context ring, which is as long as `dflash::ring_for` the target's.
    pub ring_row: usize,
    /// Residual taps the engine keeps for it, each `[chunk, HIDDEN]` f32.
    pub taps: usize,
    /// Asked for by name: never dropped.
    pub required: bool,
}

#[derive(Clone, Debug)]
pub struct Needs {
    /// Device bytes free now.
    pub free: usize,
    /// Weights still to be loaded (0 once they are).
    pub weights: usize,
    /// `None`: as long as fits.
    pub max_seq: Option<usize>,
    /// `None`: the largest of [`CHUNKS`] that fits.
    pub chunk: Option<usize>,
    /// A `KvConfig::with_format` string; `None`: [`KV_DEFAULT`].
    pub kv: Option<String>,
    /// W4A4 prefill: more activations.
    pub w4a4: bool,
    pub snapshots: usize,
    /// cuBLAS workspaces, kernel modules, CUDA graphs.
    pub runtime: usize,
    /// Left alone: the desktop's ups and downs.
    pub spare: usize,
    pub vision: Option<VisionBytes>,
    pub drafter: Option<DrafterBytes>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub max_seq: usize,
    pub chunk: usize,
    pub kv: String,
    /// Whether the drafter of the request is loaded.
    pub drafter: bool,
    pub free: usize,
    /// What the bytes are for, in the order of the log line.
    pub items: Vec<(&'static str, usize)>,
    /// What was given up, and why.
    pub changes: Vec<String>,
}

impl Plan {
    pub fn total(&self) -> usize {
        total(&self.items)
    }

    pub fn item(&self, name: &str) -> usize {
        self.items.iter().filter(|i| i.0 == name).map(|i| i.1).sum()
    }

    /// One log line.
    pub fn line(&self) -> String {
        let changes = if self.changes.is_empty() { String::new() } else { format!("; {}", self.changes.join("; ")) };
        format!(
            "context {}, {} global KV, prefill chunk {}; {}{changes}",
            self.max_seq,
            self.kv,
            self.chunk,
            sum_text(&self.items, self.free)
        )
    }
}

fn total(items: &[(&'static str, usize)]) -> usize {
    items.iter().map(|i| i.1).sum()
}

fn mib(b: usize) -> String {
    format!("{:.0}", b as f64 / MIB)
}

fn sum_text(items: &[(&'static str, usize)], free: usize) -> String {
    let parts: Vec<String> = items.iter().filter(|i| i.1 > 0).map(|i| format!("{} {}", i.0, mib(i.1))).collect();
    format!("MiB: {} = {} of {} free", parts.join(" + "), mib(total(items)), mib(free))
}

/// Device bytes of the text model's weights (all NVFP4: 4 bits and a scale byte per 16 values; f32 norms).
pub fn weight_bytes() -> usize {
    weight_bytes_with(None)
}

/// [`weight_bytes`] with trellis MLPs of `trellis` bytes in all instead ([`super::trellis::TrellisInfo::bytes`]).
pub fn weight_bytes_with(trellis: Option<usize>) -> usize {
    let w = |n: usize, k: usize| n * (k / 2 + k / 16);
    trellis.unwrap_or(LAYERS * (w(2 * INTER, HIDDEN) + w(HIDDEN, INTER)))
        + LAYERS * (w(QKVG_ROWS, HIDDEN) + w(HIDDEN, Q_WIDTH))
        + 2 * w(VOCAB, HIDDEN)
        + (4 * LAYERS + 1) * HIDDEN * 4
}

/// Device bytes of one prefix snapshot (the local rings' live rows), at most.
pub fn snapshot_bytes() -> usize {
    let c = KvConfig::glimmer(WINDOW, 1);
    c.kinds.iter().filter(|&&k| k == LayerKind::Local).count() * (c.window - 1) * KV_WIDTH * 2 * 2
}

fn items(n: &Needs, max_seq: usize, chunk: usize, kv: &str, drafter: bool) -> Result<Vec<(&'static str, usize)>> {
    let chunk = chunk.min(max_seq);
    let c = KvConfig::glimmer(max_seq, chunk).with_format(kv)?;
    let global = c.bytes_per_token() * c.global_rows();
    let d = n.drafter.filter(|_| drafter).map_or(0, |d| {
        d.fixed + d.ring_row * ring_for(c.ring_rows()) + d.taps * nbytes::<f32>(chunk.next_multiple_of(64) * HIDDEN)
    });
    Ok(vec![
        ("weights", n.weights),
        ("global KV", global),
        ("local rings", c.bytes() - global),
        ("activations", activation_bytes(chunk, n.w4a4) + AttnScratch::bytes(chunk)),
        ("snapshots", n.snapshots),
        ("drafter", d),
        ("image encoder", n.vision.map_or(0, |v| v.resident + v.peak)),
        ("runtime", n.runtime),
        ("spare", n.spare),
    ])
}

/// Largest multiple of 1024 tokens that fits (0: none).
fn longest(n: &Needs, chunk: usize, kv: &str, drafter: bool) -> Result<usize> {
    let (mut lo, mut hi) = (0, MAX_POSITIONS / 1024);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if total(&items(n, mid * 1024, chunk, kv, drafter)?) <= n.free { lo = mid } else { hi = mid - 1 }
    }
    Ok(lo * 1024)
}

pub fn plan(n: &Needs) -> Result<Plan> {
    if let Some(m) = n.max_seq {
        ensure!(m >= 1 && m <= MAX_POSITIONS, "a context of {m} tokens (the model has {MAX_POSITIONS} positions)");
    }
    ensure!(n.chunk != Some(0), "a prefill chunk of 0 tokens");
    let mut changes = Vec::new();
    // Step blocks share the buffers.
    if n.chunk.is_some_and(|c| c < LOGIT_ROWS) {
        changes.push(format!("chunk raised to the minimum, {LOGIT_ROWS}"));
    }
    let chunks: Vec<usize> = n.chunk.map_or(CHUNKS.to_vec(), |c| vec![c.max(LOGIT_ROWS)]);
    let kv = n.kv.as_deref().unwrap_or(KV_DEFAULT);
    let drafters: &[bool] = match n.drafter {
        None => &[false],
        Some(d) if d.required => &[true],
        Some(_) => &[true, false],
    };
    let least_chunk = chunks[chunks.len() - 1];
    for &d in drafters {
        if !d && n.drafter.is_some() {
            changes.push("drafter off: it does not fit next to the context".to_string());
        }
        let max_seq = match n.max_seq {
            Some(m) => m,
            None => {
                let m = longest(n, n.chunk.unwrap_or(AUTO_CHUNK), kv, d)?;
                if m == 0 || (d && drafters.len() > 1 && m < AUTO_MIN) {
                    continue;
                }
                m
            }
        };
        for (ci, &c) in chunks.iter().enumerate() {
            let it = items(n, max_seq, c, kv, d)?;
            if total(&it) > n.free {
                continue;
            }
            if ci > 0 && chunks[ci - 1].min(max_seq) > c {
                let short = total(&items(n, max_seq, chunks[ci - 1], kv, d)?) - n.free;
                changes.push(format!("chunk {} is {} MiB short", chunks[ci - 1], mib(short)));
            }
            return Ok(Plan { max_seq, chunk: c.min(max_seq), kv: kv.into(), drafter: d, free: n.free, items: it, changes });
        }
    }
    Err(refusal(n, least_chunk, kv, *drafters.last().unwrap())?)
}

/// Why nothing fits, and what would.
fn refusal(n: &Needs, chunk: usize, kv: &str, drafter: bool) -> Result<anyhow::Error> {
    let it = items(n, n.max_seq.unwrap_or(1024), chunk, kv, drafter)?;
    let mut tips = Vec::new();
    let best = longest(n, chunk, kv, drafter)?;
    if n.max_seq.is_some() && best > 0 {
        tips.push(format!("--max-seq-len {best}"));
    }
    if !kv.starts_with("nvfp4") {
        tips.push("--kv-dtype nvfp4".into());
    }
    if n.chunk.is_some_and(|c| c > CHUNKS[CHUNKS.len() - 1]) {
        tips.push("a smaller --prefill-chunk".into());
    }
    if n.vision.is_some() {
        tips.push("no --image".into());
    }
    if drafter {
        tips.push("--no-mtp".into());
    }
    if n.snapshots > 0 {
        tips.push("GROUT_GLIMMER_SNAPSHOT_MIB=0".into());
    }
    tips.push("closing other programs that use the GPU".into());
    let what = n.max_seq.map_or("no context fits".to_string(), |m| format!("a context of {m} tokens does not fit"));
    Ok(anyhow!(
        "{what} in device memory, {} MiB short with {kv} KV and chunk {chunk} ({}); try {}",
        mib(total(&it).saturating_sub(n.free)),
        sum_text(&it, n.free),
        tips.join(", or ")
    ))
}

/// A size in MiB from the environment; `None` when it is not set.
pub fn env_mib(name: &str) -> Result<Option<usize>> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(None),
        v => {
            let v = v.with_context(|| name.to_string())?;
            parse_mib(&v).with_context(|| format!("{name}={v:?}: expected whole MiB")).map(Some)
        }
    }
}

fn parse_mib(v: &str) -> Result<usize> {
    let n: usize = v.trim().parse()?;
    ensure!(n <= 1 << 20, "too large");
    Ok(n)
}

/// Parses `--kv-dtype` (`auto` and nothing are the same; `nvfp4` is the default format, see [`user_kv_format`]).
pub fn kv_choice(s: Option<&str>, p: &Policy) -> Result<Option<String>> {
    Ok(s.map(|s| user_kv_format(s, p)).transpose()?.filter(|f| f != "auto"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const M: usize = 1 << 20;

    fn needs(free_mib: usize) -> Needs {
        Needs {
            free: free_mib * M,
            weights: 0,
            max_seq: Some(128 * 1024),
            chunk: None,
            kv: None,
            w4a4: false,
            snapshots: 320 * M,
            runtime: 512 * M,
            spare: 512 * M,
            vision: None,
            drafter: None,
        }
    }

    fn cost(n: &Needs, seq: usize, chunk: usize, kv: &str, drafter: bool) -> usize {
        total(&items(n, seq, chunk, kv, drafter).unwrap())
    }

    #[test]
    fn known_sizes() {
        let p = plan(&needs(20000)).unwrap();
        assert_eq!((p.max_seq, p.chunk, p.kv.as_str(), p.changes.len()), (131072, 8192, KV_DEFAULT, 0));
        // 3744 bytes per token, f16 13 KiB; 39 rings of 10240 rows, 1 KiB each, and dummy tensors.
        assert_eq!(p.item("global KV"), 468 * M);
        let f16 = plan(&Needs { kv: Some("f16".into()), ..needs(20000) }).unwrap();
        assert_eq!((f16.kv.as_str(), f16.item("global KV")), ("f16", 1664 * M));
        assert!(f16.item("local rings") / M == 390 && p.item("local rings") / M == 390);
        assert_eq!(p.total(), p.items.iter().map(|i| i.1).sum::<usize>());
        assert_eq!(snapshot_bytes(), 39 * 2047 * 1024);
        // 4.5 bits per weight.
        assert_eq!(weight_bytes() / M, 14947);
        // Trellis MLPs at 3.75, 3.25 and 2.75 bits per weight, in 1/100 GiB (rounded down).
        let mlps = |b: usize| LAYERS * 3 * HIDDEN * (INTER / 128) * b;
        assert_eq!([60, 52, 44].map(|b| weight_bytes_with(Some(mlps(b))) * 100 / (1 << 30)), [1278, 1157, 1037]);
        assert!(p.line().contains("of 20000 free"), "{}", p.line());
    }

    /// The plan never exceeds what is free, and gives things up in the documented order as memory shrinks.
    #[test]
    fn order_of_concessions() {
        let full = Needs {
            drafter: Some(DrafterBytes { fixed: 2000 * M, ring_row: 20480, taps: 5, required: false }),
            vision: Some(VisionBytes { resident: 1654 * M, peak: 900 * M }),
            ..needs(0)
        };
        // Less is worse: (no drafter, smaller chunk). The format never changes.
        let rank = |p: &Plan| (!p.drafter, CHUNKS.iter().position(|&c| c == p.chunk).unwrap());
        for kv in [None, Some("f16".to_string())] {
            let full = Needs { kv: kv.clone(), ..full.clone() };
            let mut seen: Vec<(bool, usize)> = Vec::new();
            let mut failed = false;
            for free in (1000..20000).rev().step_by(16) {
                match plan(&Needs { free: free * M, ..full.clone() }) {
                    Ok(p) => {
                        assert!(!failed, "fits again with less memory");
                        assert!(p.total() <= p.free && p.max_seq == 131072 && p.kv == kv.as_deref().unwrap_or(KV_DEFAULT));
                        assert_eq!(p.changes.is_empty(), rank(&p) == (false, 0), "{:?}", p.changes);
                        if seen.last() != Some(&rank(&p)) {
                            assert!(seen.last().is_none_or(|l| *l < rank(&p)), "{seen:?} then {:?}", rank(&p));
                            seen.push(rank(&p));
                        }
                    }
                    Err(_) => failed = true,
                }
            }
            assert!(failed && seen.contains(&(false, 3)) && seen.last() == Some(&(true, 3)), "{seen:?}");
        }
    }

    #[test]
    fn explicit_choices_are_kept_or_refused() {
        let n = needs(0);
        // Just enough for chunk 1024 in the default format, not for what was asked.
        let free = cost(&n, 131072, 1024, KV_DEFAULT, false);
        let ok = plan(&Needs { free, ..n.clone() }).unwrap();
        assert_eq!((ok.kv.as_str(), ok.chunk), (KV_DEFAULT, 1024));
        for bad in [
            Needs { kv: Some("f16".into()), ..n.clone() },
            Needs { chunk: Some(4096), ..n.clone() },
            Needs { max_seq: Some(140 * 1024), ..n.clone() },
            Needs { drafter: Some(DrafterBytes { fixed: 1, ring_row: 20480, taps: 0, required: true }), ..n.clone() },
            Needs { w4a4: true, ..n.clone() },
        ] {
            let e = plan(&Needs { free, ..bad }).unwrap_err().to_string();
            assert!(e.contains("does not fit") && e.contains("MiB short") && e.contains("try "), "{e}");
        }
        // f16 is refused with a way out, never replaced.
        let e = plan(&Needs { free, kv: Some("f16".into()), ..n.clone() }).unwrap_err().to_string();
        assert!(e.contains("with f16 KV") && e.contains("--kv-dtype nvfp4"), "{e}");
        // The suggested context does fit.
        let e = plan(&Needs { free, max_seq: Some(1 << 20), ..n.clone() }).unwrap_err().to_string();
        let tip: usize = e.split("--max-seq-len ").nth(1).unwrap().split(',').next().unwrap().parse().unwrap();
        assert_eq!(tip, 131072);
        assert!(plan(&Needs { max_seq: Some((1 << 20) + 1), ..needs(30000) }).is_err());
        assert!(plan(&Needs { free: 100 * M, max_seq: None, ..n }).unwrap_err().to_string().contains("no context fits"));
    }

    #[test]
    fn automatic_context() {
        let n = Needs { max_seq: None, ..needs(5000) };
        let p = plan(&n).unwrap();
        assert_eq!((p.kv.as_str(), p.chunk, p.max_seq % 1024), (KV_DEFAULT, AUTO_CHUNK, 0));
        assert!(p.total() <= p.free && cost(&n, p.max_seq + 1024, AUTO_CHUNK, KV_DEFAULT, false) > n.free);
        let f = plan(&Needs { kv: Some("f16".into()), ..n.clone() }).unwrap();
        assert!(p.max_seq > 3 * f.max_seq && f.kv == "f16");
        // The model's limit: what is left goes to the chunk.
        let big = plan(&Needs { free: 25000 * M, ..n.clone() }).unwrap();
        assert_eq!((big.max_seq, big.chunk), (MAX_POSITIONS, 8192));
        // A drafter that would leave next to no context goes.
        let d = Some(DrafterBytes { fixed: 2000 * M, ring_row: 20480, taps: 5, required: false });
        let tight = cost(&Needs { drafter: d, ..n.clone() }, AUTO_MIN - 1024, AUTO_CHUNK, KV_DEFAULT, true);
        let t = plan(&Needs { free: tight, drafter: d, ..n }).unwrap();
        assert!(!t.drafter && t.max_seq > AUTO_MIN && t.changes[0].contains("drafter off"));
    }

    #[test]
    fn short_contexts_and_flags() {
        let p = plan(&Needs { max_seq: Some(100), ..needs(20000) }).unwrap();
        assert_eq!((p.max_seq, p.chunk), (100, 100));
        for c in [1, 15, 16] {
            let p = plan(&Needs { chunk: Some(c), ..needs(20000) }).unwrap();
            assert_eq!((p.chunk, p.changes.len()), (16, (c < 16) as usize));
        }
        assert!(parse_mib("12G").is_err() && parse_mib("-1").is_err() && parse_mib("99999999999").is_err());
        assert_eq!(parse_mib(" 700 ").unwrap(), 700);
        assert_eq!(kv_choice(Some(" Auto "), &Policy::reference()).unwrap(), None);
        assert_eq!(kv_choice(Some("F16"), &Policy::reference()).unwrap().as_deref(), Some("f16"));
        assert!(kv_choice(Some("int8"), &Policy::reference()).is_err());
        assert_eq!(kv_choice(Some("nvfp4"), &Policy::reference()).unwrap().as_deref(), Some(KV_DEFAULT));
    }
}
