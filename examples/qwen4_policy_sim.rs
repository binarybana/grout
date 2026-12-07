//! Offline replay of the MTP draft policy (`src/qwen4/draft_policy.rs`)
//! over per-position traces, no GPU:
//!
//! ```text
//! GROUT_QWEN4_SPEC_TRACE=1 GROUT_QWEN4_SPEC_STEP1=1 GROUT_QWEN4_SPEC_K=3 \
//!     target/release/examples/qwen4_spec -n 256 --no-gap 2> trace.log
//! target/release/examples/qwen4_policy_sim trace.log [more.log ..]
//! ```
//! `GROUT_QWEN4_SPEC_STEP1=1` commits one token per round, so a k = 3 trace
//! holds, for every position p, the accepted run `n(p)` (0..=3) of a round
//! anchored there and the confidences of its three drafts. Greedy rounds
//! are then replayed exactly: a round at p drafting `kd` and verifying `kv`
//! accepts `min(n(p), kv)` and moves to `p + accepted + 1`. Round costs
//! come from a measured cost structure (`--truth`), which the policy
//! observes as its round times. Prints tokens per second per sequence
//! class (geomean): fixed k = 1..=3 and the policy.

use anyhow::{Context, Result};
use clap::Parser;
use grout::qwen4::draft_policy::{DraftPolicy, MAX_K};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    /// Trace logs (`spec-round` lines; `qwen4_spec` / `qwen4_bench` output).
    logs: Vec<PathBuf>,
    /// True round costs (ms): plain round, MTP flush, draft step, verify
    /// rows 1..=3, launch gap per chained decision (default: measured at d0,
    /// 2026-12-06).
    #[arg(long, value_delimiter = ',', default_value = "3.27,0.12,0.18,0.54,0.84,0.55,0.015")]
    truth: Vec<f64>,
    /// Per-round trace of the policy for sequences matching this label.
    #[arg(long)]
    trace: Option<String>,
}

struct Seq {
    label: String,
    n: Vec<usize>,
    conf: Vec<[f32; MAX_K]>,
}

/// `spec-round P k K n N MS ms lag L conf c1,c2,c3 ...` lines, split into
/// sequences at the per-prompt result lines (`[ i class]`, `| class tg..`).
fn parse(path: &PathBuf) -> Result<Vec<Seq>> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    let mut out = Vec::new();
    let mut cur: Vec<(usize, usize, [f32; MAX_K])> = Vec::new();
    for line in text.lines() {
        if let Some(i) = line.find("spec-round ") {
            let w: Vec<&str> = line[i..].split_whitespace().collect();
            let (p, k, n) = (w[1].parse::<usize>()?, w[3].parse::<usize>()?, w[5].parse::<usize>()?);
            let ci = w.iter().position(|&x| x == "conf").context("no conf")?;
            let cs: Vec<f32> =
                w.get(ci + 1).map_or(Vec::new(), |s| s.split(',').filter_map(|x| x.parse().ok()).collect());
            if k == MAX_K && cs.len() == MAX_K {
                cur.push((p, n, [cs[0], cs[1], cs[2]]));
            }
            continue;
        }
        let label = if let Some(r) = line.strip_prefix('[') {
            r.split(']').next().map(|s| s.split_whitespace().rev().collect::<Vec<_>>().join(""))
        } else if let Some(r) = line.strip_prefix("| ") {
            let w: Vec<&str> = r.split_whitespace().collect();
            (w.len() > 3 && w[1].starts_with("tg")).then(|| format!("{}@{}", w[0], w[3].trim_start_matches('d')))
        } else {
            None
        };
        if let Some(label) = label.filter(|_| !cur.is_empty()) {
            cur.sort_by_key(|r| r.0);
            out.push(Seq { label, n: cur.iter().map(|r| r.1).collect(), conf: cur.iter().map(|r| r.2).collect() });
            cur.clear();
        }
    }
    Ok(out)
}

/// The "true" cost (ms) of a round drafting `kd` and verifying `kv`
/// drafts: plain round `c0`, MTP flush + first head `f`, a draft step `ds`,
/// verify rows `vr[j]`, and a host launch gap `gap` per policy decision
/// that keeps the GPU waiting (each extra draft step and the verify launch
/// of a chained round).
struct Truth {
    c0: f64,
    f: f64,
    ds: f64,
    vr: [f64; MAX_K + 1],
    gap: f64,
}

impl Truth {
    fn ms(&self, kd: usize, kv: usize, chained: bool) -> f64 {
        if kd == 0 {
            return self.c0;
        }
        let gaps = if chained { kd as f64 * self.gap } else { 0.0 };
        self.c0 + self.f + (kd - 1) as f64 * self.ds + self.vr[1..=kv].iter().sum::<f64>() + gaps
    }
}

/// Tokens per second of one sequence: `fixed` = Some(k) or the policy.
fn replay(s: &Seq, fixed: Option<usize>, truth: &Truth, trace: bool) -> f64 {
    let mut pol = DraftPolicy::default();
    let times: [Option<f64>; MAX_K + 1] = std::array::from_fn(|k| Some(truth.ms(k, k, false) * 1e-3));
    pol.calibrate(&times);
    pol.new_request();
    let (mut p, mut tok, mut secs) = (0usize, 0usize, 0.0f64);
    while p < s.n.len() {
        let (kd, kv) = match fixed {
            Some(k) => (k, k),
            None => {
                let max = pol.next_k(p).k;
                let (mut kd, mut kv) = (0, 0);
                while kd < max {
                    kd += 1;
                    if !pol.keep(kd, s.conf[p][kd - 1]) {
                        break;
                    }
                    kv = kd;
                    if !pol.more(kd) {
                        break;
                    }
                }
                (kd, kv)
            }
        };
        let a = s.n[p].min(kv);
        let c = truth.ms(kd, kv, fixed.is_none()) * 1e-3;
        if trace {
            println!("  p {p:4} kd {kd} kv {kv} n {} acc {a} conf {:?} | {}", s.n[p], s.conf[p], pol.table());
        }
        pol.observe(kd, kv, a, Some(c));
        tok += a + 1;
        secs += c;
        p += a + 1;
    }
    tok as f64 / secs
}

fn main() -> Result<()> {
    let args = Args::parse();
    let t = &args.truth;
    anyhow::ensure!(t.len() == 7, "--truth takes 7 numbers");
    let truth = Truth { c0: t[0], f: t[1], ds: t[2], vr: [0.0, t[3], t[4], t[5]], gap: t[6] };
    let mut seqs = Vec::new();
    for l in &args.logs {
        seqs.extend(parse(l)?);
    }
    let mut groups: BTreeMap<String, Vec<&Seq>> = BTreeMap::new();
    for s in &seqs {
        let g = if s.label.contains('@') {
            s.label.clone()
        } else {
            s.label.chars().filter(|c| c.is_alphabetic()).collect()
        };
        groups.entry(g).or_default().push(s);
    }
    print!("{:10}", "");
    for g in groups.keys() {
        print!("{g:>12}");
    }
    println!();
    let arms: Vec<(String, Option<usize>)> =
        (1..=MAX_K).map(|k| (format!("k{k}"), Some(k))).chain(std::iter::once(("policy".to_string(), None))).collect();
    for (name, fixed) in &arms {
        print!("{name:10}");
        for g in groups.values() {
            let lg: f64 = g.iter().map(|s| replay(s, *fixed, &truth, false).ln()).sum::<f64>() / g.len() as f64;
            print!("{:12.1}", lg.exp());
        }
        println!();
    }
    if let Some(t) = &args.trace {
        for s in seqs.iter().filter(|s| s.label.contains(t.as_str())) {
            println!("{}:", s.label);
            replay(s, None, &truth, true);
        }
    }
    Ok(())
}
