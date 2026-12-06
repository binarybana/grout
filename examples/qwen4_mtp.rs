//! Gates of the MTP draft layer (agent M1, PLAN_NEXT §S.1/§S.2) against the
//! reference's MTP dumps (`scripts/qwen4_reference.py --mtp-dump`, REFERENCE
//! "MTP (NEXTN) reference"):
//!
//! ```text
//! gpu-run -m "qwen4 mtp gates" -M <GiB> -- target/release/examples/qwen4_mtp \
//!     --dump ../hf_models/qwen4_ref/mtp_code1536_emu_xnvfp4
//! GROUT_QWEN4_MTP_EXPERTS=q8 ... --dump ../hf_models/qwen4_ref/mtp_code1536_emu_xq8
//! ```
//! A. prefill rows: the reference H through `mtp_extend_host` in chunks;
//!    `H'` (X_out) relative error per row, and the last row's drafts.
//! B. row by row (teacher forced, reference H): step-1 top-1 / KL on every
//!    row; at every chain start, chained drafts in `exact` and `share`
//!    modes with per-depth KL against the reference's top-256, and the
//!    reference's acceptance metric; C. the same through the hot head.
//! D. (`--own`) grout's own trunk: prefill chunks up to each start,
//!    `mtp_step(x_{p+1})`, drafts; acceptance on grout's H.
//! E. draft-round timing (`mtp_bench`), eager and graph, k = 1..3.

use anyhow::{Context, Result, ensure};
use clap::Parser;
use grout::qwen4::Qwen4Engine;
use grout::qwen4::config::{RESID, VOCAB};
use grout::qwen4::engine::LoadOpts;
use grout::qwen4::mtp::{IndexMode, MtpExpertFmt};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/qwen4_35b_a3b_nvfp4")]
    model: PathBuf,
    #[arg(long)]
    dump: PathBuf,
    /// Skip phases B/C (row by row).
    #[arg(long)]
    no_rows: bool,
    /// Phase D: grout's own trunk H.
    #[arg(long)]
    own: bool,
    /// Phase E iterations (0 = skip).
    #[arg(long, default_value_t = 50)]
    bench: usize,
    #[arg(long, default_value_t = 2048)]
    chunk: usize,
}

struct St {
    _m: Mmap,
}

fn open(p: &Path) -> Result<St> {
    let f = std::fs::File::open(p).with_context(|| p.display().to_string())?;
    // SAFETY: read-only map of a file nobody writes during the run.
    Ok(St { _m: unsafe { Mmap::map(&f)? } })
}

impl St {
    fn st(&self) -> Result<SafeTensors<'_>> {
        Ok(SafeTensors::deserialize(&self._m)?)
    }
    fn f32(&self, n: &str) -> Result<Vec<f32>> {
        let st = self.st()?;
        let t = st.tensor(n)?;
        ensure!(t.dtype() == Dtype::F32, "{n}: {:?}", t.dtype());
        Ok(t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    }
    fn ints(&self, n: &str) -> Result<Vec<i64>> {
        let st = self.st()?;
        let t = st.tensor(n)?;
        Ok(match t.dtype() {
            Dtype::I32 => t.data().chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64).collect(),
            Dtype::I64 => t.data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect(),
            d => anyhow::bail!("{n}: {d:?}"),
        })
    }
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let m = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    let s: f64 = x.iter().map(|&v| (v as f64 - m).exp()).sum();
    let l = m + s.ln();
    x.iter().map(|&v| v as f64 - l).collect()
}

/// KL(ref || ours) over the reference's top-k plus one tail bucket.
fn kl(ref_ids: &[i64], ref_lp: &[f32], lq: &[f64]) -> f64 {
    let (mut kl, mut pin, mut qin) = (0.0, 0.0, 0.0);
    for (&i, &lp) in ref_ids.iter().zip(ref_lp) {
        let p = (lp as f64).exp();
        kl += p * (lp as f64 - lq[i as usize]);
        pin += p;
        qin += lq[i as usize].exp();
    }
    let (pt, qt) = ((1.0 - pin).max(0.0), (1.0 - qin).max(1e-30));
    if pt > 0.0 {
        kl += pt * (pt.ln() - qt.ln());
    }
    kl
}

fn argmax(x: &[f32]) -> usize {
    let mut b = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[b] {
            b = i;
        }
    }
    b
}

/// The reference's chained acceptance (`run_mtp` stats): drafts `[S][3]`.
fn acceptance(drafts: &[[u32; 3]], starts: &[usize], ids: &[i64], tam: &[i64]) -> ([f64; 3], [usize; 3]) {
    let t = ids.len();
    let (mut ne, mut na) = ([0usize; 3], [0usize; 3]);
    for (d, &p) in drafts.iter().zip(starts) {
        let mut ok = true;
        for k in 0..3 {
            let tpos = p + 1 + k;
            if tpos >= t || (k > 0 && ids[p + 1 + k] != tam[p + k]) {
                break;
            }
            ne[k] += 1;
            ok = ok && d[k] as i64 == tam[tpos];
            na[k] += ok as usize;
        }
    }
    let a = [0, 1, 2].map(|k| na[k] as f64 / ne[k].max(1) as f64);
    (a, ne)
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut d2, mut n2) = (0.0f64, 0.0f64);
    for (&p, &q) in a.iter().zip(b) {
        d2 += (p as f64 - q as f64).powi(2);
        n2 += (q as f64).powi(2);
    }
    (d2 / n2.max(1e-30)).sqrt()
}

fn err_stats(errs: &[f64]) -> String {
    let mut s = errs.to_vec();
    s.sort_by(f64::total_cmp);
    let mean = s.iter().sum::<f64>() / s.len() as f64;
    let worst = errs.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    format!(
        "mean {:.3e} median {:.3e} p99 {:.3e} max {:.3e} (row {worst})",
        mean,
        s[s.len() / 2],
        s[s.len() * 99 / 100],
        s[s.len() - 1]
    )
}

fn fmt3(a: [f64; 3]) -> String {
    format!("{:.3}/{:.3}/{:.3}", a[0], a[1], a[2])
}

struct Chain {
    starts: Vec<usize>,
    drafts: [Vec<[u32; 3]>; 2],
    topk_ids: [Vec<i64>; 2],
    topk_lp: [Vec<f32>; 2],
    k: usize,
}

const MODES: [(IndexMode, &str); 2] = [(IndexMode::Exact, "exact"), (IndexMode::Share, "share")];

/// Phase B/C: row by row; returns drafts per mode.
#[allow(clippy::too_many_arguments)]
fn rows(
    e: &mut Qwen4Engine,
    h: &[f32],
    mtp_ids: &[i64],
    ch: &Chain,
    pre_ids: &[i64],
    pre_lp: &[f32],
    xo: &[f32],
    hot: bool,
) -> Result<[Vec<[u32; 3]>; 2]> {
    let t = mtp_ids.len();
    e.mtp_set_hot(hot);
    e.reset()?;
    let mut out: [Vec<[u32; 3]>; 2] = [Vec::new(), Vec::new()];
    let (mut top1, mut kl1, mut kl1_n) = (0usize, 0.0f64, 0usize);
    let mut kls = [[0.0f64; 3]; 2];
    let mut agree = [[0usize; 3]; 2];
    let mut si = 0;
    let mut errs = Vec::new();
    let mut lq1: Vec<f64> = Vec::new();
    let t0 = Instant::now();
    for j in 0..t {
        let x = e.mtp_extend_host(&h[j * RESID..(j + 1) * RESID], &[mtp_ids[j] as u32], !hot)?;
        if let Some(x) = x {
            errs.push(rel(&x, &xo[j * RESID..(j + 1) * RESID]));
        }
        if !hot {
            let lg = e.mtp_logits()?;
            if argmax(&lg) as i64 == pre_ids[j * 16] {
                top1 += 1;
            }
            let lq = log_softmax(&lg[..VOCAB]);
            lq1 = lq.clone();
            kl1 += kl(&pre_ids[j * 16..(j + 1) * 16], &pre_lp[j * 16..(j + 1) * 16], &lq);
            kl1_n += 1;
        }
        if si < ch.starts.len() && ch.starts[si] == j {
            for (m, &(mode, _)) in MODES.iter().enumerate() {
                let mut d = [0u32; 3];
                for k in 1..=3 {
                    let dr = e.mtp_draft(k, mode)?;
                    d[k - 1] = dr[k - 1].token;
                    if !hot {
                        // k = 1 drafts nothing: its logits are the extend's (lq1).
                        let lq = if k == 1 { lq1.clone() } else { log_softmax(&e.mtp_logits()?[..VOCAB]) };
                        let o = (si * 3 + (k - 1)) * ch.k;
                        kls[m][k - 1] += kl(&ch.topk_ids[m][o..o + ch.k], &ch.topk_lp[m][o..o + ch.k], &lq);
                    }
                }
                for k in 0..3 {
                    agree[m][k] += (d[k] == ch.drafts[m][si][k]) as usize;
                }
                out[m].push(d);
            }
            si += 1;
        }
    }
    let s = ch.starts.len() as f64;
    let tag = if hot { "hot head" } else { "full head" };
    if !hot {
        println!(
            "B rows ({tag}): step-1 top-1 = ref argmax on {}/{} rows ({:.2}%), mean KL(top16+tail) {:.4e}  [{:.1}s]",
            top1,
            t,
            100.0 * top1 as f64 / t as f64,
            kl1 / kl1_n.max(1) as f64,
            t0.elapsed().as_secs_f64()
        );
        println!("B rows: H' rel err {}", err_stats(&errs));
    }
    for (m, &(_, name)) in MODES.iter().enumerate() {
        let a = [0, 1, 2].map(|k| agree[m][k] as f64 / s);
        if hot {
            println!("C {name} ({tag}): draft = ref draft {}", fmt3(a));
        } else {
            let k = [0, 1, 2].map(|k| kls[m][k] / s);
            println!("B {name}: draft = ref draft {}; KL(top256+tail) by depth {:.3e}/{:.3e}/{:.3e}", fmt3(a), k[0], k[1], k[2]);
        }
    }
    e.mtp_set_hot(false);
    Ok(out)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let meta = open(&args.dump.join("meta.safetensors"))?;
    let pre = open(&args.dump.join("prefill.safetensors"))?;
    let chs = open(&args.dump.join("chain.safetensors"))?;
    let index: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(args.dump.join("index.json"))?)?;
    let stats = &index["stats"];
    let ids = meta.ints("input_ids")?;
    let mtp_ids = meta.ints("mtp_ids")?;
    let tam = meta.ints("trunk_argmax")?;
    let h = meta.f32("H")?;
    let t = ids.len();
    let starts: Vec<usize> = chs.ints("starts")?.iter().map(|&s| s as usize).collect();
    let k = chs.st()?.tensor("exact.topk_ids")?.shape()[2];
    let mut ch = Chain { starts, drafts: [Vec::new(), Vec::new()], topk_ids: [Vec::new(), Vec::new()], topk_lp: [Vec::new(), Vec::new()], k };
    for (m, &(_, name)) in MODES.iter().enumerate() {
        let d = chs.ints(&format!("{name}.drafts"))?;
        ch.drafts[m] = d.chunks(3).map(|c| [c[0] as u32, c[1] as u32, c[2] as u32]).collect();
        ch.topk_ids[m] = chs.ints(&format!("{name}.topk_ids"))?;
        ch.topk_lp[m] = chs.f32(&format!("{name}.topk_logprobs"))?;
    }
    println!(
        "dump {}: T {t}, {} starts, experts {}; reference acceptance exact {} share {}",
        args.dump.display(),
        ch.starts.len(),
        stats["mtp_experts"],
        stats["exact.acceptance_by_depth"],
        stats["share.acceptance_by_depth"]
    );
    for (m, &(_, name)) in MODES.iter().enumerate() {
        let (a, n) = acceptance(&ch.drafts[m], &ch.starts, &ids, &tam);
        println!("  ref {name} (recomputed): {} ({:?} evaluable)", fmt3(a), n);
    }

    let opts = LoadOpts { mtp: grout::qwen4::engine::MtpMode::On, mtp_experts: MtpExpertFmt::from_env(), hot_vocab: true, ..LoadOpts::from_env()? };
    let max_seq = (t + 64).next_multiple_of(1024);
    let mut e = Qwen4Engine::load_with(&args.model, max_seq, args.chunk, opts)?;
    e.mtp_set_hot(false);

    // A. prefill rows in chunks.
    {
        let xo = pre.f32("X_out")?;
        let am = pre.ints("argmax")?;
        e.reset()?;
        let t0 = Instant::now();
        let mut errs = Vec::with_capacity(t);
        let mut j = 0;
        while j < t {
            let n = args.chunk.min(t - j);
            let ids: Vec<u32> = mtp_ids[j..j + n].iter().map(|&v| v as u32).collect();
            let x = e.mtp_extend_host(&h[j * RESID..(j + n) * RESID], &ids, true)?.context("x")?;
            for r in 0..n {
                errs.push(rel(&x[r * RESID..(r + 1) * RESID], &xo[(j + r) * RESID..(j + r + 1) * RESID]));
            }
            j += n;
        }
        let el = t0.elapsed().as_secs_f64();
        let lg = e.mtp_logits()?;
        println!(
            "A prefill rows (chunk {}): H' rel err {}; last-row draft {} ref {}  [{:.2}s]",
            args.chunk,
            err_stats(&errs),
            argmax(&lg),
            am[t - 1],
            el
        );
        for (m, &(mode, name)) in MODES.iter().enumerate() {
            let d: Vec<u32> = e.mtp_draft(3, mode)?.iter().map(|d| d.token).collect();
            let si = ch.starts.iter().position(|&p| p == t - 1).context("start T-1")?;
            println!("A last start {name}: drafts {d:?} ref {:?}", ch.drafts[m][si]);
        }
    }

    // B / C. row by row.
    if !args.no_rows {
        let pre_ids = pre.ints("top16_ids")?;
        let pre_lp = pre.f32("top16_logprobs")?;
        let xo = pre.f32("X_out")?;
        let full = rows(&mut e, &h, &mtp_ids, &ch, &pre_ids, &pre_lp, &xo, false)?;
        let hot = rows(&mut e, &h, &mtp_ids, &ch, &pre_ids, &pre_lp, &xo, true)?;
        for (m, &(_, name)) in MODES.iter().enumerate() {
            let (af, n) = acceptance(&full[m], &ch.starts, &ids, &tam);
            let (ah, _) = acceptance(&hot[m], &ch.starts, &ids, &tam);
            let (ar, _) = acceptance(&ch.drafts[m], &ch.starts, &ids, &tam);
            println!(
                "acceptance {name} ({:?} evaluable): ref {}  grout full {}  grout hot {}  (hot - full {:+.1}/{:+.1}/{:+.1} pt)",
                n,
                fmt3(ar),
                fmt3(af),
                fmt3(ah),
                100.0 * (ah[0] - af[0]),
                100.0 * (ah[1] - af[1]),
                100.0 * (ah[2] - af[2])
            );
        }
    }

    // D. grout's own trunk.
    if args.own {
        // Single-token feeds would take the decode graphs (no MTP rows).
        e.set_graphs(false)?;
        e.reset()?;
        let t0 = Instant::now();
        let mut out: [Vec<[u32; 3]>; 2] = [Vec::new(), Vec::new()];
        let mut fed = 0;
        for &p in &ch.starts {
            let toks: Vec<u32> = ids[fed..=p].iter().map(|&v| v as u32).collect();
            e.feed(&toks)?;
            fed = p + 1;
            let next = mtp_ids[p] as u32;
            e.mtp_step(next)?;
            for (m, &(mode, _)) in MODES.iter().enumerate() {
                let d = e.mtp_draft(3, mode)?;
                out[m].push([d[0].token, d[1].token, d[2].token]);
            }
        }
        for (m, &(_, name)) in MODES.iter().enumerate() {
            let (a, n) = acceptance(&out[m], &ch.starts, &ids, &tam);
            let ag = [0, 1, 2].map(|k| out[m].iter().zip(&ch.drafts[m]).filter(|(x, y)| x[k] == y[k]).count() as f64 / out[m].len() as f64);
            println!("D own trunk {name}: acceptance {} ({n:?}); draft = ref draft {}  [{:.1}s]", fmt3(a), fmt3(ag), t0.elapsed().as_secs_f64());
        }
        // E. timing at the end of the own-trunk run.
        if args.bench > 0 {
            e.reset()?;
            let toks: Vec<u32> = ids.iter().map(|&v| v as u32).collect();
            e.feed(&toks)?;
            for hot in [false, true] {
                e.mtp_set_hot(hot);
                for &(mode, name) in &MODES {
                    let mut line = format!("E timing ({}, {name}, pos {t}):", if hot { "hot" } else { "full" });
                    for k in 1..=3 {
                        let (eg, gr) = e.mtp_bench(k, mode, args.bench)?;
                        line += &format!("  k={k} eager {eg:.3} ms graph {gr:.3} ms");
                    }
                    println!("{line}");
                }
            }
        }
    }
    Ok(())
}
