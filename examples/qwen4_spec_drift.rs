//! Verify-vs-decode drift along a real trajectory (M2's sampling-correctness
//! investigation): generates `--tokens` tokens of a prompt by plain decode
//! (greedy, or sampled with `--seed`), recording the logits after every
//! token; then resets, prefills the prompt again and teacher-forces the same
//! tokens through the ring verify path (`verify_forced`) in blocks of
//! `--rows`, comparing each verify row with the plain decode logits at the
//! same position (rel-L2, max |d|, largest |d| over the plain top-20, argmax).
//! The switches (`GROUT_QWEN4_SIMT_VERIFY`, ..) are read once per process:
//! run one process per arm.
//!
//! ```text
//! gpu-run -m "qwen4 spec drift" -M 18 -- target/release/examples/qwen4_spec_drift --prompt chat --rows 4
//! ```

use anyhow::{Context, Result};
use clap::Parser;
use grout::inkling::engine::SamplingParams;
use grout::qwen4::Qwen4Engine;
use grout::qwen4::config::VOCAB;
use grout::qwen4::engine::LoadOpts;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/qwen4_35b_a3b_nvfp4")]
    model: PathBuf,
    /// `free`, `chat`, or any other text (raw).
    #[arg(long, default_value = "chat")]
    prompt: String,
    #[arg(long, default_value_t = 24)]
    tokens: usize,
    #[arg(long, default_value_t = 4)]
    rows: usize,
    /// Sampled trajectory (T 0.7, top-k 20, top-p 0.8, presence 1.5); none = greedy.
    #[arg(long)]
    seed: Option<u64>,
    /// Write the per-position plain and verify logits (f32, `[tokens, VOCAB]` each).
    #[arg(long)]
    dump: Option<PathBuf>,
    /// Fixed trajectory prefix (token ids); greedy / sampled after it.
    #[arg(long, value_delimiter = ',')]
    traj: Vec<u32>,
    /// Rows skipped before the first verify block (plain decode steps), to
    /// shift which row of a block each position lands on.
    #[arg(long, default_value_t = 0)]
    offset: usize,
    /// Sampled trajectories for seeds `0..seeds` (summary only).
    #[arg(long, default_value_t = 0)]
    seeds: u64,
    /// Verify blocks `t:c` (t rows, commit the first c; the rest rejected,
    /// as the spec loop's rollback) before the `--rows` blocks.
    #[arg(long, value_delimiter = ',')]
    plan: Vec<String>,
    /// A chat question (rendered with thinking off) instead of `--prompt`.
    #[arg(long)]
    question: Option<String>,
}

const FREE: &str = "The old lighthouse keeper climbed the stairs one last time and";

/// Sampling distribution of the dist test (T 0.7, top-k 20, top-p 0.8; no
/// presence) over the plain top-20, as probabilities indexed like `idx`.
fn dist(l: &[f32], idx: &[usize]) -> Vec<f64> {
    let m = l[idx[0]] as f64;
    let e: Vec<f64> = idx.iter().map(|&j| ((l[j] as f64 - m) / 0.7).exp()).collect();
    let z: f64 = e.iter().sum();
    let mut acc = 0.0;
    let mut out = vec![0.0; idx.len()];
    for (i, x) in e.iter().enumerate() {
        out[i] = x / z;
        acc += x / z;
        if acc >= 0.8 {
            break;
        }
    }
    let z2: f64 = out.iter().sum();
    out.iter().map(|x| x / z2).collect()
}

struct Row {
    row: usize,
    rel: f64,
    tv: f64,
}

fn run(e: &mut Qwen4Engine, a: &Args, ids: &[u32], seed: Option<u64>, verbose: bool) -> Result<Vec<Row>> {
    let traj: Vec<u32> = match seed {
        Some(seed) => {
            e.set_presence_penalty(1.5);
            e.set_sampling(Some(SamplingParams { temperature: 0.7, top_k: 20, top_p: 0.8, min_p: 0.0, seed: Some(seed) }));
            let o = e.generate_ids_streaming(ids, a.tokens, |_| true)?;
            e.set_sampling(None);
            e.set_presence_penalty(0.0);
            o.token_ids
        }
        None => a.traj.clone(),
    };
    e.reset()?;
    let mut lg = e.prefill(ids)?;
    let argmax = |l: &[f32]| l.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32;
    let mut toks = Vec::new();
    let mut plain = Vec::new();
    for i in 0..a.tokens {
        let tok = traj.get(i).copied().unwrap_or_else(|| argmax(&lg));
        toks.push(tok);
        lg = e.step(tok)?;
        plain.push(lg.clone());
    }
    if verbose {
        eprintln!("prompt {} tokens; trajectory {:?}", ids.len(), toks);
    }
    e.reset()?;
    e.prefill(ids)?;
    let mut ver = Vec::new();
    for &tk in &toks[..a.offset] {
        ver.push(e.step(tk)?);
    }
    let mut at = a.offset;
    let mut rowi: Vec<usize> = (0..a.offset).map(|_| 9).collect();
    for b in &a.plan {
        let (t, c) = b.split_once(':').map(|(x, y)| (x.parse::<usize>(), y.parse::<usize>())).context("plan t:c")?;
        let (t, c) = (t?, c?);
        let blk: Vec<u32> = (0..t).map(|j| toks.get(at + j).copied().unwrap_or(toks[0])).collect();
        let v = e.verify_commit(&blk, c)?;
        for (j, r) in v.chunks(VOCAB).take(c).enumerate() {
            ver.push(r.to_vec());
            rowi.push(j);
        }
        at += c;
    }
    for c in toks[at..].chunks(a.rows) {
        let v = e.verify_forced(c)?;
        for (j, r) in v.chunks(VOCAB).enumerate() {
            ver.push(r.to_vec());
            rowi.push(j);
        }
    }
    let mut out = Vec::new();
    let mut worst = (0f64, 0f32, 0f32);
    let mut agree = 0;
    for (i, (p, v)) in plain.iter().zip(&ver).enumerate() {
        let (mut d2, mut n2, mut dmax) = (0f64, 0f64, 0f32);
        for (x, y) in v.iter().zip(p) {
            d2 += ((x - y) as f64).powi(2);
            n2 += (*y as f64).powi(2);
            dmax = dmax.max((x - y).abs());
        }
        let mut idx: Vec<usize> = (0..VOCAB).collect();
        idx.sort_by(|&x, &y| p[y].total_cmp(&p[x]));
        idx.truncate(20);
        let top = idx.iter().map(|&j| (v[j] - p[j]).abs()).fold(0f32, f32::max);
        let gap = p[idx[0]] - p[idx[1]];
        let rel = (d2 / n2.max(1e-30)).sqrt();
        let (dp, dv) = (dist(p, &idx), dist(v, &idx));
        let tv = 0.5 * dp.iter().zip(&dv).map(|(x, y)| (x - y).abs()).sum::<f64>();
        let row = rowi[i];
        out.push(Row { row, rel, tv });
        let (pa, va) = (argmax(p), argmax(v));
        agree += usize::from(pa == va);
        worst = (worst.0.max(rel), worst.1.max(dmax), worst.2.max(top));
        if verbose {
            let t5: Vec<String> = idx[..4].iter().map(|&j| format!("{j}:{:.2}/{:.2}", p[j], v[j])).collect();
            println!(
                "pos {i:2} row {row}: rel-L2 {rel:.2e} max|d| {dmax:.3} top20 |d| {top:.3} TV {tv:.3} (plain gap {gap:.2}) argmax {va} vs {pa}{} [{}]",
                if p == v { " (bit-identical)" } else { "" },
                t5.join(" ")
            );
        }
    }
    if verbose {
        println!("rows {}: worst rel-L2 {:.2e}, max|d| {:.3}, top20 |d| {:.3}, argmax {agree}/{}", a.rows, worst.0, worst.1, worst.2, plain.len());
        if let Some(path) = &a.dump {
            let mut b = Vec::with_capacity(2 * plain.len() * VOCAB * 4);
            for r in plain.iter().chain(&ver) {
                b.extend(r.iter().flat_map(|x| x.to_le_bytes()));
            }
            std::fs::write(path, b)?;
        }
    }
    Ok(out)
}

fn main() -> Result<()> {
    let a = Args::parse();
    let opts = LoadOpts { mtp: grout::qwen4::engine::MtpMode::On, ..LoadOpts::from_env()? };
    let mut e = Qwen4Engine::load_with(&a.model, 4096, 1024, opts)?;
    let text = match a.prompt.as_str() {
        _ if a.question.is_some() => e.render_prompt(a.question.as_deref().unwrap_or_default(), "off"),
        "free" => FREE.to_string(),
        "chat" => e.render_prompt("Tell me a story about a fox, in one paragraph.", "off"),
        p => p.to_string(),
    };
    let ids = e.encode(&text)?;
    if a.seeds == 0 {
        run(&mut e, &a, &ids, a.seed, true)?;
        return Ok(());
    }
    let mut all: Vec<Row> = Vec::new();
    for s in 0..a.seeds {
        let r = run(&mut e, &a, &ids, Some(s), false)?;
        let mtv = r.iter().map(|x| x.tv).sum::<f64>() / r.len() as f64;
        let big = r.iter().filter(|x| x.rel > 2e-2).count();
        println!("seed {s}: mean TV {mtv:.4}, rows rel-L2 > 2e-2: {big}/{}", r.len());
        all.extend(r);
    }
    for row in 0..=a.rows.max(9) {
        let v: Vec<&Row> = all.iter().filter(|x| x.row == row).collect();
        if v.is_empty() {
            continue;
        }
        let n = v.len() as f64;
        let mut rels: Vec<f64> = v.iter().map(|x| x.rel).collect();
        rels.sort_by(f64::total_cmp);
        println!(
            "row {row}: n {}, mean TV {:.4}, max TV {:.3}, rel-L2 median {:.2e}, rel-L2 > 2e-2: {:.0}%",
            v.len(),
            v.iter().map(|x| x.tv).sum::<f64>() / n,
            v.iter().map(|x| x.tv).fold(0f64, f64::max),
            rels[rels.len() / 2],
            100.0 * v.iter().filter(|x| x.rel > 2e-2).count() as f64 / n
        );
    }
    Ok(())
}
