//! The chunk-split comparison of `nvfp4_splits` (tests/glimmer_reference.rs) on thousands of rows.
//!
//! ```text
//! gpu-run -m "glimmer splits" -M 12 -- target/release/examples/glimmer_splits --arith w4a4x2 --docs rust --out rows.tsv
//! ```
//!
//! Every document is prefilled in chunks of 1500, 2048 and 8192 with each global KV format. One TSV line per
//! comparison and row: `doc pos arith what kl miss gap loss_a loss_b`, where `kl` = KL(a || b), `gap` = a's top-2 logit
//! gap and the losses are -log p(next token). `what` is `<kv>:<chunk>/1500` (a = chunk, b = 1500) or
//! `f16~<kv>:<chunk>` (a = f16 KV, b = the format, both at that chunk).
//!
//! Rules set before the first run (2026-12-19):
//! - The question is the gate's: top-1 agreement of `nvfp4,own,fp8:8192/1500` under `w4a4x2` against 97.9%, pooled over
//!   the rows of the new documents, with a 95% interval from resampling whole documents. Above the limit if the whole
//!   interval is, below if the whole interval is, otherwise undecided.
//! - `gate` documents are the test's own three prompts with its own rows: a check of this program, never pooled.
//! - `f16:8192/1500` is the floor: what a split changes without any KV quantization.

use anyhow::{Context as _, Result, ensure};
use clap::Parser;
use grout::glimmer::config::{BOS, VOCAB};
use grout::glimmer::engine::{BlockKind, BlockOpts, Engine, EngineOptions, Policy, argmax};
use grout::tok::TokenizerExt;
use rayon::prelude::*;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

const CHUNKS: [usize; 3] = [1500, 2048, 8192];
const FORMATS: [&str; 4] = ["f16", "nvfp4", "nvfp4,own", "nvfp4,own,fp8"];
const LEN: usize = 9000;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/muse_glimmer_1_5_nvfp4")]
    model: PathBuf,
    #[arg(long, default_value = "../hf_models")]
    data: PathBuf,
    #[arg(long, default_value = "w4a4x2")]
    arith: String,
    /// Groups: gate | rust | wiki | mixed (tool chat, multilingual, project docs).
    #[arg(long, value_delimiter = ',')]
    docs: Vec<String>,
    /// One row in this many is compared (the `gate` group uses the test's own rows).
    #[arg(long, default_value_t = 20)]
    stride: usize,
    /// Extra text for the `mixed` group.
    #[arg(long)]
    text: Option<PathBuf>,
    #[arg(long)]
    out: PathBuf,
}

struct Doc {
    name: String,
    ids: Vec<u32>,
    stride: usize,
}

fn dump_ids(p: &Path) -> Result<Vec<u32>> {
    let b = std::fs::read(p).with_context(|| p.display().to_string())?;
    let st = safetensors::SafeTensors::deserialize(&b)?;
    let t = st.tensor("input_ids")?;
    ensure!(t.dtype() == safetensors::Dtype::I64, "{}: {:?}", p.display(), t.dtype());
    Ok(t.data().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect())
}

fn docs(args: &Args) -> Result<Vec<Doc>> {
    let tok = grout::tok::load(&args.model.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    // `n` windows of LEN tokens, evenly spread over a text.
    let windows = |name: &str, p: &Path, n: usize| -> Result<Vec<Doc>> {
        let s = std::fs::read_to_string(p).with_context(|| p.display().to_string())?;
        let ids = tok.encode_ids(&s, false).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
        ensure!(ids.len() >= n * LEN, "{}: {} tokens", p.display(), ids.len());
        let step = ids.len() / n;
        Ok((0..n)
            .map(|i| {
                let mut v = vec![BOS];
                v.extend(&ids[i * step..i * step + LEN - 1]);
                Doc { name: format!("{name}{i}"), ids: v, stride: args.stride }
            })
            .collect())
    };
    let refs = args.data.join("muse_glimmer_ref");
    let mut out = Vec::new();
    for g in &args.docs {
        match g.as_str() {
            "gate" => {
                for n in ["p2600", "p5000", "p9000"] {
                    let ids = dump_ids(&refs.join(format!("text/{n}.safetensors")))?;
                    out.push(Doc { name: format!("gate-{n}"), stride: ids.len() / 80, ids });
                }
            }
            "rust" => out.extend(windows("rust", &args.data.join("corpora/rust_long.txt"), 6)?),
            "wiki" => out.extend(windows("wiki", &args.data.join("corpora/wikitext2_test.txt"), 6)?),
            "mixed" => {
                for n in ["tools", "multilingual"] {
                    let mut ids = dump_ids(&refs.join(format!("kld/{n}.bf16.safetensors")))?;
                    ids.truncate(LEN);
                    out.push(Doc { name: n.into(), ids, stride: args.stride });
                }
                if let Some(t) = &args.text {
                    out.extend(windows("docs", t, 4)?);
                }
            }
            g => anyhow::bail!("--docs {g}"),
        }
    }
    Ok(out)
}

/// Log of the partition function, in f64.
fn lse(v: &[f32]) -> f64 {
    let m = v.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m
}

fn compare(out: &mut String, d: &Doc, rows: &[usize], arith: &str, what: &str, a: &[f32], b: &[f32]) {
    let lines: Vec<String> = a
        .par_chunks(VOCAB)
        .zip(b.par_chunks(VOCAB))
        .zip(rows)
        .map(|((a, b), &p)| {
            let (za, zb, next) = (lse(a), lse(b), d.ids[p + 1] as usize);
            let kl: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64 - za).exp() * ((x as f64 - za) - (y as f64 - zb))).sum();
            let top = argmax(a);
            let second = a.iter().enumerate().filter(|(i, _)| *i != top).fold(f32::NEG_INFINITY, |m, (_, &v)| m.max(v));
            let miss = (top != argmax(b)) as u8;
            format!("{}\t{p}\t{arith}\t{what}\t{kl:e}\t{miss}\t{}\t{}\t{}", d.name, a[top] - second, za - a[next] as f64, zb - b[next] as f64)
        })
        .collect();
    lines.iter().for_each(|l| writeln!(out, "{l}").unwrap());
}

fn run(e: &mut Engine, d: &Doc, rows: &[usize], chunk: usize) -> Result<Vec<f32>> {
    e.reset();
    let mut out = Vec::with_capacity(rows.len() * VOCAB);
    for c in d.ids.chunks(chunk) {
        let pos0 = e.forward_block(c, BlockKind::Prefill, &mut BlockOpts::default())?;
        e.commit(c.len())?;
        for &p in rows.iter().filter(|&&p| (pos0..pos0 + c.len()).contains(&p)) {
            out.extend(e.read_logits(p - pos0, 1)?);
        }
    }
    Ok(out)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let policy = Policy::parse(&args.arith)?;
    let docs = docs(&args)?;
    // The last position has no next token to score.
    let rows: Vec<Vec<usize>> =
        docs.iter().map(|d| (0..d.ids.len() - 1).filter(|p| p % d.stride == d.stride - 1).collect()).collect();
    println!("{} documents, {} rows", docs.len(), rows.iter().map(Vec::len).sum::<usize>());
    let max_seq = docs.iter().map(|d| d.ids.len()).max().context("--docs")?;
    let mut shared = None;
    let mut out = String::new();
    // f16 KV logits per document, at chunks of 2048 and 8192.
    let mut f16_rows: Vec<Vec<Vec<f32>>> = Vec::new();
    for kv in FORMATS {
        let t0 = std::time::Instant::now();
        // One engine with buffers for the largest chunk runs all three sizes, as in `nvfp4_splits`.
        let opts = EngineOptions { max_seq, chunk: 8192, policy, kv: Some(kv.into()), ..Default::default() };
        let mut e = match &shared {
            None => Engine::load(&args.model, &opts)?,
            Some((s, w)) => Engine::new(std::sync::Arc::clone(s), std::sync::Arc::clone(w), &opts)?,
        };
        shared.get_or_insert_with(|| (e.stream().clone(), e.weights.clone()));
        for (i, (d, r)) in docs.iter().zip(&rows).enumerate() {
            let base = run(&mut e, d, r, CHUNKS[0])?;
            let mut kept = Vec::new();
            for (j, &c) in CHUNKS[1..].iter().enumerate() {
                let a = run(&mut e, d, r, c)?;
                compare(&mut out, d, r, &args.arith, &format!("{kv}:{c}/1500"), &a, &base);
                if kv == "f16" {
                    kept.push(a);
                } else {
                    compare(&mut out, d, r, &args.arith, &format!("f16~{kv}:{c}"), &f16_rows[i][j], &a);
                }
            }
            if kv == "f16" {
                f16_rows.push(kept);
            }
        }
        println!("{kv}: {:.1} s", t0.elapsed().as_secs_f64());
    }
    std::fs::write(&args.out, out)?;
    Ok(())
}
