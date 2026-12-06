//! Whole verify-step cost for Qwen4 (PLAN_NEXT §S.3, agent M2): after a
//! random prefill to `--depth`, times one graph-captured block of `r` rows
//! (embed, 40 layers, final mixer + lm_head on every row; at r = 1 also the
//! device sampler = a plain decode step) for each `--rows`, interleaved over
//! `--rounds`, and prints V(r) / V(1). Nothing is committed between blocks.
//!
//! The paths follow the switches (`GROUT_QWEN4_SIMT_VERIFY`, `GROUT_QWEN4_*`),
//! read once per process: run one process per arm.
//!
//! ```text
//! cargo build --release --example qwen4_verify_bench
//! gpu-run -m "verify bench" -M 16 -- ./target/release/examples/qwen4_verify_bench --depth 4096
//! ```

use anyhow::Result;
use clap::Parser;
use grout::qwen4::Qwen4Engine;
use grout::qwen4::engine::LoadOpts;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::path::PathBuf;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "../hf_models/qwen4_35b_a3b_nvfp4")]
    model: PathBuf,
    /// Tokens prefilled before the verify blocks.
    #[arg(long, default_value_t = 4096)]
    depth: usize,
    /// Verify block sizes.
    #[arg(long, value_delimiter = ',', default_value = "1,2,3,4,8,16")]
    rows: Vec<usize>,
    /// Graph replays per measurement.
    #[arg(long, default_value_t = 50)]
    reps: usize,
    /// Interleaved rounds over `--rows`.
    #[arg(long, default_value_t = 3)]
    rounds: usize,
    #[arg(long, default_value_t = 2048)]
    prefill_chunk: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// After the timings: one verify block of this many rows vs plain
    /// decode steps over the same tokens (row j vs the logits after feeding
    /// tokens 0..=j). Commits the tokens; 0 = skip.
    #[arg(long, default_value_t = 0)]
    check: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let max_seq = (args.depth + 64).next_multiple_of(1024).max(4096);
    let mut engine = Qwen4Engine::load_with(&args.model, max_seq, args.prefill_chunk, LoadOpts::from_env()?)?;
    let vocab = engine.tokenizer().get_vocab_size(false) as u32;
    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut toks = |n: usize| (0..n).map(|_| rng.gen_range(0..vocab)).collect::<Vec<u32>>();
    if args.depth > 0 {
        engine.feed(&toks(args.depth))?;
    }
    let block = toks(16);
    let mut ms = vec![Vec::new(); args.rows.len()];
    let mut nodes = vec![0; args.rows.len()];
    for round in 0..args.rounds {
        for (i, &r) in args.rows.iter().enumerate() {
            let v = engine.bench_verify(&block[..r], args.reps)?;
            eprintln!("round {round} rows {r}: {:.3} ms ({} nodes)", v.ms, v.nodes);
            ms[i].push(v.ms);
            nodes[i] = v.nodes;
        }
    }
    let med = |v: &[f64]| {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        s[s.len() / 2]
    };
    let rows = if args.rounds == 0 { vec![] } else { args.rows.clone() };
    let base = rows.iter().position(|&r| r == 1).map(|i| med(&ms[i]));
    println!("| rows | V(r) ms (median; runs) | V(r) / V(1) | r x V(1) | nodes |");
    println!("| --: | --- | --: | --: | --: |");
    for (i, &r) in rows.iter().enumerate() {
        let m = med(&ms[i]);
        let runs = ms[i].iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(", ");
        let (ratio, lin) = base.map_or(("-".into(), "-".into()), |b| (format!("{:.3}", m / b), format!("{:.3}", r as f64 * b)));
        println!("| {r} | {m:.3} ({runs}) | {ratio} | {lin} | {} |", nodes[i]);
    }
    println!("(depth {}, KV {:?})", args.depth, engine.qsa_format());
    if args.check > 0 {
        let r = args.check;
        let v = engine.verify_logits(&block[..r])?;
        let n = v.len() / r;
        let argmax = |l: &[f32]| l.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        let mut same = 0;
        let mut worst = (0f64, 0f32);
        for j in 0..r {
            engine.feed(&block[j..=j])?;
            let p = engine.logits()?;
            let row = &v[j * n..j * n + p.len()];
            let (mut d2, mut n2, mut dmax) = (0f64, 0f64, 0f32);
            for (a, b) in row.iter().zip(&p) {
                d2 += ((a - b) as f64).powi(2);
                n2 += (*b as f64).powi(2);
                dmax = dmax.max((a - b).abs());
            }
            let rel = (d2 / n2.max(1e-30)).sqrt();
            worst = (worst.0.max(rel), worst.1.max(dmax));
            let (ga, pa) = (argmax(row), argmax(&p));
            same += usize::from(ga == pa);
            println!("check row {j}: rel-L2 {rel:.2e}, max |d| {dmax:.2e}, argmax {ga} vs plain {pa}{}", if row == &p[..] { " (bit-identical)" } else { "" });
        }
        println!("check {r} rows: worst rel-L2 {:.2e}, max |d| {:.2e}, argmax agree {same}/{r}", worst.0, worst.1);
    }
    Ok(())
}
