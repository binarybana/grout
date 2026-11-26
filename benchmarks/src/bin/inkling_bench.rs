//! llama-bench-style throughput benchmark for the Inkling-2-Mini engine.
//!
//! Mirrors `llama-bench` semantics so the numbers compare directly:
//! - `ppN`: prefill N uniformly random token ids, timed end to end.
//! - `tgN`: N single-token decode steps on random token ids (EOS ignored).
//!   Each step selects a next token on the device (as generation does) but
//!   does not copy the logits back.
//! - `@ dD`: D random tokens are prefilled (untimed) before the test.
//!
//! Each test runs `--warmup` discarded repetitions, then `--reps` measured
//! ones, and reports mean ± stddev tokens/second.

use anyhow::Result;
use clap::Parser;
use grout::inkling::InklingEngine;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(about = "llama-bench-style pp/tg benchmark for Inkling-2-Mini")]
struct Args {
    #[arg(long, default_value = "../hf_models/inkling_2_mini")]
    model: PathBuf,

    /// Prompt lengths to test (comma separated; empty to skip).
    #[arg(short = 'p', long, value_delimiter = ',', default_value = "512")]
    n_prompt: Vec<usize>,

    /// Decode lengths to test (comma separated; empty to skip).
    #[arg(short = 'n', long, value_delimiter = ',', default_value = "128")]
    n_gen: Vec<usize>,

    /// Context depths to run every test at (comma separated).
    #[arg(short = 'd', long, value_delimiter = ',', default_value = "0")]
    n_depth: Vec<usize>,

    #[arg(short = 'r', long, default_value_t = 5)]
    reps: usize,

    #[arg(long, default_value_t = 1)]
    warmup: usize,

    /// Prefill chunk size (tokens per forward pass).
    #[arg(long, default_value_t = 4096)]
    prefill_chunk: usize,

    /// KV-cache capacity; defaults to the largest depth + test length.
    #[arg(long)]
    max_seq_len: Option<usize>,

    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn random_tokens(rng: &mut StdRng, n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|_| rng.gen_range(0..vocab) as u32).collect()
}

/// Puts the engine at `depth` tokens of context (untimed).
fn seed_context(engine: &mut InklingEngine, rng: &mut StdRng, depth: usize, vocab: usize) -> Result<()> {
    engine.reset()?;
    if depth > 0 {
        engine.feed(&random_tokens(rng, depth, vocab))?;
    }
    Ok(())
}

fn run_pp(engine: &mut InklingEngine, rng: &mut StdRng, depth: usize, n: usize, vocab: usize) -> Result<f64> {
    seed_context(engine, rng, depth, vocab)?;
    let tokens = random_tokens(rng, n, vocab);
    let t0 = Instant::now();
    engine.feed(&tokens)?;
    Ok(n as f64 / t0.elapsed().as_secs_f64())
}

fn run_tg(engine: &mut InklingEngine, rng: &mut StdRng, depth: usize, n: usize, vocab: usize) -> Result<f64> {
    // Decode needs at least one token of context; llama-bench likewise
    // starts generation from a BOS token.
    seed_context(engine, rng, depth.max(1), vocab)?;
    let tokens = random_tokens(rng, n, vocab);
    let t0 = Instant::now();
    for &t in &tokens {
        // The device selects the next token; the logits stay on the GPU.
        engine.decode(t)?;
    }
    Ok(n as f64 / t0.elapsed().as_secs_f64())
}

fn mean_std(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = if xs.len() > 1 { xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0) } else { 0.0 };
    (mean, var.sqrt())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let longest = args.n_prompt.iter().chain(&args.n_gen).copied().max().unwrap_or(0);
    let deepest = args.n_depth.iter().copied().max().unwrap_or(0);
    let max_seq = args.max_seq_len.unwrap_or((deepest.max(1) + longest).max(1024));
    let mut engine = InklingEngine::load(&args.model, max_seq, args.prefill_chunk)?;
    let vocab = engine.config().text.unpadded_vocab_size;
    let mut rng = StdRng::seed_from_u64(args.seed);

    println!("| model | test | t/s |");
    println!("| --- | --: | --: |");
    for &depth in &args.n_depth {
        let suffix = if depth > 0 { format!(" @ d{depth}") } else { String::new() };
        let tests = args.n_prompt.iter().map(|&n| ("pp", n)).chain(args.n_gen.iter().map(|&n| ("tg", n)));
        for (kind, n) in tests {
            if n == 0 {
                continue;
            }
            let mut tps = Vec::with_capacity(args.reps);
            for rep in 0..args.warmup + args.reps {
                let v = match kind {
                    "pp" => run_pp(&mut engine, &mut rng, depth, n, vocab)?,
                    _ => run_tg(&mut engine, &mut rng, depth, n, vocab)?,
                };
                if rep >= args.warmup {
                    tps.push(v);
                }
            }
            let (mean, std) = mean_std(&tps);
            println!("| grout inkling-2-mini | {kind}{n}{suffix} | {mean:.2} ± {std:.2} |");
        }
    }
    Ok(())
}
