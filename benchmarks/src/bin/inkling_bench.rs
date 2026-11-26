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
//!
//! `--agentic` instead runs agent-style sessions: start from `-d` tokens of
//! context, then `--turns` turns of "append `-p` tokens (a tool result),
//! generate `-n` (greedy, EOS ignored)". Two modes (`--modes`):
//! - `replay`: reset and re-feed the whole history every turn, which is what
//!   `InklingEngine::generate_ids` does today.
//! - `reuse`: keep the caches and feed only the new tokens (the previous
//!   turn's last generated token plus the appended ones).
//! Reported per turn: time to first token (prefill + first selection), the
//! appended tokens per second of that prefill, decode tokens/second, and
//! the whole turn's wall time.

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

    /// Run agent-style multi-turn sessions instead of pp/tg tests.
    #[arg(long)]
    agentic: bool,

    /// Turns per agentic session.
    #[arg(long, default_value_t = 8)]
    turns: usize,

    /// Agentic modes to run (comma separated: replay, reuse).
    #[arg(long, value_delimiter = ',', default_value = "replay,reuse")]
    modes: Vec<String>,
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

/// Per-turn timings of one agentic session.
#[derive(Default)]
struct TurnStats {
    ttft_ms: Vec<f64>,
    /// Appended tokens per second of prefill (time to first token).
    append_tps: Vec<f64>,
    decode_tps: Vec<f64>,
    turn_ms: Vec<f64>,
}

struct Agentic {
    depth: usize,
    append: usize,
    n_out: usize,
    turns: usize,
    reuse: bool,
}

fn run_agentic(engine: &mut InklingEngine, rng: &mut StdRng, a: &Agentic, vocab: usize, stats: &mut TurnStats) -> Result<()> {
    // Turn 0's "tool result" is the starting context plus its first append;
    // the starting context is fed untimed in reuse mode (it would be cached
    // from earlier turns in a real session).
    let mut history = random_tokens(rng, a.depth, vocab);
    engine.reset()?;
    if a.reuse && !history.is_empty() {
        engine.feed(&history)?;
    }
    // In reuse mode, tokens fed so far are `history[..fed]`; the last
    // generated token of a turn is never fed until the next turn.
    let mut fed = history.len();
    for _ in 0..a.turns {
        history.extend(random_tokens(rng, a.append.max(1), vocab));
        let t0 = Instant::now();
        if a.reuse {
            engine.feed(&history[fed..])?;
        } else {
            engine.reset()?;
            engine.feed(&history)?;
        }
        let mut next = engine.next_token()?;
        let ttft = t0.elapsed();
        history.push(next);
        let t1 = Instant::now();
        for _ in 1..a.n_out {
            next = engine.decode(next)?;
            history.push(next);
        }
        let decode = t1.elapsed();
        // Everything but the last generated token is now in the caches.
        fed = history.len() - 1;
        stats.ttft_ms.push(ttft.as_secs_f64() * 1e3);
        stats.append_tps.push(a.append as f64 / ttft.as_secs_f64());
        if a.n_out > 1 {
            stats.decode_tps.push((a.n_out - 1) as f64 / decode.as_secs_f64());
        }
        stats.turn_ms.push((ttft + decode).as_secs_f64() * 1e3);
    }
    Ok(())
}

fn agentic_main(args: &Args, engine: &mut InklingEngine, rng: &mut StdRng, vocab: usize) -> Result<()> {
    for m in &args.modes {
        anyhow::ensure!(m == "replay" || m == "reuse", "unknown agentic mode `{m}` (replay, reuse)");
    }
    println!("| model | test | mode | TTFT ms | append t/s | tg t/s | turn ms | session s |");
    println!("| --- | --- | --- | --: | --: | --: | --: | --: |");
    for &depth in &args.n_depth {
        for &append in &args.n_prompt {
            for &n_out in &args.n_gen {
                for mode in &args.modes {
                    let a = Agentic { depth, append, n_out: n_out.max(1), turns: args.turns, reuse: mode == "reuse" };
                    let mut stats = TurnStats::default();
                    for rep in 0..args.warmup + args.reps {
                        let mut s = TurnStats::default();
                        run_agentic(engine, rng, &a, vocab, &mut s)?;
                        if rep >= args.warmup {
                            stats.ttft_ms.extend(s.ttft_ms);
                            stats.append_tps.extend(s.append_tps);
                            stats.decode_tps.extend(s.decode_tps);
                            stats.turn_ms.extend(s.turn_ms);
                        }
                    }
                    let (ttft, ttft_sd) = mean_std(&stats.ttft_ms);
                    let (app, _) = mean_std(&stats.append_tps);
                    let (tg, _) = if stats.decode_tps.is_empty() { (0.0, 0.0) } else { mean_std(&stats.decode_tps) };
                    let (turn, _) = mean_std(&stats.turn_ms);
                    let session_s = turn * args.turns as f64 / 1e3;
                    println!(
                        "| grout inkling-2-mini | d{depth} +{append}/{n_out} x{} | {mode} | {ttft:.1} ± {ttft_sd:.1} | {app:.0} | {tg:.2} | {turn:.1} | {session_s:.2} |",
                        args.turns
                    );
                }
            }
        }
    }
    Ok(())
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
    let needed = if args.agentic {
        let turn = args.n_prompt.iter().copied().max().unwrap_or(0).max(1)
            + args.n_gen.iter().copied().max().unwrap_or(0).max(1);
        deepest + args.turns * turn
    } else {
        deepest.max(1) + longest
    };
    let max_seq = args.max_seq_len.unwrap_or(needed.max(1024));
    let mut engine = InklingEngine::load(&args.model, max_seq, args.prefill_chunk)?;
    let vocab = engine.config().text.unpadded_vocab_size;
    let mut rng = StdRng::seed_from_u64(args.seed);
    if args.agentic {
        return agentic_main(&args, &mut engine, &mut rng, vocab);
    }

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
