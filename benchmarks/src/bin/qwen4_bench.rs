//! llama-bench-style throughput benchmark for the Qwen4-35B-A3B engine
//! (clone of `inkling_bench`, PLAN_NEXT §1.2).
//!
//! - `ppN`: prefill N uniformly random token ids, timed end to end.
//! - `tgN`: N single-token decode steps (`Qwen4Engine::decode`: forward +
//!   next-token selection, as generation does), each step fed the token the
//!   engine picked (EOS ignored), so the engram rows and routing are those
//!   of a real generation. `--temp T` samples (Qwen defaults top-k 20,
//!   top-p 0.95) with seed `rep`; greedy otherwise.
//! - `@ dD`: D random tokens are prefilled (untimed) before the test.
//!
//! Each test runs `--warmup` discarded repetitions, then `--reps` measured
//! ones, and reports mean ± stddev tokens/second.
//!
//! `--sweep`: one session filled to each `-d` depth in `--fill-piece`
//! pieces (cold prefill t/s vs depth); at each depth time a `tgN` for every
//! `-n` (and an append of every `-p`). `GROUT_BENCH_PROFILE=1` wraps the
//! deepest depth's tests in cudaProfilerStart/Stop (nsys
//! `--capture-range=cudaProfilerApi`).
//!
//! `--spec` / `--forced` are reserved for Phase S (speculative decoding).

use anyhow::{Result, bail};
use clap::Parser;
use grout::inkling::engine::SamplingParams;
use grout::qwen4::Qwen4Engine;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(about = "llama-bench-style pp/tg benchmark for Qwen4-35B-A3B")]
struct Args {
    #[arg(long, default_value = "../hf_models/qwen4_35b_a3b_nvfp4")]
    model: PathBuf,

    /// Prompt lengths to test (comma separated; empty or 0 to skip).
    #[arg(short = 'p', long, value_delimiter = ',', default_value = "2048")]
    n_prompt: Vec<usize>,

    /// Decode lengths to test (comma separated; 0 to skip).
    #[arg(short = 'n', long, value_delimiter = ',', default_value = "128")]
    n_gen: Vec<usize>,

    /// Context depths to run every test at (comma separated).
    #[arg(short = 'd', long, value_delimiter = ',', default_value = "0")]
    n_depth: Vec<usize>,

    #[arg(short = 'r', long, default_value_t = 3)]
    reps: usize,

    #[arg(long, default_value_t = 1)]
    warmup: usize,

    /// Prefill chunk size (tokens per forward pass).
    #[arg(long, default_value_t = 2048)]
    prefill_chunk: usize,

    /// KV-cache capacity; defaults to the largest depth + test length.
    #[arg(long)]
    max_seq_len: Option<usize>,

    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Decode sampling temperature (0 = greedy); top-k 20, top-p 0.95.
    #[arg(long, default_value_t = 0.0)]
    temp: f32,

    /// Presence penalty during decode.
    #[arg(long, default_value_t = 0.0)]
    presence: f32,

    /// Depth sweep in one session (see the module doc).
    #[arg(long)]
    sweep: bool,

    /// `--sweep`: tokens per timed fill piece.
    #[arg(long, default_value_t = 16384)]
    fill_piece: usize,

    /// Phase S: speculative decoding (not implemented yet).
    #[arg(long)]
    spec: bool,

    /// Phase S: teacher-force a reference reply (not implemented yet).
    #[arg(long)]
    forced: bool,
}

fn random_tokens(rng: &mut StdRng, n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|_| rng.gen_range(0..vocab) as u32).collect()
}

fn seed_context(engine: &mut Qwen4Engine, rng: &mut StdRng, depth: usize, vocab: usize) -> Result<()> {
    engine.reset()?;
    if depth > 0 {
        engine.feed(&random_tokens(rng, depth, vocab))?;
    }
    Ok(())
}

fn run_pp(engine: &mut Qwen4Engine, rng: &mut StdRng, depth: usize, n: usize, vocab: usize) -> Result<f64> {
    seed_context(engine, rng, depth, vocab)?;
    let tokens = random_tokens(rng, n, vocab);
    let t0 = Instant::now();
    engine.feed(&tokens)?;
    Ok(n as f64 / t0.elapsed().as_secs_f64())
}

/// `n` decode steps from the current state; returns tokens/second.
fn decode_n(engine: &mut Qwen4Engine, rng: &mut StdRng, n: usize, vocab: usize) -> Result<f64> {
    engine.clear_generated();
    let mut tok = rng.gen_range(0..vocab) as u32;
    let t0 = Instant::now();
    for _ in 0..n {
        tok = engine.decode(tok)?;
    }
    Ok(n as f64 / t0.elapsed().as_secs_f64())
}

fn run_tg(engine: &mut Qwen4Engine, rng: &mut StdRng, depth: usize, n: usize, vocab: usize) -> Result<f64> {
    seed_context(engine, rng, depth.max(1), vocab)?;
    decode_n(engine, rng, n, vocab)
}

fn sampling(args: &Args, rep: usize) -> Option<SamplingParams> {
    (args.temp > 0.0).then_some(SamplingParams {
        temperature: args.temp,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        seed: Some(rep as u64),
    })
}

fn sweep_main(args: &Args, engine: &mut Qwen4Engine, rng: &mut StdRng, vocab: usize) -> Result<()> {
    let mut depths = args.n_depth.clone();
    depths.sort_unstable();
    println!("| kind | tokens | at depth | ms | t/s |");
    println!("| --- | --: | --: | --: | --: |");
    engine.reset()?;
    for &d in &depths {
        while engine.pos() < d.max(1) {
            let n = args.fill_piece.min(d.max(1) - engine.pos());
            let at = engine.pos();
            let toks = random_tokens(rng, n, vocab);
            let t0 = Instant::now();
            engine.feed(&toks)?;
            let s = t0.elapsed().as_secs_f64();
            println!("| fill | {n} | {at} | {:.1} | {:.0} |", s * 1e3, n as f64 / s);
        }
        let profile = std::env::var("GROUT_BENCH_PROFILE").is_ok_and(|v| v == "1") && Some(&d) == depths.last();
        if profile {
            cudarc::driver::profiler_start()?;
        }
        for (rep, _) in (0..args.reps).enumerate() {
            engine.set_sampling(sampling(args, rep));
            for &n in args.n_gen.iter().filter(|&&n| n > 0) {
                let at = engine.pos();
                let tps = decode_n(engine, rng, n, vocab)?;
                println!("| tg | {n} | {at} | {:.1} | {tps:.1} |", n as f64 / tps * 1e3);
            }
            for &a in args.n_prompt.iter().filter(|&&a| a > 0) {
                let at = engine.pos();
                let toks = random_tokens(rng, a, vocab);
                let t0 = Instant::now();
                engine.feed(&toks)?;
                let _ = engine.next_token()?;
                let s = t0.elapsed().as_secs_f64();
                println!("| append | {a} | {at} | {:.1} | {:.0} |", s * 1e3, a as f64 / s);
            }
        }
        if profile {
            cudarc::driver::profiler_stop()?;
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
    if args.spec || args.forced {
        bail!("--spec / --forced: speculative decoding is Phase S (not implemented)");
    }
    let longest = args.n_prompt.iter().chain(&args.n_gen).copied().max().unwrap_or(0);
    let deepest = args.n_depth.iter().copied().max().unwrap_or(0);
    let needed = if args.sweep {
        let per = args.n_prompt.iter().sum::<usize>() + args.n_gen.iter().sum::<usize>();
        deepest.max(1) + per * args.reps * args.n_depth.len() + 16
    } else {
        deepest.max(1) + longest
    };
    let max_seq = args.max_seq_len.unwrap_or(needed.max(1024).next_multiple_of(1024));
    let mut engine = Qwen4Engine::load(&args.model, max_seq, args.prefill_chunk)?;
    engine.set_presence_penalty(args.presence);
    // Random ids over the regular (non-added) vocabulary.
    let vocab = engine.tokenizer().get_vocab_size(false);
    let mut rng = StdRng::seed_from_u64(args.seed);
    if args.sweep {
        return sweep_main(&args, &mut engine, &mut rng, vocab);
    }

    println!("| model | test | t/s |");
    println!("| --- | --- | --: |");
    for &depth in &args.n_depth {
        let suffix = if depth > 0 { format!(" @ d{depth}") } else { String::new() };
        let tests = args.n_prompt.iter().map(|&n| ("pp", n)).chain(args.n_gen.iter().map(|&n| ("tg", n)));
        for (kind, n) in tests {
            if n == 0 {
                continue;
            }
            let mut tps = Vec::with_capacity(args.reps);
            for rep in 0..args.warmup + args.reps {
                engine.set_sampling(sampling(&args, rep));
                let v = match kind {
                    "pp" => run_pp(&mut engine, &mut rng, depth, n, vocab)?,
                    _ => run_tg(&mut engine, &mut rng, depth, n, vocab)?,
                };
                if rep >= args.warmup {
                    tps.push(v);
                }
            }
            let (mean, std) = mean_std(&tps);
            let tag = if args.temp > 0.0 { format!(" T{}", args.temp) } else { String::new() };
            println!("| grout qwen4-35b-a3b | {kind}{n}{suffix}{tag} | {mean:.2} ± {std:.2} |");
        }
    }
    Ok(())
}
