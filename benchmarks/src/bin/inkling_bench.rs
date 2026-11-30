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
//!
//! `--spec` instead runs greedy speculative decoding (DSpark, needs
//! `mtp.safetensors`) on copy-heavy agent prompts built from this repo's
//! sources (a rename across a file, quoting lines from tool output, a JSON
//! edit) plus one free-writing prompt, once per `--ngram` setting: `off`
//! (DSpark alone), `lN` (a suffix match of N tokens verifies a 16-token
//! n-gram copy), `pN` (one of N forces DSpark's leading drafts), or both
//! as `pN+lM`. Reported per
//! prompt: decode tokens/second, tokens per verify round, and the rounds
//! the n-gram drafter forced. Greedy outputs drift apart between settings
//! (16-row verifies round differently), so `--forced` teacher-forces them
//! all to one reference reply. `--temp T` samples instead (exact rejection
//! sampling; `plain` in `--ngram` is non-speculative decoding), with seed
//! `r` for rep `r` of every setting.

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

    /// Run speculative decoding on copy-heavy prompts (see the module doc).
    #[arg(long)]
    spec: bool,

    /// `--spec`: n-gram drafter settings to compare (see the module doc).
    /// `plain` decodes without speculation.
    #[arg(long, value_delimiter = ',', default_value = "off,l16")]
    ngram: Vec<String>,

    /// `--spec`: teacher-force every setting to one reference reply per
    /// prompt (DSpark alone, generated first), so they decode the same text.
    #[arg(long)]
    forced: bool,

    /// `--spec`: sampling temperature (0 = greedy). Rep `r` of every
    /// setting uses seed `r`, so settings sample the same noise (and, being
    /// exact, nearly the same text).
    #[arg(long, default_value_t = 0.0)]
    temp: f32,

    /// `--spec`: prompts to run (comma separated; default all).
    #[arg(long, value_delimiter = ',')]
    tasks: Vec<String>,

    /// Agentic modes to run (comma separated: replay, reuse).
    #[arg(long, value_delimiter = ',', default_value = "replay,reuse")]
    modes: Vec<String>,

    /// Depth sweep in one session (see `sweep_main`): fill to each `-d`
    /// depth in `--fill-piece` pieces (each piece timed: cold prefill t/s
    /// vs depth), and at each depth time an append of every `-p` size
    /// (feed + next token, as a reused agent session sees it). Appends stay
    /// in the context, so later depths include them.
    #[arg(long)]
    sweep: bool,

    /// `--sweep`: tokens per timed fill piece.
    #[arg(long, default_value_t = 16384)]
    fill_piece: usize,

    /// Load the DSpark draft head (prefill then also writes its context,
    /// as the server does by default).
    #[arg(long)]
    mtp: bool,
}

/// `--sweep`: one session filled to each depth of `-d` (ascending) with
/// timed pieces, and timed appends of each `-p` size at every depth.
fn sweep_main(args: &Args, engine: &mut InklingEngine, rng: &mut StdRng, vocab: usize) -> Result<()> {
    let mut depths = args.n_depth.clone();
    depths.sort_unstable();
    println!("| kind | tokens | at depth | ms | t/s |");
    println!("| --- | --: | --: | --: | --: |");
    engine.reset()?;
    for &d in &depths {
        while engine.pos() < d {
            let n = args.fill_piece.min(d - engine.pos());
            let at = engine.pos();
            let toks = random_tokens(rng, n, vocab);
            let t0 = Instant::now();
            engine.feed(&toks)?;
            let s = t0.elapsed().as_secs_f64();
            println!("| fill | {n} | {at} | {:.1} | {:.0} |", s * 1e3, n as f64 / s);
        }
        // `GROUT_BENCH_PROFILE=1`: profile only the appends at the deepest
        // depth (nsys --capture-range=cudaProfilerApi).
        let profile = std::env::var("GROUT_BENCH_PROFILE").is_ok_and(|v| v == "1") && Some(&d) == depths.last();
        if profile {
            cudarc::driver::profiler_start()?;
        }
        for &a in &args.n_prompt {
            for _ in 0..args.reps {
                let at = engine.pos();
                let toks = random_tokens(rng, a.max(1), vocab);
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

/// Copy-heavy prompts, as (name, user message).
fn spec_tasks() -> Result<Vec<(&'static str, String)>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let ngram_src = std::fs::read_to_string(root.join("src/inkling/ngram.rs"))?;
    let bench_src = std::fs::read_to_string(root.join("benchmarks/src/bin/inkling_bench.rs"))?;
    let bench_head: String = bench_src.lines().take(140).collect::<Vec<_>>().join("\n");
    let mut log = String::new();
    for i in 0..60 {
        let name = ["prefill_attention", "kv_conv_cache", "moe_up_nvfp4", "session_rollback", "dspark_draft"][i % 5];
        let status = if i % 13 == 7 { "FAILED" } else { "ok" };
        log.push_str(&format!("test inkling::{name}::case_{i:02} ... {status}\n"));
        if status == "FAILED" {
            log.push_str(&format!(
                "---- inkling::{name}::case_{i:02} stdout ----\nthread 'main' panicked at tests/inkling_kernels.rs:{}:9:\n\
                 assertion `left == right` failed: max abs err {:.4e} at row {}\n",
                200 + 7 * i,
                1.0e-3 * (i as f64 + 1.5),
                i * 3 % 17
            ));
        }
    }
    let mut json = String::from("{\n  \"servers\": [\n");
    for i in 0..24 {
        json.push_str(&format!(
            "    {{\"name\": \"node-{i:02}\", \"region\": \"{}\", \"gpus\": {}, \"status\": \"{}\", \"tags\": [\"inference\", \"{}\"]}}{}\n",
            ["us-west-2", "eu-central-1", "ap-northeast-1"][i % 3],
            [1, 2, 4, 8][i % 4],
            if i % 5 == 0 { "draining" } else { "active" },
            ["blackwell", "hopper"][i % 2],
            if i == 23 { "" } else { "," }
        ));
    }
    json.push_str("  ]\n}\n");
    Ok(vec![
        (
            "rename",
            format!(
                "Rename the type `NgramIndex` to `SuffixIndex` and the method `propose` to `draft` in this \
                 file. Output the complete updated file and nothing else.\n\n```rust\n{ngram_src}```"
            ),
        ),
        (
            "edit",
            format!(
                "Add a `--seed-offset` option (u64, default 0, added to `--seed`) to this program's `Args`. \
                 Output the complete updated code and nothing else.\n\n```rust\n{bench_head}\n```"
            ),
        ),
        (
            "quote",
            format!(
                "Here is the output of `cargo test`. Quote every failing test's full panic output verbatim, \
                 then list the names of the tests that passed.\n\n```\n{log}```"
            ),
        ),
        (
            "json",
            format!(
                "Set the status of every server in us-west-2 to \"maintenance\" and output the complete \
                 updated JSON and nothing else.\n\n```json\n{json}```"
            ),
        ),
        (
            "free",
            "Write a 500-word story about a lighthouse keeper who finds a mysterious radio.".to_string(),
        ),
    ])
}

fn spec_main(args: &Args, engine: &mut InklingEngine) -> Result<()> {
    engine.load_mtp()?;
    let hello = engine.encode(&engine.render_prompt("Hello"))?;
    engine.warm_spec_graphs(&hello)?;
    anyhow::ensure!(!(args.forced && args.temp > 0.0), "--forced is greedy only");
    let sampling = |rep: usize| {
        (args.temp > 0.0).then(|| grout::inkling::engine::SamplingParams {
            temperature: args.temp,
            seed: Some(rep as u64),
            ..Default::default()
        })
    };
    engine.set_reasoning_effort(0.0)?;
    let n_out = args.n_gen.iter().copied().max().unwrap_or(512).max(1);
    let tasks: Vec<_> = spec_tasks()?
        .into_iter()
        .filter(|(name, _)| args.tasks.is_empty() || args.tasks.iter().any(|t| t == name))
        .collect();
    println!("| task | prompt | ngram | out | tg t/s | tok/round | n-gram rounds | n-gram tok/round | same as first |");
    println!("| --- | --: | --: | --: | --: | --: | --: | --: | --- |");
    for (name, msg) in &tasks {
        let ids = engine.encode(&engine.render_prompt(msg))?;
        let mut first: Option<Vec<u32>> = None;
        engine.set_spec_reference(None);
        if args.forced {
            engine.set_ngram(None, None);
            engine.set_sampling(None);
            let r = engine.generate_ids_speculative(&ids, n_out)?;
            engine.set_spec_reference(Some(r.token_ids));
        }
        for setting in &args.ngram {
            let (mut pmin, mut long) = (None, None);
            engine.set_speculative(setting != "plain");
            for part in setting.split('+').filter(|p| *p != "off" && *p != "plain") {
                let n = part[1..].parse::<usize>().ok();
                match part.as_bytes()[0] {
                    b'p' => pmin = n,
                    b'l' => long = n,
                    _ => anyhow::bail!("bad --ngram setting `{setting}`"),
                }
            }
            engine.set_ngram(pmin, long);
            let min = setting;
            let mut tps = Vec::new();
            let mut last = None;
            for rep in 0..args.warmup + args.reps {
                // Marks GROUT_MTP_TRACE round lines on stderr.
                eprintln!("bench-run {name} {setting} {rep}");
                // Keep the prompt's caches; only the reply is rolled back.
                engine.set_sampling(sampling(rep));
                let o = engine.generate_ids(&ids, n_out)?;
                if rep >= args.warmup {
                    tps.push(o.decode_tps());
                }
                last = Some(o);
            }
            let o = last.expect("at least one rep");
            let (tg, sd) = mean_std(&tps);
            let per = |acc: usize, r: usize| if r == 0 { 0.0 } else { (acc + r) as f64 / r as f64 };
            let same = match &first {
                None => {
                    first = Some(o.token_ids.clone());
                    "-".to_string()
                }
                Some(f) => {
                    let lcp = f.iter().zip(&o.token_ids).take_while(|(a, b)| a == b).count();
                    if lcp == f.len() && lcp == o.token_ids.len() { "yes".into() } else { format!("first {lcp}") }
                }
            };
            println!(
                "| {name} | {} | {min} | {} | {tg:.1} ± {sd:.1} | {:.2} | {} | {:.2} | {same} |",
                ids.len(),
                o.token_ids.len(),
                per(o.spec_accepted, o.spec_rounds),
                o.spec_ngram_rounds,
                per(o.spec_ngram_accepted, o.spec_ngram_rounds),
            );
            if let Ok(dir) = std::env::var("INKLING_BENCH_DUMP") {
                let ids_s: Vec<String> = ids.iter().map(|t| t.to_string()).collect();
                let out_s: Vec<String> = o.token_ids.iter().map(|t| t.to_string()).collect();
                std::fs::write(
                    format!("{dir}/{name}_{min}.txt"),
                    format!("{}\n{}\n", ids_s.join(" "), out_s.join(" ")),
                )?;
            }
            if std::env::var("INKLING_BENCH_SHOW").is_ok() {
                eprintln!("--- {name} ngram={min}:\n{}\n---", o.text);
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
    let needed = if args.spec {
        16384
    } else if args.sweep {
        let appends: usize = args.n_prompt.iter().map(|&a| a.max(1)).sum::<usize>() * args.reps * args.n_depth.len();
        deepest + appends + 16
    } else if args.agentic {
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
    if args.mtp && !args.spec {
        engine.load_mtp()?;
    }
    if args.sweep {
        return sweep_main(&args, &mut engine, &mut rng, vocab);
    }
    if args.spec {
        return spec_main(&args, &mut engine);
    }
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
