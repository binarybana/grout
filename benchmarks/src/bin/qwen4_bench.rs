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
//! `--spec`: MTP speculative decoding vs plain on real text (random ids
//! give the drafter nothing to predict). For every `-d` depth and class
//! (`--classes`, default `code,prose`): a chat prompt whose user turn holds
//! `d` tokens of a class document (repo Rust sources / the Inkling notes)
//! plus a class task, then `-n` generated tokens, plain
//! (`generate_ids_streaming`, decode graphs) and speculative
//! (`generate_spec_streaming`), alternating ABBA over `--reps`. Reports
//! decode t/s of both, the ratio and the spec statistics.
//! (`--forced` is reserved.)
//!
//! `--text FILE[,FILE..]`: reproducible prefill (Phase P). The files are
//! encoded and concatenated into one fixed token stream (repeated if too
//! short); `ppN @ dD` fills `stream[..D]` (untimed) and times
//! `stream[D..D + N]`, the same tokens every repetition (the warm-up
//! repetitions pull their engram rows into the page cache); `--engram-mem` gathers them into
//! host memory up front and the engine copies from there (no IO in the timed
//! runs: a cold row reads a 4 KiB page, so 64K tokens touch ~4 GiB of page
//! cache, and the 19 GiB table competes with the weights' page cache and other
//! processes). Besides wall t/s it reports the spread
//! (max - min over mean), the GPU-only rate (CUDA events per chunk, inputs
//! copied to last kernel) and the host engram gather per chunk. Load average
//! and IO pressure are printed before and after.

use anyhow::{Context, Result, bail};
use clap::Parser;
use grout::inkling::engine::SamplingParams;
use grout::qwen4::Qwen4Engine;
use grout::qwen4::engine::{LoadOpts, SpecStats};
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

    /// MTP speculative decoding vs plain on real text (module doc).
    #[arg(long)]
    spec: bool,

    /// `--spec`: prompt classes.
    #[arg(long, value_delimiter = ',', default_value = "code,prose")]
    classes: Vec<String>,

    /// `--spec`: deterministic draft policy.
    #[arg(long)]
    deterministic: bool,

    /// Require the MTP draft layer (on by default when it fits: prefill
    /// then also writes the draft cache, as the CLI and server do; `tgN`
    /// stays plain decoding, `--spec` speculates).
    #[arg(long, overrides_with = "no_mtp")]
    mtp: bool,

    /// Without the MTP draft layer.
    #[arg(long, overrides_with = "mtp")]
    no_mtp: bool,

    /// Phase S: teacher-force a reference reply (not implemented yet).
    #[arg(long)]
    forced: bool,

    /// `--spec`: speculative arms run against plain in one ABBA order
    /// (comma separated). An arm is `policy` (the defaults), `kN` (fixed
    /// depth N: `GROUT_QWEN4_SPEC_K=N`) or `VAR=VAL[+VAR=VAL..]` (env set
    /// for that arm's runs only).
    #[arg(long, value_delimiter = ',', default_value = "policy")]
    arms: Vec<String>,

    /// Reproducible prefill on a fixed real-text token stream (module doc).
    #[arg(long, value_delimiter = ',')]
    text: Vec<PathBuf>,

    /// `--text`: gather the stream's engram rows into host memory first
    /// (no page-cache / disk reads in the timed runs; module doc).
    #[arg(long)]
    engram_mem: bool,
}

/// The `--text` token stream, at least `need` tokens long.
fn text_stream(engine: &Qwen4Engine, files: &[PathBuf], need: usize) -> Result<Vec<u32>> {
    let mut one = Vec::new();
    for f in files {
        let s = std::fs::read_to_string(f).with_context(|| format!("failed to read {}", f.display()))?;
        one.extend(engine.encode(&s)?);
    }
    anyhow::ensure!(!one.is_empty(), "--text: no tokens");
    let mut out = Vec::with_capacity(need);
    while out.len() < need {
        out.extend_from_slice(&one[..one.len().min(need - out.len())]);
    }
    eprintln!("qwen4_bench: text stream {} tokens ({} distinct before repeating)", out.len(), one.len());
    Ok(out)
}

fn machine_load() -> String {
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    let io = std::fs::read_to_string("/proc/pressure/io").unwrap_or_default();
    let full = io.lines().find(|l| l.starts_with("full")).unwrap_or("").replace("full ", "");
    format!("load {} | io full {}", load.split_whitespace().take(3).collect::<Vec<_>>().join(" "), full)
}

/// `ppN @ dD` on the text stream: (wall t/s, gpu-only t/s, gather ms per chunk).
fn run_pp_text(engine: &mut Qwen4Engine, stream: &[u32], depth: usize, n: usize) -> Result<(f64, f64, f64)> {
    engine.reset()?;
    if depth > 0 {
        engine.feed(&stream[..depth])?;
    }
    engine.reset_chunk_timing();
    let t0 = Instant::now();
    engine.feed(&stream[depth..depth + n])?;
    let wall = t0.elapsed().as_secs_f64();
    let tm = engine.chunk_timing();
    Ok((n as f64 / wall, n as f64 / (tm.gpu_ms / 1e3), tm.gather_s * 1e3 / tm.chunks.max(1) as f64))
}

fn text_main(args: &Args, engine: &mut Qwen4Engine) -> Result<()> {
    let deepest = args.n_depth.iter().copied().max().unwrap_or(0);
    let longest = args.n_prompt.iter().copied().max().unwrap_or(0);
    let stream = text_stream(engine, &args.text, deepest + longest)?;
    println!("before: {}", machine_load());
    println!("| model | test | t/s | spread | gpu t/s | gather ms/chunk | runs |");
    println!("| --- | --- | --: | --: | --: | --: | --- |");
    for &depth in &args.n_depth {
        let suffix = if depth > 0 { format!(" @ d{depth}") } else { String::new() };
        for &n in args.n_prompt.iter().filter(|&&n| n > 0) {
            if args.engram_mem {
                engine.engram_preload(&stream[..depth + n]);
            }
            let (mut wall, mut gpu, mut gather) = (Vec::new(), Vec::new(), Vec::new());
            for rep in 0..args.warmup + args.reps {
                let (w, g, ga) = run_pp_text(engine, &stream, depth, n)?;
                if rep >= args.warmup {
                    wall.push(w);
                    gpu.push(g);
                    gather.push(ga);
                }
            }
            let (mean, std) = mean_std(&wall);
            let lo = wall.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = wall.iter().copied().fold(0.0, f64::max);
            let runs = wall.iter().map(|v| format!("{v:.0}")).collect::<Vec<_>>().join(" ");
            println!(
                "| grout qwen4-35b-a3b | pp{n}{suffix} | {mean:.2} ± {std:.2} | {:.1}% | {:.2} | {:.2} | {runs} |",
                100.0 * (hi - lo) / mean,
                mean_std(&gpu).0,
                mean_std(&gather).0
            );
        }
    }
    println!("after: {}", machine_load());
    Ok(())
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

/// Class document text (repo files) and task.
fn class_doc(class: &str) -> Result<(String, &'static str)> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let (files, task): (&[&str], &str) = match class {
        "code" => (
            &["src/qwen4/engine.rs", "src/qwen4/qsa.rs", "src/qwen4/gdn.rs", "src/qwen4/moe.rs", "src/inkling/engine.rs", "src/inkling/dspark.rs"],
            "Write a Python function that parses a CSV file with a header row and returns a list of dicts. Include type hints, a docstring and unit tests.",
        ),
        "prose" => (
            &["src/inkling/TODO.md", "plans/done/PLAN_QWEN4.md", "README.md"],
            "Write a short story about a lighthouse keeper who finds a message in a bottle.",
        ),
        "chat" => (
            &["plans/done/PLAN_QWEN4.md", "src/inkling/TODO.md"],
            "What are the main differences between TCP and UDP, and when would you use each? Answer with a short comparison.",
        ),
        c => bail!("unknown class {c}"),
    };
    let mut s = String::new();
    for f in files {
        s += &std::fs::read_to_string(root.join(f)).with_context(|| f.to_string())?;
    }
    Ok((s, task))
}

/// Chat prompt with `depth` tokens of the class document before the task.
fn spec_prompt(engine: &Qwen4Engine, class: &str, depth: usize) -> Result<Vec<u32>> {
    let (doc, task) = class_doc(class)?;
    let mut doc_ids = engine.encode(&doc)?;
    while doc_ids.len() < depth {
        let again = doc_ids.clone();
        doc_ids.extend(again);
    }
    doc_ids.truncate(depth);
    let ctx = grout::tok::TokenizerExt::decode_ids(engine.tokenizer(), &doc_ids, false).map_err(|e| anyhow::anyhow!("{e}"))?;
    let user = if depth > 0 { format!("Here is some unrelated reference material:\n\n{ctx}\n\n---\n\n{task}") } else { task.to_string() };
    engine.encode(&engine.render_prompt(&user, "off"))
}

/// Env settings of a `--arms` entry.
fn arm_env(arm: &str) -> Result<Vec<(String, String)>> {
    if arm == "policy" {
        return Ok(Vec::new());
    }
    if let Some(k) = arm.strip_prefix('k').filter(|k| k.parse::<usize>().is_ok()) {
        return Ok(vec![("GROUT_QWEN4_SPEC_K".into(), k.into())]);
    }
    arm.split('+')
        .map(|kv| kv.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())).with_context(|| format!("bad arm {arm}")))
        .collect()
}

fn add_stats(st: &mut SpecStats, x: &SpecStats) {
    for i in 0..x.rounds.len() {
        st.rounds[i] += x.rounds[i];
        st.tested[i] += x.tested[i];
        st.ok[i] += x.ok[i];
        st.cum_n[i] += x.cum_n[i];
        st.cum_ok[i] += x.cum_ok[i];
    }
    st.drafted += x.drafted;
    st.tokens += x.tokens;
    st.draft_s += x.draft_s;
    st.verify_s += x.verify_s;
    st.extend_s += x.extend_s;
}

fn spec_main(args: &Args, engine: &mut Qwen4Engine) -> Result<()> {
    anyhow::ensure!(engine.spec_enabled(), "speculative decoding is not available");
    engine.set_deterministic(args.deterministic);
    let n = args.n_gen.iter().copied().max().unwrap_or(128);
    let arms: Vec<(String, Vec<(String, String)>)> = args.arms.iter().map(|a| Ok((a.clone(), arm_env(a)?))).collect::<Result<_>>()?;
    let all_vars: Vec<String> = arms.iter().flat_map(|(_, e)| e.iter().map(|(k, _)| k.clone())).collect();
    let base: Vec<(String, Option<String>)> = all_vars.iter().map(|k| (k.clone(), std::env::var(k).ok())).collect();
    // SAFETY (env): the bench is single-threaded while it switches arms.
    let set_arm = |env: &[(String, String)]| {
        for (k, v) in &base {
            match v {
                Some(v) => unsafe { std::env::set_var(k, v) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
        for (k, v) in env {
            unsafe { std::env::set_var(k, v) };
        }
    };
    println!("| test | plain t/s | spec t/s | ratio | spec stats |");
    println!("| --- | --: | --: | --: | --- |");
    for &depth in &args.n_depth {
        for class in &args.classes {
            let ids = spec_prompt(engine, class, depth)?;
            // Arm 0 = plain, 1.. = spec arms; ABBA: reversed on odd reps.
            let na = arms.len() + 1;
            let mut tps: Vec<Vec<f64>> = vec![Vec::new(); na];
            let mut st: Vec<SpecStats> = vec![SpecStats::default(); na];
            for rep in 0..args.warmup + args.reps {
                let order: Vec<usize> = if rep % 2 == 0 { (0..na).collect() } else { (0..na).rev().collect() };
                for a in order {
                    engine.set_sampling(sampling(args, rep));
                    let out = if a > 0 {
                        set_arm(&arms[a - 1].1);
                        let o = engine.generate_spec_streaming(&ids, n, |_| true);
                        set_arm(&[]);
                        o?
                    } else {
                        engine.reset()?;
                        engine.generate_ids_streaming(&ids, n, |_| true)?
                    };
                    if rep >= args.warmup {
                        tps[a].push(out.decode_tps());
                        if let Some(x) = &out.spec {
                            add_stats(&mut st[a], x);
                        }
                    }
                }
            }
            let (pm, ps) = mean_std(&tps[0]);
            let tag = if args.temp > 0.0 { format!(" T{}", args.temp) } else { String::new() };
            for a in 1..na {
                let (sm, ss) = mean_std(&tps[a]);
                let arm = if arms.len() > 1 || arms[0].0 != "policy" { format!(" [{}]", arms[a - 1].0) } else { String::new() };
                println!(
                    "| {class} tg{n} @ d{depth}{tag}{arm} (prompt {}) | {pm:.1} ± {ps:.1} | {sm:.1} ± {ss:.1} | {:.3} | {} |",
                    ids.len(),
                    sm / pm,
                    st[a].line()
                );
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.forced {
        bail!("--forced is not implemented");
    }
    let longest = args.n_prompt.iter().chain(&args.n_gen).copied().max().unwrap_or(0);
    let deepest = args.n_depth.iter().copied().max().unwrap_or(0);
    let needed = if args.sweep {
        let per = args.n_prompt.iter().sum::<usize>() + args.n_gen.iter().sum::<usize>();
        deepest.max(1) + per * args.reps * args.n_depth.len() + 16
    } else {
        deepest.max(1) + longest
    };
    let needed = if args.spec { needed + 1024 } else { needed };
    let max_seq = args.max_seq_len.unwrap_or(needed.max(1024).next_multiple_of(1024));
    let mtp = if args.spec { grout::qwen4::engine::MtpMode::On } else { LoadOpts::mtp_from_flags(args.mtp, args.no_mtp)? };
    anyhow::ensure!(!(args.spec && args.no_mtp), "--spec needs the MTP layer (drop --no-mtp)");
    let opts = LoadOpts { mtp, ..LoadOpts::from_env()? };
    let mut engine = Qwen4Engine::load_with(&args.model, max_seq, args.prefill_chunk, opts)?;
    if args.spec {
        engine.set_presence_penalty(args.presence);
        return spec_main(&args, &mut engine);
    }
    engine.set_presence_penalty(args.presence);
    if !args.text.is_empty() {
        return text_main(&args, &mut engine);
    }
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
