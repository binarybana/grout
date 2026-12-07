//! Phase S gates of MTP speculative decoding (PLAN_NEXT §S gate):
//!
//! ```text
//! gpu-run -m "qwen4 spec gate" -M 18 -- target/release/examples/qwen4_spec [-n 256] [--temp 1]
//! GROUT_QWEN4_SPEC_K=0 ...   # k = 0 rounds: must be byte-identical to plain
//! ```
//! For every prompt of `--prompts` (default `src/qwen4/testdata/spec_prompts.json`,
//! `[class, text]` pairs) in one process: plain decode (`generate_ids_streaming`)
//! and speculative decode (`generate_spec_streaming`), same sampling (greedy,
//! or `--temp` with seed `--seed + prompt index`). Reports the first
//! divergence with the plain decode logit gap there (plain's own logits
//! after the common prefix: plain token vs spec token, and the spec token's
//! rank; greedy plain picks the max, so the gap is >= 0), the
//! spec statistics per class (acceptance by depth, tokens per round) and
//! decode t/s of both (eager-ish loop; `qwen4_bench --spec` measures speed).

use anyhow::{Context, Result};
use clap::Parser;
use grout::inkling::engine::SamplingParams;
use grout::qwen4::Qwen4Engine;
use grout::qwen4::engine::{LoadOpts, SpecStats};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/qwen4_35b_a3b_nvfp4")]
    model: PathBuf,
    #[arg(long, default_value = "src/qwen4/testdata/spec_prompts.json")]
    prompts: PathBuf,
    /// Tokens per reply.
    #[arg(short = 'n', long, default_value_t = 256)]
    n: usize,
    /// Reasoning effort of the chat template (`off` = no thinking).
    #[arg(long, default_value = "off")]
    effort: String,
    /// Only prompts of this class (code / chat / prose).
    #[arg(long)]
    class: Option<String>,
    /// Sampling temperature (0 = greedy; else top-k 20, top-p 0.95).
    #[arg(long, default_value_t = 0.0)]
    temp: f32,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long, default_value_t = 32768)]
    max_seq: usize,
    /// Skip the divergence gap analysis.
    #[arg(long)]
    no_gap: bool,
    /// Rollback exactness test instead (module doc), over this many
    /// positions of each prompt's plain greedy reply.
    #[arg(long)]
    rollback: Option<usize>,
}

/// FNV-1a over the bits of a logits row.
fn hash(l: &[f32]) -> u64 {
    l.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01b3))
}

/// Rollback exactness: with the plain greedy reply `x`, three ring-verify
/// runs from the prefilled prompt, every verify 4 rows:
/// - A: `[x_i, junk, junk, junk]`, commit 1 row per verify;
/// - B: `[x_i, x_i+1, x_i+2, x_i+3]`, commit 1;
/// - C: `[x_i .. x_i+c-1, junk..]` with c cycling 1..=4, commit c.
///
/// Rows are computed independently by every multi-row kernel, so the row-0
/// logits of A and B must be bit-identical at every position (a rejected
/// row leaves no trace in the rings / caches), and C's rows must match B's
/// row 0 at the same position. Returns the mismatch counts (A vs B, C vs B).
fn rollback(e: &mut Qwen4Engine, ids: &[u32], x: &[u32], n: usize, seed: u64) -> Result<(usize, usize, usize)> {
    use grout::qwen4::config::VOCAB;
    let n = n.min(x.len().saturating_sub(4));
    let mut rng = seed;
    let mut junk = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 33) % 150000) as u32
    };
    let mut run = |e: &mut Qwen4Engine, mode: u8| -> Result<Vec<u64>> {
        e.reset()?;
        e.clear_generated();
        e.prefill(ids)?;
        let mut h = vec![0u64; n];
        let (mut i, mut c) = (0, 0);
        while i < n {
            let (toks, commit): (Vec<u32>, usize) = match mode {
                0 => (vec![x[i], junk(), junk(), junk()], 1),
                1 => (x[i..i + 4].to_vec(), 1),
                _ => {
                    c = c % 4 + 1;
                    let c = c.min(n - i);
                    let mut t = x[i..i + c].to_vec();
                    while t.len() < 4 {
                        t.push(junk());
                    }
                    (t, c)
                }
            };
            let l = e.verify_commit(&toks, commit)?;
            for r in 0..commit {
                h[i + r] = hash(&l[r * VOCAB..(r + 1) * VOCAB]);
            }
            i += commit;
        }
        Ok(h)
    };
    let a = run(e, 0)?;
    let b = run(e, 1)?;
    let c = run(e, 2)?;
    let ab = a.iter().zip(&b).filter(|(p, q)| p != q).count();
    let cb = c.iter().zip(&b).filter(|(p, q)| p != q).count();
    Ok((ab, cb, n))
}

fn add(a: &mut SpecStats, b: &SpecStats) {
    for i in 0..a.rounds.len() {
        a.rounds[i] += b.rounds[i];
        a.tested[i] += b.tested[i];
        a.ok[i] += b.ok[i];
        a.cum_n[i] += b.cum_n[i];
        a.cum_ok[i] += b.cum_ok[i];
    }
    a.tokens += b.tokens;
    a.draft_s += b.draft_s;
    a.verify_s += b.verify_s;
    a.extend_s += b.extend_s;
    a.drafted += b.drafted;
}

fn main() -> Result<()> {
    let args = Args::parse();
    let prompts: Vec<(String, String)> =
        serde_json::from_str(&std::fs::read_to_string(&args.prompts).with_context(|| args.prompts.display().to_string())?)?;
    let opts = LoadOpts { mtp: grout::qwen4::engine::MtpMode::On, ..LoadOpts::from_env()? };
    let mut e = Qwen4Engine::load_with(&args.model, args.max_seq, 2048, opts)?;
    anyhow::ensure!(e.spec_enabled(), "speculative decoding is not available (MTP / spec state / sampling)");
    let sampling = |i: usize| {
        (args.temp > 0.0).then(|| SamplingParams {
            temperature: args.temp,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            seed: Some(args.seed + i as u64),
        })
    };
    // Warm the JIT for both paths (first-use compiles are not decode time).
    let warm = e.encode(&e.render_prompt("Say hello.", &args.effort))?;
    e.set_sampling(sampling(0));
    e.generate_ids_streaming(&warm, 16, |_| true)?;
    e.generate_spec_streaming(&warm, 16, |_| true)?;
    if let Some(rn) = args.rollback {
        let (mut fab, mut fcb) = (0, 0);
        for (i, (class, text)) in prompts.iter().enumerate() {
            if args.class.as_ref().is_some_and(|c| c != class) {
                continue;
            }
            let ids = e.encode(&e.render_prompt(text, &args.effort))?;
            e.set_sampling(None);
            let plain = e.generate_ids_streaming(&ids, rn + 4, |_| true)?;
            let (ab, cb, n) = rollback(&mut e, &ids, &plain.token_ids, rn, i as u64 + 1)?;
            println!("[{i:2} {class:5}] rollback over {n} positions: A!=B {ab}, C!=B {cb}");
            fab += ab;
            fcb += cb;
        }
        println!("rollback mismatches: A!=B {fab}, C!=B {fcb}");
        return Ok(());
    }
    let mut by_class: BTreeMap<String, (SpecStats, f64, f64, usize)> = BTreeMap::new();
    let (mut same, mut total) = (0, 0);
    for (i, (class, text)) in prompts.iter().enumerate() {
        if args.class.as_ref().is_some_and(|c| c != class) {
            continue;
        }
        let ids = e.encode(&e.render_prompt(text, &args.effort))?;
        e.set_sampling(sampling(i));
        let plain = e.generate_ids_streaming(&ids, args.n, |_| true)?;
        e.set_sampling(sampling(i));
        let spec = e.generate_spec_streaming(&ids, args.n, |_| true)?;
        let st = spec.spec.clone().unwrap_or_default();
        let div = plain.token_ids.iter().zip(&spec.token_ids).position(|(a, b)| a != b);
        let len_eq = plain.token_ids.len() == spec.token_ids.len();
        total += 1;
        let verdict = match div {
            None if len_eq => {
                same += 1;
                "identical".to_string()
            }
            None => format!("prefix-identical, lengths {} vs {}", plain.token_ids.len(), spec.token_ids.len()),
            Some(j) => {
                let mut s = format!("diverge at {j}/{}", plain.token_ids.len());
                if !args.no_gap {
                    // Plain decode's own logits there (prefill the prompt,
                    // then decode steps: plain's exact path).
                    e.reset()?;
                    e.clear_generated();
                    let mut lg = e.prefill(&ids)?;
                    for &tok in &plain.token_ids[..j] {
                        lg = e.step(tok)?;
                    }
                    let (a, b) = (plain.token_ids[j] as usize, spec.token_ids[j] as usize);
                    let rank = lg.iter().filter(|&&x| x > lg[b]).count() + 1;
                    let top = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    s += &format!(
                        ": plain {a} ({:+.3} from max) vs spec {b} ({:+.3}), gap {:.3}, spec rank {rank}",
                        lg[a] - top,
                        lg[b] - top,
                        lg[a] - lg[b]
                    );
                }
                s
            }
        };
        println!(
            "[{i:2} {class:5}] plain {:6.1} t/s, spec {:6.1} t/s ({:.2}x) | {} | {}",
            plain.decode_tps(),
            spec.decode_tps(),
            spec.decode_tps() / plain.decode_tps(),
            st.line(),
            verdict
        );
        let c = by_class.entry(class.clone()).or_default();
        add(&mut c.0, &st);
        c.1 += plain.decode_tps().ln();
        c.2 += spec.decode_tps().ln();
        c.3 += 1;
    }
    println!("\n{same}/{total} identical");
    let mut all = SpecStats::default();
    for (class, (st, lp, ls, n)) in &by_class {
        let (gp, gs) = ((lp / *n as f64).exp(), (ls / *n as f64).exp());
        println!("{class:5}: plain {gp:6.1} t/s, spec {gs:6.1} t/s ({:.2}x geomean) | {}", gs / gp, st.line());
        add(&mut all, st);
    }
    println!("all  : {}", all.line());
    Ok(())
}
