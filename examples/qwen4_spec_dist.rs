//! Distribution check for Qwen4 speculative sampling (port of
//! `inkling_spec_dist`): draws the first `--tokens` generated tokens of one
//! prompt from many seeds, alternating plain sampled decoding (seeds `0, 2,
//! 4, ..`) and MTP speculative decoding (seeds `1, 3, 5, ..`), so the two
//! samples are independent. `--paired N` also reruns the first N plain
//! seeds speculatively: with equal noise the two agree token for token up
//! to the verify path's numerics. Writes one line per draw, `mode seed t1
//! t2 ..`, to `--out`; `scripts/spec_dist_chi2.py` computes the chi-square
//! tests.
//!
//! ```text
//! gpu-run -m "qwen4 spec dist" -M 18 -- target/release/examples/qwen4_spec_dist --temp 1 -n 2000 --out ~/.cache/x.txt
//! ```
//! `GROUT_QWEN4_SPEC_K=k` fixes the draft depth (default 3, so every verify
//! row is exercised); top-k / top-p via `--top-k` / `--top-p`.

use anyhow::Result;
use clap::Parser;
use grout::inkling::engine::SamplingParams;
use grout::qwen4::Qwen4Engine;
use grout::qwen4::engine::LoadOpts;
use std::io::Write;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/qwen4_35b_a3b_nvfp4")]
    model: PathBuf,
    /// `free` (open-ended prose, raw text) or `chat` (a chat-templated
    /// question, thinking off).
    #[arg(long, default_value = "free")]
    prompt: String,
    #[arg(long, default_value_t = 1.0)]
    temp: f32,
    #[arg(long, default_value_t = 0)]
    top_k: usize,
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,
    #[arg(long, default_value_t = 0.0)]
    presence: f32,
    /// Draws per mode.
    #[arg(short, default_value_t = 2000)]
    n: usize,
    #[arg(long, default_value_t = 8)]
    tokens: usize,
    #[arg(long, default_value_t = 0)]
    paired: usize,
    #[arg(long)]
    out: PathBuf,
    /// Prompt set (JSON `[[kind, text], ..]`, e.g.
    /// `src/qwen4/testdata/spec_prompts.json`; chat-templated, thinking
    /// off): runs every prompt (`--prompt` ignored), writing `OUT.pNN` per
    /// prompt. A diverse set keeps one fragile prompt from deciding the gate.
    #[arg(long)]
    prompts: Option<PathBuf>,
}

const FREE: &str = "The old lighthouse keeper climbed the stairs one last time and";

fn main() -> Result<()> {
    let a = Args::parse();
    if std::env::var("GROUT_QWEN4_SPEC_K").is_err() {
        // SAFETY: single-threaded here, before the engine reads it.
        unsafe { std::env::set_var("GROUT_QWEN4_SPEC_K", "3") };
    }
    let opts = LoadOpts { mtp: grout::qwen4::engine::MtpMode::On, ..LoadOpts::from_env()? };
    let mut e = Qwen4Engine::load_with(&a.model, 4096, 1024, opts)?;
    anyhow::ensure!(e.spec_enabled(), "speculative decoding is not available");
    e.set_presence_penalty(a.presence);
    let texts: Vec<(String, PathBuf)> = match &a.prompts {
        Some(p) => {
            let set: Vec<(String, String)> = serde_json::from_str(&std::fs::read_to_string(p)?)?;
            set.iter()
                .enumerate()
                .map(|(i, (_, q))| {
                    let mut o = a.out.clone().into_os_string();
                    o.push(format!(".p{i:02}"));
                    (e.render_prompt(q, "off"), PathBuf::from(o))
                })
                .collect()
        }
        None => vec![(
            match a.prompt.as_str() {
                "free" => FREE.to_string(),
                "chat" => e.render_prompt("Tell me a story about a fox, in one paragraph.", "off"),
                p => anyhow::bail!("unknown prompt {p}"),
            },
            a.out.clone(),
        )],
    };
    for (text, out) in &texts {
        one(&mut e, &a, text, out)?;
    }
    Ok(())
}

fn one(e: &mut Qwen4Engine, a: &Args, text: &str, out: &PathBuf) -> Result<()> {
    let ids = e.encode(text)?;
    eprintln!("prompt {} tokens", ids.len());
    let sp = |seed: u64| SamplingParams { temperature: a.temp, top_k: a.top_k, top_p: a.top_p, min_p: 0.0, seed: Some(seed) };
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    let (mut rounds, mut toks) = (0usize, 0usize);
    let mut run = |e: &mut Qwen4Engine, spec: bool, seed: u64| -> Result<Vec<u32>> {
        e.set_sampling(Some(sp(seed)));
        let o = if spec { e.generate_spec_streaming(&ids, a.tokens, |_| true)? } else { e.generate_ids_streaming(&ids, a.tokens, |_| true)? };
        if let Some(s) = &o.spec {
            rounds += s.total_rounds();
            toks += s.tokens;
        }
        let mut t = o.token_ids;
        t.resize(a.tokens, u32::MAX); // EOS cut: pad
        Ok(t)
    };
    let mut paired_same = vec![0usize; a.tokens];
    let t0 = std::time::Instant::now();
    for i in 0..a.n {
        for spec in [false, true] {
            let seed = (2 * i + usize::from(spec)) as u64;
            let t = run(e, spec, seed)?;
            let s: Vec<String> = t.iter().map(|x| x.to_string()).collect();
            writeln!(f, "{} {seed} {}", if spec { "spec" } else { "plain" }, s.join(" "))?;
            if !spec && i < a.paired {
                let ts = run(e, true, seed)?;
                let same = t.iter().zip(&ts).take_while(|(x, y)| x == y).count();
                for c in paired_same.iter_mut().take(same) {
                    *c += 1;
                }
            }
        }
        if i % 250 == 249 {
            eprintln!("{} draws, {:.0} s", i + 1, t0.elapsed().as_secs_f64());
            f.flush()?;
        }
    }
    eprintln!("spec: {rounds} rounds, {:.2} tokens/round", toks as f64 / rounds.max(1) as f64);
    if a.paired > 0 {
        eprintln!("paired (same seed) plain == spec through position k: {paired_same:?} of {}", a.paired);
    }
    Ok(())
}
