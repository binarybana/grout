//! Distribution check for speculative sampling: draws the first `--tokens`
//! generated tokens of one prompt from many seeds, alternating plain sampled
//! decoding (seeds `0, 2, 4, ..`) and speculative sampled decoding (DSpark
//! plus n-gram rounds; seeds `1, 3, 5, ..`), so the two samples are
//! independent. `--paired N` also reruns the first N plain seeds
//! speculatively: with equal noise the two agree token for token up to the
//! verify path's numerics. Writes one line per draw, `mode seed t1 t2 ..`,
//! to `--out` and prints per-round stats; `scripts/spec_dist_chi2.py`
//! computes the chi-square tests.
//!
//! ```text
//! cargo run --release --example inkling_spec_dist -- --prompt copy --temp 1 -n 3000 --out /tmp/x.txt
//! ```

use anyhow::Result;
use clap::Parser;
use grout::inkling::InklingEngine;
use grout::inkling::engine::SamplingParams;
use std::io::Write;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/inkling_2_mini")]
    model: PathBuf,
    /// `free` (open-ended prose) or `copy` (repeated lines with two random
    /// slots, ending inside a new one, so long n-gram rounds fire).
    #[arg(long, default_value = "free")]
    prompt: String,
    #[arg(long, default_value_t = 1.0)]
    temp: f32,
    /// Draws per mode.
    #[arg(short, default_value_t = 2000)]
    n: usize,
    #[arg(long, default_value_t = 8)]
    tokens: usize,
    #[arg(long, default_value_t = 0)]
    paired: usize,
    #[arg(long)]
    out: PathBuf,
}

const FREE: &str = "The old lighthouse keeper climbed the stairs one last time and";

fn copy_prompt() -> String {
    // Repeated log lines that differ in two slots; the prompt stops inside
    // a new line, so the n-gram drafter copies the last line (16-row
    // rounds) while the target picks each slot with real entropy.
    let xs = ["river", "harbor", "airport", "mountain"];
    let ys = ["stopped for fuel", "waited for the crew", "turned back", "unloaded the boxes"];
    let head = "Log entry: the delivery truck left the depot at noon and drove north toward the";
    let mut s = String::new();
    for i in 0..8 {
        s.push_str(&format!("{head} {} warehouse, then {}.\n", xs[(i * 3) % 4], ys[(i * 5 + 1) % 4]));
    }
    // End before "the", so slot X is drawn by a verify row.
    s.push_str(head.strip_suffix(" the").unwrap());
    s
}

fn main() -> Result<()> {
    let a = Args::parse();
    let mut e = InklingEngine::load(&a.model, 4096, 1024)?;
    e.load_mtp()?;
    e.set_chat_template_enabled(false);
    let text = match a.prompt.as_str() {
        "free" => FREE.to_string(),
        "copy" => copy_prompt(),
        p => anyhow::bail!("unknown prompt {p}"),
    };
    let ids = e.encode(&text)?;
    eprintln!("prompt {} tokens", ids.len());
    let sp = |seed: u64| SamplingParams { temperature: a.temp, seed: Some(seed), ..Default::default() };
    // Snapshot at len - 1, so every draw re-feeds only the last prompt token
    // (and the first token is keyed at the same position in both modes).
    e.set_sampling(None);
    e.generate_ids(&ids[..ids.len() - 1], 1)?;
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a.out)?);
    let (mut rounds, mut acc, mut ng) = (0usize, 0usize, 0usize);
    let mut run = |e: &mut InklingEngine, spec: bool, seed: u64| -> Result<Vec<u32>> {
        e.set_speculative(spec);
        e.set_sampling(Some(sp(seed)));
        let o = e.generate_ids(&ids, a.tokens)?;
        if spec {
            rounds += o.spec_rounds;
            acc += o.spec_accepted;
            ng += o.spec_ngram_rounds;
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
            let t = run(&mut e, spec, seed)?;
            let s: Vec<String> = t.iter().map(|x| x.to_string()).collect();
            writeln!(f, "{} {seed} {}", if spec { "spec" } else { "plain" }, s.join(" "))?;
            if !spec && i < a.paired {
                let ts = run(&mut e, true, seed)?;
                // Positions up to and including the first difference.
                let same = t.iter().zip(&ts).take_while(|(x, y)| x == y).count();
                for c in paired_same.iter_mut().take(same) {
                    *c += 1;
                }
            }
        }
        if i % 500 == 499 {
            eprintln!("{} draws, {:.0} s", i + 1, t0.elapsed().as_secs_f64());
        }
    }
    eprintln!(
        "spec: {rounds} rounds, {:.2} tokens/round, {ng} n-gram rounds",
        (acc + rounds) as f64 / rounds.max(1) as f64
    );
    if a.paired > 0 {
        eprintln!("paired (same seed) plain == spec through position k: {paired_same:?} of {}", a.paired);
    }
    Ok(())
}
