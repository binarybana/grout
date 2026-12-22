//! Long-context check: five facts hidden at different depths of one long document, one question for each.
//!
//! ```text
//! gpu-run -m "glimmer needle" -M 14 -- target/release/examples/glimmer_needle --text doc.txt --tokens 32768,131072 --kv f16,nvfp4
//! ```
//!
//! The document is prefilled once per KV format and length; every question starts from a snapshot of that state. Each
//! fact has the same form with another name and number, so a wrong pick is visible. Greedy. Exits with an error if
//! fewer than `--require` facts are found in any case.

use anyhow::{Context as _, Result, ensure};
use clap::Parser;
use grout::glimmer::engine::{CHUNK_AUTO, EngineOptions, GlimmerModel, Policy, user_kv_format};
use grout::glimmer::kv::{Place, Scope};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/muse_glimmer_1_5_nvfp4")]
    model: PathBuf,
    #[arg(long)]
    text: PathBuf,
    /// Document lengths in tokens.
    #[arg(long, value_delimiter = ',', default_value = "32768,131072")]
    tokens: Vec<usize>,
    #[arg(long, value_delimiter = ',', default_value = "f16,nvfp4")]
    kv: Vec<String>,
    #[arg(long, default_value_t = 400)]
    max_new: usize,
    #[arg(long, default_value = grout::glimmer::engine::ARITH_DEFAULT)]
    arith: String,
    #[arg(long, default_value = "low")]
    effort: String,
    #[arg(long, default_value_t = 0)]
    require: usize,
    /// 3inst trellis MLP weight file (as `grout-server --trellis-mlp`).
    #[arg(long)]
    trellis_mlp: Option<PathBuf>,
}

const FACTS: [(f64, &str, &str); 5] = [
    (0.02, "Lisbon", "48213"),
    (0.25, "Oslo", "90671"),
    (0.50, "Quito", "35948"),
    (0.75, "Hanoi", "71506"),
    (0.97, "Tunis", "26389"),
];

fn main() -> Result<()> {
    let a = Args::parse();
    let text = std::fs::read_to_string(&a.text)?;
    let max = a.tokens.iter().max().context("--tokens")? + 1024 + a.max_new;
    let mut short = false;
    for kv in &a.kv {
        let opts = EngineOptions { max_seq: max, chunk: CHUNK_AUTO, policy: Policy::parse(&a.arith)?, kv: Some(user_kv_format(kv, &Policy::parse(&a.arith)?)?), trellis_mlp: a.trellis_mlp.clone(), ..Default::default() };
        let mut m = GlimmerModel::load(&a.model, &opts)?;
        let doc = m.encode(&text)?;
        let stop = m.generation.eos_token_id.clone();
        let frame = m.render_user_prompt("@DOC@@ASK@", &a.effort)?;
        let (head, rest) = frame.split_once("@DOC@").context("template dropped the document mark")?;
        let tail = rest.strip_prefix("@ASK@").context("template changed the question mark")?;
        for &n in &a.tokens {
            ensure!(doc.len() >= n, "{} has {} tokens, {n} needed", a.text.display(), doc.len());
            let mut ids = m.encode(head)?;
            let (mut from, mut at) = (0, Vec::new());
            for (f, city, code) in FACTS {
                let to = (n as f64 * f) as usize;
                ids.extend(&doc[from..to]);
                at.push(ids.len());
                ids.extend(m.encode(&format!("\n\nNote: the access code of the {city} archive is {code}.\n\n"))?);
                from = to;
            }
            ids.extend(&doc[from..n]);
            m.engine.reset();
            let t0 = Instant::now();
            m.engine.prefill(&ids)?;
            m.engine.last_logits()?;
            let s = t0.elapsed().as_secs_f64();
            println!("kv {kv} document {} tokens, chunk {}: prefill {s:.1} s, {:.0} tok/s", ids.len(), m.engine.chunk(), ids.len() as f64 / s);
            let stream = m.engine.stream().clone();
            let snap = m.engine.kv().snapshot(&stream, Place::Device, Scope::Local)?;
            let mut found = 0;
            for (i, (_, city, code)) in FACTS.iter().enumerate() {
                m.engine.kv_mut().restore(&stream, &snap)?;
                let q = m.encode(&format!("\n\nWhat is the access code of the {city} archive? Answer with the number only.{tail}"))?;
                let out = m.engine.generate(&q, a.max_new, None, &stop, &mut |_| true)?;
                let s = m.decode_text(&out.tokens, false)?;
                // The answer, not the reasoning: the text after the last recipient header.
                let last = s.rsplit("to=user").next().unwrap_or(&s);
                let ok = last.contains(code) && !FACTS.iter().any(|f| f.2 != *code && last.contains(f.2));
                found += ok as usize;
                println!(
                    "  {} {city} at token {}: {} tokens, {:.1} tok/s, answer {:?}",
                    if ok { "FOUND " } else { "MISSED" },
                    at[i],
                    out.tokens.len(),
                    out.decode_tps(),
                    last.chars().take(120).collect::<String>()
                );
            }
            println!("  {found} of {} found", FACTS.len());
            short |= found < a.require;
        }
    }
    ensure!(!short, "fewer than {} facts found in at least one case", a.require);
    Ok(())
}
