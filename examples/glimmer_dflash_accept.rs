//! DFlash-2 acceptance on the real engine: for each prompt of `<ref>/dflash/prompts.json`
//! (`scripts/glimmer_dflash_accept.py prompts`) the target decodes greedily one token at a time, then the drafter
//! proposes from every position of that text. From the accepted lengths the rounds of a speculative decode are replayed
//! for fixed and confidence-chosen block sizes, with a cost model of `draft + A + B * rows` ms per round.
//!
//!     gpu-run -m "dflash accept" -M 10 -- cargo run --release --example glimmer_dflash_accept -- \
//!         --only chat1,prose1 --tokens 192 --draft-ms 1.8 --verify-ms 9,0.35

use anyhow::{Context as _, Result, anyhow, ensure};
use clap::Parser;
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::tensor::Tensor;
use grout::glimmer::config::HIDDEN;
use grout::glimmer::dflash::{self, BLOCK, DEFAULT_RING, Draft, Drafter, TAPS, TapRows, copy_tap_rows};
use grout::glimmer::engine::{BlockKind, BlockOpts, Engine, EngineOptions, argmax};
use grout::glimmer::weights;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Comma-separated prompt names (default all).
    #[arg(long)]
    only: Option<String>,
    #[arg(long, default_value_t = 192)]
    tokens: usize,
    #[arg(long, default_value_t = 1.8)]
    draft_ms: f64,
    /// Verify cost model `A,B` in ms: `A + B * rows`.
    #[arg(long, default_value = "9,0.35")]
    verify_ms: String,
    /// Write per-position hits and confidences here (JSON), so policies can be replayed without the GPU.
    #[arg(long)]
    out: Option<PathBuf>,
}

/// Rows verified of a 16-row draft.
const SIZES: [usize; 6] = [4, 6, 8, 10, 12, 16];
/// Also drafted as a block of this many rows.
const NATIVE: [usize; 2] = [8, 12];

/// Tokens per round, and per ms of rounds that verify `rows(i)` rows at offset `i`.
fn replay(hit: &[usize], cost: impl Fn(usize) -> f64, rows: impl Fn(usize) -> usize) -> (f64, f64) {
    let (mut i, mut n, mut ms) = (0, 0, 0.0);
    while i < hit.len() {
        let m = rows(i);
        i += hit[i].min(m - 1) + 1;
        n += 1;
        ms += cost(m);
    }
    (i as f64 / n as f64, i as f64 / ms)
}

fn main() -> Result<()> {
    let a = Args::parse();
    let dir = weights::test_checkpoint().context("no target checkpoint")?;
    let refs = std::env::var("GROUT_GLIMMER_REF").unwrap_or_else(|_| "../hf_models/muse_glimmer_ref".into());
    let text = std::fs::read_to_string(PathBuf::from(refs).join("dflash/prompts.json")).context("run the script's `prompts` first")?;
    let prompts: BTreeMap<String, Vec<u32>> = serde_json::from_str(&text)?;
    let only: Option<Vec<&str>> = a.only.as_deref().map(|s| s.split(',').collect());
    let (va, vb) = a.verify_ms.split_once(',').context("--verify-ms A,B")?;
    let (va, vb): (f64, f64) = (va.parse()?, vb.parse()?);
    let cost = |m: usize| a.draft_ms + va + vb * m as f64;

    let opts = EngineOptions { max_seq: 8192, chunk: 512, ..Default::default() };
    let mut e = Engine::load(&dir, &opts)?;
    let s = e.stream().clone();
    let mut d = Drafter::load(&dflash::default_dir(&dir).context("no drafter checkpoint")?, &s, e.weights.clone(), DEFAULT_RING)?;
    let mut saved = BTreeMap::new();
    println!("tokens per round (modelled tokens/s: draft {} ms + verify {va} + {vb} * rows ms)", a.draft_ms);
    let head = |p: &str, v: &[usize]| v.iter().map(|m| format!("{:>14}", format!("{p} {m}"))).collect::<String>();
    println!("{:10}{}{}  conf-chosen rows", "", head("cut", &SIZES), head("native", &NATIVE));
    for (name, ids) in prompts.iter().filter(|p| only.as_ref().is_none_or(|o| o.contains(&p.0.as_str()))) {
        let t0 = Instant::now();
        let cap = ids.len() + a.tokens + 1;
        let mut taps: Vec<Tensor<f32>> = Vec::new();
        for _ in TAPS {
            taps.push(cutile::api::zeros::<f32>(&[cap, HIDDEN]).sync_on(&s).map_err(|e| anyhow!("{e:?}"))?);
        }
        let mut seq = ids.clone();
        e.reset();
        let mut pos = 0;
        while seq.len() < ids.len() + a.tokens {
            let n = if pos < ids.len() { (ids.len() - pos).min(512) } else { 1 };
            let kind = if pos < ids.len() { BlockKind::Prefill } else { BlockKind::Step };
            e.forward_block(&seq[pos..pos + n], kind, &mut BlockOpts { taps: &TAPS, ..Default::default() })?;
            e.commit(n)?;
            for (dst, l) in taps.iter().zip(TAPS) {
                copy_tap_rows(&s, dst, pos, e.tap(l).context("tap")?, 0, n)?;
            }
            pos += n;
            if pos == seq.len() {
                seq.push(argmax(&e.read_logits(n - 1, 1)?) as u32);
                if [200_001, 200_008].contains(seq.last().unwrap()) {
                    break;
                }
            }
        }
        let target_s = t0.elapsed().as_secs_f64();
        // Drafts from every position of the generated text.
        let (plen, last) = (ids.len(), seq.len() - 1);
        ensure!(last > plen, "{name}: nothing generated");
        let rows = |row0: usize, n: usize| TapRows { taps: std::array::from_fn(|i| &taps[i]), row0, n };
        let mut hits = |b: usize| -> Result<(Vec<usize>, Vec<Vec<f32>>)> {
            d.reset();
            d.append_context(rows(0, plen))?;
            let (mut hit, mut conf) = (Vec::new(), Vec::new());
            for n in plen..last {
                if n > plen {
                    d.append_context(rows(n - 1, 1))?;
                }
                let Draft { tokens, conf: c } = d.draft(seq[n], b)?;
                hit.push(tokens.iter().zip(&seq[n + 1..]).take_while(|(a, b)| a == b).count());
                conf.push(c);
            }
            Ok((hit, conf))
        };
        let (hit, conf) = hits(BLOCK)?;
        let cell = |(t, r): (f64, f64)| format!("{:>14}", format!("{t:.2} ({:.0})", r * 1e3));
        let mut line: String = SIZES.iter().map(|&m| cell(replay(&hit, cost, |_| m))).collect();
        let mut native = BTreeMap::new();
        for b in NATIVE {
            let h = hits(b)?.0;
            line += &cell(replay(&h, cost, |_| b));
            native.insert(b.to_string(), h);
        }
        d.forget_graphs()?;
        // Rows that maximize the expected tokens per ms, taking the confidences as independent probabilities.
        let choose = |i: usize| -> usize {
            let (mut p, mut exp, mut best) = (1.0f64, 1.0f64, (0.0f64, 2usize));
            for m in 2..=BLOCK {
                p *= conf[i][m - 2] as f64;
                exp += p;
                if exp / cost(m) > best.0 {
                    best = (exp / cost(m), m);
                }
            }
            best.1
        };
        println!("{name:10}{line}{}   [{} positions, target {target_s:.0} s]", cell(replay(&hit, cost, choose)), hit.len());
        saved.insert(name.clone(), serde_json::json!({ "hit": hit, "native": native, "conf": conf }));
    }
    if let Some(p) = &a.out {
        std::fs::write(p, serde_json::to_string(&saved)?)?;
    }
    Ok(())
}
