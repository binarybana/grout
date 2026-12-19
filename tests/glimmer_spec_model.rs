//! Speculative decoding on the real checkpoint (`GROUT_GLIMMER_DIR`; skips without it): block verification against
//! serial decoding at every block length and rejection position (logits and KV), and speculative against plain text.
//!
//! A row of today's cuBLAS path may depend on the block it is computed in, so its differences are measured and bounded;
//! where the engine promises row independence ([`Engine::rows_independent`], or `GLIMMER_STRICT=1`), every comparison is
//! bitwise and every text must be identical.
//!
//! Run the tests one at a time (each loads the model). `GLIMMER_SPEC_PROMPTS=0-3` selects prompts of the identity test.

use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::cuda_core::{Stream, memcpy_dtoh_async};
use grout::glimmer::config::VOCAB;
use grout::glimmer::engine::{BlockKind, BlockOpts, Engine, EngineOptions, GlimmerModel, Policy as Arith};
use grout::glimmer::kv::{KV_BLOCKS, KvFormat, LayerKind};
use grout::glimmer::sample::{SampleParams, Sampler, sample_host};
use grout::glimmer::spec::*;
use grout::glimmer::weights::test_checkpoint;
use grout::inkling::engine::SamplingParams;
use grout::qwen4::dptr;
use std::collections::BTreeMap;
use std::sync::Arc;

const PROMPTS: [&str; 10] = [
    "Write a Rust function that merges two sorted slices into a new Vec, then explain its complexity.",
    "Tell me a short story about a lighthouse keeper who finds a message in a bottle.",
    "Explique en français pourquoi le ciel est bleu, en trois paragraphes.",
    "Repeat the following list three times exactly: apple, river, 4471, candle, 0x3fe, Tuesday, marble, saffron.",
    "A train leaves at 9:40 and travels 210 km at 84 km/h, stopping 12 minutes on the way. When does it arrive? Show the steps.",
    "Return a JSON array of five fictional employees with name, age, department and a list of two skills each.",
    "请用中文介绍一下长城的历史，并列出三个有趣的事实。",
    "Convert this to a Markdown table: Mercury 4879 km 88 days; Venus 12104 km 225 days; Earth 12756 km 365 days; Mars 6792 km 687 days.",
    "Write a bash script that finds the ten largest files under a directory and prints their sizes in MiB.",
    "Compare the arguments for and against daylight saving time in a balanced way.",
];

fn model(max_seq: usize, chunk: usize) -> Result<Option<GlimmerModel>> {
    let Some(dir) = test_checkpoint() else { return Ok(None) };
    let arith = std::env::var("GLIMMER_ARITH").unwrap_or_else(|_| "reference".into());
    Ok(Some(GlimmerModel::load(&dir, &EngineOptions { max_seq, chunk, policy: Arith::parse(&arith)?, ..Default::default() })?))
}

fn strict(e: &Engine) -> bool {
    std::env::var("GLIMMER_STRICT").map_or(e.rows_independent(), |v| v == "1")
}

fn read(s: &Arc<Stream>, src: u64, bytes: usize) -> Result<Vec<u8>> {
    let mut v = vec![0u8; bytes];
    unsafe { memcpy_dtoh_async(v.as_mut_ptr(), src, bytes, s) }.map_err(|e| anyhow!("{e:?}"))?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    Ok(v)
}

/// Cache rows of positions `p0..p0 + n`, one entry per (layer, position): the f16 (or code and scale) bytes of all heads.
fn kv_rows(e: &Engine, p0: usize, n: usize) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    for l in &e.kv().layers {
        let parts = match l.format {
            KvFormat::F16 => vec![(dptr(&l.kv), 256)],
            KvFormat::Nvfp4 => vec![(dptr(&l.kv4), 64), (dptr(&l.kv4s), 8)],
        };
        for p in p0..p0 + n {
            let row = if l.kind == LayerKind::Local { p % l.rows } else { p };
            let mut v = Vec::new();
            for &(base, rb) in &parts {
                for b in 0..KV_BLOCKS {
                    v.extend(read(e.stream(), base + ((b * l.rows + row) * rb) as u64, rb)?);
                }
            }
            out.push(v);
        }
    }
    Ok(out)
}

/// Relative L2 distance of two f16 rows.
fn rel16(a: &[u8], b: &[u8]) -> f64 {
    let f = |v: &[u8]| v.chunks_exact(2).map(|c| cutile::core::f16::from_le_bytes([c[0], c[1]]).to_f64()).collect::<Vec<_>>();
    let (a, b) = (f(a), f(b));
    let d: f64 = a.iter().zip(&b).map(|(x, y)| (x - y).powi(2)).sum();
    (d / b.iter().map(|y| y * y).sum::<f64>().max(1e-30)).sqrt()
}

fn kl(a: &[f32], b: &[f32]) -> f64 {
    let ls = |v: &[f32]| {
        let m = v.iter().cloned().fold(f32::MIN, f32::max) as f64;
        let z = v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
        v.iter().map(|&x| x as f64 - z).collect::<Vec<_>>()
    };
    let (a, b) = (ls(a), ls(b));
    a.iter().zip(&b).map(|(x, y)| x.exp() * (x - y)).sum()
}

#[derive(Default, Clone, Copy)]
struct Diff {
    rows: usize,
    same: usize,
    max: f32,
    kl: f64,
    /// Largest top-2 logit gap at which the best token changed.
    flip: f32,
}

impl Diff {
    fn add(&mut self, a: &[f32], b: &[f32]) {
        self.rows += 1;
        self.same += usize::from(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
        self.max = a.iter().zip(b).fold(self.max, |m, (x, y)| m.max((x - y).abs()));
        self.kl = self.kl.max(kl(a, b));
        let g = SampleParams::new(None, 0);
        let (x, y) = (sample_host(a, &g, 0), sample_host(b, &g, 0));
        if x.token != y.token {
            self.flip = self.flip.max(x.gap);
        }
    }

    fn merge(&mut self, o: &Self) {
        *self = Self { rows: self.rows + o.rows, same: self.same + o.same, max: self.max.max(o.max), kl: self.kl.max(o.kl), flip: self.flip.max(o.flip) };
    }
}

impl std::fmt::Display for Diff {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}/{} rows bitwise, max |dlogit| {:.3e}, max KL {:.2e}, largest gap flipped {:.2e}", self.same, self.rows, self.max, self.kl, self.flip)
    }
}

/// Every M = 1..=16 and every number of accepted rows n = 1..=M, at a short start and where blocks cross 2048 and
/// 4096 (the window and the ring's wrap): logits of the accepted rows, the KV rows they leave, and the logits of the next serial step.
#[test]
fn blocks_match_serial_decoding() -> Result<()> {
    let Some(mut m) = model(8192, 2048)? else { return Ok(()) };
    let text = PROMPTS.iter().cycle().take(220).enumerate().map(|(i, p)| format!("{i}. {p}\n")).collect::<String>();
    let ids = m.encode(&format!("<|begin_of_text|>{text}"))?;
    let e = &mut m.engine;
    let strict = strict(e);
    println!("strict: {strict}, {} text tokens", ids.len());
    let mut bad = Vec::new();
    // Before any work, not after the first start.
    ensure!(ids.len() > 4090 + ROWS_MAX + 1, "text of {} tokens", ids.len());
    for p0 in [200usize, 2040, 4090] {
        let next = &ids[p0..p0 + ROWS_MAX + 1];
        e.reset();
        e.prefill(&ids[..p0])?;
        let t0 = std::time::Instant::now();
        let mut serial = Vec::new();
        for &t in next {
            e.decode(t)?;
            serial.push(e.last_logits()?);
        }
        println!("start {p0}: serial step {:.1} ms", t0.elapsed().as_secs_f64() * 1e3 / next.len() as f64);
        let kv = kv_rows(e, p0, ROWS_MAX)?;
        let layers = e.kv().layers.len();
        e.kv_mut().truncate(p0)?;
        // Serial again: the noise floor of the machine itself.
        for (i, &t) in next.iter().enumerate() {
            e.decode(t)?;
            ensure!(e.last_logits()? == serial[i], "serial decoding is not reproducible at {i}");
        }
        e.kv_mut().truncate(p0)?;
        let (mut all, mut all_next) = (Diff::default(), Diff::default());
        for rows in 1..=ROWS_MAX {
            let (mut dl, mut dn) = (Diff::default(), Diff::default());
            let (mut kv_same, mut kv_n, mut kv_rel) = (0, 0, 0f64);
            let t0 = std::time::Instant::now();
            for n in 1..=rows {
                // Rows n.. are wrong drafts.
                let block: Vec<u32> = (0..rows).map(|i| if i < n { next[i] } else { (next[i] + 1000 + i as u32) % 200_000 }).collect();
                let pos = e.forward_block(&block, BlockKind::Step, &mut BlockOpts::default())?;
                ensure!(pos == p0);
                let l = e.read_logits(0, n)?;
                l.chunks(VOCAB).zip(&serial).for_each(|(a, b)| dl.add(b, a));
                e.commit(n)?;
                if n == rows || n == 1 || n == rows / 2 {
                    let got = kv_rows(e, p0, n)?;
                    for layer in 0..layers {
                        for i in 0..n {
                            let (a, b) = (&got[layer * n + i], &kv[layer * ROWS_MAX + i]);
                            kv_n += 1;
                            kv_same += usize::from(a == b);
                            if e.kv().layers[layer].format == KvFormat::F16 {
                                kv_rel = kv_rel.max(rel16(a, b));
                            }
                        }
                    }
                }
                e.decode(next[n])?;
                dn.add(&serial[n], &e.last_logits()?);
                e.kv_mut().truncate(p0)?;
            }
            println!("start {p0} M {rows:2}: {dl}; KV {kv_same}/{kv_n} rows bitwise, worst relative L2 {kv_rel:.1e}; next step {dn} ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
            if strict && (dl.same < dl.rows || dn.same < dn.rows || kv_same < kv_n) {
                bad.push(format!("start {p0}, M {rows}: not bitwise"));
            }
            all.merge(&dl);
            all_next.merge(&dn);
        }
        println!("start {p0}: all M: {all}\n  next step: {all_next}");
        // The fixed G1 limits bound what a rounding difference may do.
        for (what, d) in [("block", &all), ("next step", &all_next)] {
            if !(d.kl <= 1e-3) || d.flip >= 0.1 {
                bad.push(format!("start {p0}, {what}: {d}"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    Ok(())
}

fn selected() -> Result<Vec<usize>> {
    let v = std::env::var("GLIMMER_SPEC_PROMPTS").unwrap_or_else(|_| format!("0-{}", PROMPTS.len() - 1));
    let (a, b) = v.split_once('-').context("GLIMMER_SPEC_PROMPTS=a-b")?;
    Ok((a.parse()?..=b.parse::<usize>()?.min(PROMPTS.len() - 1)).collect())
}

/// Score gap (best minus runner-up, as drawn) after `hist`, by serial decoding from the prompt.
fn gap_after(e: &mut Engine, hist: &[u32], prompt: usize, p: &SampleParams) -> Result<f32> {
    e.reset();
    e.prefill(&hist[..prompt])?;
    for &t in &hist[prompt..] {
        e.decode(t)?;
    }
    Ok(sample_host(&e.last_logits()?, p, hist.len()).gap)
}

/// Speculative text == plain text, greedy and at the checkpoint's default sampling, 256 tokens per prompt, with drafts
/// that are mostly right, always wrong, and copied from the context.
#[test]
fn speculative_text_is_plain_text() -> Result<()> {
    let Some(mut m) = model(4096, 2048)? else { return Ok(()) };
    let n_new: usize = std::env::var("GLIMMER_SPEC_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    let stop = [200001u32, 200008];
    let strict = strict(&m.engine);
    let mut smp = Sampler::new(m.engine.stream())?;
    let sampled = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: None };
    let (mut same, mut runs, mut bad) = (0, 0, Vec::new());
    let mut totals: BTreeMap<String, SpecStats> = BTreeMap::new();
    for i in selected()? {
        let text = m.render_user_prompt(PROMPTS[i], "low")?;
        let ids = m.encode(&text)?;
        for (kind, sp) in [("greedy", None), ("sampled", Some(&sampled))] {
            let seed = 7000 + i as u64;
            let rq = Request { cached: &[], prompt: &ids, sampling: sp, seed, max_new: n_new, stop: &stop, taps: &[] };
            let e = &mut m.engine;
            e.reset();
            let plain = generate(e, &mut smp, &mut NgramDrafter::default(), &mut Policy::new(Mode::Plain, true), &rq, &mut |_| true)?;
            totals.entry("plain".into()).or_default().add(&plain.stats);
            if sp.is_none() {
                // CORE's own loop, as an outside check of the plain path.
                e.reset();
                let g = e.generate(&ids, n_new.min(48), None, &stop, &mut |_| true)?;
                ensure!(g.tokens[..] == plain.tokens[..g.tokens.len()], "prompt {i}: plain loop differs from Engine::generate");
            }
            let full = [&ids[..], &plain.tokens].concat();
            let wrong = move |p: usize| (p.wrapping_mul(2654435761) >> 7) % 6 == 0;
            let mut replay = ReplayDrafter { text: full.clone(), wrong, vocab: VOCAB as u32 };
            let mut random = RandomDrafter { vocab: VOCAB as u32, state: seed };
            let mut ngram = NgramDrafter::default();
            let arms: [(&str, &mut dyn Drafter<Engine>, Mode); 4] = [
                ("replay M16", &mut replay, Mode::Fixed(15)),
                ("random M3", &mut random, Mode::Fixed(2)),
                ("ngram M8", &mut ngram.clone(), Mode::Fixed(7)),
                ("ngram adaptive", &mut ngram, Mode::Adaptive),
            ];
            for (name, d, mode) in arms {
                if name == "random M3" && i % 4 != 0 {
                    continue;
                }
                m.engine.reset();
                let o = generate(&mut m.engine, &mut smp, d, &mut Policy::new(mode, true), &rq, &mut |_| true)?;
                totals.entry(name.into()).or_default().add(&o.stats);
                let kv = m.engine.len();
                ensure!(kv == ids.len() + o.tokens.len() - 1, "cache holds {kv} tokens after {} + {}", ids.len(), o.tokens.len());
                runs += 1;
                match (0..plain.tokens.len().max(o.tokens.len())).find(|&k| plain.tokens.get(k) != o.tokens.get(k)) {
                    None => same += 1,
                    Some(k) => {
                        let at = ids.len() + k;
                        let g = gap_after(&mut m.engine, &full[..at], ids.len(), &SampleParams::new(sp, seed))?;
                        println!("prompt {i} {kind} {name}: differs from plain at token {k} of {}, score gap {g:.2e}", plain.tokens.len());
                        // Greedy scores are logits, sampled ones logits at T = 1: one scale.
                        if strict || !(g < 0.1) {
                            bad.push(format!("prompt {i} {kind} {name}: token {k}, gap {g:.2e}"));
                        }
                    }
                }
            }
            println!("prompt {i} {kind}: {} tokens, {:?}", plain.tokens.len(), plain.end);
        }
    }
    println!("strict {strict}: {same} of {runs} speculative runs identical to plain");
    for (k, s) in &totals {
        println!("{k:15} {}", s.line());
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    Ok(())
}

/// Two-sample gate on the real model: independent seeds, plain against speculative, with the drafts taken from the
/// greedy text (a fixed point mass). Fixed size, set before looking: 3 prompts x 400 draws x 4 tokens per arm.
/// `GLIMMER_SPEC_DIST=a` (0, 1 or 2) runs one prompt, so that a GPU hold stays short; each gets a third of alpha.
#[test]
fn speculative_distribution() -> Result<()> {
    let Ok(which) = std::env::var("GLIMMER_SPEC_DIST") else {
        eprintln!("SKIP: set GLIMMER_SPEC_DIST=0, 1 or 2 (about 4000 blocks each)");
        return Ok(());
    };
    let which: usize = which.parse()?;
    let Some(mut m) = model(4096, 2048)? else { return Ok(()) };
    const N: u64 = 400;
    const LEN: usize = 4;
    let mut smp = Sampler::new(m.engine.stream())?;
    let sp = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: None };
    let (mut tests, mut broken) = (Vec::new(), Vec::new());
    {
        let i = [1usize, 2, 9][which];
        let mut ids = m.encode(&m.render_user_prompt(PROMPTS[i], "low")?)?;
        // Into the answer, where the next tokens are open.
        m.engine.reset();
        ids.extend(m.engine.generate(&ids, 24, None, &[], &mut |_| true)?.tokens);
        m.engine.reset();
        let greedy = m.engine.generate(&ids, LEN + 1, None, &[], &mut |_| true)?.tokens;
        let full = [&ids[..], &greedy].concat();
        let p0 = ids.len();
        let mut arm = |spec: bool, base: u64, always_accept: bool| -> Result<[BTreeMap<Vec<u32>, u64>; LEN + 1]> {
            let mut c: [BTreeMap<Vec<u32>, u64>; LEN + 1] = Default::default();
            for k in 0..N {
                m.engine.kv_mut().truncate(p0 - 1)?;
                let rq = Request { cached: &ids[..p0 - 1], prompt: &ids[p0 - 1..], sampling: Some(&sp), seed: base + k, max_new: LEN, stop: &[], taps: &[] };
                let mut d = ReplayDrafter { text: full.clone(), wrong: |_| false, vocab: VOCAB as u32 };
                let mode = if spec { Mode::Fixed(LEN - 1) } else { Mode::Plain };
                let mut t = generate(&mut m.engine, &mut smp, &mut d, &mut Policy::new(mode, true), &rq, &mut |_| true)?.tokens;
                if always_accept && k % 4 == 0 {
                    // A rule that takes the second token's draft unseen one time in four.
                    t[1] = full[p0 + 1];
                }
                (0..LEN).for_each(|j| *c[j].entry(vec![t[j]]).or_insert(0) += 1);
                *c[LEN].entry(t[..2].to_vec()).or_insert(0) += 1;
            }
            Ok(c)
        };
        let (a, b, w) = (arm(false, 1 << 32, false)?, arm(true, 2 << 32, false)?, arm(true, 3 << 32, true)?);
        for j in 0..=LEN {
            let name = if j == LEN { format!("prompt {i}, tokens 0-1") } else { format!("prompt {i}, token {j}") };
            tests.push(gate::two_sample(&name, &a[j], &b[j]));
            broken.push(gate::two_sample(&format!("{name} (broken rule)"), &a[j], &w[j]));
        }
    }
    tests.iter().chain(&broken).for_each(|t| println!("{t}"));
    gate::verdict(&tests, gate::ALPHA / 3.0)?;
    ensure!(gate::verdict(&broken, gate::ALPHA / 3.0).is_err(), "the gate did not notice a broken acceptance rule");
    Ok(())
}
