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
use grout::glimmer::weights::skip;
use grout::glimmer::config::VOCAB;
use grout::glimmer::dflash;
use grout::glimmer::engine::{BlockKind, BlockOpts, Engine, EngineOptions, GlimmerModel, Policy as Arith};
use grout::glimmer::kv::{KV_BLOCKS, KvFormat, KvSnapshot, LayerKind, Place, Scope};
use grout::glimmer::sample::{SampleParams, Sampler, filtered, sample_host};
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
    let Some(dir) = test_checkpoint() else {
        skip("no checkpoint");
        return Ok(None);
    };
    let arith = std::env::var("GLIMMER_ARITH").unwrap_or_else(|_| "reference".into());
    // `GLIMMER_KV`, spelled as for `--kv-dtype`: another format than the default.
    let kv = grout::glimmer::memplan::kv_choice(std::env::var("GLIMMER_KV").ok().as_deref(), &Arith::parse(&arith)?)?;
    println!("global KV {}", kv.as_deref().unwrap_or("default"));
    // `GLIMMER_TRELLIS`: a packed trellis file for the MLPs.
    let trellis_mlp = std::env::var_os("GLIMMER_TRELLIS").map(std::path::PathBuf::from);
    println!("MLP {}", trellis_mlp.as_ref().map_or("NVFP4".into(), |p| p.display().to_string()));
    Ok(Some(GlimmerModel::load(&dir, &EngineOptions { max_seq, chunk, policy: Arith::parse(&arith)?, kv, trellis_mlp, ..Default::default() })?))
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
/// greedy text (a fixed point mass). Fixed size, set before looking: 3 prompts x 1000 draws x 4 tokens per arm
/// (a rule that is wrong one time in four moves a 1/2 by 1/8, which is 5.6 sigma at this size).
/// `GLIMMER_SPEC_DIST=a` (0, 1 or 2) runs one prompt, so that a GPU hold stays short; each gets a third of alpha.
#[test]
fn speculative_distribution() -> Result<()> {
    let Ok(which) = std::env::var("GLIMMER_SPEC_DIST") else {
        skip("set GLIMMER_SPEC_DIST=0, 1 or 2 (about 10000 blocks each)");
        return Ok(());
    };
    let which: usize = which.parse()?;
    let Some(mut m) = model(4096, 2048)? else { return Ok(()) };
    const N: u64 = 1000;
    const LEN: usize = 4;
    let mut smp = Sampler::new(m.engine.stream())?;
    let sp = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: None };
    let (mut tests, mut broken) = (Vec::new(), Vec::new());
    {
        let i = [1usize, 2, 9][which];
        let mut ids = m.encode(&m.render_user_prompt(PROMPTS[i], "low")?)?;
        // Into the answer, to where the next tokens are open: of the starts in the greedy text, the one whose next LEN
        // top probabilities are closest to 1/2, so that drafts are both taken and refused. Depends on the plain model's
        // probabilities only, not on any draw that is tested.
        const SCAN: usize = 200;
        m.engine.reset();
        let text = m.engine.generate(&ids, SCAN, None, &[200001, 200008], &mut |_| true)?.tokens;
        m.engine.reset();
        m.engine.prefill(&ids)?;
        let p = SampleParams::new(Some(&sp), 0);
        let mut top = Vec::new();
        for &t in &text {
            let c = filtered(&m.engine.last_logits()?, &p);
            let w: Vec<f64> = c.iter().map(|x| (x.1 as f64).exp()).collect();
            top.push(w[0] / w.iter().sum::<f64>());
            m.engine.decode(t)?;
        }
        let off = |k: usize| top[k..k + LEN].iter().map(|p| (p - 0.5).abs()).sum::<f64>();
        let k = (16..top.len().saturating_sub(LEN)).min_by(|&a, &b| off(a).total_cmp(&off(b))).context("a short answer")?;
        println!("prompt {i}: from answer token {k} of {}, top probabilities {:.2?}", top.len(), &top[k..k + LEN]);
        ids.extend(&text[..k]);
        m.engine.reset();
        let greedy = m.engine.generate(&ids, LEN + 1, None, &[], &mut |_| true)?.tokens;
        let full = [&ids[..], &greedy].concat();
        let p0 = ids.len();
        m.engine.reset();
        m.engine.prefill(&ids)?;
        let l0 = m.engine.last_logits()?;
        let trees = m.engine.rows_independent();
        let mut sib_hits = 0;
        // `sibs`: draft wrong at every second position, with the greedy token as an alternative there.
        let mut arm = |spec: bool, base: u64, always_accept: bool, sibs: usize| -> Result<[BTreeMap<Vec<u32>, u64>; LEN + 1]> {
            let mut c: [BTreeMap<Vec<u32>, u64>; LEN + 1] = Default::default();
            for k in 0..N {
                m.engine.kv_mut().truncate(p0)?;
                let seed = base + k;
                let first = sample_host(&l0, &SampleParams::new(Some(&sp), seed), p0).token;
                smp.set(m.engine.stream(), Some(&sp), seed)?;
                let mut d = ReplayDrafter { text: full.clone(), wrong: |_| false, vocab: VOCAB as u32 };
                let mut ds = SiblingReplay { text: full.clone(), from: p0 };
                // Room for two sibling rows beside one draft.
                let mode = if spec { Mode::Fixed(if sibs > 0 { 1 } else { LEN - 1 }) } else { Mode::Plain };
                let mut policy = Policy::new(mode, true);
                policy.set_siblings(sibs);
                let lim = Limits { max_new: LEN, stop: &[], vocab: VOCAB };
                let mut target = EngineTarget::new(&mut m.engine, &smp, &[]);
                let o = if sibs > 0 {
                    run(&mut target, &mut ds, &mut policy, &mut ids.clone(), first, lim, &mut |_| true)?
                } else {
                    run(&mut target, &mut d, &mut policy, &mut ids.clone(), first, lim, &mut |_| true)?
                };
                sib_hits += o.stats.sib_hits;
                let mut t = o.tokens;
                if always_accept && k % 4 == 0 {
                    // A rule that takes the second token's draft unseen one time in four.
                    t[1] = full[p0 + 1];
                }
                (0..LEN).for_each(|j| *c[j].entry(vec![t[j]]).or_insert(0) += 1);
                *c[LEN].entry(t[..2].to_vec()).or_insert(0) += 1;
            }
            Ok(c)
        };
        let (a, b, w) = (arm(false, 1 << 32, false, 0)?, arm(true, 2 << 32, false, 0)?, arm(true, 3 << 32, true, 0)?);
        if trees {
            let c = arm(true, 4 << 32, false, 4)?;
            println!("prompt {i}: {sib_hits} siblings taken in {N} replies");
            ensure!(sib_hits > N as usize / 10, "too few siblings taken to test their rule");
            for j in 0..=LEN {
                let name = if j == LEN { format!("prompt {i}, tokens 0-1") } else { format!("prompt {i}, token {j}") };
                tests.push(gate::two_sample(&format!("{name} (siblings)"), &a[j], &c[j]));
            }
        }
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

/// Drafts `text` (`text[i]` = token at context position `i`), wrong at position `from + 1` and every second after it, where the
/// text's token is the first alternative.
struct SiblingReplay {
    text: Vec<u32>,
    from: usize,
}

impl<C: ?Sized> Drafter<C> for SiblingReplay {
    fn draft(&mut self, _: &C, hist: &[u32], max: usize) -> Result<Draft> {
        let mut d = Draft::default();
        for p in hist.len()..(hist.len() + max).min(self.text.len()) {
            let y = self.text[p];
            let other = |k: u32| ((y + k) % VOCAB as u32, 0.1);
            let wrong = (p - self.from) % 2 == 1;
            d.tokens.push(if wrong { other(1).0 } else { y });
            d.conf.push(0.5);
            d.alts.push(if wrong { [(y, 0.5), other(2), other(3)] } else { [other(1), other(2), other(3)] });
        }
        Ok(d)
    }
}

/// (set, rendered prompt) of the real-drafter test: the selected [`PROMPTS`], or every line of the JSONL file
/// `GLIMMER_SPEC_PROMPT_FILE`, `{"set": "code", "user": "..."}` or `{"set": "tools", "rendered": "<|begin_of_text|>..."}`.
fn dflash_prompts(m: &GlimmerModel) -> Result<Vec<(String, String)>> {
    let Ok(path) = std::env::var("GLIMMER_SPEC_PROMPT_FILE") else {
        return selected()?.into_iter().map(|i| Ok(("builtin".into(), m.render_user_prompt(PROMPTS[i], "low")?))).collect();
    };
    let mut out = Vec::new();
    for l in std::fs::read_to_string(&path).with_context(|| path.clone())?.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(l)?;
        let get = |k: &str| v[k].as_str().map(str::to_owned);
        let text = match (get("rendered"), get("user")) {
            (Some(t), _) => t,
            (None, Some(u)) => m.render_user_prompt(&u, "low")?,
            _ => anyhow::bail!("{path}: a line without \"user\" or \"rendered\""),
        };
        out.push((get("set").unwrap_or_else(|| "file".into()), text));
    }
    ensure!(!out.is_empty(), "{path}: no prompts");
    Ok(out)
}

/// The real drafter: speculative text == plain text at full blocks and with the adaptive policy, with the acceptance and
/// times of each arm. Needs the assistant checkpoint and the cuda-oxide kernels.
#[test]
fn dflash_text_is_plain_text() -> Result<()> {
    let Some(mut m) = model(4096, 2048)? else { return Ok(()) };
    let Some(dir) = dflash::default_dir(&m.dir).filter(|_| dflash::available()) else {
        skip("no DFlash checkpoint or no cuda-oxide kernels");
        return Ok(());
    };
    let (stream, weights) = (m.engine.stream().clone(), m.engine.weights.clone());
    let mut d = dflash::Drafter::load(&dir, &stream, weights, dflash::ring_for(m.engine.kv().config().ring_rows()))?;
    let mut smp = Sampler::new(&stream)?;
    let strict = strict(&m.engine);
    let sampled = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: None };
    let n_new: usize = std::env::var("GLIMMER_SPEC_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    let mut bad = Vec::new();
    let mut totals: BTreeMap<String, SpecStats> = BTreeMap::new();
    // The first block of a size compiles and captures its graph: keep that out of the times.
    let warm = m.encode("<|begin_of_text|>One, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve, thirteen.")?;
    ensure!(warm.len() > ROWS_MAX, "warm-up text");
    for (taps, sp) in [(&[][..], None), (&dflash::TAPS[..], None), (&dflash::TAPS[..], Some(&sampled))] {
        smp.set(&stream, sp, 1)?;
        for rows in 1..=ROWS_MAX {
            m.engine.reset();
            m.engine.prefill(&warm)?;
            for _ in 0..2 {
                let mut t = EngineTarget::new(&mut m.engine, &smp, taps);
                t.verify(&warm[..rows])?;
                t.commit(rows)?;
            }
        }
    }
    println!("greedy; sampled = T 1.0, top-p 0.95, top-k 64; {n_new} tokens; strict {strict}");
    let mut worst = (f64::INFINITY, String::new());
    for (i, (set, text)) in dflash_prompts(&m)?.into_iter().enumerate() {
        let ids = m.encode(&text)?;
        for (kind, sp) in [("greedy", None), ("sampled", Some(&sampled))] {
            let seed = 7000 + i as u64;
            let rq = Request { cached: &[], prompt: &ids, sampling: sp, seed, max_new: n_new, stop: &[200001, 200008], taps: &[] };
            m.engine.reset();
            let plain = generate(&mut m.engine, &mut smp, &mut NgramDrafter::default(), &mut Policy::new(Mode::Plain, true), &rq, &mut |_| true)?;
            totals.entry(format!("{set} {kind} plain")).or_default().add(&plain.stats);
            println!("{set} {i} ({} prompt tokens) {kind} plain: {}", ids.len(), plain.stats.line());
            let rq = Request { taps: &dflash::TAPS, ..rq };
            // With draft siblings where the engine takes trees (`GLIMMER_ARITH=w4a4x2` and the like).
            let arms: [(&str, Mode, bool, usize); 4] = [
                ("M16", Mode::Fixed(DRAFTS_MAX), true, 0),
                ("adaptive", Mode::Adaptive, false, 0),
                ("M8+sib4", Mode::Fixed(8), true, 4),
                ("adaptive+sib4", Mode::Adaptive, false, 4),
            ];
            let trees = m.engine.rows_independent();
            for (name, mode, fixed, sibs) in arms.into_iter().filter(|a| a.3 == 0 || trees) {
                m.engine.reset();
                d.reset();
                let mut policy = Policy::new(mode, fixed);
                policy.set_siblings(sibs);
                let o = generate(&mut m.engine, &mut smp, &mut DflashDrafter::new(&mut d), &mut policy, &rq, &mut |_| true)?;
                ensure!(sibs == 0 || o.stats.total_rounds() == 0 || o.stats.sib_rows > 0, "{set} {i} {kind} {name}: no sibling was verified");
                ensure!(d.len() == m.engine.len(), "drafter context {}, target {}", d.len(), m.engine.len());
                println!("{set} {i} ({} prompt tokens) {kind} {name}: {}", ids.len(), o.stats.line());
                totals.entry(format!("{set} {kind} dflash {name}")).or_default().add(&o.stats);
                let ratio = o.stats.tps() / plain.stats.tps();
                println!(
                    "RESULT {set} {i} {kind} {name}: {:.1} tok/s, plain {:.1}, ratio {ratio:.3}, {:.2} tok/round, {}",
                    o.stats.tps(), plain.stats.tps(), o.stats.tokens_per_round(),
                    if o.tokens == plain.tokens { "identical" } else { "DIFFERS" }
                );
                if ratio < worst.0 {
                    worst = (ratio, format!("{set} {i} {kind} {name}"));
                }
                if let Some(k) = (0..plain.tokens.len().max(o.tokens.len())).find(|&k| plain.tokens.get(k) != o.tokens.get(k)) {
                    let hist = [&ids[..], &plain.tokens[..k]].concat();
                    let g = gap_after(&mut m.engine, &hist, ids.len(), &SampleParams::new(sp, seed))?;
                    println!("prompt {i} {kind} {name}: differs from plain at token {k} of {}, score gap {g:.2e}", plain.tokens.len());
                    if strict || !(g < 0.1) {
                        bad.push(format!("prompt {i} {kind} {name}: token {k}, gap {g:.2e}"));
                    }
                }
            }
        }
    }
    totals.iter().for_each(|(k, s)| println!("{k:34} {}", s.line()));
    println!("lowest ratio to plain: {:.3} ({})", worst.0, worst.1);
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    Ok(())
}

/// Prompts with the same first `long` tokens form a group (they differ in the system turn ahead of the document). For each
/// prompt its group, and for each group a member and the positions all members share, less one: each prompt keeps at
/// least its last token to feed. `long` = 0: one group with an empty head.
fn heads(ids: &[&[u32]], long: usize) -> (Vec<usize>, Vec<(usize, usize)>) {
    if long == 0 {
        return (vec![0; ids.len()], vec![(0, 0)]);
    }
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let of = ids
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let g = groups.iter().position(|&(j, _)| x.get(..long).is_some_and(|h| ids[j].get(..long) == Some(h)));
            let g = g.unwrap_or_else(|| {
                groups.push((i, x.len() - 1));
                groups.len() - 1
            });
            let (j, n) = groups[g];
            let n = n.min(x.len() - 1);
            groups[g].1 = (0..n).find(|&k| x[k] != ids[j][k]).unwrap_or(n);
            g
        })
        .collect();
    (of, groups)
}

/// Target KV and drafter context after a prefix (empty: the empty state).
struct Snapshot(Option<(KvSnapshot, dflash::DraftSnapshot)>);

impl Snapshot {
    /// `full`: keeps the global rows too (on the host), for when another prefix is prefilled over them.
    fn new(e: &mut Engine, d: &mut dflash::Drafter, ids: &[u32], full: bool) -> Result<Self> {
        e.reset();
        d.reset();
        if ids.is_empty() {
            return Ok(Self(None));
        }
        let mut a = DflashDrafter::new(d);
        feed(e, &mut a, ids, None, false, &dflash::TAPS, 0)?;
        a.idle(e)?;
        let stream = e.stream().clone();
        Ok(Self(Some((e.kv().snapshot(&stream, if full { Place::Host } else { Place::Device }, if full { Scope::Full } else { Scope::Local })?, d.snapshot()?))))
    }

    fn restore(&self, e: &mut Engine, d: &mut dflash::Drafter) -> Result<()> {
        let Some((kv, ds)) = &self.0 else {
            e.reset();
            d.reset();
            return Ok(());
        };
        let stream = e.stream().clone();
        e.kv_mut().restore(&stream, kv)?;
        d.restore(ds)
    }
}

/// Draft acceptance on fixed texts, so that MLP formats can be compared at the same contexts. `GLIMMER_FIXED_GEN=OUT.jsonl`
/// writes this format's greedy and sampled answers to the prompts; `GLIMMER_FIXED_TEXTS=A.jsonl,B.jsonl,..` with
/// `GLIMMER_FIXED_OUT=OUT.jsonl` drafts and verifies a full block every 8 tokens of those answers and writes drafts and
/// selections. The sampling noise differs from the one the texts were written with. Skips without either.
///
/// Long context: `GLIMMER_FIXED_PREFIX=FILE` with `GLIMMER_FIXED_PREFIX_TOKENS=N` puts the first N tokens of that file into
/// every user turn, ahead of the question. The head that prompts with the same system turn share is prefilled once and
/// every text starts from a snapshot of it.
#[test]
fn dflash_fixed_texts() -> Result<()> {
    use std::io::Write;
    let (generate_to, texts) = (std::env::var("GLIMMER_FIXED_GEN").ok(), std::env::var("GLIMMER_FIXED_TEXTS").ok());
    if generate_to.is_none() && texts.is_none() {
        skip("neither GLIMMER_FIXED_GEN nor GLIMMER_FIXED_TEXTS");
        return Ok(());
    }
    const STRIDE: usize = 8;
    const STOP: [u32; 2] = [200001, 200008];
    let prefix = std::env::var("GLIMMER_FIXED_PREFIX").ok();
    let long = match &prefix {
        None => 0,
        Some(_) => std::env::var("GLIMMER_FIXED_PREFIX_TOKENS").context("GLIMMER_FIXED_PREFIX_TOKENS")?.parse::<usize>()?,
    };
    let Some(mut m) = model(long + 8192, if long > 0 { 8192 } else { 2048 })? else { return Ok(()) };
    let dir = dflash::default_dir(&m.dir).filter(|_| dflash::available()).context("no DFlash checkpoint or no cuda-oxide kernels")?;
    let (stream, weights) = (m.engine.stream().clone(), m.engine.weights.clone());
    let mut d = dflash::Drafter::load(&dir, &stream, weights, dflash::ring_for(m.engine.kv().config().ring_rows()))?;
    let mut smp = Sampler::new(&stream)?;
    let sampled = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: None };
    let doc = match &prefix {
        None => String::new(),
        Some(path) => {
            let ids = m.encode(&std::fs::read_to_string(path).with_context(|| path.clone())?)?;
            ensure!(ids.len() >= long, "{path}: {} tokens, {long} needed", ids.len());
            m.decode_text(&ids[..long], false)?
        }
    };
    // The prompts with the document in their user turn.
    let prompts = |m: &GlimmerModel| -> Result<Vec<(String, Vec<u32>)>> {
        dflash_prompts(m)?
            .into_iter()
            .map(|(set, text)| {
                let text = if doc.is_empty() {
                    text
                } else {
                    const USER: &str = "<|start|>user<|message|>";
                    ensure!(text.contains(USER), "a prompt without a user turn");
                    text.replacen(USER, &format!("{USER}{doc}\n\n"), 1)
                };
                Ok((set, m.encode(&text)?))
            })
            .collect()
    };
    let kinds = [("greedy", None), ("sampled", Some(&sampled))];
    if let Some(path) = generate_to {
        let mut f = std::fs::File::create(&path)?;
        let all = prompts(&m)?;
        let (of, groups) = heads(&all.iter().map(|x| &x.1[..]).collect::<Vec<_>>(), long);
        let bases = groups.iter().map(|&(j, n)| Snapshot::new(&mut m.engine, &mut d, &all[j].1[..n], groups.len() > 1)).collect::<Result<Vec<_>>>()?;
        for (i, (set, ids)) in all.iter().enumerate() {
            let (head, base) = (groups[of[i]].1, &bases[of[i]]);
            ensure!(head >= long, "prompt {i} shares {head} tokens of its head only");
            for (kind, sp) in kinds {
                base.restore(&mut m.engine, &mut d)?;
                let rq = Request { cached: &ids[..head], prompt: &ids[head..], sampling: sp, seed: 7000 + i as u64, max_new: 384, stop: &STOP, taps: &dflash::TAPS };
                let o = generate(&mut m.engine, &mut smp, &mut DflashDrafter::new(&mut d), &mut Policy::new(Mode::Fixed(DRAFTS_MAX), true), &rq, &mut |_| true)?;
                writeln!(f, "{}", serde_json::json!({"set": set, "i": i, "kind": kind, "prompt": ids, "out": o.tokens}))?;
            }
        }
        return Ok(());
    }
    let mut f = std::fs::File::create(std::env::var("GLIMMER_FIXED_OUT").context("GLIMMER_FIXED_OUT")?)?;
    let texts = texts.unwrap();
    // The heads the prompts of all files share, each prefilled once.
    let mut all = Vec::new();
    for path in texts.split(',').filter(|_| long > 0) {
        for l in std::fs::read_to_string(path).with_context(|| path.to_owned())?.lines() {
            let v: serde_json::Value = serde_json::from_str(l)?;
            all.push(serde_json::from_value::<Vec<u32>>(v["prompt"].clone())?);
        }
    }
    let all: Vec<&[u32]> = all.iter().map(|x| &x[..]).collect();
    let (_, groups) = heads(&all, long);
    let mut bases = Vec::new();
    for &(j, n) in &groups {
        ensure!(long == 0 || n >= long, "a group of prompts shares {n} tokens only, the document has {long}");
        let ids: &[u32] = if long == 0 { &[] } else { &all[j][..n] };
        bases.push((ids.to_vec(), Snapshot::new(&mut m.engine, &mut d, ids, groups.len() > 1)?));
    }
    for path in texts.split(',') {
        let (mut rounds, mut acc) = (0usize, 0usize);
        for l in std::fs::read_to_string(path).with_context(|| path.to_owned())?.lines() {
            let v: serde_json::Value = serde_json::from_str(l)?;
            let ids = |k: &str| -> Result<Vec<u32>> { Ok(serde_json::from_value(v[k].clone())?) };
            let (prompt, out) = (ids("prompt")?, ids("out")?);
            let (kind, sp) = *kinds.iter().find(|k| Some(k.0) == v["kind"].as_str()).context("kind")?;
            let text = [&prompt[..], &out[..]].concat();
            let (head, base) = bases.iter().find(|b| prompt.starts_with(&b.0)).context("a prompt without a head")?;
            let head = head.len();
            base.restore(&mut m.engine, &mut d)?;
            smp.set(&stream, sp, 9000 + v["i"].as_u64().context("i")?)?;
            let mut a = DflashDrafter::new(&mut d);
            feed(&mut m.engine, &mut a, &prompt[head..], None, false, &dflash::TAPS, 0)?;
            let mut p = prompt.len();
            // `p` tokens are committed and `text[p]` is the anchor. Only whole strides, so every format sees the same blocks.
            while p + STRIDE < text.len() {
                let mut t = EngineTarget::new(&mut m.engine, &smp, &dflash::TAPS);
                let mut ds = a.draft(t.ctx(), &text[..=p], DRAFTS_MAX)?.tokens;
                let good = ds.iter().take_while(|&&x| (x as usize) < VOCAB).count();
                ds.truncate(ds[..good].iter().position(|x| STOP.contains(x)).map_or(good, |k| k + 1));
                let ys = t.verify(&[&[text[p]], &ds[..]].concat())?;
                t.engine.rollback()?;
                let n = accepted(&ds, &ys);
                (rounds, acc) = (rounds + 1, acc + n);
                writeln!(f, "{}", serde_json::json!({"src": path, "set": v["set"], "i": v["i"], "kind": kind, "p": p - prompt.len(), "n": n, "d": ds, "y": ys}))?;
                t.verify(&text[p..p + STRIDE])?;
                t.commit(STRIDE)?;
                a.committed(t.ctx(), STRIDE)?;
                p += STRIDE;
            }
            a.idle(&m.engine)?;
            ensure!(d.len() == m.engine.len(), "drafter context {}, target {}", d.len(), m.engine.len());
        }
        println!("{path}: {rounds} anchors, {:.3} accepted", acc as f64 / rounds.max(1) as f64);
    }
    Ok(())
}

/// Seconds per block length (target with taps and selection; drafter with the append of that many rows), the source of
/// [`FIXED_COSTS`]. Prints medians; asserts nothing about them.
#[test]
fn round_costs() -> Result<()> {
    let Some(mut m) = model(8192, 2048)? else { return Ok(()) };
    let text = PROMPTS.iter().cycle().take(220).enumerate().map(|(i, p)| format!("{i}. {p}\n")).collect::<String>();
    let ids = m.encode(&format!("<|begin_of_text|>{text}"))?;
    let stream = m.engine.stream().clone();
    let mut d = match dflash::default_dir(&m.dir).filter(|_| dflash::available()) {
        Some(dir) => Some(dflash::Drafter::load(&dir, &stream, m.engine.weights.clone(), dflash::ring_for(m.engine.kv().config().ring_rows()))?),
        None => None,
    };
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2] * 1e3
    };
    let sampled = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: None };
    for p0 in [500usize, 4000] {
        for (kind, sp) in [("greedy", None), ("sampled", Some(&sampled))] {
            m.engine.reset();
            d.iter_mut().for_each(|d| d.reset());
            let mut smp = Sampler::new(&stream)?;
            smp.set(&stream, sp, 1)?;
            let e = &mut m.engine;
            {
                let mut a = d.as_mut().map(DflashDrafter::new);
                e.prefill_with(&ids[..p0], None, &dflash::TAPS, &mut |e, pos0, t| a.as_mut().map_or(Ok(()), |a| a.prefilled(e, t, p0 - pos0 - t)))?;
            }
            for rows in 1..=ROWS_MAX {
                let (mut tv, mut td) = (Vec::new(), Vec::new());
                for rep in 0..24 {
                    e.kv_mut().truncate(p0)?;
                    if let Some(d) = d.as_mut() {
                        d.truncate(p0)?;
                    }
                    let mut tg = EngineTarget::new(&mut *e, &smp, &dflash::TAPS);
                    let t0 = std::time::Instant::now();
                    tg.verify(&ids[p0..p0 + rows])?;
                    let t1 = std::time::Instant::now();
                    tg.commit(rows)?;
                    // The first blocks of a size compile and capture.
                    if rep >= 4 {
                        tv.push((t1 - t0).as_secs_f64());
                    }
                    if let Some(d) = d.as_mut() {
                        let mut a = DflashDrafter::new(d);
                        a.committed(e, rows)?;
                        let t0 = std::time::Instant::now();
                        a.draft(e, &ids[..p0 + rows + 1], DRAFTS_MAX)?;
                        if rep >= 4 {
                            td.push(t0.elapsed().as_secs_f64());
                        }
                    }
                }
                let draft = if td.is_empty() { "-".into() } else { format!("{:.2}", med(&mut td)) };
                println!("costs p0 {p0} {kind} rows {rows}: verify {:.2} ms, draft {draft} ms", med(&mut tv));
            }
        }
    }
    Ok(())
}

/// A server's session with the real drafter: a long prompt, then appends (as short step blocks and as a prefill chunk),
/// cuts inside the ring, and a cut behind it through a KV snapshot. Every turn's text must equal that of plain decoding
/// taken through the same engine calls, with f16 and with NVFP4 KV.
#[test]
fn resumed_context_with_drafter() -> Result<()> {
    let Some(ck) = test_checkpoint() else {
        skip("no checkpoint");
        return Ok(());
    };
    const CUT: usize = 2900;
    for kv in ["f16", "nvfp4,own"] {
        let opts = EngineOptions { max_seq: 8192, chunk: 2048, policy: Arith::parse("fast")?, kv: Some(kv.into()), ..Default::default() };
        let mut m = GlimmerModel::load(&ck, &opts)?;
        let Some(dir) = dflash::default_dir(&m.dir).filter(|_| dflash::available()) else {
            skip("no DFlash checkpoint or no cuda-oxide kernels");
            return Ok(());
        };
        ensure!(m.engine.rows_independent(), "{kv}: rows depend on the block");
        let text = PROMPTS.iter().cycle().take(220).enumerate().map(|(i, p)| format!("{i}. {p}\n")).collect::<String>();
        let ids = m.encode(&format!("<|begin_of_text|>{text}"))?;
        ensure!(ids.len() > 5600, "text of {} tokens", ids.len());
        let stream = m.engine.stream().clone();
        let mut d = dflash::Drafter::load(&dir, &stream, m.engine.weights.clone(), dflash::ring_for(m.engine.kv().config().ring_rows()))?;
        let mut smp = Sampler::new(&stream)?;
        let sampled = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: None };
        for sp in [None, Some(&sampled)] {
            let mut turns: Vec<Vec<Vec<u32>>> = Vec::new();
            for (arm, mode) in [("plain", Mode::Plain), ("M16", Mode::Fixed(DRAFTS_MAX)), ("adaptive", Mode::Adaptive)] {
                m.engine.reset();
                d.reset();
                let e = &mut m.engine;
                let mut policy = Policy::new(mode, true);
                let mut hist: Vec<u32> = Vec::new();
                let mut out = Vec::new();
                let mut line = format!("{kv} {} {arm}:", if sp.is_some() { "sampled" } else { "greedy" });
                // One turn: feed, first token, 48 tokens in all.
                let mut turn = |e: &mut Engine, d: &mut dflash::Drafter, hist: &mut Vec<u32>, new: &[u32], short: bool, seed: u64| -> Result<()> {
                    let mut a = DflashDrafter::new(d);
                    let rows = feed(e, &mut a, new, None, short, &dflash::TAPS, 0)?;
                    hist.extend_from_slice(new);
                    smp.set(&stream, sp, seed)?;
                    let first = first_token(e, &smp, rows)?;
                    let lim = Limits { max_new: 48, stop: &[], vocab: VOCAB };
                    let mut t = EngineTarget::new(&mut *e, &smp, &dflash::TAPS);
                    let o = run(&mut t, &mut a, &mut policy, hist, first, lim, &mut |_| true)?;
                    hist.truncate(e.len());
                    ensure!(d.len() == e.len() && hist.len() == e.len(), "drafter {}, text {}, cache {}", d.len(), hist.len(), e.len());
                    line += &format!(" {:.2}", o.stats.tokens_per_round());
                    out.push(o.tokens);
                    Ok(())
                };
                turn(e, &mut d, &mut hist, &ids[..CUT], false, 1)?;
                e.kv_mut().truncate(CUT)?;
                d.truncate(CUT)?;
                hist.truncate(CUT);
                let (snap, dsnap) = (e.kv().snapshot(&stream, Place::Device, Scope::Local)?, d.snapshot()?);
                // Appends: 5 and 37 tokens as step blocks (the second: 16 + 16 + 5), 300 as a prefill chunk.
                turn(e, &mut d, &mut hist, &ids[CUT..CUT + 5], true, 2)?;
                turn(e, &mut d, &mut hist, &ids[100..137], true, 3)?;
                turn(e, &mut d, &mut hist, &ids[200..500], false, 4)?;
                // A cut the rings still hold.
                ensure!(e.kv().can_truncate(CUT + 3), "{kv}: cut inside the ring");
                e.kv_mut().truncate(CUT + 3)?;
                d.truncate(CUT + 3)?;
                hist.truncate(CUT + 3);
                turn(e, &mut d, &mut hist, &ids[40..60], true, 5)?;
                // One they do not: both come back from their snapshots, then the target only, with an empty drafter.
                turn(e, &mut d, &mut hist, &ids[..2600], false, 6)?;
                ensure!(!e.kv().can_truncate(CUT), "{kv}: the ring should have moved on");
                e.kv_mut().restore(&stream, &snap)?;
                d.restore(&dsnap)?;
                ensure!(d.visible() == 2047, "{} drafter keys after the restore", d.visible());
                hist.truncate(CUT);
                turn(e, &mut d, &mut hist, &ids[CUT..CUT + 9], true, 7)?;
                e.kv_mut().restore(&stream, &snap)?;
                d.reset();
                d.skip(CUT)?;
                hist.truncate(CUT);
                turn(e, &mut d, &mut hist, &ids[CUT..CUT + 9], true, 7)?;
                println!("{line} tok/round per turn (last two: drafter restored, drafter empty)");
                turns.push(out);
            }
            for (k, arm) in ["M16", "adaptive"].iter().enumerate() {
                for (t, (a, b)) in turns[0].iter().zip(&turns[k + 1]).enumerate() {
                    ensure!(a == b, "{kv} {arm}: turn {t} differs from plain");
                }
            }
        }
        println!("{kv}: 8 turns x 2 arms x (greedy, sampled) equal plain decoding");
    }
    Ok(())
}

/// The drafter runs out of positions inside a reply: the loop goes on with plain steps, text as plain.
#[test]
fn drafter_out_of_positions() -> Result<()> {
    let Some(mut m) = model(4096, 2048)? else { return Ok(()) };
    let Some(dir) = dflash::default_dir(&m.dir).filter(|_| dflash::available()) else {
        skip("no DFlash checkpoint or no cuda-oxide kernels");
        return Ok(());
    };
    let stream = m.engine.stream().clone();
    let mut d = dflash::Drafter::load(&dir, &stream, m.engine.weights.clone(), dflash::ring_for(m.engine.kv().config().ring_rows()))?;
    let mut smp = Sampler::new(&stream)?;
    smp.set(&stream, None, 1)?;
    let ids = m.encode(&format!("<|begin_of_text|>{}", PROMPTS[1]))?;
    let rq = Request { cached: &[], prompt: &ids, sampling: None, seed: 1, max_new: 80, stop: &[], taps: &[] };
    m.engine.reset();
    let plain = generate(&mut m.engine, &mut smp, &mut NgramDrafter::default(), &mut Policy::new(Mode::Plain, true), &rq, &mut |_| true)?;
    let rq = Request { taps: &dflash::TAPS, ..rq };
    for mode in [Mode::Fixed(DRAFTS_MAX), Mode::Adaptive] {
        m.engine.reset();
        d.reset();
        d.set_max_positions(ids.len() + 80);
        let o = generate(&mut m.engine, &mut smp, &mut DflashDrafter::new(&mut d), &mut Policy::new(mode, true), &rq, &mut |_| true)?;
        let empty = o.stats.rounds[0] - o.stats.plain;
        println!("{empty} rounds asked for a draft and got none or kept none; {}", o.stats.line());
        ensure!(!matches!(mode, Mode::Fixed(_)) || empty > 0, "the reply never came near the last position");
        ensure!(o.tokens == plain.tokens, "text differs from plain");
        ensure!(d.len() == m.engine.len(), "drafter {}, engine {}", d.len(), m.engine.len());
    }
    Ok(())
}

/// 8192-row chunks: after a long prefill the target's rings still take a deep cut, and the drafter must follow it.
#[test]
fn drafter_follows_a_deep_cut() -> Result<()> {
    let Some(mut m) = model(16384, 8192)? else { return Ok(()) };
    let Some(dir) = dflash::default_dir(&m.dir).filter(|_| dflash::available()) else {
        skip("no DFlash checkpoint or no cuda-oxide kernels");
        return Ok(());
    };
    let stream = m.engine.stream().clone();
    let ring = dflash::ring_for(m.engine.kv().config().ring_rows());
    let mut d = dflash::Drafter::load(&dir, &stream, m.engine.weights.clone(), ring)?;
    let text = PROMPTS.iter().cycle().take(600).enumerate().map(|(i, p)| format!("{i}. {p}\n")).collect::<String>();
    let ids = m.encode(&format!("<|begin_of_text|>{text}"))?;
    ensure!(ids.len() > 12000, "text of {} tokens", ids.len());
    for (total, cut) in [(8000usize, 3000usize), (12000, 5000)] {
        m.engine.reset();
        d.reset();
        let t = std::time::Instant::now();
        feed(&mut m.engine, &mut DflashDrafter::new(&mut d), &ids[..total], None, false, &dflash::TAPS, 0)?;
        stream.synchronize().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let with = t.elapsed().as_secs_f64();
        m.engine.kv_mut().truncate(cut)?;
        ensure!(d.truncate(cut)? == 2047, "{total} -> {cut}: {} of 2047 drafter keys", d.visible());
        let a = (d.context_rows(cut - 2047, cut)?, d.draft(ids[cut], ROWS_MAX)?);
        // The same context from the same taps, never longer than the cut.
        m.engine.reset();
        let t = std::time::Instant::now();
        feed(&mut m.engine, &mut NgramDrafter::default(), &ids[..total], None, false, &dflash::TAPS, 0)?;
        stream.synchronize().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        println!("prefill of {total} tokens: {with:.3} s with the drafter, {:.3} s without", t.elapsed().as_secs_f64());
        m.engine.reset();
        d.reset();
        feed(&mut m.engine, &mut DflashDrafter::new(&mut d), &ids[..cut], None, false, &dflash::TAPS, 0)?;
        let b = d.draft(ids[cut], ROWS_MAX)?;
        println!("{total} -> {cut}: after the cut {:?}, prefilled to the cut {:?}", &a.1.tokens[..6], &b.tokens[..6]);
        ensure!(!a.0.is_empty() && a.1.conf.iter().all(|c| c.is_finite()), "context after the cut");
    }
    Ok(())
}
