//! Gate G3 for the server's backend on real weights: a resumed prefix (append, truncate, restore, also after generation
//! overwrote the ring) against a cold prefill, at cuts around 2048 and 4096, in f16 and NVFP4 KV.
//!
//! Rules. With the same partition of the prompt into blocks the resumed state must give **the same bits** as the cold one:
//! it is the same arithmetic on what must be the same cache. Against a one-shot prefill the partition differs (cuBLAS
//! rounds by block shape), so the G1 logit limits apply: mean KL <= 1e-3, top-1 equal except at near-ties. They hold
//! for f16 only; splits under NVFP4 KV have their own gate (tests/glimmer_reference.rs).
//!
//! Needs the checkpoint and `muse_glimmer_ref/text/p9000`; skips otherwise, or fails with `GLIMMER_REQUIRE=1`.
//! `gpu-run -m "glimmer backend G3" -M 12 -- <test binary> --nocapture --test-threads 1`

use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::Stream;
use cutile::tensor::Tensor;
use grout::glimmer::backend::{Backend, BackendOptions, ImageRows, draft_choice, short_prefill};
use grout::glimmer::spec::{self, Mode};
use grout::inkling::engine::SamplingParams;
use grout::glimmer::config::*;
use grout::glimmer::engine::{MlpPrefill, Policy, argmax, read_into};
use grout::glimmer::memplan::{VisionBytes, kv_choice, weight_bytes_with};
use grout::glimmer::trellis::{PackedTrellisReader, packed_words_per_block};
use grout::glimmer::{dflash, images, kernels, vision, weights};
use grout::qwen4::{Alloc, memlog};
use grout::server::glimmer_worker::{GlimmerBackend, PromptImage};
use grout::server::template::ChatTemplate;
use grout::tok::TokenizerExt as _;
use safetensors::SafeTensors;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Checkpoint and prompt, or a skip.
fn inputs() -> Result<Option<(PathBuf, Vec<u32>)>> {
    let Some(dir) = weights::test_checkpoint().filter(|_| weights::fast_path()) else { return Ok(None) };
    let Ok(f) = std::fs::File::open(weights::test_reference_dir().join("text/p9000.safetensors")) else {
        weights::skip("no reference prompt p9000");
        return Ok(None);
    };
    let map = unsafe { memmap2::Mmap::map(&f) }?;
    let st = SafeTensors::deserialize(&map)?;
    let t = st.tensor("input_ids")?;
    Ok(Some((dir, t.data().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect())))
}

/// `fast`, or `GLIMMER_ARITH`, spelled as for `--arith`.
fn arith() -> Result<Policy> {
    Policy::parse(std::env::var("GLIMMER_ARITH").as_deref().unwrap_or("fast"))
}

/// Drafts verified per round of the last reply. The text must not depend on them, so a test that compares texts has to
/// show that they did differ between the modes.
/// The default global KV format, or the one in `GLIMMER_KV`, spelled as for `--kv-dtype`.
fn kv() -> Option<String> {
    let kv = kv_choice(std::env::var("GLIMMER_KV").ok().as_deref(), &arith().expect("GLIMMER_ARITH")).expect("GLIMMER_KV");
    println!("global KV {}", kv.as_deref().unwrap_or("default"));
    kv
}

/// `GLIMMER_TRELLIS`: a packed trellis file for the MLPs, as for `--trellis-mlp`.
fn trellis() -> Option<PathBuf> {
    std::env::var_os("GLIMMER_TRELLIS").map(PathBuf::from)
}

fn verified(b: &Backend) -> f64 {
    b.spec_stats().map_or(0.0, |s| s.rounds.iter().enumerate().map(|(k, n)| k * n).sum::<usize>() as f64 / s.total_rounds().max(1) as f64)
}

/// `Plain` verifies nothing, `Fixed(15)` nearly everything (the last rounds have less room), `Adaptive` something between.
fn check_verified(mode: Mode, per_round: &[f64]) -> Result<()> {
    let mean = per_round.iter().sum::<f64>() / per_round.len() as f64;
    println!("{mode:?}: {mean:.1} drafts verified per round");
    let want = match mode {
        Mode::Plain => 0.0..=0.0,
        Mode::Adaptive => 1.0..=12.0,
        Mode::Fixed(_) => 13.0..=15.0,
    };
    ensure!(want.contains(&mean), "{mode:?} verified {mean:.1} drafts per round");
    Ok(())
}

fn log_softmax(v: &[f32]) -> Vec<f64> {
    let m = v.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    let z = v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
    v.iter().map(|&x| x as f64 - z).collect()
}

fn kl(a: &[f32], b: &[f32]) -> f64 {
    let (p, q) = (log_softmax(a), log_softmax(b));
    p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum()
}

fn gap(v: &[f32]) -> f32 {
    let mut v = v.to_vec();
    v.sort_unstable_by(|a, b| b.total_cmp(a));
    v[0] - v[1]
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

const STEPS: usize = 4;

/// Logits after `text` is fed as one prefill, and after each of `STEPS` greedy steps: prefill arithmetic, then the step
/// kernels. Both read every local ring and the global rows.
fn finish(b: &mut Backend, text: &[u32]) -> Result<Vec<Vec<f32>>> {
    b.prefill(text, &[], 0)?;
    let mut out = vec![b.engine().last_logits()?];
    for _ in 0..STEPS {
        // Two tokens: the first is fed back, the second is not.
        let (mut got, pos) = (Vec::new(), b.pos());
        b.generate(None, 2, &[], &mut |t| {
            got.push(t);
            true
        })?;
        ensure!(got.len() == 2 && b.tokens().last() == Some(&got[0]) && b.pos() == pos + 1 && b.tokens().len() == pos + 1, "generate's contract");
        out.push(b.engine().last_logits()?);
    }
    Ok(out)
}

/// Blocks as the worker feeds them.
fn feed(b: &mut Backend, ids: &[u32]) -> Result<()> {
    for c in ids.chunks(b.prefill_chunk()) {
        b.prefill(c, &[], 0)?;
    }
    Ok(())
}

/// Drops the backend and waits until the device memory is back, for the next load to plan with: cuda-core frees it on a
/// thread of its own, into the stream's pool, which gives it back at the next synchronization after that.
fn unload(b: Backend) -> Result<()> {
    let stream = b.engine().stream().clone();
    let free = || memlog::free_mib().context("free device memory");
    let want = free()? + (b.engine().weights.stats.device_bytes() >> 20) as f64 * 0.98;
    drop(b);
    let t = Instant::now();
    loop {
        stream.synchronize().map_err(|e| anyhow!("stream sync: {e:?}"))?;
        if free()? >= want {
            break;
        }
        ensure!(t.elapsed().as_secs() < 20, "{:.0} MiB free 20 s after the engine was dropped, expected {want:.0}", free()?);
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

struct Cases {
    kv: &'static str,
    same: usize,
    seen: usize,
    bad: Vec<String>,
}

impl Cases {
    fn check(&mut self, what: String, want: &[Vec<f32>], got: &[Vec<f32>]) {
        let eq = want.iter().zip(got).filter(|(a, b)| same_bits(a, b)).count();
        self.same += eq;
        self.seen += want.len();
        if eq != want.len() {
            let k = want.iter().zip(got).map(|(a, b)| kl(a, b)).fold(0f64, f64::max);
            self.bad.push(format!("{} {what}: {eq} of {} rows bit-identical, worst KL {k:.2e}", self.kv, want.len()));
        }
    }
}

fn resume_cases(kv: &'static str, ids: &[u32], dir: &Path) -> Result<Vec<String>> {
    let opts = BackendOptions {
        max_seq: Some(12288),
        chunk: Some(2048),
        kv: Some(kv.into()),
        policy: arith()?,
        snapshots: 320 << 20,
        warmup: true,
        trellis_mlp: trellis(), ..Default::default()
    };
    let mut b = Backend::load(dir, opts)?;
    let loaded = b.engine().weights.stats.device_bytes();
    let packed = trellis().map(|p| PackedTrellisReader::probe(&p).and_then(packed_words_per_block)).transpose()?;
    let planned = weight_bytes_with(packed.map(|w| 4 * w));
    ensure!(loaded == planned, "weight bytes: planned {planned}, loaded {loaded}");
    let mut c = Cases { kv, same: 0, seen: 0, bad: Vec::new() };
    let (mut kls, mut misses) = (Vec::new(), Vec::new());
    let junk: Vec<u32> = ids.iter().rev().copied().collect();
    for cut in [500, 2047, 2048, 2049, 4095, 4096, 4097, 6100] {
        let suffix = &ids[cut..cut + 300];
        b.reset()?;
        feed(&mut b, &ids[..cut])?;
        let cold = finish(&mut b, suffix)?;

        // Truncate, also after other text was prefilled and generated.
        b.truncate(cut)?;
        let got = finish(&mut b, suffix)?;
        c.check(format!("cut {cut}: truncate"), &cold, &got);
        b.truncate(cut)?;
        feed(&mut b, &junk[..1500])?;
        b.generate(None, 20, &[], &mut |_| true)?;
        ensure!(b.can_truncate(cut), "cut {cut}: 1519 tokens later");
        b.truncate(cut)?;
        let got = finish(&mut b, suffix)?;
        c.check(format!("cut {cut}: truncate after 1519 tokens"), &cold, &got);

        // Restore, twice, after more than a whole ring was written.
        b.truncate(cut)?;
        let id = b.snapshot()?;
        for round in 0..2 {
            feed(&mut b, &junk[round * 100..round * 100 + 4500])?;
            b.generate(None, 60, &[], &mut |_| true)?;
            ensure!(!b.can_truncate(cut), "cut {cut}: the ring should have moved on");
            ensure!(b.can_restore(id), "cut {cut}: snapshot unusable");
            b.restore(id)?;
            ensure!(b.pos() == cut && b.tokens() == &ids[..cut], "restored context");
            let got = finish(&mut b, suffix)?;
            c.check(format!("cut {cut}: restore {round}"), &cold, &got);
        }
        b.free_snapshot(id);

        // A short remainder runs as step blocks, whose rows do not depend on the partition: one by one gives its bits.
        let short = short_prefill(&b.engine().policy, b.engine().trellis());
        for n in [1, 7, 16, 17, 40].into_iter().filter(|&n| n <= short) {
            b.truncate(cut)?;
            let got = finish(&mut b, &suffix[..n])?;
            b.truncate(cut)?;
            for &t in &suffix[..n] {
                b.step(t)?;
            }
            let serial = b.engine().last_logits()?;
            c.check(format!("cut {cut}: {n} short tokens"), &got[..1], &[serial]);
        }

        // Other partitions: split at the cut, and appended to a decoded reply, against one shot.
        b.reset()?;
        feed(&mut b, &ids[..cut + 300])?;
        let shot = b.engine().last_logits()?;
        b.reset()?;
        feed(&mut b, &ids[..cut - 40])?;
        for &t in &ids[cut - 40..cut] {
            b.step(t)?;
        }
        b.prefill(suffix, &[], 0)?;
        let appended = b.engine().last_logits()?;
        for (what, l) in [("split at the cut", &cold[0]), ("append after 40 steps", &appended)] {
            let k = kl(&shot, l);
            kls.push(k);
            if argmax(&shot) != argmax(l) {
                misses.push(gap(&shot));
            }
            println!("{kv} cut {cut}: {what} vs one shot: KL {k:.2e}, top-1 equal {}", argmax(&shot) == argmax(l));
        }
        // Two-term FP4 rows do not depend on the block they are in (cuBLAS's do): bits, while no remainder runs as step blocks.
        let blocks = !(1..=short).contains(&(cut % b.prefill_chunk()));
        if kv == "f16" && b.engine().policy.mlp_prefill == MlpPrefill::W4A4x2 && blocks && !same_bits(&shot, &cold[0]) {
            c.bad.push(format!("{kv} cut {cut}: the split changes bits"));
        }
    }
    let mean = kls.iter().sum::<f64>() / kls.len() as f64;
    println!("{kv}: {} of {} resumed rows bit-identical to cold", c.same, c.seen);
    println!("{kv}: other partitions: mean KL {mean:.2e} over {} rows, top-1 misses at gaps {misses:?}", kls.len());
    // FP4 prefill (GLIMMER_ARITH) and step blocks are two arithmetics, so a partition that moves rows between them is judged by
    // G2 (KL between the two: 3.3e-3 over 4179 rows): reported only.
    if kv == "f16" && arith()?.mlp_prefill == MlpPrefill::W4A16 && !(mean <= 1e-3 && misses.iter().all(|&g| g < 0.1)) {
        c.bad.push(format!("{kv}: mean KL {mean:.2e}, misses {misses:?}"));
    }
    unload(b)?;
    Ok(c.bad)
}

#[test]
fn resumed_prefix_equals_cold_prefill() -> Result<()> {
    let Some((dir, ids)) = inputs()? else { return Ok(()) };
    let mut bad = Vec::new();
    for kv in ["f16", "nvfp4,own"] {
        bad.extend(resume_cases(kv, &ids, &dir)?);
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    Ok(())
}

/// The same contexts with the drafter following: every way back to a prefix gives the cold run's text, and the text of a
/// server without a drafter, greedy and sampled, for fixed and adaptive block lengths.
#[test]
fn drafter_resumes_f16() -> Result<()> {
    resumed_text_with_drafter("f16", &[Mode::Plain, Mode::Fixed(15)])
}

#[test]
fn adaptive_drafter_resumes_f16() -> Result<()> {
    resumed_text_with_drafter("f16", &[Mode::Adaptive])
}

#[test]
fn drafter_resumes_nvfp4() -> Result<()> {
    resumed_text_with_drafter("nvfp4,own", &[Mode::Plain, Mode::Fixed(15)])
}

#[test]
fn adaptive_drafter_resumes_nvfp4() -> Result<()> {
    resumed_text_with_drafter("nvfp4,own", &[Mode::Adaptive])
}

fn resumed_text_with_drafter(kv: &str, drafted: &[Mode]) -> Result<()> {
    let Some((dir, ids)) = inputs()? else { return Ok(()) };
    let policy = arith()?;
    let sampled = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: Some(11) };
    let junk: Vec<u32> = ids.iter().rev().copied().collect();
    const CUTS: [usize; 4] = [500, 2048, 4097, 6100];
    // Texts of the server without a drafter.
    let mut plain: Vec<Vec<u32>> = Vec::new();
    for with in [false, true] {
        let drafter = if with { draft_choice(&dir, Some(true), None, policy)? } else { None };
        let opts = BackendOptions { max_seq: Some(12288), chunk: Some(2048), kv: Some(kv.into()), policy, snapshots: 320 << 20, warmup: true, drafter, trellis_mlp: trellis(), ..Default::default() };
        let mut b = Backend::load(&dir, opts)?;
        ensure!(b.drafter().is_some() == with, "drafter");
        if let Some(d) = b.drafter() {
            let (w, ring, rest) = d.bytes();
            let taps = dflash::TAPS.len() * 2048 * HIDDEN * 4;
            ensure!(w + ring + rest + taps <= b.plan().item("drafter"), "the drafter takes {w} + {ring} + {rest}, taps {taps}; planned {}", b.plan().item("drafter"));
        }
        let modes: &[Mode] = if with { drafted } else { &[Mode::Plain] };
        for &mode in modes {
            let (mut i, mut checked) = (0, Vec::new());
            for cut in CUTS {
                // A prefill chunk after the cut, or short step blocks.
                for (n, sp) in [(300, None), (9, Some(sampled.clone()))] {
                    b.set_policy(spec::Policy::new(mode, true));
                    let mut rate = Vec::new();
                    let mut text = |b: &mut Backend| -> Result<Vec<u32>> {
                        b.prefill(&ids[cut..cut + n], &[], 0)?;
                        let mut t = Vec::new();
                        b.generate(sp.clone(), 64, &[], &mut |x| {
                            t.push(x);
                            true
                        })?;
                        ensure!(b.tokens()[cut + n..] == t[..t.len() - 1], "context after a reply");
                        rate.push(b.spec_stats().map_or(0.0, |s| s.tokens_per_round()));
                        Ok(t)
                    };
                    b.reset()?;
                    feed(&mut b, &ids[..cut])?;
                    let cold = text(&mut b)?;
                    b.truncate(cut)?;
                    ensure!(text(&mut b)? == cold, "{kv} {mode:?} cut {cut}: truncated");
                    b.truncate(cut)?;
                    let id = b.snapshot()?;
                    feed(&mut b, &junk[..4500])?;
                    b.generate(None, 20, &[], &mut |_| true)?;
                    b.restore(id)?;
                    ensure!(text(&mut b)? == cold, "{kv} {mode:?} cut {cut}: restored");
                    b.free_snapshot(id);
                    checked.push(verified(&b));
                    if !with {
                        plain.push(cold);
                    } else {
                        ensure!(plain[i] == cold, "{kv} {mode:?} cut {cut} +{n}: differs from the server without a drafter");
                    }
                    i += 1;
                    if mode != Mode::Plain {
                        println!("{kv} {mode:?} cut {cut} +{n} {}: tok/round cold, cut, restored {rate:.1?}", if sp.is_some() { "sampled" } else { "greedy" });
                    }
                }
            }
            check_verified(mode, &checked)?;
            println!("{kv} drafter {with} {mode:?}: {i} cases x 2 resumes equal");
        }
        unload(b)?;
    }
    Ok(())
}

/// Replies that end inside a round (cancelled, a stop token, `max_new`) leave the cache, the token list and the drafter
/// at the same length, and the next turn gives the text plain decoding gives there.
#[test]
fn replies_ending_inside_a_round() -> Result<()> {
    let Some((dir, ids)) = inputs()? else { return Ok(()) };
    let policy = arith()?;
    let drafter = draft_choice(&dir, Some(true), None, policy)?;
    let opts = BackendOptions { max_seq: Some(4096), chunk: Some(1024), kv: kv(), policy, warmup: true, drafter, trellis_mlp: trellis(), ..Default::default() };
    let mut b = Backend::load(&dir, opts)?;
    const CUT: usize = 1000;
    feed(&mut b, &ids[..CUT])?;
    // The reply from CUT, ended as asked, then a second turn.
    let turn = |b: &mut Backend, mode: Mode, max: usize, stops: &[u32], cancel: usize| -> Result<(Vec<u32>, Vec<u32>)> {
        b.truncate(CUT)?;
        b.set_policy(spec::Policy::new(mode, true));
        b.prefill(&ids[CUT..CUT + 20], &[], 0)?;
        let mut t = Vec::new();
        b.generate(None, max, stops, &mut |x| {
            t.push(x);
            t.len() != cancel
        })?;
        ensure!(t.len() == 1 || b.spec_stats().is_some_and(|s| s.total_rounds() > 0), "no rounds");
        let n = CUT + 20 + t.len() - 1;
        let d = b.drafter().map(|d| d.len());
        ensure!(b.pos() == n && b.tokens().len() == n && d == Some(n), "{} tokens: cache {}, list {}, drafter {d:?}", t.len(), b.pos(), b.tokens().len());
        ensure!(b.tokens()[CUT + 20..] == t[..t.len() - 1], "context after the reply");
        // The last token was not fed: asked again, the model gives it again, whatever the last round accepted.
        let mut again = Vec::new();
        b.generate(None, 1, &[], &mut |x| {
            again.push(x);
            true
        })?;
        ensure!(again[..] == t[t.len() - 1..] && b.pos() == n, "{again:?} after the context of {:?}", t.last());
        b.prefill(&ids[..5], &[], 0)?;
        let mut next = Vec::new();
        b.generate(None, 12, &[], &mut |x| {
            next.push(x);
            true
        })?;
        Ok((t, next))
    };
    let (full, _) = turn(&mut b, Mode::Plain, 40, &[], 0)?;
    let mut inside = 0;
    for n in 1..=24 {
        let want = turn(&mut b, Mode::Plain, n, &[], 0)?;
        ensure!(want.0 == full[..n], "plain {n}");
        ensure!(turn(&mut b, Mode::Fixed(15), n, &[], 0)? == want, "max_new {n}");
        ensure!(turn(&mut b, Mode::Fixed(15), 40, &[], n)? == want, "cancelled at {n}");
        inside += 1;
        // Stops at the token's first occurrence.
        let stop = [full[n - 1]];
        let want = turn(&mut b, Mode::Plain, 40, &stop, 0)?;
        ensure!(turn(&mut b, Mode::Fixed(15), 40, &stop, 0)? == want && want.0.last() == Some(&stop[0]), "stop token at {n}");
    }
    println!("{inside} endings at 1..=24 tokens x (max_new, cancelled, stop token) equal plain decoding");
    b.truncate(CUT)?;
    ensure!(b.generate(None, 1, &[], &mut |_| true).is_err(), "generated from a block that was cut off");
    unload(b)
}

/// "Encodes" an image as the embeddings of given tokens.
struct Echo(Arc<Mutex<Vec<f32>>>);

impl ImageRows for Echo {
    fn prepare(&mut self, _: &[PromptImage], _: &dyn Fn() -> bool) -> Result<()> {
        Ok(())
    }
    fn encode(&mut self, stream: &Arc<Stream>, images: &[PromptImage]) -> Result<Tensor<f32>> {
        let n: usize = images.iter().map(|i| i.tokens).sum();
        let rows = self.0.lock().unwrap().drain(..n * HIDDEN).collect::<Vec<_>>();
        weights::upload_f32(stream, &rows, &[n, HIDDEN])
    }
}

/// Prompts with real pictures: speculation gives the text of plain decoding and of a server without a drafter, also
/// when the turn after the picture is resumed by a cut or from a snapshot.
#[test]
fn drafter_on_image_prompts() -> Result<()> {
    let Some((dir, _)) = inputs()? else { return Ok(()) };
    let policy = arith()?;
    let (tok, template) = (grout::tok::load(&dir.join("tokenizer.json")).map_err(|e| anyhow!("tokenizer: {e}"))?, ChatTemplate::from_model_dir(&dir)?);
    let encode = |t: &str| tok.encode_ids(t, false).map_err(|e| anyhow!("tokenizer: {e}"));
    let next = encode("<|eot|><|start|>user<|message|>And what is at its left edge?<|eot|><|start|>assistant")?;
    let sampled = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: Some(5) };
    let mut prompts = Vec::new();
    for names in [vec!["photo.jpg"], vec!["wide.png"], vec!["max.png"], vec!["red.png", "tall.png", "square.png"]] {
        let mut parts = vec![serde_json::json!({"type": "image"}); names.len()];
        parts.push(serde_json::json!({"type": "text", "text": "Describe everything you can see here."}));
        let ctx = serde_json::json!({"messages": [{"role": "user", "content": parts}], "add_generation_prompt": true, "reasoning_effort": "low", "bos_token": "<|begin_of_text|>"});
        let files = names.iter().map(|n| std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/glimmer/vision").join(n))).collect::<std::io::Result<Vec<_>>>()?;
        let grids = files.iter().map(|f| vision::probe_image(f, vision::MAX_IMAGE_TOKENS)).collect::<Result<Vec<_>>>()?;
        let (ids, at) = vision::expand_images(&encode(&template.render(ctx.as_object().context("context")?)?)?, &grids)?;
        let mut at = at.into_iter();
        let images = files.into_iter().zip(&grids).map(|(f, g)| {
            let start = at.next().context("position")?;
            at.by_ref().take(g.tokens() - 1).for_each(drop);
            Ok(PromptImage { start, tokens: g.tokens(), bytes: Arc::new(f) })
        });
        prompts.push((names, ids, images.collect::<Result<Vec<_>>>()?));
    }
    let mut plain: Vec<Vec<Vec<u32>>> = Vec::new();
    for with in [false, true] {
        let drafter = if with { draft_choice(&dir, Some(true), None, policy)? } else { None };
        let images: Option<(Box<dyn ImageRows + Send>, _)> = Some((Box::new(images::Tower::new(dir.clone())), images::bytes(8192)));
        let mut b = Backend::load(&dir, BackendOptions { max_seq: Some(16384), chunk: Some(8192), kv: kv(), policy, snapshots: 320 << 20, drafter, images, trellis_mlp: trellis(), ..Default::default() })?;
        let modes: &[Mode] = if with { &[Mode::Plain, Mode::Fixed(15), Mode::Adaptive] } else { &[Mode::Plain] };
        for &mode in modes {
            let (mut i, mut checked) = (0, Vec::new());
            for (names, ids, images) in &prompts {
                for sp in [None, Some(sampled.clone())] {
                    b.set_policy(spec::Policy::new(mode, true));
                    let turn = |b: &mut Backend| -> Result<Vec<u32>> {
                        let mut t = Vec::new();
                        b.generate(sp.clone(), 96, &[], &mut |x| {
                            t.push(x);
                            true
                        })?;
                        Ok(t)
                    };
                    b.reset()?;
                    b.prepare_images(images, &|| false)?;
                    b.prefill(ids, images, 0)?;
                    let snap = b.snapshot()?;
                    let first = turn(&mut b)?;
                    let rate = b.spec_stats().map_or(0.0, |s| s.tokens_per_round());
                    checked.push(verified(&b));
                    b.truncate(ids.len())?;
                    b.prefill(&next, &[], 0)?;
                    let cut = turn(&mut b)?;
                    b.restore(snap)?;
                    b.prefill(&next, &[], 0)?;
                    ensure!(turn(&mut b)? == cut, "{names:?} {mode:?}: cut and snapshot differ");
                    b.free_snapshot(snap);
                    let texts = vec![first, cut];
                    if with {
                        ensure!(plain[i] == texts, "{names:?} {mode:?}: differs from the server without a drafter");
                        println!("{names:?} {mode:?} {}: {rate:.1} tok/round", if sp.is_some() { "sampled" } else { "greedy" });
                    } else {
                        println!("{names:?}: {:?}", tok.decode_ids(&texts[0], true).map_err(|e| anyhow!("{e}"))?);
                        plain.push(texts);
                    }
                    i += 1;
                }
            }
            check_verified(mode, &checked)?;
            println!("images, drafter {with} {mode:?}: {i} cases x 3 turns equal");
        }
        unload(b)?;
    }
    Ok(())
}

/// Image rows land on their positions: "images" made of the embeddings of text tokens give the text's bits, with runs
/// across a chunk edge, after an existing prefix.
#[test]
fn image_rows_replace_embeddings() -> Result<()> {
    let Some((dir, ids)) = inputs()? else { return Ok(()) };
    let rows = Arc::new(Mutex::new(Vec::new()));
    let opts = BackendOptions {
        max_seq: Some(8192),
        chunk: Some(1024),
        kv: Some("f16".into()),
        policy: arith()?,
        images: Some((Box::new(Echo(rows.clone())), VisionBytes { resident: 0, peak: 256 << 20 })),
        trellis_mlp: trellis(), ..Default::default()
    };
    let mut b = Backend::load(&dir, opts)?;
    let (head, body) = (&ids[..700], &ids[700..3700]);
    feed(&mut b, head)?;
    b.prefill(body, &[], 0)?;
    let want = b.engine().last_logits()?;

    let runs = [(5usize, 300usize), (900, 400), (2500, 500)];
    let mut masked = body.to_vec();
    for (s, n) in runs {
        let e = b.engine();
        let cap = n.next_multiple_of(64);
        let mut t = body[s..s + n].to_vec();
        t.resize(cap, 0);
        let mut alloc = Alloc::new(e.stream());
        let id = alloc.upload(t, &[cap])?;
        let out = alloc.zeros::<f32>(&[cap, HIDDEN])?;
        let ctx = ExecutionContext::new(e.stream().clone());
        kernels::embed(&ctx, &out, &id, &e.weights.embed, n, true)?;
        let mut h = vec![0f32; n * HIDDEN];
        read_into(e.stream(), &out, 0, &mut h).context("rows")?;
        rows.lock().unwrap().extend(h);
        masked[s..s + n].fill(IMAGE_TOKEN);
    }
    let images: Vec<PromptImage> = runs.iter().map(|&(start, tokens)| PromptImage { start, tokens, bytes: Arc::new(vec![start as u8]) }).collect();
    b.reset()?;
    feed(&mut b, head)?;
    b.prepare_images(&images, &|| false)?;
    b.prefill(&masked, &images, 0)?;
    let got = b.engine().last_logits()?;
    assert!(same_bits(&want, &got), "KL {:.2e}", kl(&want, &got));
    assert!(rows.lock().unwrap().is_empty());
    // Without the rows it is another text: the comparison above means something.
    b.reset()?;
    feed(&mut b, head)?;
    b.prefill(&masked, &[], 0)?;
    let blind = kl(&want, &b.engine().last_logits()?);
    println!("image rows bit-identical to text; KL without them {blind:.2e}");
    assert!(blind > 1e-2);
    unload(b)
}
