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
use grout::glimmer::backend::{Backend, BackendOptions, ImageRows, draft_choice};
use grout::glimmer::spec::{self, Mode};
use grout::inkling::engine::SamplingParams;
use grout::glimmer::config::*;
use grout::glimmer::engine::{Policy, argmax, read_into};
use grout::glimmer::memplan::{VisionBytes, weight_bytes};
use grout::glimmer::{kernels, weights};
use grout::qwen4::Alloc;
use grout::server::glimmer_worker::{GlimmerBackend, PromptImage};
use safetensors::SafeTensors;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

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

/// Drops the backend and drains its stream: only then does the pool give the memory back, for the next load to plan with.
fn unload(b: Backend) -> Result<()> {
    let stream = b.engine().stream().clone();
    drop(b);
    stream.synchronize().map_err(|e| anyhow!("stream sync: {e:?}"))
}

struct Cases {
    kv: &'static str,
    same: usize,
    bad: Vec<String>,
}

impl Cases {
    fn check(&mut self, what: String, want: &[Vec<f32>], got: &[Vec<f32>]) {
        let eq = want.iter().zip(got).filter(|(a, b)| same_bits(a, b)).count();
        self.same += eq;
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
        policy: Policy::parse("fast")?,
        snapshots: 320 << 20,
        warmup: true,
        ..Default::default()
    };
    let mut b = Backend::load(dir, opts)?;
    let loaded = b.engine().weights.stats.device_bytes();
    ensure!(loaded == weight_bytes(), "weight bytes: planned {}, loaded {loaded}", weight_bytes());
    let mut c = Cases { kv, same: 0, bad: Vec::new() };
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
        for n in [1, 7, 16, 17, 40] {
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
    }
    let mean = kls.iter().sum::<f64>() / kls.len() as f64;
    println!("{kv}: {} of {} resumed rows bit-identical to cold", c.same, 8 * (4 * (STEPS + 1) + 5));
    println!("{kv}: other partitions: mean KL {mean:.2e} over {} rows, top-1 misses at gaps {misses:?}", kls.len());
    if kv == "f16" && !(mean <= 1e-3 && misses.iter().all(|&g| g < 0.1)) {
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
    resumed_text_with_drafter("f16")
}

#[test]
fn drafter_resumes_nvfp4() -> Result<()> {
    resumed_text_with_drafter("nvfp4,own")
}

fn resumed_text_with_drafter(kv: &str) -> Result<()> {
    let Some((dir, ids)) = inputs()? else { return Ok(()) };
    let policy = Policy::parse("fast")?;
    let sampled = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: Some(11) };
    let junk: Vec<u32> = ids.iter().rev().copied().collect();
    const CUTS: [usize; 4] = [500, 2048, 4097, 6100];
    // Texts of the server without a drafter.
    let mut plain: Vec<Vec<u32>> = Vec::new();
    for with in [false, true] {
        let drafter = if with { draft_choice(&dir, Some(true), None, policy)? } else { None };
        let opts = BackendOptions { max_seq: Some(12288), chunk: Some(2048), kv: Some(kv.into()), policy, snapshots: 320 << 20, warmup: true, drafter, ..Default::default() };
        let mut b = Backend::load(&dir, opts)?;
        ensure!(b.drafter().is_some() == with, "drafter");
        let modes: &[Mode] = if with { &[Mode::Plain, Mode::Fixed(15), Mode::Adaptive] } else { &[Mode::Plain] };
        for &mode in modes {
            let mut i = 0;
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
            println!("{kv} drafter {with} {mode:?}: {i} cases x 2 resumes equal");
        }
        unload(b)?;
    }
    Ok(())
}

/// "Encodes" an image as the embeddings of given tokens.
struct Echo(Arc<Mutex<Vec<f32>>>);

impl ImageRows for Echo {
    fn prepare(&mut self, _: &[PromptImage]) -> Result<()> {
        Ok(())
    }
    fn encode(&mut self, stream: &Arc<Stream>, images: &[PromptImage]) -> Result<Tensor<f32>> {
        let n: usize = images.iter().map(|i| i.tokens).sum();
        let rows = self.0.lock().unwrap().drain(..n * HIDDEN).collect::<Vec<_>>();
        weights::upload_f32(stream, &rows, &[n, HIDDEN])
    }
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
        policy: Policy::parse("fast")?,
        images: Some((Box::new(Echo(rows.clone())), VisionBytes { resident: 0, peak: 256 << 20 })),
        ..Default::default()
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
    b.prepare_images(&images)?;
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
