//! Prefix-cache correctness: a prompt resumed from cached state (the live
//! caches, or the conv snapshot at the previous prompt's end) must give the
//! same next-token logits as prefilling it from scratch.
//!
//! Needs a GPU and the checkpoint, so it is `#[ignore]`d:
//!
//!     flock /tmp/gpu.lock cargo test --release --test inkling_prefix_cache -- --ignored --test-threads 1 --nocapture

use anyhow::Result;
use grout::inkling::InklingEngine;
use grout::inkling::engine::SamplingParams;
use std::path::PathBuf;

/// How closely cached logits must match a fresh prefill (see `check`).
struct Tol {
    min_cosine: f64,
    max_abs_diff: f32,
}

/// Prompts whose cached part was decoded token by token (or verified in
/// speculative rows of varying size, chosen from measured round times, so
/// not bit-reproducible with `--mtp`) against a fresh chunked prefill:
/// decode-vs-prefill rounding over ~100 tokens. Measured over ~100 checks
/// (seeded and unseeded): cosine >= 0.99883, max |diff| <= 3.9. Dropping
/// one reused token gives max |diff| 7.8-11 and flips the argmax by 12+.
const DECODED: Tol = Tol { min_cosine: 0.998, max_abs_diff: 6.0 };
/// The snapshot path: only the prefill chunking differs (cosine 0.99996,
/// max |diff| 0.62 in every run). A conv state not restored gives cosine
/// 0.9989-0.9994, max |diff| 2.2-3.6.
const SNAPSHOT: Tol = Tol { min_cosine: 0.9999, max_abs_diff: 1.5 };
/// KL(fresh || cached) at temperature 1: rounding gives up to ~0.44 at a
/// near-tie between two end-of-turn tokens, a dropped token 12+.
const MAX_KL: f64 = 1.0;
/// The two paths may pick different top tokens only at a near-tie: each
/// pick in the other's top 3, at most this many logits below its top. A
/// near-tie's gap moves by ~0.8 logit between the paths.
const MAX_TIE_GAP: f32 = 1.0;

fn model_dir() -> PathBuf {
    std::env::var("GROUT_INKLING_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../hf_models/inkling_2_mini"))
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += x as f64 * y as f64;
        aa += x as f64 * x as f64;
        bb += y as f64 * y as f64;
    }
    ab / (aa.sqrt() * bb.sqrt())
}

/// Log-softmax in f64.
fn log_softmax(xs: &[f32]) -> Vec<f64> {
    let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = m + xs.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
    xs.iter().map(|&x| x as f64 - lse).collect()
}

/// Token ids by decreasing logit.
fn ranked(xs: &[f32]) -> Vec<usize> {
    let mut v: Vec<usize> = (0..xs.len()).collect();
    v.sort_by(|&i, &j| xs[j].total_cmp(&xs[i]));
    v
}

/// Logits at the end of `ids` prefilled from an empty cache.
fn fresh_logits(e: &mut InklingEngine, ids: &[u32]) -> Result<Vec<f32>> {
    e.reset()?;
    e.set_sampling(None);
    let o = e.generate_ids(ids, 1)?;
    assert_eq!(o.cached_tokens, 0);
    e.logits()
}

/// Cached and fresh logits must be the same distribution up to rounding.
/// The paths process the prompt in different shapes, so the logits differ
/// by rounding noise and a near-tie at the top can swap (seen: tokens
/// 200001 vs 200006 after a tool message); exact argmax equality is not
/// required, only that any swap is a near-tie.
fn check(name: &str, tol: &Tol, cached: &[f32], fresh: &[f32]) {
    let cos = cosine(cached, fresh);
    let max_diff = cached.iter().zip(fresh).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let (lc, lf) = (log_softmax(cached), log_softmax(fresh));
    let kl: f64 = lf.iter().zip(&lc).map(|(&f, &c)| f.exp() * (f - c)).sum();
    let (rc, rf) = (ranked(cached), ranked(fresh));
    let (ac, af) = (rc[0], rf[0]);
    // How far each path ranks the other's pick below its own (0 if equal).
    let gap = (fresh[af] - fresh[ac]).max(cached[ac] - cached[af]);
    let rank = |r: &[usize], t: usize| r.iter().position(|&i| i == t).unwrap();
    eprintln!(
        "{name}: cosine {cos:.6}, max |diff| {max_diff:.4}, KL {kl:.2e}, argmax {ac} vs {af} (gap {gap:.4}), \
         top-5 cached {:?} fresh {:?}",
        &rc[..5],
        &rf[..5]
    );
    assert!(cos > tol.min_cosine, "{name}: cached logits diverge (cosine {cos})");
    assert!(max_diff < tol.max_abs_diff, "{name}: cached logits differ by up to {max_diff}");
    assert!(kl < MAX_KL, "{name}: cached distribution diverges (KL {kl:.3e})");
    if ac != af {
        assert!(
            rank(&rf, ac) < 3 && rank(&rc, af) < 3 && gap < MAX_TIE_GAP,
            "{name}: argmax differs beyond a near-tie ({ac} vs {af}, logit gap {gap:.4})"
        );
    }
}

fn run(mtp: bool) -> Result<()> {
    let mut e = InklingEngine::load(&model_dir(), 8192, 4096)?;
    if mtp {
        e.load_mtp()?;
        // Fixed draft-policy costs: the same rounds (and so the same rounding)
        // every run, so the bounds below see one reproducible case.
        e.set_deterministic(true);
    }
    let tag = if mtp { "mtp" } else { "plain" };
    let p1 = e.encode(&e.render_prompt("Write a short poem about the sea, then explain its meter."))?;
    let tool = e.encode("<|message_tool|>bash<|content_text|>total 12\nREADME.md\nsrc<|end_message|>")?;
    let user = e.encode("<|message_user|><|content_text|>Now make it rhyme.<|end_message|>")?;

    // The sampled turn is seeded so its text (and so the prompts checked) is
    // the same every run.
    let sampled = SamplingParams { seed: Some(0x5eed), ..SamplingParams::default() };
    for (turn_name, sampling) in [("sampled", Some(sampled)), ("greedy", None)] {
        // Turn 1, then turn 2 extends it (live path).
        e.set_sampling(sampling);
        let out1 = e.generate_ids(&p1, 48)?.token_ids;
        let mut p2 = p1.clone();
        p2.extend(&out1);
        p2.extend(&tool);
        e.set_sampling(sampling);
        let o2 = e.generate_ids(&p2, 1)?;
        let live = e.logits()?;
        let expect_live = p1.len() + out1.len() - 1;
        eprintln!("[{tag}/{turn_name}] turn 2 reused {} of {} tokens (live would be {expect_live})", o2.cached_tokens, p2.len());
        // The reply's last token (EOS or the max-tokens cut) is never fed;
        // everything before it must be reused.
        assert!(o2.cached_tokens >= expect_live, "[{tag}/{turn_name}] live state not reused");
        check(&format!("[{tag}/{turn_name}] live"), &DECODED, &live, &fresh_logits(&mut e, &p2)?);

        // Several short turns in a row, as an agent loop does.
        e.set_sampling(sampling);
        e.generate_ids(&p2, 24)?;
        let mut p = p2.clone();
        for round in 0..3 {
            e.set_sampling(sampling);
            let out = e.generate_ids(&p, 24)?.token_ids;
            p.extend(&out);
            p.extend(&tool);
            e.set_sampling(sampling);
            let o = e.generate_ids(&p, 1)?;
            let got = e.logits()?;
            eprintln!("[{tag}/{turn_name}] round {round}: reused {} of {}", o.cached_tokens, p.len());
            check(&format!("[{tag}/{turn_name}] round {round}"), &DECODED, &got, &fresh_logits(&mut e, &p)?);
            // fresh_logits reset the caches: replay to keep the chain going.
            e.set_sampling(sampling);
            e.generate_ids(&p, 1)?;
        }

        // Diverging prompt: shares only p1 (snapshot path).
        e.set_sampling(sampling);
        e.generate_ids(&p1, 16)?;
        let mut p3 = p1.clone();
        p3.extend(&user);
        e.set_sampling(sampling);
        let o3 = e.generate_ids(&p3, 1)?;
        let snap = e.logits()?;
        eprintln!("[{tag}/{turn_name}] diverging prompt reused {} (snapshot at {})", o3.cached_tokens, p1.len());
        assert_eq!(o3.cached_tokens, p1.len());
        check(&format!("[{tag}/{turn_name}] snapshot"), &SNAPSHOT, &snap, &fresh_logits(&mut e, &p3)?);
    }
    Ok(())
}

#[test]
#[ignore]
fn prefix_cache_matches_fresh_prefill() -> Result<()> {
    run(false)
}

#[test]
#[ignore]
fn prefix_cache_matches_fresh_prefill_mtp() -> Result<()> {
    run(true)
}
