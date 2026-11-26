//! Prefix-cache correctness: a prompt resumed from cached state (the live
//! caches, or the conv snapshot at the previous prompt's end) must give the
//! same next-token logits as prefilling it from scratch.
//!
//! Needs a GPU and the checkpoint, so it is `#[ignore]`d:
//!
//!     flock /tmp/gpu.lock cargo test --release --test inkling_prefix_cache -- --ignored --nocapture

use anyhow::Result;
use grout::inkling::InklingEngine;
use grout::inkling::engine::SamplingParams;
use std::path::PathBuf;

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

fn argmax(xs: &[f32]) -> usize {
    (0..xs.len()).max_by(|&i, &j| xs[i].total_cmp(&xs[j])).unwrap()
}

/// Logits at the end of `ids` prefilled from an empty cache.
fn fresh_logits(e: &mut InklingEngine, ids: &[u32]) -> Result<Vec<f32>> {
    e.reset()?;
    e.set_sampling(None);
    let o = e.generate_ids(ids, 1)?;
    assert_eq!(o.cached_tokens, 0);
    e.logits()
}

fn check(name: &str, cached: &[f32], fresh: &[f32]) {
    let cos = cosine(cached, fresh);
    let max_diff = cached.iter().zip(fresh).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("{name}: cosine {cos:.6}, max |diff| {max_diff:.4}, argmax {} vs {}", argmax(cached), argmax(fresh));
    assert!(cos > 0.999, "{name}: cached logits diverge (cosine {cos})");
    assert_eq!(argmax(cached), argmax(fresh), "{name}: argmax differs");
}

fn run(mtp: bool) -> Result<()> {
    let mut e = InklingEngine::load(&model_dir(), 8192, 4096)?;
    if mtp {
        e.load_mtp()?;
    }
    let tag = if mtp { "mtp" } else { "plain" };
    let p1 = e.encode(&e.render_prompt("Write a short poem about the sea, then explain its meter."))?;
    let tool = e.encode("<|message_tool|>bash<|content_text|>total 12\nREADME.md\nsrc<|end_message|>")?;
    let user = e.encode("<|message_user|><|content_text|>Now make it rhyme.<|end_message|>")?;

    for (turn_name, sampling) in [("sampled", Some(SamplingParams::default())), ("greedy", None)] {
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
        check(&format!("[{tag}/{turn_name}] live"), &live, &fresh_logits(&mut e, &p2)?);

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
            check(&format!("[{tag}/{turn_name}] round {round}"), &got, &fresh_logits(&mut e, &p)?);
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
        check(&format!("[{tag}/{turn_name}] snapshot"), &snap, &fresh_logits(&mut e, &p3)?);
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
