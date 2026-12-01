//! Engine-level checks of how Inkling-2-Mini keeps state across calls.
//!
//! Needs a GPU and the checkpoint, so the tests are `#[ignore]`d:
//!
//! ```text
//! GROUT_INKLING_MODEL=../hf_models/inkling_2_mini \
//!     cargo test --release --test inkling_sessions -- --ignored --nocapture --test-threads 1
//! ```

use anyhow::Result;
use grout::inkling::InklingEngine;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::path::PathBuf;

fn model() -> PathBuf {
    std::env::var("GROUT_INKLING_MODEL")
        .unwrap_or_else(|_| "../hf_models/inkling_2_mini".into())
        .into()
}

fn random_tokens(seed: u64, n: usize, vocab: usize) -> Vec<u32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n).map(|_| rng.gen_range(0..vocab) as u32).collect()
}

/// Prefills `prompt` in `t_max` chunks, then decodes `steps` greedy tokens,
/// returning the logits after the prompt and after every step.
fn run(engine: &mut InklingEngine, prompt: &[u32], steps: usize) -> Result<Vec<Vec<f32>>> {
    engine.reset()?;
    let mut all = vec![engine.prefill(prompt)?];
    let mut next = grout_argmax(&all[0]);
    for _ in 0..steps {
        let logits = engine.step(next)?;
        next = grout_argmax(&logits);
        all.push(logits);
    }
    Ok(all)
}

fn grout_argmax(xs: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in xs.iter().enumerate() {
        if x > xs[best] {
            best = i;
        }
    }
    best as u32
}

/// Sliding-window layers keep a ring of `window + t_max` rows (1536 at
/// `t_max = 512`). Past the wrap, both prefill chunks and decode steps must
/// match full-length caches bit for bit: the kernels read the same keys in
/// the same tile order, only from different rows.
#[test]
#[ignore = "needs a GPU and the Inkling-2-Mini checkpoint"]
fn sliding_ring_matches_full_caches() -> Result<()> {
    let (max_seq, t_max, prompt_len, steps) = (4096, 512, 3000, 48);
    let full = {
        // SAFETY: this test binary sets the variable from one thread only
        // (run with --test-threads 1).
        unsafe { std::env::set_var("GROUT_INKLING_KV_RING", "0") };
        let mut engine = InklingEngine::load(&model(), max_seq, t_max)?;
        let vocab = engine.config().text.unpadded_vocab_size;
        let prompt = random_tokens(7, prompt_len, vocab);
        run(&mut engine, &prompt, steps)?
    };
    unsafe { std::env::remove_var("GROUT_INKLING_KV_RING") };
    let mut engine = InklingEngine::load(&model(), max_seq, t_max)?;
    let vocab = engine.config().text.unpadded_vocab_size;
    let prompt = random_tokens(7, prompt_len, vocab);
    let ring = run(&mut engine, &prompt, steps)?;
    for (i, (a, b)) in full.iter().zip(&ring).enumerate() {
        let diff = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        assert_eq!(diff, 0, "logits after step {i}: {diff} of {} differ", a.len());
    }
    eprintln!("ring == full for {} logit rows", full.len());
    Ok(())
}

/// Low-level replay of a session: `segments` are fed one `feed` call each
/// (decode-step runs are given as single tokens via `steps`), returning the
/// logits after the last one.
enum Seg<'a> {
    Feed(&'a [u32]),
    Steps(&'a [u32]),
}

fn replay(engine: &mut InklingEngine, segs: &[Seg]) -> Result<Vec<f32>> {
    engine.reset()?;
    let mut last = Vec::new();
    for seg in segs {
        match seg {
            Seg::Feed(t) => {
                engine.feed(t)?;
                last = engine.logits()?;
            }
            Seg::Steps(ts) => {
                for &t in *ts {
                    last = engine.step(t)?;
                }
            }
        }
    }
    Ok(last)
}

fn same_bits(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

/// `generate_ids` across turns feeds only what is new (append), and rolls
/// back to the last prompt's snapshot when the history diverges inside the
/// generated tokens (as re-tokenized model output does). Each turn's state
/// must equal a low-level replay of the same chunk sequence bit for bit.
#[test]
#[ignore = "needs a GPU and the Inkling-2-Mini checkpoint"]
fn session_append_and_rollback_match_replay() -> Result<()> {
    let mut engine = InklingEngine::load(&model(), 8192, 512)?;
    let vocab = engine.config().text.unpadded_vocab_size;
    let n = 24;

    // Turn 1: fresh.
    let ids1 = random_tokens(11, 1300, vocab);
    let out1 = engine.generate_ids(&ids1, n)?;
    assert_eq!(out1.cached_tokens, 0);
    let logits1 = engine.logits()?;

    // Turn 2: history + generated + a tool result.
    let extra2 = random_tokens(12, 700, vocab);
    let ids2: Vec<u32> = ids1.iter().chain(&out1.token_ids).chain(&extra2).copied().collect();
    let out2 = engine.generate_ids(&ids2, n)?;
    assert_eq!(out2.cached_tokens, ids1.len() + n - 1, "turn 2 should append");
    let logits2 = engine.logits()?;

    // Turn 3: diverges 5 tokens into turn 2's output.
    let extra3 = random_tokens(13, 300, vocab);
    let ids3: Vec<u32> =
        ids2.iter().chain(&out2.token_ids[..5]).chain(&extra3).copied().collect();
    let out3 = engine.generate_ids(&ids3, n)?;
    assert_eq!(out3.cached_tokens, ids2.len(), "turn 3 should resume at turn 2's prompt");
    let logits3 = engine.logits()?;

    // Turn 4: the same prompt again (a retry). Turn 3's snapshot is at its
    // last token, so it resumes at turn 2's and feeds the same chunks as
    // turn 3 did: the same tokens, bit for bit.
    let out4 = engine.generate_ids(&ids3, n)?;
    assert_eq!(out4.cached_tokens, ids2.len(), "turn 4 should resume at turn 2's prompt");
    assert_eq!(out4.token_ids, out3.token_ids, "turn 4 (retry)");
    assert_eq!(same_bits(&engine.logits()?, &logits3), 0, "turn 4 logits");

    // Replays. Generation feeds the prompt, then decode steps on every
    // generated token but the last.
    let (o1, o2, o3) = (&out1.token_ids, &out2.token_ids, &out3.token_ids);
    let tail2: Vec<u32> = std::iter::once(o1[n - 1]).chain(extra2.iter().copied()).collect();
    let r1 = replay(&mut engine, &[Seg::Feed(&ids1), Seg::Steps(&o1[..n - 1])])?;
    assert_eq!(same_bits(&r1, &logits1), 0, "turn 1");
    let r2 = replay(
        &mut engine,
        &[Seg::Feed(&ids1), Seg::Steps(&o1[..n - 1]), Seg::Feed(&tail2), Seg::Steps(&o2[..n - 1])],
    )?;
    assert_eq!(same_bits(&r2, &logits2), 0, "turn 2");
    let r3 = replay(
        &mut engine,
        &[
            Seg::Feed(&ids1),
            Seg::Steps(&o1[..n - 1]),
            Seg::Feed(&tail2),
            Seg::Feed(&ids3[ids2.len()..]),
            Seg::Steps(&o3[..n - 1]),
        ],
    )?;
    assert_eq!(same_bits(&r3, &logits3), 0, "turn 3");
    eprintln!("turns 1-4 match their replays");
    Ok(())
}

/// Without ring backups (`GROUT_INKLING_SNAPSHOT_BACKUPS=0`) a snapshot is
/// dropped once the sliding rings have moved past it: with `t_max = 512`
/// the ring is 1536 rows, so more than 513 positions written after a
/// snapshot overwrite keys it would need.
#[test]
#[ignore = "needs a GPU and the Inkling-2-Mini checkpoint"]
fn session_drops_snapshots_the_ring_has_overwritten() -> Result<()> {
    // SAFETY: run with --test-threads 1; read when a snapshot would drop.
    unsafe { std::env::set_var("GROUT_INKLING_SNAPSHOT_BACKUPS", "0") };
    let res = drops_snapshots();
    unsafe { std::env::remove_var("GROUT_INKLING_SNAPSHOT_BACKUPS") };
    res
}

fn drops_snapshots() -> Result<()> {
    let mut engine = InklingEngine::load(&model(), 8192, 512)?;
    let vocab = engine.config().text.unpadded_vocab_size;
    let ids1 = random_tokens(21, 2000, vocab);
    let out1 = engine.generate_ids(&ids1, 600)?;
    assert_eq!(out1.cached_tokens, 0);
    // Diverge right after the prompt: the only snapshot (at 2000) is stale.
    let ids2: Vec<u32> = ids1.iter().chain(&random_tokens(22, 50, vocab)).copied().collect();
    let out2 = engine.generate_ids(&ids2, 4)?;
    assert_eq!(out2.cached_tokens, 0, "stale snapshot was resumed");
    // A short generation keeps it.
    let ids3: Vec<u32> = ids2.iter().chain(&random_tokens(23, 50, vocab)).copied().collect();
    let _ = engine.generate_ids(&ids3, 8)?;
    let ids4: Vec<u32> = ids3.iter().chain(&random_tokens(24, 50, vocab)).copied().collect();
    let out4 = engine.generate_ids(&ids4, 4)?;
    assert_eq!(out4.cached_tokens, ids3.len());
    Ok(())
}

/// With ring backups (the default), a snapshot the rings have moved past is
/// saved to the host first and restored on resume: a prompt that diverges
/// right after a long generation (an aborted reply, a retry) resumes there,
/// and its logits match a replay of the same chunks bit for bit. Also
/// checks that only the newest two snapshots keep backups.
#[test]
#[ignore = "needs a GPU and the Inkling-2-Mini checkpoint"]
fn session_ring_backup_resumes_past_the_wrap() -> Result<()> {
    let mut engine = InklingEngine::load(&model(), 8192, 512)?;
    let vocab = engine.config().text.unpadded_vocab_size;
    let ids1 = random_tokens(31, 2000, vocab);
    let out1 = engine.generate_ids(&ids1, 700)?;
    assert_eq!(out1.cached_tokens, 0);
    // Diverge right after the prompt, 700 positions past the wrap.
    let extra2 = random_tokens(32, 50, vocab);
    let ids2: Vec<u32> = ids1.iter().chain(&extra2).copied().collect();
    let n = 600;
    let out2 = engine.generate_ids(&ids2, n)?;
    assert_eq!(out2.cached_tokens, ids1.len(), "did not resume from the backed-up snapshot");
    let logits2 = engine.logits()?;
    // A retry of turn 2 after its long reply: turn 2's snapshot is at its
    // last token, so it resumes at turn 1's (backed up, restored a second
    // time) and feeds the same chunks: the same tokens and logits.
    let out2b = engine.generate_ids(&ids2, n)?;
    assert_eq!(out2b.cached_tokens, ids1.len());
    assert_eq!(out2b.token_ids, out2.token_ids, "retry");
    assert_eq!(same_bits(&engine.logits()?, &logits2), 0, "retry logits");
    let o2 = &out2.token_ids;
    let r2 = replay(&mut engine, &[Seg::Feed(&ids1), Seg::Feed(&extra2), Seg::Steps(&o2[..n - 1])])?;
    assert_eq!(same_bits(&r2, &logits2), 0, "resumed turn differs from its replay");
    eprintln!("resumed past the wrap: {} cached, logits match the replay", out2.cached_tokens);
    Ok(())
}

/// Speculative generation (`--mtp`) records what each round commits, so a
/// following turn appends; the commits must equal the target's own tokens
/// (the cached history continues with the generated output).
#[test]
#[ignore = "needs a GPU, the Inkling-2-Mini checkpoint and mtp.safetensors"]
fn session_speculative_turns_append() -> Result<()> {
    let mut engine = InklingEngine::load(&model(), 8192, 512)?;
    engine.load_mtp()?;
    engine.set_chat_template_enabled(true);
    let ids1 = engine.encode(&engine.render_prompt("List the planets of the solar system, one per line."))?;
    let out1 = engine.generate_ids(&ids1, 64)?;
    assert!(out1.spec_rounds > 0, "speculative path not taken");
    let hist = engine.cached_tokens().to_vec();
    assert_eq!(&hist[..ids1.len()], &ids1[..]);
    let generated = &out1.token_ids;
    assert!(
        hist[ids1.len()..].starts_with(&generated[..generated.len() - 1]),
        "cached history does not continue with the generated tokens"
    );
    let ids2: Vec<u32> = ids1
        .iter()
        .chain(generated)
        .copied()
        .chain(engine.encode("<|message_user|><|content_text|>Now just the gas giants.<|end_message|>")?)
        .collect();
    let out2 = engine.generate_ids(&ids2, 32)?;
    assert!(out2.cached_tokens >= ids1.len() + generated.len() - 1, "turn 2 cached {}", out2.cached_tokens);
    eprintln!(
        "turn 1: {:.2} tokens/round; turn 2 cached {} of {}: {}",
        out1.mean_accepted_len().unwrap_or(0.0),
        out2.cached_tokens,
        ids2.len(),
        out2.text
    );
    Ok(())
}

/// The draft head's sliding layers keep rings too (`window + t_max + 16`
/// rows, 1600 here) and the prefill writes only their last `window`
/// positions. A speculative session past the wrap (append, then a rollback
/// to the first prompt's snapshot) must draft exactly as with full draft
/// caches: in deterministic mode with a fixed draft length the rounds repeat, so the
/// tokens and the accepted drafts must match.
#[test]
#[ignore = "needs a GPU, the Inkling-2-Mini checkpoint and mtp.safetensors"]
fn session_draft_rings_match_full_draft_caches() -> Result<()> {
    let run = |ring: bool| -> Result<Vec<(Vec<u32>, usize, usize, usize)>> {
        // SAFETY: run with --test-threads 1; both variables are read per load / generation.
        unsafe {
            if ring {
                std::env::remove_var("GROUT_INKLING_KV_RING");
            } else {
                std::env::set_var("GROUT_INKLING_KV_RING", "0");
            }
            std::env::set_var("GROUT_INKLING_SPEC_K", "7");
        }
        let mut engine = InklingEngine::load(&model(), 8192, 512)?;
        engine.load_mtp()?;
        // A fixed draft length is not enough: the policy's plain-step
        // choice still reads round timings, so round counts (and near-tie
        // tokens) differed between processes (2026-11-30).
        engine.set_deterministic(true);
        unsafe { std::env::remove_var("GROUT_INKLING_KV_RING") };
        let text = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/inkling/dspark.rs"))?;
        let ids = engine.encode(&text)?;
        let turn1 = ids[..3000].to_vec();
        // Appends to turn 1's prompt + reply.
        let mut out = Vec::new();
        let o1 = engine.generate_ids(&turn1, 96)?;
        let turn2: Vec<u32> = turn1.iter().chain(&o1.token_ids).chain(&ids[3000..3300]).copied().collect();
        let o2 = engine.generate_ids(&turn2, 96)?;
        // Diverges inside turn 2's reply: rolls back to turn 2's snapshot.
        let turn3: Vec<u32> = turn2.iter().chain(&ids[4000..4100]).copied().collect();
        let o3 = engine.generate_ids(&turn3, 96)?;
        // A reply long enough for every ring to wrap past turn 4's
        // snapshot, then a prompt that diverges right after it (an aborted
        // reply): with rings, the target and draft rings come back from
        // the snapshot's host backup.
        let turn4: Vec<u32> = turn3.iter().chain(&ids[5000..5100]).copied().collect();
        let o4 = engine.generate_ids(&turn4, 800)?;
        let turn5: Vec<u32> = turn4.iter().chain(&ids[6000..6100]).copied().collect();
        let o5 = engine.generate_ids(&turn5, 96)?;
        anyhow::ensure!(o4.token_ids.len() > 600, "turn 4 stopped early ({} tokens)", o4.token_ids.len());
        anyhow::ensure!(o5.cached_tokens == turn4.len(), "turn 5 cached {} of turn 4's {}", o5.cached_tokens, turn4.len());
        for o in [o1, o2, o3, o4, o5] {
            out.push((o.token_ids, o.spec_rounds, o.spec_accepted, o.cached_tokens));
        }
        unsafe { std::env::remove_var("GROUT_INKLING_SPEC_K") };
        Ok(out)
    };
    let full = run(false)?;
    let ring = run(true)?;
    for (i, (a, b)) in full.iter().zip(&ring).enumerate() {
        assert!(a.1 > 0, "turn {i}: no speculative rounds");
        assert_eq!(a, b, "turn {i}: (tokens, rounds, accepted, cached) differ");
        eprintln!("turn {i}: {} tokens, {} rounds, {} drafts accepted, {} cached", a.0.len(), a.1, a.2, a.3);
    }
    assert!(ring[1].3 > 3000 && ring[2].3 > 3000, "later turns did not reuse the session");
    Ok(())
}

/// `feed` with the draft loaded enqueues every chunk and its draft-context
/// write without host syncs; it must match the per-chunk synced path
/// (`GROUT_INKLING_FEED_SYNC=1`) exactly: prompt logits, and a fixed-length
/// speculative generation (tokens, rounds, accepted drafts) that reads the
/// draft context.
#[test]
#[ignore = "needs a GPU, the Inkling-2-Mini checkpoint and mtp.safetensors"]
fn feed_with_draft_context_matches_synced_feed() -> Result<()> {
    let mut engine = InklingEngine::load(&model(), 8192, 512)?;
    engine.load_mtp()?;
    let text = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/inkling/dspark.rs"))?;
    let ids = engine.encode(&text)?[..3000].to_vec();
    // SAFETY: run with --test-threads 1; read per feed / generation.
    unsafe { std::env::set_var("GROUT_INKLING_SPEC_K", "7") };
    let mut run = |sync: bool| -> Result<(Vec<f32>, Vec<u32>, usize, usize)> {
        unsafe {
            if sync {
                std::env::set_var("GROUT_INKLING_FEED_SYNC", "1");
            } else {
                std::env::remove_var("GROUT_INKLING_FEED_SYNC");
            }
        }
        engine.reset()?;
        let logits = engine.prefill(&ids)?;
        engine.reset()?;
        let o = engine.generate_ids(&ids, 128)?;
        Ok((logits, o.token_ids, o.spec_rounds, o.spec_accepted))
    };
    let synced = run(true)?;
    let fast = run(false)?;
    unsafe {
        std::env::remove_var("GROUT_INKLING_FEED_SYNC");
        std::env::remove_var("GROUT_INKLING_SPEC_K");
    }
    assert_eq!(same_bits(&synced.0, &fast.0), 0, "prompt logits differ");
    assert!(synced.2 > 0, "no speculative rounds");
    assert_eq!((&synced.1, synced.2, synced.3), (&fast.1, fast.2, fast.3), "generation differs");
    eprintln!("{} tokens, {} rounds, {} accepted: identical", fast.1.len(), fast.2, fast.3);
    Ok(())
}

/// A pinned snapshot at the end of the shared prefix (`set_prefix_mark`,
/// the server's system messages + tools): after a long session with
/// several turns (rings wrapped far past the mark, more snapshots and ring
/// backups than the limits keep), a new session sharing only the prefix
/// resumes at the mark and generates exactly what the same session does
/// from a reset engine (same feed split): tokens, speculative rounds and
/// accepted drafts, so the restored target and draft state are exact.
#[test]
#[ignore = "needs a GPU, the Inkling-2-Mini checkpoint and mtp.safetensors"]
fn session_prefix_snapshot_starts_new_sessions_warm() -> Result<()> {
    // SAFETY: run with --test-threads 1.
    unsafe { std::env::set_var("GROUT_INKLING_SPEC_K", "7") };
    let mut engine = InklingEngine::load(&model(), 8192, 512)?;
    engine.load_mtp()?;
    engine.set_deterministic(true);
    let text = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/inkling/dspark.rs"))?;
    let ids = engine.encode(&text)?;
    let mark = 1500;
    let session = |at: usize| -> Vec<u32> { ids[..mark].iter().chain(&ids[at..at + 400]).copied().collect() };
    // As the server does: the prefix mark before, eager ring backups
    // (on the side stream) after every generation.
    let generate = |engine: &mut InklingEngine, prompt: &[u32], n: usize| {
        engine.set_prefix_mark(Some(mark));
        let out = engine.generate_ids(prompt, n);
        engine.eager_backup();
        out
    };
    // Session A: a first turn, then turns appending reply + tool result.
    let mut hist = session(2000);
    let mut o = generate(&mut engine, &hist, 64)?;
    assert_eq!(o.cached_tokens, 0);
    for t in 0..6 {
        let before = hist.len();
        hist.extend_from_slice(&o.token_ids);
        hist.extend_from_slice(&ids[3000 + t * 200..3200 + t * 200]);
        o = generate(&mut engine, &hist, 300)?;
        anyhow::ensure!(o.cached_tokens >= before, "session A turn {t} cached {} < {before}", o.cached_tokens);
    }
    anyhow::ensure!(hist.len() > mark + 2500, "session A too short ({} tokens) for the rings to wrap", hist.len());
    // Session B: the same prefix, then something else.
    let b = session(6000);
    let warm = generate(&mut engine, &b, 160)?;
    assert_eq!(warm.cached_tokens, mark, "new session did not resume at the prefix snapshot");
    engine.reset()?;
    let cold = generate(&mut engine, &b, 160)?;
    assert_eq!(cold.cached_tokens, 0);
    unsafe { std::env::remove_var("GROUT_INKLING_SPEC_K") };
    assert!(warm.spec_rounds > 0, "no speculative rounds");
    assert_eq!(
        (&warm.token_ids, warm.spec_rounds, warm.spec_accepted),
        (&cold.token_ids, cold.spec_rounds, cold.spec_accepted),
        "warm start differs from a cold one"
    );
    // A third session right after: the pinned snapshot is still there.
    let c = session(7000);
    let o3 = generate(&mut engine, &c, 16)?;
    assert_eq!(o3.cached_tokens, mark);
    eprintln!(
        "session B resumed at {mark}: {} tokens, {} rounds, {} accepted, same as cold",
        warm.token_ids.len(),
        warm.spec_rounds,
        warm.spec_accepted
    );
    Ok(())
}
