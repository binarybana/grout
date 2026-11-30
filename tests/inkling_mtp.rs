//! Speculative-decoding checks for the Inkling-2-Mini engine (needs a GPU and
//! the checkpoint, so `#[ignore]`d):
//!
//! ```text
//! GROUT_INKLING_MODEL=../hf_models/inkling_2_mini \
//!     flock /tmp/gpu.lock cargo test --release --test inkling_mtp -- --ignored --nocapture --test-threads 1
//! ```
//!
//! Exact equality is impossible: verify runs 8 or 16 tokens per forward
//! (other kernel paths) while decode runs one, and the model has MoE
//! routing near-ties. So the gates are logit error and argmax agreement.

use anyhow::{Context, Result, ensure};
use grout::inkling::InklingEngine;
use std::path::PathBuf;

const PROMPT: &str = "Explain in one sentence why the sky is usually blue.";

fn engine() -> Result<InklingEngine> {
    let model = PathBuf::from(
        std::env::var("GROUT_INKLING_MODEL").context("set GROUT_INKLING_MODEL to the checkpoint")?,
    );
    InklingEngine::load(&model, 4096, 1024)
}

fn argmax(xs: &[f32]) -> u32 {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}

/// `id` is the reference's argmax, or within `TIE` of it: the paths round
/// differently (prefill kernels, verify vs decode), so a near-tie in the
/// reference (seen: 28.8762 vs 28.8753) may flip without anything being wrong.
fn picks(id: u32, reference: &[f32]) -> bool {
    const TIE: f32 = 5e-3;
    let best = reference[argmax(reference) as usize];
    id == argmax(reference) || reference[id as usize] >= best - TIE
}

fn rel_err(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

/// Greedy prefix + per-step logits from plain decode steps.
fn sequential(e: &mut InklingEngine, ids: &[u32], steps: usize) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
    e.reset()?;
    let mut logits = e.prefill(ids)?;
    let mut toks = Vec::new();
    let mut all = Vec::new();
    for _ in 0..steps {
        let t = argmax(&logits);
        toks.push(t);
        logits = e.step(t)?;
        all.push(logits.clone());
    }
    Ok((toks, all))
}

#[test]
#[ignore = "needs a GPU and the Inkling-2-Mini checkpoint"]
fn verify_and_commit_match_sequential_decode() -> Result<()> {
    let mut e = engine()?;
    let ids = e.encode(&e.render_prompt(PROMPT))?;
    // toks[j] is the greedy token after the prompt and toks[..j]; seq[j] the
    // logits after feeding toks[j].
    let (toks, seq) = sequential(&mut e, &ids, 24)?;

    // verify(toks[0..8]) row j must match the logits after feeding toks[j].
    e.reset()?;
    e.prefill(&ids)?;
    let vids = e.verify(&toks[..8])?;
    let rows = e.verify_logits()?;
    let mut worst = 0f64;
    for j in 0..8 {
        let err = rel_err(&rows[j], &seq[j]);
        worst = worst.max(err);
        println!("verify row {j}: rel err {err:.3e}, argmax {} vs {}", vids[j], argmax(&seq[j]));
        ensure!(vids[j] == argmax(&rows[j]), "device argmax disagrees with the logits in row {j}");
        ensure!(picks(vids[j], &seq[j]), "verify row {j} argmax differs from decode");
    }
    ensure!(worst < 0.03, "verify logits rel err {worst:.3e} >= 0.03");

    // verify + commit(k + 1), then plain decode, must continue like decode.
    for k in [0usize, 3, 7] {
        e.reset()?;
        e.prefill(&ids)?;
        e.verify(&toks[..8])?;
        e.commit(k + 1)?;
        for j in k + 1..k + 5 {
            let l = e.step(toks[j])?;
            let err = rel_err(&l, &seq[j]);
            println!("commit {}: step {j} rel err {err:.3e}", k + 1);
            ensure!(picks(argmax(&l), &seq[j]), "commit {} step {j}: argmax differs", k + 1);
            ensure!(err < 0.03, "commit {} step {j}: rel err {err:.3e}", k + 1);
        }
    }

    // Two verify rounds back to back (the speculative loop's pattern).
    e.reset()?;
    e.prefill(&ids)?;
    e.verify(&toks[..8])?;
    e.commit(3)?;
    let v2 = e.verify(&toks[3..11])?;
    let rows2 = e.verify_logits()?;
    for j in 0..8 {
        let err = rel_err(&rows2[j], &seq[3 + j]);
        println!("second verify row {j}: rel err {err:.3e}");
        ensure!(picks(v2[j], &seq[3 + j]), "second verify row {j} argmax differs");
        ensure!(err < 0.03, "second verify row {j}: rel err {err:.3e}");
    }

    // Shorter verifies (the draft policy's windows of 1..6 drafts), each
    // committed whole and continued by decode steps.
    for rows in 2..8 {
        e.reset()?;
        e.prefill(&ids)?;
        let v = e.verify(&toks[..rows])?;
        let r = e.verify_logits()?;
        for j in 0..rows {
            let err = rel_err(&r[j], &seq[j]);
            println!("{rows}-row verify row {j}: rel err {err:.3e}");
            ensure!(v[j] == argmax(&r[j]), "{rows}-row verify row {j}: device argmax disagrees");
            ensure!(v[j] == argmax(&seq[j]) && err < 0.03, "{rows}-row verify row {j}: rel err {err:.3e}");
        }
        e.commit(rows)?;
        for j in rows..rows + 2 {
            let l = e.step(toks[j])?;
            let err = rel_err(&l, &seq[j]);
            println!("{rows}-row verify + commit: step {j} rel err {err:.3e}");
            ensure!(picks(argmax(&l), &seq[j]) && err < 0.03, "{rows}-row commit: step {j} differs");
        }
    }

    // 16-row verifies (long n-gram copies), mixed with 8-row ones.
    e.reset()?;
    e.prefill(&ids)?;
    let v16 = e.verify(&toks[..16])?;
    let rows16 = e.verify_logits()?;
    for j in 0..16 {
        let err = rel_err(&rows16[j], &seq[j]);
        println!("16-row verify row {j}: rel err {err:.3e}");
        ensure!(v16[j] == argmax(&rows16[j]), "device argmax disagrees in 16-row verify row {j}");
        ensure!(picks(v16[j], &seq[j]), "16-row verify row {j} argmax differs from decode");
        ensure!(err < 0.03, "16-row verify row {j}: rel err {err:.3e}");
    }
    e.commit(13)?;
    let v3 = e.verify(&toks[13..21])?;
    e.commit(8)?;
    for j in 0..8 {
        ensure!(picks(v3[j], &seq[13 + j]), "8-row verify after a 16-row commit: row {j} differs");
    }
    for j in 21..24 {
        let l = e.step(toks[j])?;
        let err = rel_err(&l, &seq[j]);
        println!("after 16 + 8 commits: step {j} rel err {err:.3e}");
        ensure!(picks(argmax(&l), &seq[j]) && err < 0.03, "step {j} after 16 + 8 commits differs");
    }
    Ok(())
}

#[test]
#[ignore = "needs a GPU and the Inkling-2-Mini checkpoint with mtp.safetensors"]
fn speculative_greedy_matches_plain_greedy() -> Result<()> {
    let mut e = engine()?;
    let prompts = [
        PROMPT,
        "Write a Python function that returns the n-th Fibonacci number.",
        "List three facts about the Moon.",
        // Copies its input, so n-gram rounds run.
        "Repeat this list exactly, then say done: alpha_one beta_two gamma_three delta_four \
         epsilon_five zeta_six eta_seven theta_eight iota_nine kappa_ten lambda_eleven mu_twelve.",
    ];
    let n = 96;
    let mut plain = Vec::new();
    for p in prompts {
        plain.push(e.generate(p, n)?);
    }
    e.load_mtp()?;
    let mut margins = Vec::new();
    for (p, base) in prompts.iter().zip(&plain) {
        let spec = e.generate(p, n)?;
        let same = spec
            .token_ids
            .iter()
            .zip(&base.token_ids)
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "{p:?}: {same}/{} tokens match, {:.2} tokens/round, {:.1} vs {:.1} tok/s",
            base.token_ids.len(),
            spec.mean_accepted_len().unwrap_or(0.0),
            spec.decode_tps(),
            base.decode_tps(),
        );
        println!("  n-gram rounds {} ({} drafts accepted)", spec.spec_ngram_rounds, spec.spec_ngram_accepted);
        ensure!(spec.spec_rounds > 0, "no speculative rounds ran");
        if same < base.token_ids.len().min(spec.token_ids.len()) {
            // A divergence must be a near-tie in plain decode's own logits.
            margins.push((p.to_string(), same, base.token_ids.clone()));
        }
    }
    for (p, i, base_ids) in margins {
        let ids = e.encode(&e.render_prompt(&p))?;
        e.reset()?;
        let mut logits = e.prefill(&ids)?;
        for &t in &base_ids[..i] {
            logits = e.step(t)?;
        }
        let mut sorted = logits.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let margin = sorted[0] - sorted[1];
        println!("{p:?}: diverges at token {i}; plain top-2 margin there {margin:.4}");
        ensure!(
            margin < 0.25,
            "{p:?} diverges at token {i} where plain decode has a clear margin {margin:.4}"
        );
    }
    Ok(())
}

/// Speculative sampling at T > 0 keys every verify row's Gumbel noise like
/// plain decoding at that position, so with one seed both decode the same
/// tokens until a near-tie in the score resolves differently (verify runs
/// other kernel paths). Distribution-level checks are in
/// `examples/inkling_spec_dist.rs` and `tests/inkling_rejection.rs`.
#[test]
#[ignore = "needs a GPU and the Inkling-2-Mini checkpoint with mtp.safetensors"]
fn speculative_sampling_reproduces_plain_sampling() -> Result<()> {
    use grout::inkling::engine::{KvDtype, SamplingParams};
    // f16 KV: this test checks the rejection logic against plain sampling
    // token for token. With int8 KV, verify (which attends to its own rows
    // as they are written) and plain decode (which reads them back rounded)
    // break more near-ties differently: 10/18 identical against 12/18 with
    // f16 (2026-11-27), with the sampled distribution unaffected
    // (tests/inkling_rejection.rs).
    let model = PathBuf::from(
        std::env::var("GROUT_INKLING_MODEL").context("set GROUT_INKLING_MODEL to the checkpoint")?,
    );
    let mut e = InklingEngine::load_with_kv(&model, 4096, 1024, KvDtype::F16)?;
    let prompts = [
        PROMPT,
        "Write a short poem about a lighthouse.",
        "Repeat this list exactly, then say done: alpha_one beta_two gamma_three delta_four \
         epsilon_five zeta_six eta_seven theta_eight iota_nine kappa_ten lambda_eleven mu_twelve.",
    ];
    let n = 96;
    let mut runs = Vec::new();
    for temp in [1.0f32, 0.6] {
        for p in prompts {
            for seed in 0..3u64 {
                runs.push((temp, p, seed));
            }
        }
    }
    let run_one = |e: &mut InklingEngine, &(temp, p, seed): &(f32, &str, u64)| {
        e.set_sampling(Some(SamplingParams { temperature: temp, seed: Some(seed), ..Default::default() }));
        e.generate(p, n)
    };
    let mut plain = Vec::new();
    for r in &runs {
        plain.push(run_one(&mut e, r)?);
    }
    e.load_mtp()?;
    let (mut full, mut rounds) = (0, 0);
    for (r, base) in runs.iter().zip(&plain) {
        let spec = run_one(&mut e, r)?;
        let same = spec.token_ids.iter().zip(&base.token_ids).take_while(|(a, b)| a == b).count();
        let len = base.token_ids.len().min(spec.token_ids.len());
        full += usize::from(same == len);
        rounds += spec.spec_rounds;
        println!(
            "T={} seed {} {:?}: {same}/{len} tokens match, {:.2} tokens/round",
            r.0,
            r.2,
            &r.1[..24],
            spec.mean_accepted_len().unwrap_or(0.0)
        );
    }
    println!("{full}/{} runs identical", runs.len());
    ensure!(rounds > 0, "no speculative rounds ran");
    ensure!(full * 3 >= runs.len() * 2, "only {full}/{} sampled runs match plain sampling", runs.len());
    Ok(())
}

/// Low-level speculative rounds (draft, verify, commit of the accepted
/// prefix) after `prompt`; returns every round's drafts, final draft hidden
/// rows and Markov base logits.
fn draft_rounds(e: &mut InklingEngine, prompt: &[u32], t_max: usize, rounds: usize) -> Result<Vec<(Vec<u32>, Vec<f32>, Vec<f32>)>> {
    e.reset()?;
    let mut anchor = argmax(&e.prefill(prompt)?);
    let mut frnn_row = (prompt.len() - 1) % t_max;
    let mut out = Vec::new();
    for _ in 0..rounds {
        let drafts = e.draft(anchor, frnn_row)?;
        let (h, base) = e.draft_debug()?;
        let block: Vec<u32> = std::iter::once(anchor).chain(drafts.iter().copied()).collect();
        let v = e.verify(&block)?;
        let k = drafts.iter().zip(&v).take_while(|(d, t)| d == t).count();
        e.commit(k + 1)?;
        anchor = v[k];
        frnn_row = k;
        out.push((drafts, h, base));
    }
    Ok(out)
}

/// The sliding draft layers keep a ring of `window + t_max + 16` rows
/// (1600 at `t_max = 512`). Past the wrap, the draft's hidden rows and base
/// logits must match full-length draft caches bit for bit (the prefill only
/// writes the sliding layers' last `window` positions in both).
#[test]
#[ignore = "needs a GPU and the Inkling-2-Mini checkpoint with mtp.safetensors"]
fn draft_ring_matches_full_draft_caches() -> Result<()> {
    let model = PathBuf::from(
        std::env::var("GROUT_INKLING_MODEL").context("set GROUT_INKLING_MODEL to the checkpoint")?,
    );
    let (max_seq, t_max, rounds) = (8192, 512, 48);
    let prompt_text = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/inkling/engine.rs"))?;
    let run = |ring: bool| -> Result<(Vec<(Vec<u32>, Vec<f32>, Vec<f32>)>, usize)> {
        // SAFETY: run with --test-threads 1; the variable is read at load.
        if ring {
            unsafe { std::env::remove_var("GROUT_INKLING_KV_RING") };
        } else {
            unsafe { std::env::set_var("GROUT_INKLING_KV_RING", "0") };
        }
        let mut e = InklingEngine::load(&model, max_seq, t_max)?;
        e.load_mtp()?;
        unsafe { std::env::remove_var("GROUT_INKLING_KV_RING") };
        let ids = e.encode(&prompt_text)?;
        let prompt = &ids[..3000];
        Ok((draft_rounds(&mut e, prompt, t_max, rounds)?, prompt.len()))
    };
    let (full, n) = run(false)?;
    let (ring, _) = run(true)?;
    let mut accepted = 0;
    for (i, (a, b)) in full.iter().zip(&ring).enumerate() {
        ensure!(a.0 == b.0, "round {i}: drafts differ: {:?} vs {:?}", a.0, b.0);
        let dh = a.1.iter().zip(&b.1).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let dl = a.2.iter().zip(&b.2).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        ensure!(dh == 0 && dl == 0, "round {i}: {dh} hidden and {dl} base logits differ");
        accepted += a.0.len();
    }
    println!("ring == full for {rounds} draft rounds after a {n}-token prompt ({accepted} drafts compared)");
    Ok(())
}

/// The Markov head's LM-head fold runs in vocab chunks (`load_mtp`, default
/// 40960 rows): the chunkings `fold_rows` relies on give the same bits as one
/// pass over the whole vocab (the pre-chunking fold; its hashes were
/// wf 9cb170127249e821, bf 10b5fee5283e02ff with the checkpoint of 2026-11).
#[test]
#[ignore = "needs a GPU and the Inkling-2-Mini checkpoint with mtp.safetensors"]
fn markov_fold_chunking_is_bit_identical() -> Result<()> {
    let mut e = engine()?;
    e.load_mtp()?;
    let whole = e.markov_fold_hash(201024)?;
    eprintln!("fold hash wf {:016x} bf {:016x}", whole.0, whole.1);
    let mut bad = vec![];
    for rows in [0, 36864, 40960, 65536, 98304] {
        let h = e.markov_fold_hash(rows)?;
        eprintln!("rows {rows}: wf {:016x} bf {:016x}", h.0, h.1);
        if h != whole {
            bad.push(rows);
        }
    }
    assert!(bad.is_empty(), "chunkings that differ: {bad:?}");
    Ok(())
}
