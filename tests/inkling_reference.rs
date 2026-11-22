//! End-to-end check of the Inkling-2-Mini engine against a transformers dump
//! produced by `scripts/inkling_reference.py`.
//!
//! Needs a GPU, the checkpoint and a reference file, so it is `#[ignore]`d:
//!
//! ```text
//! uv run scripts/inkling_reference.py --model ../hf_models/inkling_2_mini \
//!     --prompt "Explain in one sentence why the sky is usually blue." \
//!     --out /tmp/inkling_ref.safetensors --steps 24
//! GROUT_INKLING_MODEL=../hf_models/inkling_2_mini GROUT_INKLING_REF=/tmp/inkling_ref.safetensors \
//!     cargo test --release --test inkling_reference -- --ignored --nocapture
//! ```

use anyhow::{Context, Result, ensure};
use grout::inkling::InklingEngine;
use safetensors::SafeTensors;
use std::path::PathBuf;

const PROMPT: &str = "Explain in one sentence why the sky is usually blue.";

fn f32s(st: &SafeTensors, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let v = st.tensor(name).with_context(|| format!("missing {name}"))?;
    let data = v
        .data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok((data, v.shape().to_vec()))
}

fn i64s(st: &SafeTensors, name: &str) -> Result<Vec<u32>> {
    let v = st.tensor(name).with_context(|| format!("missing {name}"))?;
    Ok(v.data()
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as u32)
        .collect())
}

fn rel_err(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

fn argmax(xs: &[f32]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

#[test]
#[ignore = "needs a GPU, the Inkling-2-Mini checkpoint and a reference dump"]
fn inkling_matches_transformers_reference() -> Result<()> {
    let model = PathBuf::from(
        std::env::var("GROUT_INKLING_MODEL")
            .unwrap_or_else(|_| "../hf_models/inkling_2_mini".into()),
    );
    let ref_path = std::env::var("GROUT_INKLING_REF").context("set GROUT_INKLING_REF")?;
    let bytes = std::fs::read(&ref_path)?;
    let st = SafeTensors::deserialize(&bytes)?;
    let input_ids = i64s(&st, "input_ids")?;
    let greedy_ref = i64s(&st, "greedy_ids")?;
    let (prefill_ref, _) = f32s(&st, "prefill_logits")?;
    let (hidden_ref, hshape) = f32s(&st, "hidden_states")?;
    let t = input_ids.len();

    // GROUT_INKLING_CHUNK < prompt length exercises chunked prefill (and
    // skips the per-layer comparison, which needs a single chunk).
    let chunk: usize = std::env::var("GROUT_INKLING_CHUNK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(t.max(16));
    let max_seq = (t + greedy_ref.len() + 64).next_power_of_two().max(1024);
    let mut engine = InklingEngine::load(&model, max_seq, chunk)?;

    // Tokenization + chat template.
    let prompt = match std::env::var("GROUT_INKLING_PROMPT_FILE") {
        Ok(path) => std::fs::read_to_string(path)?,
        Err(_) => PROMPT.to_string(),
    };
    let ids = engine.encode(&engine.render_prompt(&prompt))?;
    assert_eq!(ids, input_ids, "chat template / tokenizer mismatch");

    engine.reset()?;
    let (logits, hidden) = if t <= chunk {
        engine.prefill_with_hidden_states(&input_ids)?
    } else {
        println!("chunked prefill: {t} tokens in chunks of {chunk}");
        (engine.prefill(&input_ids)?, Vec::new())
    };
    let layer_numel = hshape[1] * hshape[2];
    println!(
        "hidden states: ours {} vs reference {}",
        hidden.len(),
        hshape[0]
    );
    let mut worst = 0f64;
    let mut worst_median = 0f64;
    for (i, ours) in hidden.iter().enumerate().take(hshape[0] - 1) {
        let r = &hidden_ref[i * layer_numel..(i + 1) * layer_numel];
        let e = rel_err(ours, r);
        worst = worst.max(e);
        let h = hshape[2];
        let errs: Vec<f64> = (0..t).map(|j| rel_err(&ours[j * h..(j + 1) * h], &r[j * h..(j + 1) * h])).collect();
        let mut sorted = errs.clone();
        sorted.sort_by(f64::total_cmp);
        let median = sorted[t / 2];
        worst_median = worst_median.max(median);
        println!("  layer application {i:2}: rel err {e:.3e} (per-token median {median:.1e})");
        if std::env::var("GROUT_INKLING_PER_TOKEN").is_ok() {
            if t <= 64 {
                let s: Vec<String> = errs.iter().map(|e| format!("{e:.0e}")).collect();
                println!("      per token: {}", s.join(" "));
            } else {
                // Median and max per 256-token bucket, plus the largest-norm tokens.
                let buckets: Vec<String> = errs
                    .chunks(256)
                    .map(|c| {
                        let mut v = c.to_vec();
                        v.sort_by(f64::total_cmp);
                        format!("{:.0e}/{:.0e}", v[v.len() / 2], v[v.len() - 1])
                    })
                    .collect();
                println!("      median/max per 256 tokens: {}", buckets.join(" "));
                let mut norms: Vec<(usize, f64)> = (0..t)
                    .map(|j| (j, r[j * h..(j + 1) * h].iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt()))
                    .collect();
                norms.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top: Vec<String> = norms.iter().take(4).map(|(j, n)| format!("tok {j}: |ref| {n:.0} err {:.0e}", errs[*j])).collect();
                println!("      largest tokens: {}", top.join(", "));
            }
        }
    }

    let e_logits = rel_err(&logits, &prefill_ref);
    println!(
        "prefill logits: rel err {e_logits:.3e}, argmax ours {} ref {}",
        argmax(&logits),
        argmax(&prefill_ref)
    );
    ensure!(
        argmax(&logits) == argmax(&prefill_ref),
        "prefill argmax mismatch"
    );
    ensure!(e_logits < 0.05, "prefill logits differ: rel err {e_logits}");

    // Teacher-forced decode: feed the reference's greedy tokens and compare
    // every step's logits (robust to near-ties, unlike free-running greedy).
    let (step_ref, sshape) = f32s(&st, "step_logits")?;
    let vocab = sshape[1];
    engine.reset()?;
    engine.prefill(&input_ids)?;
    let mut agree = 0usize;
    let mut errs = Vec::with_capacity(greedy_ref.len());
    for (i, &tok) in greedy_ref.iter().enumerate() {
        let ours = engine.step(tok)?;
        let r = &step_ref[i * vocab..(i + 1) * vocab];
        errs.push(rel_err(&ours, r));
        agree += (argmax(&ours) == argmax(r)) as usize;
    }
    let mean = errs.iter().sum::<f64>() / errs.len() as f64;
    let worst_step = errs.iter().cloned().fold(0f64, f64::max);
    let per_step: Vec<String> = errs.iter().map(|e| format!("{e:.0e}")).collect();
    println!(
        "teacher-forced decode: argmax agreement {agree}/{}, logits rel err mean {mean:.3e} worst {worst_step:.3e}\n  per step: {}",
        greedy_ref.len(),
        per_step.join(" ")
    );
    ensure!(
        agree * 10 >= greedy_ref.len() * 9,
        "teacher-forced argmax agreement too low: {agree}/{}",
        greedy_ref.len()
    );
    // A single MoE routing flip at a near-tied expert can move one step's
    // logits by ~1e-1; systematic errors show up in the mean.
    ensure!(mean < 0.03, "decode logits differ: mean rel err {mean}");
    ensure!(
        worst_step < 0.25,
        "decode logits differ: worst rel err {worst_step}"
    );

    // Free-running greedy continuation (informational: bf16 and fp32
    // transformers runs themselves diverge at near-ties).
    let out = engine.generate_ids(&input_ids, greedy_ref.len())?;
    let matching = out
        .token_ids
        .iter()
        .zip(&greedy_ref)
        .take_while(|(a, b)| a == b)
        .count();
    println!("greedy prefix match: {matching}/{}", greedy_ref.len());
    println!("text: {:?}", out.text);
    // transformers' last hidden state is after `final_input` + the final norm,
    // not the raw output of the last layer, so it is not comparable.
    println!(
        "hidden states (excluding the final entry): worst rel err {worst:.3e}, worst per-token median {worst_median:.3e}"
    );
    // The model is precision-sensitive: MoE routing near-ties flip under
    // rounding and the perturbation spreads through attention and the loop
    // passes. On a 1464-token prompt transformers' own bf16 run is further
    // from its fp32 run (0.39 at the last layer, median 0.1) than this engine
    // is, so gate on the per-token median rather than the aggregate.
    ensure!(worst_median < 0.2, "hidden states diverge: worst per-token median rel err {worst_median}");
    Ok(())
}
