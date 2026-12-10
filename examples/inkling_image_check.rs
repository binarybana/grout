//! USER CHECKPOINT A (Phase 4): grout's vision encoder + engine image
//! injection against the full checkpoint.
//!
//! Not run by the developer: needs the full model (host RAM for weights,
//! GPU memory on the model) and the grout-server stopped (~4 GiB of VRAM is
//! not enough for both). See src/inkling/TODO.md, History "Image input".
//!
//! ```text
//! gpu-run -m vision-check -- systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -- \
//!   ./target/release/examples/inkling_image_check \
//!     --model ../hf_models/inkling_2_mini \
//!     --image ~/.cache/grout/vision_ref/medium.png
//! ```

use anyhow::{Context, Result, anyhow, ensure};
use clap::Parser;
use safetensors::SafeTensors;
use serde_json::{Map, Value as Json, json};
use std::path::PathBuf;

use grout::inkling::InklingEngine;
use grout::inkling::engine::ImageSpan;
use grout::inkling::vision::prepare_image;
use grout::inkling::vision_encoder::VisionEncoder;
use grout::server::template::ChatTemplate;

/// The image placeholder token (` content`), the chat template's
/// `<|content_image_use_200054|>` id. The processor repeats it `rows*cols`
/// times for an image; the prompt here carries it once.
const IMAGE_TOKEN: u32 = 200054;

#[derive(Parser)]
struct Args {
    /// Model directory with the full checkpoint.
    #[arg(long, default_value = "../hf_models/inkling_2_mini")]
    model: PathBuf,
    /// The image to describe (one image per run), e.g. the `medium.png`
    /// that scripts/inkling_vision_reference.py writes to ~/.cache/grout/vision_ref/.
    #[arg(long)]
    image: PathBuf,
    /// Generated tokens (greedy).
    #[arg(long, default_value_t = 64)]
    tokens: usize,
    /// Optional golden safetensors whose `pooler_output` replaces grout's
    /// encoder output for the KL comparison (teacher-forced). This
    /// separates encoder error from LM-hook error.
    #[arg(long)]
    embeds_from: Option<PathBuf>,
    /// Image preprocessing cap (LM tokens per image).
    #[arg(long, default_value_t = 1024)]
    max_tokens: usize,
}

fn load_reference_pooler(path: &PathBuf) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let st = SafeTensors::deserialize(&bytes).context("reference safetensors failed to parse")?;
    let t = st
        .tensor("pooler_output")
        .map_err(|e| anyhow!("reference file missing pooler_output: {e}"))?;
    Ok(t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

/// Softmax KL between two runs' logits at one position (teacher-forced).
fn kl_divergence(a: &[f32], b: &[f32]) -> f64 {
    let m = a.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = m + a.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
    let m2 = b.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse2 = m2 + b.iter().map(|&x| (x as f64 - m2).exp()).sum::<f64>().ln();
    let mut kl = 0f64;
    for (&x, &y) in a.iter().zip(b) {
        let p = (x as f64 - lse).exp();
        let q = (y as f64 - lse2).exp();
        if p > 0.0 {
            kl += p * (p.ln() - q.ln());
        }
    }
    kl.max(0.0)
}

fn argmax_id(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

/// Feeds the prompt and the teacher tokens one at a time, returning the
/// softcapped logits at every generated position. Both runs use the same
/// tokens, so the comparison is teacher-forced.
fn teacher_forced(
    engine: &mut InklingEngine,
    ids: &[u32],
    spans: Vec<ImageSpan>,
    generated: &[u32],
    steps: usize,
) -> Result<Vec<Vec<f32>>> {
    engine.reset()?;
    engine.set_images(spans);
    engine.feed(ids)?;
    let mut logits = Vec::new();
    for &tok in generated.iter().take(steps) {
        logits.push(engine.logits()?);
        if tok == engine.config().eos_token_id {
            break;
        }
        engine.feed(&[tok])?;
    }
    Ok(logits)
}

fn main() -> Result<()> {
    let a = Args::parse();

    let bytes = std::fs::read(&a.image).with_context(|| format!("reading {}", a.image.display()))?;

    // VisionEncoder first: its memory is visible to the engine's allocation.
    let mut encoder = VisionEncoder::load(&a.model, a.max_tokens)?;
    eprintln!("vision encoder loaded");

    let mut engine = InklingEngine::load(&a.model, 4096, 1024)?;
    eprintln!("language engine loaded");

    let prepared = prepare_image(&bytes, a.max_tokens)?;
    let n_tokens = prepared.num_tokens();
    eprintln!("image: {rows} rows x {cols} cols = {n_tokens} LM tokens", rows = prepared.rows, cols = prepared.cols);

    let embeds = encoder.encode_device(&prepared)?;

    // Chat prompt: title + image part with the question.
    let chat = ChatTemplate::from_model_dir(&a.model)?;
    let mut ctx = Map::new();
    ctx.insert(
        "messages".into(),
        json!([{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image in one sentence."},
                {"type": "image"},
            ],
        }]),
    );
    ctx.insert("add_generation_prompt".into(), Json::Bool(true));
    let rendered = chat.render(&ctx)?;

    let ids = engine.encode(&rendered)?;
    ensure!(
        ids.iter().filter(|&&t| t == IMAGE_TOKEN).count() == 1,
        "expected exactly one image token, got {:?}",
        ids.iter().enumerate().map(|(i, &t)| (i, t)).collect::<Vec<_>>()
    );
    let image_start = ids.iter().position(|&t| t == IMAGE_TOKEN).unwrap();

    // Expand the placeholder into `rows*cols` copies and record the span.
    let mut expanded = Vec::with_capacity(ids.len() + n_tokens - 1);
    for (i, &t) in ids.iter().enumerate() {
        if i == image_start {
            expanded.extend(std::iter::repeat(IMAGE_TOKEN).take(n_tokens));
        } else {
            expanded.push(t);
        }
    }

    let spans = vec![ImageSpan {
        start: image_start,
        len: n_tokens,
        hash: prepared.hash,
        embeds: Some(embeds.clone()),
    }];

    // Standard greedy generation (the user path). Print the text.
    engine.set_images(spans.clone());
    let out = engine.generate_ids_streaming(&expanded, a.tokens, &mut |_| true)?;
    println!("--- prompt ({} tokens) ---", out.prompt_tokens);
    println!("{rendered}");
    println!("--- generated ({} tokens) ---", out.token_ids.len());
    println!("{}", out.text);
    eprintln!("prompt: {:.2}s, decode: {:.2}s", out.prompt_elapsed.as_secs_f64(), out.decode_elapsed.as_secs_f64());

    // Optional teacher-forced KL with the reference pooler_output.
    if let Some(ref_path) = &a.embeds_from {
        let ref_host = load_reference_pooler(ref_path)?;
        ensure!(
            ref_host.len() == n_tokens * 2304,
            "reference pooler_output has {} values, expected {n_tokens} x 2304",
            ref_host.len()
        );
        let ref_embeds = encoder.tensor_from_host(ref_host, n_tokens)?;
        let ref_spans = vec![ImageSpan {
            start: image_start,
            len: n_tokens,
            hash: prepared.hash,
            embeds: Some(ref_embeds),
        }];

        // Stop the teacher-forced comparison at the first eos, capped at 16 steps.
        let generated: Vec<u32> = out.token_ids.iter().take_while(|&&t| t != engine.config().eos_token_id).cloned().collect();
        let steps = generated.len().min(16);
        let logits_a = teacher_forced(&mut engine, &expanded, spans, &generated, steps)?;
        let logits_b = teacher_forced(&mut engine, &expanded, ref_spans, &generated, steps)?;
        ensure!(logits_a.len() > 0, "no generated steps");

        println!("\n--- teacher-forced KL (grout vs reference), {} steps ---", logits_a.len());
        let mut total_kl = 0.0;
        let mut top1_agree = 0usize;
        for (i, (la, lb)) in logits_a.iter().zip(logits_b.iter()).enumerate() {
            let kl = kl_divergence(la, lb);
            total_kl += kl;
            let agree = argmax_id(la) == argmax_id(lb);
            top1_agree += agree as usize;
            println!("step {i:2}: KL {kl:.3e}, top1 agree: {agree}");
        }
        let n = logits_a.len() as f64;
        println!("mean KL: {:.3e}, top-1 agreement: {:.1}%", total_kl / n, 100.0 * top1_agree as f64 / n);
    }
    Ok(())
}

