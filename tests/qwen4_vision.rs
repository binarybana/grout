//! Qwen4 image input (vision agent V, PLAN_NEXT §F.1).
//!
//! - `image_graphs_match_eager` (ignored, GPU): an image prompt, then 128
//!   decode steps through the decode graphs vs eager chunks (M-RoPE words
//!   in `StepParams`, the rope table in `QsaScratch::rope`): same logits
//!   bits and tokens at every step (the g4 recipe after an image).
//! - `image_split_feed_matches_whole` (ignored, GPU): the same image prompt
//!   fed whole vs in 3 calls that split the image's pad run (feature rows
//!   and rope table across chunk boundaries): same top-1, KL < 1e-3 (chunk
//!   shapes change cuBLAS bits, so not bit-identical).
//! - `image_mtp_rows_use_features` (ignored, GPU): with the MTP layer, the
//!   image rows' draft-layer embedding is the image feature
//!   (`Mtp::feat_rows`): the draft state after the prompt (bit-identical on
//!   a repeat) differs from the pad-embedding path
//!   (`GROUT_QWEN4_MTP_IMAGE_FEAT=0`), and a feed split inside the image
//!   keeps the features for every MTP row (no error; same draft token as
//!   the whole feed; chunk boundaries move H' far more than the features,
//!   so H' itself is not compared).
//! - `test_image_grid`: host-side preprocessing of the test card.
//!
//! `GROUT_QWEN4_MODEL` selects the checkpoint (default the RadixArk dir).

use anyhow::{Result, ensure};
use grout::inkling::engine::SamplingParams;
use grout::qwen4::Qwen4Engine;
use grout::qwen4::config::VOCAB;
use grout::qwen4::engine::{LoadOpts, expand_image_pads};
use grout::qwen4::vision::{self, PreparedImage};
use std::path::PathBuf;

fn model_dir() -> PathBuf {
    PathBuf::from(std::env::var("GROUT_QWEN4_MODEL").unwrap_or("../hf_models/qwen4_35b_a3b_nvfp4".into()))
}

/// A 320 x 240 test card (gradient, a disc, bars): 8 x 10 LM tokens.
fn test_image() -> Result<PreparedImage> {
    let img = image::RgbImage::from_fn(320, 240, |x, y| {
        let (dx, dy) = (x as i32 - 100, y as i32 - 120);
        if dx * dx + dy * dy < 60 * 60 {
            image::Rgb([30, 90, 220])
        } else if x > 200 && (y / 20) % 2 == 0 {
            image::Rgb([240, 140, 20])
        } else {
            image::Rgb([(x * 255 / 320) as u8, (y * 255 / 240) as u8, 128])
        }
    });
    let mut png = Vec::new();
    image::DynamicImage::ImageRgb8(img).write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)?;
    vision::prepare_image(&png, vision::MAX_PIXELS)
}

fn load(max_seq: usize, t_max: usize) -> Result<Qwen4Engine> {
    let mut opts = LoadOpts::from_env()?;
    opts.vision_tokens = 256;
    Qwen4Engine::load_with(&model_dir(), max_seq, t_max, opts)
}

fn prompt_ids(e: &Qwen4Engine, img: &PreparedImage) -> Result<Vec<u32>> {
    let text = e.render_prompt("<|vision_start|><|image_pad|><|vision_end|>Describe this image in detail.", "off");
    expand_image_pads(&e.encode(&text)?, &[img.grid])
}

fn bits_hash(v: &[f32]) -> u64 {
    v.iter().fold(0xcbf29ce484222325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3))
}

#[test]
fn test_image_grid() -> Result<()> {
    let img = test_image()?;
    ensure!(img.grid.gh == 16 && img.grid.gw == 20, "grid {:?}", img.grid);
    ensure!(img.grid.tokens() == 80);
    Ok(())
}

#[test]
#[ignore]
fn image_graphs_match_eager() -> Result<()> {
    const STEPS: usize = 128;
    let mut e = load(4096, 2048)?;
    let img = test_image()?;
    let ids = prompt_ids(&e, &img)?;
    let sampling = SamplingParams { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, seed: Some(7) };
    let run = |e: &mut Qwen4Engine, graphs: bool, forced: Option<&[(u64, u32, u32)]>| -> Result<Vec<(u64, u32, u32)>> {
        e.set_graphs(graphs)?;
        e.set_sampling(None);
        e.set_presence_penalty(0.0);
        e.queue_images(vec![img.clone()])?;
        e.reset()?;
        e.clear_generated();
        e.feed(&ids)?;
        ensure!(e.image_spans().len() == 1, "{} image spans", e.image_spans().len());
        let mut out = Vec::new();
        for i in 0..STEPS {
            if i == STEPS / 2 {
                e.set_sampling(Some(sampling));
            }
            let h = bits_hash(&e.logits()?);
            let tok = e.next_token()?;
            let fed = match forced {
                Some(f) => f[i].2,
                None if i % 7 == 3 => (tok + 1) % VOCAB as u32,
                None => tok,
            };
            out.push((h, tok, fed));
            e.feed(&[fed])?;
        }
        Ok(out)
    };
    let eager = run(&mut e, false, None)?;
    let graph = run(&mut e, true, Some(&eager))?;
    let bad: Vec<usize> = (0..STEPS).filter(|&i| eager[i].0 != graph[i].0 || eager[i].1 != graph[i].1).collect();
    let greedy: Vec<u32> = eager[..8].iter().map(|s| s.1).collect();
    println!("greedy start: {:?}", grout::tok::TokenizerExt::decode_ids(e.tokenizer(), &greedy, false).unwrap_or_default());
    println!("mismatching steps: {} {:?}", bad.len(), &bad[..bad.len().min(16)]);
    ensure!(bad.is_empty(), "graph decode differs from eager after an image at {} of {STEPS} steps", bad.len());
    Ok(())
}

#[test]
#[ignore]
fn image_split_feed_matches_whole() -> Result<()> {
    let mut e = load(4096, 64)?;
    let img = test_image()?;
    let ids = prompt_ids(&e, &img)?;
    let first = ids.iter().position(|&t| t == vision::IMAGE_PAD).expect("pad");
    e.queue_images(vec![img.clone()])?;
    e.reset()?;
    e.feed(&ids)?;
    let whole = e.logits()?;
    // Splits inside the run: 64-row chunks already split it; the feed calls
    // split it again at first + 5 and first + 70.
    e.queue_images(vec![img])?;
    e.reset()?;
    e.feed(&ids[..first + 5])?;
    e.feed(&ids[first + 5..first + 70])?;
    e.feed(&ids[first + 70..])?;
    let split = e.logits()?;
    let lse = |l: &[f32]| {
        let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (a, b) = (lse(&whole), lse(&split));
    let kl: f64 = whole.iter().zip(&split).map(|(&p, &q)| (p as f64 - a).exp() * ((p as f64 - a) - (q as f64 - b))).sum();
    let am = |l: &[f32]| (0..l.len()).max_by(|&i, &j| l[i].total_cmp(&l[j])).unwrap_or(0);
    println!("split vs whole: KL {kl:.3e}, top-1 {} / {}", am(&whole), am(&split));
    ensure!(am(&whole) == am(&split) && kl < 1e-3, "split feed differs from the whole feed (KL {kl:.3e})");
    Ok(())
}

#[test]
#[ignore]
fn image_mtp_rows_use_features() -> Result<()> {
    let mut opts = LoadOpts::from_env()?;
    opts.vision_tokens = 256;
    opts.mtp = grout::qwen4::engine::MtpMode::On;
    let mut e = Qwen4Engine::load_with(&model_dir(), 4096, 64, opts)?;
    let img = test_image()?;
    let ids = prompt_ids(&e, &img)?;
    let first = ids.iter().position(|&t| t == vision::IMAGE_PAD).expect("pad");
    // The prompt (whole, or split inside the image), then the MTP row of the
    // greedy next token: its draft and H'.
    let run = |e: &mut Qwen4Engine, cuts: &[usize]| -> Result<(u32, Vec<f32>)> {
        e.queue_images(vec![img.clone()])?;
        e.reset()?;
        let mut at = 0;
        for &c in cuts.iter().chain([&ids.len()]) {
            e.feed(&ids[at..c])?;
            at = c;
        }
        let next = e.next_token()?;
        let d = e.mtp_step(next)?;
        Ok((d.token, e.mtp_hidden(1)?))
    };
    let whole = run(&mut e, &[])?;
    let again = run(&mut e, &[])?;
    let split = run(&mut e, &[first + 5, first + 70])?;
    // SAFETY: single-threaded test.
    unsafe { std::env::set_var("GROUT_QWEN4_MTP_IMAGE_FEAT", "0") };
    let pad = run(&mut e, &[]);
    unsafe { std::env::remove_var("GROUT_QWEN4_MTP_IMAGE_FEAT") };
    let pad = pad?;
    let rel = |a: &[f32], b: &[f32]| {
        let n: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let d: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
        (n / d).sqrt()
    };
    let (rs, rp) = (rel(&split.1, &whole.1), rel(&pad.1, &whole.1));
    println!("draft whole {} split {} pad-embedding {}; H' rel-L2 split {rs:.3e}, pad-embedding {rp:.3e}", whole.0, split.0, pad.0);
    ensure!(again == whole, "the same feed is not deterministic");
    ensure!(rp > 1e-3, "image features do not reach the MTP rows (H' rel-L2 vs the pad embedding {rp:.3e})");
    ensure!(whole.0 == split.0, "split feed drafted {} vs {}", split.0, whole.0);
    Ok(())
}
