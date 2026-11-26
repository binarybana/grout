//! Dumps one DSpark draft round for `scripts/inkling_dspark_reference.py`:
//! the target's taps for every prompt position, the anchor, and grout's draft
//! outputs (final draft hidden `hN`, base logits, drafted tokens), plus the
//! target's own greedy continuation for an acceptance check.
//!
//! ```text
//! cargo run --release --example inkling_mtp_dump -- ../hf_models/inkling_2_mini \
//!     /tmp/inkling_mtp_dump.safetensors ["prompt"]
//! ```

use anyhow::{Context, Result, ensure};
use grout::inkling::InklingEngine;
use grout::inkling::dspark::DRAFT_TOKENS;
use safetensors::{Dtype, tensor::TensorView};
use std::collections::HashMap;
use std::path::PathBuf;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i64_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|&x| (x as i64).to_le_bytes()).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model = PathBuf::from(args.get(1).context("usage: <model_dir> <out> [prompt]")?);
    let out = PathBuf::from(args.get(2).context("usage: <model_dir> <out> [prompt]")?);
    let prompt = args
        .get(3)
        .cloned()
        .unwrap_or_else(|| "Explain in one sentence why the sky is usually blue.".into());

    let mut e = InklingEngine::load(&model, 4096, 2048)?;
    e.load_mtp()?;
    let ids = e.encode(&e.render_prompt(&prompt))?;
    let n = ids.len();
    ensure!(n <= 2048, "prompt must fit one prefill chunk");
    e.reset()?;
    let logits = e.prefill(&ids)?;
    let taps = e.read_taps(n)?;
    let anchor = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let drafts = e.draft(anchor, n - 1)?;
    let (hn, base) = e.draft_debug()?;

    // The target's own next tokens after the anchor (plain greedy steps).
    let mut target = Vec::with_capacity(DRAFT_TOKENS);
    let mut tok = anchor;
    for _ in 0..DRAFT_TOKENS {
        let l = e.step(tok)?;
        tok = l
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        target.push(tok);
    }
    let accepted = drafts
        .iter()
        .zip(&target)
        .take_while(|(a, b)| a == b)
        .count();
    println!("anchor {anchor} at position {n}");
    println!("drafts  {drafts:?}");
    println!("target  {target:?}");
    println!("accepted {accepted} / {DRAFT_TOKENS}");

    let vocab = base.len() / DRAFT_TOKENS;
    let taps_flat: Vec<f32> = taps.concat();
    let bufs: Vec<(&str, Vec<u8>, Dtype, Vec<usize>)> = vec![
        ("input_ids", i64_bytes(&ids), Dtype::I64, vec![n]),
        ("taps", f32_bytes(&taps_flat), Dtype::F32, vec![4, n, taps_flat.len() / (4 * n)]),
        ("anchor", i64_bytes(&[anchor]), Dtype::I64, vec![1]),
        ("hn", f32_bytes(&hn), Dtype::F32, vec![8, hn.len() / 8]),
        ("base_logits", f32_bytes(&base), Dtype::F32, vec![DRAFT_TOKENS, vocab]),
        ("drafts", i64_bytes(&drafts), Dtype::I64, vec![DRAFT_TOKENS]),
        ("target", i64_bytes(&target), Dtype::I64, vec![DRAFT_TOKENS]),
    ];
    let views: HashMap<String, TensorView> = bufs
        .iter()
        .map(|(name, data, dt, shape)| {
            (name.to_string(), TensorView::new(*dt, shape.clone(), data).unwrap())
        })
        .collect();
    safetensors::serialize_to_file(&views, None, &out)?;
    println!("wrote {}", out.display());
    Ok(())
}
