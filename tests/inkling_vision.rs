//! Vision-encoder non-causal attention test (PLAN phase 3a).
//!
//! Runs `fmha_prefill_causal_mapped` with CAUSAL=0 (the vision encoder's
//! attention) on synthetic f16 Q/K/V and compares to a host f64 softmax
//! attention. S is deliberately not a multiple of BM or BN in some cases.

use anyhow::Result;
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext, value};
use cutile::cuda_core::{Context, Stream};
use cutile::api::DeviceOpReshape;
use cutile::tensor::{IntoPartition, ToHostVec};
use cutile::tile_kernel::TileKernel;
use grout::kernels::fmha_prefill_causal_mapped;
use std::sync::Arc;

const HEADS: usize = 16;
const D: usize = 64;
const BM: usize = 64;
const BN: usize = 64;
const LAT: usize = 2;

fn gpu() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            eprintln!("skipping: no CUDA device");
            None
        }
    }
}

/// Deterministic values in [-1, 1).
fn lcg(seed: u32, n: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

/// q: [S, HEADS, D] f32 (as f16-rounded), k/v: [HEADS, S, D].
/// host reference softmax attention, f64 math, qk_scale = 1/sqrt(D).
fn host_attention(q: &[f32], k: &[f32], v: &[f32], s: usize, scale: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; s * HEADS * D];
    for h in 0..HEADS {
        for i in 0..s {
            let base_q = (i * HEADS + h) * D;
            let mut scores = vec![0.0f64; s];
            for j in 0..s {
                let base_k = (h * s + j) * D;
                let mut dot = 0.0f64;
                for d in 0..D {
                    dot += q[base_q + d] as f64 * k[base_k + d] as f64;
                }
                scores[j] = dot * scale;
            }
            let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut denom = 0.0f64;
            for x in &mut scores {
                *x = (*x - m).exp();
                denom += *x;
            }
            for j in 0..s {
                let p = scores[j] / denom;
                let base_v = (h * s + j) * D;
                for d in 0..D {
                    out[(i * HEADS + h) * D + d] += p * v[base_v + d] as f64;
                }
            }
        }
    }
    out
}

#[test]
fn fmha_prefill_causal_mapped_non_causal() -> Result<()> {
    let stream = match gpu() {
        Some(s) => s,
        None => return Ok(()),
    };
    let mut failures: Vec<String> = Vec::new();

    for s in [5usize, 64, 77, 769] {
        let scale = 1.0f32 / (D as f32).sqrt();

        // Random f16-round-tripped values, laid out as the engine would.
        let q_f32 = lcg(101, s * HEADS * D);
        let k_f32 = lcg(202, HEADS * s * D);
        let v_f32 = lcg(303, HEADS * s * D);
        let q_f16: Vec<f16> = q_f32.iter().map(|&x| f16::from_f32(x)).collect();
        let k_f16: Vec<f16> = k_f32.iter().map(|&x| f16::from_f32(x)).collect();
        let v_f16: Vec<f16> = v_f32.iter().map(|&x| f16::from_f32(x)).collect();
        let q_r16: Vec<f32> = q_f16.iter().map(|x| x.to_f32()).collect();
        let k_r16: Vec<f32> = k_f16.iter().map(|x| x.to_f32()).collect();
        let v_r16: Vec<f32> = v_f16.iter().map(|x| x.to_f32()).collect();

        let q_t = Arc::new(
            api::copy_host_vec_to_device(&Arc::new(q_f16))
                .reshape(&[s, HEADS, D])
                .sync_on(&stream)?,
        );
        let k_t = Arc::new(
            api::copy_host_vec_to_device(&Arc::new(k_f16))
                .reshape(&[HEADS, s, D])
                .sync_on(&stream)?,
        );
        let v_t = Arc::new(
            api::copy_host_vec_to_device(&Arc::new(v_f16))
                .reshape(&[HEADS, s, D])
                .sync_on(&stream)?,
        );
        let out = api::zeros::<f16>(&[s, HEADS, D]).sync_on(&stream)?;

        let ntb = (s.div_ceil(BM) * HEADS) as u32;
        let out_part = out.partition([BM, 1, D]).map([1, 1, 1], ntb);
        let even_k: i32 = if s % BN == 0 { 1 } else { 0 };
        let ctx = ExecutionContext::new(stream.clone());
        let result = unsafe {
            fmha_prefill_causal_mapped(
                value(out_part),
                value(q_t),
                value(k_t),
                value(v_t),
                value(scale),
                value(1i32), // query_group_size = 1 (16 q heads, 16 kv heads)
                value(s as i32),
                value(0i32), // query_start
            )
            .generics(vec![
                BM.to_string(),
                BN.to_string(),
                D.to_string(),
                "0".to_string(), // CAUSAL=0
                even_k.to_string(),
                LAT.to_string(),
                "1".to_string(),
                "1".to_string(),
                "1".to_string(),
            ])
            .execute(&ctx)?
        };


        let stored_out = result.0.unpartition();
        let out_host = stored_out.to_host_vec().sync_on(&stream)?;
        let reference = host_attention(&q_r16, &k_r16, &v_r16, s, scale as f64);

        let mut max_abs = 0.0f64;
        let mut max_rel = 0.0f64;
        for i in 0..s * HEADS * D {
            let got = out_host[i].to_f32() as f64;
            let want = reference[i];
            let abs = (got - want).abs();
            max_abs = max_abs.max(abs);
            let rel = abs / want.abs().max(1e-3);
            max_rel = max_rel.max(rel);
        }
        eprintln!("S={s:4}: max abs diff = {max_abs:.3e}, max rel = {max_rel:.3e}");
        if max_abs >= 2e-3 {
            failures.push(format!("S={s}: max abs diff {max_abs:.3e} (need < 2e-3)"));
        }
    }

    if !failures.is_empty() {
        anyhow::bail!("fmha_prefill_causal_mapped non-causal failed: {}", failures.join("; "));
    }
    Ok(())
}

// ── Phase 3b golden test (ignored) ──────────────────────────────────────────
//
// Loads the real encoder and encodes the three golden images from
// ~/.cache/grout/vision_ref/, comparing each stage against the float32
// reference dump. Prints a table of rel-L2 error and min per-row cosine.

use grout::inkling::vision::prepare_image;
use grout::inkling::vision_encoder::VisionEncoder;
use safetensors::SafeTensors;
use std::path::Path;

fn safetensors_get_f32(st: &SafeTensors, key: &str) -> Vec<f32> {
    let tensors = st.tensors();
    let (_, view) = tensors
        .iter()
        .find(|(k, _)| k == key)
        .unwrap_or_else(|| panic!("golden key missing: {key}"));
    let view = view.clone();
    let shape = view.shape();
    let n: usize = shape.iter().product();
    let dtype = view.dtype();
    let raw = view.data();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        assert_eq!(dtype, safetensors::Dtype::F32, "golden dtype must be F32");
        let bytes = &raw[i * 4..(i + 1) * 4];
        out.push(f32::from_le_bytes(bytes.try_into().unwrap()));
    }
    let _ = shape;
    out
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    let mut diff = 0.0f64;
    let mut norm = 0.0f64;
    for (g, w) in got.iter().zip(want) {
        diff += (*g as f64 - *w as f64).powi(2);
        norm += (*w as f64).powi(2);
    }
    diff.sqrt() / norm.sqrt().max(1e-12)
}

fn min_row_cosine(got: &[f32], want: &[f32], rows: usize, hidden: usize) -> f64 {
    let mut min = f64::INFINITY;
    for r in 0..rows {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for i in 0..hidden {
            let a = got[r * hidden + i] as f64;
            let b = want[r * hidden + i] as f64;
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let c = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
        min = min.min(c);
    }
    min
}

#[test]
#[ignore = "needs the full checkpoint + GPU; run explicitly"]
fn encode_golden() -> Result<()> {
    let manifest = env!("CARGO_MANIFEST_DIR");
    let model_dir = Path::new(manifest).join("../hf_models/inkling_2_mini");
    let cache = Path::new(&std::env::var("HOME").expect("HOME")).join(".cache/grout/vision_ref");
    let mut encoder = VisionEncoder::load(&model_dir, 256)?;

    for name in ["small", "alpha", "medium"] {
        let bytes = std::fs::read(cache.join(format!("{name}.png")))?;
        let prepared = prepare_image(&bytes, 256)?;
        let dump = encoder.encode_with_dump(&prepared)?;

        let gf = std::fs::File::open(cache.join(format!("{name}.safetensors")))?;
        let mmap = unsafe { memmap2::MmapOptions::new().map(&gf)? };
        let st = SafeTensors::deserialize(&mmap)?;

        let n = prepared.num_tokens();
        let s = prepared.seq_len();
        let hidden = 1024usize;
        let text_hidden = 2304usize;

        let golden_embed = safetensors_get_f32(&st, "embeddings");
        let golden_pre = safetensors_get_f32(&st, "pre_ln");
        let golden_pooler = safetensors_get_f32(&st, "pooler_output");

        eprintln!("\n=== {name}: rows={} cols={} N={} S={}", prepared.rows, prepared.cols, n, s);
        eprintln!("  embeddings: rel-L2 {:.3e}  min row cos {:.6}", rel_l2(&dump.embeddings, &golden_embed), min_row_cosine(&dump.embeddings, &golden_embed, s, hidden));
        eprintln!("  pre_ln:     rel-L2 {:.3e}  min row cos {:.6}", rel_l2(&dump.pre_ln, &golden_pre), min_row_cosine(&dump.pre_ln, &golden_pre, s, hidden));
        for (i, layer) in dump.layers.iter().enumerate() {
            let golden = safetensors_get_f32(&st, &format!("layer_{i:02}"));
            eprintln!("  layer_{i:02}: rel-L2 {:.3e}  min row cos {:.6}", rel_l2(layer, &golden), min_row_cosine(layer, &golden, s, hidden));
        }
        eprintln!("  pooler:     rel-L2 {:.3e}  min row cos {:.6}", rel_l2(&dump.pooler_output, &golden_pooler), min_row_cosine(&dump.pooler_output, &golden_pooler, n, text_hidden));

        // gates (PLAN §4.3)
        let l2_pooler = rel_l2(&dump.pooler_output, &golden_pooler);
        let cos_pooler = min_row_cosine(&dump.pooler_output, &golden_pooler, n, text_hidden);
        eprintln!("  -> gates: pooler cosine >= 0.999 ({cos_pooler:.6}), rel-L2 < 3e-2 ({l2_pooler:.3e})");
        assert!(cos_pooler >= 0.999, "pooler min cosine {cos_pooler:.6} < 0.999");
        assert!(l2_pooler < 3e-2, "pooler rel-L2 {l2_pooler:.3e} >= 3e-2");
    }
    Ok(())
}
