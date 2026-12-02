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
