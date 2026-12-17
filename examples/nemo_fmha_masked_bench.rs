//! Block-mask attention (`fmha_masked.rs`) vs dense non-causal
//! `fmha_prefill_causal_mapped` at Nemotron-Decision shapes (32 q heads,
//! 8 KV heads, d 128), for realistic packed layouts: a state of STATE tokens
//! plus NQS questions of QLEN tokens.
//!
//! Per config it times one layer's attention for:
//! - `dense`: the plain non-causal kernel over the whole packed T (mask ignored);
//! - `mask_acc`: the masked kernel with a single segment (= dense; overhead check);
//! - `mask_none` / `mask_all`: the two shared-state layouts;
//! - `accuracy_x_q`: accuracy mode's attention for the same request, i.e. NQS
//!   separate dense reads of STATE + QLEN tokens.
//!
//! Env: CONFIGS = "state:nq:qlen,..." (default 8192:8:200,32768:8:200,32768:32:200).
//! `cargo build --release --example nemo_fmha_masked_bench`, run under gpu-run.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext, value};
use cutile::cuda_core::Context;
use cutile::tensor::{IntoPartition, Reshape, Tensor};
use cutile::tile_kernel::{CompileOptions, TileKernel};
use grout::kernels::fmha_prefill_causal_mapped;
use grout::nemotron_decision::fmha_masked::{DeviceMask, MaskPlan, launch_fmha_block_masked};
use grout::nemotron_decision::prompt::{Layout, MaskLayout};
use std::sync::Arc;
use std::time::Instant;

const D: usize = 128;
const NH: usize = 32;
const NKV: usize = 8;

fn fill(n: usize, seed: u64, a: f32) -> Vec<f16> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            f16::from_f32((((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * a)
        })
        .collect()
}

fn upload(ctx: &ExecutionContext, v: Vec<f16>, shape: &[usize]) -> Result<Tensor<f16>> {
    api::copy_host_vec_to_device(&Arc::new(v))
        .sync_on(ctx.get_cuda_stream())?
        .reshape(shape)
        .map_err(|e| anyhow!("{e:?}"))
}

fn dense(ctx: &ExecutionContext, out: &Tensor<f16>, q: &Tensor<f16>, k: &Tensor<f16>, v: &Tensor<f16>, t: usize) -> Result<()> {
    let tp = t.next_multiple_of(64);
    let o = unsafe { grout::nemotron_decision::fmha_masked::alias(out) };
    let part = o.partition([64, 1, D]).map([1, 1, 1], (tp / 64 * NH) as u32);
    let _ = unsafe {
        fmha_prefill_causal_mapped(
            value(part),
            value(q),
            value(k),
            value(v),
            value(1.0f32 / (D as f32).sqrt()),
            value((NH / NKV) as i32),
            value(t as i32),
            value(0i32),
        )
        .generics(vec!["64".into(), "64".into(), D.to_string(), "0".into(), ((t % 64 == 0) as i32).to_string(), "2".into(), "1".into(), "1".into(), "1".into()])
        .compile_options(CompileOptions::default().occupancy(2))
        .execute(ctx)
        .map_err(|e| anyhow!("dense: {e:?}"))?
    };
    Ok(())
}

fn time(ctx: &ExecutionContext, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    let s = ctx.get_cuda_stream();
    f()?;
    s.synchronize()?;
    let t0 = Instant::now();
    f()?;
    s.synchronize()?;
    let one = t0.elapsed().as_secs_f64();
    let batch = ((0.2 / one).ceil() as usize).clamp(1, 200);
    let mut v = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..batch {
            f()?;
        }
        s.synchronize()?;
        v.push(t0.elapsed().as_secs_f64() * 1e3 / batch as f64);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(v[2])
}

fn main() -> Result<()> {
    grout::model::enable_jit_disk_cache();
    let configs: Vec<(usize, usize, usize)> = std::env::var("CONFIGS")
        .unwrap_or_else(|_| "8192:8:200,32768:8:200,32768:32:200".into())
        .split(',')
        .map(|c| {
            let v: Vec<usize> = c.split(':').map(|x| x.parse().unwrap()).collect();
            (v[0], v[1], v[2])
        })
        .collect();
    let ctx = ExecutionContext::new(Context::new(0)?.new_stream()?);
    for (state, nqs, qlen) in configs {
        let t = state + nqs * qlen;
        let tp = t.next_multiple_of(64);
        let q = upload(&ctx, fill(t * NH * D, 1, 2.0), &[t, NH, D])?;
        let k = upload(&ctx, fill(NKV * t * D, 2, 2.0), &[NKV, t, D])?;
        let v = upload(&ctx, fill(NKV * t * D, 3, 1.0), &[NKV, t, D])?;
        let out = api::zeros::<f16>(&[tp, NH, D]).sync_on(ctx.get_cuda_stream())?;
        let blocks: Vec<(usize, usize)> = (0..nqs).map(|i| (state + i * qlen, state + (i + 1) * qlen)).collect();
        let mk = |all: bool| MaskLayout {
            decision_attention_layout: if all { Layout::StateSeesAllQuestions } else { Layout::StateSeesNoQuestions },
            state_length: state,
            question_blocks: blocks.clone(),
            state_reads_questions: all,
        };
        let flops = |pairs: f64| 4.0 * pairs * D as f64 * NH as f64;
        let ms_dense = time(&ctx, || dense(&ctx, &out, &q, &k, &v, t))?;
        println!(
            "RESULT state={state} nq={nqs} qlen={qlen} T={t} dense ms/layer={ms_dense:.3} TFLOP/s={:.1}",
            flops((t * t) as f64) / ms_dense / 1e9
        );
        for (name, lay) in [("mask_acc", None), ("mask_none", Some(mk(false))), ("mask_all", Some(mk(true)))] {
            let t_plan = Instant::now();
            let plan = MaskPlan::single(t, lay.as_ref())?;
            let plan_ms = t_plan.elapsed().as_secs_f64() * 1e3;
            let dm = DeviceMask::upload(&ctx, &plan)?;
            let ms = time(&ctx, || launch_fmha_block_masked(&ctx, &out, &q, &k, &v, &dm, NH, NKV, 1.0 / (D as f32).sqrt()))?;
            // Useful (allowed) pairs, for an effective rate.
            let pairs: f64 = match &lay {
                None => (t * t) as f64,
                Some(m) => {
                    let s = state as f64;
                    let qsum: f64 = blocks.iter().map(|&(a, b)| ((b - a) as f64) * (s + (b - a) as f64)).sum();
                    (if m.state_reads_questions { s * t as f64 } else { s * s }) + qsum
                }
            };
            println!(
                "RESULT state={state} nq={nqs} qlen={qlen} T={t} {name} ms/layer={ms:.3} vs_dense={:.3} useful_TFLOP/s={:.1} \
                 visited_tile_TFLOP/s={:.1} density={:.3} partial_tiles={} runs={} plan_ms={plan_ms:.2}",
                ms / ms_dense,
                flops(pairs) / ms / 1e9,
                flops(plan.stats.visible as f64 * 4096.0) / ms / 1e9,
                plan.stats.density(),
                plan.stats.partial,
                plan.stats.runs
            );
        }
        // Accuracy mode: NQS dense reads of state + qlen.
        let ta = state + qlen;
        let qa = upload(&ctx, fill(ta * NH * D, 4, 2.0), &[ta, NH, D])?;
        let ka = upload(&ctx, fill(NKV * ta * D, 5, 2.0), &[NKV, ta, D])?;
        let va = upload(&ctx, fill(NKV * ta * D, 6, 1.0), &[NKV, ta, D])?;
        let oa = api::zeros::<f16>(&[ta.next_multiple_of(64), NH, D]).sync_on(ctx.get_cuda_stream())?;
        let ms_a = time(&ctx, || dense(&ctx, &oa, &qa, &ka, &va, ta))?;
        println!(
            "RESULT state={state} nq={nqs} qlen={qlen} accuracy_x_q one_read_T={ta} ms/layer={ms_a:.3} x{nqs}={:.3}",
            ms_a * nqs as f64
        );
    }
    Ok(())
}
