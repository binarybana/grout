//! Standalone launches of the decode glue kernels (`grout::inkling::simt`)
//! on synthetic buffers, for nsys / ncu: `post_attn_k`, `mix_norm_k`,
//! `router_k`, each `reps` times back to back, without and with PDL,
//! separated by 50 ms idle gaps. The kernels' nsys durations without PDL are
//! the useful numbers (the launch loop is host-bound under contention).
//!
//! cargo run --release --example inkling_glue_bench -- [reps=200]

use anyhow::Result;
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::Context;
use cutile::tensor::{Reshape, Tensor};
use grout::inkling::simt::{self, Slots};
use std::sync::Arc;
use std::time::{Duration, Instant};

const H: usize = 2304;
const TM: usize = 8;
const SLOTS: usize = 32;

fn lcg(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            ((x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn main() -> Result<()> {
    let reps: usize = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(200);
    let s = Context::new(0)?.new_stream()?;
    let ctx = ExecutionContext::new(s.clone());
    let up = |v: Vec<f32>, shape: &[usize]| -> Result<Arc<Tensor<f32>>> {
        let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(&s)?;
        Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow::anyhow!("{e:?}"))?))
    };
    let up16 = |v: Vec<f32>, shape: &[usize]| -> Result<Arc<Tensor<f16>>> {
        let v: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
        let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(&s)?;
        Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow::anyhow!("{e:?}"))?))
    };
    let st = up(lcg(1, SLOTS * TM * H, 1.0), &[SLOTS * TM, H])?;
    let xin = up16(lcg(2, 3 * TM * H, 1.0), &[3 * TM, H])?;
    let query = up(lcg(3, 3 * H, 0.2), &[3, H])?;
    let nw = up16(lcg(4, H, 0.5), &[H])?;
    let taps = up(lcg(5, 4 * H, 0.5), &[4, H])?;
    let old = up(lcg(6, 3 * H, 1.0), &[3, H])?;
    let new = up(lcg(7, 3 * H, 1.0), &[3, H])?;
    let router = up16(lcg(8, 128 * H, 0.05), &[128, H])?;
    let bias = up(lcg(9, 128, 0.02), &[128])?;
    let cnt = Arc::new(api::zeros::<i32>(&[TM]).sync_on(&s)?);
    let logits = Arc::new(api::zeros::<f32>(&[TM, 128]).sync_on(&s)?);
    let idx = Arc::new(api::zeros::<i32>(&[TM, 8]).sync_on(&s)?);
    let wts = Arc::new(api::zeros::<f32>(&[TM, 8]).sync_on(&s)?);
    let slots = Slots { st: &st, xin: &xin, t_max: TM };
    let mask = 0b0111_1111u32;
    for pdl in [false, true] {
        for k in 0..3 {
            std::thread::sleep(Duration::from_millis(50));
            let t0 = Instant::now();
            for _ in 0..reps {
                unsafe {
                    match k {
                        0 => simt::post_attn(
                            &ctx, slots, &query, Some(&*nw), &taps, &old, &new, mask, None, 16, 23, 14, 8, 0.4472, 1e-5, 0, 1,
                            pdl,
                        )?,
                        1 => simt::mix_norm(&ctx, slots, &query, 0, 1, mask, 14, 8, Some([&*nw, &*nw, &*nw]), 1e-5, 1, pdl)?,
                        _ => simt::router(&ctx, &idx, &wts, &logits, &router, &bias, &xin, &cnt, 2.5, 1, pdl)?,
                    }
                }
            }
            s.synchronize()?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
            println!("pdl={pdl} kernel {k}: {us:.2} us/launch (host-bound if ~equal)");
        }
    }
    Ok(())
}
