//! Verify-block NVFP4 MoE kernels in isolation: the expert-deduplicated
//! up + down GEMVs of one layer (Inkling-2-Mini shapes, 128 random experts
//! = 0.57 GB, so routed experts come from DRAM), per verify size.
//!
//! cargo run --release --example inkling_moe_verify_bench -- [rows=2,3,4,6,8,16] [iters=300] [variants]
//!
//! Routing: token 0 takes 8 random experts; each later token keeps each of
//! the previous token's experts with probability `KEEP` (default 0.5) and
//! draws the rest from the block's earlier experts with probability
//! `REUSE` (default 0.15), else at random.
//! Real verify blocks (README text, 2.6K) have 11.7 / 18.7 / 27.7 / 38.5
//! distinct experts at 2 / 4 / 8 / 16 rows: `KEEP=0.5 REUSE=0.15` is close.
//! The last iterations' experts are not routed to, so they are not read from
//! L2 (in the model a layer's experts were last read a forward pass ago).
//! Variants (comma-separated): `simt` (the one-row SIMT dedup kernels),
//! `mma` (the first tensor-core dedup kernels), `mma2:<nb>/<up warps>/<down
//! warps>` (the streaming tensor-core ones, nb 3 or 6). Prints us per layer
//! (up + down), the distinct experts, and the bytes streamed per
//! microsecond.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::{Reshape, Tensor};
use grout::inkling::simt_gemv::ExpertPtrs;
use grout::inkling::simt_verify;
use std::sync::Arc;
use std::time::Instant;

const E: usize = 128;
const H: usize = 2304;
const I: usize = 1152;
const TOPK: usize = 8;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn up<T: cutile::DType + Send + Sync + Clone + 'static>(s: &Arc<Stream>, v: Vec<T>) -> Result<Arc<Tensor<T>>> {
    let n = v.len();
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(&[n]).map_err(|e| anyhow!("{e:?}"))?))
}

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn bytes(r: &mut Rng, n: usize) -> Vec<u8> {
    (0..n).map(|_| r.next() as u8).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let rows: Vec<usize> = args.get(1).map(String::as_str).unwrap_or("2,3,4,6,8,16").split(',').map(|v| v.parse().unwrap()).collect();
    let iters: usize = args.get(2).map(|v| v.parse().unwrap()).unwrap_or(300);
    let variants: Vec<String> = args
        .get(3)
        .map(String::as_str)
        .unwrap_or("simt,mma2:6/4/4,mma2:3/4/4")
        .split(',')
        .map(String::from)
        .collect();
    let keep: f64 = std::env::var("KEEP").ok().map(|v| v.parse().unwrap()).unwrap_or(0.5);
    let reuse: f64 = std::env::var("REUSE").ok().map(|v| v.parse().unwrap()).unwrap_or(0.15);
    let s = Context::new(0)?.new_stream()?;
    let mut r = Rng(0x9e3779b97f4a7c15);
    let ur = 2 * I;
    let w13 = up(&s, bytes(&mut r, E * ur * H / 2))?;
    let s13 = up(&s, (0..E * ur * H / 16).map(|_| 48 + (r.next() % 16) as u8).collect())?;
    let w2 = up(&s, bytes(&mut r, E * H * I / 2))?;
    let s2 = up(&s, (0..E * H * I / 16).map(|_| 48 + (r.next() % 16) as u8).collect())?;
    let g = up(&s, vec![0.01f32; E])?;
    let x = up(&s, (0..16 * H).map(|_| cutile::core::f16::from_f32((r.unit() * 2.0 - 1.0) as f32)).collect())?;
    let act = up(&s, vec![cutile::core::f16::from_f32(0.0); 16 * TOPK * 16 * I])?;
    let out = up(&s, vec![0f32; 16 * TOPK * 16 * H])?;
    let exu = ExpertPtrs::Nvfp4 { w: dptr(&w13), s: dptr(&s13), g: dptr(&g) };
    let exd = ExpertPtrs::Nvfp4 { w: dptr(&w2), s: dptr(&s2), g: dptr(&g) };
    let per_expert = (ur * H / 2 + ur * H / 16 + H * I / 2 + H * I / 16) as f64;
    println!("rows  variant                     us/layer  distinct  GB/s");
    for &t in &rows {
        let na = t * TOPK;
        let nt = if t <= 8 { 8 } else { 16 };
        let mut ids = Vec::with_capacity(iters * na);
        let mut distinct = 0usize;
        // Experts of the last iterations (up to 64) are not routed to.
        let mut recent: Vec<i32> = Vec::new();
        for _ in 0..iters {
            let mut prev: Vec<i32> = Vec::new();
            let mut all: Vec<i32> = Vec::new();
            for _ in 0..t {
                let mut cur: Vec<i32> = Vec::new();
                for &p in &prev {
                    if r.unit() < keep {
                        cur.push(p);
                    }
                }
                // Refill: from the block's earlier experts with probability
                // REUSE, else a new one.
                while cur.len() < TOPK {
                    let e = if !all.is_empty() && r.unit() < reuse {
                        all[(r.next() % all.len() as u64) as usize]
                    } else {
                        (r.next() % E as u64) as i32
                    };
                    if !cur.contains(&e) && (all.contains(&e) || !recent.contains(&e)) {
                        cur.push(e);
                    }
                }
                for &e in &cur {
                    if !all.contains(&e) {
                        all.push(e);
                    }
                }
                ids.extend_from_slice(&cur);
                prev = cur;
            }
            distinct += all.len();
            let mut next = all.clone();
            for &e in &recent {
                if next.len() + 1 > 64 {
                    break;
                }
                if !next.contains(&e) {
                    next.push(e);
                }
            }
            if all.len() > 64 {
                next.clear();
            }
            recent = next;
        }
        let idx = up(&s, ids)?;
        let dist = distinct as f64 / iters as f64;
        for v in &variants {
            let ctx = ExecutionContext::new(s.clone());
            let run = |i: usize| -> Result<()> {
                let ip = dptr(&idx) + (i * na * 4) as u64;
                unsafe {
                    if let Some(m) = v.strip_prefix("mma2:") {
                        let p: Vec<&str> = m.split('/').collect();
                        let nb = if p[0] == "3" { 0 } else { 1 };
                        let (wu, wd): (u32, u32) = (p[1].parse()?, p[2].parse()?);
                        simt_verify::moe_mma2(&ctx, nb, wu, true, exu, dptr(&act), dptr(&x), ip, na, TOPK, nt, H, I, 4.0, 25.0, true)?;
                        simt_verify::moe_mma2(&ctx, nb, wd, false, exd, dptr(&out), dptr(&act), ip, na, TOPK, nt, H, I, 0.0, 0.0, true)?;
                    } else if v == "mma" {
                        simt_verify::moe_mma_up(&ctx, exu, dptr(&act), dptr(&x), ip, na, TOPK, nt, H, I, 4.0, 25.0, true)?;
                        simt_verify::moe_mma_down(&ctx, exd, dptr(&out), dptr(&act), ip, na, TOPK, nt, H, I, true)?;
                    } else if v == "simt" {
                        simt_verify::moe_dedup_up(&ctx, exu, dptr(&act), dptr(&x), ip, na, TOPK, nt, H, I, 4.0, 25.0, true)?;
                        simt_verify::moe_dedup_down(&ctx, exd, dptr(&out), dptr(&act), ip, na, TOPK, nt, H, I, true)?;
                    } else {
                        anyhow::bail!("unknown variant {v}");
                    }
                }
                Ok(())
            };
            for i in 0..20.min(iters) {
                run(i)?;
            }
            s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            let t0 = Instant::now();
            for i in 0..iters {
                run(i)?;
            }
            s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("{t:4}  {v:26}  {us:8.2}  {dist:8.1}  {:6.0}", dist * per_expert / us / 1e3);
        }
    }
    Ok(())
}
