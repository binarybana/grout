//! `route_topk` variants in isolation: the tile kernel (8 serial arg-max
//! rounds), a one-step rank formulation in tile code (the grout-fusion
//! rewrite), and the SIMT version (`route_topk_simt`, one warp through the
//! cuda-oxide tile library), and the whole-kernel SIMT version
//! (`route_topk_warp`, a cuda-oxide `#[kernel]` loaded from PTX). Each variant is captured `--chain` times into a
//! CUDA graph (no PDL: these kernels have no `gdc_wait`), the graph is
//! replayed, and the time per kernel is reported. Also checks that the three
//! agree bit for bit.
//!
//!   cargo build --release --features benchmarks --bin simt_topk_microbench
//!   simt_topk_microbench -t 1,8,4096

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, anyhow, ensure};
use clap::Parser;
use cutile::api;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, IntoResult, Stream, sys as cu_sys};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use cutile::tile_kernel::TileKernel;
use grout::inkling::kernels::route_topk;
use grout::inkling::simt::{route_topk_warp, simt_kernels::{route_topk_simt, route_topk_simt_w1}, with_tilelib};

#[derive(Parser, Debug)]
struct Args {
    /// Token counts (grid sizes).
    #[arg(short, long, value_delimiter = ',', default_value = "1,8,4096")]
    t: Vec<usize>,
    /// Kernels per captured graph.
    #[arg(long, default_value_t = 200)]
    chain: usize,
    /// Graph replays per measurement.
    #[arg(long, default_value_t = 50)]
    reps: usize,
    /// Measurements (the minimum is reported).
    #[arg(long, default_value_t = 5)]
    trials: usize,
}

#[cutile::module]
mod rank_kernels {
    use cutile::core::*;

    /// grout-fusion's one-step `route_topk` (rank of each expert = number
    /// that beat it), without its PDL wait.
    #[cutile::entry(print_ir = false)]
    unsafe fn route_topk_rank(
        idx_out: &Tensor<i32, { [-1, -1] }>,
        w_out: &Tensor<f32, { [-1, -1] }>,
        logits: &Tensor<f32, { [-1, -1] }>,
        bias: &Tensor<f32, { [-1] }>,
        route_scale: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let lg: Tile<f32, { [1, 128] }> = logits.partition(const_shape![1, 128]).load([t, 0i32]);
        let lg: Tile<f32, { [128] }> = lg.reshape(const_shape![128]);
        let one: Tile<f32, { [128] }> = constant(1.0f32, const_shape![128]);
        let zero: Tile<f32, { [128] }> = constant(0.0f32, const_shape![128]);
        let sc: Tile<f32, { [128] }> = true_div(one, one + exp(zero - lg));
        let b: Tile<f32, { [128] }> = bias.partition(const_shape![128]).load([0i32]);
        let sel: Tile<f32, { [128] }> = sc + b;
        let lane: Tile<i32, { [128] }> = iota(const_shape![128]);
        let si: Tile<f32, { [128, 128] }> = sel.reshape(const_shape![128, 1]).broadcast(const_shape![128, 128]);
        let sj: Tile<f32, { [128, 128] }> = sel.reshape(const_shape![1, 128]).broadcast(const_shape![128, 128]);
        let li: Tile<i32, { [128, 128] }> = lane.reshape(const_shape![128, 1]).broadcast(const_shape![128, 128]);
        let lj: Tile<i32, { [128, 128] }> = lane.reshape(const_shape![1, 128]).broadcast(const_shape![128, 128]);
        let one2: Tile<i32, { [128, 128] }> = constant(1i32, const_shape![128, 128]);
        let zero2: Tile<i32, { [128, 128] }> = constant(0i32, const_shape![128, 128]);
        let gt: Tile<i32, { [128, 128] }> = select(gt_tile(sj, si), one2, zero2);
        let tie: Tile<i32, { [128, 128] }> = select(lt_tile(lj, li), one2, zero2);
        let tie: Tile<i32, { [128, 128] }> = select(eq_tile(sj, si), tie, zero2);
        let rank: Tile<i32, { [128] }> = reduce_sum(gt + tie, 1i32);
        let k1: Tile<i32, { [8] }> = iota(const_shape![8]);
        let k8: Tile<i32, { [8, 128] }> = k1.reshape(const_shape![8, 1]).broadcast(const_shape![8, 128]);
        let r8: Tile<i32, { [8, 128] }> = rank.reshape(const_shape![1, 128]).broadcast(const_shape![8, 128]);
        let hit8: Tile<bool, { [8, 128] }> = eq_tile(r8, k8);
        let l8: Tile<i32, { [8, 128] }> = lane.reshape(const_shape![1, 128]).broadcast(const_shape![8, 128]);
        let sc8: Tile<f32, { [8, 128] }> = sc.reshape(const_shape![1, 128]).broadcast(const_shape![8, 128]);
        let zi8: Tile<i32, { [8, 128] }> = constant(0i32, const_shape![8, 128]);
        let zf8: Tile<f32, { [8, 128] }> = constant(0.0f32, const_shape![8, 128]);
        let ids8: Tile<i32, { [8] }> = reduce_sum(select(hit8, l8, zi8), 1i32);
        let ws8: Tile<f32, { [8] }> = reduce_sum(select(hit8, sc8, zf8), 1i32);
        let wsum: Tile<f32, { [1] }> = reduce_sum(ws8, 0i32);
        let wsum_s: f32 = tile_to_scalar(wsum.reshape(const_shape![]));
        let wsum: f32 = wsum_s + 1.0e-20f32;
        let f: f32 = route_scale / wsum;
        let fb: Tile<f32, { [8] }> = broadcast_scalar(f, const_shape![8]);
        let ws8: Tile<f32, { [8] }> = ws8 * fb;
        let mut ip = unsafe { idx_out.partition_full_mut(const_shape![1, 8]) };
        let mut wp = unsafe { w_out.partition_full_mut(const_shape![1, 8]) };
        ip.store(ids8.reshape(const_shape![1, 8]), [t, 0i32]);
        wp.store(ws8.reshape(const_shape![1, 8]), [t, 0i32]);
    }
}

fn lcg(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            ((x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Variant {
    Tile,
    Rank,
    Simt,
    Simt1,
    Warp,
}

struct Bufs {
    idx: Arc<Tensor<i32>>,
    w: Arc<Tensor<f32>>,
    logits: Arc<Tensor<f32>>,
    bias: Arc<Tensor<f32>>,
}

fn launch(v: Variant, b: &Bufs, t: usize, ctx: &ExecutionContext) -> Result<()> {
    let g = (t as u32, 1, 1);
    unsafe {
        match v {
            Variant::Tile => route_topk(&*b.idx, &*b.w, &*b.logits, &*b.bias, 2.5)
                .grid(g)
                .execute(ctx)
                .map_err(|e| anyhow!("{e:?}"))
                .map(|_| ())?,
            Variant::Rank => rank_kernels::route_topk_rank(&*b.idx, &*b.w, &*b.logits, &*b.bias, 2.5)
                .grid(g)
                .execute(ctx)
                .map_err(|e| anyhow!("{e:?}"))
                .map(|_| ())?,
            Variant::Simt => route_topk_simt(&*b.idx, &*b.w, &*b.logits, &*b.bias, 2.5)
                .grid(g)
                .compile_options(with_tilelib()?)
                .execute(ctx)
                .map_err(|e| anyhow!("{e:?}"))
                .map(|_| ())?,
            Variant::Simt1 => route_topk_simt_w1(&*b.idx, &*b.w, &*b.logits, &*b.bias, 2.5)
                .grid(g)
                .compile_options(with_tilelib()?)
                .execute(ctx)
                .map_err(|e| anyhow!("{e:?}"))
                .map(|_| ())?,
            Variant::Warp => route_topk_warp(ctx, &b.idx, &b.w, &b.logits, &b.bias, 2.5, t)?,
        };
    }
    Ok(())
}

/// Captures `chain` launches into a graph and returns the best µs per kernel.
fn time(v: Variant, b: &Bufs, t: usize, s: &Arc<Stream>, a: &Args) -> Result<f64> {
    let ctx = ExecutionContext::new(s.clone());
    unsafe {
        s.begin_capture(cu_sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(|e| anyhow!("{e:?}"))?;
    }
    let mut rec = Ok(());
    for _ in 0..a.chain {
        rec = launch(v, b, t, &ctx);
        if rec.is_err() {
            break;
        }
    }
    let graph = unsafe { s.end_capture() }.map_err(|e| anyhow!("{e:?}"))?;
    rec?;
    let mut exec = std::mem::MaybeUninit::<cu_sys::CUgraphExec>::uninit();
    unsafe { cu_sys::cuGraphInstantiateWithFlags(exec.as_mut_ptr(), graph, 0).result() }
        .map_err(|e| anyhow!("{e:?}"))?;
    let exec = unsafe { exec.assume_init() };
    let sync = || s.synchronize().map_err(|e| anyhow!("{e:?}"));
    unsafe { cu_sys::cuGraphLaunch(exec, s.cu_stream()).result() }.map_err(|e| anyhow!("{e:?}"))?;
    sync()?;
    let mut best = f64::INFINITY;
    for _ in 0..a.trials {
        let t0 = Instant::now();
        for _ in 0..a.reps {
            unsafe { cu_sys::cuGraphLaunch(exec, s.cu_stream()).result() }
                .map_err(|e| anyhow!("{e:?}"))?;
        }
        sync()?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / (a.reps * a.chain) as f64;
        best = best.min(us);
    }
    unsafe {
        let _ = cu_sys::cuGraphExecDestroy(exec);
        let _ = cu_sys::cuGraphDestroy(graph);
    }
    drop(ctx);
    Ok(best)
}

fn main() -> Result<()> {
    let a = Args::parse();
    let s = Context::new(0).map_err(|e| anyhow!("{e:?}"))?.new_stream().map_err(|e| anyhow!("{e:?}"))?;
    let up = |v: Vec<f32>, shape: &[usize]| -> Result<Arc<Tensor<f32>>> {
        let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(&s)?;
        Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
    };
    let variants = [Variant::Tile, Variant::Rank, Variant::Simt, Variant::Simt1, Variant::Warp];
    println!(
        "{:>6} {:>10} {:>10} {:>10} {:>10} {:>10}   (us per kernel, graph of {} launches)",
        "T", "tile", "rank", "simt-call", "call-1warp", "simt-kern", a.chain
    );
    for &t in &a.t {
        let b = Bufs {
            idx: Arc::new(api::zeros::<i32>(&[t, 8]).sync_on(&s)?),
            w: Arc::new(api::zeros::<f32>(&[t, 8]).sync_on(&s)?),
            logits: up(lcg(7 + t as u32, t * 128, 6.0), &[t, 128])?,
            bias: up(lcg(8, 128, 0.3), &[128])?,
        };
        // Correctness (and JIT) first.
        let mut outs = Vec::new();
        for &v in &variants {
            let ctx = ExecutionContext::new(s.clone());
            launch(v, &b, t, &ctx)?;
            s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            drop(ctx);
            let i = b.idx.clone().to_host_vec().sync_on(&s)?;
            let w: Vec<u32> = b.w.clone().to_host_vec().sync_on(&s)?.iter().map(|x| x.to_bits()).collect();
            outs.push((i, w));
        }
        for (k, v) in variants.iter().enumerate().skip(1) {
            if *v == Variant::Warp {
                // Its own sigmoid (libdevice expf) and weight-sum order: compare
                // ids exactly and weights to a few ulp.
                let (ref i0, ref w0) = outs[0];
                let (ref i1, ref w1) = outs[k];
                let id_diff = i0.iter().zip(i1).filter(|(a, b)| a != b).count();
                let max_rel = w0
                    .iter()
                    .zip(w1)
                    .map(|(a, b)| {
                        let (a, b) = (f32::from_bits(*a), f32::from_bits(*b));
                        ((a - b) / a.abs().max(1e-30)).abs()
                    })
                    .fold(0.0f32, f32::max);
                let bits = w0.iter().zip(w1).filter(|(a, b)| a != b).count();
                println!(
                    "T={t}: simt-kern vs tile: {id_diff} ids differ, {bits}/{} weights differ in bits, max rel {max_rel:.2e}",
                    w0.len()
                );
            } else {
                ensure!(outs[k] == outs[0], "T={t}: {v:?} differs from the tile kernel");
            }
        }
        let us: Vec<f64> = variants.iter().map(|&v| time(v, &b, t, &s, &a)).collect::<Result<_>>()?;
        println!("{t:>6} {:>10.2} {:>10.2} {:>10.2} {:>10.2} {:>10.2}", us[0], us[1], us[2], us[3], us[4]);
    }
    Ok(())
}
