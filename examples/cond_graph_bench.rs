//! Host-dispatched regime graphs (Option A) vs one conditional graph
//! (Option B, `grout::cuda_graph_cond`) with realistic body sizes
//! (plans/done/PLAN_NEMOTRON_DECISION_ZERO_WARMUP_GRAPHS.md Phase 3).
//!
//! Each regime body is `nodes` dependent launches of a trivial cuTile
//! kernel over the regime's cap (grid cap/64). Per launch it measures host
//! enqueue time (H2D of `t` + graph launch), GPU time (event before the H2D
//! to event after the launch) and end-to-end wall time (to the sync).
//! Modes are interleaved ABBA per round.
//!
//! `gpu-run -m "cond graph bench" -M 4 -- target/release/examples/cond_graph_bench [nodes] [iters] [rounds]`

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, PinnedHostBuffer, Stream, sys as cu_sys};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use grout::cuda_graph_cond::{CondKind, ConditionalGraph, LenType, PlainGraph, regime_for};
use std::sync::Arc;
use std::time::Instant;

#[cutile::module]
mod cond_graph_bench_kernels {
    use cutile::core::*;

    /// `out[j] += 1` for `j < t` of this block (`t = d_t[0]`).
    #[cutile::entry(print_ir = false)]
    unsafe fn cond_bench_touch<const B: i32>(out: &Tensor<f32, { [-1] }>, x: &Tensor<f32, { [-1] }>, d_t: &Tensor<i32, { [-1] }>) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tt: Tile<i32, { [1] }> = d_t.partition(const_shape![1]).load([0i32]);
        let t: i32 = tile_to_scalar(tt.reshape(const_shape![]));
        let base: i32 = pid.0 * B;
        let base_t: Tile<i32, { [B] }> = base.broadcast(const_shape![B]);
        let offs: Tile<i32, { [B] }> = iota(const_shape![B]);
        let idx: Tile<i32, { [B] }> = base_t + offs;
        let t_t: Tile<i32, { [B] }> = t.broadcast(const_shape![B]);
        let valid: Tile<bool, { [B] }> = lt_tile(idx, t_t);
        let xv: Tile<f32, { [B] }> = x.partition(const_shape![B]).load([pid.0]);
        let one: Tile<f32, { [B] }> = constant(1.0f32, const_shape![B]);
        let y: Tile<f32, { [B] }> = select(valid, xv + one, xv);
        let mut op = unsafe { out.partition_full_mut(const_shape![B]) };
        op.store(y, [pid.0]);
    }
}

const B: u32 = 64;
const BOUNDS: [u32; 7] = [128, 192, 256, 320, 512, 1024, 2048];
const N: usize = 2048;

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

struct Bufs {
    a: Tensor<f32>,
    b: Tensor<f32>,
    d_t: Tensor<i32>,
}

/// `nodes` dependent launches, ping-ponging a <-> b.
fn body(bf: &Bufs, nodes: usize, ctx: &ExecutionContext, i: usize) -> Result<()> {
    let cap = BOUNDS[i];
    for k in 0..nodes {
        let (o, x) = if k % 2 == 0 { (&bf.b, &bf.a) } else { (&bf.a, &bf.b) };
        unsafe { cond_graph_bench_kernels::cond_bench_touch(o, x, &bf.d_t).generics(vec![B.to_string()]).grid((cap / B, 1, 1)).execute(ctx) }
            .map_err(|e| anyhow!("cond_bench_touch: {e:?}"))?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Plain,
    Switch,
    Ifs,
}

struct Ev(cu_sys::CUevent);
impl Ev {
    fn new() -> Self {
        let mut e = std::ptr::null_mut();
        unsafe { cu_sys::cuEventCreate(&mut e, 0) };
        Ev(e)
    }
}
impl Drop for Ev {
    fn drop(&mut self) {
        unsafe { cu_sys::cuEventDestroy_v2(self.0) };
    }
}

#[derive(Default, Clone)]
struct Samples {
    enq: Vec<f64>,
    gpu: Vec<f64>,
    e2e: Vec<f64>,
}

fn med(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}
fn p10(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 10]
}

fn main() -> Result<()> {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().expect("numeric args")).collect();
    let nodes = args.first().copied().unwrap_or(340);
    let iters = args.get(1).copied().unwrap_or(200);
    let rounds = args.get(2).copied().unwrap_or(4);
    let ctx = Context::new(0).map_err(|e| anyhow!("{e:?}"))?;
    let s: Arc<Stream> = ctx.new_stream().map_err(|e| anyhow!("{e:?}"))?;
    let bf = Bufs {
        a: api::copy_host_vec_to_device(&Arc::new(vec![0f32; N])).sync_on(&s)?,
        b: api::copy_host_vec_to_device(&Arc::new(vec![0f32; N])).sync_on(&s)?,
        d_t: api::copy_host_vec_to_device(&Arc::new(vec![1i32; 1])).sync_on(&s)?,
    };
    // JIT every variant eagerly first (not part of the build timings).
    {
        let ec = ExecutionContext::new(s.clone());
        for i in 0..BOUNDS.len() {
            body(&bf, 2, &ec, i)?;
        }
        s.synchronize()?;
    }
    let t0 = Instant::now();
    let plain: Vec<PlainGraph> = (0..BOUNDS.len()).map(|i| PlainGraph::capture(&s, |c| body(&bf, nodes, c, i))).collect::<Result<_>>()?;
    let t_plain = t0.elapsed();
    let t0 = Instant::now();
    let sw = ConditionalGraph::build(&s, dptr(&bf.d_t), LenType::I32, &BOUNDS, CondKind::Switch, |c, i| body(&bf, nodes, c, i))?;
    let t_sw = t0.elapsed();
    let t0 = Instant::now();
    let ifs = ConditionalGraph::build(&s, dptr(&bf.d_t), LenType::I32, &BOUNDS, CondKind::Ifs, |c, i| body(&bf, nodes, c, i))?;
    let t_ifs = t0.elapsed();
    println!(
        "nodes/body {nodes} (plain {} nodes, switch bodies {:?}); build: 7 plain graphs {:.1} ms, switch {:.1} ms, ifs {:.1} ms",
        plain[0].node_count(),
        sw.body_node_counts(),
        t_plain.as_secs_f64() * 1e3,
        t_sw.as_secs_f64() * 1e3,
        t_ifs.as_secs_f64() * 1e3
    );

    let mut pin = PinnedHostBuffer::<i32>::zeroed(&ctx, 1).map_err(|e| anyhow!("{e:?}"))?;
    let (e0, e1) = (Ev::new(), Ev::new());
    let mut run = |mode: Mode, t: usize| -> Result<(f64, f64, f64)> {
        let w0 = Instant::now();
        pin[0] = t as i32;
        unsafe {
            cu_sys::cuEventRecord(e0.0, s.cu_stream());
            cutile::cuda_core::memcpy_htod_async(dptr(&bf.d_t), pin.as_ptr(), 1, &s)?;
            match mode {
                Mode::Plain => plain[regime_for(&BOUNDS, t).unwrap()].launch(&s)?,
                Mode::Switch => sw.launch(&s)?,
                Mode::Ifs => ifs.launch(&s)?,
            }
            cu_sys::cuEventRecord(e1.0, s.cu_stream());
        }
        let enq = w0.elapsed().as_secs_f64() * 1e6;
        s.synchronize()?;
        let e2e = w0.elapsed().as_secs_f64() * 1e6;
        let mut ms = 0f32;
        unsafe { cu_sys::cuEventElapsedTime_v2(&mut ms, e0.0, e1.0) };
        Ok((enq, ms as f64 * 1e3, e2e))
    };

    // Patterns: fixed lengths, and a rotation through all regimes.
    let mixed: Vec<usize> = (0..64).map(|k| (k * 997 + 13) % 2048 + 1).collect();
    let patterns: Vec<(String, Vec<usize>)> = [128usize, 140, 256, 512, 1024, 2048]
        .iter()
        .map(|&t| (format!("T={t}"), vec![t]))
        .chain(std::iter::once(("mixed".to_string(), mixed)))
        .collect();
    let modes = [Mode::Plain, Mode::Switch, Mode::Ifs];
    println!("{:<9} {:<7} {:>9} {:>9} {:>9} {:>9} {:>9}", "pattern", "mode", "enq_med", "gpu_med", "gpu_p10", "e2e_med", "e2e_p10");
    for (name, ts) in &patterns {
        let mut acc = vec![Samples::default(); modes.len()];
        for r in 0..rounds {
            // ABBA-style: reverse the mode order every other round.
            let order: Vec<usize> = if r % 2 == 0 { (0..modes.len()).collect() } else { (0..modes.len()).rev().collect() };
            for &m in &order {
                for w in 0..(iters + 10) {
                    let t = ts[w % ts.len()];
                    let (enq, gpu, e2e) = run(modes[m], t)?;
                    if w >= 10 {
                        acc[m].enq.push(enq);
                        acc[m].gpu.push(gpu);
                        acc[m].e2e.push(e2e);
                    }
                }
            }
        }
        for (m, a) in acc.iter_mut().enumerate() {
            println!(
                "{:<9} {:<7} {:>9.1} {:>9.1} {:>9.1} {:>9.1} {:>9.1}",
                name,
                format!("{:?}", modes[m]),
                med(&mut a.enq),
                med(&mut a.gpu),
                p10(&mut a.gpu),
                med(&mut a.e2e),
                p10(&mut a.e2e)
            );
        }
    }
    Ok(())
}
