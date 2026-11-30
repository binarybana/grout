//! Decode GEMV microbenchmark for Inkling-2-Mini's dense projections:
//! the Q8_0 `gemv_q8` kernel (several tilings) against cuBLAS on the f16
//! weights, at the model's shapes. Launches are captured into a CUDA graph
//! so host launch overhead does not hide kernel time.
//!
//! ```text
//! cargo build --release --features benchmarks --bin inkling_gemv_bench
//! flock /tmp/gpu.lock ./target/release/inkling_gemv_bench --configs 8:256:0,16:256:2
//! ```

use anyhow::{Result, anyhow, bail};
use clap::Parser;
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, IntoResult, Stream, memcpy_dtoh_async, sys as cu_sys};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use cutile::cuda_core::{f4e2m1fnx2, f8e4m3fn, f8e8m0fnu};
use grout::inkling::kernels::{gemv_q8, moe_down_mxfp8, moe_down_nvfp4, moe_up_mxfp8, moe_up_nvfp4};
use grout::inkling::simt_gemv::{self, ExpertPtrs, Q8Kernel};
use grout::inkling::weights::quantize_q8_0;
use std::sync::Arc;
use std::time::Instant;

#[path = "../../../src/cublas.rs"]
#[allow(dead_code)]
mod cublas;

#[derive(Parser, Debug)]
struct Args {
    /// `name:M:K` shapes (default: the model's decode projections).
    #[arg(long, value_delimiter = ',')]
    shapes: Vec<String>,
    /// `BR:BK:LATENCY` gemv_q8 tilings (LATENCY 0 = no pipelining hint).
    #[arg(long, value_delimiter = ',', default_value = "8:256:2,16:256:2,32:256:2,16:256:4,16:128:4")]
    configs: Vec<String>,
    /// Launches per captured graph.
    #[arg(long, default_value_t = 100)]
    iters: usize,
    /// Benchmark the NVFP4 MoE GEMVs (decode: 8 assignments) instead, with
    /// `--configs` as `BR:BK:LATENCY` for both gate_up and down.
    #[arg(long)]
    moe: bool,
    /// Total size of rotated weight copies, to defeat the 96 MB L2.
    #[arg(long, default_value_t = 512)]
    l2_flush_mb: usize,
    /// Warps per CTA to try for the SIMT GEMVs (empty: skip them).
    #[arg(long, value_delimiter = ',', default_value = "1,2,4,8")]
    simt_warps: Vec<u32>,
    /// Launch the SIMT kernels with programmatic dependent launch.
    #[arg(long)]
    pdl: bool,
    /// Skip the tile kernels.
    #[arg(long)]
    no_tile: bool,
    /// Verify rows (> 1: the multi-row `gemm_q8_rows` tile kernel against
    /// the multi-row SIMT kernels of `simt_verify`).
    #[arg(long, default_value_t = 1)]
    rows: usize,
    /// `--rows`: skip the SIMT FMA multi-row kernels.
    #[arg(long)]
    no_fma: bool,
}

type T<E> = Arc<Tensor<E>>;

fn dptr<E: cutile::DType>(t: &Tensor<E>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn upload<E: cutile::DType + Send + Sync + Clone + 'static>(
    s: &Arc<Stream>,
    v: Vec<E>,
    shape: &[usize],
) -> Result<T<E>> {
    use cutile::tensor::Reshape;
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
}

fn zeros<E: cutile::DType + Send + Sync + Clone + 'static + Default>(
    s: &Arc<Stream>,
    shape: &[usize],
) -> Result<T<E>> {
    upload(s, vec![E::default(); shape.iter().product()], shape)
}

fn lcg(seed: u32, n: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn download<E: cutile::DType + Default + Clone>(s: &Arc<Stream>, t: &Tensor<E>, n: usize) -> Result<Vec<E>> {
    let mut v = vec![E::default(); n];
    unsafe { memcpy_dtoh_async(v.as_mut_ptr(), dptr(t), n, s) }.map_err(|e| anyhow!("{e:?}"))?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    Ok(v)
}

/// Captures `record` into a graph, replays it, and returns µs per launch.
fn time_graph(
    s: &Arc<Stream>,
    iters: usize,
    record: impl Fn(&ExecutionContext, usize) -> Result<()>,
) -> Result<f64> {
    // Warm up (JIT) eagerly first.
    let ctx = ExecutionContext::new(s.clone());
    record(&ctx, 0)?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    drop(ctx);
    let ctx = ExecutionContext::new(s.clone());
    unsafe {
        s.begin_capture(cu_sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(|e| anyhow!("{e:?}"))?;
    }
    for i in 0..iters {
        record(&ctx, i)?;
    }
    let graph = unsafe { s.end_capture() }.map_err(|e| anyhow!("{e:?}"))?;
    let mut exec = std::mem::MaybeUninit::<cu_sys::CUgraphExec>::uninit();
    unsafe { cu_sys::cuGraphInstantiateWithFlags(exec.as_mut_ptr(), graph, 0).result() }
        .map_err(|e| anyhow!("{e:?}"))?;
    let exec = unsafe { exec.assume_init() };
    let launch = || -> Result<()> {
        unsafe { cu_sys::cuGraphLaunch(exec, s.cu_stream()).result() }.map_err(|e| anyhow!("{e:?}"))?;
        s.synchronize().map_err(|e| anyhow!("{e:?}"))
    };
    launch()?;
    let reps = 5;
    let t0 = Instant::now();
    for _ in 0..reps {
        launch()?;
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / (reps * iters) as f64;
    unsafe {
        let _ = cu_sys::cuGraphExecDestroy(exec);
        let _ = cu_sys::cuGraphDestroy(graph);
    }
    drop(ctx);
    Ok(us)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let shapes: Vec<(String, usize, usize)> = if args.shapes.is_empty() {
        vec![
            ("q_side".into(), 6552, 2304),
            ("kv_side".into(), 1056, 2304),
            ("o_proj".into(), 2304, 3072),
            ("router".into(), 128, 2304),
            ("lm_head".into(), 200058, 2304),
        ]
    } else {
        args.shapes
            .iter()
            .map(|s| {
                let p: Vec<&str> = s.split(':').collect();
                if p.len() != 3 {
                    bail!("shape `{s}` is not name:M:K");
                }
                Ok((p[0].to_string(), p[1].parse()?, p[2].parse()?))
            })
            .collect::<Result<_>>()?
    };
    let configs: Vec<(usize, usize, usize)> = args
        .configs
        .iter()
        .map(|c| {
            let p: Vec<usize> = c.split(':').map(|v| v.parse()).collect::<Result<_, _>>()?;
            if p.len() != 3 {
                bail!("config `{c}` is not BR:BK:LATENCY");
            }
            Ok((p[0], p[1], p[2]))
        })
        .collect::<Result<_>>()?;

    let s = Context::new(0).map_err(|e| anyhow!("{e:?}"))?.new_stream().map_err(|e| anyhow!("{e:?}"))?;
    if args.moe {
        return moe_bench(&s, &args, &configs, args.iters);
    }
    if args.rows > 1 {
        return rows_bench(&s, &args, &shapes);
    }
    println!("| shape | M x K | kernel | us | GB/s | max rel err |");
    println!("| --- | --- | --- | --: | --: | --: |");
    for (name, m, k) in &shapes {
        let (m, k) = (*m, *k);
        let wf: Vec<f16> = lcg(1, m * k).into_iter().map(|v| f16::from_f32(v * 0.05)).collect();
        let xf: Vec<f16> = lcg(2, k).into_iter().map(|v| f16::from_f32(v)).collect();
        // Rotate through enough weight copies that they cannot stay in L2.
        let copies = (args.l2_flush_mb * (1 << 20)).div_ceil(m * k * 2).max(1);
        let wf32: Vec<f32> = wf.iter().map(|v| v.to_f32()).collect();
        let (qh, sh) = quantize_q8_0(&wf32, k);
        let mut w16s = Vec::new();
        let mut qs = Vec::new();
        let mut scs = Vec::new();
        for _ in 0..copies {
            w16s.push(upload(&s, wf.clone(), &[m, k])?);
            qs.push(upload(&s, qh.clone(), &[m, k])?);
            scs.push(upload(&s, sh.clone(), &[m, k / 32])?);
        }
        let (q, sc) = (qs[0].clone(), scs[0].clone());
        let x = upload(&s, xf.clone(), &[1, k])?;
        let out = zeros::<f32>(&s, &[1, m])?;

        // Host reference from the dequantized Q8_0 weights.
        let reference: Vec<f32> = (0..m)
            .map(|r| {
                (0..k)
                    .map(|c| qh[r * k + c] as f32 * sh[r * k / 32 + c / 32].to_f32() * xf[c].to_f32())
                    .sum()
            })
            .collect();
        let rel = |got: &[f32]| -> f32 {
            let scale = reference.iter().map(|v| v.abs()).fold(0.0, f32::max).max(1e-6);
            got.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / scale
        };

        let f16_bytes = (m * k * 2) as f64;
        let q8_bytes = (m * k + m * k / 32 * 2) as f64;
        let us = time_graph(&s, args.iters, |ctx, i| unsafe {
            cublas::gemm_f16_f32out_raw(ctx, dptr(&w16s[i % copies]), dptr(&x), dptr(&out), m, 1, k)
        })?;
        let got: Vec<f32> = download(&s, &out, m)?;
        println!(
            "| {name} | {m} x {k} | cuBLAS f16 | {us:.2} | {:.0} | {:.1e} |",
            f16_bytes / us / 1e3,
            rel(&got)
        );
        for &(br, bk, lat) in configs.iter().filter(|_| !args.no_tile) {
            if k % bk != 0 || bk % 32 != 0 {
                continue;
            }
            let gens = vec![br.to_string(), bk.to_string(), (bk / 32).to_string(), lat.to_string()];
            let _ = (&q, &sc);
            let grid = (m.div_ceil(br) as u32, 1, 1);
            let res = time_graph(&s, args.iters, |ctx, i| {
                let (q, sc) = (&qs[i % copies], &scs[i % copies]);
                unsafe {
                    let l = gemv_q8(&*out, &*x, &**q, &**sc, 0i32, 0i32, (k / bk) as i32)
                        .generics(gens.clone())
                        .grid(grid);
                    let l = if args.pdl { l.programmatic_dependent_launch() } else { l };
                    l.execute(ctx)
                }
                .map_err(|e| anyhow!("gemv_q8: {e:?}"))?;
                Ok(())
            });
            match res {
                Ok(us) => {
                    let got: Vec<f32> = download(&s, &out, m)?;
                    println!(
                        "| {name} | {m} x {k} | q8 {br}x{bk} lat{lat} | {us:.2} | {:.0} | {:.1e} |",
                        q8_bytes / us / 1e3,
                        rel(&got)
                    );
                }
                Err(e) => println!("| {name} | {m} x {k} | q8 {br}x{bk} lat{lat} | failed: {e} | | |"),
            }
        }
        for kern in Q8Kernel::ALL {
            if k % (16 * kern.lanes_per_row() as usize) != 0 {
                continue;
            }
            for &warps in &args.simt_warps {
                let us = time_graph(&s, args.iters, |ctx, i| unsafe {
                    simt_gemv::gemv_q8(
                        ctx, kern, dptr(&out), dptr(&x), dptr(&qs[i % copies]), dptr(&scs[i % copies]),
                        m, k, 0, 0, warps, args.pdl,
                    )
                })?;
                let got: Vec<f32> = download(&s, &out, m)?;
                println!(
                    "| {name} | {m} x {k} | simt {} w{warps} | {us:.2} | {:.0} | {:.1e} |",
                    kern.name(),
                    q8_bytes / us / 1e3,
                    rel(&got)
                );
            }
        }
    }
    Ok(())
}

/// NVFP4 expert GEMVs at decode shape: 8 assignments of one token, routed to
/// a different random expert set on every launch (so weights come from DRAM).
fn moe_bench(s: &Arc<Stream>, args: &Args, configs: &[(usize, usize, usize)], iters: usize) -> Result<()> {
    const E: usize = 128;
    const H: usize = 2304;
    const I: usize = 1152;
    const TOPK: usize = 8;
    let bytes = |n: usize, seed: u32| -> Vec<u8> {
        lcg(seed, n).into_iter().map(|v| ((v + 1.0) * 127.5) as u8).collect()
    };
    let as_t = |t: T<u8>, shape: &[usize]| -> Result<T<f4e2m1fnx2>> {
        t.reinterpret::<f4e2m1fnx2>(shape).map_err(|e| anyhow!("{e:?}"))
    };
    let as_s = |t: T<u8>, shape: &[usize]| -> Result<T<f8e4m3fn>> {
        t.reinterpret::<f8e4m3fn>(shape).map_err(|e| anyhow!("{e:?}"))
    };
    let (up_rows, dn_rows) = (2 * I, H);
    let w13 = as_t(upload(s, bytes(E * up_rows * H / 2, 1), &[E * up_rows * H / 2])?, &[E * up_rows, H / 2])?;
    // e4m3 0x30..0x40 = 0.5..2: finite scales.
    let sc_bytes = |n: usize, seed: u32| -> Vec<u8> {
        lcg(seed, n).into_iter().map(|v| (0x38 as f32 + v * 8.0) as u8).collect()
    };
    let s13 = as_s(upload(s, sc_bytes(E * up_rows * H / 16, 7), &[E * up_rows * H / 16])?, &[E * up_rows, H / 16])?;
    let w2 = as_t(upload(s, bytes(E * dn_rows * I / 2, 2), &[E * dn_rows * I / 2])?, &[E * dn_rows, I / 2])?;
    let s2 = as_s(upload(s, sc_bytes(E * dn_rows * I / 16, 8), &[E * dn_rows * I / 16])?, &[E * dn_rows, I / 16])?;
    let g = upload(s, lcg(9, E).into_iter().map(|v| 0.01 + 0.005 * v).collect(), &[E])?;
    // MXFP8: e4m3 values (finite: no 0x7f / 0xff) and e8m0 scales near 2^-6.
    let w13m = upload(s, bytes(E * up_rows * H, 3).into_iter().map(|b| b & 0xf7).collect(), &[E * up_rows * H])?
        .reinterpret::<f8e4m3fn>(&[E * up_rows, H]).map_err(|e| anyhow!("{e:?}"))?;
    let s13m = upload(s, bytes(E * up_rows * H / 32, 4).into_iter().map(|b| 118 + b % 4).collect(), &[E * up_rows * H / 32])?
        .reinterpret::<f8e8m0fnu>(&[E * up_rows, H / 32]).map_err(|e| anyhow!("{e:?}"))?;
    let w2m = upload(s, bytes(E * dn_rows * I, 5).into_iter().map(|b| b & 0xf7).collect(), &[E * dn_rows * I])?
        .reinterpret::<f8e4m3fn>(&[E * dn_rows, I]).map_err(|e| anyhow!("{e:?}"))?;
    let s2m = upload(s, bytes(E * dn_rows * I / 32, 6).into_iter().map(|b| 118 + b % 4).collect(), &[E * dn_rows * I / 32])?
        .reinterpret::<f8e8m0fnu>(&[E * dn_rows, I / 32]).map_err(|e| anyhow!("{e:?}"))?;
    let x = upload(s, lcg(3, H).into_iter().map(f16::from_f32).collect(), &[1, H])?;
    let order = upload(s, (0..TOPK as i32).collect::<Vec<_>>(), &[TOPK])?;
    let idx_sets: Vec<T<i32>> = (0..16)
        .map(|j| upload(s, (0..TOPK).map(|i| ((j * 37 + i * 13) % E) as i32).collect(), &[TOPK]))
        .collect::<Result<_>>()?;
    let act = zeros::<f16>(s, &[TOPK, I])?;
    let eout = zeros::<f32>(s, &[TOPK, H])?;
    // MOE_SETS=1: the same experts every launch (they stay in L2).
    let nsets: usize = std::env::var("MOE_SETS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let up_bytes = (TOPK * up_rows * (H / 2 + H / 16)) as f64;
    let dn_bytes = (TOPK * dn_rows * (I / 2 + I / 16)) as f64;
    let up_bytes_m = (TOPK * up_rows * (H + H / 32)) as f64;
    let dn_bytes_m = (TOPK * dn_rows * (I + I / 32)) as f64;
    println!("| kernel | BR x BK lat | us | GB/s | max diff vs tile |");
    println!("| --- | --- | --: | --: | --: |");
    // Tile references (first config, expert set 0) for the SIMT comparison.
    let maxdiff = |a: &[f32], b: &[f32]| -> f32 {
        let scale = b.iter().map(|v| v.abs()).fold(0.0, f32::max).max(1e-20);
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) / scale
    };
    let h16 = |v: Vec<f16>| -> Vec<f32> { v.into_iter().map(|h| h.to_f32()).collect() };
    let mut ref_act: Vec<Vec<f32>> = Vec::new();
    let mut ref_out: Vec<Vec<f32>> = Vec::new();
    {
        let ctx = ExecutionContext::new(s.clone());
        let idx0 = &idx_sets[0];
        unsafe {
            moe_up_nvfp4(&*act, &*x, &*order, &**idx0, &*w13, &*s13, &*g, TOPK as i32, (up_rows / 64) as i32, (H / 256) as i32, 4.0, 25.0)
                .generics(vec!["64".into(), "32".into(), "256".into(), "128".into(), "16".into(), "2".into()])
                .grid((TOPK as u32, (up_rows / 64) as u32, 1))
                .execute(&ctx)
                .map_err(|e| anyhow!("{e:?}"))?;
        }
        ref_act.push(h16(download(s, &act, TOPK * I)?));
        unsafe {
            moe_down_nvfp4(&*eout, &*act, &*order, &**idx0, &*w2, &*s2, &*g, (dn_rows / 128) as i32, (I / 64) as i32)
                .generics(vec!["128".into(), "64".into(), "32".into(), "4".into(), "2".into()])
                .grid((TOPK as u32, (dn_rows / 128) as u32, 1))
                .execute(&ctx)
                .map_err(|e| anyhow!("{e:?}"))?;
        }
        ref_out.push(download(s, &eout, TOPK * H)?);
        unsafe {
            moe_up_mxfp8(&*act, &*x, &*order, &**idx0, &*w13m, &*s13m, TOPK as i32, (up_rows / 64) as i32, (H / 256) as i32, 4.0, 25.0)
                .generics(vec!["64".into(), "32".into(), "256".into(), "8".into(), "2".into()])
                .grid((TOPK as u32, (up_rows / 64) as u32, 1))
                .execute(&ctx)
                .map_err(|e| anyhow!("{e:?}"))?;
        }
        ref_act.push(h16(download(s, &act, TOPK * I)?));
        unsafe {
            moe_down_mxfp8(&*eout, &*act, &*order, &**idx0, &*w2m, &*s2m, (dn_rows / 128) as i32, (I / 64) as i32)
                .generics(vec!["128".into(), "64".into(), "2".into(), "2".into()])
                .grid((TOPK as u32, (dn_rows / 128) as u32, 1))
                .execute(&ctx)
                .map_err(|e| anyhow!("{e:?}"))?;
        }
        ref_out.push(download(s, &eout, TOPK * H)?);
        s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    }
    if !args.no_tile {
        let us = time_graph(s, iters, |ctx, i| unsafe {
            let l = moe_up_mxfp8(&*act, &*x, &*order, &*idx_sets[i % nsets], &*w13m, &*s13m, TOPK as i32, (up_rows / 64) as i32, (H / 256) as i32, 4.0, 25.0)
                .generics(vec!["64".into(), "32".into(), "256".into(), "8".into(), "2".into()])
                .grid((TOPK as u32, (up_rows / 64) as u32, 1));
            let l = if args.pdl { l.programmatic_dependent_launch() } else { l };
            l.execute(ctx).map(|_| ()).map_err(|e| anyhow!("{e:?}"))
        })?;
        println!("| moe_up_mxfp8 | 64 x 256 lat2 | {us:.2} | {:.0} | |", up_bytes_m / us / 1e3);
        let us = time_graph(s, iters, |ctx, i| unsafe {
            let l = moe_down_mxfp8(&*eout, &*act, &*order, &*idx_sets[i % nsets], &*w2m, &*s2m, (dn_rows / 128) as i32, (I / 64) as i32)
                .generics(vec!["128".into(), "64".into(), "2".into(), "2".into()])
                .grid((TOPK as u32, (dn_rows / 128) as u32, 1));
            let l = if args.pdl { l.programmatic_dependent_launch() } else { l };
            l.execute(ctx).map(|_| ()).map_err(|e| anyhow!("{e:?}"))
        })?;
        println!("| moe_down_mxfp8 | 128 x 64 lat2 | {us:.2} | {:.0} | |", dn_bytes_m / us / 1e3);
    }
    // SIMT: down reads the tile up's activations of the same format (the
    // last `act` written is MXFP8's, so NVFP4 down runs after re-running
    // the NVFP4 up check).
    for (fi, fmt) in ["nvfp4", "mxfp8"].into_iter().enumerate() {
        let ex = |i: usize| -> ExpertPtrs {
            let _ = i;
            if fi == 0 {
                ExpertPtrs::Nvfp4 { w: dptr(&w13), s: dptr(&s13), g: dptr(&g) }
            } else {
                ExpertPtrs::Mxfp8 { w: dptr(&w13m), s: dptr(&s13m) }
            }
        };
        let exd = if fi == 0 {
            ExpertPtrs::Nvfp4 { w: dptr(&w2), s: dptr(&s2), g: dptr(&g) }
        } else {
            ExpertPtrs::Mxfp8 { w: dptr(&w2m), s: dptr(&s2m) }
        };
        let (ub, db) = if fi == 0 { (up_bytes, dn_bytes) } else { (up_bytes_m, dn_bytes_m) };
        for &warps in &args.simt_warps {
            let up = |ctx: &ExecutionContext, i: usize| unsafe {
                simt_gemv::moe_up(
                    ctx, ex(i), dptr(&act), dptr(&x), dptr(&idx_sets[i % nsets]),
                    TOPK, TOPK, up_rows, H, 4.0, 25.0, warps, args.pdl,
                )
            };
            let us = time_graph(s, iters, up);
            let us = match us { Ok(v) => v, Err(e) => { println!("| simt up {fmt} w{warps} | failed: {e} |"); continue; } };
            // Check on expert set 0.
            {
                let ctx = ExecutionContext::new(s.clone());
                up(&ctx, 0)?;
                s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            }
            let got = h16(download(s, &act, TOPK * I)?);
            println!("| simt moe_up_{fmt} | w{warps} | {us:.2} | {:.0} | {:.1e} |", ub / us / 1e3, maxdiff(&got, &ref_act[fi]));
            let down = |ctx: &ExecutionContext, i: usize| unsafe {
                simt_gemv::moe_down(
                    ctx, exd, dptr(&eout), dptr(&act), dptr(&idx_sets[i % nsets]),
                    TOPK, dn_rows, I, warps, args.pdl,
                )
            };
            let us = match time_graph(s, iters, down) { Ok(v) => v, Err(e) => { println!("| simt down {fmt} w{warps} | failed: {e} |"); continue; } };
            // Down from this format's SIMT up activations vs the tile chain:
            // compare against the tile down on the same activations instead.
            {
                let ctx = ExecutionContext::new(s.clone());
                up(&ctx, 0)?;
                down(&ctx, 0)?;
                s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            }
            let got = download(s, &eout, TOPK * H)?;
            println!("| simt moe_down_{fmt} | w{warps} | {us:.2} | {:.0} | {:.1e} |", db / us / 1e3, maxdiff(&got, &ref_out[fi]));
        }
    }
    for &(br, bk, lat) in configs.iter().filter(|_| !args.no_tile) {
        if up_rows % br == 0 && H % bk == 0 {
            let gens = vec![
                br.to_string(),
                (br / 2).to_string(),
                bk.to_string(),
                (bk / 2).to_string(),
                (bk / 16).to_string(),
                lat.to_string(),
            ];
            let us = time_graph(s, iters, |ctx, i| {
                unsafe {
                    let l = moe_up_nvfp4(
                        &*act, &*x, &*order, &*idx_sets[i % nsets], &*w13, &*s13, &*g, TOPK as i32,
                        (up_rows / br) as i32, (H / bk) as i32, 4.0, 25.0,
                    )
                    .generics(gens.clone())
                    .grid((TOPK as u32, (up_rows / br) as u32, 1));
                    let l = if args.pdl { l.programmatic_dependent_launch() } else { l };
                    l.execute(ctx)
                }
                .map_err(|e| anyhow!("moe_up_nvfp4: {e:?}"))?;
                Ok(())
            })?;
            println!("| moe_up_nvfp4 | {br} x {bk} lat{lat} | {us:.2} | {:.0} |", up_bytes / us / 1e3);
        }
        if dn_rows % br == 0 && I % bk == 0 {
            let gens = vec![
                br.to_string(),
                bk.to_string(),
                (bk / 2).to_string(),
                (bk / 16).to_string(),
                lat.to_string(),
            ];
            let us = time_graph(s, iters, |ctx, i| {
                unsafe {
                    let l = moe_down_nvfp4(
                        &*eout, &*act, &*order, &*idx_sets[i % nsets], &*w2, &*s2, &*g,
                        (dn_rows / br) as i32, (I / bk) as i32,
                    )
                    .generics(gens.clone())
                    .grid((TOPK as u32, (dn_rows / br) as u32, 1));
                    let l = if args.pdl { l.programmatic_dependent_launch() } else { l };
                    l.execute(ctx)
                }
                .map_err(|e| anyhow!("moe_down_nvfp4: {e:?}"))?;
                Ok(())
            })?;
            println!("| moe_down_nvfp4 | {br} x {bk} lat{lat} | {us:.2} | {:.0} |", dn_bytes / us / 1e3);
        }
    }
    Ok(())
}

/// Multi-row (verify) Q8_0 projections: the tile `gemm_q8_rows` (8- or
/// 16-row tiles, as the engine runs it) against the SIMT multi-row kernels.
fn rows_bench(s: &Arc<Stream>, args: &Args, shapes: &[(String, usize, usize)]) -> Result<()> {
    use grout::inkling::kernels::gemm_q8_rows;
    use grout::inkling::simt_verify::{self, Q8Mma, Q8Rows};
    let nr = args.rows;
    println!("| shape | M x K | rows | kernel | us | GB/s | max rel err |");
    println!("| --- | --- | --: | --- | --: | --: | --: |");
    for (name, m, k) in shapes {
        let (m, k) = (*m, *k);
        let wf: Vec<f32> = lcg(1, m * k).into_iter().map(|v| v * 0.05).collect();
        let xf: Vec<f16> = lcg(2, 16 * k).into_iter().map(f16::from_f32).collect();
        let (qh, sh) = quantize_q8_0(&wf, k);
        drop(wf);
        let copies = (args.l2_flush_mb * (1 << 20)).div_ceil(m * k).max(1);
        let mut qs = Vec::new();
        let mut scs = Vec::new();
        for _ in 0..copies {
            qs.push(upload(s, qh.clone(), &[m, k])?);
            scs.push(upload(s, sh.clone(), &[m, k / 32])?);
        }
        let x = upload(s, xf.clone(), &[16, k])?;
        let out = zeros::<f32>(s, &[16, m])?;
        let check_rows = if m > 50000 { 2048 } else { m };
        let reference: Vec<f32> = (0..nr)
            .flat_map(|j| {
                let (qh, sh, xf) = (&qh, &sh, &xf);
                (0..check_rows).map(move |r| {
                    (0..k).map(|c| qh[r * k + c] as f32 * sh[r * k / 32 + c / 32].to_f32() * xf[j * k + c].to_f32()).sum()
                })
            })
            .collect();
        let rel = |got: &[f32]| -> f32 {
            let scale = reference.iter().map(|v| v.abs()).fold(0.0, f32::max).max(1e-6);
            let mut e = 0.0f32;
            for j in 0..nr {
                for r in 0..check_rows {
                    e = e.max((got[j * m + r] - reference[j * check_rows + r]).abs());
                }
            }
            e / scale
        };
        let q8_bytes = (m * k + m * k / 32 * 2) as f64;
        if !args.no_tile {
            let tile_nr = if nr <= 8 { 8 } else { 16 };
            let gens = vec!["64".to_string(), "256".to_string(), "8".to_string(), tile_nr.to_string()];
            let us = time_graph(s, args.iters, |ctx, i| {
                unsafe {
                    let l = gemm_q8_rows(&*out, &*x, &*qs[i % copies], &*scs[i % copies], 0i32, 0i32, (k / 256) as i32)
                        .generics(gens.clone())
                        .grid((m.div_ceil(64) as u32, 1, 1));
                    let l = if args.pdl { l.programmatic_dependent_launch() } else { l };
                    l.execute(ctx)
                }
                .map_err(|e| anyhow!("gemm_q8_rows: {e:?}"))?;
                Ok(())
            })?;
            let got: Vec<f32> = download(s, &out, 16 * m)?;
            println!("| {name} | {m} x {k} | {nr} | tile gemm_q8_rows nr{tile_nr} | {us:.2} | {:.0} | {:.1e} |", q8_bytes / us / 1e3, rel(&got));
        }
        for kern in Q8Mma::ALL {
            if (k / 32) % kern.w as usize != 0 || 8 * (kern.nt as usize) < nr {
                continue;
            }
            let us = time_graph(s, args.iters, |ctx, i| unsafe {
                simt_verify::gemm_q8_mma(
                    ctx, kern, dptr(&out), dptr(&x), dptr(&qs[i % copies]), dptr(&scs[i % copies]),
                    m, k, nr, 0, 0, args.pdl,
                )
            })?;
            let got: Vec<f32> = download(s, &out, 16 * m)?;
            println!("| {name} | {m} x {k} | {nr} | mma {} | {us:.2} | {:.0} | {:.1e} |", kern.name(), q8_bytes / us / 1e3, rel(&got));
        }
        for kern in Q8Rows::ALL.into_iter().filter(|_| !args.no_fma) {
            if k % (16 * kern.lpr as usize) != 0 || (kern.mr as usize) < nr {
                continue;
            }
            for &warps in &args.simt_warps {
                let us = time_graph(s, args.iters, |ctx, i| unsafe {
                    simt_verify::gemm_q8_rows(
                        ctx, kern, dptr(&out), dptr(&x), dptr(&qs[i % copies]), dptr(&scs[i % copies]),
                        m, k, nr, 0, 0, warps, args.pdl,
                    )
                })?;
                let got: Vec<f32> = download(s, &out, 16 * m)?;
                println!(
                    "| {name} | {m} x {k} | {nr} | simt {} w{warps} | {us:.2} | {:.0} | {:.1e} |",
                    kern.name(),
                    q8_bytes / us / 1e3,
                    rel(&got)
                );
            }
        }
    }
    Ok(())
}
