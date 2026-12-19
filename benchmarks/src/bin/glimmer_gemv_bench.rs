//! Muse Glimmer 1.5 dense NVFP4 projections at the model's shapes: the
//! tensor-core W4A16 kernels (`glm_w4_*`), SIMT FMA comparators (`glm_fma_*`),
//! and staged f16 dequant + cuBLAS, for 1..32 activation rows. Synthetic
//! random weights, rotated through enough copies to defeat the L2; launches
//! are captured in a CUDA graph.
//!
//! ```text
//! cargo build --release --features benchmarks --bin glimmer_gemv_bench
//! gpu-run -m "glimmer gemv" -M 6 -- ./target/release/glimmer_gemv_bench --pdl --rows 1,2,4,8,16
//! ```

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use clap::Parser;
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, IntoResult, Stream, f4e2m1fnx2, f8e4m3fn, sys as cu_sys};
use cutile::tensor::{Reshape, Tensor};
use grout::glimmer::simt_gemv::{self as sg, Kind, Out, W4, launch_raw};
use grout::nemotron_decision::dequant::{E2M1, e4m3_to_f32, nvfp4_to_f16};

#[path = "../../../src/cublas.rs"]
#[allow(dead_code)]
mod cublas;

#[derive(Parser, Debug)]
struct Args {
    /// `name:M:K` shapes.
    #[arg(long, value_delimiter = ',', default_value = "qkvg:8704:6656,o:6656:4096,gate_up:39936:6656,down:6656:19968,lm_head:202048:6656")]
    shapes: Vec<String>,
    #[arg(long, value_delimiter = ',', default_value = "1")]
    rows: Vec<usize>,
    /// `kernel:warps_per_cta` (max rows from the `_nN_` / `_mN` in the name).
    #[arg(long, value_delimiter = ',')]
    kernels: Vec<String>,
    #[arg(long, default_value_t = 24)]
    iters: usize,
    #[arg(long, default_value_t = 1024)]
    l2_flush_mb: usize,
    #[arg(long)]
    pdl: bool,
    /// Instead: time the weight-bound part of a step (52 layers of qkvg, o,
    /// glue, SwiGLU, down, glue, then the softcapped lm_head; no attention)
    /// through `project` / `glue`, for each of `--rows` (at most 16).
    #[arg(long)]
    chain: bool,
    /// `--chain`: which launches use PDL, of `attn` (qkvg), `o`, `glue`, `up`,
    /// `down`, `head` (default with `--pdl`: all). Repeat for several runs.
    #[arg(long)]
    chain_pdl: Vec<String>,
    /// `--chain`: leave the glue out.
    #[arg(long)]
    no_glue: bool,
    /// Also time the engine's own kernel for each shape and row count, with its
    /// epilogue (`gate_up`: SwiGLU, `lm_head`: softcap; correctness is checked
    /// by `tests/glimmer_simt_gemv.rs`, not here).
    #[arg(long)]
    engine: bool,
    /// Also time staged dequant + cuBLAS.
    #[arg(long)]
    staged: bool,
}

type T<E> = Arc<Tensor<E>>;

fn e<E: std::fmt::Debug>(e: E) -> anyhow::Error {
    anyhow!("{e:?}")
}

fn dptr<E: cutile::DType>(t: &Tensor<E>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn upload<E: cutile::DType + Send + Sync + Clone + 'static>(s: &Arc<Stream>, v: Vec<E>, shape: &[usize]) -> Result<T<E>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(e)?))
}

fn rng(seed: u64, n: usize) -> impl Iterator<Item = u32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n).map(move |_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 32) as u32
    })
}

fn time_graph(s: &Arc<Stream>, iters: usize, record: impl Fn(&ExecutionContext, usize) -> Result<()>) -> Result<f64> {
    let ctx = ExecutionContext::new(s.clone());
    record(&ctx, 0)?;
    s.synchronize().map_err(e)?;
    drop(ctx);
    let ctx = ExecutionContext::new(s.clone());
    unsafe { s.begin_capture(cu_sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED).map_err(e)? };
    for i in 0..iters {
        record(&ctx, i)?;
    }
    let graph = unsafe { s.end_capture() }.map_err(e)?;
    let mut exec = std::mem::MaybeUninit::<cu_sys::CUgraphExec>::uninit();
    unsafe { cu_sys::cuGraphInstantiateWithFlags(exec.as_mut_ptr(), graph, 0).result() }.map_err(e)?;
    let exec = unsafe { exec.assume_init() };
    let launch = || -> Result<()> {
        unsafe { cu_sys::cuGraphLaunch(exec, s.cu_stream()).result() }.map_err(e)?;
        s.synchronize().map_err(e)
    };
    for _ in 0..3 {
        launch()?;
    }
    let mut best = f64::MAX;
    for _ in 0..3 {
        let reps = 5;
        let t0 = Instant::now();
        for _ in 0..reps {
            launch()?;
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e6 / (reps * iters) as f64);
    }
    unsafe {
        let _ = cu_sys::cuGraphExecDestroy(exec);
        let _ = cu_sys::cuGraphDestroy(graph);
    }
    Ok(best)
}

/// (max activation rows, weight rows per warp group, warps per group).
fn geometry(name: &str) -> Result<(usize, usize, usize)> {
    let num = |p: char, s: &str| -> Result<usize> {
        s.split('_')
            .find_map(|t| t.strip_prefix(p).and_then(|v| v.parse().ok()))
            .ok_or_else(|| anyhow!("no {p}N field in {name}"))
    };
    Ok(if let Some(v) = name.strip_prefix("glm_w4_plain_") {
        (8 * num('n', v)?, 16 * num('r', v).unwrap_or(1), num('w', v)?)
    } else if let Some(v) = name.strip_prefix("glm_fma_rows_") {
        (num('m', v)?, 2, 1)
    } else if let Some(v) = name.strip_prefix("glm_fma_") {
        (1, 32 / num('l', v)? * num('r', v)?, 1)
    } else {
        bail!("unknown kernel {name}")
    })
}

/// Host reference of weight row `r` against activation row `x` (f64).
fn host_row(codes: &[u8], scales: &[u8], g2: f32, x: &[f16]) -> f64 {
    let mut y = 0.0f64;
    for (j, v) in x.iter().enumerate() {
        let b = codes[j / 2];
        let c = E2M1[(if j % 2 == 0 { b & 0xf } else { b >> 4 }) as usize];
        y += c as f64 * e4m3_to_f32(scales[j / 16]) as f64 * v.to_f64();
    }
    y * g2 as f64
}

fn main() -> Result<()> {
    let args = Args::parse();
    let s = Context::new(0).map_err(e)?.new_stream().map_err(e)?;
    let pool_n = 64usize << 20;
    let wh: Vec<u8> = rng(1, pool_n / 4).flat_map(|v| v.to_le_bytes()).collect();
    let sh: Vec<u8> = rng(2, pool_n / 4).map(|v| 0x28 + (v % 0x48) as u8).collect();
    let wpool = upload(&s, wh.clone(), &[pool_n])?;
    // Positive normal e4m3 scales.
    let spool = upload(&s, sh.clone(), &[pool_n / 4])?;
    let fill = |dst: u64, n: usize, pool: &Tensor<u8>, plen: usize| -> Result<()> {
        let mut o = 0;
        while o < n {
            let c = plen.min(n - o);
            unsafe { cu_sys::cuMemcpyDtoD_v2(dst + o as u64, dptr(pool), c).result() }.map_err(e)?;
            o += c;
        }
        Ok(())
    };
    let g2 = 1.0f32 / 2688.0;
    let alloc_w = |m: usize, k: usize| -> Result<(T<f4e2m1fnx2>, T<f8e4m3fn>)> {
        let w = api::zeros::<u8>(&[m, k / 2]).sync_on(&s)?;
        let sc = api::zeros::<u8>(&[m, k / 16]).sync_on(&s)?;
        fill(dptr(&w), m * k / 2, &wpool, pool_n)?;
        fill(dptr(&sc), m * k / 16, &spool, pool_n / 4)?;
        Ok((
            Arc::new(w).reinterpret::<f4e2m1fnx2>(&[m, k / 2]).map_err(e)?,
            Arc::new(sc).reinterpret::<f8e4m3fn>(&[m, k / 16]).map_err(e)?,
        ))
    };
    if args.chain {
        // Eight distinct layers (2.2 GB) in rotation.
        const L: usize = 8;
        let shapes = [(8704usize, 6656usize), (6656, 4096), (39936, 6656), (6656, 19968)];
        let layers: Vec<Vec<_>> =
            (0..L).map(|_| shapes.iter().map(|&(m, k)| alloc_w(m, k)).collect::<Result<_>>()).collect::<Result<_>>()?;
        let head = alloc_w(202048, 6656)?;
        let norm = upload(&s, vec![1.0f32; 6656], &[6656])?;
        sg::preload()?;
        for &nr in &args.rows {
            let h = api::ones::<f32>(&[nr, 6656]).sync_on(&s)?;
            let u = api::ones::<f16>(&[nr, 6656]).sync_on(&s)?;
            let q = api::zeros::<f32>(&[nr, 8704]).sync_on(&s)?;
            let a = api::ones::<f16>(&[nr, 4096]).sync_on(&s)?;
            let y = api::zeros::<f32>(&[nr, 6656]).sync_on(&s)?;
            let act = api::zeros::<f16>(&[nr, 19968]).sync_on(&s)?;
            let logits = api::zeros::<f32>(&[nr, 202048]).sync_on(&s)?;
            let all = "attn,o,glue,up,down,head".to_string();
            let mut sets = args.chain_pdl.clone();
            if sets.is_empty() {
                sets.push(if args.pdl { all } else { String::new() });
            }
            for set in &sets {
                let on = |n: &str| set.split(',').any(|v| v == n);
                let glue = |ctx: &ExecutionContext| -> Result<()> {
                    if args.no_glue {
                        return Ok(());
                    }
                    sg::glue(ctx, &h, &u, Some((&y, &norm, 1e-8)), &norm, 1e-5, nr, on("glue"))
                };
                let us = time_graph(&s, 1, |ctx, _| {
                    for l in 0..52 {
                        let w: Vec<W4> = layers[l % L].iter().map(|(c, sc)| W4 { codes: c, scales: sc, g2 }).collect();
                        sg::project(ctx, w[0], &u, nr, Out::Plain(&q), on("attn"))?;
                        sg::project(ctx, w[1], &a, nr, Out::Plain(&y), on("o"))?;
                        glue(ctx)?;
                        sg::project(ctx, w[2], &u, nr, Out::SwiGlu(&act), on("up"))?;
                        sg::project(ctx, w[3], &act, nr, Out::Plain(&y), on("down"))?;
                        glue(ctx)?;
                    }
                    let hw = W4 { codes: &head.0, scales: &head.1, g2 };
                    sg::project(ctx, hw, &u, nr, Out::Logits { out: &logits, mult: 0.196_116_14, cap: 20.0 }, on("head"))
                })?;
                println!(
                    "chain nr {nr} glue {} pdl [{set}]: {:.3} ms per step ({:.1} steps/s)",
                    !args.no_glue, us / 1e3, 1e6 / us
                );
            }
        }
        return Ok(());
    }
    println!("| shape | M x K | rows | kernel | us | weight GB/s | max rel err |");
    println!("| --- | --- | --: | --- | --: | --: | --: |");
    for shape in &args.shapes {
        let p: Vec<&str> = shape.split(':').collect();
        let (name, m, k) = (p[0], p[1].parse::<usize>()?, p[2].parse::<usize>()?);
        let bytes = m * k / 2 + m * k / 16;
        let copies = (args.l2_flush_mb << 20).div_ceil(bytes).clamp(2, 32);
        let mut ws = Vec::new();
        for _ in 0..copies {
            ws.push(alloc_w(m, k)?);
        }
        let max_rows = *args.rows.iter().max().unwrap();
        let xh: Vec<f16> =
            rng(3, max_rows * k).map(|v| f16::from_f32((v >> 8) as f32 / (1 << 23) as f32 - 1.0)).collect();
        let x = upload(&s, xh.clone(), &[max_rows, k])?;
        let out = Arc::new(api::zeros::<f32>(&[max_rows, m]).sync_on(&s)?);
        // Reference for ~64 weight rows spread over the matrix, every activation row.
        let rows: Vec<usize> = (0..64).map(|i| i * (m - 1) / 63).collect();
        let reference: Vec<f64> = (0..max_rows)
            .flat_map(|q| rows.iter().map(move |&r| (q, r)))
            .map(|(q, r)| {
                let c: Vec<u8> = (0..k / 2).map(|j| wh[(r * k / 2 + j) % pool_n]).collect();
                let sc: Vec<u8> = (0..k / 16).map(|j| sh[(r * k / 16 + j) % (pool_n / 4)]).collect();
                host_row(&c, &sc, g2, &xh[q * k..(q + 1) * k])
            })
            .collect();
        let clear = || {
            unsafe { cu_sys::cuMemsetD8_v2(dptr(&out), 0xff, max_rows * m * 4).result() }.map_err(e)?;
            unsafe { cu_sys::cuCtxSynchronize().result() }.map_err(e)
        };
        // max |got - ref| / max |ref|; NaN (an unwritten output) reports as inf.
        let check = |nr: usize| -> Result<f64> {
            let mut got = vec![0.0f32; nr * m];
            unsafe { cu_sys::cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), dptr(&out), nr * m * 4).result() }.map_err(e)?;
            if got.iter().any(|v| v.is_nan()) {
                return Ok(f64::INFINITY);
            }
            let top = reference.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            let n = rows.len();
            Ok((0..nr * n).map(|i| (got[i / n * m + rows[i % n]] as f64 - reference[i]).abs()).fold(0.0, f64::max) / top)
        };
        for &nr in &args.rows {
            for kw in &args.kernels {
                let (kern, warps) = kw.split_once(':').unwrap_or((kw, "1"));
                let warps: usize = warps.parse()?;
                let (mr, rows, per) = geometry(kern)?;
                if nr > mr || warps % per != 0 || (kern.contains("fma") && k % 512 != 0) {
                    continue;
                }
                let ctas = m.div_ceil(rows * warps / per);
                clear()?;
                let us = time_graph(&s, args.iters, |ctx, i| unsafe {
                    let (w, sc) = &ws[i % copies];
                    launch_raw(ctx, kern, dptr(&out), dptr(&x), dptr(w), dptr(sc), g2, m, k, nr, (0.196, 20.0), ctas, warps, args.pdl)
                })?;
                println!("| {name} | {m} x {k} | {nr} | {kern} w/cta {warps} | {us:.2} | {:.0} | {:.1e} |", bytes as f64 / us / 1e3, check(nr)?);
            }
            if args.engine && nr <= sg::MAX_ROWS {
                let kind = match name {
                    "gate_up" => Kind::SwiGlu,
                    "lm_head" => Kind::Logits,
                    _ => Kind::Plain,
                };
                let g = sg::geometry(kind, k, nr);
                let kern = g.name(kind);
                let us = time_graph(&s, args.iters, |ctx, i| unsafe {
                    let (w, sc) = &ws[i % copies];
                    launch_raw(ctx, &kern, dptr(&out), dptr(&x), dptr(w), dptr(sc), g2, m, k, nr, (0.196, 20.0), g.ctas(m), g.warps, args.pdl)
                })?;
                let gbs = bytes as f64 / us / 1e3;
                println!("| {name} | {m} x {k} | {nr} | engine {kern} w/cta {} | {us:.2} | {gbs:.0} ({:.0}% of 1792) | - |", g.warps, gbs / 17.92);
            }
            if args.staged && m * k * 2 < (1 << 30) {
                let stage = api::zeros::<f16>(&[m, k]).sync_on(&s)?;
                clear()?;
                let us = time_graph(&s, args.iters, |ctx, i| {
                    let (w, sc) = &ws[i % copies];
                    nvfp4_to_f16(ctx, &stage, w, sc, g2)?;
                    unsafe { cublas::gemm_f16_f32out_raw(ctx, dptr(&stage), dptr(&x), dptr(&out), m, nr, k) }
                })?;
                println!("| {name} | {m} x {k} | {nr} | staged dequant + cuBLAS | {us:.2} | {:.0} | {:.1e} |", bytes as f64 / us / 1e3, check(nr)?);
            }
        }
    }
    Ok(())
}
