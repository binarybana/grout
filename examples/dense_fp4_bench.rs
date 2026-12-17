//! Microbenchmark of `grout::dense_fp4` (PLAN_NEMOTRON_DECISION §3 P4) at the
//! Nemotron-Decision linear shapes: NVFP4 W4A4 and FP8 W8A8 (MXFP8 MMA, unit
//! scales) native GEMMs vs cuBLAS f16 x f16 -> f32 (`gemm_f16_f32out`), plus
//! the activation quantizers. Rows above `--chunk` run as consecutive
//! `--chunk`-row GEMMs (as the engine's chunked projections do).
//!
//! ```text
//! cargo build --release --example dense_fp4_bench
//! gpu-run -m "dense fp4 bench" -M 8 -- ./target/release/examples/dense_fp4_bench --rows 1024,8192,65536
//! # tile sweep (bm,bn,bk,lat;...):
//! gpu-run -m "dense fp4 bench" -M 8 -- ./target/release/examples/dense_fp4_bench --rows 8192 --tiles "128,128,128,2;128,256,128,2"
//! ```

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::{Reshape, Tensor};
use grout::dense_fp4::{self, Fp8Weight, Nvfp4Weight, Tiles};
use std::sync::Arc;
use std::time::Instant;

fn up<T: cutile::DType>(s: &Arc<Stream>, v: Vec<T>, shape: &[usize]) -> Result<Arc<Tensor<T>>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
}

fn as_t<T: cutile::DType>(s: &Arc<Stream>, base: &Tensor<u8>, rows: usize, cols: usize) -> Tensor<T> {
    unsafe {
        Tensor::borrow_raw_parts(
            base.device_pointer().cu_deviceptr(),
            s.context().clone(),
            vec![rows as i32, cols as i32],
            vec![cols as i32, 1],
        )
    }
}

fn view<T: cutile::DType>(s: &Arc<Stream>, base: &Tensor<T>, off: usize, rows: usize, cols: usize) -> Tensor<T> {
    unsafe {
        Tensor::borrow_raw_parts(
            base.device_pointer().cu_deviceptr() + (off * size_of::<T>()) as u64,
            s.context().clone(),
            vec![rows as i32, cols as i32],
            vec![cols as i32, 1],
        )
    }
}

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Seconds per call of `f` (median of `reps` timed batches of `iters`).
fn time(s: &Arc<Stream>, iters: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    f()?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    let mut v = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..iters {
            f()?;
        }
        s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        v.push(t0.elapsed().as_secs_f64() / iters as f64);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(v[v.len() / 2])
}

fn parse_list(s: &str) -> Vec<usize> {
    s.split(',').filter(|x| !x.is_empty()).map(|x| x.trim().parse().unwrap()).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let rows_list = parse_list(&get("--rows").unwrap_or("1024,8192,65536".into()));
    let chunk: usize = get("--chunk").map(|v| v.parse().unwrap()).unwrap_or(8192);
    let only: Option<String> = get("--shape");
    let tiles: Vec<Tiles> = match get("--tiles") {
        Some(t) => t
            .split(';')
            .map(|x| {
                let v = parse_list(x);
                Tiles { bm: v[0], bn: v[1], bk: v[2], lat: v[3] }
            })
            .collect(),
        None => vec![dense_fp4::NVFP4_TILES],
    };
    let fp8_tiles: Vec<Tiles> = match get("--fp8-tiles") {
        Some(t) => t
            .split(';')
            .map(|x| {
                let v = parse_list(x);
                Tiles { bm: v[0], bn: v[1], bk: v[2], lat: v[3] }
            })
            .collect(),
        None => vec![dense_fp4::FP8_TILES],
    };
    let skip_fp8 = args.iter().any(|a| a == "--no-fp8");
    let qtiles: Vec<(usize, usize)> = get("--qtiles")
        .map(|t| t.split(';').map(|x| { let v = parse_list(x); (v[0], v[1]) }).collect())
        .unwrap_or(vec![(dense_fp4::QBR, dense_fp4::QBK)]);

    let dev = Context::new(0).map_err(|e| anyhow!("{e:?}"))?;
    let s = dev.new_stream().map_err(|e| anyhow!("{e:?}"))?;
    let shapes: [(&str, usize, usize); 4] = [("qkv", 6144, 4096), ("o", 4096, 4096), ("gate_up", 28672, 4096), ("down", 4096, 14336)];
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    println!("shape     rows   | cuBLAS f16 TF/s | NVFP4 tiles          TF/s  x-cuBLAS | quant4 us (GB/s) | FP8 TF/s x-cuBLAS | quant8 us");
    for (name, n, k) in shapes {
        if only.as_deref().is_some_and(|o| o != name) {
            continue;
        }
        // Weights: random codes with in-range e4m3 scales.
        let wp: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
        let wsc: Vec<u8> = (0..n * k / 16).map(|_| 0x28 + (r.next() % 40) as u8).collect();
        let wpb = up(&s, wp, &[n * k / 2])?;
        let wsb = up(&s, wsc, &[n * k / 16])?;
        let w4 = Nvfp4Weight { codes: as_t::<f4e2m1fnx2>(&s, &wpb, n, k / 2), scales: as_t::<f8e4m3fn>(&s, &wsb, n, k / 16), weight_scale_2: 0.01, n, k };
        let w8c: Vec<u8> = (0..n * k).map(|_| (r.next() as u8) & 0x77).collect();
        let w8b = up(&s, w8c, &[n * k])?;
        let w8 = Fp8Weight { codes: as_t::<f8e4m3fn>(&s, &w8b, n, k), weight_scale: 0.01, n, k };
        let w16 = up(&s, (0..n * k).map(|i| f16::from_f32(((i * 7919) % 255) as f32 / 255.0 - 0.5)).collect::<Vec<_>>(), &[n * k])?;
        let c = chunk.min(*rows_list.iter().max().unwrap());
        let x16 = up(&s, (0..c * k).map(|i| f16::from_f32(((i * 104729) % 1023) as f32 / 512.0 - 1.0)).collect::<Vec<_>>(), &[c, k])?;
        let a4b = up(&s, vec![0u8; c * k / 2], &[c * k / 2])?;
        let a4s = up(&s, vec![0u8; c * k / 16], &[c * k / 16])?;
        let a8b = up(&s, vec![0u8; c * k], &[c * k])?;
        let out = up(&s, vec![0f32; c * n], &[c * n])?;
        let ctx = ExecutionContext::new(s.clone());
        for &m in &rows_list {
            let flops = 2.0 * (m * n * k) as f64;
            let chunks: Vec<(usize, usize)> = (0..m).step_by(c).map(|r0| (r0, c.min(m - r0))).collect();
            let iters = (2e12 / flops).clamp(1.0, 50.0) as usize;
            let t_cub = time(&s, iters, || {
                for &(_, rows) in &chunks {
                    unsafe { dense_fp4::cublas_f16_f32out(&ctx, dptr(&*w16), dptr(&*x16), dptr(&*out), n, rows, k, n)? };
                }
                Ok(())
            })?;
            let xv = |rows| view(&s, &*x16, 0, rows, k);
            let mut t_q4 = f64::INFINITY;
            for &(br, bk) in &qtiles {
                let tq = time(&s, iters, || {
                    for &(_, rows) in &chunks {
                        dense_fp4::quantize_nvfp4_tiles(&ctx, &xv(rows), 0.01, &as_t(&s, &a4b, rows, k / 2), &as_t(&s, &a4s, rows, k / 16), br, bk)?;
                    }
                    Ok(())
                })?;
                if qtiles.len() > 1 {
                    println!("  quant4 {name} m {m} tile {br}x{bk}: {:.1} us", tq * 1e6);
                }
                t_q4 = t_q4.min(tq);
            }
            let mut best4 = (f64::INFINITY, tiles[0]);
            for &t in &tiles {
                let r4 = time(&s, iters, || {
                    for &(_, rows) in &chunks {
                        let o = view(&s, &*out, 0, rows, n);
                        dense_fp4::gemm_nvfp4_tiles(&ctx, &o, &as_t(&s, &a4b, rows, k / 2), &as_t(&s, &a4s, rows, k / 16), &w4, 1.0, false, t)?;
                    }
                    Ok(())
                });
                match r4 {
                    Ok(t4) => {
                        if tiles.len() > 1 {
                            println!("  nvfp4 {name} m {m} tiles {:?}: {:.1} TF/s", t, flops / t4 / 1e12);
                        }
                        if t4 < best4.0 {
                            best4 = (t4, t);
                        }
                    }
                    Err(e) => println!("  nvfp4 {name} tiles {t:?} failed: {e}"),
                }
            }
            let (mut t8, mut tq8) = (f64::NAN, f64::NAN);
            if !skip_fp8 {
                tq8 = time(&s, iters, || {
                    for &(_, rows) in &chunks {
                        dense_fp4::quantize_fp8(&ctx, &xv(rows), 0.01, &as_t(&s, &a8b, rows, k))?;
                    }
                    Ok(())
                })?;
                t8 = f64::INFINITY;
                for &t in &fp8_tiles {
                    let r8 = time(&s, iters, || {
                        for &(_, rows) in &chunks {
                            let o = view(&s, &*out, 0, rows, n);
                            dense_fp4::gemm_fp8_tiles(&ctx, &o, &as_t(&s, &a8b, rows, k), &w8, 1.0, false, t)?;
                        }
                        Ok(())
                    });
                    match r8 {
                        Ok(v) => {
                            if fp8_tiles.len() > 1 {
                                println!("  fp8 {name} m {m} tiles {:?}: {:.1} TF/s", t, flops / v / 1e12);
                            }
                            t8 = t8.min(v);
                        }
                        Err(e) => println!("  fp8 {name} tiles {t:?} failed: {e}"),
                    }
                }
            }
            let tfs = |t: f64| flops / t / 1e12;
            let qbytes = (m * k * 2 + m * k / 2 + m * k / 16) as f64;
            println!(
                "{name:8} {m:6} | {:7.1}          | {:?} {:6.1} {:5.2}x  | {:7.1} ({:5.0})  | {:6.1} {:5.2}x  | {:7.1}",
                tfs(t_cub),
                (best4.1.bm, best4.1.bn, best4.1.bk, best4.1.lat),
                tfs(best4.0),
                t_cub / best4.0,
                t_q4 * 1e6,
                qbytes / t_q4 / 1e9,
                tfs(t8),
                t_cub / t8,
                tq8 * 1e6
            );
        }
    }
    Ok(())
}
