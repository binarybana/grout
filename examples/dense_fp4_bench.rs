//! Microbenchmark of `grout::dense_fp4` (PLAN_NEMOTRON_DECISION §3 P4) at the
//! Nemotron-Decision linear shapes: NVFP4 W4A4 and FP8 W8A8 (MXFP8 MMA, unit
//! scales) native GEMMs vs cuBLAS f16 x f16 -> f32 (`gemm_f16_f32out`), plus
//! the activation quantizers. Rows above `--chunk` run as consecutive
//! `--chunk`-row GEMMs (as the engine's chunked projections do).
//!
//! ```text
//! cargo build --release --example dense_fp4_bench
//! gpu-run -m "dense fp4 bench" -M 8 -- ./target/release/examples/dense_fp4_bench --rows 1024,8192,65536
//! # tile sweep (bm,bn,bk,lat[,gm];...; gm = CTA order group, default 0 = auto):
//! gpu-run -m "dense fp4 bench" -M 8 -- ./target/release/examples/dense_fp4_bench --rows 8192 --tiles "128,128,128,2;128,256,128,2"
//! # RMSNorm -> quantize fusion (review 2.7.2): unfused (engine RMSNorm
//! # kernel copy + quantizer) vs fused, H = 4096, plus a bit-identity check:
//! gpu-run -m "dense fp4 bench" -M 8 -- ./target/release/examples/dense_fp4_bench --rms --rows 1024,8192
//! # SwiGLU quantizer tiles (rows,cols;...; default = dispatched), down shape:
//! gpu-run -m "dense fp4 bench" -M 8 -- ./target/release/examples/dense_fp4_bench --shape down --silu --rows 128,256 --sqtiles "64,256;16,256"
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

/// Copy of the Nemotron-Decision engine's `nemo_rms_f16` (private there).
#[cutile::module]
mod bench_rms_kernels {
    use cutile::core::*;

    #[cutile::entry(print_ir = false)]
    unsafe fn bench_rms_f16<const H: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f32, { [-1] }>,
        inv_n: f32,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let xv: Tile<f32, { [1, H] }> = x.partition(const_shape![1, H]).load([r, 0i32]);
        let ss: Tile<f32, { [1] }> = reduce_sum(xv * xv, 1i32);
        let ss_s: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let ms: f32 = ss_s * inv_n + eps;
        let inv_t: Tile<f32, { [] }> = rsqrt(scalar_to_tile(ms), ftz::Disabled);
        let inv: f32 = tile_to_scalar(inv_t);
        let wv: Tile<f32, { [H] }> = w.partition(const_shape![H]).load([0i32]);
        let xh: Tile<f32, { [1, H] }> = xv * inv.broadcast(const_shape![1, H]);
        let y: Tile<f32, { [1, H] }> = xh * wv.reshape(const_shape![1, H]);
        let y16: Tile<f16, { [1, H] }> = convert_tile(y);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, H]) };
        op.store(y16, [r, 0i32]);
    }
}

/// Unfused (RMSNorm to f16, then quantize) vs fused RMSNorm + quantize at
/// `H = 4096`: time per call and whether the codes / scales are identical.
fn rms_bench(s: &Arc<Stream>, rows_list: &[usize]) -> Result<()> {
    use cutile::tile_kernel::TileKernel;
    const H: usize = 4096;
    let eps = 1e-5f32;
    let mut r = Rng(0x5eed_0f_4a5e);
    let mmax = *rows_list.iter().max().unwrap();
    // Residual-like rows: varied magnitudes, a few outlier channels.
    let xh: Vec<f32> = (0..mmax * H)
        .map(|i| {
            let u = (r.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
            u * (1.0 + (i / H % 7) as f32) * if i % H % 512 == 3 { 40.0 } else { 1.0 }
        })
        .collect();
    let wv: Vec<f32> = (0..H).map(|i| 0.5 + (i % 13) as f32 * 0.07).collect();
    let x = up(s, xh, &[mmax, H])?;
    let w = up(s, wv, &[H])?;
    let xn = up(s, vec![f16::from_f32(0.0); mmax * H], &[mmax, H])?;
    let mk = |len: usize| up(s, vec![0u8; len], &[len]);
    let (c_a, s_a, c_b, s_b, f_a, f_b) = (mk(mmax * H / 2)?, mk(mmax * H / 16)?, mk(mmax * H / 2)?, mk(mmax * H / 16)?, mk(mmax * H)?, mk(mmax * H)?);
    let ctx = ExecutionContext::new(s.clone());
    for &m in rows_list {
        let xv = view(s, &*x, 0, m, H);
        let xnv = view(s, &*xn, 0, m, H);
        let rms = || -> Result<()> {
            unsafe { bench_rms_kernels::bench_rms_f16(&xnv, &xv, &*w, 1.0 / H as f32, eps).generics(vec![H.to_string()]).grid((m as u32, 1, 1)).execute(&ctx) }
                .map_err(|e| anyhow!("{e:?}"))?;
            Ok(())
        };
        for is in [0.0123f32, 0.6786] {
            let iters = 50;
            let t_rms = time(s, iters, || rms())?;
            let t_un4 = time(s, iters, || {
                rms()?;
                dense_fp4::quantize_nvfp4(&ctx, &xnv, is, &as_t(s, &c_a, m, H / 2), &as_t(s, &s_a, m, H / 16))
            })?;
            let t_fu4 = time(s, iters, || dense_fp4::rms_quantize_nvfp4(&ctx, &xv, &w, eps, is, &as_t(s, &c_b, m, H / 2), &as_t(s, &s_b, m, H / 16)))?;
            let t_un8 = time(s, iters, || {
                rms()?;
                dense_fp4::quantize_fp8(&ctx, &xnv, is, &as_t(s, &f_a, m, H))
            })?;
            let t_fu8 = time(s, iters, || dense_fp4::rms_quantize_fp8(&ctx, &xv, &w, eps, is, &as_t(s, &f_b, m, H)))?;
            let get = |t: &Arc<Tensor<u8>>, n: usize| -> Result<Vec<u8>> {
                let v: Vec<u8> = api::copy_device_to_host_vec(t).sync_on(s)?;
                Ok(v[..n].to_vec())
            };
            let diff = |a: Vec<u8>, b: Vec<u8>| a.iter().zip(&b).filter(|(x, y)| x != y).count();
            let d4 = diff(get(&c_a, m * H / 2)?, get(&c_b, m * H / 2)?) + diff(get(&s_a, m * H / 16)?, get(&s_b, m * H / 16)?);
            let d8 = diff(get(&f_a, m * H)?, get(&f_b, m * H)?);
            println!(
                "rms m {m} is {is}: rms {:.1} us | nvfp4 unfused {:.1} us fused {:.1} us ({:.2}x, byte diffs {d4}) | fp8 unfused {:.1} us fused {:.1} us ({:.2}x, byte diffs {d8})",
                t_rms * 1e6,
                t_un4 * 1e6,
                t_fu4 * 1e6,
                t_un4 / t_fu4,
                t_un8 * 1e6,
                t_fu8 * 1e6,
                t_un8 / t_fu8
            );
        }
    }
    Ok(())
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

/// `--tiles` default: the dispatched tiles ([`dense_fp4::gemm_tiles`]) per chunk.
const AUTO: Tiles = Tiles { bm: 0, bn: 0, bk: 0, lat: 0, gm: 0 };

/// Fused SwiGLU quantizers (down input, I = `k`) at `m` rows per tile
/// choice (`(0, 0)` = dispatched): us/call and effective GB/s of the f32 input.
#[allow(clippy::too_many_arguments)]
fn silu_bench(
    s: &Arc<Stream>,
    ctx: &ExecutionContext,
    gu: &Arc<Tensor<f32>>,
    a4b: &Arc<Tensor<u8>>,
    a4s: &Arc<Tensor<u8>>,
    a8b: &Arc<Tensor<u8>>,
    m: usize,
    c: usize,
    k: usize,
    iters: usize,
    sqtiles: &[(usize, usize)],
) -> Result<()> {
    let chunks: Vec<usize> = (0..m).step_by(c).map(|r0| c.min(m - r0)).collect();
    let guv = |rows: usize| view(s, &**gu, 0, rows, 2 * k);
    let bytes = (m * 2 * k * 4) as f64;
    for &(br, bk) in sqtiles {
        let t4 = time(s, iters.max(20), || {
            for &rows in &chunks {
                let (cd, sc) = (as_t(s, a4b, rows, k / 2), as_t(s, a4s, rows, k / 16));
                if br == 0 {
                    dense_fp4::silu_mul_quantize_nvfp4(ctx, &guv(rows), 0.01, &cd, &sc)?;
                } else {
                    dense_fp4::silu_mul_quantize_nvfp4_tiles(ctx, &guv(rows), 0.01, &cd, &sc, br, bk)?;
                }
            }
            Ok(())
        })?;
        let t8 = time(s, iters.max(20), || {
            for &rows in &chunks {
                let cd = as_t(s, a8b, rows, k);
                if br == 0 {
                    dense_fp4::silu_mul_quantize_fp8(ctx, &guv(rows), 0.01, &cd)?;
                } else {
                    dense_fp4::silu_mul_quantize_fp8_tiles(ctx, &guv(rows), 0.01, &cd, br, bk)?;
                }
            }
            Ok(())
        })?;
        println!(
            "  silu_quant m {m} tile {br}x{bk}: nvfp4 {:.1} us ({:.0} GB/s) | fp8 {:.1} us ({:.0} GB/s)",
            t4 * 1e6,
            bytes / t4 / 1e9,
            t8 * 1e6,
            bytes / t8 / 1e9
        );
    }
    Ok(())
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
                Tiles { bm: v[0], bn: v[1], bk: v[2], lat: v[3], gm: v.get(4).copied().unwrap_or(0) }
            })
            .collect(),
        None => vec![AUTO],
    };
    let fp8_tiles: Vec<Tiles> = match get("--fp8-tiles") {
        Some(t) => t
            .split(';')
            .map(|x| {
                let v = parse_list(x);
                Tiles { bm: v[0], bn: v[1], bk: v[2], lat: v[3], gm: v.get(4).copied().unwrap_or(0) }
            })
            .collect(),
        None => vec![AUTO],
    };
    let skip_fp8 = args.iter().any(|a| a == "--no-fp8");
    let qtiles: Vec<(usize, usize)> = get("--qtiles")
        .map(|t| t.split(';').map(|x| { let v = parse_list(x); (v[0], v[1]) }).collect())
        .unwrap_or(vec![(0, 0)]);
    // SwiGLU quantizer tiles (down shape only; input gu [rows, 2 * 14336] f32).
    let sqtiles: Vec<(usize, usize)> = get("--sqtiles")
        .map(|t| t.split(';').map(|x| { let v = parse_list(x); (v[0], v[1]) }).collect())
        .unwrap_or(vec![(0, 0)]);

    let dev = Context::new(0).map_err(|e| anyhow!("{e:?}"))?;
    let s = dev.new_stream().map_err(|e| anyhow!("{e:?}"))?;
    if args.iter().any(|a| a == "--rms") {
        return rms_bench(&s, &rows_list);
    }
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
        let w4 = Nvfp4Weight { codes: as_t::<f4e2m1fnx2>(&s, &wpb, n, k / 2), scales: as_t::<f8e4m3fn>(&s, &wsb, n, k / 16), n, k };
        let w8c: Vec<u8> = (0..n * k).map(|_| (r.next() as u8) & 0x77).collect();
        let w8b = up(&s, w8c, &[n * k])?;
        let w8 = Fp8Weight { codes: as_t::<f8e4m3fn>(&s, &w8b, n, k), n, k };
        let w16 = up(&s, (0..n * k).map(|i| f16::from_f32(((i * 7919) % 255) as f32 / 255.0 - 0.5)).collect::<Vec<_>>(), &[n * k])?;
        let c = chunk.min(*rows_list.iter().max().unwrap());
        let x16 = up(&s, (0..c * k).map(|i| f16::from_f32(((i * 104729) % 1023) as f32 / 512.0 - 1.0)).collect::<Vec<_>>(), &[c, k])?;
        let a4b = up(&s, vec![0u8; c * k / 2], &[c * k / 2])?;
        let a4s = up(&s, vec![0u8; c * k / 16], &[c * k / 16])?;
        let a8b = up(&s, vec![0u8; c * k], &[c * k])?;
        let out = up(&s, vec![0f32; c * n], &[c * n])?;
        let ctx = ExecutionContext::new(s.clone());
        let gu = if name == "down" && args.iter().any(|a| a == "--silu") {
            up(&s, (0..c * 2 * k).map(|i| ((i * 7919) % 2047) as f32 / 256.0 - 4.0).collect::<Vec<_>>(), &[c * 2 * k])?
        } else {
            up(&s, vec![0f32; 1], &[1])?
        };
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
                        if br == 0 {
                            dense_fp4::quantize_nvfp4(&ctx, &xv(rows), 0.01, &as_t(&s, &a4b, rows, k / 2), &as_t(&s, &a4s, rows, k / 16))?;
                        } else {
                            dense_fp4::quantize_nvfp4_tiles(&ctx, &xv(rows), 0.01, &as_t(&s, &a4b, rows, k / 2), &as_t(&s, &a4s, rows, k / 16), br, bk)?;
                        }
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
                        let t = if t == AUTO { dense_fp4::gemm_tiles(true, rows, n, k) } else { t };
                        if t == AUTO {
                            dense_fp4::gemm_nvfp4(&ctx, &o, &as_t(&s, &a4b, rows, k / 2), &as_t(&s, &a4s, rows, k / 16), &w4, 1.0, false)?;
                        } else {
                            dense_fp4::gemm_nvfp4_tiles(&ctx, &o, &as_t(&s, &a4b, rows, k / 2), &as_t(&s, &a4s, rows, k / 16), &w4, 1.0, false, t)?;
                        }
                    }
                    Ok(())
                });
                match r4 {
                    Ok(t4) => {
                        if tiles.len() > 1 {
                            println!("  nvfp4 {name} m {m} tiles {:?}: {:.1} TF/s ({:.1} us)", t, flops / t4 / 1e12, t4 * 1e6);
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
                tq8 = f64::INFINITY;
                for &(br, bk) in &qtiles {
                    let tq = time(&s, iters, || {
                        for &(_, rows) in &chunks {
                            if br == 0 {
                                dense_fp4::quantize_fp8(&ctx, &xv(rows), 0.01, &as_t(&s, &a8b, rows, k))?;
                            } else {
                                dense_fp4::quantize_fp8_tiles(&ctx, &xv(rows), 0.01, &as_t(&s, &a8b, rows, k), br, bk)?;
                            }
                        }
                        Ok(())
                    })?;
                    if qtiles.len() > 1 {
                        println!("  quant8 {name} m {m} tile {br}x{bk}: {:.1} us", tq * 1e6);
                    }
                    tq8 = tq8.min(tq);
                }
                t8 = f64::INFINITY;
                for &t in &fp8_tiles {
                        let r8 = time(&s, iters, || {
                        for &(_, rows) in &chunks {
                            let o = view(&s, &*out, 0, rows, n);
                            let t = if t == AUTO { dense_fp4::gemm_tiles(false, rows, n, k) } else { t };
                            if t == AUTO {
                                dense_fp4::gemm_fp8(&ctx, &o, &as_t(&s, &a8b, rows, k), &w8, 1.0, false)?;
                            } else {
                                dense_fp4::gemm_fp8_tiles(&ctx, &o, &as_t(&s, &a8b, rows, k), &w8, 1.0, false, t)?;
                            }
                        }
                        Ok(())
                    });
                    match r8 {
                        Ok(v) => {
                            if fp8_tiles.len() > 1 {
                                println!("  fp8 {name} m {m} tiles {:?}: {:.1} TF/s ({:.1} us)", t, flops / v / 1e12, v * 1e6);
                            }
                            t8 = t8.min(v);
                        }
                        Err(e) => println!("  fp8 {name} tiles {t:?} failed: {e}"),
                    }
                }
            }
            if name == "down" && args.iter().any(|a| a == "--silu") {
                silu_bench(&s, &ctx, &gu, &a4b, &a4s, &a8b, m, c, k, iters, &sqtiles)?;
            }
            let tfs = |t: f64| flops / t / 1e12;
            let qbytes = (m * k * 2 + m * k / 2 + m * k / 16) as f64;
            println!(
                "{name:8} {m:6} | {:7.1}          | {:?} {:6.1} {:5.2}x  | {:7.1} ({:5.0})  | {:6.1} {:5.2}x  | {:7.1}",
                tfs(t_cub),
                {
                    let t = if best4.1 == AUTO { dense_fp4::gemm_tiles(true, c.min(m), n, k) } else { best4.1 };
                    (t.bm, t.bn, t.bk, t.lat)
                },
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
