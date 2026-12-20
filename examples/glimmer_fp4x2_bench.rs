//! Rates of the two-term FP4 GEMM and quantizers (`glimmer::fp4x2`) at Glimmer's projection shapes, against one NVFP4 term,
//! two launches of it, and the staged path (NVFP4 -> f16 dequantization + cuBLAS). Synthetic weights and inputs.
//!
//! `gpu-run -m "fp4x2 bench" -M 8 -- target/release/examples/glimmer_fp4x2_bench --rows 512,2048,8192`
//! `--tiles "bm,bn,bk,lat,gm;..."`, `--shape qkvg|o|gate_up|down`, `--no-base`.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::Tensor;
use grout::dense_fp4::{self, Nvfp4Weight};
use grout::glimmer::{config::*, engine::STAGE_ELEMS, fp4x2};
use grout::nemotron_decision::dequant::nvfp4_to_f16;
use std::sync::Arc;
use std::time::Instant;

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn up<T: cutile::DType>(s: &Arc<Stream>, v: Vec<T>) -> Result<Tensor<T>> {
    Ok(api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?)
}

fn view<A: cutile::DType, T: cutile::DType>(b: &Tensor<A>, off: usize, shape: [usize; 2], stride: usize) -> Tensor<T> {
    unsafe {
        Tensor::borrow_raw_parts(dptr(b) + off as u64, b.context().clone(), shape.iter().map(|&x| x as i32).collect(), vec![stride as i32, 1])
    }
}

/// Median of 5 batches, seconds per call.
fn time(s: &Arc<Stream>, iters: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    f()?;
    let sync = || s.synchronize().map_err(|e| anyhow!("{e:?}"));
    sync()?;
    let mut v = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..iters {
            f()?;
        }
        sync()?;
        v.push(t0.elapsed().as_secs_f64() / iters as f64);
    }
    v.sort_by(f64::total_cmp);
    Ok(v[2])
}

/// Fused quantizers (`--glue`, `--br`, `--occ`) against the plain glue kernel followed by the quantizer.
fn glue(s: &Arc<Stream>, rows: &[usize], brs: &[usize], occs: &[usize]) -> Result<()> {
    use grout::glimmer::kernels as k;
    let cap = rows.iter().max().unwrap().next_multiple_of(64);
    let gu = up(s, (0..cap * 2 * INTER).map(|i| ((i * 7919) % 2047) as f32 / 256.0 - 4.0).collect::<Vec<_>>())?;
    let sw = up(s, vec![f16::ZERO; cap * INTER])?;
    let (qc, qs, gs) = (up(s, vec![0u8; cap * INTER])?, up(s, vec![0u8; cap * INTER / 8])?, up(s, vec![0f32; cap])?);
    let (h1, ones) = (up(s, vec![0f32; cap * HIDDEN])?, up(s, vec![1f32; cap])?);
    let wv = up(s, vec![0.7f32; HIDDEN])?;
    let codes = |kk: usize| fp4x2::Codes { codes: view(&qc, 0, [cap, kk], kk), scales: view(&qs, 0, [cap, kk / 8], kk / 8), gs: view1(&gs, cap), cap, k: kk };
    let (gv, swv): (Tensor<f32>, Tensor<f16>) = (view(&gu, 0, [cap, 2 * INTER], 2 * INTER), view(&sw, 0, [cap, INTER], INTER));
    let f = |b: &Tensor<f32>, off: usize| view::<f32, f32>(b, off, [cap, HIDDEN], HIDDEN);
    let (y, h0, h1, x): (_, _, _, Tensor<f16>) = (f(&gu, 0), f(&gu, cap * HIDDEN * 4), f(&h1, 0), view(&sw, 0, [cap, HIDDEN], HIDDEN));
    let ctx = ExecutionContext::new(s.clone());
    let us = |t: f64| t * 1e6;
    let tiles: Vec<fp4x2::RowTile> = occs.iter().flat_map(|&o| brs.iter().map(move |&br| fp4x2::RowTile { br, occ: o as i32 })).collect();
    for &m in rows {
        let (qi, qh) = (codes(INTER), codes(HIDDEN));
        let a = time(s, 20, || k::silu_mul(&ctx, &swv, &gv, &ones, m))?;
        let b = time(s, 20, || k::post_add_pre(&ctx, &h1, &x, &h0, &y, &ones, &wv, &wv, m))?;
        println!("m {m:<5} plain silu {:.1} us, norm {:.1} us", us(a), us(b));
        for &rt in &tiles {
            let a = time(s, 20, || fp4x2::quantize(&ctx, &qi, &swv, m, rt))?;
            let b = time(s, 20, || fp4x2::quantize(&ctx, &qh, &x, m, rt))?;
            let d = time(s, 20, || fp4x2::post_add_pre_quantize(&ctx, &h1, &qh, &h0, &y, &wv, &wv, m, rt))?;
            println!("m {m:<5} br {} occ {}: quantize K {INTER} {:6.1} us, K {HIDDEN} {:6.1} us | fused norm {:6.1} us", rt.br, rt.occ, us(a), us(b), us(d));
        }
    }
    Ok(())
}

fn view1(b: &Tensor<f32>, n: usize) -> Tensor<f32> {
    unsafe { Tensor::borrow_raw_parts(dptr(b), b.context().clone(), vec![n as i32], vec![1]) }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let has = |k: &str| args.iter().any(|a| a == k);
    let list = |s: &str| s.split(',').map(|x| x.trim().parse::<usize>().unwrap()).collect::<Vec<_>>();
    let rows = list(&get("--rows").unwrap_or("512,2048,8192".into()));
    let tiles: Vec<fp4x2::Tiles> = get("--tiles")
        .unwrap_or("128,128,128,3,1".into())
        .split(';')
        .map(|t| list(t))
        .map(|v| fp4x2::Tiles { bm: v[0], bn: v[1], bk: v[2], lat: v[3], gm: v[4] })
        .collect();
    let only = get("--shape");
    let s = Context::new(0).and_then(|c| c.new_stream()).map_err(|e| anyhow!("{e:?}"))?;
    let cap = rows.iter().max().unwrap().next_multiple_of(64);
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    if has("--glue") {
        return glue(&s, &rows, &list(&get("--br").unwrap_or("1,2,4,8".into())), &list(&get("--occ").unwrap_or("0,2,3".into())));
    }
    for (name, n, k) in [("qkvg", QKVG_ROWS, HIDDEN), ("o", HIDDEN, Q_WIDTH), ("gate_up", 2 * INTER, HIDDEN), ("down", HIDDEN, INTER)] {
        if only.as_deref().is_some_and(|o| o != name) {
            continue;
        }
        let wc = up(&s, (0..n * k / 2).map(|_| (rnd() >> 20) as u8).collect::<Vec<u8>>())?;
        let ws = up(&s, (0..n * k / 16).map(|_| 0x28 + ((rnd() >> 20) % 40) as u8).collect::<Vec<u8>>())?;
        let w = Nvfp4Weight { codes: view(&wc, 0, [n, k / 2], k / 2), scales: view(&ws, 0, [n, k / 16], k / 16), n, k };
        let x = up(&s, (0..cap * k).map(|i| f16::from_f32(((i * 104_729) % 1023) as f32 / 512.0 - 1.0)).collect::<Vec<_>>())?;
        let xv: Tensor<f16> = view(&x, 0, [cap, k], k);
        let (qc, qs) = (up(&s, vec![0u8; cap * k])?, up(&s, vec![0u8; cap * k / 8])?);
        let gs = up(&s, vec![0f32; cap])?;
        let q = fp4x2::Codes { codes: view(&qc, 0, [cap, k], k), scales: view(&qs, 0, [cap, k / 8], k / 8), gs, cap, k };
        let out = up(&s, vec![0f32; cap * n])?;
        let ov: Tensor<f32> = view(&out, 0, [cap, n], n);
        let stage = up(&s, vec![f16::ZERO; STAGE_ELEMS])?;
        let ctx = ExecutionContext::new(s.clone());
        for &m in &rows {
            let fl = 2.0 * (m * n * k) as f64;
            let it = (3e12 / fl).clamp(1.0, 50.0) as usize;
            let tf = |t: f64| format!("{:8.3} ms {:5.0}", t * 1e3, fl / t / 1e12);
            let mut base = f64::NAN;
            if !has("--no-base") {
                let step = (STAGE_ELEMS / k) / 128 * 128;
                let sl: Vec<(usize, usize)> = (0..n).step_by(step).map(|r| (r, step.min(n - r))).collect();
                let st = |r| view::<f16, f16>(&stage, 0, [r, k], k);
                let deq = time(&s, it, || {
                    sl.iter().try_for_each(|&(r0, r)| {
                        nvfp4_to_f16(&ctx, &st(r), &view(&wc, r0 * k / 2, [r, k / 2], k / 2), &view(&ws, r0 * k / 16, [r, k / 16], k / 16), 1.0)
                    })
                })?;
                let cub = time(&s, it, || {
                    sl.iter().try_for_each(|&(r0, r)| unsafe {
                        dense_fp4::cublas_f16_f32out(&ctx, dptr(&stage), dptr(&x), dptr(&out) + (r0 * 4) as u64, r, m, k, n)
                    })
                })?;
                // One term, at its own tiles.
                let (c1, s1): (Tensor<f4e2m1fnx2>, Tensor<f8e4m3fn>) = (view(&qc, 0, [m, k / 2], k / 2), view(&qs, 0, [m, k / 16], k / 16));
                let o1: Tensor<f32> = view(&out, 0, [m, n], n);
                let one = time(&s, it, || dense_fp4::gemm_nvfp4(&ctx, &o1, &c1, &s1, &w, 1.0, false))?;
                let two = time(&s, it, || {
                    dense_fp4::gemm_nvfp4(&ctx, &o1, &c1, &s1, &w, 1.0, false)?;
                    dense_fp4::gemm_nvfp4(&ctx, &o1, &c1, &s1, &w, 1.0, true)
                })?;
                base = deq + cub;
                println!(
                    "{name:<8} m {m:<5} cuBLAS {} | dequant {:.3} ms, together {} | 1 term {} | 2 launches {}",
                    tf(cub), deq * 1e3, tf(base), tf(one), tf(two)
                );
            }
            let tq = time(&s, 20, || fp4x2::quantize(&ctx, &q, &xv, m, fp4x2::QUANT))?;
            println!("{name:<8} m {m:<5} quantize {:.3} ms ({:.0} GB/s of f16 input)", tq * 1e3, (m * k * 2) as f64 / tq / 1e9);
            for &tl in &tiles {
                let t = time(&s, it, || fp4x2::gemm(&ctx, &ov, &q, &w, 1.0, m, tl))?;
                println!(
                    "{name:<8} m {m:<5} {:>3}x{:<3}x{:<3} lat {} gm {:<2} {} | with quantizer {:.2}x of staged",
                    tl.bm, tl.bn, tl.bk, tl.lat, tl.gm, tf(t), base / (t + tq)
                );
            }
        }
    }
    Ok(())
}
