//! FP8 prefill of trellis MLPs (`glimmer::fp8`): kernels against host references on synthetic data. Needs a GPU and the
//! cuda-oxide kernels. `gpu-run -m "trellis fp8" -M 8 -- <test binary> --nocapture --test-threads 1`.

use anyhow::{Result, ensure};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, f8e4m3fn};
use cutile::tensor::{Tensor, ToHostVec};
use grout::glimmer::fp8::{self, Codes, LARGE, SMALL};
use grout::glimmer::trellis::{BLOCK_LEN, CodebookKind, PackedTrellisWeight, STEPS, TrellisSpec, build_codebook};
use grout::glimmer::weights;
use grout::nemotron_decision::dequant::{e4m3_to_f32, f32_to_e4m3};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::sync::Arc;

fn setup() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 && weights::fast_path() => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            weights::skip("no CUDA device or no cuda-oxide kernels");
            None
        }
    }
}

fn up<T: cutile::DType>(s: &Arc<Stream>, v: Vec<T>) -> Result<Tensor<T>> {
    Ok(api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?)
}

fn view<A: cutile::DType, T: cutile::DType>(b: &Tensor<A>, shape: &[usize]) -> Tensor<T> {
    let st = if shape.len() == 2 { vec![shape[1] as i32, 1] } else { vec![1] };
    unsafe { Tensor::borrow_raw_parts(b.device_pointer().cu_deviceptr(), b.context().clone(), shape.iter().map(|&d| d as i32).collect(), st) }
}

fn down<T: cutile::DType>(s: &Arc<Stream>, t: &Tensor<T>) -> Result<Vec<T>> {
    let n: usize = t.shape().iter().map(|&d| d as usize).product();
    Ok(Arc::new(view::<T, T>(t, &[n])).to_host_vec().sync_on(s)?)
}

/// The host's e4m3 codes `[n, k]` of a trellis matrix: `e4m3(q * ((1 / sqrt(85) / alpha) * scale))`, signs of zeros too.
/// Also how many are subnormal.
fn host_codes(spec: TrellisSpec, alpha: f32, syms: &[u8], init: &[i32], scales: &[f16]) -> (Vec<u8>, usize) {
    let (cb0, cb1, _) = build_codebook(spec, CodebookKind::ThreeInst);
    let mut out = vec![0u8; scales.len() * BLOCK_LEN];
    for (b, o) in out.chunks_exact_mut(BLOCK_LEN).enumerate() {
        let mut st = init[b] as usize;
        let f = (0.108_465_23f32 / alpha) * scales[b].to_f32();
        for t in 0..STEPS {
            let edge = (st << spec.r) | syms[b * STEPS + t] as usize;
            st = edge & ((1 << (spec.l - spec.r)) - 1);
            for (i, c) in [cb0[edge], cb1[edge]].into_iter().enumerate() {
                // The device's 0 is +0.
                o[2 * t + i] = f32_to_e4m3(((c / 0.108_465_23).round() + 0.0) * f);
            }
        }
    }
    let sub = out.iter().filter(|&&c| c & 0x78 == 0 && c & 7 != 0).count();
    (out, sub)
}

/// Device codes equal the host's, bit for bit: block scales over five decades, random symbols, row ranges that start or end
/// inside a tile of 8, nothing written outside of them.
#[test]
fn dequant_matches_host() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    for (l, r) in [(14, 5), (12, 6), (16, 6), (16, 7)] {
        let spec = TrellisSpec::new(l, r)?;
        let (n, k) = (64usize, 512usize);
        let nb = n * k / BLOCK_LEN;
        let mut g = StdRng::seed_from_u64((l * 100 + r) as u64);
        let syms: Vec<u8> = (0..nb * STEPS).map(|_| g.gen_range(0..(1u32 << r)) as u8).collect();
        let init: Vec<i32> = (0..nb).map(|_| g.gen_range(0..(1i32 << (l - r)))).collect();
        let scales: Vec<f16> = (0..nb).map(|_| f16::from_f32(10f32.powf(g.gen_range(-5.0..0.0)))).collect();
        let w = PackedTrellisWeight::from_host_unpacked(&s, n, k, spec, &syms, &init, &scales)?;
        let (want, sub) = host_codes(spec, w.fp8_alpha(), &syms, &init, &scales);
        ensure!(sub > 0, "no subnormal codes tested");
        for (r0, rows) in [(0usize, n), (24, 32), (3, 13), (5, 1), (9, 6), (17, 47)] {
            // One row of guard before and after.
            let out = up(&s, vec![0xAAu8; (rows + 2) * k])?;
            unsafe { w.dequant_rows_fp8(&ctx, out.device_pointer().cu_deviceptr() + k as u64, r0, rows)? };
            s.synchronize().map_err(|e| anyhow::anyhow!("{e:?}"))?;
            let got = down(&s, &out)?;
            let (a, b) = (&got[k..(rows + 1) * k], &want[r0 * k..(r0 + rows) * k]);
            if let Some(i) = (0..a.len()).find(|&i| a[i] != b[i]) {
                anyhow::bail!("L{l} R{r} rows {r0}+{rows}, row {} col {}: {:#x}, want {:#x}", i / k, i % k, a[i], b[i]);
            }
            ensure!(got[..k].iter().chain(&got[(rows + 1) * k..]).all(|&b| b == 0xAA), "rows {r0}+{rows}: wrote outside");
        }
        println!("L{l} R{r}: {} codes equal, {sub} subnormal", n * k);
    }
    Ok(())
}

/// Every codebook value times every finite f16 block scale >= 0, for several largest scales (which set the multiplier):
/// rounding, ties, subnormals, signed zeros and 448 equal the host's.
#[test]
fn dequant_every_value_and_scale() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    for (l, r) in [(14usize, 5usize), (12, 6), (16, 6), (16, 7)] {
        let spec = TrellisSpec::new(l, r)?;
        let (cb0, cb1, _) = build_codebook(spec, CodebookKind::ThreeInst);
        let value = |c: f32| (c / 0.108_465_23).round() as i32;
        // An edge for every value, in either half of the pair. Short states miss a few values.
        let mut edges: Vec<usize> = Vec::new();
        let mut values = std::collections::BTreeSet::new();
        for cb in [&cb0, &cb1] {
            for v in -30..=30 {
                if let Some(e) = (0..1usize << l).find(|&e| value(cb[e]) == v) {
                    edges.push(e);
                    values.insert(v);
                }
            }
        }
        ensure!(values.len() == 61 || l < 16 && values.len() > 50, "L{l} R{r}: {} values", values.len());
        // An edge is L bits, so it takes `ceil(L / R)` symbols from any state. `per` blocks visit all edges.
        let hop = l.div_ceil(r);
        let per = edges.len().div_ceil(STEPS / hop);
        let mut path = vec![0u8; per * STEPS];
        for (i, &e) in edges.iter().enumerate() {
            let at = i / (STEPS / hop) * STEPS + i % (STEPS / hop) * hop;
            for h in 0..hop {
                path[at + h] = ((e >> ((hop - 1 - h) * r)) & ((1 << r) - 1)) as u8;
            }
        }
        let all = 0x7c00usize;
        let k = 8 * BLOCK_LEN;
        for smax in [65504.0f32, 1.0, 0.0371, 0.0123, 3.3e-5] {
            let top = f16::from_f32(smax).to_bits() as usize;
            let mut scales: Vec<f16> = (0..all.min(top + 1)).flat_map(|i| vec![f16::from_bits(i as u16); per]).collect();
            let n = scales.len().div_ceil(8).next_multiple_of(16);
            scales.resize(n * 8, f16::from_bits(top as u16));
            let syms: Vec<u8> = (0..n * 8).flat_map(|b| path[b % per * STEPS..][..STEPS].iter().copied()).collect();
            let init = vec![0i32; n * 8];
            let w = PackedTrellisWeight::from_host_unpacked(&s, n, k, spec, &syms, &init, &scales)?;
            let (want, sub) = host_codes(spec, w.fp8_alpha(), &syms, &init, &scales);
            let out = up(&s, vec![0xAAu8; n * k])?;
            unsafe { w.dequant_rows_fp8(&ctx, out.device_pointer().cu_deviceptr(), 0, n)? };
            s.synchronize().map_err(|e| anyhow::anyhow!("{e:?}"))?;
            let got = down(&s, &out)?;
            let bad = (0..got.len()).filter(|&i| got[i] != want[i]).count();
            if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
                anyhow::bail!("L{l} R{r} smax {smax}: {bad} differ, first at scale {}: {:#x}, want {:#x}", scales[i / BLOCK_LEN], got[i], want[i]);
            }
            let count = |f: fn(u8) -> bool| got.iter().filter(|&&c| f(c)).count();
            ensure!(count(|c| c & 0x7f == 0x7e) > 0 && count(|c| c == 0x80) > 0 && count(|c| c == 0) > 0);
            println!("L{l} R{r} smax {smax}: {} values x {} scales equal, {sub} subnormal codes", values.len(), all.min(top + 1));
        }
    }
    Ok(())
}

/// Quantizer codes equal the host's; the GEMM equals an f64 product of the same operands; every tile gives the same bits.
#[test]
fn quantizer_and_gemm_match_host() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let mut g = StdRng::seed_from_u64(5);
    let (cap, k, n) = (256usize, 1536usize, 256usize);
    let x: Vec<f16> = (0..cap * k)
        .map(|i| {
            let (r, v) = (i / k, g.gen_range(-1.0f32..1.0));
            // A zero row, outliers, small values.
            f16::from_f32(if r == 3 { 0.0 } else if i % 701 == 0 { 400.0 * v } else if i % 5 == 0 { 1e-3 * v } else { v })
        })
        .collect();
    let w: Vec<f8e4m3fn> = (0..n * k).map(|_| f8e4m3fn(f32_to_e4m3(g.gen_range(-448.0f32..448.0) * g.gen_range(0.0f32..1.0).powi(4)))).collect();
    let (xd, wd) = (up(&s, x.clone())?, up(&s, w.clone())?);
    let q = Codes { codes: view(&up(&s, vec![0u8; 1])?, &[1, 1]), gs: up(&s, vec![0f32; cap])?, cap, k };
    let cb = up(&s, vec![0u8; cap * k])?;
    let q = Codes { codes: view(&cb, &[cap, k]), ..q };
    let wv = view::<_, f8e4m3fn>(&wd, &[n, k]);
    let alpha = 3.7e-3f32;
    for t in [1usize, 64, 100, 256] {
        fp8::quantize(&ctx, &q, &view(&xd, &[cap, k]), t)?;
        let (codes, gs) = (down(&s, &cb)?, down(&s, &q.gs)?);
        for r in 0..t {
            let am = x[r * k..][..k].iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            let want = if am > 0.0 { am / 448.0 } else { 1.0 };
            ensure!(gs[r] == want, "row {r}: scale {} want {want}", gs[r]);
            let ig = 1.0 / want;
            for j in 0..k {
                let (a, b) = (f32_to_e4m3((x[r * k + j].to_f32() * ig).clamp(-448.0, 448.0)), codes[r * k + j]);
                ensure!(a == b || (a | b) & 0x7f == 0, "row {r} col {j}: {b:#x} want {a:#x}");
            }
        }
        let mut first: Option<Vec<f32>> = None;
        for tl in SMALL.iter().map(|x| x.0).chain([LARGE]) {
            let od = up(&s, vec![0f32; cap * n])?;
            fp8::gemm(&ctx, &view(&od, &[cap, n]), &q, &wv, alpha, t, tl)?;
            let got = down(&s, &od)?[..t * n].to_vec();
            if let Some(f) = &first {
                ensure!(f.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "{t} rows: {tl:?} gives other bits");
                continue;
            }
            let mut worst = 0f64;
            for r in 0..t {
                for j in 0..n {
                    let (mut sum, mut mag) = (0f64, 0f64);
                    for c in 0..k {
                        let p = e4m3_to_f32(codes[r * k + c]) as f64 * e4m3_to_f32(w[j * k + c].0) as f64;
                        (sum, mag) = (sum + p, mag + p.abs());
                    }
                    let sc = alpha as f64 * gs[r] as f64;
                    worst = worst.max((got[r * n + j] as f64 - sum * sc).abs() / (mag * sc).max(1e-30));
                }
            }
            println!("{t} rows: error at most {worst:.2e} of the sum of magnitudes");
            ensure!(worst < 2e-5);
            first = Some(got);
        }
    }
    Ok(())
}
