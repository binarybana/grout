//! Correctness verification + RTX 5090 speed benchmark for parameterized
//! packed `3inst` trellis MMA GEMV (`R ∈ {5, 6, 7}`) vs NVFP4 (`4.5 bpw`).

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{CudaContext, Stream, f4e2m1fnx2, f8e4m3fn};
use cutile::prelude::{Reshape, ToHostVec};
use cutile::tensor::Tensor;
use grout::glimmer::config::{HIDDEN, INTER};
use grout::glimmer::simt_gemv::{self, Out, W4};
use grout::glimmer::trellis::{
    BLOCK_LEN, CodebookKind, PackedTrellisWeight, STEPS, TrellisSpec, TrellisWeight, build_codebook,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn verify_one(stream: &Arc<Stream>, l: usize, r: usize, k: usize) -> Result<()> {
    let spec = TrellisSpec::new(l, r)?;
    let (cb0, cb1, _) = build_codebook(spec, CodebookKind::ThreeInst);
    let m = 256usize;
    let nb = m * (k / BLOCK_LEN);
    let mut rng = StdRng::seed_from_u64((l * 100 + r) as u64);
    let syms: Vec<u8> = (0..nb * STEPS).map(|_| rng.gen_range(0..(1u8 << r))).collect();
    let init_states: Vec<i32> = (0..nb).map(|_| rng.gen_range(0..(1i32 << (l - r)))).collect();
    let scales: Vec<f16> = (0..nb).map(|_| f16::from_f32(rng.gen_range(0.01f32..0.05f32))).collect();

    // CPU reference weights [m, k]
    let mut w_cpu = vec![0.0f32; m * k];
    let st_mask = (1usize << (l - r)) - 1;
    let e_mask = (1usize << l) - 1;
    for row in 0..m {
        for b in 0..(k / BLOCK_LEN) {
            let bi = row * (k / BLOCK_LEN) + b;
            let mut st = init_states[bi] as usize;
            let sc = scales[bi].to_f32();
            for s in 0..STEPS {
                let sym = syms[bi * STEPS + s] as usize;
                let edge = ((st << r) | sym) & e_mask;
                st = edge & st_mask;
                w_cpu[row * k + b * BLOCK_LEN + 2 * s] = cb0[edge] * sc;
                w_cpu[row * k + b * BLOCK_LEN + 2 * s + 1] = cb1[edge] * sc;
            }
        }
    }

    let pw = PackedTrellisWeight::from_host_unpacked(stream, m, k, spec, &syms, &init_states, &scales)?;
    let max_nr = 16usize;
    let x_host: Vec<f16> = (0..max_nr * k).map(|_| f16::from_f32(rng.gen_range(-1.0f32..1.0f32))).collect();
    let x_dev = cutile::api::copy_host_vec_to_device(&Arc::new(x_host.clone()))
        .sync_on(stream)
        .map_err(|e| anyhow!("{e:?}"))?
        .reshape(&[max_nr, k])
        .map_err(|e| anyhow!("{e:?}"))?;

    let ctx = ExecutionContext::new(stream.clone());
    // The packed dequantization against the unpacked one, bit for bit, also from a row offset.
    let tw = TrellisWeight::from_host(stream, m, k, spec, syms.clone(), init_states.clone(), scales.clone())?;
    for (r0, rows) in [(0, m), (m / 4, m / 2)] {
        let bits = |packed: bool| -> Result<Vec<u16>> {
            let t: Tensor<f16> = cutile::api::zeros(&[rows * (k / BLOCK_LEN), BLOCK_LEN]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
            if packed {
                unsafe { pw.dequant_rows(&ctx, t.device_pointer().cu_deviceptr(), r0, rows)? };
            } else {
                tw.dequant_rows_to_f16(&ctx, &t, r0, rows)?;
            }
            let v: Vec<f16> = t.to_host_vec().sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
            Ok(v.iter().map(|x| x.to_bits()).collect())
        };
        let (a, b) = (bits(true)?, bits(false)?);
        let bad = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        ensure!(bad == 0 && a.iter().any(|&x| x != 0), "DEQUANT L={l} R={r} K={k} rows {r0}+{rows}: {bad} of {} differ", a.len());
    }
    let (mut plain1, mut sw1): (Vec<f32>, Vec<f16>) = Default::default();
    for &nr in &[1usize, 4, 8, 9, 16] {
        // Plain mode
        let out_plain: Tensor<f32> = cutile::api::zeros(&[max_nr, m]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
        pw.project(&ctx, &x_dev, nr, Out::Plain(&out_plain), false)?;
        let got: Vec<f32> = out_plain.to_host_vec().sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
        if nr == 1 {
            plain1 = got[..m].to_vec();
        }
        ensure!(got[..m].iter().zip(&plain1).all(|(a, b)| a.to_bits() == b.to_bits()), "PLAIN L={l} R={r} K={k}: row 0 of {nr} differs from 1 row");
        let (mut max_abs, mut err_ss, mut ref_ss) = (0.0f32, 0.0f64, 0.0f64);
        for q in 0..nr {
            for row in 0..m {
                let mut ref_v = 0.0f32;
                for j in 0..k {
                    ref_v += w_cpu[row * k + j] * x_host[q * k + j].to_f32();
                }
                let g = got[q * m + row];
                let d = g - ref_v;
                max_abs = max_abs.max(d.abs());
                err_ss += (d as f64) * (d as f64);
                ref_ss += (ref_v as f64) * (ref_v as f64);
            }
        }
        let rel_l2 = (err_ss / ref_ss.max(1e-30)).sqrt();
        ensure!(rel_l2 < 1e-3, "PLAIN L={l} R={r} nr={nr} rel_l2={rel_l2:.3e} max_abs={max_abs:.3e}");

        // SwiGlu mode
        let out_sw: Tensor<f16> = cutile::api::zeros(&[max_nr, m / 2]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
        pw.project(&ctx, &x_dev, nr, Out::SwiGlu(&out_sw), false)?;
        let got_sw: Vec<f16> = out_sw.to_host_vec().sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
        if nr == 1 {
            sw1 = got_sw[..m / 2].to_vec();
        }
        ensure!(got_sw[..m / 2].iter().zip(&sw1).all(|(a, b)| a.to_bits() == b.to_bits()), "SWIGLU L={l} R={r} K={k}: row 0 of {nr} differs from 1 row");
        let (mut max_abs_sw, mut err_sw, mut ref_sw) = (0.0f32, 0.0f64, 0.0f64);
        for q in 0..nr {
            for row in 0..(m / 2) {
                let (mut vg, mut vu) = (0.0f32, 0.0f32);
                for j in 0..k {
                    let xv = x_host[q * k + j].to_f32();
                    vg += w_cpu[row * k + j] * xv;
                    vu += w_cpu[(m / 2 + row) * k + j] * xv;
                }
                let ref_v = (vg / (1.0 + (-vg).exp())) * vu;
                let g = got_sw[q * (m / 2) + row].to_f32();
                let d = g - ref_v;
                max_abs_sw = max_abs_sw.max(d.abs());
                err_sw += (d as f64) * (d as f64);
                ref_sw += (ref_v as f64) * (ref_v as f64);
            }
        }
        let rel_l2_sw = (err_sw / ref_sw.max(1e-30)).sqrt();
        ensure!(rel_l2_sw < 2e-3, "SWIGLU L={l} R={r} nr={nr} rel_l2={rel_l2_sw:.3e} max_abs={max_abs_sw:.3e}");
    }
    println!(
        "  PASS L={l:2} R={r} K={k} ({:.3} bpw packed): dequant bit-exact, Plain & SwiGlu verified for nr=1,4,8,9,16, row bits independent of nr",
        pw.effective_bpw()
    );
    Ok(())
}

fn time_us(stream: &Arc<Stream>, iters: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    for _ in 0..10 {
        f()?;
    }
    stream.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    let t0 = Instant::now();
    for _ in 0..iters {
        f()?;
    }
    stream.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    Ok(t0.elapsed().as_secs_f64() * 1e6 / iters as f64)
}

fn bench_shape(stream: &Arc<Stream>, label: &str, m: usize, k: usize, swiglu: bool) -> Result<()> {
    let ctx = ExecutionContext::new(stream.clone());
    let max_nr = 16usize;
    let x_dev: Tensor<f16> = cutile::api::zeros(&[max_nr, k]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
    let out_f32: Tensor<f32> = cutile::api::zeros(&[max_nr, m]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
    let out_f16: Tensor<f16> = cutile::api::zeros(&[max_nr, m / 2]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;

    // NVFP4 baseline tensors
    let w4_codes: Tensor<f4e2m1fnx2> = cutile::api::zeros(&[m, k / 2]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
    let w4_scales: Tensor<f8e4m3fn> = cutile::api::zeros(&[m, k / 16]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
    let w4 = W4 { codes: &w4_codes, scales: &w4_scales, g2: 1.0 };
    let nvfp4_bytes = m * (k / 2 + k / 16);

    // Packed trellis tensors for R = 7, 6, 5 (zero-filled is fine for memory/compute timing)
    let specs = [(16usize, 7usize), (12, 6), (16, 6), (14, 5)];
    let mut tweights = Vec::new();
    for &(l, r) in &specs {
        let spec = TrellisSpec::new(l, r)?;
        let ww = grout::glimmer::trellis::packed_words_per_block(spec)?;
        let nb = m * (k / BLOCK_LEN);
        let data: Tensor<u32> = cutile::api::zeros(&[nb * ww + 1]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
        tweights.push(PackedTrellisWeight { n: m, k, spec, w_words: ww, data: Arc::new(data) });
    }

    println!("\n=== {label} [{m} x {k}] ({}) ===", if swiglu { "SwiGlu" } else { "Plain" });
    println!("{:<22} {:>7} {:>8} {:>9} {:>9} {:>9} {:>9}", "Format", "bpw", "MiB", "nr=1 µs", "nr=4 µs", "nr=8 µs", "nr=16 µs");

    let nrs = [1usize, 4, 8, 16];
    let iters = 150;

    let mut nv_times = [0.0f64; 4];
    for (idx, &nr) in nrs.iter().enumerate() {
        let out = if swiglu { Out::SwiGlu(&out_f16) } else { Out::Plain(&out_f32) };
        nv_times[idx] = time_us(stream, iters, || simt_gemv::project(&ctx, w4, &x_dev, nr, out, false))?;
    }
    println!(
        "{:<22} {:>7.3} {:>8.1} {:>7.1} ({:>4.0}GB/s) {:>7.1}  {:>7.1}  {:>7.1}",
        "NVFP4 (W4A16)",
        4.500,
        nvfp4_bytes as f64 / (1024.0 * 1024.0),
        nv_times[0],
        nvfp4_bytes as f64 / (nv_times[0] * 1e3),
        nv_times[1],
        nv_times[2],
        nv_times[3],
    );

    for pw in &tweights {
        let mut ts = [0.0f64; 4];
        for (idx, &nr) in nrs.iter().enumerate() {
            let out = if swiglu { Out::SwiGlu(&out_f16) } else { Out::Plain(&out_f32) };
            ts[idx] = time_us(stream, iters, || pw.project(&ctx, &x_dev, nr, out, false))?;
        }
        let bytes = pw.byte_len();
        let name = format!("Trellis 3inst L={} R={}", pw.spec.l, pw.spec.r);
        println!(
            "{:<22} {:>7.3} {:>8.1} {:>7.1} ({:>4.0}GB/s, {:+.1}%) {:>7.1}  {:>7.1}  {:>7.1}",
            name,
            pw.effective_bpw(),
            bytes as f64 / (1024.0 * 1024.0),
            ts[0],
            bytes as f64 / (ts[0] * 1e3),
            (nv_times[0] / ts[0] - 1.0) * 100.0,
            ts[1],
            ts[2],
            ts[3],
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let ctx = CudaContext::new(0).context("CudaContext::new(0)")?;
    let stream = ctx.default_stream();

    println!("=== Verifying packed 3inst oxide-kernels MMA GEMV (Plain + SwiGlu) ===");
    for &(l, r) in &[(14, 5), (12, 6), (16, 6), (16, 7)] {
        // K = 512, gate|up's, and down's: the last has kernels of its own.
        for k in [512, HIDDEN, INTER] {
            verify_one(&stream, l, r, k)?;
        }
    }

    bench_shape(&stream, "mlp.gate_up", 2 * INTER, HIDDEN, true)?;
    bench_shape(&stream, "mlp.down", HIDDEN, INTER, false)?;
    Ok(())
}
