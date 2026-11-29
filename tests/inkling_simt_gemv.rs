//! Whole-SIMT decode GEMVs (`grout::inkling::simt_gemv`) against the cuTile
//! kernels they replace: same inputs, outputs equal up to summation order
//! (f32) or one f16 rounding of that (the expert activations). Skipped when
//! grout was built without the cuda-oxide PTX (the `oxide-kernels` feature).

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, f4e2m1fnx2, f8e4m3fn, f8e8m0fnu};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use cutile::tile_kernel::TileKernel;
use grout::inkling::kernels::{gemv_q8, moe_down_mxfp8, moe_down_nvfp4, moe_up_mxfp8, moe_up_nvfp4};
use grout::inkling::simt::ptx;
use grout::inkling::simt_gemv::{self, ExpertPtrs, Q8Kernel};
use std::sync::Arc;

fn gpu() -> Option<Arc<Stream>> {
    if ptx().is_none() {
        eprintln!("skipping: no cuda-oxide PTX (built without the oxide-kernels feature)");
        return None;
    }
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            eprintln!("skipping: no CUDA device");
            None
        }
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

fn bytes(seed: u32, n: usize) -> Vec<u8> {
    lcg(seed, n, 1.0).into_iter().map(|v| ((v + 1.0) * 127.5) as u8).collect()
}

fn up<T: cutile::DType + Send + Sync + Clone + 'static>(
    s: &Arc<Stream>,
    v: Vec<T>,
    shape: &[usize],
) -> Result<Arc<Tensor<T>>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
}

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

/// max |a - b| / max |b|.
fn rel(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().map(|v| v.abs()).fold(0.0, f32::max).max(1e-30);
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) / scale
}

#[test]
fn simt_gemv_q8_matches_tile() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    // Model shapes, plus a row count that is no multiple of any CTA's rows.
    for (m, k) in [(1056usize, 2304usize), (2304, 3072), (6552, 2304), (1001, 2304), (128, 2304)] {
        let wf = lcg(1, m * k, 0.05);
        let (q, sc) = grout::inkling::weights::quantize_q8_0(&wf, k);
        let wq = up(&s, q, &[m, k])?;
        let ws = up(&s, sc, &[m, k / 32])?;
        let rows = 3usize;
        let x = up(&s, lcg(2, rows * k, 1.0).into_iter().map(f16::from_f32).collect(), &[rows, k])?;
        let (x_row, out_row) = (2usize, 1usize);
        let out_t = Arc::new(api::zeros::<f32>(&[2, m]).sync_on(&s)?);
        let br = 16usize;
        unsafe {
            gemv_q8(&*out_t, &*x, &*wq, &*ws, x_row as i32, out_row as i32, (k / 256) as i32)
                .generics(vec![br.to_string(), "256".into(), "8".into(), "2".into()])
                .grid((m.div_ceil(br) as u32, 1, 1))
                .sync_on(&s)?;
        }
        let want = out_t.clone().to_host_vec().sync_on(&s)?;
        for kern in Q8Kernel::ALL {
            if k % (16 * kern.lanes_per_row() as usize) != 0 {
                continue;
            }
            for warps in [1u32, 4] {
                let out = Arc::new(api::zeros::<f32>(&[2, m]).sync_on(&s)?);
                let ctx = ExecutionContext::new(s.clone());
                unsafe {
                    simt_gemv::gemv_q8(
                        &ctx, kern, dptr(&out), dptr(&x), dptr(&wq), dptr(&ws), m, k, x_row, out_row, warps,
                        false,
                    )?;
                }
                s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
                drop(ctx);
                let got = out.to_host_vec().sync_on(&s)?;
                assert!(got[..m].iter().all(|&v| v == 0.0), "{m}x{k} {kern:?}: wrote outside out_row");
                let r = rel(&got[m..], &want[m..]);
                assert!(r < 2e-6, "{m}x{k} {kern:?} w{warps}: rel err {r}");
            }
        }
    }
    Ok(())
}

/// Expert GEMVs for `n_tok` tokens x 8 assignments in a permuted order.
fn moe_case(s: &Arc<Stream>, n_tok: usize, warps: u32) -> Result<()> {
    const E: usize = 128;
    const H: usize = 2304;
    const I: usize = 1152;
    const TOPK: usize = 8;
    let (ur, dr) = (2 * I, H);
    let na = n_tok * TOPK;
    let w13 = up(s, bytes(1, E * ur * H / 2), &[E * ur * H / 2])?
        .reinterpret::<f4e2m1fnx2>(&[E * ur, H / 2])
        .map_err(|e| anyhow!("{e:?}"))?;
    let scb = |seed, n| -> Vec<u8> { lcg(seed, n, 8.0).into_iter().map(|v| (56.0 + v) as u8).collect() };
    let s13 = up(s, scb(2, E * ur * H / 16), &[E * ur * H / 16])?
        .reinterpret::<f8e4m3fn>(&[E * ur, H / 16])
        .map_err(|e| anyhow!("{e:?}"))?;
    let w2 = up(s, bytes(3, E * dr * I / 2), &[E * dr * I / 2])?
        .reinterpret::<f4e2m1fnx2>(&[E * dr, I / 2])
        .map_err(|e| anyhow!("{e:?}"))?;
    let s2 = up(s, scb(4, E * dr * I / 16), &[E * dr * I / 16])?
        .reinterpret::<f8e4m3fn>(&[E * dr, I / 16])
        .map_err(|e| anyhow!("{e:?}"))?;
    let g = up(s, lcg(5, E, 0.005).into_iter().map(|v| 0.01 + v).collect(), &[E])?;
    // MXFP8: finite e4m3 (bit 3 clear excludes 0x7f/0xff), scales 2^-9..2^-6.
    let w13m = up(s, bytes(6, E * ur * H).into_iter().map(|b| b & 0xf7).collect(), &[E * ur * H])?
        .reinterpret::<f8e4m3fn>(&[E * ur, H])
        .map_err(|e| anyhow!("{e:?}"))?;
    let s13m = up(s, bytes(7, E * ur * H / 32).into_iter().map(|b| 118 + b % 4).collect(), &[E * ur * H / 32])?
        .reinterpret::<f8e8m0fnu>(&[E * ur, H / 32])
        .map_err(|e| anyhow!("{e:?}"))?;
    let w2m = up(s, bytes(8, E * dr * I).into_iter().map(|b| b & 0xf7).collect(), &[E * dr * I])?
        .reinterpret::<f8e4m3fn>(&[E * dr, I])
        .map_err(|e| anyhow!("{e:?}"))?;
    let s2m = up(s, bytes(9, E * dr * I / 32).into_iter().map(|b| 118 + b % 4).collect(), &[E * dr * I / 32])?
        .reinterpret::<f8e8m0fnu>(&[E * dr, I / 32])
        .map_err(|e| anyhow!("{e:?}"))?;
    let x = up(s, lcg(10, n_tok * H, 1.0).into_iter().map(f16::from_f32).collect(), &[n_tok, H])?;
    // Reversed order; expert ids with repeats.
    let order = up(s, (0..na as i32).rev().collect(), &[na])?;
    let idx = up(s, (0..na).map(|i| ((i * 37 + i / 3) % E) as i32).collect(), &[na])?;
    let act16 = |t: &Arc<Tensor<f16>>| -> Result<Vec<f32>> {
        Ok(t.clone().to_host_vec().sync_on(s)?.into_iter().map(|h| h.to_f32()).collect())
    };
    for fmt in 0..2 {
        let act_t = Arc::new(api::zeros::<f16>(&[na, I]).sync_on(s)?);
        let out_t = Arc::new(api::zeros::<f32>(&[na, H]).sync_on(s)?);
        unsafe {
            if fmt == 0 {
                moe_up_nvfp4(&*act_t, &*x, &*order, &*idx, &*w13, &*s13, &*g, 8, (ur / 64) as i32, (H / 256) as i32, 4.0, 25.0)
                    .generics(vec!["64".into(), "32".into(), "256".into(), "128".into(), "16".into(), "2".into()])
                    .grid((na as u32, (ur / 64) as u32, 1))
                    .sync_on(s)?;
                moe_down_nvfp4(&*out_t, &*act_t, &*order, &*idx, &*w2, &*s2, &*g, (dr / 128) as i32, (I / 64) as i32)
                    .generics(vec!["128".into(), "64".into(), "32".into(), "4".into(), "2".into()])
                    .grid((na as u32, (dr / 128) as u32, 1))
                    .sync_on(s)?;
            } else {
                moe_up_mxfp8(&*act_t, &*x, &*order, &*idx, &*w13m, &*s13m, 8, (ur / 64) as i32, (H / 256) as i32, 4.0, 25.0)
                    .generics(vec!["64".into(), "32".into(), "256".into(), "8".into(), "2".into()])
                    .grid((na as u32, (ur / 64) as u32, 1))
                    .sync_on(s)?;
                moe_down_mxfp8(&*out_t, &*act_t, &*order, &*idx, &*w2m, &*s2m, (dr / 128) as i32, (I / 64) as i32)
                    .generics(vec!["128".into(), "64".into(), "2".into(), "2".into()])
                    .grid((na as u32, (dr / 128) as u32, 1))
                    .sync_on(s)?;
            }
        }
        let want_act = act16(&act_t)?;
        let want_out = out_t.clone().to_host_vec().sync_on(s)?;
        let (exu, exd) = if fmt == 0 {
            (
                ExpertPtrs::Nvfp4 { w: dptr(&w13), s: dptr(&s13), g: dptr(&g) },
                ExpertPtrs::Nvfp4 { w: dptr(&w2), s: dptr(&s2), g: dptr(&g) },
            )
        } else {
            (ExpertPtrs::Mxfp8 { w: dptr(&w13m), s: dptr(&s13m) }, ExpertPtrs::Mxfp8 { w: dptr(&w2m), s: dptr(&s2m) })
        };
        // Up on the same input; down on the tile up's activations.
        let act = Arc::new(api::zeros::<f16>(&[na, I]).sync_on(s)?);
        let out = Arc::new(api::zeros::<f32>(&[na, H]).sync_on(s)?);
        let ctx = ExecutionContext::new(s.clone());
        unsafe {
            simt_gemv::moe_up(
                &ctx, exu, dptr(&act), dptr(&x), dptr(&idx), na, 8, ur, H, 4.0, 25.0, warps, false,
            )?;
            simt_gemv::moe_down(&ctx, exd, dptr(&out), dptr(&act_t), dptr(&idx), na, dr, I, warps, false)?;
        }
        s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        drop(ctx);
        let got_act = act16(&act)?;
        let got_out = out.to_host_vec().sync_on(s)?;
        let ra = rel(&got_act, &want_act);
        let ro = rel(&got_out, &want_out);
        eprintln!("fmt {fmt} tokens {n_tok} w{warps}: up rel {ra:.2e}, down rel {ro:.2e}");
        // f16 activations: one rounding apart where the f32 sums differ.
        assert!(ra < 2e-3, "fmt {fmt} t{n_tok} w{warps}: up rel err {ra}");
        assert!(ro < 2e-6, "fmt {fmt} t{n_tok} w{warps}: down rel err {ro}");
    }
    Ok(())
}

#[test]
fn simt_moe_gemvs_match_tile() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for (n_tok, warps) in [(1usize, 4u32), (1, 2), (3, 8)] {
        moe_case(&s, n_tok, warps)?;
    }
    Ok(())
}
