//! Speculative-verify SIMT kernels (`grout::inkling::simt_verify`) against
//! the decode kernels a verify row should match: the multi-row Q8_0 GEMMs
//! against the SIMT decode GEMV run once per row, and the
//! expert-deduplicated MoE GEMVs against the per-assignment SIMT GEMVs.
//! Skipped when grout was built without the cuda-oxide PTX.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, f4e2m1fnx2, f8e4m3fn, f8e8m0fnu};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use grout::inkling::simt::ptx;
use grout::inkling::simt_gemv::{self, ExpertPtrs};
use grout::inkling::simt_verify::{self, Q8Mma, Q8Rows};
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

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().map(|v| v.abs()).fold(0.0, f32::max).max(1e-30);
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) / scale
}

fn sync(s: &Arc<Stream>) -> Result<()> {
    s.synchronize().map_err(|e| anyhow!("{e:?}"))
}

#[test]
fn verify_q8_rows_match_decode_gemv() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for (m, k) in [(1056usize, 2304usize), (2304, 3072), (6552, 2304), (1001, 2304)] {
        let wf = lcg(1, m * k, 0.05);
        let (q, sc) = grout::inkling::weights::quantize_q8_0(&wf, k);
        let wq = up(&s, q, &[m, k])?;
        let ws = up(&s, sc, &[m, k / 32])?;
        let x = up(&s, lcg(2, 20 * k, 1.0).into_iter().map(f16::from_f32).collect(), &[20, k])?;
        let (kern1, w1) = simt_gemv::q8_choice(m, k);
        for nr in [2usize, 3, 5, 8, 13, 16] {
            let (x0, o0) = (3usize, 2usize);
            // Reference: the decode GEMV, one launch per row.
            let want_t = Arc::new(api::zeros::<f32>(&[20, m]).sync_on(&s)?);
            let ctx = ExecutionContext::new(s.clone());
            for j in 0..nr {
                unsafe {
                    simt_gemv::gemv_q8(&ctx, kern1, dptr(&want_t), dptr(&x), dptr(&wq), dptr(&ws), m, k, x0 + j, o0 + j, w1, false)?;
                }
            }
            sync(&s)?;
            drop(ctx);
            let want = want_t.to_host_vec().sync_on(&s)?;
            let check = |got: &[f32], what: &str, tol: f32| {
                assert!(got[..o0 * m].iter().chain(&got[(o0 + nr) * m..]).all(|&v| v == 0.0), "{what}: wrote outside its rows");
                let r = rel(&got[o0 * m..(o0 + nr) * m], &want[o0 * m..(o0 + nr) * m]);
                assert!(r <= tol, "{what}: rel err {r}");
            };
            for kern in Q8Mma::ALL {
                if (k / 32) % kern.w as usize != 0 || 8 * (kern.nt as usize) < nr {
                    continue;
                }
                let out = Arc::new(api::zeros::<f32>(&[20, m]).sync_on(&s)?);
                let ctx = ExecutionContext::new(s.clone());
                unsafe { simt_verify::gemm_q8_mma(&ctx, kern, dptr(&out), dptr(&x), dptr(&wq), dptr(&ws), m, k, nr, x0, o0, false)? };
                sync(&s)?;
                drop(ctx);
                // Exact products, f32 sums in another order.
                check(&out.to_host_vec().sync_on(&s)?, &format!("{m}x{k} {} {nr} rows", kern.name()), 3e-6);
            }
            for kern in Q8Rows::ALL {
                if kern.lpr != kern1.lanes_per_row() || k % (16 * kern.lpr as usize) != 0 || (kern.mr as usize) < nr {
                    continue;
                }
                let out = Arc::new(api::zeros::<f32>(&[20, m]).sync_on(&s)?);
                let ctx = ExecutionContext::new(s.clone());
                unsafe { simt_verify::gemm_q8_rows(&ctx, kern, dptr(&out), dptr(&x), dptr(&wq), dptr(&ws), m, k, nr, x0, o0, 2, false)? };
                sync(&s)?;
                drop(ctx);
                // Same lanes per row as decode: the same arithmetic.
                check(&out.to_host_vec().sync_on(&s)?, &format!("{m}x{k} {} {nr} rows", kern.name()), 0.0);
            }
        }
    }
    Ok(())
}

/// Dedup expert GEMVs for `n_tok` tokens: token `t` routes to experts
/// `(t * 3 + j * 11) % 32` (j < 8, distinct per token, shared across
/// tokens), plus expert 5 for every token when `all5` (so one expert has
/// more than 4 tokens).
fn dedup_case(s: &Arc<Stream>, n_tok: usize, all5: bool) -> Result<()> {
    const E: usize = 128;
    const H: usize = 2304;
    const I: usize = 1152;
    const TOPK: usize = 8;
    let (ur, dr) = (2 * I, H);
    let na = n_tok * TOPK;
    let nt = if n_tok <= 8 { 8 } else { 16 };
    let scb = |seed, n| -> Vec<u8> { lcg(seed, n, 8.0).into_iter().map(|v| (56.0 + v) as u8).collect() };
    let w13 = up(s, bytes(1, E * ur * H / 2), &[E * ur * H / 2])?.reinterpret::<f4e2m1fnx2>(&[E * ur, H / 2]).map_err(|e| anyhow!("{e:?}"))?;
    let s13 = up(s, scb(2, E * ur * H / 16), &[E * ur * H / 16])?.reinterpret::<f8e4m3fn>(&[E * ur, H / 16]).map_err(|e| anyhow!("{e:?}"))?;
    let w2 = up(s, bytes(3, E * dr * I / 2), &[E * dr * I / 2])?.reinterpret::<f4e2m1fnx2>(&[E * dr, I / 2]).map_err(|e| anyhow!("{e:?}"))?;
    let s2 = up(s, scb(4, E * dr * I / 16), &[E * dr * I / 16])?.reinterpret::<f8e4m3fn>(&[E * dr, I / 16]).map_err(|e| anyhow!("{e:?}"))?;
    let g = up(s, lcg(5, E, 0.005).into_iter().map(|v| 0.01 + v).collect(), &[E])?;
    let w13m = up(s, bytes(6, E * ur * H).into_iter().map(|b| b & 0xf7).collect(), &[E * ur * H])?.reinterpret::<f8e4m3fn>(&[E * ur, H]).map_err(|e| anyhow!("{e:?}"))?;
    let s13m = up(s, bytes(7, E * ur * H / 32).into_iter().map(|b| 118 + b % 4).collect(), &[E * ur * H / 32])?.reinterpret::<f8e8m0fnu>(&[E * ur, H / 32]).map_err(|e| anyhow!("{e:?}"))?;
    let w2m = up(s, bytes(8, E * dr * I).into_iter().map(|b| b & 0xf7).collect(), &[E * dr * I])?.reinterpret::<f8e4m3fn>(&[E * dr, I]).map_err(|e| anyhow!("{e:?}"))?;
    let s2m = up(s, bytes(9, E * dr * I / 32).into_iter().map(|b| 118 + b % 4).collect(), &[E * dr * I / 32])?.reinterpret::<f8e8m0fnu>(&[E * dr, I / 32]).map_err(|e| anyhow!("{e:?}"))?;
    let x = up(s, lcg(10, n_tok * H, 1.0).into_iter().map(f16::from_f32).collect(), &[n_tok, H])?;
    let ids: Vec<i32> = (0..na)
        .map(|a| {
            let (t, j) = (a / TOPK, a % TOPK);
            if all5 && j == 0 { 5 } else { ((t * 3 + j * 11) % 32 + if all5 { 40 } else { 0 }) as i32 }
        })
        .collect();
    let idx = up(s, ids.clone(), &[na])?;
    let first = |e: i32| ids.iter().position(|&v| v == e).unwrap();
    let act16 = |t: &Arc<Tensor<f16>>| -> Result<Vec<f32>> {
        Ok(t.clone().to_host_vec().sync_on(s)?.into_iter().map(|h| h.to_f32()).collect())
    };
    for fmt in 0..2 {
        let (exu, exd) = if fmt == 0 {
            (
                ExpertPtrs::Nvfp4 { w: dptr(&w13), s: dptr(&s13), g: dptr(&g) },
                ExpertPtrs::Nvfp4 { w: dptr(&w2), s: dptr(&s2), g: dptr(&g) },
            )
        } else {
            (ExpertPtrs::Mxfp8 { w: dptr(&w13m), s: dptr(&s13m) }, ExpertPtrs::Mxfp8 { w: dptr(&w2m), s: dptr(&s2m) })
        };
        // Reference: per-assignment GEMVs (identity order).
        let act_r = Arc::new(api::zeros::<f16>(&[na, I]).sync_on(s)?);
        let out_r = Arc::new(api::zeros::<f32>(&[na, H]).sync_on(s)?);
        let act_d = Arc::new(api::zeros::<f16>(&[na * nt, I]).sync_on(s)?);
        let out_d = Arc::new(api::zeros::<f32>(&[na * nt, H]).sync_on(s)?);
        let ctx = ExecutionContext::new(s.clone());
        unsafe {
            simt_gemv::moe_up(&ctx, exu, dptr(&act_r), dptr(&x), dptr(&idx), na, TOPK, ur, H, 4.0, 25.0, 2, false)?;
            simt_gemv::moe_down(&ctx, exd, dptr(&out_r), dptr(&act_r), dptr(&idx), na, dr, I, 2, false)?;
            simt_verify::moe_dedup_up(&ctx, exu, dptr(&act_d), dptr(&x), dptr(&idx), na, TOPK, nt, H, I, 4.0, 25.0, false)?;
            simt_verify::moe_dedup_down(&ctx, exd, dptr(&out_d), dptr(&act_d), dptr(&idx), na, TOPK, nt, H, I, false)?;
        }
        sync(s)?;
        drop(ctx);
        let (ar, or) = (act16(&act_r)?, out_r.to_host_vec().sync_on(s)?);
        let (ad, od) = (act16(&act_d)?, out_d.to_host_vec().sync_on(s)?);
        for a in 0..na {
            let row = first(ids[a]) * nt + a / TOPK;
            assert_eq!(&ad[row * I..(row + 1) * I], &ar[a * I..(a + 1) * I], "fmt {fmt} t{n_tok}: up of assignment {a}");
            // Down from the dedup activations, which equal the reference's.
            assert_eq!(&od[row * H..(row + 1) * H], &or[a * H..(a + 1) * H], "fmt {fmt} t{n_tok}: down of assignment {a}");
        }
        if fmt == 0 && grout::inkling::simt::ptx().is_some() {
            // Streaming tensor-core dedup GEMMs: as the MMA kernels below.
            for nb in 0..2usize {
                for warps in [2u32, 4, 8] {
                    let act_m = Arc::new(api::zeros::<f16>(&[na * nt, I]).sync_on(s)?);
                    let out_m = Arc::new(api::zeros::<f32>(&[na * nt, H]).sync_on(s)?);
                    let ctx = ExecutionContext::new(s.clone());
                    unsafe {
                        simt_verify::moe_mma2(&ctx, nb, warps, true, exu, dptr(&act_m), dptr(&x), dptr(&idx), na, TOPK, nt, H, I, 4.0, 25.0, false)?;
                        simt_verify::moe_mma2(&ctx, nb, warps, false, exd, dptr(&out_m), dptr(&act_d), dptr(&idx), na, TOPK, nt, H, I, 0.0, 0.0, false)?;
                    }
                    sync(s)?;
                    drop(ctx);
                    let (am, om) = (act16(&act_m)?, out_m.to_host_vec().sync_on(s)?);
                    for a in 0..na {
                        let row = first(ids[a]) * nt + a / TOPK;
                        let (gu, ru) = (&am[row * I..(row + 1) * I], &ar[a * I..(a + 1) * I]);
                        let peak = ru.iter().fold(0f32, |m, v| m.max(v.abs()));
                        let err = gu.iter().zip(ru).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                        assert!(err <= 2e-3 * peak + 1e-6, "mma2 nb{nb} w{warps} t{n_tok}: up of assignment {a}: err {err} peak {peak}");
                        let (gd, rd) = (&om[row * H..(row + 1) * H], &or[a * H..(a + 1) * H]);
                        let peak = rd.iter().fold(0f32, |m, v| m.max(v.abs()));
                        let err = gd.iter().zip(rd).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                        assert!(err <= 1e-5 * peak + 1e-7, "mma2 nb{nb} w{warps} t{n_tok}: down of assignment {a}: err {err} peak {peak}");
                    }
                }
            }
            // Tensor-core dedup GEMMs: exact products, f32 sums in another
            // order. Up within an f16 ulp or so; down on the SIMT dedup
            // activations within f32 rounding.
            let act_m = Arc::new(api::zeros::<f16>(&[na * nt, I]).sync_on(s)?);
            let out_m = Arc::new(api::zeros::<f32>(&[na * nt, H]).sync_on(s)?);
            let ctx = ExecutionContext::new(s.clone());
            unsafe {
                simt_verify::moe_mma_up(&ctx, exu, dptr(&act_m), dptr(&x), dptr(&idx), na, TOPK, nt, H, I, 4.0, 25.0, false)?;
                simt_verify::moe_mma_down(&ctx, exd, dptr(&out_m), dptr(&act_d), dptr(&idx), na, TOPK, nt, H, I, false)?;
            }
            sync(s)?;
            drop(ctx);
            let (am, om) = (act16(&act_m)?, out_m.to_host_vec().sync_on(s)?);
            for a in 0..na {
                let row = first(ids[a]) * nt + a / TOPK;
                let (gu, ru) = (&am[row * I..(row + 1) * I], &ar[a * I..(a + 1) * I]);
                let peak = ru.iter().fold(0f32, |m, v| m.max(v.abs()));
                let err = gu.iter().zip(ru).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                assert!(err <= 2e-3 * peak + 1e-6, "mma t{n_tok}: up of assignment {a}: err {err} peak {peak}");
                let (gd, rd) = (&om[row * H..(row + 1) * H], &or[a * H..(a + 1) * H]);
                let peak = rd.iter().fold(0f32, |m, v| m.max(v.abs()));
                let err = gd.iter().zip(rd).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                assert!(err <= 1e-5 * peak + 1e-7, "mma t{n_tok}: down of assignment {a}: err {err} peak {peak}");
            }
        }
    }
    Ok(())
}

#[test]
fn verify_dedup_moe_matches_per_assignment() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for (n_tok, all5) in [(2usize, false), (4, false), (5, true), (8, true), (16, true)] {
        dedup_case(&s, n_tok, all5)?;
    }
    Ok(())
}
