//! Dequant-free Q8_0 dense kernels for short prefill chunks
//! (`grout::inkling::simt_dense`, `gemm_q8d_mma_*`) against what they replace:
//! `q8_dequant` followed by the f16 x f16 -> f32 GEMM, computed on the host
//! in f64 from the same f16 weights (so the only difference allowed is f32
//! summation order), and against cuBLAS on the dequantized weights.
//! Skipped when grout was built without the cuda-oxide PTX.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use cutile::tile_kernel::TileKernel;
use grout::inkling::kernels::q8_dequant;
use grout::inkling::simt::ptx;
use grout::inkling::simt_dense::{Q8d, gemm_q8d};
use std::sync::Arc;

#[path = "../src/cublas.rs"]
#[allow(dead_code)]
mod cublas;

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

fn sync(s: &Arc<Stream>) -> Result<()> {
    s.synchronize().map_err(|e| anyhow!("{e:?}"))
}

/// Every variant, at row counts across its range and at offset rows, against
/// the host product of the `q8_dequant` weights (bit-exact weights: the
/// device `q8_dequant` output is compared too) and against cuBLAS on them.
/// Each output must also be the same whatever the row count (a row's sum
/// does not depend on the chunk length).
#[test]
fn q8d_matches_dequant_gemm() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for (m, k) in [
        (1056usize, 2304usize),
        (2304, 3072),
        (6552, 2304),
        (1001, 2304),
    ] {
        let wf = lcg(1, m * k, 0.05);
        let (q, sc) = grout::inkling::weights::quantize_q8_0(&wf, k);
        // Host dequant, as q8_dequant: f16(f32(q) * f32(s)).
        let wdq_host: Vec<f16> = (0..m * k)
            .map(|i| f16::from_f32(q[i] as f32 * sc[i / 32].to_f32()))
            .collect();
        let wq = up(&s, q, &[m, k])?;
        let ws = up(&s, sc, &[m, k / 32])?;
        let wdq = up(&s, vec![f16::ZERO; m * k], &[m, k])?;
        let rows = 72usize;
        let xh: Vec<f16> = lcg(2, rows * k, 1.0)
            .into_iter()
            .map(f16::from_f32)
            .collect();
        let x = up(&s, xh.clone(), &[rows, k])?;
        let ctx = ExecutionContext::new(s.clone());
        unsafe {
            q8_dequant(&*wdq, &*wq, &*ws)
                .generics(vec!["64".into(), "128".into(), "4".into()])
                .grid((m.div_ceil(64) as u32, (k / 128) as u32, 1))
                .execute(&ctx)
        }
        .map_err(|e| anyhow!("q8_dequant: {e:?}"))?;
        sync(&s)?;
        let got_dq = wdq.clone().to_host_vec().sync_on(&s)?;
        assert!(
            got_dq
                .iter()
                .zip(&wdq_host)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "host dequant != q8_dequant"
        );
        let (x0, o0) = (5usize, 3usize);
        for v in Q8d::ALL {
            let mut prev: Option<(usize, Vec<f32>)> = None;
            for nr in [1usize, 9, 16, 23, 32, 41, 64] {
                if nr > 8 * v.nt as usize {
                    continue;
                }
                let out = up(&s, vec![f32::NAN; (o0 + 64) * m], &[o0 + 64, m])?;
                unsafe {
                    gemm_q8d(
                        &ctx,
                        v,
                        dptr(&out),
                        dptr(&x),
                        dptr(&wq),
                        dptr(&ws),
                        m,
                        k,
                        nr,
                        x0,
                        o0,
                        false,
                    )?
                };
                sync(&s)?;
                let got = out.clone().to_host_vec().sync_on(&s)?;
                // cuBLAS on the dequantized weights, same rows.
                let cb = up(&s, vec![0f32; nr * m], &[nr, m])?;
                unsafe {
                    cublas::gemm_f16_f32out_raw(
                        &ctx,
                        dptr(&wdq),
                        dptr(&x) + (x0 * k * 2) as u64,
                        dptr(&cb),
                        m,
                        nr,
                        k,
                    )?
                };
                sync(&s)?;
                let cbh = cb.clone().to_host_vec().sync_on(&s)?;
                let mut err = 0f64;
                let mut err_cb = 0f64;
                let mut scale = 0f64;
                for j in 0..nr {
                    // Every 7th weight row (host time), all chunk rows.
                    for r in (0..m).step_by(7) {
                        let mut want = 0f64;
                        for kk in 0..k {
                            want += wdq_host[r * k + kk].to_f64() * xh[(x0 + j) * k + kk].to_f64();
                        }
                        let g = got[(o0 + j) * m + r] as f64;
                        scale = scale.max(want.abs());
                        err = err.max((g - want).abs());
                        err_cb = err_cb.max((cbh[j * m + r] as f64 - want).abs());
                    }
                }
                // Rows outside the chunk are untouched.
                assert!(
                    got[..o0 * m].iter().all(|v| v.is_nan()),
                    "{} wrote below out_row0",
                    v.name()
                );
                assert!(
                    got[(o0 + nr) * m..].iter().all(|v| v.is_nan()),
                    "{} wrote past nr = {nr}",
                    v.name()
                );
                // f32 accumulation over K = 2304-3072: a few f32 ulps of the
                // largest output, the same order as cuBLAS's own error.
                assert!(
                    err <= 4.0 * err_cb.max(scale * 1e-6),
                    "{} {m}x{k} nr {nr}: max err {err:.3e} (cuBLAS {err_cb:.3e}, scale {scale:.3e})",
                    v.name()
                );
                if let Some((pn, p)) = &prev {
                    let n = (*pn).min(nr);
                    for j in 0..n {
                        for r in 0..m {
                            assert_eq!(
                                p[(o0 + j) * m + r].to_bits(),
                                got[(o0 + j) * m + r].to_bits(),
                                "{} row {j} differs between {pn} and {nr} rows",
                                v.name()
                            );
                        }
                    }
                }
                prev = Some((nr, got));
            }
        }
    }
    Ok(())
}
