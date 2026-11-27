//! Tile <-> SIMT interop (`grout::inkling::simt`): cuTile kernels calling the
//! cuda-oxide tile library built by `simt/build.sh`. Skipped when the
//! library has not been built.

use anyhow::Result;
use cutile::api;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use cutile::tile_kernel::TileKernel;
use grout::inkling::kernels::route_topk;
use grout::inkling::simt::{simt_kernels, tilelib_path, with_tilelib};
use std::sync::Arc;

fn gpu() -> Option<Arc<Stream>> {
    if tilelib_path().is_none() {
        eprintln!("skipping: no SIMT tile library (run simt/build.sh)");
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

/// Deterministic values in [-scale, scale).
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
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow::anyhow!("{e:?}"))?))
}

#[test]
fn simt_relu_and_warp_sum() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let n = 4 * 128;
    let x = lcg(3, n, 4.0);
    let out = Arc::new(api::zeros::<f32>(&[n]).sync_on(&s)?);
    let sums = Arc::new(api::zeros::<f32>(&[n]).sync_on(&s)?);
    unsafe {
        simt_kernels::simt_probe(out.clone(), sums.clone(), up(&s, x.clone(), &[n])?)
            .grid(((n / 128) as u32, 1, 1))
            .compile_options(with_tilelib()?)
            .sync_on(&s)?;
    }
    let got = out.to_host_vec().sync_on(&s)?;
    let got_s = sums.to_host_vec().sync_on(&s)?;
    for i in 0..n {
        assert_eq!(got[i], x[i].max(0.0), "relu [{i}]");
        let w = i / 32 * 32;
        let want: f32 = x[w..w + 32].iter().sum();
        assert!((got_s[i] - want).abs() < 1e-4, "warp sum [{i}]: {} vs {want}", got_s[i]);
    }
    Ok(())
}

/// A foreign call in a kernel that waits on `gdc_wait_tko`, launched with
/// programmatic dependent launch right after the kernel producing its input.
#[test]
fn simt_call_under_pdl() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let n = 64 * 128;
    let x = lcg(5, n, 4.0);
    let xin = up(&s, x.clone(), &[n])?;
    let mid = Arc::new(api::zeros::<f32>(&[n]).sync_on(&s)?);
    let out = Arc::new(api::zeros::<f32>(&[n]).sync_on(&s)?);
    let sums = Arc::new(api::zeros::<f32>(&[n]).sync_on(&s)?);
    // Compile both outside the timed loop.
    unsafe {
        simt_kernels::simt_probe(mid.clone(), sums.clone(), xin.clone())
            .grid(((n / 128) as u32, 1, 1))
            .compile_options(with_tilelib()?)
            .sync_on(&s)?;
        simt_kernels::simt_probe_pdl(out.clone(), mid.clone())
            .grid(((n / 128) as u32, 1, 1))
            .compile_options(with_tilelib()?)
            .sync_on(&s)?;
    }
    let zero = vec![0.0f32; n];
    for _ in 0..20 {
        let ctx = ExecutionContext::new(s.clone());
        let zmid = up(&s, zero.clone(), &[n])?;
        // mid = relu(x), then out = relu(mid) + 1 under PDL, back to back.
        unsafe {
            simt_kernels::simt_probe(zmid.clone(), sums.clone(), xin.clone())
                .grid(((n / 128) as u32, 1, 1))
                .compile_options(with_tilelib()?)
                .execute(&ctx)?;
            simt_kernels::simt_probe_pdl(out.clone(), zmid.clone())
                .grid(((n / 128) as u32, 1, 1))
                .compile_options(with_tilelib()?)
                .programmatic_dependent_launch()
                .execute(&ctx)?;
        }
        s.synchronize().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        drop(ctx);
        let got = out.clone().to_host_vec().sync_on(&s)?;
        for i in 0..n {
            assert_eq!(got[i], x[i].max(0.0) + 1.0, "[{i}]");
        }
    }
    Ok(())
}

/// `route_topk_simt` against `route_topk`, bit for bit, on random logits and
/// on rows with many tied scores.
#[test]
fn route_topk_simt_is_bit_identical() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let t_len = 2048usize;
    let mut logits = lcg(21, t_len * 128, 6.0);
    // Ties: coarse values in some rows, and whole rows of one value.
    for t in (0..t_len).step_by(7) {
        for e in 0..128 {
            let v = &mut logits[t * 128 + e];
            *v = (*v * 2.0).round() / 2.0;
        }
    }
    for t in (3..t_len).step_by(97) {
        for e in 0..128 {
            logits[t * 128 + e] = 0.25;
        }
    }
    for (seed, bias_scale) in [(22u32, 0.3f32), (23, 0.0)] {
        let bias = lcg(seed, 128, bias_scale);
        let lg = up(&s, logits.clone(), &[t_len, 128])?;
        let b = up(&s, bias.clone(), &[128])?;
        let run = |simt: bool| -> Result<(Vec<i32>, Vec<f32>)> {
            let idx = Arc::new(api::zeros::<i32>(&[t_len, 8]).sync_on(&s)?);
            let w = Arc::new(api::zeros::<f32>(&[t_len, 8]).sync_on(&s)?);
            unsafe {
                if simt {
                    simt_kernels::route_topk_simt(idx.clone(), w.clone(), lg.clone(), b.clone(), 2.5)
                        .grid((t_len as u32, 1, 1))
                        .compile_options(with_tilelib()?)
                        .sync_on(&s)?;
                } else {
                    route_topk(idx.clone(), w.clone(), lg.clone(), b.clone(), 2.5)
                        .grid((t_len as u32, 1, 1))
                        .sync_on(&s)?;
                }
            }
            Ok((idx.to_host_vec().sync_on(&s)?, w.to_host_vec().sync_on(&s)?))
        };
        let (ti, tw) = run(false)?;
        let (si, sw) = run(true)?;
        for i in 0..t_len * 8 {
            assert_eq!(si[i], ti[i], "bias {seed}: ids [{}][{}]", i / 8, i % 8);
            assert_eq!(sw[i].to_bits(), tw[i].to_bits(), "bias {seed}: weight [{}][{}]", i / 8, i % 8);
        }
    }
    Ok(())
}
