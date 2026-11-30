//! Tile <-> SIMT interop (`grout::inkling::simt`): cuTile kernels calling the
//! cuda-oxide tile library built by the dev helper `simt/build.sh` (skipped
//! when it has not been built), and the fused whole-row SIMT kernels from the
//! embedded cuda-oxide PTX (skipped without it).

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
    device()
}

fn device() -> Option<Arc<Stream>> {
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
    let got = out.clone().to_host_vec().sync_on(&s)?;
    let got_s = sums.clone().to_host_vec().sync_on(&s)?;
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
            Ok((idx.clone().to_host_vec().sync_on(&s)?, w.clone().to_host_vec().sync_on(&s)?))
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

// ---- fused whole-row SIMT kernels (GROUT_INKLING_FUSE) vs their tile chains --

mod fused {
    use super::*;
    use cutile::core::f16;
    use cutile::cuda_async::device_operation::ExecutionContext;
    use grout::inkling::kernels::{
        depth_attn_rows, hidden_conv, kv_conv_cache, moe_combine, msg_gate_apply_rows, msg_gate_down_rows, q_post, rel_table,
        rms_norm_f16out,
    };
    use grout::inkling::simt::{self, Slots};

    const H: usize = 2304;
    const SLOTS: usize = 24;
    const TM: usize = 8;
    const NCH: u32 = 9;
    const EPS: f32 = 1.0e-5;

    fn ready() -> Option<(Arc<Stream>, ExecutionContext)> {
        if simt::ptx().is_none() {
            eprintln!("skipping: no cuda-oxide PTX (built without the oxide-kernels feature)");
            return None;
        }
        let s = device()?;
        let ctx = ExecutionContext::new(s.clone());
        Some((s, ctx))
    }

    /// Slot buffer `[SLOTS * TM, H]` (+ its `[SLOTS, TM, H]` view) and `xin`.
    struct Bufs {
        st: Arc<Tensor<f32>>,
        st3: Arc<Tensor<f32>>,
        xin: Arc<Tensor<f16>>,
    }

    fn bufs_from(s: &Arc<Stream>, v: Vec<f32>) -> Result<Bufs> {
        let st = up(s, v, &[SLOTS * TM, H])?;
        let st3 = st.reinterpret::<f32>(&[SLOTS, TM, H]).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let xin = Arc::new(api::zeros::<f16>(&[3 * TM, H]).sync_on(s)?);
        Ok(Bufs { st, st3, xin })
    }

    fn bufs(s: &Arc<Stream>, seed: u32) -> Result<Bufs> {
        // States of different scales, as block states grow with depth.
        let mut v = lcg(seed, SLOTS * TM * H, 1.0);
        for (i, x) in v.iter_mut().enumerate() {
            *x *= 1.0 + ((i / (TM * H)) % 5) as f32;
        }
        bufs_from(s, v)
    }

    fn slots(b: &Bufs) -> Slots<'_> {
        Slots { st: &b.st, xin: &b.xin, t_max: TM }
    }

    fn rel_err(a: &[f32], b: &[f32]) -> f32 {
        let scale = b.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-30);
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) / scale
    }

    /// Worst error of f16 `a` against `b` in units of `b`'s f16 ulp, where
    /// small values (below 2e-3 of the row's largest) count their absolute
    /// error against that floor instead: a few f32 ulps of the inputs move
    /// tiny outputs by several of their own f16 ulps.
    fn f16_ulps(a: &[f16], b: &[f16]) -> f32 {
        let scale = b.iter().fold(0.0f32, |m, x| m.max(x.to_f32().abs()));
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                let (x, y) = (x.to_f32(), y.to_f32());
                let ulp = (y.abs().max(2e-3 * scale) * f32::powi(2.0, -10)).max(f32::powi(2.0, -24));
                (x - y).abs() / ulp
            })
            .fold(0.0, f32::max)
    }

    /// Verify's conv history written by a fused kernel (`hist` `[19, c]`):
    /// rows 0..3 the state before the chunk, then the chunk's `t` inputs.
    fn check_hist(hist: &[f32], old: &[f32], src: &[f32], c: usize, t: usize, tag: &str) {
        assert_eq!(&hist[..3 * c], &old[..3 * c], "{tag}: history state rows");
        assert_eq!(&hist[3 * c..(3 + t) * c], &src[..t * c], "{tag}: history input rows");
    }

    fn p<T: cutile::DType>(t: &Tensor<T>) -> u64 {
        t.device_pointer().cu_deviceptr()
    }

    fn rows(v: &[f32], slot: usize, t: usize) -> Vec<f32> {
        v[slot * TM * H..(slot * TM + t) * H].to_vec()
    }

    #[allow(clippy::too_many_arguments)]
    fn tile_depth(
        ctx: &ExecutionContext,
        b: &Bufs,
        queries: &Arc<Tensor<f32>>,
        q0: usize,
        mask: u32,
        partial: usize,
        out0: usize,
        t: usize,
    ) -> Result<()> {
        let w = Arc::new(api::zeros::<f16>(&[H]).sync_on(ctx.get_cuda_stream())?);
        unsafe {
            depth_attn_rows(
                b.st3.clone(),
                b.st3.clone(),
                queries.clone(),
                mask as i32,
                partial as i32,
                out0 as i32,
                3,
                1.0 / H as f32,
                1.0e-6,
                1.0 / (H as f32).sqrt(),
                q0 as i32,
                b.xin.clone(),
                w,
                0,
                EPS,
                0,
            )
            .generics(vec!["1024".into(), "256".into()])
            .grid((t as u32, 1, NCH))
            .execute(ctx)
        }
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        Ok(())
    }

    fn tile_norm(ctx: &ExecutionContext, b: &Bufs, w: &Arc<Tensor<f16>>, src: usize, blk: usize, t: usize) -> Result<()> {
        unsafe {
            rms_norm_f16out(
                b.xin.clone(),
                b.st.clone(),
                w.clone(),
                (src * TM) as f32,
                (blk * TM) as i32,
                1,
                1.0 / H as f32,
                EPS,
            )
            .generics(vec!["4096".into(), "256".into()])
            .grid((t as u32, NCH, 1))
            .execute(ctx)
        }
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        Ok(())
    }

    fn norm_w(s: &Arc<Stream>, seed: u32) -> Result<Arc<Tensor<f16>>> {
        let w: Vec<f16> = lcg(seed, H, 0.5).iter().map(|x| f16::from_f32(1.0 + x)).collect();
        up(s, w, &[H])
    }

    /// `mix_norm_k` against `depth_attn_rows` + `rms_norm_f16out`: the mixed
    /// rows to a few f32 ulps, the normed f16 GEMM inputs to 1 f16 ulp.
    #[test]
    fn mix_norm_matches_tile() -> Result<()> {
        let Some((s, ctx)) = ready() else { return Ok(()) };
        let queries = up(&s, lcg(31, 4 * H, 0.2), &[4, H])?;
        let ws = [norm_w(&s, 32)?, norm_w(&s, 33)?, norm_w(&s, 34)?];
        let (partial, out0) = (12usize, 8usize);
        for (t, nq, mask) in [(1usize, 1usize, 0b1u32), (1, 3, 0b1011_0111), (3, 3, 0xff), (8, 1, 0), (2, 4, 0x81)] {
            let norm = nq <= 3;
            let a = bufs(&s, 40 + t as u32)?;
            let b = bufs(&s, 40 + t as u32)?;
            for q in 0..nq {
                tile_depth(&ctx, &a, &queries, q, mask, partial, out0, t)?;
            }
            s.synchronize()?;
            if norm {
                for q in 0..nq {
                    tile_norm(&ctx, &a, &ws[q], out0 + q, q, t)?;
                }
            }
            let wr = [&*ws[0], &*ws[1], &*ws[2]];
            unsafe {
                simt::mix_norm(&ctx, slots(&b), &queries, 0, nq, mask, partial, out0, norm.then_some(wr), EPS, t, false)?;
            }
            s.synchronize()?;
            let (sa, sb) = (a.st.clone().to_host_vec().sync_on(&s)?, b.st.clone().to_host_vec().sync_on(&s)?);
            for q in 0..nq {
                let e = rel_err(&rows(&sb, out0 + q, t), &rows(&sa, out0 + q, t));
                assert!(e < 2e-6, "t={t} nq={nq} mask={mask:#x} q={q}: mixed rel err {e}");
            }
            if norm {
                let (xa, xb) = (a.xin.clone().to_host_vec().sync_on(&s)?, b.xin.clone().to_host_vec().sync_on(&s)?);
                for q in 0..nq {
                    let r = q * TM * H..(q * TM + t) * H;
                    let u = f16_ulps(&xb[r.clone()], &xa[r]);
                    assert!(u <= 1.0, "t={t} nq={nq} q={q}: xin off by {u} f16 ulps");
                }
            }
        }
        Ok(())
    }

    fn taps(s: &Arc<Stream>, seed: u32) -> Result<Arc<Tensor<f32>>> {
        up(s, lcg(seed, 4 * H, 0.5), &[4, H])
    }

    /// `post_attn_k` against `hidden_conv` + the boundary slot copy +
    /// `depth_attn_rows` + `rms_norm_f16out`.
    #[test]
    fn post_attn_matches_tile() -> Result<()> {
        let Some((s, ctx)) = ready() else { return Ok(()) };
        let query = up(&s, lcg(51, H, 0.2), &[1, H])?;
        let w = norm_w(&s, 52)?;
        let wl = taps(&s, 53)?;
        let old = up(&s, lcg(54, 3 * H, 1.0), &[3, H])?;
        let (h_slot, src, resid, out) = (16usize, 23usize, 14usize, 8usize);
        let inv_div = 1.0 / 5f32.sqrt();
        for (t, mask, boundary, norm) in
            [(1usize, 0b11u32, None, true), (1, 0b1u32, Some(1usize), true), (3, 0x3f, None, false), (8, 0, Some(0), true)]
        {
            let mut a = bufs(&s, 60 + t as u32)?;
            let b = bufs(&s, 60 + t as u32)?;
            let new_a = Arc::new(api::zeros::<f32>(&[3, H]).sync_on(&s)?);
            let new_b = Arc::new(api::zeros::<f32>(&[3, H]).sync_on(&s)?);
            let resid_row0 = if boundary.is_some() { -1 } else { (h_slot * TM) as i32 };
            unsafe {
                hidden_conv(
                    a.st.clone(),
                    a.st.clone(),
                    old.clone(),
                    wl.clone(),
                    (src * TM) as i32,
                    resid_row0,
                    (resid * TM) as i32,
                    inv_div,
                    new_a.clone(),
                    t as f32,
                )
                .grid((t as u32, NCH, 1))
                .execute(&ctx)
            }
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
            s.synchronize()?;
            let mut m = mask;
            if let Some(bs) = boundary {
                let mut v = a.st.clone().to_host_vec().sync_on(&s)?;
                let (hs, bsl) = (h_slot * TM * H, bs * TM * H);
                let hv: Vec<f32> = v[hs..hs + t * H].to_vec();
                v[bsl..bsl + t * H].copy_from_slice(&hv);
                let xin = a.xin.clone();
                a = bufs_from(&s, v)?;
                a.xin = xin;
                m |= 1 << bs;
            }
            tile_depth(&ctx, &a, &query, 0, m, resid, out, t)?;
            s.synchronize()?;
            if norm {
                tile_norm(&ctx, &a, &w, out, 0, t)?;
            }
            let hist = Arc::new(api::zeros::<f32>(&[19, H]).sync_on(&s)?);
            unsafe {
                simt::post_attn(
                    &ctx,
                    slots(&b),
                    &query,
                    norm.then_some(&*w),
                    &wl,
                    &old,
                    &new_b,
                    m,
                    boundary,
                    h_slot,
                    src,
                    resid,
                    out,
                    inv_div,
                    EPS,
                    p(&hist),
                    t,
                    false,
                )?;
            }
            s.synchronize()?;
            let (sa, sb) = (a.st.clone().to_host_vec().sync_on(&s)?, b.st.clone().to_host_vec().sync_on(&s)?);
            let tag = format!("t={t} mask={mask:#x} boundary={boundary:?}");
            check_hist(&hist.clone().to_host_vec().sync_on(&s)?, &old.clone().to_host_vec().sync_on(&s)?, &rows(&sb, src, t), H, t, &tag);
            let e = rel_err(&rows(&sb, resid, t), &rows(&sa, resid, t));
            assert!(e < 1e-6, "{tag}: conv rel err {e}");
            if let Some(bs) = boundary {
                assert_eq!(rows(&sb, bs, t), rows(&sa, bs, t), "{tag}: block copy");
            }
            let e = rel_err(&rows(&sb, out, t), &rows(&sa, out, t));
            assert!(e < 2e-6, "{tag}: mixed rel err {e}");
            assert_eq!(new_b.clone().to_host_vec().sync_on(&s)?, new_a.clone().to_host_vec().sync_on(&s)?, "{tag}: conv state");
            if norm {
                let (xa, xb) = (a.xin.clone().to_host_vec().sync_on(&s)?, b.xin.clone().to_host_vec().sync_on(&s)?);
                let u = f16_ulps(&xb[..t * H], &xa[..t * H]);
                assert!(u <= 1.0, "{tag}: xin off by {u} f16 ulps");
            }
        }
        Ok(())
    }

    /// `moe_finish_k` against `moe_combine` + `hidden_conv`.
    #[test]
    fn moe_finish_matches_tile() -> Result<()> {
        let Some((s, ctx)) = ready() else { return Ok(()) };
        let wl = taps(&s, 71)?;
        let old = up(&s, lcg(72, 3 * H, 1.0), &[3, H])?;
        let (tmp, resid, out) = (23usize, 14usize, 9usize);
        let inv_div = 1.0 / 5f32.sqrt();
        for t in [1usize, 2, 8] {
            let n_rows = 64usize;
            let eo = up(&s, lcg(73 + t as u32, n_rows * H, 2.0), &[n_rows, H])?;
            let tw = up(&s, lcg(74, t * 8, 1.0).iter().map(|x| x.abs()).collect(), &[t, 8])?;
            let pos: Vec<i32> = (0..t * 8).map(|i| ((i * 37 + 5) % n_rows) as i32).collect();
            let pos = up(&s, pos, &[t, 8])?;
            let a = bufs(&s, 80)?;
            let b = bufs(&s, 80)?;
            let new_a = Arc::new(api::zeros::<f32>(&[3, H]).sync_on(&s)?);
            let new_b = Arc::new(api::zeros::<f32>(&[3, H]).sync_on(&s)?);
            let hist = Arc::new(api::zeros::<f32>(&[19, H]).sync_on(&s)?);
            unsafe {
                moe_combine(a.st.clone(), eo.clone(), tw.clone(), pos.clone(), (tmp * TM) as i32, H as i32)
                    .grid((t as u32, NCH, 1))
                    .execute(&ctx)
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                hidden_conv(
                    a.st.clone(),
                    a.st.clone(),
                    old.clone(),
                    wl.clone(),
                    (tmp * TM) as i32,
                    (resid * TM) as i32,
                    (out * TM) as i32,
                    inv_div,
                    new_a.clone(),
                    t as f32,
                )
                .grid((t as u32, NCH, 1))
                .execute(&ctx)
                .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                simt::moe_finish(&ctx, slots(&b), &eo, &tw, &pos, &wl, &old, &new_b, tmp, resid, out, inv_div, p(&hist), t, false)?;
            }
            s.synchronize()?;
            let (sa, sb) = (a.st.clone().to_host_vec().sync_on(&s)?, b.st.clone().to_host_vec().sync_on(&s)?);
            check_hist(&hist.clone().to_host_vec().sync_on(&s)?, &old.clone().to_host_vec().sync_on(&s)?, &rows(&sb, tmp, t), H, t, &format!("t={t}"));
            let e = rel_err(&rows(&sb, tmp, t), &rows(&sa, tmp, t));
            assert!(e < 1e-6, "t={t}: combine rel err {e}");
            let e = rel_err(&rows(&sb, out, t), &rows(&sa, out, t));
            assert!(e < 1e-6, "t={t}: out rel err {e}");
            let (na, nb) = (new_a.clone().to_host_vec().sync_on(&s)?, new_b.clone().to_host_vec().sync_on(&s)?);
            assert!(rel_err(&nb, &na) < 1e-6, "t={t}: conv state");
        }
        Ok(())
    }

    /// `prepare_k` against `q_post` + `rel_table` + `kv_conv_cache` (keys and
    /// values), for static and dynamic convs, f16 and int8 caches, a wrapping
    /// sliding ring and a log-scaled global position.
    #[test]
    fn prepare_matches_tile() -> Result<()> {
        let Some((s, ctx)) = ready() else { return Ok(()) };
        const QS_COLS: usize = 6552;
        const KV: usize = 1024;
        let (thr, rel_thr, alpha, inv_nf, eps) = (22.6f32, 4.0f32, 0.1f32, 1.0 / 8192f32, 1.0e-5f32);
        let q_scale = up(&s, lcg(91, 24 * 128, 0.5).iter().map(|x| f16::from_f32(1.0 + x)).collect(), &[24, 128])?;
        let rel_scale = up(&s, lcg(92, 24 * 16, 0.5).iter().map(|x| f16::from_f32(1.0 + x)).collect(), &[24, 16])?;
        let rel_proj = up(&s, lcg(93, 16 * 1024, 1.0).iter().map(|x| f16::from_f32(*x)).collect(), &[16, 1024])?;
        let k_wl = up(&s, lcg(94, 4 * KV, 0.5), &[4, KV])?;
        let v_wl = up(&s, lcg(95, 4 * KV, 0.5), &[4, KV])?;
        let k_old = up(&s, lcg(96, 3 * KV, 2.0), &[3, KV])?;
        let v_old = up(&s, lcg(97, 3 * KV, 2.0), &[3, KV])?;
        for (t, dynamic, q8, pos0, ring, log_scale) in [
            (1usize, false, true, 37i32, 32u32, false),
            (1, true, false, 9000, 1 << 30, true),
            (3, true, true, 9000, 1 << 30, true),
            (8, false, false, 61, 32, false),
            (2, false, true, 1, 32, false),
        ] {
            let tag = format!("t={t} dynamic={dynamic} q8={q8} pos={pos0}");
            let rows = if ring < 1 << 20 { 64 } else { pos0 as usize + 16 };
            let ld = if dynamic { KV + 32 } else { KV };
            // 30x the scale on the projections pushes the key norms past the clip.
            let qs = up(&s, lcg(100 + t as u32, t * QS_COLS, 3.0), &[t, QS_COLS])?;
            let k_hist = Arc::new(api::zeros::<f32>(&[19, KV]).sync_on(&s)?);
            let v_hist = Arc::new(api::zeros::<f32>(&[19, KV]).sync_on(&s)?);
            let ks = up(&s, lcg(101 + t as u32, t * ld, 3.0), &[t, ld])?;
            let vs = up(&s, lcg(102 + t as u32, t * ld, 3.0), &[t, ld])?;
            let pos = up(&s, vec![pos0], &[1])?;
            let inv_div = if dynamic { 1.0 / 9f32.sqrt() } else { 1.0 / 5f32.sqrt() };
            struct Out {
                q16: Arc<Tensor<f16>>,
                rel: Arc<Tensor<f32>>,
                kc: Arc<Tensor<f16>>,
                vc: Arc<Tensor<f16>>,
                k8: Arc<Tensor<i8>>,
                v8: Arc<Tensor<i8>>,
                ks8: Arc<Tensor<f16>>,
                vs8: Arc<Tensor<f16>>,
                kn: Arc<Tensor<f32>>,
                vn: Arc<Tensor<f32>>,
            }
            let out = || -> Result<Out> {
                Ok(Out {
                    q16: Arc::new(api::zeros::<f16>(&[16, 24, 128]).sync_on(&s)?),
                    rel: Arc::new(api::zeros::<f32>(&[16, 24, 1024]).sync_on(&s)?),
                    kc: Arc::new(api::zeros::<f16>(&[8, rows, 128]).sync_on(&s)?),
                    vc: Arc::new(api::zeros::<f16>(&[8, rows, 128]).sync_on(&s)?),
                    k8: Arc::new(api::zeros::<i8>(&[8, rows, 128]).sync_on(&s)?),
                    v8: Arc::new(api::zeros::<i8>(&[8, rows, 128]).sync_on(&s)?),
                    ks8: Arc::new(api::zeros::<f16>(&[8, rows, 2]).sync_on(&s)?),
                    vs8: Arc::new(api::zeros::<f16>(&[8, rows, 2]).sync_on(&s)?),
                    kn: Arc::new(api::zeros::<f32>(&[3, KV]).sync_on(&s)?),
                    vn: Arc::new(api::zeros::<f32>(&[3, KV]).sync_on(&s)?),
                })
            };
            let (ta, tb) = (out()?, out()?);
            let ls = log_scale as i32;
            unsafe {
                q_post(ta.q16.clone(), qs.clone(), q_scale.clone(), pos.clone(), ls, thr, alpha, inv_nf)
                    .grid((t as u32, 24, 1))
                    .execute(&ctx)
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                rel_table(ta.rel.clone(), qs.clone(), rel_scale.clone(), rel_proj.clone(), 192, pos.clone(), ls, rel_thr, alpha, inv_nf)
                    .generics(vec!["16".into()])
                    .grid((1, 24, 1))
                    .execute(&ctx)
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                for (is_key, src, old, wl, c, c8, s8, n) in [
                    (1, &ks, &k_old, &k_wl, &ta.kc, &ta.k8, &ta.ks8, &ta.kn),
                    (0, &vs, &v_old, &v_wl, &ta.vc, &ta.v8, &ta.vs8, &ta.vn),
                ] {
                    kv_conv_cache(
                        c.clone(),
                        src.clone(),
                        old.clone(),
                        wl.clone(),
                        0,
                        dynamic as i32,
                        256,
                        inv_div,
                        is_key,
                        thr,
                        eps,
                        pos.clone(),
                        n.clone(),
                        t as f32,
                        ring as i32,
                        c8.clone(),
                        s8.clone(),
                        q8 as i32,
                    )
                    .grid((t as u32, 8, 1))
                    .execute(&ctx)
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                }
                let kk = simt::PrepKv { src: &ks, wl: &k_wl, old: &k_old, new: &tb.kn, cache: &tb.kc, codes: &tb.k8, scales: &tb.ks8, hist: p(&k_hist) };
                let vv = simt::PrepKv { src: &vs, wl: &v_wl, old: &v_old, new: &tb.vn, cache: &tb.vc, codes: &tb.v8, scales: &tb.vs8, hist: p(&v_hist) };
                simt::prepare(
                    &ctx,
                    &qs,
                    &q_scale,
                    &rel_scale,
                    &rel_proj,
                    &tb.q16,
                    &tb.rel,
                    &pos,
                    kk,
                    vv,
                    simt::PrepArgs {
                        dynamic,
                        q8,
                        ring,
                        log_scale,
                        inv_div,
                        eps,
                        qk_thr: thr,
                        rel_thr,
                        alpha,
                        inv_n_floor: inv_nf,
                    },
                    t,
                    false,
                )?;
            }
            s.synchronize()?;
            let h16 = |x: &Arc<Tensor<f16>>| x.clone().to_host_vec().sync_on(&s);
            let h32 = |x: &Arc<Tensor<f32>>| x.clone().to_host_vec().sync_on(&s);
            let n = t * 24 * 128;
            let u = f16_ulps(&h16(&tb.q16)?[..n], &h16(&ta.q16)?[..n]);
            assert!(u <= 1.0, "{tag}: q16 off by {u} ulps");
            let n = t * 24 * 1024;
            let e = rel_err(&h32(&tb.rel)?[..n], &h32(&ta.rel)?[..n]);
            assert!(e < 1e-5, "{tag}: rel bias rel err {e}");
            for (hist, old, src) in [(&k_hist, &k_old, &ks), (&v_hist, &v_old, &vs)] {
                let sv = h32(src)?;
                let src_rows: Vec<f32> = (0..t).flat_map(|r| sv[r * ld..r * ld + KV].to_vec()).collect();
                check_hist(&h32(hist)?, &h32(old)?, &src_rows, KV, t, &tag);
            }
            assert_eq!(h32(&tb.kn)?, h32(&ta.kn)?, "{tag}: key conv state");
            assert_eq!(h32(&tb.vn)?, h32(&ta.vn)?, "{tag}: value conv state");
            if q8 {
                for (name, a8, b8, as8, bs8) in [("k", &ta.k8, &tb.k8, &ta.ks8, &tb.ks8), ("v", &ta.v8, &tb.v8, &ta.vs8, &tb.vs8)] {
                    let (ca, cb) = (a8.clone().to_host_vec().sync_on(&s)?, b8.clone().to_host_vec().sync_on(&s)?);
                    let (sa, sb) = (h16(as8)?, h16(bs8)?);
                    let su = f16_ulps(&sb, &sa);
                    assert!(su <= 1.0, "{tag}: {name} scales off by {su} ulps");
                    let mut off = 0usize;
                    for i in 0..ca.len() {
                        let d = (ca[i] as i32 - cb[i] as i32).abs();
                        assert!(d <= 1, "{tag}: {name} code [{i}] {} vs {}", cb[i], ca[i]);
                        off += (d != 0) as usize;
                    }
                    assert!(off * 1000 <= ca.len(), "{tag}: {name}: {off} codes differ");
                }
            } else {
                for (name, a, b) in [("k", &ta.kc, &tb.kc), ("v", &ta.vc, &tb.vc)] {
                    let u = f16_ulps(&h16(b)?, &h16(a)?);
                    assert!(u <= 1.0, "{tag}: {name} cache off by {u} ulps");
                }
            }
        }
        Ok(())
    }

    /// `msg_gate_k` (down + up + blend + norm, two grid barriers) against
    /// `msg_gate_down_rows` + `msg_gate_apply_rows` + `rms_norm_f16out`,
    /// launched twice to check the barriers re-arm.
    #[test]
    fn msg_gate_matches_tile() -> Result<()> {
        let Some((s, ctx)) = ready() else { return Ok(()) };
        let down: Vec<f16> = lcg(111, 64 * 8192, 0.05)
            .iter()
            .enumerate()
            .map(|(i, x)| if i % 4096 < H { f16::from_f32(*x) } else { f16::from_f32(0.0) })
            .collect();
        let down = up(&s, down, &[64, 8192])?;
        let forget = up(&s, lcg(112, H * 64, 0.3), &[H, 64])?;
        let gain = up(&s, lcg(113, H * 64, 0.3), &[H, 64])?;
        let w = norm_w(&s, 114)?;
        let (h_slot, m_slot, out) = (8usize, 11usize, 20usize);
        let scr = simt::GateScratch::new(&s, TM)?;
        for (t, norm, blk, two) in [
            (1usize, true, 1usize, false),
            (1, false, 0, false),
            (2, true, 2, false),
            (2, false, 0, false),
            (1, true, 0, false),
            (1, true, 1, true),
            (1, false, 0, true),
            (2, true, 2, true),
            (5, true, 0, true),
            (8, true, 1, true),
        ] {
            let tag = format!("t={t} norm={norm} two={two}");
            eprintln!("msg_gate case {tag}");
            let a = bufs(&s, 120 + t as u32)?;
            let b = bufs(&s, 120 + t as u32)?;
            let ga = Arc::new(api::zeros::<f32>(&[TM, 64]).sync_on(&s)?);
            let gb = Arc::new(api::zeros::<f32>(&[TM, 64]).sync_on(&s)?);
            let rb = if t == 1 { 1usize } else { 4 };
            unsafe {
                msg_gate_down_rows(ga.clone(), a.st.clone(), down.clone(), (h_slot * TM) as i32, (m_slot * TM) as i32, 3, 4, 1.0 / H as f32, EPS)
                    .generics(vec![rb.to_string(), "1024".into()])
                    .grid((t as u32, (64 / rb) as u32, 1))
                    .execute(&ctx)
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                msg_gate_apply_rows(a.st.clone(), ga.clone(), forget.clone(), gain.clone(), (h_slot * TM) as i32, (m_slot * TM) as i32, (out * TM) as i32)
                    .generics(vec!["32".into()])
                    .grid((t as u32, (H / 32) as u32, 1))
                    .execute(&ctx)
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
            }
            if norm {
                tile_norm(&ctx, &a, &w, out, blk, t)?;
            }
            for k in 0..2 {
                eprintln!("  simt launch {k}");
                unsafe {
                    if two {
                        simt::msg_gate2(&ctx, slots(&b), &down, &forget, &gain, norm.then_some((&*w, blk)), &gb, &scr, h_slot, m_slot, out, EPS, t, false)?;
                    } else {
                        simt::msg_gate(&ctx, slots(&b), &down, &forget, &gain, norm.then_some((&*w, blk)), &gb, &scr, h_slot, m_slot, out, EPS, t, false)?;
                    }
                }
                s.synchronize()?;
            }
            s.synchronize()?;
            let e = rel_err(&gb.clone().to_host_vec().sync_on(&s)?[..t * 64], &ga.clone().to_host_vec().sync_on(&s)?[..t * 64]);
            assert!(e < 1e-5, "{tag}: down rel err {e}");
            let (sa, sb) = (a.st.clone().to_host_vec().sync_on(&s)?, b.st.clone().to_host_vec().sync_on(&s)?);
            let e = rel_err(&rows(&sb, out, t), &rows(&sa, out, t));
            assert!(e < 2e-4, "{tag}: gated rel err {e}");
            if norm {
                let (xa, xb) = (a.xin.clone().to_host_vec().sync_on(&s)?, b.xin.clone().to_host_vec().sync_on(&s)?);
                let r = blk * TM * H..(blk * TM + t) * H;
                let u = f16_ulps(&xb[r.clone()], &xa[r]);
                assert!(u <= 2.0, "{tag}: xin off by {u} ulps");
            }
            let bars = scr.bar.clone().to_host_vec().sync_on(&s)?;
            let cnts = scr.cnt.clone().to_host_vec().sync_on(&s)?;
            for r in 0..t {
                if two {
                    assert_eq!(cnts[r], 0, "{tag}: row counter left armed");
                } else {
                    assert_eq!((bars[r * 4], bars[r * 4 + 2]), (0, 0), "{tag}: barrier counts left armed");
                }
            }
        }
        Ok(())
    }

    /// `router_k` (router GEMV + top-8 in one launch) against a host f64
    /// GEMV and `route_topk` on its own logits; run twice per case so the
    /// last-CTA counters must re-arm.
    #[test]
    fn router_matches_tile() -> Result<()> {
        let Some((s, ctx)) = ready() else { return Ok(()) };
        let wv: Vec<f16> = lcg(131, 128 * H, 0.05).iter().map(|x| f16::from_f32(*x)).collect();
        let w = up(&s, wv.clone(), &[128, H])?;
        let bias = up(&s, lcg(132, 128, 0.02), &[128])?;
        let cnt = Arc::new(api::zeros::<i32>(&[TM]).sync_on(&s)?);
        for t in [1usize, 3, 8] {
            let xv: Vec<f16> = lcg(133 + t as u32, 3 * TM * H, 1.0).iter().map(|x| f16::from_f32(*x)).collect();
            let xin = up(&s, xv.clone(), &[3 * TM, H])?;
            let lg = Arc::new(api::zeros::<f32>(&[TM, 128]).sync_on(&s)?);
            let (ib, wb) = (Arc::new(api::zeros::<i32>(&[TM, 8]).sync_on(&s)?), Arc::new(api::zeros::<f32>(&[TM, 8]).sync_on(&s)?));
            for _ in 0..2 {
                unsafe { simt::router(&ctx, &ib, &wb, &lg, &w, &bias, &xin, &cnt, 2.5, t, false)? };
            }
            s.synchronize()?;
            let got = lg.clone().to_host_vec().sync_on(&s)?;
            for r in 0..t {
                for e in 0..128 {
                    let want: f64 = (0..H).map(|k| wv[e * H + k].to_f32() as f64 * xv[r * H + k].to_f32() as f64).sum();
                    let g = got[r * 128 + e] as f64;
                    assert!((g - want).abs() < 1e-4 * want.abs().max(1.0), "t={t} row {r} expert {e}: {g} vs {want}");
                }
            }
            let (ia, wa) = (Arc::new(api::zeros::<i32>(&[TM, 8]).sync_on(&s)?), Arc::new(api::zeros::<f32>(&[TM, 8]).sync_on(&s)?));
            unsafe {
                route_topk(ia.clone(), wa.clone(), lg.clone(), bias.clone(), 2.5)
                    .grid((t as u32, 1, 1))
                    .sync_on(&s)?;
            }
            let (ia, wa) = (ia.clone().to_host_vec().sync_on(&s)?, wa.clone().to_host_vec().sync_on(&s)?);
            let (ib, wb) = (ib.clone().to_host_vec().sync_on(&s)?, wb.clone().to_host_vec().sync_on(&s)?);
            assert_eq!(ib[..t * 8], ia[..t * 8], "t={t}: experts");
            let e = rel_err(&wb[..t * 8], &wa[..t * 8]);
            assert!(e < 1e-5, "t={t}: weights rel err {e}");
            assert!(cnt.clone().to_host_vec().sync_on(&s)?.iter().all(|&c| c == 0), "t={t}: counters left armed");
        }
        Ok(())
    }
}
