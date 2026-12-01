//! Microbenchmark of the far part of global-layer prefill attention over an
//! int8 cache at depth: `pos0` earlier keys, a `t`-token chunk.
//! - `seg`: the per-segment path (`kv_dequant` of 16384-key segments into
//!   f16 scratch, `attention_prefill_far` chained through them);
//! - `split z`: per segment, `attention_prefill_far_split` with `z` splits +
//!   `attention_far_merge` (timing only: the merge's ping-pong state is not
//!   chained here, and every launch syncs, ~10-20 us each).
//! - `i8` / `i8h`: the cuda-oxide int8 kernels (`GROUT_FAR_I8_Z` splits, 0 =
//!   auto) over all far tiles in one launch + one merge, and their error
//!   against `seg` (normalized output, per row).
//! Env: `DQ_R` / `DQ_OCC` (dequant tile rows / occupancy), `DQ_KV=1`
//! (`kv_dequant_kv`), `DQ_ONLY=1` (dequant only).
//!
//! `cargo run --release --example inkling_far_bench -- [pos0] [t] [z,z,..]`
//! (z = 0 picks the engine's split count for 340 resident CTAs.)

use anyhow::Result;
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_core::Context;
use cutile::tensor::{Reshape, Tensor};
use cutile::tile_kernel::TileKernel;
use grout::inkling::kernels::{attention_far_merge, attention_prefill_far, attention_prefill_far_split, kv_dequant, kv_dequant_kv};
use std::sync::Arc;
use std::time::Instant;

const HD: usize = 128;
const NH: usize = 24;
const NKV: usize = 8;
const REL: usize = 1024;
const SEG: usize = 256;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let pos0: usize = a.first().map_or(245760, |s| s.parse().unwrap());
    let t: usize = a.get(1).map_or(2048, |s| s.parse().unwrap());
    let zs: Vec<usize> = a.get(2).map_or(vec![0], |s| s.split(',').map(|x| x.parse().unwrap()).collect());
    let max_seq = (pos0 + t).next_multiple_of(64);
    let s = Context::new(0)?.new_stream()?;
    let sms = Context::new(0)?.multiprocessor_count()? as usize;
    macro_rules! up {
        ($ty:ty, $n:expr, $shape:expr, $f:expr) => {{
            let v: Vec<$ty> = (0..$n).map($f).collect();
            let d = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(&s)?;
            Arc::new(d.reshape($shape).map_err(|e| anyhow::anyhow!("{e:?}"))?)
        }};
    }
    let h = |i: usize| ((i.wrapping_mul(2654435761)) >> 7) % 1000;
    let q: Arc<Tensor<f16>> = up!(f16, t * NH * HD, &[t, NH, HD], |i| f16::from_f32(h(i) as f32 / 1000.0 - 0.5));
    let kc: Arc<Tensor<i8>> = up!(i8, NKV * max_seq * HD, &[NKV, max_seq, HD], |i| (h(i) % 255) as i32 as i8);
    let vc: Arc<Tensor<i8>> = up!(i8, NKV * max_seq * HD, &[NKV, max_seq, HD], |i| (h(i + 7) % 255) as i32 as i8);
    let ks: Arc<Tensor<f16>> = up!(f16, NKV * max_seq * 2, &[NKV, max_seq, 2], |i| f16::from_f32(0.004 + (h(i) % 7) as f32 * 1e-4));
    let vs: Arc<Tensor<f16>> = up!(f16, NKV * max_seq * 2, &[NKV, max_seq, 2], |i| f16::from_f32(0.008 + (h(i) % 5) as f32 * 1e-4));
    let pos: Arc<Tensor<i32>> = up!(i32, 1, &[1], |_| pos0 as i32);
    let bm_env: usize = std::env::var("FAR_BM").ok().map_or(64, |v| v.parse().unwrap());
    #[allow(non_snake_case)]
    let BM = bm_env;
    let nqb = t.div_ceil(BM);
    let rows = nqb * BM;
    let z_max = zs.iter().copied().max().unwrap_or(1).max(64);
    let zeros = |shape: &[usize]| -> Result<Arc<Tensor<f32>>> { Ok(Arc::new(api::zeros::<f32>(shape).sync_on(&s)?)) };
    let (st_m, st_l, st_acc) = (zeros(&[rows, NH])?, zeros(&[rows, NH])?, zeros(&[rows, NH, HD])?);
    // (Timing only: the merge's ping-pong state is not chained correctly here.)
    let (st2_m, st2_l, st2_acc) = (zeros(&[rows, NH])?, zeros(&[rows, NH])?, zeros(&[rows, NH, HD])?);
    let (p_m, p_l, p_acc) = (zeros(&[rows * z_max, NH])?, zeros(&[rows * z_max, NH])?, zeros(&[rows * z_max, NH, HD])?);
    let sk = Arc::new(api::zeros::<f16>(&[NKV, SEG * 64, HD]).sync_on(&s)?);
    let sv = Arc::new(api::zeros::<f16>(&[NKV, SEG * 64, HD]).sync_on(&s)?);
    let far_end = |p: usize| (p + 1).saturating_sub(REL) / 64;
    let far_tiles = far_end(pos0 + (nqb - 1) * BM);
    let scale = 1.0 / (HD as f32).sqrt();
    let flops = |ms: f64| -> f64 {
        let keys: f64 = (0..nqb).map(|b| (far_end(pos0 + b * BM) * 64) as f64).sum::<f64>() * BM as f64;
        keys * NH as f64 * HD as f64 * 4.0 / (ms * 1e-3) / 1e12
    };
    let time = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
        f()?;
        s.synchronize()?;
        let reps = 5;
        let t0 = Instant::now();
        for _ in 0..reps {
            f()?;
        }
        s.synchronize()?;
        Ok(t0.elapsed().as_secs_f64() * 1e3 / reps as f64)
    };
    let seg = || -> Result<()> {
        for (i, s0) in (0..far_tiles).step_by(SEG).enumerate() {
            let s1 = (s0 + SEG).min(far_tiles);
            for (dst, c, sc) in [(&sk, &kc, &ks), (&sv, &vc, &vs)] {
                unsafe {
                    kv_dequant(dst.clone(), c.clone(), sc.clone(), s0 as f32)
                        .generics(vec!["64".to_string()])
                        .grid((NKV as u32, (s1 - s0) as u32, 1))
                        .sync_on(&s)?;
                }
            }
            unsafe {
                attention_prefill_far(
                    q.clone(), sk.clone(), sv.clone(), pos.clone(), (NH / NKV) as i32, REL as i32, scale,
                    s0 as f32, s0 as f32, s1 as f32, st_m.clone(), st_l.clone(), st_acc.clone(), (i == 0) as i32,
                )
                .generics(vec![BM.to_string(), "64".to_string()])
                .grid((nqb as u32, NH as u32, 1))
                .sync_on(&s)?;
            }
        }
        Ok(())
    };
    let ms = time(&seg)?;
    println!("seg      pos0={pos0} t={t}: {ms:8.3} ms {:6.1} TFLOP/s", flops(ms));
    // Reference output (normalized) of the chained f16 path.
    seg()?;
    s.synchronize()?;
    let norm_out = |m: &Arc<Tensor<f32>>, l: &Arc<Tensor<f32>>, acc: &Arc<Tensor<f32>>| -> Result<Vec<f32>> {
        let _ = m;
        let l: Vec<f32> = api::copy_device_to_host_vec(l).sync_on(&s)?;
        let a: Vec<f32> = api::copy_device_to_host_vec(acc).sync_on(&s)?;
        Ok((0..t * NH * HD).map(|i| a[i] / l[i / HD]).collect())
    };
    let ref_out = norm_out(&st_m, &st_l, &st_acc)?;
    if std::env::var("FAR_I8").map_or(true, |v| v != "0") {
        use grout::inkling::simt_far::{FarI8, attn_far_i8};
        use cutile::cuda_async::device_operation::ExecutionContext;
        let dp = |x: &Arc<Tensor<f32>>| x.device_pointer().cu_deviceptr();
        let zenv: usize = std::env::var("GROUT_FAR_I8_Z").ok().map_or(0, |v| v.parse().unwrap());
        let zcap: usize = std::env::var("GROUT_FAR_I8_ZMAX").ok().map_or(z_max, |v| v.parse().unwrap());
        let z = if zenv > 0 { zenv } else { grout::inkling::simt_far::splits(t, NKV, far_tiles, sms, zcap) };
        let per = far_tiles.div_ceil(z);
        let z = far_tiles.div_ceil(per);
        for hacc in [false, true] {
            let run = || -> Result<()> {
                let ctx = ExecutionContext::new(s.clone());
                let a = FarI8 {
                    part_acc: dp(&p_acc),
                    part_m: dp(&p_m),
                    part_l: dp(&p_l),
                    q: q.device_pointer().cu_deviceptr(),
                    k8: kc.device_pointer().cu_deviceptr(),
                    ks: ks.device_pointer().cu_deviceptr(),
                    v8: vc.device_pointer().cu_deviceptr(),
                    vs: vs.device_pointer().cu_deviceptr(),
                    rows_cap: max_seq,
                    pos: pos.device_pointer().cu_deviceptr(),
                    t_len: t,
                    num_heads: NH,
                    kv_heads: NKV,
                    rel_extent: REL,
                    scale,
                    nqb,
                    split_tiles: per,
                    splits: z,
                    slot0: 0,
                    hacc,
                };
                unsafe { attn_far_i8(&ctx, &a, false)? };
                s.synchronize()?;
                unsafe {
                    attention_far_merge(
                        p_m.clone(), p_l.clone(), p_acc.clone(), z as f32, nqb as f32, st_m.clone(), st_l.clone(),
                        st_acc.clone(), st2_m.clone(), st2_l.clone(), st2_acc.clone(), 1,
                    )
                    .generics(vec![BM.to_string(), "32".to_string()])
                    .grid((nqb as u32, NH as u32, 4))
                    .sync_on(&s)?;
                }
                Ok(())
            };
            run()?;
            s.synchronize()?;
            let out = norm_out(&st2_m, &st2_l, &st2_acc)?;
            let (mut e2, mut r2, mut emax) = (0.0f64, 0.0f64, 0.0f32);
            for (a, b) in out.iter().zip(&ref_out) {
                e2 += ((a - b) as f64).powi(2);
                r2 += (*b as f64).powi(2);
                emax = emax.max((a - b).abs());
            }
            let ms = time(&run)?;
            println!(
                "{} z={z} pos0={pos0} t={t}: {ms:8.3} ms {:6.1} TFLOP/s (incl. merge + sync)  rel rms err {:.3e} max abs {:.3e}",
                if hacc { "i8h" } else { "i8 " },
                flops(ms),
                (e2 / r2.max(1e-30)).sqrt(),
                emax
            );
        }
    }
    for &z0 in &zs {
        let run = || -> Result<String> {
            let mut zs_used = Vec::new();
            for (i, s0) in (0..far_tiles).step_by(SEG).enumerate() {
                let s1 = (s0 + SEG).min(far_tiles);
                let r: usize = std::env::var("DQ_R").ok().map_or(64, |v| v.parse().unwrap());
                let occ: i32 = std::env::var("DQ_OCC").ok().map_or(0, |v| v.parse().unwrap());
                let opts = if occ > 0 { cutile::tile_kernel::CompileOptions::new().occupancy(occ) } else { cutile::tile_kernel::CompileOptions::new() };
                if std::env::var("DQ_KV").is_ok() {
                    unsafe {
                        kv_dequant_kv(sk.clone(), sv.clone(), kc.clone(), ks.clone(), vc.clone(), vs.clone(), (s0 * 64 / r) as f32)
                            .generics(vec![r.to_string()])
                            .grid((NKV as u32, ((s1 - s0) * 64 / r) as u32, 1))
                            .compile_options(opts.clone())
                            .sync_on(&s)?;
                    }
                } else {
                for (dst, c, sc) in [(&sk, &kc, &ks), (&sv, &vc, &vs)] {
                    unsafe {
                        kv_dequant(dst.clone(), c.clone(), sc.clone(), (s0 * 64 / r) as f32)
                            .generics(vec![r.to_string()])
                            .grid((NKV as u32, ((s1 - s0) * 64 / r) as u32, 1))
                            .compile_options(opts.clone())
                            .sync_on(&s)?;
                    }
                }
                }
                if std::env::var("DQ_ONLY").is_ok() {
                    continue;
                }
                let span = s1 - s0;
                let z = if z0 == 0 {
                    let ctas = nqb * NH;
                    let cost = |z: usize| (ctas * z).div_ceil(2 * sms) * (span.div_ceil(z) + 2);
                    (1..=z_max.min(span)).min_by_key(|&z| (cost(z), z)).unwrap()
                } else {
                    z0
                };
                let per = span.div_ceil(z);
                let z = span.div_ceil(per);
                zs_used.push(z);
                unsafe {
                    attention_prefill_far_split(
                        q.clone(), sk.clone(), sv.clone(), pos.clone(), (NH / NKV) as i32, REL as i32, scale,
                        s0 as f32, s0 as f32, s1 as f32, per as f32, 0.0, nqb as f32, p_m.clone(), p_l.clone(), p_acc.clone(),
                    )
                    .generics(vec![BM.to_string(), "64".to_string()])
                    .grid((nqb as u32, NH as u32, z as u32))
                    .sync_on(&s)?;
                    attention_far_merge(
                        p_m.clone(), p_l.clone(), p_acc.clone(), z as f32, nqb as f32, st_m.clone(), st_l.clone(),
                        st_acc.clone(), st2_m.clone(), st2_l.clone(), st2_acc.clone(), (i == 0) as i32,
                    )
                    .generics(vec![BM.to_string(), "32".to_string()])
                    .grid((nqb as u32, NH as u32, 4))
                    .sync_on(&s)?;
                }
            }
            Ok(format!("{:?}", zs_used.first()))
        };
        let used = run()?;
        let ms = time(&|| run().map(|_| ()))?;
        println!("split z={z0} ({used}) pos0={pos0} t={t}: {ms:8.3} ms {:6.1} TFLOP/s", flops(ms));
    }
    Ok(())
}
