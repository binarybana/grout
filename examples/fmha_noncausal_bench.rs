//! Non-causal (bidirectional) prefill attention throughput at
//! Nemotron-3.5-Decision-8B shapes: 32 query heads, 8 KV heads (GQA 4),
//! head dim 128, f16, one sequence of L tokens attending to all L keys.
//! One launch = one layer's attention.
//!
//! Kernels (`KERNEL=`):
//! - `mapped`: `fmha_prefill_causal_mapped` (BM x 1 head per CTA), as the
//!   Qwen4 vision tower launches it (BM=BN=64, LAT=2).
//! - `lpt`: `fmha_prefill_gqa_lpt_checked` (BM rows x GROUP heads per CTA,
//!   LPT schedule), the sm_120 tuned LM prefill path (BM=16, BN=32, G=4).
//! - `far`: Inkling's mask-free `attention_prefill_far` over all key tiles
//!   (stores the unnormalized online-softmax state; the final acc / l divide
//!   is not timed, and the check divides on the host).
//!
//! Env: KERNEL, BM, BN, GROUP, LAT, OCC (0 = no CompileOptions), SCHED,
//! SIZES (comma list, tokens), CAUSALS (comma list of 0/1), CHECK (1 = check
//! sampled rows against an f32 CPU reference at every size).
//!
//! `cargo run --release --example fmha_noncausal_bench`

use anyhow::{Result, anyhow, bail};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext, value};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::{IntoPartition, Reshape, Tensor};
use cutile::tile_kernel::{CompileOptions, TileKernel};
use grout::inkling::kernels::attention_prefill_far;
use grout::kernels::{fmha_prefill_causal_mapped, fmha_prefill_gqa_lpt_checked};
use std::sync::Arc;
use std::time::Instant;

const D: usize = 128;
const NH: usize = 32;
const NKV: usize = 8;
const QGS: usize = NH / NKV;
const LAYERS: f64 = 34.0;

fn env_or(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn env_list(k: &str, d: &str) -> Vec<usize> {
    std::env::var(k).unwrap_or_else(|_| d.to_string()).split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect()
}

/// Fast deterministic uniform values in [-a, a] (multithreaded fill).
fn fill(n: usize, seed: u64, a: f32) -> Vec<f16> {
    let mut v = vec![f16::from_f32(0.0); n];
    let threads = 16;
    let chunk = n.div_ceil(threads);
    std::thread::scope(|sc| {
        for (ci, part) in v.chunks_mut(chunk).enumerate() {
            sc.spawn(move || {
                for (i, x) in part.iter_mut().enumerate() {
                    let mut z = (seed ^ 0x9E37_79B9_7F4A_7C15).wrapping_add(((ci * chunk + i) as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^= z >> 31;
                    let u = (z >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
                    *x = f16::from_f32((u * 2.0 - 1.0) * a);
                }
            });
        }
    });
    v
}

fn upload(s: &Arc<Stream>, v: Vec<f16>, shape: &[usize]) -> Result<Arc<Tensor<f16>>> {
    let d = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(d.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
}

fn lpt_swizzle(l: usize, head_groups: usize) -> usize {
    // model.rs prefill_lpt_swizzle (50 MiB L2 budget).
    let per_head = l * D * 2 * 2;
    let fit = ((50usize << 20) / per_head.max(1)).max(1);
    let mut p = 1;
    while p * 2 <= fit {
        p *= 2;
    }
    p.min(head_groups).max(1)
}

fn main() -> Result<()> {
    grout::model::enable_jit_disk_cache();
    let kernel = std::env::var("KERNEL").unwrap_or_else(|_| "mapped".into());
    let (bm_d, bn_d) = if kernel == "lpt" { (16, 32) } else { (64, 64) };
    let bm = env_or("BM", bm_d);
    let bn = env_or("BN", bn_d);
    let group = env_or("GROUP", QGS);
    let lat = env_or("LAT", 2);
    let occ = env_or("OCC", 2);
    let sched = env_or("SCHED", 1);
    let sizes = env_list("SIZES", "1024,8192,32768,65536,131072");
    let causals = env_list("CAUSALS", "0,1");
    let check = env_or("CHECK", 1) == 1;
    let opts = || if occ > 0 { CompileOptions::default().occupancy(occ as i32) } else { CompileOptions::default() };
    println!("kernel={kernel} BM={bm} BN={bn} GROUP={group} LAT={lat} OCC={occ} SCHED={sched}");

    let s = Context::new(0)?.new_stream()?;
    let scale = 1.0f32 / (D as f32).sqrt();
    for &l in &sizes {
        if l % bn != 0 || l % bm != 0 {
            bail!("L={l} must be a multiple of BM and BN");
        }
        let t_gen = Instant::now();
        let qh = fill(l * NH * D, 1, 2.0);
        let kh = fill(NKV * l * D, 2, 2.0);
        let vh = fill(NKV * l * D, 3, 1.0);
        let q = upload(&s, qh.clone(), &[l, NH, D])?;
        let k = upload(&s, kh.clone(), &[NKV, l, D])?;
        let v = upload(&s, vh.clone(), &[NKV, l, D])?;
        let gen_s = t_gen.elapsed().as_secs_f64();
        let nqb = l / bm;
        let mut out: Option<Tensor<f16>> = Some(api::zeros::<f16>(&[l, NH, D]).sync_on(&s)?);
        let (st_m, st_l, st_acc) = if kernel == "far" {
            (
                Some(Arc::new(api::zeros::<f32>(&[l, NH]).sync_on(&s)?)),
                Some(Arc::new(api::zeros::<f32>(&[l, NH]).sync_on(&s)?)),
                Some(Arc::new(api::zeros::<f32>(&[l, NH, D]).sync_on(&s)?)),
            )
        } else {
            (None, None, None)
        };
        let pos = Arc::new(
            api::copy_host_vec_to_device(&Arc::new(vec![l as i32]))
                .sync_on(&s)?
                .reshape(&[1])
                .map_err(|e| anyhow!("{e:?}"))?,
        );
        for &causal in &causals {
            if kernel == "far" && causal == 1 {
                continue;
            }
            // One layer's attention, enqueued (no sync).
            let mut launch = |ctx: &ExecutionContext| -> Result<()> {
                match kernel.as_str() {
                    "mapped" => {
                        let ntb = (nqb * NH) as u32;
                        let part = out.take().unwrap().partition([bm, 1, D]).map([1, 1, 1], ntb);
                        let r = unsafe {
                            fmha_prefill_causal_mapped(
                                value(part),
                                value(q.clone()),
                                value(k.clone()),
                                value(v.clone()),
                                value(scale),
                                value(QGS as i32),
                                value(l as i32),
                                value(0i32),
                            )
                            .generics(vec![
                                bm.to_string(),
                                bn.to_string(),
                                D.to_string(),
                                causal.to_string(),
                                "1".into(),
                                lat.to_string(),
                                "1".into(),
                                "1".into(),
                                "1".into(),
                            ])
                            .compile_options(opts())
                            .execute(ctx)
                            .map_err(|e| anyhow!("mapped: {e:?}"))?
                        };
                        out = Some(r.0.unpartition());
                    }
                    "lpt" => {
                        let hg = NH / group;
                        let sw = lpt_swizzle(l, hg);
                        let o = out.as_ref().unwrap();
                        unsafe {
                            let _ = fmha_prefill_gqa_lpt_checked(
                                &q,
                                &k,
                                &v,
                                o,
                                value(scale),
                                value(QGS as i32),
                                value(l as i32),
                                value(0i32),
                                value(nqb as i32),
                                value(hg as i32),
                                value(sw as i32),
                                value((hg / sw) as i32),
                                value(((hg % sw).max(1)) as i32),
                            )
                            .generics(vec![
                                bm.to_string(),
                                bn.to_string(),
                                D.to_string(),
                                group.to_string(),
                                (bm * group).to_string(),
                                causal.to_string(),
                                "1".into(),
                                lat.to_string(),
                                sched.to_string(),
                                "1".into(),
                            ])
                            .grid(((nqb * hg) as u32, 1, 1))
                            .compile_options(opts())
                            .execute(ctx)
                            .map_err(|e| anyhow!("lpt: {e:?}"))?;
                        }
                    }
                    "far" => unsafe {
                        let _ = attention_prefill_far(
                            q.clone(),
                            k.clone(),
                            v.clone(),
                            pos.clone(),
                            QGS as i32,
                            0,
                            scale,
                            0.0,
                            0.0,
                            (l / bn) as f32,
                            st_m.clone().unwrap(),
                            st_l.clone().unwrap(),
                            st_acc.clone().unwrap(),
                            1,
                        )
                        .generics(vec![bm.to_string(), bn.to_string()])
                        .grid((nqb as u32, NH as u32, 1))
                        .compile_options(opts())
                        .execute(ctx)
                        .map_err(|e| anyhow!("far: {e:?}"))?;
                    },
                    _ => bail!("unknown KERNEL {kernel}"),
                }
                Ok(())
            };
            let ctx = ExecutionContext::new(s.clone());
            // Warm-up (includes JIT on first use of this variant).
            let tj = Instant::now();
            launch(&ctx)?;
            s.synchronize()?;
            let warm_s = tj.elapsed().as_secs_f64();
            launch(&ctx)?;
            s.synchronize()?;
            // Calibrate a batch to >= ~100 ms, then take 5 samples.
            let t0 = Instant::now();
            launch(&ctx)?;
            s.synchronize()?;
            let one = t0.elapsed().as_secs_f64();
            let batch = ((0.1 / one).ceil() as usize).clamp(1, 1000);
            let mut samples = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                for _ in 0..batch {
                    launch(&ctx)?;
                }
                s.synchronize()?;
                samples.push(t0.elapsed().as_secs_f64() * 1e3 / batch as f64);
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = samples[2];
            let flops = 4.0 * (l as f64) * (l as f64) * D as f64 * NH as f64 * if causal == 1 { 0.5 } else { 1.0 };
            let tf = flops / (med * 1e-3) / 1e12;
            println!(
                "RESULT kernel={kernel} L={l} causal={causal} ms/layer={med:.3} (min {:.3} max {:.3}, batch {batch}) TFLOP/s={tf:.1} x34={:.3}s warm={warm_s:.1}s gen={gen_s:.1}s",
                samples[0],
                samples[4],
                med * LAYERS / 1e3
            );

            if check {
                // Sampled rows x heads vs an f32 CPU reference (f16 inputs).
                let (gl, ga, go): (Vec<f32>, Vec<f32>, Vec<f16>) = if kernel == "far" {
                    (
                        api::copy_device_to_host_vec(st_l.as_ref().unwrap()).sync_on(&s)?,
                        api::copy_device_to_host_vec(st_acc.as_ref().unwrap()).sync_on(&s)?,
                        Vec::new(),
                    )
                } else {
                    {
                        let ot = Arc::new(out.take().unwrap());
                        let hv = api::copy_device_to_host_vec(&ot).sync_on(&s)?;
                        out = Some(Arc::try_unwrap(ot).map_err(|_| anyhow!("out still shared"))?);
                        (Vec::new(), Vec::new(), hv)
                    }
                };
                let got = |i: usize| if go.is_empty() { ga[i] / gl[i / D] } else { go[i].to_f32() };
                let rows = [0, 1, bm - 1, l / 2 + 3, l - bm, l - 1];
                let heads = [0, 5, 14, 31];
                let (mut emax, mut e2, mut r2) = (0.0f32, 0.0f64, 0.0f64);
                let mut diff_from_causal = 0.0f32;
                for &r in &rows {
                    for &h in &heads {
                        let kvh = h / QGS;
                        let qr: Vec<f32> = (0..D).map(|d| qh[(r * NH + h) * D + d].to_f32()).collect();
                        let nk = if causal == 1 { r + 1 } else { l };
                        let mut sc = vec![0f32; nk];
                        let mut mx = f32::NEG_INFINITY;
                        for j in 0..nk {
                            let kr = &kh[(kvh * l + j) * D..(kvh * l + j + 1) * D];
                            let mut dot = 0f32;
                            for d in 0..D {
                                dot += qr[d] * kr[d].to_f32();
                            }
                            sc[j] = dot * scale;
                            mx = mx.max(sc[j]);
                        }
                        let mut den = 0f64;
                        let mut acc = vec![0f64; D];
                        let mut accc = vec![0f64; D]; // causal-only ref (keys 0..=r)
                        let mut denc = 0f64;
                        for j in 0..nk {
                            let p = ((sc[j] - mx) as f64).exp();
                            den += p;
                            let vr = &vh[(kvh * l + j) * D..(kvh * l + j + 1) * D];
                            for d in 0..D {
                                acc[d] += p * vr[d].to_f32() as f64;
                            }
                            if j <= r {
                                denc += p;
                                for d in 0..D {
                                    accc[d] += p * vr[d].to_f32() as f64;
                                }
                            }
                        }
                        for d in 0..D {
                            let want = (acc[d] / den) as f32;
                            let g = got((r * NH + h) * D + d);
                            emax = emax.max((g - want).abs());
                            e2 += ((g - want) as f64).powi(2);
                            r2 += (want as f64).powi(2);
                            diff_from_causal = diff_from_causal.max((g - (accc[d] / denc) as f32).abs());
                        }
                    }
                }
                println!(
                    "CHECK kernel={kernel} L={l} causal={causal}: max_abs_err={emax:.2e} rel_rms={:.2e} (max |out - causal_ref| = {diff_from_causal:.2e}){}",
                    (e2 / r2).sqrt(),
                    if emax < 2e-2 { " OK" } else { " FAIL" }
                );
            }
        }
    }
    Ok(())
}
