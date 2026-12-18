//! FP8 vs f16 non-causal attention at Nemotron-Decision shapes (32 q heads,
//! 8 kv heads, head dim 128), one layer per launch.
//!
//! Kernels: `f16` = `fmha_prefill_causal_mapped` (CAUSAL 0, BM = BN = 64,
//! LAT 2, occupancy 2: the engine's default), `fp8`
//! (`nemotron_decision::fmha_fp8`), plus the Q/K/V quantizers alone (`quant`).
//! Prints ms per layer, TFLOP/s (4·L²·D·nq) and the rel-L2 of each FP8
//! output against the f16 kernel's.
//!
//! Env: SIZES (tokens, default 1024,8192,32768,65536,131072), KBIAS (add a
//! per-channel bias of this magnitude to K, default 0), QAMP / KAMP (uniform
//! amplitudes, default 2), KERNELS (default f16,fp8,quant),
//! GROUT_NEMO_FMHA8_TILE=bm,bn,lat,occ (FP8 tile sweep).
//!
//! `gpu-run -m "fmha fp8 bench" -M 8 -- target/release/examples/nemo_fmha_fp8_bench`

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext, value};
use cutile::cuda_core::{Context, Stream, f8e4m3fn, f8e8m0fnu};
use cutile::tensor::{IntoPartition, Reshape, Tensor};
use cutile::tile_kernel::{CompileOptions, TileKernel};
use grout::kernels::fmha_prefill_causal_mapped;
use grout::nemotron_decision::fmha_fp8::{self, Qkv8};
use std::sync::Arc;
use std::time::Instant;

const D: usize = 128;
const NH: usize = 32;
const NKV: usize = 8;

fn fill(n: usize, seed: u64, a: f32, bias: &[f32]) -> Vec<f16> {
    let mut v = vec![f16::from_f32(0.0); n];
    let threads = 16;
    let chunk = n.div_ceil(threads).next_multiple_of(D);
    std::thread::scope(|sc| {
        for (ci, part) in v.chunks_mut(chunk).enumerate() {
            sc.spawn(move || {
                for (i, x) in part.iter_mut().enumerate() {
                    let gi = ci * chunk + i;
                    let mut z = (seed ^ 0x9E37_79B9_7F4A_7C15).wrapping_add((gi as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^= z >> 31;
                    let u = (z >> 40) as f32 / (1u64 << 24) as f32;
                    let b = if bias.is_empty() { 0.0 } else { bias[gi % D] };
                    *x = f16::from_f32((u * 2.0 - 1.0) * a + b);
                }
            });
        }
    });
    v
}

fn upload(s: &Arc<Stream>, v: Vec<f16>, shape: &[usize]) -> Result<Tensor<f16>> {
    let d = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    d.reshape(shape).map_err(|e| anyhow!("{e:?}"))
}

fn zeros_u8(s: &Arc<Stream>, n: usize) -> Result<Tensor<u8>> {
    Ok(api::zeros::<u8>(&[n]).sync_on(s)?)
}

fn as_t<T: cutile::DType>(b: &Tensor<u8>, shape: &[usize]) -> Tensor<T> {
    let mut st = vec![1i32; shape.len()];
    for i in (0..shape.len() - 1).rev() {
        st[i] = st[i + 1] * shape[i + 1] as i32;
    }
    unsafe { Tensor::borrow_raw_parts(b.device_pointer().cu_deviceptr(), b.context().clone(), shape.iter().map(|&x| x as i32).collect(), st) }
}

fn time(s: &Arc<Stream>, mut f: impl FnMut(&ExecutionContext) -> Result<()>) -> Result<f64> {
    let ctx = ExecutionContext::new(s.clone());
    f(&ctx)?;
    s.synchronize()?;
    let t0 = Instant::now();
    f(&ctx)?;
    s.synchronize()?;
    let one = t0.elapsed().as_secs_f64();
    let batch = ((0.1 / one).ceil() as usize).clamp(1, 1000);
    let mut v = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..batch {
            f(&ctx)?;
        }
        s.synchronize()?;
        v.push(t0.elapsed().as_secs_f64() * 1e3 / batch as f64);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(v[2])
}

fn rel_l2(a: &[f16], b: &[f16]) -> f64 {
    let (mut e, mut r) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (x.to_f32() as f64, y.to_f32() as f64);
        e += (x - y) * (x - y);
        r += y * y;
    }
    (e / r.max(1e-30)).sqrt()
}

fn main() -> Result<()> {
    grout::model::enable_jit_disk_cache();
    let sizes: Vec<usize> = std::env::var("SIZES")
        .unwrap_or_else(|_| "1024,8192,32768,65536,131072".into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let kbias: f32 = std::env::var("KBIAS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let qamp: f32 = std::env::var("QAMP").ok().and_then(|v| v.parse().ok()).unwrap_or(2.0);
    let kamp: f32 = std::env::var("KAMP").ok().and_then(|v| v.parse().ok()).unwrap_or(2.0);
    let kernels = std::env::var("KERNELS").unwrap_or_else(|_| "f16,fp8,quant".into());
    let s = Context::new(0)?.new_stream()?;
    let scale = 1.0f32 / (D as f32).sqrt();
    let bias: Vec<f32> = if kbias != 0.0 {
        fill(D, 99, kbias, &[]).iter().map(|x| x.to_f32()).collect()
    } else {
        Vec::new()
    };
    let had = upload(&s, fmha_fp8::hadamard(), &[D, D])?;
    let rotate = fmha_fp8::rotate_from_env();
    for &l in &sizes {
        let lp = l.next_multiple_of(64);
        let q = upload(&s, fill(l * NH * D, 1, qamp, &[]), &[l, NH, D])?;
        let k = upload(&s, fill(NKV * l * D, 2, kamp, &bias), &[NKV, l, D])?;
        let v = upload(&s, fill(NKV * l * D, 3, 1.0, &[]), &[NKV, l, D])?;
        let sz = fmha_fp8::qkv8_bytes(l, NH, NKV);
        let bufs: Vec<Tensor<u8>> = sz.iter().map(|&n| zeros_u8(&s, n)).collect::<Result<_>>()?;
        let q8: Tensor<f8e4m3fn> = as_t(&bufs[0], &[l, NH, D]);
        let qs: Tensor<f8e8m0fnu> = as_t(&bufs[1], &[l, NH, fmha_fp8::DS]);
        let k8: Tensor<f8e4m3fn> = as_t(&bufs[2], &[NKV, l, D]);
        let ks: Tensor<f8e8m0fnu> = as_t(&bufs[3], &[NKV, l, fmha_fp8::DS]);
        let v8: Tensor<f8e4m3fn> = as_t(&bufs[4], &[NKV, l, D]);
        let vs: Tensor<f8e8m0fnu> = as_t(&bufs[5], &[NKV, l.div_ceil(32), D]);
        let kv = Qkv8 { t: l, q8: &q8, qs: &qs, k8: &k8, ks: &ks, v8: &v8, vs: &vs, had: &had, rotate };
        let flops = 4.0 * (l as f64).powi(2) * D as f64 * NH as f64;
        let mut outs: Vec<(String, Vec<f16>)> = Vec::new();
        for kern in kernels.split(',') {
            let out = api::zeros::<f16>(&[lp, NH, D]).sync_on(&s)?;
            let ms = match kern {
                "f16" => time(&s, |ctx| {
                    let o = unsafe { grout::nemotron_decision::fmha_masked::alias(&out) };
                    let part = o.partition([64, 1, D]).map([1, 1, 1], (lp / 64 * NH) as u32);
                    let _ = unsafe {
                        fmha_prefill_causal_mapped(value(part), value(&q), value(&k), value(&v), value(scale), value((NH / NKV) as i32), value(l as i32), value(0i32))
                            .generics(vec!["64".into(), "64".into(), D.to_string(), "0".into(), ((l % 64 == 0) as i32).to_string(), "2".into(), "1".into(), "1".into(), "1".into()])
                            .compile_options(CompileOptions::default().occupancy(2))
                            .execute(ctx)
                            .map_err(|e| anyhow!("f16: {e:?}"))?
                    };
                    Ok(())
                })?,
                "quant" => time(&s, |ctx| fmha_fp8::launch_quant(ctx, &kv, &q, &k, &v, NH, NKV))?,
                "fp8" => {
                    {
                        let ctx = ExecutionContext::new(s.clone());
                        fmha_fp8::launch_quant(&ctx, &kv, &q, &k, &v, NH, NKV)?;
                        s.synchronize()?;
                    }
                    time(&s, |ctx| fmha_fp8::launch_fmha_fp8(ctx, &out, &kv, NH, NKV, scale))?
                }
                _ => anyhow::bail!("unknown kernel {kern}"),
            };
            let tf = if kern == "quant" { 0.0 } else { flops / (ms * 1e-3) / 1e12 };
            let host: Vec<f16> = api::copy_device_to_host_vec(&Arc::new(out)).sync_on(&s)?;
            let err = match outs.iter().find(|(n, _)| n == "f16") {
                Some((_, r)) if kern != "quant" && kern != "f16" => format!(" relL2_vs_f16={:.3e}", rel_l2(&host[..l * NH * D], &r[..l * NH * D])),
                _ => String::new(),
            };
            println!("RESULT L={l} kernel={kern} ms/layer={ms:.3} TFLOP/s={tf:.1} x34={:.3}s{err}", ms * 34.0 / 1e3);
            outs.push((kern.to_string(), host));
        }
    }
    Ok(())
}
