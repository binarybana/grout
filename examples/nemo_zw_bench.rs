//! PLAN_ZERO_WARMUP_GRAPHS Phase 0 microbenchmarks (zero-warmup core agent).
//!
//! 1. Early-exit CTA overhead of the `dense_fp4` GEMMs: a launch over
//!    `cap`-row views whose grid covers `cap` rows with the device length
//!    `d_t = T` (CTAs past T exit) vs the exact `T`-row launch, at the
//!    Nemotron-Decision projection shapes, NVFP4 and FP8, tiles dispatched
//!    for T. Also checks the valid rows are bit-identical.
//! 2. Attention: `kernels::fmha_prefill_causal_mapped` (scalar kv_len,
//!    `EVEN_K = (T % 64 == 0)`, the engine's f16 path before) vs
//!    `nemotron_decision::fmha_f16` (device kv_len, run-time tail masking)
//!    over exact views and over `cap`-row views (K / V tail rows NaN-poisoned,
//!    grid over `cap`), bit-identity checked.
//!
//! ```text
//! cargo build --release --example nemo_zw_bench
//! gpu-run -m "zw bench" -M 8 -- ./target/release/examples/nemo_zw_bench [--gemm] [--fmha]
//! ```

use anyhow::{Result, anyhow, ensure};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext, value};
use cutile::cuda_core::{Context, Stream, f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::{IntoPartition, Reshape, Tensor};
use cutile::tile_kernel::{CompileOptions, TileKernel};
use grout::dense_fp4::{self, Fp8Weight, Nvfp4Weight, RowLimit};
use std::sync::Arc;
use std::time::Instant;

fn up<T: cutile::DType>(s: &Arc<Stream>, v: Vec<T>, shape: &[usize]) -> Result<Arc<Tensor<T>>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
}

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn view<T: cutile::DType, U: cutile::DType>(s: &Arc<Stream>, base: &Tensor<U>, off_bytes: usize, shape: &[usize], strides: Option<&[usize]>) -> Tensor<T> {
    let st: Vec<i32> = match strides {
        Some(v) => v.iter().map(|&x| x as i32).collect(),
        None => {
            let mut v = vec![1i32; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                v[i] = v[i + 1] * shape[i + 1] as i32;
            }
            v
        }
    };
    unsafe { Tensor::borrow_raw_parts(dptr(base) + off_bytes as u64, s.context().clone(), shape.iter().map(|&d| d as i32).collect(), st) }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Seconds per call of `f` (median of 7 timed batches of `iters`); a fresh
/// context per batch.
fn time(s: &Arc<Stream>, iters: usize, mut f: impl FnMut(&ExecutionContext) -> Result<()>) -> Result<f64> {
    {
        let ctx = ExecutionContext::new(s.clone());
        f(&ctx)?;
        s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    }
    let mut v = Vec::new();
    for _ in 0..7 {
        let ctx = ExecutionContext::new(s.clone());
        let t0 = Instant::now();
        for _ in 0..iters {
            f(&ctx)?;
        }
        s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        v.push(t0.elapsed().as_secs_f64() / iters as f64);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(v[v.len() / 2])
}

fn d_t(s: &Arc<Stream>, t: usize) -> Result<Arc<Tensor<i32>>> {
    up(s, vec![t as i32], &[1])
}

fn host<T: cutile::DType + Copy>(s: &Arc<Stream>, t: &Tensor<T>, n: usize) -> Result<Vec<T>> {
    let mut v = api::copy_device_to_host_vec(&Arc::new(view::<T, T>(s, t, 0, &[n], None))).sync_on(s)?;
    v.truncate(n);
    Ok(v)
}

const PAIRS: [(usize, usize); 9] = [(128, 128), (129, 192), (140, 192), (257, 320), (300, 320), (513, 1024), (513, 2048), (1025, 2048), (1024, 2048)];

fn gemm_bench(s: &Arc<Stream>) -> Result<()> {
    let mut r = Rng(0x1234_5678_9abc_def1);
    let mmax = 2048;
    println!("## GEMM early exit: exact T-row launch vs cap-row views + grid over cap, d_t = T (us/call, median of 7)");
    for (name, n, k) in [("o", 4096usize, 4096usize), ("qkv", 6144, 4096), ("down", 4096, 14336), ("gate_up", 28672, 4096)] {
        let wp: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
        let wsc: Vec<u8> = (0..n * k / 16).map(|_| 0x28 + (r.next() % 40) as u8).collect();
        let wpb = up(s, wp, &[n * k / 2])?;
        let wsb = up(s, wsc, &[n * k / 16])?;
        let w4 = Nvfp4Weight { codes: view(s, &*wpb, 0, &[n, k / 2], None), scales: view(s, &*wsb, 0, &[n, k / 16], None), n, k };
        let w8b = up(s, (0..n * k).map(|_| (r.next() as u8) & 0x77).collect::<Vec<u8>>(), &[n * k])?;
        let w8 = Fp8Weight { codes: view(s, &*w8b, 0, &[n, k], None), n, k };
        let a4b = up(s, (0..mmax * k / 2).map(|_| r.next() as u8).collect::<Vec<u8>>(), &[mmax * k / 2])?;
        let a4s = up(s, (0..mmax * k / 16).map(|_| 0x30 + (r.next() % 20) as u8).collect::<Vec<u8>>(), &[mmax * k / 16])?;
        let a8b = up(s, (0..mmax * k).map(|_| (r.next() as u8) & 0x77).collect::<Vec<u8>>(), &[mmax * k])?;
        let out = up(s, vec![0f32; mmax * n], &[mmax * n])?;
        let out2 = up(s, vec![0f32; mmax * n], &[mmax * n])?;
        for (t, cap) in PAIRS {
            let dt = d_t(s, t)?;
            let tiles4 = dense_fp4::gemm_tiles(true, t, n, k);
            let tiles8 = dense_fp4::gemm_tiles(false, t, n, k);
            let iters = 30;
            let run4 = |ctx: &ExecutionContext, rows: usize, o: &Tensor<f32>, lim: Option<RowLimit>| -> Result<()> {
                let a = view::<f4e2m1fnx2, u8>(s, &*a4b, 0, &[rows, k / 2], None);
                let sc = view::<f8e4m3fn, u8>(s, &*a4s, 0, &[rows, k / 16], None);
                let ov = view::<f32, f32>(s, o, 0, &[rows, n], None);
                dense_fp4::gemm_nvfp4_tiles_lim(ctx, &ov, &a, &sc, &w4, 0.5, false, tiles4, lim)
            };
            let run8 = |ctx: &ExecutionContext, rows: usize, o: &Tensor<f32>, lim: Option<RowLimit>| -> Result<()> {
                let a = view::<f8e4m3fn, u8>(s, &*a8b, 0, &[rows, k], None);
                let ov = view::<f32, f32>(s, o, 0, &[rows, n], None);
                dense_fp4::gemm_fp8_tiles_lim(ctx, &ov, &a, &w8, 0.5, false, tiles8, lim)
            };
            let exact = |rows| Some(RowLimit { d_t: &dt, m: rows, grid_m: rows });
            let capl = Some(RowLimit { d_t: &dt, m: t, grid_m: cap });
            let e4 = time(s, iters, |c| run4(c, t, &out, exact(t)))?;
            let c4 = time(s, iters, |c| run4(c, cap, &out2, capl))?;
            let e8 = time(s, iters, |c| run8(c, t, &out, exact(t)))?;
            let c8 = time(s, iters, |c| run8(c, cap, &out2, capl))?;
            // Valid rows bit-identical (last run of each wrote out / out2: FP8).
            let ctx = ExecutionContext::new(s.clone());
            run4(&ctx, t, &out, exact(t))?;
            run4(&ctx, cap, &out2, capl)?;
            s.synchronize()?;
            let (h1, h2) = (host(s, &out, t * n)?, host(s, &out2, t * n)?);
            let same4 = h1.iter().zip(&h2).all(|(a, b)| a.to_bits() == b.to_bits());
            run8(&ctx, t, &out, exact(t))?;
            run8(&ctx, cap, &out2, capl)?;
            s.synchronize()?;
            let (h1, h2) = (host(s, &out, t * n)?, host(s, &out2, t * n)?);
            let same8 = h1.iter().zip(&h2).all(|(a, b)| a.to_bits() == b.to_bits());
            println!(
                "{name:8} T={t:5} cap={cap:5} nvfp4 {}x{}: exact {:7.1} cap {:7.1} ({:+5.1}%){} | fp8 {}x{}: exact {:7.1} cap {:7.1} ({:+5.1}%){}",
                tiles4.bm,
                tiles4.bn,
                e4 * 1e6,
                c4 * 1e6,
                (c4 / e4 - 1.0) * 100.0,
                if same4 { "" } else { " BITS DIFFER" },
                tiles8.bm,
                tiles8.bn,
                e8 * 1e6,
                c8 * 1e6,
                (c8 / e8 - 1.0) * 100.0,
                if same8 { "" } else { " BITS DIFFER" },
            );
        }
    }
    Ok(())
}

fn fmha_bench(s: &Arc<Stream>) -> Result<()> {
    use grout::nemotron_decision::fmha_f16;
    const D: usize = 128;
    const NH: usize = 32;
    const NKV: usize = 8;
    let lmax = 2048;
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let mut rnd = |n: usize, a: f32| -> Vec<f16> { (0..n).map(|_| f16::from_f32(((r.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a)).collect() };
    let qh = rnd(lmax * NH * D, 2.0);
    let kh = rnd(NKV * lmax * D, 2.0);
    let vh = rnd(NKV * lmax * D, 1.0);
    let scale = 1.0f32 / (D as f32).sqrt();
    println!("## f16 attention: mapped (scalar kv_len, EVEN_K) vs fmha_f16 exact views vs fmha_f16 cap views + grid over cap (us/layer)");
    let cases: [(usize, usize); 10] = [(128, 128), (140, 192), (256, 256), (257, 320), (512, 512), (513, 1024), (1000, 1024), (1024, 1024), (1024, 2048), (2047, 2048)];
    for (t, cap) in cases {
        // Exact contiguous q [t, NH, D], k / v [NKV, t, D].
        let q = up(s, qh[..t * NH * D].to_vec(), &[t, NH, D])?;
        let kx: Vec<f16> = (0..NKV).flat_map(|h| kh[h * lmax * D..h * lmax * D + t * D].to_vec()).collect();
        let vx: Vec<f16> = (0..NKV).flat_map(|h| vh[h * lmax * D..h * lmax * D + t * D].to_vec()).collect();
        let k = up(s, kx.clone(), &[NKV, t, D])?;
        let v = up(s, vx.clone(), &[NKV, t, D])?;
        // Cap buffers: q [cap, NH, D] (tail NaN), k / v [NKV, cap, D] head stride cap (tail NaN).
        let nan = f16::from_bits(0x7e00);
        let mut qc = qh[..t * NH * D].to_vec();
        qc.resize(cap * NH * D, nan);
        let mut kc = vec![nan; NKV * cap * D];
        let mut vc = vec![nan; NKV * cap * D];
        // Rows t..t64 zero (as the rope pack writes them), NaN past that.
        let t64 = t.next_multiple_of(64).min(cap);
        for h in 0..NKV {
            kc[h * cap * D..h * cap * D + t * D].copy_from_slice(&kx[h * t * D..(h + 1) * t * D]);
            vc[h * cap * D..h * cap * D + t * D].copy_from_slice(&vx[h * t * D..(h + 1) * t * D]);
            kc[h * cap * D + t * D..h * cap * D + t64 * D].fill(f16::from_f32(0.0));
            vc[h * cap * D + t * D..h * cap * D + t64 * D].fill(f16::from_f32(0.0));
        }
        let qcap = up(s, qc, &[cap, NH, D])?;
        let kcap = up(s, kc, &[NKV, cap, D])?;
        let vcap = up(s, vc, &[NKV, cap, D])?;
        let tp = t.next_multiple_of(64);
        let o1 = up(s, vec![f16::from_f32(0.0); tp.max(cap) * NH * D], &[tp.max(cap), NH, D])?;
        let o2 = up(s, vec![f16::from_f32(0.0); tp.max(cap) * NH * D], &[tp.max(cap), NH, D])?;
        let o3 = up(s, vec![f16::from_f32(0.0); tp.max(cap) * NH * D], &[tp.max(cap), NH, D])?;
        let dt = d_t(s, t)?;
        let even_k = (t % 64 == 0) as i32;
        let mapped = |ctx: &ExecutionContext| -> Result<()> {
            let att = view::<f16, f16>(s, &*o1, 0, &[tp, NH, D], None);
            let part = att.partition([64, 1, D]).map([1, 1, 1], ((tp / 64) * NH) as u32);
            let _ = unsafe {
                grout::kernels::fmha_prefill_causal_mapped(value(part), value(&*q), value(&*k), value(&*v), value(scale), value((NH / NKV) as i32), value(t as i32), value(0i32))
                    .generics(vec![64.to_string(), 64.to_string(), D.to_string(), "0".into(), even_k.to_string(), "2".into(), "1".into(), "1".into(), "1".into()])
                    .compile_options(CompileOptions::default().occupancy(2))
                    .execute(ctx)
                    .map_err(|e| anyhow!("mapped: {e:?}"))?
            };
            Ok(())
        };
        let iters = 30;
        let tm = time(s, iters, mapped)?;
        let n = t * NH * D;
        let h1 = host(s, &o1, n)?;
        ensure!(h1.iter().all(|x| x.to_f32().is_finite()), "mapped output not finite");
        let mut line = format!("T={t:5} cap={cap:5}: mapped {:7.1}", tm * 1e6);
        for flags in [(0, 0), (1, 0), (1, 1)] {
            let exact = |ctx: &ExecutionContext| -> Result<()> {
                let att = view::<f16, f16>(s, &*o2, 0, &[tp, NH, D], None);
                fmha_f16::launch_flags(ctx, &att, &q, &k, &v, &dt, t, NH, NKV, scale, flags)
            };
            let capped = |ctx: &ExecutionContext| -> Result<()> {
                let att = view::<f16, f16>(s, &*o3, 0, &[cap, NH, D], None);
                fmha_f16::launch_flags(ctx, &att, &qcap, &kcap, &vcap, &dt, cap, NH, NKV, scale, flags)
            };
            let te = time(s, iters, exact)?;
            let tc = time(s, iters, capped)?;
            let (h2, h3) = (host(s, &o2, n)?, host(s, &o3, n)?);
            let same2 = h1.iter().zip(&h2).all(|(a, b)| a.to_bits() == b.to_bits());
            let same3 = h1.iter().zip(&h3).all(|(a, b)| a.to_bits() == b.to_bits());
            line += &format!(
                " | q{}z{} exact {:6.1}{} cap {:6.1} ({:+5.1}%){}",
                flags.0,
                flags.1,
                te * 1e6,
                if same2 { "" } else { " DIFF" },
                tc * 1e6,
                (tc / tm - 1.0) * 100.0,
                if same3 { "" } else { " DIFF" },
            );
        }
        println!("{line}");
    }
    Ok(())
}

fn main() -> Result<()> {
    grout::model::enable_jit_disk_cache();
    let args: Vec<String> = std::env::args().collect();
    let all = !args.iter().any(|a| a == "--gemm" || a == "--fmha");
    let s = Context::new(0)?.new_stream()?;
    if all || args.iter().any(|a| a == "--fmha") {
        fmha_bench(&s)?;
    }
    if all || args.iter().any(|a| a == "--gemm") {
        gemm_bench(&s)?;
    }
    Ok(())
}
