//! Microbenchmark of the Inkling prefill attention kernel (`attention_prefill`)
//! on synthetic data: one 4096-row chunk against `pos0` earlier keys, global
//! (`window = 0`) or sliding (`window = 1024`), f16 cache, one segment.
//!
//! `cargo run --release --example inkling_attn_bench -- [pos0] [window] [t]`

use anyhow::Result;
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_core::Context;
use cutile::tensor::{Reshape, Tensor};
use cutile::tile_kernel::TileKernel;
use grout::inkling::kernels::{attention_prefill, attention_prefill_far};
use std::sync::Arc;
use std::time::Instant;

const HD: usize = 128;
const NH: usize = 24;
const NKV: usize = 8;
const REL: usize = 1024;
const QS_COLS: usize = 6552;
const QS_GATE: usize = 3456;
const QS_SINK: usize = 6528;

fn main() -> Result<()> {
    let a: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let pos0 = a.first().copied().unwrap_or(57344);
    let window = a.get(1).copied().unwrap_or(0);
    let t = a.get(2).copied().unwrap_or(4096);
    let max_seq = (pos0 + t).next_multiple_of(64);
    let s = Context::new(0)?.new_stream()?;
    let up16 = |n: usize, shape: &[usize], scale: f32| -> Result<Arc<Tensor<f16>>> {
        let v: Vec<f16> = (0..n).map(|i| f16::from_f32((((i * 2654435761) >> 7) % 1000) as f32 / 1000.0 * scale - scale / 2.0)).collect();
        let d = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(&s)?;
        Ok(Arc::new(d.reshape(shape).map_err(|e| anyhow::anyhow!("{e:?}"))?))
    };
    let up32 = |n: usize, shape: &[usize], scale: f32| -> Result<Arc<Tensor<f32>>> {
        let v: Vec<f32> = (0..n).map(|i| (((i * 2654435761) >> 7) % 1000) as f32 / 1000.0 * scale - scale / 2.0).collect();
        let d = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(&s)?;
        Ok(Arc::new(d.reshape(shape).map_err(|e| anyhow::anyhow!("{e:?}"))?))
    };
    let out = Arc::new(api::zeros::<f16>(&[t, NH * HD]).sync_on(&s)?);
    let q = up16(t * NH * HD, &[t, NH, HD], 1.0)?;
    let k = up16(NKV * max_seq * HD, &[NKV, max_seq, HD], 1.0)?;
    let v = up16(NKV * max_seq * HD, &[NKV, max_seq, HD], 1.0)?;
    let rel = up32(t * NH * REL, &[t, NH, REL], 1.0)?;
    let qs = up32(t * QS_COLS, &[t, QS_COLS], 1.0)?;
    let pos = {
        let d = api::copy_host_vec_to_device(&Arc::new(vec![pos0 as i32])).sync_on(&s)?;
        Arc::new(d.reshape(&[1]).map_err(|e| anyhow::anyhow!("{e:?}"))?)
    };
    let rows_p = t.next_multiple_of(64);
    let st_m = Arc::new(api::zeros::<f32>(&[rows_p, NH]).sync_on(&s)?);
    let st_l = Arc::new(api::zeros::<f32>(&[rows_p, NH]).sync_on(&s)?);
    let st_acc = Arc::new(api::zeros::<f32>(&[rows_p, NH, HD]).sync_on(&s)?);
    // FAR_OPT=o<occupancy>,w<worker warps>,c<min ctas/sm>
    let opts_of = |var: &str| {
        let mut o = cutile::tile_kernel::CompileOptions::new();
        for p in std::env::var(var).unwrap_or_default().split(',').filter(|p| !p.is_empty()) {
            let n: i32 = p[1..].parse().unwrap();
            o = match &p[..1] { "o" => o.occupancy(n), "w" => o.num_worker_warps_per_cta(n), "c" => o.min_ctas_per_sm(n), _ => o };
        }
        o
    };
    let opts = || opts_of("FAR_OPT");
    let main_opts = || opts_of("MAIN_OPT");
    let far_bm: usize = std::env::var("FAR_BM").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let far_bn: usize = std::env::var("FAR_BN").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let far = std::env::var("FAR").map(|v| v == "1").unwrap_or(false) && window == 0;
    let run = || -> Result<()> {
        if far {
            unsafe {
                attention_prefill_far(
                    q.clone(), k.clone(), v.clone(), pos.clone(), (NH / NKV) as i32, REL as i32,
                    1.0 / (HD as f32).sqrt(), 0.0, 0.0, (1 << 23) as f32,
                    st_m.clone(), st_l.clone(), st_acc.clone(), 1,
                )
                .generics(vec![far_bm.to_string(), far_bn.to_string()])
                .grid((t.div_ceil(far_bm) as u32, NH as u32, 1))
                .compile_options(opts())
                .sync_on(&s)?;
            }
        }
        unsafe {
            attention_prefill(
                out.clone(), q.clone(), k.clone(), v.clone(), rel.clone(), qs.clone(), pos.clone(),
                t as f32, window as i32, (NH / NKV) as i32, NH as i32, REL as i32,
                (QS_GATE / HD) as i32, QS_SINK as i32, 1.0 / (HD as f32).sqrt(), 1 << 30,
                0.0, 0.0, (1 << 23) as f32, st_m.clone(), st_l.clone(), st_acc.clone(), (!far) as i32, 1, far as i32,
            )
            .generics(vec!["64".to_string(), "64".to_string()])
            .grid((t.div_ceil(64) as u32, NH as u32, 1))
            .compile_options(main_opts())
            .sync_on(&s)?;
        }
        Ok(())
    };
    run()?;
    let reps = 10;
    let t0 = Instant::now();
    for _ in 0..reps {
        run()?;
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
    let keys: f64 = (0..t)
        .map(|i| {
            let p = pos0 + i + 1;
            if window > 0 { p.min(window) as f64 } else { p as f64 }
        })
        .sum();
    let tflops = keys * NH as f64 * HD as f64 * 4.0 / (ms * 1e-3) / 1e12;
    println!("attention_prefill far={far} pos0={pos0} window={window} t={t}: {ms:.3} ms, {tflops:.1} TFLOP/s (useful)");
    Ok(())
}
