//! Attention microbenchmark for Muse Glimmer (no checkpoint): `glimmer::attn::attention` over all 39 local and 13
//! global layers' caches (so the L2 holds none of them at long context).
//!
//! `gpu-run -m "glimmer attn bench" -M 8 -- glimmer_attn_bench [--fmt f16|nvfp4|nvfp4,own|nvfp4,own,fp8] [--ctx 2048,32768,..] [--t 1,16,2048]
//! [--path fast|reference] [--pass rows (nvfp4,own: keys per attention pass)] [--expand 1 (gl_expand only)] [--reps N] [--graph 1] [--prep 1 (QK norm + cache write only)]`
//!
//! Prints us per layer (wall time of a stream-ordered run of every layer of the kind / layers), for prefill blocks the
//! ideal QK + PV rate in TFLOP/s, and for small blocks the cache bytes one pass reads / time.

use anyhow::{Result, anyhow};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::Context;
use grout::cuda_graph_cond::PlainGraph;
use grout::glimmer::attn::*;
use grout::glimmer::kv::*;
use grout::qwen4::{Alloc, StepBuf, StepParams};
use std::time::Instant;

fn arg(name: &str, default: &str) -> String {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned()).unwrap_or(default.into())
}

fn list(s: &str) -> Vec<usize> {
    s.split(',').map(|x| x.trim().parse().expect("a number")).collect()
}

fn main() -> Result<()> {
    grout::model::enable_jit_disk_cache();
    let fmt = arg("--fmt", "f16");
    let ctxs = list(&arg("--ctx", "2048,32768,131072"));
    let ts = list(&arg("--t", "1,2,4,8,16,2048"));
    let reps: usize = arg("--reps", "5").parse()?;
    let graphs = arg("--graph", "0") != "0";
    let expand_only = arg("--expand", "0") != "0";
    let prep_only = arg("--prep", "0") != "0";
    let path = if arg("--path", "fast") == "reference" { AttnPath::Reference } else { AttnPath::Fast };
    let stream = Context::new(0).map_err(|e| anyhow!("{e:?}"))?.new_stream().map_err(|e| anyhow!("{e:?}"))?;
    #[allow(unused_unsafe)]
    let sync = || unsafe { stream.synchronize() }.map_err(|e| anyhow!("{e:?}"));
    let t_max = 2048.max(*ts.iter().max().unwrap());
    let max_seq = ctxs.iter().max().unwrap() + t_max;
    let cfg = KvConfig::glimmer(max_seq, t_max).with_format(&fmt)?;
    let mut kv = GlimmerKv::new(&stream, cfg)?;
    let sc = AttnScratch::new(&stream, t_max)?;
    // One pass, or --pass rows.
    let pass = arg("--pass", "0").parse::<usize>()?;
    let x = if kv.config().expands() { Some(KvExpand::new(&stream, if pass > 0 { pass } else { max_seq }, t_max, kv.config().fp8_prefill())?) } else { None };
    let step = StepBuf::new(&stream)?;
    let mut a = Alloc::new(&stream);
    let proj = a.zeros::<f32>(&[t_max, QKVG_ROWS])?;
    let out = a.zeros(&[t_max, Q_DIM])?;
    preload()?;
    println!("{fmt} {path:?} graph {graphs} splits {:?}", splits());
    println!("{:>8} {:>6} {:>7} {:>12} {:>10} {:>9}", "ctx", "t", "kind", "us/layer", "TFLOP/s", "GB/s");
    for &n in &ctxs {
        kv.reset();
        while kv.len() < n {
            let t = t_max.min(n - kv.len());
            kv.begin_block(t)?;
            kv.commit(t)?;
        }
        for &t in &ts {
            for kind in [LayerKind::Local, LayerKind::Global] {
                let layers: Vec<usize> = (0..kv.layers.len()).filter(|&l| kv.layers[l].kind == kind).collect();
                let mut best = f64::MAX;
                let record = |kv: &GlimmerKv, ctx: &ExecutionContext| -> Result<()> {
                    if let (true, Some(x), Some((pos0, _))) = (expand_only, &x, kv.block()) {
                        return layers.iter().filter(|_| kind == LayerKind::Global).try_for_each(|&l| match x.fp8() {
                            Some(f) => quant_fp8(ctx, kv, l, f, 0, pos0 / KV_TILE * KV_TILE),
                            None => expand(ctx, kv, l, x, 0, pos0),
                        });
                    }
                    layers.iter().try_for_each(|&l| if prep_only { prep(ctx, &step.dev, t, kv, l, &proj, &sc, x.as_ref()) } else { attention(ctx, &step.dev, t, kv, l, &proj, &sc, x.as_ref(), &out, path) })
                };
                let graph = if graphs {
                    kv.begin_block(t)?;
                    let g = PlainGraph::capture(&stream, |ctx| record(&kv, ctx))?;
                    kv.rollback()?;
                    Some(g)
                } else {
                    None
                };
                for rep in 0..=reps {
                    let pos0 = kv.begin_block(t)?;
                    step.set(&stream, &StepParams::chunk(pos0, t))?;
                    sync()?;
                    let t0 = Instant::now();
                    if let Some(g) = &graph {
                        // SAFETY: every buffer outlives the graph.
                        unsafe { g.launch(&stream)? };
                        sync()?;
                    } else {
                        let ctx = ExecutionContext::new(stream.clone());
                        record(&kv, &ctx)?;
                        sync()?;
                    }
                    if rep > 0 {
                        best = best.min(t0.elapsed().as_secs_f64() / layers.len() as f64);
                    }
                    kv.rollback()?;
                }
                let keys = |p: usize| if kind == LayerKind::Local { (p + 1).min(WINDOW) } else { p + 1 };
                let total: usize = (n..n + t).map(keys).sum();
                let flops = 4.0 * (32 * 128) as f64 * total as f64;
                let row = if kind == LayerKind::Local { KvFormat::F16 } else { kv.config().format }.row_bytes();
                let bytes = (keys(n) * KV_BLOCKS * row) as f64;
                println!(
                    "{n:>8} {t:>6} {:>7} {:>12.2} {:>10.1} {:>9.0}",
                    format!("{kind:?}"),
                    best * 1e6,
                    flops / best / 1e12,
                    bytes / best / 1e9
                );
            }
        }
    }
    Ok(())
}
