//! Muse Glimmer prefill / decode throughput on synthetic token ids.
//!
//! `gpu-run -m "glimmer bench" -M 12 -- target/release/glimmer_bench -p 512,2048,8192 -n 64 --depth 0,32768`
//!
//! Every cell runs `--reps` times after one discarded run; the median is printed with the spread. Compare builds or
//! policies interleaved (ABBA), not by numbers from separate sessions.

use anyhow::{Context, Result, ensure};
use clap::Parser;
use grout::glimmer::engine::{BlockKind, BlockOpts, Engine, EngineOptions, MlpPrefill, Policy};
use grout::glimmer::config::{HIDDEN, INTER};
use grout::glimmer::fp8::{self, SLICE_ROWS, Tiles};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/muse_glimmer_1_5_nvfp4")]
    model: PathBuf,
    /// Prompt lengths (empty: none).
    #[arg(short, long, value_delimiter = ',', default_value = "128,512,2048,8192")]
    prompt: Vec<usize>,
    /// Decode steps per depth (0: none).
    #[arg(short, long, default_value_t = 64)]
    n: usize,
    /// Committed tokens before the measured prefill / decode.
    #[arg(long, value_delimiter = ',', default_value = "0")]
    depth: Vec<usize>,
    /// Policies to compare in one process, interleaved: comma list of `reference` or an MLP prefill arithmetic
    /// (w4a16, static, dynamic, w4a4x2) on top of `fast`.
    #[arg(long, value_delimiter = ',', default_value = "w4a16")]
    policy: Vec<String>,
    #[arg(long, default_value_t = 2048)]
    chunk: usize,
    #[arg(long)]
    kv_dtype: Option<String>,
    /// Step block sizes (1..=16) to time at each depth: a whole block with attention and the logits of all its rows.
    #[arg(long, value_delimiter = ',')]
    blocks: Vec<usize>,
    /// `3inst` trellis MLP file, instead of the checkpoint's NVFP4 MLPs.
    #[arg(long)]
    trellis_mlp: Option<PathBuf>,
    /// Plans of the FP8 trellis GEMMs to compare like policies: `GATE_UP:DOWN`, each `auto` or `MB[/BMxBNxBKxLAT]` (most MB per
    /// slice, tile). L2 keeps unpacked lines for long: compare slice sizes in separate processes.
    #[arg(long, value_delimiter = ',')]
    fp8: Vec<String>,
    #[arg(long, default_value_t = 5)]
    reps: usize,
}

/// `--fp8` for `t` rows.
fn parse_fp8(s: &str, t: usize) -> Result<[Option<(usize, Tiles)>; 2]> {
    let one = |s: &str, n: usize, k: usize| -> Result<Option<(usize, Tiles)>> {
        if s == "auto" {
            return Ok(None);
        }
        let (mb, tl) = s.split_once('/').map_or((s, None), |(a, b)| (a, Some(b)));
        let rows = ((mb.parse::<f64>()? * 1e6) as usize / k / SLICE_ROWS * SLICE_ROWS).min(n);
        let Some(tl) = tl else { return Ok(Some((rows, fp8::tile(t, rows, k)))) };
        let v = tl.split('x').map(|x| Ok(x.parse()?)).collect::<Result<Vec<usize>>>()?;
        ensure!(v.len() == 4, "--fp8 tile `{tl}`");
        Ok(Some((rows, Tiles { bm: v[0], bn: v[1], bk: v[2], lat: v[3], gm: 16 })))
    };
    let (g, d) = s.split_once(':').context("--fp8: GATE_UP:DOWN")?;
    Ok([one(g, 2 * INTER, HIDDEN)?, one(d, HIDDEN, INTER)?])
}

fn ids(n: usize, salt: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 7919 + salt * 104_729 + 13) % 199_000) as u32).collect()
}

fn summary(v: &mut [f64]) -> String {
    v.sort_by(f64::total_cmp);
    format!("{:9.1} tok/s (min {:.1}, max {:.1})", v[v.len() / 2], v[0], v[v.len() - 1])
}

fn main() -> Result<()> {
    let a = Args::parse();
    let mut policies: Vec<(String, Policy)> = a
        .policy
        .iter()
        .map(|p| {
            let pol = if p == "reference" {
                Policy::reference()
            } else {
                Policy { mlp_prefill: MlpPrefill::parse(p)?, ..Policy::parse("fast")? }
            };
            Ok((p.clone(), pol))
        })
        .collect::<Result<_>>()?;
    if !a.fp8.is_empty() {
        let pol = policies[0].1;
        policies = a.fp8.iter().map(|f| (f.clone(), pol)).collect();
    }
    let deepest = a.depth.iter().max().copied().unwrap_or(0);
    let longest = a.prompt.iter().max().copied().unwrap_or(0).max(a.n + 1);
    // The arena has the W4A4 buffers if any policy needs them.
    let load_policy = policies.iter().map(|p| p.1).find(|p| p.mlp_prefill.one_term()).unwrap_or(policies[0].1);
    let opts = EngineOptions { max_seq: deepest + longest.max(16), chunk: a.chunk, policy: load_policy, kv: a.kv_dtype.clone(), trellis_mlp: a.trellis_mlp.clone(), ..Default::default() };
    let mut e = Engine::load(&a.model, &opts)?;
    println!("{}", e.weights.stats.summary());
    for &d in &a.depth {
        e.reset();
        if d > 0 {
            let t0 = Instant::now();
            e.prefill(&ids(d, 1))?;
            e.logits((d - 1) % e.chunk(), 1)?;
            println!("fill {d} tokens from empty (once): {:.1} tok/s", d as f64 / t0.elapsed().as_secs_f64());
        }
        // Rewinding to `d` needs the ring rows a long prefill overwrites: keep real copies.
        let snap = e.kv().snapshot(e.stream(), grout::glimmer::kv::Place::Device, grout::glimmer::kv::Scope::Local)?;
        for &p in &a.prompt {
            let mut t = vec![Vec::new(); policies.len()];
            // Synchronized stages (GROUT_GLIMMER_PROFILE=1), ms.
            let mut stages = vec![std::collections::BTreeMap::<&str, (Vec<f64>, usize)>::new(); policies.len()];
            for rep in 0..=a.reps {
                for j in 0..policies.len() {
                    // A B | B A order.
                    let i = if rep % 2 == 0 { j } else { policies.len() - 1 - j };
                    e.policy = policies[i].1;
                    if !a.fp8.is_empty() {
                        e.fp8_plan = parse_fp8(&a.fp8[i], p)?;
                    }
                    let s = e.stream().clone();
                    e.kv_mut().restore(&s, &snap)?;
                    e.take_profile();
                    let x = ids(p, 2 + rep);
                    let t0 = Instant::now();
                    e.prefill(&x)?;
                    e.logits((p - 1) % e.chunk(), 1)?;
                    let prof = e.take_profile();
                    if rep > 0 {
                        for (k, s, n) in prof {
                            let x = stages[i].entry(k).or_insert((Vec::new(), n));
                            x.0.push(s * 1e3);
                        }
                    }
                    if rep > 0 {
                        t[i].push(p as f64 / t0.elapsed().as_secs_f64());
                    }
                }
            }
            for (st, (name, _)) in stages.iter_mut().zip(&policies) {
                let mut v: Vec<(&str, f64, usize)> = st.iter_mut().map(|(k, (v, n))| { v.sort_by(f64::total_cmp); (*k, v[v.len() / 2], *n) }).collect();
                v.sort_by(|a, b| b.1.total_cmp(&a.1));
                if !v.is_empty() {
                    let total: f64 = v.iter().map(|x| x.1).sum();
                    let line: Vec<String> = v.iter().map(|(k, s, n)| format!("{k} {s:.1} ms {:.1}% ({n})", 100.0 * s / total)).collect();
                    println!("  stages pp{p} {name}: {}", line.join(", "));
                }
            }
            for (i, (name, _)) in policies.iter().enumerate() {
                println!("pp{p:<6} depth {d:<7} {name:<34} {}", summary(&mut t[i]));
            }
        }
        for &m in &a.blocks {
            // The block is rolled back each time, so every one runs at the same depth. The first two build the graph.
            let x = ids(m, 5);
            let mut t = Vec::new();
            let st = e.stream().clone();
            e.kv_mut().restore(&st, &snap)?;
            for i in 0..2 + 32 * a.reps {
                let t0 = Instant::now();
                e.forward_block(&x, BlockKind::Step, &mut BlockOpts::default())?;
                e.logits(0, m)?;
                e.stream().synchronize().map_err(|x| anyhow::anyhow!("sync: {x:?}"))?;
                let dt = t0.elapsed().as_secs_f64() * 1e3;
                e.rollback()?;
                if i >= 2 {
                    t.push(dt);
                }
            }
            t.sort_by(f64::total_cmp);
            let q = |f: f64| t[((t.len() - 1) as f64 * f) as usize];
            println!("block M={m:<3} depth {d:<7} {:7.3} ms (p10 {:.3}, p90 {:.3})", q(0.5), q(0.1), q(0.9));
        }
        if a.n > 0 {
            let mut t = Vec::new();
            for rep in 0..=a.reps {
                let s = e.stream().clone();
                e.kv_mut().restore(&s, &snap)?;
                e.prefill(&ids(1, 3))?;
                let t0 = Instant::now();
                for i in 0..a.n {
                    e.decode(1000 + i as u32)?;
                    e.logits(0, 1)?;
                }
                if rep > 0 {
                    t.push(a.n as f64 / t0.elapsed().as_secs_f64());
                }
            }
            println!("tg{:<6} depth {d:<7} {:<10} {}", a.n, "w4a16", summary(&mut t));
        }
    }
    Ok(())
}
