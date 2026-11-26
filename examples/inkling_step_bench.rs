//! Measures Inkling-2-Mini forward cost vs tokens per step at a nonzero
//! position. Configs are interleaved and repeated so drift/contention shows.
//!
//! cargo run --release --example inkling_step_bench -- <model_dir> [ctx] [reps]
//! MODE=nsys T=<t>: one prefill, then `reps` eager t-token chunks after a 2 s
//! idle gap (split the profile on that gap).

use anyhow::Result;
use grout::inkling::InklingEngine;
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model = PathBuf::from(&args[1]);
    let ctx: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(512);
    let reps: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(20);

    let mut e = InklingEngine::load(&model, ctx + 8192, 1024)?;
    // Varied real text so routed experts look like real decoding.
    let text = std::fs::read_to_string("README.md")?.repeat(12);
    let all = e.encode(&text)?;
    anyhow::ensure!(all.len() > ctx + 8192, "not enough text");
    let ids = all[..ctx].to_vec();
    let tail = &all[ctx..];

    if std::env::var("MODE").as_deref() == Ok("nsys") {
        let t: usize = std::env::var("T").ok().map(|s| s.parse().unwrap()).unwrap_or(1);
        e.set_cuda_graphs_enabled(false);
        e.reset()?;
        e.prefill(&ids)?;
        let mut off = 0;
        for _ in 0..3 {
            e.prefill(&tail[off..off + t])?;
            off += t;
        }
        std::thread::sleep(Duration::from_secs(2));
        let t0 = Instant::now();
        for _ in 0..reps {
            e.prefill(&tail[off..off + t])?;
            off += t;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        println!("nsys: {reps} eager t={t} steps after the gap: {ms:.2} ms/step");
        return Ok(());
    }

    // (label, graphs, tokens per step)
    let plan: &[(&str, bool, usize)] = &[
        ("eager", false, 1),
        ("eager", false, 8),
        ("graph", true, 1),
        ("eager", false, 2),
        ("eager", false, 4),
        ("eager", false, 8),
        ("eager", false, 16),
        ("graph", true, 1),
        ("eager", false, 1),
        ("eager", false, 8),
    ];
    for &(label, graphs, t) in plan {
        e.set_cuda_graphs_enabled(graphs);
        e.reset()?;
        e.prefill(&ids)?;
        let mut off = 0;
        let mut run = |e: &mut InklingEngine, off: &mut usize| -> Result<()> {
            if t == 1 {
                e.step(tail[*off])?;
            } else {
                e.prefill(&tail[*off..*off + t])?;
            }
            *off += t;
            Ok(())
        };
        for _ in 0..4 {
            run(&mut e, &mut off)?;
        }
        let t0 = Instant::now();
        for _ in 0..reps {
            run(&mut e, &mut off)?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        println!("ctx={ctx}  {label} t={t:>2}: {ms:7.2} ms/step");
    }
    Ok(())
}
