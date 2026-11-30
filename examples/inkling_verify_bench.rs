//! Speculative round cost per verify size, with the captured spec graphs.
//!
//! cargo run --release --example inkling_verify_bench -- <model_dir> [ctxs=2600] [reps=30] [sizes=1,2,4,6,8,16]
//!
//! Prefills `ctx` tokens of README text, then times `reps` rounds of each
//! size as the speculative loop runs them (commit + draft + verify of
//! `rows` + readback; size 1 is a plain step), the verified block being
//! the text's next 16 tokens (so its rows route like real continuations).
//! MODE=verify: the verify graph alone. GAP=<s>: sleep before each size
//! (to split an nsys profile). CHUNK=<n>: prefill chunk (default 4096).
//! Ascending `ctxs` are fed incrementally (one fill for all depths; the
//! timed rounds leave the position unchanged).

use anyhow::Result;
use grout::inkling::InklingEngine;
use std::path::PathBuf;
use std::time::Duration;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model = PathBuf::from(&args[1]);
    let list = |i: usize, d: &str| -> Vec<usize> {
        args.get(i).map(String::as_str).unwrap_or(d).split(',').map(|s| s.parse().unwrap()).collect()
    };
    let ctxs = list(2, "2600");
    let reps = list(3, "30")[0];
    let sizes = list(4, "1,2,4,6,8,16");
    let verify_only = std::env::var("MODE").as_deref() == Ok("verify");
    let gap: f64 = std::env::var("GAP").ok().map(|s| s.parse().unwrap()).unwrap_or(0.0);
    let max_ctx = *ctxs.iter().max().unwrap();

    let chunk: usize = std::env::var("CHUNK").ok().map(|s| s.parse().unwrap()).unwrap_or(4096);
    let mut e = InklingEngine::load(&model, max_ctx + 64, chunk)?;
    e.load_mtp()?;
    let hello = e.encode(&e.render_prompt("Hello"))?;
    e.warm_spec_graphs(&hello)?;
    let text = std::fs::read_to_string("README.md")?;
    let mut all = e.encode(&text)?;
    while all.len() < max_ctx + 32 {
        all.extend_from_within(..);
    }
    let mut fed = 0usize;
    for &ctx in &ctxs {
        if ctx < fed || fed == 0 {
            e.reset()?;
            e.feed(&all[..ctx])?;
        } else if ctx > fed {
            e.feed(&all[fed..ctx])?;
        }
        fed = ctx;
        let block = all[ctx..ctx + 16].to_vec();
        // One untimed pass so every graph is captured and warm.
        e.time_spec_rounds(&block, &sizes, 2, verify_only)?;
        let mut line = format!("ctx={ctx:>6} {}", if verify_only { "verify" } else { "round " });
        for &s in &sizes {
            if gap > 0.0 {
                std::thread::sleep(Duration::from_secs_f64(gap));
            }
            let v = e.time_spec_rounds(&block, &[s], reps, verify_only)?.remove(0);
            let med = v[v.len() / 2] * 1e3;
            let mean = v.iter().sum::<f64>() / v.len() as f64 * 1e3;
            line += &format!("  r{s}: {med:.2} ({mean:.2})");
        }
        println!("{line}");
    }
    Ok(())
}
