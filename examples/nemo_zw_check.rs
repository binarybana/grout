//! PLAN_ZERO_WARMUP_GRAPHS §5 gates 3 and 4 (+ graph-vs-eager bit identity)
//! on the real checkpoint (zero-warmup core agent).
//!
//! Two native engines share the weights: `eager` (`GROUT_NEMO_GRAPH=0`) and
//! `graph` (default regime graphs). Both first run the server's default
//! accuracy prewarm lengths (`accuracy_prewarm_lengths`, minimal prompt
//! `--base`), then `graph` captures every regime (`capture_graphs`). Then every probe length (`--probe`, default 100 distinct
//! random lengths in 128..=2048 plus 107..=119 and a ladder to 5001) runs on
//! both: the check reports cuTile JIT compiles during the probes (gate 3:
//! must be 0), graph captures during the probes (gate 4: must be 0), graph
//! replays, and whether every probe's option logits are bit-identical
//! between the engines.
//!
//! `--stress N` then runs N capture-race iterations (the C1 context reaper
//! vs graph capture, base bug at T=384): drop the graphs, an eager read of a
//! random length in 2049..=3000 (its context goes to the reaper), a read of
//! a random regime length (eager, then the regime's capture right after the
//! reap; on odd iterations all regimes are first captured right behind the
//! long read's reap), then a replay of another length of that regime, compared bitwise
//! with the eager engine. Reports failed captures (must be 0;
//! `GROUT_NEMO_CAPTURE_DRAIN=0` removes the fix for a control run).
//!
//! ```text
//! cargo build --release --example nemo_zw_check
//! gpu-run -m "zw check" -M 12 -- ./target/release/examples/nemo_zw_check --model /path/to/nemotron_decision_8b_nvfp4
//! ```

use anyhow::{Result, anyhow, ensure};
use grout::nemotron_decision::engine::Engine;
use grout::nemotron_decision::fmha_fp8::AttnPrecision;
use grout::nemotron_decision::memplan::{Chunks, Dims};
use grout::nemotron_decision::readout::{READOUT_TOKEN, ReadoutQuestion};
use grout::nemotron_decision::server::engine_exec::accuracy_prewarm_lengths;
use grout::nemotron_decision::weights::{self, ArithMode, LoadOptions};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn ids_for(len: usize, seed: u64) -> Vec<u32> {
    let mut rng = 0x2545F4914F6CDD1Du64 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut ids: Vec<u32> = (0..len)
        .map(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            1000 + (rng % 100_000) as u32
        })
        .collect();
    ids[len - 1] = READOUT_TOKEN;
    ids
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let model = PathBuf::from(get("--model").ok_or_else(|| anyhow!("--model DIR"))?);
    let max_seq: usize = get("--max-seq").map_or(Ok(8192), |v| v.parse())?;
    let base: usize = get("--base").map_or(Ok(107), |v| v.parse())?;
    let stress: usize = get("--stress").map_or(Ok(0), |v| v.parse())?;
    let probe: Vec<usize> = match get("--probe") {
        Some(v) => v.split(',').map(|x| x.parse()).collect::<Result<_, _>>()?,
        None => {
            let mut v: Vec<usize> = (107..=119).collect();
            let mut rng = 0x1234_5678u64;
            let mut seen = std::collections::BTreeSet::new();
            while seen.len() < 100 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                seen.insert(128 + ((rng >> 33) as usize) % (2048 - 128 + 1));
            }
            v.extend(seen);
            v.extend([2049, 2111, 2500, 3001, 3333, 4095, 4096, 4097, 4111, 4500, 4999, 5001]);
            v
        }
    };
    grout::model::enable_jit_disk_cache();
    let ctx = cutile::cuda_core::Context::new(0).map_err(|e| anyhow!("CUDA init: {e:?}"))?;
    let stream = ctx.new_stream().map_err(|e| anyhow!("stream: {e:?}"))?;
    let w = Arc::new(weights::load_with(&model, &stream, &LoadOptions { mode: ArithMode::Native, ..Default::default() })?);
    let attn = AttnPrecision::from_env()?.for_mode(ArithMode::Native);
    // SAFETY: single-threaded here; read once per engine.
    // The graph engine keeps the caller's GROUT_NEMO_GRAPH (e.g. `always`:
    // captures at the start of a read, behind its queued H2D copies).
    let graph_env = std::env::var("GROUT_NEMO_GRAPH").ok();
    unsafe { std::env::set_var("GROUT_NEMO_GRAPH", "0") };
    let mut eager = Engine::for_weights_attn(&stream, &w, max_seq, Chunks::from_env(), true, attn)?;
    match &graph_env {
        Some(v) => unsafe { std::env::set_var("GROUT_NEMO_GRAPH", v) },
        None => unsafe { std::env::remove_var("GROUT_NEMO_GRAPH") },
    }
    let mut graph = Engine::for_weights_attn(&stream, &w, max_seq, Chunks::from_env(), true, attn)?;
    let final_w: Vec<f32> = {
        use cutile::cuda_async::device_operation::DeviceOp;
        cutile::api::copy_device_to_host_vec(&w.final_norm).sync_on(&stream).map_err(|e| anyhow!("{e:?}"))?
    };
    let head = |id: u32| -> Result<Vec<f32>> { Ok(w.lm_head.row_f32(id as usize)) };
    println!("regimes: {:?}", graph.regimes());
    let pre = accuracy_prewarm_lengths(&Dims::NEMOTRON, Chunks::from_env(), max_seq, attn, base);
    println!("prewarm lengths: {pre:?}");
    let read = |e: &mut Engine, len: usize, seed: u64| -> Result<Vec<Vec<f32>>> {
        let ids = ids_for(len, seed);
        let qs = vec![ReadoutQuestion { row: len - 1, label_ids: vec![1065, 1066, 1067, 1068], temperature: 1.0 }];
        e.run_read(&ids, &qs, &final_w, &head, &|| false)
    };
    let tw = Instant::now();
    for &n in &pre {
        read(&mut eager, n, 0)?;
        read(&mut graph, n, 0)?;
    }
    let tg = Instant::now();
    let n = graph.capture_graphs()?;
    println!("captured {n} remaining regime graphs in {:.3} s", tg.elapsed().as_secs_f64());
    println!(
        "prewarm: {:.2} s, jit compiles so far {}, graph captures {:?}",
        tw.elapsed().as_secs_f64(),
        cutile::tile_kernel::jit_compile_count(),
        graph.graph_stats()
    );
    let (cap0, rep0) = graph.graph_stats();
    let mut jit_total = 0;
    let mut diffs = Vec::new();
    for (i, &n) in probe.iter().enumerate() {
        ensure!(n <= max_seq, "probe {n} > max_seq");
        let j0 = cutile::tile_kernel::jit_compile_count();
        let a = read(&mut eager, n, 1 + i as u64)?;
        let b = read(&mut graph, n, 1 + i as u64)?;
        let j = cutile::tile_kernel::jit_compile_count() - j0;
        if j > 0 {
            println!("JIT: {j} compiles at T={n}");
        }
        jit_total += j;
        let same = a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()));
        if !same {
            diffs.push(n);
            println!("DIFF at T={n}: eager {:?} graph {:?}", a, b);
        }
    }
    let (cap1, rep1) = graph.graph_stats();
    let short = probe.iter().filter(|&&n| graph.regimes().iter().any(|r| r.lo <= n && n <= r.hi)).count();
    println!(
        "probes: {} lengths ({} in graph regimes): JIT compiles {jit_total}, graph captures {}, replays {} ; eager vs graph logits: {}",
        probe.len(),
        short,
        cap1 - cap0,
        rep1 - rep0,
        if diffs.is_empty() { "all bit-identical".to_string() } else { format!("DIFFER at {diffs:?}") }
    );
    if stress > 0 {
        let regs = graph.regimes().to_vec();
        let (f0, (c0, r0)) = (graph.graph_capture_failures(), graph.graph_stats());
        let mut rng = 0xfeed_beefu64;
        let mut next = |m: usize| {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 33) as usize % m
        };
        let mut sdiffs = 0;
        let ts = Instant::now();
        for i in 0..stress {
            graph.clear_graphs();
            read(&mut graph, (2049 + next(952)).min(max_seq), 10_000 + i as u64)?;
            let reg = regs[next(regs.len())];
            let span = reg.hi - reg.lo + 1;
            let (a, b) = (reg.lo.max(base.min(reg.hi)) + next(span), reg.lo + next(span));
            if i % 2 == 1 {
                // Capture every regime right behind the eager read's reap
                // (the context drop races the captures).
                graph.capture_graphs()?;
            }
            read(&mut graph, a.min(reg.hi), 20_000 + i as u64)?;
            let x = read(&mut graph, b, 30_000 + i as u64)?;
            let y = read(&mut eager, b, 30_000 + i as u64)?;
            if !(x.len() == y.len() && x.iter().zip(&y).all(|(p, q)| p.iter().zip(q).all(|(u, v)| u.to_bits() == v.to_bits()))) {
                sdiffs += 1;
                println!("STRESS DIFF at iteration {i}, T={b}");
            }
        }
        let (c1, r1) = graph.graph_stats();
        println!(
            "stress: {stress} iterations in {:.1} s: captures {}, failed captures {}, replays {}, replay-vs-eager diffs {sdiffs}",
            ts.elapsed().as_secs_f64(),
            c1 - c0,
            graph.graph_capture_failures() - f0,
            r1 - r0
        );
    }
    Ok(())
}
