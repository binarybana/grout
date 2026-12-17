//! Loads the Nemotron-Decision checkpoint (dequantized f16 linears) and prints
//! the per-module format table, device memory (GiB) and load time.
//!
//! ```text
//! cargo build --release --example nemo_load
//! GROUT_MEMLOG=1 gpu-run -m "nemo load" -M 8 -- target/release/examples/nemo_load \
//!     [model_dir] [--host-embed] [--native] [--layers A..B]
//! ```

use anyhow::{Context as _, Result, anyhow};
use grout::nemotron_decision::weights::{self, ArithMode, LoadOptions};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut dir = PathBuf::from("/home/jason/src/hf_models/nemotron_decision_8b_nvfp4");
    let mut opts = LoadOptions { mode: ArithMode::DequantF16, ..Default::default() };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--host-embed" => opts.embed_on_host = true,
            "--native" => opts.mode = ArithMode::Native,
            "--layers" => {
                let r = args.next().context("--layers A..B")?;
                let (a, b) = r.split_once("..").context("--layers A..B")?;
                opts.layers = Some(a.parse()?..b.parse()?);
            }
            _ => dir = PathBuf::from(a),
        }
    }
    grout::qwen4::memlog::mark_start();
    let device = cutile::cuda_core::Context::new(0).map_err(|e| anyhow!("CUDA init: {e:?}"))?;
    let stream = device.new_stream().map_err(|e| anyhow!("stream: {e:?}"))?;
    let w = weights::load_with(&dir, &stream, &opts)?;
    print!("{}", w.format_table());
    let q = w.cfg.quant.as_ref();
    println!(
        "quantization: {} {} ({}), ignore {:?}",
        q.map(|q| q.quant_method.as_str()).unwrap_or("none"),
        q.map(|q| q.quant_algo.as_str()).unwrap_or(""),
        q.and_then(|q| q.producer.clone()).unwrap_or_default(),
        q.map(|q| q.ignore.clone()).unwrap_or_default()
    );
    let mut counts = std::collections::BTreeMap::new();
    for l in &w.layers {
        for lin in [&l.qkv, &l.o, &l.gate_up, &l.down] {
            for p in &lin.parts {
                *counts.entry(p.format.label()).or_insert(0usize) += 1;
            }
        }
    }
    println!("linears by format: {counts:?}");
    println!("{}", w.stats.summary());
    Ok(())
}
