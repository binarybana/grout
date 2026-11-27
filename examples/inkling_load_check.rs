//! Checks that the streaming weight loader produces exactly the legacy
//! loader's device bytes: loads the checkpoint both ways (one at a time; two
//! copies don't fit in 32 GB) and compares a hash of every tensor.
//!
//! ```text
//! flock /tmp/gpu.lock cargo run --release --example inkling_load_check -- \
//!     ../hf_models/inkling_2_mini
//! ```

use anyhow::{Context as _, Result, anyhow, ensure};
use grout::inkling::{config::InklingConfig, weights};
use rayon::prelude::*;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;

/// (name, bytes, hash) per tensor.
fn load_and_hash(model: &PathBuf, legacy: bool) -> Result<Vec<(String, usize, u64)>> {
    // SAFETY: single-threaded at this point.
    unsafe {
        if legacy {
            std::env::set_var("GROUT_LOAD_LEGACY", "1");
        } else {
            std::env::remove_var("GROUT_LOAD_LEGACY");
        }
    }
    let cfg = InklingConfig::from_model_dir(model)?;
    let device = cutile::cuda_core::Context::new(0).map_err(|e| anyhow!("CUDA init: {e:?}"))?;
    let stream = device.new_stream().map_err(|e| anyhow!("stream: {e:?}"))?;
    let w = weights::load(model, &cfg, &stream)?;
    let mut out = Vec::new();
    let mut host = Vec::<u8>::new();
    for (name, ptr, bytes) in w.tensors() {
        host.resize(bytes, 0);
        unsafe {
            cutile::cuda_core::memcpy_dtoh_async(host.as_mut_ptr(), ptr, bytes, &stream)
                .map_err(|e| anyhow!("D2H: {e:?}"))?;
        }
        stream.synchronize().map_err(|e| anyhow!("sync: {e:?}"))?;
        let parts: Vec<u64> = host
            .par_chunks(1 << 20)
            .map(|c| {
                let mut h = DefaultHasher::new();
                c.hash(&mut h);
                h.finish()
            })
            .collect();
        let mut h = DefaultHasher::new();
        parts.hash(&mut h);
        out.push((name, bytes, h.finish()));
    }
    Ok(out)
}

fn main() -> Result<()> {
    let model = PathBuf::from(
        std::env::args()
            .nth(1)
            .context("usage: inkling_load_check <model dir> [--warm-bench <file> <reps>]")?,
    );
    if std::env::args().nth(2).as_deref() == Some("--warm-bench") {
        // The pipeline on a page-cached file (e.g. mtp.safetensors, 0.6 GB).
        let file = PathBuf::from(
            std::env::args()
                .nth(3)
                .context("--warm-bench <file> <reps>")?,
        );
        let reps: usize = std::env::args().nth(4).context("reps")?.parse()?;
        let device = cutile::cuda_core::Context::new(0).map_err(|e| anyhow!("CUDA init: {e:?}"))?;
        let stream = device.new_stream().map_err(|e| anyhow!("stream: {e:?}"))?;
        for _ in 0..3 {
            let (bytes, secs) = weights::bench_upload_pipeline(&file, reps, &stream)?;
            println!(
                "warm pipeline: {:.2} GiB in {secs:.2}s = {:.1} GB/s",
                bytes as f64 / (1u64 << 30) as f64,
                bytes as f64 / secs / 1e9
            );
        }
        return Ok(());
    }
    grout::model::enable_jit_disk_cache();
    let fast = load_and_hash(&model, false)?;
    let legacy = load_and_hash(&model, true)?;
    ensure!(fast.len() == legacy.len(), "tensor counts differ");
    let mut bad = 0;
    let mut total = 0usize;
    for (a, b) in fast.iter().zip(&legacy) {
        ensure!(
            a.0 == b.0 && a.1 == b.1,
            "layout differs at {} / {}",
            a.0,
            b.0
        );
        total += a.1;
        if a.2 != b.2 {
            bad += 1;
            eprintln!("MISMATCH {} ({} bytes)", a.0, a.1);
        }
    }
    println!(
        "{} tensors, {:.2} GiB compared: {} identical, {bad} differ",
        fast.len(),
        total as f64 / (1u64 << 30) as f64,
        fast.len() - bad
    );
    ensure!(bad == 0, "{bad} tensors differ");
    Ok(())
}
