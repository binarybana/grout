//! [`ReadExecutor`] over the GPU engine (`engine.rs`, agent P1 B): loads the checkpoint on the worker thread, runs
//! one read per call (accuracy layout, or a shared-state packed read through the P5 block-masked path), reads out option logits on the host (`readout.rs`, BF16 `lm_head` rows).

use super::scheduler::{CancelToken, ReadExecutor};
use crate::nemotron_decision::engine::Engine;
use crate::nemotron_decision::memplan::Chunks;
use crate::nemotron_decision::prompt::PreparedRead;
use crate::nemotron_decision::readout::{READOUT_TOKEN, ReadoutQuestion};
use crate::nemotron_decision::weights::{self, ArithMode, DecisionWeights, LoadOptions};
use anyhow::{Result, anyhow, ensure};
use cutile::cuda_async::device_operation::DeviceOp;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// How to build the engine executor.
#[derive(Clone, Debug)]
pub struct EngineExecConfig {
    pub model: PathBuf,
    pub max_seq: usize,
    pub mode: ArithMode,
    /// Read lengths run once at prewarm (JIT variants + arena); `GROUT_DECISION_PREWARM=127,130,...`. The cuTile
    /// kernels get a variant per divisibility class of the length (scalar DivHints: odd, 2, 4, 8, 16, 32, 64+);
    /// each costs ~0.2-0.5 s on first use even with the JIT disk cache, so the default covers every class once.
    pub prewarm_lengths: Vec<usize>,
}

impl EngineExecConfig {
    pub fn parse_mode(s: &str) -> Result<ArithMode> {
        match s {
            "dequant-f16" | "dequant_f16" | "dequant" => Ok(ArithMode::DequantF16),
            "emulated" => Ok(ArithMode::Emulated),
            "native" => Ok(ArithMode::Native),
            o => Err(anyhow!("--mode {o}: dequant-f16 | emulated | native")),
        }
    }

    pub fn default_prewarm(max_seq: usize) -> Vec<usize> {
        let from_env = std::env::var("GROUT_DECISION_PREWARM").ok().map(|s| {
            s.split(',').filter(|x| !x.trim().is_empty()).filter_map(|x| x.trim().parse().ok()).collect::<Vec<usize>>()
        });
        from_env.unwrap_or_else(|| vec![127, 130, 132, 136, 144, 160, 192, 256, 1024, 4096]).into_iter().filter(|&n| n >= 2 && n <= max_seq).collect()
    }
}

pub struct EngineExecutor {
    // Field order = drop order: the engine (borrowing the weights' device memory) before the weights.
    engine: Engine,
    weights: Arc<DecisionWeights>,
    final_norm: Vec<f32>,
    prewarm_lengths: Vec<usize>,
    // Keeps the CUDA context alive for the stream and allocations above.
    _ctx: Arc<cutile::cuda_core::Context>,
}

impl EngineExecutor {
    /// Loads the checkpoint and builds the engine (with its arena preallocated for `max_seq`). Call on the worker
    /// thread (the CUDA context is created here).
    pub fn load(cfg: &EngineExecConfig) -> Result<Self> {
        crate::model::enable_jit_disk_cache();
        let ctx = cutile::cuda_core::Context::new(0).map_err(|e| anyhow!("CUDA init: {e:?}"))?;
        let stream = ctx.new_stream().map_err(|e| anyhow!("stream: {e:?}"))?;
        let t0 = Instant::now();
        let opts = LoadOptions { mode: cfg.mode, ..Default::default() };
        let w = Arc::new(weights::load_with(&cfg.model, &stream, &opts)?);
        eprintln!("grout-decision: {}", w.stats.summary());
        let engine = Engine::for_weights(&stream, &w, cfg.max_seq, Chunks::from_env(), true)?;
        let final_norm: Vec<f32> =
            cutile::api::copy_device_to_host_vec(&w.final_norm).sync_on(&stream).map_err(|e| anyhow!("{e:?}"))?;
        eprintln!(
            "grout-decision: engine ready in {:.1} s (max_seq {}, mode {:?}, arena {:.2} GiB)",
            t0.elapsed().as_secs_f64(),
            cfg.max_seq,
            cfg.mode,
            engine.arena_bytes() as f64 / (1u64 << 30) as f64
        );
        Ok(Self { engine, weights: w, final_norm, prewarm_lengths: cfg.prewarm_lengths.clone(), _ctx: ctx })
    }

    fn run(&mut self, ids: &[u32], qs: &[ReadoutQuestion], cancel: &dyn Fn() -> bool) -> Result<Vec<Vec<f32>>> {
        let w = self.weights.clone();
        let head = move |id: u32| -> Result<Vec<f32>> { Ok(w.lm_head.row_f32(id as usize)) };
        self.engine.run_read(ids, qs, &self.final_norm, &head, cancel)
    }
}

impl ReadExecutor for EngineExecutor {
    fn max_seq(&self) -> usize {
        self.engine.cfg.max_seq
    }

    fn prewarm(&mut self) -> Result<()> {
        for &n in &self.prewarm_lengths.clone() {
            let t = Instant::now();
            // Any valid ids: newlines, then the readout token; options A/B.
            let mut ids = vec![1010u32; n - 1];
            ids.push(READOUT_TOKEN);
            let q = ReadoutQuestion { row: n - 1, label_ids: vec![1065, 1066], temperature: 1.0 };
            self.run(&ids, &[q], &|| false)?;
            eprintln!("grout-decision: prewarm read of {n} tokens: {:.2} s", t.elapsed().as_secs_f64());
        }
        Ok(())
    }

    fn run_read(&mut self, read: &PreparedRead, cancel: &CancelToken) -> Result<Vec<Vec<f32>>> {
        if read.mask.is_some() {
            // Shared-state layout (P5): one block-masked forward with the read's restarted positions.
            let w = self.weights.clone();
            let head = move |id: u32| -> Result<Vec<f32>> { Ok(w.lm_head.row_f32(id as usize)) };
            return self.engine.run_prepared(read, &self.final_norm, &head, &|| cancel.is_cancelled());
        }
        ensure!(
            read.positions.iter().enumerate().all(|(i, &p)| p as usize == i),
            "accuracy reads have positions 0..T"
        );
        let qs: Vec<ReadoutQuestion> = read
            .readout_rows
            .iter()
            .zip(&read.questions)
            .map(|(row, q)| ReadoutQuestion { row: row.0, label_ids: q.label_ids.clone(), temperature: q.temperature })
            .collect();
        self.run(&read.ids, &qs, &|| cancel.is_cancelled())
    }
}
