//! [`ReadExecutor`] over the GPU engine (`engine.rs`, agent P1 B): loads the checkpoint on the worker thread, runs
//! one read per call (accuracy layout, or a shared-state packed read through the P5 block-masked path) or a
//! multi-read batch (`Engine::run_batch`: block-diagonal, reads aligned to the attention tile), reads out option
//! logits on the host (`readout.rs`, BF16 `lm_head` rows). Default mode: native (user decision 2026-12-17).

use crate::nemotron_decision::fmha_fp8::AttnPrecision;
use super::scheduler::{CancelToken, ReadExecutor};
use crate::nemotron_decision::engine::Engine;
use crate::nemotron_decision::memplan::{Chunks, Dims};
use crate::nemotron_decision::prompt::{Layout, PreparedRead, Preparer};
use crate::nemotron_decision::weights::{self, ArithMode, DecisionWeights, LoadOptions};
use anyhow::{Result, anyhow, ensure};
use cutile::cuda_async::device_operation::DeviceOp;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// How to build the engine executor.
#[derive(Clone, Debug)]
pub struct EngineExecConfig {
    pub model: PathBuf,
    pub max_seq: usize,
    pub mode: ArithMode,
    /// Attention arithmetic (`--attn`).
    pub attn: AttnPrecision,
    /// Reads run once at prewarm (JIT variants + arena), built by [`EngineExecConfig::prewarm_reads`] from the
    /// checkpoint's own template and label ids. Reads longer than `max_seq` are skipped.
    pub prewarm_reads: Vec<PreparedRead>,
}

/// Default prewarm read lengths (accuracy reads): computed by [`accuracy_prewarm_lengths`], one read per CUDA-graph
/// regime of the native short-read path plus one per further tile choice up to the longest f16-attention chunk
/// (PLAN_ZERO_WARMUP_GRAPHS Phase 2). The native kernels take fixed-capacity views and the read length from the
/// device, so their cuTile variants depend only on the tile choice (`dense_fp4`'s dispatch, derived at run time, never
/// hardcoded here), not on the length's divisibility; and a regime's first read captures its graph, so every later
/// read of any length in it replays. Before (2026-12-17) this was 18 fixed lengths covering every divisibility class:
/// `[120, 122, 124, 127, 129, 130, 132, 136, 144, 160, 192, 256, 513, 514, 516, 520, 1024, 4096]`.
///
/// One packed read (raised to ~270 tokens by the two-question template): the block-masked attention, the rope-table
/// gather and its zero fill take capacity views and an f32 length (zw attn4), one variant for every packed / batch
/// length, so the odd/2/4/8/16 lengths the base prewarmed (127, 130, 132, 136, 144) collapse to one. Checked
/// 2026-12-17 with `GROUT_JIT_PREWARM=0`: no JIT on 13 packed lengths 209..1701 and 5 multi-read batches.
const PREWARM_PACKED: [usize; 1] = [144];
/// Offsets from the FP8-attention threshold (`--attn auto`, or 0 with `--attn fp8`) of the default FP8 prewarm
/// reads. The FP8 attention kernels and their Q/K/V quantizers take capacity views and an f32 length (zw attn4), so
/// the base's six reads (odd, 2, 4, 8, 16, 64+ classes) collapse to two: +0 for the mask-free (`EVEN_K`) attention
/// variant of 64-aligned lengths, +1 for the masked-tail one. +1 also compiles the long-read chunk remainder's odd
/// class: a read of `8192 k + r` tokens runs an `r`-row QKV / MLP chunk, whose `dense_fp4` GEMMs for r <= 64 rows
/// are still per divisibility class (accuracy prewarm lengths start at 120); the 2/4/8/16 classes of such a
/// remainder compile 2-4 GEMM variants (~30-85 ms from the disk cache) on first use.
const PREWARM_FP8_OFFSETS: [usize; 2] = [0, 1];

impl EngineExecConfig {
    /// `--mode` values; the first is the default.
    pub const MODES: &'static str = "native | dequant-f16 | emulated";

    pub fn parse_mode(s: &str) -> Result<ArithMode> {
        match s {
            "dequant-f16" | "dequant_f16" | "dequant" => Ok(ArithMode::DequantF16),
            "emulated" => Ok(ArithMode::Emulated),
            "native" => Ok(ArithMode::Native),
            o => Err(anyhow!("--mode {o}: {}", Self::MODES)),
        }
    }

    /// Prewarm lengths from `var` (comma-separated; empty = none) or `default`, limited to `2..=max_seq`.
    fn lengths(var: &str, default: &[usize], max_seq: usize) -> Vec<usize> {
        let from_env = std::env::var(var).ok().map(|s| {
            s.split(',').filter(|x| !x.trim().is_empty()).filter_map(|x| x.trim().parse().ok()).collect::<Vec<usize>>()
        });
        from_env.unwrap_or_else(|| default.to_vec()).into_iter().filter(|&n| n >= 2 && n <= max_seq).collect()
    }

    /// The prewarm reads: accuracy reads of the lengths in `GROUT_DECISION_PREWARM` (default
    /// [`accuracy_prewarm_lengths`]) and shared-state (`state_sees_no_questions`, two questions) packed reads of the
    /// lengths in `GROUT_DECISION_PREWARM_PACKED` (default [`PREWARM_PACKED`]). Built by the checkpoint's
    /// [`Preparer`] (real template, readout token and label ids) with " ok" filler in the state to hit each length
    /// exactly; a length shorter than the minimal prompt is raised by multiples of 128, which keeps its
    /// divisibility class.
    ///
    /// When `attn` can use FP8 attention within `max_seq`, also accuracy reads at the FP8 threshold + each of
    /// [`PREWARM_FP8_OFFSETS`] (`GROUT_DECISION_PREWARM_FP8` overrides the lengths; empty = none).
    pub fn prewarm_reads(preparer: &Preparer, max_seq: usize, attn: AttnPrecision) -> Result<Vec<PreparedRead>> {
        let mut out = Vec::new();
        let min = match attn {
            AttnPrecision::Auto { min_tokens } => Some(min_tokens.max(2)),
            AttnPrecision::Fp8 => Some(8192),
            AttnPrecision::F16 => None,
        };
        if let Some(min) = min {
            let fp8: Vec<usize> = PREWARM_FP8_OFFSETS.iter().map(|o| min + o).collect();
            for n in Self::lengths("GROUT_DECISION_PREWARM_FP8", &fp8, max_seq) {
                out.extend(synthetic_read(preparer, n, None, max_seq)?);
            }
        }
        let base = prompt_base(preparer, None)?;
        let acc = accuracy_prewarm_lengths(&Dims::NEMOTRON, Chunks::from_env(), max_seq, attn, base);
        for n in Self::lengths("GROUT_DECISION_PREWARM", &acc, max_seq) {
            out.extend(synthetic_read(preparer, n, None, max_seq)?);
        }
        for n in Self::lengths("GROUT_DECISION_PREWARM_PACKED", &PREWARM_PACKED, max_seq) {
            out.extend(synthetic_read(preparer, n, Some(Layout::StateSeesNoQuestions), max_seq)?);
        }
        Ok(out)
    }
}

/// Default accuracy prewarm lengths for a native engine of dims `d` (see the note above `PREWARM_PACKED`): for each
/// run of identical tile choices ([`crate::nemotron_decision::engine::tile_runs`] over every projection shape in both
/// formats, a refinement of any checkpoint's) up to the longest chunk of an f16-attention read, its first length
/// `>= base` (the minimal prompt; runs entirely below it are unreachable as reads). The CUDA graphs of every regime are
/// captured after these reads ([`crate::nemotron_decision::engine::Engine::capture_graphs`]).
pub fn accuracy_prewarm_lengths(d: &Dims, chunks: Chunks, max_seq: usize, attn: AttnPrecision, base: usize) -> Vec<usize> {
    use crate::nemotron_decision::engine as eng;
    let sites = eng::all_tile_sites(d);
    // f16 attention up to the FP8 threshold (FP8-attention lengths have their own prewarm reads).
    let f16_max = match attn {
        AttnPrecision::Auto { min_tokens } => min_tokens.saturating_sub(1),
        AttnPrecision::Fp8 => 0,
        AttnPrecision::F16 => usize::MAX,
    };
    let upper = chunks.qkv.max(chunks.mlp).min(max_seq).min(f16_max).max(eng::GRAPH_MAX_T.min(max_seq));
    // A cuTile variant is keyed by (kernel, tile) only: capacity views make the shape / stride hints the same for
    // every length. So one read per distinct (site, tile) pair is enough, not one per tile-choice run (the GEMM
    // rule alternates between a few tiles, giving many runs but few pairs): greedy cover in run order.
    let mut seen = std::collections::BTreeSet::new();
    let mut out: Vec<usize> = Vec::new();
    for (lo, hi) in eng::tile_runs(&sites, upper) {
        let n = lo.max(base);
        if n > hi {
            continue;
        }
        let mut new = false;
        for (i, s) in sites.iter().enumerate() {
            new |= seen.insert((i, s.choice(n)));
        }
        if new {
            out.push(n);
        }
    }
    out
}

/// Length of the minimal synthetic prompt (`synthetic_read` with no filler).
pub fn prompt_base(preparer: &Preparer, layout: Option<Layout>) -> Result<usize> {
    Ok(synthetic_prepare(preparer, 0, layout)?.ids.len())
}

fn synthetic_prepare(preparer: &Preparer, k: usize, layout: Option<Layout>) -> Result<PreparedRead> {
    let mut questions = serde_json::Map::new();
    questions.insert("pick".into(), json!({"type": "choice", "instructions": "Pick.", "criteria": {"a": null, "b": null}}));
    if layout.is_some() {
        questions.insert("ok".into(), json!({"type": "noul", "instructions": "Is it ok?"}));
    }
    let req = json!({"state": {"log": format!("ok{}", " ok".repeat(k))}, "questions": questions});
    let mut reads = preparer.prepare(&req, layout)?;
    ensure!(reads.len() == 1, "prewarm request prepared into {} reads", reads.len());
    Ok(reads.pop().unwrap())
}

/// A prepared read of exactly `n` tokens (or `n + 128 j` when `n` is below the minimal prompt), or `None` when
/// that exceeds `max_seq` or the filler cannot hit the length.
pub fn synthetic_read(preparer: &Preparer, n: usize, layout: Option<Layout>, max_seq: usize) -> Result<Option<PreparedRead>> {
    let prepare = |k: usize| synthetic_prepare(preparer, k, layout);
    let base = prepare(0)?.ids.len();
    let mut target = n;
    while target < base {
        target += 128;
    }
    if target > max_seq {
        return Ok(None);
    }
    // One " ok" is one token in practice; correct by the difference a few times in case of merges.
    let mut k = target - base;
    for _ in 0..6 {
        let r = prepare(k)?;
        let len = r.ids.len();
        if len == target {
            return Ok(Some(r));
        }
        k = (k as i64 + target as i64 - len as i64).max(0) as usize;
    }
    eprintln!("grout-decision: no prewarm read of exactly {target} tokens; skipped");
    Ok(None)
}

/// The `--mode` spelling of a mode.
pub fn mode_name(m: ArithMode) -> &'static str {
    match m {
        ArithMode::Native => "native",
        ArithMode::DequantF16 => "dequant-f16",
        ArithMode::Emulated => "emulated",
    }
}

pub struct EngineExecutor {
    // Field order = drop order: the engine (borrowing the weights' device memory) before the weights.
    engine: Engine,
    weights: Arc<DecisionWeights>,
    final_norm: Vec<f32>,
    prewarm_reads: Vec<PreparedRead>,
    mode: ArithMode,
    // Keeps the CUDA context alive for the stream and allocations above.
    _ctx: Arc<cutile::cuda_core::Context>,
    // Records this process's cuTile specializations into the JIT manifest on drop (see `jit_prewarm`).
    _jit_record: crate::jit_prewarm::RecordOnDrop,
}

impl EngineExecutor {
    /// Loads the checkpoint and builds the engine (with its arena preallocated for `max_seq`). Call on the worker
    /// thread (the CUDA context is created here).
    pub fn load(cfg: &EngineExecConfig) -> Result<Self> {
        crate::model::enable_jit_disk_cache();
        // Compile the recorded cuTile specializations (`jit_prewarm`, per source tree) on a background pool while
        // the weights load. `start` retains the primary context on this thread before its pool starts, so the
        // `Context::new` below cannot race it (the 2026-11-30 grout-server startup deadlock).
        crate::jit_prewarm::start(crate::jit_prewarm::Model::NemotronDecision);
        let ctx = cutile::cuda_core::Context::new(0).map_err(|e| anyhow!("CUDA init: {e:?}"))?;
        let stream = ctx.new_stream().map_err(|e| anyhow!("stream: {e:?}"))?;
        let t0 = Instant::now();
        let opts = LoadOptions { mode: cfg.mode, ..Default::default() };
        let w = Arc::new(weights::load_with(&cfg.model, &stream, &opts)?);
        eprintln!("grout-decision: {}", w.stats.summary());
        let engine = Engine::for_weights_attn(&stream, &w, cfg.max_seq, Chunks::from_env(), true, cfg.attn)?;
        let final_norm: Vec<f32> =
            cutile::api::copy_device_to_host_vec(&w.final_norm).sync_on(&stream).map_err(|e| anyhow!("{e:?}"))?;
        eprintln!(
            "grout-decision: engine ready in {:.1} s (max_seq {}, mode {:?}, attention {}, arena {:.2} GiB)",
            t0.elapsed().as_secs_f64(),
            cfg.max_seq,
            cfg.mode,
            cfg.attn.describe(),
            engine.arena_bytes() as f64 / (1u64 << 30) as f64
        );
        Ok(Self {
            engine,
            weights: w,
            final_norm,
            prewarm_reads: cfg.prewarm_reads.clone(),
            mode: cfg.mode,
            _ctx: ctx,
            _jit_record: crate::jit_prewarm::RecordOnDrop::new(),
        })
    }

    fn run(&mut self, read: &PreparedRead, cancel: &dyn Fn() -> bool) -> Result<Vec<Vec<f32>>> {
        let w = self.weights.clone();
        let head = move |id: u32| -> Result<Vec<f32>> { Ok(w.lm_head.row_f32(id as usize)) };
        // Accuracy reads (positions 0..T, checked there) and shared-state packed reads (P5 block-masked forward).
        self.engine.run_prepared(read, &self.final_norm, &head, cancel)
    }
}

impl ReadExecutor for EngineExecutor {
    fn max_seq(&self) -> usize {
        self.engine.cfg.max_seq
    }

    fn prewarm(&mut self) -> Result<()> {
        let t_jit = Instant::now();
        if let Some(r) = crate::jit_prewarm::wait() {
            eprintln!("grout-decision: jit prewarm: {r} (waited {:.2} s)", t_jit.elapsed().as_secs_f64());
        }
        let reads = std::mem::take(&mut self.prewarm_reads);
        let t0 = Instant::now();
        for r in &reads {
            if r.ids.len() > self.engine.cfg.max_seq {
                continue;
            }
            let t = Instant::now();
            self.run(r, &|| false)?;
            let kind = if r.mask.is_some() { "packed" } else { "accuracy" };
            eprintln!("grout-decision: prewarm {kind} read of {} tokens: {:.2} s", r.ids.len(), t.elapsed().as_secs_f64());
        }
        let tg = Instant::now();
        let graphs = self.engine.capture_graphs()?;
        eprintln!("grout-decision: prewarm captured {graphs} CUDA graph regimes in {:.2} s", tg.elapsed().as_secs_f64());
        eprintln!("grout-decision: prewarm of {} reads: {:.2} s", reads.len(), t0.elapsed().as_secs_f64());
        // The next start compiles everything this prewarm needed on the pool (a no-op when nothing is new).
        if let Err(e) = crate::jit_prewarm::record() {
            eprintln!("grout-decision: jit manifest not written: {e:#}");
        }
        Ok(())
    }

    fn run_read(&mut self, read: &PreparedRead, cancel: &CancelToken) -> Result<Vec<Vec<f32>>> {
        self.run(read, &|| cancel.is_cancelled())
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn run_batch(&mut self, reads: &[&PreparedRead], cancel: &dyn Fn() -> bool) -> Result<Vec<Vec<Vec<f32>>>> {
        let w = self.weights.clone();
        let head = move |id: u32| -> Result<Vec<f32>> { Ok(w.lm_head.row_f32(id as usize)) };
        self.engine.run_batch(reads, &self.final_norm, &head, cancel)
    }

    fn batch_tokens(&self, len: usize) -> usize {
        len.next_multiple_of(crate::nemotron_decision::packed::BATCH_ALIGN)
    }

    fn describe(&self) -> String {
        format!("engine {}", mode_name(self.mode))
    }
}
