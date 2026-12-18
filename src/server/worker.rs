//! The engine thread. One GPU, one sequence: jobs run one at a time in
//! arrival order, and the engine keeps its caches between jobs so a prompt
//! that extends the previous one only prefills the new tokens.

use crate::tok::TokenizerExt;
use crate::inkling::InklingEngine;
use crate::inkling::dspark::MtpMode;
use crate::inkling::engine::{ImageSpan, KvDtype, SamplingParams, SpecStats};
use crate::inkling::vision_encoder::VisionEncoder;
use crate::server::image::{ImagePlan, max_image_tokens};
use crate::server::parse::SpecialTokens;
use anyhow::{Context, Result, anyhow};
use std::path::PathBuf;
use std::sync::mpsc as std_mpsc;
use std::time::Duration;
use tokio::sync::mpsc;

pub struct Job {
    pub ids: Vec<u32>,
    /// Where the prompt's shared prefix (leading system messages) ends,
    /// for the engine's pinned prefix snapshot (`set_prefix_mark`).
    pub prefix_mark: Option<usize>,
    pub max_new_tokens: usize,
    /// `None` is greedy. Greedy and plain temperature use the DSpark drafter
    /// when loaded.
    pub sampling: Option<SamplingParams>,
    pub events: mpsc::UnboundedSender<Event>,
    /// When the job was queued (for the host-time log line).
    pub queued: std::time::Instant,
    /// Images to encode and inject (positions into the job's ids). Empty
    /// for text-only jobs; the HTTP thread prepared them host-side.
    pub images: Vec<ImagePlan>,
}

#[derive(Debug)]
pub enum Event {
    Token(u32),
    Done(Stats),
    Error(String),
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub prompt_elapsed: Duration,
    pub decode_elapsed: Duration,
    /// Queued until the engine thread picked the job up.
    pub queue_elapsed: Duration,
    /// Speculative decoding's breakdown, when DSpark ran.
    pub spec: Option<SpecStats>,
}

pub struct WorkerConfig {
    pub model_dir: PathBuf,
    pub max_seq: usize,
    pub prefill_chunk: usize,
    /// Global KV cache format.
    pub kv_dtype: KvDtype,
    /// Whether to load the DSpark draft head.
    pub mtp: MtpMode,
    pub prefix_cache: bool,
    /// Reproducible speculative decoding (`--deterministic`).
    pub deterministic: bool,
    /// Walk the prefill-length ladder at startup (see `load`).
    pub prefill_warmup: bool,
    /// Load the vision encoder so images can be encoded on the engine thread.
    pub image: bool,
}

/// Starts the engine thread and waits for the model to load and warm up.
pub fn spawn(cfg: WorkerConfig, special: SpecialTokens) -> Result<std_mpsc::Sender<Job>> {
    let (job_tx, job_rx) = std_mpsc::channel::<Job>();
    let (ready_tx, ready_rx) = std_mpsc::channel::<Result<()>>();
    std::thread::Builder::new()
        .name("inkling-engine".into())
        .spawn(move || {
            let (mut engine, mut encoder) = match load(&cfg) {
                Ok(v) => {
                    let _ = ready_tx.send(Ok(()));
                    v
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let mut jit_seen = cutile::tile_kernel::jit_compile_count();
            for job in job_rx {
                run_job(&mut engine, &mut encoder, &special, cfg.prefix_cache, job);
                // Kernels first compiled by a request (shapes the warmup
                // doesn't reach, e.g. prefill attention far from position 0)
                // go into the prewarm manifest now: the server is usually
                // stopped by a signal, so the engine's record-on-drop never
                // runs, and every start would compile them again (~0.6 s
                // into the first long prompt).
                let jit = cutile::tile_kernel::jit_compile_count();
                if jit != jit_seen {
                    jit_seen = jit;
                    if let Err(e) = crate::jit_prewarm::record() {
                        eprintln!("grout-server: JIT manifest not written: {e:#}");
                    }
                }
            }
        })?;
    ready_rx.recv().map_err(|_| anyhow!("engine thread exited during load"))??;
    Ok(job_tx)
}

fn load(cfg: &WorkerConfig) -> Result<(InklingEngine, Option<VisionEncoder>)> {
    // The encoder loads first: its memory is visible to the engine's
    // allocation, and the language engine sizes its KV caches around what's
    // left.
    let mut encoder = None;
    if cfg.image {
        // Weights only here; the activations go in the engine's idle prefill
        // scratch below. `cuMemGetInfo` needs a current context on this
        // thread (held for the measurement: the encoder retains the same
        // primary context).
        let ctx = cutile::cuda_core::Context::new(0).map_err(|e| anyhow!("CUDA init failed: {e:?}"))?;
        let _ = ctx.bind_to_thread();
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let free_before = crate::inkling::dspark::device_free();
        let enc = VisionEncoder::load(&cfg.model_dir, max_image_tokens())
            .context("failed to load the vision encoder (--image)")?;
        match (free_before, crate::inkling::dspark::device_free()) {
            (Ok(a), Ok(b)) => eprintln!("grout-server: vision encoder loaded ({:.2} GiB of device memory)", gib(a) - gib(b)),
            (a, b) => eprintln!("grout-server: vision encoder loaded (memory not measured: {:?} {:?})", a.err(), b.err()),
        }
        drop(ctx);
        encoder = Some(enc);
    }
    // `InklingEngine::load` starts the JIT prewarm (kernels the last run
    // recorded, compiled on a pool while the weights load); the warmup below
    // waits for it so it finds them in cuTile's cache.
    let mut engine = InklingEngine::load_with_kv(&cfg.model_dir, cfg.max_seq, cfg.prefill_chunk, cfg.kv_dtype)?;
    let mtp = engine.load_mtp_mode(cfg.mtp)?;
    if let Some(enc) = encoder.as_mut() {
        // SAFETY: the engine outlives the encoder (both live on this
        // thread for the server's life), and images are encoded only
        // between engine calls, which end synchronized (`run_job`).
        let (borrowed, owned) = unsafe { enc.attach_scratch(&engine.idle_scratch())? };
        let mib = |b: usize| b as f64 / (1u64 << 20) as f64;
        eprintln!(
            "grout-server: vision encoder activations: {:.0} MiB in the engine's prefill scratch, {:.0} MiB allocated",
            mib(borrowed),
            mib(owned)
        );
    }
    if cfg.deterministic {
        engine.set_deterministic(true);
    }
    if engine.deterministic() {
        eprintln!("grout-server: deterministic mode (fixed draft-policy costs; unseeded requests use seed 0)");
    }
    eprintln!("grout-server: speculative decoding (DSpark) {}", if mtp { "on" } else { "off" });
    // The first generation of each path pays JIT compilation and CUDA-graph
    // capture; do it now rather than in the first request.
    let t0 = std::time::Instant::now();
    eprintln!("grout-server: warming up (JIT + graph capture)...");
    if let Some(r) = crate::jit_prewarm::wait() {
        eprintln!("grout-server: JIT prewarm: {r} (waited {:.2}s)", t0.elapsed().as_secs_f64());
    }
    let mut step = WarmupLog::new();
    let ids = engine.encode(&engine.render_prompt("Hello"))?;
    engine.set_sampling(None);
    engine.generate_ids(&ids, 8)?;
    step.mark("greedy");
    engine.set_sampling(Some(SamplingParams::default()));
    engine.generate_ids(&ids, 8)?;
    step.mark("sampled");
    engine.set_sampling(Some(SamplingParams { top_p: 0.95, ..Default::default() }));
    engine.generate_ids(&ids, 4)?;
    step.mark("top_p");
    if mtp {
        // Every speculative phase's kernels and graphs, both conv parities,
        // including the 16-row verify / commit of long n-gram copies (else
        // the first copy a request makes stalls ~1.4 s) and the fallback's
        // plain steps, which the short generations above don't reach.
        engine.warm_spec_graphs(&ids)?;
        step.mark("spec graphs");
    }
    // Prefill kernels are specialized by chunk length regime, each
    // JIT-compiled on first use: prefill one length per regime so requests,
    // including the short suffixes the prefix cache leaves, never pay it.
    // Regime edges: grouped-attention row tiles (t * 3 rows in 16/32/64, so
    // t <= 5, <= 10, < 16), grouped MoE from 8 tokens, tensor-core attention
    // and token-blocked kernels from 16. Lengths reach kernels as f32
    // (`hint_free`), so lengths within a regime share one compiled kernel.
    let text = "The quick brown fox jumps over the lazy dog while the agent reads files. ".repeat(60);
    let filler = engine.encode(&text)?;
    let longest = cfg.prefill_chunk.min(cfg.max_seq / 2).min(filler.len());
    let mut ladder = vec![1, 4, 7, 9, 12, 16, 17];
    ladder.retain(|&n| n <= longest && cfg.prefill_warmup);
    engine.set_sampling(None);
    for &n in &ladder {
        // Each prefix extends the last one: reset so the whole length is
        // prefilled rather than resumed.
        engine.reset()?;
        engine.generate_ids(&filler[..n], 2)?;
        step.mark(&format!("prefill t={n}"));
    }
    engine.reset()?;
    step.finish();
    if let Err(e) = crate::jit_prewarm::record() {
        eprintln!("grout-server: JIT manifest not written: {e:#}");
    }
    let free = crate::inkling::dspark::device_free().map_or(f64::NAN, |b| b as f64 / (1u64 << 30) as f64);
    eprintln!("grout-server: warm in {:.1}s ({free:.2} GiB of device memory free)", t0.elapsed().as_secs_f64());
    Ok((engine, encoder))
}

/// Per-step warmup timing and JIT counters, printed when `GROUT_WARMUP_LOG=1`.
/// `jit` counts in-memory misses (each runs the cuTile frontend); `tileiras`
/// counts the misses the disk cache did not absorb.
struct WarmupLog {
    enabled: bool,
    last: std::time::Instant,
    jit: u64,
    tileiras: u64,
    disk: u64,
}

impl WarmupLog {
    fn counters() -> (u64, u64, u64) {
        use cutile::cutile_compiler::jit_cache;
        (cutile::tile_kernel::jit_compile_count(), jit_cache::jit_backend_compile_count(), jit_cache::jit_disk_hit_count())
    }

    fn new() -> Self {
        let (jit, tileiras, disk) = Self::counters();
        let enabled = std::env::var("GROUT_WARMUP_LOG").is_ok_and(|v| v == "1");
        Self { enabled, last: std::time::Instant::now(), jit, tileiras, disk }
    }

    fn mark(&mut self, what: &str) {
        if !self.enabled {
            return;
        }
        let (jit, tileiras, disk) = Self::counters();
        let free = crate::inkling::dspark::device_free().map_or(f64::NAN, |b| b as f64 / (1u64 << 20) as f64);
        eprintln!(
            "warmup {what:<14} {:7.2}s  jit +{:<3} tileiras +{:<3} disk +{}  {free:.0} MiB free",
            self.last.elapsed().as_secs_f64(),
            jit - self.jit,
            tileiras - self.tileiras,
            disk - self.disk
        );
        (self.jit, self.tileiras, self.disk) = (jit, tileiras, disk);
        self.last = std::time::Instant::now();
    }

    fn finish(&self) {
        if self.enabled {
            let (jit, tileiras, disk) = Self::counters();
            eprintln!("warmup totals: jit {jit} tileiras {tileiras} disk-hits {disk}");
        }
    }
}

fn run_job(engine: &mut InklingEngine, encoder: &mut Option<VisionEncoder>, special: &SpecialTokens, prefix_cache: bool, job: Job) {
    let events = job.events;
    let queue_elapsed = job.queued.elapsed();
    if events.is_closed() {
        return; // Client went away while queued.
    }
    // The engine resumes from its caches whenever the prompt shares a
    // prefix with what they hold; resetting opts out.
    if !prefix_cache && let Err(e) = engine.reset() {
        let _ = events.send(Event::Error(format!("{e:#}")));
        return;
    }
    // Deterministic mode: an unseeded request is seed 0, not OS entropy.
    let deterministic = engine.deterministic();
    engine.set_sampling(job.sampling.map(|sp| SamplingParams { seed: sp.seed.or(deterministic.then_some(0)), ..sp }));
    // Inject the images: decode and encode, on this thread, each one that
    // ends past where the prefix cache resumes (the others are already in
    // the caches), and record the spans (positions into job.ids, which are
    // expanded already). A failure is a request error, never a panic.
    let mut image_spans = Vec::with_capacity(job.images.len());
    if !job.images.is_empty() {
        let Some(enc) = encoder.as_mut() else {
            let _ = events.send(Event::Error("images in a --no-image job (server bug)".into()));
            return;
        };
        let keys: Vec<(usize, usize, u64)> = job.images.iter().map(|p| (p.start, p.len(), p.grid.hash)).collect();
        let from = engine.resume_point(&job.ids, &keys);
        for plan in &job.images {
            let embeds = if plan.start + plan.len() > from {
                match encode_image(enc, plan) {
                    Ok(e) => Some(e),
                    Err(e) => {
                        let _ = events.send(Event::Error(format!("image encoding failed: {e:#}")));
                        return;
                    }
                }
            } else {
                None
            };
            image_spans.push(ImageSpan { start: plan.start, len: plan.len(), hash: plan.grid.hash, embeds });
        }
        let encoded = image_spans.iter().filter(|s| s.embeds.is_some()).count();
        eprintln!("grout-server: {} image(s): {encoded} encoded, {} already cached", image_spans.len(), image_spans.len() - encoded);
    }
    engine.set_images(image_spans);
    log_divergence(engine, &job.ids);
    // (Without the prefix cache every job starts from a reset: nothing to pin.)
    engine.set_prefix_mark(job.prefix_mark.filter(|_| prefix_cache));
    let mut on_token = |t: u32| {
        // A closed channel means the client disconnected: stop generating.
        events.send(Event::Token(t)).is_ok() && !special.is_stop(t)
    };
    let result = engine.generate_ids_streaming(&job.ids, job.max_new_tokens, &mut on_token);
    if std::env::var("GROUT_MEMLOG").is_ok_and(|v| v == "1") {
        let free = crate::inkling::dspark::device_free().map_or(f64::NAN, |b| b as f64 / (1u64 << 20) as f64);
        eprintln!("grout-server: memlog after request ({} prompt tokens): {free:.0} MiB free", job.ids.len());
    }
    match result {
        Ok(out) => {
            let _ = events.send(Event::Done(Stats {
                prompt_tokens: out.prompt_tokens,
                cached_tokens: out.cached_tokens,
                completion_tokens: out.token_ids.len(),
                prompt_elapsed: out.prompt_elapsed,
                decode_elapsed: out.decode_elapsed,
                queue_elapsed,
                spec: (out.spec.tokens() > 0).then_some(out.spec),
            }));
            // While the client works on the reply: back up the snapshots
            // the next prompt's prefill would otherwise stop to copy.
            engine.eager_backup();
        }
        Err(e) => {
            eprintln!("grout-server: generation failed: {e:#}");
            // Leave no half-written state behind for the next prompt.
            let _ = engine.reset();
            let _ = events.send(Event::Error(format!("{e:#}")));
        }
    }
}

/// Decodes and preprocesses one image (with the cap its header was probed
/// with) and runs the vision encoder on it.
fn encode_image(enc: &mut VisionEncoder, plan: &ImagePlan) -> Result<std::sync::Arc<cutile::tensor::Tensor<f32>>> {
    let prepared = crate::inkling::vision::prepare_image(&plan.bytes, max_image_tokens())?;
    let got = (prepared.rows, prepared.cols, prepared.hash);
    let want = (plan.grid.rows, plan.grid.cols, plan.grid.hash);
    anyhow::ensure!(got == want, "decoded image grid {got:?} differs from its header probe {want:?}");
    enc.encode_device(&prepared)
}

/// Logs where a prompt leaves the cached history before its end (the
/// client changed earlier text, e.g. re-rendered a reply differently, or an
/// abort / retry), with the tokens on both sides: such a prompt resumes at
/// an older snapshot and re-prefills from there.
fn log_divergence(engine: &InklingEngine, ids: &[u32]) {
    let hist = engine.cached_tokens();
    let lcp = hist.iter().zip(ids).take_while(|(a, b)| a == b).count();
    if lcp == hist.len() || lcp == ids.len() || lcp == 0 {
        return;
    }
    let show = |t: &[u32]| {
        let t = &t[..t.len().min(12)];
        format!("{:?} {:?}", engine.tokenizer().decode_ids(t, false).unwrap_or_default(), t)
    };
    eprintln!(
        "grout-server: prompt leaves the cached history at token {lcp} (cached {}, prompt {}): cached {} / prompt {}",
        hist.len(),
        ids.len(),
        show(&hist[lcp..]),
        show(&ids[lcp..])
    );
}
