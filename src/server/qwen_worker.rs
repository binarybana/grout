//! The Qwen4 engine thread (one GPU, one sequence; jobs run one at a time).
//!
//! Prefix reuse: a prompt that extends the tokens in the caches feeds only
//! its suffix. Otherwise the engine restores its latest prefix snapshot
//! inside the shared prefix (`Qwen4Engine::prefill_prompt`, PLAN_NEXT §F.2)
//! and feeds from there, or resets when there is none. Every prompt is
//! snapshotted at the end of its leading system messages (pinned: a new
//! session of the same agent client starts there) and at the start of its
//! generation prompt (a retried, aborted or re-rendered turn diverges after
//! it). Agent clients re-send the conversation with the last reply
//! re-rendered from its parsed fields, which usually re-tokenizes to the
//! generated ids but not always (non-canonical BPE splits, stripped
//! whitespace, re-serialized arguments). When the prompt continues the
//! previous prompt with a reply that *means* the same as the one generated
//! (same reasoning, content and tool calls), the generated ids are spliced
//! in place of the re-rendered ones, so the prompt extends the caches.

use crate::tok::{Tokenizer, TokenizerExt};
use crate::inkling::engine::SamplingParams;
use crate::qwen4::Qwen4Engine;
use crate::qwen4::engine::{Resume, SnapMark, plan_resume};
use crate::server::qwen_parse::{QwenSpecial, parse_reply};
use crate::server::worker::{Event, Stats};
use anyhow::{Result, anyhow};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc as std_mpsc;
use std::time::Instant;
use tokio::sync::mpsc;

pub struct QwenJob {
    pub ids: Vec<u32>,
    pub max_new_tokens: usize,
    /// `None` is greedy.
    pub sampling: Option<SamplingParams>,
    pub presence_penalty: f32,
    pub events: mpsc::UnboundedSender<Event>,
    pub queued: Instant,
    /// The prompt's images (header-probed grid + encoded file), in the
    /// order of the `<|image_pad|>` runs of `ids` (vision agent V).
    pub images: Vec<(crate::qwen4::vision::ImageGrid, Arc<Vec<u8>>)>,
}

pub struct QwenWorkerConfig {
    pub model_dir: PathBuf,
    pub max_seq: usize,
    pub prefill_chunk: usize,
    /// QSA K/V and indexer-key formats (`--kv-dtype`, `--indexer-dtype`).
    pub qsa_fmt: crate::qwen4::qsa::QsaFormat,
    /// Keep the caches between jobs (append-only resume).
    pub prefix_cache: bool,
    /// Prefill one length per kernel regime at startup.
    pub prefill_warmup: bool,
    /// MTP speculative decoding (`--mtp` / `--no-mtp`, default auto).
    pub mtp: crate::qwen4::engine::MtpMode,
    /// Image input: vision tower for images of up to this many LM tokens
    /// (`--image`; 0 = text only).
    pub vision_tokens: usize,
}

/// The previous job's prompt and generated ids (ending in its stop token).
#[derive(Debug, Clone)]
pub struct LastReply {
    pub prompt: Vec<u32>,
    pub reply: Vec<u32>,
}

/// How a prompt runs against the caches.
#[derive(Debug, PartialEq, Eq)]
pub struct Plan {
    /// The prompt to run (the request's, or with the last reply's generated
    /// ids spliced in).
    pub ids: Vec<u32>,
    /// Where it continues: append to the caches, restore a snapshot
    /// (`snaps`), or reset and prefill everything.
    pub resume: Resume,
    pub spliced: bool,
}

/// Plans a prompt against the cached `history` and the snapshot positions
/// `snaps` (`Qwen4Engine::snapshot_positions`). `same(generated,
/// rendered)` says whether two reply bodies mean the same.
pub fn plan(
    history: &[u32],
    snaps: &[usize],
    ids: Vec<u32>,
    last: Option<&LastReply>,
    im_end: u32,
    same: impl Fn(&[u32], &[u32]) -> bool,
) -> Plan {
    let extends = |ids: &[u32]| !history.is_empty() && ids.len() > history.len() && ids.starts_with(history);
    if extends(&ids) {
        return Plan { resume: Resume::Append(history.len()), ids, spliced: false };
    }
    if let Some(last) = last
        && last.reply.last() == Some(&im_end)
        && ids.len() > last.prompt.len()
        && ids.starts_with(&last.prompt)
    {
        let body = &ids[last.prompt.len()..];
        if let Some(e) = body.iter().position(|&t| t == im_end) {
            let generated = &last.reply[..last.reply.len() - 1];
            if &body[..e] != generated && same(generated, &body[..e]) {
                let spliced: Vec<u32> = [&last.prompt[..], &last.reply[..], &body[e + 1..]].concat();
                if extends(&spliced) {
                    return Plan { resume: Resume::Append(history.len()), ids: spliced, spliced: true };
                }
            }
        }
    }
    Plan { resume: plan_resume(history, snaps, &ids), ids, spliced: false }
}

/// Token ids [`snap_marks`] looks for.
#[derive(Debug, Clone, Copy)]
pub struct MarkIds {
    pub im_start: u32,
    pub im_end: u32,
    /// `system` (after `<|im_start|>`).
    pub system: u32,
    /// `\n` (after `<|im_end|>`).
    pub nl: u32,
}

impl MarkIds {
    pub fn new(tok: &Tokenizer, sp: &QwenSpecial) -> Result<Self> {
        let one = |s: &str| -> Result<u32> {
            let e = tok.encode_ids(s, false).map_err(|e| anyhow!("tokenize failed: {e}"))?;
            match e.as_slice() {
                [id] => Ok(*id),
                ids => Err(anyhow!("{s:?} is {} tokens", ids.len())),
            }
        };
        Ok(Self { im_start: sp.im_start, im_end: sp.im_end, system: one("system")?, nl: one("\n")? })
    }
}

/// Snapshot marks of a rendered prompt: the end of its leading system
/// messages (`<|im_start|>system ... <|im_end|>\n`, pinned: the effort line,
/// tools and system prompt every session of an agent client shares), and
/// the start of its generation prompt (the last `<|im_start|>`, if no
/// `<|im_end|>` follows it): a retried or aborted request, or a client that
/// re-renders the last reply differently, diverges after it.
pub fn snap_marks(ids: &[u32], m: &MarkIds) -> Vec<SnapMark> {
    let mut marks = Vec::new();
    let mut i = 0;
    while ids.get(i) == Some(&m.im_start) && ids.get(i + 1) == Some(&m.system) {
        match ids[i..].iter().position(|&t| t == m.im_end) {
            Some(j) => i += j + 1,
            None => break,
        }
        if ids.get(i) == Some(&m.nl) {
            i += 1;
        }
    }
    if i > 0 {
        marks.push(SnapMark { pos: i, pin: true });
    }
    if let Some(g) = ids.iter().rposition(|&t| t == m.im_start)
        && !ids[g..].contains(&m.im_end)
    {
        marks.push(SnapMark { pos: g, pin: false });
    } else {
        marks.push(SnapMark { pos: ids.len(), pin: false });
    }
    marks
}

/// The engine thread while it loads and warms up (see [`spawn`]).
pub struct Pending {
    tok_rx: std_mpsc::Receiver<Result<Arc<Tokenizer>>>,
    ready_rx: std_mpsc::Receiver<Result<usize>>,
    job_tx: std_mpsc::Sender<QwenJob>,
}

impl Pending {
    /// The engine's tokenizer (the server shares it rather than parsing the
    /// 13 MB JSON again), once the weights are loaded; the warmup runs on.
    pub fn tokenizer(&self) -> Result<Arc<Tokenizer>> {
        self.tok_rx.recv().map_err(|_| anyhow!("engine thread exited during load"))?
    }

    /// Waits for the warmup; then jobs can be sent. Also returns the
    /// engine's context length (the fit check may have picked it:
    /// `--max-seq-len auto`).
    pub fn ready(self) -> Result<(std_mpsc::Sender<QwenJob>, usize)> {
        let max_seq = self.ready_rx.recv().map_err(|_| anyhow!("engine thread exited during warmup"))??;
        Ok((self.job_tx, max_seq))
    }
}

/// Starts the engine thread: it loads the model (first thing the process
/// does, so the CUDA context and the weight stream start at once) and warms
/// up. The caller sets up the HTTP side meanwhile ([`Pending`]).
pub fn spawn(cfg: QwenWorkerConfig) -> Result<Pending> {
    let (job_tx, job_rx) = std_mpsc::channel::<QwenJob>();
    let (tok_tx, tok_rx) = std_mpsc::channel::<Result<Arc<Tokenizer>>>();
    let (ready_tx, ready_rx) = std_mpsc::channel::<Result<usize>>();
    std::thread::Builder::new().name("qwen4-engine".into()).spawn(move || {
        crate::qwen4::memlog::mark_start();
        // Prefix snapshots with the prefix cache (`GROUT_QWEN4_SNAPSHOTS`, 0 = off).
        let snapshots = if cfg.prefix_cache { crate::qwen4::engine::snapshots_from_env(crate::qwen4::engine::SNAPSHOTS_DEFAULT) } else { 0 };
        let loaded = Qwen4Engine::load_with(&cfg.model_dir, cfg.max_seq, cfg.prefill_chunk, crate::qwen4::engine::LoadOpts { qsa: cfg.qsa_fmt, mtp: cfg.mtp, snapshots, vision_tokens: cfg.vision_tokens, ..crate::qwen4::engine::LoadOpts::default() }).and_then(|e| {
            let tok = Arc::new(e.tokenizer().clone());
            let sp = QwenSpecial::from_tokenizer(&tok)?;
            Ok((e, tok, sp))
        });
        let (mut engine, tok, sp, marks) = match loaded.and_then(|(e, tok, sp)| {
            let m = MarkIds::new(&tok, &sp)?;
            Ok((e, tok, sp, m))
        }) {
            Ok(l) => l,
            Err(e) => {
                let _ = tok_tx.send(Err(e));
                return;
            }
        };
        crate::qwen4::memlog::mark("loaded");
        let _ = tok_tx.send(Ok(tok.clone()));
        if let Err(e) = warmup(&mut engine, &cfg, &marks) {
            let _ = ready_tx.send(Err(e));
            return;
        }
        let _ = ready_tx.send(Ok(engine.max_seq()));
        let mut worker = Worker { tok, sp, marks, prefix_cache: cfg.prefix_cache, last: None };
        let mut jit_seen = cutile::tile_kernel::jit_compile_count();
        for job in job_rx {
            worker.run(&mut engine, job);
            crate::qwen4::memlog::request(&format!("pos {}", engine.pos()));
            // Kernels first compiled by a request go into the prewarm
            // manifest now (the server usually dies by signal, so the
            // engine's record-on-drop never runs).
            let jit = cutile::tile_kernel::jit_compile_count();
            if jit != jit_seen {
                jit_seen = jit;
                if let Err(e) = crate::jit_prewarm::record() {
                    eprintln!("grout-server: JIT manifest not written: {e:#}");
                }
            }
        }
    })?;
    Ok(Pending { tok_rx, ready_rx, job_tx })
}

/// Prefill lengths of the startup ladder (see [`warmup`]).
const LADDER: [usize; 9] = [2, 7, 16, 17, 31, 32, 33, 100, 2100];

fn warmup(engine: &mut Qwen4Engine, cfg: &QwenWorkerConfig, marks: &MarkIds) -> Result<()> {
    let t0 = Instant::now();
    eprintln!("grout-server: warming up (JIT)...");
    // `Qwen4Engine::load` started the JIT prewarm (the kernels the last run
    // recorded, or the seed, compiled while the weights load).
    let prewarm = crate::jit_prewarm::wait();
    if let Some(r) = &prewarm {
        eprintln!("grout-server: JIT prewarm: {r} (waited {:.2}s)", t0.elapsed().as_secs_f64());
    }
    let jit0 = cutile::tile_kernel::jit_compile_count();
    let mut log = WarmupLog::new();
    let ids = engine.encode(&engine.render_prompt("Hello", "high"))?;
    engine.set_sampling(None);
    engine.generate_ids_streaming(&ids, 8, |_| true)?;
    log.mark("greedy");
    engine.set_sampling(Some(SamplingParams { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, seed: None }));
    engine.generate_ids_streaming(&ids, 4, |_| true)?;
    engine.set_sampling(None);
    log.mark("sampled");
    if engine.spec_enabled() {
        // Verify graphs per row count and the MTP draft / extend shapes, for
        // the full head (the hot head's fallback) and then the hot head.
        let hot = engine.mtp_hot_wanted();
        for h in [false, true].into_iter().filter(|&h| !h || hot) {
            engine.mtp_set_hot(h);
            for k in 0..=crate::qwen4::mtp::K_MAX {
                // SAFETY: the engine thread, before any request.
                unsafe { std::env::set_var("GROUT_QWEN4_SPEC_K", k.to_string()) };
                engine.generate_spec_streaming(&ids, 6, |_| true)?;
            }
        }
        unsafe { std::env::remove_var("GROUT_QWEN4_SPEC_K") };
        log.mark("spec");
    }
    if engine.snapshots_on() {
        // The snapshot path: a prompt cut at its generation prompt (the
        // short tail's kernel shapes), its snapshot, then the same prompt
        // again (a restore; allocates the first pinned slots).
        for _ in 0..2 {
            engine.prefill_prompt(&ids, &snap_marks(&ids, marks))?;
            engine.next_token()?;
        }
        log.mark("snapshots");
    }
    if engine.vision_enabled() {
        warm_vision(engine)?;
        log.mark("image");
    }
    // Prefill kernels by chunk-length regime (dense: gemv at 1, row GEMM
    // to 16, cuBLAS above; MoE GEMV below 32 rows, grouped FP4 from 32):
    // one length per regime, so the suffixes the prefix cache leaves never
    // stall on a JIT compile.
    // 2100 tokens reach QSA's sparse regime (past 512 complete groups) in
    // prefill and decode.
    let text = "The quick brown fox jumps over the lazy dog while the agent reads files. ".repeat(150);
    let filler = engine.encode(&text)?;
    let longest = (engine.max_seq() / 2).min(filler.len());
    let ladder: Vec<usize> = LADDER.into_iter().filter(|&n| n <= longest && cfg.prefill_warmup).collect();
    // The ladder only compiles kernels. Skip it (~0.5 s) when a run with this
    // chunk size already did it and recorded its kernels, every manifest
    // entry compiled (none stale: no kernel module changed since), and the
    // generations above compiled nothing: then its kernels are all here.
    // `GROUT_QWEN4_LADDER=1` always runs it.
    let step = format!("qwen4 ladder t_max={} {ladder:?}", engine.prefill_chunk());
    let force = std::env::var("GROUT_QWEN4_LADDER").is_ok_and(|v| v == "1");
    let compiled_nothing = cutile::tile_kernel::jit_compile_count() == jit0;
    let all_prewarmed = prewarm.as_ref().is_some_and(|r| r.skipped == 0 && r.failed == 0);
    let skip = !force && !ladder.is_empty() && compiled_nothing && all_prewarmed && crate::jit_prewarm::has_warmed(&step);
    if skip {
        log.note("prefill ladder skipped (all its kernels prewarmed)");
    } else {
        for &n in &ladder {
            engine.generate_ids_streaming(&filler[..n], 2, |_| true)?;
            log.mark(&format!("prefill t={n}"));
        }
        if !ladder.is_empty() {
            crate::jit_prewarm::mark_warmed(&step);
        }
    }
    engine.reset()?;
    if let Err(e) = crate::jit_prewarm::record() {
        eprintln!("grout-server: JIT manifest not written: {e:#}");
    }
    let free = crate::inkling::dspark::device_free().map_or(f64::NAN, |b| b as f64 / (1u64 << 30) as f64);
    eprintln!("grout-server: warm in {:.1}s ({free:.2} GiB of device memory free)", t0.elapsed().as_secs_f64());
    let c = engine.config();
    let state = c.num_gdn() * crate::qwen4::gdn::GdnState::bytes()
        + c.num_qsa() * crate::qwen4::qsa::QsaCache::bytes(engine.max_seq(), engine.qsa_format())
        + crate::qwen4::ple::PleState::bytes();
    // The fit check may have changed both (`auto`, chunk step-down).
    let (t, ms) = (engine.prefill_chunk(), engine.max_seq());
    let scratch = crate::qwen4::hc::HcScratch::bytes(t, ms)
        + crate::qwen4::gdn::GdnScratch::bytes(t, ms)
        + crate::qwen4::qsa::QsaScratch::bytes(t, ms)
        + crate::qwen4::moe::MoeScratch::bytes(t, ms)
        + crate::qwen4::ple::PleScratch::bytes(t, ms);
    crate::qwen4::memlog::load_report(state, scratch);
    Ok(())
}

/// One small synthetic image prompt: the vision kernels and an M-RoPE
/// prefill + decode (vision agent V).
fn warm_vision(engine: &mut Qwen4Engine) -> Result<()> {
    use crate::qwen4::vision::{self, IMAGE_PAD, VISION_END, VISION_START};
    let mut png = Vec::new();
    image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(256, 256, image::Rgb([120, 140, 160])))
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)?;
    let img = vision::prepare_image(&png, vision::max_pixels_for(engine.vision_max_tokens().unwrap_or(64)))?;
    let mut ids = engine.encode("<|im_start|>user\n")?;
    ids.push(VISION_START);
    ids.extend(std::iter::repeat_n(IMAGE_PAD, img.grid.tokens()));
    ids.push(VISION_END);
    ids.extend(engine.encode("What color is this?<|im_end|>\n<|im_start|>assistant\n<think></think>")?);
    engine.clear_pending_images();
    engine.queue_images(vec![img])?;
    engine.generate_ids_streaming(&ids, 4, |_| true)?;
    engine.warm_vision_encoder()
}

/// Per-step warmup time and JIT compiles, printed when `GROUT_WARMUP_LOG=1`.
struct WarmupLog {
    enabled: bool,
    last: Instant,
    jit: u64,
}

impl WarmupLog {
    fn new() -> Self {
        let enabled = std::env::var("GROUT_WARMUP_LOG").is_ok_and(|v| v == "1");
        Self { enabled, last: Instant::now(), jit: cutile::tile_kernel::jit_compile_count() }
    }

    fn mark(&mut self, what: &str) {
        if self.enabled {
            let jit = cutile::tile_kernel::jit_compile_count();
            let mem = match crate::qwen4::memlog::enabled().then(crate::qwen4::memlog::free_mib).flatten() {
                Some(f) => format!("  free {f:.0} MiB"),
                None => String::new(),
            };
            eprintln!("warmup {what:<14} {:7.2}s  jit +{}{mem}", self.last.elapsed().as_secs_f64(), jit - self.jit);
            self.jit = jit;
            self.last = Instant::now();
        }
    }

    fn note(&self, what: &str) {
        if self.enabled {
            eprintln!("warmup {what}");
        }
    }
}

struct Worker {
    tok: Arc<Tokenizer>,
    sp: QwenSpecial,
    marks: MarkIds,
    prefix_cache: bool,
    last: Option<LastReply>,
}

impl Worker {
    fn run(&mut self, engine: &mut Qwen4Engine, job: QwenJob) {
        let events = job.events.clone();
        if events.is_closed() {
            return; // Client went away while queued.
        }
        match self.generate(engine, job) {
            Ok(stats) => {
                let _ = events.send(Event::Done(stats));
            }
            Err(e) => {
                eprintln!("grout-server: generation failed: {e:#}");
                // Leave no half-written state behind for the next prompt.
                let _ = engine.reset();
                self.last = None;
                let _ = events.send(Event::Error(format!("{e:#}")));
            }
        }
    }

    fn generate(&mut self, engine: &mut Qwen4Engine, job: QwenJob) -> Result<Stats> {
        let queue_elapsed = job.queued.elapsed();
        engine.set_sampling(job.sampling);
        engine.set_presence_penalty(job.presence_penalty);
        let history = if self.prefix_cache { engine.cached_tokens() } else { &[] };
        let (tok, sp) = (&self.tok, &self.sp);
        let same = |generated: &[u32], rendered: &[u32]| {
            // The prompt ended in `<think>` (or `<think></think>`); both
            // bodies are parsed the same way.
            parse_reply(tok, sp, generated, true).canonical() == parse_reply(tok, sp, rendered, true).canonical()
        };
        let snaps = if self.prefix_cache { engine.snapshot_positions() } else { Vec::new() };
        let plan = plan(history, &snaps, job.ids, self.last.as_ref(), sp.im_end, same);
        if plan.resume == Resume::Reset && self.prefix_cache && !engine.cached_tokens().is_empty() {
            log_divergence(engine, &plan.ids, None);
        } else if let Resume::Restore(p) = plan.resume {
            log_divergence(engine, &plan.ids, Some(p));
        } else if plan.spliced {
            eprintln!("grout-server: last reply re-rendered differently; resuming with its generated ids");
        }
        self.last = None;
        let ids = plan.ids;
        let t0 = Instant::now();
        // Images (vision agent V): the prompt's images by `<|image_pad|>`
        // run; the engine skips the ones its caches already hold (same
        // slot and bytes) and decodes + encodes the rest as it feeds.
        if engine.vision_enabled() {
            engine.set_prompt_images(&ids, job.images.clone())?;
        } else {
            anyhow::ensure!(job.images.is_empty(), "image input needs grout-server --image");
        }
        let cached = if self.prefix_cache {
            let done = engine.prefill_prompt(&ids, &snap_marks(&ids, &self.marks))?;
            if done.resume != plan.resume {
                eprintln!("grout-server: planned {:?}, engine did {:?}", plan.resume, done.resume);
            }
            if std::env::var("GROUT_QWEN4_SNAP_LOG").is_ok_and(|v| v == "1") {
                eprintln!(
                    "grout-server: snapshots: {:?} restore {:.2} ms, fed {}, took {:?}; now {:?} (pinned {:?})",
                    done.resume,
                    done.restore_ms,
                    done.fed,
                    done.taken,
                    engine.snapshot_positions(),
                    engine.pinned_snapshot()
                );
            }
            done.resume.cached()
        } else {
            engine.reset()?;
            engine.feed(&ids)?;
            0
        };
        let prompt_elapsed = t0.elapsed();
        engine.clear_generated();
        let t1 = Instant::now();
        let mut out = Vec::new();
        let spec = engine.spec_enabled() && engine.mtp_ready();
        while out.len() < job.max_new_tokens {
            let t = engine.next_token()?;
            out.push(t);
            // A closed channel means the client disconnected (or matched a
            // stop string): stop generating.
            let open = job.events.send(Event::Token(t)).is_ok();
            if !open || self.sp.is_stop(t) || out.len() == job.max_new_tokens || engine.pos() >= engine.max_seq() {
                break;
            }
            if spec {
                // MTP speculative decoding for the rest of the reply.
                let room = (job.max_new_tokens - out.len()).min(engine.max_seq() - engine.pos());
                let events = &job.events;
                let (more, st) = engine.decode_spec(t, room, |x| events.send(Event::Token(x)).is_ok())?;
                out.extend(more);
                eprintln!("grout-server: {}", st.line());
                break;
            }
            engine.feed(&[t])?;
        }
        let stats = Stats {
            prompt_tokens: ids.len(),
            cached_tokens: cached,
            completion_tokens: out.len(),
            prompt_elapsed,
            decode_elapsed: t1.elapsed(),
            queue_elapsed,
            spec: None,
        };
        self.last = Some(LastReply { prompt: ids, reply: out });
        Ok(stats)
    }
}

/// Logs where a prompt leaves the cached history (the client changed
/// earlier text): it resumes at snapshot `restore`, or re-prefills from
/// scratch.
fn log_divergence(engine: &Qwen4Engine, ids: &[u32], restore: Option<usize>) {
    let hist = engine.cached_tokens();
    let lcp = hist.iter().zip(ids).take_while(|(a, b)| a == b).count();
    let show = |t: &[u32]| {
        let t = &t[..t.len().min(12)];
        format!("{:?} {:?}", engine.tokenizer().decode_ids(t, false).unwrap_or_default(), t)
    };
    let what = match restore {
        Some(p) => format!("restoring the snapshot at {p}, prefilling {}", ids.len() - p),
        None => "re-prefilling".to_string(),
    };
    eprintln!(
        "grout-server: prompt leaves the cached history at token {lcp} (cached {}, prompt {}): cached {} / prompt {}; {what}",
        hist.len(),
        ids.len(),
        show(&hist[lcp..]),
        show(&ids[lcp.min(ids.len())..])
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: u32 = 9;

    /// Append-only resume: a prompt extending the caches resumes; the last
    /// reply's generated ids replace an equivalent re-rendering; anything
    /// else restores a snapshot inside the shared prefix or re-prefills.
    #[test]
    fn resume_plan() {
        let never = |_: &[u32], _: &[u32]| false;
        let always = |_: &[u32], _: &[u32]| true;
        // Prompt [1, 2, 3], reply [4, 5, END]: the caches hold [1..5].
        let last = LastReply { prompt: vec![1, 2, 3], reply: vec![4, 5, END] };
        let hist = [1, 2, 3, 4, 5];
        // Extends exactly (the reply re-tokenized the same): resume at 5.
        let p = plan(&hist, &[], vec![1, 2, 3, 4, 5, END, 7, 8], Some(&last), END, never);
        assert_eq!((p.resume, p.spliced, p.ids.len()), (Resume::Append(5), false, 8));
        // Re-rendered differently but equivalent: splice in the generated ids.
        let p = plan(&hist, &[2], vec![1, 2, 3, 6, END, 7, 8], Some(&last), END, always);
        assert_eq!(p, Plan { ids: vec![1, 2, 3, 4, 5, END, 7, 8], resume: Resume::Append(5), spliced: true });
        // Different meaning: the snapshot inside the shared prefix, else reset.
        let p = plan(&hist, &[], vec![1, 2, 3, 6, END, 7, 8], Some(&last), END, never);
        assert_eq!(p, Plan { ids: vec![1, 2, 3, 6, END, 7, 8], resume: Resume::Reset, spliced: false });
        let p = plan(&hist, &[2, 3], vec![1, 2, 3, 6, END, 7, 8], Some(&last), END, never);
        assert_eq!(p.resume, Resume::Restore(3));
        // Earlier text changed: no splice even if the reply matches.
        let p = plan(&hist, &[], vec![1, 9, 3, 4, 5, END, 7], Some(&last), END, always);
        assert_eq!(p.resume, Resume::Reset);
        assert_eq!(plan(&hist, &[1, 3], vec![1, 9, 3, 4, 5, END, 7], Some(&last), END, always).resume, Resume::Restore(1));
        // Same prompt again (a retry): its snapshot, or reset.
        assert_eq!(plan(&hist, &[], vec![1, 2, 3], Some(&last), END, always).resume, Resume::Reset);
        assert_eq!(plan(&hist, &[3], vec![1, 2, 3], Some(&last), END, always).resume, Resume::Restore(3));
        // A reply cut off by max tokens (no END) is never spliced.
        let cut = LastReply { prompt: vec![1, 2, 3], reply: vec![4, 5] };
        let p = plan(&[1, 2, 3, 4], &[], vec![1, 2, 3, 6, END, 7], Some(&cut), END, always);
        assert_eq!(p.resume, Resume::Reset);
        // Empty caches: reset.
        assert_eq!(plan(&[], &[], vec![1, 2], None, END, always).resume, Resume::Reset);
    }

    /// System-prefix and generation-prompt marks.
    #[test]
    fn marks() {
        let m = MarkIds { im_start: 100, im_end: 101, system: 50, nl: 10 };
        // sys, sys, user, generation prompt.
        let ids = [100, 50, 10, 1, 2, 101, 10, 100, 50, 10, 3, 101, 10, 100, 51, 10, 4, 101, 10, 100, 52, 10, 60, 10];
        let pos = |v: Vec<SnapMark>| v.into_iter().map(|k| (k.pos, k.pin)).collect::<Vec<_>>();
        assert_eq!(pos(snap_marks(&ids, &m)), vec![(13, true), (19, false)]);
        // No system message; no open generation prompt: the end.
        let ids = [100, 51, 10, 4, 101, 10];
        assert_eq!(pos(snap_marks(&ids, &m)), vec![(6, false)]);
        // An unterminated system message: no prefix mark.
        let ids = [100, 50, 10, 1, 2];
        assert_eq!(pos(snap_marks(&ids, &m)), vec![(0, false)]);
    }

    /// The real template: the prefix mark ends the system messages, the
    /// turn mark starts the generation prompt.
    #[test]
    fn marks_real_template() {
        let dir = std::env::var("GROUT_QWEN4_MODEL").unwrap_or("../hf_models/qwen4_35b_a3b_nvfp4".into());
        let path = std::path::Path::new(&dir).join("tokenizer-compat/tokenizer.json");
        let Ok(tok) = crate::tok::load(&path) else { return };
        let sp = QwenSpecial::from_tokenizer(&tok).unwrap();
        let m = MarkIds::new(&tok, &sp).unwrap();
        let chat = crate::server::qwen_chat::QwenTokenizer::from_tokenizer(&tok).unwrap();
        let msgs: Vec<serde_json::Value> = serde_json::from_str(
            r#"[{"role":"system","content":"You are a coding agent."},{"role":"user","content":"Hi"},
                {"role":"assistant","content":"Hello","reasoning_content":"greet"},{"role":"user","content":"Bye"}]"#,
        )
        .unwrap();
        let opts = crate::server::qwen_chat::ChatOptions { add_generation_prompt: true, ..Default::default() };
        let (segs, _) = crate::server::qwen_chat::encode(&msgs, None, &opts).unwrap();
        let ids = chat.encode_segments(&segs).unwrap();
        let marks = snap_marks(&ids, &m);
        let dec = |r: &[u32]| tok.decode_ids(r, false).unwrap();
        assert_eq!(marks.len(), 2, "{marks:?}");
        assert!(marks[0].pin && dec(&ids[..marks[0].pos]).ends_with("You are a coding agent.<|im_end|>\n"), "{}", dec(&ids[..marks[0].pos]));
        assert!(dec(&ids[marks[0].pos..]).starts_with("<|im_start|>user\nHi"));
        assert!(dec(&ids[marks[1].pos..]).starts_with("<|im_start|>assistant\n"), "{}", dec(&ids[marks[1].pos..]));
        assert!(dec(&ids[..marks[1].pos]).ends_with("Bye<|im_end|>\n"));
    }
}
