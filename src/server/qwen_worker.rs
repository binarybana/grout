//! The Qwen4 engine thread (one GPU, one sequence; jobs run one at a time).
//!
//! Prefix reuse is append-only: the GDN / PLE recurrent states can't be
//! rewound (no snapshots yet), so a prompt that extends the tokens in the
//! caches feeds only its suffix, and any other prompt resets and prefills
//! from scratch. Agent clients re-send the conversation with the last reply
//! re-rendered from its parsed fields, which usually re-tokenizes to the
//! generated ids but not always (non-canonical BPE splits, stripped
//! whitespace, re-serialized arguments). When the prompt continues the
//! previous prompt with a reply that *means* the same as the one generated
//! (same reasoning, content and tool calls), the generated ids are spliced
//! in place of the re-rendered ones, so the prompt extends the caches.

use crate::inkling::engine::SamplingParams;
use crate::qwen4::Qwen4Engine;
use crate::server::qwen_parse::{QwenSpecial, parse_reply};
use crate::server::worker::{Event, Stats};
use anyhow::{Result, anyhow};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc as std_mpsc;
use std::time::Instant;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

pub struct QwenJob {
    pub ids: Vec<u32>,
    pub max_new_tokens: usize,
    /// `None` is greedy.
    pub sampling: Option<SamplingParams>,
    pub presence_penalty: f32,
    pub events: mpsc::UnboundedSender<Event>,
    pub queued: Instant,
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
    /// MTP speculative decoding (`--mtp`; loads the draft layer).
    pub mtp: bool,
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
    /// Tokens already in the caches (0: reset and prefill everything).
    pub resume: usize,
    pub spliced: bool,
}

/// Plans a prompt against the cached `history`. `same(generated,
/// rendered)` says whether two reply bodies mean the same.
pub fn plan(history: &[u32], ids: Vec<u32>, last: Option<&LastReply>, im_end: u32, same: impl Fn(&[u32], &[u32]) -> bool) -> Plan {
    let extends = |ids: &[u32]| !history.is_empty() && ids.len() > history.len() && ids.starts_with(history);
    if extends(&ids) {
        return Plan { resume: history.len(), ids, spliced: false };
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
                    return Plan { resume: history.len(), ids: spliced, spliced: true };
                }
            }
        }
    }
    Plan { ids, resume: 0, spliced: false }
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
        let loaded = Qwen4Engine::load_with(&cfg.model_dir, cfg.max_seq, cfg.prefill_chunk, crate::qwen4::engine::LoadOpts { qsa: cfg.qsa_fmt, mtp: cfg.mtp, ..crate::qwen4::engine::LoadOpts::default() }).and_then(|e| {
            let tok = Arc::new(e.tokenizer().clone());
            let sp = QwenSpecial::from_tokenizer(&tok)?;
            Ok((e, tok, sp))
        });
        let (mut engine, tok, sp) = match loaded {
            Ok(l) => l,
            Err(e) => {
                let _ = tok_tx.send(Err(e));
                return;
            }
        };
        crate::qwen4::memlog::mark("loaded");
        let _ = tok_tx.send(Ok(tok.clone()));
        if let Err(e) = warmup(&mut engine, &cfg) {
            let _ = ready_tx.send(Err(e));
            return;
        }
        let _ = ready_tx.send(Ok(engine.max_seq()));
        let mut worker = Worker { tok, sp, prefix_cache: cfg.prefix_cache, last: None };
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

fn warmup(engine: &mut Qwen4Engine, cfg: &QwenWorkerConfig) -> Result<()> {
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
        // Verify graphs per row count and the MTP draft / extend shapes.
        for k in 0..=crate::qwen4::mtp::K_MAX {
            // SAFETY: the engine thread, before any request.
            unsafe { std::env::set_var("GROUT_QWEN4_SPEC_K", k.to_string()) };
            engine.generate_spec_streaming(&ids, 6, |_| true)?;
        }
        unsafe { std::env::remove_var("GROUT_QWEN4_SPEC_K") };
        log.mark("spec");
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
        let plan = plan(history, job.ids, self.last.as_ref(), sp.im_end, same);
        if plan.resume == 0 && self.prefix_cache && !engine.cached_tokens().is_empty() {
            log_divergence(engine, &plan.ids);
        } else if plan.spliced {
            eprintln!("grout-server: last reply re-rendered differently; resuming with its generated ids");
        }
        self.last = None;
        let ids = plan.ids;
        let t0 = Instant::now();
        if plan.resume == 0 {
            engine.reset()?;
            engine.feed(&ids)?;
        } else {
            engine.feed(&ids[plan.resume..])?;
        }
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
            cached_tokens: plan.resume,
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
/// earlier text): it re-prefills from scratch.
fn log_divergence(engine: &Qwen4Engine, ids: &[u32]) {
    let hist = engine.cached_tokens();
    let lcp = hist.iter().zip(ids).take_while(|(a, b)| a == b).count();
    let show = |t: &[u32]| {
        let t = &t[..t.len().min(12)];
        format!("{:?} {:?}", engine.tokenizer().decode(t, false).unwrap_or_default(), t)
    };
    eprintln!(
        "grout-server: prompt leaves the cached history at token {lcp} (cached {}, prompt {}): cached {} / prompt {}; re-prefilling",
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
    /// else re-prefills.
    #[test]
    fn resume_plan() {
        let never = |_: &[u32], _: &[u32]| false;
        let always = |_: &[u32], _: &[u32]| true;
        // Prompt [1, 2, 3], reply [4, 5, END]: the caches hold [1..5].
        let last = LastReply { prompt: vec![1, 2, 3], reply: vec![4, 5, END] };
        let hist = [1, 2, 3, 4, 5];
        // Extends exactly (the reply re-tokenized the same): resume at 5.
        let p = plan(&hist, vec![1, 2, 3, 4, 5, END, 7, 8], Some(&last), END, never);
        assert_eq!((p.resume, p.spliced, p.ids.len()), (5, false, 8));
        // Re-rendered differently but equivalent: splice in the generated ids.
        let p = plan(&hist, vec![1, 2, 3, 6, END, 7, 8], Some(&last), END, always);
        assert_eq!(p, Plan { ids: vec![1, 2, 3, 4, 5, END, 7, 8], resume: 5, spliced: true });
        // Different meaning: reset.
        let p = plan(&hist, vec![1, 2, 3, 6, END, 7, 8], Some(&last), END, never);
        assert_eq!(p, Plan { ids: vec![1, 2, 3, 6, END, 7, 8], resume: 0, spliced: false });
        // Earlier text changed: reset even if the reply matches.
        let p = plan(&hist, vec![1, 9, 3, 4, 5, END, 7], Some(&last), END, always);
        assert_eq!(p.resume, 0);
        // Same prompt again (a retry): no new tokens past the caches: reset.
        assert_eq!(plan(&hist, vec![1, 2, 3], Some(&last), END, always).resume, 0);
        // A reply cut off by max tokens (no END) is never spliced.
        let cut = LastReply { prompt: vec![1, 2, 3], reply: vec![4, 5] };
        let p = plan(&[1, 2, 3, 4], vec![1, 2, 3, 6, END, 7], Some(&cut), END, always);
        assert_eq!(p.resume, 0);
        // Empty caches: reset.
        assert_eq!(plan(&[], vec![1, 2], None, END, always).resume, 0);
    }
}
