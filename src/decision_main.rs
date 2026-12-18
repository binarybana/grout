//! `grout-decision`: HTTP server for Nemotron-3.5-Decision-8B (contract: `src/nemotron_decision/API.md`).
//!
//! Every flag also reads an environment variable (`GROUT_DECISION_*`, shown in `--help`).

use anyhow::{Context, Result};
use clap::Parser;
use grout::nemotron_decision::prompt::{MAX_POSITIONS, Preparer};
use grout::nemotron_decision::server::engine_exec::{EngineExecConfig, EngineExecutor};
use grout::nemotron_decision::server::{self, Limits, SchedulerConfig, ServerConfig, mock::MockExecutor};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

/// With the `mimalloc` feature, this binary allocates with mimalloc (request parsing, tokenization and response
/// building are allocation-heavy); the library and the other binaries keep the system allocator.
#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser, Debug)]
#[command(name = "grout-decision", about = "Nemotron-3.5-Decision decision server (/v1/decisions, /v1/systemone)")]
struct Args {
    /// Checkpoint directory (tokenizer, decision.json, weights).
    #[arg(long, env = "GROUT_NEMO_MODEL", default_value = "../hf_models/nemotron_decision_8b_nvfp4")]
    model: PathBuf,
    #[arg(long, env = "GROUT_DECISION_HOST", default_value = "127.0.0.1")]
    host: String,
    #[arg(long, env = "GROUT_DECISION_PORT", default_value_t = 8090)]
    port: u16,
    /// Served model names (repeatable); the first is reported in responses. Default: the NVIDIA repo id and the
    /// checkpoint directory name.
    #[arg(long = "served-model-name", env = "GROUT_DECISION_SERVED_MODEL_NAME", value_delimiter = ',')]
    served_model_name: Vec<String>,
    /// Longest read in tokens (engine arena size; clamped to the checkpoint's maximum, 131072).
    #[arg(long, env = "GROUT_DECISION_MAX_SEQ", default_value_t = 32768)]
    max_seq: usize,
    /// Arithmetic mode of the engine: native (default: NVFP4/FP8 activations and weights on tensor cores, as the
    /// checkpoint was quantized), dequant-f16 (weights dequantized to f16, f16 activations: closest to BF16, ~2x
    /// slower and +9 GiB), or emulated (dequantized weights, fake-quantized activations; reference for native).
    #[arg(long, env = "GROUT_DECISION_MODE", default_value = "native")]
    mode: String,
    /// Attention arithmetic: auto (default: fp8 for reads of at least GROUT_NEMO_ATTN_FP8_MIN = 8192 tokens, f16
    /// below), f16, or fp8 (e4m3 QK^T and PV on the block-scaled MMA; ~1.9x faster attention: 8K reads 1.2x, 64K
    /// 1.6x, 128K 1.75x faster end to end).
    #[arg(long, env = "GROUT_NEMO_ATTN", default_value = "auto")]
    attn: String,
    /// Serve with the CPU mock executor (no GPU, scripted logits): for API / load testing only.
    #[arg(long, env = "GROUT_DECISION_MOCK")]
    mock: bool,
    /// Mock: simulated time per read (ms) plus per token (us).
    #[arg(long, env = "GROUT_DECISION_MOCK_READ_MS", default_value_t = 0)]
    mock_read_ms: u64,
    #[arg(long, env = "GROUT_DECISION_MOCK_TOKEN_US", default_value_t = 0)]
    mock_token_us: u64,
    /// Mock: run multi-read batches (one simulated read time per batch) like the engine.
    #[arg(long, env = "GROUT_DECISION_MOCK_BATCHING")]
    mock_batching: bool,

    #[arg(long, env = "GROUT_DECISION_MAX_BODY_BYTES", default_value_t = Limits::default().max_body_bytes)]
    max_body_bytes: usize,
    #[arg(long, env = "GROUT_DECISION_MAX_QUESTIONS", default_value_t = Limits::default().max_questions)]
    max_questions: usize,
    /// Sum of prepared read lengths per request.
    #[arg(long, env = "GROUT_DECISION_MAX_REQUEST_TOKENS", default_value_t = Limits::default().max_request_tokens)]
    max_request_tokens: usize,
    /// Sum over reads of len² per request (tokens²).
    #[arg(long, env = "GROUT_DECISION_MAX_REQUEST_ATTENTION", default_value_t = Limits::default().max_request_attention)]
    max_request_attention: u128,
    /// End-to-end deadline per request in seconds, from arrival (body read, preparation, queue, reads).
    #[arg(long, env = "GROUT_DECISION_REQUEST_TIMEOUT_S", default_value_t = Limits::default().request_timeout.as_secs_f64())]
    request_timeout_s: f64,
    /// Longest wait in seconds from submission to the start of a request's first read (503 after).
    #[arg(long, env = "GROUT_DECISION_QUEUE_TIMEOUT_S", default_value_t = SchedulerConfig::default().queue_timeout.as_secs_f64())]
    queue_timeout_s: f64,
    #[arg(long, env = "GROUT_DECISION_MAX_ACTIVE_REQUESTS", default_value_t = SchedulerConfig::default().max_active_requests)]
    max_active_requests: usize,
    #[arg(long, env = "GROUT_DECISION_MAX_PENDING_READS", default_value_t = SchedulerConfig::default().max_pending_reads)]
    max_pending_reads: usize,
    #[arg(long, env = "GROUT_DECISION_MAX_PENDING_TOKENS", default_value_t = SchedulerConfig::default().max_pending_tokens)]
    max_pending_tokens: usize,
    /// Multi-read batching: most reads per forward (1 = off). Short reads of several requests (or of one
    /// request) run as one block-diagonal forward.
    #[arg(long, env = "GROUT_DECISION_BATCH_MAX_READS", default_value_t = SchedulerConfig::default().batch_max_reads)]
    batch_max_reads: usize,
    /// Multi-read batching: most tokens per batched forward; longer reads run alone.
    #[arg(long, env = "GROUT_DECISION_BATCH_MAX_TOKENS", default_value_t = SchedulerConfig::default().batch_max_tokens)]
    batch_max_tokens: usize,
    /// Concurrent request preparations (tokenization).
    #[arg(long, env = "GROUT_DECISION_PREPARE_THREADS", default_value_t = ServerConfig::default().prepare_threads)]
    prepare_threads: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(run(args))
}

/// A timeout flag as a `Duration`: finite, > 0 and representable (`Duration::from_secs_f64` panics otherwise).
fn timeout_arg(flag: &str, secs: f64) -> Result<Duration> {
    anyhow::ensure!(secs.is_finite() && secs > 0.0, "{flag} must be a finite number of seconds > 0 (got {secs:?})");
    Duration::try_from_secs_f64(secs).map_err(|e| anyhow::anyhow!("{flag} {secs:?}: {e}"))
}

/// Resolves on SIGINT (Ctrl-C) or SIGTERM (systemd, Docker, Kubernetes stop).
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = term.recv() => {}
                }
            }
            Err(e) => {
                eprintln!("grout-decision: cannot listen for SIGTERM ({e}); Ctrl-C only");
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
    eprintln!("grout-decision: shutting down (finishing requests in flight)");
}

async fn run(args: Args) -> Result<()> {
    let request_timeout = timeout_arg("--request-timeout-s", args.request_timeout_s)?;
    let queue_timeout = timeout_arg("--queue-timeout-s", args.queue_timeout_s)?;
    anyhow::ensure!(args.max_seq >= 2, "--max-seq must be at least 2 (got {})", args.max_seq);
    let preparer = Arc::new(Preparer::load(&args.model).with_context(|| format!("loading {}", args.model.display()))?);
    // The engine arena is sized for max_seq: never larger than the longest read the checkpoint accepts (the same
    // bound server::start applies to max_read_tokens).
    let ckpt_max = preparer.settings.max_input_tokens.min(MAX_POSITIONS);
    let max_seq = args.max_seq.min(ckpt_max);
    if max_seq < args.max_seq {
        eprintln!("grout-decision: --max-seq {} clamped to the checkpoint maximum {ckpt_max}", args.max_seq);
    }
    let mut models = args.served_model_name.clone();
    if models.is_empty() {
        models.push(server::DEFAULT_MODEL_NAME.into());
        if let Some(name) = args.model.file_name().and_then(|s| s.to_str()) {
            models.push(name.into());
        }
    }
    let cfg = ServerConfig {
        limits: Limits {
            max_body_bytes: args.max_body_bytes,
            max_questions: args.max_questions,
            max_read_tokens: max_seq,
            max_request_tokens: args.max_request_tokens,
            max_request_attention: args.max_request_attention,
            request_timeout,
        },
        sched: SchedulerConfig {
            max_active_requests: args.max_active_requests,
            max_pending_reads: args.max_pending_reads,
            max_pending_tokens: args.max_pending_tokens,
            queue_timeout,
            batch_max_reads: args.batch_max_reads.max(1),
            batch_max_tokens: args.batch_max_tokens,
        },
        models,
        prepare_threads: args.prepare_threads,
    };
    eprintln!("grout-decision: {cfg:?}");
    let t0 = std::time::Instant::now();
    let state = if args.mock {
        let mut m = MockExecutor::new(max_seq);
        m.read_delay = Duration::from_millis(args.mock_read_ms);
        m.per_token = Duration::from_micros(args.mock_token_us);
        m.batching = args.mock_batching;
        eprintln!("grout-decision: MOCK executor (no model; scripted logits)");
        server::start(preparer, cfg, move || Ok(m))?
    } else {
        // ENGINE ADAPTER: the GPU engine, built and prewarmed on the worker thread.
        let mode = EngineExecConfig::parse_mode(&args.mode)?;
        let attn = grout::nemotron_decision::fmha_fp8::AttnPrecision::parse(&args.attn)?.for_mode(mode);
        let ecfg = EngineExecConfig {
            model: args.model.clone(),
            max_seq,
            mode,
            attn,
            prewarm_reads: EngineExecConfig::prewarm_reads(&preparer, max_seq, attn)?,
        };
        server::start(preparer, cfg, move || EngineExecutor::load(&ecfg))?
    };
    eprintln!("grout-decision: worker ready in {:.1}s; limits {:?}", t0.elapsed().as_secs_f64(), state.limits);
    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("failed to bind {addr}"))?;
    eprintln!("grout-decision: serving {} on http://{addr}/v1/decisions", state.models.primary());
    let sched = state.scheduler.clone();
    let served = axum::serve(listener, server::http::router(state)).with_graceful_shutdown(shutdown_signal()).await;
    // Stop the worker and wait for it: the read in flight ends and the engine (CUDA context) is dropped on its
    // thread before the process exits.
    tokio::task::spawn_blocking(move || sched.shutdown_and_join()).await?;
    eprintln!("grout-decision: stopped");
    served?;
    Ok(())
}
