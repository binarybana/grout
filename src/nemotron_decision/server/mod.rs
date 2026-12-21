//! `grout-decision`: the HTTP decision server (plans/done/PLAN_NEMOTRON_DECISION.md Phase 3; contract in `../API.md`).
//!
//! - [`api`]: envelopes (`/v1/decisions` hosted body, `/v1/systemone` vLLM native adapter), limits, usage,
//!   answers, error bodies.
//! - [`scheduler`]: bounded admission, read-granularity round-robin FIFO, one worker thread running a
//!   [`scheduler::ReadExecutor`], deadlines, cancellation.
//! - [`http`]: axum routes.
//! - [`mock`]: a CPU executor for tests and `--mock`.
//! - [`engine_exec`]: the GPU engine as a [`scheduler::ReadExecutor`].

pub mod api;
pub mod engine_exec;
pub mod http;
pub mod mock;
pub mod scheduler;

pub use api::{ApiError, Limits, ModelNames, Schema};
pub use scheduler::{CancelToken, ReadExecutor, Scheduler, SchedulerConfig};

use crate::nemotron_decision::prompt::Preparer;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

/// Everything configurable about the server except the executor.
#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub limits: Limits,
    pub sched: SchedulerConfig,
    /// Served model names; the first is reported in responses.
    pub models: Vec<String>,
    /// Concurrent request preparations (tokenization threads).
    pub prepare_threads: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            limits: Limits::default(),
            sched: SchedulerConfig::default(),
            models: vec![DEFAULT_MODEL_NAME.into()],
            prepare_threads: 2,
        }
    }
}

pub const DEFAULT_MODEL_NAME: &str = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4";

/// Starts the worker (builds the executor on its thread and prewarms it) and returns the router state. The
/// per-read token limit is clamped to the executor's `max_seq` and the checkpoint's `max_input_tokens`.
pub fn start<E, F>(preparer: Arc<Preparer>, mut cfg: ServerConfig, make: F) -> anyhow::Result<Arc<http::AppState>>
where
    E: ReadExecutor,
    F: FnOnce() -> anyhow::Result<E> + Send + 'static,
{
    anyhow::ensure!(!cfg.models.is_empty(), "at least one served model name is needed");
    let (scheduler, max_seq) = Scheduler::start(cfg.sched.clone(), make)?;
    let ckpt_max = preparer.settings.max_input_tokens.min(crate::nemotron_decision::prompt::MAX_POSITIONS);
    cfg.limits.max_read_tokens = cfg.limits.max_read_tokens.min(max_seq).min(ckpt_max);
    cfg.limits.max_questions = cfg.limits.max_questions.min(preparer.settings.max_questions);
    Ok(Arc::new(http::AppState {
        preparer,
        scheduler,
        limits: cfg.limits,
        models: ModelNames(cfg.models),
        prepare_slots: Arc::new(tokio::sync::Semaphore::new(cfg.prepare_threads.max(1))),
        next_id: AtomicU64::new(1),
    }))
}
