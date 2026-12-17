//! One GPU worker thread, one forward at a time (one read, or a multi-read batch of short reads), read-granularity
//! round-robin over admitted requests.
//!
//! Lifecycle of a request (see `API.md` "Scheduling"):
//! 1. [`Scheduler::reserve`] takes an *active request* slot before any parsing or preparation work, or fails with
//!    [`SchedError::QueueFull`] (429). The [`Slot`] releases itself on drop, so every exit path (bad request,
//!    client disconnect while preparing, error, success) gives the slot back.
//! 2. [`Slot::submit`] charges the prepared reads against the pending-read and pending-token budgets (again 429
//!    when full) and appends the request to the tail of the runnable FIFO.
//! 3. The worker pops the head, checks cancellation and the queue / request deadlines, runs *one* read through the
//!    [`ReadExecutor`], frees that read's buffers, and requeues the request at the tail if reads remain. So a request
//!    with many questions cannot starve a short one: they alternate read by read. With an executor that batches
//!    ([`ReadExecutor::supports_batching`], `batch_max_reads` > 1), a short head read is joined by the next reads of
//!    further queued requests (then of the same requests) up to `batch_max_reads` / `batch_max_tokens`, run as one
//!    forward, and every batched request goes back to the tail as after a single read (`run_batched`).
//! 4. On completion, cancellation, deadline or error the entry (slot + remaining charge) is dropped outside the
//!    queue lock and the result is sent on a oneshot channel. The handler's [`CancelOnDrop`] guard cancels the
//!    request when the HTTP future is dropped (client disconnect).

use crate::nemotron_decision::prompt::PreparedRead;
use anyhow::Result;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

/// Runs prepared reads on the GPU (or a mock). Built on and owned by the single worker thread (need not be `Send`).
pub trait ReadExecutor: 'static {
    /// Longest read in tokens that [`ReadExecutor::run_read`] accepts (the engine's `--max-seq`).
    fn max_seq(&self) -> usize;

    /// Called once on the worker thread before the listener opens: JIT compile / allocate / run a dummy read so
    /// the first request does not pay for it.
    fn prewarm(&mut self) -> Result<()> {
        Ok(())
    }

    /// One read (accuracy layout: positions `0..T`, fully bidirectional; `read.mask` is `None`). Returns the
    /// untempered option logits of each question of the read, in `read.questions` order, one logit per label id.
    ///
    /// Check `cancel.is_cancelled()` at safe points (between layers for long reads, after a per-layer CUDA event
    /// sync; see `engine::SYNC_LAYERS_FROM`) and return an error once it is true; the scheduler classifies the error
    /// from the token's state, so any error type works.
    fn run_read(&mut self, read: &PreparedRead, cancel: &CancelToken) -> Result<Vec<Vec<f32>>>;

    /// Whether [`ReadExecutor::run_batch`] is implemented (the scheduler only batches then).
    fn supports_batching(&self) -> bool {
        false
    }

    /// Several independent reads (from one or more requests) in one forward. Returns per read what
    /// [`ReadExecutor::run_read`] returns for it, in `reads` order. `cancel` turns true only when *every* read of the
    /// batch is cancelled (the scheduler then drops the result). Only called with reads that are each at most
    /// [`SchedulerConfig::batch_max_tokens`] long and together no longer than that.
    fn run_batch(&mut self, reads: &[&PreparedRead], cancel: &dyn Fn() -> bool) -> Result<Vec<Vec<Vec<f32>>>> {
        let _ = (reads, cancel);
        anyhow::bail!("this executor does not batch reads")
    }

    /// Tokens a read of `len` tokens occupies in a batch (the engine aligns reads to its attention tile); counted
    /// against [`SchedulerConfig::batch_max_tokens`].
    fn batch_tokens(&self, len: usize) -> usize {
        len
    }

    /// Short description for `/health` (e.g. the engine's arithmetic mode).
    fn describe(&self) -> String {
        String::new()
    }
}

/// Why a [`CancelToken`] fired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelReason {
    /// The client went away (the HTTP future was dropped) or the server is shutting down.
    Cancelled,
    /// The request deadline passed.
    Deadline,
    /// The request was still waiting for its first read at the queue deadline.
    QueueTimeout,
}

// The token's whole state is one `AtomicU8`: a "first read started" bit plus the request's outcome. Every
// transition is a single compare-and-swap, so the handler (queue timeout, request deadline, disconnect) and the
// worker (start, completion) can never both win: whoever settles the outcome first decides what the client sees
// and what the totals count.
const STARTED: u8 = 0x80;
const OUTCOME: u8 = 0x7f;
const O_NONE: u8 = 0;
const O_DONE: u8 = 1;
const O_CANCELLED: u8 = 2;
const O_QUEUE: u8 = 3;
const O_DEADLINE: u8 = 4;

/// Shared cancellation state plus the request deadline. Cheap to check (one atomic load + one clock read).
///
/// State machine (one atomic byte): `pending -> started` ([`CancelToken::try_start`], worker, first read only);
/// outcome `none -> done` ([`CancelToken::complete`], worker, after the last read), `none -> cancelled`
/// ([`CancelToken::cancel`], disconnect / shutdown), `none -> queue timeout` ([`CancelToken::cancel_queued`],
/// only while not started), `none -> deadline` ([`CancelToken::expire`], handler at the request deadline). Outcomes
/// are final.
#[derive(Clone, Debug)]
pub struct CancelToken {
    state: Arc<AtomicU8>,
    deadline: Option<Instant>,
}

impl CancelToken {
    pub fn new(deadline: Option<Instant>) -> Self {
        Self { state: Arc::new(AtomicU8::new(O_NONE)), deadline }
    }

    /// Applies `f` to the state atomically; returns `Ok(new)` or `Err(current)` when `f` refuses.
    fn update(&self, f: impl Fn(u8) -> Option<u8>) -> Result<u8, u8> {
        self.state.try_update(Ordering::AcqRel, Ordering::Acquire, &f).map(|old| f(old).unwrap_or(old))
    }

    fn settle(&self, outcome: u8) -> Result<u8, u8> {
        self.update(|s| (s & OUTCOME == O_NONE).then_some(s | outcome))
    }

    /// Client gone / shutdown. No effect once the outcome is settled.
    pub fn cancel(&self) {
        let _ = self.settle(O_CANCELLED);
    }

    /// Queue timeout from the handler: settles the request as a queue timeout if its first read has not started.
    /// Returns whether the request is (now or already) a queue timeout; `false` means the worker started it first
    /// and the handler keeps waiting for the reply.
    pub fn cancel_queued(&self) -> bool {
        match self.update(|s| (s == O_NONE).then_some(O_QUEUE)) {
            Ok(_) => true,
            Err(s) => s & OUTCOME == O_QUEUE,
        }
    }

    /// Request deadline from the handler: settles the request as timed out unless the worker already completed
    /// it. Returns `false` only when the request completed first (its reply is on the way).
    pub fn expire(&self) -> bool {
        match self.settle(O_DEADLINE) {
            Ok(_) => true,
            Err(s) => s & OUTCOME != O_DONE,
        }
    }

    /// Worker, before the first read: marks the request started unless an outcome is already settled (then the
    /// reason is returned and the read must not run).
    pub fn try_start(&self) -> Result<(), CancelReason> {
        match self.update(|s| (s & OUTCOME == O_NONE).then_some(s | STARTED)) {
            Ok(_) => Ok(()),
            Err(_) => Err(self.reason().unwrap_or(CancelReason::Cancelled)),
        }
    }

    /// Worker, after the last read succeeded: settles the request as done, or returns the reason it was settled
    /// otherwise meanwhile (the handler has answered / will answer with that reason).
    pub fn complete(&self) -> Result<(), CancelReason> {
        match self.settle(O_DONE) {
            Ok(_) => Ok(()),
            Err(_) => Err(self.reason().unwrap_or(CancelReason::Cancelled)),
        }
    }

    /// Why the request should stop, if it should: its settled outcome, else a passed deadline (checked on the
    /// clock, so long reads stop at the deadline even before the handler's timer fires).
    pub fn reason(&self) -> Option<CancelReason> {
        match self.state.load(Ordering::Acquire) & OUTCOME {
            O_QUEUE => Some(CancelReason::QueueTimeout),
            O_DEADLINE => Some(CancelReason::Deadline),
            O_CANCELLED => Some(CancelReason::Cancelled),
            O_DONE => None,
            _ if self.deadline.is_some_and(|d| Instant::now() >= d) => Some(CancelReason::Deadline),
            _ => None,
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.reason().is_some()
    }

    pub fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    pub fn started(&self) -> bool {
        self.state.load(Ordering::Acquire) & STARTED != 0
    }
}

/// Cancels the token when dropped unless [`CancelOnDrop::disarm`]ed: hold it in the HTTP handler future so a
/// client disconnect (axum drops the future) cancels the request's remaining reads.
pub struct CancelOnDrop(Option<CancelToken>);

impl CancelOnDrop {
    pub fn new(t: CancelToken) -> Self {
        Self(Some(t))
    }
    pub fn disarm(mut self) {
        self.0 = None;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(t) = self.0.take() {
            t.cancel();
        }
    }
}

/// Default multi-read batch limits (see `API.md` "Scheduling" and `TODO.md` for the measurements).
pub const DEFAULT_BATCH_MAX_READS: usize = 32;
pub const DEFAULT_BATCH_MAX_TOKENS: usize = 4096;

/// Queue limits (frozen defaults in `API.md`).
#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    /// Requests admitted at once: preparing, queued or running.
    pub max_active_requests: usize,
    /// Prepared reads waiting or running, over all requests.
    pub max_pending_reads: usize,
    /// Prepared tokens (ids) held by queued requests, over all requests.
    pub max_pending_tokens: usize,
    /// Longest wait from submission to the start of the request's first read.
    pub queue_timeout: Duration,
    /// Multi-read batching: at most this many reads per forward (1 = off). Only with an executor that
    /// [`ReadExecutor::supports_batching`].
    pub batch_max_reads: usize,
    /// Multi-read batching: at most this many tokens per batched forward; longer reads always run alone.
    pub batch_max_tokens: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_active_requests: 64,
            max_pending_reads: 4096,
            max_pending_tokens: 4 << 20,
            queue_timeout: Duration::from_secs(60),
            batch_max_reads: DEFAULT_BATCH_MAX_READS,
            batch_max_tokens: DEFAULT_BATCH_MAX_TOKENS,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum SchedError {
    /// Admission refused (HTTP 429).
    QueueFull(String),
    /// The first read did not start within the queue timeout (HTTP 503).
    QueueTimeout,
    /// The request deadline passed (HTTP 504).
    RequestTimeout,
    /// Cancelled (client gone or shutdown); nobody reads the reply for a disconnect.
    Cancelled,
    /// Worker not running (HTTP 503).
    Unavailable(String),
    /// The executor failed (HTTP 500).
    Engine(String),
}

/// A finished request: option logits per read, per question; timings.
#[derive(Debug)]
pub struct Completed {
    pub logits: Vec<Vec<Vec<f32>>>,
    /// Submission to the start of the first read.
    pub first_wait: Duration,
    /// Time runnable but not running (submission to finish minus service).
    pub wait: Duration,
    /// Time inside `run_read`.
    pub service: Duration,
}

#[derive(Default, Debug, Clone, Copy, serde::Serialize)]
pub struct Counters {
    /// Slots held (preparing + queued + running).
    pub active_requests: usize,
    /// Requests in the runnable FIFO or running.
    pub queued_requests: usize,
    pub pending_reads: usize,
    pub pending_tokens: usize,
}

#[derive(Default, Debug, Clone, Copy, serde::Serialize)]
pub struct Totals {
    pub completed: u64,
    pub rejected_full: u64,
    pub queue_timeouts: u64,
    pub request_timeouts: u64,
    pub cancelled: u64,
    pub engine_errors: u64,
    pub reads: u64,
    pub read_tokens: u64,
    /// Forwards that ran more than one read (multi-read batching), and the reads they ran.
    pub batches: u64,
    pub batched_reads: u64,
    /// Batches that failed and were re-run read by read.
    pub batch_fallbacks: u64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Stats {
    pub counters: Counters,
    pub totals: Totals,
    pub worker_alive: bool,
    pub worker_error: Option<String>,
    /// The executor's [`ReadExecutor::describe`] (e.g. `engine native`).
    pub executor: String,
}

struct Entry {
    id: u64,
    reads: Vec<Option<PreparedRead>>,
    next: usize,
    logits: Vec<Vec<Vec<f32>>>,
    cancel: CancelToken,
    reply: Option<oneshot::Sender<Result<Completed, SchedError>>>,
    submitted: Instant,
    queue_deadline: Instant,
    first_start: Option<Instant>,
    service: Duration,
    charge: Charge,
    _slot: Slot,
}

struct Queue {
    runnable: VecDeque<Entry>,
    shutdown: bool,
}

struct Shared {
    cfg: SchedulerConfig,
    counters: Mutex<Counters>,
    totals: Mutex<Totals>,
    queue: Mutex<Queue>,
    cv: Condvar,
    alive: AtomicBool,
    /// Set when the worker thread died from a panic (shown in `/health` and 503 bodies).
    worker_error: Mutex<Option<String>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    next_id: AtomicU64,
    executor: Mutex<String>,
}

impl Shared {
    fn counters(&self) -> std::sync::MutexGuard<'_, Counters> {
        self.counters.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn totals(&self) -> std::sync::MutexGuard<'_, Totals> {
        self.totals.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn queue(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn unavailable(&self) -> Option<SchedError> {
        if self.alive.load(Ordering::Acquire) {
            return None;
        }
        let e = self.worker_error.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some(SchedError::Unavailable(e.unwrap_or_else(|| "the decision worker is not running".into())))
    }
}

/// An admitted request's place in the active-request budget; released on drop.
pub struct Slot {
    shared: Arc<Shared>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.shared.counters().active_requests -= 1;
    }
}

/// Pending reads / tokens charged for a queued request; the part not yet run is released on drop.
struct Charge {
    shared: Arc<Shared>,
    reads: usize,
    tokens: usize,
}

impl Charge {
    fn release_read(&mut self, tokens: usize) {
        let mut c = self.shared.counters();
        c.pending_reads -= 1;
        c.pending_tokens -= tokens;
        self.reads -= 1;
        self.tokens -= tokens;
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        let mut c = self.shared.counters();
        c.pending_reads -= self.reads;
        c.pending_tokens -= self.tokens;
        c.queued_requests -= 1;
    }
}

impl Slot {
    /// Queue the prepared reads (in request order). The returned receiver yields the logits or the error.
    pub fn submit(
        self,
        reads: Vec<PreparedRead>,
        cancel: CancelToken,
    ) -> Result<oneshot::Receiver<Result<Completed, SchedError>>, SchedError> {
        let shared = self.shared.clone();
        if let Some(e) = shared.unavailable() {
            return Err(e);
        }
        let n = reads.len();
        let tokens: usize = reads.iter().map(|r| r.ids.len()).sum();
        {
            let mut c = shared.counters();
            let cfg = &shared.cfg;
            if c.pending_reads + n > cfg.max_pending_reads || c.pending_tokens + tokens > cfg.max_pending_tokens {
                drop(c);
                shared.totals().rejected_full += 1;
                return Err(SchedError::QueueFull(format!(
                    "the decision queue is full ({n} reads / {tokens} tokens do not fit max_pending_reads={} / \
                     max_pending_tokens={}); retry later",
                    cfg.max_pending_reads, cfg.max_pending_tokens
                )));
            }
            c.pending_reads += n;
            c.pending_tokens += tokens;
            c.queued_requests += 1;
        }
        let charge = Charge { shared: shared.clone(), reads: n, tokens };
        let (tx, rx) = oneshot::channel();
        let now = Instant::now();
        let entry = Entry {
            id: shared.next_id.fetch_add(1, Ordering::Relaxed),
            logits: Vec::with_capacity(n),
            reads: reads.into_iter().map(Some).collect(),
            next: 0,
            cancel,
            reply: Some(tx),
            submitted: now,
            queue_deadline: now + shared.cfg.queue_timeout,
            first_start: None,
            service: Duration::ZERO,
            charge,
            _slot: self,
        };
        let mut q = shared.queue();
        if q.shutdown {
            drop(q);
            drop(entry);
            return Err(SchedError::Unavailable("the server is shutting down".into()));
        }
        q.runnable.push_back(entry);
        drop(q);
        shared.cv.notify_one();
        Ok(rx)
    }
}

/// Handle to the worker; cheap to clone.
#[derive(Clone)]
pub struct Scheduler {
    shared: Arc<Shared>,
}

impl Scheduler {
    /// Starts the worker thread: builds the executor with `make` on that thread (CUDA context affinity), runs its
    /// prewarm, and returns once both succeeded (so the caller opens the listener only afterwards).
    pub fn start<E, F>(cfg: SchedulerConfig, make: F) -> Result<(Self, usize)>
    where
        E: ReadExecutor,
        F: FnOnce() -> Result<E> + Send + 'static,
    {
        let shared = Arc::new(Shared {
            cfg,
            counters: Mutex::new(Counters::default()),
            totals: Mutex::new(Totals::default()),
            queue: Mutex::new(Queue { runnable: VecDeque::new(), shutdown: false }),
            cv: Condvar::new(),
            alive: AtomicBool::new(false),
            worker_error: Mutex::new(None),
            worker: Mutex::new(None),
            next_id: AtomicU64::new(1),
            executor: Mutex::new(String::new()),
        });
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<usize>>();
        let sh = shared.clone();
        let handle = std::thread::Builder::new()
            .name("decision-worker".into())
            .spawn(move || {
                let mut exec = match make().and_then(|mut e| e.prewarm().map(|_| e)) {
                    Ok(e) => e,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                // From here on the guard marks the worker dead however the thread ends (return or unwind), so
                // `/health` turns 503 and new / queued requests fail fast instead of waiting for their deadline.
                *sh.executor.lock().unwrap_or_else(|e| e.into_inner()) = exec.describe();
                let _alive = AliveGuard::new(sh.clone());
                let _ = ready_tx.send(Ok(exec.max_seq()));
                if let Err(panic) = catch_unwind(AssertUnwindSafe(|| worker_loop(&sh, &mut exec))) {
                    let msg = format!("the decision worker panicked: {}", panic_message(panic.as_ref()));
                    eprintln!("grout-decision: {msg}");
                    *sh.worker_error.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg);
                    // Dropping the payload may itself panic; leak it instead (the thread is ending anyway).
                    std::mem::forget(panic);
                }
                // `exec` (CUDA context, device memory) drops here, on its own thread, before `join` returns.
            })?;
        *shared.worker.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
        let max_seq = ready_rx.recv().map_err(|_| anyhow::anyhow!("decision worker exited during startup"))??;
        Ok((Self { shared }, max_seq))
    }

    /// Takes an active-request slot (429 when all are taken, 503 when the worker is down).
    pub fn reserve(&self) -> Result<Slot, SchedError> {
        if let Some(e) = self.shared.unavailable() {
            return Err(e);
        }
        let mut c = self.shared.counters();
        if c.active_requests >= self.shared.cfg.max_active_requests {
            drop(c);
            self.shared.totals().rejected_full += 1;
            return Err(SchedError::QueueFull(format!(
                "too many requests in flight (max_active_requests={}); retry later",
                self.shared.cfg.max_active_requests
            )));
        }
        c.active_requests += 1;
        Ok(Slot { shared: self.shared.clone() })
    }

    pub fn stats(&self) -> Stats {
        Stats {
            counters: *self.shared.counters(),
            totals: *self.shared.totals(),
            worker_alive: self.shared.alive.load(Ordering::Acquire),
            worker_error: self.shared.worker_error.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            executor: self.shared.executor.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.shared.cfg
    }

    /// Stops the worker after the read in flight; queued requests fail with `Unavailable`. Does not wait; see
    /// [`Scheduler::shutdown_and_join`].
    pub fn shutdown(&self) {
        drain_queue(&self.shared, "the server is shutting down");
    }

    /// [`Scheduler::shutdown`], then waits for the worker thread to end: the read in flight finishes (or stops at
    /// its next cancel check) and the executor (CUDA context, device memory) is dropped on the worker thread. Call
    /// before the process exits so no kernel is still running during CUDA teardown. Blocking; idempotent.
    pub fn shutdown_and_join(&self) {
        self.shutdown();
        let handle = self.shared.worker.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(h) = handle {
            let _ = h.join();
        }
    }
}

/// Marks the queue shut down and fails every queued request with `Unavailable(msg)`.
fn drain_queue(shared: &Shared, msg: &str) {
    let drained: Vec<Entry> = {
        let mut q = shared.queue();
        q.shutdown = true;
        q.runnable.drain(..).collect()
    };
    shared.cv.notify_all();
    for e in drained {
        finish(shared, e, Err(SchedError::Unavailable(msg.into())));
    }
}

/// Owned by the worker thread while it serves: on drop (normal exit or unwind) marks the worker dead, records a
/// panic in `worker_error`, and fails whatever is still queued.
struct AliveGuard(Arc<Shared>);

impl AliveGuard {
    fn new(shared: Arc<Shared>) -> Self {
        shared.alive.store(true, Ordering::Release);
        Self(shared)
    }
}

impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.alive.store(false, Ordering::Release);
        if std::thread::panicking() {
            let mut err = self.0.worker_error.lock().unwrap_or_else(|e| e.into_inner());
            err.get_or_insert_with(|| "the decision worker panicked".into());
        }
        let msg = self.0.worker_error.lock().unwrap_or_else(|e| e.into_inner()).clone();
        drain_queue(&self.0, msg.as_deref().unwrap_or("the decision worker stopped"));
    }
}

fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "panic".into())
}

fn finish(shared: &Shared, mut e: Entry, result: Result<(), SchedError>) {
    {
        let mut t = shared.totals();
        match &result {
            Ok(()) => t.completed += 1,
            Err(SchedError::QueueTimeout) => t.queue_timeouts += 1,
            Err(SchedError::RequestTimeout) => t.request_timeouts += 1,
            Err(SchedError::Cancelled) => t.cancelled += 1,
            Err(SchedError::Engine(_)) => t.engine_errors += 1,
            Err(_) => {}
        }
    }
    let reply = e.reply.take();
    let msg = result.map(|()| {
        let total = e.submitted.elapsed();
        Completed {
            logits: std::mem::take(&mut e.logits),
            first_wait: e.first_start.map_or(total, |s| s - e.submitted),
            wait: total.saturating_sub(e.service),
            service: e.service,
        }
    });
    // Release the slot, the remaining charge and the prepared reads before replying, so a client that sees the
    // response also sees the capacity back.
    drop(e);
    if let Some(tx) = reply {
        let _ = tx.send(msg);
    }
}

fn cancel_error(r: CancelReason) -> SchedError {
    match r {
        CancelReason::Cancelled => SchedError::Cancelled,
        CancelReason::Deadline => SchedError::RequestTimeout,
        CancelReason::QueueTimeout => SchedError::QueueTimeout,
    }
}

fn check_logits(read: &PreparedRead, logits: &[Vec<f32>]) -> Result<(), String> {
    if logits.len() != read.questions.len() {
        return Err(format!("executor returned {} logit rows for {} questions", logits.len(), read.questions.len()));
    }
    for (q, l) in read.questions.iter().zip(logits) {
        if l.len() != q.label_ids.len() {
            return Err(format!("executor returned {} logits for {} options of {}", l.len(), q.label_ids.len(), q.name));
        }
        if l.iter().any(|x| !x.is_finite()) {
            return Err(format!("non-finite option logits for {}", q.name));
        }
    }
    Ok(())
}

fn worker_loop<E: ReadExecutor>(shared: &Arc<Shared>, exec: &mut E) {
    let batching = exec.supports_batching() && shared.cfg.batch_max_reads > 1;
    // A batch is one forward: never longer than the engine's arena.
    let budget = shared.cfg.batch_max_tokens.min(exec.max_seq());
    loop {
        let e = {
            let mut q = shared.queue();
            loop {
                if q.shutdown {
                    return;
                }
                if let Some(e) = q.runnable.pop_front() {
                    break e;
                }
                q = shared.cv.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(e) = admit(shared, e, Instant::now()) else { continue };
        if batching && exec.batch_tokens(next_len(&e)) <= budget {
            run_batched(shared, exec, e, budget);
        } else {
            run_single(shared, exec, e);
        }
    }
}

fn next_len(e: &Entry) -> usize {
    e.reads[e.next].as_ref().map_or(usize::MAX, |r| r.ids.len())
}

/// Before a read of `e` runs (at `now`): the queue timeout and the start CAS for its first read, then its
/// cancellation / deadline. Returns the entry if the read may run; otherwise the request is finished here.
fn admit(shared: &Shared, mut e: Entry, now: Instant) -> Option<Entry> {
    if e.first_start.is_none() {
        if now > e.queue_deadline {
            e.cancel.cancel_queued();
        }
        // One CAS against the handler's queue timeout / deadline / disconnect: either the read starts and the
        // handler can no longer answer 503 queue_timeout, or the outcome is settled and the read never runs.
        if let Err(r) = e.cancel.try_start() {
            finish(shared, e, Err(cancel_error(r)));
            return None;
        }
        e.first_start = Some(now);
    }
    if let Some(r) = e.cancel.reason() {
        finish(shared, e, Err(cancel_error(r)));
        return None;
    }
    Some(e)
}

/// Runs the next read of `e` alone.
fn run_single<E: ReadExecutor>(shared: &Shared, exec: &mut E, mut e: Entry) {
    let start = Instant::now();
    let read = e.reads[e.next].take().expect("read already run");
    let result = catch_unwind(AssertUnwindSafe(|| exec.run_read(&read, &e.cancel)));
    e.service += start.elapsed();
    let checked = match result {
        Ok(Ok(logits)) => check_logits(&read, &logits).map(|()| logits),
        Ok(Err(err)) => Err(format!("{err:#}")),
        Err(panic) => Err(format!("executor panicked: {}", panic_message(panic.as_ref()))),
    };
    let tokens = read.ids.len();
    drop(read);
    account_read(shared, &mut e, tokens);
    match checked {
        Ok(logits) => after_reads(shared, e, vec![logits]),
        Err(msg) => fail(shared, e, msg),
    }
}

/// Frees one run read's pending charge and counts it.
fn account_read(shared: &Shared, e: &mut Entry, tokens: usize) {
    e.charge.release_read(tokens);
    let mut t = shared.totals();
    t.reads += 1;
    t.read_tokens += tokens as u64;
}

/// The read(s) of `e` that just ran succeeded: store their logits, then complete the request or send it back to
/// the tail of the runnable queue (round-robin).
fn after_reads(shared: &Shared, mut e: Entry, logits: Vec<Vec<Vec<f32>>>) {
    e.next += logits.len();
    e.logits.extend(logits);
    if e.next == e.reads.len() {
        // Settle "done" atomically: if the handler answered a timeout / the client left meanwhile, the totals
        // count that instead of a completion nobody received.
        let result = e.cancel.complete().map_err(cancel_error);
        finish(shared, e, result);
    } else {
        let mut q = shared.queue();
        if q.shutdown {
            drop(q);
            finish(shared, e, Err(SchedError::Unavailable("the server is shutting down".into())));
        } else {
            q.runnable.push_back(e);
        }
    }
}

fn fail(shared: &Shared, e: Entry, msg: String) {
    let err = match e.cancel.reason() {
        Some(r) => cancel_error(r),
        None => {
            eprintln!("grout-decision: request {} read {} failed: {msg}", e.id, e.next);
            SchedError::Engine(msg)
        }
    };
    finish(shared, e, Err(err));
}

/// Multi-read batching. `head` (admitted, next read <= `batch_max_tokens`) is joined by the next read of further
/// runnable requests, in queue order, while the batch stays within `batch_max_reads` reads and
/// `batch_max_tokens` tokens (a request whose next read does not fit keeps its place). If room is left, the
/// batched requests add their following reads, one per request per pass, so a lone request with many short reads
/// also fills a batch. All of them then go back to the tail in batch order, exactly as after a single read; each
/// request's cancellation, deadlines and accounting stay per request (`service` is the batch time shared by
/// tokens). A batch that fails is re-run read by read, so one bad read only fails its own request.
fn run_batched<E: ReadExecutor>(shared: &Shared, exec: &mut E, head: Entry, max_tokens: usize) {
    let max_reads = shared.cfg.batch_max_reads;
    let cost = |len: usize| exec.batch_tokens(len);
    let mut tokens = cost(next_len(&head));
    let mut entries = vec![head];
    // Next read of further queued requests.
    while entries.len() < max_reads && tokens < max_tokens {
        let cand = {
            let mut q = shared.queue();
            let room = max_tokens - tokens;
            match q.runnable.iter().position(|c| cost(next_len(c)) <= room) {
                Some(i) => q.runnable.remove(i),
                None => None,
            }
        };
        let Some(c) = cand else { break };
        let n = cost(next_len(&c));
        if let Some(c) = admit(shared, c, Instant::now()) {
            tokens += n;
            entries.push(c);
        }
    }
    // Further reads of the batched requests, round-robin. `take[i]` = reads of entry i in this batch.
    let mut take = vec![1usize; entries.len()];
    let mut count = entries.len();
    let mut grew = true;
    while grew && count < max_reads {
        grew = false;
        for (i, e) in entries.iter().enumerate() {
            if count == max_reads {
                break;
            }
            let k = e.next + take[i];
            if k < e.reads.len() {
                let n = e.reads[k].as_ref().map_or(usize::MAX, |r| cost(r.ids.len()));
                if n <= max_tokens - tokens {
                    tokens += n;
                    take[i] += 1;
                    count += 1;
                    grew = true;
                }
            }
        }
    }
    if count == 1 {
        let e = entries.pop().unwrap();
        return run_single(shared, exec, e);
    }

    let reads: Vec<Vec<PreparedRead>> = entries
        .iter_mut()
        .zip(&take)
        .map(|(e, &k)| (e.next..e.next + k).map(|j| e.reads[j].take().expect("read already run")).collect())
        .collect();
    let flat: Vec<&PreparedRead> = reads.iter().flatten().collect();
    let tokens_of: Vec<usize> = reads.iter().map(|rs| rs.iter().map(|r| r.ids.len()).sum()).collect();
    let start = Instant::now();
    let all_cancelled = || entries.iter().all(|e| e.cancel.is_cancelled());
    let result = catch_unwind(AssertUnwindSafe(|| exec.run_batch(&flat, &all_cancelled)));
    let elapsed = start.elapsed();
    let outs = match result {
        Ok(Ok(outs)) if outs.len() == flat.len() => Ok(outs),
        Ok(Ok(outs)) => Err(format!("executor returned {} results for a batch of {} reads", outs.len(), flat.len())),
        Ok(Err(err)) => Err(format!("{err:#}")),
        Err(panic) => Err(format!("executor panicked: {}", panic_message(panic.as_ref()))),
    };
    drop(flat);
    let outs = match outs {
        Ok(o) => o,
        Err(msg) => {
            // Re-run read by read (cancelled requests stop at `admit`): only the failing read's request fails.
            let ids: Vec<u64> = entries.iter().map(|e| e.id).collect();
            if !all_cancelled() {
                eprintln!("grout-decision: batch of {count} reads (requests {ids:?}) failed: {msg}; re-running one by one");
            }
            shared.totals().batch_fallbacks += 1;
            for (mut e, rs) in entries.into_iter().zip(reads) {
                for (j, r) in rs.into_iter().enumerate() {
                    e.reads[e.next + j] = Some(r);
                }
                if let Some(e) = admit(shared, e, Instant::now()) {
                    run_single(shared, exec, e);
                }
            }
            return;
        }
    };
    {
        let mut t = shared.totals();
        t.batches += 1;
        t.batched_reads += count as u64;
    }
    let total_tokens: usize = tokens_of.iter().sum();
    let mut outs = outs.into_iter();
    for ((mut e, rs), tk) in entries.into_iter().zip(reads).zip(tokens_of) {
        e.service += elapsed.mul_f64(tk as f64 / total_tokens.max(1) as f64);
        let mut logits = Vec::with_capacity(rs.len());
        let mut err = None;
        for r in &rs {
            let l = outs.next().expect("one result per read");
            match check_logits(r, &l) {
                Ok(()) => logits.push(l),
                Err(m) => err = err.or(Some(m)),
            }
        }
        for r in rs {
            account_read(shared, &mut e, r.ids.len());
        }
        match err {
            None => after_reads(shared, e, logits),
            Some(msg) => fail(shared, e, msg),
        }
    }
}
