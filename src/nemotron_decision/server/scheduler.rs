//! One GPU worker thread, one read at a time, read-granularity round-robin over admitted requests.
//!
//! Lifecycle of a request (see `API.md` "Scheduling"):
//! 1. [`Scheduler::reserve`] takes an *active request* slot before any parsing or preparation work, or fails with
//!    [`SchedError::QueueFull`] (429). The [`Slot`] releases itself on drop, so every exit path (bad request,
//!    client disconnect while preparing, error, success) gives the slot back.
//! 2. [`Slot::submit`] charges the prepared reads against the pending-read and pending-token budgets (again 429
//!    when full) and appends the request to the tail of the runnable FIFO.
//! 3. The worker pops the head, checks cancellation and the queue / request deadlines, runs *one* read through the
//!    [`ReadExecutor`], frees that read's buffers, and requeues the request at the tail if reads remain. So a request
//!    with many questions cannot starve a short one: they alternate read by read.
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

const R_NONE: u8 = 0;
const R_CANCELLED: u8 = 1;
const R_QUEUE: u8 = 2;

/// Shared cancellation state plus the request deadline. Cheap to check (one atomic load + one clock read). Also
/// carries the "first read started" flag the handler needs to tell a queue timeout from a running request.
#[derive(Clone, Debug)]
pub struct CancelToken {
    reason: Arc<AtomicU8>,
    started: Arc<AtomicBool>,
    deadline: Option<Instant>,
}

impl CancelToken {
    pub fn new(deadline: Option<Instant>) -> Self {
        Self { reason: Arc::new(AtomicU8::new(R_NONE)), started: Arc::new(AtomicBool::new(false)), deadline }
    }

    /// Client gone / shutdown.
    pub fn cancel(&self) {
        let _ = self.reason.compare_exchange(R_NONE, R_CANCELLED, Ordering::AcqRel, Ordering::Acquire);
    }

    /// Queue timeout from the handler: cancels the request if its first read has not started. Returns whether it
    /// did. (A worker that starts the read at the same instant sees the reason at its next check and ends the
    /// request as a queue timeout too, so both sides agree.)
    pub fn cancel_queued(&self) -> bool {
        if self.started.load(Ordering::SeqCst) {
            return false;
        }
        self.reason.compare_exchange(R_NONE, R_QUEUE, Ordering::SeqCst, Ordering::SeqCst).is_ok()
            || self.reason.load(Ordering::SeqCst) == R_QUEUE
    }

    pub fn reason(&self) -> Option<CancelReason> {
        // A passed deadline wins over a disconnect (the handler drops its guard when it answers 504).
        match self.reason.load(Ordering::Acquire) {
            R_QUEUE => Some(CancelReason::QueueTimeout),
            _ if self.deadline.is_some_and(|d| Instant::now() >= d) => Some(CancelReason::Deadline),
            R_CANCELLED => Some(CancelReason::Cancelled),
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
        self.started.load(Ordering::Acquire)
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
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_active_requests: 64,
            max_pending_reads: 4096,
            max_pending_tokens: 4 << 20,
            queue_timeout: Duration::from_secs(60),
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
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Stats {
    pub counters: Counters,
    pub totals: Totals,
    pub worker_alive: bool,
    pub worker_error: Option<String>,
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
    worker_error: Mutex<Option<String>>,
    next_id: AtomicU64,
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
            next_id: AtomicU64::new(1),
        });
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<usize>>();
        let sh = shared.clone();
        std::thread::Builder::new()
            .name("decision-worker".into())
            .spawn(move || {
                let mut exec = match make().and_then(|mut e| e.prewarm().map(|_| e)) {
                    Ok(e) => e,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                sh.alive.store(true, Ordering::Release);
                let _ = ready_tx.send(Ok(exec.max_seq()));
                worker_loop(&sh, &mut exec);
                sh.alive.store(false, Ordering::Release);
            })?;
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
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.shared.cfg
    }

    /// Stops the worker after the read in flight; queued requests fail with `Unavailable`.
    pub fn shutdown(&self) {
        let drained: Vec<Entry> = {
            let mut q = self.shared.queue();
            q.shutdown = true;
            q.runnable.drain(..).collect()
        };
        self.shared.cv.notify_all();
        for e in drained {
            finish(&self.shared, e, Err(SchedError::Unavailable("the server is shutting down".into())));
        }
    }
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
    loop {
        let mut e = {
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
        let start = Instant::now();
        if e.first_start.is_none() {
            if start > e.queue_deadline {
                e.cancel.reason.compare_exchange(R_NONE, R_QUEUE, Ordering::SeqCst, Ordering::SeqCst).ok();
            }
            // Claim the start before re-reading the reason (pairs with `CancelToken::cancel_queued`).
            e.cancel.started.store(true, Ordering::SeqCst);
        }
        if let Some(r) = e.cancel.reason() {
            finish(shared, e, Err(cancel_error(r)));
            continue;
        }
        if e.first_start.is_none() {
            e.first_start = Some(start);
        }
        let read = e.reads[e.next].take().expect("read already run");
        let result = catch_unwind(AssertUnwindSafe(|| exec.run_read(&read, &e.cancel)));
        e.service += start.elapsed();
        let tokens = read.ids.len();
        let checked = match result {
            Ok(Ok(logits)) => check_logits(&read, &logits).map(|()| logits),
            Ok(Err(err)) => Err(format!("{err:#}")),
            Err(panic) => {
                let msg = panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "panic".into());
                Err(format!("executor panicked: {msg}"))
            }
        };
        drop(read);
        e.charge.release_read(tokens);
        {
            let mut t = shared.totals();
            t.reads += 1;
            t.read_tokens += tokens as u64;
        }
        match checked {
            Ok(logits) => {
                e.logits.push(logits);
                e.next += 1;
                if e.next == e.reads.len() {
                    finish(shared, e, Ok(()));
                } else {
                    // Round-robin: back to the tail behind every other runnable request.
                    let mut q = shared.queue();
                    if q.shutdown {
                        drop(q);
                        finish(shared, e, Err(SchedError::Unavailable("the server is shutting down".into())));
                    } else {
                        q.runnable.push_back(e);
                    }
                }
            }
            Err(msg) => {
                let err = match e.cancel.reason() {
                    Some(r) => cancel_error(r),
                    None => {
                        eprintln!("grout-decision: request {} read {} failed: {msg}", e.id, e.next);
                        SchedError::Engine(msg)
                    }
                };
                finish(shared, e, Err(err));
            }
        }
    }
}
