//! A CPU [`ReadExecutor`] for tests and `grout-decision --mock`: sleeps instead of running the model, checks the
//! cancel token between simulated layers, records every read, and returns scripted option logits.

use super::scheduler::{CancelToken, ReadExecutor};
use crate::nemotron_decision::prompt::PreparedRead;
use anyhow::{Result, bail};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MockOutcome {
    Done,
    Cancelled,
    Failed,
}

/// One read the mock ran.
#[derive(Clone, Debug)]
pub struct MockRead {
    /// Name of the read's first question (tests use distinct names per request).
    pub question: String,
    pub tokens: usize,
    pub start: Instant,
    pub end: Instant,
    pub outcome: MockOutcome,
    /// Layers completed before the outcome.
    pub layers_run: usize,
    /// Reads in the forward this read ran in (1 = alone).
    pub batch: usize,
}

pub type LogitsFn = Arc<dyn Fn(&PreparedRead) -> Vec<Vec<f32>> + Send + Sync>;

#[derive(Clone)]
pub struct MockExecutor {
    pub max_seq: usize,
    /// Simulated time per read: `read_delay + tokens * per_token`, split over `layers` steps.
    pub read_delay: Duration,
    pub per_token: Duration,
    pub layers: usize,
    pub log: Arc<Mutex<Vec<MockRead>>>,
    pub prewarm_calls: Arc<AtomicUsize>,
    /// Questions whose read fails with an error / panics.
    pub fail_on: Option<String>,
    pub panic_on: Option<String>,
    pub logits: LogitsFn,
    /// Implement [`ReadExecutor::run_batch`] (off by default: the scheduler then runs reads one at a time).
    /// A batch takes `read_delay + total tokens * per_token`.
    pub batching: bool,
}

impl MockExecutor {
    pub fn new(max_seq: usize) -> Self {
        Self {
            max_seq,
            read_delay: Duration::ZERO,
            per_token: Duration::ZERO,
            layers: 4,
            log: Arc::default(),
            prewarm_calls: Arc::default(),
            fail_on: None,
            panic_on: None,
            logits: Arc::new(default_logits),
            batching: false,
        }
    }

    pub fn with_delay(mut self, read_delay: Duration) -> Self {
        self.read_delay = read_delay;
        self
    }
}

/// Deterministic logits: option `j` of a question gets `-(j as f32) * 0.5 + (len % 7) * 0.1` (first option wins).
pub fn default_logits(read: &PreparedRead) -> Vec<Vec<f32>> {
    read.questions
        .iter()
        .map(|q| (0..q.label_ids.len()).map(|j| -(j as f32) * 0.5 + (read.ids.len() % 7) as f32 * 0.1).collect())
        .collect()
}

impl ReadExecutor for MockExecutor {
    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn prewarm(&mut self) -> Result<()> {
        self.prewarm_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn run_read(&mut self, read: &PreparedRead, cancel: &CancelToken) -> Result<Vec<Vec<f32>>> {
        let name = read.questions.first().map(|q| q.name.clone()).unwrap_or_default();
        let start = Instant::now();
        let total = self.read_delay + self.per_token * read.ids.len() as u32;
        let layers = self.layers.max(1);
        let record = |outcome: MockOutcome, layers_run: usize| {
            self.log.lock().unwrap().push(MockRead {
                question: name.clone(),
                tokens: read.ids.len(),
                start,
                end: Instant::now(),
                outcome,
                layers_run,
                batch: 1,
            })
        };
        if read.ids.len() > self.max_seq {
            record(MockOutcome::Failed, 0);
            bail!("read of {} tokens exceeds max_seq {}", read.ids.len(), self.max_seq);
        }
        for l in 0..layers {
            if cancel.is_cancelled() {
                record(MockOutcome::Cancelled, l);
                bail!("read cancelled");
            }
            if !total.is_zero() {
                std::thread::sleep(total / layers as u32);
            }
        }
        if self.panic_on.as_deref() == Some(name.as_str()) {
            record(MockOutcome::Failed, layers);
            panic!("mock panic on {name}");
        }
        if self.fail_on.as_deref() == Some(name.as_str()) {
            record(MockOutcome::Failed, layers);
            bail!("mock failure on {name}");
        }
        record(MockOutcome::Done, layers);
        Ok((self.logits)(read))
    }

    fn supports_batching(&self) -> bool {
        self.batching
    }

    fn describe(&self) -> String {
        "mock".into()
    }

    fn run_batch(&mut self, reads: &[&PreparedRead], cancel: &dyn Fn() -> bool) -> Result<Vec<Vec<Vec<f32>>>> {
        let start = Instant::now();
        let tokens: usize = reads.iter().map(|r| r.ids.len()).sum();
        let total = self.read_delay + self.per_token * tokens as u32;
        let layers = self.layers.max(1);
        let names: Vec<String> = reads.iter().map(|r| r.questions.first().map(|q| q.name.clone()).unwrap_or_default()).collect();
        let record = |outcome: MockOutcome, layers_run: usize| {
            let mut log = self.log.lock().unwrap();
            for (r, n) in reads.iter().zip(&names) {
                log.push(MockRead {
                    question: n.clone(),
                    tokens: r.ids.len(),
                    start,
                    end: Instant::now(),
                    outcome: outcome.clone(),
                    layers_run,
                    batch: reads.len(),
                });
            }
        };
        if tokens > self.max_seq {
            record(MockOutcome::Failed, 0);
            bail!("batch of {tokens} tokens exceeds max_seq {}", self.max_seq);
        }
        for l in 0..layers {
            if cancel() {
                record(MockOutcome::Cancelled, l);
                bail!("batch cancelled");
            }
            if !total.is_zero() {
                std::thread::sleep(total / layers as u32);
            }
        }
        if names.iter().any(|n| self.panic_on.as_deref() == Some(n.as_str())) {
            record(MockOutcome::Failed, layers);
            panic!("mock panic in a batch");
        }
        if names.iter().any(|n| self.fail_on.as_deref() == Some(n.as_str())) {
            record(MockOutcome::Failed, layers);
            bail!("mock failure in a batch");
        }
        record(MockOutcome::Done, layers);
        Ok(reads.iter().map(|r| (self.logits)(r)).collect())
    }
}
