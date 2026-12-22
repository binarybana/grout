//! The Muse-Glimmer engine thread (one GPU, one sequence; jobs run one at a
//! time) behind a small engine trait, [`GlimmerBackend`], so prefix reuse,
//! cancellation and the HTTP side are tested without a GPU.
//!
//! **Prefix reuse.** The worker knows the tokens in the engine's KV state
//! (`history`) and finds the longest prefix a new prompt shares with them
//! (images compare by content: every image token has the same id). It then
//! does the cheapest of:
//! 1. *append*: the prompt extends the history (the normal agent turn);
//! 2. *truncate*: cut the KV state back, when the engine can. The local
//!    (sliding-window) layers keep only their last `R` = 4096 keys, so this
//!    works while at most ~2K tokens were written past the cut;
//! 3. *restore* the longest snapshot inside the shared prefix. A snapshot is
//!    a real copy of the local rings (78 MiB at most, whatever the context);
//!    the global layers' rows are append-only and stay in place, so it is
//!    valid until something is written below its length, which is why
//!    snapshots past the point of divergence are dropped;
//! 4. reset and prefill everything.
//!
//! **Snapshot policy.** After every prefill, one at the prompt's end (a
//! re-rendered or edited reply diverges there). One, pinned, at the end of
//! the leading system messages when those are at least [`MIN_PIN`] tokens
//! (instructions and tools, which new sessions of an agent client share).
//! Memory budget: `GROUT_GLIMMER_SNAPSHOT_MIB` (default
//! [`SNAPSHOT_MIB_DEFAULT`], i.e. 4 snapshots: the pinned one and the last 3
//! prompts; 0 turns them off). The least recently used unpinned one goes
//! first. The engine's memory accounting must reserve this budget.
//!
//! **Parked sessions** (several clients, or an agent's title requests, share the one sequence). A [`Session`] in the
//! worker's table is a token history with its images and last reply; the engine holds, in host memory, one copy of its
//! global rows and *ring copies* (local rings and drafter context) at a few positions ([`GlimmerBackend::park`]): the
//! end of the pinned system prefix, the last prompt's end and the end of the reply. A prompt is compared with the live
//! history and with every parked session, and the way that prefills least is taken; a parked one is loaded back with
//! [`GlimmerBackend::restore_parked`]. The live context is parked when a request is about to lose it: a reset, another
//! parked session loaded over it, or a cut that leaves the last prompt and discards at least [`ParkPolicy::discard`]
//! tokens. Contexts shorter than [`ParkPolicy::min_len`] (titles, summaries) are not kept. The live context stays
//! *linked* to the session it was parked to or restored from, so that parking it again copies only the global rows
//! written since; loading a session below its last prompt is a fork and leaves it as it is. A session that cannot be
//! loaded back is dropped and the prompt read. The engine owns the host and disk
//! budget (`GROUT_GLIMMER_SESSION_MIB`); the least recently used sessions go first.
//!
//! **Re-rendered replies.** Clients send the last reply back as parsed
//! fields, which may not re-tokenize to the generated ids (other BPE splits,
//! stripped whitespace, the template's `< |`, re-serialized arguments). When
//! it means the same as the one generated ([`canonical`]), the generated
//! ids are put in its place, so the prompt extends the history.

use crate::inkling::engine::SamplingParams;
use crate::server::glimmer_parse::{GlimmerSpecial, ToolSchemas, canonical, parse_reply};
use crate::server::worker::{Event, Stats};
use crate::tok::Tokenizer;
use anyhow::{Result, anyhow, ensure};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc as std_mpsc;
use std::time::Instant;
use tokio::sync::mpsc;

pub type SnapshotId = u64;
/// A session parked in host memory.
pub type ParkId = u64;

/// What [`GlimmerBackend::park`] wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParkedCopy {
    pub id: ParkId,
    /// The positions it can be restored at, ascending.
    pub rings: Vec<usize>,
}

/// An image of a prompt. `bytes` is the encoded file; it fills the
/// `<|patch|>` run `start .. start + tokens`.
#[derive(Debug, Clone)]
pub struct PromptImage {
    pub start: usize,
    pub tokens: usize,
    pub bytes: Arc<Vec<u8>>,
}

impl PromptImage {
    fn end(&self) -> usize {
        self.start + self.tokens
    }

    fn same(&self, o: &Self) -> bool {
        self.start == o.start && self.tokens == o.tokens && (Arc::ptr_eq(&self.bytes, &o.bytes) || self.bytes == o.bytes)
    }
}

/// An engine error that is the request's fault (an image whose pixel data
/// doesn't decode, which the header probe can't see): reported as a 400.
/// Return it as the `anyhow::Error` itself or as a context.
#[derive(Debug)]
pub struct BadInput(pub String);

impl std::fmt::Display for BadInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BadInput {}

/// What the server needs from the engine. One sequence; the KV state holds
/// the first `pos()` tokens. All calls come from the engine thread. After an
/// error the worker calls `reset` before anything else.
pub trait GlimmerBackend {
    /// Context length in tokens.
    fn max_seq(&self) -> usize;

    /// Tokens in the KV state.
    fn pos(&self) -> usize;

    /// Empties the KV state. Snapshots are released by the worker.
    fn reset(&mut self) -> Result<()>;

    /// Largest block `prefill` runs at once. The worker feeds at most this
    /// many tokens per call (more only to keep an image whole), and checks
    /// for cancellation in between.
    fn prefill_chunk(&self) -> usize;

    /// Called before a job changes anything, with every image it is going
    /// to prefill: decode and check them here, so that a bad one (a
    /// [`BadInput`] error) leaves the KV state and its snapshots alone. May
    /// return early once `cancelled()`: the job then ends here.
    fn prepare_images(&mut self, _images: &[PromptImage], _cancelled: &dyn Fn() -> bool) -> Result<()> {
        Ok(())
    }

    /// Appends `ids` and leaves the last token's logits for `generate`.
    /// `images` are the runs inside `ids`, `start` relative to `ids`; they
    /// were passed to `prepare_images`. `rest` prompt tokens follow in
    /// later calls before anything else happens to the context (a snapshot,
    /// the reply).
    fn prefill(&mut self, ids: &[u32], images: &[PromptImage], rest: usize) -> Result<()>;

    /// Samples up to `max_new` tokens, starting from the last `prefill`'s
    /// logits, and passes each to `emit` as soon as it is final (accepted,
    /// when speculating). Ends after a token of `stops` was emitted, after
    /// `max_new`, or when `emit` returns false. Afterwards the KV state
    /// must hold exactly the prompt and the first `pos() - prompt` emitted
    /// tokens: rejected drafts are never committed, and the last token may
    /// or may not have been fed.
    fn generate(&mut self, sampling: Option<SamplingParams>, max_new: usize, stops: &[u32], emit: &mut dyn FnMut(u32) -> bool) -> Result<()>;

    /// Whether `truncate(n)` would work now (`0 < n < pos()`).
    fn can_truncate(&self, _n: usize) -> bool {
        false
    }

    /// Cuts the KV state back to its first `n` tokens.
    fn truncate(&mut self, _n: usize) -> Result<()> {
        Err(anyhow!("this engine cannot truncate"))
    }

    /// Device bytes of one snapshot, at most. 0: no snapshots.
    fn snapshot_bytes(&self) -> usize {
        0
    }

    /// Copies what `restore` needs to come back to the current `pos()`.
    fn snapshot(&mut self) -> Result<SnapshotId> {
        Err(anyhow!("this engine has no snapshots"))
    }

    fn can_restore(&self, _id: SnapshotId) -> bool {
        false
    }

    /// Back to a snapshot's position; the snapshot stays usable.
    fn restore(&mut self, _id: SnapshotId) -> Result<()> {
        Err(anyhow!("this engine has no snapshots"))
    }

    fn free_snapshot(&mut self, _id: SnapshotId) {}

    /// Whether sessions can be parked in host memory.
    fn parking(&self) -> bool {
        false
    }

    /// Whether [`Self::park`] with the same arguments can succeed with no session parked but `into` and `protect` (which
    /// is not evicted for it). False: evicting for it would only lose the others.
    fn park_fits(&self, _into: Option<ParkId>, _protect: Option<ParkId>, _snaps: &[SnapshotId], _keep: &[usize]) -> bool {
        true
    }

    /// Copies the context to host memory: the global rows below `pos()` and a ring copy of the current state and of
    /// each of `snaps` (usable snapshots). `into` is a session parked earlier that is updated: only global rows written
    /// since are copied, and of its ring copies those at positions in `keep` stay, if the rows below them are unchanged.
    /// The live context does not change. `None`: it does not fit in the host budget, and `into` is as it was. After an
    /// error `into` is unusable (the worker frees it).
    fn park(&mut self, _into: Option<ParkId>, _snaps: &[SnapshotId], _keep: &[usize]) -> Result<Option<ParkedCopy>> {
        Err(anyhow!("this engine cannot park"))
    }

    /// Replaces the context with the first `pos` tokens of a parked session, `pos` one of its ring copies. The session
    /// stays parked. Snapshots are released by the worker.
    fn restore_parked(&mut self, _id: ParkId, _pos: usize) -> Result<()> {
        Err(anyhow!("this engine cannot park"))
    }

    /// Unknown ids are ignored.
    fn free_parked(&mut self, _id: ParkId) {}

    /// Called between jobs (JIT manifest, memory logs).
    fn after_job(&mut self) {}

    /// A line about the last `generate` for the log (speculation).
    fn stats_line(&self) -> Option<String> {
        None
    }
}

pub struct GlimmerJob {
    /// The prompt up to and including its generation prompt.
    pub ids: Vec<u32>,
    /// Ids after `ids` that start the reply (a forced tool call); they
    /// count as the reply's when the next prompt is compared with it.
    pub forced: Vec<u32>,
    /// In order, inside `ids`.
    pub images: Vec<PromptImage>,
    pub max_new_tokens: usize,
    /// `None` is greedy.
    pub sampling: Option<SamplingParams>,
    /// For comparing the last reply with its re-rendering.
    pub schemas: Arc<ToolSchemas>,
    /// Set before an `Event::Error` that is a [`BadInput`].
    pub bad_input: Arc<AtomicBool>,
    /// Closing the receiver cancels the job.
    pub events: mpsc::UnboundedSender<Event>,
    /// Set by the receiver when the reply is over for it (stop string, call limit): generation ends at the next token,
    /// and `Event::Done` still arrives.
    pub enough: Arc<AtomicBool>,
    pub queued: Instant,
}

/// Default of `GROUT_GLIMMER_SNAPSHOT_MIB`.
pub const SNAPSHOT_MIB_DEFAULT: usize = 320;

/// Shortest system prefix worth a pinned snapshot (below it, prefilling the
/// system messages again costs about as much as one decode step).
pub const MIN_PIN: usize = 512;

/// The snapshot memory budget in bytes (`GROUT_GLIMMER_SNAPSHOT_MIB`).
pub fn snapshot_budget_from_env() -> Result<usize> {
    Ok(crate::glimmer::memplan::env_mib("GROUT_GLIMMER_SNAPSHOT_MIB")?.unwrap_or(SNAPSHOT_MIB_DEFAULT) << 20)
}

/// When contexts are parked, and when a parked one is taken.
#[derive(Debug, Clone, Copy)]
pub struct ParkPolicy {
    /// Shorter contexts are not kept: prefilling 4096 tokens again takes under a second, and a session's ring copies
    /// cost up to 100 MiB each however short it is.
    pub min_len: usize,
    /// A cut that leaves the last prompt parks the context when it discards at least this many tokens.
    pub discard: usize,
    /// A parked session is taken when it saves more than this many tokens of prefill over the live context.
    pub margin: usize,
    pub max_sessions: usize,
}

impl Default for ParkPolicy {
    fn default() -> Self {
        Self { min_len: 4096, discard: 2048, margin: 64, max_sessions: 16 }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct WorkerOptions {
    /// Reuse the KV state between jobs.
    pub prefix_cache: bool,
    /// Device bytes for snapshots.
    pub snapshot_budget: usize,
    pub park: ParkPolicy,
}

/// How a prompt uses the KV state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resume {
    /// Everything in the KV state is a prefix of the prompt.
    Append(usize),
    Truncate(usize),
    Restore(usize),
    /// A parked session was loaded over the context.
    Parked(usize),
    Reset,
}

impl Resume {
    pub fn cached(self) -> usize {
        match self {
            Resume::Append(n) | Resume::Truncate(n) | Resume::Restore(n) | Resume::Parked(n) => n,
            Resume::Reset => 0,
        }
    }
}

/// Tokens two prompts share, never ending inside an image.
pub fn shared_prefix(a: (&[u32], &[PromptImage]), b: (&[u32], &[PromptImage])) -> usize {
    let mut n = a.0.iter().zip(b.0).take_while(|(x, y)| x == y).count();
    for (x, y) in [(a.1, b.1), (b.1, a.1)] {
        for img in x {
            if img.start < n && (img.end() > n || !y.iter().any(|o| img.same(o))) {
                n = img.start;
            }
        }
    }
    n
}

/// Picks the resume for a prompt of `len` tokens that shares `shared`
/// tokens with the `hist` in the KV state. At least one token is always
/// left to prefill: its logits start the reply.
pub fn plan_resume(hist: usize, shared: usize, len: usize, can_truncate: impl Fn(usize) -> bool, snaps: &[usize]) -> Resume {
    let n = shared.min(len.saturating_sub(1));
    if n == 0 {
        Resume::Reset
    } else if n == hist {
        Resume::Append(n)
    } else if can_truncate(n) {
        Resume::Truncate(n)
    } else {
        snaps.iter().copied().filter(|&p| p > 0 && p <= n).max().map_or(Resume::Reset, Resume::Restore)
    }
}

/// `shared`, unless an image of the new prompt of `len` tokens starts inside it and reaches the end: never resume
/// inside an image.
fn usable(images: &[PromptImage], shared: usize, len: usize) -> usize {
    images.iter().find(|i| i.start < shared && i.end() >= len).map_or(shared, |i| i.start)
}

/// End of the leading system / developer messages (after `<|eot|>`), 0 when
/// there are none.
pub fn system_prefix_len(ids: &[u32], sp: &GlimmerSpecial) -> usize {
    let mut i = usize::from(ids.first() == Some(&sp.bos));
    let mut end = 0;
    while ids.get(i) == Some(&sp.start) && sp.system_roles.iter().any(|r| ids[i + 1..].starts_with(r)) {
        match ids[i..].iter().position(|&t| t == sp.eot) {
            Some(j) => i += j + 1,
            None => break,
        }
        end = i;
    }
    end
}

/// End of the assistant turn whose first header is cut by the generation
/// prompt (`ids` starts after it): past its last `<|eot|>` / `<|eom|>`.
/// `None` if it isn't finished.
fn turn_end(ids: &[u32], sp: &GlimmerSpecial) -> Option<usize> {
    let mut i = 0;
    loop {
        i += ids[i..].iter().position(|&t| t == sp.eot || t == sp.eom)? + 1;
        let more = ids[i - 1] == sp.eom && ids.get(i) == Some(&sp.start) && ids[i + 1..].starts_with(&sp.assistant);
        if !more {
            return Some(i);
        }
    }
}

/// The previous job's prompt and its reply (forced and generated ids).
#[derive(Debug, Clone)]
struct LastReply {
    prompt: Vec<u32>,
    reply: Vec<u32>,
}

/// The prompt with the last reply's generated ids in place of their
/// re-rendering, when that is needed and `same` says the two mean the same.
/// Also returns by how much the tokens after the reply moved.
fn splice_reply(ids: &[u32], last: &LastReply, sp: &GlimmerSpecial, same: impl Fn(&[u32], &[u32]) -> bool) -> Option<(Vec<u32>, usize, isize)> {
    let ended = last.reply.last().is_some_and(|&t| sp.is_stop(t));
    if !ended || ids.len() <= last.prompt.len() || !ids.starts_with(&last.prompt) {
        return None;
    }
    let body = &ids[last.prompt.len()..];
    let end = turn_end(body, sp)?;
    // The template ends a finished turn with `<|eot|>`; a reply ended by
    // `<|end_of_text|>` is continued the same way.
    let mut generated = last.reply.clone();
    *generated.last_mut().unwrap() = sp.eot;
    if body[..end] == generated[..] || !same(&generated, &body[..end]) {
        return None;
    }
    let shift = generated.len() as isize - end as isize;
    Some(([&last.prompt[..], &generated, &body[end..]].concat(), last.prompt.len() + end, shift))
}

/// A parked context (the engine holds its KV rows).
struct Session {
    id: ParkId,
    history: Vec<u32>,
    images: Vec<PromptImage>,
    last: Option<LastReply>,
    /// Where the last prompt ended: a prompt that shares less is another branch or another conversation.
    prompt_end: usize,
    /// Positions with a ring copy, ascending.
    rings: Vec<usize>,
    used: u64,
}

/// A job's prompt as one history sees it: its own reply spliced in.
struct Prompt {
    ids: Vec<u32>,
    images: Vec<PromptImage>,
    spliced: bool,
}

struct Snap {
    pos: usize,
    id: SnapshotId,
    pinned: bool,
    used: u64,
}

/// The worker's state next to the engine.
pub struct Worker {
    tok: Arc<Tokenizer>,
    sp: GlimmerSpecial,
    opts: WorkerOptions,
    /// The tokens (and images) in the engine's KV state.
    history: Vec<u32>,
    images: Vec<PromptImage>,
    snaps: Vec<Snap>,
    clock: u64,
    last: Option<LastReply>,
    /// Where the last prompt ended in `history`.
    prompt_end: usize,
    /// The parked session this context is the continuation of.
    linked: Option<ParkId>,
    parked: Vec<Session>,
    /// Whether the running job has changed the KV state (or what is known
    /// about it) yet. A job that fails before leaves it all usable.
    touched: bool,
    /// What the last job did (tests, logs).
    pub last_resume: Resume,
    pub last_spliced: bool,
}

impl Worker {
    pub fn new(tok: Arc<Tokenizer>, sp: GlimmerSpecial, opts: WorkerOptions) -> Self {
        Self {
            tok,
            sp,
            opts,
            history: Vec::new(),
            images: Vec::new(),
            snaps: Vec::new(),
            clock: 0,
            last: None,
            prompt_end: 0,
            linked: None,
            parked: Vec::new(),
            touched: false,
            last_resume: Resume::Reset,
            last_spliced: false,
        }
    }

    /// Tokens the engine's KV state should hold.
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    pub fn snapshot_positions(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.snaps.iter().map(|s| s.pos).collect();
        v.sort_unstable();
        v
    }

    /// (tokens, ring copy positions) of every parked session.
    pub fn parked(&self) -> Vec<(usize, Vec<usize>)> {
        self.parked.iter().map(|s| (s.history.len(), s.rings.clone())).collect()
    }

    /// Runs a job to its end and reports it on its channel.
    pub fn run(&mut self, engine: &mut dyn GlimmerBackend, job: GlimmerJob) {
        let events = job.events.clone();
        if events.is_closed() {
            return; // The client went away while queued.
        }
        let bad_input = job.bad_input.clone();
        match self.generate(engine, job) {
            Ok(stats) => {
                let _ = events.send(Event::Done(stats));
            }
            Err(e) => {
                eprintln!("grout-server: generation failed: {e:#}");
                // Leave no half-written state behind for the next prompt.
                if self.touched {
                    self.clear(engine);
                }
                bad_input.store(e.downcast_ref::<BadInput>().is_some(), Ordering::Release);
                let _ = events.send(Event::Error(format!("{e:#}")));
            }
        }
        engine.after_job();
    }

    fn clear(&mut self, engine: &mut dyn GlimmerBackend) {
        self.keep_prefix(engine, 0);
        self.last = None;
        // What it was parked as stays.
        (self.linked, self.prompt_end) = (None, 0);
        if let Err(e) = engine.reset() {
            eprintln!("grout-server: engine reset failed: {e:#}");
        }
    }

    /// Forgets everything past the first `n` tokens.
    fn keep_prefix(&mut self, engine: &mut dyn GlimmerBackend, n: usize) {
        self.history.truncate(n);
        self.images.retain(|i| i.end() <= n);
        self.snaps.retain(|s| {
            let keep = s.pos <= n;
            if !keep {
                engine.free_snapshot(s.id);
            }
            keep
        });
    }

    fn take_snapshot(&mut self, engine: &mut dyn GlimmerBackend, pinned: bool) -> Result<()> {
        let bytes = engine.snapshot_bytes();
        let slots = if bytes == 0 { 0 } else { self.opts.snapshot_budget / bytes };
        let pos = self.history.len();
        self.clock += 1;
        // With a single slot, the prompt's end is worth more.
        if !self.opts.prefix_cache || slots == 0 || (pinned && slots == 1) || pos == 0 {
            return Ok(());
        }
        if let Some(s) = self.snaps.iter_mut().find(|s| s.pos == pos) {
            s.used = self.clock;
            s.pinned |= pinned;
            return Ok(());
        }
        if pinned {
            // One pinned prefix at a time.
            self.snaps.iter_mut().for_each(|s| s.pinned = false);
        }
        // Make room first: the budget is never exceeded.
        while self.snaps.len() >= slots {
            let i = (0..self.snaps.len()).min_by_key(|&i| (self.snaps[i].pinned, self.snaps[i].used)).unwrap();
            engine.free_snapshot(self.snaps.remove(i).id);
        }
        // Only a later prompt would miss it.
        match engine.snapshot() {
            Ok(id) => self.snaps.push(Snap { pos, id, pinned, used: self.clock }),
            Err(e) => eprintln!("grout-server: no snapshot at {pos}: {e:#}"),
        }
        Ok(())
    }

    fn forget(&mut self, engine: &mut dyn GlimmerBackend, id: ParkId) {
        self.parked.retain(|s| s.id != id);
        if self.linked == Some(id) {
            self.linked = None;
        }
        engine.free_parked(id);
    }

    /// The least recently used session that is neither `protect` nor the one the context is linked to.
    fn evict(&mut self, engine: &mut dyn GlimmerBackend, protect: Option<ParkId>) -> bool {
        let keep = [protect, self.linked];
        let lru = self.parked.iter().filter(|s| !keep.contains(&Some(s.id))).min_by_key(|s| s.used).map(|s| s.id);
        if let Some(id) = lru {
            self.forget(engine, id);
        }
        lru.is_some()
    }

    /// Parks the context, into the session it is linked to if any. `protect` (with `pos`, a ring copy the caller is
    /// about to load) is not evicted. A failure costs only the session.
    fn park(&mut self, engine: &mut dyn GlimmerBackend, protect: Option<(ParkId, usize)>) {
        let pin = Some(system_prefix_len(&self.history, &self.sp)).filter(|&p| p >= MIN_PIN);
        let snaps: Vec<SnapshotId> = self
            .snaps
            .iter()
            .filter(|s| (Some(s.pos) == pin || s.pos == self.prompt_end) && s.pos < self.history.len() && engine.can_restore(s.id))
            .map(|s| s.id)
            .collect();
        let mut keep: Vec<usize> = pin.into_iter().collect();
        keep.extend(protect.filter(|p| Some(p.0) == self.linked).map(|p| p.1));
        let protect = protect.map(|p| p.0);
        if !engine.park_fits(self.linked, protect, &snaps, &keep) {
            eprintln!("grout-server: a session of {} tokens does not fit in the session budget", self.history.len());
            return;
        }
        while self.linked.is_none() && self.parked.len() >= self.opts.park.max_sessions {
            if !self.evict(engine, protect) {
                return;
            }
        }
        loop {
            match engine.park(self.linked, &snaps, &keep) {
                Ok(Some(copy)) => {
                    self.clock += 1;
                    let session = Session {
                        id: copy.id,
                        history: self.history.clone(),
                        images: self.images.clone(),
                        last: self.last.clone(),
                        prompt_end: self.prompt_end,
                        rings: copy.rings,
                        used: self.clock,
                    };
                    self.parked.retain(|s| s.id != copy.id);
                    self.parked.push(session);
                    self.linked = Some(copy.id);
                    return;
                }
                Ok(None) => {
                    if !self.evict(engine, protect) {
                        eprintln!("grout-server: a session of {} tokens does not fit in the session budget", self.history.len());
                        return;
                    }
                }
                Err(e) => {
                    eprintln!("grout-server: parking {} tokens failed: {e:#}", self.history.len());
                    if let Some(id) = self.linked {
                        self.forget(engine, id);
                    }
                    return;
                }
            }
        }
    }

    /// `ids` (with `forced` to follow) as it extends a history that ended in the reply `last`.
    #[allow(clippy::too_many_arguments)]
    fn spliced(&self, engine: &dyn GlimmerBackend, ids: &[u32], images: &[PromptImage], forced: usize, history: (&[u32], &[PromptImage]), last: Option<&LastReply>, schemas: &Arc<ToolSchemas>) -> Prompt {
        let mut p = Prompt { ids: ids.to_vec(), images: images.to_vec(), spliced: false };
        if self.opts.prefix_cache
            && let Some(last) = last
            && shared_prefix(history, (ids, images)) < history.0.len()
        {
            let same = |a: &[u32], b: &[u32]| {
                canonical(&parse_reply(&self.tok, &self.sp, schemas, a)) == canonical(&parse_reply(&self.tok, &self.sp, schemas, b))
            };
            // The generated ids can be more than their re-rendering: then the prompt that was accepted must still fit.
            let fits = |n: usize| n + forced < engine.max_seq();
            if let Some((spliced, at, shift)) = splice_reply(ids, last, &self.sp, same).filter(|s| fits(s.0.len())) {
                p.ids = spliced;
                p.images.iter_mut().filter(|i| i.start >= at).for_each(|i| i.start = i.start.wrapping_add_signed(shift));
                p.spliced = true;
            }
        }
        p
    }

    /// The parked session that saves the most prefill over `cost` tokens: (id, position, its prompt).
    fn find_parked(&self, engine: &dyn GlimmerBackend, job: (&[u32], &[PromptImage], &[u32]), cost: usize, schemas: &Arc<ToolSchemas>) -> Option<(ParkId, usize, Prompt)> {
        let (ids, images, forced) = job;
        let mut best: Option<(usize, u64, ParkId, usize, Prompt)> = None;
        for s in &self.parked {
            let mut p = self.spliced(engine, ids, images, forced.len(), (&s.history, &s.images), s.last.as_ref(), schemas);
            p.ids.extend_from_slice(forced);
            let shared = shared_prefix((&s.history, &s.images), (&p.ids, &p.images));
            let n = usable(&p.images, shared, p.ids.len()).min(p.ids.len().saturating_sub(1));
            let Some(&q) = s.rings.iter().rev().find(|&&q| q > 0 && q <= n) else { continue };
            let c = p.ids.len() - q;
            if c + self.opts.park.margin < cost && best.as_ref().is_none_or(|b| (c, b.1) < (b.0, s.used)) {
                best = Some((c, s.used, s.id, q, p));
            }
        }
        best.map(|b| (b.2, b.3, b.4))
    }

    /// Prefills `ids[history.len() .. to]` in chunks. False if the client
    /// went away; what was fed stays usable.
    fn feed(&mut self, engine: &mut dyn GlimmerBackend, ids: &[u32], images: &[PromptImage], to: usize, events: &mpsc::UnboundedSender<Event>) -> Result<bool> {
        let chunk = engine.prefill_chunk().max(1);
        while self.history.len() < to {
            if events.is_closed() {
                return Ok(false);
            }
            let from = self.history.len();
            let mut end = (from + chunk).min(to);
            if let Some(i) = images.iter().find(|i| i.start < end && i.end() > end) {
                end = i.end(); // Images stay whole.
            }
            let inside: Vec<PromptImage> = images.iter().filter(|i| i.start >= from && i.end() <= end).cloned().collect();
            let relative: Vec<PromptImage> = inside.iter().cloned().map(|i| PromptImage { start: i.start - from, ..i }).collect();
            engine.prefill(&ids[from..end], &relative, to - end)?;
            self.history.extend_from_slice(&ids[from..end]);
            self.images.extend(inside);
            ensure!(engine.pos() == end, "engine holds {} tokens after prefilling {end}", engine.pos());
        }
        Ok(true)
    }

    fn generate(&mut self, engine: &mut dyn GlimmerBackend, job: GlimmerJob) -> Result<Stats> {
        let queue_elapsed = job.queued.elapsed();
        let GlimmerJob { ids: job_ids, forced, images: job_images, events, schemas, .. } = job;
        self.touched = false;
        self.last_spliced = false;
        // The way through the live context.
        let mut p = self.spliced(engine, &job_ids, &job_images, forced.len(), (&self.history, &self.images), self.last.as_ref(), &schemas);
        p.ids.extend_from_slice(&forced);
        ensure!(p.ids.len() < engine.max_seq(), "prompt of {} tokens does not fit the context of {}", p.ids.len(), engine.max_seq());

        let t0 = Instant::now();
        let hist = self.history.len();
        let shared = if self.opts.prefix_cache { shared_prefix((&self.history, &self.images), (&p.ids, &p.images)) } else { 0 };
        let snaps: Vec<usize> = self.snaps.iter().filter(|s| engine.can_restore(s.id)).map(|s| s.pos).collect();
        let mut resume = plan_resume(hist, usable(&p.images, shared, p.ids.len()), p.ids.len(), |n| engine.can_truncate(n), &snaps);
        // A parked session may be closer.
        let parking = self.opts.prefix_cache && engine.parking();
        let mut other = None;
        if parking {
            other = self.find_parked(engine, (&job_ids, &job_images, &forced), p.ids.len() - resume.cached(), &schemas);
        }
        let cached = other.as_ref().map_or(resume.cached(), |o| o.1);
        let fresh: Vec<PromptImage> = other.as_ref().map_or(&p.images, |o| &o.2.images).iter().filter(|i| i.end() > cached).cloned().collect();
        if !fresh.is_empty() {
            engine.prepare_images(&fresh, &|| events.is_closed())?;
            if events.is_closed() {
                // Nothing has changed yet.
                return Ok(Stats { prompt_tokens: p.ids.len(), queue_elapsed, ..Default::default() });
            }
        }
        // Whether this request takes the context away from its conversation.
        let lost = hist > 0
            && (other.is_some()
                || match resume {
                    Resume::Reset => true,
                    Resume::Truncate(n) | Resume::Restore(n) => shared < self.prompt_end && hist - n >= self.opts.park.discard,
                    Resume::Append(_) | Resume::Parked(_) => false,
                });
        if parking && lost && hist >= self.opts.park.min_len {
            let protect = other.as_ref().map(|o| (o.0, o.1));
            if let Some((id, q)) = protect
                && self.linked == Some(id)
                && self.parked.iter().any(|s| s.id == id && shared_prefix((&self.history, &self.images), (&s.history, &s.images)) < q)
            {
                // The parked state has a branch this context does not: keep it, park this one next to it.
                self.linked = None;
            }
            self.park(engine, protect);
            // It may have been this session's, and lost the copy.
            other = other.filter(|o| self.parked.iter().any(|s| s.id == o.0 && s.rings.contains(&o.1)));
        }
        if let Some(o) = &other {
            resume = Resume::Parked(o.1);
        }
        let from = other.map(|(id, _, prompt)| {
            p = prompt;
            id
        });
        let Prompt { mut ids, images, spliced } = p;
        self.last_spliced = spliced;
        let base = ids.len() - forced.len();
        if hist > 0 && self.opts.prefix_cache && !matches!(resume, Resume::Append(_)) {
            self.log_divergence(&ids, shared, resume);
        }
        // From here on the KV state changes.
        self.touched = true;
        self.last = None;
        if lost {
            self.linked = None;
        }
        match resume {
            Resume::Append(_) => {}
            Resume::Truncate(n) => {
                engine.truncate(n)?;
                self.keep_prefix(engine, n);
            }
            Resume::Restore(p) => {
                self.clock += 1;
                let s = self.snaps.iter_mut().find(|s| s.pos == p).expect("planned snapshot");
                s.used = self.clock;
                engine.restore(s.id)?;
                self.keep_prefix(engine, p);
            }
            Resume::Parked(q) => {
                let id = from.expect("planned session");
                self.keep_prefix(engine, 0);
                if let Err(e) = engine.restore_parked(id, q) {
                    // The copy is lost (a damaged or unreadable page, say): the prompt is read again.
                    eprintln!("grout-server: restoring a parked session failed, reading the prompt again: {e:#}");
                    self.forget(engine, id);
                    engine.reset()?;
                    (self.linked, self.prompt_end) = (None, 0);
                    resume = Resume::Reset;
                } else {
                    self.clock += 1;
                    let s = self.parked.iter_mut().find(|s| s.id == id).expect("planned session");
                    s.used = self.clock;
                    self.history = s.history[..q].to_vec();
                    self.images = s.images.iter().filter(|i| i.end() <= q).cloned().collect();
                    self.linked = (q >= s.prompt_end).then_some(id);
                    self.prompt_end = s.prompt_end.min(q);
                    if q >= MIN_PIN && system_prefix_len(&ids, &self.sp) == q {
                        self.take_snapshot(engine, true)?;
                    }
                }
            }
            Resume::Reset => {
                self.keep_prefix(engine, 0);
                engine.reset()?;
            }
        }
        self.prompt_end = self.prompt_end.min(self.history.len());
        ensure!(engine.pos() == self.history.len(), "engine resumed at {}, not {}", engine.pos(), self.history.len());
        self.last_resume = resume;
        let cached = self.history.len();

        let stats = |completion: usize, prompt_elapsed, t1: Instant| Stats {
            prompt_tokens: ids.len(),
            cached_tokens: cached,
            completion_tokens: completion,
            prompt_elapsed,
            decode_elapsed: t1.elapsed(),
            queue_elapsed,
            spec: None,
        };
        let pin = system_prefix_len(&ids, &self.sp);
        if pin >= MIN_PIN && pin > cached && pin < base {
            if !self.feed(engine, &ids, &images, pin, &events)? {
                self.prompt_end = self.history.len();
                return Ok(stats(0, t0.elapsed(), Instant::now()));
            }
            self.take_snapshot(engine, true)?;
        }
        let whole = self.feed(engine, &ids, &images, ids.len(), &events)?;
        self.prompt_end = self.history.len();
        if !whole {
            return Ok(stats(0, t0.elapsed(), Instant::now()));
        }
        self.take_snapshot(engine, false)?;
        let prompt_elapsed = t0.elapsed();

        let t1 = Instant::now();
        let mut out: Vec<u32> = Vec::new();
        let room = job.max_new_tokens.min(engine.max_seq() - ids.len());
        let stops = self.sp.stops();
        engine.generate(job.sampling, room, &stops, &mut |t| {
            out.push(t);
            // A closed channel: the client disconnected.
            events.send(Event::Token(t)).is_ok() && !job.enough.load(Ordering::Acquire)
        })?;
        let pos = engine.pos();
        ensure!(
            pos >= ids.len() && pos <= ids.len() + out.len(),
            "engine holds {pos} tokens after a prompt of {} and {} generated",
            ids.len(),
            out.len()
        );
        self.history.extend_from_slice(&out[..pos - ids.len()]);
        if let Some(l) = engine.stats_line() {
            eprintln!("grout-server: {l}");
        }
        let stats = stats(out.len(), prompt_elapsed, t1);
        ids.truncate(base);
        self.last = Some(LastReply { prompt: ids, reply: [forced, out].concat() });
        Ok(stats)
    }

    /// Logs where a prompt leaves the history (the client changed earlier
    /// text) and what that costs.
    fn log_divergence(&self, ids: &[u32], shared: usize, resume: Resume) {
        use crate::tok::TokenizerExt;
        let show = |t: &[u32]| self.tok.decode_ids(&t[..t.len().min(12)], false).unwrap_or_default();
        eprintln!(
            "grout-server: prompt leaves the cached history at token {shared} (cached {}, prompt {}): cached {:?} / prompt {:?}; {resume:?}, prefilling {}",
            self.history.len(),
            ids.len(),
            show(&self.history[shared..]),
            show(&ids[shared..]),
            ids.len() - resume.cached()
        );
    }
}

/// A job and its place in the queue, given back when the job is over.
pub struct Queued {
    pub job: GlimmerJob,
    pub slot: tokio::sync::OwnedSemaphorePermit,
}

/// The engine thread while it loads (see [`spawn`]).
pub struct Pending {
    ready: std_mpsc::Receiver<Result<usize>>,
    text: std_mpsc::Sender<(Arc<Tokenizer>, GlimmerSpecial)>,
    jobs: std_mpsc::Sender<Queued>,
    thread: std::thread::JoinHandle<()>,
}

/// The engine thread, ready.
pub struct Running {
    /// Dropping it ends the thread after the jobs already in it.
    pub jobs: std_mpsc::Sender<Queued>,
    pub max_seq: usize,
    pub thread: std::thread::JoinHandle<()>,
}

impl Pending {
    /// Hands the worker its tokenizer and waits until the engine is loaded and warm.
    pub fn ready(self, tok: Arc<Tokenizer>, sp: GlimmerSpecial) -> Result<Running> {
        // Fails only if the thread is gone; `ready` has the reason.
        let _ = self.text.send((tok, sp));
        let max_seq = self.ready.recv().map_err(|_| anyhow!("engine thread exited during load"))??;
        Ok(Running { jobs: self.jobs, max_seq, thread: self.thread })
    }

    /// Lets the load finish and ends the thread: the process must not exit under a loading engine.
    pub fn abandon(self) {
        drop((self.text, self.jobs));
        let _ = self.thread.join();
    }
}

/// Starts the engine thread. `load` runs on it (GPU state is bound to the
/// thread) and returns a warmed-up engine. The tokenizer comes later, with [`Pending::ready`]: parsing it takes 0.4 s,
/// in which the weights can already stream.
pub fn spawn<F>(load: F, opts: WorkerOptions) -> Result<Pending>
where
    F: FnOnce() -> Result<Box<dyn GlimmerBackend>> + Send + 'static,
{
    let (jobs, job_rx) = std_mpsc::channel::<Queued>();
    let (ready_tx, ready) = std_mpsc::channel();
    let (text, text_rx) = std_mpsc::channel();
    let thread = std::thread::Builder::new().name("glimmer-engine".into()).spawn(move || {
        let mut engine = match load() {
            Ok(e) => e,
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };
        let _ = ready_tx.send(Ok(engine.max_seq()));
        let Ok((tok, sp)) = text_rx.recv() else { return };
        let mut worker = Worker::new(tok, sp, opts);
        for Queued { job, slot } in job_rx {
            worker.run(engine.as_mut(), job);
            drop(slot);
        }
    })?;
    Ok(Pending { ready, text, jobs, thread })
}

/// A scripted engine with the real one's KV rules, for tests here and in
/// `glimmer_http`.
#[cfg(test)]
pub(crate) mod fake {
    use super::*;
    use std::collections::{BTreeMap, HashMap, VecDeque};
    use std::sync::Mutex;
    use std::time::Duration;

    /// Local window and ring length (small, so tests wrap it).
    pub const WINDOW: usize = 64;
    pub const RING: usize = 128;

    #[derive(Debug, Clone, PartialEq)]
    pub enum Op {
        Reset,
        Prefill(usize),
        Generate(usize),
        Truncate(usize),
        Snapshot(usize),
        Restore(usize),
        Free,
        /// Tokens, global rows copied, ring copy positions.
        Park(usize, usize, Vec<usize>),
        RestoreParked(usize),
    }

    /// Shared with the test.
    #[derive(Default)]
    pub struct Script {
        /// Replies, one per `generate` (the last one repeats).
        pub replies: VecDeque<Vec<u32>>,
        pub ops: Vec<Op>,
        /// Tokens of every KV state a `generate` started from.
        pub prompts: Vec<Vec<u32>>,
        pub image_bytes: Vec<Vec<u8>>,
        pub sampling: Vec<Option<SamplingParams>>,
        /// Tokens emitted over all jobs.
        pub emitted: usize,
        pub delay: Duration,
        pub prefill_delay: Duration,
        pub image_delay: Duration,
        pub fail_generate: bool,
        pub fail_park: bool,
        pub fail_restore_parked: bool,
        /// The client goes away after this many tokens of the next reply.
        pub cancel: Option<(usize, mpsc::UnboundedReceiver<Event>)>,
        /// Emit in bursts of this many, as accepted drafts do.
        pub burst: usize,
    }

    #[derive(Clone)]
    struct Saved {
        pos: usize,
        ring: Vec<Option<(usize, u32)>>,
    }

    /// A parked session: what the real engine keeps in host memory.
    struct Host {
        global: Vec<u32>,
        rings: BTreeMap<usize, Vec<Option<(usize, u32)>>>,
        /// Global rows below this have not been rewritten since it was last in step with the context.
        clean: usize,
    }

    impl Host {
        /// In units of one global row: the real sizes' shape.
        fn cost(len: usize, rings: impl Iterator<Item = usize>) -> usize {
            len + rings.map(|p| p.min(WINDOW - 1)).sum::<usize>()
        }

        fn bytes(&self) -> usize {
            Self::cost(self.global.len(), self.rings.keys().copied())
        }
    }

    pub struct FakeEngine {
        pub script: Arc<Mutex<Script>>,
        max_seq: usize,
        chunk: usize,
        /// Global rows: append-only, junk past `pos`.
        global: Vec<u32>,
        pos: usize,
        /// Local ring: slot `p % RING` holds the key of position `p`.
        ring: Vec<Option<(usize, u32)>>,
        snaps: HashMap<SnapshotId, Saved>,
        next: SnapshotId,
        prepared: Vec<Arc<Vec<u8>>>,
        pub truncates: bool,
        pub snap_bytes: usize,
        parked: HashMap<ParkId, Host>,
        /// Host units for parked sessions; 0 turns parking off.
        pub park_budget: usize,
    }

    impl FakeEngine {
        pub fn new(script: Arc<Mutex<Script>>, max_seq: usize, chunk: usize) -> Self {
            Self {
                script,
                max_seq,
                chunk,
                global: Vec::new(),
                pos: 0,
                ring: vec![None; RING],
                snaps: HashMap::new(),
                next: 0,
                prepared: Vec::new(),
                truncates: true,
                snap_bytes: 1 << 20,
                parked: HashMap::new(),
                park_budget: 0,
            }
        }

        fn op(&self, op: Op) {
            self.script.lock().unwrap().ops.push(op);
        }

        pub fn parked_bytes(&self) -> usize {
            self.parked.values().map(Host::bytes).sum()
        }

        pub fn parked_sessions(&self) -> usize {
            self.parked.len()
        }

        /// Global rows from `pos` on are about to be rewritten.
        fn cut(&mut self, pos: usize) {
            self.parked.values_mut().for_each(|h| h.clean = h.clean.min(pos));
        }

        fn push(&mut self, t: u32) {
            if self.pos < self.global.len() {
                self.cut(self.pos);
            }
            self.global.truncate(self.pos);
            self.global.push(t);
            self.ring[self.pos % RING] = Some((self.pos, t));
            self.pos += 1;
            self.check();
        }

        /// Every key the next query may see must be in the ring, with the
        /// token the global layers have at that position.
        fn check(&self) {
            for p in self.pos.saturating_sub(WINDOW - 1)..self.pos {
                assert_eq!(self.ring[p % RING], Some((p, self.global[p])), "local KV of position {p} (pos {})", self.pos);
            }
        }

        fn window_valid(&self, n: usize) -> bool {
            (n.saturating_sub(WINDOW - 1)..n).all(|p| self.ring[p % RING] == Some((p, self.global[p])))
        }
    }

    impl GlimmerBackend for FakeEngine {
        fn max_seq(&self) -> usize {
            self.max_seq
        }
        fn pos(&self) -> usize {
            self.pos
        }
        fn reset(&mut self) -> Result<()> {
            self.op(Op::Reset);
            self.cut(0);
            self.pos = 0;
            self.global.clear();
            self.ring.fill(None);
            Ok(())
        }
        fn prefill_chunk(&self) -> usize {
            self.chunk
        }
        fn prepare_images(&mut self, images: &[PromptImage], cancelled: &dyn Fn() -> bool) -> Result<()> {
            self.prepared.clear();
            for i in images {
                if cancelled() {
                    return Ok(());
                }
                let delay = self.script.lock().unwrap().image_delay;
                std::thread::sleep(delay);
                if i.bytes.starts_with(b"corrupt") {
                    return Err(anyhow!("decoder detail").context(BadInput("image could not be decoded".into())));
                }
                self.prepared.push(i.bytes.clone());
            }
            Ok(())
        }
        fn prefill(&mut self, ids: &[u32], images: &[PromptImage], _rest: usize) -> Result<()> {
            ensure!(!ids.is_empty() && self.pos + ids.len() <= self.max_seq, "bad prefill");
            self.op(Op::Prefill(ids.len()));
            for i in images {
                ensure!(i.start + i.tokens <= ids.len(), "image outside the block");
                ensure!(self.prepared.contains(&i.bytes), "image was never prepared");
                self.script.lock().unwrap().image_bytes.push(i.bytes.to_vec());
            }
            let d = self.script.lock().unwrap().prefill_delay;
            std::thread::sleep(d);
            ids.iter().for_each(|&t| self.push(t));
            Ok(())
        }
        fn generate(&mut self, sampling: Option<SamplingParams>, max_new: usize, stops: &[u32], emit: &mut dyn FnMut(u32) -> bool) -> Result<()> {
            let (reply, delay, burst) = {
                let mut s = self.script.lock().unwrap();
                ensure!(!s.fail_generate, "scripted failure");
                s.prompts.push(self.global[..self.pos].to_vec());
                s.sampling.push(sampling);
                s.ops.push(Op::Generate(self.pos));
                let r = if s.replies.len() > 1 { s.replies.pop_front().unwrap() } else { s.replies[0].clone() };
                (r, s.delay, s.burst.max(1))
            };
            for (i, &t) in reply.iter().cycle().take(max_new).enumerate() {
                if i % burst == 0 {
                    std::thread::sleep(delay);
                }
                {
                    let mut s = self.script.lock().unwrap();
                    s.emitted += 1;
                    if s.cancel.as_ref().is_some_and(|c| c.0 == i) {
                        s.cancel = None;
                    }
                }
                let open = emit(t);
                if !open || stops.contains(&t) || i + 1 == max_new {
                    break;
                }
                self.push(t);
            }
            Ok(())
        }
        fn can_truncate(&self, n: usize) -> bool {
            self.truncates && self.window_valid(n)
        }
        fn truncate(&mut self, n: usize) -> Result<()> {
            ensure!(self.can_truncate(n) && n < self.pos, "cannot truncate to {n}");
            self.op(Op::Truncate(n));
            self.pos = n;
            Ok(())
        }
        fn snapshot_bytes(&self) -> usize {
            self.snap_bytes
        }
        fn snapshot(&mut self) -> Result<SnapshotId> {
            self.op(Op::Snapshot(self.pos));
            self.next += 1;
            self.snaps.insert(self.next, Saved { pos: self.pos, ring: self.ring.clone() });
            Ok(self.next)
        }
        fn can_restore(&self, id: SnapshotId) -> bool {
            self.snaps.contains_key(&id)
        }
        fn restore(&mut self, id: SnapshotId) -> Result<()> {
            let s = &self.snaps[&id];
            (self.pos, self.ring) = (s.pos, s.ring.clone());
            self.op(Op::Restore(self.pos));
            self.check(); // The global rows must still be this prefix's.
            Ok(())
        }
        fn free_snapshot(&mut self, id: SnapshotId) {
            assert!(self.snaps.remove(&id).is_some(), "snapshot freed twice");
            self.op(Op::Free);
        }
        fn parking(&self) -> bool {
            self.park_budget > 0
        }
        fn park_fits(&self, into: Option<ParkId>, protect: Option<ParkId>, snaps: &[SnapshotId], keep: &[usize]) -> bool {
            let old = into.map(|id| &self.parked[&id]);
            let from = old.map_or(0, |h| h.clean.min(h.global.len()).min(self.pos));
            let kept = old.into_iter().flat_map(|h| h.rings.keys().copied()).filter(|p| keep.contains(p) && *p <= from);
            let rings: std::collections::BTreeSet<usize> = kept.chain(snaps.iter().map(|id| self.snaps[id].pos)).chain([self.pos]).collect();
            let held = protect.filter(|p| into != Some(*p)).and_then(|p| self.parked.get(&p)).map_or(0, Host::bytes);
            held + Host::cost(self.pos, rings.into_iter()) <= self.park_budget
        }
        fn park(&mut self, into: Option<ParkId>, snaps: &[SnapshotId], keep: &[usize]) -> Result<Option<ParkedCopy>> {
            ensure!(!self.script.lock().unwrap().fail_park, "scripted park failure");
            let old = into.map(|id| &self.parked[&id]);
            let from = old.map_or(0, |h| h.clean.min(h.global.len()).min(self.pos));
            let mut rings: BTreeMap<usize, _> = BTreeMap::new();
            if let Some(h) = old {
                rings.extend(h.rings.iter().filter(|(p, _)| keep.contains(p) && **p <= from).map(|(p, r)| (*p, r.clone())));
            }
            for id in snaps {
                let s = &self.snaps[id];
                assert!(s.pos <= self.pos, "snapshot past the context");
                rings.insert(s.pos, s.ring.clone());
            }
            rings.insert(self.pos, self.ring.clone());
            let others = self.parked.iter().filter(|(id, _)| Some(**id) != into).map(|(_, h)| h.bytes()).sum::<usize>();
            if others + Host::cost(self.pos, rings.keys().copied()) > self.park_budget {
                return Ok(None);
            }
            let mut global = into.map_or(Vec::new(), |id| self.parked.remove(&id).unwrap().global);
            global.truncate(from);
            global.extend_from_slice(&self.global[from..self.pos]);
            assert_eq!(global, self.global[..self.pos], "rows below {from} changed since the last park");
            let id = into.unwrap_or_else(|| {
                self.next += 1;
                self.next
            });
            let positions: Vec<usize> = rings.keys().copied().collect();
            self.op(Op::Park(self.pos, self.pos - from, positions.clone()));
            self.parked.insert(id, Host { global, rings, clean: self.pos });
            assert!(self.parked_bytes() <= self.park_budget, "over the session budget");
            Ok(Some(ParkedCopy { id, rings: positions }))
        }
        fn restore_parked(&mut self, id: ParkId, pos: usize) -> Result<()> {
            ensure!(!self.script.lock().unwrap().fail_restore_parked, "scripted restore failure");
            self.cut(0);
            let h = self.parked.get_mut(&id).expect("restore of a freed session");
            (self.global, self.ring, self.pos) = (h.global[..pos].to_vec(), h.rings[&pos].clone(), pos);
            h.clean = pos;
            self.op(Op::RestoreParked(pos));
            self.check();
            Ok(())
        }
        fn free_parked(&mut self, id: ParkId) {
            self.parked.remove(&id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fake::{FakeEngine, Op, RING, Script, WINDOW};
    use super::*;
    use crate::server::glimmer_chat::tests::setup;
    use crate::tok::TokenizerExt;
    use std::sync::Mutex;

    fn img(start: usize, tokens: usize, b: u8) -> PromptImage {
        PromptImage { start, tokens, bytes: Arc::new(vec![b]) }
    }

    #[test]
    fn glimmer_shared_prefix_and_plan() {
        let a = [1, 2, 9, 9, 9, 3, 4];
        assert_eq!(shared_prefix((&a, &[]), (&a[..5], &[])), 5);
        // Images: equal ids are not enough, and the cut is at the start.
        let (x, y) = ([img(2, 3, 1)], [img(2, 3, 2)]);
        assert_eq!(shared_prefix((&a, &x), (&a, &x)), 7);
        assert_eq!(shared_prefix((&a, &x), (&a, &y)), 2);
        assert_eq!(shared_prefix((&a, &x), (&a, &[])), 2);
        assert_eq!(shared_prefix((&a, &[]), (&a, &y)), 2);
        assert_eq!(shared_prefix((&a[..4], &[img(2, 3, 1)]), (&a, &x)), 2);
        let never = |_: usize| false;
        assert_eq!(plan_resume(5, 5, 8, never, &[]), Resume::Append(5));
        // The same prompt again: one token is prefilled again.
        assert_eq!(plan_resume(5, 5, 5, |_| true, &[]), Resume::Truncate(4));
        assert_eq!(plan_resume(5, 5, 5, never, &[2, 5]), Resume::Restore(2));
        assert_eq!(plan_resume(9, 5, 8, never, &[2, 5, 7]), Resume::Restore(5));
        assert_eq!(plan_resume(9, 5, 8, never, &[7]), Resume::Reset);
        assert_eq!(plan_resume(0, 0, 8, |_| true, &[]), Resume::Reset);
        assert_eq!(plan_resume(1, 1, 1, |_| true, &[]), Resume::Reset);
    }

    struct Rig {
        tok: Arc<Tokenizer>,
        sp: GlimmerSpecial,
        engine: FakeEngine,
        worker: Worker,
        script: Arc<Mutex<Script>>,
    }

    impl Rig {
        fn new(slots: usize) -> Option<Self> {
            let (tok, _) = setup()?;
            let sp = GlimmerSpecial::from_tokenizer(&tok).unwrap();
            let script = Arc::new(Mutex::new(Script::default()));
            let engine = FakeEngine::new(script.clone(), 8192, 100);
            let park = ParkPolicy { min_len: 100, discard: 50, margin: 4, max_sessions: 4 };
            let opts = WorkerOptions { prefix_cache: true, snapshot_budget: slots << 20, park };
            Some(Self { worker: Worker::new(tok.clone(), sp.clone(), opts), tok, sp, engine, script })
        }

        fn ids(&self, s: &str) -> Vec<u32> {
            self.tok.encode_ids(s, false).unwrap()
        }

        fn job(&self, ids: Vec<u32>, images: Vec<PromptImage>) -> (GlimmerJob, mpsc::UnboundedReceiver<Event>) {
            let (events, rx) = mpsc::unbounded_channel();
            let schemas = Arc::new(ToolSchemas::default());
            let (forced, sampling) = (Vec::new(), None);
            (GlimmerJob { ids, forced, images, max_new_tokens: 5000, sampling, schemas, bad_input: Default::default(), enough: Default::default(), events, queued: Instant::now() }, rx)
        }

        /// Runs a prompt with a scripted reply; checks that the engine saw
        /// exactly the prompt and returns (cached tokens, resume).
        fn turn(&mut self, prompt: &str, reply: Vec<u32>) -> (usize, Resume) {
            let ids = self.ids(prompt);
            self.turn_ids(ids, vec![], reply)
        }

        fn turn_ids(&mut self, ids: Vec<u32>, images: Vec<PromptImage>, reply: Vec<u32>) -> (usize, Resume) {
            self.script.lock().unwrap().replies = [reply.clone()].into();
            let (job, mut rx) = self.job(ids.clone(), images);
            self.worker.run(&mut self.engine, job);
            let mut got = Vec::new();
            let stats = loop {
                match rx.try_recv().unwrap() {
                    Event::Token(t) => got.push(t),
                    Event::Done(s) => break s,
                    Event::Error(e) => panic!("{e}"),
                }
            };
            assert_eq!(got, reply);
            let seen = self.script.lock().unwrap().prompts.last().unwrap().clone();
            if !self.worker.last_spliced {
                assert_eq!(seen, ids);
            }
            assert_eq!(self.engine.pos(), self.worker.history().len());
            assert_eq!(stats.prompt_tokens, seen.len());
            (stats.cached_tokens, self.worker.last_resume)
        }

        fn ops(&self) -> Vec<Op> {
            std::mem::take(&mut self.script.lock().unwrap().ops)
        }
    }

    const SYS: &str = "<|begin_of_text|><|start|>system<|message|>You help.<|eot|>";
    const GEN: &str = "<|start|>assistant";

    fn user(s: &str) -> String {
        format!("<|start|>user<|message|>{s}<|eot|>")
    }

    /// Turns append; a re-rendered reply that means the same is spliced;
    /// edits truncate while the ring allows it and restore when not.
    #[test]
    fn glimmer_worker_resume() {
        let Some(mut r) = Rig::new(4) else { return };
        let p1 = format!("{SYS}{}{GEN}", user("Hi"));
        let reply = " to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>Hello!<|eot|>";
        let ids = r.ids(reply);
        assert_eq!(r.turn(&p1, ids.clone()), (0, Resume::Reset));
        // Everything but the end token is cached.
        let n1 = r.ids(&p1).len() + ids.len() - 1;
        let p2 = format!("{p1}{reply}{}{GEN}", user("More"));
        // The same text in other tokens ("Hel" "lo!").
        let odd = [r.ids(" to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>Hel"), r.ids("lo! <|"), r.ids("x\n<|eot|>")].concat();
        assert_eq!(r.turn(&p2, odd.clone()), (n1, Resume::Append(n1)));
        assert!(!r.worker.last_spliced);
        let n2 = r.ids(&p2).len() + odd.len() - 1;
        let p3 = format!("{p2} to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>Hello! < |x<|eot|>{}{GEN}", user("And?"));
        assert_eq!(r.turn(&p3, ids.clone()), (n2, Resume::Append(n2)));
        assert!(r.worker.last_spliced);
        // The client dropped the reasoning: not the same; cut back.
        let hist = r.worker.history().to_vec();
        let p4 = format!("{p3} to=user<|message|>Hello!<|eot|>{}{GEN}", user("x"));
        let (cached, resume) = r.turn(&p4, ids.clone());
        assert!(matches!(resume, Resume::Truncate(n) if n == cached && n < hist.len()), "{resume:?}");
        // The same prompt again: all but one token reused.
        let n4 = r.ids(&p4).len();
        assert_eq!(r.turn(&p4, ids.clone()), (n4 - 1, Resume::Truncate(n4 - 1)));
        // A long reply wraps the ring: only the snapshot at the prompt's
        // end can bring the local keys back.
        let long = [r.ids(" to=user<|message|>"), vec![500; 2 * RING], r.ids("<|eot|>")].concat();
        let n4 = r.ids(&p4).len();
        assert_eq!(r.turn(&p4, long.clone()).0, n4 - 1);
        assert_eq!(r.turn(&format!("{p4} to=user<|message|>edited<|eot|>{}{GEN}", user("y")), ids.clone()), (n4, Resume::Restore(n4)));
        // A new conversation.
        let (cached, _) = r.turn(&format!("<|begin_of_text|>{}{GEN}", user("other")), ids);
        assert_eq!(cached, 2); // <|begin_of_text|><|start|>
    }

    /// The system prefix is pinned, snapshots stay in budget, and ones past
    /// a divergence are dropped.
    #[test]
    fn glimmer_worker_snapshots() {
        let Some(mut r) = Rig::new(3) else { return };
        let sys = format!("<|begin_of_text|><|start|>system<|message|>{}<|eot|>", "word ".repeat(MIN_PIN));
        let n_sys = r.ids(&sys).len();
        let reply = [r.ids(" to=user<|message|>"), vec![500; 2 * RING], r.ids("<|eot|>")].concat();
        let text = format!(" to=user<|message|>{}<|eot|>", r.tok.decode_ids(&vec![500; 2 * RING], false).unwrap());
        let mut p = format!("{sys}{}{GEN}", user("a"));
        r.turn(&p, reply.clone());
        assert_eq!(r.worker.snapshot_positions(), [n_sys, r.ids(&p).len()]);
        let ops = r.ops();
        assert_eq!(ops.iter().filter(|o| matches!(o, Op::Prefill(n) if *n > 100)).count(), 0);
        for i in 0..4 {
            p = format!("{p}{text}{}{GEN}", user(&format!("q{i}")));
            let (cached, resume) = r.turn(&p, reply.clone());
            assert_eq!(resume, Resume::Append(cached));
        }
        let snaps = r.worker.snapshot_positions();
        assert_eq!((snaps.len(), snaps[0]), (3, n_sys));
        assert!(r.ops().iter().all(|o| !matches!(o, Op::Reset)));
        // Another session with the same system prompt.
        let (cached, resume) = r.turn(&format!("{sys}{}{GEN}", user("new session")), reply.clone());
        assert_eq!((cached, resume), (n_sys, Resume::Restore(n_sys)));
        assert_eq!(r.worker.snapshot_positions().len(), 2);
        // No budget: no snapshots, a reset instead.
        let Some(mut r) = Rig::new(0) else { return };
        r.turn(&p, reply.clone());
        assert_eq!(r.turn(&format!("{sys}{}{GEN}", user("b")), reply).1, Resume::Reset);
        assert!(!r.ops().iter().any(|o| matches!(o, Op::Snapshot(_))));
    }

    /// Randomized conversations (edits, retries, branches): the fake checks
    /// that every key the window needs is the right one, the rig that the
    /// model saw exactly the prompt.
    #[test]
    fn glimmer_worker_random_resume() {
        use rand::{Rng, SeedableRng};
        for slots in [0, 1, 2, 4] {
            let Some(mut r) = Rig::new(slots) else { return };
            let mut g = rand::rngs::StdRng::seed_from_u64(slots as u64);
            let mut convs: Vec<Vec<u32>> = vec![r.ids(SYS)];
            let mut kinds = [0usize; 4];
            for _ in 0..300 {
                let newest = convs.len() - 1;
                let mut p = convs[if g.gen_bool(0.5) { newest } else { g.gen_range(0..=newest) }].clone();
                if g.gen_bool(0.4) && p.len() > 1 {
                    // Anywhere, or inside the last reply.
                    let from = if g.gen_bool(0.5) { 1 } else { p.len().saturating_sub(RING).max(1) };
                    p.truncate(g.gen_range(from..p.len()));
                }
                p.extend((0..g.gen_range(1..40)).map(|_| g.gen_range(100..110)));
                let n = [1, 5, WINDOW, RING + 3][g.gen_range(0..4)];
                let mut reply: Vec<u32> = (0..n).map(|_| g.gen_range(100..110)).collect();
                reply.push(r.sp.eot);
                let (cached, resume) = r.turn_ids(p.clone(), vec![], reply.clone());
                assert_eq!(cached, resume.cached());
                kinds[match resume {
                    Resume::Append(_) => 0,
                    Resume::Truncate(_) => 1,
                    Resume::Restore(_) => 2,
                    Resume::Reset => 3,
                    Resume::Parked(_) => unreachable!("parking is off"),
                }] += 1;
                assert!(r.worker.snapshot_positions().len() <= slots);
                convs.push([p, reply].concat());
                convs.retain(|c| c.len() < 4000);
                if convs.len() > 4 {
                    convs.remove(0);
                }
            }
            eprintln!("slots {slots}: append {} truncate {} restore {} reset {}", kinds[0], kinds[1], kinds[2], kinds[3]);
            assert!(kinds[0] > 0 && kinds[1] > 0 && (slots == 0) == (kinds[2] == 0));
        }
    }

    /// A conversation with `system` and one long user message.
    fn start(r: &Rig, system: &str, word: &str, n: usize) -> Vec<u32> {
        r.ids(&format!("<|begin_of_text|><|start|>system<|message|>{system}<|eot|>{}{GEN}", user(&format!("{word} ").repeat(n))))
    }

    fn sessions(slots: usize, budget: usize) -> Option<Rig> {
        let mut r = Rig::new(slots)?;
        r.engine.park_budget = budget;
        Some(r)
    }

    fn parks(ops: &[Op]) -> Vec<(usize, usize, Vec<usize>)> {
        ops.iter().filter_map(|o| if let Op::Park(a, b, c) = o { Some((*a, *b, c.clone())) } else { None }).collect()
    }

    /// Two conversations and a title request in turns: each comes back from host memory, parking again copies only the
    /// new rows, the title is not kept, and a prompt that leaves at the last prompt's end finds the copy there.
    #[test]
    fn glimmer_worker_sessions() {
        let Some(mut r) = sessions(4, 100_000) else { return };
        let end = r.sp.eot;
        // A reply that parses as one, so a different next turn is not taken for its re-rendering.
        let answer = [r.ids(" to=user<|message|>"), vec![500; 200]].concat();
        let reply = [answer.clone(), vec![end]].concat();
        let n = answer.len();
        let a1 = start(&r, "You help.", "alpha", 600);
        let title = start(&r, "Name it.", "title", 5);
        let b1 = start(&r, "Other.", "beta", 700);
        r.turn_ids(a1.clone(), vec![], reply.clone());
        let a_end = a1.len() + n;
        r.ops();
        // The title would lose A: it is parked, with copies at its prompt's end and its end.
        let (cached, resume) = r.turn_ids(title.clone(), vec![], vec![end]);
        assert!(cached < 10, "{resume:?}");
        assert_eq!(parks(&r.ops()), [(a_end, a_end, vec![a1.len(), a_end])]);
        // A continues; the title is too short to keep.
        let next = |prev: &[u32], r: &Rig| [prev, &reply, &r.ids(&format!("{}{GEN}", user("more")))].concat();
        let a2 = next(&a1, &r);
        assert_eq!(r.turn_ids(a2.clone(), vec![], reply.clone()), (a_end, Resume::Parked(a_end)));
        assert_eq!((r.worker.parked().len(), parks(&r.ops())), (1, vec![]));
        // B loses A: only A's new rows are copied.
        let a_end2 = a2.len() + n;
        r.turn_ids(b1.clone(), vec![], reply.clone());
        assert_eq!(parks(&r.ops()), [(a_end2, a_end2 - a_end, vec![a2.len(), a_end2])]);
        // A again, leaving its history at the last prompt's end (the reply was dropped).
        let mut edit = a2.clone();
        edit.extend(r.ids(&format!("{}{GEN}", user("instead"))));
        assert_eq!(r.turn_ids(edit.clone(), vec![], reply.clone()), (a2.len(), Resume::Parked(a2.len())));
        assert_eq!(r.worker.parked().len(), 2);
        // B again, then A once more.
        let b2 = next(&b1, &r);
        assert_eq!(r.turn_ids(b2, vec![], reply.clone()).0, b1.len() + n);
        assert_eq!(r.turn_ids(next(&edit, &r), vec![], reply.clone()).0, edit.len() + n);
        assert_eq!(r.worker.parked().len(), 2);
        // A re-rendered reply of a parked session is spliced there too.
        r.turn_ids(title, vec![], vec![end]);
        let said = " to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>Hello! < |x<|eot|>";
        let c1 = start(&r, "Third.", "gamma", 500);
        let odd = [r.ids(" to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>Hel"), r.ids("lo! <|"), r.ids("x\n<|eot|>")].concat();
        r.turn_ids(c1.clone(), vec![], odd.clone());
        r.turn_ids(b1, vec![], reply.clone());
        let c2 = [&c1[..], &r.ids(said), &r.ids(&format!("{}{GEN}", user("more")))].concat();
        let (cached, resume) = r.turn_ids(c2, vec![], reply);
        assert_eq!((cached, resume), (c1.len() + odd.len() - 1, Resume::Parked(c1.len() + odd.len() - 1)));
        assert!(r.worker.last_spliced);
    }

    /// The budget holds the most recently used; failures and cancellations leave parked sessions usable.
    #[test]
    fn glimmer_worker_session_budget_and_errors() {
        // Room for two sessions of ~1400 tokens (rows plus two ring copies of 63), not three.
        let Some(mut r) = sessions(4, 3400) else { return };
        let end = vec![r.sp.eot];
        let p: Vec<Vec<u32>> = ["alpha", "beta", "gamma"].iter().map(|w| start(&r, w, w, 1400)).collect();
        let more = |r: &Rig, i: usize| [&p[i][..], &[r.sp.eot], &r.ids(&format!("{}{GEN}", user("more")))].concat();
        for x in &p {
            r.turn_ids(x.clone(), vec![], end.clone());
        }
        // Alpha and beta are parked, gamma is live. Loading alpha parks gamma, which evicts beta.
        assert_eq!(r.worker.parked().len(), 2);
        let (cached, resume) = r.turn_ids(more(&r, 0), vec![], end.clone());
        assert_eq!(resume, Resume::Parked(cached), "{resume:?}");
        assert!(cached >= p[0].len());
        assert!(r.engine.parked_bytes() <= 3400);
        assert_eq!(r.engine.parked_sessions(), r.worker.parked().len());
        assert!(r.turn_ids(more(&r, 1), vec![], end.clone()).0 < 100, "beta was evicted");
        // A failed request leaves the parked sessions.
        let held = r.worker.parked();
        r.script.lock().unwrap().fail_generate = true;
        let (job, mut rx) = r.job(more(&r, 1), vec![]);
        r.worker.run(&mut r.engine, job);
        assert!(matches!(rx.try_recv(), Ok(Event::Error(_))));
        r.script.lock().unwrap().fail_generate = false;
        assert_eq!(r.worker.parked(), held);
        let again = [more(&r, 0), r.ids(&format!("{}{GEN}", user("again")))].concat();
        let (cached, resume) = r.turn_ids(again, vec![], end.clone());
        assert_eq!(resume, Resume::Parked(cached));
        // A failed park costs the parked copy, not the request.
        r.script.lock().unwrap().fail_park = true;
        r.turn_ids(p[2].clone(), vec![], end.clone());
        r.script.lock().unwrap().fail_park = false;
        assert_eq!(r.engine.parked_sessions(), r.worker.parked().len());
        // A failed restore drops that session and the prompt is read instead.
        r.turn_ids(p[1].clone(), vec![], end.clone());
        r.script.lock().unwrap().fail_restore_parked = true;
        let n = r.worker.parked().len();
        let back = more(&r, 2);
        assert_eq!(r.turn_ids(back, vec![], end.clone()), (0, Resume::Reset));
        r.script.lock().unwrap().fail_restore_parked = false;
        assert!(r.worker.parked().len() <= n && r.engine.parked_sessions() == r.worker.parked().len());
        r.turn_ids(more(&r, 2), vec![], end.clone());
        // No budget: no parking.
        let Some(mut r) = sessions(4, 0) else { return };
        r.turn_ids(p[0].clone(), vec![], end.clone());
        r.turn_ids(p[1].clone(), vec![], end.clone());
        assert!(r.turn_ids(p[0].clone(), vec![], end).0 < 100 && r.worker.parked().is_empty());
    }

    /// A session larger than the whole budget is given up on: the others stay.
    #[test]
    fn glimmer_worker_session_too_large_for_the_budget() {
        let Some(mut r) = sessions(4, 3400) else { return };
        let end = vec![r.sp.eot];
        let a = start(&r, "A.", "alpha", 600);
        let b = start(&r, "B.", "beta", 600);
        let huge = start(&r, "C.", "gamma", 5000);
        r.turn_ids(a.clone(), vec![], end.clone());
        r.turn_ids(b.clone(), vec![], end.clone());
        r.turn_ids(huge, vec![], end.clone());
        assert_eq!(r.worker.parked().len(), 2);
        // Loses the large one.
        r.turn_ids(start(&r, "Name it.", "title", 5), vec![], end.clone());
        assert_eq!(r.worker.parked().len(), 2, "parked sessions evicted for one that can never fit");
        let more = [&a[..], &end, &r.ids(&format!("{}{GEN}", user("more")))].concat();
        assert!(r.turn_ids(more, vec![], end).0 >= a.len());
    }

    /// The session about to be loaded stays; the others are not evicted for a context that cannot fit beside it.
    #[test]
    fn glimmer_worker_session_too_large_beside_the_one_to_load() {
        let Some(mut r) = sessions(4, 7000) else { return };
        let end = vec![r.sp.eot];
        let more = |r: &Rig, p: &[u32]| [p, &[r.sp.eot], &r.ids(&format!("{}{GEN}", user("more")))].concat();
        let a = start(&r, "A.", "alpha", 2500);
        let b = start(&r, "B.", "beta", 600);
        let c = start(&r, "C.", "gamma", 5000);
        r.turn_ids(a.clone(), vec![], end.clone());
        r.turn_ids(b.clone(), vec![], end.clone());
        r.turn_ids(c, vec![], end.clone());
        assert_eq!(r.worker.parked().len(), 2);
        // Loading A loses C, which fits alone but not beside A.
        let (cached, resume) = r.turn_ids(more(&r, &a), vec![], end.clone());
        assert_eq!(resume, Resume::Parked(cached));
        assert_eq!(r.worker.parked().len(), 2, "a session evicted for nothing");
        assert!(r.turn_ids(more(&r, &b), vec![], end).0 >= b.len());
    }

    /// Interleaved clients with edits, retries, forks, failures and cancellations, at several budgets: the model sees
    /// exactly the prompt, the fake checks the KV rows after every load and park, and the budget holds.
    #[test]
    fn glimmer_worker_random_resume_interleaved() {
        use rand::{Rng, SeedableRng};
        const CLIENTS: usize = 4;
        for (seed, slots, budget) in [(1, 4, 100_000), (2, 4, 6000), (3, 1, 2500), (4, 0, 20_000), (5, 2, 900), (6, 4, 100_000)] {
            let Some(mut r) = sessions(slots, budget) else { return };
            let mut g = rand::rngs::StdRng::seed_from_u64(seed);
            // Two clients share a preamble, two do not.
            let heads: Vec<Vec<u32>> = ["S", "S", "other", "title"].iter().map(|s| r.ids(&format!("<|begin_of_text|><|start|>system<|message|>{}<|eot|>", s.repeat(if *s == "title" { 1 } else { 400 })))).collect();
            let mut convs: Vec<Vec<Vec<u32>>> = heads.iter().map(|h| vec![h.clone()]).collect();
            let (mut parked, mut hits, mut errors) = (0, 0, 0);
            for _ in 0..600 {
                let c = g.gen_range(0..CLIENTS);
                let newest = convs[c].len() - 1;
                let mut p = convs[c][if g.gen_bool(0.7) { newest } else { g.gen_range(0..=newest) }].clone();
                if g.gen_bool(0.25) && p.len() > 1 {
                    let from = if g.gen_bool(0.5) { 1 } else { p.len().saturating_sub(2 * RING).max(1) };
                    p.truncate(g.gen_range(from..p.len()));
                }
                let words = if c == 3 { 5 } else { 150 };
                p.extend((0..g.gen_range(1..words)).map(|_| g.gen_range(100..110)));
                let n = [1, 5, WINDOW, RING + 3, 400][g.gen_range(0..5)];
                let mut reply: Vec<u32> = (0..n).map(|_| g.gen_range(100..110)).collect();
                reply.push(r.sp.eot);
                let fault = g.gen_range(0..24);
                {
                    let mut s = r.script.lock().unwrap();
                    (s.fail_generate, s.fail_park, s.fail_restore_parked) = (fault == 0, fault == 1, fault == 2);
                    s.replies = [reply.clone()].into();
                }
                let (job, mut rx) = r.job(p.clone(), vec![]);
                if fault == 3 {
                    let at = g.gen_range(0..reply.len());
                    r.script.lock().unwrap().cancel = Some((at, rx));
                    r.worker.run(&mut r.engine, job);
                    r.script.lock().unwrap().cancel = None;
                } else {
                    r.worker.run(&mut r.engine, job);
                    let mut failed = false;
                    while let Ok(e) = rx.try_recv() {
                        failed |= matches!(e, Event::Error(_));
                    }
                    if failed {
                        errors += 1;
                    } else {
                        // Spliced replies are the generated ids in place of text that means the same.
                        if !r.worker.last_spliced {
                            assert_eq!(r.script.lock().unwrap().prompts.last().unwrap(), &p);
                        }
                        hits += matches!(r.worker.last_resume, Resume::Parked(_)) as usize;
                    }
                }
                assert_eq!(r.engine.pos(), r.worker.history().len());
                assert!(r.engine.parked_bytes() <= budget);
                assert_eq!(r.engine.parked_sessions(), r.worker.parked().len());
                assert!(r.worker.parked().len() <= 4);
                parked += r.ops().iter().filter(|o| matches!(o, Op::Park(..))).count();
                convs[c].push([p, reply].concat());
                convs[c].retain(|x| x.len() < 3000);
                if convs[c].is_empty() {
                    convs[c].push(heads[c].clone());
                }
                if convs[c].len() > 3 {
                    convs[c].remove(0);
                }
            }
            eprintln!("seed {seed} slots {slots} budget {budget}: {parked} parks, {hits} parked resumes, {errors} errors");
            assert!(errors > 0 && (budget < 2000 || (parked > 0 && hits > 0)), "{parked} {hits} {errors}");
        }
    }

    #[test]
    fn glimmer_worker_images() {
        let Some(mut r) = Rig::new(4) else { return };
        let p = r.sp.patch;
        let ids = [vec![1; 90], vec![p; 250], vec![2; 5]].concat();
        let end = vec![r.sp.eot];
        assert_eq!(r.turn_ids(ids.clone(), vec![img(90, 250, 1)], end.clone()).0, 0);
        // The image is one block although it is longer than a chunk.
        assert!(r.ops().contains(&Op::Prefill(340)));
        let more = [ids.clone(), vec![3; 4]].concat();
        assert_eq!(r.turn_ids(more.clone(), vec![img(90, 250, 1)], end.clone()).0, 345);
        // Same ids, another picture: nothing of it is reused.
        let (cached, _) = r.turn_ids(more, vec![img(90, 250, 2)], end.clone());
        assert!(cached <= 90);
        // A prompt that ends in its image is never resumed inside it.
        let cut = ids[..340].to_vec();
        assert!(r.turn_ids(cut, vec![img(90, 250, 2)], end).0 <= 90);
        assert_eq!(r.script.lock().unwrap().image_bytes, [[1], [2], [2]]);
    }

    /// Parked sessions of equal text and different pictures stay apart.
    #[test]
    fn glimmer_worker_sessions_images() {
        let Some(mut r) = sessions(4, 100_000) else { return };
        let p = r.sp.patch;
        let ids = [vec![1; 90], vec![p; 250], vec![2; 200]].concat();
        let other = [vec![7; 300]].concat();
        let end = vec![r.sp.eot];
        let more = |n: u32| [&ids[..], &end, &[n; 4]].concat();
        for pic in [1, 2] {
            r.turn_ids(ids.clone(), vec![img(90, 250, pic)], end.clone());
            r.turn_ids(other.clone(), vec![], end.clone());
        }
        // Both pictures' sessions and the text one.
        assert_eq!(r.worker.parked().len(), 3);
        // Each picture finds its own session, the older one first.
        for pic in [1, 2] {
            let (cached, _) = r.turn_ids(more(10 + pic as u32), vec![img(90, 250, pic)], end.clone());
            assert!(cached >= ids.len(), "picture {pic}: {cached}");
            r.turn_ids(other.clone(), vec![], end.clone());
        }
        // A third picture reuses the text before it only.
        assert!(r.turn_ids(more(20), vec![img(90, 250, 3)], end).0 <= 90);
        assert_eq!(r.script.lock().unwrap().image_bytes, [[1], [2], [3]]);
    }

    /// An image that does not decode fails its own request only: the cached
    /// conversation, its snapshots and the reply splice stay as they were.
    #[test]
    fn glimmer_worker_bad_image_keeps_cache() {
        let Some(mut r) = Rig::new(4) else { return };
        let p = r.sp.patch;
        let end = vec![r.sp.eot];
        let good = [vec![1; 90], vec![p; 50], vec![2; 600]].concat();
        r.turn_ids(good.clone(), vec![img(90, 50, 1)], end.clone());
        let (hist, snaps) = (r.worker.history().to_vec(), r.worker.snapshot_positions());
        assert!(!snaps.is_empty());
        r.ops();
        let corrupt = |start, tokens| PromptImage { start, tokens, bytes: Arc::new(b"corrupt".to_vec()) };
        // The next turn, an edit further back, and another conversation.
        for (ids, images) in [
            ([good.clone(), vec![3; 4], vec![p; 7], vec![4; 2]].concat(), vec![img(90, 50, 1), corrupt(744, 7)]),
            ([vec![1; 90], vec![p; 50], vec![p; 7], vec![4; 2]].concat(), vec![img(90, 50, 1), corrupt(140, 7)]),
            ([vec![9; 5], vec![p; 7], vec![4; 2]].concat(), vec![corrupt(5, 7)]),
        ] {
            let (job, mut rx) = r.job(ids, images);
            let bad = job.bad_input.clone();
            r.worker.run(&mut r.engine, job);
            assert!(matches!(rx.try_recv(), Ok(Event::Error(_))) && bad.load(Ordering::Acquire));
            assert_eq!((r.worker.history(), r.worker.snapshot_positions()), (&hist[..], snaps.clone()));
            assert_eq!((r.ops(), r.engine.pos()), (vec![], hist.len()));
        }
        // The conversation goes on from the cache; the image is not prepared again.
        let next = [good, vec![3; 4]].concat();
        assert_eq!(r.turn_ids(next, vec![img(90, 50, 1)], end), (740, Resume::Append(740)));
        assert_eq!(r.script.lock().unwrap().image_bytes, [[1]]);
    }

    /// Cancelled in prefill, while queued and during decoding; failures.
    /// The state stays right for the next prompt.
    #[test]
    fn glimmer_worker_cancel_and_errors() {
        let Some(mut r) = Rig::new(4) else { return };
        let long = vec![7u32; 1000];
        let end = vec![r.sp.eot];
        r.script.lock().unwrap().replies = [end.clone()].into();
        // Gone while queued: the engine isn't touched.
        let (job, rx) = r.job(long.clone(), vec![]);
        drop(rx);
        r.worker.run(&mut r.engine, job);
        assert!(r.ops().is_empty());
        // Gone during prefill: the rest isn't fed, what was is reused.
        r.script.lock().unwrap().prefill_delay = std::time::Duration::from_millis(20);
        let (job, rx) = r.job(long.clone(), vec![]);
        let t = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            drop(rx);
        });
        r.worker.run(&mut r.engine, job);
        t.join().unwrap();
        let fed = r.worker.history().len();
        assert!((100..1000).contains(&fed), "{fed}");
        assert!(!r.ops().iter().any(|o| matches!(o, Op::Generate(_))));
        r.script.lock().unwrap().prefill_delay = Default::default();
        assert_eq!(r.turn_ids(long.clone(), vec![], end.clone()).0, fed);
        // An engine error: reported, state cleared, the next prompt works.
        r.script.lock().unwrap().fail_generate = true;
        let (job, mut rx) = r.job([long.clone(), vec![8]].concat(), vec![]);
        r.worker.run(&mut r.engine, job);
        assert!(matches!(rx.try_recv(), Ok(Event::Error(e)) if e.contains("scripted")));
        assert!(r.worker.history().is_empty() && r.worker.snapshot_positions().is_empty() && r.engine.pos() == 0);
        r.script.lock().unwrap().fail_generate = false;
        assert_eq!(r.turn_ids(long, vec![], end), (0, Resume::Reset));
        // Too long: an error, not a panic.
        let (job, mut rx) = r.job(vec![7; 8192], vec![]);
        r.worker.run(&mut r.engine, job);
        assert!(matches!(rx.try_recv(), Ok(Event::Error(_))));
    }

    #[test]
    fn glimmer_turn_boundaries() {
        let Some(r) = Rig::new(1) else { return };
        let end = |s: &str| turn_end(&r.ids(s), &r.sp);
        let a = " to=self<|message|>x<|eom|>";
        assert_eq!(end(&format!("{a}<|start|>user<|message|>y<|eot|>")), Some(r.ids(a).len()));
        let b = format!("{a}<|start|>assistant to=user<|message|>y<|eot|>");
        assert_eq!(end(&format!("{b}<|start|>assistant to=user<|message|>z<|eot|>")), Some(r.ids(&b).len()));
        assert_eq!(end(" to=self<|message|>x"), None);
        let sys = format!("{SYS}<|start|>developer<|message|>d<|eot|>");
        assert_eq!(system_prefix_len(&r.ids(&format!("{sys}{}", user("u"))), &r.sp), r.ids(&sys).len());
        assert_eq!(system_prefix_len(&r.ids(&user("u")), &r.sp), 0);
        assert_eq!(system_prefix_len(&r.ids("<|begin_of_text|><|start|>system<|message|>open"), &r.sp), 0);
    }

    /// Review repro: a snapshot is an optimization; failing to take one (device memory) must not fail the request.
    #[test]
    fn review_failed_snapshot_does_not_fail_the_request() {
        struct NoRoom(FakeEngine);
        impl GlimmerBackend for NoRoom {
            fn max_seq(&self) -> usize { self.0.max_seq() }
            fn pos(&self) -> usize { self.0.pos() }
            fn reset(&mut self) -> Result<()> { self.0.reset() }
            fn prefill_chunk(&self) -> usize { self.0.prefill_chunk() }
            fn prefill(&mut self, ids: &[u32], images: &[PromptImage], rest: usize) -> Result<()> { self.0.prefill(ids, images, rest) }
            fn generate(&mut self, s: Option<SamplingParams>, n: usize, stops: &[u32], emit: &mut dyn FnMut(u32) -> bool) -> Result<()> {
                self.0.generate(s, n, stops, emit)
            }
            fn snapshot_bytes(&self) -> usize { self.0.snapshot_bytes() }
            fn snapshot(&mut self) -> Result<SnapshotId> { Err(anyhow!("out of device memory")) }
        }
        let Some(mut r) = Rig::new(4) else { return };
        r.script.lock().unwrap().replies = [vec![r.sp.eot]].into();
        let (job, mut rx) = r.job(vec![7; 50], vec![]);
        let mut e = NoRoom(FakeEngine::new(r.script.clone(), 8192, 100));
        r.worker.run(&mut e, job);
        let first = rx.try_recv().unwrap();
        assert!(matches!(first, Event::Token(_)), "{}", match first { Event::Error(e) => e, _ => "done".into() });
    }
}
