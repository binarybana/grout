//! Prefix snapshots (PLAN_NEXT §F.2): the recurrent state after `pos`
//! tokens, so a prompt that shares only part of the cached prefix (an edited
//! history, a regenerated or aborted turn, a new session with the same
//! system prompt) resumes at the last snapshot before the divergence instead
//! of re-prefilling from position 0. A child module of `engine.rs` (it reads
//! the engine's states).
//!
//! What a snapshot holds (the current-parity half of every ping-pong state,
//! ~64 MiB): per GDN layer `S` (2 MiB f32) and the conv history; per QSA
//! layer the indexer-key tail of the unfinished group; the PLE `gvn`
//! history; the last row's logits (so a snapshot at a prompt's end can
//! sample without feeding anything); the MTP draft layer's pending `H` and
//! its cache's indexer tail; and on the host the parity, lengths, the MTP
//! cache's length / parity / stale flag and the `StepParams` position words.
//! QSA K/V, pooled keys and the MTP layer's K/V are position-indexed: rows
//! past a restored position are rewritten before anything reads them, and
//! rows before it are only ever written by the history the snapshot belongs
//! to. Engram rows depend on the token history only.
//!
//! Validity: every kept snapshot describes a prefix of the current
//! `history`, with the K/V rows before it untouched since it was taken.
//! Restoring to `p` (or a reset) drops the snapshots past `p`, whose K/V the
//! next prefill overwrites, so the snapshots always form a chain on the
//! cached tokens.
//!
//! Copies: `take` copies the state into one device staging buffer on the
//! engine stream (~0.1 ms) and from there to a pinned host slot on a side
//! stream (~3 ms, overlapping whatever runs next). The staging buffer keeps
//! the most recent snapshot on the device: restoring it is a D2D copy, any
//! other an H2D copy from its slot. At most `max` snapshots (pinned host
//! slots) are kept, LRU, except one pinned snapshot (the system-prompt
//! prefix of agent sessions) that only invalidation drops.

use super::Qwen4Engine;
use crate::qwen4::config::{GDN_CONV, GDN_DK, GDN_DV, GDN_QKV, GDN_V_HEADS, IDX_DIM, IDX_RATIO, RESID};
use crate::qwen4::ple::PLE_HIST;
use crate::qwen4::sample::VOCAB_PAD;
use crate::qwen4::{Alloc, D, dptr};
use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::cuda_core::{Event, PinnedHostBuffer, Stream, memcpy_dtod_async, memcpy_dtoh_async, memcpy_htod_async};
use cutile::tensor::Tensor;
use std::sync::Arc;
use std::time::Instant;

/// Snapshots kept by default (`GROUT_QWEN4_SNAPSHOTS` overrides; ~64 MiB
/// of pinned host memory each).
pub const SNAPSHOTS_DEFAULT: usize = 6;
/// Interior snapshots of a long prefill: one after every this many fed
/// tokens (`GROUT_QWEN4_SNAP_EVERY`, 0 = none), when at least half as many
/// follow. A multiple of every prefill chunk, so it never changes the chunk
/// boundaries.
const SNAP_EVERY_DEFAULT: usize = 8192;
/// A pinned (system-prefix) mark is only taken this far into the prompt
/// (shorter prefixes cost little to re-prefill; Inkling's rule).
pub const PREFIX_MARK_MIN: usize = 512;

/// Device / pinned bytes of one snapshot (fit check: the staging buffer).
pub(super) fn snapshot_bytes(num_gdn: usize, num_qsa: usize, mtp: bool) -> usize {
    let f = size_of::<f32>();
    num_gdn * (GDN_V_HEADS * GDN_DK * GDN_DV + (GDN_CONV - 1) * GDN_QKV) * f
        + num_qsa * IDX_RATIO * IDX_DIM * f
        + PLE_HIST * RESID * f
        + VOCAB_PAD * f
        + if mtp { (RESID + IDX_RATIO * IDX_DIM) * f } else { 0 }
}

/// `GROUT_QWEN4_SNAP_EVERY` (tokens, 0 = off).
fn snap_every() -> usize {
    std::env::var("GROUT_QWEN4_SNAP_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(SNAP_EVERY_DEFAULT)
}

/// `GROUT_QWEN4_SNAPSHOTS` over `fallback`.
pub fn snapshots_from_env(fallback: usize) -> usize {
    std::env::var("GROUT_QWEN4_SNAPSHOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

/// Where a prompt continues against the caches ([`plan_resume`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resume {
    /// The prompt extends the cached tokens: feed from here.
    Append(usize),
    /// Restore the snapshot at this position, feed from there.
    Restore(usize),
    /// Nothing reusable: reset and prefill everything.
    Reset,
}

impl Resume {
    /// Prompt tokens that are not fed again.
    pub fn cached(&self) -> usize {
        match *self {
            Resume::Append(p) | Resume::Restore(p) => p,
            Resume::Reset => 0,
        }
    }
}

/// Where prompt `ids` continues, given the cached tokens `history` and the
/// snapshot positions `snaps` (each a prefix of `history`): append when the
/// prompt extends the cache, else the latest snapshot inside the common
/// prefix (a snapshot at the prompt's very end is fine: it holds the
/// logits), else reset.
pub fn plan_resume(history: &[u32], snaps: &[usize], ids: &[u32]) -> Resume {
    let lcp = history.iter().zip(ids).take_while(|(a, b)| a == b).count();
    if !history.is_empty() && lcp == history.len() && ids.len() > lcp {
        return Resume::Append(lcp);
    }
    match snaps.iter().copied().filter(|&p| p > 0 && p <= lcp).max() {
        Some(p) => Resume::Restore(p),
        None => Resume::Reset,
    }
}

/// A position in a prompt to snapshot at ([`Qwen4Engine::prefill_prompt`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapMark {
    pub pos: usize,
    /// Keep it outside the LRU limit (the system prompt + tools of an agent
    /// client: new sessions start there). Taken only at `pos >=
    /// PREFIX_MARK_MIN`.
    pub pin: bool,
}

/// What [`Qwen4Engine::prefill_prompt`] did.
#[derive(Debug, Clone, PartialEq)]
pub struct Prefilled {
    pub resume: Resume,
    /// Tokens fed.
    pub fed: usize,
    /// Positions snapshotted.
    pub taken: Vec<usize>,
    /// Time of the restore / reset (stream-ordered copies, so mostly host
    /// work; the copies overlap the prefill).
    pub restore_ms: f64,
}

/// Host-side state of a snapshot (the device bytes are in its slot).
struct Snap {
    pos: usize,
    parity: usize,
    /// MTP layer: rows, cache length, cache parity, stale.
    mtp: Option<(usize, usize, usize, bool)>,
    /// `StepParams` `pos0`, `t`, `count` of the chunk that produced the
    /// logits (the sampling noise key).
    step: (i32, i32, i32),
    slot: usize,
    pinned: bool,
    used: u64,
}

/// The engine's snapshot store.
pub(super) struct Snaps {
    max: usize,
    bytes: usize,
    /// Staging buffer `[bytes]` u8: the most recent snapshot (`dev_pos`).
    dev: Option<D<u8>>,
    dev_pos: Option<usize>,
    /// Pinned host slots and the event recorded after each one's D2H.
    slots: Vec<(PinnedHostBuffer<u8>, Event)>,
    free: Vec<usize>,
    /// The slot whose D2H read the staging buffer last.
    last_d2h: Option<usize>,
    side: Option<Arc<Stream>>,
    list: Vec<Snap>,
    tick: u64,
}

impl Snaps {
    /// `max` = 0: snapshots off (no staging buffer).
    pub(super) fn new(stream: &Arc<Stream>, max: usize, bytes: usize) -> Result<Self> {
        let dev = if max > 0 { Some(Alloc::new(stream).zeros::<u8>(&[bytes])?) } else { None };
        Ok(Self {
            max,
            bytes,
            dev,
            dev_pos: None,
            slots: Vec::new(),
            free: Vec::new(),
            last_d2h: None,
            side: None,
            list: Vec::new(),
            tick: 0,
        })
    }

    /// Drops the snapshots past `pos` (their K/V rows will be rewritten).
    pub(super) fn drop_after(&mut self, pos: usize) {
        let (keep, gone): (Vec<Snap>, Vec<Snap>) = std::mem::take(&mut self.list).into_iter().partition(|s| s.pos <= pos);
        self.list = keep;
        for s in gone {
            self.free.push(s.slot);
        }
        if self.dev_pos.is_some_and(|p| p > pos) {
            self.dev_pos = None;
        }
    }

    fn touch(&mut self, i: usize) {
        self.tick += 1;
        self.list[i].used = self.tick;
    }
}

impl Drop for Snaps {
    fn drop(&mut self) {
        // D2H copies in flight write the pinned slots freed after this.
        if let Some(s) = &self.side {
            let _ = s.synchronize();
        }
    }
}

/// `(device pointer, bytes)` of all of `t`.
fn span<T: cutile::DType>(t: &Tensor<T>) -> (u64, usize) {
    (dptr(t), t.size() * size_of::<T>())
}

impl Qwen4Engine {
    /// Whether snapshots are on (`LoadOpts::snapshots` > 0).
    pub fn snapshots_on(&self) -> bool {
        self.snap.max > 0
    }

    /// Positions with a snapshot (each a prefix of `cached_tokens()`), oldest
    /// first.
    pub fn snapshot_positions(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.snap.list.iter().map(|s| s.pos).collect();
        v.sort_unstable();
        v
    }

    /// The snapshot also kept on the device (the most recent one taken), if
    /// still valid: restoring it is a D2D copy.
    pub fn staged_snapshot(&self) -> Option<usize> {
        self.snap.dev_pos
    }

    /// The pinned snapshot's position, if any.
    pub fn pinned_snapshot(&self) -> Option<usize> {
        self.snap.list.iter().find(|s| s.pinned).map(|s| s.pos)
    }

    /// Where [`Self::prefill_prompt`] would continue for `ids`, without
    /// changing anything (callers that must know which prompt tokens are fed
    /// again, e.g. images).
    pub fn resume_point(&self, ids: &[u32]) -> Resume {
        let snaps = self.snapshot_positions();
        // Images: same tokens are not the same image (`engine_vision.rs`).
        self.vision_clamp_resume(ids, plan_resume(&self.history, &snaps, ids), &snaps)
    }

    /// The live halves of every snapshotted state, in snapshot order.
    fn snap_pieces(&self) -> Vec<(u64, usize)> {
        let mut v = Vec::with_capacity(2 * self.gdn.len() + self.qsa.len() + 4);
        for s in &self.gdn {
            v.push(span(&s.s[s.cur]));
            v.push(span(&s.conv[s.cur]));
        }
        for c in &self.qsa {
            v.push(span(&c.ik_tail[c.cur]));
        }
        v.push(span(&self.ple.hist[self.ple.cur]));
        v.push(span(&self.b.logits_pad));
        if let Some(st) = &self.mtp {
            v.push(span(&st.pending));
            let c = &st.mtp.cache;
            v.push(span(&c.ik_tail[c.cur]));
        }
        debug_assert_eq!(v.iter().map(|p| p.1).sum::<usize>(), self.snap.bytes);
        v
    }

    /// Snapshots the state after the `pos()` cached tokens (no-op at 0, with
    /// snapshots off, or when one exists there already: it is the same
    /// state). `pin`: the system-prefix snapshot (unpins any other). Evicts
    /// the least recently used unpinned snapshot past the limit. The copies
    /// are stream-ordered; nothing waits for them.
    pub fn snapshot(&mut self, pin: bool) -> Result<()> {
        let pos = self.pos();
        if self.snap.max == 0 || pos == 0 {
            return Ok(());
        }
        // The decode graphs / verify rings may hold the state: settle it in
        // the ping-pong halves (`ring_leave` is stream-ordered).
        self.leave_graph_mode()?;
        self.ring_leave()?;
        if pin {
            self.snap.list.iter_mut().for_each(|s| s.pinned = s.pos == pos);
        }
        if let Some(i) = self.snap.list.iter().position(|s| s.pos == pos) {
            self.snap.list[i].pinned |= pin;
            self.snap.touch(i);
            return Ok(());
        }
        while self.snap.list.len() >= self.snap.max {
            // Least recently used, unpinned first.
            let i = (0..self.snap.list.len())
                .min_by_key(|&i| (self.snap.list[i].pinned, self.snap.list[i].used))
                .expect("non-empty");
            let s = self.snap.list.remove(i);
            self.snap.free.push(s.slot);
            if self.snap.dev_pos == Some(s.pos) {
                self.snap.dev_pos = None;
            }
        }
        let slot = match self.snap.free.pop() {
            Some(i) => i,
            None => {
                let cu = self.stream.context();
                let host = PinnedHostBuffer::<u8>::zeroed(cu, self.snap.bytes).map_err(|e| anyhow!("snapshot pinned alloc failed: {e:?}"))?;
                let ev = cu.new_event_with_flags(None).map_err(|e| anyhow!("event create failed: {e:?}"))?;
                self.snap.slots.push((host, ev));
                self.snap.slots.len() - 1
            }
        };
        let side = match &self.snap.side {
            Some(s) => s.clone(),
            None => {
                let s = self.stream.context().new_stream().map_err(|e| anyhow!("snapshot stream: {e:?}"))?;
                self.snap.side = Some(s.clone());
                s
            }
        };
        let pieces = self.snap_pieces();
        let dev = dptr(self.snap.dev.as_ref().context("snapshots on without a staging buffer")?);
        let ev = |e| anyhow!("snapshot event failed: {e:?}");
        // The staging buffer is free once the last D2H out of it is done.
        if let Some(l) = self.snap.last_d2h {
            self.stream.wait_event(&self.snap.slots[l].1).map_err(ev)?;
        }
        let mut off = 0u64;
        for &(src, n) in &pieces {
            // SAFETY: `src` spans a live state buffer, the staging buffer
            // holds `bytes` = the pieces' total; stream-ordered.
            unsafe { memcpy_dtod_async::<u8>(dev + off, src, n, &self.stream) }.map_err(|e| anyhow!("snapshot copy failed: {e:?}"))?;
            off += n as u64;
        }
        let staged = self.stream.record_event(None).map_err(ev)?;
        side.wait_event(&staged).map_err(ev)?;
        let (host, done) = &mut self.snap.slots[slot];
        // SAFETY: pinned destination of `bytes`; the slot is not read (restore
        // waits on `done`) or freed (`Snaps::drop` syncs the side stream)
        // before the copy completes.
        unsafe { memcpy_dtoh_async(host.as_mut_ptr(), dev, self.snap.bytes, &side) }.map_err(|e| anyhow!("snapshot D2H failed: {e:?}"))?;
        done.record(&side).map_err(ev)?;
        self.snap.last_d2h = Some(slot);
        self.snap.dev_pos = Some(pos);
        let mtp = self.mtp.as_ref().map(|st| (st.mtp.len, st.mtp.cache.len, st.mtp.cache.cur, st.stale));
        let h = &self.step.host;
        self.snap.tick += 1;
        self.snap.list.push(Snap {
            pos,
            parity: self.parity(),
            mtp,
            step: (h.pos0, h.t, h.count),
            slot,
            pinned: pin,
            used: self.snap.tick,
        });
        Ok(())
    }

    /// Restores the snapshot at `pos`: the caches then hold
    /// `cached_tokens()[..pos]` exactly as when it was taken (logits
    /// included), and the snapshots past `pos` are dropped. Stream-ordered.
    pub fn restore(&mut self, pos: usize) -> Result<()> {
        let i = self.snap.list.iter().position(|s| s.pos == pos).with_context(|| format!("no snapshot at {pos}"))?;
        ensure!(pos <= self.history.len(), "snapshot at {pos} past the cached {} tokens", self.history.len());
        self.leave_graph_mode()?;
        // The rings' contents describe the old position; the next verify
        // reloads them from the restored halves.
        self.ring_reset()?;
        let s = &self.snap.list[i];
        let (parity, mtp, step, slot) = (s.parity, s.mtp, s.step, s.slot);
        self.gdn.iter_mut().for_each(|g| g.cur = parity);
        self.ple.cur = parity;
        for c in &mut self.qsa {
            c.cur = parity;
            c.len = pos;
        }
        if let (Some(st), Some((len, clen, ccur, stale))) = (self.mtp.as_mut(), mtp) {
            st.mtp.len = len;
            st.mtp.cache.len = clen;
            st.mtp.cache.cur = ccur;
            st.stale = stale;
        }
        let pieces = self.snap_pieces();
        let from_dev = self.snap.dev_pos == Some(pos);
        let src = if from_dev {
            dptr(self.snap.dev.as_ref().context("no staging buffer")?)
        } else {
            let (host, done) = &self.snap.slots[slot];
            self.stream.wait_event(done).map_err(|e| anyhow!("snapshot event failed: {e:?}"))?;
            host.as_ptr() as u64
        };
        let mut off = 0u64;
        for &(dst, n) in &pieces {
            // SAFETY: `dst` spans a live state half; the source (staging
            // buffer, or the pinned slot past its D2H) holds `bytes`, and is
            // only rewritten by later work on this stream or after this copy
            // (a new snapshot's D2H waits on this stream).
            unsafe {
                if from_dev {
                    memcpy_dtod_async::<u8>(dst, src + off, n, &self.stream)
                } else {
                    memcpy_htod_async(dst, (src + off) as *const u8, n, &self.stream)
                }
            }
            .map_err(|e| anyhow!("snapshot restore failed: {e:?}"))?;
            off += n as u64;
        }
        self.history.truncate(pos);
        self.vision_truncate(pos);
        let h = &mut self.step.host;
        (h.pos0, h.t, h.count, h.token) = (step.0, step.1, step.2, -1);
        self.gs.dev_pos = None;
        self.gs.spec_g0 = None;
        self.snap.drop_after(pos);
        if let Some(i) = self.snap.list.iter().position(|s| s.pos == pos) {
            self.snap.touch(i);
        }
        Ok(())
    }

    /// Runs prompt `ids` against the caches: appends, restores the latest
    /// snapshot inside the shared prefix, or resets ([`plan_resume`]); then
    /// feeds the rest (eager chunks, so the MTP layer follows), taking a
    /// snapshot at each mark past the resume point (a pinned mark only at
    /// `>= PREFIX_MARK_MIN`) and every `GROUT_QWEN4_SNAP_EVERY` tokens of a
    /// long feed. The logits of the prompt's last token are ready after it
    /// (`next_token`). Does not clear pending per-prompt inputs.
    pub fn prefill_prompt(&mut self, ids: &[u32], marks: &[SnapMark]) -> Result<Prefilled> {
        ensure!(!ids.is_empty(), "prompt needs at least one token");
        ensure!(ids.len() <= self.max_seq, "context overflow: prompt of {} > max_seq {}", ids.len(), self.max_seq);
        let resume = self.resume_point(ids);
        let t0 = Instant::now();
        match resume {
            Resume::Append(_) => {}
            Resume::Restore(p) => self.restore(p)?,
            Resume::Reset => self.reset()?,
        }
        let restore_ms = t0.elapsed().as_secs_f64() * 1e3;
        let start = self.pos();
        self.vision_skip_cached(start);
        let mut cuts: Vec<(usize, bool)> = if self.snap.max > 0 {
            marks
                .iter()
                .filter(|m| m.pos > start && m.pos <= ids.len() && (!m.pin || m.pos >= PREFIX_MARK_MIN))
                .map(|m| (m.pos, m.pin))
                .collect()
        } else {
            Vec::new()
        };
        cuts.sort_unstable();
        cuts.dedup_by(|later, kept| {
            let same = later.0 == kept.0;
            if same {
                kept.1 |= later.1;
            }
            same
        });
        let every = if self.snap.max > 0 { snap_every() } else { 0 };
        let mut taken = Vec::new();
        let mut at = start;
        let ends = cuts.iter().map(|&(p, pin)| (p, Some(pin))).chain(std::iter::once((ids.len(), None)));
        for (end, pin) in ends {
            // Interior snapshots every `every` tokens of this segment.
            while every > 0 && end - at >= every + every / 2 {
                self.feed_eager(&ids[at..at + every])?;
                at += every;
                self.snapshot(false)?;
                taken.push(at);
            }
            if end > at {
                self.feed_eager(&ids[at..end])?;
                at = end;
            }
            if let Some(pin) = pin {
                self.snapshot(pin)?;
                taken.push(at);
            }
        }
        debug_assert_eq!(self.pos(), ids.len());
        Ok(Prefilled { resume, fed: ids.len() - start, taken, restore_ms })
    }

    /// `feed` through eager chunks only (a one-token feed would take the
    /// decode graphs, which leave the MTP layer behind).
    fn feed_eager(&mut self, tokens: &[u32]) -> Result<()> {
        ensure!(self.pos() + tokens.len() <= self.max_seq, "context overflow");
        // Engram rows of the next chunk gathered during this one (exact; a
        // staged gather is used only by the very next upload, and only if its
        // tokens and 2-token history match).
        let chunks: Vec<&[u32]> = tokens.chunks(self.t_max).collect();
        for (i, chunk) in chunks.iter().enumerate() {
            let next = chunks.get(i + 1).filter(|_| super::engram_pipe()).copied();
            self.forward_chunk_next(chunk, None, next)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_plans() {
        let h = [1, 2, 3, 4, 5, 6];
        // Extends: append.
        assert_eq!(plan_resume(&h, &[3], &[1, 2, 3, 4, 5, 6, 7]), Resume::Append(6));
        // Diverges at 4: the latest snapshot at or before it.
        assert_eq!(plan_resume(&h, &[2, 3, 5], &[1, 2, 3, 4, 9, 9]), Resume::Restore(3));
        assert_eq!(plan_resume(&h, &[2, 4, 5], &[1, 2, 3, 4, 9]), Resume::Restore(4));
        // The same prompt again (a retry): a snapshot at its end needs no feed.
        assert_eq!(plan_resume(&h, &[2, 4], &[1, 2, 3, 4]), Resume::Restore(4));
        // A prefix of the cache, no snapshot inside it: reset.
        assert_eq!(plan_resume(&h, &[5], &[1, 2, 3, 4]), Resume::Reset);
        assert_eq!(plan_resume(&h, &[], &[1, 2, 7]), Resume::Reset);
        // Identical to the cache: nothing new to feed, restore inside.
        assert_eq!(plan_resume(&h, &[6], &h), Resume::Restore(6));
        assert_eq!(plan_resume(&h, &[2], &h), Resume::Restore(2));
        // Empty cache.
        assert_eq!(plan_resume(&[], &[], &[1, 2]), Resume::Reset);
    }

    #[test]
    fn snapshot_bytes_budget() {
        // PLAN_NEXT F.2: ~63 MiB of GDN state + small pieces.
        let mib = snapshot_bytes(30, 10, true) as f64 / (1 << 20) as f64;
        assert!(mib > 63.0 && mib < 66.0, "{mib}");
    }
}
