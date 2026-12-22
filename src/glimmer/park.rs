//! Parked sessions in pinned host memory (owner: BACKEND): one copy of each session's global KV rows, appended to as
//! the session grows, and ring copies (local rings and drafter context) at a few positions.
//!
//! The pool is pinned in segments of [`SEGMENT_PAGES`] pages as it is first needed and then kept until the server
//! ends (pinning hundreds of MiB per switch would be slow, and a server with one client pins nothing). A segment is
//! only added while the host keeps [`HOST_RESERVE`] available: pinned pages cannot be swapped. A stored object is a
//! list of pages, so nothing fragments.
//!
//! **What an entry holds** stays true whatever the engine does afterwards: it is a copy. Only an update of an entry
//! relies on the engine's memory of it: the first `synced` global rows were equal in the entry and in the cache when
//! the entry was written or loaded, and those below [`GlimmerKv::intact_prefix`] have not been rewritten since, so they
//! are not copied again; ring copies above that are dropped.

use super::dflash::{DraftSnapshot, Drafter};
use super::kv::{GlimmerKv, KvSnapshot};
use crate::server::glimmer_worker::{ParkId, ParkedCopy};
use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::cuda_core::{PinnedHostBuffer, Stream, memcpy_dtoh_async, memcpy_htod_async};
use std::collections::HashMap;
use std::sync::Arc;

pub const PAGE: usize = 2 << 20;
pub const SEGMENT_PAGES: usize = 128;
/// Host memory that pinning leaves available to everything else on the machine.
pub const HOST_RESERVE: usize = 4 << 30;
/// Default of `GROUT_GLIMMER_SESSION_MIB`: three sessions of 60K tokens with their ring copies.
pub const SESSION_MIB_DEFAULT: usize = 2048;

/// `MemAvailable` of `/proc/meminfo` in bytes.
pub fn host_available() -> Option<usize> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: usize = s.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.split_whitespace().next()?.parse().ok()?;
    Some(kib * 1024)
}

/// The host budget for `requested` MiB (`None`: the default) with `available` bytes of host memory: the default is cut
/// to what leaves [`HOST_RESERVE`], an explicit request that does not is refused. Returns the bytes and a note.
pub fn session_budget(requested: Option<usize>, available: Option<usize>) -> Result<(usize, Option<String>)> {
    let want = requested.unwrap_or(SESSION_MIB_DEFAULT) << 20;
    let Some(available) = available else { return Ok((want, None)) };
    let room = available.saturating_sub(HOST_RESERVE) / PAGE * PAGE;
    if want <= room {
        return Ok((want, None));
    }
    ensure!(
        requested.is_none(),
        "GROUT_GLIMMER_SESSION_MIB={}: {} MiB of host memory are available and {} are left to other programs; try {} or 0",
        want >> 20,
        available >> 20,
        HOST_RESERVE >> 20,
        room >> 20
    );
    Ok((room, Some(format!("session budget cut to {} MiB: {} MiB of host memory are available", room >> 20, available >> 20))))
}

/// A byte string of the pool.
#[derive(Default, Debug)]
struct Paged {
    pages: Vec<u32>,
}

fn pages_for(bytes: usize) -> usize {
    bytes.div_ceil(PAGE)
}

struct Pool {
    stream: Arc<Stream>,
    segments: Vec<PinnedHostBuffer<u8>>,
    free: Vec<u32>,
    /// Budget in pages.
    max: usize,
    /// Pages pinned so far.
    pinned: usize,
}

impl Pool {
    fn used(&self) -> usize {
        self.pinned - self.free.len()
    }

    /// Makes sure `n` pages are free, pinning more as needed. False when the budget or the host has no room.
    fn reserve(&mut self, n: usize) -> Result<bool> {
        if self.used() + n > self.max {
            return Ok(false);
        }
        while self.free.len() < n {
            let pages = SEGMENT_PAGES.min(self.max - self.pinned);
            if host_available().is_some_and(|a| a < HOST_RESERVE + pages * PAGE) {
                return Ok(false);
            }
            let seg = PinnedHostBuffer::<u8>::zeroed(self.stream.context(), pages * PAGE).map_err(|e| anyhow!("pinned alloc of a session segment: {e:?}"))?;
            self.segments.push(seg);
            // Handed out from the back: in order.
            self.free.extend((self.pinned as u32..(self.pinned + pages) as u32).rev());
            self.pinned += pages;
        }
        Ok(true)
    }

    /// Grows `p` to hold `bytes` (reserved before).
    fn grow(&mut self, p: &mut Paged, bytes: usize) {
        while p.pages.len() < pages_for(bytes) {
            p.pages.push(self.free.pop().expect("reserved pages"));
        }
    }

    fn release(&mut self, p: &mut Paged, keep_bytes: usize) {
        while p.pages.len() > pages_for(keep_bytes) {
            self.free.push(p.pages.pop().expect("page"));
        }
    }

    /// Calls `f(host pointer, offset within the range, bytes)` for the pieces of `p[off .. off + bytes]`.
    fn pieces(&mut self, p: &Paged, off: usize, bytes: usize, f: &mut dyn FnMut(*mut u8, usize, usize) -> Result<()>) -> Result<()> {
        let mut done = 0;
        while done < bytes {
            let at = off + done;
            let page = p.pages[at / PAGE] as usize;
            let n = (PAGE - at % PAGE).min(bytes - done);
            // SAFETY: segment `page / SEGMENT_PAGES` holds page `page % SEGMENT_PAGES` (only the last one is short).
            let ptr = unsafe { self.segments[page / SEGMENT_PAGES].as_mut_ptr().add(page % SEGMENT_PAGES * PAGE + at % PAGE) };
            f(ptr, done, n)?;
            done += n;
        }
        Ok(())
    }

    /// Queues a device-to-host copy.
    fn download(&mut self, p: &Paged, off: usize, dev: u64, bytes: usize) -> Result<()> {
        let stream = self.stream.clone();
        self.pieces(p, off, bytes, &mut |h, at, n| {
            // SAFETY: inside live allocations; the caller drains the stream before either goes or is reused.
            unsafe { memcpy_dtoh_async(h, dev + at as u64, n, &stream) }.map_err(|e| anyhow!("park D2H: {e:?}"))
        })
    }

    /// Queues a host-to-device copy.
    fn upload(&mut self, p: &Paged, off: usize, dev: u64, bytes: usize) -> Result<()> {
        let stream = self.stream.clone();
        self.pieces(p, off, bytes, &mut |h, at, n| {
            // SAFETY: as in `download`.
            unsafe { memcpy_htod_async(dev + at as u64, h, n, &stream) }.map_err(|e| anyhow!("park H2D: {e:?}"))
        })
    }

    fn write(&mut self, p: &Paged, src: &[u8]) -> Result<()> {
        self.pieces(p, 0, src.len(), &mut |h, at, n| {
            // SAFETY: `h` holds `n` bytes of the pool, which `src` is not part of.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().add(at), h, n) };
            Ok(())
        })
    }
}

struct DraftCopy {
    len: usize,
    lo: usize,
    bytes: usize,
    data: Paged,
}

struct RingCopy {
    pos: usize,
    bytes: usize,
    kv: Paged,
    draft: Option<DraftCopy>,
}

#[derive(Default)]
struct Entry {
    tokens: Vec<u32>,
    /// [`GlimmerKv::serial`] when it was last in step with the context.
    serial: u64,
    /// Global rows it then had in common with the cache: all of them after a park, those loaded after a restore.
    synced: usize,
    globals: Paged,
    rings: Vec<RingCopy>,
}

impl Entry {
    fn pages(&self) -> usize {
        let ring = |r: &RingCopy| r.kv.pages.len() + r.draft.as_ref().map_or(0, |d| d.data.pages.len());
        self.globals.pages.len() + self.rings.iter().map(ring).sum::<usize>()
    }

    fn drop_into(mut self, pool: &mut Pool) {
        pool.release(&mut self.globals, 0);
        self.rings.drain(..).for_each(|r| drop_ring(pool, r));
    }
}

fn drop_ring(pool: &mut Pool, mut r: RingCopy) {
    pool.release(&mut r.kv, 0);
    if let Some(mut d) = r.draft {
        pool.release(&mut d.data, 0);
    }
}

/// A usable device snapshot: the position, its KV rows and the drafter's context there.
pub struct Snapshotted<'a> {
    pub kv: &'a KvSnapshot,
    pub draft: Option<&'a DraftSnapshot>,
}

struct Layout<'a, 'b> {
    /// Global rows below this are not copied again.
    from: usize,
    /// Positions of the ring copies that stay.
    kept: Vec<usize>,
    /// Snapshots that get one.
    new: Vec<&'b Snapshotted<'a>>,
    pages: usize,
}

/// What one [`Store::park`] copied (for the log).
#[derive(Debug, Default, Clone, Copy)]
pub struct Copied {
    pub rows: usize,
    pub bytes: usize,
}

pub struct Store {
    pool: Pool,
    sessions: HashMap<ParkId, Entry>,
    next: ParkId,
}

impl Store {
    /// `budget` bytes of pinned host memory at most (rounded down to pages). Pins nothing yet.
    pub fn new(stream: Arc<Stream>, budget: usize) -> Self {
        Self { pool: Pool { stream, segments: Vec::new(), free: Vec::new(), max: budget / PAGE, pinned: 0 }, sessions: HashMap::new(), next: 0 }
    }

    pub fn budget(&self) -> usize {
        self.pool.max * PAGE
    }

    /// Bytes of the pool in use and pinned.
    pub fn used(&self) -> (usize, usize) {
        (self.pool.used() * PAGE, self.pool.pinned * PAGE)
    }

    pub fn sessions(&self) -> usize {
        self.sessions.len()
    }

    pub fn tokens(&self, id: ParkId) -> Option<&[u32]> {
        self.sessions.get(&id).map(|e| &e.tokens[..])
    }

    pub fn free(&mut self, id: ParkId) {
        if let Some(e) = self.sessions.remove(&id) {
            e.drop_into(&mut self.pool);
        }
    }

    /// Whether [`Store::park`] with the same arguments could succeed with no session parked but `into` and `protect`.
    pub fn fits(&self, kv: &GlimmerKv, drafter: Option<&Drafter>, into: Option<ParkId>, protect: Option<ParkId>, snaps: &[Snapshotted], keep: &[usize]) -> bool {
        let held = protect.filter(|p| into != Some(*p)).and_then(|p| self.sessions.get(&p)).map_or(0, Entry::pages);
        self.layout(kv, drafter, into, snaps, keep).is_ok_and(|l| held + l.pages <= self.pool.max)
    }

    /// See [`GlimmerBackend::park`](crate::server::glimmer_worker::GlimmerBackend::park). `tokens` are the context's.
    #[allow(clippy::too_many_arguments)]
    pub fn park(
        &mut self,
        kv: &GlimmerKv,
        drafter: Option<&Drafter>,
        tokens: &[u32],
        into: Option<ParkId>,
        snaps: &[Snapshotted],
        keep: &[usize],
    ) -> Result<Option<(ParkedCopy, Copied)>> {
        ensure!(tokens.len() == kv.len(), "park: {} tokens for {} cached", tokens.len(), kv.len());
        let r = self.park_in(kv, drafter, tokens, into, snaps, keep);
        if r.is_err() {
            // Copies may be queued, and the entry is half written.
            sync(&self.pool.stream)?;
            if let Some(id) = into {
                self.free(id);
            }
        }
        r
    }

    /// What a park copies and keeps, and the pages the entry then holds.
    fn layout<'a, 'b>(
        &self,
        kv: &GlimmerKv,
        drafter: Option<&Drafter>,
        into: Option<ParkId>,
        snaps: &'b [Snapshotted<'a>],
        keep: &[usize],
    ) -> Result<Layout<'a, 'b>> {
        let pos = kv.len();
        let old = match into {
            Some(id) => Some(self.sessions.get(&id).context("park into a freed session")?),
            None => None,
        };
        // Global rows below `from` are already there.
        let from = old.map_or(0, |e| kv.intact_prefix(e.serial, e.synced).min(pos));
        // Ring copies: the ones that stay, then one per snapshot, then the context's own.
        let mut kept: Vec<usize> = old.map_or(Vec::new(), |e| e.rings.iter().map(|r| r.pos).filter(|p| keep.contains(p) && *p <= from).collect());
        let mut new: Vec<&Snapshotted> = Vec::new();
        for s in snaps {
            let p = s.kv.len();
            ensure!(p <= pos && kv.can_restore(s.kv), "park: unusable snapshot at {p}");
            if p < pos && !kept.contains(&p) && !new.iter().any(|n| n.kv.len() == p) {
                new.push(s);
            }
        }
        kept.retain(|&p| p != pos);
        let kept_pages: usize = old.map_or(0, |e| {
            let rings = e.rings.iter().filter(|r| kept.contains(&r.pos));
            rings.map(|r| r.kv.pages.len() + r.draft.as_ref().map_or(0, |d| d.data.pages.len())).sum()
        });
        let new_pages: usize = new.iter().map(|s| pages_for(s.kv.bytes()) + s.draft.map_or(0, |d| pages_for(d.bytes()))).sum();
        let live = pages_for(kv.ring_copy_bytes(pos)) + drafter.map_or(0, |d| pages_for(d.snapshot_bytes()));
        let pages = pages_for(kv.global_stream_bytes(pos)) + kept_pages + new_pages + live;
        Ok(Layout { from, kept, new, pages })
    }

    fn park_in(
        &mut self,
        kv: &GlimmerKv,
        drafter: Option<&Drafter>,
        tokens: &[u32],
        into: Option<ParkId>,
        snaps: &[Snapshotted],
        keep: &[usize],
    ) -> Result<Option<(ParkedCopy, Copied)>> {
        let pos = kv.len();
        let Layout { from, kept, new, pages: want } = self.layout(kv, drafter, into, snaps, keep)?;
        // Room for all of it, before anything is written.
        let have = into.and_then(|id| self.sessions.get(&id)).map_or(0, Entry::pages);
        if want > have && !self.pool.reserve(want - have)? {
            return Ok(None);
        }

        let mut e = match into {
            Some(id) => self.sessions.remove(&id).expect("looked up"),
            None => Entry::default(),
        };
        // Free first: `want - have` pages were reserved.
        let mut i = 0;
        while i < e.rings.len() {
            if kept.contains(&e.rings[i].pos) {
                i += 1;
            } else {
                drop_ring(&mut self.pool, e.rings.remove(i));
            }
        }
        self.pool.release(&mut e.globals, kv.global_stream_bytes(pos));
        let copied = self.fill(kv, drafter, &mut e, from, &new);
        let id = into.unwrap_or_else(|| {
            self.next += 1;
            self.next
        });
        let copied = match copied.and_then(|c| sync(&self.pool.stream).map(|()| c)) {
            Ok(c) => c,
            Err(err) => {
                sync(&self.pool.stream)?;
                e.drop_into(&mut self.pool);
                return Err(err);
            }
        };
        e.tokens = tokens.to_vec();
        (e.serial, e.synced) = (kv.serial(), pos);
        e.rings.sort_unstable_by_key(|r| r.pos);
        let rings = e.rings.iter().map(|r| r.pos).collect();
        self.sessions.insert(id, e);
        Ok(Some((ParkedCopy { id, rings }, copied)))
    }

    /// Queues the copies of an update (the pages were reserved).
    fn fill(&mut self, kv: &GlimmerKv, drafter: Option<&Drafter>, e: &mut Entry, from: usize, new: &[&Snapshotted]) -> Result<Copied> {
        let pool = &mut self.pool;
        let pos = kv.len();
        let mut c = Copied { rows: pos - from, bytes: 0 };
        pool.grow(&mut e.globals, kv.global_stream_bytes(pos));
        for s in kv.global_segments(from, pos) {
            pool.download(&e.globals, s.off, s.dev, s.bytes)?;
            c.bytes += s.bytes;
        }
        // Snapshots first: their drafter contexts are host memory, their KV rows device memory.
        for s in new {
            let mut r = RingCopy { pos: s.kv.len(), bytes: s.kv.bytes(), kv: Paged::default(), draft: None };
            pool.grow(&mut r.kv, r.bytes);
            if r.bytes > 0 {
                let dev = s.kv.device_ptr().context("park: a snapshot that is not on the device")?;
                pool.download(&r.kv, 0, dev, r.bytes)?;
            }
            if let Some(d) = s.draft {
                let mut data = Paged::default();
                pool.grow(&mut data, d.bytes());
                pool.write(&data, d.data())?;
                r.draft = Some(DraftCopy { len: d.len(), lo: d.lo(), bytes: d.bytes(), data });
            }
            c.bytes += r.bytes + r.draft.as_ref().map_or(0, |d| d.bytes);
            e.rings.push(r);
        }
        let mut r = RingCopy { pos, bytes: kv.ring_copy_bytes(pos), kv: Paged::default(), draft: None };
        pool.grow(&mut r.kv, r.bytes);
        for s in kv.ring_segments(pos) {
            pool.download(&r.kv, s.off, s.dev, s.bytes)?;
        }
        if let Some(d) = drafter {
            ensure!(d.len() == pos, "park: drafter context {}, target {pos}", d.len());
            let (lo, segs) = d.context_segments();
            let bytes = d.snapshot_bytes();
            let mut data = Paged::default();
            pool.grow(&mut data, bytes);
            for (dev, off, n) in segs {
                pool.download(&data, off, dev, n)?;
            }
            r.draft = Some(DraftCopy { len: pos, lo, bytes, data });
        }
        c.bytes += r.bytes + r.draft.as_ref().map_or(0, |d| d.bytes);
        e.rings.push(r);
        Ok(c)
    }

    /// Loads the first `pos` tokens of a session into `kv` and `drafter` (waits). Returns the bytes copied.
    pub fn restore(&mut self, kv: &mut GlimmerKv, drafter: Option<&mut Drafter>, id: ParkId, pos: usize) -> Result<usize> {
        let e = self.sessions.get_mut(&id).with_context(|| format!("parked session {id}"))?;
        let r = e.rings.iter().find(|r| r.pos == pos).with_context(|| format!("parked session {id} has no ring copy at {pos}"))?;
        ensure!(r.bytes == kv.ring_copy_bytes(pos), "park: a ring copy of {} bytes does not fit these rings", r.bytes);
        let pool = &mut self.pool;
        // The context is gone from here on.
        kv.reset();
        let mut copy = || -> Result<usize> {
            let mut bytes = r.bytes;
            for s in kv.global_segments(0, pos) {
                pool.upload(&e.globals, s.off, s.dev, s.bytes)?;
                bytes += s.bytes;
            }
            for s in kv.ring_segments(pos) {
                pool.upload(&r.kv, s.off, s.dev, s.bytes)?;
            }
            Ok(bytes)
        };
        let copied = copy();
        let mut bytes = match copied {
            Ok(b) => b,
            Err(err) => {
                sync(&pool.stream)?;
                return Err(err);
            }
        };
        if let Some(d) = drafter {
            match &r.draft {
                Some(c) => {
                    for (dev, off, n) in d.load_context(c.len, c.lo)? {
                        pool.upload(&c.data, off, dev, n)?;
                    }
                    bytes += c.bytes;
                }
                // Drafts are worse for a while, nothing else.
                None => {
                    d.reset();
                    d.skip(pos)?;
                }
            }
        }
        sync(&pool.stream)?;
        kv.loaded(pos)?;
        (e.serial, e.synced) = (kv.serial(), pos);
        Ok(bytes)
    }
}

fn sync(stream: &Arc<Stream>) -> Result<()> {
    // SAFETY: waits only.
    #[allow(unused_unsafe)]
    unsafe { stream.synchronize() }.map_err(|e| anyhow!("stream sync: {e:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: usize = 1 << 30;

    #[test]
    fn glimmer_session_budget() {
        assert_eq!(session_budget(None, Some(20 * G)).unwrap(), (SESSION_MIB_DEFAULT << 20, None));
        assert_eq!(session_budget(None, None).unwrap().0, SESSION_MIB_DEFAULT << 20);
        assert_eq!(session_budget(Some(0), Some(0)).unwrap(), (0, None));
        let (b, note) = session_budget(None, Some(HOST_RESERVE + G + 12345)).unwrap();
        assert!(b == G && note.unwrap().contains("cut to 1024 MiB"));
        assert_eq!(session_budget(None, Some(G)).unwrap().0, 0);
        assert_eq!(session_budget(Some(8192), Some(12 * G)).unwrap().0, 8 * G);
        let e = session_budget(Some(8193), Some(12 * G)).unwrap_err().to_string();
        assert!(e.contains("try 8192 or 0"), "{e}");
    }
}
