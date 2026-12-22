//! Parked sessions in pinned host memory and on disk (owner: BACKEND): one copy of each session's global KV rows,
//! appended to as the session grows, and ring copies (local rings and drafter context) at a few positions.
//!
//! The pool is pinned in segments of [`SEGMENT_PAGES`] pages as it is first needed and then kept until the server
//! ends (pinning hundreds of MiB per switch would be slow, and a server with one client pins nothing). A segment is
//! only added while the host keeps [`HOST_RESERVE`] available: pinned pages cannot be swapped. A stored object is a
//! list of pages, so nothing fragments.
//!
//! **Disk tier** (`GROUT_GLIMMER_SESSION_DISK_MIB`, off by default; [`super::disk`]): the pinned pool becomes a
//! write-back cache of a private file. Every page parked is queued for the file at once, in the background, so that its
//! RAM can later be taken without waiting; a load takes what is in RAM from there and the rest from the file through
//! staging pages (64 MiB pinned, outside the budget). Sessions then share the disk budget, and one larger than the RAM
//! budget streams through it. A failed write leaves the page in RAM and parks in RAM only for a while; a failed or
//! damaged read fails the load, and the session is dropped.
//!
//! **What an entry holds** stays true whatever the engine does afterwards: it is a copy. Only an update of an entry
//! relies on the engine's memory of it: the first `synced` global rows were equal in the entry and in the cache when
//! the entry was written or loaded, and those below [`GlimmerKv::intact_prefix`] have not been rewritten since, so they
//! are not copied again; ring copies above that are dropped.

use super::dflash::{DraftSnapshot, Drafter};
use super::disk::{DiskFile, Faults};
use super::kv::{GlimmerKv, KvSnapshot};
use crate::server::glimmer_worker::{ParkId, ParkedCopy};
use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::cuda_core::{PinnedHostBuffer, Stream, memcpy_dtoh_async, memcpy_htod_async};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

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

/// A byte string of the pool: page numbers in [`Pool::pages`].
#[derive(Default, Debug)]
struct Paged {
    pages: Vec<u32>,
}

fn pages_for(bytes: usize) -> usize {
    bytes.div_ceil(PAGE)
}

/// Where the current bytes of a page are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    /// In RAM only.
    Ram,
    /// In RAM; a write of it is queued or under way.
    Writing,
    /// In its slot of the file (with this CRC32C), and in RAM if it still has a page there.
    Disk(u32),
}

#[derive(Clone, Copy, Debug)]
struct Page {
    ram: Option<u32>,
    /// Its place in the file, if there is one.
    slot: Option<u32>,
    state: State,
    /// Its session's last use: RAM copies of older ones go first.
    stamp: u64,
    /// Has held data.
    filled: bool,
}

/// One end of a copy.
#[derive(Clone, Copy)]
enum Mem {
    Dev(u64),
    Host(*mut u8),
}

impl Mem {
    fn add(self, n: usize) -> Self {
        match self {
            Mem::Dev(d) => Mem::Dev(d + n as u64),
            // SAFETY: callers stay inside the object `self` points into.
            Mem::Host(p) => Mem::Host(unsafe { p.add(n) }),
        }
    }
}

/// A piece of a copy that stays inside one page.
#[derive(Clone, Copy)]
struct Piece {
    page: u32,
    at: usize,
    len: usize,
    mem: Mem,
}

/// Pages loaded from the file at a time, into one half of the staging buffers while the other half is copied out.
const STAGE: usize = 16;
/// Pages a write holds in RAM beyond what the file already has.
const BATCH: usize = 32;
/// After a failed write nothing is written for this long, and only what fits in RAM is parked.
const DISK_RETRY: Duration = Duration::from_secs(60);

struct Disk {
    /// Dropped (joining its threads) before the buffers they use.
    file: DiskFile,
    /// Pages the file may hold.
    max: usize,
    free_slots: Vec<u32>,
    next_slot: u32,
    failed: Option<Instant>,
    staging: Option<PinnedHostBuffer<u8>>,
}

/// Pages of sessions. Without a disk each has a page of pinned memory. With one, the pinned memory is a write-back cache
/// of the file: every page written is queued for the file at once, and a RAM copy that is also there can be taken for
/// another page without waiting.
struct Pool {
    stream: Arc<Stream>,
    disk: Option<Disk>,
    segments: Vec<PinnedHostBuffer<u8>>,
    /// Free RAM pages.
    free: Vec<u32>,
    /// RAM budget in pages.
    max: usize,
    /// RAM pages pinned so far.
    pinned: usize,
    pages: Vec<Page>,
    spare: Vec<u32>,
    live: usize,
    clock: u64,
}

impl Pool {
    fn new(stream: Arc<Stream>, budget: usize, disk: Option<(DiskFile, usize)>) -> Self {
        let max = budget / PAGE;
        let disk = disk.filter(|_| max > 0).map(|(file, bytes)| Disk { file, max: bytes / PAGE, free_slots: Vec::new(), next_slot: 0, failed: None, staging: None });
        Self { stream, disk, segments: Vec::new(), free: Vec::new(), max, pinned: 0, pages: Vec::new(), spare: Vec::new(), live: 0, clock: 0 }
    }

    /// Whether pages are being written to the file.
    fn disk_up(&self) -> bool {
        self.disk.as_ref().is_some_and(|d| d.failed.is_none_or(|t| t.elapsed() > DISK_RETRY))
    }

    /// Pages the pool can hold.
    fn capacity(&self) -> usize {
        match &self.disk {
            Some(d) if self.disk_up() => d.max.max(self.max),
            _ => self.max,
        }
    }

    fn ram_ptr(&mut self, ram: u32) -> *mut u8 {
        // SAFETY: segment `ram / SEGMENT_PAGES` holds page `ram % SEGMENT_PAGES` (only the last one is short).
        unsafe { self.segments[ram as usize / SEGMENT_PAGES].as_mut_ptr().add(ram as usize % SEGMENT_PAGES * PAGE) }
    }

    /// Pins one more segment, if the budget and the host have room.
    fn pin(&mut self) -> Result<bool> {
        let pages = SEGMENT_PAGES.min(self.max - self.pinned);
        if pages == 0 || host_available().is_some_and(|a| a < HOST_RESERVE + pages * PAGE) {
            return Ok(false);
        }
        let seg = PinnedHostBuffer::<u8>::zeroed(self.stream.context(), pages * PAGE).map_err(|e| anyhow!("pinned alloc of a session segment: {e:?}"))?;
        self.segments.push(seg);
        // Handed out from the back: in order.
        self.free.extend((self.pinned as u32..(self.pinned + pages) as u32).rev());
        self.pinned += pages;
        Ok(true)
    }

    /// Makes sure `n` pages can be added. False when a budget or the host has no room.
    fn reserve(&mut self, n: usize) -> Result<bool> {
        self.settle();
        if self.live + n > self.capacity() {
            return Ok(false);
        }
        if self.disk_up() {
            // The file takes what RAM does not; one page of RAM is enough to get there.
            return Ok(n == 0 || self.pinned > 0 || self.pin()?);
        }
        // RAM alone: free pages, and those the file holds a copy of.
        let spare = self.pages.iter().filter(|p| p.ram.is_some() && matches!(p.state, State::Disk(_))).count();
        while self.free.len() + spare < n {
            if !self.pin()? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// A free RAM page: an unused one, one pinned now, the copy of the least recently used page that the file also has,
    /// or what a write under way will leave.
    fn take_ram(&mut self) -> Result<u32> {
        loop {
            self.settle();
            if let Some(r) = self.free.pop() {
                return Ok(r);
            }
            if self.pin()? {
                continue;
            }
            let clean = self.pages.iter_mut().filter(|p| p.ram.is_some() && matches!(p.state, State::Disk(_))).min_by_key(|p| p.stamp);
            if let Some(p) = clean {
                return Ok(p.ram.take().expect("resident"));
            }
            ensure!(self.disk.as_ref().is_some_and(|d| d.file.wait_written()), "no host memory for a session page, and none is being written");
        }
    }

    /// Takes in the writes that have finished.
    fn settle(&mut self) {
        let Some(d) = &mut self.disk else { return };
        for (page, result) in d.file.written() {
            let p = &mut self.pages[page as usize];
            debug_assert_eq!(p.state, State::Writing);
            match result {
                Ok(crc) => (p.state, d.failed) = (State::Disk(crc), None),
                Err(e) => {
                    p.state = State::Ram;
                    if d.failed.is_none_or(|t| t.elapsed() > DISK_RETRY) {
                        eprintln!("grout-server: writing a parked session to disk failed ({e}): parking in RAM only for {} s", DISK_RETRY.as_secs());
                    }
                    d.failed = Some(Instant::now());
                }
            }
        }
    }

    /// Grows `p` to hold `bytes` (reserved before).
    fn grow(&mut self, p: &mut Paged, bytes: usize) {
        while p.pages.len() < pages_for(bytes) {
            let slot = self.disk.as_mut().and_then(|d| {
                d.free_slots.pop().or_else(|| {
                    ((d.next_slot as usize) < d.max).then(|| {
                        d.next_slot += 1;
                        d.next_slot - 1
                    })
                })
            });
            let page = Page { ram: None, slot, state: State::Ram, stamp: self.clock, filled: false };
            let id = self.spare.pop().unwrap_or_else(|| {
                self.pages.push(page);
                self.pages.len() as u32 - 1
            });
            self.pages[id as usize] = page;
            p.pages.push(id);
            self.live += 1;
        }
    }

    fn release(&mut self, p: &mut Paged, keep_bytes: usize) {
        self.settle();
        while p.pages.len() > pages_for(keep_bytes) {
            let id = p.pages.pop().expect("page");
            let page = self.pages[id as usize];
            if let Some(d) = &mut self.disk {
                if page.state == State::Writing {
                    d.file.cancel(id);
                }
                d.free_slots.extend(page.slot);
            }
            self.free.extend(page.ram);
            // A spare page is nobody's copy.
            self.pages[id as usize] = Page { ram: None, slot: None, state: State::Ram, stamp: 0, filled: false };
            self.spare.push(id);
            self.live -= 1;
        }
    }

    fn touch(&mut self, p: &Paged) {
        p.pages.iter().for_each(|&i| self.pages[i as usize].stamp = self.clock);
    }

    /// Appends the pieces of `p[off .. off + bytes]` against `mem`.
    fn pieces(p: &Paged, off: usize, mem: Mem, bytes: usize, out: &mut Vec<Piece>) {
        let mut done = 0;
        while done < bytes {
            let at = off + done;
            let len = (PAGE - at % PAGE).min(bytes - done);
            out.push(Piece { page: p.pages[at / PAGE], at: at % PAGE, len, mem: mem.add(done) });
            done += len;
        }
    }

    /// Queues one copy between RAM at `host` and `mem`.
    ///
    /// # Safety
    /// Both ranges stay alive and untouched until the stream is drained.
    unsafe fn copy(&self, host: *mut u8, mem: Mem, len: usize, into_ram: bool) -> Result<()> {
        // SAFETY: the caller's.
        unsafe {
            match mem {
                Mem::Dev(d) if into_ram => memcpy_dtoh_async(host, d, len, &self.stream).map_err(|e| anyhow!("park D2H: {e:?}")),
                Mem::Dev(d) => memcpy_htod_async(d, host, len, &self.stream).map_err(|e| anyhow!("park H2D: {e:?}")),
                Mem::Host(h) => {
                    let (from, to) = if into_ram { (h, host) } else { (host, h) };
                    std::ptr::copy_nonoverlapping(from, to, len);
                    Ok(())
                }
            }
        }
    }

    /// Copies `pieces` (into pages) from their sources and waits. With a disk, in batches: each batch's pages are queued
    /// for the file when it is in RAM, so a session larger than the RAM budget streams through it.
    fn put(&mut self, mut pieces: Vec<Piece>) -> Result<()> {
        self.settle();
        // What a failed write left only in RAM is offered to the file again (nothing is being changed here yet).
        if self.disk_up() {
            for id in 0..self.pages.len() as u32 {
                let p = self.pages[id as usize];
                if p.filled && p.state == State::Ram {
                    self.queue_write(id);
                }
            }
        }
        pieces.sort_by_key(|p| p.page);
        let batch = if self.disk.is_some() { BATCH.min(self.max) } else { usize::MAX };
        let mut rest = &pieces[..];
        while !rest.is_empty() {
            let mut ids = Vec::new();
            let mut n = 0;
            while n < rest.len() && ids.len() < batch {
                let id = rest[n].page;
                let end = n + rest[n..].iter().take_while(|p| p.page == id).count();
                let whole = rest[n..end].iter().map(|p| p.len).sum::<usize>() == PAGE;
                self.writable(id, whole)?;
                ids.push(id);
                n = end;
            }
            for p in &rest[..n] {
                let ram = self.pages[p.page as usize].ram.expect("writable");
                let host = self.ram_ptr(ram);
                // SAFETY: inside the page; the stream is drained below.
                unsafe { self.copy(host.add(p.at), p.mem, p.len, true)? };
            }
            sync(&self.stream)?;
            rest = &rest[n..];
            for id in ids {
                self.pages[id as usize].filled = true;
                self.queue_write(id);
            }
        }
        Ok(())
    }

    /// Gives page `id` a RAM page to write into, holding its old bytes unless `whole` says all of it is replaced.
    fn writable(&mut self, id: u32, whole: bool) -> Result<()> {
        let p = self.pages[id as usize];
        if p.state == State::Writing {
            // Back to RAM only; a write that had finished is dropped with its report.
            self.disk.as_ref().expect("writing").file.cancel(id);
        }
        let stored = match p.state {
            State::Disk(crc) if p.ram.is_none() && p.filled && !whole => Some(crc),
            _ => None,
        };
        if p.ram.is_none() {
            let ram = self.take_ram()?;
            if let Some(crc) = stored {
                let buf = self.ram_ptr(ram);
                let file = &self.disk.as_ref().expect("stored").file;
                // SAFETY: a RAM page that is nobody's yet, waited for here.
                unsafe { file.read(0, p.slot.expect("stored"), buf, crc) };
                if let Err(e) = file.wait_read().1 {
                    self.free.push(ram);
                    return Err(anyhow!("parked session on disk: {e}"));
                }
            }
            self.pages[id as usize].ram = Some(ram);
        }
        // Not clean from here on: `take_ram` leaves it alone.
        self.pages[id as usize].state = State::Ram;
        Ok(())
    }

    fn queue_write(&mut self, id: u32) {
        if !self.disk_up() {
            return;
        }
        let p = self.pages[id as usize];
        let (Some(slot), Some(ram)) = (p.slot, p.ram) else { return };
        let buf = self.ram_ptr(ram);
        self.pages[id as usize].state = State::Writing;
        // SAFETY: a page being written keeps its RAM page, and is cancelled before it is changed or freed.
        unsafe { self.disk.as_ref().expect("disk").file.write(id, slot, buf) };
    }

    /// Copies `pieces` (out of pages) to their destinations: what is in RAM from there, the rest through the staging
    /// buffers. Queued, and drained on error; the caller waits for it.
    fn get(&mut self, pieces: &[Piece]) -> Result<()> {
        self.settle();
        let r = self.get_queued(pieces);
        if r.is_err() {
            sync(&self.stream)?;
        }
        r
    }

    fn get_queued(&mut self, pieces: &[Piece]) -> Result<()> {
        let mut away: Vec<Piece> = Vec::new();
        for p in pieces {
            match self.pages[p.page as usize].ram {
                Some(ram) => {
                    let host = self.ram_ptr(ram);
                    // SAFETY: inside the page, which does not change while the caller waits.
                    unsafe { self.copy(host.add(p.at), p.mem, p.len, false)? };
                }
                None => away.push(*p),
            }
        }
        if away.is_empty() {
            return Ok(());
        }
        away.sort_by_key(|p| p.page);
        let groups: Vec<&[Piece]> = away.chunk_by(|a, b| a.page == b.page).collect();
        let d = self.disk.as_mut().context("a page that is nowhere")?;
        if d.staging.is_none() {
            let b = PinnedHostBuffer::<u8>::zeroed(self.stream.context(), 2 * STAGE * PAGE).map_err(|e| anyhow!("pinned alloc of the staging pages: {e:?}"))?;
            d.staging = Some(b);
        }
        let base = d.staging.as_mut().expect("allocated").as_mut_ptr();
        for (b, batch) in groups.chunks(STAGE).enumerate() {
            // SAFETY: half `b % 2` of the staging pages.
            let half = unsafe { base.add(b % 2 * STAGE * PAGE) };
            if b >= 2 {
                sync(&self.stream)?;
            }
            // All known before the first read is queued: nothing may return with one outstanding.
            let places = batch
                .iter()
                .map(|g| match self.pages[g[0].page as usize] {
                    Page { slot: Some(slot), state: State::Disk(crc), .. } => Ok((slot, crc)),
                    _ => Err(anyhow!("a page that is neither in RAM nor on disk")),
                })
                .collect::<Result<Vec<_>>>()?;
            let file = &self.disk.as_ref().expect("disk").file;
            for (i, &(slot, crc)) in places.iter().enumerate() {
                // SAFETY: staging page `i` of this half, which no copy and no other read uses; all are waited for below.
                unsafe { file.read(i, slot, half.add(i * PAGE), crc) };
            }
            let mut failed = None;
            for _ in batch {
                let (i, r) = self.disk.as_ref().expect("disk").file.wait_read();
                if let Err(e) = r {
                    failed.get_or_insert(anyhow!("parked session on disk: {e}"));
                }
                if failed.is_none() {
                    for p in batch[i] {
                        // SAFETY: inside staging page `i`, reused only after the next sync.
                        failed = unsafe { self.copy(half.add(i * PAGE + p.at), p.mem, p.len, false) }.err();
                    }
                }
            }
            if let Some(e) = failed {
                return Err(e);
            }
        }
        Ok(())
    }

    fn hold_writes(&self, hold: bool) {
        if let Some(d) = &self.disk {
            d.file.hold(hold);
        }
    }

    /// Waits for every write and gives up the RAM copies the file has.
    fn drop_ram(&mut self) {
        while self.disk.as_ref().is_some_and(|d| d.file.wait_written()) {
            self.settle();
        }
        for p in self.pages.iter_mut().filter(|p| matches!(p.state, State::Disk(_))) {
            self.free.extend(p.ram.take());
        }
    }

    /// Pages that are in RAM.
    fn resident(&self) -> usize {
        self.pinned - self.free.len()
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

/// What the parked sessions take.
#[derive(Debug, Clone, Copy)]
pub struct Usage {
    /// Bytes of all sessions' pages.
    pub bytes: usize,
    /// Of those, in RAM.
    pub resident: usize,
    /// Pinned host memory.
    pub pinned: usize,
}

pub struct Store {
    pool: Pool,
    sessions: HashMap<ParkId, Entry>,
    next: ParkId,
    /// The session a caller is about to load (from [`Store::fits`]): its RAM copies go last.
    wanted: Cell<Option<ParkId>>,
}

impl Store {
    /// `budget` bytes of pinned host memory at most (rounded down to pages). Pins nothing yet. With `disk` (a file and
    /// the bytes it may hold), sessions can take that much, and the pinned memory is a cache of it.
    pub fn new(stream: Arc<Stream>, budget: usize, disk: Option<(DiskFile, usize)>) -> Self {
        Self { pool: Pool::new(stream, budget, disk), sessions: HashMap::new(), next: 0, wanted: Cell::new(None) }
    }

    /// Bytes the sessions can take in all; 0: nothing can be parked.
    pub fn budget(&self) -> usize {
        self.pool.capacity() * PAGE
    }

    pub fn usage(&self) -> Usage {
        Usage { bytes: self.pool.live * PAGE, resident: self.pool.resident() * PAGE, pinned: self.pool.pinned * PAGE }
    }

    /// Writes out what is only in RAM and drops the RAM copies, so that the next load reads the file (tests, timings).
    pub fn drop_ram(&mut self) {
        self.pool.drop_ram();
    }

    /// Failures for tests of the disk tier.
    pub fn set_disk_faults(&mut self, faults: Faults) {
        if let Some(d) = &self.pool.disk {
            d.file.set_faults(faults);
        }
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
        self.wanted.set(protect);
        let held = protect.filter(|p| into != Some(*p)).and_then(|p| self.sessions.get(&p)).map_or(0, Entry::pages);
        self.layout(kv, drafter, into, snaps, keep).is_ok_and(|l| held + l.pages <= self.pool.capacity())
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
        self.pool.clock += 1;
        if let Some(w) = self.wanted.take().and_then(|id| self.sessions.get(&id)) {
            self.pool.touch(&w.globals);
            w.rings.iter().for_each(|r| self.pool.touch(&r.kv));
        }
        self.pool.clock += 1;
        self.pool.touch(&e.globals);
        e.rings.iter().for_each(|r| {
            self.pool.touch(&r.kv);
            r.draft.iter().for_each(|d| self.pool.touch(&d.data));
        });
        let copied = self.fill(kv, drafter, &mut e, from, &new);
        let id = into.unwrap_or_else(|| {
            self.next += 1;
            self.next
        });
        let copied = match copied {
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

    /// Copies an update (the pages were reserved) and waits.
    fn fill(&mut self, kv: &GlimmerKv, drafter: Option<&Drafter>, e: &mut Entry, from: usize, new: &[&Snapshotted]) -> Result<Copied> {
        let pool = &mut self.pool;
        let pos = kv.len();
        let mut c = Copied { rows: pos - from, bytes: 0 };
        let mut pieces = Vec::new();
        pool.grow(&mut e.globals, kv.global_stream_bytes(pos));
        for s in kv.global_segments(from, pos) {
            Pool::pieces(&e.globals, s.off, Mem::Dev(s.dev), s.bytes, &mut pieces);
            c.bytes += s.bytes;
        }
        // Snapshots first: their drafter contexts are host memory, their KV rows device memory.
        for s in new {
            let mut r = RingCopy { pos: s.kv.len(), bytes: s.kv.bytes(), kv: Paged::default(), draft: None };
            pool.grow(&mut r.kv, r.bytes);
            if r.bytes > 0 {
                let dev = s.kv.device_ptr().context("park: a snapshot that is not on the device")?;
                Pool::pieces(&r.kv, 0, Mem::Dev(dev), r.bytes, &mut pieces);
            }
            if let Some(d) = s.draft {
                let mut data = Paged::default();
                pool.grow(&mut data, d.bytes());
                // Only read from: the copy is into the pool.
                Pool::pieces(&data, 0, Mem::Host(d.data().as_ptr().cast_mut()), d.bytes(), &mut pieces);
                r.draft = Some(DraftCopy { len: d.len(), lo: d.lo(), bytes: d.bytes(), data });
            }
            c.bytes += r.bytes + r.draft.as_ref().map_or(0, |d| d.bytes);
            e.rings.push(r);
        }
        let mut r = RingCopy { pos, bytes: kv.ring_copy_bytes(pos), kv: Paged::default(), draft: None };
        pool.grow(&mut r.kv, r.bytes);
        for s in kv.ring_segments(pos) {
            Pool::pieces(&r.kv, s.off, Mem::Dev(s.dev), s.bytes, &mut pieces);
        }
        if let Some(d) = drafter {
            ensure!(d.len() == pos, "park: drafter context {}, target {pos}", d.len());
            let (lo, segs) = d.context_segments();
            let bytes = d.snapshot_bytes();
            let mut data = Paged::default();
            pool.grow(&mut data, bytes);
            for (dev, off, n) in segs {
                Pool::pieces(&data, off, Mem::Dev(dev), n, &mut pieces);
            }
            r.draft = Some(DraftCopy { len: pos, lo, bytes, data });
        }
        c.bytes += r.bytes + r.draft.as_ref().map_or(0, |d| d.bytes);
        e.rings.push(r);
        // Pages of `e` enter the file as they are copied; on failure the caller releases them.
        pool.put(pieces)?;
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
        pool.clock += 1;
        pool.touch(&e.globals);
        pool.touch(&r.kv);
        let mut pieces = Vec::new();
        let mut bytes = r.bytes;
        for s in kv.global_segments(0, pos) {
            Pool::pieces(&e.globals, s.off, Mem::Dev(s.dev), s.bytes, &mut pieces);
            bytes += s.bytes;
        }
        for s in kv.ring_segments(pos) {
            Pool::pieces(&r.kv, s.off, Mem::Dev(s.dev), s.bytes, &mut pieces);
        }
        if let Some(d) = drafter {
            match &r.draft {
                Some(c) => {
                    pool.touch(&c.data);
                    for (dev, off, n) in d.load_context(c.len, c.lo)? {
                        Pool::pieces(&c.data, off, Mem::Dev(dev), n, &mut pieces);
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
        pool.hold_writes(true);
        let loaded = pool.get(&pieces).and_then(|()| sync(&pool.stream));
        pool.hold_writes(false);
        if loaded.is_err() {
            // Rows were written that the KV state does not know of.
            kv.loaded(0)?;
        }
        loaded?;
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

    /// A pool of `ram` pages in front of a file of `disk` pages; `None` without a GPU (pinned memory needs one).
    fn pool(ram: usize, disk: usize) -> Option<Pool> {
        let Ok(stream) = cutile::cuda_core::Context::new(0).and_then(|c| c.new_stream()) else {
            assert!(std::env::var_os("GLIMMER_REQUIRE").is_none(), "no GPU");
            return None;
        };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-session-disk");
        Some(Pool::new(stream, ram * PAGE, Some((DiskFile::create(&dir).unwrap(), disk * PAGE))))
    }

    /// An object of the pool and what it should hold.
    #[derive(Default)]
    struct Obj {
        paged: Paged,
        want: Vec<u8>,
    }

    impl Obj {
        /// Writes bytes of `seed` over `[at, at + len)`, growing the object to hold them.
        fn write(&mut self, pool: &mut Pool, at: usize, len: usize, seed: usize) -> Result<()> {
            let src: Vec<u8> = (0..len).map(|i| ((i + seed * 131) % 251) as u8).collect();
            let end = self.want.len().max(at + len);
            assert!(pool.reserve(pages_for(end) - self.paged.pages.len())?, "no room");
            pool.grow(&mut self.paged, end);
            let mut pieces = Vec::new();
            Pool::pieces(&self.paged, at, Mem::Host(src.as_ptr().cast_mut()), len, &mut pieces);
            pool.clock += 1;
            pool.touch(&self.paged);
            pool.put(pieces)?;
            self.want.resize(end, 0);
            self.want[at..at + len].copy_from_slice(&src);
            Ok(())
        }

        fn read(&self, pool: &mut Pool, at: usize, len: usize) -> Result<Vec<u8>> {
            let mut out = vec![0; len];
            let mut pieces = Vec::new();
            Pool::pieces(&self.paged, at, Mem::Host(out.as_mut_ptr()), len, &mut pieces);
            pool.get(&pieces)?;
            sync(&pool.stream)?;
            Ok(out)
        }

        fn check(&self, pool: &mut Pool) {
            let got = self.read(pool, 0, self.want.len()).unwrap();
            assert!(got == self.want, "other bytes at {:?}", got.iter().zip(&self.want).position(|(a, b)| a != b));
        }
    }

    fn check_pages(pool: &Pool) {
        let ram: Vec<u32> = pool.pages.iter().filter_map(|p| p.ram).chain(pool.free.iter().copied()).collect();
        let mut unique = ram.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!((unique.len(), ram.len()), (pool.pinned, pool.pinned), "a RAM page lost or owned twice");
        let d = pool.disk.as_ref().unwrap();
        let slots: Vec<u32> = pool.pages.iter().filter_map(|p| p.slot).chain(d.free_slots.iter().copied()).collect();
        let mut unique = slots.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!((unique.len(), slots.len()), (d.next_slot as usize, d.next_slot as usize), "a slot lost or owned twice");
        assert!(d.next_slot as usize <= d.max);
    }

    /// Objects larger than the RAM budget, updated in part while only on disk, released and reused.
    #[test]
    fn glimmer_session_tier() {
        let Some(mut p) = pool(4, 64) else { return };
        let mut a = Obj::default();
        a.write(&mut p, 0, 10 * PAGE + 12345, 1).unwrap();
        a.check(&mut p);
        let mut b = Obj::default();
        b.write(&mut p, 0, 7 * PAGE, 2).unwrap();
        a.check(&mut p);
        b.check(&mut p);
        check_pages(&p);
        // Parts of pages that are only in the file, then an append.
        p.drop_ram();
        assert_eq!(p.resident(), 0);
        a.write(&mut p, PAGE + 100, 4000, 3).unwrap();
        a.write(&mut p, 3 * PAGE - 50, 100, 4).unwrap();
        a.write(&mut p, a.want.len(), 3 * PAGE, 5).unwrap();
        a.check(&mut p);
        p.drop_ram();
        a.check(&mut p);
        b.check(&mut p);
        check_pages(&p);
        // Rewritten while its write is held back.
        p.hold_writes(true);
        let mut c = Obj::default();
        c.write(&mut p, 0, 2 * PAGE, 6).unwrap();
        c.write(&mut p, 10, 100, 7).unwrap();
        c.check(&mut p);
        p.drop_ram();
        c.check(&mut p);
        // Released with writes queued; the pages serve another.
        p.hold_writes(true);
        c.write(&mut p, 0, 2 * PAGE, 8).unwrap();
        p.release(&mut c.paged, 0);
        p.release(&mut b.paged, PAGE);
        b.want.truncate(PAGE);
        p.hold_writes(false);
        let mut d = Obj::default();
        d.write(&mut p, 0, 9 * PAGE, 9).unwrap();
        p.drop_ram();
        for o in [&a, &b, &d] {
            o.check(&mut p);
        }
        check_pages(&p);
        assert_eq!(p.live, a.paged.pages.len() + b.paged.pages.len() + d.paged.pages.len());
        // The disk budget is the capacity.
        assert!(!p.reserve(64 - p.live + 1).unwrap() && p.reserve(64 - p.live).unwrap());
    }

    #[test]
    fn glimmer_session_tier_faults() {
        let Some(mut p) = pool(4, 64) else { return };
        let mut a = Obj::default();
        a.write(&mut p, 0, 6 * PAGE, 1).unwrap();
        p.drop_ram();
        let faults = |p: &Pool, f| p.disk.as_ref().unwrap().file.set_faults(f);
        for f in [Faults { read: true, ..Default::default() }, Faults { corrupt: true, ..Default::default() }] {
            faults(&p, f);
            assert!(a.read(&mut p, 0, a.want.len()).is_err());
            // Nor is a damaged page taken in for an update.
            assert!(a.write(&mut p, 100, 100, 2).is_err());
            faults(&p, Faults::default());
            a.check(&mut p);
        }
        check_pages(&p);

        // A full disk: what fits in RAM is still parked and read back, more is refused or fails.
        faults(&p, Faults { write: true, ..Default::default() });
        p.release(&mut a.paged, 0);
        a.want.clear();
        a.write(&mut p, 0, 2 * PAGE, 3).unwrap();
        p.drop_ram();
        assert!(!p.disk_up() && p.capacity() == 4);
        a.check(&mut p);
        let mut b = Obj::default();
        assert!(!p.reserve(3).unwrap() && p.reserve(2).unwrap());
        b.write(&mut p, 0, 2 * PAGE, 4).unwrap();
        a.check(&mut p);
        b.check(&mut p);
        check_pages(&p);
        // Failing in the middle of an object larger than RAM: an error, not a hang.
        p.release(&mut a.paged, 0);
        p.release(&mut b.paged, 0);
        p.disk.as_mut().unwrap().failed = None;
        let mut c = Obj::default();
        assert!(c.write(&mut p, 0, 12 * PAGE, 5).is_err());
        p.release(&mut c.paged, 0);
        check_pages(&p);
        assert_eq!(p.live, 0);

        // It comes back.
        faults(&p, Faults::default());
        p.disk.as_mut().unwrap().failed = None;
        let mut d = Obj::default();
        d.write(&mut p, 0, 12 * PAGE, 6).unwrap();
        p.drop_ram();
        d.check(&mut p);
    }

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
