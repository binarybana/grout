//! Streaming checkpoint upload for `weights::load`.
//!
//! The loader first plans every large tensor as a [`Job`]: a byte range of a
//! checkpoint file plus where it goes on the device, either straight into its
//! final tensor (packed experts) or into a bf16 scratch buffer that a
//! conversion kernel then turns into the final f16 / Q8_0 tensor. [`run`]
//! executes the plan in file order: one reader thread per pinned staging
//! buffer `pread`s chunks (page-cache-resident pages buffered and in
//! parallel, the rest O_DIRECT) while the main thread issues the async H2D
//! copies in order, so the read is the only serial cost. Everything is on
//! one stream, which orders each conversion after its copies and each
//! scratch reuse after the previous conversion.

use anyhow::{Context, Result, anyhow, ensure};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::{self as cc, Event, Stream};
use rayon::prelude::*;
use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Launches a conversion reading the job's bytes from the scratch pointer.
pub(crate) type Convert = Box<dyn FnOnce(&ExecutionContext, u64) -> Result<()>>;

pub(crate) enum Dst {
    /// Copy the bytes to this device address.
    Device(u64),
    /// Copy into scratch, then convert.
    Convert(Convert),
}

pub(crate) struct Job {
    pub file: usize,
    pub off: u64,
    pub len: usize,
    pub dst: Dst,
}

#[derive(Default)]
pub(crate) struct Stats {
    pub bytes: u64,
    /// Reader time filling staging buffers (summed over readers), main-thread
    /// time waiting for the next filled buffer, launching conversions (incl.
    /// their JIT), the final stream sync, and allocating pinned buffers.
    pub read_s: f64,
    pub wait_s: f64,
    pub convert_s: f64,
    pub sync_s: f64,
    pub setup_s: f64,
}

const ALIGN: usize = 4096;

/// Bytes and summed thread time of page-cache (resident) and O_DIRECT reads.
pub(crate) static CACHED_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static CACHED_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static DIRECT_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static DIRECT_NS: AtomicU64 = AtomicU64::new(0);
const O_DIRECT: i32 = 0o40000;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

struct Pinned {
    ptr: *mut u8,
}

impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe {
            let _ = cc::memory::free_host(self.ptr.cast());
        }
    }
}

/// How chunks are read.
#[derive(Clone, Copy, PartialEq)]
enum ReadMode {
    /// Through the page cache.
    Buffered,
    /// O_DIRECT (bypasses the page cache; ~3.5 GB/s on this disk vs ~2 GB/s
    /// for cold buffered reads).
    Direct,
    /// Per piece: buffered if every page is resident (`mincore`), else
    /// O_DIRECT. The default.
    Hybrid,
}

/// One checkpoint file: a buffered and an O_DIRECT handle, and a mapping
/// for `mincore` (never read through).
struct Source {
    buffered: File,
    direct: Option<File>,
    map: Option<memmap2::Mmap>,
}

impl Source {
    fn resident(&self, at: u64, len: usize) -> bool {
        let Some(map) = &self.map else { return false };
        let page = ALIGN as u64;
        let start = at - at % page;
        let end = (at + len as u64).min(map.len() as u64);
        if end <= start {
            return true;
        }
        let pages = (end - start).div_ceil(page) as usize;
        let mut vec = vec![0u8; pages];
        // SAFETY: the range lies in the mapping; `vec` has one byte per page.
        let r = unsafe {
            libc::mincore(
                map.as_ptr().add(start as usize) as *mut libc::c_void,
                (end - start) as usize,
                vec.as_mut_ptr(),
            )
        };
        r == 0 && vec.iter().all(|b| b & 1 == 1)
    }
}

/// Reads `buf.len()` bytes at `off` (both `ALIGN`-aligned; the length may
/// run past EOF, where a short read is fine). Page-cache reads go in
/// parallel `piece`-sized preads (memory bound); O_DIRECT reads go as one
/// pread per run of non-resident pieces (this disk streams ~4 GB/s with
/// large requests but only ~3 GB/s as parallel 2 MB ones).
fn fill(src: &Source, buf: &mut [u8], off: u64, piece: usize, mode: ReadMode) -> Result<()> {
    // (O_DIRECT?, length) runs over the buffer.
    let mut runs: Vec<(bool, usize)> = Vec::new();
    let mut at = off;
    let mut left = buf.len();
    while left > 0 {
        let n = piece.min(left);
        let direct = src.direct.is_some()
            && match mode {
                ReadMode::Buffered => false,
                ReadMode::Direct => true,
                ReadMode::Hybrid => !src.resident(at, n),
            };
        match runs.last_mut() {
            Some((true, len)) if direct => *len += n,
            _ => runs.push((direct, n)),
        }
        at += n as u64;
        left -= n;
    }
    let mut tasks: Vec<(bool, &mut [u8], u64)> = Vec::with_capacity(runs.len());
    let mut rest = buf;
    let mut at = off;
    for (direct, n) in runs {
        let (head, tail) = rest.split_at_mut(n);
        tasks.push((direct, head, at));
        rest = tail;
        at += n as u64;
    }
    tasks
        .into_par_iter()
        .try_for_each(|(direct, c, at)| {
            let file = if direct {
                src.direct.as_ref().unwrap()
            } else {
                &src.buffered
            };
            let t0 = Instant::now();
            let mut done = 0;
            while done < c.len() {
                let n = file.read_at(&mut c[done..], at + done as u64)?;
                if n == 0 {
                    break;
                }
                done += n;
            }
            let (b, ns) = if direct {
                (&DIRECT_BYTES, &DIRECT_NS)
            } else {
                (&CACHED_BYTES, &CACHED_NS)
            };
            b.fetch_add(done as u64, Ordering::Relaxed);
            ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            Ok::<_, std::io::Error>(())
        })
        .with_context(|| format!("checkpoint read at {off} failed"))
}

/// Executes `jobs` (any order; run in file order) on `stream`, then syncs.
pub(crate) fn run(files: &[PathBuf], mut jobs: Vec<Job>, stream: &Arc<Stream>) -> Result<Stats> {
    let t0 = Instant::now();
    for c in [&CACHED_BYTES, &CACHED_NS, &DIRECT_BYTES, &DIRECT_NS] {
        c.store(0, Ordering::Relaxed);
    }
    let mut st = Stats::default();
    jobs.sort_by_key(|j| (j.file, j.off));
    let chunk = env_usize("GROUT_LOAD_CHUNK_MB", 64) << 20;
    let piece = (env_usize("GROUT_LOAD_PIECE_KB", 2048) << 10).next_multiple_of(ALIGN);
    let nbuf = env_usize("GROUT_LOAD_BUFFERS", 4).max(2);
    let mode = match std::env::var("GROUT_LOAD_DIRECT").as_deref() {
        Ok("0") => ReadMode::Buffered,
        Ok(_) => ReadMode::Direct,
        Err(_) => ReadMode::Hybrid,
    };
    let ctx_cu = stream.context().clone();
    ctx_cu
        .bind_to_thread()
        .map_err(|e| anyhow!("bind context: {e:?}"))?;

    let handles: Vec<Source> = files
        .iter()
        .map(|p| {
            let open = |flags: i32| {
                std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(flags)
                    .open(p)
                    .with_context(|| format!("failed to open {}", p.display()))
            };
            let buffered = open(0)?;
            let direct = match mode {
                ReadMode::Buffered => None,
                // Falls back to buffered reads where O_DIRECT is unsupported.
                _ => open(O_DIRECT).ok(),
            };
            let map = match mode {
                ReadMode::Hybrid => unsafe { memmap2::Mmap::map(&buffered) }.ok(),
                _ => None,
            };
            Ok(Source {
                buffered,
                direct,
                map,
            })
        })
        .collect::<Result<_>>()?;

    let scratch_len = jobs
        .iter()
        .filter(|j| matches!(j.dst, Dst::Convert(_)))
        .map(|j| j.len)
        .max()
        .unwrap_or(0);
    let scratch = if scratch_len > 0 {
        unsafe { cc::malloc_async(scratch_len, stream) }
            .map_err(|e| anyhow!("scratch alloc: {e:?}"))?
    } else {
        0
    };
    // Room for the O_DIRECT lead-in and round-up.
    let buf_len = chunk + 2 * ALIGN;
    let bufs: Vec<Pinned> = (0..nbuf)
        .map(|_| {
            let ptr = unsafe { cc::memory::malloc_host(buf_len) }
                .map_err(|e| anyhow!("pinned alloc: {e:?}"))?;
            Ok(Pinned { ptr: ptr.cast() })
        })
        .collect::<Result<_>>()?;
    let ctx = ExecutionContext::new(stream.clone());
    st.setup_s = t0.elapsed().as_secs_f64();

    // Split the jobs into chunks: what the readers read (file, aligned
    // start, aligned length) and what the main thread does with each.
    struct Step {
        dst: u64,
        lead: usize,
        n: usize,
        convert: Option<Convert>,
    }
    let mut reads: Vec<(usize, u64, usize)> = Vec::new();
    let mut steps: Vec<Step> = Vec::new();
    for job in jobs {
        let base = match job.dst {
            Dst::Device(p) => p,
            Dst::Convert(_) => scratch,
        };
        st.bytes += job.len as u64;
        let mut done = 0usize;
        while done < job.len {
            let n = chunk.min(job.len - done);
            let at = job.off + done as u64;
            let start = at - at % ALIGN as u64;
            let lead = (at - start) as usize;
            let len = (lead + n).next_multiple_of(ALIGN);
            ensure!(len <= buf_len, "staging overflow");
            reads.push((job.file, start, len));
            steps.push(Step {
                dst: base + done as u64,
                lead,
                n,
                convert: None,
            });
            done += n;
        }
        if let Dst::Convert(f) = job.dst {
            steps.last_mut().context("empty conversion job")?.convert = Some(f);
        }
    }

    // One reader thread per staging buffer: reader r fills chunks r, r + nbuf,
    // ..., each after the H2D of its buffer's previous chunk has completed, so
    // up to `nbuf` reads are in flight while the main thread issues copies in
    // order.
    struct Buf(*mut u8);
    // SAFETY: each buffer is used by one reader at a time, and by the copy
    // engine only between the main thread's enqueue and the event.
    unsafe impl Send for Buf {}
    let (reads, handles) = (&reads, &handles);
    std::thread::scope(|scope| -> Result<()> {
        let mut free_tx = Vec::new();
        let mut filled_rx = Vec::new();
        for (r, buf) in bufs.iter().enumerate() {
            let (ftx, frx) = std::sync::mpsc::channel::<Event>();
            let (dtx, drx) = std::sync::mpsc::channel::<Result<f64>>();
            free_tx.push(ftx);
            filled_rx.push(drx);
            let buf = Buf(buf.ptr);
            let ctx_cu = ctx_cu.clone();
            scope.spawn(move || {
                let buf = buf;
                let _ = ctx_cu.bind_to_thread();
                for (k, &(file, start, len)) in reads.iter().enumerate().skip(r).step_by(nbuf) {
                    if k >= nbuf {
                        // The previous chunk's copy out of this buffer.
                        let Ok(ev) = frx.recv() else { return };
                        if let Err(e) = ev.synchronize() {
                            let _ = dtx.send(Err(anyhow!("event sync: {e:?}")));
                            return;
                        }
                    }
                    let t = Instant::now();
                    // SAFETY: no copy reads this buffer now (event above).
                    let slice = unsafe { std::slice::from_raw_parts_mut(buf.0, len) };
                    let res = fill(&handles[file], slice, start, piece, mode)
                        .map(|_| t.elapsed().as_secs_f64());
                    let failed = res.is_err();
                    if dtx.send(res).is_err() || failed {
                        return;
                    }
                }
            });
        }
        for (k, step) in steps.into_iter().enumerate() {
            let r = k % nbuf;
            let tw = Instant::now();
            let fill_s = filled_rx[r]
                .recv()
                .map_err(|_| anyhow!("reader {r} exited"))??;
            st.wait_s += tw.elapsed().as_secs_f64();
            st.read_s += fill_s;
            unsafe {
                cc::memcpy_htod_async(step.dst, bufs[r].ptr.add(step.lead), step.n, stream)
                    .map_err(|e| anyhow!("H2D: {e:?}"))?;
            }
            let ev = stream
                .record_event(None)
                .map_err(|e| anyhow!("record event: {e:?}"))?;
            let _ = free_tx[r].send(ev);
            if let Some(f) = step.convert {
                let tc = Instant::now();
                f(&ctx, scratch)?;
                st.convert_s += tc.elapsed().as_secs_f64();
            }
        }
        Ok(())
    })?;
    let ts = Instant::now();
    stream
        .synchronize()
        .map_err(|e| anyhow!("stream sync: {e:?}"))?;
    drop(ctx);
    if scratch != 0 {
        unsafe { cc::free_async(scratch, stream) }.map_err(|e| anyhow!("free: {e:?}"))?;
    }
    drop(bufs);
    st.sync_s = ts.elapsed().as_secs_f64();
    Ok(st)
}
