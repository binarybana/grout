//! I/O probe behind the disk tier of parked sessions (`glimmer::disk`): how fast pinned pages reach a private file
//! and come back to the device, by method. Nothing here reads a checkpoint.
//!
//! `gpu-run -m "disk io probe" -M 8 -- target/release/examples/glimmer_disk_io [dir] [MiB]`

use anyhow::{Result, anyhow, ensure};
use cutile::cuda_core::{Context, PinnedHostBuffer, sys};
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::time::Instant;

const PAGE: usize = 2 << 20;
const FS_IOC_SETFLAGS: libc::c_ulong = 0x4008_6602;
const FS_NOCOW_FL: libc::c_long = 0x0080_0000;

fn check(r: sys::CUresult) -> Result<()> {
    ensure!(r == sys::cudaError_enum_CUDA_SUCCESS, "CUDA error {r}");
    Ok(())
}

fn open(dir: &str, nocow: bool, direct: bool) -> Result<File> {
    let f = OpenOptions::new().read(true).write(true).mode(0o600).custom_flags(libc::O_TMPFILE).open(dir)?;
    if nocow {
        let flags = FS_NOCOW_FL;
        // SAFETY: the ioctl reads one long.
        let r = unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_SETFLAGS, &flags) };
        ensure!(r == 0, "NOCOW: {}", std::io::Error::last_os_error());
    }
    if direct {
        // SAFETY: flags of an open descriptor.
        let r = unsafe { libc::fcntl(f.as_raw_fd(), libc::F_SETFL, libc::O_DIRECT) };
        ensure!(r == 0, "O_DIRECT: {}", std::io::Error::last_os_error());
    }
    Ok(f)
}

fn drop_cache(f: &File) -> Result<()> {
    f.sync_all()?;
    // SAFETY: advice on an open descriptor.
    unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    Ok(())
}

struct Ptr(*mut u8);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

fn parallel(threads: usize, n: usize, f: &(dyn Fn(usize) -> std::io::Result<()> + Sync)) -> Result<()> {
    std::thread::scope(|s| {
        let h: Vec<_> = (0..threads).map(|t| s.spawn(move || (t..n).step_by(threads).try_for_each(f))).collect();
        h.into_iter().try_for_each(|h| h.join().map_err(|_| anyhow!("thread"))?.map_err(Into::into))
    })
}

fn gbs(bytes: usize, t: Instant) -> String {
    format!("{:6.2} GB/s ({:6.0} ms)", bytes as f64 / t.elapsed().as_secs_f64() / 1e9, t.elapsed().as_secs_f64() * 1e3)
}

fn main() -> Result<()> {
    let dir = std::env::args().nth(1).unwrap_or_else(|| format!("{}/.cache/grout-glimmer", std::env::var("HOME").unwrap()));
    let bytes = std::env::args().nth(2).map_or(Ok(1536), |s| s.parse::<usize>())? << 20;
    let pages = bytes / PAGE;
    let ctx = Context::new(0).map_err(|e| anyhow!("{e:?}"))?;
    let stream = ctx.new_stream().map_err(|e| anyhow!("{e:?}"))?;
    let h = stream.cu_stream();
    let mut pinned = PinnedHostBuffer::<u8>::zeroed(stream.context(), bytes).map_err(|e| anyhow!("{e:?}"))?;
    // Incompressible, as KV rows are.
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    // SAFETY: the buffer holds `bytes` bytes, 8-byte aligned.
    for w in unsafe { std::slice::from_raw_parts_mut(pinned.as_mut_ptr() as *mut u64, bytes / 8) } {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *w = x;
    }
    let base = Ptr(unsafe { pinned.as_mut_ptr() });
    let mut dev = 0;
    check(unsafe { sys::cuMemAlloc_v2(&mut dev, bytes) })?;
    let sync = || check(unsafe { sys::cuStreamSynchronize(h) });
    let htod = |at: usize, src: *const u8, n: usize| check(unsafe { sys::cuMemcpyHtoDAsync_v2(dev + at as u64, src as _, n, h) });

    let t = Instant::now();
    htod(0, base.0, bytes)?;
    sync()?;
    println!("RAM -> device                                   {}", gbs(bytes, t));

    let page = |i: usize| -> &[u8] {
        let _ = &base;
        // SAFETY: page `i` of the buffer.
        unsafe { std::slice::from_raw_parts(base.0.add(i * PAGE), PAGE) }
    };
    for (nocow, direct) in [(false, false), (false, true), (true, true)] {
        for threads in [1, 2, 4, 8] {
            let f = open(&dir, nocow, direct)?;
            let t = Instant::now();
            parallel(threads, pages, &|i| f.write_all_at(page(i), (i * PAGE) as u64))?;
            let w = gbs(bytes, t);
            f.sync_data()?;
            println!("write nocow={nocow:<5} direct={direct:<5} {threads} threads      {w}, with fdatasync {}", gbs(bytes, t));
        }
    }

    // Reads into pinned staging buffers (two halves, so that one is read while the other is copied to the device).
    const BATCH: usize = 16;
    let mut staging = PinnedHostBuffer::<u8>::zeroed(stream.context(), 2 * BATCH * PAGE).map_err(|e| anyhow!("{e:?}"))?;
    let st = Ptr(unsafe { staging.as_mut_ptr() });
    for (nocow, direct) in [(false, false), (false, true), (true, true)] {
        let f = open(&dir, nocow, direct)?;
        parallel(4, pages, &|i| f.write_all_at(page(i), (i * PAGE) as u64))?;
        for threads in [1, 2, 4, 8] {
            drop_cache(&f)?;
            let t = Instant::now();
            for (b, first) in (0..pages).step_by(BATCH).enumerate() {
                let half = b % 2;
                if b >= 2 {
                    sync()?;
                }
                let n = BATCH.min(pages - first);
                parallel(threads, n, &|k| {
                    let _ = &st;
                    // SAFETY: slot `k` of this half, which nothing else touches.
                    let s = unsafe { std::slice::from_raw_parts_mut(st.0.add((half * BATCH + k) * PAGE), PAGE) };
                    f.read_exact_at(s, ((first + k) * PAGE) as u64)
                })?;
                for k in 0..n {
                    htod((first + k) * PAGE, unsafe { st.0.add((half * BATCH + k) * PAGE) }, PAGE)?;
                }
            }
            sync()?;
            println!("read  nocow={nocow:<5} direct={direct:<5} {threads} threads -> device {}", gbs(bytes, t));
        }
        if !direct {
            drop_cache(&f)?;
        }
    }

    // A file mapping.
    for nocow in [false, true] {
        let f = open(&dir, nocow, false)?;
        parallel(4, pages, &|i| f.write_all_at(page(i), (i * PAGE) as u64))?;
        for (name, advice, populate) in [("plain", None, false), ("MADV_SEQUENTIAL", Some(libc::MADV_SEQUENTIAL), false), ("MAP_POPULATE", None, true)] {
            drop_cache(&f)?;
            let t = Instant::now();
            let flags = libc::MAP_SHARED | if populate { libc::MAP_POPULATE } else { 0 };
            // SAFETY: a fresh mapping of the whole file.
            let m = unsafe { libc::mmap(std::ptr::null_mut(), bytes, libc::PROT_READ, flags, f.as_raw_fd(), 0) };
            ensure!(m != libc::MAP_FAILED, "mmap");
            if let Some(a) = advice {
                unsafe { libc::madvise(m, bytes, a) };
            }
            // Longest single enqueue: the calling thread takes the page faults.
            let mut worst = 0.0f64;
            for i in 0..pages {
                let e = Instant::now();
                htod(i * PAGE, unsafe { (m as *const u8).add(i * PAGE) }, PAGE)?;
                worst = worst.max(e.elapsed().as_secs_f64() * 1e3);
            }
            sync()?;
            println!("mmap  nocow={nocow:<5} {name:<15} -> device      {}, worst 2 MiB copy call {worst:.1} ms", gbs(bytes, t));
            unsafe { libc::munmap(m, bytes) };
        }
        for (name, flags) in [("read-write", 0), ("read-only", 8)] {
            let prot = if flags == 0 { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_READ };
            let m = unsafe { libc::mmap(std::ptr::null_mut(), bytes, prot, libc::MAP_SHARED, f.as_raw_fd(), 0) };
            ensure!(m != libc::MAP_FAILED, "mmap");
            let t = Instant::now();
            let r = unsafe { sys::cuMemHostRegister_v2(m, bytes, flags) };
            println!("cuMemHostRegister of a {name} file mapping (nocow={nocow}): CUresult {r} after {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
            if r == sys::cudaError_enum_CUDA_SUCCESS {
                check(unsafe { sys::cuMemHostUnregister(m) })?;
            }
            unsafe { libc::munmap(m, bytes) };
        }
    }
    Ok(())
}
