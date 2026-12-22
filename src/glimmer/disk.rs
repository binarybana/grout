//! The file behind the disk tier of parked sessions (owner: BACKEND): [`PAGE`]-sized slots of one private file, written
//! and read by a few I/O threads from and into page-aligned buffers of the caller. No CUDA here; which page lives where
//! is [`super::park`]'s business.
//!
//! **Private**: the file is created with `O_TMPFILE | O_EXCL` and mode 0600, so it never has a name, no other user can
//! open it, and it is gone with the process however that ends.
//!
//! **I/O**: `O_DIRECT` on a file without copy-on-write (`FS_NOCOW_FL`: on btrfs this also turns compression and btrfs's
//! checksums off, without which direct writes fall back to buffered ones). Each page therefore carries a CRC32C of its
//! own, checked on every read. Reads go before writes, and [`DiskFile::hold`] keeps queued writes back while a session
//! is being loaded.

use super::park::PAGE;
use anyhow::{Context as _, Result, bail, ensure};
use std::collections::{HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

/// I/O threads: the drive's large-read rate needs a queue depth of about four.
const THREADS: usize = 4;
const TMPFS_MAGIC: i64 = 0x0102_1994;
const RAMFS_MAGIC: i64 = 0x8584_58f6;
const FS_IOC_SETFLAGS: libc::c_ulong = 0x4008_6602;
const FS_NOCOW_FL: libc::c_long = 0x0080_0000;

/// CRC32C of `b` (hardware where there is one).
pub fn crc32c(b: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: the feature is there.
        return unsafe { crc32c_sse42(b) };
    }
    crc32c_table(b)
}

fn crc32c_table(b: &[u8]) -> u32 {
    !b.iter().fold(!0u32, |c, &x| (0..8).fold(c ^ x as u32, |c, _| (c >> 1) ^ (0x82f6_3b78 & (c & 1).wrapping_neg())))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42(b: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u64};
    let (words, rest) = b.split_at(b.len() & !7);
    let c = words.chunks_exact(8).fold(!0u32 as u64, |c, w| _mm_crc32_u64(c, u64::from_le_bytes(w.try_into().unwrap())));
    !rest.iter().fold(c as u32, |c, &x| _mm_crc32_u8(c, x))
}

/// Failures a test can ask for.
#[derive(Default, Clone, Copy, Debug)]
pub struct Faults {
    /// Writes fail as on a full disk.
    pub write: bool,
    /// Reads fail.
    pub read: bool,
    /// Reads return one flipped bit.
    pub corrupt: bool,
}

#[derive(Clone, Copy)]
struct Buf(*mut u8);
// SAFETY: the buffer is the job's until the job is reported done (see `write` and `read`).
unsafe impl Send for Buf {}

struct Write {
    page: u32,
    slot: u32,
    buf: Buf,
}

struct Read {
    tag: usize,
    slot: u32,
    buf: Buf,
    crc: u32,
}

#[derive(Default)]
struct Queue {
    writes: VecDeque<Write>,
    reads: VecDeque<Read>,
    /// Pages whose write a thread has taken.
    writing: HashSet<u32>,
    written: Vec<(u32, Result<u32, io::ErrorKind>)>,
    read: Vec<(usize, Result<(), String>)>,
    hold: bool,
    shutdown: bool,
    faults: Faults,
}

struct Shared {
    file: File,
    q: Mutex<Queue>,
    work: Condvar,
    done: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.q.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn run(&self) {
        let mut q = self.lock();
        loop {
            if q.shutdown {
                return;
            }
            let faults = q.faults;
            if let Some(r) = q.reads.pop_front() {
                drop(q);
                let res = self.do_read(&r, faults);
                q = self.lock();
                q.read.push((r.tag, res));
            } else if let Some(w) = (!q.hold).then(|| q.writes.pop_front()).flatten() {
                q.writing.insert(w.page);
                drop(q);
                let res = self.do_write(&w, faults);
                q = self.lock();
                q.writing.remove(&w.page);
                q.written.push((w.page, res));
            } else {
                q = self.work.wait(q).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            self.done.notify_all();
        }
    }

    fn do_write(&self, w: &Write, faults: Faults) -> Result<u32, io::ErrorKind> {
        // SAFETY: nobody writes the buffer until the job is done.
        let b = unsafe { std::slice::from_raw_parts(w.buf.0, PAGE) };
        let crc = crc32c(b);
        if faults.write {
            return Err(io::ErrorKind::StorageFull);
        }
        self.file.write_all_at(b, w.slot as u64 * PAGE as u64).map(|()| crc).map_err(|e| e.kind())
    }

    fn do_read(&self, r: &Read, faults: Faults) -> Result<(), String> {
        // SAFETY: the buffer is this job's alone until it is done.
        let b = unsafe { std::slice::from_raw_parts_mut(r.buf.0, PAGE) };
        if faults.read {
            return Err("injected read error".into());
        }
        self.file.read_exact_at(b, r.slot as u64 * PAGE as u64).map_err(|e| format!("read: {e}"))?;
        if faults.corrupt {
            b[12345] ^= 4;
        }
        if crc32c(b) != r.crc {
            return Err("checksum mismatch".into());
        }
        Ok(())
    }
}

/// The directory of `GROUT_GLIMMER_SESSION_DIR`, or `~/.cache/grout-glimmer`.
pub fn default_dir() -> Result<PathBuf> {
    if let Some(d) = std::env::var_os("GROUT_GLIMMER_SESSION_DIR").filter(|d| !d.is_empty()) {
        return Ok(d.into());
    }
    let cache = std::env::var_os("XDG_CACHE_HOME").filter(|d| !d.is_empty()).map(PathBuf::from);
    let cache = cache.or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")));
    Ok(cache.context("no HOME: set GROUT_GLIMMER_SESSION_DIR")?.join("grout-glimmer"))
}

pub struct DiskFile {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
    /// `O_DIRECT` is in effect.
    pub direct: bool,
}

impl DiskFile {
    /// A new private file in `dir` (created for the user alone if missing), which must be on a disk.
    pub fn create(dir: &Path) -> Result<Self> {
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir).with_context(|| format!("create {}", dir.display()))?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .mode(0o600)
            .custom_flags(libc::O_TMPFILE | libc::O_EXCL)
            .open(dir)
            .with_context(|| format!("a private file in {}", dir.display()))?;
        let fd = file.as_raw_fd();
        // SAFETY: fills a zeroed statfs of an open descriptor.
        let mut fs: libc::statfs = unsafe { std::mem::zeroed() };
        ensure!(unsafe { libc::fstatfs(fd, &mut fs) } == 0, "statfs {}: {}", dir.display(), io::Error::last_os_error());
        if [TMPFS_MAGIC, RAMFS_MAGIC].contains(&(fs.f_type as i64)) {
            bail!("{} is in RAM (tmpfs): a session file there would take the memory it is meant to save", dir.display());
        }
        // Both only speed things up, and a filesystem may have neither.
        let flags = FS_NOCOW_FL;
        // SAFETY: the ioctl reads one long; fcntl changes the flags of an open descriptor.
        let direct = unsafe {
            libc::ioctl(fd, FS_IOC_SETFLAGS, &flags);
            libc::fcntl(fd, libc::F_SETFL, libc::O_DIRECT) == 0
        };
        let shared = Arc::new(Shared { file, q: Mutex::default(), work: Condvar::new(), done: Condvar::new() });
        let threads = (0..THREADS)
            .map(|_| {
                let s = shared.clone();
                std::thread::Builder::new().name("session-io".into()).spawn(move || s.run())
            })
            .collect::<io::Result<_>>()?;
        Ok(Self { shared, threads, direct })
    }

    /// Queues a write of the page at `buf` to `slot`; `page` names it in [`DiskFile::written`].
    ///
    /// # Safety
    /// `buf` holds [`PAGE`] bytes, page aligned, that stay valid and unchanged until the write is reported by
    /// [`DiskFile::written`] or taken back by [`DiskFile::cancel`].
    pub unsafe fn write(&self, page: u32, slot: u32, buf: *const u8) {
        self.shared.lock().writes.push_back(Write { page, slot, buf: Buf(buf.cast_mut()) });
        self.shared.work.notify_one();
    }

    /// Queues a read of `slot` into `buf`, whose bytes must have CRC32C `crc`.
    ///
    /// # Safety
    /// `buf` holds [`PAGE`] bytes, page aligned, that nothing else touches until [`DiskFile::wait_read`] returns `tag`.
    pub unsafe fn read(&self, tag: usize, slot: u32, buf: *mut u8, crc: u32) {
        self.shared.lock().reads.push_back(Read { tag, slot, buf: Buf(buf), crc });
        self.shared.work.notify_one();
    }

    /// One finished read (waits; there must be one outstanding).
    pub fn wait_read(&self) -> (usize, Result<(), String>) {
        let mut q = self.shared.lock();
        loop {
            if let Some(r) = q.read.pop() {
                return r;
            }
            q = self.shared.done.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The writes finished since the last call: (page, CRC32C of what was written).
    pub fn written(&self) -> Vec<(u32, Result<u32, io::ErrorKind>)> {
        std::mem::take(&mut self.shared.lock().written)
    }

    /// Waits until a write has finished that [`DiskFile::written`] has not returned yet. False if none is under way.
    /// Ends a hold: nothing would finish under it.
    pub fn wait_written(&self) -> bool {
        self.hold(false);
        let mut q = self.shared.lock();
        loop {
            if !q.written.is_empty() {
                return true;
            }
            if q.writes.is_empty() && q.writing.is_empty() {
                return false;
            }
            q = self.shared.done.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Takes the write of `page` back: afterwards nothing reads its buffer, and it is not reported.
    pub fn cancel(&self, page: u32) {
        let mut q = self.shared.lock();
        q.writes.retain(|w| w.page != page);
        while q.writing.contains(&page) {
            q = self.shared.done.wait(q).unwrap_or_else(|e| e.into_inner());
        }
        q.written.retain(|w| w.0 != page);
    }

    /// Queued writes wait while held.
    pub fn hold(&self, hold: bool) {
        self.shared.lock().hold = hold;
        if !hold {
            self.shared.work.notify_all();
        }
    }

    pub fn set_faults(&self, faults: Faults) {
        self.shared.lock().faults = faults;
    }

    pub fn file(&self) -> &File {
        &self.shared.file
    }
}

impl Drop for DiskFile {
    /// Queued writes are dropped; the ones under way finish.
    fn drop(&mut self) {
        self.shared.lock().shutdown = true;
        self.shared.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::MetadataExt;

    /// Page-aligned pages.
    fn pages(n: usize) -> (Vec<u8>, usize) {
        let v = vec![0u8; n * PAGE + 4096];
        let off = v.as_ptr().align_offset(4096);
        (v, off)
    }

    fn test_dir() -> PathBuf {
        // Not under /tmp, which is tmpfs here and refused.
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-session-disk")
    }

    #[test]
    fn glimmer_disk_crc() {
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
        let data: Vec<u8> = (0..10_003u32).map(|i| (i * 7) as u8).collect();
        assert_eq!(crc32c(&data), crc32c_table(&data));
    }

    #[test]
    fn glimmer_disk_file() -> Result<()> {
        let d = DiskFile::create(&test_dir())?;
        let m = d.file().metadata()?;
        assert_eq!((m.nlink(), m.mode() & 0o777), (0, 0o600), "private and unnamed");
        assert!(DiskFile::create(Path::new("/dev/shm")).is_err(), "tmpfs");

        let (mut a, ao) = pages(2);
        for (i, b) in a[ao..ao + 2 * PAGE].iter_mut().enumerate() {
            *b = (i / 3) as u8;
        }
        let (mut b, bo) = pages(1);
        let out = b[bo..].as_mut_ptr();
        // SAFETY (here and below): the buffers outlive the jobs, which are waited for.
        unsafe {
            d.write(7, 3, a[ao..].as_ptr());
            d.write(8, 0, a[ao + PAGE..].as_ptr());
        }
        let mut done = Vec::new();
        while done.len() < 2 {
            assert!(d.wait_written());
            done.extend(d.written());
        }
        assert!(!d.wait_written(), "nothing under way");
        done.sort_by_key(|w| w.0);
        let crc = done.iter().map(|w| w.1.unwrap()).collect::<Vec<_>>();
        let read = |slot, crc| {
            unsafe { d.read(5, slot, out, crc) };
            let r = d.wait_read();
            assert_eq!(r.0, 5);
            r.1
        };
        read(3, crc[0]).unwrap();
        assert_eq!(unsafe { std::slice::from_raw_parts(out, PAGE) }, &a[ao..ao + PAGE]);
        read(0, crc[1]).unwrap();
        assert!(read(0, crc[0]).unwrap_err().contains("checksum"), "another page's sum");
        d.set_faults(Faults { read: true, ..Default::default() });
        assert!(read(0, crc[1]).is_err());
        d.set_faults(Faults { corrupt: true, ..Default::default() });
        assert!(read(0, crc[1]).unwrap_err().contains("checksum"));
        d.set_faults(Faults::default());
        // A slot past the end of the file is a short read.
        assert!(read(99, crc[1]).is_err());

        d.set_faults(Faults { write: true, ..Default::default() });
        unsafe { d.write(9, 1, a[ao..].as_ptr()) };
        assert!(d.wait_written());
        assert_eq!(d.written(), [(9, Err(io::ErrorKind::StorageFull))]);
        d.set_faults(Faults::default());

        // Held writes wait, can be taken back, and a wait for them ends the hold.
        d.hold(true);
        unsafe {
            d.write(1, 1, a[ao..].as_ptr());
            d.write(2, 2, a[ao..].as_ptr());
        }
        d.cancel(1);
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(d.written().is_empty());
        assert!(d.wait_written());
        assert_eq!(d.written().iter().map(|w| w.0).collect::<Vec<_>>(), [2]);
        a[ao] = 1;
        Ok(())
    }
}
