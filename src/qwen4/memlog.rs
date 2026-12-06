//! Device memory log for the Qwen4 engine and server (`GROUT_MEMLOG=1`).
//!
//! Load stages call [`mark`] (one `cuMemGetInfo` each, recorded always,
//! printed when enabled). The very first mark, [`mark_start`], reads NVML
//! before the process has a CUDA context, so the context's own cost is the
//! difference to the first `cuMemGetInfo`. After warmup, [`load_report`]
//! prints one line by category:
//!
//! ```text
//! memlog: qwen4 process 23401 MiB (driver) = ctx 581 + weights 20654 + pool slack 118 + KV/state 786
//!         + activations 1126 + warmup 129 [unaccounted 7]; free 3051 MiB
//! ```
//!
//! and every request then logs its growth over the post-warmup level
//! ([`request`]), which is what the fit check's reserve has to cover.
//! `cuMemGetInfo` is device-wide (the desktop and other processes move it
//! too); "process" comes from NVML's per-process accounting, the number
//! `nvidia-smi` shows. Stream-ordered pool frees go back to the device at the
//! next sync, so a growth that shows here is memory still held after the
//! request (cuBLAS workspaces, lazily created handles, pool reservations).

use std::sync::Mutex;
use std::sync::OnceLock;

const MIB: f64 = (1u64 << 20) as f64;

pub fn enabled() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| std::env::var("GROUT_MEMLOG").is_ok_and(|v| v == "1"))
}

struct Log {
    /// (stage, device free bytes), in order.
    marks: Vec<(&'static str, u64)>,
    weights_bytes: usize,
    warm_free: Option<u64>,
    max_growth: i64,
    requests: usize,
}

static LOG: Mutex<Log> =
    Mutex::new(Log { marks: Vec::new(), weights_bytes: 0, warm_free: None, max_growth: 0, requests: 0 });

fn cuda_free() -> Option<u64> {
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: plain driver query; fails cleanly without a current context.
    let rc = unsafe { cutile::cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) };
    (rc as u32 == 0).then_some(free as u64)
}

fn mib(b: u64) -> f64 {
    b as f64 / MIB
}

fn push(stage: &'static str, free: u64) {
    let mut log = LOG.lock().unwrap();
    let delta = log.marks.last().map(|&(_, f)| f as i64 - free as i64);
    log.marks.push((stage, free));
    drop(log);
    if enabled() {
        match delta {
            Some(d) => eprintln!("memlog: {stage:<14} free {:8.0} MiB  (+{:.0} MiB used)", mib(free), d as f64 / MIB),
            None => eprintln!("memlog: {stage:<14} free {:8.0} MiB", mib(free)),
        }
    }
}

/// Before any CUDA call of this process: device free memory from NVML
/// (no context needed). A no-op if NVML is missing or a mark exists.
pub fn mark_start() {
    if !LOG.lock().unwrap().marks.is_empty() {
        return;
    }
    if let Some(free) = nvml::device_free() {
        push("start", free);
    }
}

/// Records `stage` (needs a current CUDA context).
pub fn mark(stage: &'static str) {
    if let Some(free) = cuda_free() {
        push(stage, free);
    }
}

/// The weight loader's device byte count (the rest of its stage is pool
/// slack).
pub fn set_weights_bytes(bytes: usize) {
    LOG.lock().unwrap().weights_bytes = bytes;
}

fn free_at(log: &Log, stage: &str) -> Option<u64> {
    log.marks.iter().rev().find(|m| m.0 == stage).map(|m| m.1)
}

/// The post-warmup line (see the module docs). `state` is the byte count of
/// the KV caches and recurrent state, `scratch` the per-module activation
/// scratch; both as the fit check computes them. Marks the post-warmup level
/// that [`request`] measures growth against.
pub fn load_report(state: usize, scratch: usize) {
    mark("warm");
    let mut log = LOG.lock().unwrap();
    let warm = free_at(&log, "warm");
    log.warm_free = warm;
    if !enabled() {
        return;
    }
    let d = |a: &str, b: &str| -> Option<i64> { Some(free_at(&log, a)? as i64 - free_at(&log, b)? as i64) };
    let f = |v: Option<i64>| v.map_or("?".to_string(), |v| format!("{:.0}", v as f64 / MIB));
    let ctx = d("start", "weights start");
    let weights_stage = d("weights start", "weights done");
    let wb = log.weights_bytes as i64;
    let slack = weights_stage.map(|w| w - wb);
    let buffers = d("weights done", "loaded");
    let activations = buffers.map(|b| b - state as i64);
    let warmup = d("loaded", "warm");
    let process = nvml::process_used();
    let sum: Option<i64> = [ctx, weights_stage, buffers, warmup].into_iter().sum();
    let unaccounted = match (process, sum) {
        (Some(p), Some(s)) => format!(" [unaccounted {:.0}]", (p as i64 - s) as f64 / MIB),
        _ => String::new(),
    };
    eprintln!(
        "memlog: qwen4 process {} MiB (driver) = ctx {} + weights {:.0} + pool slack {} + KV/state {:.0} + activations {} \
         (module scratch {:.0}, engine buffers {}) + warmup {}{unaccounted}; free {} MiB",
        process.map_or("?".to_string(), |p| format!("{:.0}", mib(p))),
        f(ctx),
        wb as f64 / MIB,
        f(slack),
        state as f64 / MIB,
        f(activations),
        scratch as f64 / MIB,
        f(activations.map(|a| a - scratch as i64)),
        f(warmup),
        warm.map_or("?".to_string(), |w| format!("{:.0}", mib(w))),
    );
}

/// After a request: device memory still held beyond the post-warmup level,
/// and the largest such growth so far.
pub fn request(what: &str) {
    let Some(free) = cuda_free() else { return };
    let mut log = LOG.lock().unwrap();
    let Some(warm) = log.warm_free else { return };
    log.requests += 1;
    let growth = warm as i64 - free as i64;
    log.max_growth = log.max_growth.max(growth);
    if enabled() {
        eprintln!(
            "memlog: request {} ({what}): free {:.0} MiB, growth since warmup {:+.0} MiB (max {:+.0}), process {} MiB",
            log.requests,
            mib(free),
            growth as f64 / MIB,
            log.max_growth as f64 / MIB,
            nvml::process_used().map_or("?".to_string(), |p| format!("{:.0}", mib(p))),
        );
    }
}

/// Device free memory now, in MiB, for appending to other log lines.
pub fn free_mib() -> Option<f64> {
    cuda_free().map(mib)
}

/// Minimal NVML through `dlopen` (no link-time dependency): device free
/// memory without a context, and this process's device memory.
mod nvml {
    use std::ffi::{c_char, c_int, c_uint, c_void};
    use std::sync::OnceLock;

    #[repr(C)]
    struct Memory {
        total: u64,
        free: u64,
        used: u64,
    }

    /// `nvmlProcessInfo_t` (v2/v3 layout).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ProcessInfo {
        pid: c_uint,
        used_gpu_memory: u64,
        gpu_instance_id: c_uint,
        compute_instance_id: c_uint,
    }

    struct Nvml {
        device: *mut c_void,
        mem_info: unsafe extern "C" fn(*mut c_void, *mut Memory) -> c_int,
        procs: unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut ProcessInfo) -> c_int,
    }

    // SAFETY: NVML handles are thread-safe per NVML's documentation.
    unsafe impl Send for Nvml {}
    unsafe impl Sync for Nvml {}

    fn get() -> Option<&'static Nvml> {
        static N: OnceLock<Option<Nvml>> = OnceLock::new();
        N.get_or_init(|| unsafe {
            let lib = libc::dlopen(c"libnvidia-ml.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if lib.is_null() {
                return None;
            }
            let sym = |name: &std::ffi::CStr| -> Option<*mut c_void> {
                let p = libc::dlsym(lib, name.as_ptr() as *const c_char);
                (!p.is_null()).then_some(p)
            };
            let init: unsafe extern "C" fn() -> c_int = std::mem::transmute(sym(c"nvmlInit_v2")?);
            let by_index: unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int =
                std::mem::transmute(sym(c"nvmlDeviceGetHandleByIndex_v2")?);
            if init() != 0 {
                return None;
            }
            // The CUDA ordinal the engines use (0); one GPU here.
            let mut device = std::ptr::null_mut();
            if by_index(0, &mut device) != 0 {
                return None;
            }
            Some(Nvml {
                device,
                mem_info: std::mem::transmute(sym(c"nvmlDeviceGetMemoryInfo")?),
                procs: std::mem::transmute(sym(c"nvmlDeviceGetComputeRunningProcesses_v3")?),
            })
        })
        .as_ref()
    }

    pub fn device_free() -> Option<u64> {
        let n = get()?;
        let mut m = Memory { total: 0, free: 0, used: 0 };
        // SAFETY: valid handle and out-pointer.
        (unsafe { (n.mem_info)(n.device, &mut m) } == 0).then_some(m.free)
    }

    pub fn process_used() -> Option<u64> {
        let n = get()?;
        let me = std::process::id();
        let mut buf = vec![ProcessInfo { pid: 0, used_gpu_memory: 0, gpu_instance_id: 0, compute_instance_id: 0 }; 64];
        let mut count = buf.len() as c_uint;
        // SAFETY: `buf` holds `count` entries.
        if unsafe { (n.procs)(n.device, &mut count, buf.as_mut_ptr()) } != 0 {
            return None;
        }
        buf[..count as usize].iter().find(|p| p.pid == me).map(|p| p.used_gpu_memory)
    }
}
