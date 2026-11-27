//! Parallel cuTile JIT prewarm from a recorded manifest.
//!
//! cuTile's disk cache is keyed on the frontend's *output* (Tile IR
//! bytecode), so even a fully cached start runs the frontend once per kernel
//! specialization, serially, on the thread that first launches it (~15 s for
//! Inkling's ~118 kernels). The frontend has no global lock, and the
//! in-memory kernel cache is a process-wide `DashMap` of single-flight slots,
//! so different specializations compile fine on different threads.
//!
//! [`record`] writes every specialization in cuTile's in-memory cache to a
//! manifest (after warmup). [`start`] reads it at the next startup and
//! compiles every entry through the public `compile_from_context` on a thread
//! pool, in the background, while the weights load. Each entry is rebuilt
//! into the same `TileFunctionKey` the generated launcher builds, so a later
//! launch is an in-memory hit (or blocks on the slot if that compile is still
//! running); the validator comes from the same compile, so launch checks are
//! enforced exactly as before. An entry whose module source changed is
//! skipped (its key could never be looked up again), and the manifest is
//! rewritten from the cache after warmup, so stale entries drop out.
//!
//! `GROUT_JIT_PREWARM=0` disables both halves; `GROUT_JIT_PREWARM_THREADS`
//! sets the pool size; `GROUT_JIT_MANIFEST` moves the manifest from
//! `~/.cache/grout/jit_manifest.json`.

use anyhow::{Result, anyhow};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::Context;
use cutile::cutile_compiler::specialization::{DivHint, SpecializationBits};
use cutile::tile_kernel::{CodegenMode, CompileOptions, ModuleAstFn, TileFunctionKey};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// The kernel modules a manifest entry may name: (module name, AST provider,
/// source hash). An entry for any other module is skipped.
fn modules() -> [(&'static str, ModuleAstFn, &'static str); 4] {
    use crate::inkling::dspark_kernels::dspark_kernels as dk;
    use crate::inkling::kernels::inkling_kernels as ik;
    use crate::kernels::kernels as qk;
    use cutile::kernels::creation as ck;
    [
        ("inkling_kernels", ik::__module_ast_self, ik::_SOURCE_HASH),
        ("dspark_kernels", dk::__module_ast_self, dk::_SOURCE_HASH),
        ("kernels", qk::__module_ast_self, qk::_SOURCE_HASH),
        ("creation", ck::__module_ast_self, ck::_SOURCE_HASH),
    ]
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    version: u32,
    entries: Vec<Entry>,
}

const VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
struct Entry {
    module: String,
    function: String,
    source_hash: String,
    generics: Vec<String>,
    stride_args: Vec<(String, Vec<i32>)>,
    spec_args: Vec<(String, Spec)>,
    scalar_hints: Vec<(String, (i32, i32))>,
    grid: Option<(u32, u32, u32)>,
    options: Options,
}

#[derive(Serialize, Deserialize)]
struct Spec {
    shape_div: Vec<(i32, i32)>,
    stride_div: Vec<(i32, i32)>,
    stride_one: Vec<bool>,
    base_ptr_div: (i32, i32),
    elements_disjoint: bool,
}

#[derive(Serialize, Deserialize)]
struct Options {
    occupancy: Option<i32>,
    num_cta_in_cga: Option<i32>,
    max_divisibility: Option<i32>,
    num_worker_warps_per_cta: Option<i32>,
    min_ctas_per_sm: Option<i32>,
    /// `None` is `CodegenMode::Debug`, else (opt level, lineinfo).
    codegen: Option<(u8, bool)>,
    sanitize_memcheck: bool,
}

fn hint_out(h: &DivHint) -> (i32, i32) {
    (h.divisor, h.max)
}

fn hint_in((divisor, max): (i32, i32)) -> DivHint {
    DivHint { divisor, max }
}

impl Entry {
    /// `None` for a key this manifest can't describe (tile libraries, or a
    /// module outside [`modules`]).
    fn from_key(key: &TileFunctionKey) -> Option<Self> {
        let (_, _, hash) = modules().into_iter().find(|m| m.0 == key.module_name())?;
        let o = &key.compile_options;
        if !o.tile_libraries.is_empty() {
            return None;
        }
        Some(Self {
            module: key.module_name().to_string(),
            function: key.function_name().to_string(),
            source_hash: hash.to_string(),
            generics: key.function_generics.clone(),
            stride_args: key.stride_args.clone(),
            spec_args: key
                .spec_args
                .iter()
                .map(|(n, s)| {
                    let spec = Spec {
                        shape_div: s.shape_div.iter().map(hint_out).collect(),
                        stride_div: s.stride_div.iter().map(hint_out).collect(),
                        stride_one: s.stride_one.clone(),
                        base_ptr_div: hint_out(&s.base_ptr_div),
                        elements_disjoint: s.elements_disjoint,
                    };
                    (n.clone(), spec)
                })
                .collect(),
            scalar_hints: key.scalar_hints.iter().map(|(n, h)| (n.clone(), hint_out(h))).collect(),
            grid: key.grid,
            options: Options {
                occupancy: o.occupancy,
                num_cta_in_cga: o.num_cta_in_cga,
                max_divisibility: o.max_divisibility,
                num_worker_warps_per_cta: o.num_worker_warps_per_cta,
                min_ctas_per_sm: o.min_ctas_per_sm,
                codegen: match o.codegen {
                    CodegenMode::Debug => None,
                    CodegenMode::Optimized { level, lineinfo } => Some((level, lineinfo)),
                },
                sanitize_memcheck: o.sanitize_memcheck,
            },
        })
    }

    fn compile_options(&self) -> CompileOptions {
        let o = &self.options;
        let mut c = CompileOptions::default();
        c.occupancy = o.occupancy;
        c.num_cta_in_cga = o.num_cta_in_cga;
        c.max_divisibility = o.max_divisibility;
        c.num_worker_warps_per_cta = o.num_worker_warps_per_cta;
        c.min_ctas_per_sm = o.min_ctas_per_sm;
        c.codegen = match o.codegen {
            None => CodegenMode::Debug,
            Some((level, lineinfo)) => CodegenMode::Optimized { level, lineinfo },
        };
        c.sanitize_memcheck = o.sanitize_memcheck;
        c
    }

    /// Compiles (or finds in cuTile's in-memory cache) this specialization.
    /// The launcher builds its key from exactly these inputs (plus device
    /// and toolchain identity, which `compile_from_context` adds the same
    /// way), so the launch that needs it is a cache hit.
    fn compile(&self, ctx: &ExecutionContext, ast: ModuleAstFn) -> Result<()> {
        let spec_args = self
            .spec_args
            .iter()
            .map(|(n, s)| {
                let bits = SpecializationBits {
                    shape_div: s.shape_div.iter().copied().map(hint_in).collect(),
                    stride_div: s.stride_div.iter().copied().map(hint_in).collect(),
                    stride_one: s.stride_one.clone(),
                    base_ptr_div: hint_in(s.base_ptr_div),
                    elements_disjoint: s.elements_disjoint,
                };
                (n.clone(), bits)
            })
            .collect();
        cutile::tile_kernel::compile_from_context(
            ctx,
            ast,
            &self.module,
            &self.function,
            &format!("{}_entry", self.function),
            self.generics.clone(),
            self.stride_args.clone(),
            spec_args,
            self.scalar_hints.iter().map(|(n, h)| (n.clone(), hint_in(*h))).collect(),
            self.grid,
            self.compile_options(),
            &self.source_hash,
        )
        .map_err(|e| anyhow!("{}::{}: {e:?}", self.module, self.function))?;
        Ok(())
    }
}

fn enabled() -> bool {
    std::env::var("GROUT_JIT_PREWARM").map_or(true, |v| v != "0")
}

fn manifest_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("GROUT_JIT_MANIFEST") {
        return Some(PathBuf::from(p));
    }
    let base = match std::env::var_os("XDG_CACHE_HOME") {
        Some(d) => PathBuf::from(d),
        None => PathBuf::from(std::env::var_os("HOME")?).join(".cache"),
    };
    Some(base.join("grout").join("jit_manifest.json"))
}

/// Writes every specialization in cuTile's in-memory cache to the manifest.
/// Call once the process has compiled what a startup should prewarm.
pub fn record() -> Result<()> {
    if !enabled() {
        return Ok(());
    }
    let path = manifest_path().ok_or_else(|| anyhow!("no manifest path (HOME unset)"))?;
    let mut entries = Vec::new();
    // SAFETY: the predicate keeps every entry, so nothing is evicted and no
    // module can unload; this only enumerates the keys.
    unsafe {
        cutile::tile_kernel::retain_kernels(|key| {
            if cutile::tile_kernel::contains_cuda_function(key) {
                entries.extend(Entry::from_key(key));
            }
            true
        });
    }
    // Keep the previous manifest's entries that are still valid but this
    // process never compiled (e.g. DSpark kernels after a run without
    // `--mtp`); entries for an edited module drop out here.
    let table = modules();
    let previous = std::fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice::<Manifest>(&b).ok())
        .filter(|m| m.version == VERSION)
        .map_or_else(Vec::new, |m| m.entries);
    let mut seen: std::collections::HashSet<String> =
        entries.iter().filter_map(|e| serde_json::to_string(e).ok()).collect();
    for e in previous {
        let valid = table.iter().any(|m| m.0 == e.module && m.2 == e.source_hash);
        if valid && serde_json::to_string(&e).is_ok_and(|s| seen.insert(s)) {
            entries.push(e);
        }
    }
    entries.sort_by(|a, b| (&a.module, &a.function).cmp(&(&b.module, &b.function)));
    let n = entries.len();
    let json = serde_json::to_vec(&Manifest { version: VERSION, entries })?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, &path)?;
    if log_enabled() {
        eprintln!("jit prewarm: recorded {n} kernels to {}", path.display());
    }
    Ok(())
}

fn log_enabled() -> bool {
    std::env::var("GROUT_WARMUP_LOG").is_ok_and(|v| v == "1")
}

pub struct Report {
    pub compiled: usize,
    pub skipped: usize,
    pub failed: usize,
    pub threads: usize,
    pub elapsed_s: f64,
}

static RUNNING: Mutex<Option<std::thread::JoinHandle<Result<Report>>>> = Mutex::new(None);

/// Starts compiling the manifest's kernels in the background. A no-op when
/// disabled or when there is no manifest yet (the first run records one).
pub fn start() {
    if !enabled() {
        return;
    }
    crate::model::enable_jit_disk_cache();
    let Some(path) = manifest_path() else { return };
    let Ok(bytes) = std::fs::read(&path) else { return };
    let manifest: Manifest = match serde_json::from_slice(&bytes) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("jit prewarm: ignoring unreadable manifest {}: {e}", path.display());
            return;
        }
    };
    if manifest.version != VERSION {
        return;
    }
    let handle = std::thread::Builder::new()
        .name("jit-prewarm".into())
        .spawn(move || run(manifest.entries));
    match handle {
        Ok(h) => *RUNNING.lock().unwrap() = Some(h),
        Err(e) => eprintln!("jit prewarm: thread spawn failed: {e}"),
    }
}

/// Waits for a prewarm started by [`start`], if any.
pub fn wait() -> Option<Report> {
    let handle = RUNNING.lock().unwrap().take()?;
    match handle.join() {
        Ok(Ok(r)) => Some(r),
        Ok(Err(e)) => {
            eprintln!("jit prewarm: {e:#}");
            None
        }
        Err(_) => {
            eprintln!("jit prewarm: panicked");
            None
        }
    }
}

fn run(entries: Vec<Entry>) -> Result<Report> {
    let t0 = Instant::now();
    let table = modules();
    let jobs: Vec<(&Entry, ModuleAstFn)> = entries
        .iter()
        .filter_map(|e| {
            let m = table.iter().find(|m| m.0 == e.module && m.2 == e.source_hash)?;
            Some((e, m.1))
        })
        .collect();
    let skipped = entries.len() - jobs.len();
    let threads = std::env::var("GROUT_JIT_PREWARM_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get() / 2))
        .clamp(1, jobs.len().max(1));
    let device = Context::new(0).map_err(|e| anyhow!("CUDA init: {e:?}"))?;
    let stream = device.new_stream().map_err(|e| anyhow!("stream: {e:?}"))?;
    let next = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                // Lowest CPU priority: the weight load runs at the same time
                // and is on the startup critical path; this pool only has to
                // finish before the warmup starts.
                // SAFETY: plain syscalls on the calling thread.
                unsafe {
                    let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
                    libc::setpriority(libc::PRIO_PROCESS, tid, 19);
                }
                // The context only supplies the device ordinal here.
                let ctx = ExecutionContext::new(stream.clone());
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((entry, ast)) = jobs.get(i) else { break };
                    if let Err(e) = entry.compile(&ctx, *ast) {
                        failed.fetch_add(1, Ordering::Relaxed);
                        eprintln!("jit prewarm: {e:#}");
                    }
                }
            });
        }
    });
    let failed = failed.into_inner();
    let report = Report {
        compiled: jobs.len() - failed,
        skipped,
        failed,
        threads,
        elapsed_s: t0.elapsed().as_secs_f64(),
    };
    Ok(report)
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} kernels on {} threads in {:.2}s ({} stale skipped, {} failed)",
            self.compiled, self.threads, self.elapsed_s, self.skipped, self.failed
        )
    }
}
