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
//! manifest. [`start`] reads it at the next startup and compiles every entry
//! through the public `compile_from_context` on a thread pool, in the
//! background, while the weights load. `InklingEngine::load` and
//! `Qwen4Engine::load` (and `grout-decision`'s `EngineExecutor::load`) call
//! [`start`] with their [`Model`] (once per
//! process; later calls are no-ops), and the engine records when it is
//! dropped ([`RecordOnDrop`]); `grout-server` also records right after its
//! warmup and after any request that compiled something. Each entry is rebuilt
//! into the same `TileFunctionKey` the generated launcher builds, so a later
//! launch is an in-memory hit (or blocks on the slot if that compile is still
//! running); the validator comes from the same compile, so launch checks are
//! enforced exactly as before. An entry whose module source changed is
//! skipped (its key could never be looked up again), and the manifest is
//! rewritten from the cache after warmup, so stale entries drop out.
//!
//! There is one manifest per source tree (crate root) and model, at
//! `~/.cache/grout/jit_manifest-<dir>-<hash>-<model>.json`: workspaces with
//! different kernels used to share one file and mark each other's entries
//! stale on every run. Keying on the crate root rather than on the kernels'
//! source hashes keeps a workspace's still-valid entries (unchanged modules)
//! across a kernel edit and keeps the file count bounded by the number of
//! trees. Keying on the model ([`Model`], passed to [`start`] by the engine
//! that loads) keeps one model's startup from compiling the other's kernels:
//! a process records every kernel it compiled into its model's file, so a
//! kernel shared by both models (e.g. `inkling_kernels::gemv_q8`, which
//! Qwen4 also launches) is in both files, and new kernels or variants (CUDA
//! graph captures, new regimes) are picked up from the run that first
//! launches them, with nothing listed by hand. Writers merge under an
//! advisory lock and publish with an atomic rename.
//!
//! When a model has no manifest yet, the first start compiles a fallback
//! instead: Qwen4 the checked-in seed `src/qwen4/jit_seed.json` (so a first
//! ever start with an empty JIT cache compiles its kernels on the pool while
//! the weights load instead of serially in the warmup; entries of an edited
//! module are skipped by source hash; `scripts/qwen4_jit_seed.sh`
//! regenerates it), Muse Glimmer `src/glimmer/jit_seed.json` in the same way
//! (`scripts/glimmer_jit_seed.sh`), Inkling the tree's pre-per-model manifest without its
//! Qwen4 entries.
//!
//! `GROUT_JIT_PREWARM=0` disables both halves; `GROUT_JIT_PREWARM_THREADS`
//! sets the pool size; `GROUT_JIT_MANIFEST` overrides the manifest path (for
//! every model); `GROUT_JIT_SEED=0` disables the fallback.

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
///
/// The module name is the `mod` identifier in `#[cutile::module] pub mod ...`,
/// so each kernel module needs its own unique name — e.g. the vision encoder's
/// module must not share a name with the root `kernels` module or the manifest
/// entries for one would record/prewarm against the other.
fn modules() -> [(&'static str, ModuleAstFn, &'static str); 34] {
    use crate::inkling::dspark_kernels::dspark_kernels as dk;
    use crate::inkling::kernels::inkling_kernels as ik;
    use crate::inkling::vision_kernels::vision_kernels as vk;
    use crate::kernels::kernels as qk;
    use crate::qwen4::gdn::qwen4_gdn_kernels as q4g;
    use crate::qwen4::gdn::ring::qwen4_gdn_ring_kernels as q4r;
    use crate::qwen4::gdn::wy::qwen4_gdn_wy_kernels as q4w;
    use crate::qwen4::hc::qwen4_hc_kernels as q4h;
    use crate::qwen4::ple::qwen4_ple_kernels as q4p;
    use crate::qwen4::engine::qwen4_engine_kernels as q4e;
    use crate::qwen4::moe::kernels::qwen4_moe_kernels as q4m;
    use crate::qwen4::mtp::kernels::qwen4_mtp_kernels as q4t;
    use crate::qwen4::qsa::qwen4_qsa_kernels as q4q;
    use crate::qwen4::qsa::fa::qwen4_qsa_fa_kernels as q4f;
    use crate::qwen4::qsa::idx::qwen4_qsa_idx_kernels as q4x;
    use crate::qwen4::sample::qwen4_sample_kernels as q4s;
    use crate::qwen4::vision_encoder::qwen4_vision_kernels as q4v;
    use crate::dense_fp4::dense_fp4_kernels as df;
    use crate::nemotron_decision::dequant::nemo_dequant_kernels as nd;
    use crate::nemotron_decision::engine::nemo_engine_kernels as ne;
    use crate::nemotron_decision::fmha_f16::nemo_fmha_f16_kernels as nf;
    use crate::nemotron_decision::fmha_fp8::nemo_fmha_fp8_kernels as n8;
    use crate::nemotron_decision::fmha_masked::nemo_fmha_masked_kernels as nm;
    use crate::nemotron_decision::packed::nemo_packed_kernels as np;
    use crate::nemotron_decision::quant_emu::nemo_quant_emu_kernels as nq;
    use crate::nemotron_decision::rope::nemo_rope_kernels as nr;
    use crate::glimmer::attn::glimmer_attn_kernels as ga;
    use crate::glimmer::fp4x2::glimmer_fp4x2_kernels as gf;
    use crate::glimmer::fp8::glimmer_fp8_kernels as gf8;
    use crate::glimmer::kernels::glimmer_core_kernels as gc;
    use crate::glimmer::sample::glimmer_sample_kernels as gs;
    use crate::glimmer::simt_gemv::glimmer_gemv_kernels as gg;
    use crate::glimmer::vision_encoder::glimmer_vision_kernels as gv;
    use cutile::kernels::creation as ck;
    [
        ("inkling_kernels", ik::__module_ast_self, ik::_SOURCE_HASH),
        ("dspark_kernels", dk::__module_ast_self, dk::_SOURCE_HASH),
        ("kernels", qk::__module_ast_self, qk::_SOURCE_HASH),
        ("vision_kernels", vk::__module_ast_self, vk::_SOURCE_HASH),
        ("creation", ck::__module_ast_self, ck::_SOURCE_HASH),
        ("qwen4_gdn_kernels", q4g::__module_ast_self, q4g::_SOURCE_HASH),
        ("qwen4_gdn_wy_kernels", q4w::__module_ast_self, q4w::_SOURCE_HASH),
        ("qwen4_gdn_ring_kernels", q4r::__module_ast_self, q4r::_SOURCE_HASH),
        ("qwen4_hc_kernels", q4h::__module_ast_self, q4h::_SOURCE_HASH),
        ("qwen4_ple_kernels", q4p::__module_ast_self, q4p::_SOURCE_HASH),
        ("qwen4_qsa_kernels", q4q::__module_ast_self, q4q::_SOURCE_HASH),
        ("qwen4_qsa_fa_kernels", q4f::__module_ast_self, q4f::_SOURCE_HASH),
        ("qwen4_qsa_idx_kernels", q4x::__module_ast_self, q4x::_SOURCE_HASH),
        ("qwen4_moe_kernels", q4m::__module_ast_self, q4m::_SOURCE_HASH),
        ("qwen4_engine_kernels", q4e::__module_ast_self, q4e::_SOURCE_HASH),
        ("qwen4_sample_kernels", q4s::__module_ast_self, q4s::_SOURCE_HASH),
        ("qwen4_mtp_kernels", q4t::__module_ast_self, q4t::_SOURCE_HASH),
        ("qwen4_vision_kernels", q4v::__module_ast_self, q4v::_SOURCE_HASH),
        ("dense_fp4_kernels", df::__module_ast_self, df::_SOURCE_HASH),
        ("nemo_engine_kernels", ne::__module_ast_self, ne::_SOURCE_HASH),
        ("nemo_rope_kernels", nr::__module_ast_self, nr::_SOURCE_HASH),
        ("nemo_fmha_f16_kernels", nf::__module_ast_self, nf::_SOURCE_HASH),
        ("nemo_fmha_masked_kernels", nm::__module_ast_self, nm::_SOURCE_HASH),
        ("nemo_fmha_fp8_kernels", n8::__module_ast_self, n8::_SOURCE_HASH),
        ("nemo_packed_kernels", np::__module_ast_self, np::_SOURCE_HASH),
        ("nemo_dequant_kernels", nd::__module_ast_self, nd::_SOURCE_HASH),
        ("nemo_quant_emu_kernels", nq::__module_ast_self, nq::_SOURCE_HASH),
        ("glimmer_attn_kernels", ga::__module_ast_self, ga::_SOURCE_HASH),
        ("glimmer_core_kernels", gc::__module_ast_self, gc::_SOURCE_HASH),
        ("glimmer_fp4x2_kernels", gf::__module_ast_self, gf::_SOURCE_HASH),
        ("glimmer_fp8_kernels", gf8::__module_ast_self, gf8::_SOURCE_HASH),
        ("glimmer_gemv_kernels", gg::__module_ast_self, gg::_SOURCE_HASH),
        ("glimmer_sample_kernels", gs::__module_ast_self, gs::_SOURCE_HASH),
        ("glimmer_vision_kernels", gv::__module_ast_self, gv::_SOURCE_HASH),
    ]
}

/// The engine a process loads; picks its manifest (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Inkling,
    Qwen4,
    /// Nemotron-Decision (`grout-decision`; `dense_fp4` + `nemo_*` modules).
    NemotronDecision,
    /// Muse Glimmer (`glimmer_*` modules, `dense_fp4`, `nemo_dequant_kernels`).
    MuseGlimmer,
}

impl Model {
    fn tag(self) -> &'static str {
        match self {
            Model::Inkling => "inkling",
            Model::Qwen4 => "qwen4",
            Model::NemotronDecision => "nemotron_decision",
            Model::MuseGlimmer => "muse_glimmer",
        }
    }
}

/// The model of the first [`start`] in this process.
static MODEL: std::sync::OnceLock<Model> = std::sync::OnceLock::new();

#[derive(Serialize, Deserialize)]
struct Manifest {
    version: u32,
    /// The crate root this manifest belongs to (informational).
    #[serde(default)]
    root: Option<String>,
    /// Warmup steps whose kernels are all in `entries` (see [`has_warmed`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    warmed: Vec<String>,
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

const ROOT: &str = env!("CARGO_MANIFEST_DIR");

fn cache_dir() -> Option<PathBuf> {
    let base = match std::env::var_os("XDG_CACHE_HOME") {
        Some(d) => PathBuf::from(d),
        None => PathBuf::from(std::env::var_os("HOME")?).join(".cache"),
    };
    Some(base.join("grout"))
}

/// `jit_manifest-<last dir component>-<FNV-1a of the crate root>`.
fn tree_stem() -> String {
    let hash = ROOT
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    let name: String = std::path::Path::new(ROOT)
        .file_name()
        .map(|n| n.to_string_lossy().chars().filter(|c| c.is_ascii_alphanumeric() || "-_.".contains(*c)).collect())
        .unwrap_or_default();
    format!("jit_manifest-{name}-{:08x}", hash as u32)
}

/// `<tree stem>-<model>.json`, or `GROUT_JIT_MANIFEST`.
fn manifest_path(model: Model) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("GROUT_JIT_MANIFEST") {
        return Some(PathBuf::from(p));
    }
    Some(cache_dir()?.join(format!("{}-{}.json", tree_stem(), model.tag())))
}

/// The checked-in Qwen4 seed (see the module docs).
const QWEN4_SEED: &str = include_str!("qwen4/jit_seed.json");
/// The checked-in Muse Glimmer seed.
const GLIMMER_SEED: &str = include_str!("glimmer/jit_seed.json");

/// What a model with no manifest file compiles and merges into its first
/// recording: Qwen4's or Glimmer's seed; for Inkling the tree's pre-per-model manifest
/// minus its Qwen4 entries, else the pre-per-tree `jit_manifest.json` (both
/// read, never written; other trees' kernels in it are skipped as stale).
fn fallback(model: Model) -> Option<Manifest> {
    if std::env::var("GROUT_JIT_SEED").is_ok_and(|v| v == "0") {
        return None;
    }
    let seed = |json: &str| match serde_json::from_str::<Manifest>(json) {
        Ok(m) if m.version == VERSION => Some(m),
        Ok(_) => None,
        Err(e) => {
            eprintln!("jit prewarm: ignoring unreadable {} seed: {e}", model.tag());
            None
        }
    };
    match model {
        Model::Qwen4 => seed(QWEN4_SEED),
        Model::MuseGlimmer => seed(GLIMMER_SEED),
        Model::Inkling => {
            if std::env::var_os("GROUT_JIT_MANIFEST").is_some() {
                return None;
            }
            let dir = cache_dir()?;
            let mut m = read_manifest(&dir.join(format!("{}.json", tree_stem())))
                .or_else(|| read_manifest(&dir.join("jit_manifest.json")))?;
            m.entries.retain(|e| !e.module.starts_with("qwen4_"));
            m.warmed.clear();
            Some(m)
        }
        // No seed: the first start compiles serially and records.
        Model::NemotronDecision => None,
    }
}

/// The model's manifest, else its [`fallback`]; `true` if from the file.
fn load_manifest(model: Model) -> Option<(Manifest, bool)> {
    let path = manifest_path(model)?;
    match read_manifest(&path) {
        Some(m) => Some((m, true)),
        None => fallback(model).map(|m| (m, false)),
    }
}

fn read_manifest(path: &std::path::Path) -> Option<Manifest> {
    let bytes = std::fs::read(path).ok()?;
    match serde_json::from_slice::<Manifest>(&bytes) {
        Ok(m) if m.version == VERSION => Some(m),
        Ok(_) => None,
        Err(e) => {
            eprintln!("jit prewarm: ignoring unreadable manifest {}: {e}", path.display());
            None
        }
    }
}

/// An exclusive `flock` on `<manifest>.lock`, released on drop. Serializes
/// the read-merge-write of concurrent recorders (other processes, and other
/// threads here: each call opens its own file description).
struct FileLock(#[allow(dead_code)] std::fs::File);

impl FileLock {
    fn acquire(path: &std::path::Path) -> Result<Self> {
        use std::os::fd::AsRawFd;
        let f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path.with_extension("json.lock"))?;
        // SAFETY: a plain syscall on an fd this function owns.
        if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } != 0 {
            return Err(anyhow!("flock: {}", std::io::Error::last_os_error()));
        }
        Ok(Self(f))
    }
}

/// Writes every specialization in cuTile's in-memory cache to the manifest.
/// Call once the process has compiled what a startup should prewarm.
/// A no-op in a process that never called [`start`] (no model to file it
/// under).
pub fn record() -> Result<()> {
    if !enabled() {
        return Ok(());
    }
    let Some(&model) = MODEL.get() else { return Ok(()) };
    let path = manifest_path(model).ok_or_else(|| anyhow!("no manifest path (HOME unset)"))?;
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
    if entries.is_empty() {
        return Ok(());
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let _lock = FileLock::acquire(&path)?;
    let table = modules();
    // No file yet: merge the fallback this start compiled, so a run that
    // compiled only part of it (no `--mtp`, a short CLI run) keeps the rest.
    let (previous, from_file) = match read_manifest(&path) {
        Some(m) => (m, true),
        None => (fallback(model).unwrap_or(Manifest { version: VERSION, root: None, warmed: vec![], entries: vec![] }), false),
    };
    let mut warmed = previous.warmed;
    let mut new_warm = false;
    for w in WARMED.lock().unwrap().iter() {
        if !warmed.contains(w) {
            warmed.push(w.clone());
            new_warm = true;
        }
    }
    warmed.sort();
    let previous = previous.entries;
    let mut seen: std::collections::HashSet<String> =
        entries.iter().filter_map(|e| serde_json::to_string(e).ok()).collect();
    let mut kept = std::collections::HashSet::new();
    let mut stale = 0;
    let failed = FAILED.lock().unwrap().clone();
    for e in previous {
        let Ok(s) = serde_json::to_string(&e) else { continue };
        // A failed entry this process compiled after all (it is in `seen`)
        // stays.
        let valid = table.iter().any(|m| m.0 == e.module && m.2 == e.source_hash)
            && (!failed.contains(&s) || seen.contains(&s));
        stale += usize::from(!valid);
        if valid {
            kept.insert(s.clone());
            if seen.insert(s) {
                entries.push(e);
            }
        }
    }
    // Nothing new and nothing stale: leave the file alone.
    if from_file && stale == 0 && kept.len() == seen.len() && !new_warm {
        return Ok(());
    }
    entries.sort_by(|a, b| (&a.module, &a.function).cmp(&(&b.module, &b.function)));
    let n = entries.len();
    let json = serde_json::to_vec(&Manifest { version: VERSION, root: Some(ROOT.to_string()), warmed, entries })?;
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let tmp = path.with_extension(format!(
        "json.{}.{}.tmp",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&tmp, json)?;
    if let Err(e) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    if log_enabled() {
        eprintln!("jit prewarm: recorded {n} kernels to {}", path.display());
    }
    Ok(())
}

/// Records the manifest when dropped (see [`record`]); held by
/// `InklingEngine`, so every binary that loads the model leaves the kernels
/// it compiled for its next run. A no-op when nothing new was compiled.
pub struct RecordOnDrop(());

impl RecordOnDrop {
    pub fn new() -> Self {
        Self(())
    }
}

impl Default for RecordOnDrop {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for RecordOnDrop {
    fn drop(&mut self) {
        if let Err(e) = record() {
            eprintln!("jit prewarm: manifest not written: {e:#}");
        }
    }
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
/// Manifest entries (as serialized) that failed to compile in this
/// process's prewarm, e.g. a function no longer in its module (a rename
/// leaves the module's source hash unchanged). `record` drops them, so the
/// next start doesn't report the same failure.
static FAILED: Mutex<Vec<String>> = Mutex::new(Vec::new());
static STARTED: std::sync::Once = std::sync::Once::new();
/// The `warmed` list of the manifest [`start`] read.
static LOADED_WARMED: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// Warmup steps this process completed, written by the next [`record`].
static WARMED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Starts compiling `model`'s manifest kernels in the background, once per
/// process (later calls are no-ops; a process records under the model of its
/// first call). A no-op when disabled or when there is no manifest and no
/// fallback (the first run records one).
pub fn start(model: Model) {
    let _ = MODEL.set(model);
    STARTED.call_once(|| start_once(model));
}

/// Whether the manifest this process prewarmed says a run already did
/// warmup step `step` (see [`mark_warmed`]) and recorded its kernels. A
/// caller can skip that step when, in addition, the prewarm compiled every
/// entry (no stale or failed ones) and the warmup so far compiled nothing:
/// then the step's kernels are all compiled already.
pub fn has_warmed(step: &str) -> bool {
    LOADED_WARMED.lock().unwrap().iter().any(|w| w == step)
}

/// Notes that warmup step `step` ran; the next [`record`] writes it next to
/// the kernels it compiled.
pub fn mark_warmed(step: &str) {
    let mut w = WARMED.lock().unwrap();
    if !w.iter().any(|x| x == step) {
        w.push(step.to_string());
    }
}

fn start_once(model: Model) {
    if !enabled() {
        return;
    }
    crate::model::enable_jit_disk_cache();
    let Some((manifest, from_file)) = load_manifest(model) else { return };
    if log_enabled() && !from_file {
        eprintln!("jit prewarm: no {} manifest yet; compiling the fallback ({} entries)", model.tag(), manifest.entries.len());
    }
    *LOADED_WARMED.lock().unwrap() = manifest.warmed.clone();
    // Retain the primary context here, on the caller's thread, before the
    // pool starts: `InklingEngine::load` calls `Context::new(0)` right after
    // `start()`, and two threads retaining the primary context at once
    // deadlocked in the driver (one spinning, one on a driver mutex;
    // seen repeatedly at server startup, 2026-11-30).
    let device = match Context::new(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("jit prewarm: CUDA init failed: {e:?}");
            return;
        }
    };
    let handle = std::thread::Builder::new()
        .name("jit-prewarm".into())
        .spawn(move || run(device, manifest.entries));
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

fn run(device: std::sync::Arc<Context>, entries: Vec<Entry>) -> Result<Report> {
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
    // The weight loader's conversion kernels are the first launches; compile
    // them first so the load doesn't wait behind the rest of the queue.
    let mut jobs = jobs;
    jobs.sort_by_key(|(e, _)| !e.function.starts_with("load_"));
    let threads = std::env::var("GROUT_JIT_PREWARM_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        // Half the hardware threads, at most 8 (the P-core count here): the
        // pool shares the CPU with the weight load, and an interleaved A/B
        // (inkling_bench tg64, 2026-11-27) had 8 threads slow the load by
        // 0.2 s against 0.5 s for 12, for 0.3 s less end to end.
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).min(8)))
        .clamp(1, jobs.len().max(1));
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
                        if let Ok(s) = serde_json::to_string(entry) {
                            FAILED.lock().unwrap().push(s);
                        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_module_has_a_unique_name_and_the_vision_module_is_registered() {
        // The manifest keys entries by the `mod` identifier in
        // `#[cutile::module] pub mod ...`. Two kernel modules sharing one
        // name make every entry for the "wrong" module record/prewarm
        // against the wrong AST — the vision kernels once shared the root
        // "kernels" module name, recording vision_* entries under "kernels"
        // and failing every startup with "Undefined function".
        let mods = modules();
        let mut names: Vec<&str> = mods.iter().map(|m| m.0).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(before, names.len(), "kernel modules must have unique names: {:?}", names);

        assert!(
            mods.iter().any(|m| m.0 == "vision_kernels"),
            "vision_kernels must be registered in the prewarm table"
        );
        for m in ["dense_fp4_kernels", "nemo_engine_kernels", "nemo_rope_kernels", "nemo_fmha_f16_kernels", "nemo_fmha_masked_kernels", "nemo_fmha_fp8_kernels", "nemo_packed_kernels"] {
            assert!(mods.iter().any(|x| x.0 == m), "{m} must be registered in the prewarm table");
        }
    }

    /// The entries of a seed for modules edited since it was generated, and how many it has. The seed must parse and
    /// name only registered modules.
    fn stale_entries(seed: &str) -> (Vec<String>, usize) {
        let m: Manifest = serde_json::from_str(seed).expect("the seed parses");
        assert_eq!(m.version, VERSION);
        assert!(!m.entries.is_empty());
        let table = modules();
        for e in &m.entries {
            assert!(table.iter().any(|t| t.0 == e.module), "seed names unknown module {}", e.module);
        }
        let stale = m.entries.iter().filter(|e| !table.iter().any(|t| t.0 == e.module && t.2 == e.source_hash));
        (stale.map(|e| format!("{}::{}", e.module, e.function)).collect(), m.entries.len())
    }

    // Stale entries are skipped at startup, so they are counted here, not failed: kernel work shouldn't break these
    // tests. The `_is_current` ones are the strict checks.
    #[test]
    fn qwen4_seed_parses() {
        let (stale, n) = stale_entries(QWEN4_SEED);
        if !stale.is_empty() {
            eprintln!("qwen4 JIT seed: {} of {n} entries stale; regenerate with scripts/qwen4_jit_seed.sh", stale.len());
        }
    }

    #[test]
    fn glimmer_seed_parses() {
        let (stale, n) = stale_entries(GLIMMER_SEED);
        if !stale.is_empty() {
            eprintln!("glimmer JIT seed: {} of {n} entries stale; regenerate with scripts/glimmer_jit_seed.sh", stale.len());
        }
    }

    /// Strict: every seed entry matches the current module sources
    /// (`cargo test --lib seed_is_current -- --ignored`; regenerate
    /// with `scripts/qwen4_jit_seed.sh`, `scripts/glimmer_jit_seed.sh`).
    #[test]
    #[ignore]
    fn qwen4_seed_is_current() {
        let (stale, _) = stale_entries(QWEN4_SEED);
        assert!(stale.is_empty(), "stale seed entries (run scripts/qwen4_jit_seed.sh): {stale:?}");
    }

    #[test]
    #[ignore]
    fn glimmer_seed_is_current() {
        let (stale, _) = stale_entries(GLIMMER_SEED);
        assert!(stale.is_empty(), "stale seed entries (run scripts/glimmer_jit_seed.sh): {stale:?}");
    }

    #[test]
    fn manifest_paths_are_per_model() {
        if std::env::var_os("GROUT_JIT_MANIFEST").is_some() {
            return;
        }
        let (i, q) = (manifest_path(Model::Inkling).unwrap(), manifest_path(Model::Qwen4).unwrap());
        let n = manifest_path(Model::NemotronDecision).unwrap();
        assert_ne!(i, q);
        assert!(n != i && n != q && n.to_string_lossy().ends_with("-nemotron_decision.json"), "{}", n.display());
        assert!(q.to_string_lossy().ends_with("-qwen4.json"), "{}", q.display());
    }
}
