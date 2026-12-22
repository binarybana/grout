//! The engine behind `grout-server`'s Muse-Glimmer worker: [`GlimmerBackend`] over [`Engine`]. Owner: BACKEND.
//!
//! [`Backend::load`]: memory plan ([`memplan`]), weights, plan again on what is left, buffers, warmup. All of it runs on
//! the engine thread.
//!
//! The committed context is `tokens` here and in the KV state at all times; only `reset`, `prefill`, `step` (one decoded
//! token), `truncate` and `restore` change it, each in one place. A part that follows the context hooks in there:
//! - **Images** ([`ImageRows`], implemented by the vision modules): `prepare` on the host before a job changes anything,
//!   `encode` right before the rows are prefilled, `release` after the job.
//! - **Parked sessions** (`park`): [`GlimmerBackend::park`] copies the context to host memory and `restore_parked`
//!   brings one back, drafter included.
//! - **The drafter** (`dflash`, optional): its context holds the same tokens as the cache after every call here. It
//!   follows in `feed`, `generate`, `truncate` and `reset`, and has a snapshot next to each [`KvSnapshot`]. Text and
//!   distribution do not depend on it (`spec`): without it the same loop runs with plain rounds.

use super::config::*;
use super::dflash::{self, DraftSnapshot};
use super::engine::{self, BlockKind, BlockOpts, EmbedOverride, Engine, EngineOptions, Policy};
use super::kv::{KvSnapshot, Place, Scope};
use super::memplan::{self, DrafterBytes, Needs, Plan, VisionBytes};
use super::disk::{self, DiskFile, Faults};
use super::park::{self, Snapshotted, Store};
use super::sample::Sampler;
use super::trellis::{PackedTrellisReader, TrellisInfo};
use super::spec::{self, DflashDrafter, EngineTarget, Limits, Mode, RandomDrafter, SpecStats};
use super::weights;
use crate::inkling::engine::SamplingParams;
use crate::qwen4::memlog;
use crate::server::glimmer_worker::{GlimmerBackend, ParkId, ParkedCopy, PromptImage, SnapshotId};
use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::Tensor;
use rand::Rng;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// `grout-server`'s context without `--max-seq-len`.
pub const DEFAULT_CONTEXT: usize = 131_072;

/// Turns images into the rows that replace their `<|patch|>` embeddings.
pub trait ImageRows {
    /// Decodes and checks `images` (host only; a bad one is a `BadInput`) and keeps the result for `encode`. Stops early
    /// once `cancelled()`.
    fn prepare(&mut self, images: &[PromptImage], cancelled: &dyn Fn() -> bool) -> Result<()>;
    /// f32 `[sum of tokens, HIDDEN]` on the device, in order, after `perception_emb_norm`. `images` were prepared.
    fn encode(&mut self, stream: &Arc<Stream>, images: &[PromptImage]) -> Result<Tensor<f32>>;
    /// The job is over: prepared pixels can go.
    fn release(&mut self) {}
}

pub struct BackendOptions {
    /// `None`: as long as fits.
    pub max_seq: Option<usize>,
    /// `None`: the largest that fits.
    pub chunk: Option<usize>,
    /// See [`memplan::kv_choice`].
    pub kv: Option<String>,
    pub policy: Policy,
    /// A trellis file whose MLPs replace the checkpoint's ([`weights::LoadOptions::trellis_mlp`]).
    pub trellis_mlp: Option<PathBuf>,
    /// Device bytes the worker may spend on snapshots (0: none are taken).
    pub snapshots: usize,
    /// Pinned host memory for parked sessions, in MiB (0: none are parked; `None`: the default, see
    /// [`park::session_budget`]).
    pub session_mib: Option<usize>,
    /// Disk for parked sessions, in MiB (0: none; see [`park::Store`]).
    pub session_disk_mib: usize,
    /// Where their file goes (`None`: [`disk::default_dir`]).
    pub session_dir: Option<PathBuf>,
    /// Requests without a seed use seed 0.
    pub deterministic: bool,
    /// Compile everything a first request needs before serving.
    pub warmup: bool,
    pub drafter: Option<DraftChoice>,
    /// The encoder, and what it will take.
    pub images: Option<(Box<dyn ImageRows + Send>, VisionBytes)>,
}

/// A drafter to load, if it fits.
#[derive(Clone, Debug)]
pub struct DraftChoice {
    pub dir: PathBuf,
    /// Asked for by name: a drafter that cannot be loaded is an error, not a note.
    pub required: bool,
}

/// Whether servers load a drafter nobody asked for: the criterion in TODO.md, "Speculation default".
pub const DRAFT_BY_DEFAULT: bool = true;

/// What `--mtp` (`Some(true)`), `--no-mtp` (`Some(false)`) and `--draft-model` mean for the model in `target`.
pub fn draft_choice(target: &Path, mtp: Option<bool>, model: Option<PathBuf>, policy: Policy) -> Result<Option<DraftChoice>> {
    if mtp == Some(false) {
        ensure!(model.is_none(), "--draft-model and --no-mtp");
        return Ok(None);
    }
    let required = mtp == Some(true) || model.is_some();
    if !required && !DRAFT_BY_DEFAULT {
        return Ok(None);
    }
    let named = model.is_some();
    let dir = model.or_else(|| dflash::default_dir(target));
    let missing = match &dir {
        None => Some(format!("no drafter next to {} (expected {}_assistant, or --draft-model)", target.display(), target.file_name().unwrap_or_default().to_string_lossy())),
        Some(d) if named && !d.join("config.json").is_file() => Some(format!("no drafter checkpoint in {}", d.display())),
        Some(_) if !dflash::available() => Some("the drafter's kernels are not in this build (cuda-oxide), or are switched off".into()),
        Some(_) if policy.step != engine::StepPath::Simt || policy.attn != super::attn::AttnPath::Fast => {
            Some("drafts do not work with --arith reference: there a verified token can differ from a decoded one".into())
        }
        Some(_) => None,
    };
    match missing {
        Some(why) if required => Err(anyhow!("speculative decoding: {why}")),
        Some(why) => {
            eprintln!("grout-server: speculative decoding off: {why}");
            Ok(None)
        }
        None => Ok(dir.map(|dir| DraftChoice { dir, required })),
    }
}

impl Default for BackendOptions {
    fn default() -> Self {
        Self {
            max_seq: Some(DEFAULT_CONTEXT),
            chunk: None,
            kv: None,
            policy: Policy::reference(),
            trellis_mlp: None,
            snapshots: 0,
            session_mib: Some(0),
            session_disk_mib: 0,
            session_dir: None,
            deterministic: false,
            warmup: false,
            drafter: None,
            images: None,
        }
    }
}

/// Device memory for cuBLAS workspaces, kernel modules and CUDA graphs: everything that is allocated after the engine's
/// buffers and is not a snapshot. Measured: see TODO.md, "Memory".
const RUNTIME_MIB: usize = 512;
/// Never planned for (`GROUT_GLIMMER_RESERVE_MB`): other programs come and go.
const SPARE_MIB: usize = 512;

fn spare_bytes() -> Result<usize> {
    Ok(memplan::env_mib("GROUT_GLIMMER_RESERVE_MB")?.unwrap_or(SPARE_MIB) << 20)
}

fn free_bytes() -> Result<usize> {
    Ok((memlog::free_mib().context("device memory query failed")? * (1 << 20) as f64) as usize)
}

/// Never asked: plain rounds only.
fn no_drafter() -> RandomDrafter {
    RandomDrafter { state: 0, vocab: 1 }
}

struct Snap {
    kv: KvSnapshot,
    draft: Option<DraftSnapshot>,
    len: usize,
}

pub struct Backend {
    engine: Engine,
    /// The tokens in the KV state.
    tokens: Vec<u32>,
    /// Committed rows of the last block, whose last row's logits start a reply; 0 when the context does not end there.
    rows: usize,
    sampler: Sampler,
    host_sampler_noted: bool,
    draft: Option<dflash::Drafter>,
    policy: spec::Policy,
    stats: Option<SpecStats>,
    snaps: HashMap<SnapshotId, Snap>,
    next_snap: SnapshotId,
    parked: Store,
    images: Option<Box<dyn ImageRows + Send>>,
    plan: Plan,
    deterministic: bool,
    /// Device bytes free after the warmup.
    warm_free: usize,
    jit_seen: u64,
}

impl Backend {
    pub fn load(dir: &Path, opts: BackendOptions) -> Result<Self> {
        let r = Self::load_now(dir, opts);
        if r.is_err() {
            // Its threads panic if the process ends under them.
            let _ = crate::jit_prewarm::wait();
        }
        r
    }

    fn load_now(dir: &Path, opts: BackendOptions) -> Result<Self> {
        let t0 = Instant::now();
        let trellis = opts.trellis_mlp.as_deref().map(PackedTrellisReader::probe).transpose().context("--trellis-mlp")?;
        ensure!(trellis.is_none() || !opts.policy.mlp_prefill.one_term(), "--trellis-mlp and --arith w4a4 do not go together");
        memlog::mark_start();
        crate::jit_prewarm::start(crate::jit_prewarm::Model::MuseGlimmer);
        let stream = Context::new(0).and_then(|c| c.new_stream()).map_err(|e| anyhow!("CUDA init failed: {e:?}"))?;
        let mut needs = Needs {
            free: free_bytes()?,
            weights: memplan::weight_bytes_with(trellis.as_ref().map(TrellisInfo::bytes)),
            max_seq: opts.max_seq,
            chunk: opts.chunk,
            kv: Some(opts.kv.unwrap_or_else(|| engine::kv_default(&opts.policy).into())),
            w4a4: opts.policy.mlp_prefill.one_term(),
            snapshots: opts.snapshots,
            runtime: (RUNTIME_MIB << 20) + Sampler::bytes(),
            spare: spare_bytes()?,
            vision: opts.images.as_ref().map(|i| i.1),
            drafter: match &opts.drafter {
                None => None,
                Some(d) => Some(DrafterBytes {
                    fixed: dflash::plan_bytes(&d.dir, 0)?,
                    ring_row: dflash::Drafter::ring_bytes(1),
                    taps: dflash::TAPS.len(),
                    required: d.required,
                }),
            },
        };
        // A request that cannot fit fails here, not after reading the weights.
        memplan::plan(&needs)?;
        let (session_bytes, note) = park::session_budget(opts.session_mib, park::host_available())?;
        if let Some(n) = note {
            eprintln!("grout-server: {n}");
        }
        let session_disk = match opts.session_disk_mib {
            mib if mib > 0 && session_bytes > 0 => {
                let dir = opts.session_dir.clone().map_or_else(disk::default_dir, Ok)?;
                let file = DiskFile::create(&dir).context("GROUT_GLIMMER_SESSION_DISK_MIB")?;
                let how = if file.direct { "direct I/O" } else { "buffered I/O, the filesystem has no direct" };
                eprintln!("grout-server: parked sessions: {} MiB of pinned RAM in front of up to {mib} MiB in {} ({how})", session_bytes >> 20, dir.display());
                Some((file, mib << 20))
            }
            0 => None,
            _ => {
                eprintln!("grout-server: GROUT_GLIMMER_SESSION_DISK_MIB is ignored: parked sessions are off");
                None
            }
        };
        let w = weights::load_with(dir, &stream, &weights::LoadOptions { trellis_mlp: opts.trellis_mlp.clone(), ..Default::default() })?;
        (needs.weights, needs.free) = (0, free_bytes()?);
        let plan = memplan::plan(&needs)?;
        eprintln!("grout-server: memory: {}", plan.line());
        for l in engine::quality_notes(&plan.kv, opts.policy.mlp_prefill) {
            eprintln!("grout-server: {l}");
        }
        if let Some(t) = &trellis {
            eprintln!("grout-server: {}", engine::trellis_note(t));
        }
        let load_s = t0.elapsed().as_secs_f64();
        let o = EngineOptions { max_seq: plan.max_seq, chunk: plan.chunk, reserve: 0, policy: opts.policy, layers: None, kv: Some(plan.kv.clone()), trellis_mlp: None };
        let engine = Engine::new(stream.clone(), Arc::new(w), &o)?;
        let draft = match opts.drafter.filter(|_| plan.drafter) {
            None => None,
            Some(d) => match dflash::Drafter::load(&d.dir, &stream, engine.weights.clone(), dflash::ring_for(engine.kv().config().ring_rows())) {
                Ok(x) => Some(x),
                Err(e) if d.required => return Err(e.context(format!("drafter {}", d.dir.display()))),
                Err(e) => {
                    eprintln!("grout-server: speculative decoding off: {}: {e:#}", d.dir.display());
                    None
                }
            },
        };
        let mode = if draft.is_some() { Mode::Adaptive } else { Mode::Plain };
        let mut b = Self {
            rows: 0,
            sampler: Sampler::new(&stream)?,
            host_sampler_noted: false,
            draft,
            policy: {
                let mut p = spec::Policy::new(mode, opts.deterministic);
                p.set_siblings(siblings_env()?);
                p
            },
            stats: None,
            engine,
            tokens: Vec::new(),
            snaps: HashMap::new(),
            next_snap: 0,
            parked: Store::new(stream.clone(), session_bytes, session_disk),
            images: opts.images.map(|i| i.0),
            plan,
            deterministic: opts.deterministic,
            warm_free: 0,
            jit_seen: 0,
        };
        let t1 = Instant::now();
        let prewarm = crate::jit_prewarm::wait();
        if let Some(r) = &prewarm {
            eprintln!("grout-server: JIT prewarm: {r} (waited {:.2}s)", t1.elapsed().as_secs_f64());
        }
        if opts.warmup {
            b.warmup(opts.snapshots > 0).context("warmup")?;
            if let Err(e) = crate::jit_prewarm::record() {
                eprintln!("grout-server: JIT manifest not written: {e:#}");
            }
        }
        if session_bytes > 0 {
            eprintln!("grout-server: parked sessions: up to {} MiB of pinned host memory, pinned as they come", session_bytes >> 20);
        }
        b.jit_seen = cutile::tile_kernel::jit_compile_count();
        b.warm_free = free_bytes()?;
        eprintln!(
            "grout-server: loaded in {load_s:.1}s, warm in {:.1}s; {}",
            t1.elapsed().as_secs_f64(),
            b.memory_line(needs.free)
        );
        Ok(b)
    }

    /// Planned against used, and what is left.
    fn memory_line(&self, before: usize) -> String {
        let m = |b: usize| b as f64 / (1 << 20) as f64;
        let p = &self.plan;
        let buffers = p.item("global KV") + p.item("local rings") + p.item("activations") + p.item("drafter");
        format!(
            "{:.0} MiB used since the plan, buffers planned at {:.0} (+{:.0} runtime, {:.0} reserved); {:.0} MiB free",
            m(before.saturating_sub(self.warm_free)),
            m(buffers),
            m(before.saturating_sub(self.warm_free).saturating_sub(buffers)),
            m(p.item("runtime")),
            m(self.warm_free)
        )
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// The context in the KV state.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// One prefill per kernel regime, a decode step (captures its graph), the sampler, and a snapshot round trip.
    fn warmup(&mut self, snapshot: bool) -> Result<()> {
        let log = std::env::var("GROUT_WARMUP_LOG").is_ok_and(|v| v == "1");
        let (mut t, mut jit) = (Instant::now(), cutile::tile_kernel::jit_compile_count());
        let mut mark = |what: &str| {
            let n = cutile::tile_kernel::jit_compile_count();
            if log {
                let free = memlog::free_mib().unwrap_or(f64::NAN);
                eprintln!("warmup {what:<14} {:6.2}s  jit +{}  free {free:.0} MiB", t.elapsed().as_secs_f64(), n - jit);
            }
            (t, jit) = (Instant::now(), n);
        };
        for n in WARM_PREFILLS {
            if n + 4 > self.plan.max_seq {
                continue;
            }
            self.reset()?;
            let ids: Vec<u32> = (0..n as u32).map(|i| if i == 0 { BOS } else { 1000 + i % 5000 }).collect();
            self.prefill(&ids, &[], 0)?;
            let s = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: Some(0) };
            self.generate(Some(s), 3, &[], &mut |_| true)?;
            mark(&format!("prefill {n}"));
            if n > SHORT_PREFILL && 2 * n + 4 <= self.plan.max_seq {
                // Behind committed tokens: the global KV is decoded first.
                self.prefill(&ids, &[], 0)?;
                mark(&format!("prefill +{n}"));
                if self.engine.one_pass_rows().is_some_and(|r| r < self.plan.max_seq) && 3 * n + 4 <= self.plan.max_seq {
                    // As in contexts longer than one attention pass.
                    self.engine.limit_pass(Some((n + 64).next_multiple_of(64)))?;
                    let r = self.prefill(&ids, &[], 0);
                    self.engine.limit_pass(None)?;
                    r?;
                    mark(&format!("prefill ++{n}"));
                }
            }
        }
        self.engine.warm_prefill_tiles()?;
        mark("prefill tiles");
        // A graph per block length: rounds use any of them, and so do short prompts.
        if self.engine.rows_independent() && self.engine.chunk() >= spec::ROWS_MAX && self.pos() + spec::ROWS_MAX <= self.plan.max_seq {
            let taps: &[usize] = if self.draft.is_some() { &dflash::TAPS } else { &[] };
            for t in 1..=spec::ROWS_MAX {
                self.engine.forward_block(&vec![1000; t], BlockKind::Step, &mut BlockOpts { taps, ..Default::default() })?;
                self.engine.rollback()?;
            }
            mark("step blocks");
        }
        if self.draft.is_some() && self.pos() > 0 {
            let p = std::mem::replace(&mut self.policy, spec::Policy::new(Mode::Fixed(spec::DRAFTS_MAX), true));
            self.prefill(&[1000], &[], 0)?;
            let r = self.generate(None, 2 * spec::ROWS_MAX, &[], &mut |_| true);
            self.policy = p;
            r?;
            mark("drafts");
        }
        if snapshot && self.pos() > 0 {
            let id = self.snapshot()?;
            self.restore(id)?;
            self.free_snapshot(id);
            mark("snapshot");
        }
        self.reset()
    }

    /// Runs and commits one generated token.
    pub fn step(&mut self, t: u32) -> Result<()> {
        self.feed(&[t], None, true, 0)
    }

    /// `short`: as step blocks. `rest`: see [`GlimmerBackend::prefill`].
    fn feed(&mut self, ids: &[u32], embeds: Option<&EmbedOverride>, short: bool, rest: usize) -> Result<()> {
        self.rows = match &mut self.draft {
            Some(d) => spec::feed(&mut self.engine, &mut DflashDrafter::new(d), ids, embeds, short, &dflash::TAPS, rest)?,
            None => spec::feed(&mut self.engine, &mut no_drafter(), ids, embeds, short, &[], rest)?,
        };
        self.tokens.extend_from_slice(ids);
        Ok(())
    }

    pub fn drafter(&self) -> Option<&dflash::Drafter> {
        self.draft.as_ref()
    }

    /// Of the last `generate`.
    /// Parked sessions leave RAM for the disk tier, so that the next load reads the file (tests, timings).
    pub fn drop_parked_ram(&mut self) {
        self.parked.drop_ram();
    }

    pub fn set_disk_faults(&mut self, faults: Faults) {
        self.parked.set_disk_faults(faults);
    }

    pub fn spec_stats(&self) -> Option<&SpecStats> {
        self.stats.as_ref()
    }

    /// Overrides the choice of block lengths (tests, benches).
    pub fn set_policy(&mut self, p: spec::Policy) {
        self.policy = p;
    }
}

/// `GROUT_GLIMMER_SIBLINGS`: the most alternative drafts a round verifies beside its main line ([`spec`]); 0 turns them
/// off.
fn siblings_env() -> Result<usize> {
    match std::env::var("GROUT_GLIMMER_SIBLINGS").as_deref() {
        Err(_) | Ok("") => Ok(SIBLINGS_DEFAULT),
        Ok(v) => v.parse().with_context(|| format!("GROUT_GLIMMER_SIBLINGS={v:?}: expected a number")),
    }
}

const SIBLINGS_DEFAULT: usize = 4;

/// Prefill lengths of the warmup: step blocks, the cuBLAS path with the small-block attention (a last chunk of up to 16
/// rows after a full one is the only way there, so it is not warmed), and with the large one, also behind committed
/// tokens. A full chunk adds neither kernels nor memory (measured at 8192 rows) and takes 2 s.
const WARM_PREFILLS: [usize; 3] = [1, 16, 100];
/// A text prompt's remainder of up to this many tokens runs as step blocks: a prefill block dequantizes all weights first,
/// about 55 ms however few rows it has. Both are W4A16.
const SHORT_PREFILL: usize = 3 * engine::LOGIT_ROWS;
/// The same for two-term FP4 prefill, which stages no weights: 17..64 rows take 21 ms, step blocks 13 ms per 16 rows.
const SHORT_PREFILL_X2: usize = engine::LOGIT_ROWS;

/// Most tokens of a text remainder that run as step blocks under `p`. Trellis MLPs in FP8 prefill fused like NVFP4
/// (R6: 17..48 rows 20.7-21.4 ms, a 16-row step block 11.1); unpacked first, 48 rows took 38 ms, three step blocks about 39.
pub fn short_prefill(p: &Policy, trellis: bool) -> usize {
    let x2 = p.mlp_prefill == engine::MlpPrefill::W4A4x2;
    let fused = engine::trellis_fp8() && super::trellis::fused_rows() >= SHORT_PREFILL;
    if x2 && (!trellis || fused) { SHORT_PREFILL_X2 } else { SHORT_PREFILL }
}

impl GlimmerBackend for Backend {
    fn max_seq(&self) -> usize {
        self.engine.max_seq()
    }

    fn pos(&self) -> usize {
        self.engine.len()
    }

    fn reset(&mut self) -> Result<()> {
        self.engine.reset();
        self.rows = 0;
        if let Some(d) = &mut self.draft {
            d.reset();
        }
        self.tokens.clear();
        Ok(())
    }

    fn prefill_chunk(&self) -> usize {
        self.engine.chunk()
    }

    fn prepare_images(&mut self, images: &[PromptImage], cancelled: &dyn Fn() -> bool) -> Result<()> {
        self.images.as_mut().context("this server was started without --image")?.prepare(images, cancelled)
    }

    fn prefill(&mut self, ids: &[u32], images: &[PromptImage], rest: usize) -> Result<()> {
        let embeds = if images.is_empty() {
            None
        } else {
            let rows = self.images.as_mut().context("no image encoder")?.encode(self.engine.stream(), images)?;
            let base = self.engine.len();
            let positions = images.iter().flat_map(|i| base + i.start..base + i.start + i.tokens).collect();
            Some(EmbedOverride { positions, rows })
        };
        let short = embeds.is_none() && ids.len() <= short_prefill(&self.engine.policy, self.engine.trellis()) && self.engine.rows_independent() && self.engine.chunk() >= spec::ROWS_MAX;
        self.feed(ids, embeds.as_ref(), short, rest)
    }

    fn generate(&mut self, sampling: Option<SamplingParams>, max_new: usize, stops: &[u32], emit: &mut dyn FnMut(u32) -> bool) -> Result<()> {
        ensure!(self.tokens.len() == self.engine.len(), "{} context tokens, {} in the cache", self.tokens.len(), self.engine.len());
        let seed = match sampling.as_ref().and_then(|s| s.seed) {
            Some(s) => s,
            None if self.deterministic => 0,
            None => rand::thread_rng().r#gen(),
        };
        self.stats = None;
        self.sampler.set(self.engine.stream(), sampling.as_ref(), seed)?;
        if !self.sampler.on_device() && !std::mem::replace(&mut self.host_sampler_noted, true) {
            eprintln!("grout-server: note: top_k above {} (or none with top_p / min_p) samples on the host, which is much slower", super::sample::K_MAX);
        }
        // Gone if this fails.
        let rows = std::mem::take(&mut self.rows);
        let first = spec::first_token(&mut self.engine, &self.sampler, rows)?;
        let lim = Limits { max_new, stop: stops, vocab: VOCAB };
        let taps: &[usize] = if self.draft.is_some() { &dflash::TAPS } else { &[] };
        let mut target = EngineTarget::new(&mut self.engine, &self.sampler, taps);
        let out = match &mut self.draft {
            Some(d) => spec::run(&mut target, &mut DflashDrafter::new(d), &mut self.policy, &mut self.tokens, first, lim, emit)?,
            None => spec::run(&mut target, &mut no_drafter(), &mut self.policy, &mut self.tokens, first, lim, emit)?,
        };
        self.rows = out.last_rows.unwrap_or(rows);
        // The last token is not in the cache.
        self.tokens.truncate(self.engine.len());
        if let Some(d) = &self.draft {
            ensure!(d.len() == self.engine.len(), "drafter context {}, target {}", d.len(), self.engine.len());
        }
        self.stats = Some(out.stats);
        Ok(())
    }

    fn can_truncate(&self, n: usize) -> bool {
        self.engine.kv().can_truncate(n)
    }

    fn truncate(&mut self, n: usize) -> Result<()> {
        if n < self.engine.len() {
            self.rows = 0;
        }
        self.engine.kv_mut().truncate(n)?;
        if let Some(d) = &mut self.draft {
            d.truncate(n)?;
        }
        self.tokens.truncate(n);
        Ok(())
    }

    fn snapshot_bytes(&self) -> usize {
        memplan::snapshot_bytes()
    }

    fn snapshot(&mut self) -> Result<SnapshotId> {
        let kv = self.engine.kv().snapshot(self.engine.stream(), Place::Device, Scope::Local)?;
        let draft = match &self.draft {
            // Without it drafts are worse for a while after a restore, nothing else.
            Some(d) => d.snapshot().inspect_err(|e| eprintln!("grout-server: no drafter snapshot: {e:#}")).ok(),
            None => None,
        };
        self.next_snap += 1;
        self.snaps.insert(self.next_snap, Snap { kv, draft, len: self.tokens.len() });
        Ok(self.next_snap)
    }

    fn can_restore(&self, id: SnapshotId) -> bool {
        // The worker only asks for snapshots inside the tokens it still shares with the KV state, and drops the others;
        // `kv` checks that the global rows below were not overwritten.
        self.snaps.get(&id).is_some_and(|s| s.len <= self.tokens.len() && self.engine.kv().can_restore(&s.kv))
    }

    fn restore(&mut self, id: SnapshotId) -> Result<()> {
        let s = self.snaps.get(&id).with_context(|| format!("snapshot {id}"))?;
        ensure!(s.len <= self.tokens.len(), "snapshot of {} tokens in a context of {}", s.len, self.tokens.len());
        self.rows = 0;
        let stream = self.engine.stream().clone();
        self.engine.kv_mut().restore(&stream, &s.kv)?;
        match (&mut self.draft, &s.draft) {
            (Some(d), Some(ds)) => d.restore(ds)?,
            (Some(d), None) => {
                d.truncate(s.len)?;
            }
            _ => {}
        }
        self.tokens.truncate(s.len);
        Ok(())
    }

    fn free_snapshot(&mut self, id: SnapshotId) {
        self.snaps.remove(&id);
    }

    fn parking(&self) -> bool {
        self.parked.budget() > 0
    }

    fn park_fits(&self, into: Option<ParkId>, protect: Option<ParkId>, snaps: &[SnapshotId], keep: &[usize]) -> bool {
        let snaps: Vec<Snapshotted> = snaps.iter().filter_map(|id| self.snaps.get(id)).map(|s| Snapshotted { kv: &s.kv, draft: s.draft.as_ref() }).collect();
        self.parked.fits(self.engine.kv(), self.draft.as_ref(), into, protect, &snaps, keep)
    }

    fn park(&mut self, into: Option<ParkId>, snaps: &[SnapshotId], keep: &[usize]) -> Result<Option<ParkedCopy>> {
        let t = Instant::now();
        let snaps = snaps
            .iter()
            .map(|id| {
                let s = self.snaps.get(id).with_context(|| format!("snapshot {id}"))?;
                Ok(Snapshotted { kv: &s.kv, draft: s.draft.as_ref() })
            })
            .collect::<Result<Vec<_>>>()?;
        let r = self.parked.park(self.engine.kv(), self.draft.as_ref(), &self.tokens, into, &snaps, keep)?;
        Ok(r.map(|(copy, c)| {
            let u = self.parked.usage();
            let m = |b: usize| b as f64 / (1 << 20) as f64;
            eprintln!(
                "grout-server: parked {} tokens in {:.1} ms: {} new rows, {:.0} MiB, ring copies at {:?}; {} sessions use {:.0} MiB, {:.0} of them in RAM ({:.0} MiB pinned)",
                self.tokens.len(),
                t.elapsed().as_secs_f64() * 1e3,
                c.rows,
                m(c.bytes),
                copy.rings,
                self.parked.sessions(),
                m(u.bytes),
                m(u.resident),
                m(u.pinned)
            );
            copy
        }))
    }

    fn restore_parked(&mut self, id: ParkId, pos: usize) -> Result<()> {
        let t = Instant::now();
        let tokens = self.parked.tokens(id).and_then(|t| t.get(..pos)).with_context(|| format!("parked session {id} at {pos}"))?.to_vec();
        // Gone if this fails: the worker resets.
        self.rows = 0;
        self.tokens.clear();
        self.engine.reset();
        let bytes = self.parked.restore(self.engine.kv_mut(), self.draft.as_mut(), id, pos)?;
        self.tokens = tokens;
        eprintln!("grout-server: restored {pos} parked tokens ({:.0} MiB) in {:.1} ms", bytes as f64 / (1 << 20) as f64, t.elapsed().as_secs_f64() * 1e3);
        Ok(())
    }

    fn free_parked(&mut self, id: ParkId) {
        self.parked.free(id);
    }

    fn stats_line(&self) -> Option<String> {
        self.draft.as_ref().and(self.stats.as_ref()).map(SpecStats::line)
    }

    fn after_job(&mut self) {
        if let Some(i) = &mut self.images {
            i.release();
        }
        // The server usually dies by a signal, so the engine's record on drop never runs.
        let jit = cutile::tile_kernel::jit_compile_count();
        if jit != self.jit_seen {
            eprintln!("grout-server: the request compiled {} kernels the warmup missed", jit - self.jit_seen);
            self.jit_seen = jit;
            if let Err(e) = crate::jit_prewarm::record() {
                eprintln!("grout-server: JIT manifest not written: {e:#}");
            }
        }
        if memlog::enabled()
            && let Ok(free) = free_bytes()
        {
            let m = |b: usize| b as f64 / (1 << 20) as f64;
            let snaps: usize = self.snaps.values().map(|s| s.kv.bytes()).sum();
            let u = self.parked.usage();
            eprintln!(
                "memlog: glimmer pos {}: free {:.0} MiB, {:+.0} MiB since warmup, {} snapshots hold {:.0} MiB; {} parked sessions {:.0} MiB, {:.0} MiB pinned host",
                self.pos(),
                m(free),
                m(self.warm_free) - m(free),
                self.snaps.len(),
                m(snaps),
                self.parked.sessions(),
                m(u.bytes),
                m(u.pinned)
            );
        }
    }
}
