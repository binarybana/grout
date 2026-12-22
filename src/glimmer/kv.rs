//! Transactional KV state of the 52 text layers (owner: ATTN).
//!
//! - Local (sliding-window) layers: one f16 ring `[4, R, 128]` per layer, row blocks K head 0, K head 1, V head 0,
//!   V head 1; the key at absolute position `p` lives at row `p % R`. `R = round_up(W - 1 + t_max, 64)`: the ring
//!   holds the `W - 1` committed keys a block's first query still sees plus the whole block, so the block is staged in
//!   rows no query needs. Committing is a host-side length change, rolling back leaves the committed rows untouched.
//! - Global layers: a linear cache, f16 `[4, cap, 128]` or unit-scale NVFP4 (packed e2m1 `[4, cap, 64]`, one e4m3
//!   scale per 16 channels `[4, cap, 8]`); rows `>= len` are junk.
//!
//! Positions are absolute everywhere; nothing is tagged on the device. The host tracks which positions the buffers
//! hold ([`KvState`]) and refuses any operation that would read a row that no longer holds its position:
//! - I1: `R >= W - 1 + t` for every block (`t <= t_max`).
//! - I2: ring rows are valid for positions `[lo, len)` with `lo <= max(0, len - (W - 1))`. Beginning a block of `t`
//!   rows at `pos0` raises `lo` to `pos0 + t - R`, accepted or not (its rows are overwritten either way).
//! - I3: `len` moves only in `commit` / `truncate` / `restore` / `reset`, never inside a block.
//! - I4: a cut back to `n` is valid only while the ring still holds `[n - (W - 1), n)`; otherwise it takes a snapshot,
//!   which holds copies of those rows. Global rows below `n` survive until a block is begun below `n` (tracked per
//!   snapshot by `KvState::intact`).
//!
//! Parked sessions (`park`) keep copies in host memory and add to them: global rows `[0, intact_prefix)` are
//! unchanged since a given [`GlimmerKv::serial`], because they are only rewritten by a block begun below the previous
//! end of the history, which is recorded as a cut.
//!
//! Rows outside these ranges (rejected drafts, keys older than the window, a previous sequence) hold arbitrary stale
//! values; the attention kernels mask their scores and zero their values, so even NaN there has no effect.

use super::attn::{HEAD_DIM, NUM_KV_HEADS};
use crate::qwen4::{Alloc, D, dptr};
use anyhow::{Result, anyhow, bail, ensure};
use cutile::core::f16;
use cutile::cuda_core::{PinnedHostBuffer, Stream, memcpy_dtod_async, memcpy_dtoh_async, memcpy_htod_async};
use std::sync::Arc;

/// Row blocks per layer: K and V of each KV head.
pub const KV_BLOCKS: usize = 2 * NUM_KV_HEADS;
/// Key-tile granularity: every cache has a multiple of this many rows.
pub const KV_TILE: usize = 64;
/// The text model's sliding window, the query itself included.
pub const WINDOW: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Sliding window, RoPE.
    Local,
    /// Full causal, NoPE.
    Global,
}

/// Storage of the global layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvFormat {
    F16,
    /// QAT NVFP4: e2m1 codes, e4m3 scale per 16 channels, global scale 1.
    Nvfp4,
}

impl KvFormat {
    /// Bytes of one K or V row of one KV head.
    pub const fn row_bytes(self) -> usize {
        match self {
            KvFormat::F16 => 2 * HEAD_DIM,
            KvFormat::Nvfp4 => HEAD_DIM / 2 + HEAD_DIM / 16,
        }
    }
}

/// What a prefill chunk's queries read for the chunk's own keys (NVFP4 only; blocks of <= 16 rows always read them
/// quantized, so that verify rows equal decode rows).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnBlock {
    /// The quantized rows, as every later query will. Independent of the block size.
    Quantized,
    /// An exact f16 copy of the block. Depends on the block partition by construction.
    Exact,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvConfig {
    pub kinds: Vec<LayerKind>,
    /// Keys a local query sees, itself included.
    pub window: usize,
    pub max_seq: usize,
    /// Largest block (prefill chunk).
    pub t_max: usize,
    pub format: KvFormat,
    pub own: OwnBlock,
    /// Whether prefill chunks over an NVFP4 cache with exact own rows read it through `attn::KvExpand` (f16, decoded
    /// once per layer) or decode every tile where it is used, with the block's rows in [`GlimmerKv::own`]: the slower
    /// older path, kept for comparisons. `GROUT_GLIMMER_KV_EXPAND=0` picks it.
    pub expand: bool,
    /// Those chunks attend with MXFP8 operands instead of f16 ones (`attn::Fp8`): 2.4x as fast, at some more quantization
    /// error. Format `nvfp4,own,fp8` (`engine::kv_default`); `GROUT_GLIMMER_ATTN_FP8` = 1 or 0 turns it on or off for
    /// `nvfp4,own` and `nvfp4,own,fp8` alike.
    pub fp8: bool,
}

/// `GROUT_GLIMMER_ATTN_FP8`: 1, 0, or unset (the format decides).
pub fn fp8_env() -> Option<bool> {
    static F: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("GROUT_GLIMMER_ATTN_FP8").as_deref() {
        Err(_) | Ok("") => None,
        Ok("0") => Some(false),
        Ok("1") => Some(true),
        Ok(v) => panic!("GROUT_GLIMMER_ATTN_FP8={v:?}: expected 0 or 1"),
    })
}

fn expand_default() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("GROUT_GLIMMER_KV_EXPAND").map_or(true, |v| v != "0"))
}

impl KvConfig {
    /// The text model: 13 x [local, local, local, global], f16.
    pub fn glimmer(max_seq: usize, t_max: usize) -> Self {
        let kinds = (0..52).map(|l| if l % 4 == 3 { LayerKind::Global } else { LayerKind::Local }).collect();
        Self { kinds, window: WINDOW, max_seq, t_max, format: KvFormat::F16, own: OwnBlock::Quantized, expand: expand_default(), fp8: fp8_env() == Some(true) }
    }

    /// `f16`, `nvfp4`, `nvfp4,own` (the block's own keys exact) or `nvfp4,own,fp8` (and read in MXFP8).
    pub fn with_format(mut self, s: &str) -> Result<Self> {
        (self.format, self.own) = match s.trim().to_ascii_lowercase().as_str() {
            "f16" => (KvFormat::F16, OwnBlock::Quantized),
            "nvfp4" => (KvFormat::Nvfp4, OwnBlock::Quantized),
            "nvfp4,own" => (KvFormat::Nvfp4, OwnBlock::Exact),
            "nvfp4,own,fp8" => {
                self.fp8 = fp8_env() != Some(false);
                (KvFormat::Nvfp4, OwnBlock::Exact)
            }
            _ => bail!("KV format {s:?}: expected f16, nvfp4, nvfp4,own or nvfp4,own,fp8"),
        };
        Ok(self)
    }

    /// Rows of each local ring.
    pub fn ring_rows(&self) -> usize {
        (self.window - 1 + self.t_max).next_multiple_of(KV_TILE)
    }

    /// Rows of each global cache.
    pub fn global_rows(&self) -> usize {
        self.max_seq.next_multiple_of(KV_TILE)
    }

    fn count(&self, k: LayerKind) -> usize {
        self.kinds.iter().filter(|&&x| x == k).count()
    }

    /// Whether prefill attention needs an `attn::KvExpand`.
    pub fn expands(&self) -> bool {
        self.format == KvFormat::Nvfp4 && self.own == OwnBlock::Exact && self.expand
    }

    /// Whether prefill chunks attend to the global layers in MXFP8.
    pub fn fp8_prefill(&self) -> bool {
        self.expands() && self.fp8
    }

    fn has_own(&self) -> bool {
        self.format == KvFormat::Nvfp4 && self.own == OwnBlock::Exact && !self.expand
    }

    fn own_rows(&self) -> usize {
        if self.has_own() { self.t_max.next_multiple_of(KV_TILE) } else { 1 }
    }

    /// Device bytes [`GlimmerKv::new`] allocates.
    pub fn bytes(&self) -> usize {
        let row = KV_BLOCKS * KvFormat::F16.row_bytes();
        self.count(LayerKind::Local) * self.ring_rows() * row
            + self.count(LayerKind::Global) * self.global_rows() * KV_BLOCKS * self.format.row_bytes()
            + self.own_rows() * row
            // The kernels take every format's tensors: one-row dummies.
            + row
            + KV_BLOCKS * KvFormat::Nvfp4.row_bytes()
    }

    /// Device bytes per token of context.
    pub fn bytes_per_token(&self) -> usize {
        self.count(LayerKind::Global) * KV_BLOCKS * self.format.row_bytes()
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.window >= 1 && self.t_max >= 1 && self.max_seq >= 1, "KV config: empty window, block or context");
        // Element offsets (4 blocks x rows x 128) are i32 in the tile kernels.
        ensure!(self.global_rows() <= (1 << 21), "KV config: max_seq {} (at most 2M)", self.max_seq);
        Ok(())
    }
}

/// Which positions the buffers hold (host only; see the module invariants).
#[derive(Debug, Clone)]
pub struct KvState {
    window: usize,
    ring: usize,
    max_seq: usize,
    t_max: usize,
    len: usize,
    /// First position whose ring row still holds it.
    lo: usize,
    /// Global rows `[0, hi)` are one coherent history (of which `[0, len)` is a prefix).
    hi: usize,
    /// The open block's row count.
    block: Option<usize>,
    /// Overwrites of global history: (serial, first position overwritten), both increasing.
    cuts: Vec<(u64, usize)>,
    serial: u64,
}

impl KvState {
    pub fn new(cfg: &KvConfig) -> Self {
        Self {
            window: cfg.window,
            ring: cfg.ring_rows(),
            max_seq: cfg.max_seq,
            t_max: cfg.t_max,
            len: 0,
            lo: 0,
            hi: 0,
            block: None,
            cuts: Vec::new(),
            serial: 0,
        }
    }

    /// Committed tokens.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// First position the next query (at `n`) sees in a local layer.
    fn need(&self, n: usize) -> usize {
        n.saturating_sub(self.window - 1)
    }

    fn cut(&mut self, pos: usize) {
        self.serial += 1;
        while self.cuts.last().is_some_and(|c| c.1 >= pos) {
            self.cuts.pop();
        }
        self.cuts.push((self.serial, pos));
    }

    pub fn begin(&mut self, t: usize) -> Result<usize> {
        ensure!(self.block.is_none(), "KV: a block is already open");
        ensure!((1..=self.t_max).contains(&t), "KV: block of {t} rows (1..={})", self.t_max);
        ensure!(self.len + t <= self.max_seq, "KV: {} + {t} tokens exceed max_seq {}", self.len, self.max_seq);
        ensure!(
            self.ring >= self.window - 1 + t,
            "KV: a block of {t} rows in a {}-row ring overwrites keys of the {}-key window",
            self.ring,
            self.window
        );
        let lo = self.lo.max((self.len + t).saturating_sub(self.ring));
        ensure!(lo <= self.need(self.len), "KV: ring holds positions from {lo} on, position {} needs {}", self.len, self.need(self.len));
        if self.len < self.hi {
            self.cut(self.len);
        }
        self.hi = self.len;
        self.lo = lo;
        self.block = Some(t);
        Ok(self.len)
    }

    pub fn commit(&mut self, n: usize) -> Result<()> {
        let t = self.block.ok_or_else(|| anyhow!("KV: commit without a block"))?;
        ensure!(n <= t, "KV: commit of {n} of {t} rows");
        self.block = None;
        self.len += n;
        self.hi = self.len;
        Ok(())
    }

    pub fn can_truncate(&self, n: usize) -> bool {
        self.block.is_none() && n <= self.len && (n == 0 || self.lo <= self.need(n))
    }

    pub fn truncate(&mut self, n: usize) -> Result<()> {
        ensure!(self.block.is_none(), "KV: truncate inside a block");
        ensure!(n <= self.len, "KV: truncate to {n} past len {}", self.len);
        ensure!(self.can_truncate(n), "KV: the ring holds positions from {} on, a cut to {n} needs {}", self.lo, self.need(n));
        self.len = n;
        if n == 0 {
            self.lo = 0;
        }
        Ok(())
    }

    /// Empties the state; drops an open block.
    pub fn reset(&mut self) {
        (self.block, self.len, self.lo) = (None, 0, 0);
    }

    /// Whether global rows `[0, len)` are as they were at `serial`.
    fn intact(&self, serial: u64, len: usize) -> bool {
        // Cuts increase in position, so the first newer one is the lowest.
        self.cuts.iter().find(|c| c.0 > serial).is_none_or(|c| c.1 >= len)
    }

    /// How many of the first `len` global rows are as they were at `serial`.
    fn intact_prefix(&self, serial: u64, len: usize) -> usize {
        self.cuts.iter().find(|c| c.0 > serial).map_or(len, |c| len.min(c.1))
    }

    /// After another context of `n` tokens was copied in: its global rows and its live ring rows.
    fn loaded(&mut self, n: usize) {
        self.block = None;
        self.restored(n, true);
    }

    /// After a snapshot of `n` tokens was copied back (`globals`: the global rows too).
    fn restored(&mut self, n: usize, globals: bool) {
        if globals {
            self.cut(0);
            self.hi = n;
        }
        self.len = n;
        self.lo = self.need(n);
    }
}

/// Where a snapshot's copies live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    Device,
    /// Pinned host memory.
    Host,
}

/// What a snapshot copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// The local rings' live rows. Restorable while the global rows below its length are untouched.
    Local,
    /// The global rows too: always restorable.
    Full,
}

enum SnapBuf {
    Empty,
    Device(D<u8>),
    Host(PinnedHostBuffer<u8>),
}

pub struct KvSnapshot {
    len: usize,
    serial: u64,
    scope: Scope,
    bytes: usize,
    cfg: KvConfig,
    buf: SnapBuf,
}

impl KvSnapshot {
    /// Tokens it holds.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The device copy, if it is one. A [`Scope::Local`] snapshot is laid out like [`GlimmerKv::ring_segments`].
    pub fn device_ptr(&self) -> Option<u64> {
        match &self.buf {
            SnapBuf::Device(d) => Some(dptr(d)),
            _ => None,
        }
    }
}

/// One layer's cache tensors. `kv4` / `kv4s` are dummies in f16 layers, `kv` is one in NVFP4 layers.
pub struct LayerKv {
    pub kind: LayerKind,
    pub format: KvFormat,
    /// Rows per block: the ring size or the global capacity.
    pub rows: usize,
    pub kv: D<f16>,
    pub kv4: D<u8>,
    pub kv4s: D<u8>,
}

pub struct GlimmerKv {
    cfg: KvConfig,
    state: KvState,
    pub layers: Vec<LayerKv>,
    /// Exact f16 copy of the open block's K / V `[4, t_max, 128]` ([`OwnBlock::Exact`] without [`KvConfig::expand`]), one
    /// for all global layers: a layer writes and reads it within its own attention. A dummy otherwise.
    pub own: D<f16>,
}

/// A copy between a cache and a snapshot buffer.
pub struct Seg {
    /// Device address.
    pub dev: u64,
    /// Offset in the buffer.
    pub off: usize,
    pub bytes: usize,
}

/// Rows per chunk of the parked global rows ([`GlimmerKv::global_segments`]).
pub const PARK_ROWS: usize = 2048;

impl GlimmerKv {
    pub fn new(stream: &Arc<Stream>, cfg: KvConfig) -> Result<Self> {
        cfg.validate()?;
        let mut a = Alloc::new(stream);
        let dummy = a.zeros::<f16>(&[KV_BLOCKS, 1, HEAD_DIM])?;
        let dummy4 = a.zeros::<u8>(&[KV_BLOCKS, 1, HEAD_DIM / 2])?;
        let dummy4s = a.zeros::<u8>(&[KV_BLOCKS, 1, HEAD_DIM / 16])?;
        let mut layers = Vec::with_capacity(cfg.kinds.len());
        for &kind in &cfg.kinds {
            let (rows, format) = match kind {
                LayerKind::Local => (cfg.ring_rows(), KvFormat::F16),
                LayerKind::Global => (cfg.global_rows(), cfg.format),
            };
            layers.push(match format {
                KvFormat::F16 => LayerKv {
                    kind,
                    format,
                    rows,
                    kv: a.zeros(&[KV_BLOCKS, rows, HEAD_DIM])?,
                    kv4: dummy4.clone(),
                    kv4s: dummy4s.clone(),
                },
                KvFormat::Nvfp4 => LayerKv {
                    kind,
                    format,
                    rows,
                    kv: dummy.clone(),
                    kv4: a.zeros(&[KV_BLOCKS, rows, HEAD_DIM / 2])?,
                    kv4s: a.zeros(&[KV_BLOCKS, rows, HEAD_DIM / 16])?,
                },
            });
        }
        let own = a.zeros(&[KV_BLOCKS, cfg.own_rows(), HEAD_DIM])?;
        ensure!(a.bytes == cfg.bytes(), "KV accounting: allocated {} bytes, expected {}", a.bytes, cfg.bytes());
        Ok(Self { state: KvState::new(&cfg), cfg, layers, own })
    }

    pub fn config(&self) -> &KvConfig {
        &self.cfg
    }

    /// Committed tokens.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.state.len
    }

    /// The open block's `(pos0, t)`.
    pub fn block(&self) -> Option<(usize, usize)> {
        self.state.block.map(|t| (self.state.len, t))
    }

    /// Opens a block of `t` rows at the returned position.
    pub fn begin_block(&mut self, t: usize) -> Result<usize> {
        self.state.begin(t)
    }

    /// Keeps the open block's first `n` rows.
    pub fn commit(&mut self, n: usize) -> Result<()> {
        self.state.commit(n)
    }

    pub fn rollback(&mut self) -> Result<()> {
        self.state.commit(0)
    }

    /// Whether [`Self::truncate`] to `n` works without a snapshot.
    pub fn can_truncate(&self, n: usize) -> bool {
        self.state.can_truncate(n)
    }

    pub fn truncate(&mut self, n: usize) -> Result<()> {
        self.state.truncate(n)
    }

    /// Empties the state (also drops an open block).
    pub fn reset(&mut self) {
        self.state.reset();
    }

    /// The copies of a snapshot of the first `n` tokens: all ring rows first, then (`globals`) the global rows, so the
    /// ring part has the same offsets either way.
    fn segments(&self, n: usize, globals: bool) -> (Vec<Seg>, usize) {
        let mut segs = Vec::new();
        let mut off = 0;
        let mut push = |base: u64, row_bytes: usize, first_row: usize, rows: usize| {
            if rows > 0 {
                let bytes = rows * row_bytes;
                segs.push(Seg { dev: base + (first_row * row_bytes) as u64, off, bytes });
                off += bytes;
            }
        };
        let lo = self.state.need(n);
        for l in self.layers.iter().filter(|l| l.kind == LayerKind::Local) {
            // At most one wrap: the span is shorter than the ring.
            let (a, z) = (lo % l.rows, lo % l.rows + (n - lo));
            for b in 0..KV_BLOCKS {
                push(dptr(&l.kv), 2 * HEAD_DIM, b * l.rows + a, z.min(l.rows) - a);
                push(dptr(&l.kv), 2 * HEAD_DIM, b * l.rows, z.saturating_sub(l.rows));
            }
        }
        for l in self.layers.iter().filter(|l| globals && l.kind == LayerKind::Global) {
            for b in 0..KV_BLOCKS {
                match l.format {
                    KvFormat::F16 => push(dptr(&l.kv), 2 * HEAD_DIM, b * l.rows, n),
                    KvFormat::Nvfp4 => {
                        push(dptr(&l.kv4), HEAD_DIM / 2, b * l.rows, n);
                        push(dptr(&l.kv4s), HEAD_DIM / 16, b * l.rows, n);
                    }
                }
            }
        }
        (segs, off)
    }

    /// The local rings' live rows of a context of `n` tokens.
    pub fn ring_segments(&self, n: usize) -> Vec<Seg> {
        self.segments(n, false).0
    }

    pub fn ring_copy_bytes(&self, n: usize) -> usize {
        self.segments(n, false).1
    }

    /// Bytes that hold the global rows `[0, n)` in the layout of [`Self::global_segments`].
    pub fn global_stream_bytes(&self, n: usize) -> usize {
        n.next_multiple_of(PARK_ROWS) * self.cfg.bytes_per_token()
    }

    /// The global rows `[a, b)` in a layout that only grows at its end: chunks of [`PARK_ROWS`] rows, each holding
    /// every layer's and row block's arrays for its rows.
    pub fn global_segments(&self, a: usize, b: usize) -> Vec<Seg> {
        let mut segs = Vec::new();
        let chunk_bytes = PARK_ROWS * self.cfg.bytes_per_token();
        for c in a / PARK_ROWS..b.div_ceil(PARK_ROWS) {
            let start = c * PARK_ROWS;
            let (lo, hi) = (a.max(start), b.min(start + PARK_ROWS));
            let mut off = c * chunk_bytes;
            let mut push = |base: u64, row_bytes: usize, block: usize, rows: usize| {
                if hi > lo {
                    let dev = base + ((block * rows + lo) * row_bytes) as u64;
                    segs.push(Seg { dev, off: off + (lo - start) * row_bytes, bytes: (hi - lo) * row_bytes });
                }
                off += PARK_ROWS * row_bytes;
            };
            for l in self.layers.iter().filter(|l| l.kind == LayerKind::Global) {
                for block in 0..KV_BLOCKS {
                    match l.format {
                        KvFormat::F16 => push(dptr(&l.kv), 2 * HEAD_DIM, block, l.rows),
                        KvFormat::Nvfp4 => {
                            push(dptr(&l.kv4), HEAD_DIM / 2, block, l.rows);
                            push(dptr(&l.kv4s), HEAD_DIM / 16, block, l.rows);
                        }
                    }
                }
            }
        }
        segs
    }

    /// See [`Self::intact_prefix`].
    pub fn serial(&self) -> u64 {
        self.state.serial
    }

    /// How many of the first `len` global rows are as they were at `serial`.
    pub fn intact_prefix(&self, serial: u64, len: usize) -> usize {
        self.state.intact_prefix(serial, len)
    }

    /// The global rows `[0, n)` and the ring rows of a context of `n` tokens have been copied in from elsewhere.
    pub fn loaded(&mut self, n: usize) -> Result<()> {
        ensure!(self.state.block.is_none() && n <= self.cfg.max_seq, "KV: load of {n} tokens");
        self.state.loaded(n);
        Ok(())
    }

    /// Bytes a snapshot taken now would hold.
    pub fn snapshot_bytes(&self, scope: Scope) -> usize {
        self.segments(self.len(), scope == Scope::Full).1
    }

    /// Copies the committed state (ordered after the stream's earlier work; waits for the copies).
    pub fn snapshot(&self, stream: &Arc<Stream>, place: Place, scope: Scope) -> Result<KvSnapshot> {
        ensure!(self.state.block.is_none(), "KV: snapshot inside a block");
        let (segs, bytes) = self.segments(self.len(), scope == Scope::Full);
        let mut buf = match place {
            _ if bytes == 0 => SnapBuf::Empty,
            Place::Device => SnapBuf::Device(Alloc::new(stream).zeros::<u8>(&[bytes])?),
            Place::Host => SnapBuf::Host(
                PinnedHostBuffer::zeroed(stream.context(), bytes).map_err(|e| anyhow!("KV snapshot: pinned alloc: {e:?}"))?,
            ),
        };
        for s in &segs {
            // SAFETY: both ranges are inside live allocations, and the stream is drained below before either can go.
            match &mut buf {
                SnapBuf::Empty => Ok(()),
                SnapBuf::Device(d) => unsafe { memcpy_dtod_async::<u8>(dptr(d) + s.off as u64, s.dev, s.bytes, stream) },
                SnapBuf::Host(h) => unsafe { memcpy_dtoh_async(h.as_mut_ptr().add(s.off), s.dev, s.bytes, stream) },
            }
            .map_err(|e| anyhow!("KV snapshot copy: {e:?}"))?;
        }
        sync(stream)?;
        Ok(KvSnapshot { len: self.len(), serial: self.state.serial, scope, bytes, cfg: self.cfg.clone(), buf })
    }

    pub fn can_restore(&self, s: &KvSnapshot) -> bool {
        self.state.block.is_none()
            && s.cfg == self.cfg
            && (s.scope == Scope::Full || self.state.intact(s.serial, s.len))
    }

    /// Returns to the snapshot's state (waits for the copies).
    pub fn restore(&mut self, stream: &Arc<Stream>, s: &KvSnapshot) -> Result<()> {
        ensure!(self.state.block.is_none(), "KV: restore inside a block");
        ensure!(s.cfg == self.cfg, "KV: the snapshot belongs to another configuration");
        let intact = self.state.intact(s.serial, s.len);
        ensure!(intact || s.scope == Scope::Full, "KV: global rows below {} were overwritten since the snapshot", s.len);
        let (segs, _) = self.segments(s.len, !intact);
        for g in &segs {
            // SAFETY: as in `snapshot`.
            match &s.buf {
                SnapBuf::Empty => Ok(()),
                SnapBuf::Device(d) => unsafe { memcpy_dtod_async::<u8>(g.dev, dptr(d) + g.off as u64, g.bytes, stream) },
                SnapBuf::Host(h) => unsafe { memcpy_htod_async(g.dev, h.as_ptr().add(g.off), g.bytes, stream) },
            }
            .map_err(|e| anyhow!("KV restore copy: {e:?}"))?;
        }
        sync(stream)?;
        self.state.restored(s.len, !intact);
        Ok(())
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

    fn st(t_max: usize) -> KvState {
        KvState::new(&KvConfig::glimmer(1 << 16, t_max))
    }

    fn feed(s: &mut KvState, n: usize, t: usize) {
        let end = s.len() + n;
        while s.len() < end {
            let b = t.min(end - s.len());
            s.begin(b).unwrap();
            s.commit(b).unwrap();
        }
    }

    #[test]
    fn ring_follows_t_max() {
        for t in [1, 16, 512, 2048, 2049, 4096, 8192] {
            let c = KvConfig::glimmer(1 << 16, t);
            assert!(c.ring_rows() >= WINDOW - 1 + t && c.ring_rows() % KV_TILE == 0);
            let mut s = KvState::new(&c);
            feed(&mut s, 3 * t + 5, t);
            assert!(s.begin(t + 1).is_err());
        }
        assert_eq!(KvConfig::glimmer(1 << 16, 2048).ring_rows(), 4096);
    }

    #[test]
    fn undersized_ring_is_an_error() {
        let mut s = st(2048);
        s.ring = 2048;
        assert!(s.begin(1).is_ok());
        s.commit(1).unwrap();
        assert!(s.begin(2).is_err());
    }

    #[test]
    fn block_protocol() {
        let mut s = st(16);
        assert!(s.commit(0).is_err());
        assert_eq!(s.begin(16).unwrap(), 0);
        assert!(s.begin(1).is_err() && s.truncate(0).is_err());
        assert!(s.commit(17).is_err());
        s.commit(3).unwrap();
        assert_eq!(s.begin(4).unwrap(), 3);
        s.commit(0).unwrap();
        assert_eq!(s.len(), 3);
    }

    /// A model of the ring's contents: truncation is allowed exactly when every needed row holds its position.
    #[test]
    fn truncate_matches_a_simulated_ring() {
        let mut s = st(100);
        let mut rows = vec![usize::MAX; s.ring];
        let mut x = 7usize;
        for step in 0..3000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = x >> 33;
            if step % 13 == 12 {
                let n = s.len() - (r % (s.len() + 1)).min(2500);
                let holds = (s.need(n)..n).all(|p| rows[p % s.ring] == p);
                assert!(!s.can_truncate(n) || holds, "cut to {n}");
                // Conservative by at most the rows of one aborted block.
                if holds && !s.can_truncate(n) {
                    assert!(s.lo > s.need(n));
                }
                if s.can_truncate(n) {
                    s.truncate(n).unwrap();
                }
            } else {
                let t = 1 + r % 100;
                if s.len() + t > s.max_seq {
                    s.reset();
                }
                let p0 = s.begin(t).unwrap();
                for p in p0..p0 + t {
                    rows[p % s.ring] = p;
                }
                assert!((s.need(p0)..p0 + t).all(|p| rows[p % s.ring] == p));
                s.commit((r >> 8) % (t + 1)).unwrap();
            }
        }
    }

    #[test]
    fn snapshots_see_global_overwrites() {
        let mut s = st(2048);
        feed(&mut s, 5000, 2048);
        let snap = (s.serial, s.len());
        feed(&mut s, 3000, 2048);
        assert!(s.intact(snap.0, snap.1));
        assert!(!s.can_truncate(5000), "the ring has moved on");
        s.restored(5000, false);
        assert!(s.intact(snap.0, snap.1));
        assert!(s.truncate(4000).is_err(), "the restore brought back [2953, 5000) only");
        s.restored(4000, false);
        assert!(s.intact(snap.0, snap.1), "nothing written yet");
        s.begin(1).unwrap();
        assert!(!s.intact(snap.0, snap.1));
        assert!(s.intact(snap.0, 4000));
        s.commit(0).unwrap();
        s.reset();
        assert!(s.intact(snap.0, 4000));
        s.begin(1).unwrap();
        assert!(!s.intact(snap.0, 1));
    }

    /// Rows a parked copy does not have to copy again.
    #[test]
    fn intact_prefix_follows_rewrites() {
        let mut s = st(2048);
        feed(&mut s, 5000, 2048);
        let at = s.serial;
        assert_eq!(s.intact_prefix(at, 5000), 5000);
        feed(&mut s, 100, 16);
        assert_eq!(s.intact_prefix(at, 5000), 5000);
        s.truncate(4000).unwrap();
        assert_eq!(s.intact_prefix(at, 5000), 5000, "nothing written yet");
        feed(&mut s, 1, 1);
        assert_eq!(s.intact_prefix(at, 5000), 4000);
        feed(&mut s, 3000, 2048);
        assert_eq!(s.intact_prefix(at, 5000), 4000);
        s.reset();
        assert_eq!(s.intact_prefix(at, 5000), 4000);
        feed(&mut s, 1, 1);
        assert_eq!(s.intact_prefix(at, 5000), 0);
        s.loaded(700);
        assert_eq!((s.len(), s.intact_prefix(at, 5000)), (700, 0));
        assert_eq!(s.intact_prefix(s.serial, 700), 700);
        feed(&mut s, 1, 1);
        assert_eq!(s.intact_prefix(s.serial, 701), 701);
    }

    #[test]
    fn bytes() {
        let c = KvConfig::glimmer(1 << 20, 2048);
        assert_eq!(c.bytes_per_token(), 13 * 1024);
        let c = c.with_format("nvfp4").unwrap();
        assert_eq!(c.bytes_per_token(), 13 * 288);
        assert!(c.clone().with_format("int8").is_err());
        // 39 rings of 4096 KiB plus 13 x 288 B x 1M, dummies < 4 KiB.
        let want = 39 * 4096 * 1024 + 13 * 288 * (1 << 20);
        assert!(c.bytes() >= want && c.bytes() < want + 4096);
        // The exact own rows live in the engine's scratch, or (older path) in a buffer here.
        let own = KvConfig { expand: true, ..c.clone().with_format("nvfp4,own").unwrap() };
        assert!(own.expands() && own.bytes() == c.bytes());
        let old = KvConfig { expand: false, ..own.clone() };
        assert!(!old.expands() && old.bytes() == c.bytes() + 2047 * 1024);
    }
}
