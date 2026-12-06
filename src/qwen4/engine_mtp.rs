//! Engine side of the MTP draft layer (`mtp.rs`, agent M1, Phase S): a child
//! module of `engine.rs` (it reads the engine's private buffers), so the
//! engine itself only gains a field, load options and three calls.
//!
//! MTP rows follow the trunk (REFERENCE "MTP KV population"): row j =
//! `(H_j, x_{j+1})` at position j. After a chunk at `pos0` of `t` tokens,
//! `H_{pos0..pos0+t}` sit in `b.x[cur]`; row `pos0 − 1` (if the MTP cache
//! stops there) pairs the previous chunk's last H (`pending`) with
//! `tokens[0]`; rows `pos0..pos0+t−1` pair H rows `0..t−1` with
//! `tokens[1..t]`; the chunk's last H becomes `pending` (its next token is
//! not known yet: [`Qwen4Engine::mtp_step`] supplies it, e.g. the sampled
//! token, and drafts from there).
//!
//! Graph decode (`graph_step`) does not run MTP rows: the cache goes stale
//! (`mtp_ready() == false`) until `reset`. The spec loop drives the MTP
//! through eager chunks / its own graphs.

use super::{Buffers, Qwen4Engine, Scratch, d2h, gib, h2d};
use crate::inkling::engine::RawGraph;
use crate::qwen4::config::RESID;
use crate::qwen4::qsa::QsaFormat;
use crate::qwen4::mtp::{self, Draft, IndexMode, Mtp, MtpExpertFmt, MtpIo, MtpWeights};
use crate::qwen4::weights::ModelWeights;
use crate::qwen4::{Alloc, D, dptr};
use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::{Stream, memcpy_dtod_async, memcpy_htod_async};
use cutile::tensor::Tensor;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Load options of [`Qwen4Engine::load_with`].
#[derive(Clone, Copy, Debug)]
pub struct LoadOpts {
    /// QSA K/V and pooled indexer-key formats (`--kv-dtype`,
    /// `--indexer-dtype`; `GROUT_QWEN4_KV`, `GROUT_QWEN4_INDEXER`). Default
    /// f16 / f16.
    pub qsa: QsaFormat,
    /// Load the MTP draft layer (`--mtp`; `GROUT_QWEN4_MTP=1`). Default off.
    pub mtp: bool,
    /// Its routed experts' format (`GROUT_QWEN4_MTP_EXPERTS=q8|nvfp4`).
    pub mtp_experts: MtpExpertFmt,
    /// Build the hot-vocabulary draft head and draft through it
    /// (`GROUT_QWEN4_MTP_HOT=1`). Default off.
    pub hot_vocab: bool,
    /// Prefix snapshots kept (`engine_snap.rs`; `GROUT_QWEN4_SNAPSHOTS`):
    /// 0 = off; else one ~64 MiB device staging buffer (fit check) and up
    /// to this many ~64 MiB pinned host slots. Default 0 (grout-server: 6).
    pub snapshots: usize,
    /// Image input: load the vision tower with activations for images of
    /// up to this many LM tokens (`--image` / server vision; 0 = off,
    /// `engine_vision.rs`).
    pub vision_tokens: usize,
}

impl LoadOpts {
    /// Every option from its environment variable (else the default).
    pub fn from_env() -> Result<Self> {
        let on = |k: &str| std::env::var(k).is_ok_and(|v| v == "1");
        Ok(Self {
            qsa: QsaFormat::resolve(None, None)?,
            mtp: on("GROUT_QWEN4_MTP"),
            mtp_experts: MtpExpertFmt::from_env(),
            hot_vocab: on("GROUT_QWEN4_MTP_HOT"),
            snapshots: super::engine_snap::snapshots_from_env(0),
            vision_tokens: 0,
        })
    }
}

/// Plain defaults, no environment: f16 / f16 QSA, no MTP (NVFP4 experts
/// if turned on), no hot vocabulary.
impl Default for LoadOpts {
    fn default() -> Self {
        Self { qsa: QsaFormat::default(), mtp: false, mtp_experts: MtpExpertFmt::Nvfp4, hot_vocab: false, snapshots: 0, vision_tokens: 0 }
    }
}

/// The engine's MTP runtime.
pub(super) struct MtpState {
    pub(super) mtp: Mtp,
    /// H of the last trunk row `[1, RESID]` f32 (its MTP row waits for the
    /// next token).
    pub(super) pending: D<f32>,
    /// The cache stopped following the trunk (graph decode, partial probe).
    pub(super) stale: bool,
}

/// Loads the MTP weights (before the fit check, so `free` excludes them).
pub(super) fn load_weights(model_dir: &Path, opts: &LoadOpts, stream: &Arc<Stream>) -> Result<Option<MtpWeights>> {
    if !opts.mtp {
        return Ok(None);
    }
    let t0 = Instant::now();
    let w = mtp::load(model_dir, opts.mtp_experts, stream)?;
    eprintln!(
        "qwen4: mtp: weights {:.2} GiB ({:?} experts {:.2} GiB) in {:.1}s",
        gib(w.bytes),
        w.fmt,
        gib(w.expert_bytes),
        t0.elapsed().as_secs_f64()
    );
    Ok(Some(w))
}

/// Device bytes of the MTP runtime at `max_seq` (fit check).
pub(super) fn state_bytes(opts: &LoadOpts, max_seq: usize) -> usize {
    if opts.mtp { Mtp::state_bytes(max_seq, opts.hot_vocab) + RESID * 4 } else { 0 }
}

pub(super) fn new_state(stream: &Arc<Stream>, w: Option<MtpWeights>, tw: &ModelWeights, max_seq: usize, hot: bool) -> Result<Option<MtpState>> {
    let Some(w) = w else { return Ok(None) };
    let mtp = Mtp::new(stream, w, &tw.lm_head, max_seq, hot)?;
    let pending = Alloc::new(stream).zeros(&[1, RESID])?;
    Ok(Some(MtpState { mtp, pending, stale: false }))
}

pub(super) fn io<'a>(b: &'a Buffers, sc: &'a Scratch, w: &'a ModelWeights) -> MtpIo<'a> {
    MtpIo {
        x: &b.x,
        m: &b.m,
        y: &b.y,
        inj: &b.inj,
        hc: &sc.hc,
        qsa: &sc.qsa,
        moe: &sc.moe,
        simt: &sc.simt,
        embed: &w.embed,
        lm_head: &w.lm_head,
    }
}

/// `[n]` i32 view of `ids` from element `off`.
///
/// SAFETY: `off + n` must lie inside `ids`; the view must not outlive it.
pub(super) unsafe fn ids_from(ids: &Tensor<i32>, off: usize, n: usize) -> D<i32> {
    Arc::new(unsafe { Tensor::borrow_raw_parts(dptr(ids) + (off * 4) as u64, ids.context().clone(), vec![n as i32], vec![1]) })
}

pub(super) fn dtod(stream: &Arc<Stream>, dst: u64, src: u64, bytes: usize) -> Result<()> {
    // SAFETY: callers pass ranges inside live device buffers; stream-ordered.
    unsafe { memcpy_dtod_async::<u8>(dst, src, bytes, stream) }.map_err(|e| anyhow!("mtp D2D copy failed: {e:?}"))
}

pub(super) const ROW: usize = RESID * 4;

impl Qwen4Engine {
    /// The MTP rows of a finished trunk chunk (`H` in `b.x[cur]`, ids in
    /// `b.ids`), before the chunk's sync. Called by `forward_chunk`.
    pub(super) fn mtp_after_chunk(&mut self, ctx: &ExecutionContext, cur: usize, pos0: usize, t: usize) -> Result<()> {
        let Self { mtp, b, sc, w, stream, .. } = self;
        let Some(st) = mtp.as_mut() else { return Ok(()) };
        if st.stale {
            return Ok(());
        }
        let len = st.mtp.len;
        let (h, n, off, r0) = if pos0 > 0 && len + 1 == pos0 {
            // pending + H rows 0..t-1 → b.x[cur ^ 1] rows 0..t.
            dtod(stream, dptr(&b.x[cur ^ 1]), dptr(&st.pending), ROW)?;
            if t > 1 {
                dtod(stream, dptr(&b.x[cur ^ 1]) + ROW as u64, dptr(&b.x[cur]), (t - 1) * ROW)?;
            }
            (cur ^ 1, t, 0, pos0 - 1)
        } else if len == pos0 {
            (cur, t - 1, 1, pos0)
        } else {
            st.stale = true;
            return Ok(());
        };
        dtod(stream, dptr(&st.pending), dptr(&b.x[cur]) + ((t - 1) * ROW) as u64, ROW)?;
        if n > 0 {
            st.mtp.set_rows(stream, r0, n)?;
            // SAFETY: `off + n <= t <= t_max` ids.
            let ids = unsafe { ids_from(&b.ids, off, n) };
            st.mtp.extend(ctx, &io(b, sc, w), h, &ids, r0, n)?;
        }
        Ok(())
    }

    /// Marks the MTP cache stale (the trunk moved on without it).
    pub(super) fn mtp_stale(&mut self) {
        if let Some(st) = self.mtp.as_mut() {
            st.stale = true;
        }
    }

    pub(super) fn mtp_reset(&mut self) {
        if let Some(st) = self.mtp.as_mut() {
            st.mtp.reset();
            st.stale = false;
        }
    }

    pub fn mtp_enabled(&self) -> bool {
        self.mtp.is_some()
    }

    /// The MTP cache follows the trunk and the last trunk row's MTP row is
    /// pending ([`Self::mtp_step`] can run).
    pub fn mtp_ready(&self) -> bool {
        self.mtp.as_ref().is_some_and(|st| !st.stale && !self.history.is_empty() && st.mtp.len + 1 == self.history.len())
    }

    /// The MTP layer itself (spec loop: lower-level access).
    pub fn mtp(&mut self) -> Option<&mut Mtp> {
        self.mtp.as_mut().map(|st| &mut st.mtp)
    }

    /// Draft through the hot-vocabulary head (if built) or the full head.
    pub fn mtp_set_hot(&mut self, on: bool) {
        if let Some(st) = self.mtp.as_mut() {
            st.mtp.set_hot(on);
        }
    }

    /// The pending MTP row `(H_{pos−1}, next)` at position `pos − 1` (`next`
    /// = the token that follows the fed history, e.g. the sampled one):
    /// writes its K/V and returns draft step 1. Later chunks starting with
    /// `next` skip this row.
    pub fn mtp_step(&mut self, next: u32) -> Result<Draft> {
        ensure!(self.mtp_ready(), "mtp: cache not in step with the trunk (graph decode, probe, or nothing fed)");
        self.leave_graph_mode()?;
        let r0 = self.history.len() - 1;
        self.host.ids.as_mut_slice()[0] = next as i32;
        let ctx = ExecutionContext::new(self.stream.clone());
        let ran = (|| -> Result<()> {
            let Self { mtp, b, sc, w, stream, host, .. } = self;
            let st = mtp.as_mut().context("no mtp")?;
            // SAFETY: pinned source; synced below before it is rewritten.
            unsafe { memcpy_htod_async(dptr(&b.ids), host.ids.as_ptr(), 1, stream) }.map_err(|e| anyhow!("ids H2D failed: {e:?}"))?;
            dtod(stream, dptr(&b.x[0]), dptr(&st.pending), ROW)?;
            st.mtp.set_rows(stream, r0, 1)?;
            st.mtp.extend(&ctx, &io(b, sc, w), 0, &b.ids, r0, 1)?;
            Ok(())
        })();
        let synced = self.sync();
        drop(ctx);
        ran?;
        synced?;
        // The trunk has not seen `next`: device step params / ids are ours now.
        self.gs.dev_pos = None;
        self.gs.spec_g0 = None;
        Ok(self.mtp.as_ref().context("no mtp")?.mtp.host_drafts(1)[0])
    }

    /// Chained draft steps 2..=k after the last MTP row (`mtp_step` or a
    /// chunk); returns steps 1..=k (step 1 from that row). Eager, syncs.
    pub fn mtp_draft(&mut self, k: usize, mode: IndexMode) -> Result<Vec<Draft>> {
        self.leave_graph_mode()?;
        let ctx = ExecutionContext::new(self.stream.clone());
        let ran = {
            let Self { mtp, b, sc, w, .. } = self;
            let st = mtp.as_mut().context("no mtp")?;
            ensure!(!st.stale, "mtp: cache is stale");
            st.mtp.draft(&ctx, &io(b, sc, w), k, mode)
        };
        let synced = self.sync();
        drop(ctx);
        ran?;
        synced?;
        Ok(self.mtp.as_ref().context("no mtp")?.mtp.host_drafts(k))
    }

    /// Full-vocabulary logits of the last draft head (full head only).
    pub fn mtp_logits(&mut self) -> Result<Vec<f32>> {
        let st = self.mtp.as_ref().context("no mtp")?;
        ensure!(!st.mtp.hot_on(), "mtp_logits: the hot head is on");
        self.sync()?;
        d2h(&self.stream, &st.mtp.logits, crate::qwen4::config::VOCAB)
    }

    /// Test / gate harness: the MTP layer over host rows `h` (`n · RESID`
    /// f32) with next tokens `next` at positions `mtp.len..+n` (independent
    /// of the trunk; `mtp_reset` first). Returns the rows' `H'` when
    /// `want_x`.
    pub fn mtp_extend_host(&mut self, h: &[f32], next: &[u32], want_x: bool) -> Result<Option<Vec<f32>>> {
        let n = next.len();
        ensure!(n >= 1 && n <= self.t_max && h.len() == n * RESID, "mtp_extend_host: {n} rows");
        self.leave_graph_mode()?;
        for (d, &s) in self.host.ids.as_mut_slice().iter_mut().zip(next) {
            *d = s as i32;
        }
        let ctx = ExecutionContext::new(self.stream.clone());
        let ran = (|| -> Result<Option<Vec<f32>>> {
            let Self { mtp, b, sc, w, stream, host, .. } = self;
            let st = mtp.as_mut().context("no mtp")?;
            h2d(stream, &b.x[0], h, n * RESID)?;
            // SAFETY: pinned source; synced below.
            unsafe { memcpy_htod_async(dptr(&b.ids), host.ids.as_ptr(), n, stream) }.map_err(|e| anyhow!("ids H2D failed: {e:?}"))?;
            let r0 = st.mtp.len;
            st.mtp.set_rows(stream, r0, n)?;
            let cur = st.mtp.extend(&ctx, &io(b, sc, w), 0, &b.ids, r0, n)?;
            want_x.then(|| d2h(stream, &b.x[cur], n * RESID)).transpose()
        })();
        let synced = self.sync();
        drop(ctx);
        self.gs.dev_pos = None;
        self.gs.spec_g0 = None;
        let out = ran?;
        synced?;
        Ok(out)
    }

    /// `H'` of the last extend row (`hs` row 0) and of draft steps 2..=k
    /// (rows 1..k): `[k, RESID]`.
    pub fn mtp_hidden(&mut self, k: usize) -> Result<Vec<f32>> {
        self.sync()?;
        let st = self.mtp.as_ref().context("no mtp")?;
        d2h(&self.stream, &st.mtp.hs, k * RESID)
    }

    /// Draft-round timing: (eager, graph) ms per round of `mtp_step` work
    /// (one extend row from `pending`) + `draft(k)`, averaged over `iters`
    /// replays at the current position. Host state is restored after every
    /// round, so the cache is unchanged.
    pub fn mtp_bench(&mut self, k: usize, mode: IndexMode, iters: usize) -> Result<(f64, f64)> {
        ensure!(self.mtp_ready(), "mtp_bench: run a prefill with the MTP on first");
        self.leave_graph_mode()?;
        let r0 = self.history.len() - 1;
        let (len, clen, ccur) = {
            let st = self.mtp.as_ref().context("no mtp")?;
            (st.mtp.len, st.mtp.cache.len, st.mtp.cache.cur)
        };
        let restore = |e: &mut Self| {
            if let Some(st) = e.mtp.as_mut() {
                (st.mtp.len, st.mtp.cache.len, st.mtp.cache.cur) = (len, clen, ccur);
            }
        };
        let token = self.history[r0];
        self.host.ids.as_mut_slice()[0] = token as i32;
        {
            let Self { mtp, b, stream, host, .. } = self;
            let st = mtp.as_mut().context("no mtp")?;
            // SAFETY: pinned source; synced below.
            unsafe { memcpy_htod_async(dptr(&b.ids), host.ids.as_ptr(), 1, stream) }.map_err(|e| anyhow!("ids H2D failed: {e:?}"))?;
            st.mtp.set_rows(stream, r0, 1)?;
        }
        let round = |e: &mut Self, ctx: &ExecutionContext| -> Result<()> {
            let Self { mtp, b, sc, w, stream, .. } = e;
            let st = mtp.as_mut().context("no mtp")?;
            dtod(stream, dptr(&b.x[0]), dptr(&st.pending), ROW)?;
            st.mtp.extend(ctx, &io(b, sc, w), 0, &b.ids, r0, 1)?;
            st.mtp.draft(ctx, &io(b, sc, w), k, mode)
        };
        // Eager (warm once).
        let mut eager = 0.0;
        for i in 0..=iters {
            let ctx = ExecutionContext::new(self.stream.clone());
            let t0 = Instant::now();
            let r = round(self, &ctx);
            restore(self);
            let s = self.sync();
            drop(ctx);
            r?;
            s?;
            if i > 0 {
                eager += t0.elapsed().as_secs_f64();
            }
        }
        let stream = self.stream.clone();
        let g = RawGraph::capture(&stream, |ctx| round(self, ctx));
        restore(self);
        let g = g?;
        // SAFETY: the graph uses engine buffers only; the engine outlives it.
        unsafe { g.launch(&stream)? };
        self.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            unsafe { g.launch(&stream)? };
        }
        self.sync()?;
        let graph = t0.elapsed().as_secs_f64();
        Ok((eager * 1e3 / iters as f64, graph * 1e3 / iters as f64))
    }
}
