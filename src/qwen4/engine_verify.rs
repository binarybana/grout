//! Verify blocks (Phase S, agent M2): the head over every row of a chunk and a
//! graph-captured timing harness for whole verify steps. A child module of
//! `engine.rs` (it reads the engine's private buffers), like `engine_mtp.rs`;
//! the spec loop (lead) owns the commit / rollback logic.
//!
//! - [`Qwen4Engine::head_rows`]: final mixer + lm_head on rows `0..t` of the
//!   chunk's X into a `[>= t, ldo]` f32 logits buffer (the verify head;
//!   `head_last` does the last row only).
//! - [`Qwen4Engine::bench_verify`]: captures embed + 40 layers + `head_rows`
//!   (+ the device sampler at `t == 1`, i.e. a plain step) for `t` tokens at
//!   `pos()` into a CUDA graph, replays it, and restores every host-side
//!   state (QSA `len`, ping-pong parities), so nothing is committed.

use super::{Qwen4Engine, embed_rows};
use crate::inkling::engine::RawGraph;
use crate::qwen4::config::{LAYERS, VOCAB};
use crate::qwen4::sample::VOCAB_PAD;
use crate::qwen4::sample_rows::RowsSampler;
use crate::qwen4::hc::hc_pre;
use crate::qwen4::{Alloc, D, dense, dptr, simt, simt_verify};
use anyhow::{Result, ensure};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::tensor::Tensor;
use std::sync::Arc;
use std::time::Instant;

/// Persistent verify-block buffers: `[16, VOCAB_PAD]` f32 logits and the row
/// sampler. Never allocated per call: cuda-async frees a dropped
/// stream-ordered allocation on a worker thread (`completion::defer` →
/// `cuMemFreeAsync` on its stream), and when that lands while the engine
/// stream is being captured (the decode graphs right after a verify block)
/// the free fails ("does not refer to an active allocation") and the error
/// surfaces as "invalid argument" from a random later launch (2026-12-06).
pub struct VerifyBufs {
    pub logits: D<f32>,
    pub rows: RowsSampler,
}

impl VerifyBufs {
    /// `logits` as `[16, ldo]` (`ldo` = `VOCAB_PAD`, or `VOCAB` for the tile
    /// lm_head): a borrowed view, so dropping it frees nothing.
    pub fn logits_view(&self, ldo: usize) -> D<f32> {
        // SAFETY: 16 * ldo <= 16 * VOCAB_PAD values of `logits`, which the
        // engine keeps for its lifetime; views are dropped before it.
        Arc::new(unsafe {
            Tensor::borrow_raw_parts(dptr(&self.logits), self.logits.context().clone(), vec![16, ldo as i32], vec![ldo as i32, 1])
        })
    }
}

/// Timing of one verify block (`Qwen4Engine::bench_verify`).
#[derive(Clone, Copy, Debug)]
pub struct VerifyTiming {
    /// Rows in the block.
    pub t: usize,
    /// Mean wall time per graph replay (back-to-back replays, one sync).
    pub ms: f64,
    /// Kernel / memset nodes per replay.
    pub nodes: usize,
}

impl Qwen4Engine {
    /// The verify buffers (created on first use, outside any capture).
    pub fn verify_bufs(&mut self) -> Result<&VerifyBufs> {
        if self.verify_bufs.is_none() {
            let logits = Alloc::new(&self.stream).zeros(&[16, VOCAB_PAD])?;
            let rows = RowsSampler::new(&self.stream)?;
            self.sync()?;
            self.verify_bufs = Some(VerifyBufs { logits, rows });
        }
        Ok(self.verify_bufs.as_ref().unwrap())
    }

    /// Final mixer + lm_head on rows `0..t` of `b.x[cur]` into `logits`
    /// (`[>= t, ldo]` f32 with `ldo >= VOCAB`; for `1 < t <= 16` rows up
    /// to 16 may receive junk on the tile fallback, so give it 16 rows).
    /// Graph-capturable.
    pub fn head_rows(&self, ctx: &ExecutionContext, cur: usize, t: usize, logits: &Tensor<f32>) -> Result<()> {
        let (w, b, sc) = (&self.w, &self.b, &self.sc);
        let ls = logits.shape();
        ensure!(ls.len() == 2 && ls[0] as usize >= t && ls[1] as usize >= VOCAB, "head_rows: logits {ls:?} for t = {t}");
        let ldo = ls[1] as usize;
        if t == 1 && simt::flags().hc {
            simt::hc_mix(ctx, &w.final_hc, dptr(&b.x[cur]), &sc.hc, &sc.simt, &b.m, None)?;
        } else if simt_verify::mode().hc && simt_verify::hc_rows_fit(&sc.hc, t) {
            simt_verify::hc_mix_rows(ctx, &w.final_hc, &b.x[cur], t, &sc.hc, &b.m, None)?;
        } else {
            hc_pre(ctx, &w.final_hc, &b.x[cur], t, &sc.hc, &b.m, None)?;
        }
        if (t > 1 || ldo != w.lm_head.rows) && simt_verify::mode().q8 {
            return simt_verify::lm_head_rows(ctx, &w.lm_head, &b.m, t, logits, ldo);
        }
        ensure!(ldo == w.lm_head.rows, "head_rows: logits row stride {ldo} (VOCAB expected off the verify kernels)");
        dense::linear_q8(ctx, &w.lm_head, &b.m, t, logits)
    }

    /// Bench / spec-lead tool: one verify block of `tokens` at `pos()`
    /// (forward + [`Self::head_rows`] into a private `[16, VOCAB_PAD]`
    /// buffer + the multi-row device sampler; at `t == 1` the plain head and
    /// sampler, i.e. a plain decode step),
    /// captured into a CUDA graph and replayed `reps` times. Host-side state
    /// (QSA lengths, ping-pong parities) is restored and nothing is
    /// committed, but the device caches past `pos()` hold junk afterwards
    /// (rows a later chunk overwrites).
    pub fn bench_verify(&mut self, tokens: &[u32], reps: usize) -> Result<VerifyTiming> {
        self.verify_bufs()?;
        let vb = self.verify_bufs.take().expect("verify buffers");
        let r = self.bench_verify_with(tokens, reps, &vb);
        self.verify_bufs = Some(vb);
        r
    }

    fn bench_verify_with(&mut self, tokens: &[u32], reps: usize, vb: &VerifyBufs) -> Result<VerifyTiming> {
        let t = tokens.len();
        ensure!(t >= 1 && t <= self.t_max.min(16), "bench_verify: {t} rows");
        ensure!(self.pos() + t <= self.max_seq, "bench_verify: past max_seq");
        self.leave_graph_mode()?;
        let pos = self.pos();
        // With the verify kernels: `[16, VOCAB_PAD]` logits and the
        // multi-row device sampler (the whole verify step); without them the
        // tile lm_head needs `ldo == VOCAB` and there is no row sampler.
        let ldo = if simt_verify::mode().q8 { VOCAB_PAD } else { VOCAB };
        let logits = vb.logits_view(ldo);
        let rs = (t > 1 && ldo == VOCAB_PAD).then_some(&vb.rows);
        self.upload_inputs(tokens)?;
        self.step.set_chunk(&self.stream, pos, t)?;
        let saved = self.set_parity(self.parity());
        let stream = self.stream.clone();
        let restore = |this: &mut Self, saved: &(Vec<usize>, Vec<(usize, usize)>, usize)| {
            let (gc, qc, pc) = saved;
            this.gdn.iter_mut().zip(gc).for_each(|(s, &c)| s.cur = c);
            this.qsa.iter_mut().zip(qc).for_each(|(s, &(c, l))| (s.cur, s.len) = (c, l));
            this.ple.cur = *pc;
        };
        let record = |this: &mut Self, ctx: &ExecutionContext| -> Result<()> {
            embed_rows(ctx, &this.w.embed, &this.b.ids, t, &this.b.x[0])?;
            let cur = this.run_layers(ctx, pos, t, 0..LAYERS, 0, None)?;
            if t == 1 {
                // Exactly a plain decode step's head + sampler.
                this.head_last(ctx, cur, 1)?;
                this.sampler.launch(ctx, &this.b.logits_pad, &this.step.dev, &this.b.ids)?;
            } else {
                this.head_rows(ctx, cur, t, &logits)?;
                if let Some(rs) = &rs {
                    rs.launch(ctx, &logits, t, &this.sampler.pres, &this.b.ids, &this.step.dev)?;
                }
            }
            Ok(())
        };
        // Eager once (JIT, module loads), then capture.
        {
            let ctx = ExecutionContext::new(stream.clone());
            let r = record(self, &ctx);
            self.sync()?;
            drop(ctx);
            restore(self, &saved);
            r?;
        }
        let g = RawGraph::capture(&stream, |ctx| record(self, ctx));
        restore(self, &saved);
        let g = g?;
        // SAFETY: every buffer the graph uses is the engine's or `logits`,
        // alive until the sync below.
        unsafe { g.launch(&stream)? };
        self.sync()?;
        let t0 = Instant::now();
        for _ in 0..reps {
            unsafe { g.launch(&stream)? };
        }
        self.sync()?;
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps.max(1) as f64;
        // The sampler's token went to `ids[0]`: the caller's next chunk
        // uploads its own ids.
        Ok(VerifyTiming { t, ms, nodes: g.node_count() })
    }

    /// The logits of a verify block's rows after [`Self::bench_verify`]-style
    /// use are not kept; tests that need them call [`Self::verify_logits`].
    /// Runs one eager verify block of `tokens` at `pos()` (no commit, no
    /// graph) and returns `t * VOCAB` logits (row-major).
    pub fn verify_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.verify_bufs()?;
        let logits = self.verify_bufs.as_ref().expect("verify buffers").logits_view(VOCAB);
        let t = tokens.len();
        ensure!(t >= 1 && t <= self.t_max.min(16), "verify_logits: {t} rows");
        self.leave_graph_mode()?;
        let pos = self.pos();
        self.upload_inputs(tokens)?;
        self.step.set_chunk(&self.stream, pos, t)?;
        let saved = self.set_parity(self.parity());
        let ctx = ExecutionContext::new(self.stream.clone());
        let r = (|| -> Result<()> {
            embed_rows(&ctx, &self.w.embed, &self.b.ids, t, &self.b.x[0])?;
            let cur = self.run_layers(&ctx, pos, t, 0..LAYERS, 0, None)?;
            self.head_rows(&ctx, cur, t, &logits)
        })();
        let synced = self.sync();
        drop(ctx);
        let (gc, qc, pc) = saved;
        self.gdn.iter_mut().zip(gc).for_each(|(s, c)| s.cur = c);
        self.qsa.iter_mut().zip(qc).for_each(|(s, (c, l))| (s.cur, s.len) = (c, l));
        self.ple.cur = pc;
        r?;
        synced?;
        super::d2h(&self.stream, &logits, t * VOCAB)
    }
}
