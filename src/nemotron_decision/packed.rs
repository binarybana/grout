//! Packed (shared-state) reads and multi-read batches (PLAN P5, agent T).
//!
//! A [`PackedBatch`] concatenates one or more prepared reads into one
//! forward:
//! - ids and explicit per-token positions (question blocks restart at the
//!   state length, as upstream `packed_positions`);
//! - an attention [`MaskPlan`] (`fmha_masked.rs`): block-diagonal across
//!   reads, `MaskLayout` rules within a shared-state read;
//! - the readout rows of every question, as offsets into the concatenation.
//!
//! RoPE with explicit positions: the engine's YaRN tables (`cos`, `sin`
//! `[max_seq, 64]`, q-scale `[max_seq]`, f32) are indexed by position, so a
//! packed forward gathers the rows of its positions into per-forward tables
//! ([`gather_rows_f32`]) and runs the unchanged `qkv_rope_pack` on them.
//! The q-scale therefore uses each token's own (restarted) position id,
//! exactly as upstream (`get_llama_4_attn_scale(position_ids)`).

use anyhow::{Result, anyhow, ensure};
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;

use super::engine::{Engine, ForwardDump};
use super::fmha_masked::{DeviceMask, MaskPlan};
use super::prompt::PreparedRead;
use super::readout::{LmHead, ReadoutQuestion};
use super::rope;

#[cutile::module]
pub mod nemo_packed_kernels {
    use cutile::core::*;

    /// `out[t, :] = table[idx[t], :]` for W f32 columns. Grid: (T, 1, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn nemo_gather_rows_f32<const W: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        idx: &Tensor<i32, { [-1] }>,
        table: &Tensor<f32, { [-1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let it: Tile<i32, { [1] }> = idx.partition(const_shape![1]).load([t]);
        let i: i32 = tile_to_scalar(it.reshape(const_shape![]));
        let x: Tile<f32, { [1, W] }> = table.partition(const_shape![1, W]).load([i, 0i32]);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, W]) };
        op.store(x, [t, 0i32]);
    }
}

pub use nemo_packed_kernels::nemo_gather_rows_f32;

/// Gathers `out[t] = table[idx[t]]` (`table` `[N, w]`, `out` `[T, w]`,
/// `idx` `[T]` i32, all f32 rows of `w` = a power of two ≤ 256 columns).
pub fn gather_rows_f32(ctx: &ExecutionContext, out: &Tensor<f32>, idx: &Tensor<i32>, table: &Tensor<f32>) -> Result<()> {
    let t = idx.shape()[0] as usize;
    let w = table.shape()[1] as usize;
    ensure!(out.shape()[0] as usize >= t && out.shape()[1] as usize == w, "gather_rows_f32: out {:?}", out.shape());
    ensure!(w.is_power_of_two() && w <= 256, "gather_rows_f32: width {w}");
    if t == 0 {
        return Ok(());
    }
    unsafe {
        nemo_gather_rows_f32(out, idx, table)
            .generics(vec![w.to_string()])
            .grid((t as u32, 1, 1))
            .execute(ctx)
    }
    .map_err(|e| anyhow!("nemo_gather_rows_f32 failed: {e:?}"))?;
    Ok(())
}

/// Where one question's readout lives in a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchQuestion {
    /// Index of the read in the batch.
    pub read: usize,
    /// Question index within that read.
    pub question: usize,
    /// Row in the concatenated sequence.
    pub row: usize,
}

/// One forward over several prepared reads (one read = accuracy or packed).
#[derive(Clone, Debug)]
pub struct PackedBatch {
    pub ids: Vec<u32>,
    pub positions: Vec<i32>,
    /// Start offset of each read in the concatenation.
    pub offsets: Vec<usize>,
    pub questions: Vec<BatchQuestion>,
    /// Readout questions (rows in the concatenation), parallel to `questions`.
    pub readout: Vec<ReadoutQuestion>,
    pub plan: MaskPlan,
    /// Tokens of the longest read (decides auto FP8 attention, so a batch of short reads attends like each
    /// read alone).
    pub max_read_len: usize,
}

/// Read alignment of [`PackedBatch::aligned`]: the attention tile (`fmha_masked::TILE`, = the dense kernel's
/// BM = BN).
pub const BATCH_ALIGN: usize = super::fmha_masked::TILE;

impl PackedBatch {
    pub fn new(reads: &[&PreparedRead]) -> Result<Self> {
        Self::build(reads, 1)
    }

    /// As [`PackedBatch::new`], but every read starts at a multiple of `align` tokens: a gap after a read is
    /// filled with padding tokens that form groups of their own (no real token attends to them, they see only
    /// each other; their outputs are unused). With `align` = the attention tile ([`BATCH_ALIGN`]) each read meets
    /// the same key tiles, in the same order, as when it runs alone, so a multi-read batch gives the same logits
    /// as running its reads one at a time (bit-identical in native mode; see `TODO.md`), at the cost of < `align`
    /// padding tokens per read.
    pub fn aligned(reads: &[&PreparedRead], align: usize) -> Result<Self> {
        Self::build(reads, align.max(1))
    }

    fn build(reads: &[&PreparedRead], align: usize) -> Result<Self> {
        ensure!(!reads.is_empty(), "empty batch");
        let mut ids = Vec::new();
        let mut positions = Vec::new();
        let mut offsets = Vec::new();
        let mut questions = Vec::new();
        let mut readout = Vec::new();
        let mut lay = Vec::new();
        let mut max_read_len = 0;
        for (ri, r) in reads.iter().enumerate() {
            let gap = ids.len().next_multiple_of(align) - ids.len();
            if gap > 0 {
                // Padding: its own block (accuracy layout, positions 0..gap), id 0, never read out.
                ids.extend(std::iter::repeat_n(0u32, gap));
                positions.extend(0..gap as i32);
                lay.push((gap, None));
            }
            let n = r.ids.len();
            ensure!(n > 0 && r.positions.len() == n, "read {ri}: ids/positions length");
            max_read_len = max_read_len.max(n);
            ensure!(r.readout_rows.len() == r.questions.len(), "read {ri}: readout rows vs questions");
            if r.mask.is_none() {
                ensure!(
                    r.positions.iter().enumerate().all(|(i, &p)| p as usize == i),
                    "read {ri}: accuracy read with non-identity positions"
                );
            }
            offsets.push(ids.len());
            for (qi, row) in r.readout_rows.iter().enumerate() {
                ensure!(row.0 < n, "read {ri}: readout row out of range");
                questions.push(BatchQuestion { read: ri, question: qi, row: ids.len() + row.0 });
                let q = &r.questions[qi];
                readout.push(ReadoutQuestion { row: ids.len() + row.0, label_ids: q.label_ids.clone(), temperature: q.temperature });
            }
            // Positions index the rope tables as i32 (checked against max_seq
            // before the forward); reject values that would wrap.
            if let Some(&p) = r.positions.iter().find(|&&p| p > i32::MAX as u32) {
                anyhow::bail!("read {ri}: position {p} out of range");
            }
            ids.extend_from_slice(&r.ids);
            positions.extend(r.positions.iter().map(|&p| p as i32));
            lay.push((n, r.mask.as_ref()));
        }
        let plan = MaskPlan::batched(&lay)?;
        Ok(Self { ids, positions, offsets, questions, readout, plan, max_read_len })
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Largest position id (the RoPE tables must cover it).
    pub fn max_position(&self) -> usize {
        self.positions.iter().copied().max().unwrap_or(0) as usize
    }

    /// Readout rows in question order (batch order).
    pub fn readout_rows(&self) -> Vec<usize> {
        self.questions.iter().map(|q| q.row).collect()
    }
}

/// Row alignment of a packed forward's gathered rope tables (`T` rounded up;
/// the padding rows hold position 0's values and are never used). 128 = the
/// short-read capacity alignment of `plans/done/PLAN_NEMOTRON_DECISION_ZERO_WARMUP_GRAPHS.md`, so a
/// capacity view of the tables stays in bounds.
pub const TABLE_ALIGN: usize = 128;

/// Device state of one packed forward: per-token rope tables (gathered at the
/// batch's positions) and the block mask, passed to the engine's forward
/// for one call.
pub struct PackedForward {
    /// `[T_cap, 64]` (`T_cap` = `T` rounded up to [`TABLE_ALIGN`]).
    pub cos: Tensor<f32>,
    pub sin: Tensor<f32>,
    /// `[T_cap, 1]` (read by the engine as a flat `[T_cap]`).
    pub qs: Tensor<f32>,
    pub mask: DeviceMask,
    /// [`PackedBatch::max_read_len`].
    pub max_read_len: usize,
}

impl Engine {
    /// Uploads `b`'s positions and mask and gathers its rope tables.
    fn prepare_packed(&self, b: &PackedBatch) -> Result<PackedForward> {
        use cutile::api;
        use std::sync::Arc;
        ensure!(b.max_position() < self.cfg.max_seq, "position {} beyond the rope tables ({})", b.max_position(), self.cfg.max_seq);
        let s = &self.stream;
        let ctx = ExecutionContext::new(s.clone());
        // Tables of `TABLE_ALIGN`-multiple rows (padding rows gather position
        // 0, unused): the zero fill and gather kernels then see the same
        // shapes' divisibility for every batch length (one JIT variant).
        let t = b.len().next_multiple_of(TABLE_ALIGN);
        let mut positions = b.positions.clone();
        positions.resize(t, 0);
        let pos = api::copy_host_vec_to_device(&Arc::new(positions)).sync_on(s).map_err(|e| anyhow!("{e:?}"))?;
        let z = |w: usize| api::zeros::<f32>(&[t, w]).sync_on(s).map_err(|e| anyhow!("{e:?}"));
        let (cos, sin, qs) = (z(rope::HALF)?, z(rope::HALF)?, z(1)?);
        let n = self.cfg.max_seq;
        let tab = |x: &Tensor<f32>, w: usize| -> Result<Tensor<f32>> { Ok(unsafe { super::fmha_masked::view_as(x, &[n, w]) }) };
        gather_rows_f32(&ctx, &cos, &pos, &tab(&self.cos, rope::HALF)?)?;
        gather_rows_f32(&ctx, &sin, &pos, &tab(&self.sin, rope::HALF)?)?;
        gather_rows_f32(&ctx, &qs, &pos, &tab(&self.qs, 1)?)?;
        let mask = DeviceMask::upload(&ctx, &b.plan)?;
        s.synchronize().map_err(|e| anyhow!("sync failed: {e:?}"))?;
        Ok(PackedForward { cos, sin, qs, mask, max_read_len: b.max_read_len })
    }

    /// [`Engine::forward_cancellable`] over a packed batch: explicit
    /// positions and the block mask (state evaluated once per read).
    pub fn forward_packed(
        &mut self,
        b: &PackedBatch,
        dump_rows: Option<&[usize]>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Option<ForwardDump>> {
        let pf = self.prepare_packed(b)?;
        self.forward_with(&b.ids, dump_rows, cancel, Some(&pf))
    }

    /// Untempered option logits of every question of the batch (batch
    /// order, see [`PackedBatch::questions`]).
    pub fn run_packed(
        &mut self,
        b: &PackedBatch,
        final_norm_w: &[f32],
        head: &dyn LmHead,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<Vec<f32>>> {
        let pf = self.prepare_packed(b)?;
        let rows: Vec<usize> = b.readout.iter().map(|q| q.row).collect();
        self.forward_full(&b.ids, None, cancel, Some(&pf), Some(&rows))?;
        let s = super::readout::readout(self, &b.ids, &b.readout, final_norm_w, head)?;
        Ok(s.into_iter().map(|q| q.logits).collect())
    }

    /// Several independent reads (accuracy or shared-state, e.g. from different requests) in one block-diagonal
    /// forward: untempered option logits per read, per question (the shape [`Engine::run_prepared`] returns for
    /// each read). A single read goes through [`Engine::run_prepared`] unchanged (dense attention for an accuracy
    /// read), so a batch of one is bit-identical to an unbatched read.
    pub fn run_batch(
        &mut self,
        reads: &[&PreparedRead],
        final_norm_w: &[f32],
        head: &dyn LmHead,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        self.run_batch_aligned(reads, BATCH_ALIGN, final_norm_w, head, cancel)
    }

    /// [`Engine::run_batch`] with reads aligned to `align` tokens (1 = packed back to back; benchmarks).
    pub fn run_batch_aligned(
        &mut self,
        reads: &[&PreparedRead],
        align: usize,
        final_norm_w: &[f32],
        head: &dyn LmHead,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        if let [r] = reads {
            return Ok(vec![self.run_prepared(r, final_norm_w, head, cancel)?]);
        }
        // Attention precision is per forward (`--attn auto` picks FP8 by the longest read): reads on different
        // sides of the threshold run as separate forwards, so each read attends exactly as it would alone.
        let fp8: Vec<bool> = reads.iter().map(|r| self.cfg.attn.fp8_for(r.ids.len())).collect();
        if fp8.iter().any(|&f| f) && fp8.iter().any(|&f| !f) {
            let mut out: Vec<Vec<Vec<f32>>> = vec![Vec::new(); reads.len()];
            for side in [false, true] {
                let idx: Vec<usize> = (0..reads.len()).filter(|&i| fp8[i] == side).collect();
                let group: Vec<&PreparedRead> = idx.iter().map(|&i| reads[i]).collect();
                for (i, r) in idx.into_iter().zip(self.run_batch_aligned(&group, align, final_norm_w, head, cancel)?) {
                    out[i] = r;
                }
            }
            return Ok(out);
        }
        let b = PackedBatch::aligned(reads, align)?;
        let flat = self.run_packed(&b, final_norm_w, head, cancel)?;
        let mut out: Vec<Vec<Vec<f32>>> = reads.iter().map(|r| Vec::with_capacity(r.questions.len())).collect();
        for (q, l) in b.questions.iter().zip(flat) {
            debug_assert_eq!(out[q.read].len(), q.question);
            out[q.read].push(l);
        }
        Ok(out)
    }
}
