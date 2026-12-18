//! Block-mask non-causal attention for shared-state (packed) reads and
//! block-diagonal multi-read batches (PLAN P5, agent T).
//!
//! The mask is described per token by a `(group, segment)` pair:
//! - `group` separates independent reads in one launch (block-diagonal);
//! - `segment` 0 is a read's shared state, 1.. its question blocks;
//! - a query row may carry the "sees its whole group" flag
//!   (`state_sees_all_questions` state rows).
//!
//! `allowed(i, j) = g(i) == g(j) && (s(j) == 0 || s(i) == s(j) || all(i))`.
//! An accuracy read is one group with a single segment 0 (dense
//! bidirectional); `state_sees_no_questions` / `state_sees_all_questions`
//! follow `prompt::MaskLayout::allowed` exactly.
//!
//! The host classifies every (64-row q tile, 64-key k tile) pair as empty,
//! full or partial and run-length encodes the visible k tiles of each q tile
//! ([`MaskPlan`]). The kernel walks only those runs: empty tiles are never
//! loaded, full tiles run the plain non-causal inner loop (no mask math), and
//! only partial tiles build the element mask from the per-token metadata.
//! Key padding (`kv_len % 64 != 0`) is folded into the same metadata (pad
//! keys belong to no group), so there is no separate EVEN_K variant.

use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext, value};
use cutile::tensor::{IntoPartition, Reshape, Tensor};
use cutile::tile_kernel::{CompileOptions, TileKernel};

use super::prompt::MaskLayout;

/// Query-tile rows and key-tile columns (BM = BN; tiles are classified on
/// this grid).
pub const TILE: usize = 64;
/// K/V load pipeline depth (as the dense engine path).
pub const LAT: usize = 2;
/// `segment` value of a query row that sees its whole group.
pub const SEES_GROUP: i32 = -2;
/// `group` of padding keys / rows (matches nothing).
const PAD_KEY_GROUP: i32 = -1;
const PAD_ROW_GROUP: i32 = -3;

#[cutile::module]
pub mod nemo_fmha_masked_kernels {
    use cutile::core::*;

    /// Block-masked non-causal GQA attention. One CTA = BM query rows of one
    /// q head (mapped output partition `[BM, 1, D]` over (q_tiles, q_heads)).
    /// One flat loop over the q tile's (at most two) k-tile ranges; the
    /// element mask is built only for tiles in the descriptor's masked range /
    /// points. `desc` is `DESC` (16) ints per q tile (see `MaskPlan::desc`);
    /// `meta` (i32 `[4, T_pad]`) rows: q group, q segment, k group, k segment.
    #[cutile::entry(print_ir=false,
                       unchecked_accesses=false,
                       optimization_hints = (
                         sm_100 = (occupancy=2, max_divisibility=16,),
                         sm_120 = (occupancy=2, max_divisibility=16,),
                       ))]
    fn fmha_block_masked_desc<
        const BM: i32,
        const BN: i32,
        const D: i32,
        const LATENCY: i32,
        const MAP_SHAPE: [i32; 3],
    >(
        mut out: MappedPartitionMut<f16, { [BM, 1, D] }, MAP_SHAPE>,
        q: &Tensor<f16, { [-1, -1, D] }>,
        k: &Tensor<f16, { [-1, -1, D] }>,
        v: &Tensor<f16, { [-1, -1, D] }>,
        desc: &Tensor<i32, { [-1] }>,
        meta: &Tensor<i32, { [-1, -1] }>,
        qk_scale: f32,
        query_group_size: i32,
    ) {
        let two: Tile<f32, { [] }> = constant(2.0f32, const_shape![]);
        let log2: f32 = tile_to_scalar(log(two));
        let qk_scale_log2: f32 = qk_scale / log2;
        let qk_scale_tile: Tile<f32, { [BM, BN] }> = qk_scale_log2.broadcast(const_shape![BM, BN]);
        let qk_scale_col: Tile<f32, { [BM, 1] }> = qk_scale_log2.broadcast(const_shape![BM, 1]);
        let mask_false: Tile<f32, { [BM, BN] }> =
            constant(0.0f32, const_shape![BM, BN]) - constant(1.0e30f32, const_shape![BM, BN]);
        let mask_true: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        let zero_k: Tile<i32, { [BM, BN] }> = constant(0i32, const_shape![BM, BN]);
        let all_k: Tile<i32, { [BM, BN] }> = constant(-2i32, const_shape![BM, BN]);
        // Running-max floor: finite and strictly above every masked score
        // (`-1e30 * qk_scale_log2`, see `launch_fmha_block_masked`), far
        // below any real one. A row whose visited tiles so far are all
        // masked then gets `p = exp2(masked - floor) = 0` (it accumulates
        // nothing), and a row with no allowed key at all ends with `l = 0`,
        // `acc = 0` -> output 0. (With a -1e30 floor the masked scores became
        // the running max, `p = 1`, and the tile's V summed into `acc` until
        // the row's first allowed key rescaled it by `alpha = 0`.)
        let m_floor: Tile<f32, { [BM, 1] }> = constant(1.0e20f32, const_shape![BM, 1]);

        let q_part: Partition<f16, { [BM, 1, D] }> = q.partition(const_shape![BM, 1, D]);
        let k_part = k.partition(const_shape![1, BN, D]);
        let v_part = v.partition(const_shape![1, BN, D]);
        let d_part = desc.partition(const_shape![1]);
        let mq_part = meta.partition(const_shape![1, BM]);
        let mk_part = meta.partition(const_shape![1, BN]);
        let transpose: Array<{ [1, 0] }> = Array::<{ [1, 0] }> {
            dims: &[1i32, 0i32],
        };

        for index in out.iter_indices() {
            let [q_m_idx, q_head_idx, _d0] = index.coords();
            let kv_head_idx = q_head_idx / query_group_size;
            let base: i32 = q_m_idx * 16i32;
            let t0: Tile<i32, { [1] }> = d_part.load([base]);
            let t1: Tile<i32, { [1] }> = d_part.load([base + 1i32]);
            let t2: Tile<i32, { [1] }> = d_part.load([base + 2i32]);
            let t3: Tile<i32, { [1] }> = d_part.load([base + 3i32]);
            let t4: Tile<i32, { [1] }> = d_part.load([base + 4i32]);
            let t5: Tile<i32, { [1] }> = d_part.load([base + 5i32]);
            let t6: Tile<i32, { [1] }> = d_part.load([base + 6i32]);
            let t7: Tile<i32, { [1] }> = d_part.load([base + 7i32]);
            let t8: Tile<i32, { [1] }> = d_part.load([base + 8i32]);
            let a0: i32 = tile_to_scalar(t0.reshape(const_shape![]));
            let a1: i32 = tile_to_scalar(t1.reshape(const_shape![]));
            let b0: i32 = tile_to_scalar(t2.reshape(const_shape![]));
            let b1: i32 = tile_to_scalar(t3.reshape(const_shape![]));
            let pr0: i32 = tile_to_scalar(t4.reshape(const_shape![]));
            let pr1: i32 = tile_to_scalar(t5.reshape(const_shape![]));
            let p0: i32 = tile_to_scalar(t6.reshape(const_shape![]));
            let p1: i32 = tile_to_scalar(t7.reshape(const_shape![]));
            let p2: i32 = tile_to_scalar(t8.reshape(const_shape![]));
            let na: i32 = a1 - a0;
            let n: i32 = na + b1 - b0;
            let jump: i32 = b0 - a1;

            let mut m_i: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]) - m_floor;
            let mut l_i: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]);
            let mut acc: Tile<f32, { [BM, D] }> = constant(0.0f32, const_shape![BM, D]);

            let tq_raw: Tile<f16, { [BM, 1, D] }> = q_part.load([q_m_idx, q_head_idx, 0i32]);
            let tq: Tile<f16, { [BM, D] }> = tq_raw.reshape(const_shape![BM, D]);

            for it in 0i32..n {
                let in_b: i32 = min(max(it - na + 1i32, 0i32), 1i32);
                let j: i32 = a0 + it + jump * in_b;
                let k_tile: Tile<f16, { [1, BN, D] }> =
                    k_part.load_pipelined::<LATENCY>([kv_head_idx, j, 0i32]);
                let k_tile: Tile<f16, { [BN, D] }> = k_tile.reshape(const_shape![BN, D]);
                let k_trans: Tile<f16, { [D, BN] }> = permute(k_tile, transpose);
                let mut qk: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
                qk = mma(tq, k_trans, qk);

                let in_r: i32 = min(max(j - pr0 + 1i32, 0i32), 1i32) * min(max(pr1 - j, 0i32), 1i32);
                let dist: i32 = min(min(max(j - p0, p0 - j), max(j - p1, p1 - j)), max(j - p2, p2 - j));
                let masked: i32 = in_r + 1i32 - min(dist, 1i32);
                if masked > 0i32 {
                    // Query-row metadata: reloaded per masked tile (L1 hits);
                    // hoisting the two loads out of the loop measured ~1.5%
                    // slower (review 2.4).
                    let qg_row: Tile<i32, { [1, BM] }> = mq_part.load([0i32, q_m_idx]);
                    let qs_row: Tile<i32, { [1, BM] }> = mq_part.load([1i32, q_m_idx]);
                    let qg: Tile<i32, { [BM, BN] }> =
                        qg_row.reshape(const_shape![BM, 1]).broadcast(const_shape![BM, BN]);
                    let qs: Tile<i32, { [BM, BN] }> =
                        qs_row.reshape(const_shape![BM, 1]).broadcast(const_shape![BM, BN]);
                    let q_all: Tile<bool, { [BM, BN] }> = eq_tile(qs, all_k);
                    let kg: Tile<i32, { [1, BN] }> = mk_part.load([2i32, j]);
                    let ks: Tile<i32, { [1, BN] }> = mk_part.load([3i32, j]);
                    let kg: Tile<i32, { [BM, BN] }> = kg.broadcast(const_shape![BM, BN]);
                    let ks: Tile<i32, { [BM, BN] }> = ks.broadcast(const_shape![BM, BN]);
                    let same_g: Tile<bool, { [BM, BN] }> = eq_tile(qg, kg);
                    let k_state: Tile<bool, { [BM, BN] }> = eq_tile(ks, zero_k);
                    let same_s: Tile<bool, { [BM, BN] }> = eq_tile(qs, ks);
                    let mask: Tile<bool, { [BM, BN] }> = same_g & (k_state | same_s | q_all);
                    qk = qk + select(mask, mask_true, mask_false);
                }

                let qk_max: Tile<f32, { [BM] }> = reduce_max(qk, 1i32);
                let qk_max_col: Tile<f32, { [BM, 1] }> = qk_max.reshape(const_shape![BM, 1]);
                let qk_max_scaled: Tile<f32, { [BM, 1] }> = qk_max_col * qk_scale_col;
                let m_ij: Tile<f32, { [BM, 1] }> = max_tile(m_i, qk_max_scaled);
                let qk = qk * qk_scale_tile - m_ij.broadcast(const_shape![BM, BN]);
                let p: Tile<f32, { [BM, BN] }> = exp2(qk, ftz::Disabled);

                let l_ij: Tile<f32, { [BM] }> = reduce_sum(p, 1i32);
                let l_ij: Tile<f32, { [BM, 1] }> = l_ij.reshape(const_shape![BM, 1]);
                let alpha: Tile<f32, { [BM, 1] }> = exp2(m_i - m_ij, ftz::Disabled);
                l_i = l_i * alpha + l_ij;
                acc = acc * alpha.broadcast(const_shape![BM, D]);

                let v_tile: Tile<f16, { [1, BN, D] }> =
                    v_part.load_pipelined::<LATENCY>([kv_head_idx, j, 0i32]);
                let p_f16: Tile<f16, { [BM, BN] }> = convert_tile(p);
                let v_tile: Tile<f16, { [BN, D] }> = v_tile.reshape(const_shape![BN, D]);
                acc = mma(p_f16, v_tile, acc);
                m_i = m_ij;
            }

            let eps: Tile<f32, { [BM, 1] }> = constant(1.0e-8f32, const_shape![BM, 1]);
            let l_safe: Tile<f32, { [BM, 1] }> = max_tile(l_i, eps);
            let acc_norm: Tile<f32, { [BM, D] }> =
                true_div(acc, l_safe.broadcast(const_shape![BM, D]));
            let out_tile: Tile<f16, { [BM, 1, D] }> =
                convert_tile(acc_norm.reshape(const_shape![BM, 1, D]));
            out.store(out_tile, index);
        }
    }
}

pub use nemo_fmha_masked_kernels::fmha_block_masked_desc;

/// One contiguous token range with one `(group, segment)` label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub start: usize,
    pub end: usize,
    pub group: i32,
    /// 0 = shared state (visible to the whole group), 1.. = question blocks.
    pub seg: i32,
    /// Query rows of this segment see every key of their group.
    pub sees_group: bool,
}

/// Tile statistics of a plan (per head; multiply by heads for work).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MaskStats {
    pub q_tiles: usize,
    pub k_tiles: usize,
    /// (q tile, k tile) pairs the kernel visits.
    pub visible: usize,
    /// Of which need the element mask.
    pub partial: usize,
    /// Maximal runs of consecutive visible k tiles with the same class.
    pub runs: usize,
    /// k tiles walked by the descriptor kernel (≥ visible when > 2 ranges merge).
    pub visited: usize,
}

impl MaskStats {
    /// Fraction of the dense `q_tiles × k_tiles` grid that is visited.
    pub fn density(&self) -> f64 {
        self.visible as f64 / (self.q_tiles * self.k_tiles).max(1) as f64
    }
}

/// Host-side mask description and tile schedule of one attention launch.
#[derive(Clone, Debug)]
pub struct MaskPlan {
    /// Real tokens.
    pub t: usize,
    /// `t` rounded up to [`TILE`].
    pub t_pad: usize,
    pub segments: Vec<Segment>,
    /// `[4, t_pad]`: q group, q segment, k group, k segment.
    pub meta: Vec<i32>,
    /// Per q tile [`DESC`] ints: `a0, a1, b0, b1` (two k-tile ranges walked
    /// in order), `pr0, pr1` (masked k-tile range), `p0, p1, p2` (masked
    /// single k tiles, -1 = none), padding.
    pub desc: Vec<i32>,
    pub stats: MaskStats,
}

/// Ints per q tile in [`MaskPlan::desc`].
pub const DESC: usize = 16;

/// Two-range + masked-set descriptor of one q tile's visible k tiles
/// (`vis` sorted, `(k tile, needs mask)`). More than two ranges are merged
/// over their smallest gaps (gap tiles are then walked with the mask; a row
/// with no allowed key in a walked tile accumulates nothing there, see the
/// kernel's running-max floor). A row's first walked tile need not hold an
/// allowed key: in a block-diagonal batch a q tile straddling two reads walks
/// the first read's keys before the second's. The masked set is one range
/// plus up to three single tiles, else widened to its hull.
fn tile_desc(vis: &[(usize, bool)]) -> [i32; DESC] {
    let mut d = [-1i32; DESC];
    if vis.is_empty() {
        d[..6].copy_from_slice(&[0, 0, 0, 0, 0, 0]);
        return d;
    }
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut masked: Vec<usize> = Vec::new();
    for &(kt, m) in vis {
        match ranges.last_mut() {
            Some(r) if r.1 == kt => r.1 += 1,
            _ => ranges.push((kt, kt + 1)),
        }
        if m {
            masked.push(kt);
        }
    }
    while ranges.len() > 2 {
        let i = (0..ranges.len() - 1).min_by_key(|&i| ranges[i + 1].0 - ranges[i].1).unwrap();
        masked.extend(ranges[i].1..ranges[i + 1].0);
        ranges[i].1 = ranges[i + 1].1;
        ranges.remove(i + 1);
    }
    masked.sort_unstable();
    let (a, b) = (ranges[0], ranges.get(1).copied().unwrap_or((ranges[0].1, ranges[0].1)));
    d[..4].copy_from_slice(&[a.0 as i32, a.1 as i32, b.0 as i32, b.1 as i32]);
    // Masked set: the longest contiguous run as the range, the rest as points.
    let mut mruns: Vec<(usize, usize)> = Vec::new();
    for &kt in &masked {
        match mruns.last_mut() {
            Some(r) if r.1 == kt => r.1 += 1,
            _ => mruns.push((kt, kt + 1)),
        }
    }
    let (pr, points): ((usize, usize), Vec<usize>) = match mruns.iter().enumerate().max_by_key(|(_, r)| r.1 - r.0) {
        None => ((0, 0), Vec::new()),
        Some((li, &lr)) => {
            let pts: Vec<usize> = mruns.iter().enumerate().filter(|&(i, _)| i != li).flat_map(|(_, r)| r.0..r.1).collect();
            if pts.len() <= 3 { (lr, pts) } else { ((masked[0], masked[masked.len() - 1] + 1), Vec::new()) }
        }
    };
    d[4] = pr.0 as i32;
    d[5] = pr.1 as i32;
    for (i, &p) in points.iter().enumerate() {
        d[6 + i] = p as i32;
    }
    d
}

impl MaskPlan {
    /// Whether the descriptor walks k tile `kt` for q tile `qt`, and with the mask.
    pub fn desc_class(&self, qt: usize, kt: usize) -> (bool, bool) {
        let d = &self.desc[qt * DESC..(qt + 1) * DESC];
        let k = kt as i32;
        let walked = (d[0] <= k && k < d[1]) || (d[2] <= k && k < d[3]);
        let masked = (d[4] <= k && k < d[5]) || d[6..9].contains(&k);
        (walked, masked)
    }
}

impl MaskPlan {
    /// One read: `None` = accuracy (dense bidirectional), else its packed
    /// layout. `t` is the read length.
    pub fn single(t: usize, layout: Option<&MaskLayout>) -> Result<Self> {
        Self::batched(&[(t, layout)])
    }

    /// Several reads concatenated in order, block-diagonal (each read is its
    /// own group). Positions/rows are offsets into the concatenation.
    pub fn batched(reads: &[(usize, Option<&MaskLayout>)]) -> Result<Self> {
        let mut segs = Vec::new();
        let mut off = 0usize;
        for (g, &(t, layout)) in reads.iter().enumerate() {
            ensure!(t > 0, "empty read");
            let g = g as i32;
            match layout {
                None => segs.push(Segment { start: off, end: off + t, group: g, seg: 0, sees_group: false }),
                Some(m) => {
                    ensure!(m.state_length > 0, "packed read without state");
                    segs.push(Segment {
                        start: off,
                        end: off + m.state_length,
                        group: g,
                        seg: 0,
                        sees_group: m.state_reads_questions,
                    });
                    let mut prev = m.state_length;
                    for (qi, &(s, e)) in m.question_blocks.iter().enumerate() {
                        ensure!(s == prev && e > s, "question blocks must tile the read after the state");
                        segs.push(Segment { start: off + s, end: off + e, group: g, seg: qi as i32 + 1, sees_group: false });
                        prev = e;
                    }
                    ensure!(prev == t, "question blocks end at {prev}, read has {t} tokens");
                }
            }
            off += t;
        }
        Self::from_segments(off, segs)
    }

    /// Generic constructor: `segs` must tile `0..t` in order; every group's
    /// segment 0 (if any) must come first within the group.
    pub fn from_segments(t: usize, segs: Vec<Segment>) -> Result<Self> {
        ensure!(t > 0 && !segs.is_empty(), "empty plan");
        let mut prev = 0;
        for s in &segs {
            ensure!(s.start == prev && s.end > s.start, "segments must tile 0..t in order");
            prev = s.end;
        }
        ensure!(prev == t, "segments cover {prev} of {t} tokens");
        let t_pad = t.next_multiple_of(TILE);
        let nt = t_pad / TILE;

        // Per-token metadata.
        let mut meta = vec![0i32; 4 * t_pad];
        for i in 0..t_pad {
            meta[i] = PAD_ROW_GROUP;
            meta[2 * t_pad + i] = PAD_KEY_GROUP;
            meta[3 * t_pad + i] = PAD_KEY_GROUP;
            meta[t_pad + i] = PAD_ROW_GROUP;
        }
        for s in &segs {
            for i in s.start..s.end {
                meta[i] = s.group;
                meta[t_pad + i] = if s.sees_group { SEES_GROUP } else { s.seg };
                meta[2 * t_pad + i] = s.group;
                meta[3 * t_pad + i] = s.seg;
            }
        }

        // Group extents and state segments.
        let n_groups = segs.iter().map(|s| s.group).max().unwrap() as usize + 1;
        let mut g_range = vec![(usize::MAX, 0usize); n_groups];
        let mut g_state: Vec<Option<(usize, usize)>> = vec![None; n_groups];
        for s in &segs {
            ensure!(s.group >= 0, "negative group");
            let r = &mut g_range[s.group as usize];
            r.0 = r.0.min(s.start);
            r.1 = r.1.max(s.end);
            if s.seg == 0 {
                ensure!(g_state[s.group as usize].is_none(), "group {} has two state segments", s.group);
                g_state[s.group as usize] = Some((s.start, s.end));
            }
        }

        // Segment index range overlapping a token range.
        let seg_of = |tok: usize| segs.partition_point(|s| s.end <= tok);
        let allowed_seg = |a: &Segment, b: &Segment| -> bool {
            a.group == b.group && (b.seg == 0 || a.seg == b.seg || a.sees_group)
        };

        let mut desc = vec![-1i32; nt * DESC];
        let mut stats = MaskStats { q_tiles: nt, k_tiles: nt, ..Default::default() };
        for qt in 0..nt {
            let q0 = qt * TILE;
            let q1 = ((qt + 1) * TILE).min(t);
            if q0 >= t {
                continue; // pure padding tile: no runs, output unused
            }
            let (sa, sb) = (seg_of(q0), seg_of(q1 - 1));
            // Candidate key ranges.
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            for a in &segs[sa..=sb] {
                let g = a.group as usize;
                if a.sees_group {
                    ranges.push(g_range[g]);
                } else {
                    if let Some(st) = g_state[g] {
                        ranges.push(st);
                    }
                    ranges.push((a.start, a.end));
                }
            }
            // To k tiles, merged.
            let mut tiles: Vec<(usize, usize)> =
                ranges.iter().map(|&(s, e)| (s / TILE, e.div_ceil(TILE))).collect();
            tiles.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for (s, e) in tiles {
                match merged.last_mut() {
                    Some(last) if s <= last.1 => last.1 = last.1.max(e),
                    _ => merged.push((s, e)),
                }
            }
            // Current run: (next k tile, partial).
            let mut cur: Option<(usize, bool)> = None;
            let mut vis: Vec<(usize, bool)> = Vec::new();
            for (ts, te) in merged {
                for kt in ts..te {
                    let k0 = kt * TILE;
                    let k1 = ((kt + 1) * TILE).min(t);
                    let pad = (kt + 1) * TILE > t;
                    let (ka, kb) = (seg_of(k0), seg_of(k1 - 1));
                    let (mut any, mut all) = (false, true);
                    for a in &segs[sa..=sb] {
                        for b in &segs[ka..=kb] {
                            if allowed_seg(a, b) {
                                any = true;
                            } else {
                                all = false;
                            }
                        }
                    }
                    if !any {
                        continue;
                    }
                    let partial = pad || !all;
                    vis.push((kt, partial));
                    stats.visible += 1;
                    stats.partial += partial as usize;
                    if cur != Some((kt, partial)) {
                        stats.runs += 1;
                    }
                    cur = Some((kt + 1, partial));
                }
            }
            let d = tile_desc(&vis);
            stats.visited += (d[1] - d[0] + d[3] - d[2]) as usize;
            desc[qt * DESC..(qt + 1) * DESC].copy_from_slice(&d);
        }
        Ok(Self { t, t_pad, segments: segs, meta, desc, stats })
    }

    /// Host reference predicate (from the per-token metadata).
    pub fn allowed(&self, i: usize, j: usize) -> bool {
        let tp = self.t_pad;
        let (qg, qs, kg, ks) = (self.meta[i], self.meta[tp + i], self.meta[2 * tp + j], self.meta[3 * tp + j]);
        qg == kg && (ks == 0 || qs == ks || qs == SEES_GROUP)
    }
}

/// Device copies of a plan's tables.
pub struct DeviceMask {
    pub desc: Tensor<i32>,
    pub meta: Tensor<i32>,
    pub t: usize,
    pub t_pad: usize,
}

impl DeviceMask {
    pub fn upload(ctx: &ExecutionContext, plan: &MaskPlan) -> Result<Self> {
        use cutile::api;
        use std::sync::Arc;
        let s = ctx.get_cuda_stream();
        let meta = api::copy_host_vec_to_device(&Arc::new(plan.meta.clone())).sync_on(s)?;
        let desc = api::copy_host_vec_to_device(&Arc::new(plan.desc.clone())).sync_on(s)?;
        let meta = meta.reshape(&[4, plan.t_pad]).map_err(|e| anyhow!("meta reshape: {e:?}"))?;
        Ok(Self { desc, meta, t: plan.t, t_pad: plan.t_pad })
    }
}

/// Launches the block-masked attention. `q` `[rq, nq, 128]`, `k`/`v`
/// `[nkv, rk, 128]` with `rq`, `rk` >= `t` (`mask.t`): exact-length views,
/// or capacity views ([`CAP_ALIGN`]-row multiples, rows past `t` may hold
/// stale data) so one kernel variant serves every length; `out`
/// `[t_pad, nq, 128]` (padded rows receive unused values: 0 where all their
/// walked tiles are masked, else a mean of V). Query rows `t..` must be
/// finite (the engine zeroes them).
pub fn launch_fmha_block_masked(
    ctx: &ExecutionContext,
    out: &Tensor<f16>,
    q: &Tensor<f16>,
    k: &Tensor<f16>,
    v: &Tensor<f16>,
    mask: &DeviceMask,
    nq: usize,
    nkv: usize,
    qk_scale: f32,
) -> Result<()> {
    let (lat, occ) = super::tuned::masked_lat_occ(false, mask.t);
    launch_fmha_block_masked_lat_occ(ctx, out, q, k, v, mask, nq, nkv, qk_scale, lat, occ)
}

/// [`launch_fmha_block_masked`] with an explicit K/V pipeline depth and occupancy.
#[allow(clippy::too_many_arguments)]
pub fn launch_fmha_block_masked_lat_occ(
    ctx: &ExecutionContext,
    out: &Tensor<f16>,
    q: &Tensor<f16>,
    k: &Tensor<f16>,
    v: &Tensor<f16>,
    mask: &DeviceMask,
    nq: usize,
    nkv: usize,
    qk_scale: f32,
    lat: usize,
    occ: usize,
) -> Result<()> {
    const D: usize = 128;
    ensure!(q.shape()[0] as usize >= mask.t, "q rows {} < plan t {}", q.shape()[0], mask.t);
    ensure!(k.shape()[1] as usize >= mask.t && v.shape()[1] as usize >= mask.t, "k/v rows {} < plan t {}", k.shape()[1], mask.t);
    ensure!(out.shape()[0] as usize == mask.t_pad, "out rows {} != t_pad {}", out.shape()[0], mask.t_pad);
    // The kernel's running-max floor (-1e20) must sit above the masked score
    // (-1e30 · qk_scale / ln 2).
    ensure!(qk_scale.is_finite() && qk_scale > 1e-9, "qk_scale {qk_scale} out of range");
    let ntb = (mask.t_pad / TILE * nq) as u32;
    // The output is consumed by value; launch on a view sharing `out`'s memory.
    let o = unsafe { alias(out) };
    let part = o.partition([TILE, 1, D]).map([1, 1, 1], ntb);
    let gens = vec![TILE.to_string(), TILE.to_string(), D.to_string(), lat.to_string(), "1".into(), "1".into(), "1".into()];
    {
        let _ = unsafe {
            fmha_block_masked_desc(
                value(part),
                value(q),
                value(k),
                value(v),
                value(&mask.desc),
                value(&mask.meta),
                value(qk_scale),
                value((nq / nkv) as i32),
            )
            .generics(gens)
            .compile_options(super::tuned::with_occ(CompileOptions::default(), occ))
            .execute(ctx)
            .map_err(|e| anyhow!("fmha_block_masked_desc failed: {e:?}"))?
        };
    }
    Ok(())
}

/// Row alignment of the capacity views the engine passes to the long /
/// packed attention kernels (and their FP8 operands): every length-derived
/// shape is then a multiple of 16 rows, cuTile's largest divisibility hint,
/// so the JIT key no longer depends on the read length.
pub const CAP_ALIGN: usize = TILE;

/// A length as an f32 kernel scalar (exact below 2^24): cuTile gives every
/// integer scalar a divisibility hint that is part of the JIT key, f32
/// scalars get none, so a length passed this way compiles one variant.
pub fn hint_free(x: usize) -> f32 {
    debug_assert!(x < 1 << 24, "{x} is not exact in f32");
    x as f32
}

/// Rows of [`kv_cap_view`]: `t` rounded up to [`CAP_ALIGN`] when the head
/// stride leaves room for them (a disjoint view: the engine's K/V head stride
/// is `t` rounded up whenever the arena has room); else a multiple of
/// [`CAP_ALIGN`] above the head stride (consecutive heads then always overlap
/// in the view: cuTile's `elements_disjoint` bit is part of the JIT key, so a
/// view that is disjoint for aligned `t` only would split the key in two);
/// else exactly `t` (a read within a few tokens of the arena capacity).
/// Overlapping input views measured 1-2.5% slower end to end at T = 8192..131072
/// (the FP8 K/V quantizer), so the engine keeps them disjoint.
fn cap_rows(len: usize, nkv: usize, t: usize, head_stride: usize) -> usize {
    const D: usize = 128;
    assert!(head_stride >= t * D && head_stride % D == 0, "kv capacity view: head stride {head_stride} for {t} rows");
    let fits = |rows: usize| (nkv - 1) * head_stride + rows * D <= len;
    let cap = t.next_multiple_of(CAP_ALIGN);
    let over = (head_stride / D / CAP_ALIGN + 1) * CAP_ALIGN;
    if head_stride >= cap * D && fits(cap) {
        cap
    } else if fits(over) {
        over
    } else {
        t
    }
}

/// The `[nkv, rows, 128]` K or V view of `buf` (head stride `head_stride`
/// elements, at least `t` rows) for a read of `t` tokens, shaped so that its
/// JIT key does not depend on `t` (rows: see `cap_rows`). The kernels never
/// use rows past `t`, but the block-masked f16 kernel multiplies them by
/// zero probabilities: [`zero_kv_tails`] must have made them finite.
///
/// # Safety
/// The caller keeps `buf` alive while the view is used.
pub unsafe fn kv_cap_view(buf: &Tensor<f16>, nkv: usize, t: usize, head_stride: usize) -> Tensor<f16> {
    const D: usize = 128;
    let len: usize = buf.shape().iter().map(|&d| d as usize).product();
    let rows = cap_rows(len, nkv, t, head_stride);
    unsafe { super::engine::view_strided(buf, 0, &[nkv, rows, D], &[head_stride, D, 1]) }
}

/// Zeroes the rows of `buf`'s [`kv_cap_view`] past `t` that hold no live
/// K/V row (rows inside another head's live range are left alone: they are
/// finite). The block-masked f16 kernel masks those keys' scores (pad keys
/// belong to no group) but multiplies their V rows by `p = 0`, so a stale
/// NaN / Inf there would leak into the output; an exact-length view read
/// zeros (out-of-bounds load). The rope pack writes rows `< t` only, so once
/// per forward is enough: at most `nkv` small memsets (the FP8 quantizer
/// masks these rows itself).
pub fn zero_kv_tails(buf: &Tensor<f16>, nkv: usize, t: usize, head_stride: usize, s: &std::sync::Arc<cutile::cuda_core::Stream>) -> Result<()> {
    const D: usize = 128;
    let len: usize = buf.shape().iter().map(|&d| d as usize).product();
    let rows = cap_rows(len, nkv, t, head_stride);
    let base = buf.device_pointer().cu_deviceptr();
    for h in 0..nkv {
        let a = h * head_stride + t * D;
        let b = if h + 1 < nkv { (h * head_stride + rows * D).min((h + 1) * head_stride) } else { h * head_stride + rows * D };
        if b > a {
            unsafe { cutile::cuda_core::memset_d8_async(base + (a * 2) as u64, 0, (b - a) * 2, s) }
                .map_err(|e| anyhow!("zero_kv_tails: {e:?}"))?;
        }
    }
    Ok(())
}

/// A non-owning contiguous view of `t` (same pointer and shape).
///
/// # Safety
/// The caller keeps `t` alive while the view is used.
pub unsafe fn alias<T: cutile::DType>(t: &Tensor<T>) -> Tensor<T> {
    let shape: Vec<i32> = t.shape().to_vec();
    let mut strides = vec![1i32; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    let ptr = t.device_pointer().cu_deviceptr();
    unsafe { Tensor::borrow_raw_parts(ptr, t.context().clone(), shape, strides) }
}

/// A contiguous `shape` view of the start of `t` (`shape` must not exceed `t`).
///
/// # Safety
/// The caller keeps `t` alive while the view is used.
pub unsafe fn view_as<T: cutile::DType>(t: &Tensor<T>, shape: &[usize]) -> Tensor<T> {
    let len: usize = t.shape().iter().map(|&d| d as usize).product();
    assert!(shape.iter().product::<usize>() <= len, "view_as: {shape:?} exceeds {len} elements");
    let mut strides = vec![1i32; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1] as i32;
    }
    let ptr = t.device_pointer().cu_deviceptr();
    unsafe { Tensor::borrow_raw_parts(ptr, t.context().clone(), shape.iter().map(|&d| d as i32).collect(), strides) }
}
