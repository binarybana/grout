//! Draft trees: one verify block that holds, beside the main line, rows that share positions with it (alternative
//! drafts, "siblings"). Owner: SPEC.
//!
//! A block of `t` rows is staged in the cache rows of positions `pos0 .. pos0 + t` as always, but row `r` has position
//! `pos0 + depth[r]` and sees, besides the committed keys, its ancestors and itself: the key at position `pos0 + d` is
//! the staging row of its ancestor at depth `d` (`map[r][d]`). The split kernels visit keys by position and redirect
//! only the load (`oxide-kernels/src/glimmer_attn.rs`), so a row has the bits plain decoding of its path would give. A
//! plain block is the chain `depth[r] = r`.
//!
//! When the accepted path ends in a sibling, the sibling's K / V rows move to their position in every layer
//! ([`MoveTable`]) before the commit.

use super::attn::{HEAD_DIM, ROW_PAD};
use super::kv::{GlimmerKv, KV_BLOCKS, KvFormat, LayerKind};
use crate::inkling::simt_gemv;
use crate::qwen4::{Alloc, D, dptr, nbytes};
use anyhow::{Result, anyhow, ensure};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::{Function, Stream};
use std::sync::Arc;

/// Most rows of a tree block (`TREE_ROWS` in the kernels).
pub const TREE_ROWS: usize = 16;

/// A block's tree: row 0 is the root (the anchor), every other row has an earlier parent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tree {
    parents: Vec<u8>,
    depth: Vec<u8>,
}

impl Tree {
    /// `parents[r] < r` for `r >= 1`; `parents[0]` is ignored.
    pub fn new(parents: &[u8]) -> Result<Self> {
        ensure!((1..=TREE_ROWS).contains(&parents.len()), "a tree of {} rows (1..={TREE_ROWS})", parents.len());
        let mut depth = vec![0u8; parents.len()];
        for r in 1..parents.len() {
            let p = parents[r] as usize;
            ensure!(p < r, "row {r} of the tree has parent {p}");
            depth[r] = depth[p] + 1;
        }
        let mut parents = parents.to_vec();
        parents[0] = 0;
        Ok(Self { parents, depth })
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.depth.len()
    }

    /// Position of each row relative to the block's first.
    pub fn depth(&self) -> &[u8] {
        &self.depth
    }

    /// The rows from the root to `row`, `row` included.
    pub fn path(&self, row: usize) -> Vec<usize> {
        let mut v = vec![row];
        let mut r = row;
        while r > 0 {
            r = self.parents[r] as usize;
            v.push(r);
        }
        v.reverse();
        v
    }

    /// `[depth; 16]`, then `map[r][d]` (`[16][16]`), the identity wherever a row has no ancestor at `d`.
    fn words(&self) -> [i32; WORDS] {
        let mut w = plain_words();
        for r in 0..self.len() {
            w[r] = self.depth[r] as i32;
            for (d, a) in self.path(r).into_iter().enumerate() {
                w[TREE_ROWS + r * TREE_ROWS + d] = a as i32;
            }
        }
        w
    }
}

const WORDS: usize = TREE_ROWS + TREE_ROWS * TREE_ROWS;

fn plain_words() -> [i32; WORDS] {
    std::array::from_fn(|i| if i < TREE_ROWS { i as i32 } else { ((i - TREE_ROWS) % TREE_ROWS) as i32 })
}

/// The device copy of the open block's tree (the identity for plain blocks).
pub struct TreeBuf {
    /// The split and merge kernels' words ([`Tree::words`]).
    pub words: D<i32>,
    /// `depth[r] - r` per row (RoPE in `gl_prep`), zeros past the tree: `[t_max]`, the rows of a prefill chunk.
    pub shift: D<i32>,
    current: Option<Tree>,
}

impl TreeBuf {
    pub fn new(a: &mut Alloc, t_max: usize) -> Result<Self> {
        let t_max = t_max.next_multiple_of(ROW_PAD);
        Ok(Self { words: a.upload(plain_words().to_vec(), &[WORDS])?, shift: a.zeros(&[t_max])?, current: None })
    }

    pub fn bytes(t_max: usize) -> usize {
        nbytes::<i32>(WORDS) + nbytes::<i32>(t_max.next_multiple_of(ROW_PAD))
    }

    /// The tree the buffers hold.
    pub fn current(&self) -> Option<&Tree> {
        self.current.as_ref()
    }

    /// Stream-ordered upload for the next block (`None`: plain). Not inside a graph capture.
    pub fn set(&mut self, stream: &Arc<Stream>, tree: Option<&Tree>) -> Result<()> {
        if self.current.as_ref() == tree {
            return Ok(());
        }
        let words = tree.map_or_else(plain_words, Tree::words);
        let mut shift = [0i32; TREE_ROWS];
        if let Some(t) = tree {
            for (r, &d) in t.depth.iter().enumerate() {
                shift[r] = d as i32 - r as i32;
            }
        }
        // Unknown after a failure.
        self.current = None;
        // SAFETY: both hold at least as many words; pageable sources are staged before the calls return.
        unsafe {
            cutile::cuda_core::memcpy_htod_async(dptr(&self.words), words.as_ptr(), WORDS, stream)
                .and_then(|()| cutile::cuda_core::memcpy_htod_async(dptr(&self.shift), shift.as_ptr(), TREE_ROWS, stream))
        }
        .map_err(|e| anyhow!("tree H2D: {e:?}"))?;
        self.current = tree.cloned();
        Ok(())
    }
}

/// Every plane of the text K / V cache as `glm_kv_move` reads it: (base, row bytes, rows) per layer and block.
pub struct MoveTable {
    table: D<u64>,
    entries: usize,
    f: Arc<Function>,
}

impl MoveTable {
    pub fn new(stream: &Arc<Stream>, kv: &GlimmerKv) -> Result<Self> {
        let mut t: Vec<u64> = Vec::new();
        for l in &kv.layers {
            let mut plane = |base: u64, bytes: usize| {
                for b in 0..KV_BLOCKS {
                    t.extend([base + (b * l.rows * bytes) as u64, bytes as u64, l.rows as u64]);
                }
            };
            match (l.kind, l.format) {
                (LayerKind::Local, _) | (_, KvFormat::F16) => plane(dptr(&l.kv), 2 * HEAD_DIM),
                (LayerKind::Global, KvFormat::Nvfp4) => {
                    plane(dptr(&l.kv4), HEAD_DIM / 2);
                    plane(dptr(&l.kv4s), HEAD_DIM / 16);
                }
            }
        }
        let entries = t.len() / 3;
        let f = simt_gemv::module()?.load_function("glm_kv_move").map(Arc::new).map_err(|e| anyhow!("glm_kv_move: {e:?}"))?;
        Ok(Self { table: Alloc::new(stream).upload(t, &[3 * entries])?, entries, f })
    }

    /// Enqueues the copy of position `src`'s rows to position `dst` in every layer.
    pub fn launch(&self, ctx: &ExecutionContext, src: usize, dst: usize) -> Result<()> {
        let args = (dptr(&self.table), src as u32, dst as u32);
        // SAFETY: the table holds `entries` rows of valid cache planes, which outlive the launch.
        unsafe { simt_gemv::launch(ctx, &self.f, (self.entries as u32, 1, 1), 32, false, |b| { b.push_args(args); }) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_describe_the_paths() {
        // 0 - 1 - 2 - 3 with a sibling of 1 (row 4), of 3 (row 5), and a child of the sibling (row 6).
        let t = Tree::new(&[0, 0, 1, 2, 0, 2, 4]).unwrap();
        assert_eq!(t.depth(), [0, 1, 2, 3, 1, 3, 2]);
        assert_eq!(t.path(6), [0, 4, 6]);
        let w = t.words();
        let map = |r: usize, d: usize| w[TREE_ROWS + r * TREE_ROWS + d];
        assert_eq!([map(5, 0), map(5, 1), map(5, 2), map(5, 3)], [0, 1, 2, 5]);
        assert_eq!([map(6, 1), map(6, 2), map(6, 3)], [4, 6, 3]);
        let chain = Tree::new(&[0, 0, 1, 2]).unwrap().words();
        assert_eq!(chain, plain_words());
        assert!(Tree::new(&[0, 1]).is_err());
        assert!(Tree::new(&[0; 17]).is_err());
    }
}
