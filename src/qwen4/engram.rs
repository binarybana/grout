//! The engram: Qwen4's hashed n-gram embedding table (160,003,584 rows ×
//! 128 FP8 E4M3 + one f32 scale, ~20.5 GB), read in place from the mmap'd
//! RadixArk shards on the host (PLAN §2b). Owner: workstream E.
//!
//! Per token t (RESEARCH §5.6; all integer math i64/u64, constants read from
//! the checkpoint as i64, never through f32):
//! - `s0 = tok[t], s1 = tok[t-1], s2 = tok[t-2]`; before the sequence start
//!   and at or before the most recent EOS (248044) looking back, read EOS;
//! - `bigram = s0*m0 ^ s1*m1`, `trigram = bigram ^ s2*m2`;
//! - head h < 8: row `bigram % V[h] + OFF[h]`; h >= 8: `trigram % V[h] + OFF[h]`;
//! - the token's 2048 FP8 bytes are the 16 rows concatenated (head order).
//!
//! `hist` is the two tokens before `ids[0]`, oldest first: `[tok[pos0-2],
//! tok[pos0-1]]`, `EOS_TOKEN` where the sequence has none.

use super::config::{ENGRAM_DIM, ENGRAM_HEADS, Qwen4Config};
use crate::qwen4_todo;
use anyhow::Result;
use memmap2::Mmap;
use std::path::Path;

pub struct EngramStore {
    /// The checkpoint files holding `ngram_embedding.shard_*`, mmap'd.
    pub files: Vec<Mmap>,
    /// Per shard s: (file index, byte offset of row 0); shard s holds rows
    /// `s * shard_rows .. (s + 1) * shard_rows` of the concatenated table.
    pub shards: Vec<(usize, usize)>,
    /// Rows per shard (1,250,028).
    pub shard_rows: u64,
    /// `ple_embedding.layer_multipliers` `[3]`.
    pub multipliers: [i64; 3],
    /// `ple_embedding.ngram_heads_offsets` `[16]`.
    pub offsets: [i64; ENGRAM_HEADS],
    /// `ple_embedding.ngram_heads_vocab_sizes` `[16]`.
    pub vocab: [i64; ENGRAM_HEADS],
    /// `ngram_embedding.weight_scale` (f32 scalar): value = fp8 × scale.
    pub scale: f32,
}

/// FP8 bytes per token (16 rows × 128).
pub const TOKEN_BYTES: usize = ENGRAM_HEADS * ENGRAM_DIM;

impl EngramStore {
    /// Maps the shards and reads the hash constants and scale.
    pub fn open(model_dir: &Path, cfg: &Qwen4Config) -> Result<Self> {
        let _ = (model_dir, cfg);
        qwen4_todo!("EngramStore::open (E)")
    }

    /// Global table rows (16 per token, head order) for `ids`.
    pub fn rows(&self, ids: &[u32], hist: [u32; 2]) -> Vec<[u64; ENGRAM_HEADS]> {
        let _ = (ids, hist);
        unimplemented!("qwen4: EngramStore::rows (E)")
    }

    /// Gathers `ids.len() * TOKEN_BYTES` FP8 bytes into `out` (row-major
    /// `[T, 2048]`), in parallel.
    pub fn gather(&self, ids: &[u32], hist: [u32; 2], out: &mut [u8]) {
        let _ = (ids, hist, out);
        unimplemented!("qwen4: EngramStore::gather (E)")
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }
}
