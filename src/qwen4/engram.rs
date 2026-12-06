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
//! The EOS rule is transformers' `_shift_right_ignore_eos`: a lookback of
//! `k` is valid only if none of `tok[t-k..t-1]` is EOS (the token itself
//! may be EOS). With `k <= 2` that reduces to `s1 = tok[t-1]` and
//! `s2 = tok[t-1] == EOS ? EOS : tok[t-2]`.
//!
//! `hist` is the two tokens before `ids[0]`, oldest first: `[tok[pos0-2],
//! tok[pos0-1]]`, `EOS_TOKEN` where the sequence has none.
//!
//! I/O (Phase 0 probe, TODO.md): the shards are mapped with MADV_RANDOM, so
//! a cold row costs one 4 KiB page read (~80-140 µs p50 on this NVMe)
//! instead of the default read-around of ~12 pages; `gather` issues the
//! rows of a chunk in parallel (rayon), ~0.14 s for a cold 2048-token chunk.

use super::config::{ENGRAM_DIM, ENGRAM_HEADS, ENGRAM_SHARDS, EOS_TOKEN, HEADS_PER_NGRAM, Qwen4Config, VOCAB};
use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use std::collections::BTreeMap;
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

/// Checkpoint tensor-name prefix of the n-gram embedding.
pub const PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding";

/// An I64 `[N]` tensor's values (no float round trip).
fn i64s<const N: usize>((dtype, shape, d): (Dtype, Vec<usize>, Vec<u8>)) -> Result<[i64; N]> {
    ensure!(dtype == Dtype::I64 && shape == [N], "engram: hash constant is {dtype:?} {shape:?}, expected I64 [{N}]");
    Ok(std::array::from_fn(|i| i64::from_le_bytes(d[8 * i..8 * i + 8].try_into().unwrap())))
}

impl EngramStore {
    /// Maps the shards and reads the hash constants and scale.
    pub fn open(model_dir: &Path, cfg: &Qwen4Config) -> Result<Self> {
        let _ = cfg; // shapes are validated by `Qwen4Config::parse`
        let index_path = model_dir.join("model.safetensors.index.json");
        let index: crate::config::SafetensorsIndex = serde_json::from_str(
            &std::fs::read_to_string(&index_path).with_context(|| format!("failed to read {}", index_path.display()))?,
        )
        .with_context(|| format!("failed to parse {}", index_path.display()))?;
        let file_of = |name: &str| -> Result<&String> {
            index.weight_map.get(name).with_context(|| format!("engram: `{name}` not in the checkpoint index"))
        };
        let map = |file: &str| -> Result<Mmap> {
            let path = model_dir.join(file);
            let f = std::fs::File::open(&path).with_context(|| format!("failed to open {}", path.display()))?;
            // SAFETY: checkpoint files are not modified while mapped.
            unsafe { Mmap::map(&f) }.with_context(|| format!("failed to mmap {}", path.display()))
        };

        // Hash constants and scale: tiny, copied out (mappings dropped).
        let tensor = |name: &str| -> Result<(Dtype, Vec<usize>, Vec<u8>)> {
            let file = file_of(name)?;
            let m = map(file)?;
            let st = SafeTensors::deserialize(&m).with_context(|| format!("failed to parse {file}"))?;
            let v = st.tensor(name)?;
            Ok((v.dtype(), v.shape().to_vec(), v.data().to_vec()))
        };
        let multipliers = i64s::<3>(tensor(&format!("{PREFIX}.layer_multipliers"))?)?;
        let offsets = i64s::<ENGRAM_HEADS>(tensor(&format!("{PREFIX}.ngram_heads_offsets"))?)?;
        let vocab = i64s::<ENGRAM_HEADS>(tensor(&format!("{PREFIX}.ngram_heads_vocab_sizes"))?)?;
        let scale = match tensor(&format!("{PREFIX}.ngram_embedding.weight_scale"))? {
            (Dtype::F32, s, d) if s.iter().product::<usize>() == 1 => f32::from_le_bytes(d[..4].try_into()?),
            (Dtype::BF16, s, d) if s.iter().product::<usize>() == 1 => {
                cutile::core::bf16::from_le_bytes([d[0], d[1]]).to_f32()
            }
            (d, s, _) => bail!("engram: weight_scale is {d:?} {s:?}"),
        };
        ensure!(scale.is_finite() && scale > 0.0, "engram: scale {scale}");
        let mut acc = 0i64;
        for h in 0..ENGRAM_HEADS {
            ensure!(offsets[h] == acc && vocab[h] > 0, "engram: offsets {offsets:?} vs vocab sizes {vocab:?}");
            acc += vocab[h];
        }
        // No i64 overflow in `id * m` for any vocabulary id (RESEARCH §5.6),
        // so every mixed value is non-negative.
        let mmax = multipliers.iter().copied().max().unwrap();
        ensure!(
            multipliers.iter().all(|&m| m > 0) && (mmax as i128) * (VOCAB as i128) < (1i128 << 63),
            "engram: multipliers {multipliers:?} overflow i64"
        );

        // Table shards, in shard order.
        let mut file_idx: BTreeMap<String, usize> = BTreeMap::new();
        let mut files = Vec::new();
        let mut shards = Vec::with_capacity(ENGRAM_SHARDS);
        let mut shard_rows = 0u64;
        for s in 0..ENGRAM_SHARDS {
            let name = format!("{PREFIX}.ngram_embedding.shard_{s}.weight");
            let file = file_of(&name)?.clone();
            let fi = match file_idx.get(&file) {
                Some(&i) => i,
                None => {
                    let m = map(&file)?;
                    m.advise(memmap2::Advice::Random).context("madvise(MADV_RANDOM)")?;
                    files.push(m);
                    file_idx.insert(file.clone(), files.len() - 1);
                    files.len() - 1
                }
            };
            let m = &files[fi];
            let st = SafeTensors::deserialize(m).with_context(|| format!("failed to parse {file}"))?;
            let v = st.tensor(&name)?;
            if v.dtype() != Dtype::F8_E4M3 {
                bail!("engram: `{name}` is {:?}; grout reads the FP8 table (RadixArk NVFP4 checkpoint)", v.dtype());
            }
            ensure!(v.shape().len() == 2 && v.shape()[1] == ENGRAM_DIM, "engram: `{name}` shape {:?}", v.shape());
            let rows = v.shape()[0] as u64;
            ensure!(s == 0 || rows == shard_rows, "engram: shard {s} has {rows} rows, shard 0 {shard_rows}");
            shard_rows = rows;
            shards.push((fi, v.data().as_ptr() as usize - m.as_ptr() as usize));
        }
        ensure!(
            acc as u64 <= shard_rows * ENGRAM_SHARDS as u64,
            "engram: {acc} hashed rows but only {} table rows",
            shard_rows * ENGRAM_SHARDS as u64
        );
        Ok(Self { files, shards, shard_rows, multipliers, offsets, vocab, scale })
    }

    /// Row ids of one token from its (s0, s1, s2), the latter two already
    /// EOS-masked.
    fn token_rows(&self, s0: u32, s1: u32, s2: u32) -> [u64; ENGRAM_HEADS] {
        let m = &self.multipliers;
        let bigram = (s0 as i64).wrapping_mul(m[0]) ^ (s1 as i64).wrapping_mul(m[1]);
        let trigram = bigram ^ (s2 as i64).wrapping_mul(m[2]);
        std::array::from_fn(|h| {
            let mixed = if h < HEADS_PER_NGRAM { bigram } else { trigram };
            (mixed.rem_euclid(self.vocab[h]) + self.offsets[h]) as u64
        })
    }

    /// Global table rows (16 per token, head order) for `ids`.
    pub fn rows(&self, ids: &[u32], hist: [u32; 2]) -> Vec<[u64; ENGRAM_HEADS]> {
        (0..ids.len()).map(|t| self.rows_at(ids, hist, t)).collect()
    }

    /// `rows(ids, hist)[t]`.
    fn rows_at(&self, ids: &[u32], hist: [u32; 2], t: usize) -> [u64; ENGRAM_HEADS] {
        let at = |k: usize| -> u32 { if k <= t { ids[t - k] } else { hist[2 + t - k] } };
        let (s0, s1) = (at(0), at(1));
        let s2 = if s1 == EOS_TOKEN { EOS_TOKEN } else { at(2) };
        self.token_rows(s0, s1, s2)
    }

    /// The 128 FP8 bytes of global table row `r`.
    pub fn row_bytes(&self, r: u64) -> &[u8] {
        let (s, local) = ((r / self.shard_rows) as usize, r % self.shard_rows);
        let (fi, off) = self.shards[s];
        let at = off + local as usize * ENGRAM_DIM;
        &self.files[fi][at..at + ENGRAM_DIM]
    }

    /// Gathers `ids.len() * TOKEN_BYTES` FP8 bytes into `out` (row-major
    /// `[T, 2048]`), in parallel.
    pub fn gather(&self, ids: &[u32], hist: [u32; 2], out: &mut [u8]) {
        assert!(out.len() >= ids.len() * TOKEN_BYTES, "engram gather: out has {} bytes for {} tokens", out.len(), ids.len());
        out[..ids.len() * TOKEN_BYTES].par_chunks_mut(TOKEN_BYTES).enumerate().for_each(|(t, tok)| {
            let rows = self.rows_at(ids, hist, t);
            // Per-row tasks: a cold token is 16 independent page faults.
            tok.par_chunks_mut(ENGRAM_DIM).zip(rows.par_iter()).for_each(|(dst, &r)| {
                dst.copy_from_slice(self.row_bytes(r));
            });
        });
    }

    /// [`Self::gather`] for the token slots `range` of `ids` only (`out`
    /// still `[ids.len(), 2048]`-shaped): a speculative round gathers each
    /// token's rows as soon as the token is known.
    pub fn gather_at(&self, ids: &[u32], hist: [u32; 2], range: std::ops::Range<usize>, out: &mut [u8]) {
        assert!(range.end <= ids.len() && out.len() >= ids.len() * TOKEN_BYTES, "engram gather_at: {range:?} of {}", ids.len());
        let start = range.start;
        out[start * TOKEN_BYTES..range.end * TOKEN_BYTES].par_chunks_mut(TOKEN_BYTES).enumerate().for_each(|(i, tok)| {
            let rows = self.rows_at(ids, hist, start + i);
            tok.par_chunks_mut(ENGRAM_DIM).zip(rows.par_iter()).for_each(|(dst, &r)| {
                dst.copy_from_slice(self.row_bytes(r));
            });
        });
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }
}
