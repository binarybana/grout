//! `qwen4::engram::EngramStore` (host only, no GPU):
//! - row ids vs golden values from transformers' own
//!   `Qwen4MoeTextNGramEmbedding` (EOS rule + hashing; table replaced by an
//!   identity lookup), `src/qwen4/testdata/engram_rows.json`;
//! - row ids vs an independent literal port of `_shift_right_ignore_eos`
//!   (cummax of EOS positions) on random sequences, and chunked calls
//!   (`hist`) vs one call;
//! with the checkpoint (`GROUT_QWEN4_MODEL`, default the RadixArk dir):
//! - constants read from the checkpoint == RESEARCH §4;
//! - `gather` bytes == the safetensors shard slices (independent parse);
//! with reference dumps (`GROUT_QWEN4_REF`, default `hf_models/qwen4_ref`):
//! - `rows` == `L1.ple.rows` and dequantized `gather` == `L1.ple.emb` for
//!   every `ops_*` dump (format: `scripts/qwen4_reference.py`).

use anyhow::{Context, Result};
use grout::qwen4::config::{EOS_TOKEN, Qwen4Config};
use grout::qwen4::engram::{EngramStore, PREFIX, TOKEN_BYTES};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::path::{Path, PathBuf};

const MULT: [i64; 3] = [23703573157769, 20109073645365, 8052911324071];
const OFF: [i64; 16] = [
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412,
    110001659, 120001912, 130002173, 140002444, 150002747,
];
const VOC: [i64; 16] = [
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247,
    10000253, 10000261, 10000271, 10000303, 10000339,
];

/// A store with RESEARCH's constants and no table (hashing only).
fn hash_only() -> EngramStore {
    EngramStore {
        files: Vec::new(),
        shards: Vec::new(),
        shard_rows: 1_250_028,
        multipliers: MULT,
        offsets: OFF,
        vocab: VOC,
        scale: 1.0,
    }
}

fn model_dir() -> Option<PathBuf> {
    let d = PathBuf::from(
        std::env::var("GROUT_QWEN4_MODEL").unwrap_or_else(|_| "/home/jason/src/hf_models/qwen4_35b_a3b_nvfp4".into()),
    );
    if d.join("model.safetensors.index.json").exists() {
        Some(d)
    } else {
        eprintln!("skipping: no checkpoint at {}", d.display());
        None
    }
}

/// Literal port of transformers' `_shift_right_ignore_eos` + forward on
/// the full history `[ctx0, ctx1, ids...]`, returning rows for `ids`.
fn reference_rows(ids: &[u32], hist: [u32; 2]) -> Vec<[u64; 16]> {
    let eos = EOS_TOKEN as i64;
    let hst: Vec<i64> = hist.iter().chain(ids).map(|&x| x as i64).collect();
    let n = hst.len();
    let eos_pos: Vec<i64> = (0..n).map(|p| if hst[p] == eos { p as i64 } else { -1 }).collect();
    let mut cummax = vec![0i64; n];
    for p in 0..n {
        cummax[p] = if p == 0 { eos_pos[0] } else { cummax[p - 1].max(eos_pos[p]) };
    }
    let shifted = |shift: usize| -> Vec<i64> {
        (0..n)
            .map(|p| {
                if shift == 0 {
                    return hst[p];
                }
                let previous_eos = if p == 0 { -1 } else { cummax[p - 1] };
                let segment_start = previous_eos + 1;
                let pos_in_seg = p as i64 - segment_start;
                let src = p as i64 - shift as i64;
                if pos_in_seg >= shift as i64 && src >= 0 { hst[src as usize] } else { eos }
            })
            .collect()
    };
    let s: Vec<Vec<i64>> = (0..3).map(shifted).collect();
    (2..n)
        .map(|p| {
            let bi = s[0][p].wrapping_mul(MULT[0]) ^ s[1][p].wrapping_mul(MULT[1]);
            let tri = bi ^ s[2][p].wrapping_mul(MULT[2]);
            std::array::from_fn(|h| {
                let mixed = if h < 8 { bi } else { tri };
                (mixed.rem_euclid(VOC[h]) + OFF[h]) as u64
            })
        })
        .collect()
}

#[test]
fn rows_match_transformers_golden() {
    let store = hash_only();
    let golden: serde_json::Value = serde_json::from_str(include_str!("../src/qwen4/testdata/engram_rows.json")).unwrap();
    for case in golden.as_array().unwrap() {
        let ids: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let want: Vec<Vec<u64>> = case["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect())
            .collect();
        let got = store.rows(&ids, [EOS_TOKEN; 2]);
        for (t, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(&g[..], &w[..], "ids {ids:?} token {t}");
        }
        assert_eq!(got.len(), want.len());
        assert_eq!(reference_rows(&ids, [EOS_TOKEN; 2]).iter().map(|r| r.to_vec()).collect::<Vec<_>>(), want);
    }
}

#[test]
fn rows_match_literal_reference_and_chunking() {
    let store = hash_only();
    let mut x = 0x1234_5678_9abc_def0u64;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for case in 0..200 {
        let n = 1 + (rnd() % 40) as usize;
        let eos_rate = [0, 5, 30, 70][case % 4];
        let tok = |r: u64| if r % 100 < eos_rate { EOS_TOKEN } else { (r >> 8) as u32 % 248_320 };
        let ids: Vec<u32> = (0..n).map(|_| tok(rnd())).collect();
        let hist = [tok(rnd()), tok(rnd())];
        let want = reference_rows(&ids, hist);
        assert_eq!(store.rows(&ids, hist), want, "case {case}: ids {ids:?} hist {hist:?}");
        // Chunked: hist of each chunk = the two tokens before it.
        let full: Vec<u32> = hist.iter().chain(&ids).copied().collect();
        let k = (rnd() % n as u64) as usize;
        let (a, b) = ids.split_at(k);
        let hb = [full[k], full[k + 1]];
        let mut got = store.rows(a, hist);
        got.extend(store.rows(b, hb));
        assert_eq!(got, want, "case {case}: split at {k}");
    }
}

/// Every shard tensor of the checkpoint, mapped independently of the store.
struct Shards {
    maps: Vec<Mmap>,
    /// (map index, offset, rows) per shard.
    loc: Vec<(usize, usize, usize)>,
}

fn shards(dir: &Path) -> Result<Shards> {
    let index: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("model.safetensors.index.json"))?)?;
    let wm = index["weight_map"].as_object().context("weight_map")?;
    let mut files: Vec<String> = Vec::new();
    let mut maps = Vec::new();
    let mut loc = Vec::new();
    for s in 0..128 {
        let name = format!("{PREFIX}.ngram_embedding.shard_{s}.weight");
        let file = wm[&name].as_str().unwrap().to_string();
        let mi = match files.iter().position(|f| *f == file) {
            Some(i) => i,
            None => {
                files.push(file.clone());
                maps.push(unsafe { Mmap::map(&std::fs::File::open(dir.join(&file))?)? });
                maps.len() - 1
            }
        };
        let st = SafeTensors::deserialize(&maps[mi])?;
        let v = st.tensor(&name)?;
        assert_eq!(v.dtype(), Dtype::F8_E4M3);
        let off = v.data().as_ptr() as usize - maps[mi].as_ptr() as usize;
        loc.push((mi, off, v.shape()[0]));
    }
    Ok(Shards { maps, loc })
}

impl Shards {
    fn row(&self, r: u64) -> &[u8] {
        let rows = self.loc[0].2 as u64;
        let (mi, off, n) = self.loc[(r / rows) as usize];
        let local = (r % rows) as usize;
        assert!(local < n);
        &self.maps[mi][off + local * 128..off + local * 128 + 128]
    }
}

#[test]
fn checkpoint_constants_and_gather_bytes() -> Result<()> {
    let Some(dir) = model_dir() else { return Ok(()) };
    let cfg = Qwen4Config::from_model_dir(&dir)?;
    let store = EngramStore::open(&dir, &cfg)?;
    assert_eq!(store.multipliers, MULT);
    assert_eq!(store.offsets, OFF);
    assert_eq!(store.vocab, VOC);
    assert_eq!(store.shard_rows, 1_250_028);
    assert_eq!(store.shards.len(), 128);
    eprintln!("engram scale {} ({} files)", store.scale(), store.files.len());
    let sh = shards(&dir)?;
    let mut x = 77u64;
    let ids: Vec<u32> = (0..1000)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if (x >> 60) == 0 { EOS_TOKEN } else { ((x >> 20) % 248_320) as u32 }
        })
        .collect();
    let hist = [17, 4242];
    let mut out = vec![0u8; ids.len() * TOKEN_BYTES];
    store.gather(&ids, hist, &mut out);
    let rows = store.rows(&ids, hist);
    for (t, r16) in rows.iter().enumerate() {
        for (h, &r) in r16.iter().enumerate() {
            let at = t * TOKEN_BYTES + h * 128;
            assert_eq!(&out[at..at + 128], sh.row(r), "token {t} head {h} row {r}");
        }
    }
    // Edge rows: first and last row of the hashed range, last table row.
    for r in [0u64, 160_003_085, 160_003_583] {
        assert_eq!(store.row_bytes(r), sh.row(r));
    }
    Ok(())
}

/// FP8 E4M3 (fn) to f32.
fn e4m3(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f32;
    if e == 0xf && b & 7 == 7 {
        return f32::NAN;
    }
    if e == 0 { s * m / 8.0 * 2f32.powi(-6) } else { s * (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

#[test]
fn rows_and_bytes_match_reference_dumps() -> Result<()> {
    let Some(dir) = model_dir() else { return Ok(()) };
    let rdir = PathBuf::from(
        std::env::var("GROUT_QWEN4_REF").unwrap_or_else(|_| "/home/jason/src/hf_models/qwen4_ref".into()),
    );
    let mut dumps: Vec<PathBuf> = match std::fs::read_dir(&rdir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join("L1.safetensors").exists() && p.join("meta.safetensors").exists())
            .collect(),
        Err(_) => Vec::new(),
    };
    dumps.sort();
    if dumps.is_empty() {
        eprintln!("skipping: no op dumps under {}", rdir.display());
        return Ok(());
    }
    let cfg = Qwen4Config::from_model_dir(&dir)?;
    let store = EngramStore::open(&dir, &cfg)?;
    for d in dumps {
        let meta_m = unsafe { Mmap::map(&std::fs::File::open(d.join("meta.safetensors"))?)? };
        let meta = SafeTensors::deserialize(&meta_m)?;
        let ids_v = meta.tensor("input_ids")?;
        let ids: Vec<u32> = ids_v.data().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect();
        let l1_m = unsafe { Mmap::map(&std::fs::File::open(d.join("L1.safetensors"))?)? };
        let l1 = SafeTensors::deserialize(&l1_m)?;
        let rows_v = l1.tensor("ple.rows")?;
        let want: Vec<u64> = rows_v.data().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u64).collect();
        let got = store.rows(&ids, [EOS_TOKEN; 2]);
        assert_eq!(want.len(), ids.len() * 16, "{}", d.display());
        for (t, r16) in got.iter().enumerate() {
            assert_eq!(&r16[..], &want[t * 16..t * 16 + 16], "{}: token {t}", d.display());
        }
        let n_eos = ids.iter().filter(|&&i| i == EOS_TOKEN).count();
        // Bytes: dequantized gather == ple.emb.
        let mut out = vec![0u8; ids.len() * TOKEN_BYTES];
        store.gather(&ids, [EOS_TOKEN; 2], &mut out);
        let emb_v = l1.tensor("ple.emb")?;
        assert_eq!(emb_v.dtype(), Dtype::F32);
        let emb: Vec<f32> = emb_v.data().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(emb.len(), out.len());
        let mut max_err = 0f32;
        for (b, e) in out.iter().zip(&emb) {
            let v = e4m3(*b) * store.scale();
            max_err = max_err.max((v - e).abs());
        }
        eprintln!("{}: {} tokens ({n_eos} EOS), rows equal, emb max abs err {max_err:e}", d.display(), ids.len());
        assert!(max_err <= 1e-6, "{}: emb max abs err {max_err}", d.display());
    }
    Ok(())
}
