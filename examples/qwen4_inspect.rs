//! Qwen4 checkpoint inventory (CPU only, PLAN §3 Phase 0 item 2): diffs the
//! safetensors headers of a RadixArk NVFP4 (or BF16) checkpoint against the
//! tensor list of RESEARCH §4 and reports
//! - missing / unexpected / mis-shaped / unexpected-dtype tensors (the
//!   skipped `mtp.*` and `model.visual.*` are only counted);
//! - whether gate and up `weight_scale_2` (and `input_scale`) are equal per
//!   expert (sets the `g13 [E, 2]` use);
//! - whether bf16 → f16 is lossless for the tensors stored f16 on the GPU
//!   (router, shared-expert gate, indexer, PLE key/value, embedding);
//! - the engram hash constants (i64) against RESEARCH's values.
//!
//! ```text
//! cargo run --release --example qwen4_inspect -- /home/jason/src/hf_models/qwen4_35b_a3b_nvfp4
//! ```

use anyhow::{Context, Result, bail};
use cutile::core::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

const L: usize = 40;
const E: usize = 256;

fn is_qsa(l: usize) -> bool {
    l % 4 == 3
}

/// (name, dtype, shape) RESEARCH §4 expects. `nvfp4`: per-expert NVFP4
/// tensors, else the BF16 fused `gate_up_proj` / `down_proj`.
fn expected(nvfp4: bool) -> Vec<(String, Dtype, Vec<usize>)> {
    use Dtype::*;
    let mut v: Vec<(String, Dtype, Vec<usize>)> = Vec::new();
    let mut add = |n: String, d: Dtype, s: &[usize]| v.push((n, d, s.to_vec()));
    let p = "model.language_model";
    add(format!("{p}.embed_tokens.weight"), BF16, &[248320, 2048]);
    add("lm_head.weight".into(), BF16, &[248320, 2048]);
    let hc = |add: &mut dyn FnMut(String, Dtype, &[usize]), pre: String, inject: bool| {
        add(format!("{pre}.hc_norm.weight"), BF16, &[8192]);
        add(format!("{pre}.input_mix_weight_down.weight"), BF16, &[256, 8192]);
        add(format!("{pre}.input_mix_weight_up.weight"), BF16, &[8192, 256]);
        if inject {
            add(format!("{pre}.block_inject_weight.weight"), BF16, &[4, 8192]);
        }
    };
    hc(&mut add, format!("{p}.hyper_connection_mixer"), false);
    for l in 0..L {
        let lp = format!("{p}.layers.{l}");
        hc(&mut add, format!("{lp}.attn_hyper_connection"), true);
        hc(&mut add, format!("{lp}.mlp_hyper_connection"), true);
        add(format!("{lp}.mlp.gate.weight"), BF16, &[256, 2048]);
        add(format!("{lp}.mlp.shared_expert.gate_proj.weight"), BF16, &[512, 2048]);
        add(format!("{lp}.mlp.shared_expert.up_proj.weight"), BF16, &[512, 2048]);
        add(format!("{lp}.mlp.shared_expert.down_proj.weight"), BF16, &[2048, 512]);
        add(format!("{lp}.mlp.shared_expert_gate.weight"), BF16, &[1, 2048]);
        if nvfp4 {
            for e in 0..E {
                let ep = format!("{lp}.mlp.experts.{e}");
                for g in ["gate_proj", "up_proj"] {
                    add(format!("{ep}.{g}.weight"), U8, &[512, 1024]);
                    add(format!("{ep}.{g}.weight_scale"), F8_E4M3, &[512, 128]);
                    add(format!("{ep}.{g}.weight_scale_2"), F32, &[]);
                    add(format!("{ep}.{g}.input_scale"), F32, &[]);
                }
                add(format!("{ep}.down_proj.weight"), U8, &[2048, 256]);
                add(format!("{ep}.down_proj.weight_scale"), F8_E4M3, &[2048, 32]);
                add(format!("{ep}.down_proj.weight_scale_2"), F32, &[]);
                add(format!("{ep}.down_proj.input_scale"), F32, &[]);
            }
        } else {
            add(format!("{lp}.mlp.experts.gate_up_proj"), BF16, &[256, 1024, 2048]);
            add(format!("{lp}.mlp.experts.down_proj"), BF16, &[256, 2048, 512]);
        }
        if is_qsa(l) {
            let a = format!("{lp}.self_attn");
            add(format!("{a}.q_proj.weight"), BF16, &[8192, 2048]);
            add(format!("{a}.k_proj.weight"), BF16, &[512, 2048]);
            add(format!("{a}.v_proj.weight"), BF16, &[512, 2048]);
            add(format!("{a}.o_proj.weight"), BF16, &[2048, 4096]);
            add(format!("{a}.q_norm.weight"), BF16, &[256]);
            add(format!("{a}.k_norm.weight"), BF16, &[256]);
            add(format!("{a}.indexer.index_qk_proj.weight"), BF16, &[640, 2048]);
            add(format!("{a}.indexer.q_layernorm.weight"), BF16, &[128]);
            add(format!("{a}.indexer.k_layernorm.weight"), BF16, &[128]);
        } else {
            let a = format!("{lp}.linear_attn");
            add(format!("{a}.in_proj_qkv.weight"), BF16, &[8192, 2048]);
            add(format!("{a}.in_proj_z.weight"), BF16, &[4096, 2048]);
            add(format!("{a}.in_proj_b.weight"), BF16, &[32, 2048]);
            add(format!("{a}.in_proj_a.weight"), BF16, &[32, 2048]);
            add(format!("{a}.conv1d.weight"), BF16, &[8192, 1, 4]);
            add(format!("{a}.dt_bias"), BF16, &[32]);
            add(format!("{a}.A_log"), BF16, &[32]);
            add(format!("{a}.norm.weight"), BF16, &[128]);
            add(format!("{a}.out_proj.weight"), BF16, &[2048, 4096]);
        }
        if l == 1 {
            let pp = format!("{lp}.ple");
            let pe = format!("{pp}.ple_embedding");
            for s in 0..128 {
                add(
                    format!("{pe}.ngram_embedding.shard_{s}.weight"),
                    if nvfp4 { F8_E4M3 } else { BF16 },
                    &[1250028, 128],
                );
            }
            if nvfp4 {
                add(format!("{pe}.ngram_embedding.weight_scale"), F32, &[1]);
            }
            add(format!("{pe}.layer_multipliers"), I64, &[3]);
            add(format!("{pe}.ngram_heads_offsets"), I64, &[16]);
            add(format!("{pe}.ngram_heads_vocab_sizes"), I64, &[16]);
            add(format!("{pp}.key_proj.weight"), BF16, &[8192, 2048]);
            add(format!("{pp}.value_proj.weight"), BF16, &[2048, 2048]);
            add(format!("{pp}.norm_key.weight"), BF16, &[8192]);
            add(format!("{pp}.norm_query.weight"), BF16, &[8192]);
            add(format!("{pp}.norm_conv.weight"), BF16, &[8192]);
            add(format!("{pp}.conv1d.weight"), BF16, &[8192, 1, 4]);
        }
    }
    v
}

const MULT: [i64; 3] = [23703573157769, 20109073645365, 8052911324071];
const OFF: [i64; 16] = [
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412,
    110001659, 120001912, 130002173, 140002444, 150002747,
];
const VOC: [i64; 16] = [
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247,
    10000253, 10000261, 10000271, 10000303, 10000339,
];

fn scalar_f32(v: &TensorView) -> Result<f32> {
    let d = v.data();
    match v.dtype() {
        Dtype::F32 => Ok(f32::from_le_bytes(d[..4].try_into()?)),
        Dtype::BF16 => Ok(bf16::from_le_bytes(d[..2].try_into()?).to_f32()),
        other => bail!("scalar of dtype {other:?}"),
    }
}

fn i64s(v: &TensorView) -> Result<Vec<i64>> {
    anyhow::ensure!(v.dtype() == Dtype::I64, "expected I64, got {:?}", v.dtype());
    Ok(v.data().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
}

/// bf16 → f16 conversion statistics of one tensor.
#[derive(Default, Clone, Copy)]
struct F16Stat {
    n: usize,
    lossy: usize,
    overflow: usize,
    flushed: usize,
    max_abs: f32,
    min_nz: f32,
    max_rel: f32,
    max_err: f32,
}

fn f16_stat(v: &TensorView) -> Result<F16Stat> {
    anyhow::ensure!(v.dtype() == Dtype::BF16, "expected BF16, got {:?}", v.dtype());
    let z = F16Stat { min_nz: f32::INFINITY, ..Default::default() };
    Ok(v.data()
        .par_chunks(1 << 16)
        .map(|c| {
            let mut s = z;
            for b in c.chunks_exact(2) {
                let x = bf16::from_le_bytes([b[0], b[1]]).to_f32();
                let h = f16::from_f32(x).to_f32();
                s.n += 1;
                let a = x.abs();
                s.max_abs = s.max_abs.max(a);
                if a > 0.0 {
                    s.min_nz = s.min_nz.min(a);
                }
                if h != x {
                    s.lossy += 1;
                    if h.is_infinite() {
                        s.overflow += 1;
                    } else if h == 0.0 {
                        s.flushed += 1;
                    } else {
                        s.max_rel = s.max_rel.max(((h - x) / x).abs());
                    }
                    if h.is_finite() {
                        s.max_err = s.max_err.max((h - x).abs());
                    }
                }
            }
            s
        })
        .reduce(
            || z,
            |a, b| F16Stat {
                n: a.n + b.n,
                lossy: a.lossy + b.lossy,
                overflow: a.overflow + b.overflow,
                flushed: a.flushed + b.flushed,
                max_abs: a.max_abs.max(b.max_abs),
                min_nz: a.min_nz.min(b.min_nz),
                max_rel: a.max_rel.max(b.max_rel),
                max_err: a.max_err.max(b.max_err),
            },
        ))
}

const ROW_BYTES: usize = 128;
const SHARD_ROWS: u64 = 1_250_028;

/// Pages of `path` resident in the page cache, and the page count.
fn residency(path: &std::path::Path) -> Result<(usize, usize)> {
    let f = std::fs::File::open(path)?;
    let m = unsafe { Mmap::map(&f)? };
    let pages = m.len().div_ceil(4096);
    let mut v = vec![0u8; pages];
    let r = unsafe { libc::mincore(m.as_ptr() as *mut libc::c_void, m.len(), v.as_mut_ptr()) };
    anyhow::ensure!(r == 0, "mincore failed");
    Ok((v.iter().filter(|b| **b & 1 == 1).count(), pages))
}

/// Drops `path`'s clean, unmapped pages from the page cache.
fn evict(path: &std::path::Path) -> Result<()> {
    use std::os::fd::AsRawFd;
    let f = std::fs::File::open(path)?;
    let r = unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    anyhow::ensure!(r == 0, "posix_fadvise: {r}");
    Ok(())
}

fn pct(v: &mut [f64]) -> (f64, f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    (q(0.5), q(0.9), q(0.99), v.iter().sum::<f64>() / v.len() as f64)
}

/// PLAN §2b engram latency probe: `n` random 128-byte rows from the table
/// shards of one checkpoint file (the smallest holding any), cold (file
/// evicted first) and warm, through `pread` and through an mmap with and
/// without MADV_RANDOM; then a parallel cold gather of a prefill chunk's
/// worth of rows (2048 tokens x 16).
fn engram_probe(dir: &std::path::Path, files: &[String], locs: &[(usize, u64)]) -> Result<()> {
    use std::os::unix::fs::FileExt;
    use std::time::Instant;
    let n: usize = std::env::args()
        .skip_while(|a| a != "--engram-probe")
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(10_000);
    // The file holding table shards with the fewest bytes.
    let mut cands: Vec<usize> = locs.iter().map(|l| l.0).collect();
    cands.sort();
    cands.dedup();
    let fi = *cands
        .iter()
        .min_by_key(|&&i| std::fs::metadata(dir.join(&files[i])).map(|m| m.len()).unwrap_or(u64::MAX))
        .unwrap();
    let path = dir.join(&files[fi]);
    let shards: Vec<u64> = locs.iter().filter(|l| l.0 == fi).map(|l| l.1).collect();
    println!(
        "engram probe: {} ({} table shards, {:.2} GB), {n} random {ROW_BYTES}-byte rows per pass",
        files[fi],
        shards.len(),
        std::fs::metadata(&path)?.len() as f64 * 1e-9
    );
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut offsets = |k: usize| -> Vec<u64> {
        (0..k)
            .map(|_| {
                let s = shards[(rand() % shards.len() as u64) as usize];
                s + (rand() % SHARD_ROWS) * ROW_BYTES as u64
            })
            .collect()
    };
    let report = |label: &str, lat: &mut Vec<f64>, total: f64| {
        let (p50, p90, p99, mean) = pct(lat);
        println!(
            "  {label:<34} p50 {p50:7.1} us  p90 {p90:7.1}  p99 {p99:7.1}  mean {mean:7.1}  ({:.2} s total)",
            total
        );
    };
    let file = std::fs::File::open(&path)?;
    let mut sink = 0u64;
    let mut buf = [0u8; ROW_BYTES];
    evict(&path)?;
    let (r, p) = residency(&path)?;
    println!("  evicted: {r}/{p} pages resident");
    // Warm re-reads the cold pass's rows.
    let offs = offsets(n);
    for label in ["pread cold", "pread warm (same rows)"] {
        let t0 = Instant::now();
        let mut lat = Vec::with_capacity(n);
        for &o in &offs {
            let t = Instant::now();
            file.read_exact_at(&mut buf, o)?;
            lat.push(t.elapsed().as_secs_f64() * 1e6);
            sink += buf[0] as u64;
        }
        report(label, &mut lat, t0.elapsed().as_secs_f64());
    }
    let (r, p) = residency(&path)?;
    println!("  after pread passes: {r}/{p} pages resident ({:.1} pages per read)", r as f64 / n as f64);
    for random in [false, true] {
        evict(&path)?;
        let (r0, _) = residency(&path)?;
        let m = unsafe { Mmap::map(&file)? };
        if random {
            m.advise(memmap2::Advice::Random)?;
        }
        let offs = offsets(n);
        let mut lat = Vec::with_capacity(n);
        let t0 = Instant::now();
        for &o in &offs {
            let t = Instant::now();
            let row = &m[o as usize..o as usize + ROW_BYTES];
            sink += std::hint::black_box(row).iter().map(|&b| b as u64).sum::<u64>();
            lat.push(t.elapsed().as_secs_f64() * 1e6);
        }
        let total = t0.elapsed().as_secs_f64();
        let adv = if random { "MADV_RANDOM" } else { "default" };
        report(&format!("mmap {adv} cold"), &mut lat, total);
        let (r1, _) = residency(&path)?;
        println!("    (resident before {r0}, after {r1}: {:.1} pages per read)", (r1 - r0) as f64 / n as f64);
        let mut lat = Vec::with_capacity(n);
        let t0 = Instant::now();
        for &o in &offs {
            let t = Instant::now();
            let row = &m[o as usize..o as usize + ROW_BYTES];
            sink += std::hint::black_box(row).iter().map(|&b| b as u64).sum::<u64>();
            lat.push(t.elapsed().as_secs_f64() * 1e6);
        }
        report(&format!("mmap {adv} warm (same rows)"), &mut lat, t0.elapsed().as_secs_f64());
    }
    // A prefill chunk: 2048 tokens x 16 rows gathered with rayon, cold.
    for threads in [8usize, 32] {
        evict(&path)?;
        let m = unsafe { Mmap::map(&file)? };
        m.advise(memmap2::Advice::Random)?;
        let offs = offsets(2048 * 16);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
        let t0 = Instant::now();
        let s: u64 = pool.install(|| {
            offs.par_iter().map(|&o| m[o as usize..o as usize + ROW_BYTES].iter().map(|&b| b as u64).sum::<u64>()).sum()
        });
        sink += s;
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "  parallel cold gather, {threads} threads, MADV_RANDOM mmap: {} rows in {:.1} ms ({:.0} K rows/s)",
            offs.len(),
            dt * 1e3,
            offs.len() as f64 / dt * 1e-3
        );
        let t0 = Instant::now();
        let s: u64 = pool.install(|| {
            offs.par_iter().map(|&o| m[o as usize..o as usize + ROW_BYTES].iter().map(|&b| b as u64).sum::<u64>()).sum()
        });
        sink += s;
        println!("    warm repeat: {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
    }
    evict(&path)?;
    std::hint::black_box(sink);
    Ok(())
}

fn main() -> Result<()> {
    let dir = PathBuf::from(std::env::args().nth(1).context("usage: qwen4_inspect <model dir>")?);
    let index: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("model.safetensors.index.json"))?)?;
    let mut files: Vec<String> = index["weight_map"]
        .as_object()
        .context("weight_map")?
        .values()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    files.sort();
    files.dedup();
    let maps: Vec<Mmap> = files
        .iter()
        .map(|f| {
            let file = std::fs::File::open(dir.join(f)).with_context(|| f.clone())?;
            Ok(unsafe { Mmap::map(&file)? })
        })
        .collect::<Result<_>>()?;
    let mut views: HashMap<String, TensorView> = HashMap::new();
    for (f, m) in files.iter().zip(&maps) {
        let st = SafeTensors::deserialize(m).with_context(|| f.clone())?;
        for (n, v) in st.tensors() {
            views.insert(n, v);
        }
    }
    let nvfp4 = views.keys().any(|k| k.ends_with(".weight_scale_2"));
    println!("{}: {} tensors in {} files ({})", dir.display(), views.len(), files.len(), if nvfp4 {
        "NVFP4"
    } else {
        "BF16"
    });
    if std::env::args().any(|a| a == "--engram-probe") {
        // (file index, byte offset) of each table shard, then unmap
        // everything: posix_fadvise(DONTNEED) skips mapped pages.
        let locs: Vec<(usize, u64)> = (0..128)
            .map(|s| {
                let v = &views[&format!(
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
                )];
                let a = v.data().as_ptr() as usize;
                let (i, m) = maps
                    .iter()
                    .enumerate()
                    .find(|(_, m)| a >= m.as_ptr() as usize && a < m.as_ptr() as usize + m.len())
                    .unwrap();
                (i, (a - m.as_ptr() as usize) as u64)
            })
            .collect();
        drop(views);
        drop(maps);
        return engram_probe(&dir, &files, &locs);
    }

    // ---- Inventory diff -------------------------------------------------
    let want = expected(nvfp4);
    let mut missing = Vec::new();
    let mut bad_shape = Vec::new();
    let mut bad_dtype: BTreeMap<String, (Dtype, Dtype, usize)> = BTreeMap::new();
    let pattern = |n: &str| {
        n.split('.').map(|s| if s.parse::<usize>().is_ok() { "N" } else { s }).collect::<Vec<_>>().join(".")
    };
    for (n, d, s) in &want {
        match views.get(n) {
            None => missing.push(n.clone()),
            Some(v) => {
                if v.shape() != s.as_slice() {
                    bad_shape.push(format!("{n}: {:?} (expected {s:?})", v.shape()));
                }
                if v.dtype() != *d {
                    bad_dtype.entry(pattern(n)).or_insert((v.dtype(), *d, 0)).2 += 1;
                }
            }
        }
    }
    let want_names: std::collections::HashSet<&str> = want.iter().map(|w| w.0.as_str()).collect();
    let (mut mtp, mut visual) = (0usize, 0usize);
    let mut extra: BTreeMap<String, usize> = BTreeMap::new();
    for n in views.keys() {
        if want_names.contains(n.as_str()) {
            continue;
        }
        if n.starts_with("mtp.") {
            mtp += 1;
        } else if n.starts_with("model.visual.") {
            visual += 1;
        } else {
            *extra.entry(pattern(n)).or_default() += 1;
        }
    }
    println!("expected {} text tensors; skipped: {mtp} mtp.*, {visual} model.visual.*", want.len());
    println!("missing: {}", missing.len());
    for n in missing.iter().take(20) {
        println!("  MISSING {n}");
    }
    println!("unexpected (patterns): {}", extra.len());
    for (n, c) in &extra {
        println!("  EXTRA {c} x {n}");
    }
    println!("shape mismatches: {}", bad_shape.len());
    for s in bad_shape.iter().take(20) {
        println!("  SHAPE {s}");
    }
    println!("dtype differences (patterns): {}", bad_dtype.len());
    for (n, (got, exp, c)) in &bad_dtype {
        println!("  DTYPE {c} x {n}: {got:?} (expected {exp:?})");
    }

    // ---- Engram constants ------------------------------------------------
    let pe = "model.language_model.layers.1.ple.ple_embedding";
    let m = i64s(&views[&format!("{pe}.layer_multipliers")])?;
    let o = i64s(&views[&format!("{pe}.ngram_heads_offsets")])?;
    let vs = i64s(&views[&format!("{pe}.ngram_heads_vocab_sizes")])?;
    println!(
        "engram constants: multipliers {} RESEARCH, offsets {}, vocab sizes {}",
        if m == MULT { "==" } else { "!=" },
        if o == OFF { "==" } else { "!=" },
        if vs == VOC { "==" } else { "!=" }
    );
    if m != MULT || o != OFF || vs != VOC {
        println!("  multipliers {m:?}\n  offsets {o:?}\n  vocab {vs:?}");
    }
    let total: i64 = vs.iter().sum();
    let max_row = o.iter().zip(&vs).map(|(a, b)| a + b).max().unwrap();
    println!(
        "  sum of vocab sizes {total}; highest row + 1 = {max_row}; table rows 128 x 1250028 = {}",
        128 * 1250028
    );
    let max_prod = m.iter().map(|&x| x as i128 * 248320).max().unwrap();
    println!("  max multiplier x vocab = {max_prod} (< 2^63: {})", max_prod < (1i128 << 63));
    if let Some(v) = views.get(&format!("{pe}.ngram_embedding.weight_scale")) {
        println!("  ngram_embedding.weight_scale {:?} {:?} = {}", v.dtype(), v.shape(), scalar_f32(v)?);
    }

    // ---- Expert global scales --------------------------------------------
    if nvfp4 {
        let (mut eq, mut eq_in, mut n) = (0usize, 0usize, 0usize);
        let mut ratio_max = 1f32;
        let (mut gmin, mut gmax) = (f32::INFINITY, 0f32);
        let mut per_layer_neq = vec![0usize; L];
        for l in 0..L {
            for e in 0..E {
                let ep = format!("model.language_model.layers.{l}.mlp.experts.{e}");
                let g = scalar_f32(&views[&format!("{ep}.gate_proj.weight_scale_2")])?;
                let u = scalar_f32(&views[&format!("{ep}.up_proj.weight_scale_2")])?;
                let d = scalar_f32(&views[&format!("{ep}.down_proj.weight_scale_2")])?;
                let gi = scalar_f32(&views[&format!("{ep}.gate_proj.input_scale")])?;
                let ui = scalar_f32(&views[&format!("{ep}.up_proj.input_scale")])?;
                n += 1;
                if g.to_bits() == u.to_bits() {
                    eq += 1;
                } else {
                    per_layer_neq[l] += 1;
                    ratio_max = ratio_max.max((g / u).max(u / g));
                }
                if gi.to_bits() == ui.to_bits() {
                    eq_in += 1;
                }
                for x in [g, u, d] {
                    gmin = gmin.min(x);
                    gmax = gmax.max(x);
                }
            }
        }
        println!(
            "weight_scale_2: gate == up for {eq}/{n} experts (max ratio {ratio_max:.4}); input_scale gate == up \
             {eq_in}/{n}; all weight_scale_2 in [{gmin:.3e}, {gmax:.3e}]"
        );
        let nz: Vec<String> =
            per_layer_neq.iter().enumerate().filter(|(_, c)| **c > 0).map(|(l, c)| format!("L{l}:{c}")).collect();
        if !nz.is_empty() {
            println!("  unequal per layer: {}", nz.join(" "));
        }
    }

    // ---- bf16 -> f16 for the f16-on-GPU tensors ---------------------------
    let mut groups: Vec<(String, Vec<String>)> = vec![
        ("router mlp.gate".into(), (0..L).map(|l| format!("model.language_model.layers.{l}.mlp.gate.weight")).collect()),
        (
            "shared_expert_gate".into(),
            (0..L).map(|l| format!("model.language_model.layers.{l}.mlp.shared_expert_gate.weight")).collect(),
        ),
        (
            "indexer index_qk_proj".into(),
            (0..L)
                .filter(|&l| is_qsa(l))
                .map(|l| format!("model.language_model.layers.{l}.self_attn.indexer.index_qk_proj.weight"))
                .collect(),
        ),
        ("PLE key_proj".into(), vec!["model.language_model.layers.1.ple.key_proj.weight".into()]),
        ("PLE value_proj".into(), vec!["model.language_model.layers.1.ple.value_proj.weight".into()]),
        ("embed_tokens".into(), vec!["model.language_model.embed_tokens.weight".into()]),
    ];
    if std::env::args().any(|a| a == "--all-dense") {
        // Every other BF16 text tensor too (Q8_0 / f32 on the GPU), for range.
        let mut rest: Vec<String> = views
            .iter()
            .filter(|(n, v)| {
                v.dtype() == Dtype::BF16
                    && !n.starts_with("mtp.")
                    && !n.starts_with("model.visual.")
                    && !groups.iter().any(|g| g.1.contains(n))
            })
            .map(|(n, _)| n.clone())
            .collect();
        rest.sort();
        groups.push(("other bf16 text tensors".into(), rest));
    }
    println!("bf16 -> f16 (tensors stored f16 on the GPU):");
    for (label, names) in &groups {
        let mut agg = F16Stat { min_nz: f32::INFINITY, ..Default::default() };
        let mut worst = String::new();
        for n in names {
            let s = f16_stat(&views[n])?;
            if s.lossy > 0 && worst.is_empty() {
                worst = n.clone();
            }
            agg.n += s.n;
            agg.lossy += s.lossy;
            agg.overflow += s.overflow;
            agg.flushed += s.flushed;
            agg.max_abs = agg.max_abs.max(s.max_abs);
            agg.min_nz = agg.min_nz.min(s.min_nz);
            agg.max_rel = agg.max_rel.max(s.max_rel);
            agg.max_err = agg.max_err.max(s.max_err);
        }
        println!(
            "  {label}: {} tensors, {} values, |v| in [{:.3e}, {:.3e}], lossy {} (overflow {}, flushed to 0 {}, \
             max rel err of the rest {:.2e}, max abs err {:.1e}){}",
            names.len(),
            agg.n,
            agg.min_nz,
            agg.max_abs,
            agg.lossy,
            agg.overflow,
            agg.flushed,
            agg.max_rel,
            agg.max_err,
            if worst.is_empty() { String::new() } else { format!("; first lossy: {worst}") }
        );
    }
    Ok(())
}
