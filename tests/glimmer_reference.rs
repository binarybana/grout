//! Gate G1: the engine in `Reference` arithmetic against the Python oracle's dumps
//! (`scripts/glimmer_reference.py`, REFERENCE.md "Dumps"), plus the execution-partitioning checks (G3) that need real
//! weights. Needs the NVFP4 checkpoint (`GROUT_GLIMMER_DIR`) and the dumps (`GROUT_GLIMMER_REF`, default
//! `../hf_models/muse_glimmer_ref`); skips with a message otherwise.
//!
//! One process loads the model once and runs everything:
//! `gpu-run -m "glimmer G1" -M 12 -- <test binary> --nocapture --test-threads 1`.

use anyhow::{Context as _, Result, ensure};
use grout::glimmer::config::*;
use grout::glimmer::engine::{BlockKind, BlockOpts, EmbedOverride, Engine, EngineOptions, ProbeT, argmax, read_into};
use grout::glimmer::weights::test_checkpoint;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::path::PathBuf;

const KL_MEAN: f64 = 1e-3;
const TOP1: f64 = 0.99;
const NEAR_TIE: f32 = 0.1;
const LAYER_REL: f64 = 2e-2;

fn ref_dir() -> PathBuf {
    PathBuf::from(std::env::var("GROUT_GLIMMER_REF").unwrap_or_else(|_| "../hf_models/muse_glimmer_ref".into())).join("text")
}

struct Dump {
    map: Mmap,
}

impl Dump {
    fn open(name: &str) -> Option<Self> {
        let p = ref_dir().join(format!("{name}.safetensors"));
        let Ok(f) = std::fs::File::open(&p) else {
            eprintln!("SKIP: no reference dump {}", p.display());
            return None;
        };
        Some(Self { map: unsafe { Mmap::map(&f) }.ok()? })
    }

    fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let st = SafeTensors::deserialize(&self.map)?;
        let t = st.tensor(name).with_context(|| name.to_string())?;
        let b = t.data();
        Ok(match t.dtype() {
            Dtype::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            Dtype::F16 => b.chunks_exact(2).map(|c| cutile::core::f16::from_le_bytes(c.try_into().unwrap()).to_f32()).collect(),
            d => anyhow::bail!("{name}: dtype {d:?}"),
        })
    }

    fn ids(&self, name: &str) -> Result<Vec<u32>> {
        let st = SafeTensors::deserialize(&self.map)?;
        let t = st.tensor(name).with_context(|| name.to_string())?;
        ensure!(t.dtype() == Dtype::I64, "{name}: {:?}", t.dtype());
        Ok(t.data().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect())
    }
}

fn log_softmax(v: &[f32]) -> Vec<f64> {
    let m = v.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    let z = v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
    v.iter().map(|&x| x as f64 - z).collect()
}

/// KL(reference || ours), full vocabulary.
fn kl(reference: &[f32], ours: &[f32]) -> f64 {
    let (p, q) = (log_softmax(reference), log_softmax(ours));
    p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum()
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let n: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (d / n.max(1e-30)).sqrt()
}

fn top2_gap(v: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &x in v {
        if x > a {
            (a, b) = (x, a);
        } else if x > b {
            b = x;
        }
    }
    a - b
}

/// KL / top-1 of logits rows against reference rows.
#[derive(Default)]
struct LogitStats {
    kl: Vec<f64>,
    miss: Vec<f32>,
}

impl LogitStats {
    fn add(&mut self, reference: &[f32], ours: &[f32]) {
        self.kl.push(kl(reference, ours));
        if argmax(reference) != argmax(ours) {
            self.miss.push(top2_gap(reference));
        }
    }

    fn mean(&self) -> f64 {
        self.kl.iter().sum::<f64>() / self.kl.len().max(1) as f64
    }

    fn report(&self, what: &str) -> Vec<String> {
        let max = self.kl.iter().fold(0f64, |a, &b| a.max(b));
        let agree = 1.0 - self.miss.len() as f64 / self.kl.len() as f64;
        println!("{what}: rows {}, KL mean {:.3e} max {max:.3e}, top-1 {:.2}% (gaps at misses {:?})", self.kl.len(), self.mean(), agree * 100.0, self.miss);
        let mut bad = Vec::new();
        if !(self.mean() <= KL_MEAN) {
            bad.push(format!("{what}: mean KL {:.3e}", self.mean()));
        }
        // One miss is always allowed at a near-tie: 99% of a few dozen rows is less than one row.
        if agree < TOP1 && self.miss.len() > 1 {
            bad.push(format!("{what}: top-1 {agree:.4}"));
        }
        if self.miss.iter().any(|&g| g >= NEAR_TIE) {
            bad.push(format!("{what}: top-1 miss away from a near-tie: {:?}", self.miss));
        }
        bad
    }
}

/// Copies the live `rows` (absolute) of a probe tensor with `w` columns, columns `c0..c0 + n`.
fn grab(e: &std::sync::Arc<cutile::cuda_core::Stream>, p: &ProbeT, w: usize, c0: usize, n: usize, r: usize) -> Result<Vec<f32>> {
    let mut v = vec![0f32; n];
    match p {
        ProbeT::F32(t) => read_into(e, t, r * w + c0, &mut v)?,
        ProbeT::F16(t) => {
            let mut h = vec![cutile::core::f16::ZERO; n];
            read_into(e, t, r * w + c0, &mut h)?;
            v.iter_mut().zip(h).for_each(|(a, b)| *a = b.to_f32());
        }
    }
    Ok(v)
}

/// Prefill of one dump: per-layer residuals and logits at the sampled rows. Returns failures.
fn check_prompt(e: &mut Engine, name: &str, d: &Dump) -> Result<Vec<String>> {
    let (ids, rows) = (d.ids("input_ids")?, d.ids("rows")?);
    let rows: Vec<usize> = rows.iter().map(|&r| r as usize).collect();
    let mut bad = Vec::new();
    let layers = e.weights.layers.len();
    let hidden: Vec<Vec<f32>> = (0..layers).map(|l| d.f32(&format!("hidden.{l}"))).collect::<Result<_>>()?;
    let embed = d.f32("embed_norm")?;
    let want_logits = d.f32("logits")?;
    // Intermediate tensors of layers 0 and 3: (probe, columns, first column, dump name).
    let parts: &[(&str, usize, usize, &str, usize)] = &[
        ("input_norm", HIDDEN, 0, "input_norm", HIDDEN),
        ("qkvg", QKVG_ROWS, QKVG_Q0, "q", Q_WIDTH),
        ("qkvg", QKVG_ROWS, QKVG_K0, "k", KV_WIDTH),
        ("qkvg", QKVG_ROWS, QKVG_V0, "v", KV_WIDTH),
        ("qkvg", QKVG_ROWS, QKVG_G0, "gate", Q_WIDTH),
        ("attn_gated", Q_WIDTH, 0, "attn_gated", Q_WIDTH),
        ("o", HIDDEN, 0, "o", HIDDEN),
        ("resid_mid", HIDDEN, 0, "resid_mid", HIDDEN),
        ("pre_ff_norm", HIDDEN, 0, "pre_ff_norm", HIDDEN),
        ("mlp_gate_up", 2 * INTER, 0, "mlp_gate", INTER),
        ("mlp_gate_up", 2 * INTER, INTER, "mlp_up", INTER),
        ("down_in", INTER, 0, "down_in", INTER),
        ("down", HIDDEN, 0, "down", HIDDEN),
    ];
    let mut ops: Vec<(String, Vec<f32>, f64)> = Vec::new();
    for l in [0usize, 3] {
        for p in parts {
            ops.push((format!("L{l}.{}", p.3), d.f32(&format!("L{l}.{}", p.3))?, 0.0));
        }
    }
    // Worst and summed relative L2 per layer (index 0 = embedding).
    let mut worst = vec![(0f64, 0usize); layers + 1];
    let mut sum = vec![0f64; layers + 1];
    let mut stats = LogitStats::default();
    e.reset();
    let stream = e.stream().clone();
    let chunk = e.chunk();
    for c in ids.chunks(chunk) {
        let pos0 = e.len();
        let live: Vec<(usize, usize)> = rows.iter().enumerate().filter(|(_, r)| (pos0..pos0 + c.len()).contains(r)).map(|(i, &r)| (i, r)).collect();
        {
            let mut probe = |l: usize, what: &str, p: ProbeT| -> Result<()> {
                let li = match what {
                    "embed_norm" => Some((0, &embed)),
                    "hidden" => Some((l + 1, &hidden[l])),
                    _ => None,
                };
                if let Some((li, want)) = li {
                    for &(i, r) in &live {
                        let g = grab(&stream, &p, HIDDEN, 0, HIDDEN, r - pos0)?;
                        let x = rel(&g, &want[i * HIDDEN..(i + 1) * HIDDEN]);
                        sum[li] += x;
                        if x > worst[li].0 || x.is_nan() {
                            worst[li] = (x, r);
                        }
                    }
                } else if l == 0 || l == 3 {
                    for (pi, &(pn, w, c0, _, n)) in parts.iter().enumerate() {
                        if pn == what {
                            let o = &mut ops[(l / 3) * parts.len() + pi];
                            for &(i, r) in &live {
                                let g = grab(&stream, &p, w, c0, n, r - pos0)?;
                                o.2 = o.2.max(rel(&g, &o.1[i * n..(i + 1) * n]));
                            }
                        }
                    }
                }
                Ok(())
            };
            e.forward_block(c, BlockKind::Prefill, &mut BlockOpts { probe: Some(&mut probe), ..Default::default() })?;
        }
        e.commit(c.len())?;
        for &(i, r) in &live {
            let g = e.read_logits(r - pos0, 1)?;
            stats.add(&want_logits[i * VOCAB..(i + 1) * VOCAB], &g);
        }
    }
    println!("== {name}: {} tokens, {} sampled rows, chunk {chunk}", ids.len(), rows.len());
    for (n, _, x) in &ops {
        print!("{n} {x:.1e}  ");
    }
    println!();
    for l in [0, 1, 2, 4, 8, 16, 24, 32, 40, 48, 52] {
        if l <= layers {
            print!("h{} {:.1e}/{:.1e}@{}  ", l as i64 - 1, sum[l] / rows.len() as f64, worst[l].0, worst[l].1);
        }
    }
    println!("(mean / worst @ row)");
    for (l, w) in worst.iter().enumerate() {
        if !(w.0 <= LAYER_REL) {
            bad.push(format!("{name}: layer {} relative L2 {:.3e} at row {} (mean {:.3e})", l as i64 - 1, w.0, w.1, sum[l] / rows.len() as f64));
        }
    }
    bad.extend(stats.report(&format!("{name} prefill")));
    // Greedy continuation, teacher-forced with the oracle's tokens.
    let (gen_ids, gen_logits) = (d.ids("gen_tokens")?, d.f32("gen_logits")?);
    let mut st = LogitStats::default();
    for (i, &id) in gen_ids.iter().enumerate() {
        st.add(&gen_logits[i * VOCAB..(i + 1) * VOCAB], &e.last_logits()?);
        if i + 1 < gen_ids.len() {
            e.decode(id)?;
        }
    }
    bad.extend(st.report(&format!("{name} decode")));
    Ok(bad)
}

/// Partitioning: the same prompt in other chunk sizes against one reference run. Prints the drift; fails past G1's KL.
fn check_chunks(e: &mut Engine, weights_opts: &EngineOptions, d: &Dump) -> Result<Vec<String>> {
    let ids = d.ids("input_ids")?;
    let tail = 40.min(ids.len());
    let run = |e: &mut Engine, chunk: usize| -> Result<Vec<f32>> {
        e.reset();
        let mut out = Vec::new();
        for c in ids.chunks(chunk) {
            let pos0 = e.forward_block(c, BlockKind::Prefill, &mut BlockOpts::default())?;
            e.commit(c.len())?;
            let first = (ids.len() - tail).max(pos0);
            if first < pos0 + c.len() {
                out.extend(e.read_logits(first - pos0, pos0 + c.len() - first)?);
            }
        }
        Ok(out)
    };
    let base = run(e, weights_opts.chunk)?;
    let mut bad = Vec::new();
    for chunk in [weights_opts.chunk, 1024, 777, 129] {
        let g = run(e, chunk)?;
        let mut st = LogitStats::default();
        base.chunks(VOCAB).zip(g.chunks(VOCAB)).for_each(|(a, b)| st.add(a, b));
        bad.extend(st.report(&format!("chunk {chunk} vs {}", weights_opts.chunk)));
        if chunk == weights_opts.chunk && base != g {
            bad.push("the same chunking twice is not bit-identical".into());
        }
    }
    Ok(bad)
}

#[test]
fn g1_reference_mode() -> Result<()> {
    let Some(dir) = test_checkpoint() else { return Ok(()) };
    if Dump::open("short").is_none() {
        return Ok(());
    }
    let opts = EngineOptions { max_seq: 12288, ..Default::default() };
    let mut e = Engine::load(&dir, &opts)?;
    println!("{}", e.weights.stats.summary());
    let mut bad = Vec::new();
    for name in std::env::var("GLIMMER_PROMPTS").unwrap_or_else(|_| "short,p600,p2600,p5000,p9000".into()).split(',') {
        if let Some(d) = Dump::open(name) {
            bad.extend(check_prompt(&mut e, name, &d)?);
        }
    }
    if let Some(d) = Dump::open("p2600") {
        bad.extend(check_chunks(&mut e, &opts, &d)?);
    }
    assert!(bad.is_empty(), "G1 failures:\n{}", bad.join("\n"));
    Ok(())
}

/// Diagnostic, never fails (`GLIMMER_DRIFT=1`): how far the residual at each sampled row moves when nothing but rounding
/// changes. Three runs against the engine's own base run: another chunk size, embeddings scaled by random
/// 1 +- 2^-12 (half an f16 ulp, the size of the f16 activation rounding the oracle does not have), and both. Each is
/// also compared with the oracle: a wrong kernel would stay equally far from it in every run.
#[test]
fn rounding_sensitivity() -> Result<()> {
    if std::env::var("GLIMMER_DRIFT").is_err() {
        eprintln!("SKIP: set GLIMMER_DRIFT=1");
        return Ok(());
    }
    let Some(dir) = test_checkpoint() else { return Ok(()) };
    let mut e = Engine::load(&dir, &EngineOptions { max_seq: 12288, ..Default::default() })?;
    let stream = e.stream().clone();
    let layers = e.weights.layers.len();
    for name in ["p2600", "p5000", "p9000"] {
        let Some(d) = Dump::open(name) else { continue };
        let ids = d.ids("input_ids")?;
        let rows: Vec<usize> = d.ids("rows")?.iter().map(|&r| r as usize).collect();
        let want: Vec<Vec<f32>> = (0..layers).map(|l| d.f32(&format!("hidden.{l}"))).collect::<Result<_>>()?;
        let mut embed = vec![0f32; ids.len() * HIDDEN];
        // [layer][row] -> residual
        let mut run = |chunk: usize, over: Option<&EmbedOverride>, embed: Option<&mut Vec<f32>>| -> Result<Vec<Vec<Vec<f32>>>> {
            let mut out = vec![vec![Vec::new(); rows.len()]; layers];
            let mut embed = embed;
            e.reset();
            for c in ids.chunks(chunk) {
                let pos0 = e.len();
                let mut probe = |l: usize, what: &str, p: ProbeT| -> Result<()> {
                    if what == "embed_norm"
                        && let (Some(m), ProbeT::F32(t)) = (embed.as_mut(), &p)
                    {
                        read_into(&stream, t, 0, &mut m[pos0 * HIDDEN..(pos0 + c.len()) * HIDDEN])?;
                    }
                    if what == "hidden" {
                        for (i, &r) in rows.iter().enumerate().filter(|(_, r)| (pos0..pos0 + c.len()).contains(*r)) {
                            out[l][i] = grab(&stream, &p, HIDDEN, 0, HIDDEN, r - pos0)?;
                        }
                    }
                    Ok(())
                };
                e.forward_block(c, BlockKind::Prefill, &mut BlockOpts { embeds: over, probe: Some(&mut probe), ..Default::default() })?;
                e.commit(c.len())?;
            }
            Ok(out)
        };
        let base = run(2048, None, Some(&mut embed))?;
        let mut x = 0x9e37_79b9u32;
        for v in &mut embed {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *v *= if x & 1 == 0 { 1.0 + 1.0 / 4096.0 } else { 1.0 - 1.0 / 4096.0 };
        }
        let t: cutile::tensor::Tensor<f32> = grout::glimmer::weights::upload_f32(&stream, &embed, &[ids.len(), HIDDEN])?;
        let over = EmbedOverride { positions: (0..ids.len()).collect(), rows: t };
        let runs = [("chunk 777", run(777, None, None)?), ("embed noise", run(2048, Some(&over), None)?), ("chunk 1024 + noise", run(1024, Some(&over), None)?)];
        let worst = |a: &dyn Fn(usize, usize) -> f64, i: usize| (0..layers).map(|l| a(l, i)).fold(0f64, f64::max);
        println!("== {name}: worst layer's relative L2 per row; ours vs oracle (base, then each run) | each run vs base");
        let mut all: Vec<(f64, String)> = (0..rows.len())
            .map(|i| {
                let vs_oracle = |m: &Vec<Vec<Vec<f32>>>| worst(&|l, i| rel(&m[l][i], &want[l][i * HIDDEN..(i + 1) * HIDDEN]), i);
                let b = vs_oracle(&base);
                let mut s = format!("row {:5}  oracle {b:.1e}", rows[i]);
                runs.iter().for_each(|(_, m)| s += &format!(" {:.1e}", vs_oracle(m)));
                s += "  | self";
                runs.iter().for_each(|(_, m)| s += &format!(" {:.1e}", worst(&|l, i| rel(&m[l][i], &base[l][i]), i)));
                (b, s)
            })
            .collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        all.iter().take(12).for_each(|(_, s)| println!("{s}"));
    }
    Ok(())
}

/// K / V rows of the positions `ps` of layer `l` (f16 format; `[4, rows, 128]`: K0, K1, V0, V1), as f32.
fn kv_rows(e: &Engine, l: usize, ps: &[usize]) -> Result<Vec<f32>> {
    let lk = &e.kv().layers[l];
    let w = 2 * KV_WIDTH;
    let mut out = vec![0f32; ps.len() * w];
    for (o, &p) in out.chunks_mut(w).zip(ps) {
        let mut h = vec![cutile::core::f16::ZERO; w];
        for (b, h) in h.chunks_mut(HEAD_DIM).enumerate() {
            read_into(e.stream(), &lk.kv, (b * lk.rows + p % lk.rows) * HEAD_DIM, h)?;
        }
        o.iter_mut().zip(h).for_each(|(a, b)| *a = b.to_f32());
    }
    Ok(out)
}

/// G3: step blocks of M = 1..=16 rows against one token at a time, from depths before, at and after the local window
/// and the ring wrap; rejected rows; snapshot / restore after an overwrite; resume in another chunking.
/// Bitwise where a claim is made (repeat, rollback, restore); the block shape changes cuBLAS bits, so serial vs block
/// is held to G1's KL.
#[test]
fn g3_partitioning() -> Result<()> {
    use grout::glimmer::kv::{Place, Scope};
    let Some(dir) = test_checkpoint() else { return Ok(()) };
    let Some(d) = Dump::open("p5000") else { return Ok(()) };
    let ids = d.ids("input_ids")?;
    let mut e = Engine::load(&dir, &EngineOptions { max_seq: 8192, ..Default::default() })?;
    let layers = e.weights.layers.len();
    let stream = e.stream().clone();
    let mut bad = Vec::new();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for depth in [37usize, 2040, 4090] {
        e.reset();
        e.prefill(&ids[..depth])?;
        let snap = e.kv().snapshot(&stream, Place::Device, Scope::Full)?;
        // Serial: logits of 17 steps, and the K/V rows they wrote.
        let ps: Vec<usize> = (depth..depth + 17).collect();
        let mut serial = Vec::new();
        for &p in &ps {
            e.decode(ids[p])?;
            serial.push(e.last_logits()?);
        }
        let skv: Vec<Vec<f32>> = (0..layers).map(|l| kv_rows(&e, l, &ps)).collect::<Result<_>>()?;
        let (mut st, mut next, mut kv_worst) = (LogitStats::default(), LogitStats::default(), 0f64);
        for m in 1..=16usize {
            e.kv_mut().restore(&stream, &snap)?;
            // A rejected block first: rows past what is committed must leave no trace.
            e.forward_block(&vec![ids[7]; m], BlockKind::Step, &mut BlockOpts::default())?;
            if m % 2 == 0 {
                e.rollback()?;
            } else {
                e.commit(0)?;
            }
            e.forward_block(&ids[depth..depth + m], BlockKind::Step, &mut BlockOpts::default())?;
            let g = e.read_logits(0, m)?;
            e.commit(m)?;
            g.chunks(VOCAB).zip(&serial).for_each(|(a, b)| st.add(b, a));
            if m == 1 && bits(&g) != bits(&serial[0]) {
                bad.push(format!("depth {depth}: a one-row block after restore + rejection differs in bits from decode"));
            }
            let mut first_l = 0f64;
            for (l, want) in skv.iter().enumerate() {
                let got = kv_rows(&e, l, &ps[..m])?;
                for (a, b) in got.chunks(2 * KV_WIDTH).zip(want.chunks(2 * KV_WIDTH)) {
                    first_l = first_l.max(rel(a, b));
                }
            }
            kv_worst = kv_worst.max(first_l);
            e.decode(ids[depth + m])?;
            next.add(&serial[m], &e.last_logits()?);
        }
        bad.extend(st.report(&format!("depth {depth}: block M=1..16 vs serial")));
        bad.extend(next.report(&format!("depth {depth}: next step after the block")));
        println!("depth {depth}: worst K/V row relative L2, block vs serial: {kv_worst:.2e}");
        // Partial acceptance at every position of a 16-row block whose tail is wrong.
        let mut part = LogitStats::default();
        for n in 1..=16usize {
            e.kv_mut().restore(&stream, &snap)?;
            let mut b = ids[depth..depth + n].to_vec();
            b.resize(16, ids[11]);
            e.forward_block(&b, BlockKind::Step, &mut BlockOpts::default())?;
            e.commit(n)?;
            e.decode(ids[depth + n])?;
            part.add(&serial[n], &e.last_logits()?);
        }
        bad.extend(part.report(&format!("depth {depth}: accept n=1..16 of 16, next step")));
    }
    // Cold vs resumed at 2500 tokens; the local rings are overwritten in between.
    e.reset();
    e.prefill(&ids[..2500])?;
    let snap = e.kv().snapshot(&stream, Place::Host, Scope::Local)?;
    e.prefill(&ids[2500..3000])?;
    let cold = e.last_logits()?;
    e.prefill(&ids[3000..5000])?;
    ensure!(e.kv().can_restore(&snap), "snapshot not restorable");
    e.kv_mut().restore(&stream, &snap)?;
    e.prefill(&ids[2500..3000])?;
    if bits(&cold) != bits(&e.last_logits()?) {
        bad.push("resume from a restored snapshot differs in bits from the first run".into());
    }
    e.reset();
    e.prefill(&ids[..3000])?;
    let mut st = LogitStats::default();
    st.add(&cold, &e.last_logits()?);
    bad.extend(st.report("2500 + 500 vs 2048 + 952"));
    assert!(bad.is_empty(), "G3 failures:\n{}", bad.join("\n"));
    Ok(())
}
