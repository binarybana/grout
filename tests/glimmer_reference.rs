//! Gate G1: the engine in `Reference` arithmetic against the Python oracle's dumps
//! (`scripts/glimmer_reference.py`, REFERENCE.md "Dumps"), plus the execution-partitioning checks (G3) that need real
//! weights. Needs the NVFP4 checkpoint (`GROUT_GLIMMER_DIR`) and the dumps (`GROUT_GLIMMER_REF`, default
//! `../hf_models/muse_glimmer_ref`); skips with a message otherwise.
//!
//! One process loads the model once and runs everything:
//! `gpu-run -m "glimmer G1" -M 12 -- <test binary> --nocapture --test-threads 1`.

use anyhow::{Context as _, Result, ensure};
use grout::glimmer::config::*;
use grout::glimmer::engine::{BlockKind, BlockOpts, Engine, EngineOptions, MlpPrefill, Policy, ProbeT, argmax, read_into};
use grout::glimmer::weights::{skip, test_checkpoint};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::path::PathBuf;

/// Prefill chunk of the gates (`GLIMMER_CHUNK`): every size the engine may pick has to pass.
fn test_chunk() -> usize {
    std::env::var("GLIMMER_CHUNK").map_or(2048, |v| v.parse().expect("GLIMMER_CHUNK"))
}

const KL_MEAN: f64 = 1e-3;
const TOP1: f64 = 0.99;
const NEAR_TIE: f32 = 0.1;
const LAYER_REL: f64 = 2e-2;

fn ref_dir() -> PathBuf {
    grout::glimmer::weights::test_reference_dir().join("text")
}

struct Dump {
    map: Mmap,
}

impl Dump {
    fn open(name: &str) -> Option<Self> {
        let p = ref_dir().join(format!("{name}.safetensors"));
        let Ok(f) = std::fs::File::open(&p) else {
            skip(&format!("no reference dump {}", p.display()));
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

/// Per cast-oracle sample, each row's largest relative L2 over the layers against the f32 oracle (`hidden`). The cast
/// oracle rounds activations to f16 where the engine does, with no chunks and no KV ring. `None` unless all three
/// samples are there.
fn cast_errors(name: &str, ids: &[u32], rows: &[usize], hidden: &[Vec<f32>]) -> Result<Option<Vec<Vec<f64>>>> {
    // Cast runs exist for the long prompts only; the short ones are held to the original limit.
    if matches!(name, "short" | "p600") {
        return Ok(None);
    }
    let mut out = Vec::new();
    for s in 0..3 {
        let Some(c) = Dump::open(&format!("../text_f16_s{s}/{name}")) else { return Ok(None) };
        ensure!(c.ids("input_ids")? == ids, "cast dump {s} of {name} has other tokens");
        ensure!(c.ids("rows")?.iter().map(|&r| r as usize).eq(rows.iter().copied()), "cast dump {s} of {name} has other rows");
        let mut e = vec![0f64; rows.len()];
        for (l, want) in hidden.iter().enumerate() {
            let h = c.f32(&format!("hidden.{l}"))?;
            for (i, e) in e.iter_mut().enumerate() {
                *e = e.max(rel(&h[i * HIDDEN..(i + 1) * HIDDEN], &want[i * HIDDEN..(i + 1) * HIDDEN]));
            }
        }
        out.push(e);
    }
    Ok(Some(out))
}

/// `q` quantile (nearest rank).
fn quantile(v: &[f64], q: f64) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[((v.len() as f64 * q).ceil() as usize).max(1) - 1]
}

/// The per-layer gate that replaced "every row <= 2e-2", which the cast oracle itself does not meet (some rows amplify
/// f16 rounding up to 100x). Rule fixed before samples 1 and 2 existed: over rows, the engine's median, p90 and maximum
/// are each <= 1.5x the largest of the samples' same statistic; and the median engine / cast ratio (cast = the row's
/// largest sample) of rows within 8 of a chunk / ring edge (2048, 4096, ...) is <= 1.5x that of the others. Single rows
/// above 1.5x are listed, not gated.
fn compare_with_casts(name: &str, rows: &[usize], ours: &[f64], cast: &[Vec<f64>]) -> Vec<String> {
    const F: f64 = 1.5;
    let mut bad = Vec::new();
    for (what, q) in [("median", 0.5), ("p90", 0.9), ("max", 1.0)] {
        let (a, c) = (quantile(ours, q), cast.iter().map(|c| quantile(c, q)).collect::<Vec<_>>());
        let lim = F * c.iter().fold(0f64, |a, &b| a.max(b));
        println!("{name}: row error {what}: engine {a:.2e}, cast oracle {}, limit {lim:.2e}", c.iter().map(|x| format!("{x:.2e}")).collect::<Vec<_>>().join(" / "));
        if !(a <= lim) {
            bad.push(format!("{name}: {what} row error {a:.2e} > {lim:.2e}"));
        }
    }
    let ratio: Vec<f64> = (0..rows.len()).map(|i| ours[i] / cast.iter().map(|c| c[i]).fold(1e-12, f64::max)).collect();
    let near = |r: usize| r >= WINDOW / 2 && r.abs_diff((r + WINDOW / 2) / WINDOW * WINDOW) <= 8;
    let (edge, rest): (Vec<usize>, Vec<usize>) = (0..rows.len()).partition(|&i| near(rows[i]));
    let med = |v: &[usize]| quantile(&v.iter().map(|&i| ratio[i]).collect::<Vec<_>>(), 0.5);
    if !edge.is_empty() && !rest.is_empty() {
        let (e, r) = (med(&edge), med(&rest));
        println!("{name}: median engine / cast ratio: {e:.2} at {} rows near an edge, {r:.2} at {} others", edge.len(), rest.len());
        if !(e <= F * r) {
            bad.push(format!("{name}: rows near an edge are worse: ratio {e:.2} vs {r:.2}"));
        }
    }
    let miss: Vec<String> = (0..rows.len()).filter(|&i| ratio[i] > F).map(|i| format!("{} ({:.1e}, {:.1}x)", rows[i], ours[i], ratio[i])).collect();
    println!("{name}: rows above {F}x their largest cast sample (not gated): {}", if miss.is_empty() { "none".into() } else { miss.join(", ") });
    bad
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
    let mut row_err = vec![0f64; rows.len()];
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
                        if li > 0 {
                            row_err[i] = if x.is_nan() { f64::INFINITY } else { row_err[i].max(x) };
                        }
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
    let over: Vec<String> = worst
        .iter()
        .enumerate()
        .filter(|(_, w)| !(w.0 <= LAYER_REL))
        .map(|(l, w)| format!("{name}: layer {} relative L2 {:.3e} at row {} (mean {:.3e})", l as i64 - 1, w.0, w.1, sum[l] / rows.len() as f64))
        .collect();
    match cast_errors(name, &ids, &rows, &hidden)? {
        Some(cast) => {
            println!("original limit (every row, every layer <= {LAYER_REL:.0e}): {}", if over.is_empty() { "met" } else { "NOT met" });
            over.iter().for_each(|o| println!("  {o}"));
            bad.extend(compare_with_casts(name, &rows, &row_err, &cast));
        }
        None => bad.extend(over),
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
    let opts = EngineOptions { max_seq: 12288, chunk: test_chunk(), kv: Some("f16".into()), ..Default::default() };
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

/// Residual after every layer at the sampled rows: `[layer][row index]`.
type Hidden = Vec<Vec<Vec<f32>>>;

fn hidden_at(e: &mut Engine, ids: &[u32], rows: &[usize], chunk: usize) -> Result<Hidden> {
    let stream = e.stream().clone();
    let mut out = vec![vec![Vec::new(); rows.len()]; e.weights.layers.len()];
    e.reset();
    for c in ids.chunks(chunk) {
        let pos0 = e.len();
        let mut probe = |l: usize, what: &str, p: ProbeT| -> Result<()> {
            if what == "hidden" {
                for (i, &r) in rows.iter().enumerate().filter(|(_, r)| (pos0..pos0 + c.len()).contains(*r)) {
                    out[l][i] = grab(&stream, &p, HIDDEN, 0, HIDDEN, r - pos0)?;
                }
            }
            Ok(())
        };
        e.forward_block(c, BlockKind::Prefill, &mut BlockOpts { probe: Some(&mut probe), ..Default::default() })?;
        e.commit(c.len())?;
    }
    Ok(out)
}

/// What position `row` attends to in `layer` (host recomputation from the K / V cache): top weights per query head, with
/// the residual norm of the attended position relative to the median (large = a massive-activation token).
fn attended(e: &mut Engine, ids: &[u32], row: usize, layer: usize) -> Result<()> {
    let stream = e.stream().clone();
    let mut q = vec![0f32; Q_WIDTH];
    let mut norms = vec![0f32; row + 1];
    e.reset();
    for c in ids[..=row].chunks(2048) {
        let pos0 = e.len();
        let mut probe = |l: usize, what: &str, p: ProbeT| -> Result<()> {
            if l == layer && what == "qkvg" && row < pos0 + c.len() {
                q = grab(&stream, &p, QKVG_ROWS, QKVG_Q0, Q_WIDTH, row - pos0)?;
            }
            if (l + 1 == layer || (layer == 0 && l == 0)) && what == "hidden" {
                let h = grab(&stream, &p, HIDDEN, 0, c.len() * HIDDEN, 0)?;
                for (n, r) in norms[pos0..].iter_mut().zip(h.chunks(HIDDEN)) {
                    *n = r.iter().map(|x| x * x).sum::<f32>().sqrt();
                }
            }
            Ok(())
        };
        e.forward_block(c, BlockKind::Prefill, &mut BlockOpts { probe: Some(&mut probe), ..Default::default() })?;
        e.commit(c.len())?;
    }
    let mut sorted = norms.clone();
    sorted.sort_by(f32::total_cmp);
    let med = sorted[sorted.len() / 2];
    let local = !is_global(layer);
    let first = if local { (row + 1).saturating_sub(WINDOW) } else { 0 };
    let ps: Vec<usize> = (first..=row).collect();
    let kv = kv_rows(e, layer, &ps)?;
    let mut score = std::collections::BTreeMap::<usize, f32>::new();
    let mut entropy = 0f32;
    for h in 0..HEADS {
        let mut v: Vec<f32> = q[h * HEAD_DIM..(h + 1) * HEAD_DIM].to_vec();
        let rms = (v.iter().map(|x| x * x).sum::<f32>() / HEAD_DIM as f32 + RMS_EPS).sqrt();
        v.iter_mut().for_each(|x| *x *= QK_SCALE / rms);
        if local {
            let half = HEAD_DIM / 2;
            for i in 0..half {
                let a = row as f64 / (ROPE_THETA as f64).powf(2.0 * i as f64 / HEAD_DIM as f64);
                let (s, c) = (a.sin() as f32, a.cos() as f32);
                (v[i], v[i + half]) = (v[i] * c - v[i + half] * s, v[i + half] * c + v[i] * s);
            }
        }
        let kh = h * KV_HEADS / HEADS;
        let logit: Vec<f32> = kv
            .chunks(2 * KV_WIDTH)
            .map(|r| r[kh * HEAD_DIM..(kh + 1) * HEAD_DIM].iter().zip(&v).map(|(a, b)| a * b).sum::<f32>() / (HEAD_DIM as f32).sqrt())
            .collect();
        let m = logit.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let z: f32 = logit.iter().map(|x| (x - m).exp()).sum();
        for (x, &p) in logit.iter().zip(&ps) {
            let w = (x - m).exp() / z;
            *score.entry(p).or_default() += w / HEADS as f32;
            entropy -= if w > 0.0 { w * w.ln() } else { 0.0 } / HEADS as f32;
        }
    }
    let mut top: Vec<(usize, f32)> = score.into_iter().collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("   layer {layer} ({}) row {row}: mean head entropy {entropy:.2}; own residual norm {:.1}x median; most attended:", if local { "local" } else { "global" }, norms[row] / med);
    println!("   {}", top.iter().take(8).map(|(p, w)| format!("{p} w {w:.3} norm {:.1}x id {}", norms[*p] / med, ids[*p])).collect::<Vec<_>>().join("; "));
    Ok(())
}

/// Diagnostic, never fails (`GLIMMER_DRIFT=1`): is an error against the oracle rounding or an edge bug? Every sampled
/// row, worst layer's relative L2 against the f32 oracle: engine runs with moved chunk edges and ring phases (`big` has
/// a ring that never wraps), and the oracle with f16 casts at the engine's cast points (`text_f16_s*`) where present.
/// An edge bug moves with the chunking; amplified rounding stays with the token and shows in the cast oracle too.
#[test]
fn rounding_or_edge() -> Result<()> {
    if std::env::var("GLIMMER_DRIFT").is_err() {
        eprintln!("SKIP: set GLIMMER_DRIFT=1");
        return Ok(());
    }
    let Some(dir) = test_checkpoint() else { return Ok(()) };
    let mut e = Engine::load(&dir, &EngineOptions { max_seq: 9216, chunk: 2048, kv: Some("f16".into()), ..Default::default() })?;
    let layers = e.weights.layers.len();
    for name in ["p2600", "p5000", "p9000"] {
        let Some(d) = Dump::open(name) else { continue };
        let ids = d.ids("input_ids")?;
        let rows: Vec<usize> = d.ids("rows")?.iter().map(|&r| r as usize).collect();
        let mut runs: Vec<(String, Hidden)> = Vec::new();
        for c in [2048usize, 1536, 1000] {
            runs.push((format!("c{c}"), hidden_at(&mut e, &ids, &rows, c)?));
        }
        {
            let opts = EngineOptions { max_seq: 9216, chunk: 9216, kv: Some("f16".into()), ..Default::default() };
            let mut big = Engine::new(e.stream().clone(), e.weights.clone(), &opts)?;
            runs.push(("big2048".into(), hidden_at(&mut big, &ids, &rows, 2048)?));
            runs.push(("oneshot".into(), hidden_at(&mut big, &ids, &rows, 9216)?));
        }
        let want: Vec<Vec<f32>> = (0..layers).map(|l| d.f32(&format!("hidden.{l}"))).collect::<Result<_>>()?;
        for s in 0..3 {
            let Some(c) = Dump::open(&format!("../text_f16_s{s}/{name}")) else { continue };
            ensure!(c.ids("input_ids")? == ids && c.ids("rows")? == d.ids("rows")?, "cast dump {s} of {name} has other rows");
            let h = (0..layers).map(|l| Ok(c.f32(&format!("hidden.{l}"))?.chunks(HIDDEN).map(|r| r.to_vec()).collect())).collect::<Result<_>>()?;
            runs.push((format!("cast_s{s}"), h));
        }
        // [run][layer][row]
        let err: Vec<Vec<Vec<f64>>> = runs
            .iter()
            .map(|(_, h)| (0..layers).map(|l| (0..rows.len()).map(|i| rel(&h[l][i], &want[l][i * HIDDEN..(i + 1) * HIDDEN])).collect()).collect())
            .collect();
        println!("== {name}: worst layer's relative L2 against the f32 oracle, every sampled row");
        println!("  row  {}", runs.iter().map(|r| format!("{:>14}", r.0)).collect::<String>());
        let worst = |k: usize, i: usize| (0..layers).map(|l| (err[k][l][i], l)).fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a });
        for (i, r) in rows.iter().enumerate() {
            println!("{r:5}  {}", (0..runs.len()).map(|k| format!("{:>14}", { let w = worst(k, i); format!("{:.1e}@{}", w.0, w.1) })).collect::<String>());
        }
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by(|&a, &b| worst(0, b).0.total_cmp(&worst(0, a).0));
        for &i in order.iter().take(3) {
            println!("-- {name} row {}: relative L2 by layer", rows[i]);
            for (k, r) in runs.iter().enumerate() {
                println!("{:>9} {}", r.0, (0..layers).map(|l| format!("{:.0}", err[k][l][i] * 1e5)).collect::<Vec<_>>().join(" "));
            }
            println!("          (x 1e-5)");
            let jump = (1..layers).max_by(|&a, &b| (err[0][a][i] / err[0][a - 1][i]).total_cmp(&(err[0][b][i] / err[0][b - 1][i]))).unwrap();
            println!("   largest step at layer {jump}: {:.1e} -> {:.1e}", err[0][jump - 1][i], err[0][jump][i]);
            attended(&mut e, &ids, rows[i], jump)?;
        }
    }
    Ok(())
}

/// K / V rows of the positions `ps` of layer `l` (`[4, rows, ..]`: K0, K1, V0, V1) as f32: the values of an f16 layer,
/// the raw code and scale bytes of an NVFP4 one (to compare, not to compute with).
fn kv_rows(e: &Engine, l: usize, ps: &[usize]) -> Result<Vec<f32>> {
    let lk = &e.kv().layers[l];
    let w = 2 * KV_WIDTH;
    if lk.format == grout::glimmer::kv::KvFormat::Nvfp4 {
        let mut out = Vec::new();
        for &p in ps {
            for b in 0..4 {
                for (t, n) in [(&lk.kv4, HEAD_DIM / 2), (&lk.kv4s, HEAD_DIM / 16)] {
                    let mut h = vec![0u8; n];
                    read_into(e.stream(), t, (b * lk.rows + p % lk.rows) * n, &mut h)?;
                    out.extend(h.iter().map(|&x| x as f32));
                }
            }
        }
        return Ok(out);
    }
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
    let Some(dir) = test_checkpoint() else { return Ok(()) };
    let Some(d) = Dump::open("p5000") else { return Ok(()) };
    let mut e = Engine::load(&dir, &EngineOptions { max_seq: 8192, chunk: test_chunk(), kv: Some("f16".into()), ..Default::default() })?;
    let bad = partitioning(&mut e, &d, "reference")?;
    assert!(bad.is_empty(), "G3 failures:\n{}", bad.join("\n"));
    Ok(())
}

/// The same for `--arith fast` with each KV format. Where the engine claims that rows do not depend on the block
/// (`rows_independent`), serial vs block is held to equal bits (logits and K / V). Then graph replay vs eager launches
/// (bitwise), and fast vs reference logits of the same tokens (G1's KL).
#[test]
fn g3_fast() -> Result<()> {
    let Some(dir) = test_checkpoint() else { return Ok(()) };
    let Some(d) = Dump::open("p5000") else { return Ok(()) };
    let policy = Policy::parse(std::env::var("GLIMMER_ARITH").as_deref().unwrap_or("fast"))?;
    let ids = d.ids("input_ids")?;
    let opts = |policy, kv: &str| EngineOptions { max_seq: 8192, chunk: test_chunk(), policy, kv: Some(kv.into()), ..Default::default() };
    let mut e = Engine::load(&dir, &opts(Policy::reference(), "f16"))?;
    let steps = 24;
    let decode = |e: &mut Engine, at: usize| -> Result<Vec<f32>> {
        e.reset();
        e.prefill(&ids[..at])?;
        let mut v = Vec::new();
        for p in at..at + steps {
            e.decode(ids[p])?;
            v.extend(e.last_logits()?);
        }
        Ok(v)
    };
    let mut bad = Vec::new();
    let depths = [37usize, 2040, 4090];
    let reference: Vec<Vec<f32>> = depths.iter().map(|&at| decode(&mut e, at)).collect::<Result<_>>()?;
    let (stream, weights) = (e.stream().clone(), e.weights.clone());
    drop(e);
    for kv in ["f16", "nvfp4", "nvfp4,own"] {
        let mut e = Engine::new(stream.clone(), weights.clone(), &opts(policy, kv))?;
        if !e.rows_independent() {
            skip("the fast step path is not active");
        }
        println!("==== fast, KV {kv}: rows_independent {}", e.rows_independent());
        bad.extend(partitioning(&mut e, &d, &format!("fast {kv}"))?);
        for (&at, want) in depths.iter().zip(&reference) {
            let replay = decode(&mut e, at)?;
            e.use_graphs(false)?;
            let eager = decode(&mut e, at)?;
            e.use_graphs(true)?;
            if !same_bits(&replay, &eager) {
                bad.push(format!("fast {kv}: graph replay differs from eager launches at {at}"));
            }
            let mut st = LogitStats::default();
            want.chunks(VOCAB).zip(eager.chunks(VOCAB)).for_each(|(a, b)| st.add(a, b));
            let r = st.report(&format!("fast {kv} vs reference at {at}"));
            // NVFP4 KV and FP4 activations (GLIMMER_ARITH) are another arithmetic than the reference, judged by G2: reported only.
            if kv == "f16" && policy.mlp_prefill == MlpPrefill::W4A16 {
                bad.extend(r);
            }
        }
    }
    assert!(bad.is_empty(), "G3 failures:\n{}", bad.join("\n"));
    Ok(())
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn partitioning(e: &mut Engine, d: &Dump, what: &str) -> Result<Vec<String>> {
    use grout::glimmer::kv::{Place, Scope};
    let ids = d.ids("input_ids")?;
    let layers = e.weights.layers.len();
    let stream = e.stream().clone();
    let exact = e.rows_independent();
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
            if exact && !g.chunks(VOCAB).zip(&serial).all(|(a, b)| same_bits(a, b)) {
                bad.push(format!("depth {depth}: logits of a {m}-row block differ in bits from serial decode"));
            }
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
            if exact && first_l != 0.0 {
                bad.push(format!("depth {depth}: K/V of a {m}-row block differ from serial decode"));
            }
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
    let r = st.report("2500 + 500 vs another split");
    // Quantized KV: one row decides nothing, `nvfp4_splits` does.
    if e.kv().config().format == grout::glimmer::kv::KvFormat::F16 {
        bad.extend(r);
    }
    println!("{what}: {} failures", bad.len());
    Ok(bad.into_iter().map(|b| format!("{what}: {b}")).collect())
}

/// Chunk splits under NVFP4 KV, where rounding can flip codes: over >= 200 rows of 3 prompts, two splits differ by at most
/// as much as fully quantized NVFP4 KV (plain `nvfp4`) differs from f16 KV on the same rows, in mean KL and in top-1
/// misses. At chunks of 2048 and 8192 (the server's usual one) against 1500; `GLIMMER_CHUNK` runs one size.
#[test]
fn nvfp4_splits() -> Result<()> {
    let Some(dir) = test_checkpoint() else { return Ok(()) };
    let prompts: Vec<Dump> = ["p2600", "p5000", "p9000"].iter().filter_map(|n| Dump::open(n)).collect();
    if prompts.len() < 3 {
        return Ok(());
    }
    let policy = Policy::parse(std::env::var("GLIMMER_ARITH").as_deref().unwrap_or("fast"))?;
    let chunks = if std::env::var_os("GLIMMER_CHUNK").is_some() { vec![test_chunk()] } else { vec![2048, 8192] };
    let opts = |kv: &str, chunk: usize| EngineOptions { max_seq: 9216, chunk, policy, kv: Some(kv.into()), ..Default::default() };
    let run = |e: &mut Engine, ids: &[u32], chunk: usize| -> Result<Vec<Vec<f32>>> {
        e.reset();
        let every = ids.len() / 80;
        let mut out = Vec::new();
        for c in ids.chunks(chunk) {
            let pos0 = e.forward_block(c, BlockKind::Prefill, &mut BlockOpts::default())?;
            e.commit(c.len())?;
            for p in (pos0..pos0 + c.len()).filter(|p| p % every == every - 1) {
                out.push(e.read_logits(p - pos0, 1)?);
            }
        }
        Ok(out)
    };
    let ids: Vec<Vec<u32>> = prompts.iter().map(|d| d.ids("input_ids")).collect::<Result<_>>()?;
    let (mut shared, mut bad) = (None, Vec::new());
    for chunk in chunks {
        let mut e = match &shared {
            None => Engine::load(&dir, &opts("f16", chunk))?,
            Some((s, w)) => Engine::new(std::sync::Arc::clone(s), std::sync::Arc::clone(w), &opts("f16", chunk))?,
        };
        let (stream, weights) = shared.get_or_insert_with(|| (e.stream().clone(), e.weights.clone())).clone();
        let f16_rows: Vec<_> = ids.iter().map(|i| run(&mut e, i, chunk)).collect::<Result<_>>()?;
        drop(e);
        // (KL, top-1 misses) against f16 KV when every row is quantized: plain `nvfp4`, the first format. The limit for all.
        // User decisions of 2026-12-19, both after measurements that failed the old limits: the KL limit was each format's
        // own KL to f16 KV (which for exact own rows goes to 0 as the chunks grow); top-1 was 98%, then 97.9%.
        let mut limit = None;
        for kv in ["nvfp4", "nvfp4,own", "nvfp4,own,fp8"] {
            let mut e = Engine::new(stream.clone(), weights.clone(), &opts(kv, chunk))?;
            let (mut split, mut floor) = (LogitStats::default(), LogitStats::default());
            for (i, f) in ids.iter().zip(&f16_rows) {
                let (a, b) = (run(&mut e, i, chunk)?, run(&mut e, i, 1500)?);
                a.iter().zip(&b).for_each(|(a, b)| split.add(a, b));
                f.iter().zip(&a).for_each(|(f, a)| floor.add(f, a));
            }
            split.report(&format!("{kv}: chunks of {chunk} vs 1500"));
            floor.report(&format!("{kv} vs f16 KV, chunks of {chunk}"));
            ensure!(split.kl.len() >= 200, "only {} rows", split.kl.len());
            let (kl, miss) = *limit.get_or_insert((floor.mean(), floor.miss.len()));
            if !(split.mean() <= kl) || split.miss.len() > miss {
                bad.push(format!(
                    "{kv}, chunk {chunk}: split KL {:.2e} (limit {kl:.2e}), top-1 misses {} (limit {miss}) of {}",
                    split.mean(),
                    split.miss.len(),
                    split.kl.len()
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    Ok(())
}
