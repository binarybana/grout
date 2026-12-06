//! Qwen4 engine end to end against the emulated transformers reference
//! (workstream F's dumps; format in `src/qwen4/REFERENCE.md` of the reference
//! workspace). Full-model loads, so every test is `#[ignore]`d:
//!
//! ```text
//! cargo test --release --no-run --test qwen4_engine
//! gpu-run -m "qwen4 engine" -M <available - 3> -- <binary> --ignored --test-threads 1 --nocapture
//! ```
//!
//! - `g2_halves_layers_0_4`: X after the embedding and after every half of
//!   layers 0-4 (GDN 0-2, PLE at 1, QSA 3, GDN 4, all with their MoE) vs the
//!   op dumps (`X_in`, X_mid = X_out − mlp.inj ⊗ mlp.y, `X_out`), chained
//!   (grout's own X all the way), plus a run with the MoE output replaced by
//!   the reference's `mlp.y` (isolates the attention halves).
//! - `g3_layerwise`: X of every layer at the sampled positions of
//!   `x_*_emu.safetensors`, prefill at chunk 2048 and 512, then decode of the
//!   last 64; per-layer per-token median rel-L2, next to grout's own
//!   chunk-2048-vs-512 divergence (the noise floor; see the gate comment).
//!   Also the last row's logits vs `logits_last` (1538-token prompt),
//!   through `logits()` and `feed_all_logits`.
//!
//! - `g4_graphs_match_eager`: decode through the CUDA graphs (N.1.3) vs
//!   eager, bit for bit: logits and the device-selected token of 256 steps
//!   from position 1,900 (crosses the QSA select-all regime at 2,051),
//!   greedy then sampling (T 1, top-k 20, top-p 0.95, presence 1.5), with
//!   every 7th fed token overridden (reruns the speculative `g0`).
//!
//! `GROUT_QWEN4_MODEL` (default the RadixArk dir) and `GROUT_QWEN4_REF`
//! (default `/home/jason/src/hf_models/qwen4_ref`).

use anyhow::{Result, anyhow, ensure};
use grout::qwen4::Qwen4Engine;
use grout::qwen4::config::{HC, HIDDEN, LAYERS, RESID, VOCAB};
use grout::inkling::engine::SamplingParams;
use grout::qwen4::engine::{Half, LoadOpts, Probe};
use grout::qwen4::qsa::QsaFormat;
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn model_dir() -> PathBuf {
    PathBuf::from(std::env::var("GROUT_QWEN4_MODEL").unwrap_or("/home/jason/src/hf_models/qwen4_35b_a3b_nvfp4".into()))
}

fn ref_dir() -> PathBuf {
    PathBuf::from(std::env::var("GROUT_QWEN4_REF").unwrap_or("/home/jason/src/hf_models/qwen4_ref".into()))
}

/// Named f32 / i64 tensors of a safetensors file (f32 values, i64 as f64).
struct Dump(HashMap<String, (Vec<usize>, Vec<f32>)>, HashMap<String, Vec<i64>>);

impl Dump {
    fn open(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        let st = SafeTensors::deserialize(&bytes)?;
        let (mut f, mut i) = (HashMap::new(), HashMap::new());
        for (name, v) in st.tensors() {
            match v.dtype() {
                Dtype::F32 => {
                    let d = v.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                    f.insert(name, (v.shape().to_vec(), d));
                }
                Dtype::I64 => {
                    i.insert(name, v.data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect());
                }
                _ => {}
            }
        }
        Ok(Self(f, i))
    }

    fn f(&self, name: &str) -> Result<&[f32]> {
        Ok(&self.0.get(name).ok_or_else(|| anyhow!("no f32 tensor {name}"))?.1)
    }

    fn i(&self, name: &str) -> Result<&[i64]> {
        Ok(self.1.get(name).ok_or_else(|| anyhow!("no i64 tensor {name}"))?)
    }
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut d, mut n) = (0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let e = g as f64 - w as f64;
        d += e * e;
        n += w as f64 * w as f64;
    }
    if d.is_nan() { f64::INFINITY } else { (d / n.max(1e-300)).sqrt() }
}

/// Median and max over rows of the per-row rel-L2 (`cols` wide).
fn row_stats(got: &[f32], want: &[f32], cols: usize) -> (f64, f64) {
    let mut e: Vec<f64> = got.chunks_exact(cols).zip(want.chunks_exact(cols)).map(|(g, w)| rel_l2(g, w)).collect();
    e.sort_by(f64::total_cmp);
    (e[e.len() / 2], e[e.len() - 1])
}

/// The engine with the default QSA format (nvfp4 + fp8 unless the env sets
/// one); `f16 = true` pins f16 / f16 (reference comparisons).
fn load_engine_fmt(max_seq: usize, t_max: usize, f16: bool) -> Result<Qwen4Engine> {
    let t0 = Instant::now();
    let mut opts = LoadOpts::from_env()?;
    if f16 {
        opts.qsa = QsaFormat::resolve_or(None, None, QsaFormat::F16)?;
    }
    let e = Qwen4Engine::load_with(&model_dir(), max_seq, t_max, opts)?;
    println!("engine loaded in {:.1}s", t0.elapsed().as_secs_f64());
    Ok(e)
}

/// Feeds `ids` (prefill of `ids.len() - decode` tokens in `chunk`-token
/// calls, then `decode` single tokens) through a probe of `layers` layers;
/// returns X after each site (index 0 = embedding, 1 + 2l + half), all rows
/// for `rows = None` or the listed positions.
fn run_probe(
    e: &mut Qwen4Engine,
    ids: &[u32],
    layers: usize,
    chunk: usize,
    decode: usize,
    rows: Option<&[usize]>,
    y_override: &mut dyn FnMut(usize, Half, usize, usize) -> Result<Option<Vec<f32>>>,
) -> Result<Vec<Vec<f32>>> {
    let sites = 1 + 2 * layers;
    let mut xs: Vec<Vec<f32>> = vec![Vec::new(); sites];
    let mut on_x = |site: Option<(usize, Half)>, pos0: usize, x: &[f32]| -> Result<()> {
        let k = site.map_or(0, |(l, h)| 1 + 2 * l + (h == Half::Mlp) as usize);
        let t = x.len() / RESID;
        match rows {
            None => xs[k].extend_from_slice(x),
            Some(r) => {
                for &p in r.iter().filter(|&&p| p >= pos0 && p < pos0 + t) {
                    xs[k].extend_from_slice(&x[(p - pos0) * RESID..][..RESID]);
                }
            }
        }
        Ok(())
    };
    e.reset()?;
    let mut probe = Probe { layers, y_override, on_x: &mut on_x, router: None };
    let pre = ids.len() - decode;
    for c in ids[..pre].chunks(chunk) {
        e.feed_probe(c, &mut probe)?;
    }
    for &tok in &ids[pre..] {
        e.feed_probe(&[tok], &mut probe)?;
    }
    drop(probe);
    Ok(xs)
}

#[test]
#[ignore]
fn g2_halves_layers_0_4() -> Result<()> {
    let ops = ref_dir().join("ops_wt1538_emu");
    let meta = Dump::open(&ops.join("meta.safetensors"))?;
    let ids: Vec<u32> = meta.i("input_ids")?.iter().map(|&v| v as u32).collect();
    let t = ids.len();
    let layers = 5;
    let dumps: Vec<Dump> = (0..layers).map(|l| Dump::open(&ops.join(format!("L{l}.safetensors")))).collect::<Result<_>>()?;
    // Reference X after each site.
    let mut want: Vec<Vec<f32>> = vec![dumps[0].f("X_in")?.to_vec()];
    for d in &dumps {
        let (xo, inj, y) = (d.f("X_out")?, d.f("mlp.inj")?, d.f("mlp.y")?);
        let mut mid = xo.to_vec();
        for r in 0..t {
            for s in 0..HC {
                let a = inj[r * HC + s];
                for c in 0..HIDDEN {
                    mid[r * RESID + s * HIDDEN + c] -= a * y[r * HIDDEN + c];
                }
            }
        }
        want.push(mid);
        want.push(xo.to_vec());
    }
    let mut e = load_engine_fmt(4096, 2048, true)?;
    let mut worst = 0f64;
    for given_mlp in [false, true] {
        let mut ov = |l: usize, h: Half, pos0: usize, n: usize| -> Result<Option<Vec<f32>>> {
            Ok((given_mlp && h == Half::Mlp).then(|| dumps[l].f("mlp.y").unwrap()[pos0 * HIDDEN..(pos0 + n) * HIDDEN].to_vec()))
        };
        let t0 = Instant::now();
        let xs = run_probe(&mut e, &ids, layers, 2048, 64, None, &mut ov)?;
        println!(
            "-- {} ({t} tokens: prefill {} + 64 decode; {:.1}s)",
            if given_mlp { "MoE y from the reference" } else { "chained, all grout" },
            t - 64,
            t0.elapsed().as_secs_f64()
        );
        for (k, (g, w)) in xs.iter().zip(&want).enumerate() {
            let site = if k == 0 { "embed".to_string() } else { format!("L{} {}", (k - 1) / 2, ["attn", "mlp"][(k - 1) % 2]) };
            let (med, max) = row_stats(g, w, RESID);
            let (dmed, _) = row_stats(&g[(t - 64) * RESID..], &w[(t - 64) * RESID..], RESID);
            println!("{site:>8}: X rel-L2 all {:.2e} | per-token median {med:.2e} max {max:.2e} | decode median {dmed:.2e}", rel_l2(g, w));
            if k == 0 {
                ensure!(med == 0.0 && max == 0.0, "embedding differs from X_in");
            }
            worst = worst.max(med).max(dmed);
        }
    }
    ensure!(worst <= 5e-3, "per-token median rel-L2 {worst:e} > 5e-3");
    Ok(())
}

/// Logits vs `logits_last`: rel-L2, top-1, KL(ref || ours).
fn logit_check(label: &str, got: &[f32], want: &[f32]) -> (f64, bool, f64) {
    let lsm = |v: &[f32]| -> Vec<f64> {
        let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
        v.iter().map(|&x| x as f64 - lse).collect()
    };
    let (p, q) = (lsm(want), lsm(got));
    let kl: f64 = p.iter().zip(&q).map(|(&a, &b)| a.exp() * (a - b)).sum();
    let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let (e, top1) = (rel_l2(got, want), am(got) == am(want));
    println!("{label:>24}: logits rel-L2 {e:.2e}, top-1 {top1}, KL {kl:.2e}");
    (e, top1, kl)
}

#[test]
#[ignore]
fn g3_layerwise() -> Result<()> {
    let refd = ref_dir();
    let mut e = load_engine_fmt(8192, 2048, true)?;
    let mut ok = true;
    // PLAN G3 asks for ≤ 5e-3 at layer 39, but grout against itself with only
    // the prefill chunk changed (2048 vs 512: cuBLAS summation order, flipped
    // f16 roundings of `m`, then MoE routing flips) already diverges by
    // ~7e-2 there (P2 integration finding). Gate: the reference error at
    // layer 39 within 2x of that noise floor (or of 5e-3 if the floor is
    // lower).
    let (mut worst39, mut floor39) = (0f64, 0f64);
    for name in ["x_wt1538_emu", "x_wt2_4k_emu"] {
        let path = refd.join(format!("{name}.safetensors"));
        if !path.exists() {
            println!("skipping {name}: no {}", path.display());
            continue;
        }
        let d = Dump::open(&path)?;
        let ids: Vec<u32> = d.i("input_ids")?.iter().map(|&v| v as u32).collect();
        let pos: Vec<usize> = d.i("positions")?.iter().map(|&v| v as usize).collect();
        let t = ids.len();
        let mut first: Option<Vec<Vec<f32>>> = None;
        for chunk in [2048usize, 512] {
            let t0 = Instant::now();
            let xs = run_probe(&mut e, &ids, LAYERS, chunk, 64, Some(&pos), &mut |_, _, _, _| Ok(None))?;
            println!("-- {name}: {t} tokens, prefill chunk {chunk} + 64 decode ({:.1}s); X.l per-token rel-L2", t0.elapsed().as_secs_f64());
            println!(
                "{:>5} {:>10} {:>10} {:>10} {:>10} {:>12}",
                "layer", "median", "max", "dec med", "step", "vs 1st run"
            );
            let mut prev = 0f64;
            let dec0 = pos.iter().position(|&p| p >= t - 64).unwrap_or(pos.len());
            let (mut l39, mut self39) = (0f64, f64::NAN);
            for l in 0..LAYERS {
                let (g, w) = (&xs[2 + 2 * l], d.f(&format!("X.{l}"))?);
                let (med, max) = row_stats(g, w, RESID);
                let dmed = if dec0 < pos.len() { row_stats(&g[dec0 * RESID..], &w[dec0 * RESID..], RESID).0 } else { f64::NAN };
                let step = if prev > 0.0 { med / prev } else { f64::NAN };
                // grout vs grout (chunking noise only): the model's own
                // sensitivity to rounding-level perturbations.
                let self_med = first.as_ref().map_or(f64::NAN, |f| row_stats(g, &f[2 + 2 * l], RESID).0);
                if l < 5 || l % 4 == 3 || l >= LAYERS - 2 || step > 3.0 {
                    println!("{l:>5} {med:>10.2e} {max:>10.2e} {dmed:>10.2e} {step:>10.2} {self_med:>12.2e}");
                }
                if step > 3.0 && l > 0 {
                    println!("      ^ step > 3x");
                }
                prev = med;
                l39 = med.max(if dmed.is_nan() { 0.0 } else { dmed });
                self39 = self_med;
            }
            println!("  layer 39 median (prefill or decode, worse): {l39:.2e}");
            worst39 = worst39.max(l39);
            if !self39.is_nan() {
                floor39 = floor39.max(self39);
            }
            first.get_or_insert(xs);
        }
    }
    let gate39 = 2.0 * floor39.max(5e-3);
    println!("layer 39: worst reference median {worst39:.2e}, grout-vs-grout floor {floor39:.2e}, gate {gate39:.2e}");
    ok &= worst39 <= gate39;
    // Last-row logits on the op-dump prompt (one position: KL is reported,
    // gated only on top-1; `examples/qwen4_kld.rs` measures KL properly).
    let ops = refd.join("ops_wt1538_emu");
    let meta = Dump::open(&ops.join("meta.safetensors"))?;
    let ids: Vec<u32> = meta.i("input_ids")?.iter().map(|&v| v as u32).collect();
    let want = meta.f("logits_last")?;
    ensure!(want.len() == VOCAB, "logits_last has {} values", want.len());
    e.reset()?;
    e.feed(&ids)?;
    let (_, top1, kl) = logit_check("feed + logits()", &e.logits()?, want);
    ok &= top1 && kl.is_finite();
    e.reset()?;
    let mut last = Vec::new();
    let t = ids.len();
    e.feed_all_logits(&ids, &mut |p, rows| {
        if p + rows.len() / VOCAB == t {
            last = rows[rows.len() - VOCAB..].to_vec();
        }
        Ok(())
    })?;
    let (_, top1b, klb) = logit_check("feed_all_logits", &last, want);
    ok &= top1b && klb.is_finite();
    let (_, _, kl_self) = logit_check("feed_all_logits vs logits()", &last, &e.logits()?);
    ok &= kl_self < 1e-4;
    ensure!(ok, "G3 / logits gate failed (see table)");
    Ok(())
}

fn bits_hash(v: &[f32]) -> u64 {
    v.iter().fold(0xcbf29ce484222325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3))
}

#[test]
#[ignore]
fn g4_graphs_match_eager() -> Result<()> {
    const START: usize = 1900;
    const STEPS: usize = 256;
    let mut e = load_engine_fmt(4096, 2048, false)?;
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/qwen4/engine.rs"))?;
    let prompt: Vec<u32> = e.encode(&text)?.into_iter().take(START).collect();
    ensure!(prompt.len() == START, "prompt too short");
    let sampling = SamplingParams { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, seed: Some(7) };
    // (logits hash, selected token, fed token) per step.
    let run = |e: &mut Qwen4Engine, graphs: bool, forced: Option<&[(u64, u32, u32)]>| -> Result<(Vec<(u64, u32, u32)>, f64)> {
        e.set_graphs(graphs)?;
        e.set_sampling(None);
        e.set_presence_penalty(0.0);
        e.reset()?;
        e.clear_generated();
        e.feed(&prompt)?;
        let mut out = Vec::new();
        let t0 = Instant::now();
        for i in 0..STEPS {
            if i == STEPS / 2 {
                e.set_sampling(Some(sampling));
                e.set_presence_penalty(1.5);
            }
            let h = bits_hash(&e.logits()?);
            let tok = e.next_token()?;
            let fed = match forced {
                Some(f) => f[i].2,
                None if i % 7 == 3 => (tok + 1) % VOCAB as u32,
                None => tok,
            };
            out.push((h, tok, fed));
            e.feed(&[fed])?;
        }
        Ok((out, t0.elapsed().as_secs_f64()))
    };
    let (eager, te) = run(&mut e, false, None)?;
    let (graph, tg) = run(&mut e, true, Some(&eager))?;
    println!("eager {te:.2}s, graphs {tg:.2}s for {STEPS} steps (with logits D2H each step)");
    let bad: Vec<usize> = (0..STEPS).filter(|&i| eager[i].0 != graph[i].0 || eager[i].1 != graph[i].1).collect();
    println!("mismatching steps: {} {:?}", bad.len(), &bad[..bad.len().min(16)]);
    ensure!(bad.is_empty(), "graph decode differs from eager at {} of {STEPS} steps (first {})", bad.len(), bad[0]);
    Ok(())
}
