//! Qwen4 numerics attribution (`src/qwen4/NUMERICS.md`): two teacher-forced
//! prefill runs of the same tokens (A at `--chunk-a`, B at `--chunk-b`),
//! compared after every half layer, with MoE routing-flip counts and
//! optional forced routing through `Probe::router`.
//!
//! ```text
//! gpu-run -m "qwen4 numerics" -M 10 -- target/release/examples/qwen4_numerics \
//!     --ref ../hf_models/kld/qwen4_wt2_4k_emu_k256.safetensors --tokens 2048 \
//!     --trace ../hf_models/qwen4_ref/numerics/trace_wt2_2k.safetensors --force-b a
//! ```
//!
//! - `--trace` (from `scripts/qwen4_sensitivity.py --save-trace`): the fp32
//!   reference's top-8 ids per layer and X after each half at positions
//!   0, 8, 16, ...; adds "vs ref" columns and enables `--force-* ref`.
//! - Forcing (`--force-a ref`, `--force-b a|ref`): rows whose own top-8 set
//!   differs from the target's get every other routed logit set to -1e30, so
//!   the target ids are picked and their weights still come from this run's
//!   own logits (the reference's `*_fr` variants do the same).
//! - KL columns: KL(ref ‖ A), KL(ref ‖ B) against `--ref`, and KL(A ‖ B)
//!   from A's own top-256.
//!
//! `GROUT_QWEN4_MOE_GROUPED_MIN=100000` selects the GEMV MoE path.

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use grout::qwen4::Qwen4Engine;
use grout::qwen4::config::{LAYERS, RESID, ROUTER_ROWS, VOCAB};
use grout::qwen4::engine::{Half, Probe};
use rayon::prelude::*;
use safetensors::SafeTensors;
use std::path::PathBuf;
use std::time::Instant;

const NE: usize = 256;
const K: usize = 8;
const TOPK: usize = 256;
const STRIDE: usize = 8;

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Force {
    None,
    A,
    Ref,
}

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/qwen4_35b_a3b_nvfp4")]
    model: PathBuf,
    /// KL reference (`qwen4_kld_reference.py` format): ids and top-k.
    #[arg(long = "ref")]
    reference: PathBuf,
    #[arg(long, default_value_t = 2048)]
    tokens: usize,
    #[arg(long, default_value_t = 2048)]
    chunk_a: usize,
    #[arg(long, default_value_t = 512)]
    chunk_b: usize,
    /// Reference trace (`qwen4_sensitivity.py --save-trace`).
    #[arg(long)]
    trace: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "none")]
    force_a: Force,
    #[arg(long, value_enum, default_value = "none")]
    force_b: Force,
    /// Only run A.
    #[arg(long)]
    skip_b: bool,
    /// GDN prefill recurrence for run A / B: `auto` (env), sequential `scan`,
    /// or chunked `wy` (`gdn::wy::set_wy_min_t`).
    #[arg(long, value_enum, default_value = "auto")]
    gdn_a: Gdn,
    #[arg(long, value_enum, default_value = "auto")]
    gdn_b: Gdn,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Gdn {
    Auto,
    Scan,
    Wy,
}

fn set_gdn(g: Gdn, auto: usize) {
    use grout::qwen4::gdn::wy::set_wy_min_t;
    set_wy_min_t(match g {
        Gdn::Auto => auto,
        Gdn::Scan => usize::MAX,
        Gdn::Wy => 1,
    });
}

struct Reference {
    ids: Vec<u32>,
    k: usize,
    topk_ids: Vec<u32>,
    topk_lp: Vec<f32>,
    tail: Vec<f32>,
}

fn st_f32(st: &SafeTensors, n: &str) -> Result<Vec<f32>> {
    let t = st.tensor(n).with_context(|| format!("missing {n}"))?;
    Ok(t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

fn load_reference(path: &PathBuf) -> Result<Reference> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let st = SafeTensors::deserialize(&bytes)?;
    let ids = st.tensor("input_ids")?.data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as u32).collect();
    let tk = st.tensor("topk_ids")?;
    let k = tk.shape()[1];
    let topk_ids = tk.data().chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as u32).collect();
    Ok(Reference { ids, k, topk_ids, topk_lp: st_f32(&st, "topk_logprobs")?, tail: st_f32(&st, "tail_mass")? })
}

/// The fp32 reference's routing and sampled X (see module docs).
struct Trace {
    routes: Vec<Vec<[u16; K]>>,
    /// `x[site]`, site = 2l + half, rows at positions 0, STRIDE, ...
    x: Vec<Vec<f32>>,
}

fn load_trace(path: &PathBuf, t: usize) -> Result<Trace> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let st = SafeTensors::deserialize(&bytes)?;
    let mut routes = Vec::new();
    let mut x = Vec::new();
    for l in 0..LAYERS {
        let r = st.tensor(&format!("routes.{l}"))?;
        ensure!(r.shape()[0] >= t, "trace has {} rows", r.shape()[0]);
        let v: Vec<i32> = r.data().chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
        routes.push((0..t).map(|p| sorted_set(&v[p * K..(p + 1) * K])).collect());
        x.push(st_f32(&st, &format!("x.{l}.attn"))?);
        x.push(st_f32(&st, &format!("x.{l}.mlp"))?);
    }
    Ok(Trace { routes, x })
}

fn sorted_set(v: &[i32]) -> [u16; K] {
    let mut s = [0u16; K];
    for (d, &e) in s.iter_mut().zip(v) {
        *d = e as u16;
    }
    s.sort_unstable();
    s
}

/// Top-8 of one router row by logit, ties to the lower id (`route_top8`).
fn top8(l: &[f32]) -> [u16; K] {
    let mut idx: Vec<u16> = (0..NE as u16).collect();
    idx.select_nth_unstable_by(K - 1, |&a, &b| l[b as usize].total_cmp(&l[a as usize]).then(a.cmp(&b)));
    let mut s = [0u16; K];
    s.copy_from_slice(&idx[..K]);
    s.sort_unstable();
    s
}

/// Per-position top-256 log-probs and tail of one run (KL between runs).
#[derive(Default, Clone)]
struct Dist {
    ids: Vec<u32>,
    lp: Vec<f32>,
    tail: f32,
}

fn logsumexp(l: &[f32]) -> f64 {
    let max = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    max + l.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln()
}

fn dist(l: &[f32]) -> Dist {
    let lse = logsumexp(l);
    let mut idx: Vec<u32> = (0..l.len() as u32).collect();
    idx.select_nth_unstable_by(TOPK - 1, |&a, &b| l[b as usize].total_cmp(&l[a as usize]));
    idx.truncate(TOPK);
    idx.sort_by(|&a, &b| l[b as usize].total_cmp(&l[a as usize]));
    let lp: Vec<f32> = idx.iter().map(|&i| (l[i as usize] as f64 - lse) as f32).collect();
    let tail = (1.0 - lp.iter().map(|&x| (x as f64).exp()).sum::<f64>()).max(0.0) as f32;
    Dist { ids: idx, lp, tail }
}

/// KL(P ‖ Q) with P given by top-k + tail, Q by full logits.
fn kl(p_ids: &[u32], p_lp: &[f32], p_tail: f32, q: &[f32]) -> (f64, bool) {
    let lse = logsumexp(q);
    let (mut kl, mut q_top) = (0f64, 0f64);
    for (&j, &lp) in p_ids.iter().zip(p_lp) {
        let lq = q[j as usize] as f64 - lse;
        kl += (lp as f64).exp() * (lp as f64 - lq);
        q_top += lq.exp();
    }
    let p_rest = p_tail as f64;
    if p_rest > 1e-12 {
        kl += p_rest * (p_rest.ln() - (1.0 - q_top).max(1e-30).ln());
    }
    let ours = q.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    (kl.max(0.0), ours == p_ids[0])
}

struct RunOut {
    /// Own (pre-force) top-8 sets `[layer][pos]`.
    routes: Vec<Vec<[u16; K]>>,
    /// Sets actually routed (= the target's on forced rows).
    used: Vec<Vec<[u16; K]>>,
    forced: Vec<usize>,
    x: Vec<Vec<f32>>,
    dists: Vec<Dist>,
    kl_ref: Vec<(f64, bool)>,
    kl_a: Vec<(f64, bool)>,
}

fn run(
    e: &mut Qwen4Engine,
    ids: &[u32],
    chunk: usize,
    target: Option<&[Vec<[u16; K]>]>,
    r: &Reference,
    a: Option<&[Dist]>,
) -> Result<RunOut> {
    let t = ids.len();
    let mut routes = vec![vec![[0u16; K]; t]; LAYERS];
    let mut used = vec![vec![[0u16; K]; t]; LAYERS];
    let mut forced = vec![0usize; LAYERS];
    let mut x: Vec<Vec<f32>> = vec![Vec::new(); 2 * LAYERS];
    let mut on_x = |site: Option<(usize, Half)>, pos0: usize, xs: &[f32]| -> Result<()> {
        if let Some((l, h)) = site {
            let k = 2 * l + (h == Half::Mlp) as usize;
            let n = xs.len() / RESID;
            for p in (pos0.next_multiple_of(STRIDE)..pos0 + n).step_by(STRIDE) {
                x[k].extend_from_slice(&xs[(p - pos0) * RESID..][..RESID]);
            }
        }
        Ok(())
    };
    let mut router = |l: usize, pos0: usize, n: usize, logits: &mut [f32]| -> Result<bool> {
        let mut changed = false;
        for i in 0..n {
            let row = &mut logits[i * ROUTER_ROWS..i * ROUTER_ROWS + NE];
            let own = top8(row);
            routes[l][pos0 + i] = own;
            used[l][pos0 + i] = own;
            if let Some(tg) = target {
                let want = tg[l][pos0 + i];
                if own != want {
                    for (e, v) in row.iter_mut().enumerate() {
                        if !want.contains(&(e as u16)) {
                            *v = -1e30;
                        }
                    }
                    used[l][pos0 + i] = want;
                    forced[l] += 1;
                    changed = true;
                }
            }
        }
        Ok(changed)
    };
    let mut no_override = |_: usize, _: Half, _: usize, _: usize| -> Result<Option<Vec<f32>>> { Ok(None) };
    let mut dists = vec![Dist::default(); t];
    let mut kl_ref = vec![(0f64, false); t];
    let mut kl_a = vec![(0f64, false); t];
    e.reset()?;
    {
        let mut probe = Probe { layers: LAYERS, y_override: &mut no_override, on_x: &mut on_x, router: Some(&mut router) };
        for c in ids.chunks(chunk) {
            e.feed_all_logits_probe(c, Some(&mut probe), &mut |pos, rows| {
                let res: Vec<(Dist, (f64, bool), (f64, bool))> = rows
                    .par_chunks_exact(VOCAB)
                    .enumerate()
                    .map(|(i, l)| {
                        let p = pos + i;
                        let kr = kl(&r.topk_ids[p * r.k..(p + 1) * r.k], &r.topk_lp[p * r.k..(p + 1) * r.k], r.tail[p], l);
                        let ka = a.map_or((0.0, true), |a| kl(&a[p].ids, &a[p].lp, a[p].tail, l));
                        (dist(l), kr, ka)
                    })
                    .collect();
                for (i, (d, kr, ka)) in res.into_iter().enumerate() {
                    dists[pos + i] = d;
                    kl_ref[pos + i] = kr;
                    kl_a[pos + i] = ka;
                }
                Ok(())
            })?;
        }
    }
    Ok(RunOut { routes, used, forced, x, dists, kl_ref, kl_a })
}

fn flips(a: &[[u16; K]], b: &[[u16; K]]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// Median over rows of per-row rel-L2 of `a` vs `b` (rows of RESID).
fn median_rel(a: &[f32], b: &[f32]) -> f64 {
    let mut r: Vec<f64> = a
        .chunks_exact(RESID)
        .zip(b.chunks_exact(RESID))
        .map(|(x, y)| {
            let (mut d, mut n) = (0f64, 0f64);
            for (&u, &v) in x.iter().zip(y) {
                d += (u as f64 - v as f64).powi(2);
                n += (v as f64).powi(2);
            }
            (d / n.max(1e-300)).sqrt()
        })
        .collect();
    if r.is_empty() {
        return f64::NAN;
    }
    r.sort_by(f64::total_cmp);
    r[r.len() / 2]
}

fn summary(label: &str, v: &[(f64, bool)]) {
    let mut k: Vec<f64> = v.iter().map(|x| x.0).collect();
    k.sort_by(f64::total_cmp);
    let mean = k.iter().sum::<f64>() / k.len() as f64;
    let top1 = v.iter().filter(|x| x.1).count() as f64 / v.len() as f64;
    println!(
        "{label:>10}: KL mean {mean:.3e} median {:.3e} p99 {:.3e}, top-1 {:.2}%",
        k[k.len() / 2],
        k[((k.len() - 1) as f64 * 0.99) as usize],
        100.0 * top1
    );
}

/// Load options with the QSA format pinned to f16 / f16 (the KL gates'
/// format) unless `GROUT_QWEN4_KV` / `GROUT_QWEN4_INDEXER` set one; the
/// engine default is nvfp4 + fp8.
fn f16_opts() -> Result<grout::qwen4::engine::LoadOpts> {
    let mut o = grout::qwen4::engine::LoadOpts::from_env()?;
    o.qsa = grout::qwen4::qsa::QsaFormat::resolve_or(None, None, grout::qwen4::qsa::QsaFormat::F16)?;
    Ok(o)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let r = load_reference(&args.reference)?;
    let t = args.tokens.min(r.ids.len());
    let ids = &r.ids[..t];
    let trace = args.trace.as_ref().map(|p| load_trace(p, t)).transpose()?;
    let t_max = args.chunk_a.max(args.chunk_b);
    let mut e = Qwen4Engine::load_with(&args.model, (t + 64).next_multiple_of(1024), t_max, f16_opts()?)?;
    let ref_routes = trace.as_ref().map(|tr| tr.routes.as_slice());
    let tgt_a = match args.force_a {
        Force::None => None,
        Force::Ref => Some(ref_routes.context("--force-a ref needs --trace")?),
        Force::A => anyhow::bail!("--force-a a makes no sense"),
    };
    let auto = grout::qwen4::gdn::wy::wy_min_t();
    set_gdn(args.gdn_a, auto);
    let t0 = Instant::now();
    let a = run(&mut e, ids, args.chunk_a, tgt_a, &r, None)?;
    println!("run A (chunk {}, force {}) {:.1}s", args.chunk_a, args.force_a.to_possible_value().unwrap().get_name(), t0.elapsed().as_secs_f64());
    let b = if args.skip_b {
        None
    } else {
        let tgt_b = match args.force_b {
            Force::None => None,
            Force::A => Some(a.used.as_slice()),
            Force::Ref => Some(ref_routes.context("--force-b ref needs --trace")?),
        };
        set_gdn(args.gdn_b, auto);
        let t0 = Instant::now();
        let b = run(&mut e, ids, args.chunk_b, tgt_b, &r, Some(&a.dists))?;
        println!("run B (chunk {}, force {}) {:.1}s", args.chunk_b, args.force_b.to_possible_value().unwrap().get_name(), t0.elapsed().as_secs_f64());
        Some(b)
    };
    println!(
        "{:>3} {:>7} {:>7} {:>9} {:>9} | {:>7} {:>7} {:>9} {:>9} {:>9} {:>9}",
        "L", "flipAr", "forcA", "XArefAtt", "XArefMlp", "flipBA", "forcB", "XBA_att", "XBA_mlp", "XBrefAtt", "XBrefMlp"
    );
    for l in 0..LAYERS {
        let tr = trace.as_ref();
        let far = tr.map_or(0, |tr| flips(&a.routes[l], &tr.routes[l]));
        let xar = |h: usize| tr.map_or(f64::NAN, |tr| median_rel(&a.x[2 * l + h], &tr.x[2 * l + h]));
        print!("{l:>3} {far:>7} {:>7} {:>9.2e} {:>9.2e} |", a.forced[l], xar(0), xar(1));
        if let Some(b) = &b {
            let fba = flips(&b.routes[l], &a.routes[l]);
            let xbr = |h: usize| tr.map_or(f64::NAN, |tr| median_rel(&b.x[2 * l + h], &tr.x[2 * l + h]));
            print!(
                " {fba:>7} {:>7} {:>9.2e} {:>9.2e} {:>9.2e} {:>9.2e}",
                b.forced[l],
                median_rel(&b.x[2 * l], &a.x[2 * l]),
                median_rel(&b.x[2 * l + 1], &a.x[2 * l + 1]),
                xbr(0),
                xbr(1)
            );
        }
        println!();
    }
    summary("ref ‖ A", &a.kl_ref);
    if let Some(b) = &b {
        summary("ref ‖ B", &b.kl_ref);
        summary("A ‖ B", &b.kl_a);
    }
    Ok(())
}
