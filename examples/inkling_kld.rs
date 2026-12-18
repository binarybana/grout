//! Inkling numerics study: teacher-forced KL divergence and top-1 agreement
//! of grout's next-token distributions against a transformers reference
//! dumped by `scripts/inkling_kld_reference.py` (fp32 for the gold run).
//!
//! ```text
//! flock /tmp/gpu.lock cargo run --release --example inkling_kld -- \
//!     --ref /tmp/kld_ref.safetensors --mode prefill --chunk 4096
//! ```
//!
//! `--mode prefill` scores every position from the prefill path (chunks of
//! `--chunk` tokens); `--mode decode` prefills `--decode-from` tokens and
//! scores single-token steps after that (the graph-replayed decode path);
//! `--mode verify` scores speculative-verify blocks after `--decode-from`.
//!
//! KL(P_ref || Q) uses the reference's top-k with the rest merged into one
//! bucket (a tight lower bound when the top-k holds nearly all of P).

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use grout::inkling::{InklingEngine, config::MTP_BLOCK};

use rayon::prelude::*;
use safetensors::SafeTensors;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Mode {
    Prefill,
    Decode,
    /// Teacher-forced `MTP_BLOCK`-token verify blocks (`verify` + `commit`).
    Verify,
}

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/inkling_2_mini")]
    model: PathBuf,
    /// Reference dump from `scripts/inkling_kld_reference.py` (or `--save-ref`).
    #[arg(long = "ref", required_unless_present = "save_ref")]
    reference: Option<PathBuf>,
    /// Instead of scoring, write this run's own top-k as a reference dump
    /// (prefill path over `--text-file`), for grout-against-grout checks past
    /// the fp32 reference's context limit.
    #[arg(long, requires = "text_file")]
    save_ref: Option<PathBuf>,
    /// `--save-ref`: UTF-8 corpus, tokenized raw.
    #[arg(long)]
    text_file: Option<PathBuf>,
    /// `--save-ref`: corpus tokens to use, after skipping `--offset`.
    #[arg(long, default_value_t = 131072)]
    tokens: usize,
    #[arg(long, default_value_t = 0)]
    offset: usize,
    #[arg(long, default_value_t = 256)]
    topk: usize,
    #[arg(long, value_enum, default_value = "prefill")]
    mode: Mode,
    /// Prefill chunk (the engine's t_max).
    #[arg(long, default_value_t = 4096)]
    chunk: usize,
    /// Decode mode: prompt tokens fed by prefill before the scored steps.
    #[arg(long, default_value_t = 1)]
    decode_from: usize,
    /// Verify mode: commit only 1..=8 rows of each block (cycling), so later
    /// blocks run after conv-state rollbacks; only committed rows are scored.
    #[arg(long)]
    partial_commits: bool,
    /// Score at most this many positions (decode: steps).
    #[arg(long)]
    limit: Option<usize>,
    /// Print our and the reference's top tokens at these positions.
    #[arg(long, value_delimiter = ',')]
    show: Vec<usize>,
    /// Write per-position `pos,kl,top1,ref_p1` CSV here.
    #[arg(long)]
    dump: Option<PathBuf>,
}

struct Reference {
    ids: Vec<u32>,
    k: usize,
    topk_ids: Vec<u32>,
    topk_lp: Vec<f32>,
    tail: Vec<f32>,
    next_lp: Vec<f32>,
}

fn load_reference(path: &PathBuf) -> Result<Reference> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let st = SafeTensors::deserialize(&bytes)?;
    let get = |n: &str| st.tensor(n).with_context(|| format!("missing {n}"));
    let f32s = |n: &str| -> Result<Vec<f32>> {
        Ok(get(n)?.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    };
    let ids = get("input_ids")?
        .data()
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as u32)
        .collect();
    let tk = get("topk_ids")?;
    let k = tk.shape()[1];
    let topk_ids = tk.data().chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as u32).collect();
    Ok(Reference { ids, k, topk_ids, topk_lp: f32s("topk_logprobs")?, tail: f32s("tail_mass")?, next_lp: f32s("next_logprob")? })
}

/// Per-position comparison of our logits with the reference.
#[derive(Clone, Copy, Default)]
struct Score {
    pos: usize,
    kl: f64,
    top1: bool,
    /// Reference probability of its own top token (how confident P is).
    ref_p1: f64,
    /// Our log-prob of the corpus' next token (NaN at the last position).
    next_lq: f64,
}

fn score(r: &Reference, pos: usize, logits: &[f32]) -> Score {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max + logits.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln();
    let lq = |j: usize| logits[j] as f64 - lse;
    let ids = &r.topk_ids[pos * r.k..(pos + 1) * r.k];
    let lps = &r.topk_lp[pos * r.k..(pos + 1) * r.k];
    let (mut kl, mut q_top) = (0f64, 0f64);
    for (&j, &lp) in ids.iter().zip(lps) {
        let (lp, lqj) = (lp as f64, lq(j as usize));
        kl += lp.exp() * (lp - lqj);
        q_top += lqj.exp();
    }
    let p_rest = r.tail[pos] as f64;
    if p_rest > 1e-12 {
        let q_rest = (1.0 - q_top).max(1e-30);
        kl += p_rest * (p_rest.ln() - q_rest.ln());
    }
    let ours = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let next_lq = r.ids.get(pos + 1).map_or(f64::NAN, |&t| lq(t as usize));
    Score { pos, kl: kl.max(0.0), top1: ours as u32 == ids[0], ref_p1: (lps[0] as f64).exp(), next_lq }
}

fn report(label: &str, s: &[Score], r: &Reference) {
    if s.is_empty() {
        return;
    }
    let mut kls: Vec<f64> = s.iter().map(|x| x.kl).collect();
    kls.sort_by(f64::total_cmp);
    let q = |f: f64| kls[((kls.len() - 1) as f64 * f).round() as usize];
    let mean = kls.iter().sum::<f64>() / kls.len() as f64;
    let top1 = s.iter().filter(|x| x.top1).count() as f64 / s.len() as f64;
    let with_next: Vec<&Score> = s.iter().filter(|x| !x.next_lq.is_nan()).collect();
    let (mut ours, mut theirs) = (0f64, 0f64);
    for x in &with_next {
        ours += x.next_lq;
        theirs += r.next_lp[x.pos] as f64;
    }
    let n = with_next.len().max(1) as f64;
    println!(
        "{label:>14} {:>6} {mean:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e} {:>8.3}% {:>8.3} {:>8.3}",
        s.len(),
        q(0.5),
        q(0.99),
        kls[kls.len() - 1],
        100.0 * top1,
        (-theirs / n).exp(),
        (-ours / n).exp(),
    );
}

/// `--save-ref`: this run's top-k log-probs, in the reference file format.
fn save_reference(args: &Args, out: &PathBuf) -> Result<()> {
    use safetensors::{Dtype, tensor::TensorView};
    let text = std::fs::read_to_string(args.text_file.as_ref().expect("clap requires it"))?;
    let max_seq = (args.tokens + 64).next_multiple_of(1024);
    let mut engine = InklingEngine::load(&args.model, max_seq, args.chunk)?;
    let all = engine.encode(&text)?;
    ensure!(all.len() >= args.offset + args.tokens, "corpus has {} tokens", all.len());
    let ids = all[args.offset..args.offset + args.tokens].to_vec();
    let (t, k) = (ids.len(), args.topk);
    let vocab = engine.config().text.unpadded_vocab_size;
    let (mut topk_ids, mut topk_lp) = (vec![0i32; t * k], vec![0f32; t * k]);
    let (mut tail, mut next_lp) = (vec![0f32; t], vec![0f32; t - 1]);
    engine.reset()?;
    let start = Instant::now();
    engine.feed_all_logits(&ids, &mut |pos, rows| {
        let rows: Vec<(Vec<i32>, Vec<f32>, f32, f32)> = rows
            .par_chunks_exact(vocab)
            .enumerate()
            .map(|(i, l)| {
                let max = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                let lse = max + l.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln();
                let mut idx: Vec<usize> = (0..l.len()).collect();
                idx.select_nth_unstable_by(k, |&a, &b| l[b].total_cmp(&l[a]));
                idx.truncate(k);
                idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
                let lps: Vec<f32> = idx.iter().map(|&j| (l[j] as f64 - lse) as f32).collect();
                let mass: f64 = lps.iter().map(|&x| (x as f64).exp()).sum();
                let nxt = ids.get(pos + i + 1).map_or(0.0, |&n| (l[n as usize] as f64 - lse) as f32);
                (idx.iter().map(|&j| j as i32).collect(), lps, (1.0 - mass).max(0.0) as f32, nxt)
            })
            .collect();
        for (i, (ti, tl, ta, nx)) in rows.into_iter().enumerate() {
            let p = pos + i;
            topk_ids[p * k..(p + 1) * k].copy_from_slice(&ti);
            topk_lp[p * k..(p + 1) * k].copy_from_slice(&tl);
            tail[p] = ta;
            if p + 1 < t {
                next_lp[p] = nx;
            }
        }
        Ok(())
    })?;
    let ids64: Vec<u8> = ids.iter().flat_map(|&x| (x as i64).to_le_bytes()).collect();
    let tid: Vec<u8> = topk_ids.iter().flat_map(|x| x.to_le_bytes()).collect();
    let tlp: Vec<u8> = topk_lp.iter().flat_map(|x| x.to_le_bytes()).collect();
    let tl: Vec<u8> = tail.iter().flat_map(|x| x.to_le_bytes()).collect();
    let nl: Vec<u8> = next_lp.iter().flat_map(|x| x.to_le_bytes()).collect();
    let views = vec![
        ("input_ids", TensorView::new(Dtype::I64, vec![t], &ids64)?),
        ("topk_ids", TensorView::new(Dtype::I32, vec![t, k], &tid)?),
        ("topk_logprobs", TensorView::new(Dtype::F32, vec![t, k], &tlp)?),
        ("tail_mass", TensorView::new(Dtype::F32, vec![t], &tl)?),
        ("next_logprob", TensorView::new(Dtype::F32, vec![t - 1], &nl)?),
    ];
    safetensors::serialize_to_file(views, None, out)?;
    let ppl = (-next_lp.iter().map(|&x| x as f64).sum::<f64>() / (t - 1) as f64).exp();
    println!("wrote {} ({t} tokens, top-{k}, ppl {ppl:.3}) in {:.0}s", out.display(), start.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(out) = &args.save_ref {
        return save_reference(&args, out);
    }
    let r = load_reference(args.reference.as_ref().expect("clap requires it"))?;
    let t = r.ids.len();
    ensure!(t >= 2, "reference has {t} tokens");
    let max_seq = (t + 64).next_multiple_of(1024);
    let mut engine = InklingEngine::load(&args.model, max_seq, args.chunk)?;
    engine.reset()?;

    let start = Instant::now();
    let mut scores: Vec<Score> = Vec::with_capacity(t);
    let mut shown: Vec<(usize, Vec<(u32, f32)>)> = Vec::new();
    let mut keep = |pos: usize, l: &[f32]| {
        if args.show.contains(&pos) {
            let max = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = max + l.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln();
            let mut idx: Vec<usize> = (0..l.len()).collect();
            idx.select_nth_unstable_by(5, |&a, &b| l[b].total_cmp(&l[a]));
            idx.truncate(5);
            idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
            shown.push((pos, idx.iter().map(|&i| (i as u32, (l[i] as f64 - lse).exp() as f32)).collect()));
        }
    };
    match args.mode {
        Mode::Prefill => {
            let n = args.limit.unwrap_or(t).min(t);
            let vocab = engine.config().text.unpadded_vocab_size;
            engine.feed_all_logits(&r.ids[..n], &mut |pos, rows| {
                scores.par_extend(rows.par_chunks_exact(vocab).enumerate().map(|(i, l)| score(&r, pos + i, l)));
                for (i, l) in rows.chunks_exact(vocab).enumerate() {
                    keep(pos + i, l);
                }
                Ok(())
            })?;
        }
        Mode::Decode => {
            let from = args.decode_from;
            ensure!(from >= 1 && from < t, "--decode-from must be in 1..{t}");
            let end = args.limit.map_or(t, |l| (from + l).min(t));
            engine.feed(&r.ids[..from])?;
            for pos in from..end {
                let logits = engine.step(r.ids[pos])?;
                scores.push(score(&r, pos, &logits));
                keep(pos, &logits);
            }
        }
        Mode::Verify => {
            let from = args.decode_from;
            ensure!(from >= 1 && from < t, "--decode-from must be in 1..{t}");
            let end = args.limit.map_or(t, |l| (from + l).min(t));
            engine.feed(&r.ids[..from])?;
            let (mut pos, mut round) = (from, 0usize);
            while pos + MTP_BLOCK <= end {
                engine.verify(&r.ids[pos..pos + MTP_BLOCK])?;
                let rows = engine.verify_logits()?;
                let n = if args.partial_commits { 1 + round % MTP_BLOCK } else { MTP_BLOCK };
                scores.extend(rows[..n].iter().enumerate().map(|(i, l)| score(&r, pos + i, l)));
                for (i, l) in rows[..n].iter().enumerate() {
                    keep(pos + i, l);
                }
                engine.commit(n)?;
                pos += n;
                round += 1;
            }
        }
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "{} positions in {secs:.1}s ({} mode, chunk {}), reference top-{}: mean tail mass {:.2e}",
        scores.len(),
        match args.mode {
            Mode::Prefill => "prefill",
            Mode::Decode => "decode",
            Mode::Verify if args.partial_commits => "verify, partial commits",
            Mode::Verify => "verify",
        },
        args.chunk,
        r.k,
        r.tail.iter().map(|&x| x as f64).sum::<f64>() / t as f64
    );
    println!(
        "{:>14} {:>6} {:>10} {:>10} {:>10} {:>10} {:>9} {:>8} {:>8}",
        "positions", "n", "KL mean", "median", "p99", "max", "top-1", "ppl ref", "ppl ours"
    );
    report("all", &scores, &r);
    for (lo, hi) in [
        (0, 1024),
        (1024, 8192),
        (8192, 32768),
        (32768, 65536),
        (65536, 131072),
        (131072, 262144),
        (262144, 524288),
        (524288, usize::MAX),
    ] {
        let b: Vec<Score> = scores.iter().filter(|s| s.pos >= lo && s.pos < hi).copied().collect();
        if !b.is_empty() && b.len() < scores.len() {
            let hi = if hi == usize::MAX { "end".into() } else { hi.to_string() };
            report(&format!("{lo}-{hi}"), &b, &r);
        }
    }
    // Confident disagreements are the interesting ones: the reference was
    // sure and we picked something else.
    let mut worst = scores.clone();
    worst.sort_by(|a, b| b.kl.total_cmp(&a.kl));
    let w: Vec<String> = worst.iter().take(6).map(|s| format!("{}: {:.2} (p1 {:.2})", s.pos, s.kl, s.ref_p1)).collect();
    println!("largest KL: {}", w.join(", "));
    let tok = |i: u32| grout::tok::TokenizerExt::decode_ids(engine.tokenizer(), &[i], false).unwrap_or_default();
    for (pos, top) in &shown {
        let ours: Vec<String> = top.iter().map(|(i, p)| format!("{:?} {p:.3}", tok(*i))).collect();
        let theirs: Vec<String> = (0..5)
            .map(|j| format!("{:?} {:.3}", tok(r.topk_ids[pos * r.k + j]), r.topk_lp[pos * r.k + j].exp()))
            .collect();
        println!("pos {pos}: ours [{}]\n{:>w$}ref  [{}]", ours.join(", "), "", theirs.join(", "), w = pos.to_string().len() + 6);
    }
    if let Some(path) = &args.dump {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(f, "pos,kl,top1,ref_p1")?;
        for s in &scores {
            writeln!(f, "{},{:.6e},{},{:.6}", s.pos, s.kl, s.top1 as u8, s.ref_p1)?;
        }
    }
    Ok(())
}
