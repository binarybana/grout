//! Gate G2: full-vocabulary KL of the engine against stored reference logits
//! (`../hf_models/muse_glimmer_ref/kld/<set>.<bf16|w4a16>.safetensors`, REFERENCE.md "Dumps").
//!
//! ```text
//! gpu-run -m "glimmer kld" -M 14 -- target/release/examples/glimmer_kld --reference bf16 --mlp dynamic
//! gpu-run -m "glimmer kld decode" -M 14 -- target/release/examples/glimmer_kld --mode decode --decode-from 1024 --decode-n 256
//! ```
//!
//! Prefill mode: chunked prefill, KL at the reference's sampled `rows`, teacher-forced loss at every position. Decode
//! mode: prefill `decode-from` tokens, then feed `decode-n` tokens one at a time; metrics over those rows only. One
//! line per set and a token-weighted total: KL(ref || ours) mean / p99 / max, top-1 disagreement with the reference,
//! mean loss of both and their difference (nats/token; positive = ours is worse).
//!
//! `--splices FILE` compares trellis bit allocations in one run: each line is a name and `--take` selections of
//! `glimmer_trellis --splice` (or none), applied to the packed file of `--trellis-mlp`. No file is written.

use anyhow::{Context as _, Result, ensure};
use clap::Parser;
use grout::glimmer::config::VOCAB;
use grout::tok::TokenizerExt;
use grout::glimmer::engine::{BlockKind, BlockOpts, Engine, EngineOptions, LOGIT_ROWS, MlpPrefill, Policy, argmax};
use grout::glimmer::trellis::{PackedTrellisReader, Take};
use grout::glimmer::weights::swap_trellis;
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/muse_glimmer_1_5_nvfp4")]
    model: PathBuf,
    #[arg(long, default_value = "../hf_models/muse_glimmer_ref/kld")]
    refs: PathBuf,
    /// Reference logits: bf16 (quality) or w4a16 (implementation).
    #[arg(long, default_value = "bf16")]
    reference: String,
    #[arg(long, default_value = "code,tools,prose,multilingual,repeat,long")]
    sets: String,
    /// prefill | decode
    #[arg(long, default_value = "prefill")]
    mode: String,
    /// reference | fast
    #[arg(long, default_value = "reference")]
    arith: String,
    /// Prefill arithmetic on top of --arith: w4a16 | static | dynamic (MLPs only) | w4a4x2 (all projections).
    #[arg(long)]
    mlp: Option<String>,
    /// Global KV format; f16 unless given, so that a run measures the arithmetic alone (`decode` mode: the format compared).
    #[arg(long)]
    kv_dtype: Option<String>,
    #[arg(long, default_value_t = 2048)]
    chunk: usize,
    /// Also list this many rows with the largest KL per set.
    #[arg(long, default_value_t = 0)]
    worst: usize,
    /// Writes `set position KL` of every row here, for paired comparisons of two runs.
    #[arg(long)]
    dump_rows: Option<PathBuf>,
    /// Writes `set position loss reference_loss` of every position here (not only those with reference logits).
    #[arg(long)]
    dump_loss: Option<PathBuf>,
    #[arg(long, default_value_t = 1024)]
    decode_from: usize,
    #[arg(long, default_value_t = 256)]
    decode_n: usize,
    /// Decode mode: rows per step block (1..=16). In `fast` a row has the same bits in every block size, so 16 measures
    /// one-at-a-time decoding, faster.
    #[arg(long, default_value_t = 1)]
    block: usize,
    /// Mode `kv`: compares KV formats in the engine itself (no reference): prefills `depths` tokens of this text, then
    /// feeds `decode-n` more in step blocks; KL(--kv-base || --kv-dtype) over those rows.
    #[arg(long)]
    text: Option<PathBuf>,
    #[arg(long, default_value = "f16")]
    kv_base: String,
    #[arg(long, value_delimiter = ',', default_value = "16384,65536,131072")]
    depths: Vec<usize>,
    /// Optional 3inst trellis MLP weight file (replaces the NVFP4 MLPs, which are not loaded).
    #[arg(long)]
    trellis_mlp: Option<PathBuf>,
    /// See above. `--dump-rows` then gets the name appended and a fourth column, KL(first line || this line), which shows
    /// what a change of few matrices does with less noise than the difference of two KLs.
    #[arg(long, requires = "trellis_mlp")]
    splices: Option<PathBuf>,
}

struct Set {
    map: Mmap,
}

impl Set {
    fn ints(&self, n: &str) -> Result<Vec<usize>> {
        let st = SafeTensors::deserialize(&self.map)?;
        let t = st.tensor(n).with_context(|| n.to_string())?;
        Ok(match t.dtype() {
            Dtype::I64 => t.data().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as usize).collect(),
            Dtype::I32 => t.data().chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as usize).collect(),
            d => anyhow::bail!("{n}: dtype {d:?}"),
        })
    }

    fn floats(&self, n: &str, r: std::ops::Range<usize>) -> Result<Vec<f32>> {
        let st = SafeTensors::deserialize(&self.map)?;
        let t = st.tensor(n).with_context(|| n.to_string())?;
        Ok(match t.dtype() {
            Dtype::F32 => t.data()[r.start * 4..r.end * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            Dtype::F16 => t.data()[r.start * 2..r.end * 2]
                .chunks_exact(2)
                .map(|c| cutile::core::f16::from_le_bytes(c.try_into().unwrap()).to_f32())
                .collect(),
            d => anyhow::bail!("{n}: dtype {d:?}"),
        })
    }
}

/// log(sum(exp(v))) in f64.
fn lse(v: &[f32]) -> f64 {
    let m = v.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m
}

#[derive(Default, Clone)]
struct Stats {
    kl: Vec<f64>,
    /// (KL, position) of every row.
    at: Vec<(f64, usize)>,
    /// KL of the rows against [`First`].
    kl_first: Vec<f64>,
    miss: usize,
    loss: f64,
    ref_loss: f64,
    n: usize,
    /// (position, loss, reference loss) of every row with a next token.
    tok: Vec<(usize, f64, f64)>,
}

impl Stats {
    fn line(&self, name: &str) -> String {
        let mut k = self.kl.clone();
        k.sort_by(f64::total_cmp);
        let p99 = k.get(((k.len() as f64 * 0.99).ceil() as usize).max(1) - 1).copied().unwrap_or(f64::NAN);
        let rows = k.len().max(1) as f64;
        let n = self.n.max(1) as f64;
        format!(
            "{name:<14} rows {:5}  KL mean {:.4e}  p99 {p99:.3e}  max {:.3e}  top-1 miss {:5.2}%  loss {:.4} ref {:.4} delta {:+.5} ({} tokens)",
            k.len(),
            k.iter().sum::<f64>() / rows,
            k.last().copied().unwrap_or(f64::NAN),
            100.0 * self.miss as f64 / rows,
            self.loss / n,
            self.ref_loss / n,
            (self.loss - self.ref_loss) / n,
            self.n
        )
    }

    fn merge(&mut self, o: &Stats) {
        self.kl.extend(&o.kl);
        self.at.extend(&o.at);
        self.kl_first.extend(&o.kl_first);
        self.miss += o.miss;
        self.loss += o.loss;
        self.ref_loss += o.ref_loss;
        self.n += o.n;
        self.tok.extend(&o.tok);
    }
}

/// Logits of the first run's KL rows, by set and position.
type First = std::sync::Mutex<std::collections::HashMap<(usize, usize), Vec<f32>>>;

/// KL of two rows of logits.
fn kl_of(f: &[f32], q: &[f32]) -> f64 {
    let (zf, zq) = (lse(f), lse(q));
    f.iter().zip(q).map(|(&a, &b)| (a as f64 - zf).exp() * ((a as f64 - zf) - (b as f64 - zq))).sum()
}

fn mean_se(x: &[f64]) -> String {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    format!("{m:+.5} +- {:.5} (standard error)", (var / n).sqrt())
}

/// See `Args::text`.
fn kv_formats(args: &Args, policy: Policy) -> Result<()> {
    let path = args.text.as_ref().context("--mode kv needs --text")?;
    let tok = grout::tok::load(&args.model.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let mut ids = vec![grout::glimmer::config::BOS];
    ids.extend(tok.encode_ids(&std::fs::read_to_string(path)?, false).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?);
    let max = args.depths.iter().max().context("--depths")? + args.decode_n;
    ensure!(ids.len() > max, "{} has {} tokens, {} needed", path.display(), ids.len(), max + 1);
    let opts = |kv: &str| EngineOptions { max_seq: max, chunk: args.chunk, policy, kv: Some(kv.into()), ..Default::default() };
    let other = args.kv_dtype.clone().unwrap_or_else(|| "nvfp4,own".into());
    let mut e = Engine::load(&args.model, &opts(&args.kv_base))?;
    let (stream, weights) = (e.stream().clone(), e.weights.clone());
    let run = |e: &mut Engine, d: usize| -> Result<Vec<f32>> {
        e.reset();
        e.prefill(&ids[..d])?;
        let mut out = Vec::with_capacity(args.decode_n * VOCAB);
        for c in ids[d..d + args.decode_n].chunks(args.block) {
            e.forward_block(c, BlockKind::Step, &mut BlockOpts::default())?;
            e.commit(c.len())?;
            out.extend(e.read_logits(0, c.len())?);
        }
        Ok(out)
    };
    println!("mode kv: KL({} || {other}) of {} decoded rows per depth, prefill chunk {}, policy {policy:?}", args.kv_base, args.decode_n, args.chunk);
    let mut all = Vec::new();
    // One depth at a time: the logits of all rows are kept on the host.
    for &d in &args.depths {
        let f = run(&mut e, d)?;
        drop(e);
        let mut q = Engine::new(stream.clone(), weights.clone(), &opts(&other))?;
        let g = run(&mut q, d)?;
        drop(q);
        let part: Vec<Stats> = f
            .par_chunks(VOCAB)
            .zip(g.par_chunks(VOCAB))
            .enumerate()
            .map(|(i, (a, b))| {
                let (za, zb, next) = (lse(a), lse(b), ids[d + i + 1] as usize);
                let kl = a.iter().zip(b).map(|(&x, &y)| (x as f64 - za).exp() * ((x as f64 - za) - (y as f64 - zb))).sum();
                Stats {
                    kl: vec![kl],
                    at: vec![(kl, d + i)],
                    kl_first: Vec::new(),
                    miss: (argmax(a) != argmax(b)) as usize,
                    loss: zb - b[next] as f64,
                    ref_loss: za - a[next] as f64,
                    n: 1,
                    tok: Vec::new(),
                }
            })
            .collect();
        let mut st = Stats::default();
        part.iter().for_each(|s| st.merge(s));
        println!("{}", st.line(&format!("depth {d}")));
        // Paired per token, as if tokens were independent (they are not quite: read it as a lower bound).
        let diff: Vec<f64> = part.iter().map(|s| s.loss - s.ref_loss).collect();
        println!("  loss delta {}", mean_se(&diff));
        all.extend(diff);
        e = Engine::new(stream.clone(), weights.clone(), &opts(&args.kv_base))?;
    }
    println!("all depths: {} tokens, loss delta {}", all.len(), mean_se(&all));
    Ok(())
}

/// Scores every set with the engine as it is.
fn score_sets(e: &mut Engine, args: &Args, sets: &[(String, Set)], decode: bool, first: Option<&First>, dump_rows: Option<&Path>) -> Result<()> {
    let mut total = Stats::default();
    let (mut dump, mut losses) = (String::new(), String::new());
    for (si, (name, set)) in sets.iter().enumerate() {
        let ids: Vec<u32> = set.ints("input_ids")?.into_iter().map(|x| x as u32).collect();
        let mut row_at = vec![usize::MAX; ids.len()];
        set.ints("rows")?.iter().enumerate().for_each(|(i, &r)| row_at[r] = i);
        let ref_lp = set.floats("next_logprob", 0..ids.len() - 1)?;
        let mut st = Stats::default();
        // Adds the engine's last block's rows `0..t` at positions `pos0..`.
        let score = |e: &Engine, pos0: usize, t: usize, st: &mut Stats| -> Result<()> {
            for r0 in (0..t).step_by(LOGIT_ROWS) {
                let n = LOGIT_ROWS.min(t - r0);
                let l = e.read_logits(r0, n)?;
                let part: Vec<Stats> = l
                    .par_chunks(VOCAB)
                    .enumerate()
                    .map(|(i, q)| -> Result<Stats> {
                        let p = pos0 + r0 + i;
                        let zq = lse(q);
                        let mut s = Stats::default();
                        if p + 1 < ids.len() {
                            s.loss = zq - q[ids[p + 1] as usize] as f64;
                            s.ref_loss = -ref_lp[p] as f64;
                            s.n = 1;
                            s.tok.push((p, s.loss, s.ref_loss));
                        }
                        if row_at[p] != usize::MAX {
                            let f = set.floats("logits", row_at[p] * VOCAB..(row_at[p] + 1) * VOCAB)?;
                            let kl = kl_of(&f, q);
                            s.kl.push(kl);
                            s.at.push((kl, p));
                            s.miss = (argmax(&f) != argmax(q)) as usize;
                            if let Some(first) = first {
                                let at = first.lock().unwrap().remove(&(si, p));
                                s.kl_first.push(at.as_ref().map_or(0.0, |b| kl_of(b, q)));
                                first.lock().unwrap().insert((si, p), at.unwrap_or_else(|| q.to_vec()));
                            }
                        }
                        Ok(s)
                    })
                    .collect::<Result<_>>()?;
                part.iter().for_each(|s| st.merge(s));
            }
            Ok(())
        };
        e.reset();
        if decode {
            // Past the middle only if the whole decode fits behind it.
            let fits = args.decode_from + args.decode_n <= ids.len();
            let from = if fits { args.decode_from } else { args.decode_from.min(ids.len() / 2) };
            e.prefill(&ids[..from])?;
            ensure!(args.block == 1 || e.rows_independent(), "--block > 1 needs --arith fast");
            let mut p = from;
            for c in ids[from..(from + args.decode_n).min(ids.len())].chunks(args.block) {
                e.forward_block(c, BlockKind::Step, &mut BlockOpts::default())?;
                e.commit(c.len())?;
                score(&e, p, c.len(), &mut st)?;
                p += c.len();
            }
        } else {
            e.prefill_with(&ids, None, &[], &mut |e, pos0, t| score(e, pos0, t, &mut st))?;
        }
        println!("{}", st.line(name));
        for (i, (k, p)) in st.at.iter().enumerate() {
            let first = st.kl_first.get(i).map_or(String::new(), |k| format!(" {k:e}"));
            dump.push_str(&format!("{name} {p} {k:e}{first}\n"));
        }
        for (p, l, r) in &st.tok {
            losses.push_str(&format!("{name} {p} {l} {r}\n"));
        }
        if args.worst > 0 {
            st.at.sort_by(|a, b| b.0.total_cmp(&a.0));
            let v: Vec<String> = st.at.iter().take(args.worst).map(|(k, p)| format!("{p}: {k:.2e}")).collect();
            println!("  worst rows {}", v.join("  "));
        }
        total.merge(&st);
    }
    if let Some(p) = dump_rows {
        std::fs::write(p, dump)?;
    }
    if let Some(p) = &args.dump_loss {
        std::fs::write(p, losses)?;
    }
    println!("{}", total.line("TOTAL"));
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut policy = Policy::parse(&args.arith)?;
    if let Some(m) = &args.mlp {
        policy.mlp_prefill = MlpPrefill::parse(m)?;
    }
    ensure!((1..=LOGIT_ROWS).contains(&args.block), "--block {}", args.block);
    if args.mode == "kv" {
        return kv_formats(&args, policy);
    }
    let sets: Vec<(String, Set)> = args
        .sets
        .split(',')
        .filter_map(|n| {
            let p = args.refs.join(format!("{n}.{}.safetensors", args.reference));
            match std::fs::File::open(&p) {
                Ok(f) => Some(unsafe { Mmap::map(&f) }.map(|map| (n.to_string(), Set { map })).map_err(Into::into)),
                Err(e) => {
                    eprintln!("SKIP {}: {e}", p.display());
                    None
                }
            }
        })
        .collect::<Result<_>>()?;
    ensure!(!sets.is_empty(), "no reference sets found");
    let lens = sets.iter().map(|(_, s)| Ok(s.ints("input_ids")?.len())).collect::<Result<Vec<_>>>()?;
    let opts = EngineOptions {
        max_seq: lens.iter().copied().max().unwrap_or(1),
        chunk: args.chunk,
        policy,
        kv: Some(args.kv_dtype.clone().unwrap_or_else(|| "f16".into())),
        trellis_mlp: args.trellis_mlp.clone(),
        ..Default::default()
    };
    let mut e = Engine::load(&args.model, &opts)?;
    println!("{}", e.weights.stats.summary());
    println!("reference {}  mode {}  policy {policy:?}  kv {:?}  chunk {}", args.reference, args.mode, args.kv_dtype, args.chunk);
    let decode = match args.mode.as_str() {
        "prefill" => false,
        "decode" => true,
        m => anyhow::bail!("--mode {m}"),
    };
    let Some(list) = &args.splices else { return score_sets(&mut e, &args, &sets, decode, None, args.dump_rows.as_deref()) };
    let base = args.trellis_mlp.as_ref().context("--trellis-mlp")?;
    let (stream, mut weights) = (e.stream().clone(), e.weights.clone());
    drop(e);
    let mut have = PackedTrellisReader::splice(base, &[])?;
    let first = First::default();
    for l in std::fs::read_to_string(list)?.lines().filter(|l| !l.trim().is_empty()) {
        let mut words = l.split_whitespace();
        let name = words.next().context("name")?;
        let takes = words.map(str::parse).collect::<Result<Vec<Take>>>()?;
        let mut new = PackedTrellisReader::splice(base, &takes)?;
        swap_trellis(Arc::get_mut(&mut weights).context("weights in use")?, &args.model, &stream, &have, &mut new)?;
        println!("== {name}: MLPs {:.3} GiB", new.info()?.bytes() as f64 / (1u64 << 30) as f64);
        have = new;
        let dump = args.dump_rows.as_ref().map(|p| PathBuf::from(format!("{}.{name}", p.display())));
        score_sets(&mut Engine::new(stream.clone(), weights.clone(), &opts)?, &args, &sets, decode, Some(&first), dump.as_deref())?;
    }
    Ok(())
}
