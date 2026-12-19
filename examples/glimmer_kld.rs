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

use anyhow::{Context as _, Result, ensure};
use clap::Parser;
use grout::glimmer::config::VOCAB;
use grout::glimmer::engine::{BlockKind, BlockOpts, Engine, EngineOptions, LOGIT_ROWS, MlpPrefill, Policy, argmax};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use std::path::PathBuf;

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
    /// Prefill MLP arithmetic on top of --arith: w4a16 | static | dynamic.
    #[arg(long)]
    mlp: Option<String>,
    #[arg(long)]
    kv_dtype: Option<String>,
    #[arg(long, default_value_t = 2048)]
    chunk: usize,
    /// Also list this many rows with the largest KL per set.
    #[arg(long, default_value_t = 0)]
    worst: usize,
    #[arg(long, default_value_t = 1024)]
    decode_from: usize,
    #[arg(long, default_value_t = 256)]
    decode_n: usize,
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
    miss: usize,
    loss: f64,
    ref_loss: f64,
    n: usize,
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
        self.miss += o.miss;
        self.loss += o.loss;
        self.ref_loss += o.ref_loss;
        self.n += o.n;
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut policy = Policy::parse(&args.arith)?;
    if let Some(m) = &args.mlp {
        policy.mlp_prefill = MlpPrefill::parse(m)?;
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
        kv: args.kv_dtype.clone(),
        ..Default::default()
    };
    let mut e = Engine::load(&args.model, &opts)?;
    println!("reference {}  mode {}  policy {policy:?}  kv {:?}  chunk {}", args.reference, args.mode, args.kv_dtype, args.chunk);
    let decode = match args.mode.as_str() {
        "prefill" => false,
        "decode" => true,
        m => anyhow::bail!("--mode {m}"),
    };
    let mut total = Stats::default();
    for (name, set) in &sets {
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
                        }
                        if row_at[p] != usize::MAX {
                            let f = set.floats("logits", row_at[p] * VOCAB..(row_at[p] + 1) * VOCAB)?;
                            let zf = lse(&f);
                            let kl = f.iter().zip(q).map(|(&a, &b)| (a as f64 - zf).exp() * ((a as f64 - zf) - (b as f64 - zq))).sum();
                            s.kl.push(kl);
                            s.at.push((kl, p));
                            s.miss = (argmax(&f) != argmax(q)) as usize;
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
            let from = args.decode_from.min(ids.len() / 2);
            e.prefill(&ids[..from])?;
            for p in from..(from + args.decode_n).min(ids.len()) {
                e.forward_block(&ids[p..p + 1], BlockKind::Step, &mut BlockOpts::default())?;
                e.commit(1)?;
                score(&e, p, 1, &mut st)?;
            }
        } else {
            e.prefill_with(&ids, None, &[], &mut |e, pos0, t| score(e, pos0, t, &mut st))?;
        }
        println!("{}", st.line(name));
        if args.worst > 0 {
            st.at.sort_by(|a, b| b.0.total_cmp(&a.0));
            let v: Vec<String> = st.at.iter().take(args.worst).map(|(k, p)| format!("{p}: {k:.2e}")).collect();
            println!("  worst rows {}", v.join("  "));
        }
        total.merge(&st);
    }
    println!("{}", total.line("TOTAL"));
    Ok(())
}
