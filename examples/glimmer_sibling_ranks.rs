//! Measurement for plans/todo/PLAN_GLIMMER_AGENTIC_CODING.md item 2, step 1: where the target's token stands among the
//! drafter's candidates. No sibling is verified; `scripts/glimmer_sibling_model.py` models what verifying would give.
//!
//! ```text
//! python3 scripts/glimmer_sibling_sessions.py ~/.cache/grout-glimmer/agentic/altdraft/docs.jsonl
//! gpu-run -m "sibling ranks 60K" -M 14 -- target/release/examples/glimmer_sibling_ranks --docs .../docs.jsonl \
//!     --depth 60000 --trellis-mlp ../hf_models/muse_glimmer_trellis/mlp_l16_r7_hm.trellis --out .../ranks_60000.jsonl
//! ```
//!
//! For each session, up to `--cuts` assistant turns whose prompt has about `--depth` tokens are prefilled and the model
//! writes its own reply (sampled: T 1, top-k 64, top-p 0.95), one token at a time. **At every position** a full draft
//! block is made. Selection noise is indexed by position, so the reply is the same text however rounds cut it, and the
//! records at all positions let the model restart a round wherever one would really end.
//!
//! The candidates are ordered by the selector's score given the predecessor (recomputed on the host; `dev_mismatch`
//! counts positions where the host's first choice differs from the drafter's). One line per reply, see [`Anchor`].
//! Inputs and outputs are private: keep them outside the repository.

use anyhow::{Context as _, Result, ensure};
use clap::Parser;
use grout::glimmer::config::VOCAB;
use grout::glimmer::dflash;
use grout::glimmer::engine::{EngineOptions, GlimmerModel, Policy as Arith};
use grout::glimmer::sample::Sampler;
use grout::glimmer::spec::*;
use grout::inkling::engine::SamplingParams;
use grout::server::glimmer_chat::{ChatOptions, GlimmerChat, normalize_messages};
use grout::server::glimmer_parse::GlimmerSpecial;
use grout::tok::TokenizerExt;
use serde_json::{Value, json};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

const ROWS: usize = 15;
const TOPK: usize = 16;
const RANK: usize = 256;
/// Probabilities kept per position (the first choice and six siblings).
const QS: usize = 7;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/muse_glimmer_1_5_nvfp4")]
    model: PathBuf,
    #[arg(long)]
    docs: PathBuf,
    #[arg(long)]
    depth: usize,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 24)]
    max_docs: usize,
    #[arg(long, default_value_t = 3)]
    cuts: usize,
    #[arg(long, default_value_t = 500)]
    max_new: usize,
    #[arg(long, default_value = "w4a4x2")]
    arith: String,
    #[arg(long)]
    trellis_mlp: Option<PathBuf>,
    #[arg(long, default_value_t = 8192)]
    chunk: usize,
}

/// One position of a reply: the draft block whose anchor is `reply[i]`.
struct Anchor {
    d: Vec<u32>,
    conf: Vec<f32>,
    unary: Vec<f32>,
    cand: Vec<u32>,
    g: Vec<f32>,
}

fn f16v(h: u16) -> f32 {
    cutile::core::f16::from_bits(h).to_f32()
}

struct Selector {
    a: Vec<u16>,
    b: Vec<u16>,
}

impl Selector {
    /// Selector scores of row `j`'s candidates given the predecessor, as `dfl_select_k`.
    fn scores(&self, x: &Anchor, j: usize, prev: u32) -> [f32; TOPK] {
        let a = &self.a[prev as usize * RANK..][..RANK];
        let g = &x.g[j * RANK..][..RANK];
        let ag: Vec<f32> = a.iter().zip(g).map(|(&a, &g)| f16v(a) * g).collect();
        std::array::from_fn(|c| {
            let b = &self.b[x.cand[j * TOPK + c] as usize * RANK..][..RANK];
            ag.iter().zip(b).map(|(x, &b)| x * f16v(b)).sum::<f32>() + x.unary[j * TOPK + c]
        })
    }
}

/// Candidate indices, best first; equal scores by candidate index.
fn order(s: &[f32; TOPK]) -> [usize; TOPK] {
    let mut o: [usize; TOPK] = std::array::from_fn(|c| c);
    o.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
    o
}

/// The record of anchor `i`: `n` drafts are right (of `avail` positions the reply has), `rank` / `urank` of the
/// target's token at the first rejection (selector / unary order, 16 = not a candidate), `cont` = how many further tokens
/// a walk restarted from that token gets right, `q[j]` = softmax probabilities of the best choices at draft `j`.
fn record(sel: &Selector, x: &Anchor, reply: &[u32], i: usize, mismatch: &mut usize) -> Value {
    let avail = (reply.len() - 1 - i).min(ROWS);
    let truth = |j: usize| reply[i + 1 + j];
    let n = (0..avail).take_while(|&j| x.d[j] == truth(j)).count();
    let mut q = Vec::new();
    let mut prev = reply[i];
    for j in 0..ROWS {
        let s = sel.scores(x, j, prev);
        let o = order(&s);
        if x.cand[j * TOPK + o[0]] != x.d[j] {
            *mismatch += 1;
        }
        let z: f32 = s.iter().map(|v| (v - s[o[0]]).exp()).sum();
        q.push(o[..QS].iter().map(|&c| (((s[c] - s[o[0]]).exp() / z) * 1e5).round() / 1e5).collect::<Vec<f32>>());
        prev = x.d[j];
    }
    let (mut rank, mut urank, mut cont) = (None, None, 0);
    if n < avail {
        let y = truth(n);
        let s = sel.scores(x, n, if n == 0 { reply[i] } else { x.d[n - 1] });
        let cand = &x.cand[n * TOPK..][..TOPK];
        rank = Some(order(&s).iter().position(|&c| cand[c] == y).unwrap_or(TOPK));
        urank = Some(cand.iter().position(|&c| c == y).unwrap_or(TOPK));
        let mut prev = y;
        for j in n + 1..avail {
            let s = sel.scores(x, j, prev);
            prev = x.cand[j * TOPK + order(&s)[0]];
            if prev != truth(j) {
                break;
            }
            cont += 1;
        }
    }
    let conf: Vec<f32> = x.conf.iter().map(|c| (c * 1e5).round() / 1e5).collect();
    json!({"n": n, "avail": avail, "rank": rank, "urank": urank, "cont": cont, "conf": conf, "q": q})
}

/// The kind of every reply token: `h`ead of a message, `r`easoning, `t`ext or tool `a`rguments.
fn kinds(m: &GlimmerModel, sp: &GlimmerSpecial, reply: &[u32]) -> Result<String> {
    let mut out = Vec::new();
    let (mut head, mut kind) = (Vec::new(), None);
    for &t in reply {
        match kind {
            None => {
                out.push('h');
                if t == sp.message {
                    let h = m.tokenizer.decode_ids(&head, false).map_err(|e| anyhow::anyhow!("decode: {e}"))?;
                    let to = h.split("to=").nth(1).unwrap_or("").split([' ', '<']).next().unwrap_or("");
                    kind = Some(match to {
                        "self" => 'r',
                        "user" | "commentary" | "" => 't',
                        _ => 'a',
                    });
                    head.clear();
                } else {
                    head.push(t);
                }
            }
            Some(k) => {
                out.push(k);
                if t == sp.eom || t == sp.eot {
                    kind = None;
                }
            }
        }
    }
    Ok(out.into_iter().collect())
}

struct Cut {
    ids: Vec<u32>,
    turn: usize,
}

/// Up to `cuts` prompts of about `depth` tokens: prefixes before an assistant turn, within `[0.85, 1.15] * depth`,
/// every other such turn. `room` is the engine's limit.
fn cuts_of(chat: &GlimmerChat, doc: &Value, depth: usize, cuts: usize, room: usize) -> Result<Vec<Cut>> {
    let messages = doc["messages"].as_array().context("messages")?;
    let tools = doc["tools"].as_array().context("tools")?;
    let turns: Vec<usize> = (1..messages.len()).filter(|&i| messages[i]["role"] == "assistant" && messages[i - 1]["role"] != "assistant").collect();
    let opts = ChatOptions { add_generation_prompt: true, reasoning_effort: Some("high".into()), ..Default::default() };
    let prompt = |i: usize| -> Result<Vec<u32>> {
        let m = normalize_messages(&messages[..i], false).map_err(|e| anyhow::anyhow!("{}", e.0))?;
        chat.encode(&chat.render(m, Some(tools), &opts)?)
    };
    // The first turn whose prompt reaches 0.9 of the depth.
    let (mut lo, mut hi) = (0, turns.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if prompt(turns[mid])?.len() < depth * 9 / 10 { lo = mid + 1 } else { hi = mid }
    }
    let mut out = Vec::new();
    for &turn in turns[lo..].iter().step_by(2) {
        let ids = prompt(turn)?;
        if ids.len() > depth * 115 / 100 || ids.len() > room || out.len() == cuts {
            break;
        }
        if ids.len() >= depth * 85 / 100 {
            out.push(Cut { ids, turn });
        }
    }
    Ok(out)
}

fn main() -> Result<()> {
    let a = Args::parse();
    let max_seq = a.depth * 115 / 100 + a.max_new + 64;
    let arith = Arith::parse(&a.arith)?;
    let kv = grout::glimmer::memplan::kv_choice(None, &arith)?;
    let opts = EngineOptions { max_seq, chunk: a.chunk, policy: arith, kv, trellis_mlp: a.trellis_mlp.clone(), ..Default::default() };
    let mut m = GlimmerModel::load(&a.model, &opts)?;
    let dir = dflash::default_dir(&m.dir).filter(|_| dflash::available()).context("no DFlash checkpoint or no cuda-oxide kernels")?;
    let stream = m.engine.stream().clone();
    let mut d = dflash::Drafter::load(&dir, &stream, m.engine.weights.clone(), dflash::ring_for(m.engine.kv().config().ring_rows()))?;
    let mut smp = Sampler::new(&stream)?;
    let (pred, succ) = d.selector_codebooks()?;
    ensure!(pred.len() == VOCAB * RANK);
    let sel = Selector { a: pred, b: succ };
    let tok = Arc::new(grout::tok::load(&m.dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?);
    let chat = GlimmerChat::new(&m.dir, tok.clone())?;
    let sp = GlimmerSpecial::from_tokenizer(&tok)?;
    let sampled = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: None };

    let mut docs: Vec<Value> = std::fs::read_to_string(&a.docs)?.lines().map(serde_json::from_str).collect::<std::result::Result<_, _>>()?;
    // The doc ids are hashes: a fixed random order.
    docs.sort_by_key(|d| d["doc"].as_str().unwrap_or("").to_owned());
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a.out)?);
    let (mut used, mut tokens, mut mismatch, mut positions) = (0, 0usize, 0usize, 0usize);
    for doc in &docs {
        if used == a.max_docs {
            break;
        }
        let id = doc["doc"].as_str().context("doc")?;
        let cuts = match cuts_of(&chat, doc, a.depth, a.cuts, max_seq - a.max_new - 32) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("{id}: skipped, {e:#}");
                continue;
            }
        };
        if cuts.is_empty() {
            continue;
        }
        used += 1;
        m.engine.reset();
        d.reset();
        let mut fed: Vec<u32> = Vec::new();
        for (c, cut) in cuts.iter().enumerate() {
            let t0 = std::time::Instant::now();
            // Keep what the last turn's context shares with this prompt, if the rings still allow the cut.
            let common = fed.iter().zip(&cut.ids).take_while(|(x, y)| x == y).count().min(cut.ids.len() - 1);
            if common > 0 && m.engine.kv().can_truncate(common) {
                m.engine.kv_mut().truncate(common)?;
                if d.truncate(common)? < common.min(2047) {
                    m.engine.reset();
                    d.reset();
                }
            } else {
                m.engine.reset();
                d.reset();
            }
            let have = m.engine.len();
            smp.set(&stream, Some(&sampled), 5000 + (used * 16 + c) as u64)?;
            let mut a_ = DflashDrafter::new(&mut d);
            let rows = feed(&mut m.engine, &mut a_, &cut.ids[have..], None, false, &dflash::TAPS, 0)?;
            let mut y = first_token(&mut m.engine, &smp, rows)?;
            let prefill_s = t0.elapsed().as_secs_f64();
            let (mut reply, mut anchors) = (vec![y], Vec::new());
            let mut hist = cut.ids.clone();
            while reply.len() < a.max_new && y != sp.eot && y != sp.end_of_text {
                hist.push(y);
                let mut t = EngineTarget::new(&mut m.engine, &smp, &dflash::TAPS);
                let dr = a_.draft(t.ctx(), &hist, ROWS)?;
                let (unary, cand, g) = a_.d.selector_inputs()?;
                ensure!(dr.tokens.len() == ROWS, "{} drafts", dr.tokens.len());
                anchors.push(Anchor { d: dr.tokens, conf: dr.conf, unary, cand, g });
                y = t.verify(&[y])?[0];
                t.commit(1)?;
                a_.committed(t.ctx(), 1)?;
                reply.push(y);
            }
            a_.idle(&m.engine)?;
            // What the cache holds: everything but the last token.
            fed = hist;
            ensure!(fed.len() == m.engine.len(), "{} tokens, {} in the cache", fed.len(), m.engine.len());
            let recs: Vec<Value> = anchors.iter().enumerate().map(|(i, x)| record(&sel, x, &reply, i, &mut mismatch)).collect();
            positions += recs.len() * ROWS;
            tokens += reply.len();
            let k = kinds(&m, &sp, &reply)?;
            writeln!(out, "{}", json!({"doc": id, "depth": a.depth, "turn": cut.turn, "prompt_len": cut.ids.len(), "kinds": k, "reply": reply, "anchors": recs}))?;
            out.flush()?;
            println!(
                "doc {used}/{} {id} cut {c}: prompt {} (prefilled {}), reply {}, {prefill_s:.1} + {:.1} s",
                a.max_docs, cut.ids.len(), cut.ids.len() - have, reply.len(), t0.elapsed().as_secs_f64() - prefill_s
            );
        }
    }
    println!("{used} documents, {tokens} reply tokens, host/device first choice differs at {mismatch} of {positions} positions");
    Ok(())
}
