//! Replays the replies of `glimmer_sibling_ranks` (teacher forced, one token at a time) and dumps what the drafter's
//! candidate selector reads at every position, for `scripts/glimmer_selector_train.py`
//! (plans/todo/PLAN_GLIMMER_AGENTIC_CODING.md item 3).
//!
//! ```text
//! gpu-run -m "selector dump" -M 14 -- target/release/examples/glimmer_selector_dump --docs .../docs.jsonl \
//!     --records .../ranks_60000.jsonl --trellis-mlp ../hf_models/muse_glimmer_trellis/mlp_l16_r7_hm.trellis \
//!     --out .../selector/dump --from 0 --to 12
//! ```
//!
//! Per reply `<depth>_<doc>_<turn>`: `.u.f16` `[anchors, 15, 6656]` (the drafter's normed hidden states, rows 1..),
//! `.unary.f32` and `.cand.u32` `[anchors, 15, 16]`, `.json` (the reply and its kinds). Private: keep outside the
//! repository. `--from/--to` select a range of the records' documents, so that a GPU hold stays short.

use anyhow::{Context as _, Result, ensure};
use clap::Parser;
use grout::glimmer::dflash;
use grout::glimmer::engine::{EngineOptions, GlimmerModel, Policy as Arith};
use grout::glimmer::sample::Sampler;
use grout::glimmer::spec::*;
use grout::inkling::engine::SamplingParams;
use grout::server::glimmer_chat::{ChatOptions, GlimmerChat, normalize_messages};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;

const ROWS: usize = 15;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/muse_glimmer_1_5_nvfp4")]
    model: PathBuf,
    #[arg(long)]
    docs: PathBuf,
    #[arg(long)]
    records: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 0)]
    from: usize,
    #[arg(long, default_value_t = usize::MAX)]
    to: usize,
    #[arg(long, default_value = "w4a4x2")]
    arith: String,
    #[arg(long)]
    trellis_mlp: Option<PathBuf>,
    #[arg(long, default_value_t = 8192)]
    chunk: usize,
    /// No drafts: write the target's most likely token at every reply position (`.greedy.json`). The share of reply
    /// tokens equal to it is what the best deterministic drafter would have accepted at one position.
    #[arg(long)]
    greedy: bool,
}

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain integers and floats, read as their own bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// The prompt before message `turn`, as `glimmer_sibling_ranks` renders it.
fn prompt_of(chat: &GlimmerChat, doc: &Value, messages: &[Value], turn: usize) -> Result<Vec<u32>> {
    let tools = doc["tools"].as_array().context("tools")?;
    let opts = ChatOptions {
        add_generation_prompt: true,
        reasoning_effort: Some("high".into()),
        ..Default::default()
    };
    let msgs = normalize_messages(&messages[..turn], false).map_err(|e| anyhow::anyhow!("{}", e.0))?;
    chat.encode(&chat.render(msgs, Some(tools), &opts)?)
}

fn main() -> Result<()> {
    let a = Args::parse();
    let records: Vec<Value> = std::fs::read_to_string(&a.records)?
        .lines()
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?;
    let mut ids: Vec<&str> = Vec::new();
    for r in &records {
        let d = r["doc"].as_str().context("doc")?;
        if ids.last() != Some(&d) {
            ids.push(d);
        }
    }
    let ids = &ids[a.from.min(ids.len())..a.to.min(ids.len())];
    if ids.is_empty() {
        println!("no documents in the range");
        return Ok(());
    }
    let depth = records[0]["depth"].as_u64().context("depth")? as usize;
    let max_new = 600;
    let max_seq = depth * 115 / 100 + max_new + 64;
    let arith = Arith::parse(&a.arith)?;
    let kv = grout::glimmer::memplan::kv_choice(None, &arith)?;
    let opts = EngineOptions {
        max_seq,
        chunk: a.chunk,
        policy: arith,
        kv,
        trellis_mlp: a.trellis_mlp.clone(),
        ..Default::default()
    };
    let mut m = GlimmerModel::load(&a.model, &opts)?;
    let dir = dflash::default_dir(&m.dir)
        .filter(|_| dflash::available())
        .context("no DFlash checkpoint or no cuda-oxide kernels")?;
    let stream = m.engine.stream().clone();
    let mut d = dflash::Drafter::load(
        &dir,
        &stream,
        m.engine.weights.clone(),
        dflash::ring_for(m.engine.kv().config().ring_rows()),
    )?;
    let mut smp = Sampler::new(&stream)?;
    let tok = Arc::new(grout::tok::load(&m.dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?);
    let chat = GlimmerChat::new(&m.dir, tok.clone())?;
    let sampled = SamplingParams {
        temperature: 1.0,
        top_k: 64,
        top_p: 0.95,
        min_p: 0.0,
        seed: None,
    };
    let docs: Vec<Value> = std::fs::read_to_string(&a.docs)?
        .lines()
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?;
    std::fs::create_dir_all(&a.out)?;
    for (used, id) in ids.iter().enumerate() {
        let doc = docs
            .iter()
            .find(|d| d["doc"].as_str() == Some(id))
            .context("doc not in --docs")?;
        let messages = doc["messages"].as_array().context("messages")?;
        m.engine.reset();
        d.reset();
        let mut fed: Vec<u32> = Vec::new();
        for rec in records.iter().filter(|r| r["doc"].as_str() == Some(id)) {
            let turn = rec["turn"].as_u64().context("turn")? as usize;
            let cut = prompt_of(&chat, doc, messages, turn)?;
            ensure!(
                Some(cut.len() as u64) == rec["prompt_len"].as_u64(),
                "{id} turn {turn}: the prompt renders differently"
            );
            let reply: Vec<u32> = serde_json::from_value(rec["reply"].clone())?;
            let common = fed.iter().zip(&cut).take_while(|(x, y)| x == y).count().min(cut.len() - 1);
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
            smp.set(&stream, (!a.greedy).then_some(&sampled), 1)?;
            let mut a_ = DflashDrafter::new(&mut d);
            let rows = feed(&mut m.engine, &mut a_, &cut[have..], None, false, &dflash::TAPS, 0)?;
            let first = first_token(&mut m.engine, &smp, rows)?;
            let mut hist = cut.clone();
            if a.greedy {
                // top[i]: the argmax at the position of reply[i].
                let mut top = vec![first];
                for block in reply[..reply.len() - 1].chunks(ROWS + 1) {
                    hist.extend(block);
                    let mut t = EngineTarget::new(&mut m.engine, &smp, &dflash::TAPS);
                    top.extend(t.verify(block)?);
                    t.commit(block.len())?;
                    a_.committed(t.ctx(), block.len())?;
                    a_.idle(&m.engine)?;
                }
                fed = hist;
                let meta = json!({"doc": id, "depth": depth, "turn": turn, "kinds": rec["kinds"], "reply": reply, "top": top});
                std::fs::write(a.out.join(format!("{depth}_{id}_{turn}.greedy.json")), meta.to_string())?;
                continue;
            }
            let (mut u, mut unary, mut cand) = (Vec::new(), Vec::new(), Vec::new());
            for &y in &reply[..reply.len() - 1] {
                hist.push(y);
                let mut t = EngineTarget::new(&mut m.engine, &smp, &dflash::TAPS);
                let dr = a_.draft(t.ctx(), &hist, ROWS)?;
                ensure!(dr.tokens.len() == ROWS, "{} drafts", dr.tokens.len());
                let (un, ca) = a_.d.candidates()?;
                unary.extend(un);
                cand.extend(ca);
                u.extend(a_.d.selector_hidden()?);
                t.verify(&[y])?;
                t.commit(1)?;
                a_.committed(t.ctx(), 1)?;
            }
            a_.idle(&m.engine)?;
            fed = hist;
            let name = format!("{depth}_{id}_{turn}");
            std::fs::write(a.out.join(format!("{name}.u.f16")), bytes(&u))?;
            std::fs::write(a.out.join(format!("{name}.unary.f32")), bytes(&unary))?;
            std::fs::write(a.out.join(format!("{name}.cand.u32")), bytes(&cand))?;
            // Written last: its presence says the reply is complete.
            let meta = json!({"doc": id, "depth": depth, "turn": turn, "kinds": rec["kinds"], "reply": reply});
            std::fs::write(a.out.join(format!("{name}.json")), meta.to_string())?;
        }
        println!("doc {}/{}", used + 1, ids.len());
    }
    Ok(())
}
