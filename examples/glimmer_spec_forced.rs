//! Speculative decode tokens/s of the real loop (`spec::run`, DFlash drafter, siblings, the deterministic policy) at long
//! context, on a fixed text, so that two arithmetics that change the text can be compared (`GROUT_GLIMMER_ATTN_STEP_FP8`).
//!
//! ```text
//! glimmer_spec_forced --doc code.txt,prose.txt --depths 131072,204800 --texts t.json --generate   # writes the texts
//! GROUT_GLIMMER_ATTN_STEP_FP8=1 glimmer_spec_forced --doc code.txt,prose.txt --depths .. --texts t.json
//! ```
//!
//! `--generate` decodes greedily after each (document, depth, question) and writes the replies to `--texts`. Without it,
//! every reply is forced: the target runs its real verify blocks and selection, but the tokens emitted are the file's, so
//! both arms decode the same text from the same context. Drafts, their acceptance and the block lengths are the loop's
//! own. A document is prefilled once, depth by depth.

use anyhow::{Context as _, Result, ensure};
use clap::Parser;
use grout::glimmer::config::VOCAB;
use grout::glimmer::dflash;
use grout::glimmer::engine::{CHUNK_AUTO, EngineOptions, GlimmerModel, Policy as Arith};
use grout::glimmer::kv::{Place, Scope};
use grout::glimmer::sample::Sampler;
use grout::glimmer::spec::{self, DflashDrafter, EngineTarget, Limits, Mode, Policy, Target};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/muse_glimmer_1_5_nvfp4")]
    model: PathBuf,
    #[arg(long)]
    trellis_mlp: Option<PathBuf>,
    /// Documents. The first gets the two code questions, the others the prose one.
    #[arg(long, value_delimiter = ',')]
    doc: Vec<PathBuf>,
    #[arg(long, value_delimiter = ',', default_value = "131072,204800,262144,307200")]
    depths: Vec<usize>,
    #[arg(long)]
    texts: PathBuf,
    #[arg(long)]
    generate: bool,
    #[arg(long, default_value_t = 768)]
    max_new: usize,
    /// Forced runs of every text (after one discarded run per depth).
    #[arg(long, default_value_t = 2)]
    reps: usize,
    #[arg(long, default_value_t = 4)]
    siblings: usize,
}

const CODE: [&str; 2] = [
    "Explain step by step what the last function in the text above does.",
    "Repeat the last 30 lines of the text above exactly, in a code block, then say in two sentences what they do.",
];
const PROSE: [&str; 1] = ["Summarize the last section of the text above in a few paragraphs."];

/// The engine, emitting `text` whatever it selects.
struct Forced<'a> {
    inner: EngineTarget<'a>,
    /// Context and reply: `text[p]` is the token at position `p`.
    text: &'a [u32],
}

impl Forced<'_> {
    fn at(&self, pos: usize) -> u32 {
        self.text.get(pos).copied().unwrap_or(0)
    }
}

impl Target for Forced<'_> {
    type Ctx = grout::glimmer::engine::Engine;

    fn ctx(&self) -> &Self::Ctx {
        self.inner.ctx()
    }
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn max_seq(&self) -> usize {
        self.inner.max_seq()
    }
    fn verify(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        let pos0 = self.inner.len();
        let n = self.inner.verify(ids)?.len();
        Ok((0..n).map(|r| self.at(pos0 + r + 1)).collect())
    }
    fn commit(&mut self, n: usize) -> Result<()> {
        self.inner.commit(n)
    }
    fn trees(&self) -> bool {
        self.inner.trees()
    }
    fn verify_tree(&mut self, ids: &[u32], parents: &[u8]) -> Result<Vec<u32>> {
        let pos0 = self.inner.len();
        self.inner.verify_tree(ids, parents)?;
        let depth = self.inner.engine.tree().context("tree block")?.depth();
        Ok(depth.iter().map(|&d| self.at(pos0 + d as usize + 1)).collect())
    }
    fn commit_path(&mut self, main: usize, sib: usize) -> Result<()> {
        self.inner.commit_path(main, sib)
    }
    fn times(&self) -> (f64, f64) {
        self.inner.times()
    }
}

fn main() -> Result<()> {
    let a = Args::parse();
    let fp8 = grout::glimmer::attn::step_fp8();
    let deepest = *a.depths.iter().max().context("--depths")?;
    ensure!(a.depths.is_sorted(), "--depths ascending");
    let arith = Arith::parse(grout::glimmer::engine::ARITH_DEFAULT)?;
    let kv = grout::glimmer::engine::user_kv_format("nvfp4", &arith)?;
    let max_seq = deepest + 1024 + a.max_new;
    let opts = EngineOptions { max_seq, chunk: CHUNK_AUTO, policy: arith, kv: Some(kv.clone()), trellis_mlp: a.trellis_mlp.clone(), ..Default::default() };
    let mut m = GlimmerModel::load(&a.model, &opts)?;
    println!("fp8 step attention {fp8}  arith {arith:?}  kv {kv}  chunk {}", m.engine.chunk());
    let dir = dflash::default_dir(&m.dir).filter(|_| dflash::available()).context("no DFlash checkpoint or no cuda-oxide kernels")?;
    let (stream, weights) = (m.engine.stream().clone(), m.engine.weights.clone());
    let mut d = dflash::Drafter::load(&dir, &stream, weights, dflash::ring_for(m.engine.kv().config().ring_rows()))?;
    let mut smp = Sampler::new(&stream)?;
    let stop = m.generation.eos_token_id.clone();
    let mut texts: serde_json::Map<String, serde_json::Value> = if a.generate { Default::default() } else { serde_json::from_str(&std::fs::read_to_string(&a.texts)?)? };
    let frame = m.render_user_prompt("@DOC@@ASK@", "low")?;
    let (head, rest) = frame.split_once("@DOC@").context("template dropped the document mark")?;
    let tail = rest.strip_prefix("@ASK@").context("template changed the question mark")?;
    for (di, path) in a.doc.iter().enumerate() {
        let doc = m.encode(&std::fs::read_to_string(path)?)?;
        ensure!(doc.len() >= deepest, "{} has {} tokens, {deepest} needed", path.display(), doc.len());
        let name = path.file_stem().context("doc name")?.to_string_lossy().into_owned();
        let questions: &[&str] = if di == 0 { &CODE } else { &PROSE };
        let mut ctx = m.encode(head)?;
        let head_len = ctx.len();
        ctx.extend(&doc[..deepest]);
        m.engine.reset();
        d.reset();
        let mut have = 0;
        for &depth in &a.depths {
            let end = head_len + depth;
            {
                let mut dr = DflashDrafter::new(&mut d);
                spec::feed(&mut m.engine, &mut dr, &ctx[have..end], None, false, &dflash::TAPS, 0)?;
                spec::Drafter::idle(&mut dr, &m.engine)?;
            }
            have = end;
            let snap = (m.engine.kv().snapshot(&stream, Place::Device, Scope::Local)?, d.snapshot()?);
            for (qi, q) in questions.iter().enumerate() {
                let key = format!("{name}/{depth}/{qi}");
                let ask = m.encode(&format!("\n\n{q}{tail}"))?;
                let prompt = [&ctx[..end], &ask[..]].concat();
                // The first run of a depth builds graphs and is discarded.
                let runs = if a.generate { 1 } else { a.reps + usize::from(qi == 0) };
                for rep in 0..runs {
                    m.engine.kv_mut().restore(&stream, &snap.0)?;
                    d.restore(&snap.1)?;
                    smp.set(&stream, None, 1)?;
                    let mut dr = DflashDrafter::new(&mut d);
                    let rows = spec::feed(&mut m.engine, &mut dr, &ask, None, false, &dflash::TAPS, 0)?;
                    let first = spec::first_token(&mut m.engine, &smp, rows)?;
                    let mut policy = Policy::new(Mode::Adaptive, true);
                    policy.set_siblings(a.siblings);
                    let mut hist = prompt.clone();
                    if a.generate {
                        let mut t = EngineTarget::new(&mut m.engine, &smp, &dflash::TAPS);
                        let lim = Limits { max_new: a.max_new, stop: &stop, vocab: VOCAB };
                        let o = spec::run(&mut t, &mut dr, &mut policy, &mut hist, first, lim, &mut |_| true)?;
                        println!("{key}: {} tokens, {:?} ...", o.tokens.len(), m.decode_text(&o.tokens[..o.tokens.len().min(40)], false)?);
                        texts.insert(key.clone(), serde_json::json!(o.tokens));
                    } else {
                        let reply: Vec<u32> = serde_json::from_value(texts.get(&key).with_context(|| key.clone())?.clone())?;
                        let text = [&prompt[..], &reply[..]].concat();
                        let t = EngineTarget::new(&mut m.engine, &smp, &dflash::TAPS);
                        let mut t = Forced { inner: t, text: &text };
                        let lim = Limits { max_new: reply.len(), stop: &[], vocab: VOCAB };
                        let o = spec::run(&mut t, &mut dr, &mut policy, &mut hist, reply[0], lim, &mut |_| true)?;
                        ensure!(o.tokens == reply, "{key}: the forced text was not emitted");
                        let s = &o.stats;
                        if qi == 0 && rep == 0 {
                            continue;
                        }
                        println!(
                            "RUN {key} rep {rep} tokens {} total_s {:.4} tps {:.2} rounds {} rows {} verify_s {:.4} draft_s {:.4} sample_s {:.4} commit_s {:.4}",
                            s.tokens,
                            s.total_s,
                            s.tps(),
                            s.total_rounds(),
                            s.total_rounds() + s.verified() + s.sib_rows,
                            s.verify_s,
                            s.draft_s,
                            s.sample_s,
                            s.commit_s
                        );
                    }
                }
            }
            m.engine.kv_mut().restore(&stream, &snap.0)?;
            d.restore(&snap.1)?;
        }
    }
    if a.generate {
        std::fs::write(&a.texts, serde_json::to_string(&texts)?)?;
    }
    Ok(())
}
