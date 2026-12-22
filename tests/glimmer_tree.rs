//! Draft trees (`src/glimmer/tree.rs`) on the real checkpoint (`GROUT_GLIMMER_DIR`; skips without it): every row of a
//! random tree has the bits of serial decoding of its path (logits, selection, taps), and `commit_path` leaves the cache
//! and the next step as serial decoding would. Then speculative decoding with drafted siblings against plain text.
//!
//! `GLIMMER_ARITH` (default `w4a4x2`), `GLIMMER_KV`, `GLIMMER_TRELLIS` as in `glimmer_spec_model.rs`.

use anyhow::{Result, anyhow, ensure};
use cutile::cuda_core::{Stream, memcpy_dtoh_async};
use grout::glimmer::dflash::{self, ALTS};
use grout::glimmer::engine::{BlockKind, BlockOpts, Engine, EngineOptions, GlimmerModel, Policy as Arith};
use grout::glimmer::kv::{KV_BLOCKS, KvFormat, LayerKind};
use grout::glimmer::sample::Sampler;
use grout::glimmer::spec::*;
use grout::glimmer::tree::Tree;
use grout::glimmer::weights::{skip, test_checkpoint};
use grout::inkling::engine::SamplingParams;
use grout::qwen4::dptr;
use std::collections::HashMap;
use std::sync::Arc;

fn model(max_seq: usize, chunk: usize) -> Result<Option<GlimmerModel>> {
    let Some(dir) = test_checkpoint() else {
        skip("no checkpoint");
        return Ok(None);
    };
    let arith = std::env::var("GLIMMER_ARITH").unwrap_or_else(|_| "w4a4x2".into());
    let policy = Arith::parse(&arith)?;
    let kv = grout::glimmer::memplan::kv_choice(std::env::var("GLIMMER_KV").ok().as_deref(), &policy)?;
    let trellis_mlp = std::env::var_os("GLIMMER_TRELLIS").map(std::path::PathBuf::from);
    println!("arith {arith}, global KV {}, MLP {trellis_mlp:?}", kv.as_deref().unwrap_or("default"));
    Ok(Some(GlimmerModel::load(&dir, &EngineOptions { max_seq, chunk, policy, kv, trellis_mlp, ..Default::default() })?))
}

fn read(s: &Arc<Stream>, src: u64, bytes: usize) -> Result<Vec<u8>> {
    let mut v = vec![0u8; bytes];
    unsafe { memcpy_dtoh_async(v.as_mut_ptr(), src, bytes, s) }.map_err(|e| anyhow!("{e:?}"))?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    Ok(v)
}

/// Cache rows of positions `p0..p0 + n`: per (layer, position) the bytes of all heads.
fn kv_rows(e: &Engine, p0: usize, n: usize) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    for l in &e.kv().layers {
        let parts = match l.format {
            KvFormat::F16 => vec![(dptr(&l.kv), 256)],
            KvFormat::Nvfp4 => vec![(dptr(&l.kv4), 64), (dptr(&l.kv4s), 8)],
        };
        for p in p0..p0 + n {
            let row = if l.kind == LayerKind::Local { p % l.rows } else { p };
            let mut v = Vec::new();
            for &(base, rb) in &parts {
                for b in 0..KV_BLOCKS {
                    v.extend(read(e.stream(), base + ((b * l.rows + row) * rb) as u64, rb)?);
                }
            }
            out.push(v);
        }
    }
    Ok(out)
}

/// The five taps' rows `r0..r0 + n` of the last block.
fn taps(e: &Engine, r0: usize, n: usize) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    for l in dflash::TAPS {
        let t = e.tap(l).ok_or_else(|| anyhow!("no tap {l}"))?;
        v.extend(read(e.stream(), dptr(t) + (r0 * 6656 * 4) as u64, n * 6656 * 4)?);
    }
    Ok(v)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as usize
    }
}

/// What serial decoding of one path gives.
struct Serial {
    logits: Vec<f32>,
    token: u32,
}

/// Parents of a random tree of `t` rows: a main line `0..=k`, then rows under any earlier row.
fn random_tree(r: &mut Rng, t: usize) -> (Vec<u8>, usize) {
    let k = r.next(t);
    let mut p = vec![0u8; t];
    for i in 1..t {
        p[i] = if i <= k {
            (i - 1) as u8
        } else if r.next(3) == 0 {
            r.next(i) as u8
        } else {
            r.next(k + 1) as u8
        };
    }
    (p, k)
}

fn words(m: &GlimmerModel, rows: usize) -> Result<Vec<u32>> {
    let parts = [
        "Write a Rust function that merges two sorted slices into a new Vec, then explain its complexity.",
        "Tell me a short story about a lighthouse keeper who finds a message in a bottle.",
        "Explique en français pourquoi le ciel est bleu, en trois paragraphes.",
        "Repeat the following list: apple, river, 4471, candle, 0x3fe, Tuesday, marble, saffron.",
        "A train leaves at 9:40 and travels 210 km at 84 km/h. When does it arrive? Show the steps.",
        "Return a JSON array of five fictional employees with name, age, department and two skills.",
    ];
    let text = parts.iter().cycle().take(rows / 12).enumerate().map(|(i, p)| format!("{i}. {p}\n")).collect::<String>();
    let ids = m.encode(&format!("<|begin_of_text|>{text}"))?;
    ensure!(ids.len() >= rows, "text of {} tokens, need {rows}", ids.len());
    Ok(ids)
}

#[test]
fn trees_match_serial_decoding() -> Result<()> {
    let Some(mut m) = model(8192, 2048)? else { return Ok(()) };
    let ids = words(&m, 4200)?;
    let e = &mut m.engine;
    ensure!(e.rows_independent(), "draft trees need rows_independent (GLIMMER_ARITH)");
    let stream = e.stream().clone();
    let mut smp = Sampler::new(&stream)?;
    let sp = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: None };
    smp.set(&stream, Some(&sp), 9)?;
    let mut rng = Rng(12345);
    let trees: usize = std::env::var("GLIMMER_TREES").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
    let (mut checked, mut bad) = (0, Vec::new());
    // Short, at the local window and the ring's wrap, and across the split counts' step at 4096 (global layers).
    for p0 in [200usize, 2040, 4089] {
        e.reset();
        e.prefill(&ids[..p0])?;
        for case in 0..trees {
            let t = if case == 0 { 16 } else { 2 + rng.next(15) };
            let (parents, k) = random_tree(&mut rng, t);
            let tree = Tree::new(&parents)?;
            // Any tokens, different across rows.
            let toks: Vec<u32> = (0..t).map(|_| ids[rng.next(ids.len() - 1) + 1]).collect();
            // Serial decoding of every path (memoised by its tokens).
            let mut memo: HashMap<Vec<u32>, usize> = HashMap::new();
            let mut serial: Vec<Serial> = Vec::new();
            let mut at = Vec::new();
            for r in 0..t {
                let path: Vec<u32> = tree.path(r).iter().map(|&i| toks[i]).collect();
                let i = match memo.get(&path) {
                    Some(&i) => i,
                    None => {
                        e.kv_mut().truncate(p0)?;
                        for &x in &path {
                            e.decode(x)?;
                        }
                        let d = tree.depth()[r] as usize;
                        let token = smp.select(&stream, e.logits(0, 1)?, 1, p0 + d)?[0];
                        serial.push(Serial { logits: e.last_logits()?, token });
                        memo.insert(path, serial.len() - 1);
                        serial.len() - 1
                    }
                };
                at.push(i);
            }
            e.kv_mut().truncate(p0)?;
            // A sibling to commit: a child of main row `main - 1` at or past row `main`.
            let children: Vec<(usize, usize)> =
                (1..=k + 1).flat_map(|main| (main..t).filter(|&r| parents[r] as usize == main - 1).map(move |r| (main, r)).collect::<Vec<_>>()).collect();
            let (main, sib) = children[rng.next(children.len())];
            // The path's cache and taps, serially.
            let path: Vec<u32> = tree.path(sib).iter().map(|&i| toks[i]).collect();
            let next = ids[rng.next(ids.len() - 1) + 1];
            e.forward_block(&path, BlockKind::Step, &mut BlockOpts { taps: &dflash::TAPS, ..Default::default() })?;
            let want_taps = taps(e, 0, main + 1)?;
            e.commit(main + 1)?;
            let want_kv = kv_rows(e, p0, main + 1)?;
            e.decode(next)?;
            let want_next = e.last_logits()?;
            e.kv_mut().truncate(p0)?;

            let mut opts = BlockOpts { taps: &dflash::TAPS, tree: Some(&parents), ..Default::default() };
            let pos = e.forward_block(&toks, BlockKind::Step, &mut opts)?;
            ensure!(pos == p0);
            let tokens = smp.select_tree(&stream, e.logits(0, t)?, t, p0, Some(tree.depth()))?;
            let l = e.read_logits(0, t)?;
            for (r, row) in l.chunks(l.len() / t).enumerate() {
                let want = &serial[at[r]];
                checked += 1;
                if row.iter().zip(&want.logits).any(|(a, b)| a.to_bits() != b.to_bits()) {
                    bad.push(format!("p0 {p0} case {case}: logits of row {r} of {parents:?}"));
                }
                if tokens[r] != want.token {
                    bad.push(format!("p0 {p0} case {case}: token of row {r} of {parents:?}: {} vs {}", tokens[r], want.token));
                }
            }
            e.commit_path(main, sib)?;
            if taps(e, 0, main + 1)? != want_taps {
                bad.push(format!("p0 {p0} case {case}: taps after commit_path({main}, {sib}) of {parents:?}"));
            }
            if kv_rows(e, p0, main + 1)? != want_kv {
                bad.push(format!("p0 {p0} case {case}: cache after commit_path({main}, {sib}) of {parents:?}"));
            }
            e.decode(next)?;
            if e.last_logits()?.iter().zip(&want_next).any(|(a, b)| a.to_bits() != b.to_bits()) {
                bad.push(format!("p0 {p0} case {case}: the step after commit_path({main}, {sib}) of {parents:?}"));
            }
            e.kv_mut().truncate(p0)?;
        }
        println!("start {p0}: {checked} rows checked so far, {} mismatches", bad.len());
    }
    assert!(bad.is_empty(), "{} mismatches: {:#?}", bad.len(), &bad[..bad.len().min(20)]);
    Ok(())
}

/// Drafts a known text, wrong at random, with the true token among the alternatives of many wrong places.
struct SiblingReplay {
    text: Vec<u32>,
    rng: Rng,
}

impl<C: ?Sized> Drafter<C> for SiblingReplay {
    fn draft(&mut self, _: &C, hist: &[u32], max: usize) -> Result<Draft> {
        let from = hist.len().min(self.text.len());
        let mut d = Draft::default();
        for p in from..(from + max).min(self.text.len()) {
            let y = self.text[p];
            let wrong = self.rng.next(4) == 0;
            d.tokens.push(if wrong { (y + 1) % 200_000 } else { y });
            d.conf.push(0.75);
            let mut alts = [(0u32, 0.0f32); ALTS];
            for (r, a) in alts.iter_mut().enumerate() {
                *a = ((y + 2 + r as u32) % 200_000, 0.1);
            }
            if wrong && self.rng.next(2) == 0 {
                alts[self.rng.next(ALTS)].0 = y;
            }
            d.alts.push(alts);
        }
        Ok(d)
    }
}

/// Speculative text with siblings is the plain text, greedy and sampled, and siblings are taken.
#[test]
fn sibling_speculation_is_plain_text() -> Result<()> {
    let Some(mut m) = model(4096, 2048)? else { return Ok(()) };
    let prompt = m.encode(&m.render_user_prompt("Tell me a short story about a lighthouse keeper.", "low")?)?;
    ensure!(m.engine.rows_independent(), "draft trees need rows_independent (GLIMMER_ARITH)");
    let stream = m.engine.stream().clone();
    let mut smp = Sampler::new(&stream)?;
    let sampled = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: None };
    for (kind, sp) in [("greedy", None), ("sampled", Some(&sampled))] {
        let rq = Request { cached: &[], prompt: &prompt, sampling: sp, seed: 11, max_new: 160, stop: &[200001, 200008], taps: &[] };
        m.engine.reset();
        let plain = generate(&mut m.engine, &mut smp, &mut NgramDrafter::default(), &mut Policy::new(Mode::Plain, true), &rq, &mut |_| true)?;
        for (name, mode, main, sibs) in [("fixed 6+4", Mode::Fixed(6), 6, 4), ("fixed 1+8", Mode::Fixed(1), 1, 8), ("adaptive 4", Mode::Adaptive, 15, 4)] {
            m.engine.reset();
            let mut d = SiblingReplay { text: [&prompt[..], &plain.tokens[..]].concat(), rng: Rng(5) };
            let mut pol = Policy::new(mode, true);
            pol.set_siblings(sibs);
            let o = generate(&mut m.engine, &mut smp, &mut d, &mut pol, &rq, &mut |_| true)?;
            println!("{kind} {name} (main {main}): {}", o.stats.line());
            assert_eq!(o.tokens, plain.tokens, "{kind} {name}");
            assert!(o.stats.sib_hits > 0, "{kind} {name}: no sibling taken");
        }
    }
    Ok(())
}

/// Cost of a tree block against a plain block of as many rows, and of `commit_path` against `commit` (printed, not
/// gated). Interleaved, `GLIMMER_DEPTHS` tokens of context (default 10000,60000).
#[test]
fn tree_overhead() -> Result<()> {
    if std::env::var_os("GLIMMER_OVERHEAD").is_none() {
        println!("GLIMMER_OVERHEAD unset: nothing measured");
        return Ok(());
    }
    let depths: Vec<usize> = std::env::var("GLIMMER_DEPTHS").unwrap_or_else(|_| "10000,60000".into()).split(',').map(|s| s.parse().unwrap()).collect();
    let max = depths.iter().max().unwrap() + 64;
    let Some(mut m) = model(max.max(8192), 8192)? else { return Ok(()) };
    let ids = words(&m, 3000)?;
    let e = &mut m.engine;
    let stream = e.stream().clone();
    let mut smp = Sampler::new(&stream)?;
    let sp = SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: None };
    smp.set(&stream, Some(&sp), 9)?;
    for depth in depths {
        e.reset();
        let prompt: Vec<u32> = ids.iter().cycle().take(depth).copied().collect();
        e.prefill(&prompt)?;
        for (main, sibs) in [(7usize, 1usize), (6, 2), (5, 4), (11, 4)] {
            let rows = 1 + main + sibs;
            let mut parents: Vec<u8> = (0..=main).map(|r| r.saturating_sub(1) as u8).collect();
            parents.extend((0..sibs).map(|i| (i * main / sibs) as u8));
            let tree = Tree::new(&parents)?;
            let toks: Vec<u32> = ids[100..100 + rows].to_vec();
            // The deepest sibling: it moves.
            let sib = rows - 1;
            let to = tree.depth()[sib] as usize;
            // (verify plain, verify tree, commit plain, commit tree)
            let mut t = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for rep in 0..60 {
                for tr in [rep % 2 == 0, rep % 2 != 0] {
                    let t0 = std::time::Instant::now();
                    let mut opts = BlockOpts { taps: &dflash::TAPS, tree: tr.then_some(&parents[..]), ..Default::default() };
                    let pos = e.forward_block(&toks, BlockKind::Step, &mut opts)?;
                    let _ = smp.select_tree(&stream, e.logits(0, rows)?, rows, pos, tr.then_some(tree.depth()))?;
                    let t1 = std::time::Instant::now();
                    if tr {
                        e.commit_path(to, sib)?;
                    } else {
                        e.commit(to + 1)?;
                    }
                    stream.synchronize().map_err(|e| anyhow!("{e:?}"))?;
                    let t2 = std::time::Instant::now();
                    if rep >= 10 {
                        t[usize::from(tr)].push((t1 - t0).as_secs_f64() * 1e3);
                        t[2 + usize::from(tr)].push((t2 - t1).as_secs_f64() * 1e3);
                    }
                    e.kv_mut().truncate(depth)?;
                }
            }
            let med: Vec<f64> = t.iter_mut().map(|v| { v.sort_by(f64::total_cmp); v[v.len() / 2] }).collect();
            println!(
                "depth {depth} rows {rows} ({sibs} sib): verify+select plain {:.3} tree {:.3} ms (+{:.3}); commit plain {:.4} tree {:.4} ms (+{:.3}); total +{:.3}",
                med[0], med[1], med[1] - med[0], med[2], med[3], med[3] - med[2], med[1] - med[0] + med[3] - med[2]
            );
        }
    }
    Ok(())
}
