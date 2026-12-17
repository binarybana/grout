//! Nemotron-Decision packed mode (P5) end-to-end benchmark (MODE env: native (default), dequant-f16, emulated).
//!
//! 1. Shared state: one request with a STATE-token state and NQ questions, accuracy mode
//!    (one read of state + question per question) vs packed mode (one block-masked forward,
//!    `state_sees_no_questions` and `state_sees_all_questions`). Accuracy reads all have the
//!    same length up to a few tokens, so accuracy time = NQ x the mean of ACC_SAMPLES reads.
//!    The state is agent T's `pk_24k_32q_none` state tokens tiled to STATE (ends in id 101);
//!    questions cycle through its 32 question blocks (193-237 tokens).
//! 2. Multi-read batching: BATCH short accuracy reads (P's `syn_choice_256` / `syn_choice_1k`)
//!    per block-diagonal forward vs one at a time; reads/s.
//!
//! 3. Multi-read batching of distinct reads (what the server's batcher does): for each length in LENS, NREADS
//!    synthetic accuracy reads (checkpoint template, random filler tokens, one 2-option question) one at a time
//!    (`run_prepared`, the server's unbatched path) vs `Engine::run_batch` in batches of BATCHES; reads/s and the
//!    logit difference of every read in the batch vs the same read alone (bit-identical count). MIXED: reads of
//!    random lengths in MIX_LO..MIX_HI (log-uniform), greedily batched in arrival order under each
//!    "max_reads:max_tokens" pair of MIX_POLICIES.
//!
//! ALIGN: read alignment inside a batch (default `packed::BATCH_ALIGN` = 64, what the server uses; 1 = back to
//! back).
//!
//! Env: CONFIGS ("state:nq,..." default 8192:8,8192:32,32768:8,32768:32), ACC_SAMPLES (2),
//! BATCHES ("1,4,16,64", SHORT), SHORT ("syn_choice_256,syn_choice_1k"; "" = skip), LENS_BATCHES ("1,4,8,16,32"),
//! LENS ("" = skip; e.g. 128,256,512,1024,2048), NREADS (64), MIX_POLICIES ("" = skip; e.g. 8:4096,16:8192),
//! MIX_LO (128), MIX_HI (2048), MIX_N (128), REPEAT (2: timed passes, best taken).
//! `gpu-run -m "nemo packed bench" -M 12 -- target/release/examples/nemo_packed_bench`

use anyhow::{Result, anyhow};
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_core::Context;
use grout::nemotron_decision::engine::Engine;
use grout::nemotron_decision::memplan::Chunks;
use grout::nemotron_decision::packed::PackedBatch;
use grout::nemotron_decision::prompt::{Endpoint, Layout, MaskLayout, PreparedRead, ReadoutRow};
use grout::nemotron_decision::eval;
use grout::nemotron_decision::prompt::Preparer;
use grout::nemotron_decision::server::engine_exec::{EngineExecConfig, synthetic_read};
use grout::nemotron_decision::weights::{self, LoadOptions};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn td(sub: &str) -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/nemotron_decision")).join(sub)
}

fn load_read(dir: &str, name: &str) -> Result<PreparedRead> {
    let p = eval::prepared_path(&td(dir), name).ok_or_else(|| anyhow!("{name}: no prepared file"))?;
    let v = eval::read_json(&p)?;
    Ok(serde_json::from_value(v["reads"][0].clone())?)
}

/// (packed read, accuracy reads) for a synthetic request.
fn build(base: &PreparedRead, state: usize, nq: usize, all: bool) -> (PreparedRead, Vec<PreparedRead>) {
    let m = base.mask.as_ref().unwrap();
    let body = &base.ids[..m.state_length - 1];
    let mut sids: Vec<u32> = body.iter().cycle().take(state - 1).copied().collect();
    sids.push(101);
    let mut ids = sids.clone();
    let mut blocks = Vec::new();
    let mut qs = Vec::new();
    let mut acc = Vec::new();
    for i in 0..nq {
        let qi = i % m.question_blocks.len();
        let (a, b) = m.question_blocks[qi];
        let q = &base.ids[a..b];
        blocks.push((ids.len(), ids.len() + q.len()));
        ids.extend_from_slice(q);
        let mut question = base.questions[qi].clone();
        question.index = i;
        qs.push(question.clone());
        let mut aids = sids.clone();
        aids.extend_from_slice(q);
        let n = aids.len();
        question.index = 0;
        acc.push(PreparedRead {
            positions: (0..n as u32).collect(),
            endpoints: vec![Endpoint(n)],
            readout_rows: vec![ReadoutRow(n - 1)],
            mask: None,
            questions: vec![question],
            ids: aids,
        });
    }
    let mut positions: Vec<u32> = (0..state as u32).collect();
    for &(a, b) in &blocks {
        positions.extend((0..(b - a) as u32).map(|j| state as u32 + j));
    }
    let packed = PreparedRead {
        endpoints: blocks.iter().map(|&(_, e)| Endpoint(e)).collect(),
        readout_rows: blocks.iter().map(|&(_, e)| ReadoutRow(e - 1)).collect(),
        mask: Some(MaskLayout {
            decision_attention_layout: if all { Layout::StateSeesAllQuestions } else { Layout::StateSeesNoQuestions },
            state_length: state,
            question_blocks: blocks,
            state_reads_questions: all,
        }),
        questions: qs,
        positions,
        ids,
    };
    (packed, acc)
}

fn main() -> Result<()> {
    grout::model::enable_jit_disk_cache();
    let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.to_string());
    let configs: Vec<(usize, usize)> = env("CONFIGS", "8192:8,8192:32,32768:8,32768:32")
        .split(',')
        .filter(|c| !c.is_empty())
        .map(|c| {
            let v: Vec<usize> = c.split(':').map(|x| x.parse().unwrap()).collect();
            (v[0], v[1])
        })
        .collect();
    let acc_samples: usize = env("ACC_SAMPLES", "2").parse()?;
    let batches: Vec<usize> = env("BATCHES", "1,4,16,64").split(',').filter(|c| !c.is_empty()).map(|x| x.parse().unwrap()).collect();
    let mode = EngineExecConfig::parse_mode(&env("MODE", "native"))?;
    let lens: Vec<usize> = env("LENS", "").split(',').filter(|c| !c.is_empty()).map(|x| x.parse().unwrap()).collect();
    let mix: Vec<(usize, usize)> = env("MIX_POLICIES", "")
        .split(',')
        .filter(|c| !c.is_empty())
        .map(|c| {
            let v: Vec<usize> = c.split(':').map(|x| x.parse().unwrap()).collect();
            (v[0], v[1])
        })
        .collect();
    let s = Context::new(0)?.new_stream()?;
    let dir = eval::model_dir();
    eprintln!("mode {mode:?}");
    let w = Arc::new(weights::load_with(&dir, &s, &LoadOptions { mode, ..Default::default() })?);
    let final_w = cutile::api::copy_device_to_host_vec(&w.final_norm).sync_on(&s).map_err(|e| anyhow!("{e:?}"))?;
    let head = |id: u32| -> Result<Vec<f32>> { Ok(w.lm_head.row_f32(id as usize)) };
    let lens_batches: Vec<usize> =
        env("LENS_BATCHES", "1,4,8,16,32").split(',').filter(|c| !c.is_empty()).map(|x| x.parse().unwrap()).collect();
    let lens_max = lens.iter().map(|&l| l * lens_batches.iter().copied().max().unwrap_or(1)).max().unwrap_or(0);
    let mix_max = mix.iter().map(|&(_, t)| t).max().unwrap_or(0);
    let max_seq = configs.iter().map(|&(st, nq)| st + nq * 240).max().unwrap_or(0).max(20000).max(lens_max).max(mix_max);
    let mut eng = Engine::for_weights(&s, &w, max_seq, Chunks::default(), false)?;
    let never = || false;

    let base = load_read("prepared_packed", "pk_24k_32q_none")?;
    // Warm-up (JIT) on a small packed + accuracy read.
    {
        let (p, a) = build(&base, 2048, 2, false);
        eng.run_packed(&PackedBatch::new(&[&p])?, &final_w, &head, &never)?;
        eng.run_prepared(&a[0], &final_w, &head, &never)?;
    }
    for &(state, nq) in &configs {
        let (pn, acc) = build(&base, state, nq, false);
        let (pa, _) = build(&base, state, nq, true);
        let mut packed_s = Vec::new();
        for p in [&pn, &pa] {
            let b = PackedBatch::new(&[p])?;
            eng.run_packed(&b, &final_w, &head, &never)?; // per-length warm
            let t0 = Instant::now();
            let l = eng.run_packed(&b, &final_w, &head, &never)?;
            packed_s.push(t0.elapsed().as_secs_f64());
            assert_eq!(l.len(), nq);
        }
        eng.run_prepared(&acc[0], &final_w, &head, &never)?;
        let t0 = Instant::now();
        let k = acc_samples.min(nq);
        for a in &acc[..k] {
            eng.run_prepared(a, &final_w, &head, &never)?;
        }
        let acc_one = t0.elapsed().as_secs_f64() / k as f64;
        let acc_total = acc_one * nq as f64;
        println!(
            "RESULT shared state={state} nq={nq} packed_T={} accuracy {acc_total:.3}s ({acc_one:.3}s/read x{nq}, T={}) \
             packed_none {:.3}s ({:.1}x) packed_all {:.3}s ({:.1}x)",
            pn.ids.len(),
            acc[0].ids.len(),
            packed_s[0],
            acc_total / packed_s[0],
            packed_s[1],
            acc_total / packed_s[1]
        );
    }

    for name in env("SHORT", "syn_choice_256,syn_choice_1k").split(',').filter(|c| !c.is_empty()) {
        let r = load_read("prepared", name)?;
        let n = r.ids.len();
        let total_reads = 64usize;
        let reads: Vec<&PreparedRead> = (0..total_reads).map(|_| &r).collect();
        // One at a time.
        eng.run_prepared(&r, &final_w, &head, &never)?;
        let t0 = Instant::now();
        for _ in 0..total_reads {
            eng.run_prepared(&r, &final_w, &head, &never)?;
        }
        let single = total_reads as f64 / t0.elapsed().as_secs_f64();
        let mut line = format!("RESULT batching {name} T={n} one_at_a_time {single:.1} reads/s");
        let mut want: Option<Vec<f32>> = None;
        for &bs in &batches {
            if bs * n > eng.cfg.max_seq {
                line += &format!(" | batch {bs}: skipped (> max_seq)");
                continue;
            }
            let bt = PackedBatch::new(&reads[..bs])?;
            let l0 = eng.run_packed(&bt, &final_w, &head, &never)?;
            // All copies of the read must give the same logits as one another.
            let w0 = want.get_or_insert_with(|| l0[0].clone()).clone();
            let dmax = l0.iter().flat_map(|l| l.iter().zip(&w0).map(|(a, b)| (a - b).abs())).fold(0f32, f32::max);
            let t0 = Instant::now();
            for c in reads.chunks(bs) {
                let bt = PackedBatch::new(c)?;
                eng.run_packed(&bt, &final_w, &head, &never)?;
            }
            let rps = total_reads as f64 / t0.elapsed().as_secs_f64();
            line += &format!(" | batch {bs}: {rps:.1} reads/s ({:.2}x, max|dlogit| {dmax:.1e})", rps / single);
        }
        println!("{line}");
    }

    if lens.is_empty() && mix.is_empty() {
        return Ok(());
    }
    let preparer = Preparer::load(&dir)?;
    let nreads: usize = env("NREADS", "64").parse()?;
    let repeat: usize = env("REPEAT", "2").parse()?;
    let align: usize = env("ALIGN", &grout::nemotron_decision::packed::BATCH_ALIGN.to_string()).parse()?;
    eprintln!("batch read alignment {align}");
    let rng = std::cell::Cell::new(0x9e3779b97f4a7c15u64);
    let next = || {
        let mut x = rng.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        rng.set(x);
        x
    };
    // Distinct reads of exactly `n` tokens: the synthetic prewarm read with its filler token replaced by random
    // ordinary tokens.
    let distinct = |n: usize, k: usize| -> Result<Vec<PreparedRead>> {
        let base = synthetic_read(&preparer, n, None, usize::MAX)?.ok_or_else(|| anyhow!("no read of {n} tokens"))?;
        let mut count = std::collections::HashMap::new();
        for &id in &base.ids {
            *count.entry(id).or_insert(0usize) += 1;
        }
        let filler = *count.iter().max_by_key(|(_, c)| **c).unwrap().0;
        Ok((0..k)
            .map(|_| {
                let mut r = base.clone();
                for id in r.ids.iter_mut().filter(|id| **id == filler) {
                    *id = 1000 + (next() % 99000) as u32;
                }
                r
            })
            .collect())
    };
    let time_best = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
        let mut best = f64::INFINITY;
        for _ in 0..repeat {
            let t0 = Instant::now();
            f()?;
            best = best.min(t0.elapsed().as_secs_f64());
        }
        Ok(best)
    };
    // (max |dlogit|, reads with bit-equal logits, max |dp| of softmax(logits), top-1 flips)
    let cmp = |a: &[Vec<Vec<f32>>], b: &[Vec<Vec<f32>>]| -> (f32, usize, f32, usize) {
        use grout::nemotron_decision::readout::softmax_t;
        let (mut dmax, mut same, mut pmax, mut flips) = (0f32, 0, 0f32, 0);
        for (x, y) in a.iter().zip(b) {
            let d = x.iter().flatten().zip(y.iter().flatten()).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
            same += (x == y) as usize;
            dmax = dmax.max(d);
            for (lx, ly) in x.iter().zip(y) {
                let (px, py) = (softmax_t(lx, 1.0), softmax_t(ly, 1.0));
                pmax = px.iter().zip(&py).map(|(p, q)| (p - q).abs()).fold(pmax, f32::max);
                let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                flips += (am(&px) != am(&py)) as usize;
            }
        }
        (dmax, same, pmax, flips)
    };
    for &n in &lens {
        let reads = distinct(n, nreads)?;
        let refs: Vec<&PreparedRead> = reads.iter().collect();
        // Warm the JIT for this length (single and every batch size).
        eng.run_prepared(&reads[0], &final_w, &head, &never)?;
        let mut single: Vec<Vec<Vec<f32>>> = Vec::new();
        let t1 = time_best(&mut || {
            single = refs.iter().map(|r| eng.run_prepared(r, &final_w, &head, &never)).collect::<Result<_>>()?;
            Ok(())
        })?;
        let rps1 = nreads as f64 / t1;
        let mut line = format!("RESULT lens T={n} single {rps1:.1} reads/s ({:.0} tok/s, {:.2} ms/read)", rps1 * n as f64, 1e3 / rps1);
        for &bs in &lens_batches {
            if bs * n > eng.cfg.max_seq {
                continue;
            }
            for c in refs.chunks(bs).take(1) {
                eng.run_batch_aligned(c, align, &final_w, &head, &never)?;
            }
            let mut got: Vec<Vec<Vec<f32>>> = Vec::new();
            let tb = time_best(&mut || {
                got.clear();
                for c in refs.chunks(bs) {
                    got.extend(eng.run_batch_aligned(c, align, &final_w, &head, &never)?);
                }
                Ok(())
            })?;
            let rps = nreads as f64 / tb;
            let (dmax, same, pmax, flips) = cmp(&got, &single);
            line += &format!(
                " | b{bs}: {rps:.1} ({:.2}x, max|dl| {dmax:.1e}, max|dp| {pmax:.1e}, {flips} flips, {same}/{nreads} bit-equal)",
                rps / rps1
            );
        }
        println!("{line}");
    }
    if !mix.is_empty() {
        let lo: f64 = env("MIX_LO", "128").parse()?;
        let hi: f64 = env("MIX_HI", "2048").parse()?;
        let mn: usize = env("MIX_N", "128").parse()?;
        let mut reads = Vec::new();
        for _ in 0..mn {
            let u = (next() % 1_000_000) as f64 / 1e6;
            let n = (lo * (hi / lo).powf(u)).round() as usize;
            reads.extend(distinct(n, 1)?);
        }
        let tokens: usize = reads.iter().map(|r| r.ids.len()).sum();
        let refs: Vec<&PreparedRead> = reads.iter().collect();
        for r in &refs {
            eng.run_prepared(r, &final_w, &head, &never)?;
        }
        let mut single: Vec<Vec<Vec<f32>>> = Vec::new();
        let t1 = time_best(&mut || {
            single = refs.iter().map(|r| eng.run_prepared(r, &final_w, &head, &never)).collect::<Result<_>>()?;
            Ok(())
        })?;
        let mut line = format!(
            "RESULT mixed n={mn} T={lo}..{hi} mean {:.0} single {:.1} reads/s ({:.0} tok/s)",
            tokens as f64 / mn as f64,
            mn as f64 / t1,
            tokens as f64 / t1
        );
        for &(mr, mt) in &mix {
            // Greedy batches in arrival order.
            let mut batches: Vec<Vec<&PreparedRead>> = Vec::new();
            let mut cur: Vec<&PreparedRead> = Vec::new();
            let mut ct = 0;
            for &r in &refs {
                if !cur.is_empty() && (cur.len() == mr || ct + r.ids.len() > mt) {
                    batches.push(std::mem::take(&mut cur));
                    ct = 0;
                }
                ct += r.ids.len();
                cur.push(r);
            }
            batches.push(cur);
            for b in &batches {
                eng.run_batch_aligned(b, align, &final_w, &head, &never)?;
            }
            let mut got: Vec<Vec<Vec<f32>>> = Vec::new();
            let tb = time_best(&mut || {
                got.clear();
                for b in &batches {
                    got.extend(eng.run_batch_aligned(b, align, &final_w, &head, &never)?);
                }
                Ok(())
            })?;
            let (dmax, same, pmax, flips) = cmp(&got, &single);
            line += &format!(
                " | {mr}:{mt} ({} batches): {:.1} reads/s ({:.2}x, max|dl| {dmax:.1e}, max|dp| {pmax:.1e}, {flips} flips, {same}/{mn} bit-equal)",
                batches.len(),
                mn as f64 / tb,
                t1 / tb
            );
        }
        println!("{line}");
    }
    Ok(())
}
