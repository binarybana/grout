//! Nemotron-Decision packed mode (P5) end-to-end benchmark (dequant-f16 engine).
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
//! Env: CONFIGS ("state:nq,..." default 8192:8,8192:32,32768:8,32768:32), ACC_SAMPLES (2),
//! BATCHES ("1,4,16,64"), SHORT ("syn_choice_256,syn_choice_1k").
//! `gpu-run -m "nemo packed bench" -M 12 -- target/release/examples/nemo_packed_bench`

use anyhow::{Result, anyhow};
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_core::Context;
use grout::nemotron_decision::engine::Engine;
use grout::nemotron_decision::memplan::Chunks;
use grout::nemotron_decision::packed::PackedBatch;
use grout::nemotron_decision::prompt::{Endpoint, Layout, MaskLayout, PreparedRead, ReadoutRow};
use grout::nemotron_decision::readout;
use grout::nemotron_decision::weights::{self, ArithMode, LoadOptions};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn td(sub: &str) -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/nemotron_decision")).join(sub)
}

fn load_read(dir: &str, name: &str) -> Result<PreparedRead> {
    let p = readout::prepared_path(&td(dir), name).ok_or_else(|| anyhow!("{name}: no prepared file"))?;
    let v = readout::read_json(&p)?;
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
    let s = Context::new(0)?.new_stream()?;
    let dir = PathBuf::from(env("GROUT_NEMO_MODEL", "/home/jason/src/hf_models/nemotron_decision_8b_nvfp4"));
    let w = Arc::new(weights::load_with(&dir, &s, &LoadOptions { mode: ArithMode::DequantF16, ..Default::default() })?);
    let final_w = cutile::api::copy_device_to_host_vec(&w.final_norm).sync_on(&s).map_err(|e| anyhow!("{e:?}"))?;
    let head = |id: u32| -> Result<Vec<f32>> { Ok(w.lm_head.row_f32(id as usize)) };
    let max_seq = configs.iter().map(|&(st, nq)| st + nq * 240).max().unwrap_or(0).max(20000);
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
    Ok(())
}
