//! Review of the sampler, the speculative loop and the DFlash drafter: random sessions against serial decoding with a
//! separately written sampler, and edge cases. `GLIMMER_REQUIRE=1 <binary> <test> --nocapture --test-threads 1`

use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::api;
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_core::{Context, memcpy_htod_async};
use grout::glimmer::config::*;
use grout::glimmer::dflash;
use grout::glimmer::engine::{Engine, EngineOptions, GlimmerModel, Policy as Arith};
use grout::glimmer::sample::{SampleParams, Sampler, sample_host};
use grout::glimmer::spec::*;
use grout::glimmer::weights::test_checkpoint;
use grout::inkling::engine::SamplingParams;
use grout::qwen4::{dptr, memlog};
use rand::{Rng, SeedableRng, rngs::StdRng};

/// Plain text once by serial decoding (`engine.decode`, the host sampler at the position the docs promise). Then random
/// cuts back into it, continued by the loop with random block lengths, limits, stop tokens and cancellations: position
/// indexed noise must give the same text from every cut, and engine, tokens and drafter must agree on the length.
/// `GLIMMER_REVIEW_KV` and `GLIMMER_REVIEW_CHUNK` replace f16 and 2048.
#[test]
fn random_sessions_equal_serial_text() -> Result<()> {
    let dir = test_checkpoint().context("no checkpoint")?;
    const P: usize = 2000;
    const MAX: usize = P + 170;
    let chunk = std::env::var("GLIMMER_REVIEW_CHUNK").map_or(Ok(2048), |v| v.parse())?;
    let kv = grout::glimmer::engine::user_kv_format(&std::env::var("GLIMMER_REVIEW_KV").unwrap_or_else(|_| "f16".into()), &Arith::parse("fast")?)?;
    println!("{kv} global KV, chunk {chunk}");
    let opts = EngineOptions { max_seq: MAX, chunk, policy: Arith::parse("fast")?, kv: Some(kv), ..Default::default() };
    let mut m = GlimmerModel::load(&dir, &opts)?;
    ensure!(m.engine.rows_independent() && dflash::available(), "not the fast path");
    let s = m.engine.stream().clone();
    let dd = dflash::default_dir(&dir).context("no drafter")?;
    let mut d = dflash::Drafter::load(&dd, &s, m.engine.weights.clone(), dflash::ring_for(m.engine.kv().config().ring_rows()))?;
    let mut smp = Sampler::new(&s)?;
    // Shuffled words: the continuation is open, so the noise decides most tokens (checked below).
    let words = "river stone lantern quiet seven market glass winter engine paper orange silver window thunder garden copper letter island velvet rocket morning shadow violin harbor pepper candle forest mirror planet button".split(' ').collect::<Vec<_>>();
    let mut w = StdRng::seed_from_u64(1);
    let story = (0..2600).map(|i| format!("{}{}", words[w.gen_range(0..words.len())], if i % 9 == 8 { ". " } else { " " })).collect::<String>();
    let mut ids = m.encode(&format!("<|begin_of_text|>{story}"))?;
    ids.truncate(P);
    ensure!(ids.len() == P, "short text");
    let mut g = StdRng::seed_from_u64(5);
    let mut free = Vec::new();
    for (c, sp) in [
        None,
        Some(SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: None }),
        Some(SamplingParams { temperature: 1.2, top_k: 0, top_p: 1.0, min_p: 0.0, seed: None }),
    ].iter().enumerate() {
        // One set per process keeps a GPU hold under a minute.
        if std::env::var("GLIMMER_REVIEW_PARAMS").is_ok_and(|v| v != c.to_string()) {
            continue;
        }
        let seed = 0xfeed_0000_0000 + c as u64;
        let par = SampleParams::new(sp.as_ref(), seed);
        let e: &mut Engine = &mut m.engine;
        e.reset();
        d.reset();
        let rows = feed(e, &mut DflashDrafter::new(&mut d), &ids, None, false, &dflash::TAPS, 0)?;
        smp.set(&s, sp.as_ref(), seed)?;
        ensure!(first_token(e, &smp, rows)? == sample_host(&e.last_logits()?, &par, P).token, "first token");
        // text[i] is the token at position P + i; the last one is drawn with a full context.
        let (mut text, mut near, mut not_best) = (Vec::new(), f32::INFINITY, 0);
        while e.len() < MAX {
            let h = sample_host(&e.last_logits()?, &par, e.len());
            near = near.min(h.gap);
            not_best += usize::from(h.token != sample_host(&e.last_logits()?, &SampleParams::new(None, 0), 0).token);
            text.push(h.token);
            e.decode(h.token)?;
        }
        let h = sample_host(&e.last_logits()?, &par, MAX);
        text.push(h.token);
        println!("params {c}: {not_best} of {} tokens are not the model's best", MAX - P);
        ensure!(sp.is_none() || not_best >= 40, "the text is too predictable to test the noise");
        let (mut ends, mut accepted, mut rounds) = ([0usize; 4], 0, 0);
        let mut policy = Policy::new(Mode::Adaptive, false);
        for it in 0..70 {
            // The cache holds the prompt and text[..k]; text[k] is the anchor.
            let top = e.len() - P;
            let k = if it % 5 == 0 { 160.min(top) } else { g.gen_range(0..=top.min(165)) };
            e.kv_mut().truncate(P + k)?;
            if d.len() > P + k { d.truncate(P + k)?; } else { let gap = P + k - d.len(); d.skip(gap)?; }
            let mut hist = [&ids[..], &text[..k]].concat();
            let left = text.len() - k;
            let max_new = if g.gen_bool(0.4) { 1000 } else { g.gen_range(1..=40) };
            let stop: Vec<u32> = if g.gen_bool(0.3) { vec![text[k + g.gen_range(0..left.min(40))]] } else { vec![] };
            let cancel = if g.gen_bool(0.3) { g.gen_range(1..=30) } else { usize::MAX };
            let mode = [Mode::Plain, Mode::Fixed(1), Mode::Fixed(7), Mode::Fixed(15), Mode::Adaptive, Mode::Adaptive][g.gen_range(0..6)];
            let mut fixed = Policy::new(mode, it % 2 == 0);
            let pol = if mode == Mode::Adaptive && it % 2 == 1 { &mut policy } else { &mut fixed };
            let stop_at = text[k..].iter().position(|t| stop.contains(t)).map_or(usize::MAX, |i| i + 1);
            let want = left.min(max_new).min(stop_at).min(cancel);
            let mut seen = Vec::new();
            let lim = Limits { max_new, stop: &stop, vocab: VOCAB };
            let o = run(&mut EngineTarget::new(&mut *e, &smp, &dflash::TAPS), &mut DflashDrafter::new(&mut d), pol, &mut hist, text[k], lim, &mut |t| {
                seen.push(t);
                seen.len() != cancel
            })?;
            let what = format!("params {c}, session {it}: cut {k}, {mode:?}, max_new {max_new}, stop {stop:?}, cancel {cancel}");
            assert_eq!(o.tokens, text[k..k + want], "{what}");
            assert_eq!(seen, o.tokens, "{what}");
            assert_eq!((e.len(), d.len(), hist.len()), (P + k + want - 1, P + k + want - 1, P + k + want), "{what}");
            ends[o.end as usize] += 1;
            accepted += o.stats.accepted.iter().enumerate().map(|(i, n)| i * n).sum::<usize>();
            rounds += o.stats.total_rounds();
        }
        free.push(memlog::free_mib().unwrap_or(0.0));
        println!("params {c}: 70 sessions equal serial text; ends stop/cancel/max/full {ends:?}; {rounds} rounds, {accepted} drafts accepted; smallest gap {near:.1e}; free MiB {free:?}");
    }
    Ok(())
}

/// A row that holds one NaN next to ordinary logits: the module says NaN is an error, not a token.
#[test]
fn partial_nan_is_an_error() -> Result<()> {
    let s = Context::new(0).and_then(|c| c.new_stream()).map_err(|e| anyhow!("{e:?}"))?;
    let mut smp = Sampler::new(&s)?;
    let logits = api::zeros::<f32>(&[ROWS_MAX, VOCAB]).sync_on(&s).map_err(|e| anyhow!("{e:?}"))?;
    let mut l: Vec<f32> = (0..VOCAB).map(|i| (i % 977) as f32 * 1e-2).collect();
    l[5] = f32::NAN;
    let mut bad = Vec::new();
    for (name, sp) in [
        ("greedy", None),
        ("top-k 64", Some(SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: None })),
        ("top-k 65 (host)", Some(SamplingParams { temperature: 1.0, top_k: 65, top_p: 0.95, min_p: 0.0, seed: None })),
    ] {
        unsafe { memcpy_htod_async(dptr(&logits), l.as_ptr(), VOCAB, &s) }.map_err(|e| anyhow!("{e:?}"))?;
        smp.set(&s, sp.as_ref(), 1)?;
        let r = smp.select(&s, &logits, 1, 0);
        println!("{name}: {r:?}");
        if r.is_ok() {
            bad.push(name);
        }
    }
    assert!(bad.is_empty(), "a token was selected from a row with NaN: {bad:?}");
    Ok(())
}

/// With a context of 2^20 tokens (what `--max-seq-len auto` gives) the last tokens must still be generated.
#[test]
fn drafter_at_the_last_position() -> Result<()> {
    let dir = test_checkpoint().context("no checkpoint")?;
    let s = Context::new(0).and_then(|c| c.new_stream()).map_err(|e| anyhow!("{e:?}"))?;
    let w = grout::glimmer::weights::load_with(&dir, &s, &grout::glimmer::weights::LoadOptions { layers: Some(0..0), ..Default::default() })?;
    let dd = dflash::default_dir(&dir).context("no drafter")?;
    let mut d = dflash::Drafter::load(&dd, &s, std::sync::Arc::new(w), dflash::DEFAULT_RING)?;
    for back in [17usize, 16, 15, 1] {
        d.reset();
        d.skip(MAX_POSITIONS - back)?;
        // What `DflashDrafter::draft` launches, however few tokens fit.
        let r = d.draft(1000, ROWS_MAX).map(|x| x.tokens.len());
        println!("{back} positions left: {r:?}");
        assert!(r.is_ok(), "{back} positions left: {r:?}");
    }
    Ok(())
}
