//! `glimmer::sample` on synthetic full-vocabulary logits (no checkpoint): the device kernels against the host
//! definition draw by draw (same noise, so the tokens must be equal, not just their distribution), row / position
//! invariance, extreme noise values, filter edge cases, the host path past the device limits, distributions at the real
//! vocabulary size, and replay from a CUDA graph.

use anyhow::{Result, anyhow, ensure};
use cutile::api;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, memcpy_htod_async};
use cutile::tensor::Tensor;
use grout::glimmer::config::VOCAB;
use grout::glimmer::sample::*;
use grout::glimmer::spec::gate;
use grout::inkling::engine::SamplingParams;
use grout::qwen4::{StepBuf, dptr};
use std::sync::Arc;

/// A missing prerequisite: fails with `GLIMMER_REQUIRE=1`, so a skipped gate cannot look like a pass.
fn skip(why: &str) {
    assert!(!std::env::var("GLIMMER_REQUIRE").is_ok_and(|v| v == "1"), "GLIMMER_REQUIRE=1: {why}");
    eprintln!("SKIP: {why}");
}

fn gpu() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            skip("no CUDA device");
            None
        }
    }
}

fn lcg(seed: u32) -> impl FnMut() -> f32 {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    move || {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        (x >> 8) as f32 / (1u32 << 24) as f32
    }
}

fn params(t: f32, k: usize, p: f32, m: f32) -> SamplingParams {
    SamplingParams { temperature: t, top_k: k, top_p: p, min_p: m, seed: None }
}

struct Rig {
    s: Arc<Stream>,
    smp: Sampler,
    step: StepBuf,
    logits: Arc<Tensor<f32>>,
}

impl Rig {
    fn new(s: Arc<Stream>) -> Result<Self> {
        let smp = Sampler::new(&s)?;
        let step = StepBuf::temp(&s, 0, 1)?;
        let logits = Arc::new(api::zeros::<f32>(&[ROWS_MAX, VOCAB]).sync_on(&s)?);
        Ok(Self { s, smp, step, logits })
    }

    fn set_row(&self, j: usize, l: &[f32]) -> Result<()> {
        assert_eq!(l.len(), VOCAB);
        unsafe { memcpy_htod_async(dptr(&self.logits) + (j * VOCAB * 4) as u64, l.as_ptr(), VOCAB, &self.s) }.map_err(|e| anyhow!("{e:?}"))?;
        self.s.synchronize().map_err(|e| anyhow!("{e:?}"))
    }

    /// Rows `0..rows` as rows `r0..` of a block at `pos0`.
    fn draw(&mut self, rows: usize, pos0: usize, r0: usize) -> Result<Vec<u32>> {
        if r0 == 0 || !self.smp.on_device() {
            return self.smp.select(&self.s, &self.logits, rows, pos0 + r0);
        }
        self.step.set_chunk(&self.s, pos0, r0 + rows)?;
        let ctx = ExecutionContext::new(self.s.clone());
        self.smp.launch(&ctx, &self.logits, rows, &self.step.dev, r0, false)?;
        self.s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        (0..rows).map(|j| self.smp.token(j)).collect()
    }
}

/// A row with `n` raised tokens over a random floor.
fn row(seed: u32, n: usize) -> Vec<f32> {
    let mut r = lcg(seed);
    let mut l: Vec<f32> = (0..VOCAB).map(|_| r() * 6.0 - 12.0).collect();
    for h in 0..n {
        l[(h * 4099 + 97 * seed as usize) % VOCAB] = 3.0 * r();
    }
    l
}

#[test]
fn greedy_matches_host_with_ties() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut r = Rig::new(s)?;
    let mut rows: Vec<Vec<f32>> = (0..ROWS_MAX).map(|i| row(i as u32 + 1, 40)).collect();
    // Ties within a block, across blocks and merge groups, and at both ends of the vocabulary.
    for &i in &[VOCAB - 1, 5000, 16 * 1024, 16 * 1024 - 1, 70] {
        rows[1][i] = 9.0;
    }
    rows[2][VOCAB - 1] = 9.0;
    rows[3][0] = 9.0;
    rows[4].fill(-2.5);
    for (j, l) in rows.iter().enumerate() {
        r.set_row(j, l)?;
    }
    for sp in [None, Some(params(0.0, 64, 0.95, 0.0))] {
        r.smp.set(&r.s, sp.as_ref(), 3)?;
        let got = r.draw(ROWS_MAX, 100, 0)?;
        for (j, l) in rows.iter().enumerate() {
            let want = grout::glimmer::engine::argmax(l) as u32;
            assert_eq!(got[j], want, "row {j}");
            assert_eq!(sample_host(l, r.smp.params(), 1).token, want, "host, row {j}");
        }
        assert_eq!((got[1], got[2], got[3], got[4]), (70, VOCAB as u32 - 1, 0, 0));
    }
    Ok(())
}

/// Every draw equals the host's, for any parameters, row, block start and row count.
#[test]
fn draws_match_the_host_token_by_token() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut r = Rig::new(s)?;
    let rows: Vec<Vec<f32>> = (0..ROWS_MAX).map(|i| row(50 + i as u32, [3, 40, 200, 2000][i % 4])).collect();
    for (j, l) in rows.iter().enumerate() {
        r.set_row(j, l)?;
    }
    let cases = [
        params(1.0, 64, 0.95, 0.0),
        params(0.7, 20, 1.0, 0.0),
        params(1.3, 64, 0.5, 0.0),
        params(1.0, 64, 1.0, 0.1),
        params(1.0, 50, 0.9, 0.05),
        params(1.0, 1, 1.0, 0.0),
        params(1.0, 2, 0.999, 0.0),
        params(1.0, 0, 1.0, 0.0),
        params(0.6, 0, 1.0, 0.0),
        params(1.0, VOCAB + 5, 1.0, 0.0),
        params(1e-9, 64, 0.95, 0.0),
        params(50.0, 64, 0.95, 0.0),
        // Host path.
        params(1.0, 65, 1.0, 0.0),
        params(1.0, 500, 0.95, 0.0),
        params(1.0, 0, 0.95, 0.0),
        params(1.0, 0, 1.0, 0.02),
    ];
    let (mut n, mut near) = (0, 0);
    for (c, sp) in cases.iter().enumerate() {
        let seed = 0x1234_5678_9abc_def0u64.wrapping_mul(c as u64 + 1);
        r.smp.set(&r.s, Some(sp), seed)?;
        assert_eq!(r.smp.on_device(), c < 12, "{sp:?}");
        let reps = if c < 12 { 40 } else { 2 };
        for i in 0..reps {
            let (pos0, r0) = (i * 977, if i % 3 == 0 { 0 } else { i * 13 });
            let got = r.draw(ROWS_MAX, pos0, r0)?;
            for (j, l) in rows.iter().enumerate() {
                let h = sample_host(l, r.smp.params(), pos0 + r0 + j + 1);
                n += 1;
                if got[j] != h.token {
                    assert!(h.gap < 3e-5, "{sp:?} draw {i} row {j}: device {} host {} gap {}", got[j], h.token, h.gap);
                    near += 1;
                }
            }
            // Fewer rows, and other splits of the same positions, change nothing.
            if i % 8 == 0 {
                for m in [1usize, 2, 5, 15] {
                    assert_eq!(r.draw(m, pos0, r0)?, got[..m], "{sp:?}: {m} rows");
                }
                assert_eq!(r.draw(3, pos0 + r0, 0)?, got[..3], "{sp:?}: block start");
            }
        }
    }
    println!("{n} draws, {near} rounding near-ties");
    assert!(near <= 3);
    // Row j at position p is the single row at position p.
    r.smp.set(&r.s, Some(&cases[0]), 77)?;
    let all = r.draw(ROWS_MAX, 4000, 0)?;
    for (j, l) in rows.iter().enumerate() {
        r.set_row(0, l)?;
        assert_eq!(r.draw(1, 4000 + j, 0)?[0], all[j], "row {j} alone");
    }
    Ok(())
}

/// The hash values that broke Inkling's sampler (a uniform rounding to 1.0) and the opposite end, at the real
/// vocabulary size.
#[test]
fn extreme_noise() -> Result<()> {
    for h in [0u32, 1, 2, 0xff, 0xffff, 0x03ff_ffff, 0x0400_0000, 0x7fff_ffff, 0x8000_0000, 0xffff_ff7f, 0xffff_ff80, u32::MAX] {
        let (g, want) = (gumbel_host(h) as f64, -(-(-(h as f64 + 0.5) / 2f64.powi(32)).ln_1p()).ln());
        assert!(g.is_finite(), "{h:#x}");
        // Only the last 2^-24 of the range is clamped, at the small end of the noise.
        assert!((g - want).abs() < if h > 0xffff_ff00 { 0.4 } else { 1e-4 }, "{h:#x}: {g} vs {want}");
    }
    let Some(s) = gpu() else { return Ok(()) };
    let mut r = Rig::new(s)?;
    let seed = 42u64;
    // Positions where some token of the vocabulary has the largest noise (h < 4), and where one has h ~ 2^32.
    let (mut top, mut bottom) = (Vec::new(), Vec::new());
    let mut p = 1usize;
    while (top.len() < 4 || bottom.len() < 4) && p < 400_000 {
        for t in 0..VOCAB as u32 {
            let h = noise_bits(seed, p, t);
            if h < 4 {
                top.push((p, t));
            }
            if h >= 0xffff_ff80 {
                bottom.push((p, t));
            }
        }
        p += 1;
    }
    ensure!(top.len() >= 4 && bottom.len() >= 4, "{} / {} extreme positions", top.len(), bottom.len());
    r.smp.set(&r.s, Some(&params(1.0, 0, 1.0, 0.0)), seed)?;
    // Flat logits: the largest noise wins.
    r.set_row(0, &vec![0.0; VOCAB])?;
    for &(p, t) in &top {
        assert_eq!(r.draw(1, p - 1, 0)?[0], t, "largest noise at {p}");
    }
    for &(p, t) in &bottom {
        let mut l = vec![0.0; VOCAB];
        assert_ne!(r.draw(1, p - 1, 0)?[0], t);
        // g(h ~ 2^32) = -2.8, any other token has at most 22.9: a token 30 ahead wins in spite of it.
        l[t as usize] = 30.0;
        r.set_row(0, &l)?;
        assert_eq!(r.draw(1, p - 1, 0)?[0], t, "smallest noise at {p}");
        r.set_row(0, &vec![0.0; VOCAB])?;
    }
    // ... and the largest noise (22.9) does not lift a token from 30 below.
    for &(p, t) in &top {
        let mut l = vec![-30.0; VOCAB];
        l[(t as usize + 1) % VOCAB] = 0.0;
        r.set_row(0, &l)?;
        assert_ne!(r.draw(1, p - 1, 0)?[0], t, "noise must be finite at {p}");
    }
    println!("{} largest, {} smallest noise positions", top.len(), bottom.len());
    Ok(())
}

#[test]
fn top_p_and_limits() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut r = Rig::new(s)?;
    // p = 1/2, 1/4, 1/8, 1/8 exactly (the rest has no mass).
    let mut l = vec![-200.0f32; VOCAB];
    let ids = [150_000usize, 7, 90_000, 33];
    for (i, &t) in ids.iter().enumerate() {
        l[t] = -(([1, 2, 3, 3][i]) as f32) * std::f32::consts::LN_2;
    }
    for j in 0..ROWS_MAX {
        r.set_row(j, &l)?;
    }
    let mut support = |sp: SamplingParams| -> Result<Vec<u32>> {
        r.smp.set(&r.s, Some(&sp), 9)?;
        let mut v = Vec::new();
        for i in 0..40 {
            v.extend(r.draw(ROWS_MAX, i * ROWS_MAX, 0)?);
        }
        v.sort();
        v.dedup();
        Ok(v)
    };
    let set = |n: usize| {
        let mut v: Vec<u32> = ids[..n].iter().map(|&x| x as u32).collect();
        v.sort();
        v
    };
    let eps = 1e-4;
    for (tp, n) in [(0.0, 1), (-1.0, 1), (0.3, 1), (0.5 - eps, 1), (0.5 + eps, 2), (0.75 - eps, 2), (0.8, 4), (1.0, 4), (7.0, 4)] {
        // 33 and 90000 tie at 1/8: the lower id is third, so 0.8 keeps it and not 90000.
        let want = if tp == 0.8 { let mut v = set(2); v.push(33); v.sort(); v } else { set(n) };
        assert_eq!(support(params(1.0, 64, tp, 0.0))?, want, "top_p {tp}");
        assert_eq!(support(params(1.0, 0, tp, 0.0))?, want, "top_p {tp}, whole vocabulary");
    }
    for (k, want) in [(1usize, set(1)), (2, set(2)), (4, set(4)), (K_MAX, set(4)), (K_MAX + 1, set(4)), (usize::MAX >> 1, set(4))] {
        assert_eq!(support(params(1.0, k, 1.0, 0.0))?, want, "top_k {k}");
    }
    for (m, n) in [(1.0, 1), (0.6, 1), (0.4, 2), (0.2, 4)] {
        assert_eq!(support(params(1.0, 64, 1.0, m))?, set(n), "min_p {m}");
    }
    assert!(!device_ok(Some(&params(1.0, K_MAX + 1, 1.0, 0.0))));
    assert!(!device_ok(Some(&params(1.0, 0, 0.9, 0.0))));
    assert!(device_ok(Some(&params(0.0, 0, 0.9, 0.0))));
    for bad in [params(f32::NAN, 0, 1.0, 0.0), params(-1.0, 0, 1.0, 0.0), params(1.0, 0, f32::NAN, 0.0)] {
        assert!(r.smp.set(&r.s, Some(&bad), 0).is_err(), "{bad:?}");
    }
    // NaN logits are an error, not a token.
    r.set_row(0, &vec![f32::NAN; VOCAB])?;
    r.smp.set(&r.s, None, 0)?;
    assert!(r.draw(1, 0, 0).is_err());
    Ok(())
}

/// Distribution at the real vocabulary size, tail mass included (fixed sample size, pooled bins, `gate`).
#[test]
fn distributions() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut r = Rig::new(s)?;
    let mut tests = Vec::new();
    const N: usize = 64_000;
    for (c, sp) in [params(1.0, 0, 1.0, 0.0), params(1.0, 64, 0.95, 0.0), params(0.8, 64, 1.0, 0.02)].iter().enumerate() {
        // 64 head tokens and a flat tail with ~ a third of the mass at T = 1.
        let mut rnd = lcg(11 + c as u32);
        let mut l = vec![-4.0f32; VOCAB];
        for h in 0..64 {
            l[(h * 3877 + 11) % VOCAB] = 2.0 + 2.0 * rnd();
        }
        for j in 0..ROWS_MAX {
            r.set_row(j, &l)?;
        }
        r.smp.set(&r.s, Some(sp), 1000 + c as u64)?;
        let cand = filtered(&l, r.smp.params());
        let z: f64 = cand.iter().map(|x| (x.1 as f64).exp()).sum();
        // Head tokens one bin each, tail tokens in 32 ranges of ids.
        let bin = |t: usize| if l[t] > -4.0 { 32 + t } else { t * 32 / VOCAB };
        let mut probs = std::collections::BTreeMap::<usize, f64>::new();
        for &(t, d) in &cand {
            *probs.entry(bin(t as usize)).or_default() += (d as f64).exp() / z;
        }
        let mut counts = std::collections::BTreeMap::<usize, u64>::new();
        for i in 0..N / ROWS_MAX {
            for t in r.draw(ROWS_MAX, i * ROWS_MAX, 0)? {
                *counts.entry(bin(t as usize)).or_default() += 1;
            }
        }
        assert!(counts.keys().all(|k| probs.contains_key(k)), "{sp:?}: a filtered token was drawn");
        let t = gate::one_sample(&format!("{sp:?}"), &counts, &probs, N as u64);
        println!("{t}");
        tests.push(t);
    }
    gate::verdict(&tests, gate::ALPHA)
}

#[test]
fn cost() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut r = Rig::new(s)?;
    for j in 0..ROWS_MAX {
        r.set_row(j, &row(j as u32, 200))?;
    }
    for (name, sp) in [("greedy", None), ("top-k 64, top-p 0.95", Some(params(1.0, 64, 0.95, 0.0))), ("T = 1", Some(params(1.0, 0, 1.0, 0.0)))] {
        r.smp.set(&r.s, sp.as_ref(), 1)?;
        for rows in [1, 8, 16] {
            r.draw(rows, 0, 0)?;
            let ctx = ExecutionContext::new(r.s.clone());
            let t0 = std::time::Instant::now();
            for _ in 0..200 {
                r.smp.launch(&ctx, &r.logits, rows, &r.step.dev, 0, false)?;
            }
            r.s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            println!("{name}, {rows} rows: {:.1} us", t0.elapsed().as_secs_f64() * 1e6 / 200.0);
        }
    }
    Ok(())
}
