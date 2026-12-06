//! Device next-token selection (`qwen4::sample`, PLAN_NEXT §N.1.2) on
//! synthetic full-vocabulary logits (no model needed):
//! - argmax == host argmax (ties to the lowest id), with and without the
//!   presence penalty;
//! - T = 1 full-vocabulary Gumbel-max sampling: histogram vs the exact
//!   softmax (chi-square over the head tokens + tail buckets; the Inkling
//!   u == 1.0 bug put ~1.2% of samples on uniformly random tokens);
//! - top-k 20 / top-p 0.95 / min-p at T = 0.7: histogram vs the host
//!   sampler's filtered distribution (same filters, `inkling::engine::pick`).

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, memcpy_htod_async};
use cutile::tensor::Tensor;
use grout::inkling::engine::SamplingParams;
use grout::qwen4::config::VOCAB;
use grout::qwen4::sample::{Sampler, VOCAB_PAD, set_sampling_words};
use grout::qwen4::{StepBuf, dptr};
use std::sync::Arc;

fn gpu() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            eprintln!("skipping: no CUDA device");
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

struct Rig {
    s: Arc<Stream>,
    smp: Sampler,
    step: StepBuf,
    logits: Arc<Tensor<f32>>,
    ids: Arc<Tensor<i32>>,
}

impl Rig {
    fn new(s: Arc<Stream>) -> Result<Self> {
        let smp = Sampler::new(&s)?;
        let step = StepBuf::temp(&s, 0, 1)?;
        let logits = Arc::new(api::zeros::<f32>(&[VOCAB_PAD]).sync_on(&s)?);
        let ids = Arc::new(api::zeros::<i32>(&[16]).sync_on(&s)?);
        Ok(Self { s, smp, step, logits, ids })
    }

    fn set_logits(&self, l: &[f32]) -> Result<()> {
        assert_eq!(l.len(), VOCAB);
        unsafe { memcpy_htod_async(dptr(&self.logits), l.as_ptr(), VOCAB, &self.s) }.map_err(|e| anyhow!("{e:?}"))?;
        self.s.synchronize().map_err(|e| anyhow!("{e:?}"))
    }

    fn configure(&mut self, sp: Option<&SamplingParams>, seed: u64, presence: f32) {
        set_sampling_words(&mut self.step.host, sp, seed, presence);
    }

    /// One selection at position `pos`.
    fn pick(&mut self, pos: usize) -> Result<u32> {
        self.step.set_chunk(&self.s, pos - 1, 1)?;
        let ctx = ExecutionContext::new(self.s.clone());
        self.smp.launch(&ctx, &self.logits, &self.step.dev, &self.ids)?;
        self.s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        drop(ctx);
        Ok(self.smp.token())
    }
}

fn host_argmax(l: &[f32]) -> u32 {
    let mut b = 0;
    for (i, &x) in l.iter().enumerate() {
        if x > l[b] {
            b = i;
        }
    }
    b as u32
}

#[test]
fn argmax_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut r = Rig::new(s)?;
    r.configure(None, 0, 0.0);
    let mut rnd = lcg(7);
    for case in 0..12 {
        let mut l: Vec<f32> = (0..VOCAB).map(|_| rnd() * 20.0 - 10.0).collect();
        // Exact ties at the maximum, incl. across sample blocks.
        if case % 3 == 1 {
            let m = l.iter().cloned().fold(f32::MIN, f32::max) + 1.0;
            for &i in &[5000usize, 3, 200_000, 1023, 1024] {
                l[i] = m;
            }
        }
        if case % 3 == 2 {
            l[VOCAB - 1] = 50.0;
        }
        r.set_logits(&l)?;
        let got = r.pick(100 + case)?;
        assert_eq!(got, host_argmax(&l), "case {case}");
    }
    // Presence penalty: penalized tokens lose their lead.
    let mut l: Vec<f32> = (0..VOCAB).map(|_| rnd() * 4.0).collect();
    l[42] = 10.0;
    l[77_777] = 9.5;
    l[1000] = 9.0;
    r.set_logits(&l)?;
    r.smp.clear_presence(&r.s)?;
    r.configure(None, 0, 1.0);
    let a = r.pick(10)?;
    assert_eq!(a, 42);
    // The pick set token 42's presence byte; next pick sees 9.0 vs 9.5.
    let b = r.pick(11)?;
    assert_eq!(b, 77_777);
    let c = r.pick(12)?;
    // 42: 10-1 = 9.0, 77777: 9.5-1 = 8.5, 1000: 9.0 -> tie 9.0 at ids 42 / 1000: lowest id.
    assert_eq!(c, 42);
    let mut pl = l.clone();
    pl[42] -= 1.0;
    pl[77_777] -= 1.0;
    assert_eq!(c, host_argmax(&pl));
    Ok(())
}

/// Chi-square of `counts` vs `probs` (bucketed: buckets with expected < 5
/// merged into one), returns (statistic, dof).
fn chi2(counts: &[u64], probs: &[f64], n: u64) -> (f64, usize) {
    let (mut stat, mut dof) = (0.0, 0usize);
    let (mut rest_c, mut rest_e) = (0.0, 0.0);
    for (c, p) in counts.iter().zip(probs) {
        let e = p * n as f64;
        if e >= 5.0 {
            stat += (*c as f64 - e).powi(2) / e;
            dof += 1;
        } else {
            rest_c += *c as f64;
            rest_e += e;
        }
    }
    if rest_e > 0.0 {
        stat += (rest_c - rest_e).powi(2) / rest_e.max(1e-9);
        dof += 1;
    }
    (stat, dof - 1)
}

fn draw(r: &mut Rig, n: usize, l: &[f32]) -> Result<Vec<u64>> {
    r.set_logits(l)?;
    let mut counts = vec![0u64; VOCAB];
    for i in 0..n {
        counts[r.pick(1 + i)? as usize] += 1;
    }
    Ok(counts)
}

#[test]
fn full_vocab_t1_matches_softmax() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut r = Rig::new(s)?;
    let sp = SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: Some(1) };
    r.configure(Some(&sp), 0x1234_5678_9abc_def0, 0.0);
    // 64 head tokens spread over the vocabulary plus a flat tail holding
    // ~35% of the mass, so stray picks show up in the tail buckets.
    let mut rnd = lcg(11);
    let mut l = vec![-4.0f32; VOCAB];
    for h in 0..64 {
        l[(h * 3877 + 11) % VOCAB] = 2.0 + 2.0 * rnd();
    }
    let n = 60_000;
    let counts = draw(&mut r, n, &l)?;
    let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let z: f64 = l.iter().map(|&x| (x as f64 - m).exp()).sum();
    let probs: Vec<f64> = l.iter().map(|&x| (x as f64 - m).exp() / z).collect();
    // Head tokens one bucket each; the tail in 32 id-range buckets.
    let mut bc = Vec::new();
    let mut bp = Vec::new();
    let mut tail_c = vec![0u64; 32];
    let mut tail_p = vec![0f64; 32];
    for i in 0..VOCAB {
        if l[i] > -4.0 {
            bc.push(counts[i]);
            bp.push(probs[i]);
        } else {
            tail_c[i * 32 / VOCAB] += counts[i];
            tail_p[i * 32 / VOCAB] += probs[i];
        }
    }
    bc.extend(&tail_c);
    bp.extend(&tail_p);
    let (stat, dof) = chi2(&bc, &bp, n as u64);
    let tail: f64 = tail_c.iter().sum::<u64>() as f64 / n as f64;
    let tail_exp: f64 = tail_p.iter().sum();
    println!("full vocab T=1: chi2 {stat:.1} / dof {dof}; tail freq {tail:.4} vs {tail_exp:.4}");
    // dof + 6 sigma.
    assert!(stat < dof as f64 + 6.0 * (2.0 * dof as f64).sqrt(), "chi2 {stat} dof {dof}");
    Ok(())
}

/// The host sampler's distribution (same filters as `pick`).
fn filtered(l: &[f32], sp: &SamplingParams) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..l.len()).collect();
    idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
    idx.truncate(sp.top_k);
    let m = l[idx[0]] as f64;
    let e: Vec<f64> = idx.iter().map(|&i| ((l[i] as f64 - m) / sp.temperature as f64).exp()).collect();
    let tot: f64 = e.iter().sum();
    let p: Vec<f64> = e.iter().map(|x| x / tot).collect();
    let mut keep = p.len();
    let mut acc = 0.0;
    for (i, q) in p.iter().enumerate() {
        acc += q;
        if acc >= sp.top_p as f64 {
            keep = i + 1;
            break;
        }
    }
    keep = keep.min(p.iter().take_while(|&&q| q >= sp.min_p as f64 * p[0]).count().max(1));
    let s: f64 = p[..keep].iter().sum();
    let mut out = vec![0.0; l.len()];
    for k in 0..keep {
        out[idx[k]] = p[k] / s;
    }
    out
}

#[test]
fn topk_topp_minp_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut r = Rig::new(s)?;
    let mut rnd = lcg(5);
    for (case, sp) in [
        SamplingParams { temperature: 0.7, top_k: 20, top_p: 0.95, min_p: 0.0, seed: None },
        SamplingParams { temperature: 1.0, top_k: 20, top_p: 0.8, min_p: 0.05, seed: None },
        SamplingParams { temperature: 1.3, top_k: 32, top_p: 1.0, min_p: 0.0, seed: None },
    ]
    .iter()
    .enumerate()
    {
        r.configure(Some(sp), 99 + case as u64, 0.0);
        let mut l: Vec<f32> = (0..VOCAB).map(|_| rnd() * 6.0 - 3.0).collect();
        // 40 near-top tokens spread over blocks (several per block).
        for h in 0..40 {
            l[(h * 1013 + 7 * case) % VOCAB] = 4.0 + 1.5 * rnd();
        }
        let n = 40_000;
        let counts = draw(&mut r, n, &l)?;
        let p = filtered(&l, sp);
        let outside: u64 = counts.iter().zip(&p).filter(|(_, q)| **q == 0.0).map(|(c, _)| *c).sum();
        let (stat, dof) = chi2(&counts, &p, n as u64);
        println!("{sp:?}: chi2 {stat:.1} / dof {dof}, picks outside the filtered set {outside}");
        assert_eq!(outside, 0, "picked a filtered-out token");
        assert!(stat < dof as f64 + 6.0 * (2.0 * dof as f64).sqrt(), "chi2 {stat} dof {dof}");
    }
    Ok(())
}
