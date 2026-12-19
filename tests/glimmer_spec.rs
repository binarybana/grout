//! `glimmer::spec` on a toy target (no GPU): the loop against an independent plain decoder for every way a block can
//! end, and the statistical gate, which must pass the real acceptance rule and reject broken ones. The checks on real
//! weights are in `glimmer_spec_model.rs`.

use anyhow::{Result, bail, ensure};
use grout::glimmer::sample::{gumbel_host, noise_bits};
use grout::glimmer::spec::*;
use std::collections::{BTreeMap, HashMap};

const V: u32 = 6;

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// The toy model: logits after `ctx` depend on its last three tokens.
fn logits(ctx: &[u32]) -> [f32; V as usize] {
    let h = ctx[ctx.len().saturating_sub(3)..].iter().fold(17u64, |h, &t| mix(h.wrapping_mul(31).wrapping_add(t as u64 + 1)));
    std::array::from_fn(|i| (mix(h ^ (i as u64 + 1) << 20) % 1000) as f32 * 2.5e-3)
}

/// Draws the token at context position `pos`.
fn draw(l: &[f32], seed: u64, pos: usize) -> u32 {
    (0..V).max_by(|&a, &b| {
        let s = |t: u32| l[t as usize] + gumbel_host(noise_bits(seed, pos, t));
        s(a).total_cmp(&s(b))
    }).unwrap()
}

fn argmax(l: &[f32]) -> u32 {
    (0..V).max_by(|&a, &b| l[a as usize].total_cmp(&l[b as usize])).unwrap()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Rule {
    Right,
    /// Accepts a draft the target finds likely enough, whatever it drew.
    Likely,
    /// Draws again (other noise) after a mismatch.
    Redraw,
    /// Emits the target's best token after a mismatch.
    BestAfterMismatch,
    /// One noise for the whole block.
    SharedNoise,
}

struct Toy {
    kv: Vec<u32>,
    open: Vec<u32>,
    max_seq: usize,
    seed: u64,
    rule: Rule,
    fail_at: Option<usize>,
    verified: usize,
}

impl Toy {
    fn new(prompt: &[u32], max_seq: usize, seed: u64) -> Self {
        Self { kv: prompt.to_vec(), open: Vec::new(), max_seq, seed, rule: Rule::Right, fail_at: None, verified: 0 }
    }
}

impl Target for Toy {
    type Ctx = Vec<u32>;

    fn ctx(&self) -> &Vec<u32> {
        &self.kv
    }

    fn len(&self) -> usize {
        self.kv.len()
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn verify(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        ensure!(self.open.is_empty(), "a block is open");
        ensure!((1..=ROWS_MAX).contains(&ids.len()) && self.kv.len() + ids.len() <= self.max_seq, "block of {} at {}", ids.len(), self.kv.len());
        ensure!(ids.iter().all(|&t| t < V), "bad id");
        self.verified += 1;
        if self.fail_at == Some(self.verified) {
            bail!("injected failure");
        }
        let pos0 = self.kv.len();
        let mut ctx = self.kv.clone();
        let mut ys = Vec::new();
        for (i, &t) in ids.iter().enumerate() {
            ctx.push(t);
            let l = logits(&ctx);
            let y = draw(&l, self.seed, if self.rule == Rule::SharedNoise { pos0 + 1 } else { pos0 + i + 1 });
            let d = ids.get(i + 1).copied();
            let z: f32 = l.iter().map(|x| x.exp()).sum();
            ys.push(match (self.rule, d) {
                (Rule::Likely, Some(d)) if l[d as usize].exp() / z >= 0.3 => d,
                (Rule::Redraw, Some(d)) if d != y => draw(&l, self.seed ^ 0xabcdef, pos0 + i + 1),
                (Rule::BestAfterMismatch, Some(d)) if d != y => argmax(&l),
                _ => y,
            });
        }
        self.open = ids.to_vec();
        Ok(ys)
    }

    fn commit(&mut self, n: usize) -> Result<()> {
        ensure!(n <= self.open.len(), "commit of {n}");
        let open = std::mem::take(&mut self.open);
        self.kv.extend(&open[..n]);
        Ok(())
    }
}

/// Plain decoding, written out on its own: what the loop has to reproduce. `cancel`: the callback's n-th token says no.
fn plain(prompt: &[u32], max_seq: usize, seed: u64, max_new: usize, stop: &[u32], cancel: usize) -> (Vec<u32>, End, Vec<u32>) {
    let (mut kv, mut out) = (prompt.to_vec(), Vec::new());
    loop {
        let y = draw(&logits(&kv), seed, kv.len());
        out.push(y);
        let end = if stop.contains(&y) {
            Some(End::Stop)
        } else if out.len() == cancel {
            Some(End::Cancelled)
        } else if out.len() == max_new {
            Some(End::MaxNew)
        } else if kv.len() == max_seq {
            Some(End::ContextFull)
        } else {
            None
        };
        if let Some(e) = end {
            return (out, e, kv);
        }
        kv.push(y);
    }
}

/// Wraps a drafter and checks the calls it gets: every committed row reported once, and `draft` or `idle` between any
/// two blocks.
struct Checked<'a> {
    inner: &'a mut dyn Drafter<Vec<u32>>,
    seen: usize,
    pending: bool,
}

impl Drafter<Vec<u32>> for Checked<'_> {
    fn draft(&mut self, ctx: &Vec<u32>, hist: &[u32], max: usize) -> Result<Draft> {
        ensure!(max >= 1 && self.seen == ctx.len(), "drafting with {} of {} rows", self.seen, ctx.len());
        ensure!(hist.len() == ctx.len() + 1 && hist[..ctx.len()] == ctx[..], "history and cache differ");
        self.pending = false;
        self.inner.draft(ctx, hist, max)
    }

    fn committed(&mut self, ctx: &Vec<u32>, n: usize) -> Result<()> {
        ensure!(!self.pending, "the taps of the previous block were never offered");
        self.seen += n;
        ensure!(self.seen == ctx.len(), "{} rows reported, {} committed", self.seen, ctx.len());
        self.pending = true;
        Ok(())
    }

    fn idle(&mut self, _: &Vec<u32>) -> Result<()> {
        self.pending = false;
        Ok(())
    }
}

#[test]
fn every_ending_matches_plain_decoding() -> Result<()> {
    let prompt = [1u32, 4, 2, 2, 5];
    let modes: Vec<Mode> = [Mode::Plain, Mode::Adaptive].into_iter().chain((1..=DRAFTS_MAX).map(Mode::Fixed)).collect();
    let (mut cases, mut ends) = (0, HashMap::new());
    let mut cut_inside = 0;
    for seed in 0..40u64 {
        // (max_seq, max_new, stop, cancel)
        for (max_seq, max_new, stop, cancel) in [
            (400, 60, vec![], 0),
            (400, 1 + seed as usize, vec![], 0),
            (400, 80, vec![3u32], 0),
            (400, 80, vec![0, 5], 0),
            (400, 80, vec![], 1 + seed as usize),
            (5 + seed as usize, 80, vec![], 0),
        ] {
            let (want, end, kv) = plain(&prompt, max_seq, seed, max_new, &stop, cancel);
            // The text had it gone on, for the replay drafter: drafts run past the end.
            let full = [&prompt[..], &plain(&prompt, 1000, seed, 120, &[], 0).0].concat();
            for (m, &mode) in modes.iter().enumerate() {
                for which in 0..4 {
                    let wrong = move |p: usize| which == 1 && mix(p as u64 ^ seed << 8 ^ (m as u64) << 32) % 4 == 0;
                    let mut replay = ReplayDrafter { text: full.clone(), wrong, vocab: V };
                    let mut random = RandomDrafter { vocab: V + 1, state: seed };
                    let mut ngram = NgramDrafter::default();
                    let inner: &mut dyn Drafter<Vec<u32>> = match which {
                        0 | 1 => &mut replay,
                        2 => &mut random,
                        _ => &mut ngram,
                    };
                    let mut dr = Checked { inner, seen: prompt.len(), pending: false };
                    let mut t = Toy::new(&prompt, max_seq, seed);
                    let mut policy = Policy::new(mode, seed % 2 == 0);
                    let first = draw(&logits(&t.kv), seed, t.kv.len());
                    let (mut hist, mut got) = (prompt.to_vec(), Vec::new());
                    let lim = Limits { max_new, stop: &stop, vocab: V as usize };
                    let o = run(&mut t, &mut dr, &mut policy, &mut hist, first, lim, &mut |y| {
                        got.push(y);
                        got.len() != cancel
                    })?;
                    let what = format!("seed {seed}, {mode:?}, drafter {which}, max_seq {max_seq}, max_new {max_new}, stop {stop:?}, cancel {cancel}");
                    assert_eq!(o.tokens, want, "{what}");
                    assert_eq!(o.end, end, "{what}");
                    assert_eq!(t.kv, kv, "cache: {what}");
                    assert!(t.open.is_empty());
                    assert_eq!(hist, [&prompt[..], &want].concat(), "{what}");
                    // A stop token is not passed on as text, everything else is.
                    let shown = want.len() - usize::from(end == End::Stop);
                    assert_eq!(got, want[..shown], "{what}");
                    assert_eq!(o.stats.tokens, want.len() - 1, "{what}");
                    if which == 0 && matches!(mode, Mode::Fixed(_)) {
                        cut_inside += usize::from(o.stats.tokens < o.stats.total_rounds() + o.stats.accepted.iter().enumerate().map(|(k, n)| k * n).sum::<usize>());
                    }
                    *ends.entry(format!("{end:?}")).or_insert(0) += 1;
                    cases += 1;
                }
            }
        }
    }
    println!("{cases} runs: {ends:?}; {cut_inside} ended before the last accepted row");
    assert!(ends.len() == 4 && cut_inside > 100);
    Ok(())
}

#[test]
fn perfect_drafts_fill_blocks_and_errors_surface() -> Result<()> {
    let prompt = [1u32, 2, 3];
    let text = [&prompt[..], &plain(&prompt, 1000, 5, 200, &[], 0).0].concat();
    let go = |t: &mut Toy| {
        let mut dr = ReplayDrafter { text: text.clone(), wrong: |_| false, vocab: V };
        let first = draw(&logits(&t.kv), 5, t.kv.len());
        let lim = Limits { max_new: 161, stop: &[], vocab: V as usize };
        run(t, &mut dr, &mut Policy::new(Mode::Fixed(DRAFTS_MAX), true), &mut prompt.to_vec(), first, lim, &mut |_| true)
    };
    let o = go(&mut Toy::new(&prompt, 1000, 5))?;
    assert_eq!((o.stats.total_rounds(), o.stats.tokens), (10, 160), "{}", o.stats.line());
    let mut t = Toy { fail_at: Some(4), ..Toy::new(&prompt, 1000, 5) };
    assert!(go(&mut t).is_err());
    // The cache is what the finished rounds left, and can go on.
    assert_eq!(t.kv, text[..prompt.len() + 3 * ROWS_MAX]);
    assert!(t.open.is_empty() && t.verify(&[1]).is_ok());
    Ok(())
}

const DRAWS: u64 = 30_000;
const LEN: usize = 4;

/// Output of `DRAWS` seeds, `LEN` tokens each, against the exact distribution.
fn gate_tests(rule: Rule) -> Result<Vec<gate::Test>> {
    let mut tests = Vec::new();
    for (i, prompt) in [[1u32, 4, 2], [0, 0, 3], [5, 1, 1]].iter().enumerate() {
        // Exact joint distribution by enumeration.
        let mut probs = BTreeMap::from([(Vec::new(), 1f64)]);
        for _ in 0..LEN {
            probs = probs
                .into_iter()
                .flat_map(|(s, p)| {
                    let l = logits(&[&prompt[..], &s].concat());
                    let z: f64 = l.iter().map(|&x| (x as f64).exp()).sum();
                    (0..V).map(move |t| ([&s[..], &[t]].concat(), p * (l[t as usize] as f64).exp() / z))
                })
                .collect();
        }
        let mut counts = BTreeMap::new();
        for k in 0..DRAWS {
            let seed = mix(k + 1 + i as u64 * DRAWS);
            let mut t = Toy { rule, ..Toy::new(prompt, 100, seed) };
            let first = draw(&logits(&t.kv), seed, t.kv.len());
            let lim = Limits { max_new: LEN, stop: &[], vocab: V as usize };
            let o = run(&mut t, &mut Best, &mut Policy::new(Mode::Fixed(3), true), &mut prompt.to_vec(), first, lim, &mut |_| true)?;
            *counts.entry(o.tokens).or_insert(0u64) += 1;
        }
        tests.push(gate::one_sample(&format!("prompt {i}, joint"), &counts, &probs, DRAWS));
        for j in 0..LEN {
            let (mut c, mut p) = (BTreeMap::new(), BTreeMap::new());
            counts.iter().for_each(|(s, n)| *c.entry(s[j]).or_insert(0) += n);
            probs.iter().for_each(|(s, q)| *p.entry(s[j]).or_insert(0.0) += q);
            tests.push(gate::one_sample(&format!("prompt {i}, token {j}"), &c, &p, DRAWS));
        }
    }
    Ok(tests)
}

/// Drafts the toy model's best token or, depending on the context, its second best: a deterministic drafter that is
/// often wrong.
struct Best;

impl Drafter<Vec<u32>> for Best {
    fn draft(&mut self, _: &Vec<u32>, hist: &[u32], max: usize) -> Result<Draft> {
        let mut h = hist.to_vec();
        for _ in 0..max {
            let mut l = logits(&h);
            if h.iter().sum::<u32>() % 2 == 1 {
                l[argmax(&l) as usize] = f32::MIN;
            }
            h.push(argmax(&l));
        }
        Ok(Draft { tokens: h.split_off(hist.len()), conf: Vec::new() })
    }
}

/// The gate passes the real rule and fails each broken one.
#[test]
fn statistical_gate_catches_wrong_rules() -> Result<()> {
    let right = gate_tests(Rule::Right)?;
    right.iter().for_each(|t| println!("{t}"));
    gate::verdict(&right, gate::ALPHA)?;
    for rule in [Rule::Likely, Rule::Redraw, Rule::BestAfterMismatch, Rule::SharedNoise] {
        let t = gate_tests(rule)?;
        let bad = gate::rejected(&t, gate::ALPHA);
        println!("{rule:?}: {} of {} tests rejected, worst {}", bad.len(), t.len(), bad.first().map_or("-".into(), |b| b.to_string()));
        assert!(gate::verdict(&t, gate::ALPHA).is_err(), "{rule:?} passed the gate");
    }
    Ok(())
}
