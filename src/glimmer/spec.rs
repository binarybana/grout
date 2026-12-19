//! Speculative decoding: draft, verify in one target block, accept, commit only the accepted rows. Owner: SPEC.
//!
//! # Round
//! The cache holds `P` tokens; the last emitted token (the anchor) is not in it yet. A [`Drafter`] proposes
//! `d_1..d_k`; the target runs the block `[anchor, d_1..d_k]` at positions `P..=P + k` without committing and selects a
//! token `y_i` after every row, with the selection plain decoding would make there (greedy, or a draw whose noise is
//! indexed by seed and position: `sample.rs`). With `n` the number of leading `i` with `y_i == d_{i+1}`, the round emits
//! `y_0..=y_n` and commits rows `0..=n`; `y_n` is the next anchor. The other rows stay uncommitted in the KV staging
//! rows and leave no trace.
//!
//! # Why this samples the target's distribution
//! A draft is a point mass (the drafter is deterministic given the context), so "draw `y ~ p`, accept the draft iff
//! `y == d`, else emit `y`" is exact rejection sampling. The noise is the one plain decoding uses, so the text is the
//! plain text of the same seed too, as long as a row's logits do not depend on the block it is computed in.
//!
//! # Ends inside a block
//! A stop token, a cancelled callback, `max_new` or a full context may end the output at `y_i` with `i < n`: then rows
//! `0..=i` are committed. The cache always holds the prompt and every emitted token but the last, as after plain
//! decoding. Blocks are never longer than the tokens still wanted or the room left in the context.
//!
//! # Block length
//! [`Policy`] decides per round whether to draft and how many drafts to verify. Anything it does changes speed only.

use super::dflash;
use super::engine::{BlockKind, BlockOpts, EmbedOverride, Engine};
use super::sample::Sampler;
use crate::inkling::engine::SamplingParams;
use anyhow::{Context as _, Result, ensure};
use std::time::Instant;

/// Most rows in a verify block (15 drafts).
pub const ROWS_MAX: usize = super::sample::ROWS_MAX;
/// Most drafts in a round.
pub const DRAFTS_MAX: usize = ROWS_MAX - 1;

/// The model being sampled, as the loop sees it.
pub trait Target {
    /// What drafters may look at (hidden-state taps of the last block).
    type Ctx: ?Sized;
    fn ctx(&self) -> &Self::Ctx;
    /// Committed tokens.
    fn len(&self) -> usize;
    fn max_seq(&self) -> usize;
    /// Opens a block of `ids` after the committed tokens and returns the selection after every row. Must leave no block
    /// open when it fails.
    fn verify(&mut self, ids: &[u32]) -> Result<Vec<u32>>;
    /// Closes the block, keeping its first `n` rows.
    fn commit(&mut self, n: usize) -> Result<()>;
    /// Seconds of the last `verify`: (forward, selection).
    fn times(&self) -> (f64, f64) {
        (0.0, 0.0)
    }
}

#[derive(Debug, Clone, Default)]
pub struct Draft {
    pub tokens: Vec<u32>,
    /// Estimated probability that each token is right given the ones before it; empty when the drafter has none.
    pub conf: Vec<f32>,
}

/// Proposes tokens. `C` is the target's [`Target::Ctx`].
pub trait Drafter<C: ?Sized> {
    /// Up to `max >= 1` tokens to follow `hist` (prompt and output so far, the anchor last).
    fn draft(&mut self, ctx: &C, hist: &[u32], max: usize) -> Result<Draft>;

    /// Rows `0..n` of the target's last block were just committed. Their taps stay valid until the next block: a drafter
    /// may keep a note and read them in the following [`Self::draft`] or [`Self::idle`], one of which always comes first.
    fn committed(&mut self, _ctx: &C, _n: usize) -> Result<()> {
        Ok(())
    }

    /// The next block runs without asking for a draft, or the request is over.
    fn idle(&mut self, _ctx: &C) -> Result<()> {
        Ok(())
    }

    /// A prefill chunk of `n` rows was committed and `rest` prompt tokens are still to come.
    fn prefilled(&mut self, ctx: &C, n: usize, _rest: usize) -> Result<()> {
        self.committed(ctx, n)?;
        self.idle(ctx)
    }
}

/// How many leading drafts the target's selections confirm.
pub fn accepted(drafts: &[u32], selected: &[u32]) -> usize {
    drafts.iter().zip(selected).take_while(|(d, y)| d == y).count()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    Stop,
    Cancelled,
    MaxNew,
    ContextFull,
}

#[derive(Debug, Clone)]
pub struct Output {
    pub tokens: Vec<u32>,
    pub end: End,
    /// Rows kept of the last round's block, if there was a round: the last of them is the context's last token.
    pub last_rows: Option<usize>,
    pub stats: SpecStats,
}

/// When to stop.
#[derive(Debug, Clone, Copy)]
pub struct Limits<'a> {
    pub max_new: usize,
    pub stop: &'a [u32],
    /// Ids at or above this are never fed to the target (a drafter's mistakes).
    pub vocab: usize,
}

/// Decodes after a prefill. `hist` is the context including the prompt, all of it committed in `target`, and `first`
/// the token selected after its last row. Every emitted token, a stop token too, is appended to `hist` and passed to
/// `on_token`, which returns false to cancel (the token it was given still counts as emitted). Afterwards `hist` is one
/// token longer than the cache: the last one was not fed.
pub fn run<T: Target, D: Drafter<T::Ctx> + ?Sized>(
    target: &mut T,
    drafter: &mut D,
    policy: &mut Policy,
    hist: &mut Vec<u32>,
    first: u32,
    lim: Limits,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<Output> {
    let mut st = SpecStats::default();
    let (mut tokens, mut last_rows) = (Vec::new(), None);
    ensure!(lim.max_new > 0, "max_new = 0");
    ensure!(hist.len() == target.len(), "{} context tokens, {} in the cache", hist.len(), target.len());
    policy.new_request();
    let t_run = Instant::now();
    // Emits one token; the reason to stop after it, if any.
    let mut emit = |y: u32, tokens: &mut Vec<u32>, hist: &mut Vec<u32>| -> Option<End> {
        tokens.push(y);
        hist.push(y);
        let go = on_token(y);
        if lim.stop.contains(&y) {
            Some(End::Stop)
        } else if !go {
            Some(End::Cancelled)
        } else if tokens.len() == lim.max_new {
            Some(End::MaxNew)
        } else {
            None
        }
    };
    let mut end = emit(first, &mut tokens, hist);
    while end.is_none() {
        let pos = target.len();
        let room = (lim.max_new - tokens.len()).min(target.max_seq() - pos).min(ROWS_MAX);
        if room == 0 {
            end = Some(End::ContextFull);
            break;
        }
        let t0 = Instant::now();
        let want = policy.next(room - 1);
        let mut draft = Draft::default();
        if want > 0 {
            draft = drafter.draft(target.ctx(), hist, want)?;
            draft.tokens.truncate(want);
            // Nothing after a stop token can be emitted.
            let good = draft.tokens.iter().take_while(|&&d| (d as usize) < lim.vocab).count();
            let stop = draft.tokens[..good].iter().position(|d| lim.stop.contains(d)).map_or(good, |i| i + 1);
            draft.tokens.truncate(stop);
        } else {
            drafter.idle(target.ctx())?;
        }
        let made = draft.tokens.len();
        let kept = policy.keep(&draft);
        let t1 = Instant::now();
        let mut ids = vec![hist[hist.len() - 1]];
        ids.extend_from_slice(&draft.tokens[..kept]);
        let ys = target.verify(&ids)?;
        let t2 = Instant::now();
        let n = accepted(&ids[1..], &ys);
        let mut rows = 0;
        for &y in &ys[..=n] {
            rows += 1;
            end = emit(y, &mut tokens, hist);
            if end.is_some() {
                break;
            }
        }
        let t3 = Instant::now();
        target.commit(rows)?;
        last_rows = Some(rows);
        drafter.committed(target.ctx(), rows)?;
        let t4 = Instant::now();
        let (draft_s, verify_s, commit_s) = ((t1 - t0).as_secs_f64(), (t2 - t1).as_secs_f64(), (t4 - t3).as_secs_f64());
        policy.observe(want > 0, kept, n, draft_s, verify_s + commit_s);
        st.round(want > 0, made, kept, n, rows);
        st.draft_s += draft_s;
        st.sample_s += target.times().1;
        st.verify_s += verify_s - target.times().1;
        st.commit_s += commit_s;
    }
    // The last block's rows too: the next request may continue this context.
    drafter.idle(target.ctx())?;
    st.total_s = t_run.elapsed().as_secs_f64();
    Ok(Output { tokens, end: end.unwrap_or(End::ContextFull), last_rows, stats: st })
}

/// The text engine with a sampler whose parameters are set.
pub struct EngineTarget<'a> {
    pub engine: &'a mut Engine,
    pub sampler: &'a Sampler,
    /// Layers whose output residual the drafter reads.
    pub taps: &'a [usize],
    times: (f64, f64),
}

impl<'a> EngineTarget<'a> {
    pub fn new(engine: &'a mut Engine, sampler: &'a Sampler, taps: &'a [usize]) -> Self {
        Self { engine, sampler, taps, times: (0.0, 0.0) }
    }

    /// Selections after rows `r0..r0 + n` of the last block, which starts at `pos0`.
    pub fn select(&self, pos0: usize, r0: usize, n: usize) -> Result<Vec<u32>> {
        self.sampler.select(self.engine.stream(), self.engine.logits(r0, n)?, n, pos0 + r0)
    }
}

impl Target for EngineTarget<'_> {
    type Ctx = Engine;

    fn ctx(&self) -> &Engine {
        self.engine
    }

    fn len(&self) -> usize {
        self.engine.len()
    }

    fn max_seq(&self) -> usize {
        self.engine.max_seq()
    }

    fn verify(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        let t0 = Instant::now();
        let pos0 = self.engine.forward_block(ids, BlockKind::Step, &mut BlockOpts { taps: self.taps, ..Default::default() })?;
        let t1 = Instant::now();
        let r = self.select(pos0, 0, ids.len());
        if r.is_err() {
            self.engine.rollback()?;
        }
        self.times = ((t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64());
        r
    }

    fn commit(&mut self, n: usize) -> Result<()> {
        self.engine.commit(n)
    }

    fn times(&self) -> (f64, f64) {
        self.times
    }
}

/// One generation request on top of the engine's committed context.
pub struct Request<'a> {
    /// Tokens already in the cache (a resumed prefix), for drafters that look at the text.
    pub cached: &'a [u32],
    /// Tokens to prefill.
    pub prompt: &'a [u32],
    pub sampling: Option<&'a SamplingParams>,
    /// Noise key (`sampling.seed`, or a random one).
    pub seed: u64,
    pub max_new: usize,
    pub stop: &'a [u32],
    pub taps: &'a [usize],
}

/// Feeds `ids` on top of the engine's context, with the drafter's context following; `rest` tokens of the prompt come in
/// later calls. `short`: as step blocks instead of prefill chunks (no embeddings then). Returns the rows of the last
/// block, for [`first_token`].
pub fn feed<D: Drafter<Engine> + ?Sized>(
    engine: &mut Engine,
    drafter: &mut D,
    ids: &[u32],
    embeds: Option<&EmbedOverride>,
    short: bool,
    taps: &[usize],
    rest: usize,
) -> Result<usize> {
    let (total, mut last) = (engine.len() + ids.len(), 0);
    if short {
        ensure!(embeds.is_none() && !ids.is_empty(), "step blocks take at least one token and no embeddings");
        ensure!(total <= engine.max_seq(), "context overflow: {total} > {}", engine.max_seq());
        for c in ids.chunks(ROWS_MAX) {
            let pos0 = engine.forward_block(c, BlockKind::Step, &mut BlockOpts { taps, ..Default::default() })?;
            engine.commit(c.len())?;
            last = c.len();
            drafter.prefilled(engine, last, rest + total - pos0 - last)?;
        }
    } else {
        engine.prefill_with(ids, embeds, taps, &mut |e, pos0, t| {
            last = t;
            drafter.prefilled(e, t, rest + total - pos0 - t)
        })?;
    }
    Ok(last)
}

/// The token after the context, whose last block had `rows` rows ([`feed`], [`Output::last_rows`]). Nothing may have run since.
pub fn first_token(engine: &mut Engine, sampler: &Sampler, rows: usize) -> Result<u32> {
    ensure!(rows > 0 && rows <= engine.len(), "no block to sample after ({rows} rows, {} tokens)", engine.len());
    let pos0 = engine.len() - rows;
    Ok(EngineTarget::new(engine, sampler, &[]).select(pos0, rows - 1, 1)?[0])
}

/// Prefill, first token, then [`run`].
pub fn generate<D: Drafter<Engine> + ?Sized>(
    engine: &mut Engine,
    sampler: &mut Sampler,
    drafter: &mut D,
    policy: &mut Policy,
    rq: &Request,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<Output> {
    ensure!(rq.cached.len() == engine.len(), "{} cached tokens, {} in the cache", rq.cached.len(), engine.len());
    sampler.set(engine.stream(), rq.sampling, rq.seed)?;
    let rows = feed(engine, drafter, rq.prompt, None, false, rq.taps, 0)?;
    let first = first_token(engine, sampler, rows)?;
    let mut target = EngineTarget::new(engine, sampler, rq.taps);
    let mut hist = [rq.cached, rq.prompt].concat();
    let lim = Limits { max_new: rq.max_new, stop: rq.stop, vocab: super::config::VOCAB };
    run(&mut target, drafter, policy, &mut hist, first, lim, on_token)
}

// ---------------------------------------------------------------------------------------------------------------------
// Statistics

#[derive(Debug, Clone, Default)]
pub struct SpecStats {
    /// Rounds by drafts verified.
    pub rounds: [usize; ROWS_MAX],
    /// Rounds by drafts accepted, among those that verified at least one.
    pub accepted: [usize; ROWS_MAX],
    /// Rounds the policy ran without asking for a draft.
    pub plain: usize,
    /// Drafts made, verified or not.
    pub drafted: usize,
    /// Tokens emitted by rounds (the first token comes from the prefill).
    pub tokens: usize,
    pub draft_s: f64,
    /// Target forward passes, without lm_head and selection.
    pub verify_s: f64,
    /// lm_head and selection.
    pub sample_s: f64,
    pub commit_s: f64,
    /// The whole loop, callbacks included.
    pub total_s: f64,
}

impl SpecStats {
    fn round(&mut self, asked: bool, made: usize, kept: usize, n: usize, emitted: usize) {
        self.rounds[kept] += 1;
        if kept > 0 {
            self.accepted[n] += 1;
        }
        self.plain += usize::from(!asked);
        self.drafted += made;
        self.tokens += emitted;
    }

    pub fn total_rounds(&self) -> usize {
        self.rounds.iter().sum()
    }

    pub fn verified(&self) -> usize {
        self.rounds.iter().enumerate().map(|(k, r)| k * r).sum()
    }

    /// Drafts accepted per round that verified any.
    pub fn accepted_per_round(&self) -> f64 {
        let n: usize = self.accepted.iter().sum();
        self.accepted.iter().enumerate().map(|(k, r)| k * r).sum::<usize>() as f64 / n.max(1) as f64
    }

    /// Tokens per round, plain rounds included.
    pub fn tokens_per_round(&self) -> f64 {
        self.tokens as f64 / self.total_rounds().max(1) as f64
    }

    /// Tokens per second over the whole loop.
    pub fn tps(&self) -> f64 {
        self.tokens as f64 / self.total_s.max(1e-9)
    }

    pub fn add(&mut self, o: &Self) {
        for i in 0..ROWS_MAX {
            self.rounds[i] += o.rounds[i];
            self.accepted[i] += o.accepted[i];
        }
        self.plain += o.plain;
        self.drafted += o.drafted;
        self.tokens += o.tokens;
        self.draft_s += o.draft_s;
        self.verify_s += o.verify_s;
        self.sample_s += o.sample_s;
        self.commit_s += o.commit_s;
        self.total_s += o.total_s;
    }

    /// One log line.
    pub fn line(&self) -> String {
        let r = self.total_rounds().max(1) as f64;
        format!(
            "spec: {:.1} tok/s, {} rounds ({} plain), {:.2} tok/round, accepted {:.2}/round of {:.1} verified, {:.1} drafted; ms/round draft {:.2} verify {:.2} sample {:.2} commit {:.3}",
            self.tps(),
            self.total_rounds(),
            self.plain,
            self.tokens_per_round(),
            self.accepted_per_round(),
            self.verified() as f64 / (self.total_rounds() - self.rounds[0]).max(1) as f64,
            self.drafted as f64 / (self.total_rounds() - self.plain).max(1) as f64,
            self.draft_s * 1e3 / r,
            self.verify_s * 1e3 / r,
            self.sample_s * 1e3 / r,
            self.commit_s * 1e3 / r,
        )
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Policy

/// Seconds of a round: drafting, and verifying a block of `rows` (index 0 unused).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Costs {
    pub draft: f64,
    pub verify: [f64; ROWS_MAX + 1],
}

impl Costs {
    /// Linear interpolation between measured `(rows, seconds)`, ascending, flat outside them.
    pub fn from_points(draft: f64, pts: &[(usize, f64)]) -> Self {
        let at = |m: usize| match pts.iter().position(|p| p.0 >= m) {
            Some(0) => pts[0].1,
            Some(i) => {
                let (a, b) = (pts[i - 1], pts[i]);
                a.1 + (b.1 - a.1) * (m - a.0) as f64 / (b.0 - a.0) as f64
            }
            None => pts[pts.len() - 1].1,
        };
        Self { draft, verify: std::array::from_fn(at) }
    }
}

/// The table deterministic mode uses and adaptive mode starts from: draft, then (rows, verify) in seconds. Measured with
/// `round_costs` in `tests/glimmer_spec_model.rs` on an RTX 5090 (f16 KV, NVFP4 is within 2%; taps, top-k 64 + top-p sampling, mean of the
/// medians at depths 500 and 4000). Nine rows take a second 8-row kernel tile, hence the step.
pub const FIXED_COSTS: (f64, [(usize, f64); 5]) = (2.14e-3, [(1, 10.72e-3), (2, 11.00e-3), (8, 11.38e-3), (9, 12.39e-3), (16, 13.37e-3)]);

const BINS: usize = 10;
/// Weight (pseudo-observations) of the prior "a confidence is right", and the decay of the counts per observation.
const CAL_W: f64 = 8.0;
const CAL_DECAY: f64 = 0.97;
/// Acceptance of a draft without confidence before any was seen, and that prior's weight.
const BLIND_ACC: f64 = 0.7;
const BLIND_W: f64 = 2.0;
const BLIND_DECAY: f64 = 0.9;
/// Decay per round of the realised speculative rate, and the prior's weight in rounds.
const RATE_DECAY: f64 = 0.9;
const RATE_W: f64 = 2.0;
const RATE_PRIOR_ACC: f64 = 3.0;
const COST_EMA: f64 = 0.1;
/// A sample further than this factor from the estimate is clamped (first use of a size, desktop hiccups).
const CLAMP: f64 = 2.5;
/// Plain runs last this many rounds, doubling while the probes after them lose.
pub const PLAIN_MIN: usize = 16;
pub const PLAIN_MAX: usize = 256;
pub const PROBE_ROUNDS: usize = 3;
/// Drafts a probe verifies at least: what is not verified cannot show that the text has become predictable.
const PROBE_KEEP: usize = 4;
/// Plain decoding must win by this factor to start a plain run.
const PLAIN_MARGIN: f64 = 1.03;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Never draft.
    Plain,
    /// Always draft and verify this many tokens.
    Fixed(usize),
    /// Maximise tokens per second.
    Adaptive,
}

/// Chooses the block length of every round.
///
/// With `P_j` the calibrated chance that drafts `1..=j` are all right and `R` the rate to beat (the better of plain
/// decoding and the realised rate of recent speculative rounds, draft time included), a round verifies the `k` that
/// maximises `1 + P_1 + .. + P_k - R * verify(k + 1)`. `verify` and the draft time are running measurements. When
/// speculation as a whole falls behind plain decoding, it runs plain rounds (no draft at all) with a short probe after
/// each run.
///
/// Deterministic mode takes all costs from [`FIXED_COSTS`] and forgets everything between requests, so block lengths
/// depend on the request and its tokens only, never on a clock.
#[derive(Debug, Clone)]
pub struct Policy {
    mode: Mode,
    deterministic: bool,
    costs: Costs,
    /// (accepted, seen) per confidence bin, and per depth for drafters without confidences.
    cal: [(f64, f64); BINS],
    blind: [(f64, f64); DRAFTS_MAX],
    /// Decayed (tokens, seconds) of speculative rounds.
    rate: (f64, f64),
    conf: Vec<f32>,
    plain_left: usize,
    plain_run: usize,
    probe_left: usize,
    /// The current round is a probe.
    probing: bool,
}

impl Policy {
    pub fn new(mode: Mode, deterministic: bool) -> Self {
        let mut p = Self {
            mode,
            deterministic,
            costs: Costs::from_points(FIXED_COSTS.0, &FIXED_COSTS.1),
            cal: [(0.0, 0.0); BINS],
            blind: [(0.0, 0.0); DRAFTS_MAX],
            rate: (0.0, 0.0),
            conf: Vec::new(),
            plain_left: 0,
            plain_run: PLAIN_MIN,
            probe_left: 0,
            probing: false,
        };
        p.reset_rate();
        p
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub fn deterministic(&self) -> bool {
        self.deterministic
    }

    pub fn costs(&self) -> &Costs {
        &self.costs
    }

    /// Replaces the cost estimates (a start-up calibration). Deterministic mode keeps its table.
    pub fn calibrate(&mut self, c: Costs) {
        if !self.deterministic {
            self.costs = c;
            self.reset_rate();
        }
    }

    fn reset_rate(&mut self) {
        self.rate = (RATE_W * (1.0 + RATE_PRIOR_ACC), RATE_W * (self.costs.draft + self.costs.verify[ROWS_MAX / 2]));
    }

    pub fn new_request(&mut self) {
        if self.deterministic {
            *self = Self::new(self.mode, true);
        } else {
            // Another text: keep what is known about costs, confidences and losing probes, restart the rate.
            self.reset_rate();
            self.blind = [(0.0, 0.0); DRAFTS_MAX];
            (self.plain_left, self.probe_left) = (0, 0);
        }
    }

    pub fn plain_rate(&self) -> f64 {
        1.0 / self.costs.verify[1]
    }

    pub fn spec_rate(&self) -> f64 {
        self.rate.0 / self.rate.1
    }

    /// Drafts to ask for at most in the next round, which has room for `room` of them (0: plain round).
    pub fn next(&mut self, room: usize) -> usize {
        let room = room.min(DRAFTS_MAX);
        self.probing = false;
        match self.mode {
            Mode::Plain => 0,
            Mode::Fixed(k) => k.min(room),
            Mode::Adaptive => {
                if self.plain_left > 0 {
                    self.plain_left -= 1;
                    if self.plain_left == 0 {
                        // A fresh look from a neutral start, so that a few rounds can decide it.
                        self.probe_left = PROBE_ROUNDS;
                        self.rate = (1.0, self.costs.verify[1]);
                    }
                    return 0;
                }
                let lose = self.plain_rate() > self.spec_rate() * PLAIN_MARGIN;
                if self.probe_left > 0 {
                    self.probe_left -= 1;
                    self.probing = true;
                    if self.probe_left == 0 {
                        self.plain_run = if lose { (self.plain_run * 2).min(PLAIN_MAX) } else { PLAIN_MIN };
                    }
                    return room;
                }
                if lose {
                    self.plain_left = self.plain_run - 1;
                    return 0;
                }
                room
            }
        }
    }

    fn bin(conf: f32) -> usize {
        ((conf * BINS as f32) as usize).min(BINS - 1)
    }

    /// Chance that draft `j` (0-based) is right given the ones before it.
    fn p(&self, j: usize, conf: Option<f32>) -> f64 {
        match conf {
            Some(c) => {
                let c = c.clamp(0.0, 1.0);
                let (ok, n) = self.cal[Self::bin(c)];
                (ok + CAL_W * c as f64) / (n + CAL_W)
            }
            None => {
                let (ok, n) = self.blind[j];
                (ok + BLIND_W * BLIND_ACC) / (n + BLIND_W)
            }
        }
    }

    /// How many of the drafts to verify.
    pub fn keep(&mut self, d: &Draft) -> usize {
        self.conf = d.conf.iter().map(|&c| if c.is_finite() { c } else { 0.0 }).collect();
        let n = d.tokens.len().min(DRAFTS_MAX);
        if self.mode != Mode::Adaptive {
            return n;
        }
        let r = self.spec_rate().max(self.plain_rate());
        let (mut best, mut at) = (1.0 - r * self.costs.verify[1], 0);
        let (mut gain, mut all) = (1.0, 1.0);
        for j in 0..n {
            all *= self.p(j, self.conf.get(j).copied());
            gain += all;
            let v = gain - r * self.costs.verify[j + 2];
            if v > best {
                (best, at) = (v, j + 1);
            }
        }
        if self.probing { at.max(n.min(PROBE_KEEP)) } else { at }
    }

    /// A round that asked for drafts (or not), verified `kept`, accepted `n`, and took this long.
    pub fn observe(&mut self, asked: bool, kept: usize, n: usize, draft_s: f64, verify_s: f64) {
        if !self.deterministic {
            // The sizes share their speed: an error at one moves them all a little.
            let rel = (verify_s / self.costs.verify[kept + 1]).clamp(1.0 / CLAMP, CLAMP);
            for (m, v) in self.costs.verify.iter_mut().enumerate() {
                let w = if m == kept + 1 { COST_EMA } else { COST_EMA / 10.0 };
                *v *= 1.0 + w * (rel - 1.0);
            }
            if asked {
                let d = self.costs.draft;
                self.costs.draft += COST_EMA * (draft_s.clamp(d / CLAMP, d * CLAMP) - d);
            }
        }
        if !asked {
            return;
        }
        for j in 0..kept.min(n + 1) {
            let ok = f64::from(u8::from(j < n));
            let (c, keep) = match self.conf.get(j) {
                Some(&c) => (&mut self.cal[Self::bin(c.clamp(0.0, 1.0))], CAL_DECAY),
                None => (&mut self.blind[j], BLIND_DECAY),
            };
            *c = (c.0 * keep + ok, c.1 * keep + 1.0);
        }
        self.rate.0 = self.rate.0 * RATE_DECAY + (1 + n) as f64;
        self.rate.1 = self.rate.1 * RATE_DECAY + self.costs.draft + self.costs.verify[kept + 1];
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Drafters without a model

/// Copies what followed the last earlier occurrence of the current suffix (longest match first).
#[derive(Debug, Clone)]
pub struct NgramDrafter {
    pub min: usize,
    pub max: usize,
}

impl Default for NgramDrafter {
    fn default() -> Self {
        Self { min: 2, max: 5 }
    }
}

impl<C: ?Sized> Drafter<C> for NgramDrafter {
    fn draft(&mut self, _: &C, hist: &[u32], max: usize) -> Result<Draft> {
        for n in (self.min.max(1)..=self.max).rev() {
            if hist.len() <= n {
                continue;
            }
            let tail = &hist[hist.len() - n..];
            if let Some(i) = (0..hist.len() - n).rev().find(|&i| &hist[i..i + n] == tail) {
                let from = i + n;
                return Ok(Draft { tokens: hist[from..hist.len().min(from + max)].to_vec(), conf: Vec::new() });
            }
        }
        Ok(Draft::default())
    }
}

/// Uniformly random tokens (nearly all rejected).
#[derive(Debug, Clone)]
pub struct RandomDrafter {
    pub vocab: u32,
    pub state: u64,
}

impl RandomDrafter {
    fn next(&mut self) -> u32 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.state >> 33) % self.vocab as u64) as u32
    }
}

impl<C: ?Sized> Drafter<C> for RandomDrafter {
    fn draft(&mut self, _: &C, _: &[u32], max: usize) -> Result<Draft> {
        Ok(Draft { tokens: (0..max).map(|_| self.next()).collect(), conf: Vec::new() })
    }
}

/// Replays a known text (`text[i]` = token at context position `i`), wrong wherever `wrong(position)` says so.
pub struct ReplayDrafter<F> {
    pub text: Vec<u32>,
    pub wrong: F,
    pub vocab: u32,
}

impl<C: ?Sized, F: FnMut(usize) -> bool> Drafter<C> for ReplayDrafter<F> {
    fn draft(&mut self, _: &C, hist: &[u32], max: usize) -> Result<Draft> {
        let from = hist.len().min(self.text.len());
        let to = (from + max).min(self.text.len());
        let tokens = (from..to).map(|p| if (self.wrong)(p) { (self.text[p] + 1) % self.vocab } else { self.text[p] }).collect();
        Ok(Draft { tokens, conf: Vec::new() })
    }
}

/// DFlash-2 as a [`Drafter`]: requests must tap [`dflash::TAPS`]. The target's taps are read when the next draft is
/// launched (append and draft in one graph) or before a block without a draft.
pub struct DflashDrafter<'a> {
    pub d: &'a mut dflash::Drafter,
    /// Committed rows of the last block that are not in the drafter's context yet.
    pending: usize,
}

impl<'a> DflashDrafter<'a> {
    /// `d` must hold the context the engine has (both empty, or restored to the same prefix).
    pub fn new(d: &'a mut dflash::Drafter) -> Self {
        Self { d, pending: 0 }
    }

    fn rows(e: &Engine, n: usize) -> Result<dflash::TapRows<'_>> {
        let mut taps = Vec::new();
        for l in dflash::TAPS {
            taps.push(e.tap(l).with_context(|| format!("layer {l} is not tapped"))?);
        }
        Ok(dflash::TapRows { taps: taps.try_into().ok().context("taps")?, row0: 0, n })
    }
}

impl Drafter<Engine> for DflashDrafter<'_> {
    fn draft(&mut self, e: &Engine, hist: &[u32], max: usize) -> Result<Draft> {
        ensure!(self.d.len() + self.pending == e.len(), "drafter context {} + {}, target {}", self.d.len(), self.pending, e.len());
        let t = if self.pending > 0 { Some(Self::rows(e, self.pending)?) } else { None };
        // Always a full block, the size the drafter was trained on: a shorter one drafts worse.
        self.d.launch_draft(t, hist[hist.len() - 1], ROWS_MAX)?;
        self.pending = 0;
        let mut r = self.d.read()?;
        r.tokens.truncate(max);
        r.conf.truncate(max);
        Ok(Draft { tokens: r.tokens, conf: r.conf })
    }

    fn committed(&mut self, _: &Engine, n: usize) -> Result<()> {
        ensure!(self.pending == 0, "{} tap rows were never read", self.pending);
        self.pending = n;
        Ok(())
    }

    fn idle(&mut self, e: &Engine) -> Result<()> {
        let n = std::mem::take(&mut self.pending);
        if n > 0 { self.d.append_context(Self::rows(e, n)?) } else { Ok(()) }
    }

    fn prefilled(&mut self, e: &Engine, n: usize, rest: usize) -> Result<()> {
        let ring = dflash::ring_for(e.kv().config().ring_rows());
        ensure!(self.d.ring() >= ring, "drafter ring of {} rows, the target needs {ring} (dflash::ring_for)", self.d.ring());
        self.d.prefill_context(Self::rows(e, n)?, rest)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Statistical gate

/// Chi-square tests with a decision: fixed sample size, thin bins pooled, Holm's correction over the whole family, and
/// an error when anything is rejected or when there was nothing to test.
pub mod gate {
    use anyhow::{Result, bail, ensure};
    use std::collections::{BTreeMap, BTreeSet};

    /// Family-wise false alarm rate.
    pub const ALPHA: f64 = 1e-3;
    /// Smallest expected count of a bin.
    pub const MIN_EXPECTED: f64 = 5.0;

    #[derive(Debug, Clone)]
    pub struct Test {
        pub name: String,
        pub stat: f64,
        pub dof: usize,
        pub p: f64,
    }

    impl std::fmt::Display for Test {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(f, "{}: chi2 {:.1}, dof {}, p {:.3e}", self.name, self.stat, self.dof, self.p)
        }
    }

    /// Upper tail of the chi-square distribution with `k` degrees of freedom.
    pub fn chi2_sf(x: f64, k: usize) -> f64 {
        let (a, x) = (k as f64 / 2.0, x / 2.0);
        if k == 0 || x <= 0.0 {
            return 1.0;
        }
        if x.is_infinite() {
            return 0.0;
        }
        let front = (a * x.ln() - x - ln_gamma(a)).exp();
        if x < a + 1.0 {
            let (mut s, mut term, mut n) = (1.0 / a, 1.0 / a, 0.0);
            while term > 1e-16 * s {
                n += 1.0;
                term *= x / (a + n);
                s += term;
            }
            return (1.0 - s * front).clamp(0.0, 1.0);
        }
        // Lentz's continued fraction.
        let mut b = x + 1.0 - a;
        let (mut c, mut d) = (1e300, 1.0 / b);
        let mut h = d;
        for i in 1..10_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            let nz = |v: f64| if v.abs() < 1e-300 { 1e-300 } else { v };
            d = 1.0 / nz(an * d + b);
            c = nz(b + an / c);
            h *= c * d;
            if (c * d - 1.0).abs() < 1e-15 {
                break;
            }
        }
        (front * h).clamp(0.0, 1.0)
    }

    /// Stirling series after shifting the argument up.
    fn ln_gamma(mut x: f64) -> f64 {
        let mut s = 0.0;
        while x < 15.0 {
            s -= x.ln();
            x += 1.0;
        }
        let i = 1.0 / (x * x);
        s + (x - 0.5) * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI).ln() + (1.0 / 12.0 - i * (1.0 / 360.0 - i * (1.0 / 1260.0 - i / 1680.0))) / x
    }

    /// Pools the cells whose weight is below the limit into one (into the lightest other cell if still too light).
    fn pool(mut cells: Vec<[f64; 2]>, weight: impl Fn(&[f64; 2]) -> f64) -> Vec<[f64; 2]> {
        cells.sort_by(|a, b| weight(b).total_cmp(&weight(a)));
        let cut = cells.partition_point(|c| weight(c) >= MIN_EXPECTED);
        let rest = cells[cut..].iter().fold([0.0; 2], |a, c| [a[0] + c[0], a[1] + c[1]]);
        let thin = cells.len() > cut;
        cells.truncate(cut);
        if thin {
            match cells.last_mut() {
                Some(l) if weight(&rest) < MIN_EXPECTED => *l = [l[0] + rest[0], l[1] + rest[1]],
                _ => cells.push(rest),
            }
        }
        cells
    }

    /// Counts against a known distribution. A value the distribution does not contain fails outright (p = 0).
    pub fn one_sample<K: Ord + Clone>(name: &str, counts: &BTreeMap<K, u64>, probs: &BTreeMap<K, f64>, n: u64) -> Test {
        let name = name.to_string();
        if counts.iter().any(|(k, &c)| c > 0 && !probs.get(k).is_some_and(|&p| p > 0.0)) {
            return Test { name, stat: f64::INFINITY, dof: 1, p: 0.0 };
        }
        let cells = probs.iter().map(|(k, p)| [*counts.get(k).unwrap_or(&0) as f64, p * n as f64]).collect();
        let cells = pool(cells, |c| c[1]);
        let stat = cells.iter().map(|c| (c[0] - c[1]).powi(2) / c[1]).sum();
        let dof = cells.len().saturating_sub(1);
        Test { name, stat, dof, p: chi2_sf(stat, dof) }
    }

    /// Two samples against each other.
    pub fn two_sample<K: Ord + Clone>(name: &str, a: &BTreeMap<K, u64>, b: &BTreeMap<K, u64>) -> Test {
        let keys: BTreeSet<&K> = a.keys().chain(b.keys()).collect();
        let (na, nb) = (a.values().sum::<u64>() as f64, b.values().sum::<u64>() as f64);
        let n = na + nb;
        let least = na.min(nb) / n;
        let cells = keys.iter().map(|k| [*a.get(k).unwrap_or(&0) as f64, *b.get(k).unwrap_or(&0) as f64]).collect();
        let cells = pool(cells, |c| (c[0] + c[1]) * least);
        let stat = cells
            .iter()
            .map(|c| {
                let t = c[0] + c[1];
                (c[0] - t * na / n).powi(2) / (t * na / n) + (c[1] - t * nb / n).powi(2) / (t * nb / n)
            })
            .sum();
        let dof = cells.len().saturating_sub(1);
        Test { name: name.to_string(), stat, dof, p: chi2_sf(stat, dof) }
    }

    /// The tests rejected at family-wise level `alpha` (Holm).
    pub fn rejected(tests: &[Test], alpha: f64) -> Vec<&Test> {
        let mut v: Vec<&Test> = tests.iter().filter(|t| t.dof > 0).collect();
        v.sort_by(|a, b| a.p.total_cmp(&b.p));
        let m = v.len();
        let cut = v.iter().enumerate().position(|(i, t)| !(t.p <= alpha / (m - i) as f64)).unwrap_or(m);
        v.truncate(cut);
        v
    }

    /// `Err` when a test is rejected, or when no test had more than one bin.
    pub fn verdict(tests: &[Test], alpha: f64) -> Result<()> {
        ensure!(tests.iter().any(|t| t.dof > 0), "the statistical gate had nothing to test");
        ensure!(tests.iter().all(|t| !t.p.is_nan()), "a test without a p value");
        let bad = rejected(tests, alpha);
        if !bad.is_empty() {
            let l: Vec<String> = bad.iter().map(|t| t.to_string()).collect();
            bail!("{} of {} tests rejected at family-wise alpha {alpha}:\n{}", bad.len(), tests.len(), l.join("\n"));
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn chi2_tail_values() {
            // Table values.
            for (x, k, p) in [(3.841, 1, 0.05), (10.828, 1, 1e-3), (18.307, 10, 0.05), (124.342, 100, 0.05), (149.449, 100, 1e-3)] {
                let got = chi2_sf(x, k);
                assert!((got / p - 1.0).abs() < 2e-3, "chi2_sf({x}, {k}) = {got}, want {p}");
            }
            assert!((chi2_sf(2.0, 2) - (-1f64).exp()).abs() < 1e-12);
        }

        #[test]
        fn verdicts() {
            let probs: BTreeMap<u32, f64> = [(0, 0.5), (1, 0.3), (2, 0.1999), (3, 0.0001)].into();
            let good: BTreeMap<u32, u64> = [(0, 5040), (1, 2970), (2, 1988), (3, 2)].into();
            let t = one_sample("good", &good, &probs, 10_000);
            assert_eq!(t.dof, 2, "the thin bin is pooled: {t}");
            assert!(verdict(&[t.clone()], ALPHA).is_ok());
            let off: BTreeMap<u32, u64> = [(0, 5300), (1, 2750), (2, 1950)].into();
            let b = one_sample("off", &off, &probs, 10_000);
            assert!(verdict(&[t.clone(), b], ALPHA).is_err());
            let alien: BTreeMap<u32, u64> = [(0, 5040), (9, 1)].into();
            assert!(verdict(&[one_sample("alien", &alien, &probs, 10_000)], ALPHA).is_err());
            assert!(verdict(&[two_sample("same", &good, &good)], ALPHA).is_ok());
            assert!(verdict(&[two_sample("diff", &good, &off)], ALPHA).is_err());
            let single: BTreeMap<u32, u64> = [(0, 100)].into();
            assert!(verdict(&[two_sample("vacuous", &single, &single)], ALPHA).is_err());
            // Holm: p = 4e-4 alone is rejected, among ten tests it is not.
            let mk = |p: f64| Test { name: String::new(), stat: 0.0, dof: 1, p };
            assert_eq!(rejected(&[mk(4e-4)], 1e-3).len(), 1);
            let mut ten = vec![mk(0.5); 9];
            ten.push(mk(4e-4));
            assert_eq!(rejected(&ten, 1e-3).len(), 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rounds(p: &mut Policy, n: usize, cost: &Costs, mut f: impl FnMut(usize) -> (Draft, usize)) -> Vec<(bool, usize)> {
        (0..n)
            .map(|i| {
                let want = p.next(DRAFTS_MAX);
                let (mut d, right) = f(i);
                d.tokens.truncate(want);
                d.conf.truncate(want);
                let k = p.keep(&d);
                p.observe(want > 0, k, right.min(k), cost.draft, cost.verify[k + 1]);
                (want > 0, k)
            })
            .collect()
    }

    fn table() -> Costs {
        Costs::from_points(FIXED_COSTS.0, &FIXED_COSTS.1)
    }

    fn d(conf: f32) -> Draft {
        Draft { tokens: vec![1; DRAFTS_MAX], conf: vec![conf; DRAFTS_MAX] }
    }

    #[test]
    fn good_drafts_fill_the_block() {
        let mut p = Policy::new(Mode::Adaptive, false);
        let v = rounds(&mut p, 50, &table(), |_| (d(0.99), DRAFTS_MAX));
        assert!(v[10..].iter().all(|x| *x == (true, DRAFTS_MAX)), "{v:?}");
    }

    #[test]
    fn unsure_drafts_shorten_the_block() {
        let mut p = Policy::new(Mode::Adaptive, false);
        let mut x = d(0.95);
        x.conf[4..].fill(0.1);
        let v = rounds(&mut p, 50, &table(), |_| (x.clone(), 4));
        assert!(v[10..].iter().all(|x| x.0 && (4..=6).contains(&x.1)), "{v:?}");
    }

    /// The same drafts get shorter blocks when rows are measured to be dear: the length comes from the clock.
    #[test]
    fn block_length_follows_measured_cost() {
        let mean = |c: Costs| {
            let mut p = Policy::new(Mode::Adaptive, false);
            let v = rounds(&mut p, 400, &c, |i| (d(0.8), [0, 1, 2, 4, 7, 15][i % 6]));
            v[200..].iter().map(|x| x.1).sum::<usize>() as f64 / 200.0
        };
        let cheap = mean(Costs::from_points(2e-3, &[(1, 11e-3), (16, 12e-3)]));
        let dear = mean(Costs::from_points(2e-3, &[(1, 11e-3), (16, 45e-3)]));
        assert!(cheap > 1.4 * dear, "cheap rows {cheap}, dear rows {dear}");
    }

    #[test]
    fn useless_drafts_fall_back_to_plain_and_probe() {
        for conf in [true, false] {
            let mut p = Policy::new(Mode::Adaptive, false);
            let mut x = d(0.9);
            if !conf {
                x.conf.clear();
            }
            let v = rounds(&mut p, 600, &table(), |_| (x.clone(), 0));
            let asked = v.iter().filter(|x| x.0).count();
            assert!(asked < 60, "{asked} of 600 rounds still drafted");
            assert!(v[300..].iter().any(|x| x.0), "no probe");
            // The text becomes predictable: speculation resumes.
            let v = rounds(&mut p, 900, &table(), |_| (x.clone(), DRAFTS_MAX));
            assert!(v[800..].iter().all(|x| x.0 && x.1 > 8), "{:?}", &v[800..]);
        }
    }

    #[test]
    fn deterministic_policy_ignores_the_clock() {
        let run = |noise: f64| {
            let mut p = Policy::new(Mode::Adaptive, true);
            p.calibrate(Costs { draft: noise, verify: [noise; ROWS_MAX + 1] });
            (0..200usize)
                .map(|i| {
                    let want = p.next(DRAFTS_MAX);
                    let k = p.keep(&if want > 0 { d(0.3 + (i % 7) as f32 * 0.1) } else { Draft::default() });
                    p.observe(want > 0, k, (i % 5).min(k), noise * i as f64, noise);
                    (want, k)
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(run(1e-3), run(7.0));
        // A new request starts from scratch.
        let mut p = Policy::new(Mode::Adaptive, true);
        rounds(&mut p, 100, &table(), |_| (d(0.9), 0));
        p.new_request();
        assert_eq!(format!("{p:?}"), format!("{:?}", Policy::new(Mode::Adaptive, true)));
    }

    #[test]
    fn ngram_copies_the_latest_match() {
        let mut g = NgramDrafter::default();
        let h = [1, 2, 3, 4, 9, 1, 2, 3, 5, 6, 7, 1, 2, 3];
        let d = Drafter::<()>::draft(&mut g, &(), &h, 4).unwrap();
        assert_eq!(d.tokens, vec![5, 6, 7, 1]);
        assert!(Drafter::<()>::draft(&mut g, &(), &[1, 2, 3, 4], 4).unwrap().tokens.is_empty());
    }
}
