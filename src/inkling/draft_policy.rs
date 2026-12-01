//! How many DSpark drafts to verify each round (0..=7; 0 is a plain decode
//! step), and whether a long n-gram copy's 16-row round is worth it.
//!
//! The pick maximizes expected committed tokens per second of round time:
//!
//! - Tokens: `E(k) = 1 + a_1 + a_1 a_2 + ... + a_1 .. a_k`, with `a_j` the
//!   running chance that draft `j` is accepted given drafts `1..j` were
//!   (decayed counts per position, shrunk towards a prior). Acceptance falls
//!   with the draft position, so short windows win on prose and long ones on
//!   code.
//! - Cost: the measured wall time of a round of that size (commit + draft +
//!   verify of `k + 1` rows, or a plain step for `k = 0`), as `scale *
//!   base[k]`. Every round updates the scale (so all sizes follow depth and
//!   kernel changes); a size's own rounds update its base (its shape
//!   relative to the others). Warmup seeds the bases by timing each size
//!   (`calibrate`); nothing about the GPU is hard-coded beyond a prior shape
//!   for sizes that were never timed.
//!
//! Positions past the chosen window are never observed, so every
//! `EXPLORE_ROUNDS` rounds the window grows by two. Plain steps observe
//! nothing, so they come in runs (16, doubling to 128 while probes keep
//! losing), each followed by a probe of `PROBE_ROUNDS` whole-block rounds
//! that decides between speculation and another run. The policy only chooses what to verify: the committed
//! tokens are the same whichever it picks (see `dspark.rs`, Sampling), up
//! to the verify path's rounding: verify batches of other sizes, and verify
//! versus decode, round differently, so a near-tie can break either way.
//!
//! # Deterministic mode
//! Measured costs make the picks, and so the output at those near-ties,
//! depend on timing. `--deterministic` (`GROUT_INKLING_DETERMINISTIC=1`,
//! [`DraftPolicy::set_deterministic`]) prices rounds from [`FIXED_MS`], a
//! static table of round costs by context depth (measured once, below), and
//! never reads a clock: no warmup calibration, no measured rounds, no plain
//! refresh steps, and each request starts from the prior acceptance. Every
//! decision is then a function of the depth and the acceptance counts, which
//! follow the committed tokens, so the output is a function of the request
//! (and the cached prefix it resumes from) and its seed.

/// Drafts per DSpark block.
pub const MAX_K: usize = super::dspark::DRAFT_TOKENS;
/// Cost index of the 16-row n-gram round.
pub const NGRAM: usize = MAX_K + 1;
const SIZES: usize = MAX_K + 2;

/// Acceptance counts decay by this per observation of a position.
const ACC_DECAY: f64 = 0.9;
/// Prior acceptance per position and its weight (pseudo-observations).
const ACC_PRIOR: f64 = 0.6;
const ACC_PRIOR_W: f64 = 1.0;
/// Weight of the scale's EMA, and of a base's once it has `CALIB_W` rounds
/// behind it (before that, the mean of its rounds): bases move slower than
/// the scale, so sizes not taken lately follow the ones that are.
const SCALE_EMA: f64 = 0.1;
const BASE_EMA: f64 = 0.02;
/// Weight a calibration measurement counts as (in rounds).
const CALIB_W: f64 = 4.0;
/// Round times outside `[1/CLAMP, CLAMP]` times the expected cost are
/// clamped (desktop hiccups, first-use JIT).
const CLAMP: f64 = 2.5;
/// Rounds between exploration rounds (window + 2).
pub const EXPLORE_ROUNDS: usize = 8;
/// Plain runs: steps before the first probe, and the most between probes
/// (doubling while probes keep losing).
pub const PLAIN_MIN: usize = 16;
pub const PLAIN_MAX: usize = 256;
/// A probe: this many whole-block rounds after a plain run, on acceptance
/// counts cut to `PROBE_KEEP` rounds' worth.
pub const PROBE_ROUNDS: usize = 3;
pub const PROBE_KEEP: f64 = 2.0;
/// Plain steps start only when they beat the best window by this factor.
pub const PLAIN_MARGIN: f64 = 1.03;
/// Every `PLAIN_REFRESH` speculative rounds, one plain step re-measures the
/// plain cost when it is within `PLAIN_REFRESH_NEAR` of winning (a plain
/// cost overestimated, e.g. by depth, would otherwise never be corrected).
pub const PLAIN_REFRESH: usize = 64;
pub const PLAIN_REFRESH_NEAR: f64 = 0.85;

/// Deterministic mode's round costs (ms; plain step, 1..=7 drafts, 16-row
/// n-gram round) at the context depths of `FIXED_DEPTHS`, interpolated
/// linearly in depth (clamped at the ends). Medians of
/// `inkling_verify_bench` (README text, int8 KV, captured graphs, CHUNK=2048;
/// RTX 5090, 2026-11-30 round 2: draft-confidence windows, so every DSpark
/// round drafts the whole block; int8 draft global cache; re-baked in round
/// 3 with the streaming tensor-core verify MoE and the verify guess prefetch
/// up to 8 rows: 6-8 row rounds -1.2 to -1.7 ms, 16 rows -2.3 to -3.7; re-baked
/// again after integrating round 3 (cuda-oxide draft kernels, Q8_0 draft
/// layers, int8 far prefill attention): mean of two passes). Only ratios matter
/// to the picks (a rate is compared with other rates at the same depth), and
/// they barely move with depth.
pub const FIXED_DEPTHS: [f64; 4] = [2600.0, 16000.0, 58000.0, 140000.0];
pub const FIXED_MS: [[f64; SIZES]; 4] = [
    [3.91, 5.70, 6.16, 6.81, 7.42, 7.80, 8.21, 8.57, 11.21],
    [4.05, 6.08, 6.78, 7.10, 7.48, 7.89, 8.20, 8.57, 12.25],
    [4.54, 6.66, 7.40, 8.00, 8.64, 9.23, 9.75, 10.11, 13.59],
    [5.38, 7.62, 8.43, 8.96, 9.65, 10.34, 10.90, 11.32, 14.68],
];

/// Draft-confidence windows: the draft head's own confidence in each draft
/// (`markov_conf`), binned, with acceptance counts per bin.
pub const CONF_BINS: usize = 16;
/// Acceptance counts per confidence bin decay by this per observation.
const CONF_DECAY: f64 = 0.995;
const CONF_PRIOR_W: f64 = 2.0;

/// Which draft confidence picks the window after drafting
/// (`GROUT_INKLING_CONF_WINDOW`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfWindow {
    /// The window is picked before drafting from per-position acceptance.
    Off,
    /// The draft's probability under the draft head (`q`).
    Prob,
    /// The draft's score margin over the runner-up.
    Margin,
}

impl ConfWindow {
    pub fn from_env() -> Self {
        match std::env::var("GROUT_INKLING_CONF_WINDOW").as_deref() {
            Ok("0") | Ok("off") => ConfWindow::Off,
            Ok("margin") => ConfWindow::Margin,
            Ok("q") | Ok("prob") => ConfWindow::Prob,
            _ => ConfWindow::Margin,
        }
    }

    /// Bin of a draft's confidence (`q` in [0, 1], or a margin >= 0).
    pub fn bin(self, q: f32, margin: f32) -> usize {
        let x = match self {
            ConfWindow::Margin => (1.0 + margin.max(0.0)).log2() * 4.0,
            _ => q.clamp(0.0, 1.0) * CONF_BINS as f32,
        };
        if x.is_finite() { (x as usize).min(CONF_BINS - 1) } else { CONF_BINS - 1 }
    }

    /// Prior acceptance of a bin (before it has counts).
    fn prior(self, b: usize) -> f64 {
        match self {
            ConfWindow::Prob => (b as f64 + 0.5) / CONF_BINS as f64,
            _ => ACC_PRIOR,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DraftPolicy {
    /// Seconds per unit of base (about one plain step).
    scale: f64,
    base: [f64; SIZES],
    /// Rounds (or calibration weight) behind each base.
    base_n: [f64; SIZES],
    /// Decayed accepted / tested counts per draft position (index 1..=MAX_K).
    ok: [f64; MAX_K + 1],
    tested: [f64; MAX_K + 1],
    /// Deterministic mode: costs from `FIXED_MS`, nothing timed.
    deterministic: bool,
    /// Draft-confidence windows and their per-bin acceptance counts.
    pub conf: ConfWindow,
    conf_ok: [f64; CONF_BINS],
    conf_tested: [f64; CONF_BINS],
    /// EMA of the expected tokens per second of the windows picked from
    /// confidences (what speculating earns, for the plain-step decisions).
    conf_rate: Option<f64>,
}

impl Default for DraftPolicy {
    fn default() -> Self {
        // Prior shape only (an 8-row round ~2.3 plain steps on an RTX 5090,
        // 2026-11-29); replaced by `calibrate` and by measured rounds.
        let mut base = [0.0; SIZES];
        base[0] = 1.0;
        for (k, b) in base.iter_mut().enumerate().take(MAX_K + 1).skip(1) {
            *b = 1.9 + 0.06 * k as f64;
        }
        base[NGRAM] = 3.0;
        Self {
            scale: 6.5e-3,
            base,
            base_n: [0.0; SIZES],
            ok: [0.0; MAX_K + 1],
            tested: [0.0; MAX_K + 1],
            deterministic: std::env::var("GROUT_INKLING_DETERMINISTIC").is_ok_and(|v| v == "1"),
            conf: ConfWindow::from_env(),
            conf_ok: [0.0; CONF_BINS],
            conf_tested: [0.0; CONF_BINS],
            conf_rate: None,
        }
    }
}

impl DraftPolicy {
    /// Seeds the costs from warmup timings (seconds per round, by size;
    /// `None` = not timed). `times[0]`, the plain step, sets the scale.
    pub fn calibrate(&mut self, times: &[Option<f64>; SIZES]) {
        if self.deterministic {
            return;
        }
        let Some(t0) = times[0].filter(|&t| t > 0.0) else { return };
        self.scale = t0;
        for (i, t) in times.iter().enumerate() {
            if let Some(t) = t.filter(|&t| t > 0.0) {
                self.base[i] = t / t0;
                self.base_n[i] = CALIB_W;
            }
        }
    }

    /// Expected wall time of a round of size `i` (`0..=MAX_K` drafts, or
    /// `NGRAM`).
    pub fn cost(&self, i: usize) -> f64 {
        self.scale * self.base[i]
    }

    /// Deterministic mode (see the module docs): costs from `FIXED_MS`
    /// only, from the next round on.
    pub fn set_deterministic(&mut self, on: bool) {
        self.deterministic = on;
        if on {
            self.at_depth(FIXED_DEPTHS[0] as usize);
        }
    }

    pub fn deterministic(&self) -> bool {
        self.deterministic
    }

    /// Before a round at context depth `pos`: in deterministic mode, the
    /// costs there (`FIXED_MS`); otherwise nothing (measured costs follow
    /// depth by themselves).
    pub fn at_depth(&mut self, pos: usize) {
        if !self.deterministic {
            return;
        }
        let d = (pos as f64).clamp(FIXED_DEPTHS[0], FIXED_DEPTHS[FIXED_DEPTHS.len() - 1]);
        let i = FIXED_DEPTHS.windows(2).position(|w| d <= w[1]).unwrap_or(FIXED_DEPTHS.len() - 2);
        let f = (d - FIXED_DEPTHS[i]) / (FIXED_DEPTHS[i + 1] - FIXED_DEPTHS[i]);
        let ms = |s: usize| FIXED_MS[i][s] + f * (FIXED_MS[i + 1][s] - FIXED_MS[i][s]);
        self.scale = ms(0) * 1e-3;
        for (s, b) in self.base.iter_mut().enumerate() {
            *b = ms(s) / ms(0);
        }
    }

    /// A round of size `i` took `secs` (ignored in deterministic mode).
    pub fn observe_cost(&mut self, i: usize, secs: f64) {
        if self.deterministic {
            return;
        }
        let expect = self.cost(i);
        let secs = secs.clamp(expect / CLAMP, expect * CLAMP);
        self.scale += SCALE_EMA * (secs / self.base[i] - self.scale);
        let w = if self.base_n[i] < CALIB_W { 1.0 / (self.base_n[i] + 1.0) } else { BASE_EMA };
        self.base[i] += w * (secs / self.scale - self.base[i]);
        self.base_n[i] += 1.0;
    }

    /// A DSpark round verified `k` drafts and accepted the first `m`.
    pub fn observe_accept(&mut self, k: usize, m: usize) {
        for j in 1..=k.min(m + 1) {
            self.ok[j] = self.ok[j] * ACC_DECAY + f64::from(j <= m);
            self.tested[j] = self.tested[j] * ACC_DECAY + 1.0;
        }
    }

    /// A new request: keep the costs, mostly forget the text's acceptance
    /// (all of it in deterministic mode, so a request's picks don't depend
    /// on earlier requests).
    pub fn new_request(&mut self) {
        let keep = if self.deterministic { 0.0 } else { 0.3 };
        for j in 1..=MAX_K {
            self.ok[j] *= keep;
            self.tested[j] *= keep;
        }
        if self.deterministic {
            self.conf_ok = [0.0; CONF_BINS];
            self.conf_tested = [0.0; CONF_BINS];
            self.conf_rate = None;
        }
    }

    /// Chance that draft `j` (1-based) is accepted given the earlier ones were.
    pub fn accept(&self, j: usize) -> f64 {
        (self.ok[j] + ACC_PRIOR_W * ACC_PRIOR) / (self.tested[j] + ACC_PRIOR_W)
    }

    /// Expected tokens a round verifying `k` drafts commits.
    pub fn expected(&self, k: usize) -> f64 {
        let (mut e, mut run) = (1.0, 1.0);
        for j in 1..=k {
            run *= self.accept(j);
            e += run;
        }
        e
    }

    /// The draft count with the most expected tokens per second, and that rate.
    pub fn best(&self) -> (usize, f64) {
        let (k, rate) = self.best_spec();
        if self.plain_rate() > rate { (0, self.plain_rate()) } else { (k, rate) }
    }

    /// The best window of 1..=MAX_K drafts and its tokens per second.
    pub fn best_spec(&self) -> (usize, f64) {
        (1..=MAX_K)
            .map(|k| (k, self.expected(k) / self.cost(k)))
            .fold((1, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a })
    }

    /// Chance a draft in confidence bin `b` is accepted (the earlier ones
    /// accepted).
    pub fn accept_conf(&self, b: usize) -> f64 {
        (self.conf_ok[b] + CONF_PRIOR_W * self.conf.prior(b)) / (self.conf_tested[b] + CONF_PRIOR_W)
    }

    /// After drafting: the window of `1..=bins.len()` drafts with the most
    /// expected tokens per second, from the drafts' confidence bins.
    pub fn best_conf(&self, bins: &[usize]) -> (usize, f64) {
        let (mut e, mut run) = (1.0, 1.0);
        let mut best = (1, f64::NEG_INFINITY);
        for (j, &b) in bins.iter().enumerate().take(MAX_K) {
            run *= self.accept_conf(b);
            e += run;
            let rate = e / self.cost(j + 1);
            if rate > best.1 {
                best = (j + 1, rate);
            }
        }
        best
    }

    /// The rate `best_conf` promised for a round's pick (feeds
    /// `spec_rate`).
    pub fn note_conf_rate(&mut self, rate: f64) {
        self.conf_rate = Some(self.conf_rate.map_or(rate, |r| r + 0.1 * (rate - r)));
    }

    /// Tokens per second speculating earns, for the plain-step decisions:
    /// the best window from per-position acceptance, or, with confidence
    /// windows, the recent picks' expected rate when that is higher.
    pub fn spec_rate(&self) -> f64 {
        let r = self.best_spec().1;
        match self.conf_rate {
            Some(c) if self.conf != ConfWindow::Off => r.max(c),
            _ => r,
        }
    }

    /// A round verified the drafts of `bins` and accepted the first `m`.
    pub fn observe_conf(&mut self, bins: &[usize], m: usize) {
        for (j, &b) in bins.iter().enumerate().take(m + 1) {
            self.conf_ok[b] = self.conf_ok[b] * CONF_DECAY + f64::from(j < m);
            self.conf_tested[b] = self.conf_tested[b] * CONF_DECAY + 1.0;
        }
    }

    /// Tokens per second of plain steps.
    pub fn plain_rate(&self) -> f64 {
        1.0 / self.cost(0)
    }

    /// Before a probe: weigh the old acceptance as `keep` rounds' worth at
    /// most, so the probe's rounds decide.
    pub fn forget(&mut self, keep: f64) {
        for j in 1..=MAX_K {
            if self.tested[j] > keep {
                let f = keep / self.tested[j];
                self.ok[j] *= f;
                self.tested[j] *= f;
            }
        }
    }

    /// Tokens per second of a 16-row n-gram round expected to commit `tokens`.
    pub fn ngram_rate(&self, tokens: f64) -> f64 {
        tokens / self.cost(NGRAM)
    }

    /// `(expected tokens, ms)` per size, for logs.
    pub fn table(&self) -> String {
        (0..=MAX_K)
            .map(|k| format!("{k}:{:.2}/{:.1}", self.expected(k), self.cost(k) * 1e3))
            .chain(std::iter::once(format!("ng:{:.1}", self.cost(NGRAM) * 1e3)))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calibrated() -> DraftPolicy {
        let mut p = DraftPolicy::default();
        let mut t = [None; SIZES];
        t[0] = Some(6.5e-3);
        for (k, x) in t.iter_mut().enumerate().take(MAX_K + 1).skip(1) {
            *x = Some(10e-3 + 0.7e-3 * k as f64);
        }
        p.calibrate(&t);
        p
    }

    #[test]
    fn high_acceptance_picks_the_whole_block() {
        let mut p = calibrated();
        for _ in 0..30 {
            p.observe_accept(MAX_K, MAX_K);
        }
        assert_eq!(p.best().0, MAX_K);
    }

    #[test]
    fn low_acceptance_picks_short_windows_or_plain() {
        let mut p = calibrated();
        for _ in 0..30 {
            p.observe_accept(MAX_K, 0);
        }
        assert_eq!(p.best().0, 0, "{}", p.table());
        let mut p = calibrated();
        // Position 1 accepted 90%, later ones rarely.
        for i in 0..40 {
            p.observe_accept(MAX_K, usize::from(i % 10 < 9));
        }
        let k = p.best().0;
        assert!((1..=2).contains(&k), "k {k}: {}", p.table());
    }

    #[test]
    fn deterministic_costs_ignore_timings() {
        let mut p = calibrated();
        p.set_deterministic(true);
        p.at_depth(30000);
        let before = p.table();
        p.calibrate(&[Some(1.0); SIZES]);
        for i in 0..SIZES {
            p.observe_cost(i, 0.5);
        }
        assert_eq!(p.table(), before);
        // Interpolated between the 16K and 58K rows, clamped past the ends.
        let ms0 = p.cost(0) * 1e3;
        assert!(ms0 > FIXED_MS[1][0] && ms0 < FIXED_MS[2][0], "{ms0}");
        p.at_depth(10);
        assert!((p.cost(NGRAM) * 1e3 - FIXED_MS[0][NGRAM]).abs() < 1e-9);
        p.at_depth(1 << 22);
        assert!((p.cost(MAX_K) * 1e3 - FIXED_MS[3][MAX_K]).abs() < 1e-9);
        // The whole block on copies, plain on prose, as with measured costs.
        for _ in 0..30 {
            p.observe_accept(MAX_K, MAX_K);
        }
        assert_eq!(p.best().0, MAX_K);
        p.new_request();
        for _ in 0..30 {
            p.observe_accept(MAX_K, 0);
        }
        assert_eq!(p.best().0, 0, "{}", p.table());
    }

    #[test]
    fn confidence_windows_follow_the_bins() {
        let mut p = calibrated();
        p.conf = ConfWindow::Margin;
        let (hi, lo) = (ConfWindow::Margin.bin(0.0, 20.0), ConfWindow::Margin.bin(0.0, 0.1));
        assert!(hi > lo);
        for _ in 0..200 {
            p.observe_conf(&[hi; MAX_K], MAX_K);
            p.observe_conf(&[lo, lo], 0);
        }
        // Confident drafts: the whole block; a doubtful first draft: one.
        assert_eq!(p.best_conf(&[hi; MAX_K]).0, MAX_K);
        assert_eq!(p.best_conf(&[lo; MAX_K]).0, 1);
        // Confident until the third draft: stop before it.
        let mut bins = [hi; MAX_K];
        bins[2..].fill(lo);
        assert_eq!(p.best_conf(&bins).0, 2);
        // The picks' rate feeds the plain decision.
        let r = p.best_conf(&[hi; MAX_K]).1;
        p.note_conf_rate(r);
        assert!(p.spec_rate() >= r * 0.999);
    }

    #[test]
    fn costs_follow_measurements() {
        let mut p = calibrated();
        // Everything gets 2x slower (deeper context): sizes never measured
        // follow the scale.
        for _ in 0..60 {
            p.observe_cost(3, 2.0 * (10e-3 + 2.1e-3));
        }
        assert!((p.cost(3) / 24.2e-3 - 1.0).abs() < 0.05, "{}", p.cost(3));
        assert!((p.cost(7) / (2.0 * 14.9e-3) - 1.0).abs() < 0.1, "{}", p.cost(7));
    }
}
