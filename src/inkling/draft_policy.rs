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
//! tokens are the same whichever it picks (see `dspark.rs`, Sampling).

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
        }
    }
}

impl DraftPolicy {
    /// Seeds the costs from warmup timings (seconds per round, by size;
    /// `None` = not timed). `times[0]`, the plain step, sets the scale.
    pub fn calibrate(&mut self, times: &[Option<f64>; SIZES]) {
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

    /// A round of size `i` took `secs`.
    pub fn observe_cost(&mut self, i: usize, secs: f64) {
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

    /// A new request: keep the costs, mostly forget the text's acceptance.
    pub fn new_request(&mut self) {
        for j in 1..=MAX_K {
            self.ok[j] *= 0.3;
            self.tested[j] *= 0.3;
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
