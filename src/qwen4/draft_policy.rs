//! How many chained MTP drafts to verify each round (0..=3; 0 is a plain
//! step), ported from Inkling's `draft_policy.rs` (PLAN_NEXT §S.4). Owner:
//! lead.
//!
//! The pick maximizes expected committed tokens per second of round time:
//!
//! - Tokens: `E(k) = 1 + a_1 + a_1 a_2 + ... + a_1 .. a_k`, with `a_j` the
//!   running chance that draft `j` is accepted given drafts `1..j` were
//!   (decayed counts per depth, shrunk towards a prior).
//! - Cost: the measured wall time of a round of that size (MTP extend +
//!   `k − 1` chained draft steps + verify of `k + 1` rows; a `k = 0` round
//!   is a one-row verify + the MTP extend), as `scale * base[k]`. Every
//!   round updates the scale (all sizes follow depth); a size's own rounds
//!   update its base (its shape relative to the others). Sizes never timed
//!   keep a prior shape.
//!
//! Depths past the chosen window are never observed, so every
//! `EXPLORE_ROUNDS` rounds the window grows by one. Plain rounds observe
//! nothing, so they come in runs (16, doubling to 256 while probes keep
//! losing), each followed by a probe of `PROBE_ROUNDS` rounds (`PROBE_KS`)
//! that decides between speculation and another run. The policy only picks
//! what to verify: the committed tokens are the same whichever it picks,
//! up to the verify path's rounding (`engine_spec.rs`).
//!
//! # Deterministic mode
//! `--deterministic` (`GROUT_QWEN4_DETERMINISTIC=1`,
//! [`DraftPolicy::set_deterministic`]) prices rounds from [`FIXED_MS`] (a
//! static table by context depth) and never reads a clock: no measured
//! rounds, no plain refresh steps, each request starts from the prior
//! acceptance. Every decision is then a function of the depth and the
//! acceptance counts, which follow the committed tokens, so the output is a
//! function of the request and its seed.

/// Deepest chained draft.
pub const MAX_K: usize = super::mtp::K_MAX;
const SIZES: usize = MAX_K + 1;

/// Acceptance counts decay by this per observation of a depth.
const ACC_DECAY: f64 = 0.9;
/// Prior acceptance per depth and its weight (pseudo-observations).
const ACC_PRIOR: f64 = 0.6;
const ACC_PRIOR_W: f64 = 1.0;
/// Weight of the scale's EMA, and of a base's once it has `CALIB_W` rounds
/// behind it (before that, the mean of its rounds).
const SCALE_EMA: f64 = 0.1;
const BASE_EMA: f64 = 0.02;
const CALIB_W: f64 = 4.0;
/// Round times outside `[1/CLAMP, CLAMP]` times the expected cost are
/// clamped (desktop hiccups, first-use JIT).
const CLAMP: f64 = 2.5;
/// Rounds between exploration rounds (window + 1).
pub const EXPLORE_ROUNDS: usize = 8;
/// Plain runs: rounds before the first probe, and the most between probes.
pub const PLAIN_MIN: usize = 16;
pub const PLAIN_MAX: usize = 256;
/// A probe: this many full-depth rounds after a plain run, on acceptance
/// counts cut to `PROBE_KEEP` rounds' worth.
pub const PROBE_ROUNDS: usize = 4;
/// Draft depths of a probe's rounds (last first: full depth first, its
/// cost hidden by the stash flush, then 2, 1, full depth): full depth twice and
/// each shorter window once, so every size's own cost gets measured (sizes
/// the policy never picks otherwise keep their prior shape; after a verify
/// kernel change that prior can be far off).
const PROBE_KS: [usize; PROBE_ROUNDS] = [MAX_K, 1, MAX_K - 1, MAX_K];
pub const PROBE_KEEP: f64 = 2.0;
/// Plain rounds start only when they beat the best window by this factor.
pub const PLAIN_MARGIN: f64 = 1.03;
/// Every `PLAIN_REFRESH` speculative rounds, one plain round re-measures the
/// plain cost when it is within `PLAIN_REFRESH_NEAR` of winning.
pub const PLAIN_REFRESH: usize = 64;
pub const PLAIN_REFRESH_NEAR: f64 = 0.85;

/// Deterministic mode's round costs (ms; k = 0..=3) at the depths of
/// `FIXED_DEPTHS`, interpolated linearly (clamped at the ends), and the
/// adaptive mode's prior shape (row 0). Only ratios matter to the picks.
/// Row 0: `examples/qwen4_spec` fixed-k round times (draft + verify, llama
/// prompts, RTX 5090, nvfp4+fp8, M2's verify kernels =
/// `GROUT_QWEN4_SIMT_VERIFY=all`, 2026-12-06); deeper rows scaled by the
/// plain decode ratio (Phase N tg at 32K / 128K). Without the cuda-oxide PTX
/// (generic verify, k >= 1 about 8-9 ms) the table is optimistic for k >= 1:
/// speed only. Re-bake when the verify or draft kernels change. Re-baked
/// 2026-12-06 (S2) for the 64K hot draft head + NVFP4 draft cache (was
/// 3.30 / 4.41 / 5.46 / 6.26 with the full head).
pub const FIXED_DEPTHS: [f64; 3] = [2000.0, 32000.0, 128000.0];
pub const FIXED_MS: [[f64; SIZES]; 3] = [[3.27, 3.92, 4.91, 5.65], [3.59, 4.30, 5.39, 6.20], [3.70, 4.43, 5.55, 6.38]];

#[derive(Debug, Clone)]
pub struct DraftPolicy {
    /// Seconds per unit of base (about one plain round).
    scale: f64,
    base: [f64; SIZES],
    base_n: [f64; SIZES],
    /// Decayed accepted / tested counts per draft depth (index 1..=MAX_K).
    ok: [f64; MAX_K + 1],
    tested: [f64; MAX_K + 1],
    deterministic: bool,
    // Round-picking state (`next_k`).
    since_explore: usize,
    plain_left: usize,
    plain_run: usize,
    probe_left: usize,
    since_plain: usize,
}

impl Default for DraftPolicy {
    fn default() -> Self {
        let mut p = Self {
            scale: 3.3e-3,
            base: [0.0; SIZES],
            base_n: [0.0; SIZES],
            ok: [0.0; MAX_K + 1],
            tested: [0.0; MAX_K + 1],
            deterministic: std::env::var("GROUT_QWEN4_DETERMINISTIC").is_ok_and(|v| v == "1"),
            since_explore: 0,
            plain_left: 0,
            plain_run: PLAIN_MIN,
            probe_left: 0,
            since_plain: 0,
        };
        // Prior shape: the first row of the fixed table.
        for s in 0..SIZES {
            p.base[s] = FIXED_MS[0][s] / FIXED_MS[0][0];
        }
        if p.deterministic {
            p.at_depth(FIXED_DEPTHS[0] as usize);
        }
        p
    }
}

/// What a round does (`DraftPolicy::next_k`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pick {
    /// Drafts to verify (0 = plain round).
    pub k: usize,
    /// A probe round (full depth, after a plain run).
    pub probe: bool,
}

impl DraftPolicy {
    /// Seeds the costs from timings (seconds per round, by size; `None` =
    /// not timed). `times[0]` sets the scale.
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

    pub fn cost(&self, k: usize) -> f64 {
        self.scale * self.base[k]
    }

    pub fn set_deterministic(&mut self, on: bool) {
        self.deterministic = on;
        if on {
            self.at_depth(FIXED_DEPTHS[0] as usize);
        }
    }

    pub fn deterministic(&self) -> bool {
        self.deterministic
    }

    /// Before a round at depth `pos`: deterministic mode takes the costs
    /// there (`FIXED_MS`); otherwise nothing.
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

    /// A round of size `k` took `secs` (ignored in deterministic mode).
    pub fn observe_cost(&mut self, k: usize, secs: f64) {
        if self.deterministic {
            return;
        }
        let expect = self.cost(k);
        let secs = secs.clamp(expect / CLAMP, expect * CLAMP);
        self.scale += SCALE_EMA * (secs / self.base[k] - self.scale);
        let w = if self.base_n[k] < CALIB_W { 1.0 / (self.base_n[k] + 1.0) } else { BASE_EMA };
        self.base[k] += w * (secs / self.scale - self.base[k]);
        self.base_n[k] += 1.0;
    }

    /// A round verified `k` drafts and accepted the first `m`.
    pub fn observe_accept(&mut self, k: usize, m: usize) {
        for j in 1..=k.min(m + 1) {
            self.ok[j] = self.ok[j] * ACC_DECAY + f64::from(j <= m);
            self.tested[j] = self.tested[j] * ACC_DECAY + 1.0;
        }
    }

    /// A new request: keep the costs, mostly forget the acceptance (all of
    /// it in deterministic mode), restart the round picker but keep the
    /// plain-run length (probes that kept losing stay rare across requests).
    pub fn new_request(&mut self) {
        let keep = if self.deterministic { 0.0 } else { 0.3 };
        for j in 1..=MAX_K {
            self.ok[j] *= keep;
            self.tested[j] *= keep;
        }
        if self.deterministic {
            self.plain_run = PLAIN_MIN;
        }
        (self.since_explore, self.plain_left, self.probe_left, self.since_plain) = (0, 0, 0, 0);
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

    /// The best window of 1..=MAX_K drafts and its tokens per second.
    pub fn best_spec(&self) -> (usize, f64) {
        (1..=MAX_K)
            .map(|k| (k, self.expected(k) / self.cost(k)))
            .fold((1, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a })
    }

    pub fn plain_rate(&self) -> f64 {
        1.0 / self.cost(0)
    }

    /// The draft count with the most expected tokens per second.
    pub fn best(&self) -> (usize, f64) {
        let (k, rate) = self.best_spec();
        if self.plain_rate() > rate { (0, self.plain_rate()) } else { (k, rate) }
    }

    /// Weigh the old acceptance as `keep` rounds' worth at most.
    pub fn forget(&mut self, keep: f64) {
        for j in 1..=MAX_K {
            if self.tested[j] > keep {
                let f = keep / self.tested[j];
                self.ok[j] *= f;
                self.tested[j] *= f;
            }
        }
    }

    /// The next round at depth `pos`: plain runs, probes, exploration and
    /// the best window (Inkling's loop logic).
    pub fn next_k(&mut self, pos: usize) -> Pick {
        self.at_depth(pos);
        let (k_spec, spec_rate) = self.best_spec();
        if self.plain_left > 0 {
            self.plain_left -= 1;
            if self.plain_left == 0 {
                self.probe_left = PROBE_ROUNDS;
                self.forget(PROBE_KEEP);
            }
            return Pick { k: 0, probe: false };
        }
        if self.probe_left > 0 {
            self.probe_left -= 1;
            let k = PROBE_KS[self.probe_left];
            if self.probe_left == 0 {
                if self.plain_rate() > spec_rate {
                    self.plain_run = (self.plain_run * 2).min(PLAIN_MAX);
                    self.plain_left = self.plain_run;
                } else {
                    self.plain_run = PLAIN_MIN;
                }
            }
            return Pick { k, probe: true };
        }
        if self.plain_rate() > spec_rate * PLAIN_MARGIN {
            self.plain_left = self.plain_run - 1;
            if self.plain_left == 0 {
                self.probe_left = PROBE_ROUNDS;
            }
            return Pick { k: 0, probe: false };
        }
        if self.since_plain >= PLAIN_REFRESH && !self.deterministic && self.plain_rate() > spec_rate * PLAIN_REFRESH_NEAR {
            self.since_plain = 0;
            return Pick { k: 0, probe: false };
        }
        self.since_explore += 1;
        self.since_plain += 1;
        if self.since_explore >= EXPLORE_ROUNDS && k_spec < MAX_K {
            self.since_explore = 0;
            return Pick { k: k_spec + 1, probe: false };
        }
        Pick { k: k_spec, probe: false }
    }

    /// `(expected tokens, ms)` per size, for logs.
    pub fn table(&self) -> String {
        (0..=MAX_K).map(|k| format!("{k}:{:.2}/{:.2}", self.expected(k), self.cost(k) * 1e3)).collect::<Vec<_>>().join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calibrated() -> DraftPolicy {
        let mut p = DraftPolicy { deterministic: false, ..DraftPolicy::default() };
        p.calibrate(&[Some(3.7e-3), Some(5.3e-3), Some(5.9e-3), Some(6.5e-3)]);
        p
    }

    #[test]
    fn high_acceptance_picks_full_depth() {
        let mut p = calibrated();
        for _ in 0..30 {
            p.observe_accept(MAX_K, MAX_K);
        }
        assert_eq!(p.best().0, MAX_K, "{}", p.table());
    }

    #[test]
    fn low_acceptance_goes_plain_then_probes() {
        let mut p = calibrated();
        for _ in 0..30 {
            p.observe_accept(MAX_K, 0);
        }
        assert_eq!(p.best().0, 0, "{}", p.table());
        let picks: Vec<Pick> = (0..PLAIN_MIN + PROBE_ROUNDS).map(|_| p.next_k(1000)).collect();
        assert!(picks[..PLAIN_MIN].iter().all(|x| x.k == 0), "{picks:?}");
        assert!(picks[PLAIN_MIN..].iter().all(|x| x.k >= 1 && x.probe), "{picks:?}");
        assert!(picks[PLAIN_MIN..].iter().filter(|x| x.k == MAX_K).count() >= 2, "{picks:?}");
    }

    #[test]
    fn deterministic_costs_ignore_timings() {
        let mut p = calibrated();
        p.set_deterministic(true);
        p.at_depth(16000);
        let before = p.table();
        p.calibrate(&[Some(1.0); SIZES]);
        for i in 0..SIZES {
            p.observe_cost(i, 0.5);
        }
        assert_eq!(p.table(), before);
        p.at_depth(10);
        assert!((p.cost(MAX_K) * 1e3 - FIXED_MS[0][MAX_K]).abs() < 1e-9);
    }
}
