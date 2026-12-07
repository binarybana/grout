//! Speculative round shape (ported from Inkling's `draft_policy.rs`,
//! PLAN_NEXT §S.4, reworked in P7, TODO.md "P7: draft policy"): plain or
//! speculative, then, as the drafts land, how many chained MTP drafts to
//! make (`kd <= MAX_K`) and how many of them to verify (`kv <= kd`). Owner:
//! lead.
//!
//! Each draft comes with its confidence (the draft head's softmax
//! probability of its token), which predicts acceptance well (depth 2: 15%
//! accepted below 0.3, 99% above 0.99). `P_j`, the chance that drafts
//! `1..=j` are all accepted, is the product of the calibrated confidences
//! (per depth and confidence bin: decayed acceptance counts over a measured
//! prior, `CAL_PRIOR`). With `R` the rate to beat (tokens per second: the
//! realised rate of speculative rounds, or plain decoding's if higher):
//!
//! - **Verify draft j (`keep`)** while `P_j >= R * vrow_j`, its marginal
//!   verify cost (the first draft that fails ends the round's drafts).
//! - **Draft step j + 1 (`more`)** when `P_j * a_{j+1} >= R * (draft step +
//!   vrow_{j+1})`, with `a_{j+1}` the next draft's acceptance before its
//!   confidence is known (`NEXT_ACC`). A draft step is cheap (~0.18 ms at
//!   d0) next to a verify row (0.54 / 0.84 / 0.55 ms for rows 1 / 2 / 3), so
//!   the host decides each step as its predecessor lands (one launch gap,
//!   ~10-20 us) instead of committing to a depth up front.
//! - **Cost**: the measured wall time of a round, as `scale * shape`: a
//!   full round (`kd = kv = k`) is `base[k]` (every round updates the
//!   scale, a size's own full rounds its base); a dropped row saves
//!   `FIXED_VROW[j]` (a static shape).
//! - **Plain rounds** when the realised rate falls below plain decoding's.
//!   They observe nothing, so they come in runs (16, doubling to 256 while
//!   probes keep losing), each followed by a probe of `PROBE_ROUNDS`
//!   speculative rounds that decides between speculation and another run.
//!
//! The policy only picks what to draft and verify: the committed tokens
//! are the same whichever it picks (verify rows are bit-identical to plain
//! decode, `engine_spec.rs`).
//!
//! # Deterministic mode
//! `--deterministic` (`GROUT_QWEN4_DETERMINISTIC=1`,
//! [`DraftPolicy::set_deterministic`]) prices rounds from [`FIXED_MS`] (a
//! static table by context depth) and never reads a clock: no measured
//! rounds, no plain refresh steps, each request starts from the priors
//! (calibration, rate). Every decision is then a function of the depth, the
//! draft confidences and the acceptance, which follow the committed tokens,
//! so the picks are a function of the request and its seed.

/// Deepest chained draft.
pub const MAX_K: usize = super::mtp::K_MAX;
const SIZES: usize = MAX_K + 1;

/// The realised rate (committed tokens per modelled second of speculative
/// rounds) decays by this per round.
const RATE_DECAY: f64 = 0.95;
/// Its prior: this many rounds' worth of `RATE_PRIOR_TOK` tokens per full
/// k = 1 round.
const RATE_PRIOR_W: f64 = 2.0;
const RATE_PRIOR_TOK: f64 = 1.8;
/// Chance that the next draft is accepted before its confidence is known
/// (index j: draft j given drafts `1..j` were), for the decision to draft it.
const NEXT_ACC: [f64; SIZES] = [0.0, 0.8, 0.55, 0.4];
/// Learned per depth: an EMA (this decay per drafted round) of the
/// calibrated confidence of drafts made at that depth, relaxing toward
/// `NEXT_ACC` by this fraction per round that did not draft it.
const NEXT_ACC_DECAY: f64 = 0.9;
const NEXT_ACC_RELAX: f64 = 0.02;
/// Confidence calibration: bin edges, the measured acceptance per depth
/// and bin (greedy, code / chat / prose, 18-prompt set + llama.cpp + bench
/// prompts, 64K hot head, 2026-12-06), its weight (pseudo-observations)
/// and the decay of a bin's counts per observation.
const CAL_EDGES: [f32; 7] = [0.3, 0.5, 0.7, 0.85, 0.93, 0.97, 0.99];
const CAL_BINS: usize = CAL_EDGES.len() + 1;
const CAL_PRIOR: [[f64; CAL_BINS]; MAX_K] = [
    [0.16, 0.35, 0.55, 0.72, 0.84, 0.92, 0.98, 0.998],
    [0.15, 0.32, 0.45, 0.58, 0.73, 0.85, 0.89, 0.99],
    [0.12, 0.25, 0.38, 0.56, 0.58, 0.71, 0.70, 0.85],
];
const CAL_W: f64 = 8.0;
const CAL_DECAY: f64 = 0.995;
/// Weight of the scale's EMA, and of a base's once it has `CALIB_W` rounds
/// behind it (before that, the mean of its rounds).
const SCALE_EMA: f64 = 0.1;
const BASE_EMA: f64 = 0.02;
const CALIB_W: f64 = 4.0;
/// Round times outside `[1/CLAMP, CLAMP]` times the expected cost are
/// clamped (desktop hiccups, first-use JIT).
const CLAMP: f64 = 2.5;
/// Plain runs: rounds before the first probe, and the most between probes.
pub const PLAIN_MIN: usize = 16;
pub const PLAIN_MAX: usize = 256;
/// A probe: this many speculative rounds after a plain run, on a rate
/// estimate cut to `PROBE_KEEP` rounds' worth.
pub const PROBE_ROUNDS: usize = 4;
pub const PROBE_KEEP: f64 = 2.0;
/// Rate estimate kept across requests (rounds' worth).
const REQUEST_KEEP: f64 = 4.0;
/// Plain rounds start only when they beat speculation by this factor.
pub const PLAIN_MARGIN: f64 = 1.03;
/// Every `PLAIN_REFRESH` speculative rounds, one plain round re-measures the
/// plain cost when it is within `PLAIN_REFRESH_NEAR` of winning.
pub const PLAIN_REFRESH: usize = 64;
pub const PLAIN_REFRESH_NEAR: f64 = 0.85;

/// Deterministic mode's full-round costs (ms; k = 0..=3 drafts made and
/// verified) at the depths of `FIXED_DEPTHS`, interpolated linearly
/// (clamped at the ends), and the adaptive mode's prior shape (row 0).
/// Only ratios matter to the picks. Row 0: fixed-k round times (RTX 5090,
/// nvfp4+fp8 trunk + draft cache, 64K hot draft head, M2's verify kernels,
/// 2026-12-06); deeper rows scaled by the plain decode ratio (Phase N tg at
/// 32K / 128K). Without the cuda-oxide PTX (generic verify, k >= 1 about
/// 8-9 ms) the table is optimistic for k >= 1: speed only. Re-bake when the
/// verify or draft kernels change.
pub const FIXED_DEPTHS: [f64; 3] = [2000.0, 32000.0, 128000.0];
pub const FIXED_MS: [[f64; SIZES]; 3] = [[3.27, 3.92, 4.91, 5.65], [3.59, 4.30, 5.39, 6.20], [3.70, 4.43, 5.55, 6.38]];
/// What dropping verify row `j` (draft `j`, 1-based; index 0 unused) saves,
/// relative to the plain round (`FIXED_MS[.][0]`): the verify's marginal
/// row cost (`qwen4_bench --spec --arms`, fixed k with extra unverified
/// draft steps, d0: rows 1 / 2 / 3 = 0.54 / 0.84 / 0.55 ms; t = 3 runs the 2-
/// and 1-token GEMV variants, so row 2 is the dear one).
pub const FIXED_VROW: [f64; SIZES] = [0.0, 0.165, 0.257, 0.168];

#[derive(Debug, Clone)]
pub struct DraftPolicy {
    /// Seconds per unit of base (about one plain round).
    scale: f64,
    base: [f64; SIZES],
    base_n: [f64; SIZES],
    /// Calibration counts per depth (index j − 1) and confidence bin.
    cal_ok: [[f64; CAL_BINS]; MAX_K],
    cal_n: [[f64; CAL_BINS]; MAX_K],
    /// Decayed committed tokens and modelled seconds of speculative rounds.
    rate_tok: f64,
    rate_s: f64,
    /// Expected acceptance of draft j before its confidence is read: mean
    /// calibrated confidence of recent drafts at depth j (index j >= 2).
    next_acc: [f64; SIZES],
    deterministic: bool,
    // Round state (`next_k` .. `observe`).
    /// Rate the round's rows must beat (tokens per second).
    round_rate: f64,
    /// `P_j` of the last kept draft, and the confidences read (index j).
    round_p: f64,
    round_conf: [f32; SIZES],
    // Round-picking state (`next_k`).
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
            cal_ok: [[0.0; CAL_BINS]; MAX_K],
            cal_n: [[0.0; CAL_BINS]; MAX_K],
            rate_tok: 0.0,
            rate_s: 0.0,
            next_acc: NEXT_ACC,
            deterministic: std::env::var("GROUT_QWEN4_DETERMINISTIC").is_ok_and(|v| v == "1"),
            round_rate: 0.0,
            round_p: 1.0,
            round_conf: [0.0; SIZES],
            plain_left: 0,
            plain_run: PLAIN_MIN,
            probe_left: 0,
            since_plain: 0,
        };
        // Prior shape: the first row of the fixed table, trusted as
        // `CALIB_W` rounds (a first round that compiled or captured
        // something must not set a size's cost alone).
        for s in 0..SIZES {
            p.base[s] = FIXED_MS[0][s] / FIXED_MS[0][0];
            p.base_n[s] = CALIB_W;
        }
        if p.deterministic {
            p.at_depth(FIXED_DEPTHS[0] as usize);
        }
        p.reset_rate(0.0);
        p
    }
}

/// What a round does (`DraftPolicy::next_k`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pick {
    /// The most drafts to make (0 = plain round); `more` / `keep` decide
    /// as they land.
    pub k: usize,
    /// A probe round (after a plain run).
    pub probe: bool,
}

fn cal_bin(conf: f32) -> usize {
    CAL_EDGES.iter().take_while(|&&e| conf >= e).count()
}

impl DraftPolicy {
    /// Seeds the costs from timings (seconds per full round, by size;
    /// `None` = not timed). `times[0]` sets the scale.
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

    /// Seconds of a round drafting `kd` and verifying `kv <= kd` drafts.
    pub fn cost(&self, kd: usize, kv: usize) -> f64 {
        let saved: f64 = FIXED_VROW[kv + 1..=kd].iter().sum();
        self.scale * (self.base[kd] - saved)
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

    /// A round of `kd` drafts, `kv` verified, took `secs` (ignored in
    /// deterministic mode). Partial rounds move the scale only.
    fn observe_cost(&mut self, kd: usize, kv: usize, secs: f64) {
        if self.deterministic {
            return;
        }
        let expect = self.cost(kd, kv);
        let secs = secs.clamp(expect / CLAMP, expect * CLAMP);
        let shape = expect / self.scale;
        self.scale += SCALE_EMA * (secs / shape - self.scale);
        if kv == kd {
            let w = if self.base_n[kd] < CALIB_W { 1.0 / (self.base_n[kd] + 1.0) } else { BASE_EMA };
            self.base[kd] += w * (secs / self.scale - self.base[kd]);
            self.base_n[kd] += 1.0;
        }
    }

    /// Calibrated chance that draft `j` (1-based) is accepted given drafts
    /// `1..j` were, from its confidence.
    pub fn calib(&self, j: usize, conf: f32) -> f64 {
        let (d, b) = (j - 1, cal_bin(conf));
        (self.cal_ok[d][b] + CAL_W * CAL_PRIOR[d][b]) / (self.cal_n[d][b] + CAL_W)
    }

    /// Whether to verify draft `j` (called for j = 1, 2, .. as the drafts
    /// land, until it says no) given its confidence.
    pub fn keep(&mut self, j: usize, conf: f32) -> bool {
        self.round_conf[j] = conf;
        let p = self.round_p * self.calib(j, conf);
        let keep = p >= self.round_rate * self.scale * FIXED_VROW[j];
        if keep {
            self.round_p = p;
        }
        keep
    }

    /// Whether to draft step `j + 1` after draft `j` was kept.
    pub fn more(&self, j: usize) -> bool {
        if j >= MAX_K {
            return false;
        }
        let step = self.cost(j + 1, j) - self.cost(j, j);
        self.round_p * self.next_acc[j + 1] >= self.round_rate * (step + self.scale * FIXED_VROW[j + 1])
    }

    /// Realised rate of speculative rounds (tokens per second).
    pub fn spec_rate(&self) -> f64 {
        self.rate_tok / self.rate_s
    }

    /// Rate estimate scaled by `keep`, plus the prior.
    fn reset_rate(&mut self, keep: f64) {
        self.rate_tok = self.rate_tok * keep + RATE_PRIOR_W * RATE_PRIOR_TOK;
        self.rate_s = self.rate_s * keep + RATE_PRIOR_W * self.cost(1, 1);
    }

    /// The round's outcome: `kd` drafts made, `kv` verified, the first `n`
    /// accepted; `secs` its wall time (`None`: not a cost sample).
    pub fn observe(&mut self, kd: usize, kv: usize, n: usize, secs: Option<f64>) {
        if let Some(s) = secs {
            self.observe_cost(kd, kv, s);
        }
        if kd == 0 {
            return;
        }
        // Calibration: drafts verified with every earlier one accepted.
        for j in 1..=kv.min(n + 1) {
            let (d, b) = (j - 1, cal_bin(self.round_conf[j]));
            self.cal_ok[d][b] = self.cal_ok[d][b] * CAL_DECAY + f64::from(j <= n);
            self.cal_n[d][b] = self.cal_n[d][b] * CAL_DECAY + 1.0;
        }
        for j in 2..=MAX_K {
            self.next_acc[j] = if j <= kd {
                self.next_acc[j] * NEXT_ACC_DECAY + (1.0 - NEXT_ACC_DECAY) * self.calib(j, self.round_conf[j])
            } else {
                self.next_acc[j] + NEXT_ACC_RELAX * (NEXT_ACC[j] - self.next_acc[j])
            };
        }
        self.rate_tok = self.rate_tok * RATE_DECAY + (1 + n) as f64;
        self.rate_s = self.rate_s * RATE_DECAY + self.cost(kd, kv);
    }

    /// A new request: keep the costs and calibration, mostly forget the
    /// rate (all of it, and the calibration, in deterministic mode),
    /// restart the round picker but keep the plain-run length (probes that
    /// kept losing stay rare across requests).
    pub fn new_request(&mut self) {
        if self.deterministic {
            self.next_acc = NEXT_ACC;
            self.cal_ok = [[0.0; CAL_BINS]; MAX_K];
            self.cal_n = [[0.0; CAL_BINS]; MAX_K];
            self.plain_run = PLAIN_MIN;
            self.rate_tok = 0.0;
            self.rate_s = 0.0;
            self.reset_rate(0.0);
        } else {
            self.forget(REQUEST_KEEP);
        }
        (self.plain_left, self.probe_left, self.since_plain) = (0, 0, 0);
    }

    pub fn plain_rate(&self) -> f64 {
        1.0 / self.cost(0, 0)
    }

    /// Plain (0) or speculative (`MAX_K`) by the current rates, and the
    /// better rate.
    pub fn best(&self) -> (usize, f64) {
        if self.plain_rate() > self.spec_rate() { (0, self.plain_rate()) } else { (MAX_K, self.spec_rate()) }
    }

    /// Weigh the rate estimate as `keep` rounds' worth at most.
    pub fn forget(&mut self, keep: f64) {
        let w = self.rate_s / self.cost(1, 1);
        if w > keep {
            let f = keep / w;
            self.rate_tok *= f;
            self.rate_s *= f;
        }
    }

    /// The next round at depth `pos`: plain runs and probes (Inkling's loop
    /// logic); a speculative round may draft up to `MAX_K`.
    pub fn next_k(&mut self, pos: usize) -> Pick {
        self.at_depth(pos);
        let spec_rate = self.spec_rate();
        self.round_rate = spec_rate.max(self.plain_rate());
        self.round_p = 1.0;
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
            if self.probe_left == 0 {
                if self.plain_rate() > spec_rate {
                    self.plain_run = (self.plain_run * 2).min(PLAIN_MAX);
                    self.plain_left = self.plain_run;
                } else {
                    self.plain_run = PLAIN_MIN;
                }
            }
            return Pick { k: MAX_K, probe: true };
        }
        if self.plain_rate() > spec_rate * PLAIN_MARGIN {
            self.plain_left = self.plain_run - 1;
            if self.plain_left == 0 {
                self.probe_left = PROBE_ROUNDS;
            }
            return Pick { k: 0, probe: false };
        }
        if self.since_plain >= PLAIN_REFRESH
            && !self.deterministic
            && self.plain_rate() > spec_rate * PLAIN_REFRESH_NEAR
        {
            self.since_plain = 0;
            return Pick { k: 0, probe: false };
        }
        self.since_plain += 1;
        Pick { k: MAX_K, probe: false }
    }

    /// Rates (t/s) and full-round costs (ms), for logs.
    pub fn table(&self) -> String {
        let ms: Vec<String> = (0..=MAX_K).map(|k| format!("{:.2}", self.cost(k, k) * 1e3)).collect();
        format!("spec {:.0} t/s, plain {:.0} t/s, ms {}", self.spec_rate(), self.plain_rate(), ms.join("/"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calibrated() -> DraftPolicy {
        let mut p = DraftPolicy { deterministic: false, ..DraftPolicy::default() };
        p.calibrate(&[Some(3.3e-3), Some(3.9e-3), Some(4.9e-3), Some(5.6e-3)]);
        p
    }

    /// One round through the policy with these confidences and outcome
    /// (accepted run `n`): returns (kd, kv).
    fn round(p: &mut DraftPolicy, confs: &[f32], n: usize) -> (usize, usize) {
        let max = p.next_k(1000).k;
        let (mut kd, mut kv) = (0, 0);
        while kd < max {
            kd += 1;
            if !p.keep(kd, confs[kd - 1]) {
                break;
            }
            kv = kd;
            if !p.more(kd) {
                break;
            }
        }
        p.observe(kd, kv, n.min(kv), None);
        (kd, kv)
    }

    #[test]
    fn confident_accepted_drafts_go_full_depth() {
        let mut p = calibrated();
        for _ in 0..40 {
            round(&mut p, &[1.0, 1.0, 1.0], MAX_K);
        }
        assert_eq!(round(&mut p, &[1.0, 1.0, 1.0], MAX_K), (MAX_K, MAX_K), "{}", p.table());
    }

    #[test]
    fn unconfident_drafts_are_not_verified() {
        let mut p = calibrated();
        for _ in 0..20 {
            round(&mut p, &[1.0, 1.0, 1.0], MAX_K);
        }
        assert_eq!(round(&mut p, &[0.999, 0.1, 1.0], 1), (2, 1), "{}", p.table());
        // An unsure first draft: no second step.
        assert_eq!(round(&mut p, &[0.6, 1.0, 1.0], 1), (1, 1), "{}", p.table());
    }

    #[test]
    fn rejected_drafts_go_plain_then_probe() {
        let mut p = calibrated();
        let mut picks = Vec::new();
        for _ in 0..200 {
            picks.push(p.next_k(1000).k);
            let kd = picks[picks.len() - 1].min(1);
            let kv = usize::from(kd == 1 && p.keep(1, 0.6));
            p.observe(kd, kv, 0, None);
        }
        assert_eq!(p.best().0, 0, "{}", p.table());
        let plain = picks.iter().filter(|&&k| k == 0).count();
        assert!(plain > 150, "{plain} plain of {}: {picks:?}", picks.len());
        assert!(picks.iter().rev().take(80).any(|&k| k == MAX_K), "no probe: {picks:?}");
    }

    #[test]
    fn deterministic_costs_ignore_timings() {
        let mut p = calibrated();
        p.set_deterministic(true);
        p.at_depth(16000);
        let before = p.table();
        p.calibrate(&[Some(1.0); SIZES]);
        for i in 0..SIZES {
            p.observe_cost(i, i, 0.5);
        }
        assert_eq!(p.table(), before);
        p.at_depth(10);
        assert!((p.cost(MAX_K, MAX_K) * 1e3 - FIXED_MS[0][MAX_K]).abs() < 1e-9);
    }
}
