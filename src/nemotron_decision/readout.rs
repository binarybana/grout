//! Decision readout (PLAN §3 P1.6; owner: engine agent P1 B).
//!
//! For each readout row (`endpoint - 1` of an upstream exclusive `mark`,
//! where the token must be `<SPECIAL_100>`): copy the last layer's f32
//! residual row to the host, apply the final RMSNorm (f32, eps `rms_norm_eps`, plain
//! `w·x̂`), dot it with the question's candidate `lm_head` rows (BF16
//! checkpoint rows widened to f32; f64 accumulation) and softmax the
//! temperature-scaled logits.

use super::engine::Engine;
use anyhow::{Result, ensure};

/// The readout token (`<SPECIAL_100>`).
pub const READOUT_TOKEN: u32 = 100;

/// Source of `lm_head` rows (f32 widened BF16) and the final norm weight.
pub trait LmHead {
    /// Row `id` of `lm_head.weight` (`[hidden]`).
    fn row_f32(&self, id: u32) -> Result<Vec<f32>>;
}

impl<F: Fn(u32) -> Result<Vec<f32>>> LmHead for F {
    fn row_f32(&self, id: u32) -> Result<Vec<f32>> {
        self(id)
    }
}

/// One question to score at one readout row.
#[derive(Clone, Debug)]
pub struct ReadoutQuestion {
    /// Index into the read's ids (`endpoint - 1`).
    pub row: usize,
    pub label_ids: Vec<u32>,
    pub temperature: f32,
}

/// Option scores of one question.
#[derive(Clone, Debug, Default)]
pub struct OptionScores {
    /// Untempered option logits (`lm_head` rows · final-norm hidden).
    pub logits: Vec<f32>,
    /// `softmax(logits / temperature)`.
    pub probs: Vec<f32>,
    /// Final-norm hidden state at the readout row (`[hidden]`).
    pub hidden: Vec<f32>,
}

/// Final RMSNorm of one f32 row (torch order: `x · rsqrt(mean(x²) + eps)`,
/// then `· w`; f32 values, f64 sum of squares).
pub fn final_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let var = (ss / x.len() as f64) as f32;
    let inv = 1.0f32 / (var + eps).sqrt();
    x.iter().zip(w).map(|(&v, &wv)| wv * (v * inv)).collect()
}

/// `softmax(logits / temperature)` in f64.
pub fn softmax_t(logits: &[f32], temperature: f32) -> Vec<f32> {
    let t = temperature as f64;
    let m = logits.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64 / t));
    let e: Vec<f64> = logits.iter().map(|&v| (v as f64 / t - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|&v| (v / s) as f32).collect()
}

/// Scores `questions` from the residual left by the last [`Engine::forward`]
/// over `ids` (asserts `ids[row] == 100`).
pub fn readout(
    engine: &Engine,
    ids: &[u32],
    questions: &[ReadoutQuestion],
    final_norm_w: &[f32],
    head: &dyn LmHead,
) -> Result<Vec<OptionScores>> {
    ensure!(final_norm_w.len() == engine.dims.hidden, "final norm width {}", final_norm_w.len());
    for q in questions {
        ensure!(q.row < ids.len(), "readout row {} outside the read ({} tokens)", q.row, ids.len());
        ensure!(
            ids[q.row] == READOUT_TOKEN,
            "readout row {} holds token {}, not the readout token {READOUT_TOKEN}",
            q.row,
            ids[q.row]
        );
        ensure!(q.temperature.is_finite() && q.temperature > 0.0, "temperature {}", q.temperature);
        ensure!(!q.label_ids.is_empty(), "question without labels");
    }
    let rows: Vec<usize> = questions.iter().map(|q| q.row).collect();
    let x = engine.read_rows(&rows)?;
    let h = engine.dims.hidden;
    questions
        .iter()
        .enumerate()
        .map(|(i, q)| {
            let hid = final_norm(&x[i * h..(i + 1) * h], final_norm_w, engine.rms_eps());
            let logits = q
                .label_ids
                .iter()
                .map(|&id| {
                    let r = head.row_f32(id)?;
                    ensure!(r.len() == h, "lm_head row {id} has {} values", r.len());
                    Ok(r.iter().zip(&hid).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32)
                })
                .collect::<Result<Vec<f32>>>()?;
            let probs = softmax_t(&logits, q.temperature);
            Ok(OptionScores { logits, probs, hidden: hid })
        })
        .collect()
}

/// The readout questions of a prompt-prepared read (question `i` at
/// `readout_rows[i]`).
pub fn questions_of(read: &super::prompt::PreparedRead) -> Result<Vec<ReadoutQuestion>> {
    ensure!(read.readout_rows.len() == read.questions.len(), "{} readout rows for {} questions", read.readout_rows.len(), read.questions.len());
    Ok(read
        .readout_rows
        .iter()
        .zip(&read.questions)
        .map(|(r, q)| ReadoutQuestion { row: r.0, label_ids: q.label_ids.clone(), temperature: q.temperature })
        .collect())
}

impl super::engine::Engine {
    /// [`super::engine::Engine::run_read`] for a prompt-prepared accuracy
    /// read: untempered option logits per question. Packed layouts go
    /// through [`super::engine::Engine::run_packed`] (P5).
    pub fn run_prepared(
        &mut self,
        read: &super::prompt::PreparedRead,
        final_norm_w: &[f32],
        head: &dyn LmHead,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<Vec<f32>>> {
        if read.mask.is_some() {
            // Shared-state layouts (P5): one block-masked forward with explicit positions.
            let b = super::packed::PackedBatch::new(&[read])?;
            return self.run_packed(&b, final_norm_w, head, cancel);
        }
        ensure!(read.positions.iter().enumerate().all(|(i, &p)| p as usize == i), "positions must be 0..T in accuracy mode");
        let qs = questions_of(read)?;
        self.run_read(&read.ids, &qs, final_norm_w, head, cancel)
    }
}
