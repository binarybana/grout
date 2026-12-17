//! Option logits -> answers: port of transformers `Question.answer` (transformers/decision/template_utils.py)
//! as used by the checkpoint's `decision_utils.decode_decision`.
//!
//! Pipeline (REFERENCE.md "Prompt preparation and answers"):
//! 1. scores = option_logits (f32) / temperature[type]   (`TemperatureLogitsWarper`; all 1.0 in decision.json)
//! 2. probabilities = softmax(scores) in f32, then widened to f64 (`score.float().softmax(-1).tolist()`)
//! 3. answer, in f64:
//!    - noul:   `{"type": "noul", "noul": p(true)}`  (options are ["false", "true"], labels A, B)
//!    - choice: best = first option with the maximum probability;
//!              confidence = max(0, (p_best - 1/n) / (1 - 1/n));
//!              `{"type": "choice", "choice": best, "confidence", "probabilities": {option: p}}`
//!    - score:  best = first level with the maximum probability (argmax, not the expectation);
//!              (sums are Python 3.12+ compensated `sum()`, see [`py_sum`])
//!              distance = sum_l p_l * |l - best|; uniform = sum_l |l - (n-1)/2| / n;
//!              confidence = max(0, 1 - distance / uniform); score = sum_l l * p_l;
//!              `{"type": "score", "score", "legend": {option: description}, "confidence", "probabilities"}`
//!    (n == 1 gives confidence 1.0 upstream; prepare never produces fewer than two options.)

use super::prompt::{PreparedQuestion, QuestionType};
use serde_json::{Map, Value};

#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    Noul {
        /// Probability of the "true" option.
        noul: f64,
        /// Not part of transformers' answer; kept for servers that also report it (vLLM does).
        probabilities: Vec<(String, f64)>,
    },
    Choice {
        choice: String,
        confidence: f64,
        probabilities: Vec<(String, f64)>,
    },
    Score {
        score: f64,
        legend: Vec<(String, Value)>,
        confidence: f64,
        probabilities: Vec<(String, f64)>,
    },
}

fn num(x: f64) -> Value {
    serde_json::Number::from_f64(x).map(Value::Number).unwrap_or(Value::Null)
}

fn prob_map(p: &[(String, f64)]) -> Value {
    Value::Object(p.iter().map(|(k, v)| (k.clone(), num(*v))).collect())
}

impl Answer {
    /// The transformers `Question.answer` dict, key for key and in the same order.
    pub fn to_transformers_json(&self) -> Value {
        let mut m = Map::new();
        match self {
            Answer::Noul { noul, .. } => {
                m.insert("type".into(), "noul".into());
                m.insert("noul".into(), num(*noul));
            }
            Answer::Choice { choice, confidence, probabilities } => {
                m.insert("type".into(), "choice".into());
                m.insert("choice".into(), Value::String(choice.clone()));
                m.insert("confidence".into(), num(*confidence));
                m.insert("probabilities".into(), prob_map(probabilities));
            }
            Answer::Score { score, legend, confidence, probabilities } => {
                m.insert("type".into(), "score".into());
                m.insert("score".into(), num(*score));
                m.insert("legend".into(), Value::Object(legend.iter().cloned().collect()));
                m.insert("confidence".into(), num(*confidence));
                m.insert("probabilities".into(), prob_map(probabilities));
            }
        }
        Value::Object(m)
    }

    pub fn probabilities(&self) -> &[(String, f64)] {
        match self {
            Answer::Noul { probabilities, .. }
            | Answer::Choice { probabilities, .. }
            | Answer::Score { probabilities, .. } => probabilities,
        }
    }
}

/// Python >= 3.12 `sum()` of floats (start 0): Neumaier compensated summation (CPython `cs_add` /
/// `cs_to_double`). Needed for bit-exact score / confidence values.
pub fn py_sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let (mut hi, mut lo) = (0.0f64, 0.0f64);
    for x in xs {
        let t = hi + x;
        if hi.abs() >= x.abs() {
            lo += (hi - t) + x;
        } else {
            lo += (x - t) + hi;
        }
        hi = t;
    }
    if lo != 0.0 && lo.is_finite() { hi + lo } else { hi }
}

/// Temperature-scaled softmax in f32 (max-subtracted), like `(logits / t).float().softmax(-1)`.
///
/// This is f32 on purpose: it mirrors upstream's answer path, whose probabilities are f32 softmax outputs widened
/// to f64, so answers match transformers to f32 rounding. `readout::softmax_t` (f64) is a different thing: the
/// oracle-comparison path used by the reference gates, kept in f64 so it adds no error of its own. Do not unify.
///
/// No input checks (a mirror, like upstream): non-finite logits or an overflowing `logits / t` give NaN. Use
/// [`checked_option_probabilities`] (or [`decide`]) to reject those.
pub fn option_probabilities(logits: &[f32], temperature: f32) -> Vec<f32> {
    let scores: Vec<f32> = logits.iter().map(|&x| x / temperature).collect();
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|&e| e / sum).collect()
}

/// [`option_probabilities`] with its inputs and outputs checked: the temperature must be finite and positive, the
/// logits finite, and the probabilities finite (a tiny temperature can overflow `logits / t` to infinity, which
/// the softmax turns into NaN). Errors name the problem; serializing NaN would otherwise give JSON `null`.
pub fn checked_option_probabilities(logits: &[f32], temperature: f32) -> Result<Vec<f32>, String> {
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(format!("temperature {temperature} is not finite and positive"));
    }
    if logits.is_empty() {
        return Err("no option logits".into());
    }
    if let Some(x) = logits.iter().find(|x| !x.is_finite()) {
        return Err(format!("non-finite option logit {x}"));
    }
    let p = option_probabilities(logits, temperature);
    if p.iter().any(|x| !x.is_finite()) {
        return Err(format!("non-finite option probabilities (logits / temperature {temperature} overflow)"));
    }
    Ok(p)
}

/// Decode a question from its option logits (label-row dot products at the readout row), in option order.
/// Fails (instead of answering with NaN / `null`) when the logits, the temperature or the probabilities are not
/// finite; see [`checked_option_probabilities`].
pub fn decide(q: &PreparedQuestion, logits: &[f32]) -> Result<Answer, String> {
    if logits.len() != q.options.len() {
        return Err(format!("{}: {} logits for {} options", q.name, logits.len(), q.options.len()));
    }
    let p: Vec<f64> = checked_option_probabilities(logits, q.temperature)
        .map_err(|e| format!("{}: {e}", q.name))?
        .into_iter()
        .map(f64::from)
        .collect();
    Ok(answer_from_probabilities(q.kind, &q.options, &q.descriptions, &p))
}

/// `Question.answer(probabilities)`.
pub fn answer_from_probabilities(
    kind: QuestionType,
    options: &[String],
    descriptions: &[Value],
    probs: &[f64],
) -> Answer {
    assert_eq!(options.len(), probs.len());
    let n = probs.len();
    let by_option: Vec<(String, f64)> = options.iter().cloned().zip(probs.iter().copied()).collect();
    if kind == QuestionType::Noul {
        let noul = by_option.iter().find(|(k, _)| k == "true").map(|(_, p)| *p).expect("noul has a true option");
        return Answer::Noul { noul, probabilities: by_option };
    }
    // Python max(): first maximal element.
    let mut best = 0;
    for i in 1..n {
        if probs[i] > probs[best] {
            best = i;
        }
    }
    let nf = n as f64;
    if kind == QuestionType::Choice {
        let confidence = if n == 1 { 1.0 } else { f64::max(0.0, (probs[best] - 1.0 / nf) / (1.0 - 1.0 / nf)) };
        return Answer::Choice { choice: options[best].clone(), confidence, probabilities: by_option };
    }
    // Score: options are "0".."n-1"; upstream uses int(best) of the option name.
    let best_level: f64 = options[best].parse::<i64>().map(|x| x as f64).unwrap_or(best as f64);
    let distance = py_sum(probs.iter().enumerate().map(|(level, p)| p * (level as f64 - best_level).abs()));
    let uniform = py_sum((0..n).map(|level| (level as f64 - (nf - 1.0) / 2.0).abs())) / nf;
    let confidence = if n == 1 { 1.0 } else { f64::max(0.0, 1.0 - distance / uniform) };
    let score = py_sum(probs.iter().enumerate().map(|(level, p)| level as f64 * p));
    Answer::Score {
        score,
        legend: options.iter().cloned().zip(descriptions.iter().cloned()).collect(),
        confidence,
        probabilities: by_option,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choice_tie_takes_first() {
        let opts = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let a = answer_from_probabilities(QuestionType::Choice, &opts, &vec![Value::Null; 3], &[0.4, 0.4, 0.2]);
        match a {
            Answer::Choice { choice, confidence, .. } => {
                assert_eq!(choice, "a");
                assert!((confidence - (0.4 - 1.0 / 3.0) / (2.0 / 3.0)).abs() < 1e-15);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn non_finite_inputs_are_errors() {
        let q = PreparedQuestion {
            index: 0,
            name: "q".into(),
            kind: QuestionType::Noul,
            options: vec!["false".into(), "true".into()],
            descriptions: vec![Value::Null; 2],
            labels: vec!["A".into(), "B".into()],
            label_ids: vec![0, 1],
            temperature: 1.0,
        };
        assert!(decide(&q, &[0.5, 1.5]).is_ok());
        assert!(decide(&q, &[f32::NAN, 1.5]).unwrap_err().contains("non-finite option logit"));
        assert!(decide(&q, &[f32::INFINITY, 1.5]).is_err());
        assert!(decide(&q, &[1.0]).is_err());
        for t in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(decide(&PreparedQuestion { temperature: t, ..q.clone() }, &[0.5, 1.5]).is_err(), "t = {t}");
        }
        // Finite logits and temperature, but logits / t overflows f32: upstream would answer NaN.
        let tiny = PreparedQuestion { temperature: 1e-38, ..q.clone() };
        assert!(option_probabilities(&[100.0, 50.0], 1e-38).iter().any(|p| p.is_nan()));
        assert!(decide(&tiny, &[100.0, 50.0]).unwrap_err().contains("overflow"));
    }

    #[test]
    fn score_uniform_confidence_zero() {
        let opts: Vec<String> = (0..4).map(|i| i.to_string()).collect();
        let a = answer_from_probabilities(QuestionType::Score, &opts, &vec![Value::Null; 4], &[0.25; 4]);
        match a {
            Answer::Score { score, confidence, .. } => {
                assert!((score - 1.5).abs() < 1e-15);
                assert_eq!(confidence, 0.0);
            }
            _ => panic!(),
        }
    }
}
