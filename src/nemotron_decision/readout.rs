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

// ---- Fixtures: prepared reads and reference dumps (examples, gates) -------

use anyhow::{Context as _, anyhow};
use std::path::{Path, PathBuf};

/// One question of a prepared read (the fields the engine needs).
#[derive(Clone, Debug)]
pub struct FixtureQuestion {
    pub index: usize,
    pub name: String,
    pub kind: String,
    pub label_ids: Vec<u32>,
    pub temperature: f32,
}

/// One prepared read of `testdata/nemotron_decision/prepared/<name>.json[.gz]`.
#[derive(Clone, Debug)]
pub struct FixtureRead {
    pub ids: Vec<u32>,
    pub positions: Vec<u32>,
    pub endpoints: Vec<usize>,
    pub readout_rows: Vec<usize>,
    /// `None` = accuracy layout (fully bidirectional).
    pub has_mask: bool,
    pub questions: Vec<FixtureQuestion>,
}

impl FixtureRead {
    /// The readout questions (question `i` at `readout_rows[i]`).
    pub fn readout_questions(&self) -> Result<Vec<ReadoutQuestion>> {
        ensure!(self.readout_rows.len() == self.questions.len(), "{} readout rows for {} questions", self.readout_rows.len(), self.questions.len());
        Ok(self
            .readout_rows
            .iter()
            .zip(&self.questions)
            .map(|(&row, q)| ReadoutQuestion { row, label_ids: q.label_ids.clone(), temperature: q.temperature })
            .collect())
    }

    /// Positions are `0..T` (what the accuracy-mode engine runs).
    pub fn positions_are_iota(&self) -> bool {
        self.positions.iter().enumerate().all(|(i, &p)| p as usize == i)
    }
}

#[derive(Clone, Debug)]
pub struct FixtureCase {
    pub name: String,
    pub layout: String,
    pub reads: Vec<FixtureRead>,
}

/// Reads a JSON or gzip'd JSON file (`gzip -dc` for `.gz`).
pub fn read_json(path: &Path) -> Result<serde_json::Value> {
    let bytes = if path.extension().is_some_and(|e| e == "gz") {
        let out = std::process::Command::new("gzip")
            .arg("-dc")
            .arg(path)
            .output()
            .with_context(|| format!("gzip -dc {}", path.display()))?;
        ensure!(out.status.success(), "gzip -dc {} failed", path.display());
        out.stdout
    } else {
        std::fs::read(path).with_context(|| format!("read {}", path.display()))?
    };
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
}

/// Loads a prepared fixture.
pub fn load_prepared(path: &Path) -> Result<FixtureCase> {
    let v = read_json(path)?;
    let u = |x: &serde_json::Value| -> Result<usize> { x.as_u64().map(|v| v as usize).ok_or_else(|| anyhow!("not an integer: {x}")) };
    let list = |x: &serde_json::Value| -> Result<Vec<usize>> {
        x.as_array().ok_or_else(|| anyhow!("not a list"))?.iter().map(u).collect()
    };
    let reads = v["reads"]
        .as_array()
        .ok_or_else(|| anyhow!("{}: no reads", path.display()))?
        .iter()
        .map(|r| -> Result<FixtureRead> {
            let questions = r["questions"]
                .as_array()
                .ok_or_else(|| anyhow!("no questions"))?
                .iter()
                .map(|q| -> Result<FixtureQuestion> {
                    Ok(FixtureQuestion {
                        index: u(&q["index"])?,
                        name: q["name"].as_str().unwrap_or("").to_string(),
                        kind: q["type"].as_str().unwrap_or("").to_string(),
                        label_ids: list(&q["label_ids"])?.into_iter().map(|v| v as u32).collect(),
                        temperature: q["temperature"].as_f64().unwrap_or(1.0) as f32,
                    })
                })
                .collect::<Result<_>>()?;
            Ok(FixtureRead {
                ids: list(&r["ids"])?.into_iter().map(|v| v as u32).collect(),
                positions: list(&r["positions"])?.into_iter().map(|v| v as u32).collect(),
                endpoints: list(&r["endpoints"])?,
                readout_rows: list(&r["readout_rows"])?,
                has_mask: !r["mask"].is_null(),
                questions,
            })
        })
        .collect::<Result<_>>()
        .with_context(|| format!("{}", path.display()))?;
    Ok(FixtureCase {
        name: v["name"].as_str().unwrap_or("").to_string(),
        layout: v["layout"].as_str().unwrap_or("").to_string(),
        reads,
    })
}

/// `<dir>/<name>.json` or `<dir>/<name>.json.gz`.
pub fn prepared_path(dir: &Path, name: &str) -> Option<PathBuf> {
    [format!("{name}.json"), format!("{name}.json.gz")].into_iter().map(|f| dir.join(f)).find(|p| p.exists())
}

/// A reference dump (`<mode>/<name>.safetensors` or `<name>__r<i>.safetensors`).
pub struct RefDump {
    pub path: PathBuf,
    map: memmap2::Mmap,
}

impl RefDump {
    /// The dump of read `read` of case `name` in `dir`, if present.
    pub fn find(dir: &Path, name: &str, read: usize, nreads: usize) -> Option<PathBuf> {
        let multi = dir.join(format!("{name}__r{read}.safetensors"));
        let single = dir.join(format!("{name}.safetensors"));
        if multi.exists() {
            Some(multi)
        } else if nreads == 1 && single.exists() {
            Some(single)
        } else {
            None
        }
    }

    pub fn open(path: &Path) -> Result<Self> {
        let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: dumps are not modified while mapped.
        let map = unsafe { memmap2::Mmap::map(&f) }?;
        Ok(Self { path: path.to_path_buf(), map })
    }

    fn st(&self) -> Result<safetensors::SafeTensors<'_>> {
        safetensors::SafeTensors::deserialize(&self.map).map_err(|e| anyhow!("{}: {e}", self.path.display()))
    }

    pub fn has(&self, name: &str) -> bool {
        self.st().is_ok_and(|s| s.tensor(name).is_ok())
    }

    /// Tensor `name` as f32 values + shape (F32 / BF16 / F16).
    pub fn f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let st = self.st()?;
        let t = st.tensor(name).map_err(|e| anyhow!("{}: {name}: {e}", self.path.display()))?;
        let d = t.data();
        let v = match t.dtype() {
            safetensors::Dtype::F32 => d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            safetensors::Dtype::BF16 => d.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
            safetensors::Dtype::F16 => d.chunks_exact(2).map(|b| cutile::core::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
            o => anyhow::bail!("{name}: dtype {o:?}"),
        };
        Ok((v, t.shape().to_vec()))
    }

    /// Integer tensor `name` (I64 / I32).
    pub fn i64(&self, name: &str) -> Result<Vec<i64>> {
        let st = self.st()?;
        let t = st.tensor(name).map_err(|e| anyhow!("{}: {name}: {e}", self.path.display()))?;
        let d = t.data();
        Ok(match t.dtype() {
            safetensors::Dtype::I64 => d.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect(),
            safetensors::Dtype::I32 => d.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64).collect(),
            o => anyhow::bail!("{name}: dtype {o:?}"),
        })
    }
}

/// `KL(p ‖ q)` in nats (p = reference), with q floored at 1e-30.
pub fn kl(p: &[f32], q: &[f32]) -> f64 {
    p.iter().zip(q).filter(|(a, _)| **a > 0.0).map(|(&a, &b)| a as f64 * ((a as f64) / (b as f64).max(1e-30)).ln()).sum()
}

/// Index of the largest value (first on ties).
pub fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// Error of one tensor comparison (`got` vs reference `want`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Err {
    /// `‖got − want‖ / ‖want‖` over all values.
    pub rel_rms: f64,
    pub max_abs: f64,
    /// Max over rows of the per-row `rel_rms`.
    pub max_row_rel: f64,
}

/// Compares `[rows, width]` row blocks.
pub fn err_rows(got: &[f32], want: &[f32], width: usize) -> Err {
    let (mut e2, mut r2, mut mx, mut mrr) = (0f64, 0f64, 0f64, 0f64);
    for (g, w) in got.chunks(width).zip(want.chunks(width)) {
        let (mut re2, mut rr2) = (0f64, 0f64);
        for (&a, &b) in g.iter().zip(w) {
            let d = a as f64 - b as f64;
            re2 += d * d;
            rr2 += (b as f64) * (b as f64);
            mx = mx.max(d.abs());
        }
        e2 += re2;
        r2 += rr2;
        mrr = mrr.max((re2 / rr2.max(1e-30)).sqrt());
    }
    Err { rel_rms: (e2 / r2.max(1e-30)).sqrt(), max_abs: mx, max_row_rel: mrr }
}

/// One question's probabilities vs the reference.
#[derive(Clone, Debug)]
pub struct ProbCompare {
    pub got: Vec<f32>,
    pub want: Vec<f32>,
    pub got_logits: Vec<f32>,
    pub want_logits: Vec<f32>,
    /// `KL(want ‖ got)`, nats.
    pub kl: f64,
    pub max_dp: f64,
    pub max_dlogit: f64,
    pub top1_agree: bool,
}

/// One read compared with its reference dump.
#[derive(Clone, Debug, Default)]
pub struct ReadCompare {
    pub tokens: usize,
    pub seconds: f64,
    /// `embed` rows (when compared).
    pub embed: Option<Err>,
    /// Per layer (when compared): sampled rows of `layer_<l>_hidden`.
    pub layers: Vec<Err>,
    /// Final-norm readout rows.
    pub final_norm: Option<Err>,
    pub probs: Vec<ProbCompare>,
}

/// Runs `read` on `engine` and compares it with `dump`: option
/// probabilities / logits always (`option_probs_f32_<q>`,
/// `option_logits_f32_<q>`), the final-norm rows, and with `layers` the
/// embedding and every layer's sampled rows.
pub fn compare_read(
    engine: &mut super::engine::Engine,
    read: &FixtureRead,
    dump: &RefDump,
    final_norm_w: &[f32],
    head: &dyn LmHead,
    layers: bool,
) -> Result<ReadCompare> {
    let ids_ref = dump.i64("ids")?;
    ensure!(
        ids_ref.len() == read.ids.len() && ids_ref.iter().zip(&read.ids).all(|(&a, &b)| a == b as i64),
        "{}: dump ids differ from the prepared read",
        dump.path.display()
    );
    let qs = read.readout_questions()?;
    let h = engine.dims.hidden;
    let sample: Vec<usize> = if layers { dump.i64("sample_rows")?.iter().map(|&r| r as usize).collect() } else { vec![] };
    let t0 = std::time::Instant::now();
    let fd = engine.forward(&read.ids, if layers { Some(&sample) } else { None })?;
    let scores = readout(engine, &read.ids, &qs, final_norm_w, head)?;
    let seconds = t0.elapsed().as_secs_f64();
    let mut out = ReadCompare { tokens: read.ids.len(), seconds, ..Default::default() };
    if let Some(fd) = fd {
        if dump.has("embed") {
            out.embed = Some(err_rows(&fd.embed, &dump.f32("embed")?.0, h));
        }
        for (l, got) in fd.layers.iter().enumerate() {
            let key = format!("layer_{l}_hidden");
            if dump.has(&key) {
                out.layers.push(err_rows(got, &dump.f32(&key)?.0, h));
            }
        }
    }
    if dump.has("final_norm") {
        let want = dump.f32("final_norm")?.0;
        let got: Vec<f32> = scores.iter().flat_map(|s| s.hidden.iter().copied()).collect();
        if want.len() == got.len() {
            out.final_norm = Some(err_rows(&got, &want, h));
        }
    }
    for (qi, s) in scores.iter().enumerate() {
        let want = dump.f32(&format!("option_probs_f32_{qi}"))?.0;
        let want_logits = dump.f32(&format!("option_logits_f32_{qi}")).map(|v| v.0).unwrap_or_default();
        ensure!(want.len() == s.probs.len(), "q{qi}: {} reference options vs {}", want.len(), s.probs.len());
        let max_dp = s.probs.iter().zip(&want).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max);
        let max_dlogit = s.logits.iter().zip(&want_logits).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max);
        out.probs.push(ProbCompare {
            kl: kl(&want, &s.probs),
            max_dp,
            max_dlogit,
            top1_agree: argmax(&want) == argmax(&s.probs),
            got: s.probs.clone(),
            want,
            got_logits: s.logits.clone(),
            want_logits,
        });
    }
    Ok(out)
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
