//! Fixtures and evaluation helpers for the Nemotron-Decision examples and
//! gates (moved out of `readout.rs`): prepared-read fixtures
//! (`testdata/nemotron_decision/prepared*/<name>.json[.gz]`), reference dumps
//! (`<ref>/<mode>/<name>.safetensors`), comparison metrics (KL, row errors)
//! and the default locations of the checkpoints / reference data.
//!
//! # Paths
//! Defaults follow the layout `run_decision.sh` assumes: checkpoints and
//! dumps next to the repository (`<repo>/../hf_models/...`), each
//! overridable by an environment variable:
//! - [`model_dir`]: `GROUT_NEMO_MODEL`, else `../hf_models/nemotron_decision_8b_nvfp4`;
//! - [`bf16_dir`]: `GROUT_NEMO_BF16`, else `../hf_models/nemotron_decision_8b_bf16`;
//! - [`ref_dir`]: `GROUT_NEMO_REF`, else `../hf_models/nemotron_decision_ref`.
//!
//! `<repo>` is the crate root at build time (`CARGO_MANIFEST_DIR`).

use super::readout::{LmHead, ReadoutQuestion, readout};
use anyhow::{Context as _, Result, anyhow, ensure};
use std::path::{Path, PathBuf};

/// The repository root (crate root at build time).
pub fn repo_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// `<repo>/testdata/nemotron_decision`.
pub fn testdata_dir() -> PathBuf {
    repo_dir().join("testdata/nemotron_decision")
}

fn env_or_hf(var: &str, name: &str) -> PathBuf {
    match std::env::var_os(var) {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => repo_dir().join("../hf_models").join(name),
    }
}

/// The NVFP4 checkpoint directory (`GROUT_NEMO_MODEL`).
pub fn model_dir() -> PathBuf {
    env_or_hf("GROUT_NEMO_MODEL", "nemotron_decision_8b_nvfp4")
}

/// The BF16 reference checkpoint directory (`GROUT_NEMO_BF16`).
pub fn bf16_dir() -> PathBuf {
    env_or_hf("GROUT_NEMO_BF16", "nemotron_decision_8b_bf16")
}

/// The reference dump root (`GROUT_NEMO_REF`; subdirectories per mode).
pub fn ref_dir() -> PathBuf {
    env_or_hf("GROUT_NEMO_REF", "nemotron_decision_ref")
}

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

/// Reads a JSON or gzip'd JSON (`.gz`, decompressed in process) file.
pub fn read_json(path: &Path) -> Result<serde_json::Value> {
    let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let bytes = if path.extension().is_some_and(|e| e == "gz") {
        use std::io::Read as _;
        let mut out = Vec::new();
        flate2::read::GzDecoder::new(&raw[..]).read_to_end(&mut out).with_context(|| format!("gunzip {}", path.display()))?;
        out
    } else {
        raw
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
