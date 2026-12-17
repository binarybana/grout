//! `config.json` (+ its `quantization_config`) for Nemotron-3.5-Decision-8B
//! (`model_type = "ministral3"`, `architectures = ["NemotronForDecision"]`).
//! Owner: loader agent (P1 A).
//!
//! The engine's kernels are specialized to head_dim 128, GQA, bidirectional
//! attention and YaRN RoPE; [`DecisionConfig::load`] checks those and fails at
//! load instead of mis-indexing. Fields may sit at the top level or inside a
//! `text_config` object (multimodal-style nesting); top level wins when both
//! are present. The per-module quantization format comes from
//! `quantization_config` ([`QuantConfig::algo`]), never from layer index.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

/// Arithmetic mode (PLAN §2b), shared by the loader, the engine and the
/// server.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArithMode {
    /// W4A16 / W8A16: f16 weights (dequantized at load), f16 activations,
    /// cuBLAS f32 accumulation.
    DequantF16,
    /// W4A4 / W8A8 emulated: as DequantF16 plus activation fake-quant at
    /// every projection input (per `weights::Linear::input_groups`).
    Emulated,
    /// W4A4 / W8A8 on the block-scaled tensor cores (`crate::dense_fp4`,
    /// P4): the checkpoint's packed weights stay resident
    /// (`weights::LinearWeights::Native`), activations quantized per the
    /// same contract as `Emulated`, f32 accumulation.
    Native,
}

impl std::str::FromStr for ArithMode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "dequant" | "dequant_f16" | "dequant-f16" => Ok(ArithMode::DequantF16),
            "emulated" | "emu" => Ok(ArithMode::Emulated),
            "native" => Ok(ArithMode::Native),
            o => bail!("unknown arithmetic mode `{o}` (dequant-f16 | emulated | native)"),
        }
    }
}

/// Granularity of `hidden_size` and `intermediate_size` the engine supports
/// (its row-kernel column tile; also satisfies the dequant, quantizer and
/// GEMM K tiles).
pub const SHAPE_ALIGN: usize = 1024;

/// Readout marker (`<SPECIAL_100>`, `mask_token_id`).
pub const READOUT_TOKEN: u32 = 100;
/// State separator (`state_end_token_id`).
pub const STATE_END_TOKEN: u32 = 101;

/// YaRN RoPE parameters (`rope_parameters`, `rope_type = "yarn"`) plus the
/// Llama-4-style query scale `q *= 1 + beta * ln(1 + floor(pos / original_max))`.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeConfig {
    pub theta: f64,
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub mscale: f64,
    pub mscale_all_dim: f64,
    /// `llama_4_scaling_beta` (0.1). The q-scale uses
    /// `original_max_position_embeddings` as its period.
    pub llama_4_scaling_beta: f64,
    /// `truncate` (transformers' YaRN option); `None` when absent (default true).
    pub truncate: Option<bool>,
}

/// One linear's checkpoint format (from `quantization_config`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantAlgo {
    /// ModelOpt NVFP4 W4A4: E2M1 codes, e4m3 scale per 16 (`group_size`),
    /// f32 `weight_scale_2`, static f32 `input_scale`.
    Nvfp4,
    /// ModelOpt FP8 W8A8 per-tensor: e4m3 weight, f32 `weight_scale` and
    /// static f32 `input_scale`.
    Fp8,
    /// Unquantized (BF16 in the file).
    Bf16,
}

/// `quantization_config` (ModelOpt `MIXED_PRECISION`).
#[derive(Clone, Debug)]
pub struct QuantConfig {
    pub quant_method: String,
    pub quant_algo: String,
    pub producer: Option<String>,
    /// Module name (e.g. `model.layers.4.mlp.gate_proj`) to format, from
    /// `quantized_layers` and `config_groups` targets (cross-checked).
    pub layers: HashMap<String, QuantAlgo>,
    /// `ignore` (kept in BF16: `lm_head`, `model.embed_tokens`).
    pub ignore: Vec<String>,
}

impl QuantConfig {
    /// The format of `module` (e.g. `model.layers.0.self_attn.q_proj`).
    /// A module not listed is BF16 only when explicitly ignored; otherwise an
    /// error (a silent BF16 fallback would look for tensors that are not
    /// there, or worse, misread them).
    pub fn algo(&self, module: &str) -> Result<QuantAlgo> {
        if let Some(a) = self.layers.get(module) {
            return Ok(*a);
        }
        if self.ignore.iter().any(|i| i == module || module.starts_with(&format!("{i}."))) {
            return Ok(QuantAlgo::Bf16);
        }
        bail!("module `{module}` has no format in quantization_config")
    }

    fn parse(q: &Value) -> Result<Self> {
        let s = |k: &str| q.get(k).and_then(Value::as_str).map(str::to_string);
        let quant_method = s("quant_method").unwrap_or_default();
        let quant_algo = s("quant_algo").unwrap_or_default();
        let producer = q.get("producer").map(|p| {
            format!(
                "{} {}",
                p.get("name").and_then(Value::as_str).unwrap_or("?"),
                p.get("version").and_then(Value::as_str).unwrap_or("?")
            )
        });
        let algo_of = |name: &str, group: Option<u64>| -> Result<QuantAlgo> {
            Ok(match name {
                "NVFP4" => {
                    ensure!(group.unwrap_or(16) == 16, "NVFP4 group_size {group:?} (only 16 supported)");
                    QuantAlgo::Nvfp4
                }
                "FP8" => QuantAlgo::Fp8,
                other => bail!("unsupported quant_algo `{other}`"),
            })
        };
        let mut layers = HashMap::new();
        if let Some(ql) = q.get("quantized_layers").and_then(Value::as_object) {
            for (m, v) in ql {
                let a = v.get("quant_algo").and_then(Value::as_str).context("quantized_layers entry without quant_algo")?;
                layers.insert(m.clone(), algo_of(a, v.get("group_size").and_then(Value::as_u64))?);
            }
        }
        // compressed-tensors style groups; cross-checked against
        // `quantized_layers` when both exist.
        if let Some(groups) = q.get("config_groups").and_then(Value::as_object) {
            for (gname, g) in groups {
                let w = g.get("weights").context("config group without weights")?;
                let bits = w.get("num_bits").and_then(Value::as_u64).unwrap_or(0);
                let ty = w.get("type").and_then(Value::as_str).unwrap_or("");
                let algo = match (bits, ty) {
                    (4, "float") => {
                        ensure!(
                            w.get("group_size").and_then(Value::as_u64).unwrap_or(16) == 16,
                            "config group {gname}: FP4 group_size != 16"
                        );
                        QuantAlgo::Nvfp4
                    }
                    (8, "float") => QuantAlgo::Fp8,
                    _ => bail!("config group {gname}: unsupported weights {bits}-bit {ty}"),
                };
                if let Some(a) = g.get("input_activations") {
                    ensure!(
                        a.get("dynamic").and_then(Value::as_bool) == Some(false),
                        "config group {gname}: only static activation scales are supported"
                    );
                }
                for t in g.get("targets").and_then(Value::as_array).into_iter().flatten() {
                    let t = t.as_str().context("non-string target")?;
                    match layers.get(t) {
                        Some(prev) => ensure!(*prev == algo, "`{t}`: quantized_layers says {prev:?}, {gname} says {algo:?}"),
                        None => {
                            layers.insert(t.to_string(), algo);
                        }
                    }
                }
            }
        }
        let ignore = q
            .get("ignore")
            .or_else(|| q.get("exclude_modules"))
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        Ok(Self { quant_method, quant_algo, producer, layers, ignore })
    }
}

#[derive(Clone, Debug)]
pub struct DecisionConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub rope: RopeConfig,
    /// Longest read (`model_max_length`, 131073 = 128K + readout; the engine
    /// clamps to its own limit).
    pub model_max_length: usize,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub readout_token: u32,
    pub state_end_token: u32,
    /// `None` = no quantization_config (a BF16 checkpoint).
    pub quant: Option<QuantConfig>,
}

impl DecisionConfig {
    pub fn q_rows(&self) -> usize {
        self.heads * self.head_dim
    }
    pub fn kv_rows(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    /// Rows of the fused q|k|v projection (6144).
    pub fn qkv_rows(&self) -> usize {
        self.q_rows() + 2 * self.kv_rows()
    }

    /// Format of `model.layers.{layer}.{sub}` (e.g. `self_attn.q_proj`).
    pub fn algo(&self, layer: usize, sub: &str) -> Result<QuantAlgo> {
        match &self.quant {
            None => Ok(QuantAlgo::Bf16),
            Some(q) => q.algo(&format!("model.layers.{layer}.{sub}")),
        }
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let text = std::fs::read_to_string(&p).with_context(|| format!("failed to read {}", p.display()))?;
        Self::parse(&text).with_context(|| format!("invalid {}", p.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(text)?;
        let tc = root.get("text_config");
        // Top level first, then text_config.
        let get = |k: &str| {
            root.get(k)
                .filter(|v| !v.is_null())
                .or_else(|| tc.and_then(|t| t.get(k)).filter(|v| !v.is_null()))
        };
        let us = |k: &str| -> Result<usize> {
            get(k).and_then(Value::as_u64).map(|v| v as usize).with_context(|| format!("missing integer `{k}`"))
        };
        let f = |v: Option<&Value>, k: &str| -> Result<f64> { v.and_then(Value::as_f64).with_context(|| format!("missing number `{k}`")) };

        if let Some(mt) = get("model_type").and_then(Value::as_str) {
            ensure!(matches!(mt, "ministral3" | "ministral" | "mistral"), "model_type `{mt}` (expected ministral3)");
        }
        let hidden = us("hidden_size")?;
        let heads = us("num_attention_heads")?;
        let kv_heads = us("num_key_value_heads")?;
        let head_dim = get("head_dim").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(hidden / heads);
        ensure!(head_dim == 128, "head_dim {head_dim} (kernels need 128)");
        ensure!(kv_heads > 0 && heads % kv_heads == 0, "GQA: {heads} heads not divisible by {kv_heads} kv heads");
        let is_causal = get("is_causal").and_then(Value::as_bool);
        ensure!(is_causal == Some(false), "is_causal is {is_causal:?}; the decision engine is bidirectional only");
        // `get` skips nulls, so a null top level does not hide a nested window.
        if let Some(sw) = get("sliding_window") {
            bail!("sliding_window {sw} not supported");
        }
        for k in ["attention_bias", "mlp_bias"] {
            ensure!(get(k).and_then(Value::as_bool) != Some(true), "`{k}` = true not supported");
        }
        let act = get("hidden_act").and_then(Value::as_str).unwrap_or("silu");
        ensure!(act == "silu", "hidden_act `{act}` (expected silu)");

        let rp = get("rope_parameters").or_else(|| get("rope_scaling")).context("missing rope_parameters")?;
        let rtype = rp.get("rope_type").or_else(|| rp.get("type")).and_then(Value::as_str).unwrap_or("");
        ensure!(rtype == "yarn", "rope_type `{rtype}` (expected yarn)");
        let theta = rp.get("rope_theta").or_else(|| get("rope_theta"));
        let rope = RopeConfig {
            theta: f(theta, "rope_theta")?,
            factor: f(rp.get("factor"), "rope factor")?,
            original_max_position_embeddings: rp
                .get("original_max_position_embeddings")
                .and_then(Value::as_u64)
                .context("missing original_max_position_embeddings")? as usize,
            beta_fast: rp.get("beta_fast").and_then(Value::as_f64).unwrap_or(32.0),
            beta_slow: rp.get("beta_slow").and_then(Value::as_f64).unwrap_or(1.0),
            mscale: rp.get("mscale").and_then(Value::as_f64).unwrap_or(1.0),
            mscale_all_dim: rp.get("mscale_all_dim").and_then(Value::as_f64).unwrap_or(0.0),
            llama_4_scaling_beta: rp.get("llama_4_scaling_beta").and_then(Value::as_f64).unwrap_or(0.0),
            truncate: rp.get("truncate").and_then(Value::as_bool),
        };
        let quant = root.get("quantization_config").or_else(|| tc.and_then(|t| t.get("quantization_config")));
        let quant = match quant {
            Some(q) if !q.is_null() => Some(QuantConfig::parse(q).context("quantization_config")?),
            _ => None,
        };
        let cfg = Self {
            hidden,
            layers: us("num_hidden_layers")?,
            heads,
            kv_heads,
            head_dim,
            intermediate: us("intermediate_size")?,
            vocab: us("vocab_size")?,
            rms_eps: f(get("rms_norm_eps"), "rms_norm_eps")? as f32,
            rope,
            model_max_length: get("model_max_length").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(131073),
            max_position_embeddings: us("max_position_embeddings")?,
            tie_word_embeddings: get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(false),
            readout_token: get("mask_token_id").and_then(Value::as_u64).map(|v| v as u32).unwrap_or(READOUT_TOKEN),
            state_end_token: get("state_end_token_id").and_then(Value::as_u64).map(|v| v as u32).unwrap_or(STATE_END_TOKEN),
            quant,
        };
        // One check for every consumer's tiling, at parse time instead of mid-load: the engine's row
        // kernels tile hidden / intermediate by SHAPE_ALIGN (1024), which covers the dequant kernels
        // (K % 128), the native quantizers (K % 256) and GEMMs (K % 128). The o_proj input is the
        // q width (heads x 128), which must also suit the quantizers.
        ensure!(
            cfg.hidden % SHAPE_ALIGN == 0 && cfg.intermediate % SHAPE_ALIGN == 0,
            "hidden {} / intermediate {} must be multiples of {SHAPE_ALIGN}",
            cfg.hidden,
            cfg.intermediate
        );
        ensure!(cfg.q_rows() % 256 == 0, "q width {} (heads x head_dim) must be a multiple of 256", cfg.q_rows());
        ensure!(!cfg.tie_word_embeddings, "tied lm_head not supported (loader reads lm_head.weight)");
        // Every projection must have a format.
        if let Some(q) = &cfg.quant {
            for l in 0..cfg.layers {
                for sub in PROJ_SUBMODULES {
                    q.algo(&format!("model.layers.{l}.{sub}"))?;
                }
            }
        }
        Ok(cfg)
    }
}

/// The seven projections of a layer, in fused order (`q|k|v`, `o`,
/// `gate|up`, `down`).
pub const PROJ_SUBMODULES: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_checkpoint_config() {
        let dir = crate::nemotron_decision::eval::model_dir();
        if !dir.join("config.json").exists() {
            return;
        }
        let c = DecisionConfig::load(&dir).unwrap();
        assert_eq!((c.hidden, c.layers, c.heads, c.kv_heads, c.head_dim), (4096, 34, 32, 8, 128));
        assert_eq!((c.intermediate, c.vocab), (14336, 131072));
        assert_eq!(c.rope.original_max_position_embeddings, 16384);
        assert_eq!(c.rope.llama_4_scaling_beta, 0.1);
        let q = c.quant.as_ref().unwrap();
        assert_eq!(q.layers.len(), 238);
        assert_eq!(c.algo(0, "self_attn.q_proj").unwrap(), QuantAlgo::Fp8);
        assert_eq!(c.algo(19, "self_attn.q_proj").unwrap(), QuantAlgo::Nvfp4);
        assert_eq!(c.algo(33, "mlp.down_proj").unwrap(), QuantAlgo::Fp8);
        assert_eq!(q.algo("lm_head").unwrap(), QuantAlgo::Bf16);
        let fp8 = q.layers.values().filter(|a| **a == QuantAlgo::Fp8).count();
        assert_eq!(fp8, 99);
    }

    #[test]
    fn rejects_causal_and_reads_nested() {
        let t = r#"{"hidden_size":4096,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
            "num_hidden_layers":1,"intermediate_size":14336,"vocab_size":10,"rms_norm_eps":1e-5,
            "max_position_embeddings":10,"is_causal":true,
            "rope_parameters":{"rope_type":"yarn","rope_theta":1.0,"factor":16.0,"original_max_position_embeddings":16384}}"#;
        assert!(DecisionConfig::parse(t).is_err());
        let ok = t.replace("\"is_causal\":true", "\"is_causal\":false");
        let c = DecisionConfig::parse(&ok).unwrap();
        assert!(c.quant.is_none());
        let nested = format!("{{\"model_type\":\"ministral3\",\"text_config\":{ok}}}");
        assert_eq!(DecisionConfig::parse(&nested).unwrap().hidden, 4096);
        let bad_head = ok.replace("\"head_dim\":128", "\"head_dim\":64");
        assert!(DecisionConfig::parse(&bad_head).is_err());
        // A null top-level sliding_window must not hide a nested one.
        let nested_sw = ok.replace("\"is_causal\":false", "\"is_causal\":false,\"sliding_window\":4096");
        let sw = format!("{{\"model_type\":\"ministral3\",\"sliding_window\":null,\"text_config\":{nested_sw}}}");
        assert!(DecisionConfig::parse(&sw).is_err());
        let sw_null = format!("{{\"model_type\":\"ministral3\",\"sliding_window\":null,\"text_config\":{ok}}}");
        assert!(DecisionConfig::parse(&sw_null).is_ok());
    }
}
