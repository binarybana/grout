//! `config.json` / `generation_config.json` of Muse-Glimmer-1.5-30B. Owner: CORE.
//!
//! The kernels are specialized for the published shapes: every shape- or semantics-bearing field is checked against
//! the constants below, so a different checkpoint fails at load instead of mis-indexing.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

pub const HIDDEN: usize = 6656;
pub const INTER: usize = 19968;
pub const LAYERS: usize = 52;
pub const VOCAB: usize = 202_048;
pub const HEADS: usize = 32;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
/// q (and output gate) width.
pub const Q_WIDTH: usize = HEADS * HEAD_DIM;
/// k (and v) width.
pub const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
/// Sliding window including the query itself: a local query at `p` sees keys `p - WINDOW < k <= p`.
pub const WINDOW: usize = 2048;
/// Layer `l` is global (NoPE, full causal) iff `l % GLOBAL_EVERY == GLOBAL_EVERY - 1`.
pub const GLOBAL_EVERY: usize = 4;
pub const ROPE_THETA: f64 = 500_000.0;
pub const RMS_EPS: f32 = 1e-5;
pub const POST_NORM_EPS: f32 = 1e-8;
pub const QK_SCALE: f32 = 3.87;
pub const SOFTCAP: f32 = 20.0;
pub const MAX_POSITIONS: usize = 1 << 20;

/// Fused attention projection rows `q | k | v | gate` (`[QKVG_ROWS, HIDDEN]`).
pub const QKVG_Q0: usize = 0;
pub const QKVG_K0: usize = Q_WIDTH;
pub const QKVG_V0: usize = QKVG_K0 + KV_WIDTH;
pub const QKVG_G0: usize = QKVG_V0 + KV_WIDTH;
pub const QKVG_ROWS: usize = QKVG_G0 + Q_WIDTH;

pub const BOS: u32 = 200_000;
pub const END_OF_TEXT: u32 = 200_001;
pub const EOM: u32 = 200_007;
pub const EOT: u32 = 200_008;
pub const IMAGE_TOKEN: u32 = 200_092;

/// Whether layer `l` is a global (full attention, NoPE) layer.
pub const fn is_global(l: usize) -> bool {
    l % GLOBAL_EVERY == GLOBAL_EVERY - 1
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub rope_type: String,
    pub rope_theta: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub layer_types: Vec<String>,
    pub layer_rope_theta: Vec<f64>,
    pub rope_parameters: RopeParameters,
    pub rms_norm_eps: f64,
    pub post_norm_eps: f64,
    pub qk_scale_factor: f64,
    pub output_multiplier: f64,
    pub final_logit_softcapping: f64,
    pub hidden_activation: String,
    pub attention_bias: bool,
    pub tie_word_embeddings: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct QuantEntry {
    pub quant_algo: String,
    #[serde(default)]
    pub group_size: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct QuantizationConfig {
    pub quant_method: String,
    pub quant_algo: String,
    pub quantized_layers: HashMap<String, QuantEntry>,
}

/// `generation_config.json` (sampling defaults and stop tokens).
#[derive(Debug, Clone, Deserialize)]
pub struct GenerationConfig {
    pub bos_token_id: u32,
    pub eos_token_id: Vec<u32>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
}

impl Default for GenerationConfig {
    /// The published values.
    fn default() -> Self {
        Self { bos_token_id: BOS, eos_token_id: vec![END_OF_TEXT, EOT], temperature: 1.0, top_p: 0.95, top_k: 64 }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct GlimmerConfig {
    pub model_type: String,
    #[serde(default)]
    pub image_token_id: Option<u32>,
    pub text_config: TextConfig,
    /// Parsed by the vision module.
    #[serde(default)]
    pub vision_config: serde_json::Value,
    #[serde(default)]
    pub quantization_config: Option<QuantizationConfig>,
}

/// Weight format of a quantized text module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextQuant {
    /// NVFP4 weights with a static activation `input_scale` (the MLP).
    W4A4,
    /// NVFP4 weights, unquantized activations (attention, embedding, lm_head).
    W4A16,
}

impl GlimmerConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let text = std::fs::read_to_string(&p).with_context(|| format!("failed to read {}", p.display()))?;
        Self::parse(&text).with_context(|| format!("{}", p.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let c: Self = serde_json::from_str(text)?;
        c.validate()?;
        Ok(c)
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.model_type == "muse_glimmer", "model_type `{}`, expected muse_glimmer", self.model_type);
        let t = &self.text_config;
        let dim = |name: &str, got: usize, want: usize| -> Result<()> {
            ensure!(got == want, "unsupported {name} = {got} (the Glimmer kernels are built for {want})");
            Ok(())
        };
        dim("hidden_size", t.hidden_size, HIDDEN)?;
        dim("intermediate_size", t.intermediate_size, INTER)?;
        dim("num_hidden_layers", t.num_hidden_layers, LAYERS)?;
        dim("num_attention_heads", t.num_attention_heads, HEADS)?;
        dim("num_key_value_heads", t.num_key_value_heads, KV_HEADS)?;
        dim("head_dim", t.head_dim, HEAD_DIM)?;
        dim("vocab_size", t.vocab_size, VOCAB)?;
        dim("sliding_window", t.sliding_window, WINDOW)?;
        dim("max_position_embeddings", t.max_position_embeddings, MAX_POSITIONS)?;
        dim("layer_types length", t.layer_types.len(), LAYERS)?;
        dim("layer_rope_theta length", t.layer_rope_theta.len(), LAYERS)?;
        for l in 0..LAYERS {
            let (ty, th) = if is_global(l) { ("full_attention", 0.0) } else { ("sliding_attention", ROPE_THETA) };
            ensure!(t.layer_types[l] == ty, "layer {l}: type {}, expected {ty}", t.layer_types[l]);
            ensure!(t.layer_rope_theta[l] == th, "layer {l}: rope theta {}, expected {th}", t.layer_rope_theta[l]);
        }
        ensure!(
            t.rope_parameters.rope_type == "default" && t.rope_parameters.rope_theta == ROPE_THETA,
            "unsupported rope_parameters {:?}",
            t.rope_parameters
        );
        let f = |name: &str, got: f64, want: f32| -> Result<()> {
            ensure!(got as f32 == want, "unsupported {name} = {got} (expected {want})");
            Ok(())
        };
        f("rms_norm_eps", t.rms_norm_eps, RMS_EPS)?;
        f("post_norm_eps", t.post_norm_eps, POST_NORM_EPS)?;
        f("qk_scale_factor", t.qk_scale_factor, QK_SCALE)?;
        f("final_logit_softcapping", t.final_logit_softcapping, SOFTCAP)?;
        ensure!(t.output_multiplier.is_finite() && t.output_multiplier > 0.0, "output_multiplier {}", t.output_multiplier);
        ensure!(t.hidden_activation == "silu", "hidden_activation `{}`", t.hidden_activation);
        ensure!(!t.attention_bias && !t.tie_word_embeddings, "attention_bias / tied embeddings are not supported");
        self.validate_quant()
    }

    fn validate_quant(&self) -> Result<()> {
        let q = self.quantization_config.as_ref().context("no quantization_config: grout runs the NVFP4 checkpoint only")?;
        ensure!(
            q.quant_method == "modelopt" && q.quant_algo == "MIXED_PRECISION",
            "unsupported quantization {} / {}",
            q.quant_method,
            q.quant_algo
        );
        for m in text_modules() {
            let algo = match expected_quant(&m) {
                TextQuant::W4A4 => "NVFP4",
                TextQuant::W4A16 => "W4A16_NVFP4",
            };
            let e = q.quantized_layers.get(&m).with_context(|| format!("`{m}` missing from quantized_layers"))?;
            ensure!(
                e.quant_algo == algo && e.group_size.unwrap_or(16) == 16,
                "`{m}`: quantization {} / group {:?}, expected {algo} / 16",
                e.quant_algo,
                e.group_size
            );
        }
        Ok(())
    }

    pub fn output_multiplier(&self) -> f32 {
        self.text_config.output_multiplier as f32
    }
}

impl GenerationConfig {
    /// The published defaults if the file is missing.
    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join("generation_config.json");
        if !p.exists() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(&p).with_context(|| format!("failed to read {}", p.display()))?;
        serde_json::from_str(&text).with_context(|| format!("failed to parse {}", p.display()))
    }
}

/// Every quantized text module.
pub fn text_modules() -> Vec<String> {
    let mut v = vec!["lm_head".to_string(), "model.language_model.embed_tokens".to_string()];
    for l in 0..LAYERS {
        for s in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.gate_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ] {
            v.push(format!("model.language_model.layers.{l}.{s}"));
        }
    }
    v
}

pub fn expected_quant(module: &str) -> TextQuant {
    if module.contains(".mlp.") { TextQuant::W4A4 } else { TextQuant::W4A16 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal config with the published text fields.
    fn sample() -> serde_json::Value {
        let types: Vec<&str> = (0..LAYERS).map(|l| if is_global(l) { "full_attention" } else { "sliding_attention" }).collect();
        let thetas: Vec<f64> = (0..LAYERS).map(|l| if is_global(l) { 0.0 } else { ROPE_THETA }).collect();
        let layers: serde_json::Map<String, serde_json::Value> = text_modules()
            .into_iter()
            .map(|m| {
                let a = if expected_quant(&m) == TextQuant::W4A4 { "NVFP4" } else { "W4A16_NVFP4" };
                (m, serde_json::json!({"quant_algo": a, "group_size": 16}))
            })
            .collect();
        serde_json::json!({
            "model_type": "muse_glimmer",
            "text_config": {
                "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 52, "num_attention_heads": 32,
                "num_key_value_heads": 2, "head_dim": 128, "vocab_size": 202048, "max_position_embeddings": 1048576,
                "sliding_window": 2048, "layer_types": types, "layer_rope_theta": thetas,
                "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
                "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0,
                "hidden_activation": "silu", "attention_bias": false, "tie_word_embeddings": false
            },
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": layers}
        })
    }

    #[test]
    fn accepts_published_rejects_changed() {
        let ok = sample();
        GlimmerConfig::parse(&ok.to_string()).unwrap();
        for (path, v) in [
            ("/text_config/sliding_window", serde_json::json!(4096)),
            ("/text_config/layer_types/3", serde_json::json!("sliding_attention")),
            ("/text_config/layer_rope_theta/0", serde_json::json!(10000.0)),
            ("/text_config/qk_scale_factor", serde_json::json!(1.0)),
            ("/quantization_config/quantized_layers/lm_head/quant_algo", serde_json::json!("NVFP4")),
        ] {
            let mut bad = ok.clone();
            *bad.pointer_mut(path).unwrap() = v;
            assert!(GlimmerConfig::parse(&bad.to_string()).is_err(), "{path} accepted");
        }
    }

    #[test]
    fn published_files_parse_if_present() {
        let dir = std::env::var("GROUT_GLIMMER_DIR").unwrap_or_else(|_| "../hf_models/muse_glimmer_1_5_nvfp4".into());
        let dir = Path::new(&dir);
        if !dir.join("config.json").exists() {
            eprintln!("SKIP: no checkpoint at {}", dir.display());
            return;
        }
        GlimmerConfig::load(dir).unwrap();
        let g = GenerationConfig::load(dir).unwrap();
        assert_eq!(g.eos_token_id, vec![END_OF_TEXT, EOT]);
    }
}
