//! `config.json` / `generation_config.json` for Qwen4-35B-A3B
//! (`model_type = "qwen4_moe"`, text decoder in `text_config`).
//!
//! The kernels are specialized for the published shapes (RESEARCH §3): every
//! shape-bearing field is checked against the constants below, so a different
//! checkpoint fails at load instead of mis-indexing. Owner: workstream E.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::path::Path;

// ---- Shapes (RESEARCH §3) ---------------------------------------------------

pub const HIDDEN: usize = 2048;
pub const LAYERS: usize = 40;
pub const VOCAB: usize = 248_320;
pub const RMS_EPS: f32 = 1e-6;
/// Hyper-connections: 4 residual streams of `HIDDEN`, rank-256 mixer.
pub const HC: usize = 4;
pub const RESID: usize = HC * HIDDEN;
pub const HC_RANK: usize = 256;
/// QSA (full-attention layers 3, 7, ..., 39).
pub const FULL_INTERVAL: usize = 4;
pub const NUM_HEADS: usize = 16;
pub const NUM_KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const ROPE_DIM: usize = 64;
pub const ROPE_THETA: f64 = 1e7;
pub const IDX_HEADS: usize = 4;
pub const IDX_DIM: usize = 128;
/// Tokens per pooled indexer key, and groups picked per query (2048 / 4).
pub const IDX_RATIO: usize = 4;
pub const IDX_BUDGET: usize = 2048;
pub const IDX_TOPK: usize = IDX_BUDGET / IDX_RATIO;
/// Gated DeltaNet (the other 30 layers).
pub const GDN_QK_HEADS: usize = 16;
pub const GDN_V_HEADS: usize = 32;
pub const GDN_DK: usize = 128;
pub const GDN_DV: usize = 128;
pub const GDN_CONV: usize = 4;
pub const GDN_QKV: usize = 2 * GDN_QK_HEADS * GDN_DK + GDN_V_HEADS * GDN_DV; // 8192 conv channels
pub const GDN_Z: usize = GDN_V_HEADS * GDN_DV; // 4096
/// MoE (every layer).
pub const NUM_EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const MOE_INTER: usize = 512;
pub const SHARED_INTER: usize = 512;
/// PLE / engram at decoder layer index 1 (`ple_layer_ids = [2]`, one-indexed).
pub const PLE_LAYER: usize = 1;
pub const PLE_DIM: usize = 2048;
pub const PLE_CONV: usize = 4;
/// Dilation of the PLE conv (taps t-9, t-6, t-3, t; RESEARCH §5.6). Not in
/// config.json; fixed by the module.
pub const PLE_DIL: usize = 3;
pub const NGRAM: usize = 3;
pub const HEADS_PER_NGRAM: usize = 8;
pub const ENGRAM_HEADS: usize = 2 * HEADS_PER_NGRAM; // bigram + trigram
pub const ENGRAM_DIM: usize = PLE_DIM / ENGRAM_HEADS; // 128
pub const ENGRAM_SHARDS: usize = 128;

// ---- Fused row layouts (PLAN §4 "Shared conventions") ----------------------

/// GDN `in_proj` Q8_0 `[GDN_PROJ_ROWS, HIDDEN]`: q | k | v | z | b | a.
pub const GDN_Q0: usize = 0;
pub const GDN_K0: usize = 2048;
pub const GDN_V0: usize = 4096;
pub const GDN_Z0: usize = 8192;
pub const GDN_B0: usize = 12288;
pub const GDN_A0: usize = 12320;
pub const GDN_PROJ_ROWS: usize = 12352;
/// QSA `q|gate|k|v` Q8_0 `[QSA_PROJ_ROWS, HIDDEN]`: per head h, q at
/// `h*512 + [0,256)` and gate at `h*512 + [256,512)`; then k, v.
pub const QSA_K0: usize = 8192;
pub const QSA_V0: usize = 8704;
pub const QSA_PROJ_ROWS: usize = 9216;
/// Indexer f16 `[640, HIDDEN]`: iq 4×128 | ik 128.
pub const IDX_PROJ_ROWS: usize = IDX_HEADS * IDX_DIM + IDX_DIM;
/// HC `down_inject` Q8_0 `[HC_DI_ROWS, RESID]`: down 0..256 | inject 256..260 | zero pad.
pub const HC_INJ0: usize = HC_RANK;
pub const HC_DI_ROWS: usize = 264;
/// Router f16 `[ROUTER_ROWS, HIDDEN]`: 256 routed | 1 shared-expert gate | zero pad.
pub const ROUTER_SHARED: usize = NUM_EXPERTS;
pub const ROUTER_ROWS: usize = 264;

// ---- Special tokens ----------------------------------------------------------

/// `<|endoftext|>`: text-config bos/eos/pad and the PLE n-gram boundary token.
pub const EOS_TOKEN: u32 = 248_044;
/// `<|im_end|>`: chat end of turn.
pub const IM_END: u32 = 248_046;

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub rope_type: String,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    #[serde(default)]
    pub mrope_interleaved: bool,
    #[serde(default)]
    pub mrope_section: Vec<usize>,
}

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<String>,
    pub full_attention_interval: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub hidden_act: String,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rope_parameters: RopeParameters,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub output_gate_type: String,
    pub mamba_ssm_dtype: String,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    /// Class default `true` (absent from config.json).
    #[serde(default = "yes")]
    pub norm_topk_prob: bool,
    pub hc_count: usize,
    /// 256 in config.json; the class default is 320, so never assume it.
    pub hc_lowrank: usize,
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: u64,
    pub make_ngram_vocab_size_divisible_by: u64,
    pub split_ngram_parts: usize,
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct RawQuant {
    #[serde(default)]
    quant_method: Option<String>,
    #[serde(default)]
    quant_algo: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawConfig {
    model_type: String,
    text_config: Qwen4TextConfig,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    quantization_config: Option<RawQuant>,
}

/// `eos_token_id` is an int or a list in generation configs.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(u32),
    Many(Vec<u32>),
}

#[derive(Debug, Clone, Deserialize)]
struct RawGeneration {
    #[serde(default)]
    eos_token_id: Option<OneOrMany>,
    #[serde(default)]
    do_sample: Option<bool>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f32>,
}

/// `generation_config.json` (stop ids and the thinking-mode sampling
/// defaults; RESEARCH §3, §8). Missing fields fall back to the Qwen card.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationDefaults {
    pub eos_token_ids: Vec<u32>,
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

impl Default for GenerationDefaults {
    fn default() -> Self {
        Self { eos_token_ids: vec![IM_END, EOS_TOKEN], do_sample: true, temperature: 1.0, top_k: 20, top_p: 0.95 }
    }
}

impl GenerationDefaults {
    fn parse(json: &str) -> Result<Self> {
        let raw: RawGeneration = serde_json::from_str(json)?;
        let d = Self::default();
        Ok(Self {
            eos_token_ids: match raw.eos_token_id {
                Some(OneOrMany::One(id)) => vec![id],
                Some(OneOrMany::Many(ids)) if !ids.is_empty() => ids,
                _ => d.eos_token_ids,
            },
            do_sample: raw.do_sample.unwrap_or(d.do_sample),
            temperature: raw.temperature.unwrap_or(d.temperature),
            top_k: raw.top_k.unwrap_or(d.top_k),
            top_p: raw.top_p.unwrap_or(d.top_p),
        })
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub text: Qwen4TextConfig,
    pub generation: GenerationDefaults,
    pub image_token_id: Option<u32>,
    /// `quantization_config.quant_method` (`modelopt` for the RadixArk
    /// NVFP4 checkpoint; `None` for BF16).
    pub quant_method: Option<String>,
    pub quant_algo: Option<String>,
}

impl Qwen4Config {
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let text =
            std::fs::read_to_string(&path).with_context(|| format!("failed to read {}", path.display()))?;
        let mut cfg = Self::parse(&text).with_context(|| format!("bad {}", path.display()))?;
        let gpath = model_dir.join("generation_config.json");
        if gpath.exists() {
            let g = std::fs::read_to_string(&gpath)?;
            cfg.generation =
                GenerationDefaults::parse(&g).with_context(|| format!("failed to parse {}", gpath.display()))?;
        }
        Ok(cfg)
    }

    /// Parses and validates a `config.json` body (generation defaults from
    /// the Qwen card; `from_model_dir` reads `generation_config.json`).
    pub fn parse(json: &str) -> Result<Self> {
        let raw: RawConfig = serde_json::from_str(json)?;
        ensure!(raw.model_type == "qwen4_moe", "expected model_type qwen4_moe, got {}", raw.model_type);
        let (quant_method, quant_algo) =
            raw.quantization_config.map_or((None, None), |q| (q.quant_method, q.quant_algo));
        let cfg = Self {
            text: raw.text_config,
            generation: GenerationDefaults::default(),
            image_token_id: raw.image_token_id,
            quant_method,
            quant_algo,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        let t = &self.text;
        macro_rules! eq {
            ($field:expr, $want:expr) => {
                ensure!($field == $want, "{} = {:?}, expected {:?}", stringify!($field), $field, $want)
            };
        }
        eq!(t.hidden_size, HIDDEN);
        eq!(t.num_hidden_layers, LAYERS);
        eq!(t.vocab_size, VOCAB);
        eq!(t.hidden_act.as_str(), "silu");
        ensure!((t.rms_norm_eps - RMS_EPS as f64).abs() < 1e-12, "rms_norm_eps {}", t.rms_norm_eps);
        eq!(t.tie_word_embeddings, false);
        eq!(t.attention_bias, false);
        // Layer pattern: [lin, lin, lin, full] x 10.
        eq!(t.full_attention_interval, FULL_INTERVAL);
        eq!(t.layer_types.len(), LAYERS);
        for (l, ty) in t.layer_types.iter().enumerate() {
            let want = if l % FULL_INTERVAL == FULL_INTERVAL - 1 { "full_attention" } else { "linear_attention" };
            ensure!(ty == want, "layer_types[{l}] = {ty}, expected {want}");
        }
        // QSA.
        eq!(t.num_attention_heads, NUM_HEADS);
        eq!(t.num_key_value_heads, NUM_KV_HEADS);
        eq!(t.head_dim, HEAD_DIM);
        let r = &t.rope_parameters;
        eq!(r.rope_type.as_str(), "default");
        eq!(r.rope_theta, ROPE_THETA);
        eq!((r.partial_rotary_factor * HEAD_DIM as f64) as usize, ROPE_DIM);
        // Interleaved M-RoPE reduces to plain RoPE for text (T = H = W = pos).
        ensure!(
            r.mrope_section.is_empty() || r.mrope_section.iter().sum::<usize>() == ROPE_DIM / 2,
            "mrope_section {:?} does not cover {} frequencies",
            r.mrope_section,
            ROPE_DIM / 2
        );
        eq!(t.indexer_n_heads, IDX_HEADS);
        eq!(t.indexer_kv_heads, 1);
        eq!(t.indexer_head_dim, IDX_DIM);
        eq!(t.indexer_budget, IDX_BUDGET);
        eq!(t.indexer_compress_ratio, IDX_RATIO);
        // GDN.
        eq!(t.linear_num_key_heads, GDN_QK_HEADS);
        eq!(t.linear_num_value_heads, GDN_V_HEADS);
        eq!(t.linear_key_head_dim, GDN_DK);
        eq!(t.linear_value_head_dim, GDN_DV);
        eq!(t.linear_conv_kernel_dim, GDN_CONV);
        eq!(t.output_gate_type.as_str(), "sigmoid");
        eq!(t.mamba_ssm_dtype.as_str(), "float32");
        // MoE.
        eq!(t.num_experts, NUM_EXPERTS);
        eq!(t.num_experts_per_tok, TOP_K);
        eq!(t.moe_intermediate_size, MOE_INTER);
        eq!(t.shared_expert_intermediate_size, SHARED_INTER);
        eq!(t.norm_topk_prob, true);
        // Hyper-connections.
        eq!(t.hc_count, HC);
        eq!(t.hc_lowrank, HC_RANK);
        // PLE / engram.
        eq!(t.ple_layer_ids.as_slice(), &[PLE_LAYER + 1][..]);
        eq!(t.ple_embed_dim, PLE_DIM);
        eq!(t.ple_conv_kernel_size, PLE_CONV);
        eq!(t.ngram_size, NGRAM);
        eq!(t.heads_per_ngram, HEADS_PER_NGRAM);
        eq!(t.split_ngram_parts, ENGRAM_SHARDS);
        eq!(t.ngram_vocab_size_base, 10_000_000);
        if let Some(e) = t.eos_token_id {
            eq!(e, EOS_TOKEN);
        }
        Ok(())
    }

    pub fn is_qsa(&self, layer: usize) -> bool {
        self.text.layer_types[layer] == "full_attention"
    }

    /// Index of `layer` among the layers of its kind (GDN state slot or QSA
    /// cache slot): layer 7 is QSA 1, layer 8 is GDN 6.
    pub fn kind_index(&self, layer: usize) -> usize {
        let q = self.is_qsa(layer);
        (0..layer).filter(|&l| self.is_qsa(l) == q).count()
    }

    pub fn num_qsa(&self) -> usize {
        (0..LAYERS).filter(|&l| self.is_qsa(l)).count()
    }

    pub fn num_gdn(&self) -> usize {
        LAYERS - self.num_qsa()
    }

    /// Generation stop ids (`<|im_end|>`, `<|endoftext|>`).
    pub fn stop_ids(&self) -> &[u32] {
        &self.generation.eos_token_ids
    }
}

/// RoPE inverse frequencies for the 64 rotary dims, as HF computes them:
/// `1 / theta ** (arange(0, 64, 2).float() / 64)` entirely in f32 (RESEARCH
/// §5.5, PLAN §4). Computing in f64 and casting differs by 1 ulp in 16 of the
/// 32 entries (up to 2e-3 rad of angle at 64K); `rope_inv_freq_matches_torch`
/// pins the bits.
pub fn rope_inv_freq() -> [f32; ROPE_DIM / 2] {
    std::array::from_fn(|j| 1.0f32 / (ROPE_THETA as f32).powf((2 * j) as f32 / ROPE_DIM as f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// torch f32 bits of `1 / 1e7 ** (arange(0, 64, 2).float() / 64)`
    /// (workstream B, checked with numpy f32 `power`).
    #[test]
    fn rope_inv_freq_matches_torch() {
        const TORCH: [u32; 32] = [
            0x3f800000, 0x3f1ab32b, 0x3ebaf81b, 0x3e61f835, 0x3e088d77, 0x3da50956, 0x3d47763f, 0x3cf11177, 0x3c91ad39,
            0x3c301052, 0x3bd4ca15, 0x3b80967d, 0x3b1b690d, 0x3abbd3ed, 0x3a6301e2, 0x3a092e02, 0x39a5cb60, 0x394860c1,
            0x38f22ce2, 0x3892587e, 0x3830df52, 0x37d5c441, 0x37812dab, 0x371c1fc4, 0x36bcb0c1, 0x36640cc6, 0x3609cf4a,
            0x35a68e4c, 0x35494c57, 0x34f3499d, 0x3493048e, 0x3431af44,
        ];
        let got = rope_inv_freq().map(f32::to_bits);
        assert_eq!(got, TORCH, "{got:x?}");
    }

    #[test]
    fn real_config_validates() {
        let c = Qwen4Config::parse(include_str!("testdata/config.json")).unwrap();
        assert_eq!(c.quant_method.as_deref(), Some("modelopt"));
        assert_eq!(c.num_qsa(), 10);
        assert_eq!(c.num_gdn(), 30);
        let qsa: Vec<usize> = (0..LAYERS).filter(|&l| c.is_qsa(l)).collect();
        assert_eq!(qsa, (0..10).map(|i| 4 * i + 3).collect::<Vec<_>>());
        assert_eq!((c.kind_index(7), c.kind_index(8), c.kind_index(39)), (1, 6, 9));
        assert_eq!(c.text.rope_parameters.mrope_section, vec![11, 11, 10]);
        assert_eq!(GDN_QKV, 8192);
        assert_eq!(GDN_A0 + GDN_V_HEADS, GDN_PROJ_ROWS);
        assert_eq!(QSA_V0 + NUM_KV_HEADS * HEAD_DIM, QSA_PROJ_ROWS);
        assert_eq!(IDX_PROJ_ROWS, 640);
    }

    #[test]
    fn generation_config_parses() {
        let g = GenerationDefaults::parse(include_str!("testdata/generation_config.json")).unwrap();
        assert_eq!(g, GenerationDefaults::default());
        let one = GenerationDefaults::parse(r#"{"eos_token_id": 248046}"#).unwrap();
        assert_eq!(one.eos_token_ids, vec![IM_END]);
    }

    #[test]
    fn rejects_other_shapes() {
        let json = include_str!("testdata/config.json").replace("\"hc_lowrank\": 256", "\"hc_lowrank\": 320");
        let e = Qwen4Config::parse(&json).unwrap_err().to_string();
        assert!(e.contains("hc_lowrank"), "{e}");
    }

    /// The downloaded checkpoint, when present (`GROUT_QWEN4_MODEL` or the
    /// default path).
    #[test]
    fn model_dir_config_if_present() {
        let dir = std::env::var("GROUT_QWEN4_MODEL")
            .unwrap_or_else(|_| "/home/jason/src/hf_models/qwen4_35b_a3b_nvfp4".into());
        let dir = Path::new(&dir);
        if !dir.join("config.json").exists() {
            eprintln!("skipping: no {}", dir.display());
            return;
        }
        let c = Qwen4Config::from_model_dir(dir).unwrap();
        assert_eq!(c.stop_ids(), &[IM_END, EOS_TOKEN]);
        assert_eq!(c.generation.top_k, 20);
    }

    #[test]
    fn inv_freq_endpoints() {
        let f = rope_inv_freq();
        assert_eq!(f[0], 1.0);
        assert!((f[31] / (1e7f64.powf(-62.0 / 64.0) as f32) - 1.0).abs() < 1e-6);
    }
}
