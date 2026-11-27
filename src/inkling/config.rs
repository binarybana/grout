//! `config.json` for Inkling-2-Mini (`model_type = "inkling2_loop"`).
//!
//! Only the text decoder and the DSpark draft head (`mtp_config`, see
//! `dspark.rs`) are read; the vision tower is not used by this engine.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    #[serde(default)]
    pub is_varloop: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InklingTextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub swa_head_dim: usize,
    pub swa_num_attention_heads: usize,
    pub swa_num_key_value_heads: usize,
    pub sliding_window_size: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub log_scaling_n_floor: f32,
    pub log_scaling_alpha: f32,
    pub rms_norm_eps: f32,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub local_layer_ids: Vec<usize>,
    pub sconv_kernel_size: usize,
    pub final_logit_softcapping: f32,
    pub n_layers_per_attn_res_block: usize,
    pub attn_res_normalize_values: bool,
    pub use_value_norm_no_gamma: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub use_gate_bias: bool,
    pub loop_config: LoopConfig,
    #[serde(default)]
    pub q_bias: bool,
    #[serde(default)]
    pub o_bias: bool,
}

/// `mtp_config`: the DSpark/DFlare block drafter in `mtp.safetensors`.
#[derive(Debug, Clone, Deserialize)]
pub struct MtpConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window_size: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub markov_head_type: String,
    pub target_layer_ids: Vec<usize>,
    #[serde(default)]
    pub q_bias: bool,
    #[serde(default)]
    pub o_bias: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct RawConfig {
    model_type: String,
    eos_token_id: u32,
    text_config: InklingTextConfig,
    #[serde(default)]
    mtp_config: Option<MtpConfig>,
}

#[derive(Debug, Clone)]
pub struct InklingConfig {
    pub text: InklingTextConfig,
    pub eos_token_id: u32,
    pub mtp: Option<MtpConfig>,
}

impl InklingConfig {
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let raw: RawConfig = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        ensure!(
            raw.model_type == "inkling2_loop",
            "expected model_type inkling2_loop, got {}",
            raw.model_type
        );
        let cfg = Self {
            text: raw.text_config,
            eos_token_id: raw.eos_token_id,
            mtp: raw.mtp_config,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// The engine's kernels are specialized for the published Inkling-2-Mini
    /// shapes; refuse anything else rather than silently mis-indexing.
    fn validate(&self) -> Result<()> {
        let t = &self.text;
        ensure!(
            t.hidden_size == HIDDEN,
            "hidden_size {} != {HIDDEN}",
            t.hidden_size
        );
        ensure!(
            t.head_dim == HEAD_DIM && t.swa_head_dim == HEAD_DIM,
            "head_dim must be {HEAD_DIM}"
        );
        ensure!(
            t.num_attention_heads == NUM_HEADS && t.swa_num_attention_heads == NUM_HEADS,
            "num_attention_heads must be {NUM_HEADS}"
        );
        ensure!(
            t.num_key_value_heads == NUM_KV_HEADS && t.swa_num_key_value_heads == NUM_KV_HEADS,
            "num_key_value_heads must be {NUM_KV_HEADS}"
        );
        ensure!(t.d_rel == D_REL, "d_rel must be {D_REL}");
        ensure!(
            t.rel_extent == REL_EXTENT && t.sliding_window_size == REL_EXTENT,
            "rel_extent and sliding_window_size must both be {REL_EXTENT}"
        );
        ensure!(
            t.sconv_kernel_size == CONV_K,
            "sconv_kernel_size must be {CONV_K}"
        );
        ensure!(
            t.n_routed_experts == NUM_EXPERTS,
            "n_routed_experts must be {NUM_EXPERTS}"
        );
        ensure!(
            t.num_experts_per_tok == TOP_K,
            "num_experts_per_tok must be {TOP_K}"
        );
        ensure!(t.n_shared_experts == 0, "shared experts are not supported");
        ensure!(
            t.intermediate_size == INTERMEDIATE,
            "intermediate_size must be {INTERMEDIATE}"
        );
        ensure!(
            t.loop_config.gate_rank == GATE_RANK,
            "loop gate_rank must be {GATE_RANK}"
        );
        ensure!(
            !t.loop_config.is_varloop,
            "variable-depth looping is not supported"
        );
        ensure!(!t.q_bias && !t.o_bias, "attention biases are not supported");
        ensure!(
            t.attn_res_normalize_values,
            "attn_res_normalize_values=false is not supported"
        );
        ensure!(
            t.use_value_norm_no_gamma,
            "use_value_norm_no_gamma=false is not supported"
        );
        let block = t.n_layers_per_attn_res_block;
        let lc = &t.loop_config;
        ensure!(
            lc.core_start > 0 && lc.core_start % block == 0 && lc.core_end % block == 0,
            "loop bounds must be multiples of n_layers_per_attn_res_block"
        );
        ensure!(
            lc.core_end <= t.num_hidden_layers && lc.core_start < lc.core_end,
            "bad loop bounds"
        );
        ensure!(lc.num_passes >= 1, "loop num_passes must be >= 1");
        // Block-state slots (see `engine.rs`): one per block boundary, plus one
        // for the previous pass' last boundary state.
        ensure!(
            t.num_hidden_layers / block + 1 <= MAX_BLOCK_SLOTS,
            "too many attention-residual blocks for {MAX_BLOCK_SLOTS} slots"
        );
        Ok(())
    }

    /// Checks `mtp_config` against the shapes `dspark.rs` is specialized for.
    pub fn validate_mtp(&self) -> Result<&MtpConfig> {
        let m = self.mtp.as_ref().context("config.json has no mtp_config")?;
        ensure!(
            m.markov_head_type == "rnn_hidden",
            "markov_head_type {} is not supported",
            m.markov_head_type
        );
        ensure!(m.block_size == MTP_BLOCK, "mtp block_size must be {MTP_BLOCK}");
        ensure!(m.hidden_size == HIDDEN, "mtp hidden_size must be {HIDDEN}");
        ensure!(
            m.num_hidden_layers == MTP_LAYERS,
            "mtp num_hidden_layers must be {MTP_LAYERS}"
        );
        ensure!(
            m.num_attention_heads == NUM_HEADS
                && m.num_key_value_heads == NUM_KV_HEADS
                && m.head_dim == HEAD_DIM,
            "mtp attention shape must be {NUM_HEADS}/{NUM_KV_HEADS} heads of {HEAD_DIM}"
        );
        ensure!(
            m.intermediate_size == MTP_INTERMEDIATE,
            "mtp intermediate_size must be {MTP_INTERMEDIATE}"
        );
        ensure!(m.markov_rank == MTP_RANK, "markov_rank must be {MTP_RANK}");
        ensure!(!m.q_bias && !m.o_bias, "mtp attention biases are not supported");
        let taps = &m.target_layer_ids;
        ensure!(
            taps.len() == MTP_TAPS && taps.windows(2).all(|w| w[0] < w[1]),
            "target_layer_ids must be {MTP_TAPS} sorted layer visits"
        );
        ensure!(
            taps[MTP_TAPS - 1] == self.num_cache_layers(),
            "the last target_layer_id must be the final-norm output ({})",
            self.num_cache_layers()
        );
        ensure!(
            m.local_layer_ids.iter().all(|&l| l < MTP_LAYERS),
            "bad mtp local_layer_ids"
        );
        Ok(m)
    }

    pub fn is_sliding(&self, layer: usize) -> bool {
        self.text.local_layer_ids.contains(&layer)
    }

    pub fn is_loop_layer(&self, layer: usize) -> bool {
        let lc = &self.text.loop_config;
        (lc.core_start..lc.core_end).contains(&layer)
    }

    pub fn is_block_boundary(&self, layer: usize) -> bool {
        layer % self.text.n_layers_per_attn_res_block == 0
    }

    pub fn num_loop_layers(&self) -> usize {
        self.text.loop_config.core_end - self.text.loop_config.core_start
    }

    /// Distinct (layer, pass) applications, i.e. KV/conv cache slots.
    pub fn num_cache_layers(&self) -> usize {
        self.text.num_hidden_layers
            + (self.text.loop_config.num_passes - 1) * self.num_loop_layers()
    }

    /// Cache slot of `layer` during loop pass `pass` (0-based), mirroring the
    /// `cache_offset` arithmetic in transformers' `Inkling2LoopTextModel`.
    pub fn cache_index(&self, layer: usize, pass: usize) -> usize {
        if pass == 0 || !self.is_loop_layer(layer) {
            layer
        } else {
            let lc = &self.text.loop_config;
            self.text.num_hidden_layers
                + (pass - 1) * self.num_loop_layers()
                + (layer - lc.core_start)
        }
    }
}

pub const HIDDEN: usize = 2304;
pub const HEAD_DIM: usize = 128;
pub const NUM_HEADS: usize = 24;
pub const NUM_KV_HEADS: usize = 8;
pub const Q_DIM: usize = NUM_HEADS * HEAD_DIM;
pub const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM;
pub const D_REL: usize = 16;
pub const REL_EXTENT: usize = 1024;
pub const CONV_K: usize = 4;
pub const NUM_EXPERTS: usize = 128;
pub const TOP_K: usize = 8;
pub const INTERMEDIATE: usize = 1152;
pub const GATE_RANK: usize = 64;
pub const MAX_BLOCK_SLOTS: usize = 8;
/// DSpark draft (`mtp_config`): anchor + 7 masks per block, 3 dense layers,
/// 4 target taps, rank-256 recurrent Markov head.
pub const MTP_BLOCK: usize = 8;
/// Most tokens one speculative verify checks: a DSpark block (`MTP_BLOCK`)
/// or a long n-gram copy.
pub const VERIFY_ROWS: usize = 16;
pub const MTP_LAYERS: usize = 3;
pub const MTP_TAPS: usize = 4;
pub const MTP_INTERMEDIATE: usize = 9216;
pub const MTP_RANK: usize = 256;

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> InklingConfig {
        let json = include_str!("testdata/config.json");
        let raw: RawConfig = serde_json::from_str(json).unwrap();
        let cfg = InklingConfig {
            text: raw.text_config,
            eos_token_id: raw.eos_token_id,
            mtp: raw.mtp_config,
        };
        cfg.validate().unwrap();
        cfg
    }

    #[test]
    fn mtp_config_validates() {
        let c = cfg();
        let m = c.validate_mtp().unwrap();
        assert_eq!(m.target_layer_ids, vec![5, 23, 41, 48]);
        assert_eq!(m.local_layer_ids, vec![0, 2]);
    }

    #[test]
    fn layer_classification_matches_published_model() {
        let c = cfg();
        let global: Vec<usize> = (0..24).filter(|&l| !c.is_sliding(l)).collect();
        assert_eq!(global, vec![5, 11, 17, 23]);
        let looped: Vec<usize> = (0..24).filter(|&l| c.is_loop_layer(l)).collect();
        assert_eq!(looped, (6..18).collect::<Vec<_>>());
        let boundaries: Vec<usize> = (0..24).filter(|&l| c.is_block_boundary(l)).collect();
        assert_eq!(boundaries, vec![0, 6, 12, 18]);
    }

    #[test]
    fn cache_index_matches_transformers_offsets() {
        let c = cfg();
        assert_eq!(c.num_cache_layers(), 48);
        // Pass 0 uses the layer index for every layer.
        assert_eq!(c.cache_index(6, 0), 6);
        // transformers: cache_offset = num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
        assert_eq!(c.cache_index(6, 1), 24);
        assert_eq!(c.cache_index(17, 1), 35);
        assert_eq!(c.cache_index(6, 2), 36);
        assert_eq!(c.cache_index(17, 2), 47);
        // Non-loop layers ignore the pass.
        assert_eq!(c.cache_index(20, 2), 20);
    }
}
