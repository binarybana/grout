//! `config.json` for Inkling-2-Mini (`model_type = "inkling2_loop"`).
//!
//! Only the text decoder is read; the vision tower and the multi-token
//! prediction head are not used by this engine.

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

#[derive(Debug, Clone, Deserialize)]
struct RawConfig {
    model_type: String,
    eos_token_id: u32,
    text_config: InklingTextConfig,
}

#[derive(Debug, Clone)]
pub struct InklingConfig {
    pub text: InklingTextConfig,
    pub eos_token_id: u32,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> InklingConfig {
        let json = include_str!("testdata/config.json");
        let raw: RawConfig = serde_json::from_str(json).unwrap();
        let cfg = InklingConfig {
            text: raw.text_config,
            eos_token_id: raw.eos_token_id,
        };
        cfg.validate().unwrap();
        cfg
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
