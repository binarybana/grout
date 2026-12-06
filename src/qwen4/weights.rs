//! Qwen4 weights on the device. Struct definitions: lead (PLAN §3 P0 step 4);
//! `load` / `load_layer` bodies: workstream E, built on `inkling::upload`
//! (streaming pinned upload + on-device bf16 → f16 / Q8_0 conversion).
//!
//! Precision (PLAN §2a): routed experts stay RadixArk NVFP4; every large
//! dense projection is Q8_0 rounded from bf16 at load; router, shared-expert
//! gate, indexer and PLE key/value projections f16 (load checks bf16 → f16 is
//! lossless); norms, `A_log`, `dt_bias` and convs f32. The loader folds `+1`
//! into every zero-centred RMSNorm weight (hc_norm, q/k norms, indexer norms,
//! PLE norms); the GDN gated-norm weight stays plain. Convs are lag-major
//! `[4, C]` f32: row ℓ multiplies `x[t − ℓ·dil]`, `lag[ℓ][c] = w[c, 0, 3−ℓ]`.
//! `mtp.*` and `model.visual.*` are skipped.

use super::config::Qwen4Config;
use super::{D, Q8Weight};
use crate::qwen4_todo;
use anyhow::Result;
use cutile::core::f16;
use cutile::cuda_core::{Stream, f4e2m1fnx2, f8e4m3fn};
use std::path::Path;
use std::sync::Arc;

/// One hyper-connection mixer (`*_hyper_connection`, or the final
/// `hyper_connection_mixer`).
pub struct HcWeights {
    /// `hc_norm` `[RESID]` f32, +1 folded; grouped RMSNorm per 2048 slice.
    pub norm: D<f32>,
    /// Q8_0 `[HC_DI_ROWS = 264, RESID]`: `input_mix_weight_down` rows 0..256,
    /// `block_inject_weight` rows 256..260, rows 260..264 zero. The final
    /// mixer has no inject: rows 256..264 are zero there.
    pub down_inject: Q8Weight,
    /// Q8_0 `[RESID, HC_RANK]` (`input_mix_weight_up`).
    pub up: Q8Weight,
}

/// Gated DeltaNet (`linear_attn`, layers with `l % 4 != 3`).
pub struct GdnWeights {
    /// Q8_0 `[GDN_PROJ_ROWS = 12352, HIDDEN]`: `in_proj_qkv` (q 0..2048 |
    /// k ..4096 | v ..8192) | `in_proj_z` ..12288 | `in_proj_b` ..12320 |
    /// `in_proj_a` ..12352 (`config::GDN_*0`).
    pub proj: Q8Weight,
    /// `conv1d` lag-major `[GDN_CONV, GDN_QKV]` f32, dilation 1.
    pub conv: D<f32>,
    /// `A_log` `[GDN_V_HEADS]` f32.
    pub a_log: D<f32>,
    /// `dt_bias` `[GDN_V_HEADS]` f32.
    pub dt_bias: D<f32>,
    /// Gated-norm weight `[GDN_DV]` f32, plain (NOT 1+w).
    pub norm: D<f32>,
    /// Q8_0 `[HIDDEN, GDN_Z = 4096]` (`out_proj`).
    pub out_proj: Q8Weight,
}

/// Qwen Sparse Attention (`self_attn`, layers 3, 7, ..., 39).
pub struct QsaWeights {
    /// Q8_0 `[QSA_PROJ_ROWS = 9216, HIDDEN]`: `q_proj` as stored (per head h:
    /// q `h*512 + [0,256)`, gate `h*512 + [256,512)`) | `k_proj` 8192..8704 |
    /// `v_proj` 8704..9216.
    pub proj: Q8Weight,
    /// `q_norm`, `k_norm` `[HEAD_DIM]` f32, +1 folded.
    pub q_norm: D<f32>,
    pub k_norm: D<f32>,
    /// `indexer.index_qk_proj` f16 `[IDX_PROJ_ROWS = 640, HIDDEN]`: iq 4×128 | ik 128.
    pub indexer: D<f16>,
    /// `indexer.q_layernorm`, `indexer.k_layernorm` `[IDX_DIM]` f32, +1 folded.
    pub iq_norm: D<f32>,
    pub ik_norm: D<f32>,
    /// Q8_0 `[HIDDEN, NUM_HEADS * HEAD_DIM = 4096]` (`o_proj`).
    pub o_proj: Q8Weight,
}

/// Routed experts of one layer, RadixArk NVFP4 (E2M1 × e4m3 per 16 × f32
/// per-expert `weight_scale_2`), per-expert tensors assembled at load.
/// Static `input_scale` is ignored (prefill quantizes activations dynamically).
pub struct Nvfp4Experts {
    /// `[NUM_EXPERTS * 2 * MOE_INTER, HIDDEN / 2]` packed; rows interleaved
    /// per expert e: row `e*1024 + 2i` = gate_i, `e*1024 + 2i + 1` = up_i.
    pub w13: D<f4e2m1fnx2>,
    /// `[NUM_EXPERTS * 2 * MOE_INTER, HIDDEN / 16]` e4m3, same row order.
    pub s13: D<f8e4m3fn>,
    /// `[NUM_EXPERTS, 2]` f32: (gate, up) `weight_scale_2`; row r of w13 uses
    /// `g13[e, r & 1]`.
    pub g13: D<f32>,
    /// `[NUM_EXPERTS * HIDDEN, MOE_INTER / 2]` packed (`down_proj`).
    pub w2: D<f4e2m1fnx2>,
    /// `[NUM_EXPERTS * HIDDEN, MOE_INTER / 16]` e4m3.
    pub s2: D<f8e4m3fn>,
    /// `[NUM_EXPERTS]` f32.
    pub g2: D<f32>,
}

pub struct MoeWeights {
    /// f16 `[ROUTER_ROWS = 264, HIDDEN]`: `mlp.gate` rows 0..256 |
    /// `shared_expert_gate` row 256 | zero rows 257..264.
    pub router: D<f16>,
    pub experts: Nvfp4Experts,
    /// Q8_0 `[2 * SHARED_INTER, HIDDEN]`, rows interleaved (gate_i, up_i).
    pub shared_gate_up: Q8Weight,
    /// Q8_0 `[HIDDEN, SHARED_INTER]`.
    pub shared_down: Q8Weight,
}

/// PLE (`layers.1.ple`), excluding the host-side n-gram table (`engram`).
pub struct PleWeights {
    /// `key_proj` f16 `[RESID, PLE_DIM]` (2048 → 8192).
    pub key: D<f16>,
    /// `value_proj` f16 `[HIDDEN, PLE_DIM]`.
    pub value: D<f16>,
    /// `norm_key`, `norm_query`, `norm_conv` `[RESID]` f32, +1 folded,
    /// grouped per 2048.
    pub norm_key: D<f32>,
    pub norm_query: D<f32>,
    pub norm_conv: D<f32>,
    /// `conv1d` lag-major `[PLE_CONV, RESID]` f32, dilation `PLE_DIL` = 3.
    pub conv: D<f32>,
}

pub enum Mixer {
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

pub struct LayerWeights {
    pub attn_hc: HcWeights,
    pub mixer: Mixer,
    pub mlp_hc: HcWeights,
    pub moe: MoeWeights,
    /// Layer `PLE_LAYER` (1) only.
    pub ple: Option<PleWeights>,
}

pub struct ModelWeights {
    /// `embed_tokens` f16 `[VOCAB, HIDDEN]` (on the GPU in basic; P6 moves it
    /// to the host).
    pub embed: D<f16>,
    pub layers: Vec<LayerWeights>,
    /// `hyper_connection_mixer` (the final norm; no inject rows).
    pub final_hc: HcWeights,
    /// `lm_head` Q8_0 `[VOCAB, HIDDEN]`.
    pub lm_head: Q8Weight,
    /// Device bytes of all of the above.
    pub bytes: usize,
}

/// Loads every text-decoder weight (RESEARCH §4 names, prefix
/// `model.language_model.`) onto `stream`'s device. Owner: E.
pub fn load(model_dir: &Path, cfg: &Qwen4Config, stream: &Arc<Stream>) -> Result<ModelWeights> {
    let _ = (model_dir, cfg, stream);
    qwen4_todo!("weights::load (E)")
}

/// One decoder layer's weights (G2 tests load single layers). Owner: E.
pub fn load_layer(model_dir: &Path, cfg: &Qwen4Config, layer: usize, stream: &Arc<Stream>) -> Result<LayerWeights> {
    let _ = (model_dir, cfg, layer, stream);
    qwen4_todo!("weights::load_layer (E)")
}

/// The final mixer, embedding and lm_head alone (tests). Owner: E.
pub fn load_head(model_dir: &Path, cfg: &Qwen4Config, stream: &Arc<Stream>) -> Result<(D<f16>, HcWeights, Q8Weight)> {
    let _ = (model_dir, cfg, stream);
    qwen4_todo!("weights::load_head (E)")
}
