//! Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`, `model_type = "inkling2_loop"`):
//! a 24-layer looped MoE transformer whose middle 12 layers run three times.
//!
//! - `config`:  config.json parsing and the layer/loop/cache schedule
//! - `weights`: checkpoint loading (bf16 -> f16, NVFP4/MXFP8 experts kept packed)
//! - `kernels`: cuTile kernels for every non-GEMM op
//! - `engine`:  the forward pass, caches, and generation loop
//! - `dspark`:  speculative decoding with the checkpoint's DSpark draft head
//!   (`mtp.safetensors`), with its kernels in `dspark_kernels`
//! - `ngram`:   the prompt-lookup drafter that forces DSpark's leading drafts
//! - `simt`:    tile <-> SIMT interop experiments (cuda-oxide tile library)
//! - `simt_draft`: cuda-oxide DSpark draft-head kernels (`GROUT_INKLING_SIMT_DRAFT`)
//! - `simt_attn`: cuda-oxide decode / verify / draft attention (`GROUT_INKLING_SIMT_ATTN`)
//! - `simt_far`: cuda-oxide int8 far attention for prefill at depth (`GROUT_INKLING_FAR_I8`)
//! - `simt_gemv`: whole-SIMT decode GEMVs (`GROUT_INKLING_SIMT_GEMV`)
//! - `simt_verify`: whole-SIMT multi-row verify kernels (`GROUT_INKLING_SIMT_VERIFY`)

pub mod config;
pub mod dspark;
pub mod dspark_kernels;
pub mod engine;
pub mod draft_policy;
pub mod kernels;
pub mod ngram;
pub mod simt;
pub mod simt_attn;
pub mod simt_far;
pub mod simt_dense;
pub mod simt_draft;
pub mod simt_gemv;
pub mod simt_verify;
pub(crate) mod upload;
pub mod weights;
pub mod vision;
pub mod vision_kernels;
pub mod vision_encoder;

pub use engine::InklingEngine;
