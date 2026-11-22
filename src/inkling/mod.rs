//! Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`, `model_type = "inkling2_loop"`):
//! a 24-layer looped MoE transformer whose middle 12 layers run three times.
//!
//! - `config`:  config.json parsing and the layer/loop/cache schedule
//! - `weights`: checkpoint loading (bf16 -> f16, NVFP4/MXFP8 experts kept packed)
//! - `kernels`: cuTile kernels for every non-GEMM op
//! - `engine`:  the forward pass, caches, and generation loop

pub mod config;
pub mod engine;
pub mod kernels;
pub mod weights;

pub use engine::InklingEngine;
