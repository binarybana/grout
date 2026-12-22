//! Muse-Glimmer-1.5-30B (`model_type = "muse_glimmer"`), NVFP4 checkpoint: 52 dense layers,
//! 13 x [3 x sliding-window-2048 RoPE attention, 1 x global NoPE attention], vision tower, DFlash-2 drafter.
//! Plan: `plans/done/PLAN_MUSE_GLIMMER_1_5.md` amended by `plans/done/PLAN_MUSE_GLIMMER_1_5_REVIEW.md`;
//! semantics and numerical contract: `REFERENCE.md`; status and measurements: `TODO.md`.
//!
//! Owners (agents edit only their own files):
//! - `config`, `weights`, `kernels`, `engine`, `main.rs` arm: CORE
//! - `kv`, `attn`: ATTN (transactional KV state, prefill / decode / block attention)
//! - `simt_gemv` + `oxide-kernels/src/glimmer*.rs`: SIMT (W4A16 decode GEMV, small-M verify)
//! - `sample`, `spec`: SPEC (later wave); `dflash`: DFLASH (later wave)
//! - `vision`, `vision_encoder`: VISION (later wave)
//! - `backend`, `memplan`: BACKEND (the server's engine)
//! - `src/server/glimmer_*`, `src/server/template.rs`: SRV
//! - `REFERENCE.md`, `scripts/glimmer_*`, `testdata/glimmer/`: REF

pub mod attn;
pub mod backend;
pub mod images;
pub mod config;
pub mod dflash;
pub mod disk;
pub mod engine;
pub mod fp4x2;
pub mod fp8;
pub mod kernels;
pub mod kv;
pub mod memplan;
pub mod park;
pub mod sample;
pub mod simt_gemv;
pub mod spec;
pub mod tree;
pub mod trellis;
pub mod trellis_quant;
pub mod vision;
pub mod vision_encoder;
pub mod weights;
