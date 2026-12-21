//! Nemotron-3.5-Decision-8B (NVFP4): a bidirectional prefill-only classifier.
//! See `plans/done/PLAN_NEMOTRON_DECISION.md` and `REFERENCE.md` in this directory.
//!
//! File ownership during the parallel phases (one agent per file group):
//! - `config.rs`, `weights.rs`, `dequant.rs`, `quant_emu.rs`: loader agent (P1 A)
//! - `engine.rs`, `rope.rs`, `readout.rs`, `memplan.rs`, `eval.rs`: engine agent (P1 B)
//! - `prompt.rs`, `answer.rs`, `pyjson.rs`: prompt agent (P2)
//! - `server/`: server agent (P3)
//! - `packed.rs`, `fmha_masked.rs`: packed-mode agent (P5 T)

pub mod answer;
pub mod config;
pub mod dequant;
pub mod engine;
pub mod eval;
pub mod fmha_f16;
pub mod fmha_fp8;
pub mod fmha_masked;
pub mod memplan;
pub mod packed;
pub mod prompt;
pub mod pyjson;
pub mod quant_emu;
pub mod readout;
pub mod rope;
pub mod server;
pub mod tuned;
pub mod weights;
