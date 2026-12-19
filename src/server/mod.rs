//! OpenAI-compatible chat-completions server.
//!
//! Inkling (`model_type` `inkling2_loop`):
//! - `template`: the checkpoint's Jinja chat template, rendered like transformers
//! - `parse`:    streaming parser for Inkling's output segments (thinking, text, tool calls)
//! - `encoder`:  prompt tokenization with a per-segment cache (prompts re-sent each turn)
//! - `api`:      request normalization and OpenAI wire types
//! - `worker`:   the engine thread (one GPU, requests run one at a time)
//! - `http`:     axum routes and SSE streaming
//! - `image`:    image input (data-URL parsing, preprocessing, expansion)
//!
//! Qwen4 (`model_type` `qwen4_moe`), a separate path (PLAN decision (d)):
//! - `qwen_chat`:   native chat encoder (port of `encoding_qwen4.py`) and anti-injection tokenizer
//! - `qwen_parse`:  streaming parser (reasoning, content, `<tool_call>` → OpenAI tool calls)
//! - `qwen_worker`: the engine thread, append-only prefix resume
//! - `qwen_http`:   routes, sampling defaults, SSE
//!
//! Muse-Glimmer-1.5 (`model_type` `muse_glimmer`):
//! - `glimmer_chat`:   message normalization for the checkpoint's Jinja template, control-token safety
//! - `glimmer_parse`:  streaming parser (recipients, `<atem:function_calls>` → OpenAI tool calls)
//! - `glimmer_worker`: the engine thread behind the `GlimmerBackend` trait; prefix resume, snapshots
//! - `glimmer_http`:   routes, request API (JSON schemas are prompted, not enforced), SSE

pub mod api;
pub mod encoder;
pub mod glimmer_chat;
pub mod glimmer_http;
pub mod glimmer_parse;
pub mod glimmer_worker;
pub mod http;
pub mod image;
pub mod parse;
pub mod qwen_chat;
pub mod qwen_http;
pub mod qwen_parse;
pub mod qwen_worker;
pub mod template;
pub mod worker;
