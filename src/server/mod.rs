//! OpenAI-compatible chat-completions server for the Inkling engine.
//!
//! - `template`: the checkpoint's Jinja chat template, rendered like transformers
//! - `parse`:    streaming parser for Inkling's output segments (thinking, text, tool calls)
//! - `encoder`:  prompt tokenization with a per-segment cache (prompts re-sent each turn)
//! - `api`:      request normalization and OpenAI wire types
//! - `worker`:   the engine thread (one GPU, requests run one at a time)
//! - `http`:     axum routes and SSE streaming
//! - `image`:    image input (data-URL parsing, preprocessing, expansion)

pub mod api;
pub mod encoder;
pub mod http;
pub mod image;
pub mod parse;
pub mod template;
pub mod worker;
