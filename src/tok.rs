//! The `tokenizers` 1.0 calls grout makes, in the 0.x call shapes (ids in, ids out).
//!
//! 1.0 loads with [`tokenizers::from_file`] (upgrading 0.x `tokenizer.json` files in memory), encodes through
//! per-call options and returns token ids only (no offsets). [`TokenizerExt::encode_ids`] goes through
//! `encode_into`, the allocation-light serial entry point: grout encodes prompts on its own threads (and
//! `server::encoder` cuts long segments for rayon itself), so the crate's own parallel batch path is not used.

use std::path::Path;

pub use tokenizers::Tokenizer;
pub use tokenizers::vocab::AddedToken;
use tokenizers::{DecodeOptions, EncodeOptions};

/// Load a `tokenizer.json` (0.x or canonical 2.0 format).
pub fn load(path: impl AsRef<Path>) -> tokenizers::Result<Tokenizer> {
    tokenizers::from_file(path)
}

pub trait TokenizerExt {
    /// `encode(text, add_special_tokens).get_ids()` of tokenizers 0.x: added tokens in `text` are matched.
    fn encode_ids(&self, text: &str, add_special_tokens: bool) -> tokenizers::Result<Vec<u32>>;
    /// `decode(ids, skip_special_tokens)` of tokenizers 0.x.
    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> tokenizers::Result<String>;
    /// The added tokens with their ids (the `added_tokens` of `tokenizer.json`), sorted by id.
    fn added_tokens(&self) -> Vec<(u32, AddedToken)>;
}

impl TokenizerExt for Tokenizer {
    fn encode_ids(&self, text: &str, add_special_tokens: bool) -> tokenizers::Result<Vec<u32>> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.encode_into(text, &EncodeOptions::default().with_add_special_tokens(add_special_tokens), &mut out)?;
        // `Token` is a u32 newtype: this collect reuses the buffer.
        Ok(out.into_iter().map(u32::from).collect())
    }

    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> tokenizers::Result<String> {
        self.decode(ids, &DecodeOptions::default().with_skip_special_tokens(skip_special_tokens))
    }

    fn added_tokens(&self) -> Vec<(u32, AddedToken)> {
        let mut v: Vec<(u32, AddedToken)> = self.get_added_vocabulary().get_added_tokens_decoder().collect();
        v.sort_by_key(|(id, _)| *id);
        v
    }
}

/// `full` without its added tokens: the same normalizer, pre-tokenizer, model, post-processor and decoder, so
/// `encode_ids` runs the pipeline on all of the text (transformers' `_encode_without_added_tokens`). 1.0
/// tokenizers are read-only and their parts are not `Clone`, so this goes through the canonical JSON.
pub fn without_added_tokens(full: &Tokenizer) -> tokenizers::Result<Tokenizer> {
    let mut v: serde_json::Value = serde_json::from_str(&tokenizers::to_json(full)?)?;
    v["added_tokens"] = serde_json::Value::Array(Vec::new());
    tokenizers::from_json(&serde_json::to_string(&v)?)
}

/// `base` with `extra` added as special tokens after its vocabulary (0.x `add_special_tokens`; tests only).
pub fn with_added_special_tokens(base: &Tokenizer, extra: &[&str]) -> tokenizers::Result<Tokenizer> {
    let mut v: serde_json::Value = serde_json::from_str(&tokenizers::to_json(base)?)?;
    let mut next = base.get_vocab_size(true) as u32;
    let added = v["added_tokens"].as_array_mut().ok_or("no added_tokens")?;
    for t in extra {
        // As 0.x: a token already in the model vocabulary keeps its id; an added one is left alone.
        if base.get_added_vocabulary().get_added_tokens_decoder().any(|(_, a)| a.content == *t) {
            continue;
        }
        let id = base.token_to_id(t).unwrap_or_else(|| {
            next += 1;
            next - 1
        });
        added.push(serde_json::json!({
            "id": id, "content": t, "single_word": false, "lstrip": false, "rstrip": false,
            "normalized": false, "special": true, "control": false,
        }));
        next += 1;
    }
    tokenizers::from_json(&serde_json::to_string(&v)?)
}
