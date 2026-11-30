//! Prompt tokenization with a per-segment cache.
//!
//! Agent clients re-send the whole conversation every turn, so encoding
//! the rendered prompt from scratch costs ~0.8 ms per 1K tokens (40 ms at
//! 52K, ~200 ms at 250K), more than prefilling a short tool result. The
//! tokenizer splits its input at special (added) tokens first and encodes
//! the text between them independently, so the encoding of a prompt is the
//! concatenation of its segments' encodings. This encoder keeps the
//! previous prompt's segments and encodes only segments it has not seen
//! (normally the newest messages).
//!
//! Exactness rests on every added token being special, matched verbatim
//! (no lstrip / rstrip / single_word / normalized) and spelled `<|...|>`;
//! [`PromptEncoder::new`] checks this and otherwise encodes whole prompts.

use anyhow::{Result, anyhow};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

pub struct PromptEncoder {
    tok: Arc<Tokenizer>,
    /// Special-token text -> id; `None` when the tokenizer doesn't allow
    /// segment-wise encoding.
    specials: Option<HashMap<String, u32>>,
    /// Segment text -> ids, for the previous prompt's segments.
    cache: Mutex<HashMap<String, Arc<Vec<u32>>>>,
}

/// One piece of a prompt: a special token or the text between two.
enum Piece<'a> {
    Special(u32),
    Text(&'a str),
}

impl PromptEncoder {
    pub fn new(tok: Arc<Tokenizer>) -> Self {
        let added = tok.get_added_tokens_decoder();
        let ok = !added.is_empty()
            && added.values().all(|t| {
                t.special
                    && !t.lstrip
                    && !t.rstrip
                    && !t.single_word
                    && !t.normalized
                    && t.content.starts_with("<|")
                    && t.content.ends_with("|>")
                    && t.content.len() > 4
                    && !t.content[2..t.content.len() - 2].contains("|>")
            });
        // GROUT_SERVER_SEGMENT_ENCODE=0 encodes whole prompts (A/B switch).
        let on = std::env::var("GROUT_SERVER_SEGMENT_ENCODE").map_or(true, |v| v != "0");
        let specials = (ok && on).then(|| added.iter().map(|(&id, t)| (t.content.clone(), id)).collect());
        Self { tok, specials, cache: Mutex::new(HashMap::new()) }
    }

    /// Whether prompts are encoded segment-wise (else whole).
    pub fn incremental(&self) -> bool {
        self.specials.is_some()
    }

    /// Tokenizer encode of the whole text, no extra special tokens.
    pub fn encode_full(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tok.encode(text, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec())
    }

    /// Splits at special tokens (any `<|...|>` that is one).
    fn pieces<'a>(specials: &HashMap<String, u32>, text: &'a str) -> Vec<Piece<'a>> {
        let mut out = Vec::new();
        let (mut start, mut i) = (0usize, 0usize);
        while let Some(off) = text[i..].find("<|") {
            let at = i + off;
            let special = text[at + 2..].find("|>").and_then(|e| specials.get(&text[at..at + 2 + e + 2]).map(|&id| (id, at + e + 4)));
            match special {
                Some((id, end)) => {
                    if at > start {
                        out.push(Piece::Text(&text[start..at]));
                    }
                    out.push(Piece::Special(id));
                    start = end;
                    i = end;
                }
                None => i = at + 2,
            }
        }
        if start < text.len() {
            out.push(Piece::Text(&text[start..]));
        }
        out
    }

    /// Encodes `text` exactly like [`Self::encode_full`], reusing the
    /// previous call's segments.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let Some(specials) = &self.specials else {
            return self.encode_full(text);
        };
        let pieces = Self::pieces(specials, text);
        let mut cache = self.cache.lock().unwrap();
        let missing: Vec<&str> = {
            let mut seen = std::collections::HashSet::new();
            pieces
                .iter()
                .filter_map(|p| match p {
                    Piece::Text(s) if !cache.contains_key(*s) && seen.insert(*s) => Some(*s),
                    _ => None,
                })
                .collect()
        };
        let fresh: Vec<(String, Arc<Vec<u32>>)> = missing
            .par_iter()
            .map(|s| -> Result<_> {
                let ids = self.tok.encode(*s, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
                Ok((s.to_string(), Arc::new(ids)))
            })
            .collect::<Result<_>>()?;
        cache.extend(fresh);
        let mut ids = Vec::with_capacity(text.len() / 2);
        let mut next = HashMap::with_capacity(pieces.len());
        for p in &pieces {
            match p {
                Piece::Special(id) => ids.push(*id),
                Piece::Text(s) => {
                    let seg = cache[*s].clone();
                    ids.extend_from_slice(&seg);
                    if !next.contains_key(*s) {
                        next.insert(s.to_string(), seg);
                    }
                }
            }
        }
        // Keep only this prompt's segments: the next prompt extends it.
        *cache = next;
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn tokenizer() -> Option<Arc<Tokenizer>> {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../hf_models/inkling_2_mini/tokenizer.json");
        p.exists().then(|| Arc::new(Tokenizer::from_file(p).unwrap()))
    }

    /// Segment-wise encoding equals a full encode, across a growing
    /// conversation, edits in the middle, special-token look-alikes and
    /// text glued to special tokens.
    #[test]
    fn incremental_matches_full_encode() {
        let Some(tok) = tokenizer() else {
            eprintln!("skipping: tokenizer not found");
            return;
        };
        let enc = PromptEncoder::new(tok);
        assert!(enc.incremental());
        let src = include_str!("encoder.rs");
        let mut prompt = String::from("<|message_system|>tool_declare<|content_xml|>[{\"a\":1}]<|end_message|>");
        let turns = [
            "<|message_user|><|content_text|>hi there <|not_special|> <| x |> |> <|<|end_message|>",
            "<|message_model|><|content_thinking|>  leading spaces\n\n\ttabs<|end_message|><|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls -la\"}}<|end_message|><|content_model_end_sampling|>",
            "<|message_tool|>bash<|content_text|>",
            src,
            "<|end_message|>héllo wörld 日本語 🚀<|message_user|><|content_text|>   <|end_message|>",
            "<|message_tool|>read<|content_text|>",
            &src[..src.len() / 3],
            "<|end_message|>",
        ];
        for t in turns {
            prompt.push_str(t);
            assert_eq!(enc.encode(&prompt).unwrap(), enc.encode_full(&prompt).unwrap(), "after appending {:?}", &t[..t.len().min(40)]);
        }
        // An edit in the middle (a client rewriting history) and a repeat.
        let edited = prompt.replacen("leading spaces", "leading  spaces", 1);
        assert_eq!(enc.encode(&edited).unwrap(), enc.encode_full(&edited).unwrap());
        assert_eq!(enc.encode(&edited).unwrap(), enc.encode_full(&edited).unwrap());
        // Text that ends inside a would-be special token, and special
        // tokens back to back.
        for s in ["abc<|end_mess", "<|end_message|><|end_message|>x", "<|", "|>", "", "a<|end_message|>"] {
            assert_eq!(enc.encode(s).unwrap(), enc.encode_full(s).unwrap(), "{s:?}");
        }
    }

    /// Every rendered case from `scripts/chat_template_reference.py`
    /// encodes to transformers' ids, cold and warm.
    #[test]
    fn template_cases_match_reference_ids() {
        let Some(tok) = tokenizer() else {
            eprintln!("skipping: tokenizer not found");
            return;
        };
        let enc = PromptEncoder::new(tok);
        let cases: Vec<serde_json::Value> =
            serde_json::from_str(include_str!("testdata/chat_template_cases.json")).unwrap();
        for _pass in 0..2 {
            for case in &cases {
                let want: Vec<u32> = serde_json::from_value(case["expected_ids"].clone()).unwrap();
                assert_eq!(enc.encode(case["expected"].as_str().unwrap()).unwrap(), want, "{}", case["name"]);
            }
        }
    }
}
