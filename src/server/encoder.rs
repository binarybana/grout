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

use crate::tok::{Tokenizer, TokenizerExt};
use anyhow::{Result, anyhow};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub struct PromptEncoder {
    tok: Arc<Tokenizer>,
    /// Special-token text -> id; `None` when the tokenizer doesn't allow
    /// segment-wise encoding.
    specials: Option<HashMap<String, u32>>,
    /// Segment text -> ids, for the previous prompt's segments.
    cache: Mutex<HashMap<String, Arc<Vec<u32>>>>,
    /// Long segments may be cut at line starts and the pieces encoded in
    /// parallel (`line_cuts`): the pre-tokenizer is the one that argument
    /// holds for.
    cut_lines: bool,
}

/// The Split regex of the pre-tokenizer `line_cuts` is proven for (the
/// Inkling / GPT-4o-style one, followed by a regex-free ByteLevel).
const KNOWN_SPLIT: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// Segments longer than this are encoded in pieces of about this size.
const CUT_BYTES: usize = 4 << 10;

/// Whether `tok` pre-tokenizes with exactly `KNOWN_SPLIT` (isolated) then
/// byte-level BPE, with no normalizer. (tokenizers 1.0 folds a regex-free
/// ByteLevel pre-tokenizer into the model's `byte_level` flag.)
fn known_pretokenizer(tok: &Tokenizer) -> bool {
    use tokenizers::pipeline::{Model, PreTokenizer};
    use tokenizers::pre_tokenizers::SplitPattern;
    if !tok.get_normalizers().is_empty() || tok.get_piece_normalizer().is_some() {
        return false;
    }
    if !matches!(tok.get_model(), Model::BPE(bpe) if bpe.is_byte_level()) {
        return false;
    }
    let split = match tok.get_pre_tokenizer() {
        PreTokenizer::Split(s) => s,
        PreTokenizer::Sequence(seq) => match seq.pre_tokenizers() {
            [PreTokenizer::Split(s)] => s,
            _ => return false,
        },
        _ => return false,
    };
    matches!(&split.pattern, SplitPattern::Regex(r) if r.pattern == KNOWN_SPLIT)
        && split.behavior == tokenizers::SplitDelimiterBehavior::Isolated
        && !split.invert
}

/// Byte offsets (ascending, excluding 0 and `text.len()`) at which `text`
/// can be cut so that encoding the pieces separately gives the ids of the
/// whole: about every `CUT_BYTES`, at a line start whose first character
/// is ASCII graphic and not `/`. With `KNOWN_SPLIT`, no pre-token crosses
/// such a point: the only alternatives that can contain the `\n` before
/// it are whitespace runs (which end there, the next character not being
/// whitespace) and punctuation runs followed by `[\r\n/]*` (which end
/// there too, the next character not being `\r`, `\n` or `/`); the regex
/// has no look-behind, and its look-ahead `(?!\S)` only applies to
/// whitespace runs. BPE merges never cross pre-tokens, so the pieces'
/// ids concatenate to the whole's.
fn line_cuts(text: &str) -> Vec<usize> {
    let b = text.as_bytes();
    let mut cuts = Vec::new();
    let mut from = CUT_BYTES;
    while from < b.len() {
        let Some(off) = b[from - 1..].windows(2).position(|w| w[0] == b'\n' && w[1].is_ascii_graphic() && w[1] != b'/') else {
            break;
        };
        let at = from + off;
        if b.len() - at < CUT_BYTES / 4 {
            break;
        }
        cuts.push(at);
        from = at + CUT_BYTES;
    }
    cuts
}

/// One piece of a prompt: a special token or the text between two.
enum Piece<'a> {
    Special(u32),
    Text(&'a str),
}

impl PromptEncoder {
    pub fn new(tok: Arc<Tokenizer>) -> Self {
        let added = tok.added_tokens();
        let ok = !added.is_empty()
            && added.iter().all(|(_, t)| {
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
        let specials = (ok && on).then(|| added.iter().map(|(id, t)| (t.content.clone(), *id)).collect());
        // GROUT_SERVER_PARALLEL_ENCODE=0: long segments in one piece.
        let cut_lines = known_pretokenizer(&tok) && std::env::var("GROUT_SERVER_PARALLEL_ENCODE").map_or(true, |v| v != "0");
        Self { tok, specials, cache: Mutex::new(HashMap::new()), cut_lines }
    }

    /// Whether prompts are encoded segment-wise (else whole).
    pub fn incremental(&self) -> bool {
        self.specials.is_some()
    }

    /// Tokenizer encode of the whole text, no extra special tokens.
    pub fn encode_full(&self, text: &str) -> Result<Vec<u32>> {
        self.tok.encode_ids(text, false).map_err(|e| anyhow!("{e}"))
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
        // Every missing segment, long ones cut at line starts, encoded in
        // parallel (a new 20K-token tool result: ~40 ms -> a few ms).
        let jobs: Vec<(usize, &str)> = missing
            .iter()
            .enumerate()
            .flat_map(|(k, s)| {
                let cuts = if self.cut_lines { line_cuts(s) } else { Vec::new() };
                let bounds: Vec<usize> = std::iter::once(0).chain(cuts).chain(std::iter::once(s.len())).collect();
                bounds.windows(2).map(move |w| (k, &s[w[0]..w[1]])).collect::<Vec<_>>()
            })
            .collect();
        let parts: Vec<(usize, Vec<u32>)> = jobs
            .par_iter()
            .map(|&(k, piece)| -> Result<_> {
                Ok((k, self.tok.encode_ids(piece, false).map_err(|e| anyhow!("{e}"))?))
            })
            .collect::<Result<_>>()?;
        let mut fresh: Vec<Vec<u32>> = vec![Vec::new(); missing.len()];
        for (k, ids) in parts {
            fresh[k].extend_from_slice(&ids);
        }
        let fresh = missing.iter().zip(fresh).map(|(s, ids)| (s.to_string(), Arc::new(ids)));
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
        p.exists().then(|| Arc::new(crate::tok::load(p).unwrap()))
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

    /// Cutting at `line_cuts` points and encoding the pieces gives the
    /// whole text's ids, over this repository's sources and docs (code,
    /// markdown, JSON-ish, indentation, `//` comments, punctuation runs
    /// before newlines) and a few constructed edge cases.
    #[test]
    fn line_cuts_keep_the_encoding() {
        let Some(tok) = tokenizer() else {
            eprintln!("skipping: tokenizer not found");
            return;
        };
        assert!(known_pretokenizer(&tok), "the Inkling tokenizer's pre-tokenizer should be the known one");
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut corpus = String::new();
        for dir in ["src", "src/inkling", "src/server", "scripts", "tests"] {
            let mut files: Vec<_> = std::fs::read_dir(root.join(dir)).unwrap().map(|e| e.unwrap().path()).collect();
            files.sort();
            for f in files {
                if let Ok(t) = std::fs::read_to_string(&f) {
                    corpus.push_str(&t);
                }
            }
        }
        let edge = "a;\n/b\n}\n  x\n\n\ty\r\nz \n\n#q\n'\u{e9}t\u{e9}\n...\n\n\n)\n";
        for (name, text, every) in [("corpus", corpus.as_str(), false), ("edge", &edge.repeat(4000), false), ("corpus, every line", corpus.as_str(), true)] {
            // `every`: cut at every eligible line start, not every ~16 KiB.
            let cuts: Vec<usize> = if every {
                let b = text.as_bytes();
                (1..b.len()).filter(|&i| b[i - 1] == b'\n' && b[i].is_ascii_graphic() && b[i] != b'/').collect()
            } else {
                line_cuts(text)
            };
            assert!(cuts.len() > 4, "{name}: only {} cuts", cuts.len());
            let whole = tok.encode_ids(text, false).unwrap();
            let bounds: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).chain(std::iter::once(text.len())).collect();
            let pieces: Vec<u32> = bounds
                .windows(2)
                .flat_map(|w| tok.encode_ids(&text[w[0]..w[1]], false).unwrap())
                .collect();
            assert_eq!(pieces.len(), whole.len(), "{name}");
            assert!(pieces == whole, "{name}: piecewise ids differ");
            eprintln!("{name}: {} bytes, {} cuts, {} ids", text.len(), cuts.len(), whole.len());
        }
        // The encoder itself, cold, on a long segment.
        let enc = PromptEncoder::new(tok.clone());
        let prompt = format!("<|message_tool|>read<|content_text|>{corpus}<|end_message|>");
        let t0 = std::time::Instant::now();
        let fast = enc.encode(&prompt).unwrap();
        let t1 = std::time::Instant::now();
        let full = enc.encode_full(&prompt).unwrap();
        eprintln!("cold encode {:.1} ms, whole {:.1} ms", (t1 - t0).as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3);
        assert_eq!(fast, full);
    }

    #[test]
    #[ignore = "timing probe"]
    fn encode_timing_probe() {
        let Some(tok) = tokenizer() else { return };
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let src = std::fs::read_to_string(root.join("src/inkling/engine.rs")).unwrap();
        for kb in [8usize, 20, 60, 200] {
            let mut text = src[..kb * 1024].to_string();
            while !text.is_char_boundary(text.len()) { text.pop(); }
            for rep in 0..3 {
                let enc = PromptEncoder::new(tok.clone());
                let prompt = format!("<|message_tool|>read<|content_text|>{rep}{text}<|end_message|>");
                let t0 = std::time::Instant::now();
                let a = enc.encode(&prompt).unwrap();
                let t1 = std::time::Instant::now();
                let b = enc.encode_full(&prompt).unwrap();
                eprintln!("{kb} KB rep {rep}: cut {} pieces {:.2} ms, whole {:.2} ms", line_cuts(&text).len() + 1, (t1 - t0).as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3);
                assert_eq!(a, b);
            }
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
