//! Streaming parser for Inkling's generated tokens.
//!
//! The model writes one or more messages, each `<|message_model|>[name]`
//! followed by a content marker and a body closed by `<|end_message|>`, and
//! ends the turn with `<|content_model_end_sampling|>` (the EOS):
//!
//! ```text
//! <|message_model|><|content_thinking|>...reasoning...<|end_message|>
//! <|message_model|><|content_text|>...answer...<|end_message|>
//! <|message_model|>bash<|content_invoke_tool_json|>{"name":"bash","args":{...}}<|end_message|>
//! <|content_model_end_sampling|>
//! ```
//!
//! (`response_template` in the checkpoint's tokenizer_config.json.) Markers
//! are single special tokens, so the parser switches on token ids and only
//! detokenizes bodies, incrementally and UTF-8 safe.
//!
//! Tool-call arguments stream as they are generated when the body starts
//! with the canonical `{"name":<string>,"args":` prefix: everything after it
//! except the closing `}` of the outer object is the arguments JSON.
//! Otherwise the body is buffered and parsed whole at `<|end_message|>`.

use anyhow::{Result, anyhow};
use rand::Rng;
use rand::distributions::Alphanumeric;
use std::sync::Arc;
use tokenizers::Tokenizer;

#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCallStart { index: usize, id: String, name: String },
    ToolCallArgs { index: usize, args: String },
}

/// Special-token ids the parser and the worker care about.
#[derive(Debug, Clone)]
pub struct SpecialTokens {
    pub message_model: u32,
    pub end_message: u32,
    pub end_sampling: u32,
    pub thinking: u32,
    pub tool_json: u32,
    /// `<|content_text|>`, `<|content_tool_error|>`, `<|content_invoke_tool_text|>`.
    pub text: Vec<u32>,
    /// Tokens that end generation besides the EOS: other roles' headers and
    /// `<|endoftext|>` (the model starting a turn that is not its own).
    pub other_stops: Vec<u32>,
    /// `<|message_system|>`, when the tokenizer has it.
    pub message_system: Option<u32>,
}

impl SpecialTokens {
    pub fn from_tokenizer(tok: &Tokenizer) -> Result<Self> {
        let id = |s: &str| tok.token_to_id(s).ok_or_else(|| anyhow!("tokenizer has no `{s}` token"));
        let opt = |s: &str| tok.token_to_id(s);
        Ok(Self {
            message_model: id("<|message_model|>")?,
            end_message: id("<|end_message|>")?,
            end_sampling: id("<|content_model_end_sampling|>")?,
            thinking: id("<|content_thinking|>")?,
            tool_json: id("<|content_invoke_tool_json|>")?,
            text: ["<|content_text|>", "<|content_tool_error|>", "<|content_invoke_tool_text|>", "<|content_xml|>"]
                .iter()
                .filter_map(|s| opt(s))
                .collect(),
            other_stops: ["<|message_user|>", "<|message_system|>", "<|message_tool|>", "<|endoftext|>"]
                .iter()
                .filter_map(|s| opt(s))
                .collect(),
            message_system: opt("<|message_system|>"),
        })
    }

    /// Length of the prompt's leading run of system messages (system
    /// prompt, tool declarations, effort), which every session of an agent
    /// client shares; 0 when the prompt doesn't start with one.
    pub fn system_prefix_len(&self, ids: &[u32]) -> usize {
        let Some(sys) = self.message_system else {
            return 0;
        };
        let mut i = 0;
        while ids.get(i) == Some(&sys) {
            match ids[i..].iter().position(|&t| t == self.end_message) {
                Some(j) => i += j + 1,
                None => break,
            }
        }
        i
    }

    /// Whether generation should stop after `id` (it is not part of the reply).
    pub fn is_stop(&self, id: u32) -> bool {
        id == self.end_sampling || self.other_stops.contains(&id)
    }
}

/// Incremental detokenizer: emits text once it no longer ends in a partial
/// UTF-8 sequence (the prefix/read offset scheme from TGI).
pub(crate) struct Detok {
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
}

impl Detok {
    pub(crate) fn new() -> Self {
        Self { ids: Vec::new(), prefix: 0, read: 0 }
    }

    fn decode(tok: &Tokenizer, ids: &[u32]) -> String {
        tok.decode(ids, false).unwrap_or_default()
    }

    pub(crate) fn push(&mut self, tok: &Tokenizer, id: u32) -> Option<String> {
        self.ids.push(id);
        let before = Self::decode(tok, &self.ids[self.prefix..self.read]);
        let now = Self::decode(tok, &self.ids[self.prefix..]);
        if now.len() > before.len() && !now.ends_with('\u{FFFD}') {
            let out = now.get(before.len()..).unwrap_or(&now).to_string();
            self.prefix = self.read;
            self.read = self.ids.len();
            Some(out)
        } else {
            None
        }
    }

    /// Whatever is still held back (possibly ending in U+FFFD), then resets.
    pub(crate) fn flush(&mut self, tok: &Tokenizer) -> String {
        let before = Self::decode(tok, &self.ids[self.prefix..self.read]);
        let now = Self::decode(tok, &self.ids[self.prefix..]);
        *self = Self::new();
        now.get(before.len()..).unwrap_or("").to_string()
    }
}

#[derive(Debug, PartialEq)]
enum ToolMode {
    /// Waiting to see whether the body has the canonical prefix.
    Pending,
    /// Streaming arguments; `sent` bytes of `buf` already emitted.
    Streaming { sent: usize },
    /// Non-canonical body: parse at the end.
    Buffered,
}

struct ToolState {
    header: String,
    buf: String,
    mode: ToolMode,
}

enum Seg {
    /// Between messages: text here is a message header (the tool name).
    Header(String),
    Thinking,
    Text,
    Tool(ToolState),
}

pub struct OutputParser {
    tok: Arc<Tokenizer>,
    sp: SpecialTokens,
    seg: Seg,
    detok: Detok,
    n_tool_calls: usize,
    done: bool,
}

impl OutputParser {
    pub fn new(tok: Arc<Tokenizer>, sp: SpecialTokens) -> Self {
        Self { tok, sp, seg: Seg::Header(String::new()), detok: Detok::new(), n_tool_calls: 0, done: false }
    }

    pub fn tool_calls(&self) -> usize {
        self.n_tool_calls
    }

    /// The model ended its turn (EOS or another role's header).
    pub fn done(&self) -> bool {
        self.done
    }

    pub fn push(&mut self, id: u32) -> Vec<Delta> {
        let mut out = Vec::new();
        if self.done {
            return out;
        }
        let sp = self.sp.clone();
        if sp.is_stop(id) || id == sp.end_message || id == sp.message_model {
            self.done = sp.is_stop(id);
            // A header that never got a content marker is stray text.
            let stray = self.close_segment(&mut out);
            if !stray.trim().is_empty() {
                out.push(Delta::Content(stray));
            }
        } else if id == sp.thinking || id == sp.tool_json || sp.text.contains(&id) {
            let header = self.close_segment(&mut out);
            self.seg = if id == sp.thinking {
                Seg::Thinking
            } else if id == sp.tool_json {
                Seg::Tool(ToolState { header: header.trim().to_string(), buf: String::new(), mode: ToolMode::Pending })
            } else {
                Seg::Text
            };
        } else if let Some(text) = self.detok.push(&self.tok, id) {
            self.on_text(text, &mut out);
        }
        out
    }

    /// Flushes a turn that ended without its closing markers (max tokens).
    pub fn finish(&mut self) -> Vec<Delta> {
        let mut out = Vec::new();
        if !self.done {
            self.done = true;
            let stray = self.close_segment(&mut out);
            if !stray.trim().is_empty() {
                out.push(Delta::Content(stray));
            }
        }
        out
    }

    fn on_text(&mut self, text: String, out: &mut Vec<Delta>) {
        match &mut self.seg {
            Seg::Header(h) => h.push_str(&text),
            Seg::Thinking => out.push(Delta::Reasoning(text)),
            Seg::Text => out.push(Delta::Content(text)),
            Seg::Tool(t) => {
                t.buf.push_str(&text);
                let index = self.n_tool_calls;
                if t.mode == ToolMode::Pending {
                    match canonical_prefix(&t.buf) {
                        Prefix::NeedMore => {}
                        Prefix::Mismatch => t.mode = ToolMode::Buffered,
                        Prefix::Matched { name, args_start } => {
                            let name = if name.is_empty() { t.header.clone() } else { name };
                            out.push(Delta::ToolCallStart { index, id: new_call_id(), name });
                            t.mode = ToolMode::Streaming { sent: args_start };
                        }
                    }
                }
                if let ToolMode::Streaming { sent } = &mut t.mode {
                    // Hold back trailing whitespace and one `}`: it may be
                    // the outer object's close.
                    let trimmed = t.buf.trim_end();
                    let end = trimmed.strip_suffix('}').map_or(trimmed.len(), str::len);
                    if end > *sent {
                        out.push(Delta::ToolCallArgs { index, args: t.buf[*sent..end].to_string() });
                        *sent = end;
                    }
                }
            }
        }
    }

    /// Ends the current segment, emitting anything held back. Returns the
    /// header text when the segment was a header.
    fn close_segment(&mut self, out: &mut Vec<Delta>) -> String {
        let rest = self.detok.flush(&self.tok);
        if !rest.is_empty() {
            self.on_text(rest, out);
        }
        match std::mem::replace(&mut self.seg, Seg::Header(String::new())) {
            Seg::Header(h) => h,
            Seg::Tool(t) => {
                self.finish_tool(t, out);
                String::new()
            }
            Seg::Thinking | Seg::Text => String::new(),
        }
    }

    fn finish_tool(&mut self, t: ToolState, out: &mut Vec<Delta>) {
        let index = self.n_tool_calls;
        match t.mode {
            ToolMode::Streaming { sent } => {
                let trimmed = t.buf.trim_end();
                let end = trimmed.strip_suffix('}').map_or(trimmed.len(), str::len).max(sent);
                if end > sent {
                    out.push(Delta::ToolCallArgs { index, args: t.buf[sent..end].to_string() });
                }
                if serde_json::from_str::<serde_json::Value>(&t.buf).is_err() {
                    eprintln!("grout-server: tool call {index} has malformed JSON: {}", t.buf);
                }
                self.n_tool_calls += 1;
            }
            ToolMode::Pending | ToolMode::Buffered => {
                let parsed = serde_json::from_str::<serde_json::Value>(t.buf.trim()).ok();
                let call = parsed.as_ref().and_then(|v| {
                    let name = v.get("name").and_then(|n| n.as_str()).map(str::to_string).unwrap_or_else(|| t.header.clone());
                    let args = v.get("args").or_else(|| v.get("arguments")).cloned().unwrap_or(serde_json::json!({}));
                    (!name.is_empty()).then_some((name, args))
                });
                match call {
                    Some((name, args)) => {
                        let args = match args {
                            serde_json::Value::String(s) => s,
                            other => other.to_string(),
                        };
                        out.push(Delta::ToolCallStart { index, id: new_call_id(), name });
                        out.push(Delta::ToolCallArgs { index, args });
                        self.n_tool_calls += 1;
                    }
                    None if !t.buf.is_empty() => {
                        eprintln!("grout-server: unparseable tool call surfaced as text: {}", t.buf);
                        out.push(Delta::Content(t.buf));
                    }
                    None => {}
                }
            }
        }
    }
}

enum Prefix {
    NeedMore,
    Mismatch,
    Matched { name: String, args_start: usize },
}

/// Matches `{"name":<json string>,"args":` (whitespace allowed between
/// tokens) at the start of `buf`.
fn canonical_prefix(buf: &str) -> Prefix {
    let b = buf.as_bytes();
    let mut i = 0;
    let ws = |i: &mut usize| {
        while *i < b.len() && b[*i].is_ascii_whitespace() {
            *i += 1;
        }
    };
    // Literal pieces, each preceded by optional whitespace.
    let lit = |i: &mut usize, s: &[u8]| -> Option<bool> {
        ws(i);
        let n = s.len().min(b.len() - *i);
        if b[*i..*i + n] != s[..n] {
            return Some(false);
        }
        if n < s.len() {
            return None;
        }
        *i += n;
        Some(true)
    };
    for piece in [&b"{"[..], b"\"name\"", b":"] {
        match lit(&mut i, piece) {
            None => return Prefix::NeedMore,
            Some(false) => return Prefix::Mismatch,
            Some(true) => {}
        }
    }
    ws(&mut i);
    if i >= b.len() {
        return Prefix::NeedMore;
    }
    if b[i] != b'"' {
        return Prefix::Mismatch;
    }
    // Find the end of the JSON string literal.
    let start = i;
    i += 1;
    loop {
        if i >= b.len() {
            return Prefix::NeedMore;
        }
        match b[i] {
            b'\\' => i += 2,
            b'"' => break,
            _ => i += 1,
        }
    }
    i += 1;
    let Ok(name) = serde_json::from_str::<String>(&buf[start..i]) else {
        return Prefix::Mismatch;
    };
    for piece in [&b","[..], b"\"args\"", b":"] {
        match lit(&mut i, piece) {
            None => return Prefix::NeedMore,
            Some(false) => return Prefix::Mismatch,
            Some(true) => {}
        }
    }
    ws(&mut i);
    Prefix::Matched { name, args_start: i }
}

pub(crate) fn new_call_id() -> String {
    let suffix: String = rand::thread_rng().sample_iter(&Alphanumeric).take(24).map(char::from).collect();
    format!("call_{suffix}")
}

/// Collects deltas into a whole message (for non-streaming responses).
#[derive(Debug, Default)]
pub struct Collected {
    pub reasoning: String,
    pub content: String,
    /// `(id, name, arguments)`.
    pub tool_calls: Vec<(String, String, String)>,
}

impl Collected {
    pub fn add(&mut self, d: Delta) {
        match d {
            Delta::Reasoning(s) => self.reasoning.push_str(&s),
            Delta::Content(s) => self.content.push_str(&s),
            Delta::ToolCallStart { id, name, .. } => self.tool_calls.push((id, name, String::new())),
            Delta::ToolCallArgs { index, args } => {
                if let Some(tc) = self.tool_calls.get_mut(index) {
                    tc.2.push_str(&args);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn tokenizer() -> Option<Arc<Tokenizer>> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../hf_models/inkling_2_mini/tokenizer.json");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return None;
        }
        Some(Arc::new(Tokenizer::from_file(path).unwrap()))
    }

    fn run(tok: &Arc<Tokenizer>, text: &str) -> (Collected, OutputParser) {
        let sp = SpecialTokens::from_tokenizer(tok).unwrap();
        let ids = tok.encode(text, false).unwrap().get_ids().to_vec();
        let mut p = OutputParser::new(tok.clone(), sp);
        let mut c = Collected::default();
        for id in ids {
            for d in p.push(id) {
                c.add(d);
            }
        }
        for d in p.finish() {
            c.add(d);
        }
        (c, p)
    }

    #[test]
    fn system_prefix_len_stops_at_first_other_message() {
        let Some(tok) = tokenizer() else { return };
        let sp = SpecialTokens::from_tokenizer(&tok).unwrap();
        let enc = |t: &str| tok.encode(t, false).unwrap().get_ids().to_vec();
        let sys = "<|message_system|>tool_declare<|content_xml|>[]<|end_message|>\
            <|message_system|><|content_text|>You are a coding agent.<|end_message|>\
            <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";
        let ids = enc(&format!("{sys}<|message_user|><|content_text|>Hi<|end_message|>"));
        assert_eq!(sp.system_prefix_len(&ids), enc(sys).len());
        assert_eq!(sp.system_prefix_len(&enc("<|message_user|><|content_text|>Hi<|end_message|>")), 0);
        // An unterminated system message: the prefix ends before it.
        let open = enc("<|message_system|><|content_text|>A<|end_message|><|message_system|><|content_text|>B");
        assert_eq!(sp.system_prefix_len(&open), enc("<|message_system|><|content_text|>A<|end_message|>").len());
    }

    #[test]
    fn prefix_matcher() {
        assert!(matches!(canonical_prefix(r#"{"na"#), Prefix::NeedMore));
        assert!(matches!(canonical_prefix(r#"{"name":"b\"x","ar"#), Prefix::NeedMore));
        assert!(matches!(canonical_prefix(r#"{"args":{}"#), Prefix::Mismatch));
        match canonical_prefix(r#"{"name": "bash", "args": {"c":1}}"#) {
            Prefix::Matched { name, args_start } => {
                assert_eq!(name, "bash");
                assert_eq!(args_start, 25);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn thinking_text_and_tools() {
        let Some(tok) = tokenizer() else { return };
        let text = "<|message_model|><|content_thinking|>Let me look. Café ✓<|end_message|>\
            <|message_model|><|content_text|>Running it.<|end_message|>\
            <|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls -la | grep '}'\",\"n\":{\"a\":[1,2]}}}<|end_message|>\
            <|message_model|>read<|content_invoke_tool_json|>{\"args\":{\"path\":\"x\"},\"name\":\"read\"}<|end_message|>\
            <|content_model_end_sampling|>";
        let (c, p) = run(&tok, text);
        assert!(p.done());
        assert_eq!(c.reasoning, "Let me look. Café ✓");
        assert_eq!(c.content, "Running it.");
        assert_eq!(c.tool_calls.len(), 2);
        assert_eq!(c.tool_calls[0].1, "bash");
        assert_eq!(c.tool_calls[0].2, r#"{"command":"ls -la | grep '}'","n":{"a":[1,2]}}"#);
        assert_eq!(c.tool_calls[1].1, "read");
        assert_eq!(c.tool_calls[1].2, r#"{"path":"x"}"#);
        assert!(c.tool_calls[0].0.starts_with("call_"));
    }

    #[test]
    fn truncated_turn_flushes() {
        let Some(tok) = tokenizer() else { return };
        let (c, p) = run(&tok, "<|message_model|><|content_text|>partial ans");
        assert!(p.done());
        assert_eq!(c.content, "partial ans");
    }

    #[test]
    fn stops_on_other_roles() {
        let Some(tok) = tokenizer() else { return };
        let (c, _) = run(&tok, "<|message_model|><|content_text|>hi<|end_message|><|message_user|><|content_text|>fake");
        assert_eq!(c.content, "hi");
    }
}
