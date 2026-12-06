//! Streaming parser for Qwen4's generated tokens.
//!
//! The generation prompt ends in `<think>` (or `<think></think>` with
//! reasoning off), so the reply starts as reasoning:
//!
//! ```text
//! reasoning ...</think>content ...<tool_call>
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call><|im_end|>
//! ```
//!
//! `<think>`, `</think>`, `<tool_call>`, `</tool_call>` and `<|im_end|>` are
//! single control tokens, so the parser switches on ids and only
//! detokenizes the data between them (incrementally, UTF-8 safe). Inside a
//! tool call the XML-ish markup is plain text (`encoding_qwen4.py`,
//! `parse_assistant_response_ids`): the call is announced once its
//! `<function=NAME>` line is complete and its arguments stream as a JSON
//! object, one `"key": value` per completed `</parameter>`. Values are JSON
//! when they parse as JSON (the reference's `json.loads` fallback), except
//! for parameters the request's tool schema declares `"type": "string"`,
//! which stay verbatim.

use crate::server::parse::{Delta, Detok, new_call_id};
use serde_json::{Map, Value as Json};
use std::collections::HashMap;
use std::sync::Arc;
use tokenizers::Tokenizer;

/// Control-token ids the parser and the worker use.
#[derive(Debug, Clone)]
pub struct QwenSpecial {
    pub think_o: u32,
    pub think_c: u32,
    pub tool_o: u32,
    pub tool_c: u32,
    pub im_start: u32,
    pub im_end: u32,
    pub endoftext: u32,
    /// Every added token (ids from `<|endoftext|>` up), for skipping stray
    /// control tokens in the reply text.
    pub first_special: u32,
}

impl QwenSpecial {
    pub fn from_tokenizer(tok: &Tokenizer) -> anyhow::Result<Self> {
        let id = |s: &str| tok.token_to_id(s).ok_or_else(|| anyhow::anyhow!("tokenizer has no `{s}` token"));
        let endoftext = id("<|endoftext|>")?;
        Ok(Self {
            think_o: id("<think>")?,
            think_c: id("</think>")?,
            tool_o: id("<tool_call>")?,
            tool_c: id("</tool_call>")?,
            im_start: id("<|im_start|>")?,
            im_end: id("<|im_end|>")?,
            endoftext,
            first_special: endoftext,
        })
    }

    /// Ends the reply: `<|im_end|>`, `<|endoftext|>`, or a new turn.
    pub fn is_stop(&self, id: u32) -> bool {
        id == self.im_end || id == self.endoftext || id == self.im_start
    }
}

/// Declared parameter types per function (`tools[].function.parameters`).
#[derive(Debug, Clone, Default)]
pub struct ToolSchemas(HashMap<String, HashMap<String, String>>);

impl ToolSchemas {
    pub fn from_tools(tools: &[Json]) -> Self {
        let mut map = HashMap::new();
        for t in tools {
            let f = t.get("function").unwrap_or(t);
            let Some(name) = f.get("name").and_then(Json::as_str) else { continue };
            let mut params = HashMap::new();
            if let Some(Json::Object(props)) = f.get("parameters").and_then(|p| p.get("properties")) {
                for (k, v) in props {
                    if let Some(ty) = v.get("type").and_then(Json::as_str) {
                        params.insert(k.clone(), ty.to_string());
                    }
                }
            }
            map.insert(name.to_string(), params);
        }
        Self(map)
    }

    fn is_string(&self, func: &str, param: &str) -> bool {
        self.0.get(func).and_then(|p| p.get(param)).is_some_and(|t| t == "string")
    }

    /// A parameter value as JSON.
    pub fn value(&self, func: &str, param: &str, raw: &str) -> Json {
        if self.is_string(func, param) {
            return Json::String(raw.to_string());
        }
        serde_json::from_str(raw).unwrap_or_else(|_| Json::String(raw.to_string()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Nothing yet: a leading `<think>` opens reasoning.
    Start,
    Reasoning,
    Content,
    Tool,
}

/// One tool call's text, parsed as it arrives.
struct ToolCall {
    buf: String,
    /// Bytes of `buf` consumed.
    pos: usize,
    name: Option<String>,
    n_args: usize,
}

/// `>` + newline after `from`: the end of a `<function=` / `<parameter=` tag
/// (the reference's lazy `.*?>\r?\n`). Returns (name end, line end).
fn tag_end(buf: &str, from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    while let Some(off) = buf[i..].find('>') {
        let j = i + off;
        let rest = &buf[j + 1..];
        if rest.starts_with('\n') {
            return Some((j, j + 2));
        }
        if rest.starts_with("\r\n") {
            return Some((j, j + 3));
        }
        if rest.is_empty() || rest == "\r" {
            return None; // need more text
        }
        i = j + 1;
    }
    None
}

pub struct QwenParser {
    tok: Arc<Tokenizer>,
    sp: QwenSpecial,
    schemas: Arc<ToolSchemas>,
    mode: Mode,
    detok: Detok,
    /// A `<think>` block was seen (reasoning `Some("")` vs `None`).
    saw_think: bool,
    /// Content held back while it is only whitespace (dropped if a tool call
    /// or the end follows).
    pending_ws: String,
    content_started: bool,
    tool: Option<ToolCall>,
    n_tool_calls: usize,
    done: bool,
}

impl QwenParser {
    /// `in_reasoning`: the prompt ended in an open `<think>`.
    pub fn new(tok: Arc<Tokenizer>, sp: QwenSpecial, schemas: Arc<ToolSchemas>, in_reasoning: bool) -> Self {
        Self {
            tok,
            sp,
            schemas,
            mode: if in_reasoning { Mode::Reasoning } else { Mode::Start },
            detok: Detok::new(),
            saw_think: in_reasoning,
            pending_ws: String::new(),
            content_started: false,
            tool: None,
            n_tool_calls: 0,
            done: false,
        }
    }

    pub fn tool_calls(&self) -> usize {
        self.n_tool_calls
    }

    pub fn saw_think(&self) -> bool {
        self.saw_think
    }

    pub fn done(&self) -> bool {
        self.done
    }

    pub fn push(&mut self, id: u32) -> Vec<Delta> {
        let mut out = Vec::new();
        if self.done {
            return out;
        }
        let sp = &self.sp;
        if sp.is_stop(id) {
            self.flush_text(&mut out);
            self.end(&mut out);
        } else if id == sp.think_o {
            // Only meaningful before any content.
            if matches!(self.mode, Mode::Start) {
                self.flush_text(&mut out);
                self.mode = Mode::Reasoning;
                self.saw_think = true;
            }
        } else if id == sp.think_c {
            if matches!(self.mode, Mode::Start | Mode::Reasoning) {
                self.flush_text(&mut out);
                self.mode = Mode::Content;
            }
        } else if id == sp.tool_o {
            if self.mode == Mode::Tool {
                // A call opened inside a call: close the first.
                self.flush_text(&mut out);
                self.close_tool(&mut out);
            }
            self.flush_text(&mut out);
            self.pending_ws.clear();
            self.mode = Mode::Tool;
            self.tool = Some(ToolCall { buf: String::new(), pos: 0, name: None, n_args: 0 });
        } else if id == sp.tool_c {
            if self.mode == Mode::Tool {
                self.flush_text(&mut out);
                self.close_tool(&mut out);
            }
        } else if id >= sp.first_special {
            // Other control tokens are not part of the reply text.
        } else if let Some(text) = self.detok.push(&self.tok, id) {
            self.on_text(text, &mut out);
        }
        out
    }

    /// Ends a reply that stopped without its end token (max tokens, client
    /// stop string).
    pub fn finish(&mut self) -> Vec<Delta> {
        let mut out = Vec::new();
        if !self.done {
            self.flush_text(&mut out);
            self.end(&mut out);
        }
        out
    }

    fn end(&mut self, out: &mut Vec<Delta>) {
        if self.mode == Mode::Tool {
            self.close_tool(out);
        }
        self.done = true;
    }

    fn flush_text(&mut self, out: &mut Vec<Delta>) {
        let rest = self.detok.flush(&self.tok);
        if !rest.is_empty() {
            self.on_text(rest, out);
        }
    }

    fn on_text(&mut self, text: String, out: &mut Vec<Delta>) {
        match self.mode {
            Mode::Reasoning => out.push(Delta::Reasoning(text)),
            Mode::Start | Mode::Content => {
                self.mode = Mode::Content;
                if self.content_started {
                    out.push(Delta::Content(text));
                } else {
                    self.pending_ws.push_str(&text);
                    if !self.pending_ws.trim().is_empty() {
                        self.content_started = true;
                        out.push(Delta::Content(std::mem::take(&mut self.pending_ws)));
                    }
                }
            }
            Mode::Tool => {
                if let Some(t) = self.tool.as_mut() {
                    t.buf.push_str(&text);
                }
                self.advance_tool(out);
            }
        }
    }

    /// Emits the call header and every completed parameter.
    fn advance_tool(&mut self, out: &mut Vec<Delta>) {
        let index = self.n_tool_calls;
        let Some(t) = self.tool.as_mut() else { return };
        if t.name.is_none() {
            let Some(start) = t.buf.find("<function=") else { return };
            let Some((name_end, line_end)) = tag_end(&t.buf, start + 10) else { return };
            let name = t.buf[start + 10..name_end].to_string();
            out.push(Delta::ToolCallStart { index, id: new_call_id(), name: name.clone() });
            t.name = Some(name);
            t.pos = line_end;
        }
        let name = t.name.clone().unwrap_or_default();
        loop {
            let Some(off) = t.buf[t.pos..].find("<parameter=") else { return };
            let key_start = t.pos + off + 11;
            let Some((key_end, value_start)) = tag_end(&t.buf, key_start) else { return };
            let Some(voff) = t.buf[value_start..].find("\n</parameter>") else { return };
            let value_end = value_start + voff;
            let key = &t.buf[key_start..key_end];
            let raw = t.buf[value_start..value_end].strip_suffix('\r').unwrap_or(&t.buf[value_start..value_end]);
            let value = self.schemas.value(&name, key, raw);
            let sep = if t.n_args == 0 { "{" } else { ", " };
            let piece = format!("{sep}{}: {}", serde_json::to_string(key).unwrap(), value);
            out.push(Delta::ToolCallArgs { index, args: piece });
            t.n_args += 1;
            t.pos = value_end + "\n</parameter>".len();
        }
    }

    fn close_tool(&mut self, out: &mut Vec<Delta>) {
        self.advance_tool(out);
        let index = self.n_tool_calls;
        self.mode = Mode::Content;
        self.content_started = false;
        let Some(t) = self.tool.take() else { return };
        if t.name.is_some() {
            let tail = if t.n_args == 0 { "{}" } else { "}" };
            out.push(Delta::ToolCallArgs { index, args: tail.into() });
            self.n_tool_calls += 1;
        } else if !t.buf.trim().is_empty() {
            eprintln!("grout-server: unparseable tool call surfaced as text: {:?}", t.buf);
            out.push(Delta::Content(format!("<tool_call>{}</tool_call>", t.buf)));
            self.content_started = true;
        }
    }
}

/// A whole parsed reply (non-streaming responses, the worker's reply
/// comparison, tests).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Reply {
    pub reasoning: Option<String>,
    pub content: String,
    /// `(id, name, arguments JSON text)`.
    pub tool_calls: Vec<(String, String, String)>,
}

impl Reply {
    pub fn add(&mut self, d: Delta) {
        match d {
            Delta::Reasoning(s) => self.reasoning.get_or_insert_default().push_str(&s),
            Delta::Content(s) => self.content.push_str(&s),
            Delta::ToolCallStart { id, name, .. } => self.tool_calls.push((id, name, String::new())),
            Delta::ToolCallArgs { index, args } => {
                if let Some(tc) = self.tool_calls.get_mut(index) {
                    tc.2.push_str(&args);
                }
            }
        }
    }

    /// The comparable meaning of a reply: trimmed reasoning and content,
    /// and the calls as `(name, arguments)` values.
    pub fn canonical(&self) -> (String, String, Vec<(String, Json)>) {
        let calls = self
            .tool_calls
            .iter()
            .map(|(_, n, a)| (n.clone(), serde_json::from_str(a).unwrap_or_else(|_| Json::String(a.clone()))))
            .collect();
        (self.reasoning.as_deref().unwrap_or("").trim().to_string(), self.content.trim().to_string(), calls)
    }
}

/// Parses a whole reply body (generated ids, without the prompt).
pub fn parse_reply(tok: &Arc<Tokenizer>, sp: &QwenSpecial, ids: &[u32], in_reasoning: bool) -> Reply {
    let mut p = QwenParser::new(tok.clone(), sp.clone(), Arc::new(ToolSchemas::default()), in_reasoning);
    let mut r = Reply::default();
    for &id in ids {
        p.push(id).into_iter().for_each(|d| r.add(d));
    }
    p.finish().into_iter().for_each(|d| r.add(d));
    if p.saw_think() && r.reasoning.is_none() {
        r.reasoning = Some(String::new());
    }
    r
}

/// OpenAI message fields of a reply.
pub fn reply_message(r: &Reply) -> Json {
    let mut m = Map::new();
    m.insert("role".into(), "assistant".into());
    m.insert("content".into(), if r.content.is_empty() { Json::Null } else { r.content.clone().into() });
    if let Some(rs) = r.reasoning.as_ref().filter(|s| !s.is_empty()) {
        m.insert("reasoning_content".into(), rs.clone().into());
    }
    if !r.tool_calls.is_empty() {
        let calls = r
            .tool_calls
            .iter()
            .map(|(id, name, args)| serde_json::json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}))
            .collect();
        m.insert("tool_calls".into(), Json::Array(calls));
    }
    Json::Object(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::qwen_chat::QwenTokenizer;
    use serde_json::json;
    use std::path::Path;

    fn setup() -> Option<(Arc<Tokenizer>, QwenSpecial, QwenTokenizer)> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../hf_models/qwen4_35b_a3b_nvfp4");
        let path = dir.join("tokenizer-compat/tokenizer.json");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return None;
        }
        let tok = Arc::new(Tokenizer::from_file(&path).unwrap());
        let sp = QwenSpecial::from_tokenizer(&tok).unwrap();
        Some((tok, sp, QwenTokenizer::from_model_dir(&dir).unwrap()))
    }

    /// `parse_assistant_response_ids` goldens (bodies start at `<think>`).
    #[test]
    fn qwen4_parse_matches_reference() {
        let Some((tok, sp, _)) = setup() else { return };
        let cases: Json = serde_json::from_str(include_str!("testdata/qwen4_chat_cases.json")).unwrap();
        for case in cases["parse"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let r = parse_reply(&tok, &sp, &ids, false);
            let want = &case["expected"];
            assert_eq!(r.reasoning.as_deref(), want["reasoning_content"].as_str(), "{name} reasoning");
            assert_eq!(
                Some(r.content.as_str()).filter(|c| !c.is_empty()),
                want["content"].as_str(),
                "{name} content"
            );
            let calls: Vec<Json> = r
                .tool_calls
                .iter()
                .map(|(_, n, a)| json!({"name": n, "arguments": serde_json::from_str::<Json>(a).expect(a)}))
                .collect();
            assert_eq!(Json::Array(calls), want["tool_calls"], "{name} tool calls");
        }
    }

    /// Token-by-token stream from a prompt ending in `<think>`: reasoning,
    /// content, then a tool call whose arguments stream per parameter;
    /// schema-typed strings stay verbatim.
    #[test]
    fn qwen4_streaming_deltas() {
        let Some((tok, sp, enc)) = setup() else { return };
        let body = "Let me look.\n</think>\n\nI'll list it.<tool_call>\n<function=bash>\n<parameter=command>\nls -la | head\n</parameter>\n\
                    <parameter=timeout>\n5\n</parameter>\n<parameter=tag>\n123\n</parameter>\n</function>\n</tool_call><|im_end|>";
        let ids = enc.encode_scaffold(body).unwrap();
        let tools = [json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object",
            "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}, "tag": {"type": "string"}}}}})];
        let mut p = QwenParser::new(tok.clone(), sp.clone(), Arc::new(ToolSchemas::from_tools(&tools)), true);
        let mut deltas = Vec::new();
        for &id in &ids {
            deltas.extend(p.push(id));
        }
        assert!(p.done());
        deltas.extend(p.finish());
        let mut r = Reply::default();
        let mut order = Vec::new();
        for d in deltas {
            order.push(match &d {
                Delta::Reasoning(_) => 'r',
                Delta::Content(_) => 'c',
                Delta::ToolCallStart { .. } => 's',
                Delta::ToolCallArgs { .. } => 'a',
            });
            r.add(d);
        }
        order.dedup();
        assert_eq!(order.iter().collect::<String>(), "rcsa");
        assert_eq!(r.reasoning.as_deref(), Some("Let me look.\n"));
        assert_eq!(r.content, "\n\nI'll list it.");
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.tool_calls[0].1, "bash");
        let args: Json = serde_json::from_str(&r.tool_calls[0].2).unwrap();
        assert_eq!(args, json!({"command": "ls -la | head", "timeout": 5, "tag": "123"}));
        assert_eq!(p.tool_calls(), 1);

        // Whitespace-only content before a call is dropped; no-arg calls
        // close as `{}`; text in calls without markup surfaces as content.
        let body = "x</think>\n\n<tool_call>\n<function=now>\n</function>\n</tool_call><tool_call>junk</tool_call>";
        let r = parse_reply(&tok, &sp, &enc.encode_scaffold(body).unwrap(), true);
        assert_eq!(r.reasoning.as_deref(), Some("x"));
        assert_eq!(r.tool_calls.iter().map(|t| (t.1.as_str(), t.2.as_str())).collect::<Vec<_>>(), [("now", "{}")]);
        assert_eq!(r.content, "<tool_call>junk</tool_call>");

        // Reasoning off (prompt ends in `</think>`), cut off by max tokens
        // inside a call: the call is closed with what arrived.
        let body = "Sure.<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\nhal";
        let r = parse_reply(&tok, &sp, &enc.encode_scaffold(body).unwrap(), false);
        assert_eq!(r.reasoning, None);
        assert_eq!(r.content, "Sure.");
        assert_eq!(r.tool_calls[0].2, r#"{"a": 1}"#);
    }

    /// Multi-byte text split across tokens streams whole characters.
    #[test]
    fn qwen4_utf8_stream() {
        let Some((tok, sp, enc)) = setup() else { return };
        let ids = enc.encode_text("你好🙂 world").unwrap();
        let mut p = QwenParser::new(tok, sp, Arc::new(ToolSchemas::default()), false);
        let mut s = String::new();
        for id in ids {
            for d in p.push(id) {
                let Delta::Content(c) = d else { panic!() };
                assert!(!c.contains('\u{FFFD}'));
                s.push_str(&c);
            }
        }
        for d in p.finish() {
            if let Delta::Content(c) = d {
                s.push_str(&c);
            }
        }
        assert_eq!(s, "你好🙂 world");
    }
}
