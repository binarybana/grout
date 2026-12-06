//! Native Qwen4 chat encoder: a port of the checkpoint's reference
//! `encoding_qwen4.py` (`Qwen4ChatEncoder.encode`), id for id.
//!
//! The conversation renders to a list of [`Segment`]s. Scaffolding segments
//! (`special`) may contain control tokens (`<|im_start|>`, `<think>`,
//! `<tool_call>`, ...); data segments (message text, reasoning, tool
//! schemas and call bodies) are tokenized as plain text, so a user who types
//! `<|im_end|>` or `<think>` gets ordinary text tokens (anti-injection).
//! `tokenizers` 0.20 always matches added tokens inside text, so data is
//! encoded with a second tokenizer built from `tokenizer-compat/tokenizer.json`
//! with its added tokens removed; on raw text that tokenizer equals the
//! reference tiktoken encoder (`ignore_merges`; checked by the goldens of
//! `scripts/qwen4_chat_reference.py` in `testdata/qwen4_chat_cases.json`).
//!
//! Protocol (from `encoding_qwen4.py`):
//! ```text
//! <|im_start|>system\nReasoning effort is set to {xhigh|high|low|off}.[\n\n# Tools ...]<|im_end|>\n
//! <|im_start|>system\n{user system message}<|im_end|>\n        (one per system/developer message)
//! <|im_start|>user\n{content}<|im_end|>\n
//! <|im_start|>assistant\n<think>{reasoning}</think>{content}{<tool_call>\n<function=..>..</tool_call>}*<|im_end|>\n
//! <|im_start|>tool\n{content}\n<|im_end|>\n
//! generation prompt: <|im_start|>assistant\n<think>   (effort off: ...<think></think>)
//! ```

use anyhow::{Context, Result, anyhow};
use serde_json::{Map, Value as Json};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";

/// Reasoning efforts the template knows (`SUPPORTED_REASONING_EFFORTS`).
pub const EFFORTS: [&str; 4] = ["xhigh", "high", "low", "off"];

/// One chunk of the rendered conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    /// Control tokens are recognized (scaffolding); false for data.
    pub special: bool,
}

/// `encode()` keyword arguments of the reference encoder.
#[derive(Debug, Clone, Default)]
pub struct ChatOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: Option<bool>,
}

/// The reference's `ValueError`s (bad input; HTTP 400).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatError(pub String);

impl std::fmt::Display for ChatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ChatError {}

fn err<T>(msg: impl Into<String>) -> Result<T, ChatError> {
    Err(ChatError(msg.into()))
}

/// `normalize_thinking_controls`: the effective effort for
/// `(enable_thinking, reasoning_effort)` (`THINKING_MAPPING`).
pub fn effective_effort(enable_thinking: Option<bool>, effort: Option<&str>) -> Result<&'static str, ChatError> {
    let effort = match effort {
        None => None,
        Some(e) => match EFFORTS.iter().find(|&&x| x == e) {
            Some(&x) => Some(x),
            None => return err(format!("unsupported reasoning_effort value: '{e}', expected one of {EFFORTS:?}")),
        },
    };
    let mapped = match (enable_thinking, effort) {
        (None | Some(true), None) => Some("high"),
        (None, Some(e)) => Some(e),
        (Some(false), None | Some("off")) => Some("off"),
        (Some(false), Some(_)) => None,
        (Some(true), Some("off")) => None,
        (Some(true), Some(e)) => Some(e),
    };
    let py_bool = |b: Option<bool>| b.map_or("None", |b| if b { "True" } else { "False" });
    let py_str = |s: Option<&str>| s.map_or("None".to_string(), |s| format!("'{s}'"));
    mapped.ok_or_else(|| {
        ChatError(format!(
            "conflict thinking settings: enable_thinking={} reasoning_effort={} ",
            py_bool(enable_thinking),
            py_str(effort)
        ))
    })
}

/// Python `str.isspace()` (what `str.strip()` removes).
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn py_strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

/// `json.dumps(v, ensure_ascii=False)`: `", "` / `": "` separators, keys in
/// order, floats as Python's `repr`.
pub fn py_json(v: &Json) -> String {
    let mut out = String::new();
    write_py_json(v, &mut out);
    out
}

fn write_py_json(v: &Json, out: &mut String) {
    match v {
        Json::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json(item, out);
            }
            out.push(']');
        }
        Json::Object(map) => {
            out.push('{');
            for (i, (k, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push_str(": ");
                write_py_json(item, out);
            }
            out.push('}');
        }
        Json::Number(n) if n.is_f64() => out.push_str(&py_float(n.as_f64().unwrap())),
        other => out.push_str(&serde_json::to_string(other).unwrap()),
    }
}

/// Python `repr(float)`: shortest round-trip digits; scientific below 1e-4
/// and from 1e16 with a signed, at least two-digit exponent (`1e-05`,
/// `1e+16`). Rust's `{:?}` picks the same notation and digits.
fn py_float(x: f64) -> String {
    if !x.is_finite() {
        return if x.is_nan() { "NaN".into() } else if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    let s = format!("{x:?}");
    match s.split_once('e') {
        None => s,
        Some((m, e)) => {
            let (sign, digits) = match e.strip_prefix('-') {
                Some(d) => ('-', d),
                None => ('+', e),
            };
            format!("{m}e{sign}{digits:0>2}")
        }
    }
}

/// `_as_text`: strings verbatim, anything else as JSON.
fn as_text(v: &Json) -> String {
    match v {
        Json::String(s) => s.clone(),
        other => py_json(other),
    }
}

/// Python `str(x)` of a JSON id (tool-call ids are compared as strings).
fn id_key(v: &Json) -> Option<String> {
    match v {
        Json::Null => None,
        Json::String(s) => Some(s.clone()),
        Json::Bool(b) => Some(if *b { "True" } else { "False" }.into()),
        other => Some(other.to_string()),
    }
}

struct Builder {
    segs: Vec<Segment>,
}

impl Builder {
    /// Scaffolding (control tokens recognized). Empty text is dropped.
    fn sp(&mut self, text: &str) {
        if !text.is_empty() {
            self.segs.push(Segment { text: text.into(), special: true });
        }
    }

    /// Data (never control tokens). Empty text is dropped.
    fn dt(&mut self, text: &str) {
        if !text.is_empty() {
            self.segs.push(Segment { text: text.into(), special: false });
        }
    }
}

/// `Qwen4ChatEncoder.encode`: the segments of a conversation, and the
/// effective reasoning effort.
pub fn encode(messages: &[Json], tools: Option<&[Json]>, opts: &ChatOptions) -> Result<(Vec<Segment>, &'static str), ChatError> {
    let effort = effective_effort(opts.enable_thinking, opts.reasoning_effort.as_deref())?;
    let mut msgs = normalize_messages(messages, opts.preserve_thinking.unwrap_or(true))?;
    let tools = normalize_tools(tools)?;
    // The effort instruction is always a leading system turn, and the tools
    // block goes into it.
    let mut first = Map::new();
    first.insert("role".into(), "system".into());
    first.insert("content".into(), format!("Reasoning effort is set to {effort}.").into());
    msgs.insert(0, Json::Object(first));

    let mut b = Builder { segs: Vec::new() };
    for (i, m) in msgs.iter().enumerate() {
        match m.get("role").and_then(Json::as_str) {
            Some("system") => render_system(&mut b, m, if i == 0 { &tools } else { &[] })?,
            Some("user") => {
                b.sp(&format!("{IM_START}user\n"));
                render_content(&mut b, m.get("content"))?;
                b.sp(&format!("{IM_END}\n"));
            }
            Some("assistant") => render_assistant(&mut b, m)?,
            Some("tool") => {
                b.sp(&format!("{IM_START}tool\n"));
                render_content(&mut b, m.get("content"))?;
                b.sp(&format!("\n{IM_END}\n"));
            }
            other => return err(format!("unsupported message role: {other:?}")),
        }
    }
    if opts.add_generation_prompt {
        b.sp(&format!("{IM_START}assistant\n"));
        b.sp(THINK_O);
        if effort == "off" {
            b.sp(THINK_C);
        }
    }
    Ok((b.segs, effort))
}

/// `normalize_messages`: developer → system, `reasoning` → `reasoning_content`,
/// reasoning dropped before the last user turn without `preserve_thinking`,
/// tool results reordered to the call order.
fn normalize_messages(messages: &[Json], preserve_thinking: bool) -> Result<Vec<Json>, ChatError> {
    let mut msgs = Vec::with_capacity(messages.len());
    for m in messages {
        let Some(obj) = m.as_object() else {
            return err("each message must be an object");
        };
        let mut obj = obj.clone();
        let role = match obj.get("role") {
            Some(Json::String(r)) => r.clone(),
            _ => return err("message is missing `role`"),
        };
        let role = if role == "developer" { "system".to_string() } else { role };
        if !["system", "user", "assistant", "tool"].contains(&role.as_str()) {
            return err(format!(
                "unsupported message role: '{role}', expected ('system', 'user', 'assistant', 'tool')"
            ));
        }
        obj.insert("role".into(), role.into());
        if !obj.contains_key("reasoning_content")
            && let Some(r) = obj.remove("reasoning")
        {
            obj.insert("reasoning_content".into(), r);
        }
        msgs.push(Json::Object(obj));
    }
    if !preserve_thinking {
        let role = |m: &Json| m.get("role").and_then(Json::as_str).map(str::to_string);
        if let Some(last_user) = msgs.iter().rposition(|m| role(m).as_deref() == Some("user")) {
            for m in &mut msgs[..last_user] {
                if role(m).as_deref() == Some("assistant") {
                    m["reasoning_content"] = Json::Array(Vec::new());
                }
            }
        }
    }
    Ok(reorder_tool_results(msgs))
}

/// `_reorder_tool_results`: each run of tool messages follows the preceding
/// assistant's `tool_calls` order when every `tool_call_id` matches a call.
fn reorder_tool_results(messages: Vec<Json>) -> Vec<Json> {
    let mut out = Vec::with_capacity(messages.len());
    let mut index: HashMap<String, usize> = HashMap::new();
    let mut it = messages.into_iter().peekable();
    while let Some(m) = it.next() {
        match m.get("role").and_then(Json::as_str) {
            Some("assistant") => {
                index.clear();
                if let Some(Json::Array(calls)) = m.get("tool_calls") {
                    for (pos, tc) in calls.iter().enumerate() {
                        let Some(tc) = tc.as_object() else { continue };
                        if let Some(key) = tc.get("id").and_then(id_key) {
                            index.entry(key).or_insert(pos + 1);
                        }
                    }
                }
                out.push(m);
            }
            Some("tool") => {
                let mut run = vec![m];
                while it.peek().is_some_and(|n| n.get("role").and_then(Json::as_str) == Some("tool")) {
                    run.push(it.next().unwrap());
                }
                let keys: Option<Vec<usize>> = run
                    .iter()
                    .map(|t| {
                        let cid = match t.get("tool_call_id") {
                            Some(v) => id_key(v),
                            None => t.get("id").and_then(id_key),
                        };
                        cid.and_then(|c| index.get(&c).copied())
                    })
                    .collect();
                match keys {
                    Some(keys) => {
                        let mut order: Vec<usize> = (0..run.len()).collect();
                        order.sort_by_key(|&i| (keys[i], i));
                        let mut run: Vec<Option<Json>> = run.into_iter().map(Some).collect();
                        out.extend(order.into_iter().map(|i| run[i].take().unwrap()));
                    }
                    None => out.extend(run),
                }
            }
            _ => out.push(m),
        }
    }
    out
}

/// `_normalize_tools`: `{"type": "function", "function": {...}}` each.
fn normalize_tools(tools: Option<&[Json]>) -> Result<Vec<Json>, ChatError> {
    let Some(tools) = tools else { return Ok(Vec::new()) };
    tools
        .iter()
        .map(|t| {
            let Some(obj) = t.as_object() else {
                return err(format!("unsupported tool spec: {t}"));
            };
            let wrap = |f: Json| {
                let mut m = Map::new();
                m.insert("type".into(), "function".into());
                m.insert("function".into(), f);
                Json::Object(m)
            };
            Ok(match obj.get("function") {
                Some(_) if obj.get("type").and_then(Json::as_str) == Some("function") => t.clone(),
                Some(f) => wrap(f.clone()),
                None => wrap(t.clone()),
            })
        })
        .collect()
}

fn render_system(b: &mut Builder, m: &Json, tools: &[Json]) -> Result<(), ChatError> {
    b.sp(&format!("{IM_START}system\n"));
    let before = b.segs.len();
    render_content(b, m.get("content"))?;
    if !tools.is_empty() {
        if b.segs[before..].iter().any(|s| !s.text.is_empty()) {
            b.sp("\n\n");
        }
        b.sp(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for t in tools {
            b.dt(&py_json(t));
            b.sp("\n");
        }
        b.sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        b.sp(&format!("{TOOL_CALL_O}\n"));
        b.dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        b.sp(TOOL_CALL_C);
    }
    b.sp(&format!("{IM_END}\n"));
    Ok(())
}

fn render_assistant(b: &mut Builder, m: &Json) -> Result<(), ChatError> {
    b.sp(&format!("{IM_START}assistant\n"));
    let mut block = Builder { segs: Vec::new() };
    render_content(&mut block, m.get("content"))?;
    // Outer whitespace of the content's data text is stripped (stopping at
    // the first media segment); emptied segments stay.
    for s in block.segs.iter_mut() {
        if s.text.is_empty() {
            continue;
        }
        if s.special {
            break;
        }
        s.text = s.text.trim_start_matches(py_space).to_string();
        if !s.text.is_empty() {
            break;
        }
    }
    for s in block.segs.iter_mut().rev() {
        if s.text.is_empty() {
            continue;
        }
        if s.special {
            break;
        }
        s.text = s.text.trim_end_matches(py_space).to_string();
        if !s.text.is_empty() {
            break;
        }
    }
    let reasoning = reasoning_text(m.get("reasoning_content"));
    b.sp(THINK_O);
    b.dt(py_strip(&reasoning));
    b.sp(THINK_C);
    b.segs.extend(block.segs);
    if let Some(calls) = m.get("tool_calls").filter(|c| !c.is_null()) {
        let Some(calls) = calls.as_array() else {
            return err("assistant `tool_calls` must be a list");
        };
        for tc in calls {
            let (name, args) = tool_call_fields(tc);
            let mut body = format!("<function={name}>\n");
            for (k, v) in normalize_arguments(args)? {
                body.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", as_text(&v)));
            }
            body.push_str("</function>\n");
            b.sp(&format!("{TOOL_CALL_O}\n"));
            b.dt(&body);
            b.sp(TOOL_CALL_C);
        }
    }
    b.sp(IM_END);
    b.sp("\n");
    Ok(())
}

/// `_tc_fields`: `(name, arguments)` of an OpenAI or bare tool call.
fn tool_call_fields(tc: &Json) -> (String, Option<&Json>) {
    let src = match tc.get("function") {
        Some(f) if f.is_object() => f,
        _ => tc,
    };
    let name = match src.get("name") {
        Some(Json::String(s)) => s.clone(),
        Some(Json::Null) | None => String::new(),
        Some(other) => py_json(other),
    };
    (name, src.get("arguments"))
}

/// `_normalize_arguments` (strict): a JSON string (OpenAI), an object, or a
/// list of objects → ordered `(key, value)` pairs.
fn normalize_arguments(args: Option<&Json>) -> Result<Vec<(String, Json)>, ChatError> {
    let parsed;
    let args = match args {
        None | Some(Json::Null) => return Ok(Vec::new()),
        Some(Json::String(s)) => {
            let s = py_strip(s);
            if s.is_empty() {
                return Ok(Vec::new());
            }
            parsed = serde_json::from_str::<Json>(s).map_err(|_| ChatError(format!("tool arguments not valid JSON: {s:?}")))?;
            &parsed
        }
        Some(v) => v,
    };
    match args {
        Json::Object(m) => Ok(m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        Json::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                match item.as_object() {
                    Some(m) => pairs.extend(m.iter().map(|(k, v)| (k.clone(), v.clone()))),
                    None => return err(format!("list argument element must be dict, got {item}")),
                }
            }
            Ok(pairs)
        }
        other => err(format!("unsupported arguments type: {other}")),
    }
}

/// `_reasoning_to_text`.
fn reasoning_text(r: Option<&Json>) -> String {
    match r {
        None | Some(Json::Null) => String::new(),
        Some(Json::String(s)) => s.clone(),
        Some(Json::Array(parts)) => parts
            .iter()
            .map(|p| match p {
                Json::String(s) => s.clone(),
                Json::Object(o) if matches!(o.get("type"), None | Some(Json::Null)) || o.get("type").and_then(Json::as_str) == Some("text") => {
                    o.get("text").map(as_text).unwrap_or_default()
                }
                other => as_text(other),
            })
            .collect(),
        Some(other) => as_text(other),
    }
}

/// `_render_content`: text as data; media parts as their placeholder
/// control tokens.
fn render_content(b: &mut Builder, content: Option<&Json>) -> Result<(), ChatError> {
    match content {
        None | Some(Json::Null) => {}
        Some(Json::String(s)) => b.dt(s),
        Some(Json::Array(parts)) => {
            for part in parts {
                if let Json::String(s) = part {
                    b.dt(s);
                    continue;
                }
                match part.get("type").and_then(Json::as_str) {
                    Some("text" | "input_text") => b.dt(&part.get("text").map(as_text).unwrap_or_default()),
                    Some("image" | "image_url") => b.sp("<|vision_start|><|image_pad|><|vision_end|>"),
                    Some("video" | "video_url") => b.sp("<|vision_start|><|video_pad|><|vision_end|>"),
                    Some("audio" | "audio_url") => b.sp("<|audio_start|><|audio_pad|><|audio_end|>"),
                    other => return err(format!("unsupported content part type: {other:?}")),
                }
            }
        }
        Some(other) => b.dt(&as_text(other)),
    }
    Ok(())
}

/// Tokenizer for the segments: data with the added tokens stripped, control
/// tokens by id. Data encodings of the previous prompts are cached (agent
/// clients re-send the whole conversation every turn).
pub struct QwenTokenizer {
    text: Tokenizer,
    /// Control-token text → id, longest first.
    specials: Vec<(String, u32)>,
    cache: Mutex<HashMap<String, Arc<Vec<u32>>>>,
}

/// Data segments shorter than this are encoded every time.
const CACHE_MIN_BYTES: usize = 256;

impl QwenTokenizer {
    /// From `tokenizer-compat/tokenizer.json` (or `tokenizer.json`).
    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        let path = ["tokenizer-compat/tokenizer.json", "tokenizer.json"]
            .iter()
            .map(|f| dir.join(f))
            .find(|p| p.exists())
            .context("no tokenizer-compat/tokenizer.json or tokenizer.json")?;
        let json = std::fs::read_to_string(&path).with_context(|| format!("failed to read {}", path.display()))?;
        Self::from_json(&json).with_context(|| format!("bad tokenizer {}", path.display()))
    }

    pub fn from_json(json: &str) -> Result<Self> {
        let mut v: Json = serde_json::from_str(json)?;
        let added = v.get_mut("added_tokens").and_then(Json::as_array_mut).context("no added_tokens")?;
        let mut specials: Vec<(String, u32)> = added
            .iter()
            .filter_map(|t| Some((t.get("content")?.as_str()?.to_string(), t.get("id")?.as_u64()? as u32)))
            .collect();
        added.clear();
        specials.sort_by_key(|(s, id)| (std::cmp::Reverse(s.len()), *id));
        let text = Tokenizer::from_bytes(serde_json::to_vec(&v)?).map_err(|e| anyhow!("{e}"))?;
        Ok(Self { text, specials, cache: Mutex::new(HashMap::new()) })
    }

    /// [`Self::from_json`] without parsing the JSON again: the data tokenizer
    /// is `full`'s pipeline (model, normalizer, pre-tokenizer, post-processor,
    /// decoder) without its added tokens, which become the scaffold
    /// specials. The server derives it from the engine's tokenizer.
    pub fn from_tokenizer(full: &Tokenizer) -> Result<Self> {
        let mut specials: Vec<(String, u32)> =
            full.get_added_tokens_decoder().into_iter().map(|(id, t)| (t.content, id)).collect();
        specials.sort_by_key(|(s, id)| (std::cmp::Reverse(s.len()), *id));
        let mut text = Tokenizer::new(full.get_model().clone());
        text.with_normalizer(full.get_normalizer().cloned())
            .with_pre_tokenizer(full.get_pre_tokenizer().cloned())
            .with_post_processor(full.get_post_processor().cloned())
            .with_decoder(full.get_decoder().cloned())
            .with_padding(full.get_padding().cloned());
        text.with_truncation(full.get_truncation().cloned()).map_err(|e| anyhow!("{e}"))?;
        Ok(Self { text, specials, cache: Mutex::new(HashMap::new()) })
    }

    pub fn special_id(&self, s: &str) -> Option<u32> {
        self.specials.iter().find(|(t, _)| t == s).map(|&(_, id)| id)
    }

    /// Plain text: control-token look-alikes are ordinary text.
    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let enc = self.text.encode(text, false).map_err(|e| anyhow!("tokenize failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Scaffolding: control tokens matched (leftmost, longest), the text
    /// between them encoded as data.
    pub fn encode_scaffold(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let (mut start, mut i) = (0, 0);
        while let Some(off) = text[i..].find('<') {
            i += off;
            match self.specials.iter().find(|(s, _)| text[i..].starts_with(s.as_str())) {
                Some((s, id)) => {
                    ids.extend(self.encode_text(&text[start..i])?);
                    ids.push(*id);
                    i += s.len();
                    start = i;
                }
                None => i += 1,
            }
        }
        ids.extend(self.encode_text(&text[start..])?);
        Ok(ids)
    }

    /// Token ids of a rendered conversation.
    pub fn encode_segments(&self, segs: &[Segment]) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut used = Vec::new();
        for s in segs {
            if s.special {
                ids.extend(self.encode_scaffold(&s.text)?);
            } else if s.text.len() < CACHE_MIN_BYTES {
                ids.extend(self.encode_text(&s.text)?);
            } else {
                let hit = self.cache.lock().unwrap().get(&s.text).cloned();
                let enc = match hit {
                    Some(e) => e,
                    None => Arc::new(self.encode_text(&s.text)?),
                };
                ids.extend_from_slice(&enc);
                used.push((s.text.clone(), enc));
            }
        }
        // Keep this prompt's long segments (the next turn repeats them).
        let mut cache = self.cache.lock().unwrap();
        cache.retain(|k, _| used.iter().any(|(u, _)| u == k));
        cache.extend(used);
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) fn tokenizer() -> Option<QwenTokenizer> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../hf_models/qwen4_35b_a3b_nvfp4");
        if !dir.join("tokenizer-compat/tokenizer.json").exists() {
            eprintln!("skipping: {} has no tokenizer-compat/tokenizer.json", dir.display());
            return None;
        }
        Some(QwenTokenizer::from_model_dir(&dir).unwrap())
    }

    /// The tokenizer the server uses: derived from the full tokenizer
    /// (`from_tokenizer`), which must match `from_model_dir` exactly.
    pub(crate) fn derived_tokenizer() -> Option<QwenTokenizer> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../hf_models/qwen4_35b_a3b_nvfp4");
        let path = dir.join("tokenizer-compat/tokenizer.json");
        if !path.exists() {
            return None;
        }
        Some(QwenTokenizer::from_tokenizer(&Tokenizer::from_file(&path).unwrap()).unwrap())
    }

    fn cases() -> Json {
        serde_json::from_str(include_str!("testdata/qwen4_chat_cases.json")).unwrap()
    }

    /// Every chat case of `scripts/qwen4_chat_reference.py` (run on
    /// `encoding_qwen4.py` with the reference tiktoken tokenizer):
    /// segments, rendered text and token ids, or the same rejection.
    #[test]
    fn qwen4_chat_matches_reference() {
        let Some(tok) = tokenizer() else { return };
        chat_matches_reference(&tok);
        chat_matches_reference(&derived_tokenizer().unwrap());
    }

    fn chat_matches_reference(tok: &QwenTokenizer) {
        let cases = cases();
        for case in cases["chat"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let o = &case["options"];
            let opts = ChatOptions {
                add_generation_prompt: o["add_generation_prompt"].as_bool().unwrap_or(false),
                enable_thinking: o.get("enable_thinking").and_then(Json::as_bool),
                reasoning_effort: o.get("reasoning_effort").and_then(Json::as_str).map(str::to_string),
                preserve_thinking: o.get("preserve_thinking").and_then(Json::as_bool),
            };
            let tools = case["tools"].as_array().map(Vec::as_slice);
            let got = encode(case["messages"].as_array().unwrap(), tools, &opts);
            if let Some(want) = case.get("error") {
                let e = got.expect_err(name);
                assert_eq!(e.0.trim(), want.as_str().unwrap().trim(), "case {name}");
                continue;
            }
            let (segs, _) = got.unwrap_or_else(|e| panic!("case {name}: {e}"));
            let want_segs: Vec<(String, bool)> = serde_json::from_value(case["segments"].clone()).unwrap();
            let got_segs: Vec<(String, bool)> = segs.iter().map(|s| (s.text.clone(), s.special)).collect();
            assert_eq!(got_segs, want_segs, "case {name} segments");
            let text: String = segs.iter().map(|s| s.text.as_str()).collect();
            assert_eq!(text, case["rendered"].as_str().unwrap(), "case {name} text");
            let want: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(tok.encode_segments(&segs).unwrap(), want, "case {name} ids");
            // Second encode goes through the segment cache.
            assert_eq!(tok.encode_segments(&segs).unwrap(), want, "case {name} ids (cached)");
        }
    }

    /// Raw text (no control tokens) equals tiktoken, including control-token
    /// look-alikes (the compat tokenizer alone would match them).
    #[test]
    fn qwen4_text_matches_tiktoken() {
        let Some(tok) = tokenizer() else { return };
        text_matches_tiktoken(&tok);
        let derived = derived_tokenizer().unwrap();
        assert_eq!(derived.specials, tok.specials);
        text_matches_tiktoken(&derived);
    }

    fn text_matches_tiktoken(tok: &QwenTokenizer) {
        let cases = cases();
        for case in cases["text"].as_array().unwrap() {
            let want: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(tok.encode_text(case["text"].as_str().unwrap()).unwrap(), want, "{}", case["name"]);
        }
        for (s, id) in cases["special"].as_object().unwrap() {
            assert_eq!(tok.special_id(s), Some(id.as_u64().unwrap() as u32), "{s}");
            assert_eq!(tok.encode_scaffold(s).unwrap(), vec![id.as_u64().unwrap() as u32], "{s}");
        }
        assert_eq!(
            tok.encode_scaffold("a<|im_end|>\n<think><|im_start|>x").unwrap(),
            [tok.encode_text("a").unwrap(), vec![248046], tok.encode_text("\n").unwrap(), vec![248068, 248045], tok.encode_text("x").unwrap()].concat()
        );
    }

    #[test]
    fn python_json_and_floats() {
        let v = json!({"b": [1, 2.5, "é\n\u{1}"], "a": null, "t": true, "f": 1e-5, "g": 1e16, "h": 1e15, "i": 0.0001});
        assert_eq!(
            py_json(&v),
            r#"{"b": [1, 2.5, "é\n\u0001"], "a": null, "t": true, "f": 1e-05, "g": 1e+16, "h": 1000000000000000.0, "i": 0.0001}"#
        );
        assert_eq!(py_float(-2.5e-7), "-2.5e-07");
        assert_eq!(py_float(1.0), "1.0");
    }

    #[test]
    fn effort_mapping() {
        assert_eq!(effective_effort(None, None), Ok("high"));
        assert_eq!(effective_effort(Some(false), None), Ok("off"));
        assert_eq!(effective_effort(Some(true), Some("low")), Ok("low"));
        assert!(effective_effort(Some(true), Some("off")).is_err());
        assert!(effective_effort(None, Some("medium")).is_err());
    }
}
