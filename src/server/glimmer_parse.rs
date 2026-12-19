//! Streaming parser for Muse-Glimmer-1.5's generated tokens.
//!
//! The generation prompt ends in `<|start|>assistant`, so a reply starts
//! inside a message header. It is one or more messages, each addressed to a
//! recipient:
//!
//! ```text
//!  to=self<|message|>reasoning<|eom|>
//! <|start|>assistant to=commentary<|message|>text between tool calls<|eom|>
//! <|start|>assistant to=bash<|message|><atem:function_calls>
//! <atem:invoke name="bash">
//! <atem:parameter name="command">ls -la</atem:parameter>
//! </atem:invoke>
//! </atem:function_calls><|eom|>
//! <|start|>assistant to=user<|message|>final answer<|eot|>
//! ```
//!
//! `<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>` are single control
//! tokens: the parser switches on ids and only detokenizes the text between
//! them, so text that merely spells a control token stays text. `self` is
//! reasoning, `user` and `commentary` are content, any other recipient is a
//! tool call. ATEM markup counts only in a tool message; in content or
//! reasoning it is literal text. (Upstream's `response_template` also finds
//! invocations in other messages, and drops commentary.)
//!
//! **Headers are never output.** Nothing is emitted before `<|message|>`
//! settles the recipient. A header cut off, or one that names no recipient,
//! is logged and dropped with its body (an empty header means `user`, the
//! template's default).
//!
//! **Arguments** stream as one JSON object. Parameters the tool's schema
//! declares as strings stream as they are generated, verbatim; others are
//! emitted when complete (see [`ToolSchemas::value`]). *The concatenated
//! arguments are valid JSON if and only if the call was complete and well
//! formed*: a call cut off by `max_tokens`, or with broken markup, is left
//! without its closing brace, so no client can execute half a command. A
//! tool message without an invocation is reported the same way if it names
//! one of the request's tools (unless its body is a JSON object: then that
//! is the arguments), else dropped.

use crate::server::glimmer_chat::{UNPARSED_KEY, arguments_mapping, esc, functions};
use crate::server::parse::{Delta, Detok, new_call_id};
use crate::server::qwen_parse::Reply;
use crate::tok::{Tokenizer, TokenizerExt};
use anyhow::{Result, anyhow};
use serde_json::{Map, Value as Json};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

/// Control-token ids the server uses.
#[derive(Debug, Clone)]
pub struct GlimmerSpecial {
    pub bos: u32,
    pub end_of_text: u32,
    pub start: u32,
    pub message: u32,
    pub eom: u32,
    pub eot: u32,
    pub image_start: u32,
    pub image_end: u32,
    /// `<|patch|>`: one per image token.
    pub patch: u32,
    /// Control tokens are the ids from here up.
    pub first_special: u32,
    /// ` system`-role names after `<|start|>` (`system`, `developer`).
    pub system_roles: Vec<Vec<u32>>,
    /// `assistant`, as it follows `<|start|>`.
    pub assistant: Vec<u32>,
}

impl GlimmerSpecial {
    pub fn from_tokenizer(tok: &Tokenizer) -> Result<Self> {
        let id = |s: &str| tok.token_to_id(s).ok_or_else(|| anyhow!("tokenizer has no `{s}` token"));
        let text = |s: &str| tok.encode_ids(s, false).map_err(|e| anyhow!("tokenize failed: {e}"));
        let first_special = tok.added_tokens().first().map(|(id, _)| *id).ok_or_else(|| anyhow!("tokenizer has no added tokens"))?;
        Ok(Self {
            bos: id("<|begin_of_text|>")?,
            end_of_text: id("<|end_of_text|>")?,
            start: id("<|start|>")?,
            message: id("<|message|>")?,
            eom: id("<|eom|>")?,
            eot: id("<|eot|>")?,
            image_start: id("<|image_start|>")?,
            image_end: id("<|image_end|>")?,
            patch: id("<|patch|>")?,
            first_special,
            system_roles: vec![text("system")?, text("developer")?],
            assistant: text("assistant")?,
        })
    }

    /// The tokens that end a reply (`eos_token_id` of `generation_config.json`).
    pub fn stops(&self) -> [u32; 2] {
        [self.end_of_text, self.eot]
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.stops().contains(&id)
    }
}

/// JSON types a parameter may take.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Types(u8);

impl Types {
    const STRING: u8 = 1;
    const INTEGER: u8 = 2;
    const NUMBER: u8 = 4;
    const BOOLEAN: u8 = 8;
    const NULL: u8 = 16;
    const OBJECT: u8 = 32;
    const ARRAY: u8 = 64;
    const ANY: Types = Types(127);

    fn has(self, t: u8) -> bool {
        self.0 & t != 0
    }

    fn named(s: &str) -> Types {
        Types(match s {
            "string" => Self::STRING,
            "integer" => Self::INTEGER,
            "number" => Self::NUMBER,
            "boolean" => Self::BOOLEAN,
            "null" => Self::NULL,
            "object" => Self::OBJECT,
            "array" => Self::ARRAY,
            _ => return Types::ANY,
        })
    }

    fn of_value(v: &Json) -> Types {
        Types(match v {
            Json::String(_) => Self::STRING,
            Json::Number(n) if n.is_f64() => Self::NUMBER,
            Json::Number(_) => Self::INTEGER,
            Json::Bool(_) => Self::BOOLEAN,
            Json::Null => Self::NULL,
            Json::Object(_) => Self::OBJECT,
            Json::Array(_) => Self::ARRAY,
        })
    }

    /// The types a JSON schema allows: `type` (a name or a list), `enum` /
    /// `const` values, `anyOf` / `oneOf`, local `$ref`s, `nullable`.
    /// Anything it can't tell is [`Types::ANY`].
    ///
    /// `left` bounds the work: unions of references can multiply at every
    /// level. Once it is used up, everything else is `ANY` (untyped).
    fn of_schema(s: &Json, root: &Json, depth: usize, left: &Cell<usize>) -> Types {
        if depth > 8 || !s.is_object() || left.get() == 0 {
            return Types::ANY;
        }
        left.set(left.get() - 1);
        let union = |vs: &[Json], f: &dyn Fn(&Json) -> Types| Types(vs.iter().fold(0, |a, v| a | f(v).0));
        let sub = |v: &Json| Types::of_schema(v, root, depth + 1, left);
        // Lists of plain values cost too, when many references reach them.
        let list = |vs: &[Json]| left.set(left.get().saturating_sub(vs.len() / 16));
        let mut t = if let Some(r) = s.get("$ref").and_then(Json::as_str) {
            r.strip_prefix('#').and_then(|p| root.pointer(p)).map_or(Types::ANY, sub)
        } else if let Some(Json::String(n)) = s.get("type") {
            Types::named(n)
        } else if let Some(Json::Array(ns)) = s.get("type") {
            list(ns);
            union(ns, &|n| n.as_str().map_or(Types::ANY, Types::named))
        } else if let Some(Json::Array(vs)) = s.get("enum") {
            list(vs);
            union(vs, &Types::of_value)
        } else if let Some(v) = s.get("const") {
            Types::of_value(v)
        } else if let Some(Json::Array(vs)) = s.get("anyOf").or_else(|| s.get("oneOf")) {
            union(vs, &sub)
        } else if let Some([one]) = s.get("allOf").and_then(Json::as_array).map(Vec::as_slice) {
            sub(one)
        } else {
            Types::ANY
        };
        if s.get("nullable") == Some(&Json::Bool(true)) {
            t.0 |= Self::NULL;
        }
        if t.0 == 0 { Types::ANY } else { t }
    }
}

/// Schema nodes looked at for all of a request's tools; real ones have a few per parameter.
const SCHEMA_NODES: usize = 50_000;

/// Declared parameter types per function.
#[derive(Debug, Clone, Default)]
pub struct ToolSchemas(HashMap<String, HashMap<String, Types>>);

fn json_str(s: &str) -> String {
    serde_json::to_string(s).expect("strings serialize")
}

impl ToolSchemas {
    pub fn from_tools(tools: &[Json]) -> Self {
        let mut map = HashMap::new();
        let left = Cell::new(SCHEMA_NODES);
        for (name, f) in functions(tools) {
            let mut params = HashMap::new();
            if let Some(schema) = f.get("parameters")
                && let Some(Json::Object(props)) = schema.get("properties")
            {
                params.extend(props.iter().map(|(k, v)| (k.clone(), Types::of_schema(v, schema, 0, &left))));
            }
            map.insert(name, params);
        }
        Self(map)
    }

    pub fn contains(&self, func: &str) -> bool {
        self.0.contains_key(func)
    }

    fn types(&self, func: &str, param: &str) -> Option<Types> {
        self.0.get(func).and_then(|p| p.get(param)).copied().filter(|&t| t != Types::ANY)
    }

    /// The request's tool a generated name means: the model sometimes writes
    /// a plain function `f` as `f.f` (the name form of its tool training).
    fn resolve(&self, name: String) -> String {
        match name.split_once('.') {
            Some((a, b)) if a == b && !self.contains(&name) && self.contains(a) => a.to_string(),
            _ => name,
        }
    }

    /// A string and nothing else: its text can be emitted as it arrives.
    fn is_string(&self, func: &str, param: &str) -> bool {
        self.types(func, param) == Some(Types(Types::STRING))
    }

    /// A parameter's text as JSON text.
    /// - No (usable) schema: JSON if it parses, else a string, as upstream.
    /// - A value that parses to a declared non-string type is that value
    ///   (its text is kept, so big numbers survive); `True` / `None` and
    ///   numbers JSON doesn't accept (`+5`, `.5`) are converted.
    /// - Otherwise a declared string is the text verbatim. Upstream turns
    ///   `123` into a number even there; a file name `123` must not be.
    /// - Otherwise (a value of an undeclared type) as without a schema; the
    ///   client validates.
    pub fn value(&self, func: &str, param: &str, raw: &str) -> String {
        let t = raw.trim();
        let parsed = serde_json::from_str::<Json>(t).ok();
        if let Some(types) = self.types(func, param) {
            if let Some(v) = &parsed
                && !v.is_string()
            {
                let mut got = Types::of_value(v);
                if got.has(Types::INTEGER) {
                    got.0 |= Types::NUMBER;
                }
                if types.has(got.0) {
                    return t.to_string();
                }
                if types.has(Types::INTEGER)
                    && let Some(x) = v.as_f64()
                    && x.fract() == 0.0
                    && x.abs() < 9e15
                {
                    return format!("{}", x as i64); // "3.0" for an integer
                }
            }
            match t {
                "True" | "TRUE" if types.has(Types::BOOLEAN) => return "true".into(),
                "False" | "FALSE" if types.has(Types::BOOLEAN) => return "false".into(),
                "None" if types.has(Types::NULL) => return "null".into(),
                _ => {}
            }
            if types.has(Types::STRING) {
                return json_str(raw);
            }
            let numeric = t.bytes().all(|b| b.is_ascii_digit() || b"+-.eE_".contains(&b));
            if types.has(Types::INTEGER | Types::NUMBER)
                && numeric
                && let Ok(x) = t.parse::<f64>()
                && x.is_finite()
            {
                if x.fract() == 0.0 && x.abs() < 9e15 {
                    return format!("{}", x as i64);
                }
                if types.has(Types::NUMBER) {
                    return Json::from(x).to_string();
                }
            }
        }
        match parsed {
            Some(_) => t.to_string(),
            None => json_str(raw),
        }
    }
}

/// What can follow a parameter's closing tag. `</atem:parameter>` followed by
/// anything else is part of the value (Meta's own parser has this rule).
const AFTER_PARAM: [&str; 3] = [PARAM_O, INVOKE_C, CALLS_C];

/// The value's end in `rest`: `Ok(i)` a closing tag at `i`; `Err(i)` not
/// decided yet, the first `i` bytes are the value's. `last`: no more text.
fn value_end(rest: &str, last: bool) -> Result<usize, usize> {
    let mut at = 0;
    while let Some(off) = rest[at..].find(PARAM_C) {
        let i = at + off;
        let after = rest[i + PARAM_C.len()..].trim_start();
        if AFTER_PARAM.iter().any(|t| after.starts_with(t)) || (last && after.is_empty()) {
            return Ok(i);
        }
        if AFTER_PARAM.iter().any(|t| t.starts_with(after)) {
            return Err(i);
        }
        at = i + PARAM_C.len();
    }
    Err(rest.len() - partial_suffix(rest, PARAM_C))
}

/// Undoes the template's `esc_attr`.
fn unescape_attr(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&")
}

const INVOKE_O: &str = "<atem:invoke";
const INVOKE_C: &str = "</atem:invoke>";
const PARAM_O: &str = "<atem:parameter";
const PARAM_C: &str = "</atem:parameter>";
const CALLS_C: &str = "</atem:function_calls>";

/// The end (after `>`) of a tag whose attributes start at `from`; `>` inside
/// double quotes doesn't count. `None`: more text needed.
fn tag_end(buf: &str, from: usize) -> Option<usize> {
    let mut quoted = false;
    for (i, b) in buf.as_bytes()[from..].iter().enumerate() {
        match b {
            b'"' => quoted = !quoted,
            b'>' if !quoted => return Some(from + i + 1),
            _ => {}
        }
    }
    None
}

/// The `name="..."` attribute of a tag's attribute text.
fn attr_name(attrs: &str) -> Option<String> {
    let mut at = 0;
    while let Some(off) = attrs[at..].find("name=\"") {
        let i = at + off;
        let start = i + 6;
        if attrs[..i].ends_with(|c: char| c.is_whitespace()) {
            let end = attrs[start..].find('"')? + start;
            return Some(unescape_attr(&attrs[start..end])).filter(|n| !n.is_empty());
        }
        at = start;
    }
    None
}

/// Bytes at the end of `s` that may be the start of `pat`.
fn partial_suffix(s: &str, pat: &str) -> usize {
    (1..pat.len().min(s.len() + 1)).rev().find(|&k| s.as_bytes().ends_with(&pat.as_bytes()[..k])).unwrap_or(0)
}

#[derive(Debug, PartialEq)]
enum Atem {
    /// Outside an invocation.
    Outside,
    /// Between an invocation's parameters.
    Invoke,
    /// In a parameter's value; `stream`: emitted as it arrives.
    Param { key: String, stream: bool },
}

/// One tool message's body.
struct ToolBody {
    recipient: String,
    buf: String,
    /// Bytes of `buf` consumed.
    pos: usize,
    at: Atem,
    /// The open invocation's function, and its parameters so far.
    name: String,
    params: Vec<String>,
    /// The message is complete: no more text follows.
    last: bool,
    /// The open invocation has markup it shouldn't.
    broken: bool,
    /// Invocations seen in this message.
    n_invokes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Body {
    Reasoning,
    Content,
    Tool,
    Skip,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum State {
    Header,
    Body(Body),
    /// After `<|eom|>`, before the next `<|start|>`.
    Between,
}

/// Parser output.
#[derive(Debug, Clone, PartialEq)]
pub enum Out {
    Delta(Delta),
    /// Break between two content messages (commentary, then the answer):
    /// a blank line the model didn't write, so stop strings ignore it.
    Separator,
}

impl Out {
    pub fn into_delta(self) -> Delta {
        match self {
            Out::Delta(d) => d,
            Out::Separator => Delta::Content(SEPARATOR.into()),
        }
    }
}

pub const SEPARATOR: &str = "\n\n";

pub struct GlimmerParser {
    tok: Arc<Tokenizer>,
    sp: GlimmerSpecial,
    schemas: Arc<ToolSchemas>,
    state: State,
    /// The header started at a generated `<|start|>` (so it names the role).
    own_start: bool,
    header: String,
    detok: Detok,
    tool: Option<ToolBody>,
    /// Text was emitted in this message / in an earlier one of its kind.
    emitted: bool,
    had_reasoning: bool,
    had_content: bool,
    n_calls: usize,
    incomplete_calls: usize,
    reasoning_tokens: usize,
    /// Stop after this many calls (`parallel_tool_calls: false` is 1).
    max_calls: usize,
    done: bool,
}

impl GlimmerParser {
    pub fn new(tok: Arc<Tokenizer>, sp: GlimmerSpecial, schemas: Arc<ToolSchemas>) -> Self {
        Self {
            tok,
            sp,
            schemas,
            state: State::Header,
            own_start: false,
            header: String::new(),
            detok: Detok::new(),
            tool: None,
            emitted: false,
            had_reasoning: false,
            had_content: false,
            n_calls: 0,
            incomplete_calls: 0,
            reasoning_tokens: 0,
            max_calls: usize::MAX,
            done: false,
        }
    }

    /// Ends the reply after `n` tool calls.
    pub fn with_max_calls(mut self, n: usize) -> Self {
        self.max_calls = n;
        self
    }

    /// Tool calls announced (complete or not).
    pub fn tool_calls(&self) -> usize {
        self.n_calls
    }

    /// Calls whose arguments were left as invalid JSON.
    pub fn incomplete_calls(&self) -> usize {
        self.incomplete_calls
    }

    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    /// The reply is over (end token, another role's turn, the call limit).
    pub fn done(&self) -> bool {
        self.done
    }

    pub fn push(&mut self, id: u32) -> Vec<Out> {
        let mut out = Vec::new();
        if self.done {
            return out;
        }
        if id < self.sp.first_special {
            if self.state == State::Body(Body::Reasoning) {
                self.reasoning_tokens += 1;
            }
            if let Some(text) = self.detok.push(&self.tok, id) {
                self.on_text(&text, &mut out);
            }
        } else if self.sp.is_stop(id) {
            self.end_message(true, &mut out);
            self.done = true;
        } else if id == self.sp.eom {
            self.end_message(true, &mut out);
        } else if id == self.sp.start {
            // Also ends a message that has no end token.
            self.end_message(true, &mut out);
            if !self.done {
                self.state = State::Header;
                self.own_start = true;
            }
        } else if id == self.sp.message && self.state == State::Header {
            self.flush_text(&mut out);
            self.open_body();
        }
        // Other control tokens are not part of any text.
        out
    }

    /// Ends a reply that stopped without its end token (`max_tokens`, a stop
    /// string, cancellation).
    pub fn finish(&mut self) -> Vec<Out> {
        let mut out = Vec::new();
        if !self.done {
            self.end_message(false, &mut out);
            self.done = true;
        }
        out
    }

    fn flush_text(&mut self, out: &mut Vec<Out>) {
        let rest = self.detok.flush(&self.tok);
        if !rest.is_empty() {
            self.on_text(&rest, out);
        }
    }

    /// The recipient is known: the header is complete.
    fn open_body(&mut self) {
        let header = std::mem::take(&mut self.header);
        let mut rest = header.as_str();
        if self.own_start {
            match rest.trim_start().strip_prefix("assistant") {
                Some(r) if r.is_empty() || r.starts_with(char::is_whitespace) => rest = r,
                _ => {
                    eprintln!("grout-server: the model started another role's turn ({header:?}); ending the reply");
                    self.done = true;
                    return;
                }
            }
        }
        let rest = rest.trim();
        // `to=NAME constrain=json<|message|>` is also a valid header.
        let recipient = rest.strip_prefix("to=").map(|r| r.split(" constrain=").next().unwrap_or(r).trim());
        let body = match (recipient, rest) {
            (Some("self"), _) => Body::Reasoning,
            (Some("user" | "commentary"), _) | (None, "") => Body::Content,
            (Some(r), _) if !r.is_empty() => {
                self.tool = Some(ToolBody {
                    recipient: self.schemas.resolve(r.to_string()),
                    buf: String::new(),
                    pos: 0,
                    at: Atem::Outside,
                    name: String::new(),
                    params: Vec::new(),
                    last: false,
                    broken: false,
                    n_invokes: 0,
                });
                Body::Tool
            }
            _ => {
                eprintln!("grout-server: message header without a recipient, message dropped: {header:?}");
                Body::Skip
            }
        };
        self.emitted = false;
        self.state = State::Body(body);
    }

    /// `closed`: the model ended the message (else the reply was cut off).
    fn end_message(&mut self, closed: bool, out: &mut Vec<Out>) {
        self.flush_text(out);
        match self.state {
            State::Header => {
                if !self.header.trim().is_empty() {
                    eprintln!("grout-server: reply ended inside a message header: {:?}", self.header);
                }
                self.header.clear();
            }
            State::Body(Body::Tool) => self.end_tool(closed, out),
            State::Body(_) | State::Between => {}
        }
        self.state = State::Between;
        if self.n_calls >= self.max_calls {
            self.done = true;
        }
    }

    fn on_text(&mut self, text: &str, out: &mut Vec<Out>) {
        match self.state {
            State::Header => self.header.push_str(text),
            State::Body(Body::Reasoning) => {
                if !self.emitted && self.had_reasoning {
                    out.push(Out::Delta(Delta::Reasoning(SEPARATOR.into())));
                }
                (self.emitted, self.had_reasoning) = (true, true);
                out.push(Out::Delta(Delta::Reasoning(text.into())));
            }
            State::Body(Body::Content) => {
                if !self.emitted && self.had_content {
                    out.push(Out::Separator);
                }
                (self.emitted, self.had_content) = (true, true);
                out.push(Out::Delta(Delta::Content(text.into())));
            }
            State::Body(Body::Tool) => {
                if let Some(t) = self.tool.as_mut() {
                    t.buf.push_str(text);
                }
                self.advance_tool(out);
            }
            State::Body(Body::Skip) | State::Between => {}
        }
    }

    fn args(&self, out: &mut Vec<Out>, args: impl Into<String>) {
        out.push(Out::Delta(Delta::ToolCallArgs { index: self.n_calls, args: args.into() }));
    }

    /// Emits what the tool message's text so far determines.
    fn advance_tool(&mut self, out: &mut Vec<Out>) {
        let Some(mut t) = self.tool.take() else { return };
        while self.step_tool(&mut t, out) {}
        // Keep the buffer short over long streamed values.
        if t.pos > 4096 {
            t.buf.drain(..t.pos);
            t.pos = 0;
        }
        self.tool = Some(t);
    }

    /// One markup element; false when more text is needed.
    fn step_tool(&mut self, t: &mut ToolBody, out: &mut Vec<Out>) -> bool {
        let rest = &t.buf[t.pos..];
        match &t.at {
            Atem::Outside => {
                if self.n_calls >= self.max_calls {
                    return false;
                }
                let Some(i) = rest.find(INVOKE_O).map(|i| t.pos + i + INVOKE_O.len()) else { return false };
                let Some(end) = tag_end(&t.buf, i) else { return false };
                let name = attr_name(&t.buf[i..end]);
                t.broken = name.is_none() && t.recipient == "tool";
                t.name = self.schemas.resolve(name.unwrap_or_else(|| t.recipient.clone()));
                (t.pos, t.at, t.params) = (end, Atem::Invoke, Vec::new());
                t.n_invokes += 1;
                out.push(Out::Delta(Delta::ToolCallStart { index: self.n_calls, id: new_call_id(), name: t.name.clone() }));
                self.args(out, "{");
                true
            }
            Atem::Invoke => {
                // The next element; a tag that has started but isn't complete
                // is waited for.
                let next = [PARAM_O, INVOKE_C, CALLS_C, INVOKE_O]
                    .into_iter()
                    .filter_map(|p| rest.find(p).map(|i| (t.pos + i, p)))
                    .min_by_key(|&(i, _)| i);
                let Some((i, p)) = next else { return false };
                if !t.buf[t.pos..i].trim().is_empty() {
                    t.broken = true; // Text between parameters.
                }
                if p != PARAM_O {
                    // `</atem:invoke>`, or an end implied by what follows.
                    t.pos = if p == INVOKE_C { i + p.len() } else { i };
                    self.close_invoke(t, out);
                    return true;
                }
                let Some(end) = tag_end(&t.buf, i + p.len()) else { return false };
                let key = attr_name(&t.buf[i + p.len()..end]).unwrap_or_else(|| {
                    t.broken = true;
                    String::new()
                });
                t.broken |= t.params.contains(&key);
                let stream = self.schemas.is_string(&t.name, &key);
                let sep = if t.params.is_empty() { "" } else { ", " };
                // A buffered parameter is emitted with its value.
                if stream {
                    self.args(out, format!("{sep}{}: \"", json_str(&key)));
                }
                t.pos = end;
                t.params.push(key.clone());
                t.at = Atem::Param { key, stream };
                true
            }
            Atem::Param { key, stream } => {
                let (text, done) = match value_end(rest, t.last) {
                    Ok(i) => (&rest[..i], true),
                    Err(i) if *stream => (&rest[..i], false),
                    Err(_) => return false,
                };
                let used = text.len();
                let piece = if *stream {
                    let s = json_str(text);
                    format!("{}{}", &s[1..s.len() - 1], if done { "\"" } else { "" })
                } else {
                    let sep = if t.params.len() == 1 { "" } else { ", " };
                    format!("{sep}{}: {}", json_str(key), self.schemas.value(&t.name, key, text))
                };
                if !piece.is_empty() {
                    self.args(out, piece);
                }
                t.pos += used;
                if done {
                    t.pos += PARAM_C.len();
                    t.at = Atem::Invoke;
                }
                done
            }
        }
    }

    fn close_invoke(&mut self, t: &mut ToolBody, out: &mut Vec<Out>) {
        if t.broken {
            eprintln!("grout-server: malformed tool call `{}`; its arguments are left incomplete", t.name);
            self.incomplete_calls += 1;
        } else {
            self.args(out, "}");
        }
        self.n_calls += 1;
        t.broken = false;
        t.at = Atem::Outside;
    }

    fn end_tool(&mut self, closed: bool, out: &mut Vec<Out>) {
        if let Some(t) = self.tool.as_mut() {
            t.last = closed;
        }
        self.advance_tool(out);
        let Some(mut t) = self.tool.take() else { return };
        let rest = t.buf[t.pos..].trim();
        if t.at != Atem::Outside {
            // Only the closing tags are missing: fine if the model was done.
            t.broken |= !closed || t.at != Atem::Invoke || !rest.is_empty();
            self.close_invoke(&mut t, out);
        } else if t.n_invokes == 0 && self.n_calls < self.max_calls {
            if closed && self.schemas.contains(&t.recipient) {
                out.push(Out::Delta(Delta::ToolCallStart { index: self.n_calls, id: new_call_id(), name: t.recipient.clone() }));
                if matches!(serde_json::from_str::<Json>(rest), Ok(Json::Object(_))) {
                    self.args(out, rest);
                } else {
                    eprintln!("grout-server: message to `{}` is not a function call: {rest:?}", t.recipient);
                    self.args(out, format!("{{{rest}"));
                    self.incomplete_calls += 1;
                }
                self.n_calls += 1;
            } else if !rest.is_empty() {
                eprintln!("grout-server: message to `{}` without a function call dropped: {rest:?}", t.recipient);
            }
        }
    }
}

/// Parses a whole reply (the ids after the generation prompt).
pub fn parse_reply(tok: &Arc<Tokenizer>, sp: &GlimmerSpecial, schemas: &Arc<ToolSchemas>, ids: &[u32]) -> Reply {
    let mut p = GlimmerParser::new(tok.clone(), sp.clone(), schemas.clone());
    let mut r = Reply::default();
    for &id in ids {
        p.push(id).into_iter().for_each(|o| r.add(o.into_delta()));
    }
    p.finish().into_iter().for_each(|o| r.add(o.into_delta()));
    r
}

/// The comparable meaning of a reply, equal for a generated one and for the
/// same one sent back by a client and rendered by the template: trimmed
/// texts and parsed calls, with the template's escaping applied, and
/// arguments that don't parse under [`UNPARSED_KEY`].
pub fn canonical(r: &Reply) -> (String, String, Vec<(String, Json)>) {
    fn esc_json(v: Json) -> Json {
        match v {
            Json::String(s) => esc(&s).into(),
            Json::Array(a) => a.into_iter().map(esc_json).collect(),
            Json::Object(o) => Json::Object(o.into_iter().map(|(k, v)| (esc(&k), esc_json(v))).collect::<Map<_, _>>()),
            other => other,
        }
    }
    let calls = r
        .tool_calls
        .iter()
        .map(|(_, n, a)| {
            let mut args = arguments_mapping(Some(a.clone().into()));
            // Rendered back, the unparsed text is an ordinary argument that
            // may itself look like JSON.
            if let Some(v) = args.get_mut(UNPARSED_KEY)
                && !v.is_string()
            {
                *v = v.to_string().into();
            }
            (esc(n), esc_json(args))
        })
        .collect();
    let text = |s: &str| esc(s).trim().to_string();
    (text(r.reasoning.as_deref().unwrap_or("")), text(&r.content), calls)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::glimmer_chat::tests::{cases, setup};
    use serde_json::json;

    struct T {
        tok: Arc<Tokenizer>,
        sp: GlimmerSpecial,
        schemas: Arc<ToolSchemas>,
    }

    fn tools() -> Vec<Json> {
        vec![
            json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {
                "command": {"type": "string"}, "timeout": {"type": "number"}, "bg": {"type": "boolean"}, "env": {"type": "object"},
                "n": {"type": "integer"}, "cwd": {"type": ["string", "null"]}, "any": {}}}}}),
            json!({"type": "function", "function": {"name": "now"}}),
            json!({"type": "namespace", "name": "crm", "tools": [{"name": "get", "parameters": {"properties": {"id": {"type": "string"}}}}]}),
        ]
    }

    fn fixture() -> Option<T> {
        let (tok, _) = setup()?;
        let sp = GlimmerSpecial::from_tokenizer(&tok).unwrap();
        Some(T { tok, sp, schemas: Arc::new(ToolSchemas::from_tools(&tools())) })
    }

    impl T {
        fn ids(&self, s: &str) -> Vec<u32> {
            self.tok.encode_ids(s, false).unwrap()
        }

        fn run(&self, ids: &[u32]) -> (Reply, GlimmerParser) {
            let mut p = GlimmerParser::new(self.tok.clone(), self.sp.clone(), self.schemas.clone());
            let mut r = Reply::default();
            for &id in ids {
                p.push(id).into_iter().for_each(|o| r.add(o.into_delta()));
            }
            p.finish().into_iter().for_each(|o| r.add(o.into_delta()));
            (r, p)
        }

        fn parse(&self, s: &str) -> Reply {
            self.run(&self.ids(s)).0
        }

        /// Text tokenized one byte at a time (the 256 byte tokens), so the
        /// parser sees every possible boundary; control tokens stay whole.
        fn byte_ids(&self, s: &str) -> Vec<u32> {
            let mut out = Vec::new();
            for id in self.ids(s) {
                if id >= self.sp.first_special {
                    out.push(id);
                }
                else {
                    out.extend(self.token_bytes(id));
                }
            }
            out
        }

        /// A token's bytes as byte tokens.
        fn token_bytes(&self, id: u32) -> Vec<u32> {
            // GPT-2 byte-level alphabet: the token's characters are its bytes.
            let t = self.tok.id_to_token(id).unwrap();
            t.chars().map(|c| self.tok.token_to_id(&c.to_string()).unwrap_or_else(|| panic!("no byte token {c:?}"))).collect()
        }
    }

    fn strip_ids(r: Reply) -> (Option<String>, String, Vec<(String, String)>) {
        (r.reasoning, r.content, r.tool_calls.into_iter().map(|(_, n, a)| (n, a)).collect())
    }

    const N: &str = "<|eom|><|start|>assistant";

    fn samples() -> Vec<String> {
        let mut v: Vec<String> = cases()["parse"].as_array().unwrap().iter().map(|c| c["reply"].as_str().unwrap().to_string()).collect();
        v.extend([
            format!(" to=self<|message|>Hm 🙂 — 你好{N} to=commentary<|message|>Let me check.{N} to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">printf '</atem:param' && echo \"<b> \\ \t é🙂\"\n\nls </atem:parameter\n</atem:parameter>\n<atem:parameter name=\"timeout\">1.50</atem:parameter>\n<atem:parameter name=\"cwd\">null</atem:parameter>\n<atem:parameter name=\"env\">{{\"A\": [1, 2]}}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>{N} to=crm.get<|message|><atem:function_calls>\n<atem:invoke name=\"crm.get\">\n<atem:parameter name=\"id\">0012</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"),
            " to=bash<|message|><atem:invoke name=\"bash\"><atem:parameter name=\"command\">a</atem:parameter> </atem:par b</atem:parameter>\n<atem:parameter name=\"timeout\">1</atem:parameter></atem:invoke><|eot|>".into(),
            // Literal markup in content and reasoning.
            format!(" to=self<|message|>use <atem:invoke name=\"bash\">{N} to=user<|message|>Write `<atem:function_calls>\n<atem:invoke name=\"bash\">\n</atem:invoke>` and to=user <| eot |> &amp;<|eot|>"),
            // Cut off in a header, a value, a tag, a buffered value.
            format!(" to=self<|message|>x{N} to=ba"),
            " to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">rm -rf /tmp/x</atem:par".into(),
            " to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"timeout\">12".into(),
            " to=bash<|message|><atem:function_calls>\n<atem:inv".into(),
            // Malformed: no name, text between parameters, missing closers.
            " to=bash<|message|><atem:invoke name=\"bash\"><atem:parameter>x</atem:parameter></atem:invoke><|eot|>".into(),
            " to=bash<|message|><atem:invoke name=\"bash\">oops<atem:parameter name=\"command\">x</atem:parameter></atem:invoke><|eot|>".into(),
            " to=bash<|message|><atem:invoke name=\"bash\"><atem:parameter name=\"command\">x</atem:parameter><|eot|>".into(),
            " to=bash<|message|>ls -la<|eot|>".into(),
            " garbage<|message|>text<|eot|>".into(),
        ]);
        v
    }

    /// Upstream's own parser on the same token ids. Differences are listed:
    /// declared strings stay strings.
    #[test]
    fn glimmer_parse_matches_upstream() {
        let Some(t) = fixture() else { return };
        for case in cases()["parse"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(t.ids(case["reply"].as_str().unwrap()), ids, "{name} ids");
            let schemas = Arc::new(ToolSchemas::from_tools(case["tools"].as_array().map_or(&[][..], Vec::as_slice)));
            let r = parse_reply(&t.tok, &t.sp, &schemas, &ids);
            let mut want = case["expected"].clone();
            if name == "string_digits" {
                assert_eq!(want["tool_calls"][0]["function"]["arguments"], json!({"path": 123}), "upstream changed");
                want["tool_calls"][0]["function"]["arguments"] = json!({"path": "123"});
            }
            assert_eq!(r.reasoning.as_deref(), want["reasoning_content"].as_str(), "{name}");
            assert_eq!(r.content, want["content"].as_str().unwrap_or(""), "{name}");
            let calls: Vec<Json> = r
                .tool_calls
                .iter()
                .map(|(_, n, a)| json!({"type": "function", "function": {"name": n, "arguments": serde_json::from_str::<Json>(a).expect(a)}}))
                .collect();
            assert_eq!(Json::from(calls), want.get("tool_calls").cloned().unwrap_or(json!([])), "{name}");
        }
    }

    /// The result does not depend on how text is cut into tokens: every
    /// split point of every sample, and byte-by-byte streams.
    #[test]
    fn glimmer_parse_every_split() {
        let Some(t) = fixture() else { return };
        let mut n = 0;
        for s in samples() {
            let want = strip_ids(t.parse(&s));
            let bytes = t.byte_ids(&s);
            assert_eq!(strip_ids(t.run(&bytes).0), want, "bytes of {s:?}");
            // Cut at `i`: the text before it as usual tokens, after it as
            // bytes, and the other way around.
            for i in (1..s.len()).filter(|&i| s.is_char_boundary(i)) {
                let (a, b) = (&s[..i], &s[i..]);
                // Not inside a control token.
                let whole = t.ids(a).iter().chain(&t.ids(b)).filter(|&&x| x >= t.sp.first_special).count();
                if whole != t.ids(&s).iter().filter(|&&x| x >= t.sp.first_special).count() {
                    continue;
                }
                assert_eq!(strip_ids(t.run(&[t.ids(a), t.ids(b)].concat()).0), want, "{i} of {s:?}");
                assert_eq!(strip_ids(t.run(&[t.ids(a), t.byte_ids(b)].concat()).0), want, "{i} of {s:?}");
                n += 1;
            }
        }
        assert!(n > 2000, "{n} splits");
    }

    /// A reply cut after any token: what was emitted is a prefix of the
    /// whole, no header text shows up, and arguments are valid JSON only
    /// for calls that were complete.
    #[test]
    fn glimmer_parse_every_truncation() {
        let Some(t) = fixture() else { return };
        for s in samples().into_iter().filter(|s| s.ends_with("<|eot|>")) {
            let ids = t.byte_ids(&s);
            let full = strip_ids(t.run(&ids).0);
            for k in 0..ids.len() {
                let (r, p) = t.run(&ids[..k]);
                let incomplete = p.incomplete_calls();
                let r = strip_ids(r);
                // A cut UTF-8 character ends in U+FFFD.
                let is_prefix = |a: &str, b: &str| b.starts_with(a.trim_end_matches('\u{FFFD}'));
                assert!(is_prefix(r.0.as_deref().unwrap_or(""), full.0.as_deref().unwrap_or("")), "{k} of {s:?}");
                assert!(is_prefix(&r.1, &full.1), "{k} of {s:?}: {:?}", r.1);
                let mut invalid = 0;
                for (c, f) in r.2.iter().zip(&full.2) {
                    assert_eq!(c.0, f.0);
                    assert!(is_prefix(&c.1, &f.1), "{k} of {s:?}: {:?}", c.1);
                    if serde_json::from_str::<Json>(&c.1).is_ok() {
                        assert_eq!(c.1, f.1, "{k} of {s:?}");
                    } else {
                        invalid += 1;
                    }
                }
                assert_eq!(invalid, incomplete, "{k} of {s:?}");
            }
        }
    }

    #[test]
    fn glimmer_parse_agent_turn() {
        let Some(t) = fixture() else { return };
        let s = &samples()[cases()["parse"].as_array().unwrap().len()];
        let (r, p) = t.run(&t.ids(s));
        assert!(p.done() && p.incomplete_calls() == 0 && p.reasoning_tokens() > 3);
        assert_eq!(r.reasoning.as_deref(), Some("Hm 🙂 — 你好"));
        assert_eq!(r.content, "Let me check.");
        assert_eq!(r.tool_calls.len(), 2);
        assert!(r.tool_calls[0].0 != r.tool_calls[1].0);
        let a: Json = serde_json::from_str(&r.tool_calls[0].2).unwrap();
        assert_eq!(
            a,
            json!({"command": "printf '</atem:param' && echo \"<b> \\ \t é🙂\"\n\nls </atem:parameter\n", "timeout": 1.5, "cwd": null, "env": {"A": [1, 2]}})
        );
        assert_eq!((r.tool_calls[1].1.as_str(), r.tool_calls[1].2.as_str()), ("crm.get", r#"{"id": "0012"}"#));
    }

    /// A declared string streams before its parameter is complete.
    #[test]
    fn glimmer_parse_streams_string_values() {
        let Some(t) = fixture() else { return };
        let mut p = GlimmerParser::new(t.tok.clone(), t.sp.clone(), t.schemas.clone());
        let ids = t.ids(" to=bash<|message|><atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">one two three four");
        let mut r = Reply::default();
        ids.iter().flat_map(|&i| p.push(i)).for_each(|o| r.add(o.into_delta()));
        assert!(r.tool_calls[0].2.starts_with(r#"{"command": "one two three"#), "{:?}", r.tool_calls);
    }

    #[test]
    fn glimmer_parse_malformed() {
        let Some(t) = fixture() else { return };
        let calls = |s: &str| strip_ids(t.parse(s)).2;
        let one = |n: &str, a: &str| vec![(n.to_string(), a.to_string())];
        let b = "to=bash<|message|><atem:invoke name=\"bash\">";
        // Only closing tags missing, and the model ended the message.
        assert_eq!(calls(&format!(" {b}<atem:parameter name=\"command\">x</atem:parameter>\n<|eot|>")), one("bash", r#"{"command": "x"}"#));
        assert_eq!(calls(&format!(" {b}<atem:parameter name=\"command\">x</atem:parameter></atem:function_calls><|eot|>")), one("bash", r#"{"command": "x"}"#));
        // An unclosed value, a nameless parameter, stray text: not executable.
        for s in ["<atem:parameter name=\"command\">x<|eot|>", "<atem:parameter>x</atem:parameter></atem:invoke><|eot|>", "oops</atem:invoke><|eot|>", ""] {
            let c = calls(&format!(" {b}{s}"));
            assert!(c.len() == 1 && serde_json::from_str::<Json>(&c[0].1).is_err(), "{s:?}: {c:?}");
        }
        // No invocation: JSON arguments are taken, text is an invalid call,
        // an unknown recipient is dropped. Never content.
        assert_eq!(calls(" to=bash<|message|>{\"command\": \"ls\"}<|eot|>"), one("bash", "{\"command\": \"ls\"}"));
        assert_eq!(calls(" to=bash<|message|>ls<|eot|>"), one("bash", "{ls"));
        assert_eq!(strip_ids(t.parse(" to=whoever<|message|>ls<|eot|>")), (None, String::new(), vec![]));
        // The generic recipient: the invocation names the function.
        assert_eq!(calls(" to=tool<|message|><atem:invoke name=\"now\"></atem:invoke><|eot|>"), one("now", "{}"));
        // The invocation's name wins, entities are decoded.
        assert_eq!(calls(" to=x<|message|><atem:invoke name=\"a&amp;&quot;b\"><atem:parameter name=\"k&lt;\">&lt;</atem:parameter></atem:invoke><|eot|>"), one("a&\"b", r#"{"k<": "&lt;"}"#));
        // A repeated parameter; a qualified plain name; `constrain=`.
        let c = calls(&format!(" {b}<atem:parameter name=\"command\">x</atem:parameter><atem:parameter name=\"command\">y</atem:parameter></atem:invoke><|eot|>"));
        assert!(serde_json::from_str::<Json>(&c[0].1).is_err(), "{c:?}");
        assert_eq!(calls(" to=now.now constrain=json<|message|><atem:invoke name=\"now.now\"></atem:invoke><|eot|>"), one("now", "{}"));
        assert_eq!(calls(" to=a.a<|message|><atem:invoke name=\"a.a\"></atem:invoke><|eot|>"), one("a.a", "{}"));
        // A closing tag inside a value.
        assert_eq!(
            calls(&format!(" {b}<atem:parameter name=\"command\">a</atem:parameter> b</atem:parameter>\n</atem:invoke><|eot|>")),
            one("bash", r#"{"command": "a</atem:parameter> b"}"#)
        );
        // Two invocations in one message.
        assert_eq!(calls(" to=now<|message|><atem:invoke name=\"now\"></atem:invoke><atem:invoke name=\"now\"></atem:invoke><|eot|>").len(), 2);
    }

    #[test]
    fn glimmer_parse_headers_and_ends() {
        let Some(t) = fixture() else { return };
        let p = |s: &str| strip_ids(t.parse(s));
        let text = |s: &str| (None, s.to_string(), vec![]);
        assert_eq!(p(""), text(""));
        assert_eq!(p(" to=us"), text(""));
        assert_eq!(p(" to=user"), text(""));
        assert_eq!(p(" to=user<|eot|>"), text(""));
        assert_eq!(p("Hello, no header at all"), text(""));
        assert_eq!(p("<|message|>hi<|eot|>"), text("hi"));
        assert_eq!(p(" to=<|message|>hi<|eot|>"), text(""));
        // Commentary, then the answer: a blank line between.
        assert_eq!(p(&format!(" to=commentary<|message|>a{N} to=user<|message|>b<|eot|>")), text("a\n\nb"));
        assert_eq!(p(&format!(" to=commentary<|message|>{N} to=user<|message|>b<|eot|>")), text("b"));
        // `<|start|>` without `<|eom|>`; another role's turn ends the reply.
        assert_eq!(p(" to=commentary<|message|>a<|start|>assistant to=user<|message|>b<|eot|>"), text("a\n\nb"));
        assert_eq!(p(&format!(" to=user<|message|>a<|eom|><|start|>user<|message|>b{N} to=user<|message|>c")), text("a"));
        // After the end token nothing counts; EOS works like `<|eot|>`.
        assert_eq!(p(" to=user<|message|>a<|end_of_text|> to=user<|message|>b"), text("a"));
        // Stray control tokens and text between messages.
        assert_eq!(p(" to=user<|message|>a<|patch|><|message|>b<|eom|>zzz<|eot|>"), text("ab"));
        // A control token spelled with ordinary tokens is text.
        let spelled: Vec<u32> = [t.ids(" to=user<|message|>a"), t.ids("<"), t.ids("|eot"), t.ids("|>"), t.ids("b<|eot|>")].concat();
        assert_eq!(strip_ids(t.run(&spelled).0), text("a<|eot|>b"));
        // One call at a time.
        let two = format!(" to=now<|message|><atem:invoke name=\"now\"></atem:invoke>{N} to=now<|message|><atem:invoke name=\"now\"></atem:invoke><|eot|>");
        let mut g = GlimmerParser::new(t.tok.clone(), t.sp.clone(), t.schemas.clone()).with_max_calls(1);
        let used = t.ids(&two).iter().take_while(|&&i| { g.push(i); !g.done() }).count();
        assert!(used < t.ids(&two).len() / 2 + 1 && g.tool_calls() == 1);
    }

    #[test]
    fn glimmer_schema_coercion() {
        let tools = [json!({"name": "f", "parameters": {
            "$defs": {"Mode": {"enum": ["a", "b"]}, "Loop": {"$ref": "#/$defs/Loop"}},
            "properties": {
                "s": {"type": "string"}, "i": {"type": "integer"}, "x": {"type": "number"}, "b": {"type": "boolean"}, "o": {"type": "object"},
                "a": {"type": "array"}, "sn": {"type": ["string", "null"]}, "si": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                "m": {"$ref": "#/$defs/Mode"}, "l": {"$ref": "#/$defs/Loop"}, "e": {"enum": [1, "1"]}, "z": {"type": "integer", "nullable": true},
                "so": {"oneOf": [{"type": "object"}, {"type": "string"}]}, "w": {"allOf": [{"$ref": "#/$defs/Mode"}]}, "u": {}}}})];
        let t = ToolSchemas::from_tools(&tools);
        let v = |p: &str, raw: &str| t.value("f", p, raw);
        for (p, raw, want) in [
            ("s", "123", r#""123""#), ("s", "null", r#""null""#), ("s", " \"q\"\n", r#"" \"q\"\n""#), ("s", "{}", r#""{}""#),
            ("i", "5", "5"), ("i", " 5\n", "5"), ("i", "5.0", "5"), ("i", "5.5", "5.5"), ("i", "+5", "5"), ("i", "five", r#""five""#),
            ("i", "123456789012345678901234567890", "123456789012345678901234567890"),
            ("x", "1.50", "1.50"), ("x", "3", "3"), ("x", ".5", "0.5"), ("x", "NaN", r#""NaN""#), ("x", "1e400", r#""1e400""#),
            ("b", "true", "true"), ("b", "False", "false"), ("b", "yes", r#""yes""#),
            ("o", "{\"a\": 1}\n", "{\"a\": 1}"), ("o", "{bad", r#""{bad""#), ("o", "[1]", "[1]"), ("a", "[1, \"x\"]", "[1, \"x\"]"),
            ("sn", "null", "null"), ("sn", "None", "null"), ("sn", "5", r#""5""#), ("si", "5", "5"), ("si", "x", r#""x""#),
            ("m", "a", r#""a""#), ("m", "5", r#""5""#), ("w", "5", r#""5""#), ("l", "5", "5"), ("e", "1", "1"), ("z", "null", "null"),
            ("so", "{\"k\": 1}", "{\"k\": 1}"), ("so", "text", r#""text""#), ("so", "7", r#""7""#),
            ("u", "5", "5"), ("u", "\"q\"", r#""q""#), ("u", "q", r#""q""#), ("missing", "true", "true"), ("missing", "", r#""""#),
        ] {
            assert_eq!(v(p, raw), want, "{p} {raw:?}");
            assert!(serde_json::from_str::<Json>(want).is_ok() || raw.starts_with("12345"), "{want}");
        }
        assert!(t.is_string("f", "s") && t.is_string("f", "m") && !t.is_string("f", "sn") && !t.is_string("f", "u") && !t.is_string("g", "s"));
    }

    /// Generated replies mean the same after a client sends them back.
    #[test]
    fn glimmer_canonical_round_trip() {
        let Some(t) = fixture() else { return };
        let (_, chat) = setup().unwrap();
        let start = t.ids("<|start|>assistant");
        for s in samples() {
            let ids = t.ids(&s);
            let r = parse_reply(&t.tok, &t.sp, &t.schemas, &ids);
            let msg = crate::server::qwen_parse::reply_message(&r);
            let msgs = crate::server::glimmer_chat::normalize_messages(&[json!({"role": "user", "content": "q"}), msg], false).unwrap();
            let text = chat.render(msgs, None, &Default::default()).unwrap();
            let all = chat.encode(&text).unwrap();
            let at = all.windows(start.len()).position(|w| w == start).unwrap() + start.len();
            let back = parse_reply(&t.tok, &t.sp, &t.schemas, &all[at..]);
            assert_eq!(canonical(&back), canonical(&r), "{s:?}\n{text:?}");
        }
        // The template's `< |` in a reply about F# is not a difference.
        let g = parse_reply(&t.tok, &t.sp, &t.schemas, &[t.ids(" to=user<|message|>a <"), t.ids("| b<|eot|>")].concat());
        let b = parse_reply(&t.tok, &t.sp, &t.schemas, &t.ids(" to=user<|message|>a < | b <|eot|>"));
        assert_eq!(g.content, "a <| b");
        assert_eq!(canonical(&g), canonical(&b));
    }

    /// Review repro: a small recursive schema must not cost exponential time (`Types::of_schema`).
    #[test]
    fn review_recursive_schema_is_cheap() {
        let mut last = 0.0;
        for n in [10usize, 20, 40] {
            let refs: Vec<Json> = (0..n).map(|_| json!({"$ref": "#/properties/x"})).collect();
            let tools = [json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"x": {"anyOf": refs}}}}})];
            let t0 = std::time::Instant::now();
            ToolSchemas::from_tools(&tools);
            last = t0.elapsed().as_secs_f64();
            eprintln!("anyOf of {n} refs ({} bytes of request): {last:.4} s", serde_json::to_string(&tools).unwrap().len());
        }
        assert!(last < 0.01, "{last} s");
    }
}
