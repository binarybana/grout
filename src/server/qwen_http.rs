//! OpenAI chat-completions server for Qwen4 (`model_type` `qwen4_moe`):
//! request handling, sampling defaults, SSE streaming. A separate path from
//! Inkling's (`http.rs` / `worker.rs`); shares the wire helpers in `api.rs`
//! and the `Delta` / incremental-detokenizer types of `parse.rs`.
//!
//! Sampling defaults (Qwen card, RESEARCH §8), per reasoning mode:
//!
//! | | thinking | non-thinking (`reasoning_effort` off) |
//! |---|---|---|
//! | temperature | 1.0 | 0.7 |
//! | top_p | 0.95 | 0.8 |
//! | top_k | 20 | 20 |
//! | min_p | 0 | 0 |
//! | presence_penalty | 0 | 1.5 |
//!
//! (thinking temperature / top_k / top_p from `generation_config.json`).
//! Server flags override a field in both modes; request fields override
//! both; temperature 0 is greedy (the presence penalty still applies).
//! Thinking: `reasoning_effort` (`off`/`none`, `minimal`/`low`,
//! `medium`/`high`, `xhigh`/`max`), `enable_thinking` (top level, Qwen /
//! vLLM style) or `chat_template_kwargs` {`enable_thinking`,
//! `reasoning_effort`, `preserve_thinking`}.

use crate::tok::{Tokenizer, TokenizerExt};
use crate::inkling::engine::SamplingParams;
use crate::qwen4::config::Qwen4Config;
use crate::server::api::{StreamOptions, Usage, error_body, now_secs};
use crate::server::parse::Delta;
use crate::server::qwen_chat::{self, ChatOptions, QwenTokenizer};
use crate::server::qwen_parse::{QwenParser, QwenSpecial, Reply, ToolSchemas, reply_message};
use crate::server::qwen_worker::{self, QwenJob, QwenWorkerConfig};
use crate::server::worker::{Event, Stats};
use anyhow::{Context, Result, anyhow};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Map, Value as JsonValue, json};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

/// One mode's sampling settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QwenSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub presence_penalty: f32,
}

/// Server-wide overrides (command-line flags); `None` keeps the mode's default.
#[derive(Debug, Clone, Copy, Default)]
pub struct SamplingOverrides {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
}

impl SamplingOverrides {
    fn apply(&self, s: QwenSampling) -> QwenSampling {
        QwenSampling {
            temperature: self.temperature.unwrap_or(s.temperature),
            top_p: self.top_p.unwrap_or(s.top_p),
            top_k: self.top_k.unwrap_or(s.top_k),
            min_p: self.min_p.unwrap_or(s.min_p),
            presence_penalty: self.presence_penalty.unwrap_or(s.presence_penalty),
        }
    }
}

/// Defaults for thinking and non-thinking requests.
#[derive(Debug, Clone, Copy)]
pub struct QwenDefaults {
    pub thinking: QwenSampling,
    pub plain: QwenSampling,
}

impl QwenDefaults {
    pub fn new(cfg: &Qwen4Config, o: &SamplingOverrides) -> Self {
        let g = &cfg.generation;
        let thinking =
            QwenSampling { temperature: g.temperature, top_p: g.top_p, top_k: g.top_k, min_p: 0.0, presence_penalty: 0.0 };
        let plain = QwenSampling { temperature: 0.7, top_p: 0.8, top_k: 20, min_p: 0.0, presence_penalty: 1.5 };
        Self { thinking: o.apply(thinking), plain: o.apply(plain) }
    }
}

pub struct QwenState {
    pub jobs: Mutex<std::sync::mpsc::Sender<QwenJob>>,
    /// Full tokenizer (output detokenization).
    pub tokenizer: Arc<Tokenizer>,
    /// Prompt encoder (anti-injection data tokenizer + segment cache).
    pub chat: QwenTokenizer,
    pub special: QwenSpecial,
    pub model_id: String,
    pub max_seq: usize,
    pub defaults: QwenDefaults,
    /// Effort when a request sets neither an effort nor `enable_thinking`.
    pub default_effort: Option<String>,
    pub verbose: bool,
    /// Image input: largest image in LM tokens (0 = text only; `--image`).
    pub vision_tokens: usize,
}

#[derive(Debug, Deserialize)]
pub struct QwenRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<JsonValue>,
    #[serde(default)]
    pub tools: Option<Vec<JsonValue>>,
    #[serde(default)]
    pub tool_choice: Option<JsonValue>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    /// A string or a list of strings.
    #[serde(default)]
    pub stop: Option<JsonValue>,
    #[serde(default)]
    pub reasoning_effort: Option<JsonValue>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Map<String, JsonValue>>,
    #[serde(default)]
    pub n: Option<usize>,
}

/// OpenAI / Qwen effort names → the template's.
pub fn map_effort(v: &JsonValue) -> Result<Option<String>, String> {
    let s = match v {
        JsonValue::Null => return Ok(None),
        JsonValue::String(s) => s.trim().to_ascii_lowercase(),
        other => return Err(format!("reasoning_effort must be a string, got {other}")),
    };
    let e = match s.as_str() {
        "off" | "none" => "off",
        "minimal" | "low" => "low",
        "medium" | "high" => "high",
        "xhigh" | "max" => "xhigh",
        _ => return Err(format!("unsupported reasoning_effort `{s}` (off, low, high, xhigh; or none, minimal, medium, max)")),
    };
    Ok(Some(e.to_string()))
}

fn bad(msg: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, &msg.into(), None)
}

fn error(status: StatusCode, msg: &str, code: Option<&str>) -> Response {
    let ty = if status.is_client_error() { "invalid_request_error" } else { "server_error" };
    (status, Json(error_body(msg, ty, code))).into_response()
}

/// A validated request, ready to queue.
struct Prepared {
    ids: Vec<u32>,
    /// Images in `<|image_pad|>` run order (vision agent V).
    images: Vec<(crate::qwen4::vision::ImageGrid, Arc<Vec<u8>>)>,
    max_new_tokens: usize,
    sampling: Option<SamplingParams>,
    presence_penalty: f32,
    /// The prompt ends in an open `<think>`.
    in_reasoning: bool,
    schemas: Arc<ToolSchemas>,
    stops: Vec<String>,
    /// (render + encode seconds, prompt bytes).
    host: (f64, usize),
    /// Effective reasoning effort and sampling, for the log line.
    settings: String,
}

impl QwenRequest {
    /// Template options from the request (and the server's default effort).
    fn chat_options(&self, default_effort: Option<&str>) -> Result<ChatOptions, String> {
        let kw = self.chat_template_kwargs.clone().unwrap_or_default();
        let bool_kw = |k: &str| -> Result<Option<bool>, String> {
            match kw.get(k) {
                None | Some(JsonValue::Null) => Ok(None),
                Some(JsonValue::Bool(b)) => Ok(Some(*b)),
                Some(other) => Err(format!("chat_template_kwargs.{k} must be a boolean, got {other}")),
            }
        };
        let enable_thinking = bool_kw("enable_thinking")?.or(self.enable_thinking);
        let mut effort = match kw.get("reasoning_effort") {
            Some(v) => map_effort(v)?,
            None => None,
        };
        if effort.is_none() {
            effort = self.reasoning_effort.as_ref().map(map_effort).transpose()?.flatten();
        }
        if effort.is_none() && enable_thinking.is_none() {
            effort = default_effort.map(str::to_string);
        }
        Ok(ChatOptions {
            add_generation_prompt: true,
            enable_thinking,
            reasoning_effort: effort,
            preserve_thinking: bool_kw("preserve_thinking")?,
        })
    }

    fn stops(&self) -> Result<Vec<String>, String> {
        let stops = match &self.stop {
            None | Some(JsonValue::Null) => Vec::new(),
            Some(JsonValue::String(s)) => vec![s.clone()],
            Some(JsonValue::Array(a)) => a
                .iter()
                .map(|v| v.as_str().map(str::to_string).ok_or_else(|| "stop must be a string or a list of strings".to_string()))
                .collect::<Result<_, _>>()?,
            Some(_) => return Err("stop must be a string or a list of strings".into()),
        };
        Ok(stops.into_iter().filter(|s| !s.is_empty()).collect())
    }
}

#[allow(clippy::result_large_err)]
fn prepare(st: &QwenState, req: &QwenRequest) -> Result<Prepared, Response> {
    let t0 = Instant::now();
    if req.n.is_some_and(|n| n != 1) {
        return Err(bad("only n=1 is supported"));
    }
    if req.messages.is_empty() {
        return Err(bad("messages must not be empty"));
    }
    let image_part = |ty: &str| matches!(ty, "image_url" | "input_image" | "image");
    for m in &req.messages {
        if let Some(JsonValue::Array(parts)) = m.get("content") {
            for p in parts {
                let ty = p.get("type").and_then(JsonValue::as_str).unwrap_or("text");
                if !p.is_string() && !matches!(ty, "text" | "input_text") && !(st.vision_tokens > 0 && image_part(ty)) {
                    let why = if image_part(ty) { "start grout-server with --image for image input" } else { "text and images only" };
                    return Err(bad(format!("content part type `{ty}` is not supported ({why})")));
                }
            }
        }
    }
    // Images: bytes from data URLs, grids from the headers (decoded on the
    // engine thread only if the prefix cache does not hold them).
    let images: Vec<(crate::qwen4::vision::ImageGrid, Arc<Vec<u8>>)> = if st.vision_tokens > 0 {
        let max_px = crate::qwen4::vision::max_pixels_for(st.vision_tokens);
        crate::server::image::collect_images(&req.messages)
            .map_err(|e| bad(e.0))?
            .into_iter()
            .map(|b| {
                let g = crate::qwen4::vision::probe_image(&b, max_px).map_err(|e| bad(format!("image could not be read: {e:#}")))?;
                Ok((g, Arc::new(b)))
            })
            .collect::<Result<_, Response>>()?
    } else {
        Vec::new()
    };
    let opts = req.chat_options(st.default_effort.as_deref()).map_err(bad)?;
    let tools_off = matches!(&req.tool_choice, Some(JsonValue::String(s)) if s == "none");
    let tools = req.tools.as_deref().filter(|t| !t.is_empty() && !tools_off);
    let (segs, effort) = qwen_chat::encode(&req.messages, tools, &opts).map_err(|e| bad(e.0))?;
    let ids = st
        .chat
        .encode_segments(&segs)
        .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, &format!("tokenization failed: {e:#}"), None))?;
    let grids: Vec<_> = images.iter().map(|(g, _)| *g).collect();
    let ids = crate::qwen4::engine::expand_image_pads(&ids, &grids).map_err(|e| bad(format!("{e:#}")))?;
    let bytes = segs.iter().map(|s| s.text.len()).sum();
    if st.verbose {
        let text: String = segs.iter().map(|s| s.text.as_str()).collect();
        eprintln!("grout-server: prompt ({} tokens): {text:?}", ids.len());
    }
    if ids.len() >= st.max_seq {
        // Phrased so clients that auto-compact on overflow recognize it.
        let msg = format!("Input length ({}) exceeds model's maximum context length ({}).", ids.len(), st.max_seq);
        return Err(error(StatusCode::BAD_REQUEST, &msg, Some("context_length_exceeded")));
    }
    let room = st.max_seq - ids.len();
    let max_new_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(room).clamp(1, room);
    let thinking = effort != "off";
    let d = if thinking { st.defaults.thinking } else { st.defaults.plain };
    let temperature = req.temperature.unwrap_or(d.temperature);
    let sampling = (temperature > 0.0).then(|| SamplingParams {
        temperature,
        top_k: match req.top_k {
            Some(k) if k <= 0 => 0,
            Some(k) => k as usize,
            None => d.top_k,
        },
        top_p: req.top_p.unwrap_or(d.top_p).clamp(0.0, 1.0),
        min_p: req.min_p.unwrap_or(d.min_p).clamp(0.0, 1.0),
        seed: req.seed,
    });
    let presence_penalty = req.presence_penalty.unwrap_or(d.presence_penalty).clamp(-2.0, 2.0);
    Ok(Prepared {
        ids,
        images,
        max_new_tokens,
        sampling,
        presence_penalty,
        in_reasoning: thinking,
        schemas: Arc::new(tools.map(ToolSchemas::from_tools).unwrap_or_default()),
        stops: req.stops().map_err(bad)?,
        host: (t0.elapsed().as_secs_f64(), bytes),
        settings: match sampling {
            Some(s) => format!(
                "effort {effort}, T {} top_k {} top_p {} min_p {} presence {presence_penalty}",
                s.temperature, s.top_k, s.top_p, s.min_p
            ),
            None => format!("effort {effort}, greedy, presence {presence_penalty}"),
        },
    })
}

pub fn router(state: Arc<QwenState>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/chat/completions", post(chat_completions))
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/health", get(|| async { "ok" }))
        .with_state(state)
}

async fn models(State(st): State<Arc<QwenState>>) -> Json<JsonValue> {
    Json(json!({
        "object": "list",
        "data": [{"id": st.model_id, "object": "model", "created": 0, "owned_by": "grout", "max_model_len": st.max_seq}]
    }))
}

async fn chat_completions(State(st): State<Arc<QwenState>>, body: axum::body::Bytes) -> Response {
    let st2 = st.clone();
    // Encoding a long conversation takes milliseconds: off the async runtime.
    let prepared = tokio::task::spawn_blocking(move || {
        let req: QwenRequest =
            serde_json::from_slice(&body).map_err(|e| bad(format!("invalid request body: {e}")))?;
        let p = prepare(&st2, &req)?;
        Ok::<_, Response>((p, req.stream, req.stream_options.is_some_and(|o| o.include_usage)))
    })
    .await;
    let (p, stream, include_usage) = match prepared {
        Ok(Ok(v)) => v,
        Ok(Err(resp)) => return resp,
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, &format!("{e}"), None),
    };
    let (ev_tx, ev_rx) = mpsc::unbounded_channel();
    let parser = QwenParser::new(st.tokenizer.clone(), st.special.clone(), p.schemas.clone(), p.in_reasoning);
    let generation = Generation {
        st: st.clone(),
        events: ev_rx,
        parser,
        stop: StopMatcher::new(p.stops),
        max_new_tokens: p.max_new_tokens,
        prompt_tokens: p.ids.len(),
        n_tokens: 0,
        last: None,
        raw: Vec::new(),
        host: p.host,
        settings: p.settings,
        parse_secs: 0.0,
    };
    let job = QwenJob {
        ids: p.ids,
        max_new_tokens: p.max_new_tokens,
        sampling: p.sampling,
        presence_penalty: p.presence_penalty,
        events: ev_tx,
        queued: Instant::now(),
        images: p.images,
    };
    if st.jobs.lock().unwrap().send(job).is_err() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "engine thread is not running", None);
    }
    let id = format!("chatcmpl-{:016x}", rand::random::<u64>());
    if stream { stream_response(generation, id, include_usage) } else { full_response(generation, id).await }
}

/// Holds back content that may be the start of a stop string.
pub(crate) struct StopMatcher {
    stops: Vec<String>,
    held: String,
}

impl StopMatcher {
    pub(crate) fn new(stops: Vec<String>) -> Self {
        Self { stops, held: String::new() }
    }

    /// Text safe to emit, and whether a stop string matched (the text
    /// before it is returned; the rest is dropped).
    pub(crate) fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }
        self.held.push_str(text);
        if let Some(i) = self.stops.iter().filter_map(|s| self.held.find(s.as_str())).min() {
            let out = self.held[..i].to_string();
            self.held.clear();
            return (out, true);
        }
        // Keep the longest tail that is a proper prefix of a stop string.
        let keep = self
            .stops
            .iter()
            .flat_map(|s| (1..s.len()).filter(|&k| s.is_char_boundary(k) && self.held.ends_with(&s[..k])))
            .max()
            .unwrap_or(0);
        let cut = self.held.len() - keep;
        let out = self.held[..cut].to_string();
        self.held.drain(..cut);
        (out, false)
    }

    pub(crate) fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// A queued job's event stream, turned into OpenAI deltas.
struct Generation {
    st: Arc<QwenState>,
    events: mpsc::UnboundedReceiver<Event>,
    parser: QwenParser,
    stop: StopMatcher,
    max_new_tokens: usize,
    prompt_tokens: usize,
    n_tokens: usize,
    last: Option<u32>,
    /// Generated ids, kept for `--verbose` logging.
    raw: Vec<u32>,
    host: (f64, usize),
    settings: String,
    parse_secs: f64,
}

enum Step {
    Deltas(Vec<Delta>),
    Finished { tail: Vec<Delta>, finish_reason: &'static str, usage: Usage },
    Failed(String),
}

impl Generation {
    /// Content through the stop matcher; `true` when a stop string matched.
    fn filter(&mut self, ds: Vec<Delta>) -> (Vec<Delta>, bool) {
        let mut out = Vec::with_capacity(ds.len());
        for d in ds {
            match d {
                Delta::Content(s) => {
                    let (s, hit) = self.stop.push(&s);
                    if !s.is_empty() {
                        out.push(Delta::Content(s));
                    }
                    if hit {
                        return (out, true);
                    }
                }
                other => {
                    let held = self.stop.flush();
                    if !held.is_empty() {
                        out.push(Delta::Content(held));
                    }
                    out.push(other);
                }
            }
        }
        (out, false)
    }

    fn finish(&mut self, stats: Option<Stats>, stopped_by_string: bool) -> Step {
        // After a stop string, the rest of the reply is dropped.
        let mut tail = Vec::new();
        if !stopped_by_string {
            let ds = self.parser.finish();
            tail = self.filter(ds).0;
            let held = self.stop.flush();
            if !held.is_empty() {
                tail.push(Delta::Content(held));
            }
        }
        let stopped = stopped_by_string || self.last.is_some_and(|t| self.st.special.is_stop(t));
        let finish_reason = if self.parser.tool_calls() > 0 && !stopped_by_string {
            "tool_calls"
        } else if !stopped && self.n_tokens >= self.max_new_tokens {
            "length"
        } else {
            "stop"
        };
        let usage = match stats {
            Some(s) => {
                log_request(&s, finish_reason, self.host, self.parse_secs, &self.settings);
                Usage { prompt_tokens: s.prompt_tokens, completion_tokens: s.completion_tokens, cached_tokens: s.cached_tokens }
            }
            None => Usage { prompt_tokens: self.prompt_tokens, completion_tokens: self.n_tokens, cached_tokens: 0 },
        };
        if self.st.verbose {
            let text = self.st.tokenizer.decode_ids(&self.raw, false).unwrap_or_default();
            eprintln!("grout-server: raw output: {text:?}");
        }
        Step::Finished { tail, finish_reason, usage }
    }

    /// `None` when the worker went away.
    async fn next(&mut self) -> Option<Step> {
        match self.events.recv().await? {
            Event::Token(t) => {
                self.last = Some(t);
                self.n_tokens += 1;
                if self.st.verbose {
                    self.raw.push(t);
                }
                let t0 = Instant::now();
                let ds = self.parser.push(t);
                let (ds, hit) = self.filter(ds);
                self.parse_secs += t0.elapsed().as_secs_f64();
                if hit {
                    // Closing the channel stops the engine at its next token.
                    self.events.close();
                    let Step::Finished { mut tail, finish_reason, usage } = self.finish(None, true) else { unreachable!() };
                    let mut all = ds;
                    all.append(&mut tail);
                    eprintln!("grout-server: stop string matched after {} tokens", self.n_tokens);
                    return Some(Step::Finished { tail: all, finish_reason, usage });
                }
                Some(Step::Deltas(ds))
            }
            Event::Done(stats) => Some(self.finish(Some(stats), false)),
            Event::Error(e) => Some(Step::Failed(e)),
        }
    }
}

pub(crate) fn delta_json(d: Delta) -> JsonValue {
    match d {
        Delta::Reasoning(s) => json!({"reasoning_content": s}),
        Delta::Content(s) => json!({"content": s}),
        Delta::ToolCallStart { index, id, name } => json!({"tool_calls": [{
            "index": index, "id": id, "type": "function", "function": {"name": name, "arguments": ""},
        }]}),
        Delta::ToolCallArgs { index, args } => json!({"tool_calls": [{"index": index, "function": {"arguments": args}}]}),
    }
}

fn stream_response(mut g: Generation, id: String, include_usage: bool) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<Result<SseEvent, Infallible>>();
    let model = g.st.model_id.clone();
    let created = now_secs();
    tokio::spawn(async move {
        let chunk = |delta: JsonValue, finish: Option<&str>| {
            json!({
                "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            })
        };
        // A failed send means the client disconnected; returning drops the
        // event receiver, which stops the engine at its next token.
        let send = |v: JsonValue| tx.send(Ok(SseEvent::default().data(v.to_string()))).is_ok();
        if !send(chunk(json!({"role": "assistant", "content": ""}), None)) {
            return;
        }
        while let Some(step) = g.next().await {
            match step {
                Step::Deltas(ds) => {
                    for d in ds {
                        if !send(chunk(delta_json(d), None)) {
                            return;
                        }
                    }
                }
                Step::Finished { tail, finish_reason, usage } => {
                    for d in tail {
                        send(chunk(delta_json(d), None));
                    }
                    send(chunk(json!({}), Some(finish_reason)));
                    if include_usage {
                        send(json!({
                            "id": id, "object": "chat.completion.chunk", "created": created,
                            "model": model, "choices": [], "usage": usage.to_json(),
                        }));
                    }
                    break;
                }
                Step::Failed(e) => {
                    send(error_body(&e, "server_error", None));
                    break;
                }
            }
        }
        let _ = tx.send(Ok(SseEvent::default().data("[DONE]")));
    });
    Sse::new(UnboundedReceiverStream::new(rx)).keep_alive(KeepAlive::default()).into_response()
}

async fn full_response(mut g: Generation, id: String) -> Response {
    let mut reply = Reply::default();
    while let Some(step) = g.next().await {
        match step {
            Step::Deltas(ds) => ds.into_iter().for_each(|d| reply.add(d)),
            Step::Finished { tail, finish_reason, usage } => {
                tail.into_iter().for_each(|d| reply.add(d));
                return Json(json!({
                    "id": id, "object": "chat.completion", "created": now_secs(), "model": g.st.model_id,
                    "choices": [{"index": 0, "message": reply_message(&reply), "finish_reason": finish_reason}],
                    "usage": usage.to_json(),
                }))
                .into_response();
            }
            Step::Failed(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, &e, None),
        }
    }
    error(StatusCode::INTERNAL_SERVER_ERROR, "engine thread stopped", None)
}

fn log_request(stats: &Stats, finish_reason: &str, host: (f64, usize), parse_secs: f64, settings: &str) {
    let prefilled = stats.prompt_tokens - stats.cached_tokens;
    let pp = prefilled as f64 / stats.prompt_elapsed.as_secs_f64().max(1e-9);
    let tg = stats.completion_tokens.saturating_sub(1) as f64 / stats.decode_elapsed.as_secs_f64().max(1e-9);
    eprintln!(
        "grout-server: prompt {} tok ({} cached, {prefilled} prefilled at {pp:.0} t/s in {:.2}s), \
         {} generated at {tg:.1} t/s, finish={finish_reason}",
        stats.prompt_tokens,
        stats.cached_tokens,
        stats.prompt_elapsed.as_secs_f64(),
        stats.completion_tokens
    );
    eprintln!(
        "grout-server: host: render+encode {:.1} ms ({} KB prompt), queue {:.1} ms, output parse {:.1} ms; {settings}",
        host.0 * 1e3,
        host.1 / 1000,
        stats.queue_elapsed.as_secs_f64() * 1e3,
        parse_secs * 1e3
    );
}

pub struct QwenServeConfig {
    pub model_dir: PathBuf,
    pub addr: String,
    pub model_name: String,
    pub max_seq: usize,
    pub prefill_chunk: usize,
    /// QSA K/V and indexer-key formats.
    pub qsa_fmt: crate::qwen4::qsa::QsaFormat,
    pub prefix_cache: bool,
    pub prefill_warmup: bool,
    pub verbose: bool,
    /// Any name `map_effort` accepts.
    pub default_effort: Option<String>,
    pub overrides: SamplingOverrides,
    /// MTP speculative decoding (`--mtp` / `--no-mtp`, default auto).
    pub mtp: crate::qwen4::engine::MtpMode,
    /// Image input (`--image`): largest image in LM tokens, 0 = text only.
    pub vision_tokens: usize,
}

/// Loads the model, warms it up and serves until Ctrl-C.
pub async fn serve(cfg: QwenServeConfig) -> Result<()> {
    let qcfg = Qwen4Config::from_model_dir(&cfg.model_dir)?;
    let defaults = QwenDefaults::new(&qcfg, &cfg.overrides);
    let default_effort = match &cfg.default_effort {
        Some(e) => map_effort(&JsonValue::String(e.clone())).map_err(|e| anyhow!(e))?,
        None => None,
    };
    // The engine thread starts first: CUDA init and the weight stream are
    // the critical path. The HTTP side shares the engine's tokenizer (one
    // parse of the 13 MB JSON instead of three) and derives the chat data
    // tokenizer from it while the warmup runs.
    let pending = qwen_worker::spawn(QwenWorkerConfig {
        model_dir: cfg.model_dir.clone(),
        max_seq: cfg.max_seq,
        prefill_chunk: cfg.prefill_chunk,
        qsa_fmt: cfg.qsa_fmt,
        prefix_cache: cfg.prefix_cache,
        prefill_warmup: cfg.prefill_warmup,
        mtp: cfg.mtp,
        vision_tokens: cfg.vision_tokens,
    })?;
    eprintln!(
        "grout-server: Qwen4 sampling defaults: thinking {:?}; non-thinking {:?}; default effort {}",
        defaults.thinking,
        defaults.plain,
        default_effort.as_deref().unwrap_or("high (template)")
    );
    let tokenizer = pending.tokenizer()?;
    let special = QwenSpecial::from_tokenizer(&tokenizer)?;
    let chat = QwenTokenizer::from_tokenizer(&tokenizer)?;
    let (jobs, max_seq) = pending.ready()?;
    let state = Arc::new(QwenState {
        jobs: Mutex::new(jobs),
        tokenizer,
        chat,
        special,
        model_id: cfg.model_name.clone(),
        max_seq,
        defaults,
        default_effort,
        verbose: cfg.verbose,
        vision_tokens: cfg.vision_tokens,
    });
    let listener =
        tokio::net::TcpListener::bind(&cfg.addr).await.with_context(|| format!("failed to bind {}", cfg.addr))?;
    eprintln!("grout-server: serving {} on http://{}/v1", cfg.model_name, cfg.addr);
    axum::serve(listener, router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_matcher_holds_partial_matches() {
        let mut m = StopMatcher::new(vec!["STOP".into(), "\n\n".into()]);
        assert_eq!(m.push("abc S"), ("abc ".into(), false));
        assert_eq!(m.push("TO"), (String::new(), false));
        assert_eq!(m.push("Px"), (String::new(), true));
        let mut m = StopMatcher::new(vec!["STOP".into()]);
        assert_eq!(m.push("ST"), (String::new(), false));
        assert_eq!(m.push("AY"), ("STAY".into(), false));
        assert_eq!(m.push("é\n"), ("é\n".into(), false));
        let mut m = StopMatcher::new(vec![]);
        assert_eq!(m.push("x"), ("x".into(), false));
    }

    #[test]
    fn request_options() {
        let req: QwenRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "medium"
        }))
        .unwrap();
        assert_eq!(req.chat_options(None).unwrap().reasoning_effort.as_deref(), Some("high"));
        // enable_thinking=false without an effort: the server default doesn't apply.
        let req: QwenRequest = serde_json::from_value(json!({
            "messages": [], "enable_thinking": false
        }))
        .unwrap();
        let o = req.chat_options(Some("low")).unwrap();
        assert_eq!((o.enable_thinking, o.reasoning_effort.as_deref()), (Some(false), None));
        assert_eq!(qwen_chat::effective_effort(o.enable_thinking, o.reasoning_effort.as_deref()), Ok("off"));
        // kwargs win over top-level fields.
        let req: QwenRequest = serde_json::from_value(json!({
            "messages": [], "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": "none", "preserve_thinking": false}
        }))
        .unwrap();
        let o = req.chat_options(None).unwrap();
        assert_eq!((o.reasoning_effort.as_deref(), o.preserve_thinking), (Some("off"), Some(false)));
        assert!(map_effort(&json!("huge")).is_err());
        let req: QwenRequest = serde_json::from_value(json!({"messages": [], "stop": ["a", ""]})).unwrap();
        assert_eq!(req.stops().unwrap(), vec!["a".to_string()]);
    }
}
