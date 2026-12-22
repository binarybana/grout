//! OpenAI chat-completions server for Muse-Glimmer-1.5 (`model_type`
//! `muse_glimmer`): request handling, sampling defaults, SSE. A separate
//! path like Qwen4's (`qwen_http`), sharing its wire helpers.
//!
//! Request fields (others are ignored):
//! - `messages`, `tools` (functions, and `namespace` tools with
//!   `defer_loading`, see the chat template).
//! - `tool_choice`: `auto` (default); `none` leaves the tools out of the
//!   prompt; naming a function (or `required` with exactly one function)
//!   starts the reply inside a call of it, which skips reasoning. `required`
//!   with several functions is refused: it can't be enforced.
//! - `parallel_tool_calls: false` ends the reply after its first call.
//! - `reasoning_effort`: `low`, `medium`, `high`, `xhigh` (the template's
//!   default). `max` is `xhigh`. The model has no mode without reasoning:
//!   `minimal`, `none` and `off` are `low`. Also in `chat_template_kwargs`,
//!   with `current_date`, `cutoff_date`, `deferred_render_mode`.
//! - `temperature`, `top_p`, `top_k`, `min_p`, `seed`: defaults from
//!   `generation_config.json` (1.0, 0.95, 64), overridden by server flags,
//!   then by the request. Temperature 0 is greedy. Presence and frequency
//!   penalties are refused unless 0.
//! - `stop`: up to any number of strings; matched in the answer only, not in
//!   reasoning or tool calls.
//! - `max_completion_tokens` / `max_tokens`: reasoning included.
//! - `response_format`: **not enforced.** A `json_schema` is put into the
//!   system prompt as an instruction (`json_object` as the schema
//!   `{"type": "object"}`); nothing constrains or validates the output.
//!   Such replies carry an `x-grout-warning` header and a `warnings` list
//!   (in the body, or in the last chunk of a stream) that say so.
//!
//! Reply: reasoning in `reasoning_content`, text addressed to the user in
//! `content` (commentary before tool calls included), calls in `tool_calls`.
//! A call whose `arguments` are not valid JSON was cut off or malformed (see
//! `glimmer_parse`); `finish_reason` is `length` if `max_tokens` or the end
//! of the context did it.
//!
//! **Reasoning is long at the default effort.** At `xhigh` even a simple
//! question can take 1500+ reasoning tokens, and `max_tokens` counts them: a
//! reply that ends inside its reasoning has no `content`, `finish_reason`
//! `length` and the reasoning so far. Ask for less with `reasoning_effort`
//! (`low`, `medium`) in the request, or for every request with the server's
//! `--reasoning-effort`.
//! `usage` counts reasoning tokens and prompt tokens served from the cache.

use crate::inkling::engine::SamplingParams;
use crate::server::api::{StreamOptions, error_body, now_secs};
use crate::server::glimmer_chat::{self, ChatOptions, GlimmerChat, normalize_messages, template_kwargs};
use crate::server::glimmer_parse::{GlimmerParser, GlimmerSpecial, Out, SEPARATOR, ToolSchemas};
use crate::server::glimmer_worker::{self, GlimmerBackend, GlimmerJob, PromptImage, Queued, WorkerOptions};
use crate::server::parse::Delta;
use crate::server::qwen_http::{StopMatcher, delta_json};
use crate::server::qwen_parse::{Reply, reply_message};
use crate::server::worker::{Event, Stats};
use crate::tok::{Tokenizer, TokenizerExt};
use anyhow::{Context, Result, anyhow};
use axum::extract::State;
use axum::http::{HeaderName, HeaderValue, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Map, Value as JsonValue, json};
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{Semaphore, mpsc, watch};
use tokio_stream::wrappers::UnboundedReceiverStream;

/// Sampling when a request sets nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlimmerSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
}

/// Command-line overrides of the checkpoint's defaults.
#[derive(Debug, Clone, Copy, Default)]
pub struct SamplingOverrides {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
}

impl GlimmerSampling {
    /// `generation_config.json` (missing fields as transformers: no
    /// truncation, temperature 1; `do_sample: false` is greedy).
    pub fn from_model_dir(dir: &Path, o: &SamplingOverrides) -> Result<Self> {
        let path = dir.join("generation_config.json");
        let g: JsonValue = match std::fs::read_to_string(&path) {
            Ok(t) => serde_json::from_str(&t).with_context(|| format!("failed to parse {}", path.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => json!({"do_sample": true}),
            Err(e) => return Err(e).with_context(|| format!("failed to read {}", path.display())),
        };
        let f = |k: &str| g.get(k).and_then(JsonValue::as_f64).map(|x| x as f32);
        let greedy = g.get("do_sample").and_then(JsonValue::as_bool) == Some(false);
        Ok(Self {
            temperature: o.temperature.unwrap_or(if greedy { 0.0 } else { f("temperature").unwrap_or(1.0) }),
            top_p: o.top_p.or(f("top_p")).unwrap_or(1.0),
            top_k: o.top_k.or(g.get("top_k").and_then(JsonValue::as_u64).map(|k| k as usize)).unwrap_or(0),
            min_p: o.min_p.or(f("min_p")).unwrap_or(0.0),
        })
    }
}

/// Images of one request, earlier turns included, and their encoded size.
pub const MAX_IMAGES: usize = 100;
pub const MAX_IMAGE_BYTES: usize = 64 << 20;
/// Those as base64, and as much text again as any context holds.
const MAX_BODY: usize = 128 << 20;

/// Requests at once, the running one included. Each may hold [`MAX_IMAGE_BYTES`] while it waits; more are told to come
/// back (503).
pub const MAX_JOBS: usize = 17;
/// After Ctrl-C: how long open connections get to take their last words, and the engine to stop.
const STOP_GRACE: Duration = Duration::from_secs(5);

/// Image tokens of an encoded image (from its header), for `--image`.
pub type ImageProbe = Arc<dyn Fn(&[u8]) -> Result<usize> + Send + Sync>;

pub struct GlimmerState {
    pub jobs: Mutex<std::sync::mpsc::Sender<Queued>>,
    /// [`MAX_JOBS`] permits.
    pub slots: Arc<Semaphore>,
    /// True once the server is stopping: ends every reply.
    pub down: watch::Sender<bool>,
    pub tokenizer: Arc<Tokenizer>,
    pub chat: GlimmerChat,
    pub special: GlimmerSpecial,
    pub model_id: String,
    pub max_seq: usize,
    pub defaults: GlimmerSampling,
    /// Effort when a request sets none (a template value).
    pub default_effort: Option<String>,
    pub verbose: bool,
    /// Image input; `None` is text only.
    pub image_probe: Option<ImageProbe>,
}

#[derive(Debug, Deserialize)]
pub struct GlimmerRequest {
    pub messages: Vec<JsonValue>,
    #[serde(default)]
    pub tools: Option<Vec<JsonValue>>,
    #[serde(default)]
    pub tool_choice: Option<JsonValue>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub response_format: Option<JsonValue>,
    #[serde(default)]
    pub stream: Option<bool>,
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
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    /// A string or a list of strings.
    #[serde(default)]
    pub stop: Option<JsonValue>,
    #[serde(default)]
    pub reasoning_effort: Option<JsonValue>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Map<String, JsonValue>>,
    #[serde(default)]
    pub logprobs: Option<bool>,
    #[serde(default)]
    pub n: Option<usize>,
}

/// Effort names of OpenAI clients → the template's.
pub fn map_effort(v: &JsonValue) -> Result<Option<String>, String> {
    let s = match v {
        JsonValue::Null => return Ok(None),
        JsonValue::String(s) => s.trim().to_ascii_lowercase(),
        other => return Err(format!("reasoning_effort must be a string, got {other}")),
    };
    let e = match s.as_str() {
        "off" | "none" | "minimal" | "low" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" | "max" => "xhigh",
        _ => return Err(format!("unsupported reasoning_effort `{s}` (low, medium, high, xhigh; or none, minimal, max)")),
    };
    Ok(Some(e.to_string()))
}

pub const SCHEMA_WARNING: &str =
    "response_format is not enforced: the JSON schema was added to the prompt as an instruction; validate the output";

/// The schema to put in the prompt for a `response_format`.
fn response_schema(rf: Option<&JsonValue>) -> Result<Option<JsonValue>, String> {
    let Some(rf) = rf.filter(|r| !r.is_null()) else { return Ok(None) };
    match rf.get("type").and_then(JsonValue::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"type": "object"}))),
        Some("json_schema") => match rf.get("json_schema").and_then(|s| s.get("schema")) {
            Some(s) if s.is_object() => Ok(Some(s.clone())),
            _ => Err("response_format.json_schema.schema must be an object".into()),
        },
        _ => Err(format!("unsupported response_format {rf} (text, json_object, json_schema)")),
    }
}

#[derive(Debug, PartialEq)]
enum ToolChoice {
    Auto,
    None,
    Function(String),
}

fn tool_choice(v: Option<&JsonValue>, tools: &[JsonValue]) -> Result<ToolChoice, String> {
    let names: Vec<String> = glimmer_chat::functions(tools).into_iter().map(|(n, _)| n).collect();
    match v {
        None | Some(JsonValue::Null) => Ok(ToolChoice::Auto),
        Some(JsonValue::String(s)) => match s.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => match names.as_slice() {
                [one] => Ok(ToolChoice::Function(one.clone())),
                [] => Err("tool_choice `required` needs tools".into()),
                _ => Err("tool_choice `required` cannot be enforced with several functions; use `auto` or name one".into()),
            },
            _ => Err(format!("unsupported tool_choice `{s}`")),
        },
        Some(o) => {
            let name = o.get("function").unwrap_or(o).get("name").and_then(JsonValue::as_str);
            match name {
                Some(n) if o.get("type").and_then(JsonValue::as_str) == Some("function") => {
                    if names.iter().any(|x| x == n) {
                        Ok(ToolChoice::Function(n.to_string()))
                    } else {
                        Err(format!("tool_choice names `{n}`, which is not in tools"))
                    }
                }
                _ => Err(format!("unsupported tool_choice {o}")),
            }
        }
    }
}

fn bad(msg: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, &msg.into(), None)
}

fn error(status: StatusCode, msg: &str, code: Option<&str>) -> Response {
    (status, Json(error_body(msg, error_type(status), code))).into_response()
}

fn error_type(status: StatusCode) -> &'static str {
    if status.is_client_error() { "invalid_request_error" } else { "server_error" }
}

/// A validated request, ready to queue.
struct Prepared {
    ids: Vec<u32>,
    forced: Vec<u32>,
    images: Vec<PromptImage>,
    max_new_tokens: usize,
    sampling: Option<SamplingParams>,
    schemas: Arc<ToolSchemas>,
    max_calls: usize,
    stops: Vec<String>,
    warnings: Vec<&'static str>,
    /// (render + encode seconds, prompt bytes).
    host: (f64, usize),
    /// Effort and sampling, for the log.
    settings: String,
}

impl GlimmerRequest {
    fn effort(&self) -> Result<Option<String>, String> {
        let kw = self.chat_template_kwargs.as_ref().and_then(|k| k.get("reasoning_effort"));
        match kw.map(map_effort).transpose()?.flatten() {
            Some(e) => Ok(Some(e)),
            None => Ok(self.reasoning_effort.as_ref().map(map_effort).transpose()?.flatten()),
        }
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

    fn sampling(&self, d: &GlimmerSampling) -> Result<Option<SamplingParams>, String> {
        for (k, v) in [("presence_penalty", self.presence_penalty), ("frequency_penalty", self.frequency_penalty)] {
            if v.is_some_and(|v| v != 0.0) {
                return Err(format!("{k} is not supported"));
            }
        }
        let temperature = self.temperature.unwrap_or(d.temperature);
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(format!("temperature must be at least 0, got {temperature}"));
        }
        Ok((temperature > 0.0).then(|| SamplingParams {
            temperature,
            top_k: self.top_k.map_or(d.top_k, |k| k.max(0) as usize),
            top_p: self.top_p.unwrap_or(d.top_p).clamp(0.0, 1.0),
            min_p: self.min_p.unwrap_or(d.min_p).clamp(0.0, 1.0),
            seed: self.seed,
        }))
    }
}

#[allow(clippy::result_large_err)]
fn prepare(st: &GlimmerState, req: &GlimmerRequest) -> Result<Prepared, Response> {
    let t0 = Instant::now();
    if req.n.is_some_and(|n| n != 1) {
        return Err(bad("only n=1 is supported"));
    }
    if req.logprobs == Some(true) {
        return Err(bad("logprobs are not supported"));
    }
    let sampling = req.sampling(&st.defaults).map_err(bad)?;
    let stops = req.stops().map_err(bad)?;
    let schema = response_schema(req.response_format.as_ref()).map_err(bad)?;
    let tools = req.tools.as_deref().unwrap_or(&[]);
    glimmer_chat::check_tools(tools).map_err(|e| bad(e.0))?;
    let choice = tool_choice(req.tool_choice.as_ref(), tools).map_err(bad)?;
    let tools = if choice == ToolChoice::None { &[] } else { tools };

    let mut messages = normalize_messages(&req.messages, st.image_probe.is_some()).map_err(|e| bad(e.0))?;
    // Reordered tool results take their images along.
    let image_order = glimmer_chat::take_image_order(&mut messages);
    let kwargs = template_kwargs(&req.chat_template_kwargs.clone().unwrap_or_default()).map_err(|e| bad(e.0))?;
    let effort = req.effort().map_err(bad)?.or_else(|| st.default_effort.clone());
    let opts =
        ChatOptions { add_generation_prompt: true, reasoning_effort: effort.clone(), response_schema: schema, kwargs };
    let text = st.chat.render(messages, (!tools.is_empty()).then_some(tools), &opts).map_err(|e| bad(format!("{e:#}")))?;
    let internal = |e: anyhow::Error| error(StatusCode::INTERNAL_SERVER_ERROR, &format!("tokenization failed: {e:#}"), None);
    let mut ids = st.chat.encode(&text).map_err(internal)?;
    let mut images = Vec::new();
    if let Some(probe) = &st.image_probe {
        let files = crate::server::image::collect_images(&req.messages).map_err(|e| bad(e.0))?;
        let total: usize = files.iter().map(Vec::len).sum();
        if files.len() > MAX_IMAGES || total > MAX_IMAGE_BYTES {
            let (n, mib) = (files.len(), total as f64 / (1 << 20) as f64);
            return Err(bad(format!("{n} images of {mib:.1} MiB; a request may have {MAX_IMAGES} of {} MiB together", MAX_IMAGE_BYTES >> 20)));
        }
        let mut files: Vec<Option<Vec<u8>>> = files.into_iter().map(Some).collect();
        let files: Vec<Vec<u8>> = image_order.iter().filter_map(|&i| files.get_mut(i)?.take()).collect();
        let tokens: Vec<usize> =
            files.iter().map(|b| probe(b)).collect::<Result<_>>().map_err(|e| bad(format!("image could not be read: {e:#}")))?;
        let (expanded, starts) = st.chat.expand_images(&ids, &tokens).map_err(|e| bad(e.0))?;
        ids = expanded;
        images = files
            .into_iter()
            .zip(starts.into_iter().zip(tokens))
            .map(|(b, (start, tokens))| PromptImage { start, tokens, bytes: Arc::new(b) })
            .collect();
    }
    let forced = match &choice {
        ToolChoice::Function(n) => st.chat.encode(&GlimmerChat::forced_call(n)).map_err(internal)?,
        _ => Vec::new(),
    };
    if st.verbose {
        eprintln!("grout-server: prompt ({} tokens): {text:?}", ids.len());
    }
    let len = ids.len() + forced.len();
    if len >= st.max_seq {
        // Phrased so clients that auto-compact on overflow recognize it.
        let msg = format!("Input length ({len}) exceeds model's maximum context length ({}).", st.max_seq);
        return Err(error(StatusCode::BAD_REQUEST, &msg, Some("context_length_exceeded")));
    }
    let room = st.max_seq - len;
    let one_call = req.parallel_tool_calls == Some(false) || matches!(choice, ToolChoice::Function(_));
    Ok(Prepared {
        ids,
        forced,
        images,
        max_new_tokens: req.max_completion_tokens.or(req.max_tokens).unwrap_or(room).clamp(1, room),
        sampling,
        schemas: Arc::new(ToolSchemas::from_tools(tools)),
        max_calls: if one_call { 1 } else { usize::MAX },
        stops,
        warnings: opts.response_schema.iter().map(|_| SCHEMA_WARNING).collect(),
        host: (t0.elapsed().as_secs_f64(), text.len()),
        settings: match sampling {
            Some(s) => format!(
                "effort {}, T {} top_k {} top_p {} min_p {}",
                effort.as_deref().unwrap_or("xhigh"),
                s.temperature,
                s.top_k,
                s.top_p,
                s.min_p
            ),
            None => format!("effort {}, greedy", effort.as_deref().unwrap_or("xhigh")),
        },
    })
}

pub fn router(state: Arc<GlimmerState>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/chat/completions", post(chat_completions))
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/health", get(|| async { "ok" }))
        // Long conversations with images pass axum's 2 MB default.
        .layer(axum::extract::DefaultBodyLimit::max(MAX_BODY))
        .with_state(state)
}

async fn models(State(st): State<Arc<GlimmerState>>) -> Json<JsonValue> {
    Json(json!({
        "object": "list",
        "data": [{"id": st.model_id, "object": "model", "created": 0, "owned_by": "grout", "max_model_len": st.max_seq}]
    }))
}

async fn chat_completions(State(st): State<Arc<GlimmerState>>, body: axum::body::Bytes) -> Response {
    let Ok(slot) = st.slots.clone().try_acquire_owned() else {
        return error(StatusCode::SERVICE_UNAVAILABLE, &format!("{} requests are waiting already; try again later", MAX_JOBS - 1), None);
    };
    let st2 = st.clone();
    // Encoding a long conversation takes milliseconds: off the async runtime.
    let prepared = tokio::task::spawn_blocking(move || {
        let req: GlimmerRequest = serde_json::from_slice(&body).map_err(|e| bad(format!("invalid request body: {e}")))?;
        let p = prepare(&st2, &req)?;
        Ok::<_, Response>((p, req.stream == Some(true), req.stream_options.is_some_and(|o| o.include_usage)))
    })
    .await;
    let (p, stream, include_usage) = match prepared {
        Ok(Ok(v)) => v,
        Ok(Err(resp)) => return resp,
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, &format!("{e}"), None),
    };
    let (ev_tx, ev_rx) = mpsc::unbounded_channel();
    let parser = GlimmerParser::new(st.tokenizer.clone(), st.special.clone(), p.schemas.clone()).with_max_calls(p.max_calls);
    let mut g = Generation {
        st: st.clone(),
        down: st.down.subscribe(),
        events: ev_rx,
        bad_input: Arc::default(),
        enough: Arc::default(),
        parser,
        stop: StopMatcher::new(p.stops),
        forced: p.forced.clone(),
        max_new_tokens: p.max_new_tokens,
        prompt_tokens: p.ids.len() + p.forced.len(),
        n_tokens: 0,
        ended: false,
        raw: Vec::new(),
        warnings: p.warnings,
        host: p.host,
        settings: p.settings,
        parse_secs: 0.0,
    };
    let job = GlimmerJob {
        ids: p.ids,
        forced: p.forced,
        images: p.images,
        max_new_tokens: p.max_new_tokens,
        sampling: p.sampling,
        schemas: p.schemas,
        bad_input: g.bad_input.clone(),
        enough: g.enough.clone(),
        events: ev_tx,
        queued: Instant::now(),
    };
    if st.jobs.lock().unwrap().send(Queued { job, slot }).is_err() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "engine thread is not running", None);
    }
    let id = format!("chatcmpl-{:016x}", rand::random::<u64>());
    let warning = g.warnings.first().copied();
    let first = g.start();
    let mut resp = if stream { stream_response(g, first, id, include_usage) } else { full_response(g, first, id).await };
    if let Some(w) = warning {
        resp.headers_mut().insert(HeaderName::from_static("x-grout-warning"), HeaderValue::from_static(w));
    }
    resp
}

/// Token counts of a finished reply, as OpenAI reports them.
#[derive(Debug, Clone, Copy)]
struct Usage {
    prompt: usize,
    completion: usize,
    reasoning: usize,
    cached: usize,
}

impl Usage {
    fn to_json(self) -> JsonValue {
        json!({
            "prompt_tokens": self.prompt,
            "completion_tokens": self.completion,
            "total_tokens": self.prompt + self.completion,
            "prompt_tokens_details": {"cached_tokens": self.cached},
            "completion_tokens_details": {"reasoning_tokens": self.reasoning},
        })
    }
}

/// A queued job's event stream, turned into OpenAI deltas.
struct Generation {
    st: Arc<GlimmerState>,
    down: watch::Receiver<bool>,
    events: mpsc::UnboundedReceiver<Event>,
    /// Whose fault an `Event::Error` is (see `GlimmerJob`).
    bad_input: Arc<AtomicBool>,
    /// Tells the worker to stop generating.
    enough: Arc<AtomicBool>,
    parser: GlimmerParser,
    stop: StopMatcher,
    forced: Vec<u32>,
    max_new_tokens: usize,
    prompt_tokens: usize,
    n_tokens: usize,
    /// The model ended the reply itself.
    ended: bool,
    /// Generated ids, kept for `--verbose`.
    raw: Vec<u32>,
    warnings: Vec<&'static str>,
    host: (f64, usize),
    settings: String,
    parse_secs: f64,
}

enum Step {
    Deltas(Vec<Delta>),
    Finished { tail: Vec<Delta>, finish_reason: &'static str, usage: Usage },
    Failed(StatusCode, String),
}

impl Generation {
    /// What the forced start of the reply says (a call's name).
    fn start(&mut self) -> Vec<Delta> {
        let forced = std::mem::take(&mut self.forced);
        forced.into_iter().flat_map(|t| self.parser.push(t)).map(Out::into_delta).collect()
    }

    fn held(&mut self, out: &mut Vec<Delta>) {
        let held = self.stop.flush();
        if !held.is_empty() {
            out.push(Delta::Content(held));
        }
    }

    /// Content through the stop matcher; true when a stop string matched.
    fn filter(&mut self, outs: Vec<Out>) -> (Vec<Delta>, bool) {
        let mut out = Vec::with_capacity(outs.len());
        for o in outs {
            match o {
                Out::Delta(Delta::Content(s)) => {
                    let (s, hit) = self.stop.push(&s);
                    if !s.is_empty() {
                        out.push(Delta::Content(s));
                    }
                    if hit {
                        return (out, true);
                    }
                }
                Out::Separator => {
                    self.held(&mut out);
                    out.push(Delta::Content(SEPARATOR.into()));
                }
                Out::Delta(d) => {
                    self.held(&mut out);
                    out.push(d);
                }
            }
        }
        (out, false)
    }

    fn finish(&mut self, mut tail: Vec<Delta>, stats: Option<Stats>, stop_string: bool) -> Step {
        let mut stop_string = stop_string;
        if !stop_string {
            let outs = self.parser.finish();
            let (ds, hit) = self.filter(outs);
            tail.extend(ds);
            stop_string = hit;
            if !hit {
                self.held(&mut tail);
            }
        }
        // The end of the context. The worker's prompt can be longer than ours (the last reply as it was generated), so
        // its count decides.
        let full = stats.is_some_and(|s| s.prompt_tokens + s.completion_tokens >= self.st.max_seq);
        let finish_reason = if stop_string {
            "stop"
        } else if !self.ended && (self.n_tokens >= self.max_new_tokens || full) {
            "length" // Before tool_calls: the last one may be cut off.
        } else if self.parser.tool_calls() > 0 {
            "tool_calls"
        } else {
            "stop"
        };
        let usage = Usage {
            prompt: stats.map_or(self.prompt_tokens, |s| s.prompt_tokens),
            completion: stats.map_or(self.n_tokens, |s| s.completion_tokens),
            reasoning: self.parser.reasoning_tokens(),
            cached: stats.map_or(0, |s| s.cached_tokens),
        };
        match stats {
            Some(s) => log_request(&s, finish_reason, self.host, self.parse_secs, &self.settings),
            None => eprintln!("grout-server: reply ended by the server after {} tokens, finish={finish_reason}", self.n_tokens),
        }
        if self.st.verbose {
            let text = self.st.tokenizer.decode_ids(&self.raw, false).unwrap_or_default();
            eprintln!("grout-server: raw output: {text:?}");
        }
        Step::Finished { tail, finish_reason, usage }
    }

    /// `None` when the worker went away.
    async fn next(&mut self) -> Option<Step> {
        let event = tokio::select! {
            biased;
            // Returning drops the receiver, which cancels the job.
            _ = self.down.wait_for(|d| *d) => return Some(Step::Failed(StatusCode::SERVICE_UNAVAILABLE, "the server is stopping".into())),
            e = self.events.recv() => e?,
        };
        match event {
            Event::Token(t) => {
                self.n_tokens += 1;
                if self.st.verbose {
                    self.raw.push(t);
                }
                let t0 = Instant::now();
                let outs = self.parser.push(t);
                let (ds, hit) = self.filter(outs);
                self.parse_secs += t0.elapsed().as_secs_f64();
                self.ended |= self.parser.done();
                if hit || (self.parser.done() && !self.st.special.is_stop(t)) {
                    // Stops the engine at its next token; its statistics
                    // (the cached tokens) come after that.
                    self.enough.store(true, Ordering::Release);
                    let mut stats = None;
                    while let Some(e) = self.events.recv().await {
                        if let Event::Done(s) = e {
                            stats = Some(s);
                        }
                    }
                    let mut step = self.finish(ds, stats, hit);
                    if let Step::Finished { usage, .. } = &mut step {
                        usage.completion = self.n_tokens;
                    }
                    return Some(step);
                }
                Some(Step::Deltas(ds))
            }
            Event::Done(stats) => Some(self.finish(Vec::new(), Some(stats), false)),
            Event::Error(e) => {
                let bad = self.bad_input.load(Ordering::Acquire);
                Some(Step::Failed(if bad { StatusCode::BAD_REQUEST } else { StatusCode::INTERNAL_SERVER_ERROR }, e))
            }
        }
    }
}

fn stream_response(mut g: Generation, first: Vec<Delta>, id: String, include_usage: bool) -> Response {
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
        // event receiver, which stops the engine at its next token (or
        // prefill chunk).
        let send = |v: JsonValue| tx.send(Ok(SseEvent::default().data(v.to_string()))).is_ok();
        if !send(chunk(json!({"role": "assistant", "content": ""}), None)) {
            return;
        }
        for d in first {
            send(chunk(delta_json(d), None));
        }
        loop {
            let step = tokio::select! {
                // Notices a disconnect while nothing is being sent (queue, prefill).
                _ = tx.closed() => return,
                step = g.next() => step,
            };
            match step {
                Some(Step::Deltas(ds)) => {
                    for d in ds {
                        if !send(chunk(delta_json(d), None)) {
                            return;
                        }
                    }
                }
                Some(Step::Finished { tail, finish_reason, usage }) => {
                    for d in tail {
                        send(chunk(delta_json(d), None));
                    }
                    let mut last = chunk(json!({}), Some(finish_reason));
                    if !g.warnings.is_empty() {
                        last["warnings"] = json!(g.warnings);
                    }
                    send(last);
                    if include_usage {
                        send(json!({
                            "id": id, "object": "chat.completion.chunk", "created": created,
                            "model": model, "choices": [], "usage": usage.to_json(),
                        }));
                    }
                    break;
                }
                Some(Step::Failed(status, e)) => {
                    // The 200 is already sent; the type still tells.
                    send(error_body(&e, error_type(status), None));
                    break;
                }
                None => {
                    send(error_body("engine thread stopped", "server_error", None));
                    break;
                }
            }
        }
        let _ = tx.send(Ok(SseEvent::default().data("[DONE]")));
    });
    Sse::new(UnboundedReceiverStream::new(rx)).keep_alive(KeepAlive::default()).into_response()
}

async fn full_response(mut g: Generation, first: Vec<Delta>, id: String) -> Response {
    let mut reply = Reply::default();
    first.into_iter().for_each(|d| reply.add(d));
    while let Some(step) = g.next().await {
        match step {
            Step::Deltas(ds) => ds.into_iter().for_each(|d| reply.add(d)),
            Step::Finished { tail, finish_reason, usage } => {
                tail.into_iter().for_each(|d| reply.add(d));
                let mut body = json!({
                    "id": id, "object": "chat.completion", "created": now_secs(), "model": g.st.model_id,
                    "choices": [{"index": 0, "message": reply_message(&reply), "finish_reason": finish_reason}],
                    "usage": usage.to_json(),
                });
                if !g.warnings.is_empty() {
                    body["warnings"] = json!(g.warnings);
                }
                return Json(body).into_response();
            }
            Step::Failed(status, e) => return error(status, &e, None),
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

pub struct GlimmerServeConfig {
    pub model_dir: PathBuf,
    pub addr: String,
    pub model_name: String,
    pub prefix_cache: bool,
    pub verbose: bool,
    /// Any name [`map_effort`] accepts.
    pub default_effort: Option<String>,
    pub overrides: SamplingOverrides,
    /// Image input (`--image`).
    pub image_probe: Option<ImageProbe>,
}

/// Takes the address without accepting connections yet: one in use is an error before the model is loaded, and clients
/// that wait for the server are refused until it is ready.
async fn bind(addr: &str) -> Result<tokio::net::TcpSocket> {
    let mut last = anyhow!("no address");
    for a in tokio::net::lookup_host(addr).await.with_context(|| format!("failed to resolve {addr}"))? {
        let s = if a.is_ipv4() { tokio::net::TcpSocket::new_v4()? } else { tokio::net::TcpSocket::new_v6()? };
        s.set_reuseaddr(true)?;
        match s.bind(a) {
            Ok(()) => return Ok(s),
            Err(e) => last = e.into(),
        }
    }
    Err(last.context(format!("failed to bind {addr}")))
}

/// Serves until `stop`, then ends running and queued replies with an error and closes the connections.
async fn serve_until(listener: tokio::net::TcpListener, state: Arc<GlimmerState>, stop: impl Future<Output = ()> + Send + 'static) -> Result<()> {
    let mut down = state.down.subscribe();
    let st = state.clone();
    let served = axum::serve(listener, router(state)).with_graceful_shutdown(async move {
        stop.await;
        st.down.send_replace(true);
    });
    tokio::select! {
        r = served.into_future() => r?,
        _ = async {
            let _ = down.wait_for(|d| *d).await;
            tokio::time::sleep(STOP_GRACE).await;
        } => eprintln!("grout-server: connections still open after {} s, closing them", STOP_GRACE.as_secs()),
    }
    Ok(())
}

/// Serves until Ctrl-C; a second one exits at once. `load` builds the engine on its own thread, while the
/// HTTP side is set up.
pub async fn serve<F>(cfg: GlimmerServeConfig, load: F) -> Result<()>
where
    F: FnOnce() -> Result<Box<dyn GlimmerBackend>> + Send + 'static,
{
    let socket = bind(&cfg.addr).await?;
    let defaults = GlimmerSampling::from_model_dir(&cfg.model_dir, &cfg.overrides)?;
    let default_effort = match &cfg.default_effort {
        Some(e) => map_effort(&JsonValue::String(e.clone())).map_err(|e| anyhow!(e))?,
        None => None,
    };
    let opts = WorkerOptions { prefix_cache: cfg.prefix_cache, snapshot_budget: glimmer_worker::snapshot_budget_from_env()?, park: Default::default() };
    // The engine first: CUDA init and the weight stream are the critical path.
    let pending = glimmer_worker::spawn(load, opts)?;
    let text = || -> Result<_> {
        let path = cfg.model_dir.join("tokenizer.json");
        let tokenizer = Arc::new(crate::tok::load(&path).map_err(|e| anyhow!("failed to load {}: {e}", path.display()))?);
        let special = GlimmerSpecial::from_tokenizer(&tokenizer)?;
        let chat = GlimmerChat::new(&cfg.model_dir, tokenizer.clone())?;
        Ok((tokenizer, special, chat))
    };
    let (tokenizer, special, chat) = match text() {
        Ok(t) => t,
        Err(e) => {
            pending.abandon();
            return Err(e);
        }
    };
    eprintln!(
        "grout-server: Muse-Glimmer sampling defaults {defaults:?}, effort {}; response_format schemas are prompted, not enforced",
        default_effort.as_deref().unwrap_or("xhigh (template)")
    );
    let (tok, sp) = (tokenizer.clone(), special.clone());
    let engine = tokio::task::spawn_blocking(move || pending.ready(tok, sp)).await??;
    let state = Arc::new(GlimmerState {
        jobs: Mutex::new(engine.jobs),
        slots: Arc::new(Semaphore::new(MAX_JOBS)),
        down: watch::Sender::new(false),
        tokenizer,
        chat,
        special,
        model_id: cfg.model_name.clone(),
        max_seq: engine.max_seq,
        defaults,
        default_effort,
        verbose: cfg.verbose,
        image_probe: cfg.image_probe,
    });
    let listener = socket.listen(1024).with_context(|| format!("failed to listen on {}", cfg.addr))?;
    // From here on Ctrl-C is ours; while loading it ends the process.
    let mut ctrl_c = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
    eprintln!("grout-server: serving {} on http://{}/v1", cfg.model_name, cfg.addr);
    serve_until(listener, state, async move {
        ctrl_c.recv().await;
        eprintln!("grout-server: stopping (Ctrl-C again exits at once)");
        tokio::spawn(async move {
            ctrl_c.recv().await;
            // SAFETY: ends the process without exit handlers, which could wait for the driver.
            unsafe { libc::_exit(130) }
        });
    })
    .await?;
    // The queue closed with the last connection; the engine stops at its next token or prefill chunk.
    let t = Instant::now();
    while !engine.thread.is_finished() && t.elapsed() < STOP_GRACE {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    eprintln!("grout-server: stopped");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::glimmer_chat::tests::{model_dir, setup};
    use crate::server::glimmer_worker::fake::{FakeEngine, Op, Script};
    use std::collections::VecDeque;
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};

    struct Server {
        addr: SocketAddr,
        script: Arc<Mutex<Script>>,
        tok: Arc<Tokenizer>,
        engine: std::thread::JoinHandle<()>,
        served: tokio::task::JoinHandle<Result<()>>,
        stop: tokio::sync::oneshot::Sender<()>,
        rt: tokio::runtime::Runtime,
    }

    impl Server {
        /// The real HTTP stack on a free port, with the scripted engine.
        fn start(images: bool) -> Option<Self> {
            let (tok, chat) = setup()?;
            let script = Arc::new(Mutex::new(Script::default()));
            let special = GlimmerSpecial::from_tokenizer(&tok).unwrap();
            let s2 = script.clone();
            let opts = WorkerOptions { prefix_cache: true, snapshot_budget: 4 << 20, park: Default::default() };
            let pending =
                glimmer_worker::spawn(move || Ok(Box::new(FakeEngine::new(s2, 4096, 256)) as _), opts).unwrap();
            let engine = pending.ready(tok.clone(), special.clone()).unwrap();
            let state = Arc::new(GlimmerState {
                jobs: Mutex::new(engine.jobs),
                slots: Arc::new(Semaphore::new(MAX_JOBS)),
                down: watch::Sender::new(false),
                tokenizer: tok.clone(),
                chat,
                special,
                model_id: "glimmer-test".into(),
                max_seq: engine.max_seq,
                defaults: GlimmerSampling::from_model_dir(&model_dir().unwrap(), &SamplingOverrides::default()).unwrap(),
                default_effort: None,
                verbose: false,
                image_probe: images.then(|| Arc::new(|b: &[u8]| Ok(b.len())) as ImageProbe),
            });
            let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
            let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
            let addr = listener.local_addr().unwrap();
            let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
            let served = rt.spawn(serve_until(listener, state, async move {
                // A dropped sender is the end of a test, not a Ctrl-C.
                if stopped.await.is_err() {
                    std::future::pending::<()>().await;
                }
            }));
            Some(Self { addr, script, tok, engine: engine.thread, served, stop, rt })
        }

        fn replies(&self, r: &[&str]) {
            let ids: VecDeque<Vec<u32>> = r.iter().map(|s| self.tok.encode_ids(s, false).unwrap()).collect();
            self.script.lock().unwrap().replies = ids;
        }

        /// The prompt text the engine's last reply started from.
        fn prompt(&self) -> String {
            self.tok.decode_ids(self.script.lock().unwrap().prompts.last().unwrap(), false).unwrap()
        }

        fn open(&self, method: &str, path: &str, body: &str) -> TcpStream {
            let mut s = TcpStream::connect(self.addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
            write!(s, "{method} {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())
                .unwrap();
            s
        }

        /// (status, headers, body with chunked framing removed).
        fn http(&self, method: &str, path: &str, body: &str) -> (u16, String, String) {
            let mut raw = Vec::new();
            self.open(method, path, body).read_to_end(&mut raw).unwrap();
            let raw = String::from_utf8(raw).unwrap();
            let (head, mut rest) = raw.split_once("\r\n\r\n").unwrap();
            let status = head.split(' ').nth(1).unwrap().parse().unwrap();
            if !head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
                return (status, head.to_string(), rest.to_string());
            }
            let mut out = String::new();
            while let Some((n, r)) = rest.split_once("\r\n") {
                let n = usize::from_str_radix(n, 16).unwrap();
                if n == 0 {
                    break;
                }
                out.push_str(&r[..n]);
                rest = &r[n + 2..];
            }
            (status, head.to_string(), out)
        }

        fn post(&self, body: JsonValue) -> (u16, String, JsonValue) {
            let (s, h, b) = self.http("POST", "/v1/chat/completions", &body.to_string());
            (s, h, serde_json::from_str(&b).unwrap_or_else(|e| panic!("{e}: {b}")))
        }

        /// A streamed request: its chunks, checked to end in `[DONE]`.
        fn stream(&self, mut body: JsonValue) -> Vec<JsonValue> {
            body["stream"] = true.into();
            body["stream_options"] = json!({"include_usage": true});
            let (status, _, b) = self.http("POST", "/v1/chat/completions", &body.to_string());
            assert_eq!(status, 200, "{b}");
            let mut data: Vec<&str> = b.split("\n\n").filter_map(|e| e.strip_prefix("data: ")).collect();
            assert_eq!(data.pop(), Some("[DONE]"));
            data.into_iter().map(|d| serde_json::from_str(d).unwrap()).collect()
        }

        fn idle(&self, mut f: impl FnMut(&Script) -> bool) {
            let t0 = Instant::now();
            while !f(&self.script.lock().unwrap()) {
                assert!(t0.elapsed() < Duration::from_secs(10), "timed out");
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    /// The message, finish reason and usage a client assembles from chunks.
    fn assemble(chunks: &[JsonValue]) -> (JsonValue, String, JsonValue) {
        let mut r = Reply::default();
        let (mut finish, mut usage) = (String::new(), JsonValue::Null);
        for c in chunks {
            if let Some(u) = c.get("usage") {
                usage = u.clone();
                continue;
            }
            let ch = &c["choices"][0];
            let d = &ch["delta"];
            if let Some(s) = d["content"].as_str().filter(|s| !s.is_empty()) {
                r.add(Delta::Content(s.into()));
            }
            if let Some(s) = d["reasoning_content"].as_str() {
                r.add(Delta::Reasoning(s.into()));
            }
            for tc in d["tool_calls"].as_array().into_iter().flatten() {
                let index = tc["index"].as_u64().unwrap() as usize;
                if let Some(n) = tc["function"]["name"].as_str() {
                    assert_eq!(index, r.tool_calls.len());
                    r.add(Delta::ToolCallStart { index, id: "ID".into(), name: n.into() });
                }
                r.add(Delta::ToolCallArgs { index, args: tc["function"]["arguments"].as_str().unwrap().into() });
            }
            if let Some(f) = ch["finish_reason"].as_str() {
                finish = f.into();
            }
        }
        (reply_message(&r), finish, usage)
    }

    fn bash() -> JsonValue {
        json!({"type": "function", "function": {"name": "bash", "description": "Run", "parameters": {"type": "object",
            "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]}}})
    }

    fn msgs(s: &str) -> JsonValue {
        json!([{"role": "user", "content": s}])
    }

    const CALL: &str = " to=self<|message|>Need ls.<|eom|><|start|>assistant to=commentary<|message|>Looking.<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">ls \"a b\"\n</atem:parameter>\n<atem:parameter name=\"timeout\">5</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">pwd</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
    const ANSWER: &str = " to=self<|message|>Easy.<|eom|><|start|>assistant to=user<|message|>It is 4.<|eot|>";

    #[test]
    fn glimmer_http_chat_and_routes() {
        let Some(s) = Server::start(false) else { return };
        s.replies(&[ANSWER]);
        let (st, head, r) = s.post(json!({"messages": msgs("2+2?")}));
        assert_eq!(st, 200);
        assert!(!head.contains("x-grout-warning"));
        let m = &r["choices"][0];
        assert_eq!(m["message"], json!({"role": "assistant", "content": "It is 4.", "reasoning_content": "Easy."}));
        assert_eq!(m["finish_reason"], "stop");
        let n = s.tok.encode_ids(ANSWER, false).unwrap().len();
        assert_eq!(r["usage"]["completion_tokens"], n);
        assert_eq!(r["usage"]["completion_tokens_details"]["reasoning_tokens"], s.tok.encode_ids("Easy.", false).unwrap().len());
        assert!(s.prompt().contains("Reasoning strength: 512.") && s.prompt().ends_with("2+2?<|eot|><|start|>assistant"));
        // generation_config.json's sampling.
        let d = s.script.lock().unwrap().sampling[0].unwrap();
        assert_eq!((d.temperature, d.top_p, d.top_k, d.min_p, d.seed), (1.0, 0.95, 64, 0.0, None));
        // The streamed reply is the same.
        let chunks = s.stream(json!({"messages": msgs("2+2?"), "temperature": 0, "reasoning_effort": "minimal"}));
        assert_eq!(chunks[0]["choices"][0]["delta"], json!({"role": "assistant", "content": ""}));
        let (msg, finish, usage) = assemble(&chunks);
        assert_eq!((msg, finish.as_str()), (m["message"].clone(), "stop"));
        assert_eq!(usage["completion_tokens"], n);
        assert!(s.script.lock().unwrap().sampling[1].is_none());
        assert!(s.prompt().contains("Reasoning strength: 8."));

        let (st, _, b) = s.http("GET", "/v1/models", "");
        let b: JsonValue = serde_json::from_str(&b).unwrap();
        assert_eq!((st, &b["data"][0]["id"], &b["data"][0]["max_model_len"]), (200, &json!("glimmer-test"), &json!(4096)));
        assert_eq!(s.http("GET", "/health", "").2, "ok");
    }

    /// A two-turn tool loop, streamed and not: the second request sends the
    /// reply back as a client does and only prefills what is new.
    #[test]
    fn glimmer_http_tool_loop_resumes() {
        let Some(s) = Server::start(false) else { return };
        for stream in [false, true] {
            s.replies(&[CALL, ANSWER]);
            let mut messages = msgs(if stream { "list" } else { "List." }).as_array().unwrap().clone();
            let req = |m: &[JsonValue]| json!({"messages": m, "tools": [bash()]});
            let (msg, finish, usage) = if stream {
                assemble(&s.stream(req(&messages)))
            } else {
                let r = s.post(req(&messages)).2;
                let c = &r["choices"][0];
                (c["message"].clone(), c["finish_reason"].as_str().unwrap().to_string(), r["usage"].clone())
            };
            assert_eq!(finish, "tool_calls");
            assert_eq!((msg["content"].as_str(), msg["reasoning_content"].as_str()), (Some("Looking."), Some("Need ls.")));
            let calls = msg["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 2);
            let args: JsonValue = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(args, json!({"command": "ls \"a b\"\n", "timeout": 5}));
            let ids: Vec<String> = (0..2).map(|i| format!("call{i}")).collect();
            let mut back = msg.clone();
            for (i, id) in ids.iter().enumerate() {
                back["tool_calls"][i]["id"] = id.clone().into();
            }
            messages.push(back);
            // Results arrive in the wrong order; the prompt has call order.
            messages.push(json!({"role": "tool", "tool_call_id": ids[1], "content": "/home"}));
            messages.push(json!({"role": "tool", "tool_call_id": ids[0], "content": "x y"}));
            let r = s.post(req(&messages)).2;
            assert_eq!(r["choices"][0]["message"]["content"], "It is 4.");
            let cached = r["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
            let before = usage["prompt_tokens"].as_u64().unwrap() + usage["completion_tokens"].as_u64().unwrap();
            assert_eq!(cached, before - 1, "all but the end token");
            let p = s.prompt();
            assert!(p.contains(&format!("<|start|>assistant{CALL}<|start|>tool bash<|message|><tool_output name=\"bash\">\nx y\n")), "{p}");
        }
    }

    #[test]
    fn glimmer_http_tool_streaming_deltas() {
        let Some(s) = Server::start(false) else { return };
        s.replies(&[CALL]);
        let chunks = s.stream(json!({"messages": msgs("ls"), "tools": [bash()]}));
        let args: Vec<&str> = chunks
            .iter()
            .filter_map(|c| c["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str())
            .collect();
        assert!(args.len() > 6, "{args:?}");
        // Nothing of the protocol leaks into text.
        let (msg, ..) = assemble(&chunks);
        for k in ["content", "reasoning_content"] {
            let t = msg[k].as_str().unwrap();
            assert!(!t.contains("to=") && !t.contains("atem") && !t.contains("<|"), "{t}");
        }
        // One call only: the rest isn't generated.
        s.replies(&[CALL]);
        let (msg, finish, _) = assemble(&s.stream(json!({"messages": msgs("ls"), "tools": [bash()], "parallel_tool_calls": false})));
        assert_eq!((msg["tool_calls"].as_array().unwrap().len(), finish.as_str()), (1, "tool_calls"));
    }

    #[test]
    fn glimmer_http_tool_choice() {
        let Some(s) = Server::start(false) else { return };
        let req = |c: JsonValue| json!({"messages": msgs("ls"), "tools": [bash()], "tool_choice": c});
        s.replies(&[ANSWER]);
        s.post(req("none".into()));
        assert!(!s.prompt().contains("# Tool") && !s.prompt().contains("atem"));
        // A named function starts the reply inside its call.
        let rest = "<atem:parameter name=\"command\">ls</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        for c in [json!("required"), json!({"type": "function", "function": {"name": "bash"}})] {
            s.replies(&[rest]);
            let r = s.post(req(c)).2;
            assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
            let f = &r["choices"][0]["message"]["tool_calls"][0]["function"];
            assert_eq!((f["name"].as_str(), f["arguments"].as_str()), (Some("bash"), Some(r#"{"command": "ls"}"#)));
            assert!(s.prompt().ends_with("<|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n"));
        }
        for c in [json!({"type": "function", "function": {"name": "rm"}}), json!("maybe"), json!({"type": "allowed_tools"})] {
            assert_eq!(s.post(req(c)).0, 400);
        }
        let two = json!({"messages": msgs("x"), "tools": [bash(), {"type": "function", "function": {"name": "b"}}], "tool_choice": "required"});
        assert_eq!(s.post(two).0, 400);
    }

    #[test]
    fn glimmer_http_stop_strings_and_length() {
        let Some(s) = Server::start(false) else { return };
        let text = " to=self<|message|>STOP is fine here<|eom|><|start|>assistant to=commentary<|message|>one ST<|eom|><|start|>assistant to=user<|message|>two three S T O P four STOP five<|eot|>";
        for stream in [false, true] {
            s.replies(&[text]);
            let before = s.script.lock().unwrap().emitted;
            let body = json!({"messages": msgs("x"), "stop": ["STOP", "\n\n"]});
            let (msg, finish) = if stream {
                let (m, f, _) = assemble(&s.stream(body));
                (m, f)
            } else {
                let r = s.post(body).2;
                (r["choices"][0]["message"].clone(), r["choices"][0]["finish_reason"].as_str().unwrap().to_string())
            };
            // The separator is not the model's text: "\n\n" doesn't match it.
            assert_eq!(msg["content"], "one ST\n\ntwo three S T O P four ");
            assert_eq!(msg["reasoning_content"], "STOP is fine here");
            assert_eq!(finish, "stop");
            assert!(s.script.lock().unwrap().emitted - before <= s.tok.encode_ids(text, false).unwrap().len());
        }
        // A held-back partial match is released at the end.
        s.replies(&[" to=user<|message|>ends in ST<|eot|>"]);
        assert_eq!(s.post(json!({"messages": msgs("x"), "stop": "STOP"})).2["choices"][0]["message"]["content"], "ends in ST");
        // max_tokens in a header, in reasoning, in a call.
        for (n, finish) in [(1, "length"), (4, "length"), (40, "length"), (1000, "tool_calls")] {
            s.replies(&[CALL]);
            let r = s.post(json!({"messages": msgs("y"), "max_tokens": n, "tools": [bash()]})).2;
            assert_eq!(r["choices"][0]["finish_reason"], finish, "{n}");
            if n < 1000 {
                assert_eq!(r["usage"]["completion_tokens"], n);
            }
            for tc in r["choices"][0]["message"]["tool_calls"].as_array().into_iter().flatten() {
                let ok = serde_json::from_str::<JsonValue>(tc["function"]["arguments"].as_str().unwrap()).is_ok();
                assert_eq!(ok, n == 1000);
            }
        }
    }

    #[test]
    fn glimmer_http_response_format_is_declared_unenforced() {
        let Some(s) = Server::start(false) else { return };
        s.replies(&[ANSWER]);
        let rf = json!({"type": "json_schema", "json_schema": {"name": "a", "strict": true, "schema": {"type": "object", "title": "T1"}}});
        let body = json!({"messages": msgs("x"), "response_format": rf});
        let (st, head, r) = s.post(body.clone());
        assert_eq!(st, 200);
        assert!(head.contains(&format!("x-grout-warning: {SCHEMA_WARNING}")), "{head}");
        assert_eq!(r["warnings"], json!([SCHEMA_WARNING]));
        assert!(s.prompt().contains("must adhere to the following json schema: {\"type\": \"object\", \"title\": \"T1\"}"));
        let chunks = s.stream(body);
        assert!(chunks.iter().any(|c| c["warnings"] == json!([SCHEMA_WARNING]) && c["choices"][0]["finish_reason"] == "stop"));
        s.post(json!({"messages": msgs("x"), "response_format": {"type": "json_object"}}));
        assert!(s.prompt().contains("json schema: {\"type\": \"object\"}"));
        let (_, head, _) = s.post(json!({"messages": msgs("x"), "response_format": {"type": "text"}}));
        assert!(!head.contains("x-grout-warning"));
        assert_eq!(s.post(json!({"messages": msgs("x"), "response_format": {"type": "json_schema"}})).0, 400);
    }

    #[test]
    fn glimmer_http_errors() {
        let Some(s) = Server::start(false) else { return };
        s.replies(&[ANSWER]);
        let e = |b: JsonValue| {
            let (st, _, r) = s.post(b);
            assert_eq!(st, 400, "{r}");
            r["error"]["message"].as_str().unwrap().to_string()
        };
        assert!(e(json!({"messages": []})).contains("empty"));
        assert!(e(json!({"messages": msgs("x"), "n": 2})).contains("n=1"));
        assert!(e(json!({"messages": msgs("x"), "reasoning_effort": "huge"})).contains("huge"));
        assert!(e(json!({"messages": msgs("x"), "presence_penalty": 0.5})).contains("presence_penalty"));
        assert!(e(json!({"messages": msgs("x"), "temperature": -1})).contains("temperature"));
        assert!(e(json!({"messages": msgs("x"), "stop": 5})).contains("stop"));
        assert!(e(json!({"messages": msgs("x"), "logprobs": true})).contains("logprobs"));
        assert!(e(json!({"messages": [{"role": "tool", "content": "x"}]})).contains("no name"));
        assert!(e(json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]})).contains("--image"));
        let (st, _, r) = s.post(json!({"messages": msgs(&"word ".repeat(5000))}));
        assert_eq!((st, r["error"]["code"].as_str()), (400, Some("context_length_exceeded")));
        assert_eq!(s.http("POST", "/v1/chat/completions", "{").0, 400);
        // Engine failures: a 500, and an error event in a stream; then fine.
        s.script.lock().unwrap().fail_generate = true;
        let (st, _, r) = s.post(json!({"messages": msgs("x")}));
        assert_eq!((st, r["error"]["type"].as_str()), (500, Some("server_error")));
        let chunks = s.stream(json!({"messages": msgs("x")}));
        assert!(chunks.last().unwrap()["error"]["message"].as_str().unwrap().contains("scripted"));
        s.script.lock().unwrap().fail_generate = false;
        assert_eq!(s.post(json!({"messages": msgs("x")})).0, 200);
    }

    /// A client that goes away stops the engine: while decoding, during
    /// prefill, streaming or not. The next request is served.
    #[test]
    fn glimmer_http_cancellation() {
        let Some(s) = Server::start(false) else { return };
        let endless = format!(" to=user<|message|>{}", "word ".repeat(3000));
        for stream in [true, false] {
            s.replies(&[&endless]);
            {
                let mut sc = s.script.lock().unwrap();
                sc.delay = Duration::from_millis(2);
                sc.emitted = 0;
            }
            let body = json!({"messages": msgs("go"), "stream": stream}).to_string();
            let conn = s.open("POST", "/v1/chat/completions", &body);
            s.idle(|sc| sc.emitted > 20);
            drop(conn);
            // The next request only runs once the engine has stopped.
            let t0 = Instant::now();
            s.replies(&[ANSWER]);
            let r = s.post(json!({"messages": msgs("next")})).2;
            assert_eq!(r["choices"][0]["message"]["content"], "It is 4.", "stream {stream}");
            assert!(t0.elapsed() < Duration::from_secs(3), "{:?}", t0.elapsed());
            assert!(s.script.lock().unwrap().emitted < 1500);
        }
        // During prefill.
        s.script.lock().unwrap().prefill_delay = Duration::from_millis(60);
        s.script.lock().unwrap().ops.clear();
        let conn = s.open("POST", "/v1/chat/completions", &json!({"messages": msgs(&"abc ".repeat(3000)), "stream": true}).to_string());
        s.idle(|sc| sc.ops.iter().filter(|o| matches!(o, Op::Prefill(_))).count() >= 2);
        drop(conn);
        std::thread::sleep(Duration::from_millis(300));
        let sc = s.script.lock().unwrap();
        let fed = sc.ops.iter().filter(|o| matches!(o, Op::Prefill(_))).count();
        assert!(fed < 8 && !sc.ops.iter().any(|o| matches!(o, Op::Generate(_))), "{:?}", sc.ops);
    }

    /// Ctrl-C: running and queued replies end with an error, streaming or not, the engine stops, the server returns.
    #[test]
    fn glimmer_http_stops_under_load() {
        let Some(s) = Server::start(false) else { return };
        s.replies(&[&format!(" to=user<|message|>{}", "word ".repeat(3000))]);
        s.script.lock().unwrap().delay = Duration::from_millis(2);
        let conns: Vec<TcpStream> = (0..4)
            .map(|i| s.open("POST", "/v1/chat/completions", &json!({"messages": msgs("go"), "stream": i % 2 == 0}).to_string()))
            .collect();
        s.idle(|sc| sc.emitted > 20);
        std::thread::sleep(Duration::from_millis(200)); // The others are queued by now.
        let Server { script, engine, served, stop, rt, .. } = s;
        let t0 = Instant::now();
        stop.send(()).unwrap();
        for mut c in conns {
            let mut text = String::new();
            c.read_to_string(&mut text).unwrap();
            assert!(text.contains("the server is stopping"), "{text}");
        }
        rt.block_on(served).unwrap().unwrap();
        engine.join().unwrap();
        assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
        assert!(script.lock().unwrap().emitted < 1500);
    }

    /// A full queue refuses with 503; clients that gave up leave it as soon as the engine gets to them.
    #[test]
    fn glimmer_http_queue_is_bounded() {
        let Some(s) = Server::start(false) else { return };
        s.replies(&[&format!(" to=user<|message|>{}", "word ".repeat(3000))]);
        s.script.lock().unwrap().delay = Duration::from_millis(2);
        let body = json!({"messages": msgs("go")}).to_string();
        let conns: Vec<TcpStream> = (0..MAX_JOBS).map(|_| s.open("POST", "/v1/chat/completions", &body)).collect();
        s.idle(|sc| sc.emitted > 20);
        std::thread::sleep(Duration::from_millis(300));
        let (st, _, r) = s.post(json!({"messages": msgs("one more")}));
        assert_eq!(st, 503, "{r}");
        assert!(r["error"]["message"].as_str().unwrap().contains("16 requests are waiting"), "{r}");
        drop(conns);
        s.replies(&[ANSWER]);
        let t0 = Instant::now();
        while s.post(json!({"messages": msgs("next")})).0 != 200 {
            assert!(t0.elapsed() < Duration::from_secs(3));
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// A client that leaves while its pictures are decoded frees the engine at the next one; the cache stays.
    #[test]
    fn glimmer_http_cancelled_between_images() {
        use base64::Engine;
        let Some(s) = Server::start(true) else { return };
        s.replies(&[ANSWER]);
        let long = msgs("a question long enough to be worth caching");
        s.post(json!({"messages": long}));
        s.script.lock().unwrap().image_delay = Duration::from_millis(100);
        let part = |i: usize| json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(format!("pic{i:02}")))}});
        let body = json!({"messages": [{"role": "user", "content": (0..40).map(part).collect::<Vec<_>>()}]}).to_string();
        let conn = s.open("POST", "/v1/chat/completions", &body);
        std::thread::sleep(Duration::from_millis(300));
        drop(conn);
        let t0 = Instant::now();
        let (st, _, r) = s.post(json!({"messages": long}));
        assert!(st == 200 && t0.elapsed() < Duration::from_secs(1), "{st} after {:?}", t0.elapsed());
        assert!(r["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() > 10, "{r}");
    }

    #[test]
    fn a_port_in_use_is_an_error_before_listening() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let first = bind("127.0.0.1:0").await.unwrap();
            let addr = first.local_addr().unwrap();
            // Nobody is served yet.
            assert!(tokio::net::TcpStream::connect(addr).await.is_err());
            let _listening = first.listen(1).unwrap();
            let e = format!("{:#}", bind(&addr.to_string()).await.unwrap_err());
            assert!(e.contains("failed to bind") && e.contains("in use"), "{e}");
        });
    }

    /// Concurrent requests queue; each gets its own complete reply.
    #[test]
    fn glimmer_http_concurrent() {
        let Some(s) = Server::start(false) else { return };
        s.replies(&[ANSWER]);
        s.script.lock().unwrap().delay = Duration::from_millis(1);
        std::thread::scope(|sc| {
            for i in 0..8 {
                let s = &s;
                sc.spawn(move || {
                    let body = json!({"messages": msgs(&format!("q{i}"))});
                    let msg = if i % 2 == 0 { assemble(&s.stream(body)).0 } else { s.post(body).2["choices"][0]["message"].clone() };
                    assert_eq!(msg["content"], "It is 4.");
                });
            }
        });
        assert_eq!(s.script.lock().unwrap().prompts.len(), 8);
    }

    #[test]
    fn glimmer_http_images() {
        use base64::Engine;
        let Some(s) = Server::start(true) else { return };
        s.replies(&[ANSWER]);
        let url = |b: &[u8]| format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(b));
        let body = |b: &[u8]| json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "see "}, {"type": "image_url", "image_url": {"url": url(b)}}]}]});
        // The test probe: one token per byte.
        let (st, _, r) = s.post(body(b"abcde"));
        assert_eq!(st, 200, "{r}");
        assert!(s.prompt().contains(&format!("see <|image_start|>{}<|image_end|><|eot|>", "<|patch|>".repeat(5))));
        // Same size, other picture: encoded again; the same one is not.
        s.post(body(b"fghij"));
        s.post(body(b"fghij"));
        assert_eq!(s.script.lock().unwrap().image_bytes, [b"abcde", b"fghij"]);
        // Passes the header probe, fails in the engine: the client's error.
        let (st, _, r) = s.post(body(b"corrupt"));
        assert_eq!((st, r["error"]["type"].as_str()), (400, Some("invalid_request_error")), "{r}");
        let chunks = s.stream(body(b"corrupt"));
        assert_eq!(chunks.last().unwrap()["error"]["type"], "invalid_request_error");
        assert_eq!(s.post(body(b"fghij")).0, 200);
        // Too many, or too large together: refused before the engine sees the request.
        let prompts = || s.script.lock().unwrap().prompts.len();
        let seen = prompts();
        let many = |n: usize, b: &[u8]| json!({"messages": [{"role": "user", "content": vec![json!({"type": "image_url", "image_url": {"url": url(b)}}); n]}]});
        for b in [many(MAX_IMAGES + 1, b"a"), many(2, &vec![7; MAX_IMAGE_BYTES / 2 + 1])] {
            let (st, _, r) = s.post(b);
            assert_eq!(st, 400, "{r}");
            assert!(r["error"]["message"].as_str().unwrap().contains("a request may have 100 of 64 MiB"), "{r}");
        }
        assert_eq!(prompts(), seen);
        assert_eq!(s.post(many(MAX_IMAGES, b"a")).0, 200);
    }

    #[test]
    fn glimmer_request_defaults() {
        let d = GlimmerSampling { temperature: 1.0, top_p: 0.95, top_k: 64, min_p: 0.0 };
        let req = |v: JsonValue| -> GlimmerRequest { serde_json::from_value(v).unwrap() };
        let s = req(json!({"messages": [], "top_k": -1, "top_p": 2, "seed": 7})).sampling(&d).unwrap().unwrap();
        assert_eq!((s.top_k, s.top_p, s.seed), (0, 1.0, Some(7)));
        let r = req(json!({"messages": [], "reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": "max"}}));
        assert_eq!(r.effort().unwrap().as_deref(), Some("xhigh"));
        assert_eq!(map_effort(&json!("none")).unwrap().as_deref(), Some("low"));
        assert_eq!(map_effort(&JsonValue::Null), Ok(None));
        // Null fields are unset ones.
        req(json!({"messages": [], "stream": null, "stop": null, "tools": null, "stream_options": null, "max_tokens": null}));
    }

    /// What the engine gets when the client sets nothing: the checkpoint's 1.0 / 0.95 / 64, on which the default for
    /// speculation was decided.
    #[test]
    fn glimmer_requests_without_sampling_use_the_checkpoints() {
        let Some(s) = Server::start(false) else { return };
        s.replies(&[ANSWER]);
        for (extra, want) in [
            (json!({}), Some((1.0, 0.95, 64, 0.0, None))),
            (json!({"temperature": null, "top_p": null, "top_k": null, "seed": 3}), Some((1.0, 0.95, 64, 0.0, Some(3)))),
            (json!({"temperature": 0}), None),
        ] {
            let mut b = json!({"messages": msgs("hello"), "max_tokens": 4});
            b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            assert_eq!(s.post(b).0, 200);
            let got = s.script.lock().unwrap().sampling.last().unwrap().clone().map(|p| (p.temperature, p.top_p, p.top_k, p.min_p, p.seed));
            assert_eq!(got, want, "{extra}");
        }
    }

    // ---- review repros (each asserts the CORRECT behaviour, so a failure confirms the finding) ----

    /// A reply the server ends itself (stop string, `parallel_tool_calls: false`) must still report cached tokens.
    #[test]
    fn review_cached_tokens_of_replies_ended_by_the_server() {
        let Some(s) = Server::start(false) else { return };
        s.script.lock().unwrap().delay = Duration::from_millis(5);
        let body = |extra: JsonValue| {
            let mut b = json!({"messages": msgs("a longer question, so that there is something to cache"), "tools": [bash()]});
            b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            b
        };
        let cached = |r: &JsonValue| r["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
        s.replies(&[CALL]);
        s.post(body(json!({})));
        let plain = cached(&s.post(body(json!({}))).2);
        let one = cached(&s.post(body(json!({"parallel_tool_calls": false}))).2);
        s.replies(&[" to=user<|message|>one two STOP three four five six<|eot|>"]);
        let stop = cached(&s.post(body(json!({"stop": "STOP"}))).2);
        eprintln!("cached tokens of the same prompt: plain {plain}, one call {one}, stop string {stop}");
        assert!(plain > 0 && one > 0 && stop > 0, "plain {plain}, one call {one}, stop string {stop}");
    }

    /// Tool results are put in call order after which each picture must still be in its own result.
    #[test]
    fn review_images_follow_reordered_tool_results() {
        use base64::Engine;
        let Some(s) = Server::start(true) else { return };
        s.replies(&[ANSWER]);
        let url = |b: &[u8]| format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(b));
        let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "bash", "arguments": "{}"}});
        let result = |id: &str, b: &[u8]| json!({"role": "tool", "tool_call_id": id, "content": [
            {"type": "text", "text": format!("picture of {id}: ")}, {"type": "image_url", "image_url": {"url": url(b)}}]});
        let (st, _, r) = s.post(json!({"tools": [bash()], "messages": [
            {"role": "user", "content": "two pictures"},
            {"role": "assistant", "tool_calls": [call("c0"), call("c1")]},
            result("c1", b"BBB"), result("c0", b"AAAAA")]}));
        assert_eq!(st, 200, "{r}");
        let p = s.prompt();
        let patches = |id: &str| p.split(&format!("picture of {id}: ")).nth(1).unwrap().split("<|image_end|>").next().unwrap().matches("<|patch|>").count();
        eprintln!("c0 (5-token picture) got {}, c1 (3-token picture) got {}", patches("c0"), patches("c1"));
        assert_eq!((patches("c0"), patches("c1")), (5, 3));
    }

    /// A prompt that fits must not be refused because its spliced form is longer than the context.
    #[test]
    fn review_splice_must_not_overflow_the_context() {
        let Some(s) = Server::start(false) else { return };
        let mut odd = s.tok.encode_ids(" to=user<|message|>", false).unwrap();
        for c in "internationalization of representations ".repeat(8).trim().chars() {
            odd.extend(s.tok.encode_ids(&c.to_string(), false).unwrap());
        }
        odd.extend(s.tok.encode_ids("<|eot|>", false).unwrap());
        s.script.lock().unwrap().replies = [odd].into();
        let m = s.post(json!({"messages": msgs("x")})).2["choices"][0]["message"].clone();
        let chat = json!([{"role": "user", "content": "x"}, m, {"role": "user", "content": " word".repeat(3800)}]);
        let (spliced, _, r) = s.post(json!({"messages": chat, "max_tokens": 4}));
        // The same request again: now there is nothing to splice.
        let (plain, _, r2) = s.post(json!({"messages": chat, "max_tokens": 4}));
        eprintln!("with splice {spliced} {}; again {plain} {}", r["error"], r2["usage"]);
        assert_eq!((spliced, plain), (200, 200));
    }

    /// A reply cut off by the end of the context must say `length`, also when the last reply was spliced.
    #[test]
    fn review_length_at_context_end_after_splice() {
        let Some(s) = Server::start(false) else { return };
        // The same text in many more tokens than its re-rendering.
        let mut odd = s.tok.encode_ids(" to=user<|message|>", false).unwrap();
        for c in "internationalization of representations ".repeat(8).trim().chars() {
            odd.extend(s.tok.encode_ids(&c.to_string(), false).unwrap());
        }
        odd.extend(s.tok.encode_ids("<|eot|>", false).unwrap());
        let endless = s.tok.encode_ids(&format!(" to=user<|message|>{}", "word ".repeat(5000)), false).unwrap();
        s.script.lock().unwrap().replies = [odd, endless].into();
        let first = s.post(json!({"messages": msgs("x")})).2;
        let m = first["choices"][0]["message"].clone();
        let r = s.post(json!({"messages": [{"role": "user", "content": "x"}, m, {"role": "user", "content": "more"}]})).2;
        eprintln!("finish {}, usage {}", r["choices"][0]["finish_reason"], r["usage"]);
        assert_eq!(r["usage"]["total_tokens"], 4096);
        assert_eq!(r["choices"][0]["finish_reason"], "length");
    }
}
