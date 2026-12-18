//! axum routes: `POST /v1/chat/completions` (SSE or JSON), `GET /v1/models`,
//! `GET /health`.

use crate::tok::{Tokenizer, TokenizerExt};
use crate::inkling::engine::SamplingParams;
use crate::server::api::{BadRequest, ChatRequest, Usage, error_body, now_secs};
use crate::server::encoder::PromptEncoder;
use crate::server::image::{self, ImagePlan};
use crate::server::parse::{Collected, Delta, OutputParser, SpecialTokens};
use crate::server::template::ChatTemplate;
use crate::server::worker::{Event, Job, Stats};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value as JsonValue, json};
use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

pub struct AppState {
    pub jobs: Mutex<std::sync::mpsc::Sender<Job>>,
    pub tokenizer: Arc<Tokenizer>,
    /// Prompt encoder with a per-segment cache (see `encoder.rs`).
    pub encoder: PromptEncoder,
    pub template: ChatTemplate,
    pub special: SpecialTokens,
    pub model_id: String,
    pub max_seq: usize,
    /// Template `reasoning_effort` when a request sets none.
    pub default_effort: Option<JsonValue>,
    /// Sampling when a request sets no temperature (greedy when its
    /// temperature is 0); its top-k / top-p / min-p also apply to requests
    /// that set only a temperature.
    pub default_sampling: SamplingParams,
    pub verbose: bool,
    /// Whether image input is enabled (`--image`); when off, image content
    /// parts are rejected with a helpful message.
    pub image_on: bool,
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/chat/completions", post(chat_completions))
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/health", get(|| async { "ok" }))
        .with_state(state)
}

async fn models(State(st): State<Arc<AppState>>) -> Json<JsonValue> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.model_id,
            "object": "model",
            "created": 0,
            "owned_by": "grout",
            "max_model_len": st.max_seq,
        }]
    }))
}

fn error(status: StatusCode, msg: &str, code: Option<&str>) -> Response {
    let ty = if status.is_client_error() { "invalid_request_error" } else { "server_error" };
    (status, Json(error_body(msg, ty, code))).into_response()
}

impl IntoResponse for BadRequest {
    fn into_response(self) -> Response {
        error(StatusCode::BAD_REQUEST, &self.0, None)
    }
}

/// A validated request, ready to queue.
struct Prepared {
    ids: Vec<u32>,
    max_new_tokens: usize,
    sampling: Option<SamplingParams>,
    host: HostTiming,
    /// Per-image plans (header probed here; decoding and encoding happen on
    /// the engine thread). Empty when the request carries no images.
    images: Vec<ImagePlan>,
}

/// Host time spent on a request before the engine sees it.
#[derive(Debug, Clone, Copy, Default)]
struct HostTiming {
    /// JSON body parse.
    parse: f64,
    /// Message normalization + chat-template render.
    render: f64,
    /// Tokenizer encode of the rendered prompt.
    encode: f64,
    /// Rendered prompt length in bytes.
    bytes: usize,
}

#[allow(clippy::result_large_err)]
fn prepare(st: &AppState, req: &ChatRequest) -> Result<Prepared, Response> {
    let t0 = std::time::Instant::now();
    let ctx = req.template_context(st.default_effort.as_ref(), st.image_on).map_err(IntoResponse::into_response)?;
    let prompt = st
        .template
        .render(&ctx)
        .map_err(|e| error(StatusCode::BAD_REQUEST, &format!("{e:#}"), None))?;
    let t1 = std::time::Instant::now();
    let mut ids = st
        .encoder
        .encode(&prompt)
        .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, &format!("tokenization failed: {e:#}"), None))?;
    // Image input: expand each placeholder into its image's LM tokens and
    // record where it lands. Only the headers are read here; the worker
    // decodes and encodes the images the prefix cache does not cover.
    let mut images: Vec<ImagePlan> = Vec::new();
    if st.image_on {
        let bytes = image::collect_images(&req.messages).map_err(IntoResponse::into_response)?;
        let mut probed = Vec::with_capacity(bytes.len());
        for b in bytes {
            let grid = image::probe(&b, image::max_image_tokens()).map_err(IntoResponse::into_response)?;
            probed.push((grid, b));
        }
        if !probed.is_empty() {
            let out = image::expand_images(ids, probed).map_err(IntoResponse::into_response)?;
            ids = out.ids;
            images = out.images;
        }
    }
    let host = HostTiming {
        parse: 0.0,
        render: (t1 - t0).as_secs_f64(),
        encode: t1.elapsed().as_secs_f64(),
        bytes: prompt.len(),
    };
    if st.verbose {
        eprintln!("grout-server: prompt ({} tokens): {prompt:?}", ids.len());
        if !images.is_empty() {
            eprintln!("grout-server: {} image(s), {} LM tokens", images.len(), images.iter().map(|i| i.len()).sum::<usize>());
        }
    }
    if ids.len() >= st.max_seq {
        // Phrased so clients that auto-compact on overflow recognize it.
        let msg = format!(
            "Input length ({}) exceeds model's maximum context length ({}).",
            ids.len(),
            st.max_seq
        );
        return Err(error(StatusCode::BAD_REQUEST, &msg, Some("context_length_exceeded")));
    }
    let room = st.max_seq - ids.len();
    let max_new_tokens = req.max_new_tokens().unwrap_or(room).clamp(1, room);
    let sampling = match req.temperature {
        Some(t) if t <= 0.0 => None,
        // A request temperature without top_k / top_p / min_p gets the
        // server's truncation defaults, so `--top-p` / `--min-p` also cover
        // clients that send a temperature alone.
        Some(t) => {
            let d = st.default_sampling;
            Some(SamplingParams {
                temperature: t,
                top_k: req.top_k.filter(|&k| k > 0).map_or(d.top_k, |k| k as usize),
                top_p: req.top_p.unwrap_or(d.top_p).clamp(0.0, 1.0),
                min_p: req.min_p.unwrap_or(d.min_p).clamp(0.0, 1.0),
                seed: req.seed,
            })
        }
        None => Some(st.default_sampling).filter(|sp| sp.temperature > 0.0).map(|sp| SamplingParams {
            temperature: sp.temperature,
            top_k: req.top_k.filter(|&k| k > 0).map_or(sp.top_k, |k| k as usize),
            top_p: req.top_p.unwrap_or(sp.top_p).clamp(0.0, 1.0),
            min_p: req.min_p.unwrap_or(sp.min_p).clamp(0.0, 1.0),
            seed: req.seed,
        }),
    };
    Ok(Prepared { ids, max_new_tokens, sampling, host, images })
}

#[allow(clippy::result_large_err)]
async fn chat_completions(State(st): State<Arc<AppState>>, body: axum::body::Bytes) -> Response {
    let st2 = st.clone();
    // Parsing a long conversation takes milliseconds: off the async runtime.
    let prepared = tokio::task::spawn_blocking(move || {
        let t0 = std::time::Instant::now();
        let req: ChatRequest = serde_json::from_slice(&body)
            .map_err(|e| error(StatusCode::BAD_REQUEST, &format!("invalid request body: {e}"), None))?;
        let parse = t0.elapsed().as_secs_f64();
        let mut p = prepare(&st2, &req)?;
        p.host.parse = parse;
        Ok((p, req))
    })
    .await;
    let (prepared, req) = match prepared {
        Ok(Ok(v)) => v,
        Ok(Err(resp)) => return resp,
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, &format!("{e}"), None),
    };
    let (ev_tx, ev_rx) = mpsc::unbounded_channel();
    let max_new_tokens = prepared.max_new_tokens;
    // GROUT_SERVER_PREFIX_SNAPSHOT=0: no snapshot at the end of the system
    // messages (new sessions re-prefill them).
    let prefix_mark = std::env::var("GROUT_SERVER_PREFIX_SNAPSHOT")
        .map_or(true, |v| v != "0")
        .then(|| st.special.system_prefix_len(&prepared.ids))
        .filter(|&m| m > 0);
    let job = Job {
        ids: prepared.ids,
        prefix_mark,
        max_new_tokens,
        sampling: prepared.sampling,
        images: prepared.images,
        events: ev_tx,
        queued: std::time::Instant::now(),
    };
    if st.jobs.lock().unwrap().send(job).is_err() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "engine thread is not running", None);
    }
    let id = format!("chatcmpl-{:016x}", rand::random::<u64>());
    let job_gen = Generation {
        st: st.clone(),
        events: ev_rx,
        max_new_tokens,
        raw: Vec::new(),
        host: prepared.host,
        parse_secs: 0.0,
    };
    if req.stream {
        let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
        stream_response(job_gen, id, include_usage)
    } else {
        full_response(job_gen, id).await
    }
}

/// A queued job's event stream, turned into OpenAI deltas.
struct Generation {
    st: Arc<AppState>,
    events: mpsc::UnboundedReceiver<Event>,
    max_new_tokens: usize,
    /// Generated ids, kept for `--verbose` logging.
    raw: Vec<u32>,
    host: HostTiming,
    /// Output parsing + detokenization time.
    parse_secs: f64,
}

enum Step {
    Deltas(Vec<Delta>),
    /// The last deltas (flushed by the parser), then the end of the reply.
    Finished { tail: Vec<Delta>, finish_reason: &'static str, stats: Stats },
    Failed(String),
}

impl Generation {
    /// Drives the parser; `None` when the worker went away.
    async fn next(&mut self, parser: &mut OutputParser, last: &mut Option<u32>) -> Option<Step> {
        match self.events.recv().await? {
            Event::Token(t) => {
                *last = Some(t);
                if self.st.verbose {
                    self.raw.push(t);
                }
                let t0 = std::time::Instant::now();
                let ds = parser.push(t);
                self.parse_secs += t0.elapsed().as_secs_f64();
                Some(Step::Deltas(ds))
            }
            Event::Done(stats) => {
                let tail = parser.finish();
                let stopped = last.is_some_and(|t| self.st.special.is_stop(t));
                // A reply cut off by max_tokens is "length" even inside a
                // tool call (its arguments may be incomplete), as OpenAI does.
                let finish_reason = if !stopped && stats.completion_tokens >= self.max_new_tokens {
                    "length"
                } else if parser.tool_calls() > 0 {
                    "tool_calls"
                } else {
                    "stop"
                };
                log_request(&stats, finish_reason, &self.host, self.parse_secs);
                if self.st.verbose {
                    let text = self.st.tokenizer.decode_ids(&self.raw, false).unwrap_or_default();
                    eprintln!("grout-server: raw output: {text:?}");
                }
                Some(Step::Finished { tail, finish_reason, stats })
            }
            Event::Error(e) => Some(Step::Failed(e)),
        }
    }

    fn parser(&self) -> OutputParser {
        OutputParser::new(self.st.tokenizer.clone(), self.st.special.clone())
    }
}

fn usage(stats: &Stats) -> Usage {
    Usage {
        prompt_tokens: stats.prompt_tokens,
        completion_tokens: stats.completion_tokens,
        cached_tokens: stats.cached_tokens,
    }
}

fn delta_json(d: Delta) -> JsonValue {
    match d {
        Delta::Reasoning(s) => json!({"reasoning_content": s}),
        Delta::Content(s) => json!({"content": s}),
        Delta::ToolCallStart { index, id, name } => json!({"tool_calls": [{
            "index": index, "id": id, "type": "function",
            "function": {"name": name, "arguments": ""},
        }]}),
        Delta::ToolCallArgs { index, args } => json!({"tool_calls": [{
            "index": index, "function": {"arguments": args},
        }]}),
    }
}

fn stream_response(mut job_gen: Generation, id: String, include_usage: bool) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<Result<SseEvent, Infallible>>();
    let model = job_gen.st.model_id.clone();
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
        let mut parser = job_gen.parser();
        let mut last = None;
        while let Some(step) = job_gen.next(&mut parser, &mut last).await {
            match step {
                Step::Deltas(ds) => {
                    for d in ds {
                        if !send(chunk(delta_json(d), None)) {
                            return;
                        }
                    }
                }
                Step::Finished { tail, finish_reason, stats } => {
                    for d in tail {
                        send(chunk(delta_json(d), None));
                    }
                    send(chunk(json!({}), Some(finish_reason)));
                    if include_usage {
                        send(json!({
                            "id": id, "object": "chat.completion.chunk", "created": created,
                            "model": model, "choices": [], "usage": usage(&stats).to_json(),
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

async fn full_response(mut job_gen: Generation, id: String) -> Response {
    let mut parser = job_gen.parser();
    let mut last = None;
    let mut msg = Collected::default();
    while let Some(step) = job_gen.next(&mut parser, &mut last).await {
        match step {
            Step::Deltas(ds) => ds.into_iter().for_each(|d| msg.add(d)),
            Step::Finished { tail, finish_reason, stats } => {
                tail.into_iter().for_each(|d| msg.add(d));
                let mut message = json!({
                    "role": "assistant",
                    "content": if msg.content.is_empty() { JsonValue::Null } else { msg.content.clone().into() },
                });
                if !msg.reasoning.is_empty() {
                    message["reasoning_content"] = msg.reasoning.clone().into();
                }
                if !msg.tool_calls.is_empty() {
                    message["tool_calls"] = msg
                        .tool_calls
                        .iter()
                        .map(|(id, name, args)| {
                            json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}})
                        })
                        .collect();
                }
                return Json(json!({
                    "id": id, "object": "chat.completion", "created": now_secs(), "model": job_gen.st.model_id,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                    "usage": usage(&stats).to_json(),
                }))
                .into_response();
            }
            Step::Failed(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, &e, None),
        }
    }
    error(StatusCode::INTERNAL_SERVER_ERROR, "engine thread stopped", None)
}

fn log_request(stats: &Stats, finish_reason: &str, host: &HostTiming, parse_secs: f64) {
    let prefilled = stats.prompt_tokens - stats.cached_tokens;
    let pp = prefilled as f64 / stats.prompt_elapsed.as_secs_f64().max(1e-9);
    let tg = stats.completion_tokens.saturating_sub(1) as f64 / stats.decode_elapsed.as_secs_f64().max(1e-9);
    let mtp = stats.spec.map(|s| format!(", {}", s.summary(stats.decode_elapsed.as_secs_f64()))).unwrap_or_default();
    eprintln!(
        "grout-server: prompt {} tok ({} cached, {prefilled} prefilled at {pp:.0} t/s), \
         {} generated at {tg:.1} t/s{mtp}, finish={finish_reason}",
        stats.prompt_tokens, stats.cached_tokens, stats.completion_tokens
    );
    eprintln!(
        "grout-server: host: parse {:.1} ms, render {:.1} ms, encode {:.1} ms ({} KB prompt), \
         queue {:.1} ms, output parse {:.1} ms",
        host.parse * 1e3,
        host.render * 1e3,
        host.encode * 1e3,
        host.bytes / 1000,
        stats.queue_elapsed.as_secs_f64() * 1e3,
        parse_secs * 1e3
    );
}
