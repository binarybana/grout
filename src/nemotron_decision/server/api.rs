//! Request envelopes, limits, answers and errors of the decision server (`API.md` is the contract).
//!
//! Two schemas share one pipeline (parse -> validate -> prepare -> queue -> answer):
//! - [`Schema::Decisions`] (`POST /v1/decisions`, `/api/v1/decisions`): the hosted OpenRouter body
//!   `{model?, state, questions}`. Everything but `model` goes to the upstream preparation unchanged, so unknown
//!   fields fail with upstream's text. Answers are transformers `Question.answer` dicts.
//! - [`Schema::SystemOne`] (`POST /v1/systemone`): vLLM's native structured-decision schema (the serving image the
//!   model card names). Its extra envelope fields are validated and removed here; answers use vLLM's shapes
//!   (`confidence` = chosen probability, noul `probabilities` yes/no); `id`, `object`, `created`, `diagnostics`.

use super::scheduler::{Completed, SchedError};
use crate::nemotron_decision::answer::{self, Answer};
use crate::nemotron_decision::prompt::{Layout, PreparedQuestion, PreparedRead, Preparer, QuestionType};
use crate::nemotron_decision::pyjson;
use serde_json::{Map, Value, json};
use std::time::Duration;

/// Request limits (CLI / env; frozen defaults in `API.md`).
#[derive(Clone, Debug)]
pub struct Limits {
    /// Raw body bytes (413 above).
    pub max_body_bytes: usize,
    /// Questions per request (<= the checkpoint's 512).
    pub max_questions: usize,
    /// Tokens of one prepared read (<= executor max_seq and the checkpoint's 131072).
    pub max_read_tokens: usize,
    /// Sum of prepared read lengths per request (the state counts once per read).
    pub max_request_tokens: usize,
    /// Sum over reads of `len²` per request (estimated attention cost, tokens²).
    pub max_request_attention: u128,
    /// End-to-end deadline per request (from arrival).
    pub request_timeout: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_body_bytes: 8 << 20,
            max_questions: 512,
            max_read_tokens: 32768,
            max_request_tokens: 1 << 20,
            max_request_attention: 2 * 131072u128 * 131072,
            request_timeout: Duration::from_secs(600),
        }
    }
}

/// An error response: HTTP status + vLLM/OpenAI-style body `{"error": {message, type, param, code}}`.
#[derive(Clone, Debug, PartialEq)]
pub struct ApiError {
    pub status: u16,
    pub kind: &'static str,
    pub message: String,
    pub param: Option<&'static str>,
}

impl ApiError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self { status: 400, kind: "BadRequestError", message: message.into(), param: None }
    }
    pub fn body(&self) -> Value {
        json!({"error": {"message": self.message, "type": self.kind, "param": self.param, "code": self.status}})
    }
}

impl From<SchedError> for ApiError {
    fn from(e: SchedError) -> Self {
        let (status, kind, message) = match e {
            SchedError::QueueFull(m) => (429, "TooManyRequestsError", m),
            SchedError::QueueTimeout => {
                (503, "ServiceUnavailableError", "the request waited too long in the queue (queue_timeout); retry later".into())
            }
            SchedError::RequestTimeout => (504, "GatewayTimeoutError", "the request exceeded request_timeout".into()),
            SchedError::Cancelled => (499, "ClientClosedRequest", "Client disconnected".into()),
            SchedError::Unavailable(m) => (503, "ServiceUnavailableError", m),
            SchedError::Engine(m) => (500, "InternalServerError", format!("decision read failed: {m}")),
        };
        Self { status, kind, message, param: None }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schema {
    Decisions,
    SystemOne,
}

/// A parsed, validated envelope: the `{state, questions[, assets]}` value for `Preparer::prepare`.
#[derive(Debug)]
pub struct Envelope {
    pub schema: Schema,
    pub prepare_value: Value,
    /// `request_id` (systemone) for the response `id`.
    pub request_id: Option<String>,
    pub question_count: usize,
    /// `read_kwargs.decision_attention_layout` (None = the checkpoint default, accuracy).
    pub layout: Option<Layout>,
}

/// Served model names; the first is reported in responses.
#[derive(Clone, Debug)]
pub struct ModelNames(pub Vec<String>);

impl ModelNames {
    /// vLLM `_check_model`: absent, null or empty passes; otherwise it must be a served name (404).
    pub fn check(&self, model: Option<&Value>) -> Result<(), ApiError> {
        match model {
            None | Some(Value::Null) => Ok(()),
            Some(Value::String(s)) if s.is_empty() || self.0.iter().any(|n| n == s) => Ok(()),
            Some(Value::String(s)) => {
                let shown = if s.chars().count() > 256 { format!("{}...", s.chars().take(256).collect::<String>()) } else { s.clone() };
                Err(ApiError {
                    status: 404,
                    kind: "NotFoundError",
                    message: format!("The model `{shown}` does not exist. Valid aliases: {}.", self.0.join(", ")),
                    param: Some("model"),
                })
            }
            Some(_) => Err(ApiError { param: Some("model"), ..ApiError::bad_request("model must be a string") }),
        }
    }
    pub fn primary(&self) -> &str {
        &self.0[0]
    }
}

/// vLLM `StructuredDecisionRequest` fields beyond `{model, state, questions}`.
const SYSTEMONE_EXTRA: &[&str] = &[
    "instructions",
    "images",
    "audio",
    "videos",
    "chat_template_kwargs",
    "read_kwargs",
    "joint",
    "cache_salt",
    "priority",
    "request_id",
];

fn empty_or_null(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(m) => m.is_empty(),
        _ => false,
    }
}

/// Parse and validate the body up to (not including) preparation.
pub fn parse_envelope(schema: Schema, body: &[u8], models: &ModelNames, limits: &Limits) -> Result<Envelope, ApiError> {
    let text = std::str::from_utf8(body).map_err(|_| ApiError::bad_request("request body is not valid UTF-8"))?;
    let value = pyjson::parse_python_compatible(text).map_err(|e| ApiError::bad_request(format!("invalid JSON body: {e}")))?;
    let Value::Object(mut obj) = value else {
        return Err(ApiError::bad_request("the request body must be a JSON object"));
    };
    models.check(obj.get("model"))?;
    obj.remove("model");
    if schema == Schema::Decisions && obj.contains_key("input") && obj.get("questions").is_some_and(Value::is_array) {
        return Err(ApiError::bad_request(
            "this server's /v1/decisions takes the hosted {model, state, questions} body, not the OpenAI Decisions \
             {model, input, questions: [...]} schema; see API.md",
        ));
    }
    let mut request_id = None;
    let mut layout = None;
    if schema == Schema::Decisions {
        // grout extension: the hosted body may carry vLLM's `read_kwargs` to choose a shared-state layout.
        if let Some(v) = obj.remove("read_kwargs") {
            layout = check_read_kwargs(&v)?;
        }
    }
    if schema == Schema::SystemOne {
        for key in SYSTEMONE_EXTRA {
            let Some(v) = obj.remove(*key) else { continue };
            match *key {
                // vLLM's NemotronDecisionStrategy rejects these for this checkpoint.
                "instructions" | "chat_template_kwargs" if !empty_or_null(&v) => {
                    return Err(ApiError::bad_request(
                        "this model reads the checkpoint's own prompt, so it takes no instructions or \
                         chat_template_kwargs",
                    ));
                }
                "images" | "audio" | "videos" if !empty_or_null(&v) => {
                    let m = match *key {
                        "images" => "image",
                        "audio" => "audio",
                        _ => "video",
                    };
                    return Err(ApiError::bad_request(format!("this model does not take {m} inputs")));
                }
                "images" | "audio" | "videos" | "instructions" | "chat_template_kwargs" => {
                    if !(v.is_null() || v.is_array() || v.is_string() || v.is_object()) {
                        return Err(ApiError::bad_request(format!("{key} has the wrong type")));
                    }
                }
                "read_kwargs" => layout = check_read_kwargs(&v)?,
                "joint" => match v {
                    Value::Bool(false) => {}
                    Value::Bool(true) => {
                        return Err(ApiError::bad_request(
                            "joint: this model reads each question on its own; joint reads need DiffusionGemma",
                        ));
                    }
                    _ => return Err(ApiError::bad_request("joint must be a boolean")),
                },
                "cache_salt" => {
                    if !(v.is_null() || v.as_str().is_some_and(|s| !s.is_empty() && s.len() <= 1024)) {
                        return Err(ApiError::bad_request("cache_salt must be a non-empty string"));
                    }
                }
                "priority" => {
                    if !(v.is_i64() || v.is_u64()) || v.as_i64().is_none() {
                        return Err(ApiError::bad_request("priority must be an integer"));
                    }
                }
                "request_id" => match v {
                    Value::String(s) => request_id = Some(s),
                    _ => return Err(ApiError::bad_request("request_id must be a string")),
                },
                _ => unreachable!(),
            }
        }
        let unknown: Vec<&str> =
            obj.keys().map(String::as_str).filter(|k| !["state", "questions"].contains(k)).collect();
        if !unknown.is_empty() {
            return Err(ApiError::bad_request(format!(
                "Unsupported request fields: {}",
                pyjson::py_list_repr(unknown)
            )));
        }
        if !obj.contains_key("state") {
            return Err(ApiError::bad_request("state is required"));
        }
        match obj.get("questions") {
            Some(Value::Object(q)) if q.is_empty() => {
                return Err(ApiError::bad_request("questions: needs at least one question"));
            }
            Some(Value::Object(_)) => {}
            _ => return Err(ApiError::bad_request("questions must be an object of named questions")),
        }
    }
    let question_count = obj.get("questions").and_then(Value::as_object).map_or(0, |q| q.len());
    if question_count > limits.max_questions {
        return Err(ApiError::bad_request(format!(
            "questions must contain 1–{} named questions",
            limits.max_questions
        )));
    }
    Ok(Envelope { schema, prepare_value: Value::Object(obj), request_id, question_count, layout })
}

fn check_read_kwargs(v: &Value) -> Result<Option<Layout>, ApiError> {
    let m = match v {
        Value::Null => return Ok(None),
        Value::Object(m) => m,
        _ => return Err(ApiError::bad_request("read_kwargs must be an object")),
    };
    let unknown: Vec<&str> = m.keys().map(String::as_str).filter(|k| *k != "decision_attention_layout").collect();
    if !unknown.is_empty() {
        return Err(ApiError::bad_request(format!(
            "read_kwargs: this model takes decision_attention_layout, not {}",
            pyjson::py_list_repr(unknown)
        )));
    }
    match m.get("decision_attention_layout") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if s == "state_sees_own_question" => Ok(Some(Layout::StateSeesOwnQuestion)),
        // Shared-state (packed) reads (P5): one block-masked read per request.
        Some(Value::String(s)) if s == "state_sees_no_questions" => Ok(Some(Layout::StateSeesNoQuestions)),
        Some(Value::String(s)) if s == "state_sees_all_questions" => Ok(Some(Layout::StateSeesAllQuestions)),
        Some(other) => Err(ApiError::bad_request(format!(
            "read_kwargs: decision_attention_layout is state_sees_own_question, state_sees_no_questions or \
             state_sees_all_questions, not {}",
            match other {
                Value::String(s) => pyjson::py_str_repr(s),
                o => pyjson::dumps(o),
            }
        ))),
    }
}

/// Length of the shared state prefix of a read: through the first state separator, or 0 without one.
pub fn state_len(read: &PreparedRead, separator: Option<u32>) -> usize {
    separator.and_then(|s| read.ids.iter().position(|&t| t == s)).map_or(0, |i| i + 1)
}

/// Prepare with request-cost limits. For multi-question requests with a large state, a one-question probe first
/// measures the state's token count, so a request whose aggregate cost provably exceeds the limits is rejected
/// before every per-question copy of the state is built (bounded preparation memory).
pub fn prepare_limited(preparer: &Preparer, env: &Envelope, limits: &Limits) -> Result<Vec<PreparedRead>, ApiError> {
    let sep = preparer.settings.state_end_token_id;
    let n = env.question_count;
    const PROBE_STATE_BYTES: usize = 4096;
    let shared = matches!(env.layout, Some(Layout::StateSeesNoQuestions | Layout::StateSeesAllQuestions));
    if n >= 2 && !shared {
        let state = env.prepare_value.get("state");
        if state.is_some_and(|s| pyjson::dumps(s).len() >= PROBE_STATE_BYTES) {
            let mut probe = env.prepare_value.as_object().cloned().unwrap_or_default();
            let first = probe.get("questions").and_then(Value::as_object).and_then(|q| q.iter().next());
            if let Some((k, v)) = first {
                let mut one = Map::new();
                one.insert(k.clone(), v.clone());
                probe.insert("questions".into(), Value::Object(one));
                // Errors here are the same the full preparation would give for the first question.
                let reads = preparer.prepare(&Value::Object(probe), None).map_err(|e| ApiError::bad_request(format!("{e:#}")))?;
                check_read_lengths(&reads, limits)?;
                let s = reads.first().map_or(0, |r| state_len(r, sep));
                let tokens = n.saturating_mul(s);
                let attention = n as u128 * (s as u128) * (s as u128);
                if tokens > limits.max_request_tokens {
                    return Err(ApiError::bad_request(format!(
                        "request needs at least {tokens} prepared tokens ({n} reads of a {s}-token state), more \
                         than max_request_tokens={}; send fewer questions per request",
                        limits.max_request_tokens
                    )));
                }
                if attention > limits.max_request_attention {
                    return Err(ApiError::bad_request(format!(
                        "request attention cost is at least {attention} tokens² ({n} reads of a {s}-token state), \
                         more than max_request_attention={}; send fewer questions per request",
                        limits.max_request_attention
                    )));
                }
            }
        }
    }
    let reads = preparer.prepare(&env.prepare_value, env.layout).map_err(|e| ApiError::bad_request(format!("{e:#}")))?;
    check_read_lengths(&reads, limits)?;
    let tokens: usize = reads.iter().map(|r| r.ids.len()).sum();
    if tokens > limits.max_request_tokens {
        return Err(ApiError::bad_request(format!(
            "request prepares {tokens} tokens over {} reads, more than max_request_tokens={}; send fewer questions \
             per request",
            reads.len(),
            limits.max_request_tokens
        )));
    }
    let attention: u128 = reads.iter().map(|r| (r.ids.len() as u128).pow(2)).sum();
    if attention > limits.max_request_attention {
        return Err(ApiError::bad_request(format!(
            "request attention cost is {attention} tokens² (sum of read length²), more than \
             max_request_attention={}; send fewer or shorter questions per request",
            limits.max_request_attention
        )));
    }
    Ok(reads)
}

fn check_read_lengths(reads: &[PreparedRead], limits: &Limits) -> Result<(), ApiError> {
    for r in reads {
        if r.ids.len() > limits.max_read_tokens {
            let name = r.questions.first().map_or("request", |q| q.name.as_str());
            return Err(ApiError::bad_request(format!(
                "{name}: {} tokens exceed max_input_tokens={} of this server; input is not truncated",
                r.ids.len(),
                limits.max_read_tokens
            )));
        }
    }
    Ok(())
}

/// Token accounting of a request (`API.md` "usage").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenUsage {
    /// Processed tokens: sum of read lengths (the state counts once per read).
    pub input_tokens: usize,
    /// Logical tokens: the state once plus each question's own tokens.
    pub unique_input_tokens: usize,
    pub reads: usize,
}

pub fn token_usage(reads: &[PreparedRead], separator: Option<u32>) -> TokenUsage {
    let input_tokens: usize = reads.iter().map(|r| r.ids.len()).sum();
    let s = reads.first().map_or(0, |r| state_len(r, separator));
    let unique_input_tokens = input_tokens - s * reads.len().saturating_sub(1);
    TokenUsage { input_tokens, unique_input_tokens, reads: reads.len() }
}

/// What the response needs from the prepared reads after they were handed to the queue.
#[derive(Clone, Debug)]
pub struct AnswerPlan {
    /// Every question of every read, in request order, with its read index and position within the read.
    pub questions: Vec<(usize, usize, PreparedQuestion)>,
    pub usage: TokenUsage,
}

impl AnswerPlan {
    pub fn new(reads: &[PreparedRead], separator: Option<u32>) -> Self {
        let mut questions = Vec::new();
        for (ri, r) in reads.iter().enumerate() {
            for (qi, q) in r.questions.iter().enumerate() {
                questions.push((ri, qi, q.clone()));
            }
        }
        // Shared layouts number questions by `index` within the one read; accuracy reads are already in order.
        questions.sort_by_key(|(ri, _, q)| (*ri, q.index));
        Self { questions, usage: token_usage(reads, separator) }
    }
}

fn num(x: f64) -> Value {
    serde_json::Number::from_f64(x).map(Value::Number).unwrap_or(Value::Null)
}

/// vLLM `QuestionType.answer` with `label_mass = 1.0` (NemotronDecisionStrategy), from probabilities in the
/// checkpoint's option order (noul: false, true).
pub fn systemone_answer(q: &PreparedQuestion, probs: &[f64]) -> Value {
    let argmax = |p: &[f64]| {
        // Python max(range(n), key=...) keeps the first maximum.
        let mut best = 0;
        for i in 1..p.len() {
            if p[i] > p[best] {
                best = i;
            }
        }
        best
    };
    match q.kind {
        QuestionType::Noul => {
            let (yes, no) = (probs[1], probs[0]);
            json!({"type": "noul", "noul": num(yes), "probabilities": {"yes": num(yes), "no": num(no)},
                   "confidence": num(yes.max(no))})
        }
        QuestionType::Choice => {
            let top = argmax(probs);
            let p: Map<String, Value> = q.options.iter().cloned().zip(probs.iter().map(|&x| num(x))).collect();
            json!({"type": "choice", "choice": q.options[top], "probabilities": p, "confidence": num(probs[top])})
        }
        QuestionType::Score => {
            let top = argmax(probs);
            let score = answer::py_sum(probs.iter().enumerate().map(|(i, &p)| i as f64 * p));
            let legend: Map<String, Value> = q
                .descriptions
                .iter()
                .enumerate()
                .map(|(i, d)| {
                    let s = match d {
                        Value::String(s) => s.clone(),
                        other => pyjson::dumps(other),
                    };
                    (i.to_string(), Value::String(s))
                })
                .collect();
            let p: Map<String, Value> = probs.iter().enumerate().map(|(i, &x)| (i.to_string(), num(x))).collect();
            json!({"type": "score", "score": num(score), "legend": legend, "probabilities": p,
                   "confidence": num(probs[top])})
        }
    }
}

/// The response body for a completed request.
pub fn response_body(
    schema: Schema,
    plan: &AnswerPlan,
    done: &Completed,
    model: &str,
    id: &str,
    created: u64,
) -> Result<Value, ApiError> {
    let mut answers = Map::new();
    let mut diagnostics = Map::new();
    for (ri, qi, q) in &plan.questions {
        let logits = done
            .logits
            .get(*ri)
            .and_then(|r| r.get(*qi))
            .ok_or_else(|| ApiError { status: 500, kind: "InternalServerError", message: "missing logits".into(), param: None })?;
        let a = match schema {
            Schema::Decisions => answer::decide(q, logits).to_transformers_json(),
            Schema::SystemOne => {
                let p: Vec<f64> =
                    answer::option_probabilities(logits, q.temperature).into_iter().map(f64::from).collect();
                diagnostics.insert(q.name.clone(), json!({"label_mass": 1.0, "argmax_is_label": true}));
                systemone_answer(q, &p)
            }
        };
        answers.insert(q.name.clone(), a);
    }
    let u = plan.usage;
    Ok(match schema {
        Schema::Decisions => json!({
            "id": id,
            "object": "decision",
            "created": created,
            "model": model,
            "answers": answers,
            "usage": {
                "input_tokens": u.input_tokens,
                "output_tokens": 0,
                "total_tokens": u.input_tokens,
                "unique_input_tokens": u.unique_input_tokens,
                "reads": u.reads,
            },
        }),
        Schema::SystemOne => json!({
            "id": id,
            "object": "structured_decision",
            "created": created,
            "model": model,
            "answers": answers,
            "usage": {"input_tokens": u.input_tokens, "output_tokens": 0},
            "diagnostics": diagnostics,
            "joint": null,
        }),
    })
}

/// transformers answers (for tests and tools): name -> `Question.answer` dict.
pub fn transformers_answers(plan: &AnswerPlan, logits: &[Vec<Vec<f32>>]) -> Vec<(String, Answer)> {
    plan.questions.iter().map(|(ri, qi, q)| (q.name.clone(), answer::decide(q, &logits[*ri][*qi]))).collect()
}
