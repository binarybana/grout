//! axum routes of `grout-decision`: `POST /v1/decisions` (+ `/api/v1/decisions`), `POST /v1/systemone`,
//! `GET /v1/models`, `GET /health`. No streaming.

use super::api::{self, AnswerPlan, ApiError, Envelope, Limits, ModelNames, Schema};
use super::scheduler::{CancelOnDrop, CancelToken, SchedError, Scheduler};
use crate::nemotron_decision::prompt::Preparer;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use tokio::sync::Semaphore;
use tokio_stream::StreamExt;

pub struct AppState {
    pub preparer: Arc<Preparer>,
    pub scheduler: Scheduler,
    pub limits: Limits,
    pub models: ModelNames,
    /// Concurrent preparations (tokenization runs on the blocking pool); bounds preprocessing CPU and memory.
    pub prepare_slots: Arc<Semaphore>,
    pub next_id: AtomicU64,
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/decisions", post(decisions))
        .route("/api/v1/decisions", post(decisions))
        .route("/v1/systemone", post(systemone))
        .route("/v1/models", get(models))
        .route("/api/v1/models", get(models))
        .route("/health", get(health))
        .with_state(state)
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let mut r = (status, Json(self.body())).into_response();
        if self.status == 429 || self.status == 503 {
            r.headers_mut().insert("retry-after", HeaderValue::from_static("1"));
        }
        r
    }
}

async fn models(State(st): State<Arc<AppState>>) -> Json<Value> {
    let data: Vec<Value> = st
        .models
        .0
        .iter()
        .map(|id| {
            json!({"id": id, "object": "model", "created": 0, "owned_by": "grout",
                   "max_model_len": st.limits.max_read_tokens})
        })
        .collect();
    Json(json!({"object": "list", "data": data}))
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    let s = st.scheduler.stats();
    let status = if s.worker_alive { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    let body = json!({"status": if s.worker_alive { "ok" } else { "unavailable" }, "scheduler": s});
    (status, Json(body)).into_response()
}

async fn decisions(State(st): State<Arc<AppState>>, req: Request) -> Response {
    handle(st, Schema::Decisions, req).await
}

async fn systemone(State(st): State<Arc<AppState>>, req: Request) -> Response {
    handle(st, Schema::SystemOne, req).await
}

struct Timing {
    prepare_ms: f64,
    queue_ms: f64,
    first_wait_ms: f64,
    service_ms: f64,
    total_ms: f64,
}

async fn handle(st: Arc<AppState>, schema: Schema, req: Request) -> Response {
    let arrived = Instant::now();
    let n = st.next_id.fetch_add(1, Ordering::Relaxed);
    let declared_len = req
        .headers()
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    match run(&st, schema, req.into_body(), declared_len, arrived, n).await {
        Ok((body, t, usage)) => {
            {
                eprintln!(
                    "grout-decision: req {n} ok reads={} tokens={} prepare={:.1}ms queue={:.1}ms (first read after \
                     {:.1}ms) service={:.1}ms total={:.1}ms",
                    usage.reads, usage.input_tokens, t.prepare_ms, t.queue_ms, t.first_wait_ms, t.service_ms, t.total_ms
                );
            }
            let mut r = Json(body).into_response();
            let h = r.headers_mut();
            for (k, v) in [
                ("x-grout-prepare-ms", t.prepare_ms),
                ("x-grout-queue-ms", t.queue_ms),
                ("x-grout-first-wait-ms", t.first_wait_ms),
                ("x-grout-service-ms", t.service_ms),
                ("x-grout-total-ms", t.total_ms),
            ] {
                if let Ok(v) = HeaderValue::from_str(&format!("{v:.3}")) {
                    h.insert(k, v);
                }
            }
            r
        }
        Err(e) => {
            eprintln!(
                "grout-decision: req {n} {} {} after {:.1}ms: {}",
                e.status,
                e.kind,
                arrived.elapsed().as_secs_f64() * 1e3,
                e.message.chars().take(300).collect::<String>()
            );
            e.into_response()
        }
    }
}

async fn run(
    st: &Arc<AppState>,
    schema: Schema,
    body: Body,
    declared_len: Option<u64>,
    arrived: Instant,
    n: u64,
) -> Result<(Value, Timing, api::TokenUsage), ApiError> {
    // Admission first: a full server rejects before reading or preparing anything.
    let slot = st.scheduler.reserve()?;
    let cancel = CancelToken::new(Some(arrived + st.limits.request_timeout));
    // Dropped with this future on client disconnect: cancels preparation results and queued / running reads.
    let guard = CancelOnDrop::new(cancel.clone());
    // `request_timeout` runs from arrival and covers every await below: a client trickling its body, waiting for
    // a preparation thread, the preparation itself, the queue and the reads.
    let request_deadline = tokio::time::Instant::from_std(arrived + st.limits.request_timeout);
    let timed_out = || -> ApiError {
        cancel.expire();
        SchedError::RequestTimeout.into()
    };
    let too_large = || ApiError {
        status: 413,
        kind: "PayloadTooLargeError",
        message: format!("request body exceeds max_body_bytes={}", st.limits.max_body_bytes),
        param: None,
    };
    let bytes = tokio::time::timeout_at(request_deadline, read_body(body, declared_len, st.limits.max_body_bytes))
        .await
        .map_err(|_| timed_out())?
        .map_err(|e| match e {
            BodyError::TooLarge => too_large(),
            BodyError::Read(e) => ApiError::bad_request(format!("failed to read the request body: {e}")),
        })?;
    let env: Envelope = api::parse_envelope(schema, &bytes, &st.models, &st.limits)?;
    drop(bytes);
    let request_id = env.request_id.clone();

    let t_prep = Instant::now();
    let permit = tokio::time::timeout_at(request_deadline, st.prepare_slots.clone().acquire_owned())
        .await
        .map_err(|_| timed_out())?
        .map_err(|_| ApiError::from(SchedError::Unavailable("shutting down".into())))?;
    let preparer = st.preparer.clone();
    let limits = st.limits.clone();
    // The permit moves into the blocking task, so it is held until the preparation really ends even if this
    // future is dropped (or times out) meanwhile: preparation CPU stays bounded by `prepare_threads`.
    let prep = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        api::prepare_limited(&preparer, &env, &limits)
    });
    let reads = tokio::time::timeout_at(request_deadline, prep)
        .await
        .map_err(|_| timed_out())?
        .map_err(|e| ApiError { status: 500, kind: "InternalServerError", message: format!("prepare task: {e}"), param: None })??;
    let prepare_ms = t_prep.elapsed().as_secs_f64() * 1e3;
    if cancel.is_cancelled() {
        return Err(timed_out());
    }

    let plan = AnswerPlan::new(&reads, st.preparer.settings.state_end_token_id);
    let queue_deadline = tokio::time::Instant::now() + st.scheduler.config().queue_timeout;
    let mut rx = slot.submit(reads, cancel.clone())?;
    // Answer timeouts promptly even while the worker is busy with another request's long read; the worker drops
    // the cancelled request when it reaches the head (or stops its running read at the next layer check).
    let mut queue_timer_armed = true;
    let mut deadline_armed = true;
    let done = loop {
        tokio::select! {
            r = &mut rx => match r {
                Ok(r) => break r?,
                Err(_) => {
                    let why = st.scheduler.stats().worker_error.unwrap_or_else(|| "the decision worker stopped".into());
                    return Err(SchedError::Unavailable(why).into());
                }
            },
            _ = tokio::time::sleep_until(queue_deadline), if queue_timer_armed => {
                queue_timer_armed = false;
                // Atomic against the worker starting the first read: either 503 here and the read never runs, or
                // the read started and this keeps waiting.
                if cancel.cancel_queued() {
                    return Err(SchedError::QueueTimeout.into());
                }
            }
            _ = tokio::time::sleep_until(request_deadline), if deadline_armed => {
                deadline_armed = false;
                // Atomic against the worker completing the last read: unless the request already completed (its
                // reply is in `rx`), it is settled as a timeout on both sides.
                if cancel.expire() {
                    return Err(SchedError::RequestTimeout.into());
                }
            }
        }
    };
    guard.disarm();
    let created = crate::server::api::now_secs();
    let id = match request_id {
        Some(r) => format!("decision-{r}"),
        None => format!("decision-{created:016x}{n:08x}"),
    };
    let body = api::response_body(schema, &plan, &done, st.models.primary(), &id, created)?;
    let t = Timing {
        prepare_ms,
        queue_ms: done.wait.as_secs_f64() * 1e3,
        first_wait_ms: done.first_wait.as_secs_f64() * 1e3,
        service_ms: done.service.as_secs_f64() * 1e3,
        total_ms: arrived.elapsed().as_secs_f64() * 1e3,
    };
    Ok((body, t, plan.usage))
}

enum BodyError {
    TooLarge,
    Read(axum::Error),
}

/// Reads the whole body, refusing more than `max` bytes. Counts bytes itself (no error-type sniffing): a declared
/// `Content-Length` over the limit is refused before reading anything, a chunked body as soon as it passes it.
async fn read_body(body: Body, declared: Option<u64>, max: usize) -> Result<Vec<u8>, BodyError> {
    if declared.is_some_and(|n| n > max as u64) {
        return Err(BodyError::TooLarge);
    }
    let mut out = Vec::with_capacity(declared.map_or(0, |n| n as usize));
    let mut frames = body.into_data_stream();
    while let Some(chunk) = frames.next().await {
        let chunk = chunk.map_err(BodyError::Read)?;
        if out.len() + chunk.len() > max {
            return Err(BodyError::TooLarge);
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}
