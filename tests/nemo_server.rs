//! Gate 3 (plans/done/PLAN_NEMOTRON_DECISION.md Phase 3) with the CPU mock executor: schema / error / usage fixtures,
//! saturation, aggregate limits, deadlines, disconnect cancellation, fairness, ordering and slot release.
//! The contract under test is `src/nemotron_decision/API.md`.
//!
//! Needs the checkpoint's tokenizer files from `$GROUT_NEMO_MODEL` (default
//! `../hf_models/nemotron_decision_8b_nvfp4`; tests skip with a message when missing). No GPU.
//!
//! Run: `cargo test --release --test nemo_server`

use grout::nemotron_decision::answer;
use grout::nemotron_decision::prompt::{PreparedRead, Preparer};
use grout::nemotron_decision::server::http::{AppState, router};
use grout::nemotron_decision::server::mock::{MockExecutor, MockOutcome, default_logits};
use grout::nemotron_decision::server::{self, CancelToken, ServerConfig};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use std::io::{Read, Write};
use std::net::TcpStream;

fn td() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/nemotron_decision")
}

fn preparer() -> Option<Arc<Preparer>> {
    static P: OnceLock<Option<Arc<Preparer>>> = OnceLock::new();
    P.get_or_init(|| {
        let dir = grout::nemotron_decision::eval::model_dir();
        if !dir.join("tokenizer.json").exists() {
            eprintln!("SKIP: no tokenizer.json in {} (set GROUT_NEMO_MODEL)", dir.display());
            return None;
        }
        Some(Arc::new(Preparer::load(&dir).unwrap()))
    })
    .clone()
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap()
}

struct TestServer {
    addr: String,
    state: Arc<AppState>,
    mock: MockExecutor,
}

impl TestServer {
    async fn start(cfg: ServerConfig, mock: MockExecutor) -> Option<Self> {
        let p = preparer()?;
        let m = mock.clone();
        let state = server::start(p, cfg, move || Ok(m)).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let app = router(state.clone());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Some(Self { addr, state, mock })
    }

    async fn post(&self, path: &str, body: &str) -> Resp {
        http(&self.addr, "POST", path, body).await
    }

    async fn get(&self, path: &str) -> Resp {
        http(&self.addr, "GET", path, "").await
    }

    /// Waits until the scheduler holds nothing (slots, queued requests, pending reads / tokens).
    async fn wait_idle(&self) {
        let t0 = Instant::now();
        loop {
            let c = self.state.scheduler.stats().counters;
            if c.active_requests == 0 && c.queued_requests == 0 && c.pending_reads == 0 && c.pending_tokens == 0 {
                return;
            }
            assert!(t0.elapsed() < Duration::from_secs(10), "scheduler not idle: {c:?}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    fn reads(&self) -> Vec<grout::nemotron_decision::server::mock::MockRead> {
        self.mock.log.lock().unwrap().clone()
    }
}

#[derive(Debug)]
struct Resp {
    status: u16,
    headers: HashMap<String, String>,
    body: Value,
    raw: String,
}

/// Minimal HTTP/1.1 client (Connection: close).
async fn http(addr: &str, method: &str, path: &str, body: &str) -> Resp {
    let (addr, method, path, body) = (addr.to_string(), method.to_string(), path.to_string(), body.to_string());
    tokio::task::spawn_blocking(move || http_blocking(&addr, &method, &path, &body)).await.unwrap()
}

/// Sends a request and returns the open connection without reading the response (disconnect tests).
fn send_only(addr: &str, body: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).unwrap();
    let req = format!(
        "POST /v1/decisions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    s
}

fn http_blocking(addr: &str, method: &str, path: &str, body: &str) -> Resp {
    let mut s = TcpStream::connect(addr).unwrap();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    s.write_all(body.as_bytes()).unwrap();
    read_resp(s)
}

/// Sends raw request bytes (chunked bodies, incomplete bodies) and reads the response.
async fn raw_http(addr: &str, req: Vec<u8>) -> Resp {
    let addr = addr.to_string();
    tokio::task::spawn_blocking(move || {
        let mut s = TcpStream::connect(&addr).unwrap();
        s.write_all(&req).unwrap();
        read_resp(s)
    })
    .await
    .unwrap()
}

fn read_resp(mut s: TcpStream) -> Resp {
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).unwrap();
    let text = String::from_utf8(buf).unwrap();
    let (head, rest) = text.split_once("\r\n\r\n").unwrap();
    let mut lines = head.lines();
    let status: u16 = lines.next().unwrap().split(' ').nth(1).unwrap().parse().unwrap();
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    let body = serde_json::from_str(rest).unwrap_or(Value::Null);
    Resp { status, headers, body, raw: rest.to_string() }
}

fn cfg() -> ServerConfig {
    ServerConfig::default()
}

fn noul_request(names: &[String], state: &str) -> Value {
    let q: serde_json::Map<String, Value> =
        names.iter().map(|n| (n.clone(), json!({"type": "noul", "instructions": format!("Is {n} true?")}))).collect();
    json!({"model": server::DEFAULT_MODEL_NAME, "state": state, "questions": q})
}

fn names(prefix: &str, n: usize) -> Vec<String> {
    (0..n).map(|i| format!("{prefix}{i:03}")).collect()
}

fn err_msg(r: &Resp) -> &str {
    r.body["error"]["message"].as_str().unwrap_or_else(|| panic!("no error body: {}", r.raw))
}

fn assert_err(r: &Resp, status: u16, kind: &str, msg_part: &str) {
    assert_eq!(r.status, status, "{}", r.raw);
    assert_eq!(r.body["error"]["type"], kind, "{}", r.raw);
    assert_eq!(r.body["error"]["code"], status, "{}", r.raw);
    assert!(err_msg(r).contains(msg_part), "{:?} does not contain {msg_part:?}", err_msg(r));
}

// ---- schema / usage fixtures -------------------------------------------------------------------------------

/// Every small golden accuracy case through `/v1/decisions` (with `model` added, as hosted clients send it):
/// usage counts the golden prepared reads, and the answers are `Question.answer` of the mock's logits.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn golden_cases_usage_and_answers() {
    let Some(srv) = TestServer::start(cfg(), MockExecutor::new(32768)).await else { return };
    let sep = preparer().unwrap().settings.state_end_token_id;
    let mut n = 0;
    for entry in std::fs::read_dir(td().join("cases")).unwrap() {
        let path = entry.unwrap().path();
        let case = read_json(&path);
        let name = case["name"].as_str().unwrap();
        let prepared = td().join("prepared").join(format!("{name}.json"));
        if case["layout"] != "accuracy" || case.get("generator").is_some() || !prepared.exists() {
            continue;
        }
        let Some(mut req) = case["request"].as_object().cloned() else { continue };
        let golden = read_json(&prepared);
        if let Some(err) = golden.get("error").and_then(Value::as_str) {
            if name == "err_model_field" {
                // Upstream rejects `model`; the server strips it and checks it against the served names.
                let r = srv.post("/v1/decisions", &Value::Object(req.clone()).to_string()).await;
                assert_err(&r, 404, "NotFoundError", "The model `nvidia/x` does not exist. Valid aliases: ");
                assert_eq!(r.body["error"]["param"], "model");
                continue;
            }
            req.insert("model".into(), json!(server::DEFAULT_MODEL_NAME));
            let r = srv.post("/v1/decisions", &Value::Object(req).to_string()).await;
            assert_eq!(r.status, 400, "{name}: {}", r.raw);
            assert_eq!(err_msg(&r), err, "{name}");
            assert_eq!(r.body["error"]["type"], "BadRequestError");
            n += 1;
            continue;
        }
        if req.contains_key("model") {
            continue;
        }
        req.insert("model".into(), json!(server::DEFAULT_MODEL_NAME));
        let r = srv.post("/api/v1/decisions", &Value::Object(req).to_string()).await;
        assert_eq!(r.status, 200, "{name}: {}", r.raw);
        let reads = golden["reads"].as_array().unwrap();
        let lens: Vec<usize> = reads.iter().map(|r| r["ids"].as_array().unwrap().len()).collect();
        let total: usize = lens.iter().sum();
        let u = &r.body["usage"];
        assert_eq!(u["input_tokens"], total, "{name}");
        assert_eq!(u["total_tokens"], total, "{name}");
        assert_eq!(u["output_tokens"], 0);
        assert_eq!(u["reads"], reads.len());
        let ids0: Vec<u64> = reads[0]["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
        let s = sep.and_then(|s| ids0.iter().position(|&t| t == s as u64)).map_or(0, |i| i + 1);
        assert_eq!(u["unique_input_tokens"], total - s * (reads.len() - 1), "{name}");
        assert_eq!(r.body["object"], "decision");
        assert_eq!(r.body["model"], server::DEFAULT_MODEL_NAME);
        assert!(r.body["id"].as_str().unwrap().starts_with("decision-"));
        for k in ["x-grout-queue-ms", "x-grout-service-ms", "x-grout-prepare-ms", "x-grout-total-ms"] {
            assert!(r.headers.contains_key(k), "{k}");
        }
        // Answers: request order, Question.answer of the mock logits of each golden read.
        let answers = r.body["answers"].as_object().unwrap();
        let qnames: Vec<&str> = case["request"]["questions"].as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(answers.keys().map(String::as_str).collect::<Vec<_>>(), qnames, "{name}");
        for (read, (qname, got)) in reads.iter().zip(answers) {
            let pq = &read["questions"][0];
            let n_opt = pq["label_ids"].as_array().unwrap().len();
            let len = read["ids"].as_array().unwrap().len();
            let logits: Vec<f32> = (0..n_opt).map(|j| -(j as f32) * 0.5 + (len % 7) as f32 * 0.1).collect();
            let kind = grout::nemotron_decision::prompt::QuestionType::parse(pq["type"].as_str().unwrap()).unwrap();
            let opts: Vec<String> = pq["options"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().into()).collect();
            let desc: Vec<Value> = pq["descriptions"].as_array().unwrap().clone();
            let p: Vec<f64> = answer::option_probabilities(&logits, 1.0).into_iter().map(f64::from).collect();
            let want = answer::answer_from_probabilities(kind, &opts, &desc, &p).to_transformers_json();
            assert_eq!(&want, got, "{name}/{qname}");
            // Key order is part of the contract (transformers dict order).
            let keys: Vec<&String> = got.as_object().unwrap().keys().collect();
            let want_keys: Vec<&String> = want.as_object().unwrap().keys().collect();
            assert_eq!(keys, want_keys);
        }
        n += 1;
    }
    assert!(n >= 40, "only {n} cases ran");
    srv.wait_idle().await;
}

/// The model-card pipeline example end to end, with fixed logits per question (exact transformers answers).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn decisions_response_fixture() {
    let mut mock = MockExecutor::new(32768);
    let table: HashMap<&str, Vec<f32>> =
        [("team", vec![0.0, 2.0]), ("urgent", vec![-1.0, 1.0]), ("severity", vec![0.5, 1.0, 3.0])].into();
    let table: HashMap<String, Vec<f32>> = table.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    mock.logits = Arc::new(move |r: &PreparedRead| {
        r.questions.iter().map(|q| table.get(&q.name).cloned().unwrap_or_else(|| default_logits(r).remove(0))).collect()
    });
    let Some(srv) = TestServer::start(cfg(), mock).await else { return };
    let case = read_json(&td().join("cases/card_pipeline.json"));
    let mut req = case["request"].clone();
    req["model"] = json!("nemotron_decision_8b_nvfp4x");
    let r = srv.post("/v1/decisions", &req.to_string()).await;
    assert_err(&r, 404, "NotFoundError", "nemotron_decision_8b_nvfp4x");
    req["model"] = json!(server::DEFAULT_MODEL_NAME);
    let r = srv.post("/v1/decisions", &req.to_string()).await;
    assert_eq!(r.status, 200, "{}", r.raw);
    let p = |l: &[f32]| -> Vec<f64> { answer::option_probabilities(l, 1.0).into_iter().map(f64::from).collect() };
    let pt = p(&[0.0, 2.0]);
    let a = &r.body["answers"];
    assert_eq!(a["team"]["type"], "choice");
    assert_eq!(a["team"]["choice"], "operations");
    assert!((a["team"]["confidence"].as_f64().unwrap() - (pt[1] - 0.5) / 0.5).abs() < 1e-12);
    assert_eq!(a["team"]["probabilities"]["billing"].as_f64().unwrap(), pt[0]);
    let pu = p(&[-1.0, 1.0]);
    assert_eq!(a["urgent"], json!({"type": "noul", "noul": pu[1]}));
    let ps = p(&[0.5, 1.0, 3.0]);
    assert_eq!(a["severity"]["score"].as_f64().unwrap(), answer::py_sum([ps[1], 2.0 * ps[2]]));
    assert_eq!(a["severity"]["legend"], case["request"]["questions"]["severity"]["criteria"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, v)| (i.to_string(), v.clone()))
        .collect::<serde_json::Map<String, Value>>()
        .into_iter()
        .collect::<Value>());
    srv.wait_idle().await;
}

/// `/v1/systemone` answers match vLLM's `QuestionType.answer` (fixture generated in the vLLM image).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn systemone_vllm_fixture() {
    let fx = read_json(&td().join("server/systemone_vllm.json"));
    let cases = fx["answers"].as_array().unwrap().clone();
    let mut table: HashMap<String, Vec<f32>> = HashMap::new();
    for c in &cases {
        let probs: Vec<f32> =
            c["probs_option_order"].as_array().unwrap().iter().map(|v| (v.as_f64().unwrap() as f32).ln()).collect();
        table.insert(c["name"].as_str().unwrap().into(), probs);
    }
    let mut mock = MockExecutor::new(32768);
    mock.logits = Arc::new(move |r: &PreparedRead| r.questions.iter().map(|q| table[&q.name].clone()).collect());
    let Some(srv) = TestServer::start(cfg(), mock).await else { return };
    let mut questions = serde_json::Map::new();
    for c in &cases {
        let mut q = json!({"type": c["type"], "instructions": "instructions"});
        if !c["criteria"].is_null() {
            q["criteria"] = c["criteria"].clone();
        }
        questions.insert(c["name"].as_str().unwrap().into(), q);
    }
    let body = json!({"model": server::DEFAULT_MODEL_NAME, "state": {"ticket": "x"}, "questions": questions,
                      "request_id": "abc", "priority": 5, "cache_salt": "salt", "joint": false,
                      "read_kwargs": {"decision_attention_layout": "state_sees_own_question"}, "images": [],
                      "instructions": null, "chat_template_kwargs": {}});
    let r = srv.post("/v1/systemone", &body.to_string()).await;
    assert_eq!(r.status, 200, "{}", r.raw);
    assert_eq!(r.body["id"], "decision-abc");
    assert_eq!(r.body["object"], "structured_decision");
    assert_eq!(r.body["joint"], Value::Null);
    let keys: Vec<&String> = r.body.as_object().unwrap().keys().collect();
    assert_eq!(keys, ["id", "object", "created", "model", "answers", "usage", "diagnostics", "joint"]);
    let u = r.body["usage"].as_object().unwrap();
    assert_eq!(u.keys().collect::<Vec<_>>(), ["input_tokens", "output_tokens"]);
    for c in &cases {
        let name = c["name"].as_str().unwrap();
        let got = &r.body["answers"][name];
        let want = &c["answer"];
        let gk: Vec<&String> = got.as_object().unwrap().keys().collect();
        let wk: Vec<&String> = want.as_object().unwrap().keys().collect();
        assert_eq!(gk, wk, "{name}: key order");
        close_json(got, want, 1e-6, name);
        assert_eq!(r.body["diagnostics"][name], json!({"label_mass": 1.0, "argmax_is_label": true}));
    }
    srv.wait_idle().await;
}

/// Shared-state (packed, P5) layouts through `read_kwargs` on both routes: one read per request, the state
/// counted once in `usage`, same answers as the accuracy layout for layout-independent logits.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn packed_layouts_via_read_kwargs() {
    let fx = read_json(&td().join("server/systemone_vllm.json"));
    let cases = fx["answers"].as_array().unwrap().clone();
    let mut table: HashMap<String, Vec<f32>> = HashMap::new();
    for c in &cases {
        let probs: Vec<f32> =
            c["probs_option_order"].as_array().unwrap().iter().map(|v| (v.as_f64().unwrap() as f32).ln()).collect();
        table.insert(c["name"].as_str().unwrap().into(), probs);
    }
    let mut mock = MockExecutor::new(32768);
    mock.logits = Arc::new(move |r: &PreparedRead| r.questions.iter().map(|q| table[&q.name].clone()).collect());
    let Some(srv) = TestServer::start(cfg(), mock).await else { return };
    let mut questions = serde_json::Map::new();
    for c in &cases {
        let mut q = json!({"type": c["type"], "instructions": "instructions"});
        if !c["criteria"].is_null() {
            q["criteria"] = c["criteria"].clone();
        }
        questions.insert(c["name"].as_str().unwrap().into(), q);
    }
    let state = json!({"ticket": "a long enough ticket text to have a state"});
    let acc = srv.post("/v1/decisions", &json!({"state": state, "questions": questions}).to_string()).await;
    assert_eq!(acc.status, 200, "{}", acc.raw);
    for layout in ["state_sees_no_questions", "state_sees_all_questions"] {
        let body = json!({"state": state, "questions": questions, "read_kwargs": {"decision_attention_layout": layout}});
        let r = srv.post("/v1/decisions", &body.to_string()).await;
        assert_eq!(r.status, 200, "{layout}: {}", r.raw);
        close_json(&r.body["answers"], &acc.body["answers"], 1e-6, layout);
        let u = &r.body["usage"];
        assert_eq!(u["reads"], 1, "{layout}");
        assert_eq!(u["input_tokens"], u["unique_input_tokens"], "{layout}: a packed read counts its state once");
        assert_eq!(u["unique_input_tokens"], acc.body["usage"]["unique_input_tokens"], "{layout}");
        let r = srv.post("/v1/systemone", &body.to_string()).await;
        assert_eq!(r.status, 200, "{layout} systemone: {}", r.raw);
        assert_eq!(r.body["usage"]["input_tokens"], u["input_tokens"]);
    }
    srv.wait_idle().await;
}

fn close_json(got: &Value, want: &Value, tol: f64, ctx: &str) {
    match (got, want) {
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            assert!((a - b).abs() <= tol, "{ctx}: {a} vs {b}");
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.len(), b.len(), "{ctx}");
            for (k, v) in b {
                close_json(&a[k], v, tol, &format!("{ctx}.{k}"));
            }
        }
        _ => assert_eq!(got, want, "{ctx}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn envelope_errors() {
    let mut c = cfg();
    c.limits.max_body_bytes = 4096;
    let Some(srv) = TestServer::start(c, MockExecutor::new(32768)).await else { return };
    let ok_q = json!({"q": {"type": "noul", "instructions": "?"}});
    let r = srv.post("/v1/decisions", "{not json").await;
    assert_err(&r, 400, "BadRequestError", "invalid JSON body");
    let r = srv.post("/v1/decisions", "[1, 2]").await;
    assert_err(&r, 400, "BadRequestError", "must be a JSON object");
    let r = srv.post("/v1/decisions", &json!({"model": 3, "state": "x", "questions": ok_q}).to_string()).await;
    assert_err(&r, 400, "BadRequestError", "model must be a string");
    // Python int range: serde_json would silently make this a float.
    let r = srv.post("/v1/decisions", r#"{"state": 123456789012345678901234567890, "questions": {"q": {"type": "noul", "instructions": "?"}}}"#).await;
    assert_eq!(r.status, 400, "{}", r.raw);
    let r = srv
        .post("/v1/decisions", &json!({"model": "", "input": "x", "questions": [{"type": "predicate", "instructions": "?"}]}).to_string())
        .await;
    assert_err(&r, 400, "BadRequestError", "OpenAI Decisions");
    let r = srv.post("/v1/decisions", &json!({"state": "x", "questions": ok_q, "joint": false}).to_string()).await;
    assert_err(&r, 400, "BadRequestError", "Unsupported request fields: ['joint']; this checkpoint accepts text decisions");
    let big = json!({"state": "x".repeat(5000), "questions": ok_q}).to_string();
    let r = srv.post("/v1/decisions", &big).await;
    assert_err(&r, 413, "PayloadTooLargeError", "max_body_bytes=4096");
    // The same body chunked (no Content-Length): refused while streaming, still a 413 (review 3.4: pin it).
    let raw = format!(
        "POST /v1/decisions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\
         Connection: close\r\n\r\n{}",
        big.as_bytes().chunks(1000).map(|c| format!("{:x}\r\n{}\r\n", c.len(), std::str::from_utf8(c).unwrap())).collect::<String>()
            + "0\r\n\r\n"
    );
    let r = raw_http(&srv.addr, raw.into_bytes()).await;
    assert_err(&r, 413, "PayloadTooLargeError", "max_body_bytes=4096");
    // A chunked body under the limit is read whole and reaches the JSON parser (no read may run in this test).
    let small = "{not json";
    let raw = format!(
        "POST /v1/decisions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\
         Connection: close\r\n\r\n{:x}\r\n{small}\r\n0\r\n\r\n",
        small.len()
    );
    let r = raw_http(&srv.addr, raw.into_bytes()).await;
    assert_err(&r, 400, "BadRequestError", "invalid JSON body");
    // systemone envelope.
    let so = |extra: Value| {
        let mut b = json!({"state": "x", "questions": ok_q});
        for (k, v) in extra.as_object().unwrap() {
            b[k] = v.clone();
        }
        b.to_string()
    };
    for (extra, part) in [
        (json!({"joint": true}), "joint: this model reads each question on its own"),
        (json!({"joint": 1}), "joint must be a boolean"),
        (json!({"instructions": "be brief"}), "takes no instructions or chat_template_kwargs"),
        (json!({"chat_template_kwargs": {"a": 1}}), "takes no instructions or chat_template_kwargs"),
        (json!({"images": ["http://x/y.png"]}), "this model does not take image inputs"),
        (json!({"audio": ["a"]}), "this model does not take audio inputs"),
        (json!({"read_kwargs": {"decision_attention_layout": "x"}}), "not 'x'"),
        (json!({"read_kwargs": {"foo": 1}}), "this model takes decision_attention_layout, not ['foo']"),
        (json!({"bogus": 1}), "Unsupported request fields: ['bogus']"),
        (json!({"request_id": 5}), "request_id must be a string"),
        (json!({"priority": "high"}), "priority must be an integer"),
    ] {
        let r = srv.post("/v1/systemone", &so(extra.clone())).await;
        assert_err(&r, 400, "BadRequestError", part);
    }
    let r = srv.post("/v1/systemone", &json!({"questions": ok_q}).to_string()).await;
    assert_err(&r, 400, "BadRequestError", "state is required");
    let r = srv.post("/v1/systemone", &json!({"state": 1, "questions": {}}).to_string()).await;
    assert_err(&r, 400, "BadRequestError", "questions: needs at least one question");
    let r = srv.post("/v1/systemone", &json!({"state": 1, "questions": []}).to_string()).await;
    assert_err(&r, 400, "BadRequestError", "questions must be an object");
    // Upstream question errors keep upstream's text on systemone too.
    let r = srv.post("/v1/systemone", &json!({"state": 1, "questions": {"q": {"type": "maybe", "instructions": 1}}}).to_string()).await;
    assert_err(&r, 400, "BadRequestError", "q: type must be choice, noul, or score, and instructions is required");
    // models / health.
    let r = srv.get("/v1/models").await;
    assert_eq!(r.status, 200);
    assert_eq!(r.body["data"][0]["id"], server::DEFAULT_MODEL_NAME);
    assert_eq!(r.body["data"][0]["max_model_len"], 32768);
    let r = srv.get("/health").await;
    assert_eq!(r.status, 200);
    assert_eq!(r.body["status"], "ok");
    assert_eq!(srv.mock.prewarm_calls.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert!(srv.reads().is_empty(), "no read may run for rejected requests");
    srv.wait_idle().await;
}

// ---- limits -------------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn request_limits() {
    let mut c = cfg();
    c.limits.max_request_tokens = 2000;
    c.limits.max_request_attention = 300u128 * 300 * 4;
    c.limits.max_questions = 8;
    let Some(srv) = TestServer::start(c, MockExecutor::new(1024)).await else { return };
    // Per-read limit: the executor's max_seq (1024) clamps max_read_tokens.
    let long = noul_request(&names("q", 1), &"word ".repeat(1500));
    let r = srv.post("/v1/decisions", &long.to_string()).await;
    assert_err(&r, 400, "BadRequestError", "tokens exceed max_input_tokens=1024 of this server; input is not truncated");
    assert!(err_msg(&r).starts_with("q000: "), "{}", err_msg(&r));
    // Question count limit below the checkpoint's 512 uses upstream's text.
    let r = srv.post("/v1/decisions", &noul_request(&names("q", 9), "s").to_string()).await;
    assert_err(&r, 400, "BadRequestError", "questions must contain 1–8 named questions");
    // Aggregate tokens: 8 reads of ~300 tokens > 2000.
    let st = "alpha ".repeat(180);
    let r = srv.post("/v1/decisions", &noul_request(&names("q", 8), &st).to_string()).await;
    assert_err(&r, 400, "BadRequestError", "more than max_request_tokens=2000");
    // Attention cost: 5 reads of ~300 tokens: Σ len² > 4·300² but Σ len < 2000.
    let r = srv.post("/v1/decisions", &noul_request(&names("q", 5), &st).to_string()).await;
    assert_err(&r, 400, "BadRequestError", "more than max_request_attention=360000");
    // Limits are checked on the read shapes before the per-question copies of the state are built (exact counts).
    let big = "omega ".repeat(800); // ~4.8 KB serialized, ~800 tokens, fits one read
    let r = srv.post("/v1/decisions", &noul_request(&names("q", 3), &big).to_string()).await;
    assert_err(&r, 400, "BadRequestError", "over 3 reads, more than max_request_tokens=2000");
    // Within limits.
    let r = srv.post("/v1/decisions", &noul_request(&names("q", 2), "short").to_string()).await;
    assert_eq!(r.status, 200, "{}", r.raw);
    assert_eq!(srv.reads().len(), 2, "rejected requests must not reach the executor");
    srv.wait_idle().await;
}

// ---- saturation ---------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn saturation_429_and_recovery() {
    let mut c = cfg();
    c.sched.max_active_requests = 2;
    c.sched.max_pending_reads = 6;
    let Some(srv) = TestServer::start(c, MockExecutor::new(4096).with_delay(Duration::from_millis(150))).await else {
        return;
    };
    let srv = Arc::new(srv);
    // More reads than the pending-read budget can ever hold -> 429 without queueing.
    let r = srv.post("/v1/decisions", &noul_request(&names("big", 7), "s").to_string()).await;
    assert_err(&r, 429, "TooManyRequestsError", "max_pending_reads=6");
    assert_eq!(r.headers.get("retry-after").map(String::as_str), Some("1"));
    // Two requests occupy both active slots; a third is refused immediately.
    let mut hs = Vec::new();
    for p in ["a", "b"] {
        let s = srv.clone();
        let body = noul_request(&names(p, 3), "s").to_string();
        hs.push(tokio::spawn(async move { s.post("/v1/decisions", &body).await }));
    }
    let t0 = Instant::now();
    loop {
        if srv.state.scheduler.stats().counters.queued_requests == 2 {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(5));
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let t = Instant::now();
    let r = srv.post("/v1/decisions", &noul_request(&names("c", 1), "s").to_string()).await;
    assert_err(&r, 429, "TooManyRequestsError", "max_active_requests=2");
    assert!(t.elapsed() < Duration::from_millis(100), "a full server must reject at once");
    for h in hs {
        assert_eq!(h.await.unwrap().status, 200);
    }
    srv.wait_idle().await;
    // Capacity is back.
    let r = srv.post("/v1/decisions", &noul_request(&names("c", 1), "s").to_string()).await;
    assert_eq!(r.status, 200, "{}", r.raw);
    let st = srv.state.scheduler.stats();
    assert_eq!(st.totals.rejected_full, 2);
    srv.wait_idle().await;
}

// ---- deadlines ----------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn request_deadline_504() {
    let mut c = cfg();
    c.limits.request_timeout = Duration::from_millis(500);
    let mut mock = MockExecutor::new(4096).with_delay(Duration::from_millis(200));
    mock.layers = 10;
    let Some(srv) = TestServer::start(c, mock).await else { return };
    let t = Instant::now();
    let r = srv.post("/v1/decisions", &noul_request(&names("d", 6), "s").to_string()).await;
    assert_err(&r, 504, "GatewayTimeoutError", "request_timeout");
    assert!(t.elapsed() < Duration::from_millis(800), "deadline must stop the request mid-read: {:?}", t.elapsed());
    srv.wait_idle().await;
    let reads = srv.reads();
    assert_eq!(reads.iter().filter(|r| r.outcome == MockOutcome::Done).count(), 2);
    let last = reads.last().unwrap();
    assert_eq!(last.outcome, MockOutcome::Cancelled, "the third read stops between layers");
    assert!(last.layers_run < 10);
    srv.wait_idle().await;
    assert_eq!(srv.state.scheduler.stats().totals.request_timeouts, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queue_deadline_503() {
    let mut c = cfg();
    c.sched.queue_timeout = Duration::from_millis(150);
    let mut mock = MockExecutor::new(4096).with_delay(Duration::from_millis(1000));
    mock.layers = 1; // a short read: not interruptible once started
    let Some(srv) = TestServer::start(c, mock).await else { return };
    let srv = Arc::new(srv);
    let s = srv.clone();
    let first = tokio::spawn(async move { s.post("/v1/decisions", &noul_request(&names("first", 1), "s").to_string()).await });
    tokio::time::sleep(Duration::from_millis(50)).await;
    let t = Instant::now();
    let r = srv.post("/v1/decisions", &noul_request(&names("second", 2), "s").to_string()).await;
    assert_err(&r, 503, "ServiceUnavailableError", "queue_timeout");
    assert_eq!(r.headers.get("retry-after").map(String::as_str), Some("1"));
    // Answered at the queue deadline, not when the busy worker gets to it.
    assert!(t.elapsed() < Duration::from_millis(600), "queue timeout answered late: {:?}", t.elapsed());
    assert_eq!(first.await.unwrap().status, 200);
    srv.wait_idle().await;
    assert!(srv.reads().iter().all(|r| r.question.starts_with("first")), "the timed-out request never ran");
    assert_eq!(srv.state.scheduler.stats().totals.queue_timeouts, 1);
}

/// The request deadline is answered on time even while the worker runs an uninterruptible read.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn request_deadline_while_worker_busy() {
    let mut c = cfg();
    c.limits.request_timeout = Duration::from_millis(300);
    let mut mock = MockExecutor::new(4096).with_delay(Duration::from_millis(1000));
    mock.layers = 1;
    let Some(srv) = TestServer::start(c, mock).await else { return };
    let t = Instant::now();
    let r = srv.post("/v1/decisions", &noul_request(&names("slow", 2), "s").to_string()).await;
    assert_err(&r, 504, "GatewayTimeoutError", "request_timeout");
    assert!(t.elapsed() < Duration::from_millis(700), "{:?}", t.elapsed());
    srv.wait_idle().await;
    let reads = srv.reads();
    assert_eq!(reads.len(), 1, "the second read never starts");
    assert_eq!(srv.state.scheduler.stats().totals.request_timeouts, 1);
}

// ---- disconnect ---------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disconnect_cancels_remaining_reads() {
    let mut mock = MockExecutor::new(4096).with_delay(Duration::from_millis(200));
    mock.layers = 20;
    let Some(srv) = TestServer::start(cfg(), mock).await else { return };
    let body = noul_request(&names("gone", 10), "s").to_string();
    let s = send_only(&srv.addr, &body);
    tokio::time::sleep(Duration::from_millis(300)).await; // inside the second read
    drop(s);
    srv.wait_idle().await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let reads = srv.reads();
    let done = reads.iter().filter(|r| r.outcome == MockOutcome::Done).count();
    assert!(done <= 2, "reads kept running after the disconnect: {done} done");
    assert_eq!(reads.last().unwrap().outcome, MockOutcome::Cancelled, "the running read stops between layers");
    assert!(reads.len() < 10);
    assert_eq!(srv.state.scheduler.stats().totals.cancelled, 1);
    // The worker is free for the next client.
    let r = srv.post("/v1/decisions", &noul_request(&names("next", 1), "s").to_string()).await;
    assert_eq!(r.status, 200);
    srv.wait_idle().await;
}

// ---- fairness and ordering ----------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn round_robin_fairness_and_ordering() {
    let mut mock = MockExecutor::new(4096).with_delay(Duration::from_millis(40));
    // Logits encode the question: option 1 wins for names ending in an odd digit.
    mock.logits = Arc::new(|r: &PreparedRead| {
        r.questions
            .iter()
            .map(|q| {
                let odd = q.name.as_bytes().last().unwrap() % 2 == 1;
                if odd { vec![0.0, 3.0] } else { vec![3.0, 0.0] }
            })
            .collect()
    });
    let Some(srv) = TestServer::start(cfg(), mock).await else { return };
    let srv = Arc::new(srv);
    let s = srv.clone();
    let long_names = names("long", 16);
    let ln = long_names.clone();
    let long = tokio::spawn(async move {
        let t = Instant::now();
        let r = s.post("/v1/decisions", &noul_request(&ln, "s").to_string()).await;
        (r, t.elapsed())
    });
    tokio::time::sleep(Duration::from_millis(60)).await;
    let t = Instant::now();
    let short = srv.post("/v1/decisions", &noul_request(&names("short", 1), "s").to_string()).await;
    let short_wall = t.elapsed();
    assert_eq!(short.status, 200, "{}", short.raw);
    let (long_r, long_wall) = long.await.unwrap();
    assert_eq!(long_r.status, 200);
    // The short request waits for at most the read in flight plus one more, not the 16-read request.
    assert!(short_wall < Duration::from_millis(200), "short request starved: {short_wall:?}");
    assert!(long_wall > short_wall + Duration::from_millis(300));
    let first_wait: f64 = short.headers["x-grout-first-wait-ms"].parse().unwrap();
    assert!(first_wait < 100.0, "first wait {first_wait} ms");
    let order: Vec<String> = srv.reads().into_iter().map(|r| r.question).collect();
    let pos_short = order.iter().position(|q| q == "short000").unwrap();
    assert!(pos_short <= 3, "short read ran at position {pos_short}: {order:?}");
    // Response ordering and answer mapping survive the interleaving.
    let a = long_r.body["answers"].as_object().unwrap();
    assert_eq!(a.keys().cloned().collect::<Vec<_>>(), long_names);
    for (k, v) in a {
        let odd = k.as_bytes().last().unwrap() % 2 == 1;
        assert_eq!(v["noul"].as_f64().unwrap() > 0.5, odd, "{k}: {v}");
    }
    srv.wait_idle().await;
}

// ---- failures release everything ----------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_errors_release_slots() {
    let mut mock = MockExecutor::new(4096);
    mock.fail_on = Some("bad001".into());
    mock.panic_on = Some("boom000".into());
    let Some(srv) = TestServer::start(cfg(), mock).await else { return };
    let r = srv.post("/v1/decisions", &noul_request(&names("bad", 3), "s").to_string()).await;
    assert_err(&r, 500, "InternalServerError", "mock failure on bad001");
    srv.wait_idle().await;
    let r = srv.post("/v1/systemone", &noul_request(&names("boom", 2), "s").to_string()).await;
    assert_err(&r, 500, "InternalServerError", "executor panicked: mock panic on boom000");
    srv.wait_idle().await;
    // The read after the failing one was skipped; the worker survives the panic.
    let names_run: Vec<String> = srv.reads().into_iter().map(|r| r.question).collect();
    assert_eq!(names_run, ["bad000", "bad001", "boom000"]);
    let r = srv.post("/v1/decisions", &noul_request(&names("ok", 2), "s").to_string()).await;
    assert_eq!(r.status, 200, "{}", r.raw);
    let h = srv.get("/health").await;
    assert_eq!(h.status, 200);
    assert_eq!(h.body["scheduler"]["totals"]["engine_errors"], 2);
    assert_eq!(h.body["scheduler"]["counters"]["active_requests"], 0);
    assert_eq!(h.body["scheduler"]["counters"]["pending_tokens"], 0);
    srv.wait_idle().await;
}

/// Many concurrent requests with mixed outcomes: every slot and pending token comes back.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn concurrent_mix_releases_memory() {
    let mut c = cfg();
    c.sched.max_active_requests = 16;
    c.limits.request_timeout = Duration::from_millis(400);
    let Some(srv) = TestServer::start(c, MockExecutor::new(4096).with_delay(Duration::from_millis(5))).await else {
        return;
    };
    let srv = Arc::new(srv);
    let mut hs = Vec::new();
    for i in 0..40 {
        let s = srv.clone();
        hs.push(tokio::spawn(async move {
            let body = match i % 4 {
                0 => noul_request(&names(&format!("r{i}_"), 3), "state").to_string(),
                1 => "{broken".to_string(),
                2 => noul_request(&names(&format!("r{i}_"), 1), "s").to_string(),
                _ => noul_request(&names(&format!("r{i}_"), 30), "long").to_string(),
            };
            if i % 10 == 9 {
                // Disconnect mid-request.
                let st = send_only(&s.addr, &body);
                tokio::time::sleep(Duration::from_millis(20)).await;
                drop(st);
                return 0;
            }
            s.post("/v1/decisions", &body).await.status
        }));
    }
    let mut statuses = Vec::new();
    for h in hs {
        statuses.push(h.await.unwrap());
    }
    assert!(statuses.iter().all(|s| [0, 200, 400, 429, 504].contains(s)), "{statuses:?}");
    assert!(statuses.contains(&200));
    srv.wait_idle().await;
    let st = srv.state.scheduler.stats();
    assert!(st.worker_alive);
    eprintln!("{st:?}");
}

// ---- review round: state machine races, worker death, shutdown, end-to-end deadline ----------------------------

/// Review 1.2: the queue timeout and the first read's start are one CAS on one atomic, so exactly one side wins;
/// likewise the request deadline and completion.
#[test]
fn cancel_token_transitions_are_exclusive() {
    use grout::nemotron_decision::server::scheduler::CancelReason;
    use std::sync::Barrier;
    for i in 0..2000 {
        let t = CancelToken::new(None);
        let b = Arc::new(Barrier::new(2));
        let (t2, b2) = (t.clone(), b.clone());
        let h = std::thread::spawn(move || {
            b2.wait();
            t2.cancel_queued()
        });
        b.wait();
        let started = t.try_start();
        let queued = h.join().unwrap();
        assert!(started.is_ok() != queued, "iteration {i}: start {started:?} vs queue timeout {queued}");
        if queued {
            assert_eq!(started, Err(CancelReason::QueueTimeout));
            assert_eq!(t.reason(), Some(CancelReason::QueueTimeout));
            assert!(!t.started());
        } else {
            assert!(t.started());
            assert!(!t.cancel_queued(), "no queue timeout once started");
            // Completion vs request deadline: exactly one wins too.
            let b = Arc::new(Barrier::new(2));
            let (t2, b2) = (t.clone(), b.clone());
            let h = std::thread::spawn(move || {
                b2.wait();
                t2.expire()
            });
            b.wait();
            let done = t.complete();
            let expired = h.join().unwrap();
            assert!(done.is_ok() != expired, "iteration {i}: complete {done:?} vs expire {expired}");
            assert_eq!(t.is_cancelled(), expired);
        }
    }
    // Disconnect after completion changes nothing; before it, completion reports the cancel.
    let t = CancelToken::new(None);
    t.try_start().unwrap();
    t.complete().unwrap();
    t.cancel();
    assert_eq!(t.reason(), None);
    let t = CancelToken::new(None);
    t.try_start().unwrap();
    t.cancel();
    assert_eq!(t.complete(), Err(CancelReason::Cancelled));
    let t = CancelToken::new(None);
    t.cancel();
    assert_eq!(t.try_start(), Err(CancelReason::Cancelled), "a settled token never starts");
}

fn one_read(p: &Preparer, name: &str) -> PreparedRead {
    let req = json!({"state": "s", "questions": {name: {"type": "noul", "instructions": "?"}}});
    p.prepare(&req, None).unwrap().pop().unwrap()
}

/// Review 1.2 through the scheduler: a handler's queue timeout racing the worker's start never runs the read and
/// never counts a completion for a request answered 503, and the totals agree with what the clients saw.
#[test]
fn queue_timeout_race_agrees_with_worker() {
    use grout::nemotron_decision::server::scheduler::{SchedError, Scheduler, SchedulerConfig};
    let Some(p) = preparer() else { return };
    let mock = MockExecutor::new(4096);
    let log = mock.log.clone();
    let (sched, _) = Scheduler::start(SchedulerConfig::default(), move || Ok(mock)).unwrap();
    let (mut ok, mut timed_out) = (0u64, 0u64);
    for i in 0..400 {
        let name = format!("r{i:04}");
        let cancel = CancelToken::new(None);
        let rx = sched.reserve().unwrap().submit(vec![one_read(&p, &name)], cancel.clone()).unwrap();
        // Spin a varying while so the cancel lands before, during and after the worker's start.
        for _ in 0..(i % 40) * 50 {
            std::hint::spin_loop();
        }
        let queued = cancel.cancel_queued();
        let r = rx.blocking_recv().unwrap();
        let ran = log.lock().unwrap().iter().any(|m| m.question == name);
        if queued {
            assert_eq!(r.unwrap_err(), SchedError::QueueTimeout, "{name}");
            assert!(!ran, "{name}: the read ran although the handler answered queue_timeout");
            timed_out += 1;
        } else {
            assert!(r.is_ok(), "{name}: {:?}", r.err());
            assert!(ran);
            ok += 1;
        }
    }
    let t = sched.stats().totals;
    assert_eq!((t.completed, t.queue_timeouts), (ok, timed_out));
    eprintln!("{ok} started first, {timed_out} queue timeouts first");
    sched.shutdown_and_join();
}

/// Review 1.2 (deadline half): the handler's request-deadline timer racing the worker's completion of the last
/// read; a 504 answer is never counted as completed, and a completion is never turned into a 504.
#[test]
fn request_deadline_race_agrees_with_worker() {
    use grout::nemotron_decision::server::scheduler::{SchedError, Scheduler, SchedulerConfig};
    let Some(p) = preparer() else { return };
    let mock = MockExecutor::new(4096);
    let (sched, _) = Scheduler::start(SchedulerConfig::default(), move || Ok(mock)).unwrap();
    let (mut ok, mut expired) = (0u64, 0u64);
    for i in 0..400 {
        let cancel = CancelToken::new(None);
        let mut rx = sched.reserve().unwrap().submit(vec![one_read(&p, &format!("d{i:04}"))], cancel.clone()).unwrap();
        for _ in 0..(i % 40) * 50 {
            std::hint::spin_loop();
        }
        // As the handler: the reply may already be there (select picks it), else the timer fires.
        let r = match rx.try_recv() {
            Ok(r) => r,
            Err(_) if cancel.expire() => {
                assert_eq!(rx.blocking_recv().unwrap().unwrap_err(), SchedError::RequestTimeout);
                expired += 1;
                continue;
            }
            Err(_) => rx.blocking_recv().unwrap(),
        };
        assert!(r.is_ok(), "{:?}", r.err());
        ok += 1;
    }
    let t = sched.stats().totals;
    assert_eq!((t.completed, t.request_timeouts), (ok, expired));
    eprintln!("{ok} completed first, {expired} expired first");
    sched.shutdown_and_join();
}

/// A panic payload whose own drop panics: the one way a read's panic escapes the worker's `catch_unwind`.
struct DropBomb;
impl Drop for DropBomb {
    fn drop(&mut self) {
        panic!("panic payload drop bomb");
    }
}

struct BombExecutor(MockExecutor);
impl grout::nemotron_decision::server::ReadExecutor for BombExecutor {
    fn max_seq(&self) -> usize {
        self.0.max_seq
    }
    fn run_read(&mut self, read: &PreparedRead, cancel: &CancelToken) -> anyhow::Result<Vec<Vec<f32>>> {
        let r = self.0.run_read(read, cancel);
        if read.questions[0].name.starts_with("bomb") {
            std::panic::panic_any(DropBomb);
        }
        r
    }
}

/// Review 1.4: when the worker thread dies, `/health` turns 503 with the panic in `worker_error`, the request in
/// flight and the queued ones get 503 right away (not at their deadline), and new requests are refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn worker_death_turns_health_503() {
    let Some(p) = preparer() else { return };
    let mock = MockExecutor::new(4096).with_delay(Duration::from_millis(300));
    let log = mock.log.clone();
    let state = server::start(p, cfg(), move || Ok(BombExecutor(mock))).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    tokio::spawn(async move { axum::serve(listener, router(state)).await.unwrap() });
    assert_eq!(http(&addr, "GET", "/health", "").await.status, 200);
    let t = Instant::now();
    let a = addr.clone();
    let bomb =
        tokio::spawn(async move { http(&a, "POST", "/v1/decisions", &noul_request(&names("bomb", 1), "s").to_string()).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    let a = addr.clone();
    let queued =
        tokio::spawn(async move { http(&a, "POST", "/v1/decisions", &noul_request(&names("later", 1), "s").to_string()).await });
    let (bomb, queued) = (bomb.await.unwrap(), queued.await.unwrap());
    assert_err(&bomb, 503, "ServiceUnavailableError", "");
    assert_err(&queued, 503, "ServiceUnavailableError", "panic payload drop bomb");
    assert!(t.elapsed() < Duration::from_secs(3), "answered at once, not at the deadline: {:?}", t.elapsed());
    let h = http(&addr, "GET", "/health", "").await;
    assert_eq!(h.status, 503, "{}", h.raw);
    assert_eq!(h.body["status"], "unavailable");
    assert_eq!(h.body["scheduler"]["worker_alive"], false);
    let err = h.body["scheduler"]["worker_error"].as_str().unwrap();
    assert!(err.contains("the decision worker panicked: panic payload drop bomb"), "{err}");
    assert_eq!(h.body["scheduler"]["counters"]["active_requests"], 0, "{}", h.raw);
    assert_eq!(h.body["scheduler"]["counters"]["pending_tokens"], 0, "{}", h.raw);
    let r = http(&addr, "POST", "/v1/decisions", &noul_request(&names("after", 1), "s").to_string()).await;
    assert_err(&r, 503, "ServiceUnavailableError", "panic payload drop bomb");
    assert!(log.lock().unwrap().iter().all(|m| m.question.starts_with("bomb")), "nothing ran after the bomb");
}

struct DropFlag(MockExecutor, Arc<std::sync::atomic::AtomicBool>);
impl Drop for DropFlag {
    fn drop(&mut self) {
        self.1.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}
impl grout::nemotron_decision::server::ReadExecutor for DropFlag {
    fn max_seq(&self) -> usize {
        self.0.max_seq
    }
    fn run_read(&mut self, read: &PreparedRead, cancel: &CancelToken) -> anyhow::Result<Vec<Vec<f32>>> {
        self.0.run_read(read, cancel)
    }
}

/// Review 3.1: `shutdown_and_join` waits for the read in flight and for the executor (the CUDA context in the
/// real server) to be dropped on the worker thread; queued requests fail with 503 Unavailable.
#[test]
fn shutdown_joins_worker_after_read_in_flight() {
    use grout::nemotron_decision::server::scheduler::{SchedError, Scheduler, SchedulerConfig};
    let Some(p) = preparer() else { return };
    let mock = MockExecutor::new(4096).with_delay(Duration::from_millis(400));
    let log = mock.log.clone();
    let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let d = dropped.clone();
    let (sched, _) = Scheduler::start(SchedulerConfig::default(), move || Ok(DropFlag(mock, d))).unwrap();
    let running = sched.reserve().unwrap().submit(vec![one_read(&p, "running")], CancelToken::new(None)).unwrap();
    let queued = sched.reserve().unwrap().submit(vec![one_read(&p, "queued")], CancelToken::new(None)).unwrap();
    std::thread::sleep(Duration::from_millis(100));
    let t = Instant::now();
    sched.shutdown_and_join();
    assert!(t.elapsed() >= Duration::from_millis(200), "returned before the read in flight ended: {:?}", t.elapsed());
    assert!(dropped.load(std::sync::atomic::Ordering::SeqCst), "executor not dropped before join returned");
    assert!(running.blocking_recv().unwrap().is_ok(), "the read in flight completes");
    assert!(matches!(queued.blocking_recv().unwrap(), Err(SchedError::Unavailable(_))));
    let names: Vec<String> = log.lock().unwrap().iter().map(|m| m.question.clone()).collect();
    assert_eq!(names, ["running"]);
    let st = sched.stats();
    assert!(!st.worker_alive);
    assert_eq!(st.worker_error, None, "a clean shutdown is not an error");
    assert!(matches!(sched.reserve().map(|_| ()), Err(SchedError::Unavailable(_))));
    sched.shutdown_and_join(); // idempotent
}

/// Review 1.3: `request_timeout` also bounds reading the body (a client stalling it) and gives the active-request
/// slot back.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn request_timeout_covers_slow_body() {
    let mut c = cfg();
    c.limits.request_timeout = Duration::from_millis(300);
    let Some(srv) = TestServer::start(c, MockExecutor::new(4096)).await else { return };
    let req = "POST /v1/decisions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: 1000\r\n\
               Connection: close\r\n\r\n{\"state\": ";
    let t = Instant::now();
    let r = raw_http(&srv.addr, req.as_bytes().to_vec()).await;
    assert_err(&r, 504, "GatewayTimeoutError", "request_timeout");
    assert!(t.elapsed() < Duration::from_millis(900), "{:?}", t.elapsed());
    srv.wait_idle().await;
    assert_eq!(srv.state.scheduler.stats().totals.request_timeouts, 0, "never reached the queue");
    assert!(srv.reads().is_empty());
}

/// Measurement, not a gate: where request preparation time goes at long states (CPU).
/// `cargo test --release --test nemo_server prepare_cost -- --ignored --nocapture`
#[test]
#[ignore = "measurement"]
fn prepare_cost_breakdown() {
    let Some(p) = preparer() else { return };
    let words = "the service report customer said that order was late and team will check status again today ";
    for reps in [500usize, 4000, 32000] {
        let text = words.repeat(reps / 16 + 1);
        let content = format!("{{\"state\": {}", grout::nemotron_decision::pyjson::dumps(&json!(text)));
        let t = Instant::now();
        let ids = p.encode(&text).unwrap();
        let enc = t.elapsed();
        let t = Instant::now();
        let marked = p.mark_control_tokens(&content);
        let mark = t.elapsed();
        let t = Instant::now();
        let _ = p.encode_without_added_tokens(&text).unwrap();
        let enc_raw = t.elapsed();
        let t = Instant::now();
        let r = p.render_tokens(&content, "state").unwrap();
        let render = t.elapsed();
        let req = json!({"state": text, "questions": {"q": {"type": "noul", "instructions": "?"}}});
        let t = Instant::now();
        let reads = p.prepare(&req, None).unwrap();
        let prep = t.elapsed();
        eprintln!(
            "{} tokens ({} bytes): encode {:.1} ms, encode w/o added {:.1} ms, mark_control_tokens {:.1} ms ({} bytes), \
             render_tokens {:.1} ms ({} ids), prepare {:.1} ms ({} ids)",
            ids.len(),
            text.len(),
            enc.as_secs_f64() * 1e3,
            enc_raw.as_secs_f64() * 1e3,
            mark.as_secs_f64() * 1e3,
            marked.len(),
            render.as_secs_f64() * 1e3,
            r.len(),
            prep.as_secs_f64() * 1e3,
            reads[0].ids.len()
        );
    }
}

// ---- multi-read batching (scheduler side, mock executor with `batching`) -------------------------------------

fn batching_mock(delay_ms: u64) -> MockExecutor {
    let mut mock = MockExecutor::new(8192).with_delay(Duration::from_millis(delay_ms));
    mock.batching = true;
    // Logits encode the question: option 1 wins for names ending in an odd digit.
    mock.logits = Arc::new(|r: &PreparedRead| {
        r.questions
            .iter()
            .map(|q| if q.name.as_bytes().last().unwrap() % 2 == 1 { vec![0.0, 3.0] } else { vec![3.0, 0.0] })
            .collect()
    });
    mock
}

fn batch_cfg(max_reads: usize, max_tokens: usize) -> ServerConfig {
    let mut c = cfg();
    c.sched.batch_max_reads = max_reads;
    c.sched.batch_max_tokens = max_tokens;
    c
}

fn assert_parity_answers(r: &Resp, names: &[String]) {
    assert_eq!(r.status, 200, "{}", r.raw);
    let a = r.body["answers"].as_object().unwrap();
    assert_eq!(a.keys().cloned().collect::<Vec<_>>(), names, "answer order");
    for (k, v) in a {
        let odd = k.as_bytes().last().unwrap() % 2 == 1;
        assert_eq!(v["noul"].as_f64().unwrap() > 0.5, odd, "{k}: {v}");
    }
}

/// Concurrent short requests queued behind a running read run together in one forward (bounded by the read and
/// token limits); every request gets its own answers in order, and the accounting returns to zero.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn batching_coalesces_queued_short_reads() {
    let Some(srv) = TestServer::start(batch_cfg(4, 8192), batching_mock(150)).await else { return };
    let srv = Arc::new(srv);
    let mut hs = Vec::new();
    for i in 0..9 {
        let s = srv.clone();
        hs.push(tokio::spawn(async move {
            let n = names(&format!("c{i}_"), 2);
            let r = s.post("/v1/decisions", &noul_request(&n, "s").to_string()).await;
            (n, r)
        }));
        if i == 0 {
            tokio::time::sleep(Duration::from_millis(40)).await; // the first request starts alone
        }
    }
    for h in hs {
        let (n, r) = h.await.unwrap();
        assert_parity_answers(&r, &n);
    }
    srv.wait_idle().await;
    let reads = srv.reads();
    assert_eq!(reads.len(), 18);
    assert!(reads.iter().all(|r| r.batch <= 4), "batch over max_reads");
    let max_batch = reads.iter().map(|r| r.batch).max().unwrap();
    assert_eq!(max_batch, 4, "queued reads were not batched: {:?}", reads.iter().map(|r| r.batch).collect::<Vec<_>>());
    let st = srv.state.scheduler.stats();
    assert!(st.totals.batches >= 3, "{st:?}");
    assert_eq!(st.totals.reads, 18);
    assert_eq!(st.totals.completed, 9);
    // 9 requests x 2 reads at 150 ms per forward: batches of up to 4 need far fewer than 18 forwards.
    let forwards = reads.iter().map(|r| r.start).collect::<std::collections::BTreeSet<_>>().len();
    assert!(forwards <= 7, "{forwards} forwards for 18 reads");
}

/// Batching keeps round-robin fairness: a request with many reads fills batches on its own, but a short request
/// arriving meanwhile joins the next batch (it does not wait for the long request's remaining reads), and the
/// token budget keeps long reads alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn batching_keeps_fairness_and_token_budget() {
    let Some(srv) = TestServer::start(batch_cfg(4, 8192), batching_mock(60)).await else { return };
    let srv = Arc::new(srv);
    let s = srv.clone();
    let long_names = names("long", 16);
    let ln = long_names.clone();
    let long = tokio::spawn(async move { s.post("/v1/decisions", &noul_request(&ln, "s").to_string()).await });
    tokio::time::sleep(Duration::from_millis(80)).await; // inside the long request's second batch
    let t = Instant::now();
    let short = srv.post("/v1/decisions", &noul_request(&names("short", 1), "s").to_string()).await;
    let short_wall = t.elapsed();
    assert_parity_answers(&short, &names("short", 1));
    assert_parity_answers(&long.await.unwrap(), &long_names);
    assert!(short_wall < Duration::from_millis(200), "short request starved: {short_wall:?}");
    let reads = srv.reads();
    // The lone 16-read request runs as batches of 4 of its own reads.
    assert_eq!(reads[0].batch, 4, "{:?}", reads.iter().map(|r| (&r.question, r.batch)).collect::<Vec<_>>());
    let pos_short = reads.iter().position(|r| r.question == "short000").unwrap();
    assert!(pos_short < 12, "short read ran at position {pos_short}");
    srv.wait_idle().await;

    // A token budget below the read length: every read runs alone.
    let len = reads[0].tokens;
    let Some(srv) = TestServer::start(batch_cfg(8, len - 1), batching_mock(5)).await else { return };
    let r = srv.post("/v1/decisions", &noul_request(&names("big", 4), "s").to_string()).await;
    assert_parity_answers(&r, &names("big", 4));
    assert!(srv.reads().iter().all(|r| r.batch == 1));
    assert_eq!(srv.state.scheduler.stats().totals.batches, 0);
    // Exactly two reads fit the budget.
    let Some(srv) = TestServer::start(batch_cfg(8, 2 * len), batching_mock(5)).await else { return };
    let r = srv.post("/v1/decisions", &noul_request(&names("two", 4), "s").to_string()).await;
    assert_parity_answers(&r, &names("two", 4));
    assert!(srv.reads().iter().all(|r| r.batch == 2), "{:?}", srv.reads().iter().map(|r| r.batch).collect::<Vec<_>>());
}

/// A failing or panicking batch is re-run read by read: only the request with the bad read fails, the others in
/// the same batch succeed, and every slot / charge is released.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn batch_failure_falls_back_to_single_reads() {
    for panic in [false, true] {
        let mut mock = batching_mock(100);
        if panic {
            mock.panic_on = Some("bad001".into());
        } else {
            mock.fail_on = Some("bad001".into());
        }
        let Some(srv) = TestServer::start(batch_cfg(8, 8192), mock).await else { return };
        let srv = Arc::new(srv);
        let s = srv.clone();
        let first = tokio::spawn(async move { s.post("/v1/decisions", &noul_request(&names("first", 1), "s").to_string()).await });
        tokio::time::sleep(Duration::from_millis(30)).await;
        let mut hs = Vec::new();
        for prefix in ["ok_a", "bad", "ok_b"] {
            let s = srv.clone();
            hs.push(tokio::spawn(async move {
                (prefix, s.post("/v1/decisions", &noul_request(&names(prefix, 2), "s").to_string()).await)
            }));
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_parity_answers(&first.await.unwrap(), &names("first", 1));
        for h in hs {
            let (prefix, r) = h.await.unwrap();
            if prefix == "bad" {
                let msg = if panic { "mock panic on bad001" } else { "mock failure on bad001" };
                assert_err(&r, 500, "InternalServerError", msg);
            } else {
                assert_parity_answers(&r, &names(prefix, 2));
            }
        }
        srv.wait_idle().await;
        let st = srv.state.scheduler.stats();
        assert!(st.totals.batch_fallbacks >= 1, "{st:?}");
        assert_eq!(st.totals.engine_errors, 1, "{st:?}");
        assert_eq!(st.totals.completed, 3, "{st:?}");
        assert!(st.worker_alive);
    }
}

/// Cancellation and deadlines stay per request inside a batch: a client that disconnects while its read is in a
/// batch does not stop the batch for the others, gets nothing more run, and counts as cancelled; a request whose
/// queue deadline passed is not pulled into a batch.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn batching_cancellation_and_deadlines_per_request() {
    let mut mock = batching_mock(200);
    mock.layers = 20;
    let mut c = batch_cfg(8, 8192);
    c.sched.queue_timeout = Duration::from_millis(100);
    let Some(srv) = TestServer::start(c, mock).await else { return };
    let srv = Arc::new(srv);
    let s = srv.clone();
    let blocker = tokio::spawn(async move { s.post("/v1/decisions", &noul_request(&names("block", 1), "s").to_string()).await });
    tokio::time::sleep(Duration::from_millis(30)).await;
    // Queued behind the blocker for 170 ms > the 100 ms queue timeout: 503, never run.
    let late = srv.post("/v1/decisions", &noul_request(&names("late", 1), "s").to_string()).await;
    assert_err(&late, 503, "ServiceUnavailableError", "");
    assert_parity_answers(&blocker.await.unwrap(), &names("block", 1));
    srv.wait_idle().await;
    assert!(srv.reads().iter().all(|r| r.question != "late000"), "a timed-out request ran");
    assert_eq!(srv.state.scheduler.stats().totals.queue_timeouts, 1);

    // Two requests in one batch (queued behind a blocker); one client leaves during the batch.
    let mut mock = batching_mock(200);
    mock.layers = 20;
    let Some(srv) = TestServer::start(batch_cfg(8, 8192), mock).await else { return };
    let srv = Arc::new(srv);
    let s = srv.clone();
    let blocker = tokio::spawn(async move { s.post("/v1/decisions", &noul_request(&names("block", 1), "s").to_string()).await });
    tokio::time::sleep(Duration::from_millis(30)).await;
    let s = srv.clone();
    let keep = tokio::spawn(async move { s.post("/v1/decisions", &noul_request(&names("keep", 3), "s").to_string()).await });
    tokio::time::sleep(Duration::from_millis(20)).await;
    let gone = send_only(&srv.addr, &noul_request(&names("gone", 6), "s").to_string());
    tokio::time::sleep(Duration::from_millis(250)).await; // inside the keep + gone batch (starts at ~200 ms)
    drop(gone);
    assert_parity_answers(&blocker.await.unwrap(), &names("block", 1));
    assert_parity_answers(&keep.await.unwrap(), &names("keep", 3));
    srv.wait_idle().await;
    let reads = srv.reads();
    let batch: Vec<_> = reads.iter().filter(|r| r.question.starts_with("keep")).collect();
    assert_eq!(batch[0].batch, 8, "keep 3 + gone 5 in one batch: {:?}", reads.iter().map(|r| (&r.question, r.batch)).collect::<Vec<_>>());
    assert!(reads.iter().filter(|r| r.batch == 8).all(|r| r.outcome == MockOutcome::Done), "the batch ran to the end");
    // gone005 (not in the batch) never runs after the disconnect.
    assert!(reads.iter().all(|r| r.question != "gone005"));
    let st = srv.state.scheduler.stats();
    assert_eq!(st.totals.cancelled, 1, "{st:?}");
    assert_eq!(st.totals.completed, 2, "{st:?}");

    // A queued request cancelled before the batch forms is not pulled into it.
    let s = srv.clone();
    let blocker = tokio::spawn(async move { s.post("/v1/decisions", &noul_request(&names("block2_", 1), "s").to_string()).await });
    tokio::time::sleep(Duration::from_millis(30)).await;
    let s = srv.clone();
    let head = tokio::spawn(async move { s.post("/v1/decisions", &noul_request(&names("head", 1), "s").to_string()).await });
    tokio::time::sleep(Duration::from_millis(20)).await;
    let left = send_only(&srv.addr, &noul_request(&names("left", 2), "s").to_string());
    tokio::time::sleep(Duration::from_millis(50)).await;
    drop(left);
    assert_parity_answers(&blocker.await.unwrap(), &names("block2_", 1));
    assert_parity_answers(&head.await.unwrap(), &names("head", 1));
    srv.wait_idle().await;
    assert!(srv.reads().iter().all(|r| !r.question.starts_with("left")), "a cancelled request joined a batch");
    assert_eq!(srv.state.scheduler.stats().totals.cancelled, 2);
}

/// All batching limits and the round-robin under a concurrent mix of request sizes, errors and disconnects: every
/// slot and pending token comes back (as `concurrent_mix_releases_memory`, batching on).
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn batching_concurrent_mix_releases_memory() {
    let mut c = batch_cfg(8, 1024);
    c.sched.max_active_requests = 16;
    c.limits.request_timeout = Duration::from_millis(400);
    let mut mock = batching_mock(5);
    mock.fail_on = Some("r7_001".into());
    let Some(srv) = TestServer::start(c, mock).await else { return };
    let srv = Arc::new(srv);
    let mut hs = Vec::new();
    for i in 0..40 {
        let s = srv.clone();
        hs.push(tokio::spawn(async move {
            let body = match i % 4 {
                0 => noul_request(&names(&format!("r{i}_"), 3), "state").to_string(),
                1 => "{broken".to_string(),
                2 => noul_request(&names(&format!("r{i}_"), 1), "s").to_string(),
                _ => noul_request(&names(&format!("r{i}_"), 30), "long").to_string(),
            };
            if i % 10 == 9 {
                let st = send_only(&s.addr, &body);
                tokio::time::sleep(Duration::from_millis(20)).await;
                drop(st);
                return 0;
            }
            s.post("/v1/decisions", &body).await.status
        }));
    }
    let mut statuses = Vec::new();
    for h in hs {
        statuses.push(h.await.unwrap());
    }
    assert!(statuses.iter().all(|s| [0, 200, 400, 429, 500, 504].contains(s)), "{statuses:?}");
    assert!(statuses.contains(&200));
    srv.wait_idle().await;
    let st = srv.state.scheduler.stats();
    assert!(st.worker_alive);
    assert!(st.totals.batches > 0, "{st:?}");
    let reads = srv.reads();
    // Token budget: no forward over 1024 tokens.
    let mut by_start: std::collections::BTreeMap<Instant, usize> = Default::default();
    for r in &reads {
        *by_start.entry(r.start).or_default() += r.tokens;
    }
    assert!(by_start.values().all(|&t| t <= 1024 || reads.iter().any(|r| r.tokens > 1024)), "{by_start:?}");
    eprintln!("{st:?}");
}
