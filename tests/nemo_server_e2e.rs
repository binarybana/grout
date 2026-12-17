//! Gate 3 end to end (PLAN_NEMOTRON_DECISION.md Phase 3): the real `grout-decision` binary on the GPU answers the
//! golden accuracy cases like the selected-mode reference (`<ref>/<mode>/<case>.json` sidecars written by the P0
//! reference script: `answers` = upstream `Question.answer`).
//!
//! Ignored by default (needs the checkpoint, the reference dumps and the GPU):
//! ```text
//! cargo test --release --test nemo_server_e2e --no-run     # also builds target/release/grout-decision
//! gpu-run -m "nemo server e2e" -M 18 -- target/release/deps/nemo_server_e2e-<hash> --ignored --nocapture --test-threads 1
//! ```
//! Env: `GROUT_NEMO_MODEL` (checkpoint dir), `GROUT_NEMO_REF` (default
//! `/home/jason/src/hf_models/nemotron_decision_ref`), `GROUT_NEMO_REF_MODE` (`dequant_f16` default, or
//! `emulated`; the server runs the matching `--mode`), `GROUT_NEMO_E2E_TOL` (max |Δp|, default from
//! `testdata/nemotron_decision/quant_tolerances.json` `<mode>.option_prob_max_abs.tol`, else 0.005),
//! `GROUT_NEMO_E2E_MAX_SEQ` (default 32768; longer golden cases are skipped).

use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn td() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/nemotron_decision")
}

fn env_or(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.into())
}

/// Mirror of `fill_text` in scripts/decision_prompt_reference.py (as tests/nemo_prompt.rs).
const WORDS: [&str; 64] = [
    "the", "service", "report", "customer", "said", "that", "order", "was", "late", "and", "team", "will", "check",
    "status", "again", "today", "system", "error", "after", "update", "payment", "failed", "for", "account", "user",
    "asked", "about", "refund", "policy", "while", "network", "traffic", "increased", "during", "night", "shift",
    "manager", "approved", "request", "data", "shows", "small", "change", "in", "weekly", "sales", "but", "support",
    "tickets", "remain", "open", "because", "of", "missing", "logs", "from", "server", "cluster", "near", "region",
    "east", "with", "high", "load",
];

fn fill_text(seed: u64, words: usize, tail: usize) -> String {
    let mut x = seed;
    let mut out: Vec<String> = Vec::with_capacity(words);
    for i in 0..words {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut w = WORDS[((x >> 33) % 64) as usize].to_string();
        if i % 16 == 15 {
            w.push('.');
        }
        out.push(w);
    }
    out.join(" ") + &" ok".repeat(tail)
}

fn substitute(v: &Value, text: &str) -> Value {
    match v {
        Value::String(s) => Value::String(s.replace("{{FILL}}", text)),
        Value::Array(a) => Value::Array(a.iter().map(|x| substitute(x, text)).collect()),
        Value::Object(m) => Value::Object(m.iter().map(|(k, x)| (k.clone(), substitute(x, text))).collect()),
        other => other.clone(),
    }
}

fn post(addr: &str, path: &str, body: &str) -> (u16, Value) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(900))).unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: e2e\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut buf = String::new();
    s.read_to_string(&mut buf).unwrap();
    let (head, rest) = buf.split_once("\r\n\r\n").unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    (status, serde_json::from_str(rest).unwrap_or(Value::Null))
}

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn get(addr: &str, path: &str) -> Option<(u16, Value)> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.write_all(format!("GET {path} HTTP/1.1\r\nHost: e2e\r\nConnection: close\r\n\r\n").as_bytes()).ok()?;
    let mut b = String::new();
    s.read_to_string(&mut b).ok()?;
    let (head, rest) = b.split_once("\r\n\r\n")?;
    Some((head.split(' ').nth(1)?.parse().ok()?, serde_json::from_str(rest).unwrap_or(Value::Null)))
}

fn start_server(model: &Path, max_seq: usize, mode: &str) -> (Server, String) {
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let addr = format!("127.0.0.1:{port}");
    let child = Command::new(env!("CARGO_BIN_EXE_grout-decision"))
        .args(["--model", model.to_str().unwrap(), "--port", &port.to_string(), "--max-seq", &max_seq.to_string()])
        .args(["--mode", &mode.replace('_', "-")])
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn grout-decision");
    let server = Server(child);
    let t0 = Instant::now();
    while get(&addr, "/health").map(|r| r.0) != Some(200) {
        assert!(t0.elapsed() < Duration::from_secs(900), "server did not become ready");
        std::thread::sleep(Duration::from_millis(500));
    }
    eprintln!("server ready after {:.1} s", t0.elapsed().as_secs_f64());
    (server, addr)
}

fn model_dir() -> PathBuf {
    PathBuf::from(env_or("GROUT_NEMO_MODEL", "/home/jason/src/hf_models/nemotron_decision_8b_nvfp4"))
}

/// GPU cancellation: a client that disconnects during a long read (>= 16384 tokens, per-layer sync) frees the
/// worker within about one layer, and the remaining reads of that request never run.
#[test]
#[ignore = "needs the checkpoint and the GPU"]
fn disconnect_stops_long_read_on_gpu() {
    let model = model_dir();
    let (_server, addr) = start_server(&model, 32768, "dequant_f16");
    let state = fill_text(7, 14000, 0); // ~20K tokens: ~2.6 s per read on the MVP engine
    let q: serde_json::Map<String, Value> = (0..3)
        .map(|i| (format!("q{i}"), json!({"type": "noul", "instructions": format!("Is claim {i} supported?")})))
        .collect();
    let body = json!({"state": state, "questions": q}).to_string();
    let mut s = TcpStream::connect(&addr).unwrap();
    let req = format!(
        "POST /v1/decisions HTTP/1.1\r\nHost: e2e\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    std::thread::sleep(Duration::from_millis(1500)); // prepare (~0.25 s) + into the first read
    drop(s);
    let t = Instant::now();
    loop {
        let (_, h) = get(&addr, "/health").unwrap();
        let c = &h["scheduler"]["counters"];
        if c["active_requests"] == 0 && c["pending_reads"] == 0 {
            assert_eq!(h["scheduler"]["totals"]["cancelled"], 1, "{h}");
            assert!(h["scheduler"]["totals"]["reads"].as_u64().unwrap() <= 1, "later reads ran: {h}");
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(10), "worker still busy: {h}");
        std::thread::sleep(Duration::from_millis(20));
    }
    let freed = t.elapsed();
    eprintln!("worker free {:.0} ms after the disconnect", freed.as_secs_f64() * 1e3);
    // Without per-layer cancellation the worker would finish the read (~2.6 s total) and skip the rest.
    assert!(freed < Duration::from_millis(1500), "{freed:?}");
    let (status, body) = post(&addr, "/v1/decisions", &json!({"state": "ok", "questions": {"q": {"type": "noul", "instructions": "?"}}}).to_string());
    assert_eq!(status, 200, "{body}");
}

#[test]
#[ignore = "needs the checkpoint, reference dumps and the GPU"]
fn golden_requests_match_reference() {
    let model = model_dir();
    let refdir = PathBuf::from(env_or("GROUT_NEMO_REF", "/home/jason/src/hf_models/nemotron_decision_ref"));
    let mode = env_or("GROUT_NEMO_REF_MODE", "dequant_f16");
    let max_seq: usize = env_or("GROUT_NEMO_E2E_MAX_SEQ", "32768").parse().unwrap();
    let tol: f64 = std::env::var("GROUT_NEMO_E2E_TOL").ok().map(|s| s.parse().unwrap()).unwrap_or_else(|| {
        std::fs::read_to_string(td().join("quant_tolerances.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .and_then(|v| v[&mode]["option_prob_max_abs"]["tol"].as_f64())
            .unwrap_or(0.005)
    });
    assert!(model.join("model.safetensors").exists(), "no checkpoint in {}", model.display());
    assert!(refdir.join(&mode).is_dir(), "no reference dumps in {}", refdir.join(&mode).display());

    let (_server, addr) = start_server(&model, max_seq, &mode);
    let (mut cases, mut questions, mut worst) = (0, 0, 0f64);
    let mut failures = Vec::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(td().join("cases")).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    for path in files {
        let case: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let name = case["name"].as_str().unwrap();
        if case["layout"] != "accuracy" || case.get("raw").is_some_and(|r| !r.is_null()) {
            continue;
        }
        let sidecar = refdir.join(&mode).join(format!("{name}.json"));
        let Ok(text) = std::fs::read_to_string(&sidecar) else { continue };
        let reference: Value = serde_json::from_str(&text).unwrap();
        let Some(ref_answers) = reference["answers"].as_array() else { continue };
        if reference["reads"].as_array().is_some_and(|r| r.iter().any(|r| r["tokens"].as_u64().unwrap_or(0) as usize > max_seq)) {
            eprintln!("{name}: longer than --max-seq {max_seq}, skipped");
            continue;
        }
        let mut request = case["request"].clone();
        if let Some(g) = case.get("generator").filter(|g| !g.is_null()) {
            let t = fill_text(
                g["seed"].as_u64().unwrap(),
                g["words"].as_u64().unwrap() as usize,
                g["tail"].as_u64().unwrap() as usize,
            );
            request = substitute(&request, &t);
        }
        request["model"] = json!("nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4");
        let t = Instant::now();
        let (status, body) = post(&addr, "/v1/decisions", &request.to_string());
        assert_eq!(status, 200, "{name}: {body}");
        cases += 1;
        for ra in ref_answers {
            let qn = ra["name"].as_str().unwrap();
            let want = &ra["answer"];
            let got = &body["answers"][qn];
            questions += 1;
            let mut err = 0f64;
            match want["type"].as_str().unwrap() {
                "noul" => err = (got["noul"].as_f64().unwrap() - want["noul"].as_f64().unwrap()).abs(),
                kind => {
                    let wp = want["probabilities"].as_object().unwrap();
                    let gp = got["probabilities"].as_object().unwrap();
                    assert_eq!(wp.keys().collect::<Vec<_>>(), gp.keys().collect::<Vec<_>>(), "{name}/{qn}");
                    for (k, w) in wp {
                        err = err.max((gp[k].as_f64().unwrap() - w.as_f64().unwrap()).abs());
                    }
                    if kind == "choice" && got["choice"] != want["choice"] {
                        // Only a near tie in the reference may flip.
                        let mut ps: Vec<f64> = wp.values().map(|v| v.as_f64().unwrap()).collect();
                        ps.sort_by(|a, b| b.partial_cmp(a).unwrap());
                        if ps[0] - ps[1] > 2.0 * tol {
                            failures.push(format!("{name}/{qn}: choice {} vs reference {}", got["choice"], want["choice"]));
                        }
                    }
                }
            }
            worst = worst.max(err);
            if err > tol {
                failures.push(format!("{name}/{qn}: max |dp| {err:.2e} > {tol:.1e}"));
            }
        }
        eprintln!("{name}: ok in {:.3} s ({} tokens)", t.elapsed().as_secs_f64(), body["usage"]["input_tokens"]);
    }
    eprintln!("{cases} cases, {questions} questions, worst max |dp| {worst:.2e} (tol {tol:.1e}, mode {mode})");
    assert!(cases >= 10, "only {cases} reference cases found in {}", refdir.join(&mode).display());
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// P5: shared-state (packed) requests through `read_kwargs.decision_attention_layout` on `/v1/decisions`
/// (grout extension) and `/v1/systemone`, against the same-mode packed reference
/// (`<ref>/<mode>_packed/`, written by scripts/nemotron_decision_packed_reference.py): agent P's throughput
/// cases plus the large `prepared_packed/` set (state 1K/8K/24K, 4/8/32 questions). One read per request; the
/// state counts once in `usage`.
#[test]
#[ignore = "needs the checkpoint, packed reference dumps and the GPU"]
fn packed_requests_match_reference() {
    let model = model_dir();
    let refdir = PathBuf::from(env_or("GROUT_NEMO_REF", "/home/jason/src/hf_models/nemotron_decision_ref"));
    let mode = env_or("GROUT_NEMO_REF_MODE", "dequant_f16");
    let tol: f64 = std::fs::read_to_string(td().join("quant_tolerances.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .and_then(|v| v[&mode]["option_prob_max_abs"]["tol"].as_f64())
        .unwrap_or(0.005);
    let packed_ref = refdir.join(format!("{mode}_packed"));
    assert!(packed_ref.is_dir(), "no packed reference dumps in {}", packed_ref.display());
    let (_server, addr) = start_server(&model, 32768, &mode);

    // (name, request, layout)
    let mut cases: Vec<(String, Value, String)> = Vec::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(td().join("cases")).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    for path in files {
        let case: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        if case["layout"] != "throughput" || case["tags"].as_array().is_some_and(|t| t.iter().any(|x| x == "reject" || x == "error")) {
            continue;
        }
        let mut request = case["request"].clone();
        if let Some(g) = case.get("generator").filter(|g| !g.is_null()) {
            let t = fill_text(g["seed"].as_u64().unwrap(), g["words"].as_u64().unwrap() as usize, g["tail"].as_u64().unwrap() as usize);
            request = substitute(&request, &t);
        }
        let layout = case["decision_attention_layout"].as_str().unwrap_or("state_sees_no_questions").to_string();
        cases.push((case["name"].as_str().unwrap().into(), request, layout));
    }
    let mut pk: Vec<PathBuf> = std::fs::read_dir(td().join("prepared_packed")).unwrap().map(|e| e.unwrap().path()).collect();
    pk.sort();
    for path in pk {
        let out = Command::new("gzip").arg("-dc").arg(&path).output().unwrap();
        let p: Value = serde_json::from_slice(&out.stdout).unwrap();
        cases.push((p["name"].as_str().unwrap().into(), p["request"].clone(), p["decision_attention_layout"].as_str().unwrap().into()));
    }

    let (mut n, mut worst) = (0, 0f64);
    let mut failures = Vec::new();
    for (i, (name, request, layout)) in cases.iter().enumerate() {
        let Ok(text) = std::fs::read_to_string(packed_ref.join(format!("{name}.json"))) else {
            eprintln!("{name}: no packed reference, skipped");
            continue;
        };
        let reference: Value = serde_json::from_str(&text).unwrap();
        let mut body = request.clone();
        body["model"] = json!("nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4");
        body["read_kwargs"] = json!({"decision_attention_layout": layout});
        // Alternate routes; answers are compared on /v1/decisions (transformers format).
        let route = if i % 3 == 2 { "/v1/systemone" } else { "/v1/decisions" };
        let t = Instant::now();
        let (status, got) = post(&addr, route, &body.to_string());
        assert_eq!(status, 200, "{name}: {got}");
        let tokens = reference["reads"][0]["tokens"].as_u64().unwrap();
        assert_eq!(got["usage"]["input_tokens"].as_u64().unwrap(), tokens, "{name}: one read, state counted once");
        if route == "/v1/decisions" {
            assert_eq!(got["usage"]["reads"], 1, "{name}");
            assert_eq!(got["usage"]["unique_input_tokens"].as_u64().unwrap(), tokens, "{name}");
        }
        n += 1;
        for ra in reference["answers"].as_array().unwrap() {
            let qn = ra["name"].as_str().unwrap();
            let want = &ra["answer"];
            let g = &got["answers"][qn];
            let err = match want["type"].as_str().unwrap() {
                "noul" => (g["noul"].as_f64().unwrap() - want["noul"].as_f64().unwrap()).abs(),
                _ => {
                    let wp = want["probabilities"].as_object().unwrap();
                    let gp = g["probabilities"].as_object().unwrap();
                    wp.iter().map(|(k, w)| (gp[k].as_f64().unwrap() - w.as_f64().unwrap()).abs()).fold(0.0, f64::max)
                }
            };
            worst = worst.max(err);
            if err > tol {
                failures.push(format!("{name}/{qn} ({route}): max |dp| {err:.2e} > {tol:.1e}"));
            }
        }
        eprintln!("{name} [{layout}] via {route}: ok in {:.3} s ({tokens} tokens)", t.elapsed().as_secs_f64());
    }
    eprintln!("{n} packed requests, worst max |dp| {worst:.2e} (tol {tol:.1e}, mode {mode})");
    assert!(n >= 10, "only {n} packed reference cases");
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}
