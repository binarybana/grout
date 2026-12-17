//! Gate 2 (PLAN_NEMOTRON_DECISION.md): prompt preparation and answer decoding against Python goldens.
//!
//! Goldens come from `scripts/decision_prompt_reference.py` (the checkpoint's own `prepare_decisions`,
//! transformers 5.26). CPU only. Tests that need `tokenizer.json` read it from `$GROUT_NEMO_MODEL`
//! (default `/home/jason/src/hf_models/nemotron_decision_8b_nvfp4`) and skip with a message when it is missing.
//!
//! Run: `cargo test --release --test nemo_prompt`

use grout::nemotron_decision::answer::{self, Answer};
use grout::nemotron_decision::prompt::{Layout, Preparer, QuestionType};
use grout::nemotron_decision::pyjson;
use serde_json::Value;
use std::io::Read;
use std::path::{Path, PathBuf};

fn td() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/nemotron_decision")
}

fn model_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(
        std::env::var("GROUT_NEMO_MODEL").unwrap_or_else(|_| "/home/jason/src/hf_models/nemotron_decision_8b_nvfp4".into()),
    );
    if dir.join("tokenizer.json").exists() {
        Some(dir)
    } else {
        eprintln!("SKIP: no tokenizer.json in {} (set GROUT_NEMO_MODEL)", dir.display());
        None
    }
}

fn read_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let text = if path.extension().is_some_and(|e| e == "gz") {
        let mut s = String::new();
        flate2::read::GzDecoder::new(&bytes[..]).read_to_string(&mut s).unwrap();
        s
    } else {
        String::from_utf8(bytes).unwrap()
    };
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn prepared_path(name: &str) -> PathBuf {
    let p = td().join("prepared").join(format!("{name}.json"));
    if p.exists() { p } else { td().join("prepared").join(format!("{name}.json.gz")) }
}

/// Mirror of `fill_text` in scripts/decision_prompt_reference.py.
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

fn case_files() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(td().join("cases"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    v.sort();
    v
}

fn as_usizes(v: &Value) -> Vec<usize> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()
}

#[test]
fn pyjson_matches_python_corpus() {
    let corpus = read_json(&td().join("pyjson_corpus.json"));
    let mut failures = Vec::new();
    let entries = corpus.as_array().unwrap();
    for e in entries {
        let input = e["input"].as_str().unwrap();
        let want = e["dumps"].as_str().unwrap();
        let v: Value = pyjson::parse_python_compatible(input).unwrap();
        let got = pyjson::dumps(&v);
        if got != want {
            failures.push(format!("input {input}\n  want {want}\n  got  {got}"));
        }
    }
    assert!(failures.is_empty(), "{} / {} mismatches:\n{}", failures.len(), entries.len(), failures[..failures.len().min(20)].join("\n"));
    eprintln!("pyjson: {} corpus entries byte-identical", entries.len());
}

#[test]
fn endpoints_and_readout_rows_are_consistent() {
    // Fixture invariant (no tokenizer needed): readout row = endpoint - 1, and it holds the readout token.
    let mut n = 0;
    for f in case_files() {
        let case = read_json(&f);
        let p = read_json(&prepared_path(case["name"].as_str().unwrap()));
        let Some(reads) = p["reads"].as_array() else { continue };
        for r in reads {
            let ids = as_usizes(&r["ids"]);
            let ends = as_usizes(&r["endpoints"]);
            let rows = as_usizes(&r["readout_rows"]);
            assert_eq!(ends.len(), rows.len());
            assert_eq!(ends.len(), r["questions"].as_array().unwrap().len());
            for (e, row) in ends.iter().zip(&rows) {
                let ep = grout::nemotron_decision::prompt::Endpoint(*e);
                assert_eq!(ep.readout_row().0, *row);
                assert_eq!(ids[*row], 100, "{}", case["name"]);
            }
            assert_eq!(*ends.last().unwrap(), ids.len());
            n += 1;
        }
    }
    assert!(n > 50);
}

#[test]
fn tokenizer_crate_matches_python() {
    // PLAN P0.4: the pinned `tokenizers` crate loads tokenizer.json and encodes like transformers' fast tokenizer.
    let Some(dir) = model_dir() else { return };
    let p = Preparer::load(&dir).unwrap();
    let corpus = read_json(&td().join("tokenizer_corpus.json"));
    let entries = corpus.as_array().unwrap();
    for e in entries {
        let text = e["text"].as_str().unwrap();
        let want: Vec<u32> = e["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        assert_eq!(p.encode(text).unwrap(), want, "encode {text:?}");
        let want: Vec<u32> =
            e["ids_no_added"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        assert_eq!(p.encode_without_added_tokens(text).unwrap(), want, "encode without added tokens {text:?}");
    }
    eprintln!("tokenizer: {} corpus strings identical (with and without added tokens)", entries.len());
}

#[test]
fn prepared_reads_match_python() {
    let Some(dir) = model_dir() else { return };
    let p = Preparer::load(&dir).unwrap();
    let (mut cases, mut reads_checked, mut ids_checked, mut errors) = (0, 0, 0usize, 0);
    for f in case_files() {
        let case = read_json(&f);
        let name = case["name"].as_str().unwrap();
        if case.get("raw").is_some_and(|r| !r.is_null()) {
            continue;
        }
        let mut request = case["request"].clone();
        if let Some(g) = case.get("generator").filter(|g| !g.is_null()) {
            let text = fill_text(
                g["seed"].as_u64().unwrap(),
                g["words"].as_u64().unwrap() as usize,
                g["tail"].as_u64().unwrap() as usize,
            );
            request = substitute(&request, &text);
        }
        let golden = read_json(&prepared_path(name));
        let layout = Layout::parse(golden["decision_attention_layout"].as_str().unwrap()).unwrap();
        let got = p.prepare(&request, Some(layout));
        cases += 1;
        if let Some(err) = golden.get("error").and_then(Value::as_str) {
            let got_err = got.err().unwrap_or_else(|| panic!("{name}: expected error {err:?}, got reads"));
            assert_eq!(got_err.to_string(), err, "{name}: error text");
            errors += 1;
            continue;
        }
        let reads = got.unwrap_or_else(|e| panic!("{name}: unexpected error {e}"));
        let want = golden["reads"].as_array().unwrap();
        assert_eq!(reads.len(), want.len(), "{name}: read count");
        for (k, (r, w)) in reads.iter().zip(want).enumerate() {
            let wid: Vec<u32> = w["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
            if r.ids != wid {
                let first = r.ids.iter().zip(&wid).position(|(a, b)| a != b).unwrap_or(r.ids.len().min(wid.len()));
                let lo = first.saturating_sub(5);
                panic!(
                    "{name} read {k}: ids differ at {first} (len {} vs {}): got {:?} want {:?}",
                    r.ids.len(),
                    wid.len(),
                    &r.ids[lo..(first + 5).min(r.ids.len())],
                    &wid[lo..(first + 5).min(wid.len())]
                );
            }
            let wpos: Vec<u32> =
                w["positions"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
            assert_eq!(r.positions, wpos, "{name} read {k}: positions");
            assert_eq!(r.endpoints.iter().map(|e| e.0).collect::<Vec<_>>(), as_usizes(&w["endpoints"]), "{name}");
            assert_eq!(r.readout_rows.iter().map(|e| e.0).collect::<Vec<_>>(), as_usizes(&w["readout_rows"]), "{name}");
            match (&r.mask, &w["mask"]) {
                (None, Value::Null) => {}
                (Some(m), wm) => {
                    assert_eq!(m.decision_attention_layout.as_str(), wm["decision_attention_layout"], "{name}");
                    assert_eq!(m.state_length, wm["state_length"].as_u64().unwrap() as usize, "{name}");
                    let blocks: Vec<(usize, usize)> = wm["question_blocks"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|b| (b[0].as_u64().unwrap() as usize, b[1].as_u64().unwrap() as usize))
                        .collect();
                    assert_eq!(m.question_blocks, blocks, "{name}");
                    assert_eq!(m.state_reads_questions, wm["state_reads_questions"].as_bool().unwrap(), "{name}");
                }
                (None, wm) => panic!("{name}: missing mask {wm}"),
            }
            let wq = w["questions"].as_array().unwrap();
            assert_eq!(r.questions.len(), wq.len());
            for (q, wq) in r.questions.iter().zip(wq) {
                assert_eq!(q.index as u64, wq["index"].as_u64().unwrap());
                assert_eq!(q.name, wq["name"].as_str().unwrap());
                assert_eq!(q.kind.as_str(), wq["type"].as_str().unwrap());
                assert_eq!(serde_json::to_value(&q.options).unwrap(), wq["options"], "{name}");
                assert_eq!(Value::Array(q.descriptions.clone()), wq["descriptions"], "{name}");
                assert_eq!(serde_json::to_value(&q.labels).unwrap(), wq["labels"], "{name}");
                assert_eq!(serde_json::to_value(&q.label_ids).unwrap(), wq["label_ids"], "{name}");
                assert_eq!(q.temperature as f64, wq["temperature"].as_f64().unwrap());
            }
            reads_checked += 1;
            ids_checked += r.ids.len();
        }
    }
    eprintln!(
        "prepare: {cases} cases ({errors} upstream rejections), {reads_checked} reads, {ids_checked} ids identical"
    );
    assert!(cases >= 70);
}

fn kind_of(s: &str) -> QuestionType {
    QuestionType::parse(s).unwrap()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + b.abs())
}

fn check_answer(ctx: &str, got: &Answer, want: &Value, tol: f64) {
    let g = got.to_transformers_json();
    let gm = g.as_object().unwrap();
    let wm = want.as_object().unwrap();
    assert_eq!(gm.keys().collect::<Vec<_>>(), wm.keys().collect::<Vec<_>>(), "{ctx}: answer keys");
    for (k, wv) in wm {
        let gv = &gm[k];
        match k.as_str() {
            "type" | "choice" | "legend" => assert_eq!(gv, wv, "{ctx}: {k}"),
            "probabilities" => {
                let (go, wo) = (gv.as_object().unwrap(), wv.as_object().unwrap());
                assert_eq!(go.keys().collect::<Vec<_>>(), wo.keys().collect::<Vec<_>>(), "{ctx}");
                for (o, p) in wo {
                    assert!(close(go[o].as_f64().unwrap(), p.as_f64().unwrap(), tol), "{ctx}: p[{o}] {} vs {p}", go[o]);
                }
            }
            _ => assert!(close(gv.as_f64().unwrap(), wv.as_f64().unwrap(), tol), "{ctx}: {k} {gv} vs {wv}"),
        }
    }
}

#[test]
fn answers_match_question_answer() {
    let goldens = read_json(&td().join("answers.json"));
    let (mut from_logits, mut from_probs) = (0, 0);
    for e in goldens.as_array().unwrap() {
        let ctx = format!("{}/{}/{}", e["case"], e["question"], e["variant"]);
        let kind = kind_of(e["type"].as_str().unwrap());
        let options: Vec<String> = serde_json::from_value(e["options"].clone()).unwrap();
        let descriptions: Vec<Value> = serde_json::from_value(e["descriptions"].clone()).unwrap();
        let want_p: Vec<f64> = serde_json::from_value(e["probabilities"].clone()).unwrap();
        if e["logits"].is_null() {
            // Exact f64 probabilities in: answer arithmetic must be bit-exact.
            let a = answer::answer_from_probabilities(kind, &options, &descriptions, &want_p);
            check_answer(&ctx, &a, &e["answer"], 0.0);
            from_probs += 1;
        } else {
            let logits: Vec<f32> = serde_json::from_value(e["logits"].clone()).unwrap();
            let t = e["temperature"].as_f64().unwrap() as f32;
            let p = answer::option_probabilities(&logits, t);
            for (a, b) in p.iter().zip(&want_p) {
                assert!(close(*a as f64, *b, 1e-6), "{ctx}: softmax {a} vs {b}");
            }
            let q = grout::nemotron_decision::prompt::PreparedQuestion {
                index: 0,
                name: e["question"].as_str().unwrap().into(),
                kind,
                options: options.clone(),
                descriptions: descriptions.clone(),
                labels: vec![String::new(); options.len()],
                label_ids: vec![0; options.len()],
                temperature: t,
            };
            let a = answer::decide(&q, &logits);
            // The selected option must match exactly unless the reference itself is within f32 noise of a tie.
            check_answer(&ctx, &a, &e["answer"], 1e-5);
            from_logits += 1;
        }
    }
    eprintln!("answers: {from_logits} from logits (f32 softmax, tol 1e-5), {from_probs} from probabilities (exact)");
}
