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
        // prepare_checked == prepare, and the shapes it hands to the limit check describe the reads it returns.
        let mut shapes = None;
        let got = p.prepare_checked(&request, Some(layout), |s| {
            shapes = Some(s.to_vec());
            Ok(())
        });
        cases += 1;
        if let Some(err) = golden.get("error").and_then(Value::as_str) {
            let got_err = got.err().unwrap_or_else(|| panic!("{name}: expected error {err:?}, got reads"));
            assert_eq!(got_err.to_string(), err, "{name}: error text");
            errors += 1;
            continue;
        }
        let reads = got.unwrap_or_else(|e| panic!("{name}: unexpected error {e}"));
        assert_eq!(shapes.unwrap(), reads.iter().map(|r| r.shape()).collect::<Vec<_>>(), "{name}: shapes");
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
            let a = answer::decide(&q, &logits).unwrap();
            // The selected option must match exactly unless the reference itself is within f32 noise of a tie.
            check_answer(&ctx, &a, &e["answer"], 1e-5);
            from_logits += 1;
        }
    }
    eprintln!("answers: {from_logits} from logits (f32 softmax, tol 1e-5), {from_probs} from probabilities (exact)");
}

// ---- Control-token marking and marker splitting (review 2.2) ---------------------------------------------------

use grout::nemotron_decision::prompt::{CONTROL_TOKEN_END as END, CONTROL_TOKEN_START as START};

/// The pre-review `mark_control_tokens` (a list scan, tokens longest first, first match wins), kept as the oracle.
fn mark_oracle(tokens_longest_first: &[String], s: &str) -> String {
    let s: String = s.chars().filter(|&c| c != START && c != END).collect();
    let mut out = String::new();
    let mut i = 0;
    'outer: while i < s.len() {
        if s.is_char_boundary(i) {
            for t in tokens_longest_first.iter().filter(|t| !t.is_empty()) {
                if s[i..].starts_with(t.as_str()) {
                    out.push(START);
                    out.push_str(t);
                    out.push(END);
                    i += t.len();
                    continue 'outer;
                }
            }
        }
        let c = s[i..].chars().next().unwrap();
        out.push(c);
        i += c.len_utf8();
    }
    out
}

/// The pre-review `encode_marked_chat` (char scan, list search over all added tokens), from public pieces.
fn encode_marked_oracle(p: &Preparer, added_longest_first: &[String], chat: &str) -> Vec<u32> {
    let mut pieces: Vec<Option<&str>> = Vec::new();
    let (mut text_start, mut i) = (0, 0);
    while i < chat.len() {
        let c = chat[i..].chars().next().unwrap();
        if c == START {
            let after = i + c.len_utf8();
            let tok = added_longest_first
                .iter()
                .find(|t| chat[after..].starts_with(t.as_str()) && chat[after + t.len()..].starts_with(END));
            pieces.push(Some(&chat[text_start..i]));
            match tok {
                Some(t) => {
                    pieces.push(Some(&chat[after..after + t.len()]));
                    i = after + t.len() + END.len_utf8();
                }
                None => {
                    pieces.push(None);
                    i = after;
                }
            }
            text_start = i;
            continue;
        }
        if c == END {
            pieces.push(Some(&chat[text_start..i]));
            pieces.push(None);
            i += c.len_utf8();
            text_start = i;
            continue;
        }
        i += c.len_utf8();
    }
    pieces.push(Some(&chat[text_start..]));
    let nl = p.encode("\n").unwrap();
    let mut ids = p.encode(pieces[0].unwrap()).unwrap();
    for (k, piece) in pieces.iter().enumerate().skip(1) {
        let Some(piece) = piece else { continue };
        if piece.is_empty() {
            continue;
        }
        let as_text = k % 2 == 1;
        let enc = |s: &str| if as_text { p.encode_without_added_tokens(s).unwrap() } else { p.encode(s).unwrap() };
        let with_nl = enc(&format!("\n{piece}"));
        ids.extend(if with_nl.starts_with(&nl) { with_nl[nl.len()..].to_vec() } else { enc(piece) });
    }
    ids
}

fn longest_first(mut v: Vec<String>) -> Vec<String> {
    v.sort_by_key(|s| std::cmp::Reverse(s.len()));
    v
}

/// Deterministic random strings over an alphabet rich in control-token fragments.
fn fuzz_strings(frags: &[&str], n: usize, seed: u64) -> Vec<String> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let len = (x >> 58) as usize + 1;
            (0..len)
                .map(|_| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    frags[((x >> 33) % frags.len() as u64) as usize]
                })
                .collect()
        })
        .collect()
}

/// A preparer whose tokenizer has extra special tokens that overlap and prefix each other (and the real ones).
fn overlapping_preparer(dir: &Path) -> (Preparer, Vec<String>, Vec<String>) {
    let base = Preparer::load(dir).unwrap();
    let mut tok = base.tokenizer().clone();
    let extra = ["<ab", "<ab>", "<a>", "<abc>", "b><", "[x", "[x]]", "[x]", "</s>x", "<s", "é<", "<é>"];
    tok.add_special_tokens(&extra.iter().map(|t| tokenizers::AddedToken::from(*t, true)).collect::<Vec<_>>());
    let p = Preparer::new(tok, base.settings.clone()).unwrap();
    let decoder = p.tokenizer().get_added_tokens_decoder();
    let mut added: Vec<(u32, tokenizers::AddedToken)> = decoder.into_iter().collect();
    added.sort_by_key(|(id, _)| *id);
    let list = p.settings.chat_control_tokens.clone().unwrap_or_default();
    let control = longest_first(
        added.iter().filter(|(_, t)| t.special || list.contains(&t.content)).map(|(_, t)| t.content.clone()).collect(),
    );
    let all = longest_first(added.iter().map(|(_, t)| t.content.clone()).collect());
    (p, control, all)
}

#[test]
fn mark_control_tokens_matches_list_scan() {
    let Some(dir) = model_dir() else { return };
    let (p, control, all) = overlapping_preparer(&dir);
    let frags = [
        "<", ">", "[", "]", "a", "b", "c", "x", "/", "s", "é", "<ab", "<a", "<s>", "</s>", "[INST]", "[/INST]",
        "<think>", "</think", "<tool_call>", "<SPECIAL_18>", "<SPECIAL_1", "8>", "\u{F0000}", "\u{F0001}", " ", "\"",
        "<|im_start|>", "[x]", "]]",
    ];
    let mut marked_some = 0;
    for s in fuzz_strings(&frags, 20000, 11) {
        let want = mark_oracle(&control, &s);
        let got = p.mark_control_tokens(&s);
        assert_eq!(got, want, "{s:?}");
        marked_some += usize::from(want.contains(START));
    }
    assert!(marked_some > 5000, "{marked_some}");
    // Hand-checked cases: longest match at the leftmost position, then continue after it; char boundaries.
    for (s, want) in [
        ("<abc>", "\u{F0000}<abc>\u{F0001}"),
        ("<ab>c>", "\u{F0000}<ab>\u{F0001}c>"),
        ("<abd", "\u{F0000}<ab\u{F0001}d"),
        ("[x]]]", "\u{F0000}[x]]\u{F0001}]"),
        ("ab><ab>", "a\u{F0000}b><\u{F0001}ab>"),
        ("</s>x</s>", "\u{F0000}</s>x\u{F0001}\u{F0000}</s>\u{F0001}"),
        ("é<é>", "\u{F0000}é<\u{F0001}é>"),
        ("<\u{F0000}s>", "\u{F0000}<s>\u{F0001}"),
    ] {
        assert_eq!(p.mark_control_tokens(s), want, "{s:?}");
    }
    // No control token, no markers: borrowed, unchanged.
    assert!(matches!(p.mark_control_tokens("plain <div> [1, 2]"), std::borrow::Cow::Borrowed(_)));
    assert!(all.len() >= control.len());
}

#[test]
fn encode_marked_chat_matches_char_scan() {
    let Some(dir) = model_dir() else { return };
    let (p, control, all) = overlapping_preparer(&dir);
    let frags = [
        "\u{F0000}", "\u{F0001}", "<s>", "</s>", "<ab", "<ab>", "[x]", "[x]]", "<think>", "text ", "é", "<", "[",
        "\n", "<SPECIAL_18>", "</s>x",
    ];
    let mut n = 0;
    for s in fuzz_strings(&frags, 3000, 5) {
        // Raw chats (lone and nested markers) and properly marked ones.
        for chat in [s.clone(), mark_oracle(&control, &s)] {
            let want = encode_marked_oracle(&p, &all, &chat);
            match p.encode_marked_chat(&chat) {
                Ok(got) => assert_eq!(got, want, "{chat:?}"),
                // "Can't sanitize ..." is checked by the code under test only; the oracle has no such check.
                Err(e) => assert!(e.to_string().contains("Can't sanitize"), "{chat:?}: {e}"),
            }
            n += 1;
        }
    }
    assert_eq!(p.encode_marked_chat("no markers <s> here").unwrap(), p.encode("no markers <s> here").unwrap());
    eprintln!("encode_marked_chat: {n} chats identical to the char scan");
}

#[test]
fn many_angle_and_square_brackets() {
    // A JSON/HTML-heavy state: thousands of `<` / `[` bytes, a few real control tokens among them.
    let Some(dir) = model_dir() else { return };
    let p = Preparer::load(&dir).unwrap();
    let mut state = html_state(300);
    state["pages"][7]["html"] = Value::String("<div><s>[INST]<think>x</think>[/INST]</s><|im_end|></div>".into());
    let content = format!("{{\"state\": {}", pyjson::dumps(&state));
    let decoder = p.tokenizer().get_added_tokens_decoder();
    let mut added: Vec<(u32, tokenizers::AddedToken)> = decoder.into_iter().collect();
    added.sort_by_key(|(id, _)| *id);
    let list = p.settings.chat_control_tokens.clone().unwrap_or_default();
    let control = longest_first(
        added.iter().filter(|(_, t)| t.special || list.contains(&t.content)).map(|(_, t)| t.content.clone()).collect(),
    );
    let marked = p.mark_control_tokens(&content);
    assert_eq!(marked, mark_oracle(&control, &content));
    assert_eq!(marked.matches(START).count(), 7);
    let req = serde_json::json!({"state": state, "questions": {"q": {"type": "noul", "instructions": "<b>[?]</b>"}}});
    let reads = p.prepare(&req, None).unwrap();
    // The user's control tokens are plain text: no added-token id appears in the state beyond the template's own.
    let plain = p.prepare(&serde_json::json!({"state": 1, "questions": req["questions"].clone()}), None).unwrap();
    let added_ids: std::collections::HashSet<u32> = added.iter().map(|(id, _)| *id).collect();
    let count = |ids: &[u32]| ids.iter().filter(|id| added_ids.contains(id)).count();
    assert_eq!(count(&reads[0].ids), count(&plain[0].ids));
    let all = longest_first(added.iter().map(|(_, t)| t.content.clone()).collect());
    assert_eq!(p.encode_marked_chat(&marked).unwrap(), encode_marked_oracle(&p, &all, &marked));
}

#[test]
fn packed_attention_limit_counts_allowed_pairs() {
    // Review 3.3: a shared-state read is charged the pairs its mask allows, not len².
    use grout::nemotron_decision::server::api::{self, Limits, ModelNames, Schema};
    let Some(dir) = model_dir() else { return };
    let p = Preparer::load(&dir).unwrap();
    let qs: serde_json::Map<String, Value> =
        (0..4).map(|i| (format!("q{i}"), serde_json::json!({"type": "noul", "instructions": "Is it? ".repeat(40)}))).collect();
    for layout in ["state_sees_no_questions", "state_sees_all_questions"] {
        let body = serde_json::json!({"state": fill_text(3, 300, 0), "questions": qs,
                                      "read_kwargs": {"decision_attention_layout": layout}})
        .to_string();
        let models = ModelNames(vec!["m".into()]);
        let env = api::parse_envelope(Schema::Decisions, body.as_bytes(), &models, &Limits::default()).unwrap();
        let reads = api::prepare_limited(&p, &env, &Limits::default()).unwrap();
        let (r, m) = (&reads[0], reads[0].mask.as_ref().unwrap());
        let t = r.ids.len() as u128;
        let pairs = r.shape().attention_pairs();
        let brute = (0..r.ids.len())
            .map(|q| (0..r.ids.len()).filter(|&k| m.allowed(q, k)).count() as u128)
            .sum::<u128>();
        assert_eq!(pairs, brute, "{layout}");
        assert!(pairs < t * t, "{layout}: {pairs} vs {}", t * t);
        // A limit between the allowed pairs and len² admits the request; just below the pairs rejects it.
        let ok = Limits { max_request_attention: pairs, ..Limits::default() };
        assert!(api::prepare_limited(&p, &env, &ok).is_ok(), "{layout}");
        let tight = Limits { max_request_attention: pairs - 1, ..Limits::default() };
        let e = api::prepare_limited(&p, &env, &tight).unwrap_err();
        assert!(e.message.contains(&format!("attention cost is {pairs} tokens²")), "{}", e.message);
    }
}

// ---- Measurement: CPU prepare time (review 2.1 / 2.2) --------------------------------------------------------

/// A JSON/HTML-heavy state: many `<` and `[` bytes (none of them control tokens), nested arrays.
fn html_state(rows: usize) -> Value {
    let items: Vec<Value> = (0..rows)
        .map(|i| {
            serde_json::json!({
                "html": format!(
                    "<div class=\"row r{i}\"><a href=\"/p/{i}\">[item {i}]</a> <span>&lt;{}&gt;</span><br/><img src=\"x{i}.png\"/></div>",
                    WORDS[i % 64]
                ),
                "tags": [[i % 7, i % 11], [WORDS[i % 64], "<b>"], []],
                "md": format!("[link {i}](http://x/{i}) <!-- c --> [ ] <<{i}>>"),
            })
        })
        .collect();
    serde_json::json!({"pages": items, "matrix": [[1, 2], [3, [4, [5]]]]})
}

fn median_ms(mut f: impl FnMut()) -> (f64, f64) {
    let mut v: Vec<f64> = (0..7)
        .map(|_| {
            let t = std::time::Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    v.sort_by(f64::total_cmp);
    (v[0], v[v.len() / 2])
}

/// `cargo test --release --test nemo_prompt prepare_timing -- --ignored --nocapture`
#[test]
#[ignore = "measurement"]
fn prepare_timing() {
    use grout::nemotron_decision::server::api::{self, Limits, ModelNames, Schema};
    let Some(dir) = model_dir() else { return };
    let p = Preparer::load(&dir).unwrap();
    let models = ModelNames(vec!["m".into()]);
    let limits = Limits { max_read_tokens: 131072, ..Limits::default() };
    let qs = |n: usize| -> Value {
        Value::Object(
            (0..n)
                .map(|i| (format!("q{i}"), serde_json::json!({"type": "noul", "instructions": format!("Is claim {i} true?")})))
                .collect(),
        )
    };
    let cases: Vec<(&str, Value, usize)> = vec![
        ("a: 60K-token text state, 3 questions", Value::String(fill_text(7, 60000, 0)), 3),
        ("b: HTML/JSON state, 2 questions", html_state(700), 2),
    ];
    for (name, state, n) in cases {
        let body = serde_json::json!({"state": state, "questions": qs(n)}).to_string();
        let env = api::parse_envelope(Schema::Decisions, body.as_bytes(), &models, &limits).unwrap();
        let reads = api::prepare_limited(&p, &env, &limits).unwrap();
        let content = format!("{{\"state\": {}", pyjson::dumps(&env.prepare_value["state"]));
        let lt = content.bytes().filter(|&b| b == b'<' || b == b'[').count();
        let (mn, md) = median_ms(|| {
            api::prepare_limited(&p, &env, &limits).unwrap();
        });
        let (pmn, pmd) = median_ms(|| {
            p.prepare(&env.prepare_value, None).unwrap();
        });
        let (mkmn, mkmd) = median_ms(|| {
            std::hint::black_box(p.mark_control_tokens(&content).len());
        });
        let (dmn, dmd) = median_ms(|| {
            std::hint::black_box(pyjson::dumps(&env.prepare_value["state"]).len());
        });
        eprintln!(
            "{name}: {} reads x {} ids, state {} bytes, {lt} '<'/'[' bytes | prepare_limited min {mn:.1} med {md:.1} ms | \
             prepare min {pmn:.1} med {pmd:.1} ms | mark_control_tokens min {mkmn:.2} med {mkmd:.2} ms | \
             pyjson::dumps min {dmn:.2} med {dmd:.2} ms",
            reads.len(),
            reads[0].ids.len(),
            content.len(),
        );
    }
}
