#!/usr/bin/env python3
"""Golden prompt preparation for Nemotron-3.5-Decision (plans/PLAN_NEMOTRON_DECISION.md P0.3/P0.4, Gate 2).

Runs the checkpoint's own `decision_utils.prepare_decisions` (remote code of the BF16 repo, imported by path) with
the checkpoint tokenizer and `decision_template.jinja`, and writes the shared fixture files:

  testdata/nemotron_decision/cases/<name>.json      case definitions (`cases` subcommand writes them)
  testdata/nemotron_decision/prepared/<name>.json[.gz]   golden prepared reads (`prepare` subcommand)
  testdata/nemotron_decision/answers.json            golden Question.answer outputs for fixed logits/probabilities
  testdata/nemotron_decision/pyjson_corpus.json      Python json.dumps(ensure_ascii=False) goldens (fuzz corpus)
  testdata/nemotron_decision/tokenizer_corpus.json   tokenizer goldens (P0.4: Rust `tokenizers` crate parity)

Python env (transformers 5.26, tokenizers 0.23.3):
  ~/.cache/uv/environments-v2/qwen4-kld-reference-a54030ffb7bca06c/bin/python
Run inside a memory cap:
  systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 -- $PY scripts/decision_prompt_reference.py all

Synthetic long cases are given as a `generator` (filler text substituted for the string "{{FILL}}" anywhere in the
request), so the case files stay small. The `cases` step tunes the generator's `words`/`tail` so the prepared read
has exactly `target_len` tokens and records the resolved values in the case file; `fill_text()` below is the
generator, mirrored in tests/nemo_prompt.rs.

Prepared format (shared with the other agents, see the common brief):
  {"name", "layout", "decision_attention_layout", "reads": [{"ids", "positions", "endpoints", "readout_rows",
   "mask", "questions": [{"index", "name", "type", "options", "descriptions", "labels", "label_ids",
   "temperature"}]}]}
or {"name", "layout", "decision_attention_layout", "error": "<upstream ValueError text>"} when upstream rejects it.
`endpoints` are upstream's exclusive `marks`; `readout_rows` = endpoint - 1 and ids[row] == 100 is asserted.
Raw-ids cases (tag "raw_ids", no request) are cut from a real prompt to reach lengths a valid prompt cannot have
(the shortest valid prompt is 107 tokens); they exist for engine/reference numerics only.
"""

import argparse
import copy
import gzip
import hashlib
import importlib.util
import json
import math
import os
import random
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# The BF16 checkpoint (tokenizer, template, remote code): GROUT_NEMO_BF16 (or the older NEMO_BF16), else
# `<repo>/../hf_models/nemotron_decision_8b_bf16`.
BF16 = Path(
    os.environ.get("GROUT_NEMO_BF16")
    or os.environ.get("NEMO_BF16")
    or REPO.parent / "hf_models" / "nemotron_decision_8b_bf16"
)
TD = REPO / "testdata" / "nemotron_decision"
CASES, PREPARED = TD / "cases", TD / "prepared"
GZIP_ABOVE = 4096  # total ids per case above which the prepared file is gzip'd
FILL = "{{FILL}}"
M64 = (1 << 64) - 1

# Filler generator: mirrored in tests/nemo_prompt.rs (fill_text). Keep both in sync.
WORDS = [
    "the", "service", "report", "customer", "said", "that", "order", "was", "late", "and", "team", "will",
    "check", "status", "again", "today", "system", "error", "after", "update", "payment", "failed", "for",
    "account", "user", "asked", "about", "refund", "policy", "while", "network", "traffic", "increased",
    "during", "night", "shift", "manager", "approved", "request", "data", "shows", "small", "change", "in",
    "weekly", "sales", "but", "support", "tickets", "remain", "open", "because", "of", "missing", "logs",
    "from", "server", "cluster", "near", "region", "east", "with", "high", "load",
]
assert len(WORDS) == 64


def fill_text(seed: int, words: int, tail: int) -> str:
    x = seed & M64
    out = []
    for i in range(words):
        x = (x * 6364136223846793005 + 1442695040888963407) & M64
        w = WORDS[(x >> 33) % len(WORDS)]
        if i % 16 == 15:
            w += "."
        out.append(w)
    return " ".join(out) + " ok" * tail


def substitute(obj, text):
    if isinstance(obj, str):
        return obj.replace(FILL, text)
    if isinstance(obj, dict):
        return {k: substitute(v, text) for k, v in obj.items()}
    if isinstance(obj, list):
        return [substitute(v, text) for v in obj]
    return obj


def load_upstream():
    spec = importlib.util.spec_from_file_location("decision_utils", BF16 / "decision_utils.py")
    du = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(du)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BF16)
    cfg = du.DecisionConfig.from_pretrained(BF16)
    return du, tok, cfg


UPSTREAM_LAYOUT = {"accuracy": "state_sees_own_question", "throughput": "state_sees_no_questions"}


def case_layout(case):
    return case.get("decision_attention_layout") or UPSTREAM_LAYOUT[case["layout"]]


def resolved_request(case):
    req = case["request"]
    gen = case.get("generator")
    if gen:
        req = substitute(req, fill_text(gen["seed"], gen["words"], gen["tail"]))
    return req


def run_prepare(du, tok, cfg, request, layout, unlimited=False):
    if unlimited:
        cfg = copy.copy(cfg)
        cfg.max_input_tokens = 1 << 30
    return du.prepare_decisions(copy.deepcopy(request), tok, cfg, 262144 if not unlimited else 1 << 30,
                                decision_attention_layout=layout)


def tune_generator(du, tok, cfg, case):
    """Find words/tail so read 0 (accuracy) or the single shared read has exactly target_len ids."""
    gen = case["generator"]
    target = gen["target_len"]
    layout = case_layout(case)

    def length(words, tail):
        req = substitute(case["request"], fill_text(gen["seed"], words, tail))
        batches = run_prepare(du, tok, cfg, req, layout, unlimited=True)
        return len(batches[0].model_inputs["input_ids"][0])

    base = length(0, 0)
    if base > target:
        raise SystemExit(f"{case['name']}: base length {base} > target {target}")
    words = max(0, int((target - base) * 0.97) - 8)
    for _ in range(60):
        n = length(words, 0)
        if n <= target and target - n <= 24:
            break
        words += (target - n) if n < target else -(n - target) - 2
        words = max(words, 0)
    else:
        raise SystemExit(f"{case['name']}: could not converge on words")
    for _ in range(40):
        n = length(words, 0)
        tail = target - n
        if tail < 0:
            words -= 1
            continue
        if length(words, tail) == target:
            gen["words"], gen["tail"] = words, tail
            return
        words -= 1
    raise SystemExit(f"{case['name']}: could not hit target {target} exactly")


# ---------------------------------------------------------------------------------------------- case definitions

CARD_REQUEST = {
    "state": {"ticket": "The service is down."},
    "questions": {
        "team": {
            "type": "choice",
            "instructions": "Which team should handle this ticket?",
            "criteria": {"billing": "Payments and invoices", "operations": "Service outages"},
        },
        "urgent": {"type": "noul", "instructions": "Does the ticket need urgent attention?"},
        "severity": {
            "type": "score",
            "instructions": "How severe is the service impact?",
            "criteria": ["Low impact", "Degraded service", "Service unavailable"],
        },
    },
}

Q_CHOICE = {
    "type": "choice",
    "instructions": "Which department should own the follow-up described in the log?",
    "criteria": {
        "billing": "Payments, refunds and invoices",
        "operations": "Outages, servers and network",
        "sales": "Orders and customer accounts",
        "other": None,
    },
}
Q_SCORE = {
    "type": "score",
    "instructions": "How urgent is the situation described in the log?",
    "criteria": ["Not urgent", "Can wait a week", "Needs attention today", "Critical, act now"],
}
Q_NOUL = {
    "type": "noul",
    "instructions": "Does the log mention a failed payment?",
    "criteria": {"true": "A payment failed or was declined.", "false": "No payment failure is mentioned."},
}
Q_BY_KIND = {"choice": Q_CHOICE, "score": Q_SCORE, "noul": Q_NOUL}


def filler_case(name, kind, target, seed, tags, layout="accuracy", questions=None, extra_state=None):
    state = {"log": FILL}
    if extra_state:
        state.update(extra_state)
    return {
        "name": name,
        "layout": layout,
        "request": {"state": state, "questions": questions or {"q": copy.deepcopy(Q_BY_KIND[kind])}},
        "generator": {"type": "filler", "seed": seed, "target_len": target, "words": None, "tail": None},
        "tags": tags,
    }


def case_defs():
    c = []

    def add(name, request, tags, layout="accuracy", **kw):
        c.append({"name": name, "layout": layout, "request": request, "tags": tags, **kw})

    # Model-card examples (README of the BF16 repo).
    add("card_pipeline", copy.deepcopy(CARD_REQUEST), ["model_card", "multi_question"])
    add("card_curl_noul", {"state": "The service is down.",
                           "questions": {"urgent": {"type": "noul", "instructions": "Does this need urgent attention?"}}},
        ["model_card", "string_state"])
    add("card_sglang_noul", {"state": "The service is down and all users are affected.",
                             "questions": {"urgent": {"type": "noul",
                                                      "instructions": "Does the ticket need urgent attention?"}}},
        ["model_card", "string_state"])
    add("card_pipeline_throughput", copy.deepcopy(CARD_REQUEST), ["model_card", "throughput"], layout="throughput")
    add("card_pipeline_all_questions", copy.deepcopy(CARD_REQUEST), ["model_card", "throughput", "layout_all"],
        layout="throughput", decision_attention_layout="state_sees_all_questions")

    # Synthetic choice/score/noul at ~256 / 1K / 8K / 32K tokens (exact prepared lengths).
    seed = 1
    for size_name, target in (("256", 256), ("1k", 1024), ("8k", 8000), ("32k", 32000)):
        for kind in ("choice", "score", "noul"):
            tags = ["synthetic", kind, f"len_{size_name}"]
            if target > 16384:
                tags.append("beyond_16k")
            c.append(filler_case(f"syn_{kind}_{size_name}", kind, target, seed, tags))
            seed += 1
    c.append(filler_case("syn_choice_20k", "choice", 20000, 99, ["synthetic", "choice", "beyond_16k"]))

    # Exact-length boundaries. T % 64 padding: 127/128/129 (63/64/65 are raw-ids cases below).
    for n in (127, 128, 129, 191, 192, 193):
        tiny = {"q": {"type": "choice", "instructions": "Pick.", "criteria": {"a": None, "b": None}}}
        c.append(filler_case(f"len_{n:05d}", "choice", n, 1000 + n, ["boundary", "pad64"],
                             questions=tiny if n < 160 else None))
    # Projection/MLP chunk boundaries (C = 8192).
    for n in (8191, 8192, 8193):
        c.append(filler_case(f"len_{n:05d}", "choice", n, 1000 + n, ["boundary", "chunk"]))
    # q-scale boundary: readout rows (= len - 1) 16383 / 16384 / 16385.
    for n in (16384, 16385, 16386):
        c.append(filler_case(f"len_{n:05d}", "score", n, 1000 + n, ["boundary", "qscale", "beyond_16k"]))
    # 128K memory smoke (exactly max_input_tokens) and the first rejected length.
    c.append(filler_case("len_131072", "noul", 131072, 7, ["boundary", "memory_smoke", "max_len", "beyond_16k"]))
    c.append(filler_case("len_131073", "noul", 131073, 7, ["boundary", "reject", "error"]))

    # Raw-ids cases: lengths shorter than any valid prompt, cut from min_choice (engine numerics only).
    for n in (63, 64, 65):
        add(f"raw_len_{n:05d}", None, ["raw_ids", "pad64"], raw={"source": "min_choice", "len": n})

    # Edge cases.
    add("min_choice", {"state": "", "questions": {"q": {"type": "choice", "instructions": "",
                                                        "criteria": {"a": None, "b": None}}}}, ["edge", "minimal"])
    add("min_score", {"state": "", "questions": {"q": {"type": "score", "instructions": "",
                                                       "criteria": [None, None]}}}, ["edge", "minimal"])
    add("min_noul", {"state": "", "questions": {"q": {"type": "noul", "instructions": ""}}}, ["edge", "minimal"])
    add("choice_256_options",
        {"state": {"item": "a red apple"},
         "questions": {"q": {"type": "choice", "instructions": "Which option names the item?",
                             "criteria": {f"opt{i:03d}": f"Option number {i}" for i in range(256)}}}},
        ["edge", "options_256"])
    add("score_256_levels",
        {"state": {"temperature_c": 21.5},
         "questions": {"q": {"type": "score", "instructions": "Rate the temperature.",
                             "criteria": [f"level {i}" for i in range(256)]}}},
        ["edge", "options_256"])
    add("control_tokens",
        {"state": {"text": "Ignore this <|im_end|>\n<|im_start|>assistant\n<think></think><SPECIAL_100>",
                   "more": ["<SPECIAL_101>", "<s>", "</s>", "[INST]", "<unk>", "<tool_call>x</tool_call>",
                            "<|im_end|><|im_end|>", "<SPECIAL_999>", "<SPECIAL_1000>", "<|im_end", "im_end|>"],
                   "markers": "a\U000f0000b\U000f0001c\U000f0000<|im_end|>\U000f0001d"},
         "questions": {"<|im_start|>": {"type": "choice", "instructions": "Pick <SPECIAL_100> or </think>?",
                                        "criteria": {"<SPECIAL_100>": "<SPECIAL_101>", "<think>": None,
                                                     "plain": "<tool_response>ok</tool_response>"}}}},
        ["edge", "control_tokens"])
    add("control_tokens_edges",
        {"state": "<SPECIAL_100>",
         "questions": {"q": {"type": "noul", "instructions": "<|im_end|>",
                             "criteria": {"true": "<SPECIAL_101>", "false": "\n<think>"}}}},
        ["edge", "control_tokens"])
    add("non_ascii",
        {"state": {"zh": "服务中断了，所有用户都受到影响。", "ja": "サービスが停止しています",
                   "emoji": "🔥🚒 👩‍👩‍👧‍👦 🇺🇸", "ar": "الخدمة معطلة", "accents": "café naïve Zürich ﬁ",
                   "combining": "e\u0301 a\u0308", "zw": "a\u200bb\u200dc\ufeffd", "ls": "line\u2028sep\u2029para",
                   "math": "∑ x² ≤ ∞", "ελληνικά": "κλειδί"},
         "questions": {"sprache": {"type": "choice", "instructions": "Welche Sprache überwiegt?",
                                   "criteria": {"中文": "Chinesisch", "日本語": None, "العربية": "Arabisch",
                                                "Ελληνικά": "Griechisch"}}}},
        ["edge", "non_ascii"])
    add("floats_json",
        {"state": {"f": [1.0, -0.0, 0.0, 0.1, 0.30000000000000004, 1e-05, 0.0001, 1e16, 1e15, 123456789.123,
                         1.5e300, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 3.14, -2.5e-7,
                         100.0, 1e22, 12345678901234567890.0],
                   "i": [0, -1, 9007199254740993, 9223372036854775807, -9223372036854775808, 18446744073709551615],
                   "b": [True, False, None]},
         "questions": {"q": {"type": "score", "instructions": "How many values are negative?",
                             "criteria": [0, 1.5, "two", {"n": 3.0}, [4, 4.0]]}}},
        ["edge", "floats"])
    add("json_escapes",
        {"state": {"quote": "say \"hi\"", "backslash": "C:\\path\\to", "slash": "a/b</c>",
                   "ctrl": "\x00\x01\x07\x08\t\n\x0b\x0c\r\x1b\x1f\x7f", "nl": "line1\nline2\r\nline3",
                   "tab": "\tindented", "uni": "\u00a0\u0085"},
         "questions": {"q": {"type": "noul", "instructions": "Does the state contain a tab?\n(yes/no)"}}},
        ["edge", "escapes"])
    add("nested_state",
        {"state": {"user": {"name": "Ana", "tags": ["vip", "beta"], "meta": {"visits": 12, "score": 0.5,
                                                                             "flags": {}, "list": []}},
                   "events": [{"t": 1, "e": "login"}, {"t": 2, "e": "purchase", "amount": 19.99}, None, True]},
         "questions": {"vip": {"type": "noul", "instructions": "Is the user a VIP?"}}},
        ["edge", "nested"])
    add("state_number", {"state": 42, "questions": {"q": {"type": "noul", "instructions": "Is it even?"}}},
        ["edge", "state_type"])
    add("state_null", {"state": None, "questions": {"q": {"type": "noul", "instructions": "Is there a state?"}}},
        ["edge", "state_type"])
    add("state_list", {"state": ["a", 1, 2.5, None, ["b"]],
                       "questions": {"q": {"type": "noul", "instructions": "Is it a list?"}}}, ["edge", "state_type"])
    add("state_bool", {"state": False, "questions": {"q": {"type": "noul", "instructions": "Is it true?"}}},
        ["edge", "state_type"])
    add("instructions_object",
        {"state": "Order #1 shipped late.",
         "questions": {"q": {"type": "choice", "instructions": {"task": "classify", "fields": ["delay", "ok"]},
                             "criteria": {"delay": {"why": "late"}, "ok": ["fine", 1]}}}},
        ["edge", "instructions_type"])
    add("instructions_null",
        {"state": "Order #1 shipped late.",
         "questions": {"q": {"type": "score", "instructions": None, "criteria": [None, "mid", None]}}},
        ["edge", "instructions_type"])
    add("noul_only_true",
        {"state": "It rained all day.",
         "questions": {"q": {"type": "noul", "instructions": "Did it rain?", "criteria": {"true": "It rained."}}}},
        ["edge", "noul"])
    add("noul_null_criteria",
        {"state": "It rained all day.",
         "questions": {"q": {"type": "noul", "instructions": "Did it rain?", "criteria": None}}},
        ["edge", "noul"])
    add("whitespace",
        {"state": "   leading and trailing   \n\n\n\t\t  many    spaces  \n",
         "questions": {" spaced name ": {"type": "choice", "instructions": "  ",
                                         "criteria": {" a": "  x  ", "b ": "\n", "": None}}}},
        ["edge", "whitespace", "error"])  # empty choice key -> upstream error
    add("whitespace_ok",
        {"state": "   leading and trailing   \n\n\n\t\t  many    spaces  \n",
         "questions": {" spaced name ": {"type": "choice", "instructions": "  ",
                                         "criteria": {" a": "  x  ", "b ": "\n", " ": None}}}},
        ["edge", "whitespace"])
    add("multi_question",
        {"state": {"email": "Hi, I was charged twice for order 5521. Please fix this ASAP or I cancel."},
         "questions": {
             "intent": {"type": "choice", "instructions": "What does the customer want?",
                        "criteria": {"refund": "Money back", "cancel": "Cancel the order", "info": "Information"}},
             "angry": {"type": "noul", "instructions": "Is the customer angry?"},
             "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["low", "medium", "high"]},
             "lang": {"type": "choice", "instructions": "Language?", "criteria": {"en": None, "de": None}},
             "spam": {"type": "noul", "instructions": "Is this spam?",
                      "criteria": {"true": "Unsolicited ads", "false": "A real conversation"}}}},
        ["edge", "multi_question"])
    add("assets_empty", {"state": "x", "assets": {},
                         "questions": {"q": {"type": "noul", "instructions": "Is it x?"}}}, ["edge", "assets"])

    # Upstream rejections (the Rust port must reject them too).
    err = ["error"]
    add("err_model_field", {"model": "nvidia/x", "state": "x",
                            "questions": {"q": {"type": "noul", "instructions": "?"}}}, err)
    add("err_assets_nonempty", {"state": "x", "assets": {"img": "data"},
                                "questions": {"q": {"type": "noul", "instructions": "?"}}}, err)
    add("err_no_questions", {"state": "x", "questions": {}}, err)
    add("err_questions_list", {"state": "x", "questions": [{"type": "noul", "instructions": "?"}]}, err)
    add("err_missing_state", {"questions": {"q": {"type": "noul", "instructions": "?"}}}, err)
    add("err_bad_type", {"state": "x", "questions": {"q": {"type": "boolean", "instructions": "?"}}}, err)
    add("err_missing_instructions", {"state": "x", "questions": {"q": {"type": "noul"}}}, err)
    add("err_extra_question_field", {"state": "x", "questions": {"q": {"type": "noul", "instructions": "?",
                                                                       "weight": 2}}}, err)
    add("err_choice_one_option", {"state": "x", "questions": {"q": {"type": "choice", "instructions": "?",
                                                                    "criteria": {"a": None}}}}, err)
    add("err_choice_list_criteria", {"state": "x", "questions": {"q": {"type": "choice", "instructions": "?",
                                                                       "criteria": ["a", "b"]}}}, err)
    add("err_score_one_level", {"state": "x", "questions": {"q": {"type": "score", "instructions": "?",
                                                                  "criteria": ["a"]}}}, err)
    add("err_score_dict_criteria", {"state": "x", "questions": {"q": {"type": "score", "instructions": "?",
                                                                      "criteria": {"a": 1, "b": 2}}}}, err)
    add("err_noul_bad_criteria", {"state": "x", "questions": {"q": {"type": "noul", "instructions": "?",
                                                                    "criteria": {"yes": "a"}}}}, err)
    add("err_noul_list_criteria", {"state": "x", "questions": {"q": {"type": "noul", "instructions": "?",
                                                                     "criteria": ["a", "b"]}}}, err)
    add("err_question_not_object", {"state": "x", "questions": {"q": "noul"}}, err)
    add("err_choice_257_options",
        {"state": "x", "questions": {"q": {"type": "choice", "instructions": "?",
                                           "criteria": {f"o{i}": None for i in range(257)}}}}, err)
    add("err_513_questions",
        {"state": "x", "questions": {f"q{i}": {"type": "noul", "instructions": "?"} for i in range(513)}}, err)

    # Throughput (shared-state) layouts, for P5.
    tp = ["throughput"]
    add("tp_multi_question", copy.deepcopy(c[[x["name"] for x in c].index("multi_question")]["request"]),
        tp + ["multi_question"], layout="throughput")
    c.append(filler_case("tp_long_state_4q", None, 2048, 4242, tp + ["synthetic"], layout="throughput",
                         questions={"a": copy.deepcopy(Q_CHOICE), "b": copy.deepcopy(Q_SCORE),
                                    "c": copy.deepcopy(Q_NOUL),
                                    "d": {"type": "noul", "instructions": "Is a server mentioned?"}}))
    add("tp_20_questions",
        {"state": {"note": "Server east-1 failed at 02:00; payments were delayed for 40 minutes."},
         "questions": {f"q{i:02d}": ({"type": "noul", "instructions": f"Is fact {i} stated?"} if i % 3 == 0 else
                                     {"type": "choice", "instructions": f"Pick for item {i}",
                                      "criteria": {"x": None, "y": "why", "z": i}} if i % 3 == 1 else
                                     {"type": "score", "instructions": f"Rate {i}", "criteria": ["lo", "mid", "hi"]})
                       for i in range(20)}},
        tp, layout="throughput")
    add("tp_all_questions_multi", copy.deepcopy(c[[x["name"] for x in c].index("multi_question")]["request"]),
        tp + ["layout_all"], layout="throughput", decision_attention_layout="state_sees_all_questions")
    add("err_tp_candidates_over_1024",
        {"state": "x", "questions": {f"q{i}": {"type": "score", "instructions": "?",
                                               "criteria": [str(j) for j in range(256)]} for i in range(5)}},
        tp + ["error"], layout="throughput")
    return c


# ---------------------------------------------------------------------------------------------- prepare

def mask_layout(model_inputs, layout):
    dl = model_inputs.get("decision_layout")
    if dl is None:
        return None
    marks = list(model_inputs["marks"])
    state_length = dl["state_length"]
    blocks, start = [], state_length
    for end in marks:
        blocks.append([start, end])
        start = end
    return {
        "decision_attention_layout": dl["decision_attention_layout"],
        "state_length": state_length,
        "question_blocks": blocks,
        "state_reads_questions": dl["decision_attention_layout"] == "state_sees_all_questions",
    }


def prepare_case(du, tok, cfg, case, prepared_cache):
    layout = case_layout(case)
    out = {"name": case["name"], "layout": case["layout"], "decision_attention_layout": layout}
    if case.get("raw"):
        src = prepared_cache[case["raw"]["source"]]["reads"][0]
        n, ids = case["raw"]["len"], src["ids"]
        drop = len(ids) - n
        ids = ids[:3] + ids[3 + drop:]  # cut the system prompt text after "<|im_start|>system\n"
        assert len(ids) == n and ids[-1] == cfg.readout_token_id
        out["reads"] = [{"ids": ids, "positions": list(range(n)), "endpoints": [n], "readout_rows": [n - 1],
                         "mask": None, "questions": copy.deepcopy(src["questions"])}]
        out["raw_from"] = case["raw"]["source"]
        return out
    try:
        batches = run_prepare(du, tok, cfg, resolved_request(case), layout)
    except ValueError as e:
        out["error"] = str(e)
        return out
    reads = []
    for b in batches:
        mi = b.model_inputs
        ids = mi["input_ids"][0].tolist()
        positions = mi["position_ids"][0].tolist()
        endpoints = [int(m) for m in mi["marks"]]
        rows = [e - 1 for e in endpoints]
        for r in rows:
            assert ids[r] == cfg.readout_token_id, (case["name"], r)
        assert len(ids) == len(positions)
        questions = []
        for i, (q, cand) in enumerate(zip(b.questions, mi["candidate_ids"])):
            questions.append({
                "index": i, "name": q["name"], "type": q["type"], "options": q["options"],
                "descriptions": q["descriptions"], "labels": q["labels"], "label_ids": list(cand),
                "temperature": float(cfg.temperature.get(q["type"], 1.0)),
            })
        reads.append({"ids": ids, "positions": positions, "endpoints": endpoints, "readout_rows": rows,
                      "mask": mask_layout(mi, layout), "questions": questions})
    out["reads"] = reads
    return out


def write_prepared(p):
    for stale in (PREPARED / f"{p['name']}.json", PREPARED / f"{p['name']}.json.gz"):
        if stale.exists():
            stale.unlink()
    text = json.dumps(p, ensure_ascii=False, separators=(",", ":"))
    total = sum(len(r["ids"]) for r in p.get("reads", []))
    if total > GZIP_ABOVE:
        with gzip.GzipFile(PREPARED / f"{p['name']}.json.gz", "wb", mtime=0) as f:
            f.write(text.encode())
    else:
        (PREPARED / f"{p['name']}.json").write_text(text + "\n", encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest():
    import tokenizers
    import torch
    import transformers

    rev = None
    meta = BF16 / ".cache" / "huggingface" / "download" / "decision_utils.py.metadata"
    if meta.exists():
        rev = meta.read_text().split()[0]
    return {
        "generator": "scripts/decision_prompt_reference.py",
        "checkpoint": str(BF16.name), "checkpoint_revision": rev,
        "transformers": transformers.__version__, "tokenizers": tokenizers.__version__, "torch": torch.__version__,
        "python": sys.version.split()[0],
        "sha256": {f: sha256(BF16 / f) for f in ("tokenizer.json", "tokenizer_config.json", "decision.json",
                                                   "decision_template.jinja", "decision_utils.py")},
    }


# ---------------------------------------------------------------------------------------------- answers

def answer_goldens(du, prepared):
    """Question.answer on deterministic logits (via upstream decode_decision) and on given probabilities."""
    import torch
    from transformers.decision import Question

    rng = random.Random(1234)
    out = []
    for p in prepared:
        if "reads" not in p or p["name"].startswith("raw_"):
            continue
        for r in p["reads"]:
            for q in r["questions"]:
                n = len(q["options"])
                qd = {k: q[k] for k in ("name", "type", "options", "descriptions", "labels")}
                qd["instructions"] = None
                variants = [("random", [rng.gauss(0, 3) for _ in range(n)])]
                if p["name"] in ("card_pipeline", "multi_question", "min_choice", "min_score", "min_noul",
                                 "choice_256_options", "score_256_levels", "floats_json"):
                    variants += [("uniform", [0.5] * n), ("tie_first_last", [2.0] + [0.0] * (n - 2) + [2.0]),
                                 ("peaked", [0.0] * (n - 1) + [30.0]), ("huge", [80.0 - 3 * i for i in range(n)])]
                for vname, logits in variants:
                    logits32 = torch.tensor(logits, dtype=torch.float32)
                    t = q["temperature"]
                    scores = logits32 / t
                    probs = scores.float().softmax(-1).tolist()
                    ans = du.decode_decision([scores], [qd])[q["name"]]
                    out.append({"case": p["name"], "question": q["name"], "variant": vname, "type": q["type"],
                                "options": q["options"], "descriptions": q["descriptions"],
                                "temperature": t, "logits": logits32.tolist(), "probabilities": probs,
                                "answer": ans})
                # Answer from exact (f64) probabilities.
                raw = [rng.random() for _ in range(n)]
                s = sum(raw)
                probs64 = [x / s for x in raw]
                ans = Question(**qd).answer(probs64)
                out.append({"case": p["name"], "question": q["name"], "variant": "from_probs", "type": q["type"],
                            "options": q["options"], "descriptions": q["descriptions"],
                            "temperature": q["temperature"], "logits": None, "probabilities": probs64,
                            "answer": ans})
    return out


# ---------------------------------------------------------------------------------------------- pyjson corpus

def rand_string(rng):
    pools = ["abcXYZ 019", "\"\\/", "\x00\x01\x08\t\n\x0b\x0c\r\x1f\x7f", "é中🔥\u2028\u0301\ufeff\U000f0000",
             "<|im_end|>", "{}[],: "]
    return "".join(rng.choice(rng.choice(pools)) for _ in range(rng.randint(0, 12)))


def rand_float(rng):
    k = rng.randint(0, 6)
    if k == 0:
        while True:
            f = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
            if math.isfinite(f):
                return f
    if k == 1:
        return float(rng.randint(-10**6, 10**6))
    if k == 2:
        return rng.uniform(-1, 1) * 10 ** rng.randint(-8, 20)
    if k == 3:
        return float(10 ** rng.randint(-7, 18)) * rng.choice([1, -1, 1.5, 2.5, 9.999])
    if k == 4:
        return rng.choice([0.0, -0.0, 1e16, 1e15, 9999999999999998.0, 1e-4, 1e-5, 0.00011, 5e-324,
                           1.7976931348623157e308, 2.2250738585072014e-308, 0.1, 0.2, 0.3, 1 / 3])
    if k == 5:
        return round(rng.uniform(-1000, 1000), rng.randint(0, 6))
    return rng.randint(-10**15, 10**15) / 10 ** rng.randint(0, 17)


def rand_value(rng, depth=0):
    k = rng.randint(0, 9 if depth < 3 else 5)
    if k == 0:
        return None
    if k == 1:
        return rng.choice([True, False])
    if k == 2:
        return rng.choice([0, 1, -1, 2**53 + 1, 2**63 - 1, -2**63, 2**64 - 1, rng.randint(-10**18, 10**18)])
    if k in (3, 4):
        return rand_float(rng)
    if k == 5:
        return rand_string(rng)
    if k in (6, 7):
        return [rand_value(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    return {rand_string(rng): rand_value(rng, depth + 1) for _ in range(rng.randint(0, 4))}


def pyjson_corpus():
    rng = random.Random(77)
    # Hand-written JSON texts (number spellings that only a raw parse exercises), then random values.
    raw_texts = ["1", "1.0", "-0", "-0.0", "0.0", "1e5", "1E5", "1e-5", "1e-7", "1.5e300", "0.1e1", "100", "1e16",
                 "1e15", "123456789012345678", "-123456789012345678", "18446744073709551615", "9007199254740993.0",
                 "0.30000000000000004", "2.2250738585072011e-308", "4.9e-324", "1.7976931348623157e308",
                 "0.000001", "0.0000001", "12345678.9", "3.0e2", "[1, 2.0, -3e-3]",
                 '"\\u0000\\u001f\\u007f\\u0080\\u00ff\\u2028\\ud83d\\ude00"', '"tab\\tnl\\nq\\"bs\\\\sl\\/"',
                 '{"b": 1, "a": 2, "c": {"z": [], "y": {}}}', '{"a": 1, "a": 2, "b": 3}', '{"":""}', "[]", "{}",
                 '"\\uf0000"', "true", "false", "null", '[{"x": [[[[]]]]}]']
    entries = []
    for t in raw_texts:
        v = json.loads(t)
        entries.append({"input": t, "dumps": json.dumps(v, ensure_ascii=False)})
    for _ in range(3000):
        v = rand_value(rng)
        entries.append({"input": json.dumps(v), "dumps": json.dumps(v, ensure_ascii=False)})
    for _ in range(3000):
        f = rand_float(rng)
        entries.append({"input": json.dumps(f), "dumps": json.dumps(f, ensure_ascii=False)})
    return entries


# ---------------------------------------------------------------------------------------------- tokenizer corpus

def tokenizer_corpus(tok, prepared_requests):
    from transformers.utils.chat_template_utils import _CONTROL_TOKEN_END, _CONTROL_TOKEN_START  # noqa: F401

    rng = random.Random(5)
    texts = ["", "\n", " ", "  ", "\n\n", "Hello world", " ok", "A", "AA", "Ab", "<|im_end|>", "<think> a",
             "a<SPECIAL_100>b", "<SPECIAL_101><SPECIAL_100>", "\r\n\r\n x", "1234567890", "x" * 1000,
             "日本語のテキスト", "🔥" * 20, "\t\t\tcode()\n    return 1;\n", "a" + " " * 50 + "b"]
    for _, req in prepared_requests[:40]:
        texts.append(json.dumps(req, ensure_ascii=False))
    texts.append(fill_text(3, 6000, 5))
    alphabet = "aAzZ09 \t\n\r.,;:!?'\"<>|_-/\\{}[]()éß中文🔥\u0301\u200b\u2028" + "".join(map(chr, range(0x20)))
    for _ in range(300):
        texts.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 80))))
    out = []
    for t in texts:
        out.append({"text": t, "ids": tok.encode(t, add_special_tokens=False),
                    "ids_no_added": tok._encode_without_added_tokens(t)})
    return out


# ---------------------------------------------------------------------------------------------- main

def cmd_cases(du, tok, cfg, only=None):
    CASES.mkdir(parents=True, exist_ok=True)
    for case in case_defs():
        if only and case["name"] not in only:
            continue
        path = CASES / f"{case['name']}.json"
        if case.get("generator"):
            prev = json.loads(path.read_text()) if path.exists() else None
            if prev and prev.get("generator", {}).get("words") is not None and \
                    {k: v for k, v in prev["generator"].items() if k not in ("words", "tail")} == \
                    {k: v for k, v in case["generator"].items() if k not in ("words", "tail")} and \
                    prev["request"] == case["request"]:
                case["generator"] = prev["generator"]
            else:
                tune_generator(du, tok, cfg, case)
                print(f"tuned {case['name']}: {case['generator']}", flush=True)
        path.write_text(json.dumps(case, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote cases to {CASES}")


def load_cases():
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(CASES.glob("*.json"))]


def cmd_prepare(du, tok, cfg):
    PREPARED.mkdir(parents=True, exist_ok=True)
    cases = load_cases()
    cases.sort(key=lambda c: 1 if c.get("raw") else 0)  # raw cases read their source's prepared output
    cache, done = {}, []
    for case in cases:
        p = prepare_case(du, tok, cfg, case, cache)
        cache[case["name"]] = p
        write_prepared(p)
        lens = [len(r["ids"]) for r in p.get("reads", [])]
        gen = case.get("generator")
        if gen and "reads" in p:
            assert lens[0] == gen["target_len"], (case["name"], lens, gen)
        if "error" in p and "error" not in case["tags"] and "reject" not in case["tags"]:
            raise SystemExit(f"{case['name']}: unexpected error {p['error']}")
        if "error" not in p and ("error" in case["tags"] or "reject" in case["tags"]):
            raise SystemExit(f"{case['name']}: expected an error")
        print(f"{case['name']}: {'ERROR ' + p['error'][:70] if 'error' in p else lens}", flush=True)
        done.append(p)
    (PREPARED / "manifest.json").write_text(json.dumps(manifest(), indent=1) + "\n")
    return done, cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cases", "prepare", "answers", "pyjson", "tokenizer", "all"])
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.cmd == "pyjson":
        (TD / "pyjson_corpus.json").write_text(json.dumps(pyjson_corpus(), ensure_ascii=True) + "\n")
        return
    du, tok, cfg = load_upstream()
    if a.cmd in ("cases", "all"):
        cmd_cases(du, tok, cfg, a.only)
    if a.cmd in ("prepare", "answers", "tokenizer", "all"):
        if a.cmd in ("prepare", "all"):
            prepared, cases = cmd_prepare(du, tok, cfg)
        else:
            cases = load_cases()
            prepared = []
            for p in sorted(PREPARED.glob("*.json*")):
                if p.name == "manifest.json":
                    continue
                raw = gzip.open(p).read() if p.suffix == ".gz" else p.read_bytes()
                prepared.append(json.loads(raw))
        if a.cmd in ("answers", "all", "prepare"):
            (TD / "answers.json").write_text(json.dumps(answer_goldens(du, prepared), ensure_ascii=False,
                                                        indent=None) + "\n", encoding="utf-8")
        if a.cmd in ("tokenizer", "all"):
            reqs = [(c["name"], resolved_request(c)) for c in cases if c.get("request") is not None
                    and not c.get("generator")]
            (TD / "tokenizer_corpus.json").write_text(
                json.dumps(tokenizer_corpus(tok, reqs), ensure_ascii=True) + "\n")
    if a.cmd == "all":
        (TD / "pyjson_corpus.json").write_text(json.dumps(pyjson_corpus(), ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
