# Nemotron-3.5-Decision-8B: reference semantics and numerics contracts

Sections are owned per agent; add yours, don't rewrite others'.

## Prompt preparation and answers (agent P, P0/P2)

Reference: the BF16 repo's `decision_utils.py` (`prepare_decisions`, `_questions`, `decode_decision`) at hub
revision `23d5cfcfa6df559b92b1d4be81c7d980055f829e`, `decision_template.jinja`, `decision.json`, and
transformers 5.26.0 (`decision/template_utils.py` `Question.answer` / `label_token_ids`,
`utils/chat_template_utils.py` `mark_control_tokens` / `encode_marked_chat`,
`TokenizersBackend._encode_without_added_tokens`), tokenizers 0.23.3, Python 3.13. The NVFP4 and BF16 repos have
identical `tokenizer.json`, `decision_template.jinja` and `decision.json` (key order aside).
Port: `prompt.rs`, `pyjson.rs`, `answer.rs`. Goldens: `scripts/decision_prompt_reference.py` ->
`testdata/nemotron_decision/{cases,prepared,answers.json,pyjson_corpus.json,tokenizer_corpus.json}`;
gate: `tests/nemo_prompt.rs`.

### Request and validation (`_questions`)
- `request` is `{"state": any JSON, "questions": {name: question}, "assets": {}?}`. Any other top-level key is
  rejected, **including `model`**: the hosted body `{model, state, questions}` must drop `model` before preparation
  (`DecisionRequest::prepare_value`). `assets` must be an empty object if present.
- `questions`: an object with 1..=512 entries, in request (insertion) order. Each name non-empty, each value an object
  with exactly `type` + `instructions` (required, any JSON value including null) + optional `criteria`.
  - `noul`: `criteria` null/missing or an object with keys ⊆ {false, true}. Options `["false", "true"]` (labels
    A, B), descriptions `criteria.get("false", "No, the condition does not hold.")`,
    `criteria.get("true", "Yes, the condition holds.")` (an explicit `null` stays `null`).
  - `choice`: `criteria` an object with ≥ 2 non-empty keys; options = keys, descriptions = values.
  - `score`: `criteria` an array with ≥ 2 items; options = `"0".."n-1"`, descriptions = items.
  - At most 256 options (`len(labels[type])`); labels are the first n of `decision.json` `labels[type]`
    (A..Z, a..z, 0..9, AA, AB, ...).
- Checks run per question in order and the first failure raises; the Rust port returns the identical message text
  (tested on 20 rejection cases).

### Rendering (state separator 101 is set, so the "split" path is the only one used)
- State: content = `json.dumps({"state": state}, ensure_ascii=False)[:-1]` (i.e. `{"state": <state>` with the
  closing brace left off), `decision_part = "state"`. The template writes the system prompt + `<|im_start|>user\n`
  then the content. Token 101 (`<SPECIAL_101>`) is appended as an id, never as text.
- Each question: content = `", " + json.dumps({"question": instructions, "options": [{"code", "label",
  "meaning"}...]})[1:]`, `decision_part = "question"`: content then `<|im_end|>\n<|im_start|>assistant\n<think>
  </think><SPECIAL_100>` (no space between the think tags). `code` = label letter, `label` = option name,
  `meaning` = description.
- The read is `state_ids ++ question_ids`. The state is tokenized separately, so BPE never merges across the
  separator. The shortest possible read is 107 tokens (empty state/instructions, two null options).
- Without a separator (not this checkpoint) the content is `json.dumps({state, question, options})` with
  `decision_part = "full"`; implemented, untested.
- Template is rendered with minijinja (`trim_blocks`, `lstrip_blocks`, like transformers); only
  `decision_content` and `decision_part` are used.

### `json.dumps(ensure_ascii=False)` (`pyjson.rs`)
- Separators `", "`, `": "`; objects in insertion order (serde_json `preserve_order`).
- Strings: escape `"` `\`, `\n \r \t \b \f`, other U+0000..U+001F as lowercase `\u00XX`; everything else raw
  (U+007F, U+2028, non-BMP, U+F0000 included).
- Floats: Python `repr`: shortest round-trip digits; fixed notation iff `-4 < decpt <= 16`
  (`0.0001`, `1e-05`, `1000000000000000.0`, `1e+16`), always a `.0` on integral values, `-0.0`,
  exponent at least two digits with sign. Ints print as ints (`1` vs `1.0` is preserved from the input text).
- Parsing must match Python too: grout enables serde_json `float_roundtrip` (the default parser mis-rounds some
  17-digit literals by one ulp; 25 of 6039 corpus entries failed without it), and request bodies should go through
  `pyjson::parse_python_compatible`, which rewrites the integral literal `-0` to `0` (Python int; serde_json would
  give `-0.0`) and rejects integral literals outside i64/u64 (Python keeps big ints exact; serde_json would turn
  them into floats).
- Not representable in Rust (documented gaps, all edge cases): lone surrogates (`"\ud800"`: Python accepts,
  serde_json rejects the request), NaN/Infinity literals (Python's `json.loads` accepts them, but upstream then
  rejects them with `allow_nan=False`, so both reject).

### Control-token sanitizing (`apply_chat_template(..., sanitize_control_tokens=True)`)
- Control tokens = every added token that is `special` (994 of 1000) plus `tokenizer_config.json`
  `chat_control_tokens` (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`,
  `</tool_response>`): all 1000 added tokens of this tokenizer.
- In the content string: first delete every U+F0000 / U+F0001 (the private-use markers), then wrap each control
  token occurrence (leftmost, longest first) as U+F0000 token U+F0001. Render the template. Split the rendered text
  at markers into `[text, token, text, token, ..., text]`:
  - `text[0]` (template prefix + content up to the first control token): ordinary encode (added tokens matched;
    this is how the template's own `<|im_start|>` etc. become control ids).
  - later non-empty pieces: encode `"\n" + piece` and strip the leading newline ids if they match `encode("\n")`
    (= [1010]), else encode `piece` alone. Marked tokens use the encoder **without added tokens** (normalizer +
    pre-tokenizer + BPE model only; `encode_special_tokens=True` is not enough because it still matches the
    non-special `<think>`); text pieces use the ordinary encoder.
  - a marked token whose own id appears in its plain-text encoding raises "Can't sanitize ...".
- Consequence: `<|im_end|>` in user text becomes `<`, `|`, `im`, `_end`, `|`, `>`; `<SPECIAL_100>` becomes
  `<S PE CIAL _ 1 0 0 >`. A request can never inject ids 100 or 101 (upstream also re-checks).
- The pinned Rust `tokenizers` 0.20.4 loads this `tokenizer.json` (BPE, `ignore_merges`, ByteLevel + Split
  pre-tokenizer) and matches Python 0.23.3 on all 362 corpus strings, with and without added tokens (P0.4: no
  crate bump needed).

### Layouts, positions, endpoints
- Accuracy (`state_sees_own_question`, default): one read per question, `positions = 0..T`, endpoints `[T]`,
  readout rows `[T-1]`, `mask = None`. Limit: `T <= min(max_input_tokens, 262144) = 131072`, else
  `"<name>: <T> tokens exceed max_input_tokens=131072; input is not truncated"` (the 131073 case).
- Shared (`state_sees_no_questions`, `state_sees_all_questions`): one read `state ++ q_1 ++ ... ++ q_k`; question
  positions restart at `S = len(state_ids)` (`S, S+1, ...`); endpoints are the cumulative ends; `MaskLayout`
  holds `S`, the `[start, end)` blocks and `state_reads_questions`. Limits: total length <= 131072 and Σ options
  <= `max_candidates_per_read` (1024), else one generic error (no automatic split in upstream
  `prepare_decisions`; vLLM can split, transformers does not).
- `Endpoint(e)` (exclusive, upstream `marks`) and `ReadoutRow(e - 1)` are distinct newtypes; `ids[row] == 100`.
- `label_ids` (`label_token_ids`): each label encoded alone (ordinary encode) must be one token, not `<unk>`
  (id 0), all distinct. For this tokenizer all 256 choice/score labels and A/B pass; choice `A`..`Z` are ids
  1065..1090.

### Answers (`answer.rs`; see also agent R's `Question.answer` section)
- `decide(q, logits)`: `scores = logits_f32 / temperature` (f32), `softmax` in f32 (max-subtracted), widen to f64,
  then `Question.answer` in f64:
  - noul -> `{"type": "noul", "noul": p(true)}` (p of option "true" = label B);
  - choice -> first argmax; `confidence = max(0, (p - 1/n) / (1 - 1/n))`; `{"type", "choice", "confidence",
    "probabilities": {option: p}}`;
  - score -> first argmax level `b`; `distance = Σ p_l |l - b|`, `uniform = Σ |l - (n-1)/2| / n`,
    `confidence = max(0, 1 - distance / uniform)`, `score = Σ l p_l`; `{"type", "score", "legend": {option:
    description}, "confidence", "probabilities"}`.
- The sums are Python 3.12+ `sum()`, which is **Neumaier-compensated** (`answer::py_sum`); with it,
  `answer_from_probabilities` is bit-exact against Python on all golden probability vectors.
- From logits, Rust's f32 softmax differs from torch's by at most a few ulps; goldens are compared at 1e-6
  (probabilities) / 1e-5 (answers). An argmax flip needs an f32 tie, which the fixtures do not hit.
- Upstream rounds the option logits to bf16 (agent R, plan correction 1); `decide` takes whatever logits the
  readout produced, so that choice belongs to the readout, not here.

### Fixtures (`testdata/nemotron_decision`)
- `cases/<name>.json` (80): model-card examples (3), synthetic choice/score/noul at 256 / 1024 / 8000 / 32000
  tokens + choice at 20000, exact lengths 127/128/129, 191/192/193, 8191/8192/8193, 16384/16385/16386 (readout
  rows 16383/16384/16385), 131072 (memory smoke) and 131073 (rejection), raw-ids 63/64/65 (`raw`: cut from
  `min_choice` by deleting system-prompt tokens, because valid prompts are >= 107 tokens; for engine numerics only,
  no request), edge cases (256 options/levels, control tokens, non-ASCII, floats, escapes, nested/odd state
  types, object/null instructions, whitespace), 20 upstream rejections, 5 shared-layout reads.
- Long cases use `generator: {type: "filler", seed, target_len, words, tail}`: the string `{{FILL}}` in the
  request is replaced by `fill_text(seed, words, tail)` (64-word list, 64-bit LCG, a `.` every 16th word,
  `" ok" * tail`); the script tuned `words`/`tail` so the read has exactly `target_len` ids. `fill_text` is
  mirrored in `tests/nemo_prompt.rs`.
- `prepared/<name>.json` (gzip'd above 4096 ids): the shared prepared format plus `name`/`options`/
  `descriptions` per question and `decision_attention_layout`; `{"error": text}` for rejections;
  `prepared/manifest.json` has versions and file hashes.
- `answers.json`: `Question.answer` (through upstream `decode_decision`) on deterministic logits (random, uniform,
  first/last tie, peaked, huge) and on exact f64 probability vectors.
