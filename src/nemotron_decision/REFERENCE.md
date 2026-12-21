# Nemotron-3.5-Decision-8B: reference semantics and numerics contracts

Frozen at P0 (2026-12-16) from the pinned Python reference:
- BF16 checkpoint remote code (`modeling_nemotron_decision.py`, `decision_utils.py`, `decision_attention.py`,
  `decision_template.jinja`, `decision.json`) at hub revision `23d5cfcfa6df559b92b1d4be81c7d980055f829e`;
- transformers 5.26.0 (`models/ministral3`, `decision/`), torch 2.15.0+cu132.

Hashes and versions are in `testdata/nemotron_decision/MANIFEST.json`. When this file and the plan disagree, this file
(the reference) wins. Sections are owned per agent; add yours, don't rewrite others'.

## Plan corrections (agent R, P0)

Places where the reference contradicts or sharpens `plans/done/PLAN_NEMOTRON_DECISION.md`:

1. **Readout logits are BF16-rounded upstream.** `_score_options` computes `self.lm_head(selected).float()`. The
   matmul runs in BF16, so every option logit is rounded to bf16 before the temperature and softmax. At logit
   magnitudes of 8–16 that is a step of 0.0625. Two different reads can therefore give bit-identical upstream
   probabilities: syn_noul_1024 and syn_noul_8192 both give p(true) = 0.9669140577.
   - The plan's grout readout (f32 final-norm row × f32 lm_head rows) is more precise. Do not reproduce the
     rounding.
   - Dumps carry both versions: `option_logits_<q>`/`option_probs_<q>` (upstream, bf16 logits) and
     `option_logits_f32_<q>`/`option_probs_f32_<q>` (f32 readout from the same bf16 final-norm row).
   - **Compare grout against the `_f32` fields.**
2. **The q-scale is applied as a bf16 constant.** The reference computes
   `1 + 0.1·ln(1 + floor(pos/16384))` in f32, casts it to bf16, then multiplies the bf16 q after RoPE. The values
   actually used, for floor = 0..7:
   `1.0, 1.0703125, 1.109375, 1.140625, 1.1640625, 1.1796875, 1.1953125, 1.2109375`. The exact f32 values are
   `1.0, 1.0693147, 1.1098612, 1.1386294, 1.1609438, 1.1791759, 1.1945910, 1.2079442`.
   - Recommendation: grout multiplies by the **bf16-rounded constants**. They are what training and the reference
     used, and the difference is up to +0.25% of all attention logits of a query row, which is systematic, not
     noise.
   - `testdata/nemotron_decision/rope_reference.json` has both (`qscale_bf16`, `qscale_f32`).
3. **Token 101 (`<SPECIAL_101>`, `state_end_token_id`) is in every read, accuracy mode included.** `decision.json`
   sets `state_end_token_id: 101`, so `prepare_decisions` always renders the state part, appends 101, then renders
   the question part. It is not only a separator between packed states.
4. **The noul labels are A = `false`, B = `true`.** `noul_options` is `["false","true"]` (validated), so for noul
   label `A` scores *false* and `B` scores *true*. The answer is `p(true) = p(B)`.
5. **A third layout exists:** `state_sees_all_questions`. The state attends to every question, and each question
   attends to the state and itself. Upstream supports it next to the plan's two layouts. With a single question it
   degenerates to a plain bidirectional read.
6. **Prepared reads of 63/64/65 tokens cannot occur.**
   - The template alone is ~105 ids. The smallest real read is 107 ids: a choice question with empty
     instructions and empty state.
   - Real-template boundary cases are 127/128/129 and 191/192/193.
   - 63/64/65 exist only as raw-id kernel cases (agent P's `raw_len_000{63,64,65}`).
7. **There is no BOS token.** Reads start with `<|im_start|>` (id 10): `add_bos_token` is false and the template
   writes no `<s>`.
8. **RoPE `max_position_embeddings` is 262144.** `config.json` sets `max_position_embeddings` 262144 and
   `model_max_length` 131073 (vLLM's +1). It does not change the YaRN table, which uses `factor` and
   `original_max_position_embeddings` only. The per-read input limit is
   `min(decision.json max_input_tokens 131072, max_position_embeddings)`, i.e. 131072:
   - 131072 is accepted;
   - 131073 is rejected with "exceed max_input_tokens", never truncated.
9. **All plan facts marked *(verify P0)* hold:**
   - `Question.answer` semantics (below);
   - the quantization map: FP8 attention in layers 0–18, 22 and 25; FP8 MLP in layers 0–3 and 33; 139 NVFP4 and
     99 FP8 linears; `lm_head` and `embed_tokens` unquantized.

## Architecture as implemented (agent R, P0)

`NemotronForDecision` wraps a stock `Ministral3Model` (34 × `Ministral3DecoderLayer`) plus an untied
`lm_head` `[131072, 4096]`. `config.is_causal = False`, and every `self_attn.is_causal` is forced to `False`.
The reference keeps every activation in bf16, with f32 only inside RMSNorm statistics, softmax and the GEMM
accumulators.

```
x = embed_tokens[ids]                                   # bf16 [T, 4096]; no scaling, no BOS
for l in 0..34:
    h  = rmsnorm(x, input_layernorm.weight)              # see RMSNorm
    q  = h @ Wq^T  -> view [T, 32, 128]                  # feature index = head*128 + d
    k  = h @ Wk^T  -> view [T,  8, 128]
    v  = h @ Wv^T  -> view [T,  8, 128]
    q, k = rope(q, pos), rope(k, pos)                    # YaRN, split-half (rotate_half)
    q  = q * bf16(qscale(pos))                           # AFTER RoPE, q only
    a  = softmax(q·k^T / sqrt(128) + mask) · v           # GQA: q head h uses kv head h // 4; non-causal
    x  = x + (a.reshape(T, 4096) @ Wo^T)                 # bf16 residual add
    h  = rmsnorm(x, post_attention_layernorm.weight)
    x  = x + (silu(h @ Wg^T) * (h @ Wu^T)) @ Wd^T        # silu and product in bf16
y = rmsnorm(x, model.norm.weight)                       # final norm (whole sequence upstream; only rows matter)
logits = y[readout_rows] @ lm_head^T                     # bf16 upstream (see Plan corrections 1)
```

Properties of this forward:
- no biases, no q/k norm, no sliding window, no logit softcap;
- `attention_dropout` 0;
- attention scale `head_dim^-0.5` = 0.08838834764831845, passed to SDPA as `scale`.

### RMSNorm
`weight * (x_f32 * rsqrt(mean(x_f32^2) + 1e-5)).to(bf16)`. The normalized value is rounded to bf16 **before**
the (bf16) weight multiply, and the product is bf16. The weight is plain `w·x̂`, with no `+1` offset. Verified
bit-exact against the reference module (`check`) and against the dumped internals (`verify-detail`).

### RoPE: YaRN, split-half layout
- `inv_freq` (64 values) comes from transformers `_compute_yarn_parameters`, with
  `theta = 5e6, dim = 128, factor = 16, original_max = 16384, beta_fast = 32, beta_slow = 1` and
  `truncate = True` (default):
  ```
  pos_freq[i]   = theta ** (2i / 128)                      (f32 torch arithmetic: arange(0,128,2).float()/128)
  extrap[i]     = 1 / pos_freq[i];  interp[i] = 1 / (16 * pos_freq[i])
  corr(r)       = 128 * ln(16384 / (r * 2π)) / (2 ln theta)
  low  = max(floor(corr(32)), 0) = 18;  high = min(ceil(corr(1)), 127) = 33
  ramp[i]       = clamp((i - low) / (high - low), 0, 1)    (i = 0..63, f32)
  inv_freq[i]   = interp[i] * ramp[i] + extrap[i] * (1 - ramp[i])
  ```
  Dims `i < 18` are pure extrapolation (original frequencies), `i ≥ 33` are pure interpolation (÷16), and the
  ones in between are blended.
- `attention_factor` = `yarn_get_mscale(16, 1) / yarn_get_mscale(16, 1)` = **1.0**: cos/sin are not scaled.
- The angle is `f32(pos) * inv_freq[i]`, an f32 product with no f64. cos/sin are computed in f32, then cast to
  **bf16** before use.
- Layout is **split-half (NeoX / `rotate_half`)**, not interleaved:
  - `emb = cat(freqs, freqs)`;
  - `out[d] = x[d]·cos[d] − x[d+64]·sin[d]` for `d < 64`;
  - `out[d+64] = x[d+64]·cos[d] + x[d]·sin[d]`.
- The positions come from the prepared read's `positions` field:
  - accuracy mode: `0..T-1`;
  - packed: restarts per question, see Masks.
- `inv_freq` from the formula above (f64 math) matches the reference f32 buffer to a relative 4.1e-7. Use the
  dumped f32 values in `testdata/nemotron_decision/rope_reference.json` as the test oracle. That file also holds
  f32 and bf16 cos/sin at 18 positions up to 131072.
- Recommendation for grout: f32 angle and cos/sin; don't emulate the bf16 cos/sin cast. That rounding is
  per-element and noise-like, unlike the q-scale bias.

### Llama-4 query scale
`get_llama_4_attn_scale(position_ids, beta = 0.1, original_max_position_embeddings = 16384)`:
`scale = 1 + 0.1 * ln(1 + floor(pos / 16384))`. It is computed in f32, cast to bf16, and multiplies **q only,
after RoPE**, per row by that row's own position id (`position_ids`, not the row index). Scaling commutes with the
rotation mathematically, so "after RoPE" matters only for bf16 rounding. Identity below 16384. See Plan
corrections 2 for the bf16 constants.

### Attention masks
- **Accuracy (`state_sees_own_question`, default):**
  - no mask; one fully bidirectional read per question;
  - `positions = 0..T-1`;
  - upstream requires `marks == [T]`, i.e. exactly one readout, the last token.
- **Packed (`state_sees_no_questions`):**
  - The read is `state (S ids, ending with 101) ++ q_1 ++ q_2 ...`. Endpoint `e_j` is exclusive, and the blocks
    are `[S, e_1), [e_1, e_2), ...`.
  - `positions = 0..S-1` for the state; each question block restarts at `S`: `S, S+1, ...`.
  - `allowed[i, j] = (j < S) or (seg(i) == seg(j))`, where `seg` is 0 for the state and k for question block k.
  - The state sees only the state.
- **`state_sees_all_questions`:** the same, plus `allowed[i, :] = true` for state rows `i < S`.
- Upstream builds this as a dense `[T, T]` bool mask for SDPA, a BlockMask for flex, or varlen calls for FA2.
  grout must use a segment-id tile classification (P5) instead.
- Packed validation:
  - `0 < S < e_1`;
  - `ids[S-1] == 101`;
  - endpoints strictly increasing, last == T.

### Marks, endpoints, readout rows
- Upstream `marks` count tokens through each readout token: **exclusive endpoints**. The head reads row
  `mark − 1`, and `ids[mark − 1]` must be 100 (`readout_token_id`), or upstream raises.
- Prepared files store both `endpoints` (= marks) and `readout_rows` (= endpoints − 1).
- One readout per question. Each question's candidates are its `label_ids`, which must be distinct in-vocab ids;
  `num_options ≥ 2` is enforced in prepare.
- Limits:
  - `max_candidates_per_read` 1024 (packed reads);
  - `max_questions` 512.

### Readout
1. `y = model.norm(x_33)` (RMSNorm as above; bf16 output). The dumps hold these rows as `final_norm`.
2. `scores_q = (y[row_q] @ lm_head^T)[label_ids_q]`: bf16 output upstream, widened to f32.
3. The decision config's logits processor is a `TemperatureLogitsWarper(t_type)`: `scores / t`. All three
   temperatures are 1.0 in `decision.json`.
4. `probs = softmax_f32(scores / t)` (`decode_decision`: `score.float().softmax(-1)`).

`question_type_id` is the index in transformers `Question.questions_types` = `("noul", "choice", "score")`:
noul 0, choice 1, score 2.

### `Question.answer` (transformers 5.26 `decision/template_utils.py`)
`probabilities` is a list of Python floats from the f32 softmax, and `by_option` is `dict(zip(options,
probabilities))`.
- **noul:** `{"type": "noul", "noul": p_true}`. Options are `["false", "true"]`, so `p_true = probs[1]` (label B).
  There is no confidence field.
- **choice:**
  - `best` is the first option with the maximum probability (dict order is criteria order, so ties go to the
    earlier option);
  - `confidence = max(0, (p_best − 1/n) / (1 − 1/n))`, or 1.0 if n == 1;
  - returns `{"type": "choice", "choice": best_option_name, "confidence", "probabilities": by_option}`.
    `choice` is the option **name** (criteria key), not the code letter.
- **score:**
  - options are `"0".."n-1"` and `best` = argmax level (first max);
  - `distance = Σ_l p_l·|l − best|`;
  - `uniform_distance = Σ_l |l − (n−1)/2| / n`;
  - `confidence = max(0, 1 − distance/uniform_distance)`, or 1.0 if n == 1;
  - `score = Σ_l l·p_l` (expected level, a float);
  - returns `{"type": "score", "score", "legend": {"0": desc_0, ...}, "confidence", "probabilities"}`.
- The answer map is keyed by question name, in request order. `system_one` adds
  `usage: {input_tokens: Σ read lengths (state counted per read in accuracy mode), output_tokens: 0}`.
- Confidence is not a calibrated probability (model card).

## BF16 reference dumps (agent R, P0)

Script: `scripts/nemotron_decision_reference.py`. It is importable; agent Q's oracle reuses `load_model`,
`RowCapture`, `run_read`, `default_sample_rows` and `prepare_request`. Run with the env python
`~/.cache/uv/environments-v2/qwen4-kld-reference-a54030ffb7bca06c/bin/python`.

- **Loading:** the model is built on the meta device and safetensors shards load straight to CUDA. This env has no
  `accelerate`, and a CPU load needs ~17 GB host RAM. Steady host RSS is ~2 GB, GPU 15.81 GiB. Model loading
  takes 8–17 s.
- **Attention:** SDPA restricted to `FLASH_ATTENTION, EFFICIENT_ATTENTION, CUDNN_ATTENTION`; the MATH backend is
  excluded, so a fallback raises. Accuracy reads pass no mask, so flash is selected.
- **No T×T materialization:** the peak extra GPU allocation over the weights is linear in T, ~0.11 MiB/token:
  - 0.91 GiB at 8192;
  - 2.22 GiB at 20000;
  - 3.56 GiB at 32000.

  A materialized score tensor would need 65 GB at 32000. Reads are capped at 32768 tokens (PLAN P0.2).
- **Hooks:**
  - each decoder layer's output is gathered at `sample_rows` and copied to the CPU as f32;
  - `model.norm` is gathered at the readout rows;
  - the embedding output is gathered at `sample_rows` (`embed`, the layer-0 input).

  The head is the upstream marked path (`model(input_ids, marks, candidate_ids, position_ids[, decision_layout])`),
  which never forms `[T, vocab]` logits.
- **Sample rows:**
  - reads of up to 1024 tokens: all rows;
  - longer reads: first and last 8, the readout rows, 64 evenly spaced rows, and the rows around 64, 128, 1024,
    4096, 8192, 16384 and 32768 (b−1, b, b+1) that fall inside the read.
- **Checks per case:**
  - the prepared ids, positions, endpoints and label ids are re-derived with upstream `prepare_decisions` from the
    case request (agent P's `cases/` + generator) and must match;
  - reads of up to 4K tokens are also cross-checked against the end-to-end `system_one` path. The largest
    probability difference is ≤1.2e-7, from the batched-vs-separate softmax.
- **Files**, under `$GROUT_NEMO_REF` (default `../hf_models/nemotron_decision_ref/`):
  - `bf16/<name>.safetensors`: agent P's `testdata/nemotron_decision/prepared` set. Multi-read cases use
    `<name>__r<i>.safetensors`. The JSON sidecar `<name>.json` holds the answers, per-read probabilities, timing
    and peak memory, plus `prepared_sha256`.
  - `bf16_r/`: the script's built-in case list, from the time P's set did not exist yet. Its prepared reads are
    in `prepared_r/`.
  - `bf16_detail/<name>.safetensors`: 3 short cases from agent P's set (`card_curl_noul` T=132, `len_00129`,
    `control_tokens_edges` T=135). They hold all rows of every layer, plus, for layer 0 (all FP8) and layer 20
    (all NVFP4):
    - `attn_norm`;
    - `q_rope` `[T,32,128]` (after RoPE and q-scale) and `k_rope` `[T,8,128]`;
    - `v` `[T,8,128]`;
    - `attn_out` (o_proj input) and `o_proj` (o_proj output);
    - `mlp_norm`, `gate`, `up`;
    - `mlp_act` (silu(gate)·up = down_proj input) and `down_proj` (down_proj output).

    The prepared reads are copied next to them as `<name>.prepared.json`.
  - `testdata/nemotron_decision/bf16_probs.json` (committed, 83 KB): the per-case, per-read probabilities, both
    upstream and `_f32`, plus the answers. CPU tests can use it without the large dumps.
  - Every prepared read of up to 32768 tokens in P's set is dumped (60 reads in 56 cases). `len_131072` is
    recorded as skipped (PyTorch cap), and the `err_*` cases have no reads.
- **`verify-detail`:** an independent CPU re-implementation of layers 0 and 20 from the formulas above, compared
  with the dumped internals:
  - RMSNorm, silu·mul, the residual adds and the final norm are **bit-exact**;
  - GEMM outputs differ by ~1 bf16 ulp (rel L2 2–3e-3 on q/k/v/o/down, 1.6e-4 on gate/up), from cuBLAS
    split/reduced-precision bf16 reductions;
  - this confirms the RoPE layout, the q-scale placement, the GQA head mapping and the norm form.

### BF16 noise floor (measured 2026-12-16, RTX 5090, `noise` subcommand)
Cases: card_curl_noul (T=132), syn_noul_1k, syn_choice_8k, len_16385, syn_choice_20k and syn_score_32k from agent
P's set (`bf16_noise.json`), plus 5 built-in cases up to 32000 tokens (earlier run; numbers folded in below).
- **Run-to-run:** the same process and the same backend (flash, the default) are **bit-identical** on all 34
  layers (3 repeats per case).
- **SDPA backend change** (flash → mem-efficient or cuDNN) is the realistic floor for "a different but correct
  attention kernel":

  | metric | range |
  |---|---|
  | per-layer rel L2 of sampled hidden rows, last layer | 1.4–4.9% |
  | per-layer rel L2, worst layer | up to 6.3%; 9.4% on one built-in 8K case. Mid layers (~14–20) are the noisiest; a few large-norm rows dominate. |
  | final-norm max abs | 0.06–0.5 |
  | upstream bf16 logits | ≤ 1 bf16 step (0.0625) |
  | upstream probability, max abs | ≤ 2.7e-2 |
  | upstream KL | ≤ 1.7e-3 |
  | **f32-readout logits** (`option_logits_f32`) | ≤ 0.082 |
  | f32-readout probability, max abs | ≤ 9.2e-3 |
  | f32-readout KL | ≤ 2.7e-4 (median ~2e-5) |

- Use these as the floor for BF16-vs-grout *quality* comparisons (Gate 1b), with the f32-readout fields. A grout
  f16 engine against BF16 should land at or somewhat above this level. Same-mode parity tolerances
  (dequant_f16 / emulated, Gate 1a) come from agent Q's oracle, not from this table.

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

## Engine numerics (agent B, P1)
- Residual stream f32; RMSNorm in f32 (`w · (x · rsqrt(mean(x²) + 1e-5))`, no bf16 rounding of x̂) → f16 GEMM
  input; cuBLAS f16 × f16 → f32 (`CUBLAS_COMPUTE_32F`); O and down accumulate into the residual (`beta = 1`).
- RoPE in f32 from host tables (torch f32 angle order), q-scale = bf16 constant after RoPE, Q/K/V rounded to f16;
  fmha f16 non-causal (f32 softmax), output f16; SiLU·up in f32 → f16.
- Readout on the host: final norm f32 (f64 sum of squares), f64 dot with BF16 lm_head rows widened to f32, f64
  softmax of `logits / temperature` → compare with `option_*_f32_<q>`.

## Packed-mode reference (agent T, P5)

- Script `scripts/nemotron_decision_packed_reference.py` (`prepare` / `bf16` / `dequant`) reuses agent P's
  preparation (`decision_prompt_reference.prepare_case`), agent R's `dump_case` and agent Q's `dump_cases`; outputs
  `nemotron_decision_ref/{bf16,dequant_f16}_packed/` for P's 6 shared-layout cases and 6 larger ones
  (`testdata/nemotron_decision/prepared_packed/pk_{1k_4q,8k_8q,24k_32q}_{none,all}.json.gz`, request embedded;
  questions of 193-237 tokens; 24K cases put every question position beyond 16384, so the q-scale is exercised at
  restarted positions).
- Upstream's SDPA path for shared layouts builds a dense `[T, T]` bool mask that SDPA (efficient backend) turns
  into an additive bias: O(T^2) bytes but no `[heads, T, T]` score tensor. Measured peak extra GPU memory at
  T = 28906: 5.34 GiB (BF16), 7.20 GiB (dequant oracle), vs ~53 GB a score tensor would need.
- The packed BF16 vs dequant oracle drift (f32 readout, 128 questions): KL mean 6.66e-3, top-1 95.3%. That is the
  quality floor for packed-mode comparisons; never compare packed against accuracy-mode dumps.
