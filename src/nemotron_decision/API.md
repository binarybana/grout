# grout-decision HTTP API (frozen v1 subset)

Owner: server agent (P3). Code: `src/nemotron_decision/server/` (`api.rs` = schemas, `scheduler.rs` = queue,
`http.rs` = routes), binary `src/decision_main.rs`, launcher `run_decision.sh`, tests `tests/nemo_server*.rs`.

The server answers decision requests for Nemotron-3.5-Decision-8B with the checkpoint's own prompt preparation
(`prompt.rs`, a byte-exact port of upstream `prepare_decisions`; accuracy layout `state_sees_own_question` by
default, shared-state layouts on request, see "Layouts") and
transformers `Question.answer` decoding (`answer.rs`). JSON only, no streaming, no generated text.

Sources the shapes come from:
- Hosted OpenRouter `POST /api/v1/decisions`: body `{model, state, questions}` (observed 2026-12-16; README
  "The response includes `model`, `answers`, and `usage`").
- vLLM's serving image named by the model card (`vllm/vllm-openai:nemotron-3.5-decision-8b`):
  `vllm/entrypoints/generate/structured_decisions/{protocol,serving}.py` (`/v1/systemone`) and
  `vllm/entrypoints/openai/decisions/{question_types,strategies}.py` (`NemotronDecisionStrategy`). Copies used for
  this document: `~/.cache/grout-nemo/vllm_decisions/`. Golden answer shapes: `scripts/decision_systemone_fixtures.py`
  -> `testdata/nemotron_decision/server/systemone_vllm.json` (run inside that image, CPU only).

## Routes

| method + path | what |
|---|---|
| `POST /v1/decisions` | primary route, hosted body (below) |
| `POST /api/v1/decisions` | alias of `/v1/decisions` (same handler, same schema) |
| `POST /v1/systemone` | vLLM native structured-decision schema (explicit adapter, below) |
| `GET /v1/models`, `GET /api/v1/models` | `{"object": "list", "data": [{"id", "object": "model", "created": 0, "owned_by": "grout", "max_model_len"}]}`, one entry per served name; `max_model_len` = the per-read token limit |
| `GET /health` | 200 `{"status": "ok", "scheduler": {counters, totals, worker_alive, worker_error, executor}}` (`executor`: `"engine native"` / `"engine dequant-f16"` / `"engine emulated"` / `"mock"`; `totals` include `batches`, `batched_reads`, `batch_fallbacks`); 503 with `"status": "unavailable"` when the worker thread is gone |

## Engine mode (`--mode` / `GROUT_DECISION_MODE`, `MODE` in `run_decision.sh`)

| mode | what | vs BF16 (59 accuracy questions, `TODO.md`) | speed (1K / 8K / 64K read) | device memory (128K arena) |
|---|---|---|---|---|
| `native` (**default**, user decision 2026-12-17) | the checkpoint's NVFP4 / FP8 weights and activations on the block-scaled tensor cores (W4A4 / W8A8), as NVIDIA's own serving | KL mean 0.0135, top-1 100% | 33 ms / 0.39 s / 12.9 s | ~11 GiB process |
| `dequant-f16` | weights dequantized to f16 at load, f16 activations, cuBLAS f32 accumulation: closest to BF16 | KL mean 0.0116, top-1 100% | 79 ms / 0.75 s / 15.8 s | ~20 GiB process |
| `emulated` | dequant-f16 weights + fake-quantized activations (the native mode's reference) | KL mean 0.0146, top-1 98.3% | 84 ms / 0.79 s / 16.1 s | ~20 GiB process |

### Attention precision (`--attn` / `GROUT_NEMO_ATTN`)

| `--attn` | what |
|---|---|
| `auto` (**default**, user decision 2026-12-17) | in `native` mode: FP8 attention for reads of at least 8192 tokens (`GROUT_NEMO_ATTN_FP8_MIN`; for a batch, its longest read), f16 attention below. In `dequant-f16` / `emulated`: f16 always |
| `f16` | f16 Q/K/V and MMAs (all reads) |
| `fp8` | e4m3 QKᵀ and PV on the block-scaled MMA, Hadamard-rotated Q/K (all reads, any mode) |

FP8 attention, native mode: 8K 0.39 -> 0.31 s, 64K 13.0 -> 7.9 s, 128K ~50 -> 28.8 s per read (+0.77 GiB arena at
128K). Accuracy vs BF16 (59 questions, mean of 4 qk-scale nudges since native mode is chaotic): KL 0.0155 vs
0.0147 with f16 attention, top-1 57.25 vs 58.25 of 59 (the same low-margin questions flip). With `auto`, reads
shorter than the threshold are bit-identical to `--attn f16`, and batched short reads stay bit-identical to single
reads. The server prewarms the FP8 path at startup (`GROUT_DECISION_PREWARM_FP8`, default threshold + 1, 2, 4, 8,
16, 0 tokens; empty = none).

Answers differ between modes within the drift above; within one mode they are deterministic (same request, same
bits), and in `native` mode also independent of the other requests a read is batched with (see "Scheduling").

Not supported: streaming, the OpenAI Decisions schema (`{model, input, questions: [...]}`, which vLLM and SGLang
serve at *their* `/v1/decisions`; we answer it with a 400 that says so), images / audio / video, LoRA, `joint`
reads.

Request bodies: any `Content-Type` is accepted; the body must be UTF-8 JSON (an object). Parsing follows Python
`json.loads` as far as the prompt can tell (`pyjson::parse_python_compatible`: correctly rounded floats, integral
`-0` -> `0`, integers outside i64/u64 rejected, lone surrogates and NaN/Infinity rejected).

## `POST /v1/decisions` (and `/api/v1/decisions`)

Request: `{"model"?: string, "state": any JSON, "questions": {name: question}, "assets"?: {}}`.
- `model`: optional. Absent, `null` or `""` pass; any other string must be one of the served names
  (`--served-model-name`, default `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` and the checkpoint directory
  name) else **404** `NotFoundError` `"The model `X` does not exist. Valid aliases: A, B."` (`param: "model"`); a
  non-string is 400. `model` is removed before preparation.
- Everything else goes to the upstream preparation unchanged, so its validation and error texts are upstream's
  (REFERENCE.md "Request and validation"): any other top-level field -> 400 `"Unsupported request fields: ['x'];
  this checkpoint accepts text decisions"`; `assets` must be `{}`; `questions` an object of 1..=512 named
  questions (insertion order is the answer order); question = `{type: "choice"|"score"|"noul", instructions: any,
  criteria?}`; choice `criteria` = object with >= 2 non-empty keys (option -> description), score `criteria` =
  array of >= 2 levels, noul `criteria` = null/missing or object with keys in {false, true}; <= 256 options.
- A body with `input` and an array `questions` (OpenAI Decisions schema) gets a 400 pointing here.
- `read_kwargs` (grout extension, same field and validation as `/v1/systemone`): `{"decision_attention_layout":
  ...}` selects the layout (see "Layouts"); removed before preparation.

### Layouts (`read_kwargs.decision_attention_layout`)
- `state_sees_own_question` (default, the checkpoint's `decision.json`): one fully bidirectional read per question
  (state + that question). Most accurate; cost grows with questions x state.
- `state_sees_no_questions` (throughput / packed, P5): **one** read `state ++ q_1 ++ ... ++ q_n`; the state attends
  only to itself, each question to the state and itself; question positions restart at the state length. The
  state is evaluated once, so an 8K state with 8 questions is ~8x and a 32K state with 32 questions ~26x faster than
  the accuracy layout. Answers differ from the accuracy layout (a different attention layout, as upstream).
- `state_sees_all_questions`: as above, but the state also attends to every question.
- Shared layouts are limited like upstream: the whole read <= the per-read token limit, Σ options <= 1024
  (`max_candidates_per_read`), else 400 with upstream's text (no automatic split).

Response 200:
```json
{
  "id": "decision-...",
  "object": "decision",
  "created": 1765900000,
  "model": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
  "answers": {
    "team":     {"type": "choice", "choice": "operations", "confidence": 0.998, "probabilities": {"billing": 0.0008, "operations": 0.9992}},
    "urgent":   {"type": "noul", "noul": 0.992},
    "severity": {"type": "score", "score": 1.997, "legend": {"0": "low", "1": "medium", "2": "high"}, "confidence": 0.996, "probabilities": {"0": 0.0008, "1": 0.0009, "2": 0.9983}}
  },
  "usage": {"input_tokens": 417, "output_tokens": 0, "total_tokens": 417, "unique_input_tokens": 189, "reads": 3}
}
```
- `answers`: an object in request question order; each value is exactly transformers `Question.answer` (key order
  included), computed by `answer::decide` from the option logits: `softmax(logits / temperature)` in f32 widened to
  f64, then:
  - noul: `{"type", "noul": p(true)}` (nothing else);
  - choice: `{"type", "choice": first argmax option, "confidence": max(0, (p - 1/n) / (1 - 1/n)), "probabilities": {option: p}}`;
  - score: `{"type", "score": Σ l·p_l (expected level), "legend": {level: description}, "confidence": max(0, 1 - Σ p_l|l - argmax| / uniform), "probabilities": {level: p}}`.
  Confidence is not a calibrated probability of correctness (model card).
- `usage` (no generation happens, so `output_tokens` is always 0 and `total_tokens = input_tokens`):
  - `input_tokens`: tokens the engine processed = Σ over reads of the prepared read length. In the accuracy
    layout every question is its own read that repeats the whole state, so the state counts **once per read**
    (= per question). This is what latency and cost scale with.
  - `unique_input_tokens`: logical tokens = the state (through the state separator `<SPECIAL_101>`) once plus each
    question's own tokens = `input_tokens - (reads - 1) * state_tokens`.
  - `reads`: number of model reads (= questions in the accuracy layout, 1 in a shared-state layout).
  - Shared-state layouts: the one read holds the state once, so `input_tokens` counts the state **once** and
    `input_tokens == unique_input_tokens`.
- Response headers (timing, for `scripts/decision_bench.py`): `x-grout-prepare-ms` (parse + tokenize),
  `x-grout-queue-ms` (time runnable but not running: from submission to the queue until the last read finished,
  minus service time; includes waiting behind other requests' reads between this request's reads),
  `x-grout-first-wait-ms` (submission to the start of the first read), `x-grout-service-ms` (sum of this request's
  read times on the worker), `x-grout-total-ms` (arrival to response).

## `POST /v1/systemone` (native-schema adapter)

The vLLM `StructuredDecisionRequest` schema with vLLM `NemotronDecisionStrategy` semantics:

| field | handling |
|---|---|
| `model` | as above (404 for unknown names) |
| `state` | required (400 `state is required`) |
| `questions` | required object (400 `questions must be an object of named questions`); empty -> 400 `questions: needs at least one question`; then upstream preparation as above |
| `instructions` (string), `chat_template_kwargs` (object) | null / empty only (another JSON type: 400 `instructions must be a string or null` etc.), else 400 `this model reads the checkpoint's own prompt, so it takes no instructions or chat_template_kwargs` (vLLM text) |
| `images`, `audio`, `videos` (lists) | null / `[]` only (another JSON type: 400 `images must be a list or null` etc.), else 400 `this model does not take image inputs` (etc.) |
| `read_kwargs` | null, `{}` or `{"decision_attention_layout": L}` with L = `state_sees_own_question` (default), `state_sees_no_questions` or `state_sees_all_questions` (see "Layouts"; vLLM accepts the first two); other keys / values -> 400 with vLLM's text |
| `joint` | `false` only; `true` -> 400 `joint: this model reads each question on its own; joint reads need DiffusionGemma` |
| `cache_salt` | accepted and ignored (no prefix cache) |
| `priority` | accepted (integer) and ignored (FIFO) |
| `request_id` | used for the response `id` (`decision-<request_id>`) |
| anything else | 400 `Unsupported request fields: ['x']` |

Response 200 (vLLM `StructuredDecisionResponse`):
```json
{"id": "decision-...", "object": "structured_decision", "created": 1765900000, "model": "...",
 "answers": {"urgent": {"type": "noul", "noul": 0.875, "probabilities": {"yes": 0.875, "no": 0.125}, "confidence": 0.875}},
 "usage": {"input_tokens": 139, "output_tokens": 0},
 "diagnostics": {"urgent": {"label_mass": 1.0, "argmax_is_label": true}},
 "joint": null}
```
Answers follow vLLM's `QuestionType.answer` with `label_mass = 1.0` (vLLM scores only the label codes for this
model), from the same probabilities as `/v1/decisions`:
- noul: `{"type", "noul": p(true), "probabilities": {"yes": p(true), "no": p(false)}, "confidence": max(p)}`;
- choice: `{"type", "choice", "probabilities": {option: p}, "confidence": p(choice)}` (unnormalized, unlike transformers);
- score: `{"type", "score": Σ i·p_i, "legend": {"i": level text}, "probabilities": {"i": p}, "confidence": p(argmax)}`.
  A non-string level is shown as its JSON text (vLLM uses Python `str()`; differs only for non-string levels).

Deviations from vLLM, all deliberate: question-level validation errors are upstream `prepare_decisions` texts (the
prompt reference), not vLLM's `build_question` texts; `output_tokens` is 0 (vLLM reports the one sampled token per
read); `usage` has no `unique_input_tokens` (vLLM's schema has none; use `/v1/decisions` for it).

## Errors

Every error is `{"error": {"message": str, "type": str, "param": str|null, "code": int (= HTTP status)}}`
(vLLM `ErrorResponse`).

| status | type | when |
|---|---|---|
| 400 | `BadRequestError` | invalid JSON / UTF-8, not an object, any upstream validation error (text unchanged), unsupported field, limit exceeded (below) |
| 404 | `NotFoundError` | unknown `model` |
| 413 | `PayloadTooLargeError` | body > `max_body_bytes` |
| 429 | `TooManyRequestsError` | admission refused: `max_active_requests`, `max_pending_reads` or `max_pending_tokens` full; `Retry-After: 1` |
| 503 | `ServiceUnavailableError` | queue timeout (first read did not start within `queue_timeout`), worker down (message = `/health` `worker_error`) / shutting down; `Retry-After: 1` |
| 504 | `GatewayTimeoutError` | `request_timeout` passed (from arrival: covers reading the body, waiting for a preparation thread, preparation, the queue, and the reads: checked between reads and, for reads >= 16K tokens, between layers) |
| 500 | `InternalServerError` | the engine failed (or panicked) on a read; the request fails, the worker continues |

A client that disconnects gets nothing; its request is cancelled (counted in `/health` totals `cancelled`).

## Limits (CLI flag / env var; defaults frozen here)

| limit | flag / env | default | checked |
|---|---|---|---|
| body bytes | `--max-body-bytes` / `GROUT_DECISION_MAX_BODY_BYTES` | 8 MiB (8388608) | while reading the body (413) |
| questions per request | `--max-questions` / `GROUT_DECISION_MAX_QUESTIONS` | 512 (checkpoint max; a lower value is enforced before preparation with upstream's text) | 400 |
| options per question | checkpoint `labels` | 256 | upstream (400) |
| single-token labels | checkpoint tokenizer | all labels are single tokens | upstream (400) |
| tokens per read | `--max-seq` / `GROUT_DECISION_MAX_SEQ` | 32768 (clamped to the checkpoint's 131072 before the engine arena is sized) | 400 `"<question>: <T> tokens exceed max_input_tokens=<N> of this server; input is not truncated"` |
| prepared tokens per request (Σ read lengths) | `--max-request-tokens` / `GROUT_DECISION_MAX_REQUEST_TOKENS` | 1048576 | 400 |
| attention cost per request (attended token pairs over all reads: length² for an accuracy read, the pairs the block mask allows for a shared-state read) | `--max-request-attention` / `GROUT_DECISION_MAX_REQUEST_ATTENTION` | 34359738368 (= 2 · 131072², about two full-length reads, ~110 s MVP) | 400 |
| request deadline (from arrival) | `--request-timeout-s` / `GROUT_DECISION_REQUEST_TIMEOUT_S` | 600 s | 504 |
| queue deadline (submission to first read) | `--queue-timeout-s` / `GROUT_DECISION_QUEUE_TIMEOUT_S` | 60 s | 503 |
| active requests (reading body, preparing, queued, running) | `--max-active-requests` / `GROUT_DECISION_MAX_ACTIVE_REQUESTS` | 64 | 429 |
| pending reads (all queued requests) | `--max-pending-reads` / `GROUT_DECISION_MAX_PENDING_READS` | 4096 | 429 |
| pending prepared tokens (all queued requests) | `--max-pending-tokens` / `GROUT_DECISION_MAX_PENDING_TOKENS` | 4194304 (~32 MiB of ids + positions) | 429 |
| concurrent preparations | `--prepare-threads` / `GROUT_DECISION_PREPARE_THREADS` | 2 | waits (bounded by active requests) |
| reads per batched forward | `--batch-max-reads` / `GROUT_DECISION_BATCH_MAX_READS` | 32 (1 = no multi-read batching) | scheduler |
| tokens per batched forward (each read rounded up to 64) | `--batch-max-tokens` / `GROUT_DECISION_BATCH_MAX_TOKENS` | 4096 (clamped to `--max-seq`; longer reads run alone) | scheduler |

Bounded preprocessing memory: at most `max_active_requests` bodies (<= `max_body_bytes` each) and at most
`prepare_threads` preparations at once. Preparation tokenizes the state and each question once, then checks the
per-read, per-request token and attention limits on the read lengths (and masks) before the per-question copies of
the state are built, so a rejected request never allocates them. Queued prepared reads are bounded by the
pending-token budget and each read's buffers are freed as soon as it has run.

## Scheduling

- One GPU worker thread runs one forward at a time (`ReadExecutor::run_read`; a shared-state request is one read).
- Multi-read batching: when the read at the head of the queue is short (<= `batch_max_tokens`), the worker adds
  the next read of further queued requests, in queue order, while the forward stays within `batch_max_reads` reads
  and `batch_max_tokens` tokens (a request whose next read does not fit keeps its place); if room is left, the
  batched requests add their following reads, one per request per pass (so a lone request with many short
  questions also batches). The reads run as one block-diagonal forward (`Engine::run_batch`, `packed::PackedBatch`):
  each read is attended only by itself, and each starts at a multiple of 64 tokens (the attention tile, padding in
  between), so in `native` mode every read's logits are bit-identical to running it alone, whatever it is batched
  with (`tests/nemo_packed.rs` `multi_read_batch_matches_single_reads`, `tests/nemo_server_e2e.rs`
  `native_default_vs_bf16_and_batching`). In `dequant-f16` / `emulated` mode cuBLAS picks shape-dependent kernels:
  batched logits differ from single reads by <= 2.5e-3 (set `--batch-max-reads 1` for strict reproducibility
  there). Gains (native, reads/s vs one at a time): 128 tokens 2.3-2.9x, 256 1.5-1.75x, 512 1.2-1.25x, 1K 1.13x,
  2K 1.04x; 32 concurrent clients: 256-token requests 79 -> 116-120 req/s, 1K 30 -> 34 req/s (`TODO.md`). Each
  batched request keeps its own deadline / cancellation / accounting: requests are admitted to a batch one by one
  (a cancelled or timed-out request is not pulled in), the batch's cancel check fires only when all of its
  requests are cancelled (batches are short; reads >= 16384 tokens never batch), `service` time is the batch time
  shared by tokens, and a batch that fails is re-run read by read so only the request with the bad read fails
  (`batch_fallbacks`).
- Runnable FIFO at read granularity: the worker pops the head request, runs its next read (or a batch, above), and
  requeues it at the tail if reads remain (round-robin; batched requests go back in batch order). A request with
  many questions alternates with every other queued request read by read; a 1-question request waits at most one
  forward per request ahead of it. Answers keep request order.
- Deadlines: the handler answers 503 (queue timeout, only while no read of the request has started) or 504
  (request timeout) at the deadline itself, even while the worker is busy with someone else's long read, and marks
  the request's `CancelToken`. The worker checks the token when the request reaches the head (before each read),
  and the executor checks it inside a read (the GPU engine between layers for reads >= 16384 tokens, after a
  per-layer sync; shorter reads are not interrupted once started). In-flight kernels are never preempted.
- Client disconnect: the handler future holds a drop guard that cancels the token, so remaining reads are skipped
  and a running long read stops at the next layer.
- Release: the active-request slot, the pending read/token charge and the prepared buffers are owned by RAII guards
  inside the queue entry, so success, errors, timeouts, cancellation, executor panics and shutdown all release
  them (`tests/nemo_server.rs` checks `/health` counters return to zero).
- Prewarm: the executor is built and `prewarm()`ed on the worker thread before the listener opens.
- Logging: one stderr line per request: reads, tokens, prepare / queue / first-wait / service / total ms; errors
  with status and message.
