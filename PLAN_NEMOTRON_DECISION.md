# Nemotron-3.5-Decision-8B-NVFP4 in grout: implementation plan

Status 2026-12-17: **P0–P5 implemented and gated** (unattended run; summary and open items in
`src/nemotron_decision/TODO.md` "Final integration"). CHECKPOINT A: dequant-f16 default, native W4A4 opt-in.

History 2026-12-16: CHECKPOINT 0 approved by the user ("implement the plan", unattended run): all §2 recommendations
(a)–(e) taken as written. The orchestrator makes later checkpoint calls from the gate data and records them in
`src/nemotron_decision/TODO.md`.

Checkpoints: NVFP4 at `/home/jason/src/hf_models/nemotron_decision_8b_nvfp4` (rev ef1a265d1bb1), BF16 reference at
`/home/jason/src/hf_models/nemotron_decision_8b_bf16` (repo `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`).

Inputs:
- The 2026-12-16 survey of `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`:
  - `config.json`, the safetensors header, `decision.json`, `decision_template.jinja` and `tokenizer_config.json`;
  - from the BF16 repo: `modeling_nemotron_decision.py`, `decision_utils.py` and `decision_attention.py`;
  - transformers 5.26 `ministral3`.
- Same-day measurements on this RTX 5090: grout's non-causal fmha at this model's shape, and the hosted Jev /
  Gemini Decision 2 APIs (§1.4).

When this plan and the pinned Python reference disagree on model/API semantics, the reference wins. Numerical
parity uses the matching arithmetic mode (§3, P0), not BF16 as a proxy for quantized correctness. Facts below marked
*(verify P0)* come from the survey but were not checked against a reference run.

**Approach in one line:** this is a classifier, not a language model. A "read" is a single bidirectional
prefill, and the answer is the softmax of a few lm_head rows at one marker token. Build a small layer-major
prefill-only engine in `src/nemotron_decision/` on grout's existing kernels: the non-causal fmha, ModelOpt NVFP4
loading, cuBLAS and RoPE. Serve it from its own binary. None of the decode machinery (KV cache, CUDA graphs per
step, SIMT GEMVs, speculation, prefix cache) applies.

---

## 1. The model

`NemotronForDecision`, `model_type` `ministral3`, `is_causal: false`. Base checkpoint: Nemotron-Labs-Diffusion-8B
(from Ministral-3-8B).

```
hidden 4096, layers 34, vocab 131072, untied lm_head, RMSNorm eps 1e-5 (plain w·x̂, no +1)
attn: 32 q heads, 8 kv heads (GQA 4), head_dim 128, no q/k norm, no bias, no sliding window, BIDIRECTIONAL
      RoPE YaRN: theta 5e6, factor 16, original_max 16384, beta_fast 32, beta_slow 1, mscale = mscale_all_dim = 1
      (attention_factor 1), plus a Llama-4-style query scale q *= 1 + 0.1·ln(1 + floor(pos / 16384))
      (identity below position 16384)
MLP:  SwiGLU (silu), intermediate 14336
max context per read 131072
```

### 1.1 Readout and the decision API
- The prompt is built by `decision_utils.prepare_decisions` and `decision_template.jinja`:
  - a "state" (context) and one or more questions;
  - Python `json.dumps(ensure_ascii=False)` formatting;
  - `sanitize_control_tokens` cleanup;
  - token 101 separates states.
- The readout token `<SPECIAL_100>` (id 100) is appended. Its final-norm hidden state is multiplied by the lm_head
  rows of the question's label tokens; softmax uses the per-type temperature (all 1.0 in `decision.json`).
  Upstream `marks` are **exclusive endpoints**: gather row `mark - 1`, not row `mark`. Store endpoint and row
  indices as distinct fields/types in prepared reads and fixtures; assert the gathered token is id 100.
- Question types:
  - **choice:** up to 256 single-token codes (A..Z, a..z, 0..9, AA..);
  - **score:** up to 256 levels; the answer is an expected level;
  - **noul:** yes/no as A/B.
- Confidence semantics follow transformers `Question.answer` *(verify P0: not read yet)*.
- Two attention layouts:
  - **accuracy** (`state_sees_own_question`, default): one fully bidirectional read per question;
  - **throughput** (`state_sees_no_questions`): state + several questions in one read with a block mask. The state
    sees only the state, each question sees the state + itself, and question positions restart after the state.
- The hosted API shape to mirror is OpenRouter's `POST /api/v1/decisions` with body `{model, state, questions}`
  (observed 2026-12-16), or TypeSafe's native `/v1/systemone`.

### 1.2 Quantization (ModelOpt 0.48, MIXED_PRECISION)
- **NVFP4 W4A4, 139 linears:**
  - U8 packed `[N, K/2]`;
  - e4m3 `weight_scale` `[N, K/16]`;
  - f32 `weight_scale_2`;
  - static f32 `input_scale`.
  - 250 steps of W4A4 quantization-aware distillation.
- **FP8 W8A8 per-tensor, 99 linears:** e4m3 weight, f32 `weight_scale` and `input_scale`. These are attention in
  layers 0–18, 22 and 25, and the MLP in layers 0–3 and 33.
- **BF16:** embeddings, lm_head, norms.
- **File size:** 7.09 GB (FP4 codes 2.83, FP4 scales 0.35, FP8 1.76, BF16 embed + head 2.15).
- **Per forward:** about 4.9 GB of linear weights. The embedding is only gathered, and lm_head only needs the
  candidate rows.
- **Read the per-module format from `quantization_config`**; don't infer it from layer index.

### 1.3 Memory
- **No KV across steps.** A read is processed layer-major (whole sequence through layer l, then l+1), so only one
  layer's K/V exists at a time.
- **Weights dequantized to f16 at load** (MVP option, §2b): ~13.81 GiB (14.83 GB) of f16 linears + 1.0 GiB
  `embed_tokens` on GPU. Keep the untied BF16 `lm_head` (1.0 GiB) on host/mmap: readout gathers ≤256 candidate
  rows on CPU in f32 (`<0.5 ms`), saving 1.0 GiB VRAM and preserving BF16 precision. (`embed_tokens` can also
  be host-gathered if VRAM gets tight.) Fitting a 128K read in 32 GB is a **gate**, not assumed.
- P0/P1 must produce a peak-live allocation table (bytes and GiB; do not mix decimal GB with GiB), covering:

  | buffer at 131072 tokens | size / lifetime requirement |
  |---|---|
  | f32 residual `[T,4096]` | 2.0 GiB; persistent through layers |
  | f16 Q / K+V | 1.0 GiB / 0.5 GiB; `Q` padded to `T.next_multiple_of(64)` for FMHA `MappedPartitionMut` |
  | f16 attention output `[T_pad,4096]` | 1.0 GiB; padded to `T.next_multiple_of(64)`, O-proj reads `0..T` |
  | chunked norm / QKV / MLP scratch | chunk-bounded (e.g. `C = 8192`: ~0.25 GiB for f16 norm + f32 QKV chunk, plus MLP/quant scratch) |
  | O / down output | 0 GiB extra: add `beta = 1.0` to `src/cublas.rs` (`gemm_f16_f32out_*`) to accumulate directly into `f32` residual |
  | RoPE tables, positions, readout, GEMM/fmha workspaces | measure; include persistent and temporary allocations |
  | weights, loader staging, CUDA/JIT overhead, allocator reserve | measure steady state **and** load/prewarm peaks |

- Declare aliases and last-use/free points, with no assumed reuse across asynchronous work without ordering.
  Chunk QKV and MLP projections: feed each `[C, 6144]` f32 QKV chunk directly into a fused `qkv_rope_pack` kernel
  that writes f16 `Q[c..c+C]` and head-major `K/V[:, c..c+C]`, eliminating full-`T` QKV and transpose-source
  buffers. Pre-allocate (or lazily grow to `--max-seq`) a reusable engine-owned activation arena so variable-length
  server requests do not fragment VRAM. Dequantize one module at a time at load and release source/staging buffers;
  do not retain both full packed and f16 copies in the MVP. Use `GROUT_MEMLOG` to verify loading, prewarm and the
  maximum-length forward with a documented safety reserve (~20–21 GiB expected peak at 128K).

### 1.4 Cost per read on the 5090
| | 8K | 64K | 128K |
|---|---|---|---|
| attention, f16 fmha non-causal, ×34 layers (**measured**, ~218 TFLOP/s) | 0.17 s | 11.0 s | 45.3 s |
| linears, cuBLAS f16 at ~210 TFLOP/s (assumed; 14.8 GFLOP/token) | 0.58 s | 4.6 s | 9.2 s |
| **MVP total** | **~0.75 s** | **~15.6 s** | **~54 s** |
| linears, hypothetical all-FP4 at ~500 TFLOP/s (optimistic bound, not mixed-model P4) | 0.24 s | 1.9 s | 3.9 s |
| **All-FP4 lower-bound total** (f16 attention; excludes glue) | ~0.4 s | ~13 s | ~49 s |
| Gemini Decision 2 API, median wall (measured) | 0.26 s | 0.85 s | — |
| Jev 1.14 via OpenRouter, median wall (measured) | 0.16 s | 0.54 s | ~1.5 s (120K, one cold call) |

- **Attention:** at 128K it is ~83% of a read and already runs at the f16 tensor-core peak (as fast as cuBLAS).
  Only lower-precision attention can shorten long reads (Later, §3).
- **Short reads:** compute-bound past ~60 tokens. A 1K read is ~70 ms with cuBLAS linears; ~30 ms is an
  all-FP4 optimistic bound, before glue and launch overhead.
- **P4 forecast:** weight each projection by its actual FLOPs and assigned format, not its module count:
  `linear_time = FLOPs_NVFP4 / rate_FP4 + FLOPs_FP8 / rate_FP8_or_f16 + conversion_overhead`.
  Measure the 99 FP8 linears' path before publishing a mixed-model speedup; the all-FP4 row is not a target.
- **Kernel measurements:** benchmark in jj change `rymqwvxk` (child of the plan's base change),
  `examples/fmha_noncausal_bench.rs`. `fmha_prefill_causal_mapped`, CAUSAL=0, BM=BN=64, LAT=2, occupancy 2.
  BM=128 tiles collapse to ~20–80 TFLOP/s.

---

## 2. Decisions for the user (CHECKPOINT 0)

### (a) Code layout. Recommend: `src/nemotron_decision/` + a separate binary.
- New module with `config.rs`, `weights.rs`, `engine.rs` (layer-major forward, memory plan), `rope.rs` (YaRN table
  + q-scale), `readout.rs`, `prompt.rs` (prepare_decisions port), `answer.rs`.
- New `[[bin]] grout-decision` serving the decision API. `grout-server` (chat completions) is untouched, matching
  the Qwen4 decision to keep separate server paths.
- Kernels are called through the `grout` lib. Shared new kernels (dense FP4/FP8 GEMMs) live outside the model
  module so Qwen4/Inkling prefill can use them.
- Rejected:
  - a separate crate with copied kernels (forks the JIT cache, cuda-oxide build and context fixes);
  - an arm inside `grout-server` (its worker model is built around chat and decode).

### (b) MVP linear format. Recommend: dequantize to f16 at load, cuBLAS f32-acc (W4A16 / W8A16).
- Simplest path; maximum-length memory fit must pass §1.3.
- Maintain two explicit arithmetic modes: **dequant-f16** (W4A16 / W8A16) and **checkpoint-emulated**
  (W4A4 / W8A8, quantize then dequantize activations before the f16 GEMM). P0 supplies independent oracles for
  both. Emulation must cover FP8 as well as NVFP4 and is part of P1, not deferred to P4.
- Separate implementation parity against the same-mode oracle from quality drift against BF16. CHECKPOINT A
  chooses the shipping mode using both gates; a low BF16 KL cannot excuse disagreement with a same-mode oracle.
- If activation emulation is needed for quality, ship that f16-GEMM path first; native P4 GEMMs are a performance
  optimization, not the only way to obtain checkpoint-like arithmetic.
- Alternative: per-layer dequant into scratch (`qwen4/dense.rs` pattern), only if memory gets tight.

### (c) Scope. Recommend: accuracy mode only for v1; throughput (packed) mode in P5.

### (d) Activation quantization. Recommend: checkpoint-defined scaling, verified in P0.
- NVFP4 uses block-16 local scales plus the checkpoint's static global `input_scale`; it is not a single
  per-tensor round-to-FP4 operation. Pin the exact scale convention, e4m3 block-scale encoding, FP4 rounding,
  saturation, zero-block behavior and scale application order from ModelOpt/reference behavior.
- FP8 uses the module's static per-tensor `input_scale`, with pinned e4m3 variant, rounding and saturation.
- Apply emulation at **every projection input**: Q/K/V and gate/up after their norms, O after attention, down
  after SiLU-mul. Q/K/V or gate/up may share quantized input only if their metadata is compatible.
- Dynamic per-row scaling is a separate experimental mode, not a silent fallback; it needs its own oracle and
  quality gate if static scaling clips on long reads.

### (e) Attention precision. Recommend: f16 only until the MVP passes its gates.
- FP8 / FP4 attention are Later items, opt-in behind KL gates. The checkpoint was not QAT'd for low-precision
  attention.

---

## 3. Phases, gates, checkpoints

Conventions: as `src/qwen4/PLAN.md` §3. In short:
- jj workspaces per agent, changes described `nemo P<n> <area>: …`, no bookmarks.
- Build outside the GPU lock; run under `gpu-run -m … -M …`.
- Python under `systemd-run --user --scope -q -p MemoryMax=<N>G -p MemorySwapMax=0`.
- Big outputs go under `/home/jason/src/hf_models/`, never `/tmp`.
- cuTile rules: f32 length scalars, ping-pong read+written tensors, fresh `ExecutionContext` per chunk.
- Kill poll loops before finishing. Tell subagents the memory-guard rule.

### Phase 0: references, numerical contracts and golden data (~2–3 days, no engine code)
1. Download both checkpoints to `/home/jason/src/hf_models/`:
   - NVFP4 (7.1 GB);
   - BF16 (~17 GB).
   Use `grout-download`. Record immutable checkpoint/tokenizer revisions, file hashes, Python dependency versions,
   remote-code revision, CUDA/attention backend and reference container digest in the fixture manifest.
2. `scripts/nemotron_decision_reference.py`:
   - Environment: uv / PEP 723. transformers 5.26 with the `decision` module; the existing env is
     `~/.cache/uv/environments-v2/qwen4-kld-reference-*`.
   - Run the BF16 model **on the GPU** under `gpu-run`, `eval()` and `torch.inference_mode()`. An fp32 CPU run
     does not fit in 31 GB RAM. Require a memory-efficient non-causal attention backend; verify no T×T mask or
     attention-score tensor is materialized before attempting long fixtures. Cap PyTorch BF16 GPU reference runs
     at ≤32K tokens (unfused PyTorch MLP intermediates at 128K would OOM 32 GiB VRAM).
   - Use layer hooks to select positions and immediately copy only those rows to CPU; do not retain full
     per-layer hidden states on GPU. Upstream decision forward rejects extra kwargs such as
     `output_hidden_states`; use hooks rather than generic Transformers output flags.
   - Pass the prepared `marks`/candidate selection through the decision path (or explicitly gather selected
     rows before the head). An unmarked forward can materialize full `[T,vocab]` logits and must not be used.
   - Dump, per test case:
     - prompt ids;
     - per-layer hidden states at a fixed subset of positions (all positions only for short cases);
     - the readout hidden state;
     - option probabilities and the `Question.answer` output.
3. **Test set** (`testdata/nemotron_decision/`), ~50 cases:
   - model-card examples;
   - synthetic choice/score/noul cases at 256, 1K, 8K and 32K tokens;
   - one case beyond 16K positions (exercises the q-scale and YaRN);
   - edge cases: 256-option choice, control tokens in user text, non-ASCII, floats in JSON;
   - actual prepared-read lengths 63/64/65 and 127/128/129, projection/MLP chunk boundaries, and q-scale
     boundaries 16383/16384/16385. Include a 131072-token memory smoke case and 131073-token rejection case;
     long numeric fixtures may sample positions, but must include first/last and marker rows.
4. **Golden prompt prep:**
   - `scripts/decision_prompt_reference.py` runs `prepare_decisions` and writes ids + positions + mask layout per
     case.
   - Check that `tokenizers` (the crate version grout pins) loads this `tokenizer.json`. If it can't, this is the
     first blocker.
5. Read `Question.answer` and record confidence/score semantics in `src/nemotron_decision/REFERENCE.md`, together
   with the YaRN formula, RoPE layout (split-half vs. interleaved), the q-scale and the mask layouts.
6. **Mandatory independent quant-matched oracle:** build a small white-box PyTorch `nn.Linear` wrapper around
   `modeling_nemotron_decision.py` implementing ModelOpt NVFP4/FP8 dequant and activation fake-quant per
   `quantization_config`. It must support both dequant-f16 and checkpoint-emulated modes and dump representative
   dequantized weights, quantized activation codes/scales, projection outputs, layer states and final
   probabilities. Do not reuse grout's decode/quantize implementation in the oracle. Optionally run the vLLM image
   `vllm/vllm-openai:nemotron-3.5-decision-8b` (pin its digest) as a black-box end-to-end probability cross-check
   to confirm the PyTorch wrapper matches NVIDIA's serving stack, rather than trying to instrument vLLM internals.
7. Freeze in `REFERENCE.md` before parallel P1 work:
   - the quantization formulas/edge cases from §2d, per-projection scale metadata, and the exact dequant-f16
     rounding order `f16(code * e4m3_scale * weight_scale_2)` (checking for subnormal underflow);
   - tensor layouts (including `T.next_multiple_of(64)` padding for `Q`/`attn_out`), dtypes, ownership/lifetimes,
     fusion compatibility, chunk contracts and prepared-read fields (ids, positions, endpoint marks, readout rows,
     labels);
   - independently calibrated parity tolerances for dequant, projection, layer and probability comparisons,
     including FP8 and NVFP4 attention/MLP layers and long-position cases; set BF16 quality thresholds separately.
   Layer 0–3 are all FP8 and **cannot** establish NVFP4 tolerances. If the oracle or long-read reference path is
   blocked, resolve it at P0 rather than treating BF16 drift as an implementation test.

### Phase 1: loader + eager forward (~2–3 days; agents A (loader + dequant) and B (engine + rope + readout) in parallel)
1. `config.rs`:
   - Parse `config.json` + `quantization_config`.
   - Validate what the kernels support: head_dim 128, GQA divisible, `is_causal` false, rope type yarn.
2. `weights.rs`:
   - Per-module format dispatch (NVFP4 / FP8 per-tensor / BF16). Adapt the ModelOpt parsing in
     `qwen4/weights.rs:88-105, 658-705`, which is expert-specific today.
   - Fuse `q|k|v` and `gate|up` rows at load only where formats/layouts permit. Retain each original projection's
     row range, quant format, `weight_scale`, `weight_scale_2` (where present) and `input_scale`; never replace
     distinct scales with one fused scale. Dequant-f16 may fold `weight_scale_2` into f16 weights and fuse after
     independent decoding, provided the P0 oracle matches the exact `f16(code * e4m3_scale * weight_scale_2)`
     rounding order. Emulated/native quant paths must split projection GEMMs or input quantization when scales
     differ; test deliberately unequal scales even if the checkpoint happens to share some.
3. Dequant kernels:
   - NVFP4 dense → f16: adapt `nvfp4_tile_f16`, `src/inkling/kernels.rs:2396`. Apply both scale levels.
   - FP8 e4m3 per-tensor → f16.
   - Unit tests against a host decode of a few rows straight from the safetensors.
4. `rope.rs`:
   - YaRN `inv_freq` and correction ramp on the host.
   - Write a dedicated chunked `qkv_rope_pack` kernel reading `[C, 6144]` f32 QKV directly from cuBLAS and writing
     f16 `Q[c..c+C, Hq, D]` (with YaRN RoPE + per-position q-scale) and head-major f16 `K/V[Hkv, c..c+C, D]`
     (with YaRN RoPE on K). This avoids an unnecessary `f32→f16→f32` roundtrip through `rope_seq_f16`
     (`src/kernels.rs:573`) and eliminates full-`T` QKV and transpose-source buffers. Existing fmha `qk_scale` is
     scalar, so it keeps `1/sqrt(head_dim)` while the kernel applies the row-varying q-scale.
   - Pass the global chunk start `position_start` for each chunk (never reset to zero). Explicit restarted
     position ids in P5 require a per-token position-id variant.
   - Test at positions just below and above 16384, and at 131071.
5. `engine.rs`, layer-major:
   - pre-allocated (or lazily grown to `--max-seq`) reusable activation arena;
   - embedding gather (BF16 → f32 residual);
   - per layer:
     - RMSNorm (`f32` residual → `f16` chunk, plain `w·x̂`, no `+1`);
     - chunked QKV GEMM via `cublas::gemm_f16_f32out_*` (`CUBLAS_COMPUTE_32F` — do not call `gemm_f16_op`, which
       defaults to `CUBLAS_COMPUTE_16F` on sm_120);
     - `qkv_rope_pack` into `Q` `[T_pad, Hq, D]` and `K/V` `[Hkv, T, D]`;
     - `fmha_prefill_causal_mapped` CAUSAL=0, `EVEN_K=0` (when `T % 64 != 0`), BM=BN=64, occ 2, as in
       `examples/fmha_noncausal_bench.rs`. Allocate `Q` and `attn_out` padded to `T_pad = T.next_multiple_of(64)`
       for `MappedPartitionMut`;
     - O GEMM (`gemm_f16_f32out_*` with `beta = 1.0`, reading rows `0..T` of `attn_out`) accumulating directly
       into `f32` residual;
     - RMSNorm;
     - gate|up GEMM, token-chunked (bound scratch at 128K);
     - SiLU-mul;
     - down GEMM (`beta = 1.0`) accumulating directly into `f32` residual.
   - Checkpoint-emulated mode inserts per-projection quantize/dequantize at every boundary listed in §2d,
     including the O input. Preserve distinct input scales when fused weights cannot share one input.
   - Memory plan with `GROUT_MEMLOG` per §1.3; 131072 tokens must fit including load/prewarm peaks.
6. `readout.rs`: accept a `&[usize]` slice of readout rows (`mark - 1` per exclusive endpoint, ready for P5),
   gather and apply final norm, copy those few f32 rows to host, multiply against the ≤256 candidate rows of the
   host/mmap'd BF16 `lm_head` in f32, and apply temperature-scaled softmax.
7. Example CLI (`examples/nemo_run.rs` / `examples/nemo_kld.rs`): read a prepared-ids file, print option
   probabilities. Keep `src/main.rs` (`grout` generation CLI) untouched.
- **Gate 1a — implementation parity:** compare weights, activation codes/scales, projection outputs, sampled
  per-layer states, readout hidden states and option probabilities to the independent **same-mode** P0 oracle.
  Test both modes, FP8 and NVFP4 attention/MLP, unequal projection scales, and positions beyond 16K. Use the
  frozen P0 tolerances, not a tolerance inferred from BF16-vs-quantized drift.
- **Gate 1b — model quality:** separately report mean/max KL, probability error and top-1 agreement versus BF16
  for both modes on the test set, using the agreed quality thresholds. Report quant-matched vLLM results when
  available. Noise controls vary QKV/O and MLP chunk sizes and repeat runs; neither should change semantics.
- **CHECKPOINT A (user):** choose dequant-f16 or checkpoint-emulated MVP (decision (b)) after parity and quality
  gates pass; record reads/s at 1K / 8K / 64K / 128K and peak memory versus §1.3–1.4.

### Phase 2: prompt prep + answers (~1–2 days; can start after P0, parallel to P1)
- `prompt.rs`: port `prepare_decisions`:
  - render `decision_template.jinja` via `minijinja` (already in `Cargo.toml`, with a custom `py_json_dumps`
    filter) or a direct Rust port if the template is simple;
  - Python `json.dumps(ensure_ascii=False)` byte-exact on `serde_json::Value` (with `preserve_order`), covering
    separators, escaping, non-ASCII, and float repr edge cases (`1.0` vs `1`, `-0.0`, `1e-4` / `1e16` thresholds);
  - `sanitize_control_tokens`;
  - single-token label check;
  - state separator;
  - positions and mask layout for accuracy mode (throughput mode layouts in P5).
- `answer.rs`: choice / score / noul decoding and confidence, per `REFERENCE.md`.
- **Gate 2:** every golden case matches id for id and position for position. Answers match the reference given
  reference probabilities.

### Phase 3: server (~1–2 days)
- `grout-decision` binary on the existing axum scaffolding (`src/server/`), without reusing its unbounded job
  channels. Freeze the supported API subset before implementation:
  - document exact request/response/error schemas, route aliases (`/v1/decisions` versus hosted
    `/api/v1/decisions`), defaults, ordering, confidence fields, model validation and unsupported fields;
  - implement `/v1/systemone` only with an explicit native-schema adapter and fixtures, not a route alias that
    assumes the two APIs have identical shapes; no streaming in v1;
  - validate question/option counts, body size, single-token labels and fully prepared per-read token limits;
    cap aggregate prepared tokens **and** estimated attention cost (`sum(read_length²)`) per request;
  - define `usage`: accuracy mode repeats state for each question, so processed input tokens count that state
    once per read. If logical unique tokens are exposed, use a separate documented field.
- One GPU worker, one read at a time (batching in P5). Use a bounded admission queue and explicit overload
  errors; bound preprocessing/admitted token memory as well as GPU jobs. Freeze numerical limits in config/docs.
- Use a FIFO of runnable requests at **read** granularity: after one read, requeue a request with remaining
  questions at the tail (round-robin). Bound active requests and pending reads so a many-question request cannot
  monopolize the worker. Preserve response ordering.
  Set queue/request deadlines, cancel on disconnect, and check cancellation/deadlines between reads and layers
  (in-flight kernels are not preempted). Because CUDA launches are async (all 34 layers can enqueue in `<5 ms`),
  long reads (`T >= 16K`, ≥50 ms/layer) must sync or poll a per-layer `CUevent` before checking cancellation so
  disconnects actually abort remaining layers; short reads skip per-layer sync and check between reads. Release
  request buffers on all exits; document timeout/error behavior.
- JIT seed / prewarm for the shapes used (memory `cutile-jit-warmup-cost`), so the first request does not pay
  ~15 s per kernel variant.
- **Gate 3:** end-to-end golden requests match selected-mode reference probabilities within tolerance and decoded
  answers; schema/error/usage fixtures pass. Test saturation, aggregate-limit rejection, deadlines, disconnect
  cancellation, fairness and memory release. Publish a latency table at 1K / 8K / 64K, measured the same way as
  the API benchmark (`decision-bench` scripts), separating queue time from service time.

### Phase 4: fast linears (~3–5 days; tuning-heavy)
- **Dense W4A4 GEMM:**
  - single-term block-scaled `mmaf_scaled`, adapted from `moe_up_fp4` / `fp4_tile_product`
    (`src/qwen4/moe_kernels.rs:496-607`) and `examples/fp4_mma_probe.rs` — dropping Qwen4's second FP4 term and
    dynamic per-row `amax` reduction in favor of one `mmaf_scaled` per K-tile + a scalar
    `weight_scale_2 * input_scale` epilogue;
  - activations quantized to NVFP4 with the exact P0 block/global-scale contract at every projection boundary;
    fuse compatible quantizers into RMSNorm, attention-output conversion (O input) and SiLU-mul epilogues;
    split quantization/GEMMs when fused projections have incompatible scales;
  - weights stay in the checkpoint's packed layout. Removing **all** f16 linear copies frees ~14 GB gross,
    not net: subtract retained packed weights/scales, activation/scale scratch and any FP8 f16 fallback copies.
- **FP8 W8A8:** first measure FP8 MMA throughput on the 5090. Then either:
  - MXFP8 MMA with unit e8m0 scales + a per-tensor epilogue (from `mx8_term` / `moe_up_mx8`,
    `src/inkling/kernels.rs:2751,3241`); or
  - keep these 99 linears on dequant + cuBLAS if the gain is small, retaining FP8 activation emulation when
    checkpoint-emulated mode was selected. This fallback changes speed/memory, not the arithmetic contract.
- Tile shapes: N ≥ 64 tiles only (N < 64 is 2–8× slower; memory `cutile-perf-pitfalls`). Avoid occupancy hints that
  hang the JIT.
- **Gate 4 — optimized parity:** native kernels match independently quantized/dequantized operand GEMMs,
  projection/layer outputs and final probabilities within P0 tolerances; compare directly against the validated
  checkpoint-emulated engine, not just a BF16 KL number. Retain the separate CHECKPOINT A BF16 quality gate.
  ABBA versus the selected P1 mode (memory `bench-clean-baseline`); report per-format and end-to-end speedups
  with measured conversion costs and net memory savings. Use the mixed-format forecast in §1.4; no blanket
  2–2.5× linear speedup assumption.
- Shared-kernel follow-up: offer the dense FP4 GEMM to Qwen4/Inkling prefill.

### Phase 5: throughput mode + batching (~1–2 days; optional)
- Block-mask attention variant: segment ids per token, classified per tile as full / empty / partial. Fully masked
  tiles are skipped; measure partial-tile/masking overhead rather than promising packing is never slower.
  Extend RoPE to explicit per-token positions for question-position resets; scalar chunk starts are insufficient.
- Multi-read batching: varlen block-diagonal launches for many short reads (the 1K regime, where per-launch
  overhead matters).
- **Gate 5:** packed-mode probabilities match the Python reference run *in packed mode*. Accuracy mode is a
  different attention layout, so it is not a valid comparison. Golden layouts come from P2.

### Later (not planned in detail)
- **FP8 attention** (~1.7× on attention; long reads go from ~54 s to ~31 s at 128K). Opt-in, KL-gated.
- **FP4 attention**, SageAttention3-style: per-block Q/K quantization, two-level P scaling; ~3–4×, so 128K drops to
  ~15–19 s. High accuracy risk: attention was not QAT'd.
- Bring `examples/fmha_noncausal_bench.rs` (jj change `rymqwvxk`) into `benchmarks/`.

---

## 4. Testing

- **Kernel tests:** `tests/nemo_dequant.rs` (NVFP4 / FP8 dense dequant vs host decode), `tests/nemo_rope.rs`
  (YaRN table + q-scale vs a Python dump), and `tests/nemo_fp4_gemm.rs` (P4, vs f16 GEMM on dequantized operands).
- **Model tests** (`--ignored --test-threads 1`, need the checkpoint): `tests/nemo_reference.rs` (Gate 1a/1b),
  including same-mode intermediate checks, tail/chunk boundaries, unequal scales and maximum-length memory.
- **Ordinary CPU CI tests** (not ignored): `tests/nemo_prompt.rs` (Gate 2 committed goldens and endpoint-to-row
  conversion), answer decoding and server schema/limit tests; no GPU or full checkpoint required. GPU queue/
  cancellation integration tests run separately under the GPU lock.
- **Accuracy:** `examples/nemo_kld.rs` computes option-prob KL + top-1 over the test set (`--chunk N` for the noise
  control).
- **Benchmarks:** `nemo_bench` (reads/s and per-read latency at given lengths, with `--mode accuracy|packed`).
- **Records:** `src/nemotron_decision/TODO.md` holds measured numbers and open work.

---

## 5. Risks

| risk | effect | mitigation |
|---|---|---|
| Prompt prep differs from Python (JSON spacing, float repr, sanitize rules) | wrong ids, plausible-looking but wrong answers | P2 byte-exact goldens; fuzz JSON values |
| grout's `tokenizers` version can't parse this `tokenizer.json` | blocker | check in P0.4; bump the crate if needed |
| Dequant-f16 MVP drifts from trained W4A4/W8A8 numerics | lower decision accuracy | independent same-mode oracle; ship P1 emulation if needed, separately gate BF16 quality |
| Fused projections lose distinct scales | plausible but incorrect quantized outputs | retain per-projection metadata; unequal-scale tests; split incompatible quantizers/GEMMs |
| Maximum-length activations or load staging exceed VRAM | OOM despite nominal weight fit | peak-live table, chunk QKV/O/MLP, measure load/prewarm/forward with reserve |
| Queue or multi-question requests are unbounded | memory exhaustion and starvation | bounded admission, aggregate cost limits, read-level fairness, deadlines/cancellation |
| YaRN / q-scale formula errors | only visible past 16K positions | P1.4 tests above 16384; long reference case in P0.3 |
| FP4 GEMM tuning on sm_120 cuTile (tile cliffs, occupancy-hint JIT hangs) | P4 slips | f16 path stays the fallback; known pitfalls in memory notes |
| FP8 MMA slow on GeForce | FP8 layers stay on cuBLAS | measure first in P4 |
| Long reads are slow (~15 s at 64K vs <1 s hosted) | product fit | the limit is f16 attention at peak; only low-precision attention (Later) moves it. Position the engine for short / private reads. |
| BF16 reference has ~17 GB weights plus activations/workspace | OOM or contention with other GPU jobs | `gpu-run -M`; inference mode, memory-efficient attention, selected-row CPU hooks and marked readout; dump once, reuse |

---

## 6. Sequencing

```
P0 ──► P1 A ∥ B ──► CHECKPOINT A ──► P3 ──► P4 ──► P5 (optional)
  └──► P2 (parallel with P1) ──────────┘
```

After CHECKPOINT 0 approval, start P0's tokenizer check and reference feasibility probes. P1 A/B parallelism starts
only after P0 freezes loader/engine layouts, quantization metadata and buffer ownership interfaces. P2 depends on
P0's prompt/answer goldens. P3 needs P1 + P2 and the documented API/admission contract.
If multi-question-per-state workloads are a primary target, consider scheduling P5 (throughput/packed mode, which
evaluates the state once across all questions for a potential 10–20× speedup on long multi-question requests) ahead
of P4 (fast linears).
Revised nominal effort: **~9–15 working days through P4**, plus **~1–2 for optional P5** (sum of phase estimates,
not a parallelized calendar commitment). P0 oracle/backend feasibility can expand this; re-estimate after its gate.
No 128K-fit, API-compatibility or mixed-format speed claim is accepted before its corresponding validation gate.
