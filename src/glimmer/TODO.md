# Muse Glimmer 1.5: status, measurements, open work

## Plan vs review: rulings (orchestrator, 2026-12-18)

The plan (`PLAN_MUSE_GLIMMER_1_5.md`) and the external review (`PLAN_MUSE_GLIMMER_1_5_REVIEW.md`) were weighed on their
merits; neither wins by default. "Checked" means the claim was confirmed in this repo's code or by arithmetic.

| Topic | Ruling | Why |
|---|---|---|
| Local KV ring (rev 1.1) | Review | Writing a chunk into a 2048 ring destroys entries its first rows need, and offsets cannot restore overwritten KV. Staging + commit + real snapshots |
| W4A16 decode == W4A16 verify (rev 1.2) | Third option | Review is right that it is not automatic (checked: f16-rounded weights vs scale-after-sum). But `oxide-kernels` `row_dot_r` already gives multi-row results with single-row bits, so aim for bit identity by construction; serial fallback only if that proves too slow |
| No beta=1 residual for O / down (rev 1.3) | Review | Post-norm sits between projection and residual. (A beta variant does exist, `gemm_f16_f32out_beta_raw`; it is just not applicable) |
| f16 safety of SwiGLU (rev 1.4) | Review on the audit, plan on the default | Checked: `silu_mul_tile` casts to f16. Audit the casts; build a BF16 path only if the audit finds a need |
| Slow reference path first (rev 3) | Review, with the plan's parallelism | Kept permanently as `--arith reference`; SIMT, attention and server work still proceed in parallel |
| W4A4 MLP prefill (plan 2b) | Plan, gated | Default if G2 passes; static vs dynamic scale decided by KL against BF16 |
| Separate correctness / quality gates, full-vocab KL (rev 2.1, 2.2) | Review | Top-k KL hides tail error |
| Partition test matrix (rev 2.3) | Review, trimmed | Test each axis against the baseline, not the full cross product |
| Point-mass acceptance for DFlash (rev 2.4) | Review | Exact for a deterministic selector; `qwen4/engine_spec.rs` already does it |
| chi2 script as gate (plan Gate 5) | Review | Checked: it prints and never fails. Diagnostic plus a real pass/fail rule |
| LM head staging (rev 4.1) | Review | 2.5 GiB in f16 (checked) |
| Attention staging cost (rev 4.2) | Review | ~0.12 ms/layer floor (checked); staging itself stays |
| Small-M kernel choice (rev 4.3) | Review | Microbenchmark, then choose |
| 1M context (rev 4.4) | Review | Report allocatable, executed, accuracy-tested and latency separately; ~117 PFLOP of global attention at 1M (checked) |
| Speculation default (plan: auto-on; rev 4.5: opt-in) | Middle | Auto-on only if it fits and measured throughput is better on representative prompts; otherwise opt-in |
| Milestones | All plan phases done, incl. vision and DFlash-2; video deferred | The user asked for the whole plan; server moved earlier (review) |

## Server (SRV): `src/server/glimmer_{chat,parse,worker,http}.rs`

Status: connected to the engine (next section) and tested live. The HTTP, chat and parser tests also run without a GPU
(scripted engine, real tokenizer and template).

Decisions:
- **JSON schemas are not enforced.** `response_format` puts the schema into the system prompt (as the template does);
  replies say so in an `x-grout-warning` header and a `warnings` field. Enforcement needs constrained decoding.
- `tool_choice`: `none` drops the tools; a named function starts the reply inside its call (no reasoning); `required`
  works with exactly one function, otherwise 400.
- The model cannot turn reasoning off: effort `none` / `minimal` are `low`.
- Snapshots: one at each prompt's end, one pinned at the end of the system messages (>= 512 tokens), LRU in
  `GROUT_GLIMMER_SNAPSHOT_MIB`. Truncation is preferred while the rings still hold the window.
- Control tokens in user text: the template escapes `<|` to `< |`; we follow it (byte-identical to upstream) and close
  its holes (`upstream_holes` in `testdata/glimmer/chat/cases.json`).
- Arguments of a tool call are valid JSON exactly when the call was complete and well formed.

Upstream, reproduced or worked around: `parse_response` turns a string parameter `123` into a number even when the
schema says string (we keep the string) and drops commentary (we return it as content).

Open: constrained decoding; `n > 1`, logprobs, penalties (refused with 400); one sequence at a time.

## REF: reference oracle and precision policy

Semantics, range audit and the full G2 table are in `REFERENCE.md` (§8, §9). Summary, real weights, 33,429 positions:

- G2 (KL vs BF16, limit 1.15x W4A16 and +0.005 nats): W4A4 MLP static 1.28x / +0.0079 and dynamic 1.23x / +0.0051 **fail**;
  NVFP4 global KV 1.10x / +0.0034 (own chunk quantized) and 1.01x / +0.0003 (own chunk exact) pass.
- f16 holds every text tensor (max 1459 in the residual stream); norms must accumulate in f32.

Open:
- [ ] G1 row p5000/2825: engine 2.2e-2 vs 1.7e-2 at most in three f16-cast samples (1.8e-2 with softmax rounding); unexplained, low priority.
- [ ] G2 on model-generated text and on contexts over 12K tokens (NVFP4 KV error may grow with length).
- [ ] DFlash-2 acceptance in REFERENCE.md §6 comes from four prompts of ~160 tokens; too few to rank selector or tap variants.
- [ ] The oracle has no second independent implementation on real weights; its assembly is checked against stock upstream on a tiny config.

## Text engine (CORE)

Code: `config.rs`, `weights.rs`, `kernels.rs`, `engine.rs`; tests `tests/glimmer_{kernels,reference}.rs`; tools
`examples/glimmer_kld.rs`, `benchmarks/src/bin/glimmer_bench.rs`. RTX 5090, NVFP4 checkpoint, real weights unless stated.

### Arithmetic
- `--arith reference`: staged f16 weights (`nvfp4_to_f16`) + cuBLAS f16 -> f32, cuTile attention, eager. The yardstick; do not
  optimize it.
- `--arith fast` (default): the same GEMMs in prefill; steps of 1..16 rows (decode, verify) use the cuda-oxide NVFP4
  projections, fused glue and split / merge attention, replayed from one CUDA graph per (row count, taps). Axes:
  `GROUT_GLIMMER_{ATTN=reference|fast, STEP=staged|simt, GRAPH=0}`.
- `--arith w4a4`: opt-in, W4A4 MLPs in prefill blocks. Fails G2 (KL 1.28x static / 1.23x dynamic, loss +0.0079 / +0.0051). 2.3x the
  prefill speed of W4A16 at 2048-row chunks. Static is ~1% faster than dynamic, hence the default scale.
- Debug: `GROUT_GLIMMER_CHECK_FINITE=1` (every layer's output), `GROUT_GLIMMER_PROFILE=1` (synchronized stage times), `GROUT_MEMLOG=1`.

### G1 (Reference vs the f32 W4A16 oracle; prompts of 23 to 8999 tokens, chunk 2048, commit ad3423b9)
- Logits pass: mean KL per prompt <= 3.4e-5 (limit 1e-3), max 7.0e-4, top-1 100%, prefill and 16 teacher-forced steps.
- **The original per-layer limit (every row <= 2e-2) fails** at p2600 row 2045 (5.2e-2), p5000 4093 and 2825, p9000 8998. Cause:
  a few rows amplify f16 activation rounding by two orders of magnitude over layers 17-50. Evidence (`GLIMMER_DRIFT=1`,
  `rounding_or_edge`): the error stays with the token when chunk edges move, is unchanged with a ring that never wraps, is there in
  one-shot prefill, and the oracle with f16 casts (no chunks, no ring) has 4.5e-2 at the same row and layers.
  Replacement rule: `compare_with_casts`.
- One row of the G2 tool-chat set has KL 0.32 against the W4A16 oracle (set mean 7.3e-4); see the open items.

### Speed (W4A16)
- Prefill pp8192: 3219 / 3418 / 3621 / 3895 tok/s with chunks of 1024 / 2048 / 4096 / 8192. At 2048 rows: cuBLAS 82%, dequant 9% (a
  fixed ~55 ms per chunk), attention 3.5% (17% at depth 32K), norms 3%, SwiGLU 2%. cuBLAS is at its peak: only fewer dequants
  (larger chunks) helped.
- Decode: 13 tok/s staged -> 95 tok/s fast (depth 0), 93 at depth 8192; first integration, SIMT geometry not final.

## Attention and KV (`attn.rs`, `kv.rs`, `oxide-kernels/src/glimmer_attn.rs`)

**Layout.** Local layers: one f16 ring per layer, `R = round_up(2047 + t_max, 64)` rows (4096 at chunk 2048), the open
block staged in its spare rows; commit = a host-side length change, rollback = nothing. Global layers: linear, f16
(1 KiB/token/layer) or NVFP4 (288 B). Departs from the review's separate staging buffer (no copy at commit) and from the
plan's 2048-row ring (its first rows would lose keys they need).

**Kernels.** `gl_prep` (QK norm, RoPE, cache write) then
- prefill (t > 16): `gl_attend`, cuTile, 64 queries x 64 keys, gate fused;
- blocks of 1..16 rows: `glm_attn_split_*` + `glm_attn_merge` (cuda-oxide): the 16 heads of a KV head share one CTA, so
  K / V are read once per token; split over the keys (local 8; global 16 / 32 / 64 by the token's position).
Every choice depends on absolute positions only: a row has the same bits in any block of 1..16 rows.

**NVFP4 "own chunk exact"** applies to prefill chunks only. Blocks of <= 16 rows read their own keys quantized, or a
verified row would differ from a decoded one. So does a last prefill chunk of <= 16 rows.

**Tuning notes**
- A `select` on the V tile that merges back into the common path costs every tile (f16 global 165 -> 192 TFLOP/s by
  moving V's load + MMA into each branch). Building the mask tiles inside the branch: no effect.
- Masked scores at -2e38 against an initial maximum of -1e30 give P = 0 without a second `select` (+4%, with the latency
  hint).
- Tile sweep (f16): 64x64 keys, occupancy 2 best; occupancy 3 36-42, 128 rows 57-69, 8 tokens x 16 heads 55-58, 4 x 16 heads 121-139
  TFLOP/s. Sharing K / V between heads does not pay in prefill: the MMAs are the limit.
- `unpack` + `convert_tile` from e2m1 in cuTile: 19 TFLOP/s against 75 with integer bit tricks.
- Split count is a compromise: 8 local splits cost 1.4 us/layer at M = 1 against 16, and save 8 us at M = 16.

**Numbers** (RTX 5090, `glimmer_attn_bench`, us/layer, K / V zero-filled; `glm` paths replayed from a CUDA graph)

| context | local M=1 / 16 | global f16 M=1 / 16 | global NVFP4 M=1 / 16 | prefill 2048 rows: local f16 | global f16 | global NVFP4 (own exact) |
|---|---|---|---|---|---|---|
| 2K | 13.6 / 18.8 | 11.3 / 25.0 | 11.0 / 24.4 | 441 (156 TFLOP/s) | 598 (172) | 1142 (90) |
| 32K | 13.6 / 18.8 | 33.0 / 118 | 28.8 / 102 | 440 (156) | 5857 (194) | 13608 (83) |
| 128K | | | | 530 (130) | 22905 (194) | 53352 (83) |
| 256K | 17.0 / 21.9 | 174 / 656 | 89 / 568 | | | |

Times include `gl_prep` (53 us local / 26 us global for 2048 rows). f16 decode at 256K streams K + V at 1.55 TB/s.
Accuracy on real projections (9000 tokens, layers 0, 3, 50, 51; `real_inputs_match_oracle`): f16 rel L2 against the f32
oracle median 2.3-3.8e-4, max 1.1e-3 per row. 1M positions: only a needle test (one key among 1M zeros) on both paths and formats; no
quality or latency measurement.

**Open**
- Local layers get ~3.5 us (M = 1) / 90 us (2048 rows) slower per layer past ~105K positions. Probably the slow range
  reduction of sin / cos for arguments above 105615 in `gl_prep` (not confirmed); a Cody-Waite reduction would avoid it.
- NVFP4 prefill decodes every K / V tile once per query tile. A decoded f16 copy per layer would fix that but needs the
  memory NVFP4 is meant to save.
- `glimmer_attn_kernels` is not in the JIT prewarm table (`src/jit_prewarm.rs`).
- `attn::tests::kernels_compile` compiles every specialization on the CPU without a CUDA context: run it before queueing
  for the GPU.

## SIMT: dense W4A16 projections and residual glue (`simt_gemv.rs`, `oxide-kernels/src/glimmer.rs`)

One kernel family for decode and verify (1-16 rows): e2m1 x e4m3 made exact f16 in registers, `mma.sync.m16n8k16` into f32, K split
over `W` warps, sums added in warp order, then `weight_scale_2`. The arithmetic does not depend on the number of rows, so a verify row has
a decode row's bits (the contract is written out at the top of `simt_gemv.rs`). `W` fixes the bits: never mix `W` for one projection.

Microbenchmark (`glimmer_gemv_bench --pdl`, synthetic weights, launches in a CUDA graph, 2026-12-18), us, plain f32 output:

| projection | best SIMT FMA, 1 row | ours, 1 row (GB/s) | 8 rows | 16 rows | SIMT FMA, 8 rows | staged dequant + cuBLAS, 1 / 16 rows |
| --- | --: | --: | --: | --: | --: | --: |
| qkvg 8704 x 6656 | 20.0 | 20.2 (1617) | 21.0 | 23.3 | 111 | 167 / 170 |
| o 6656 x 4096 | 9.8 | 10.2 (1499) | 10.8 | 13.6 | 38 | 34 / 36 |
| gate_up 39936 x 6656 | 87.4 | 88.2 (1696) | 89.5 | 101.0 | 296 | 899 / 919 |
| down 6656 x 19968 | 45.5 | 48.0 (1558) | 49.2 | 54.7 | 187 | 417 / 437 |
| lm_head 202048 x 6656 | 449 | 453 (1669) | 470 | 498 | 1468 | not run (2.5 GiB) |

- Cost of the bit identity against the fastest 1-row kernel of each shape: 166.6 vs 162.7 us a layer, 2.3% (FMA column = best of all
  sweeps, which flatters it). Under the 3% limit, so there is no separate fast 1-row family.
- SIMT FMA is faster than the tensor cores at 1 row only by that margin and loses from 2 rows on (time grows with the rows).
- 16 rows: the activations no longer fit L1 (213 KB for K = 6656, 639 KB for down), so two 16-row weight tiles share each activation
  load, per CTA (8 warps at W = 4) or per warp (`_r2`). down 66.6 -> 54.7 us.
- `mma.sync` accumulates with a small bias that grows with the length of the chain (max error relative to the largest output: down 3e-5 at
  W = 1, 7.5e-6 at W = 4, FMA 2e-7; staged f16 weights 1.5e-4).
- `tanh.approx` is only good to 2^-11; the softcap goes through `exp`.
- Wrong turn worth remembering: the first sweep showed 2.9-3.7 TB/s for W = 8, above the DRAM limit: the bench launched half the CTAs. It
  now poisons the output and checks it against the host.

## Engine behind the server (BACKEND): `backend.rs`, `memplan.rs`, `run_glimmer` in `src/server_main.rs`

Plain decoding, text only. Not connected yet: the device sampler and speculation, the drafter, images (`--mtp` and
`--image` are refused at startup). Where they go in: module docs of `backend.rs`; their bytes: `BackendOptions::{drafter,
images}`, already part of the plan.

### Memory plan
- On what CUDA reports as free, before the weights are read (fail early) and again after them. Order of concessions: prefill
  chunk, f16 -> NVFP4 KV (`nvfp4,own`, with the largest chunk again), optional drafter; never the requested context or
  anything set by a flag. One log line says what was chosen and why; a refusal names the shortfall and what would fit.
- Default 131072 tokens: f16 KV, chunk 8192. Planned buffers 4622 MiB, allocated 4610. Everything else (cuBLAS, modules,
  graphs) took 54-126 MiB; 512 are reserved for it and 512 stay unplanned (`GROUT_GLIMMER_RESERVE_MB`).
- Snapshots: at most 78 MiB each, `GROUT_GLIMMER_SNAPSHOT_MIB` (320) in the plan.

### Resume (G3), `tests/glimmer_backend.rs`, real weights, f16 and NVFP4 KV, engine base c8aceef5
- Truncated, restored (twice, after > 4500 other tokens) and continued contexts at cuts 500, 2047-2049, 4095-4097, 6100: all 200
  rows per format bit-identical to a cold run with the same block partition.
- Against one-shot prefill (other partition): f16 mean KL 2.5e-6, top-1 equal on 16 of 16. NVFP4: 8.8e-4, 3 of 16 top-1
  differ (gaps 0.23, 0.007, 0.007): decoded tokens read their own keys quantized, prefill chunks exactly. Not gated here.
- Image rows: "images" made of text embeddings give the text's bits, with runs across chunk edges.

### Latency
- A remainder of up to 48 tokens runs as step blocks instead of a prefill block (which dequantizes all weights first): time
  to first token of a 7-token remainder 108 -> 47 ms.
- `--max-seq-len auto` is the longest context with f16 KV (NVFP4 costs +0.006-0.009 nats/token on long decodes, so it needs
  `--kv-dtype nvfp4` or a context asked for by number that f16 cannot hold).
- `--max-seq-len auto --kv-dtype nvfp4`: 1048576 tokens, chunk 8192: buffers planned 6710 MiB, used 6780 with the runtime, 7787 MiB
  free after warmup. A 9060-token prompt: 3754 tok/s. `--max-seq-len 1048576 --kv-dtype f16` is refused before the weights
  are read (544 MiB short; suggests 1005568 or auto). Contexts near 1M were planned and allocated, not filled.
- Ready 5.2 s after process start (8.4 s the first time in a source tree: 13 kernels are compiled and recorded).

## SPEC: sampler and speculative loop (`sample.rs`, `spec.rs`)

Real weights, f16 KV, base c8aceef5 + drafter 0c3ac662 (tests in `tests/glimmer_spec_model.rs`, run with `GLIMMER_REQUIRE=1 GLIMMER_ARITH=fast`):
- Blocks of 1..16 rows, every rejection position, starts 200 / 2040 / 4090: logits and KV equal serial decoding bit for bit (2448 rows, and 408 next steps).
- Speculative text equals plain text, ten prompts x 256 tokens, greedy and T 1.0 / top-p 0.95 / top-k 64: 66 of 66 runs with model-free drafters, 40 of 40 with DFlash.
- Distribution gate (two-sample, 3 prompts, 1000 draws per arm, replayed drafts rather than DFlash): accepts the real rule, rejects one that takes a draft unseen one time in four.
- DFlash on those prompts, tok/s: plain 94-95; adaptive 115 to 846, i.e. 1.2x (story, sampled) to 8.9x (a repeated list); adaptive beats fixed 16 rows in all 20 cases. These are 10 built-in prompts, not the acceptance sweep.
- Round at 16 rows: draft 2.2 ms, verify 12.8, sampling 0.04 greedy / 0.38 sampled (0.36 of it is the kernel).
- Costs, ms, sampled, depth 500 / 4000: verify 1 row 10.59 / 10.84, 8 rows 11.25 / 11.50, 9 rows 12.27 / 12.51, 16 rows 13.22 / 13.51; draft 2.25 / 2.50. `FIXED_COSTS` holds their means: re-measure with `round_costs` when kernels change.

Server: `Sampler::set` per request, `spec::feed` for every part of a prompt, `spec::first_token`, `spec::run`; after `run` cut the token list to `engine.len()`. The drafter's length must follow the cache: `Drafter::truncate(n)` with every KV truncate and restore, `reset` with reset. Keep a drafter snapshot (`Drafter::snapshot`, 40 MiB of pinned host memory at most) next to each KV snapshot: cutting it instead is correct but leaves it without context when the ring has moved on, and drafts fail until it refills (15.7 against 2 tokens per round in `resumed_context_with_drafter`).

Open: top-k above 64, or top-p / min-p without top-k, sample on the host (slow); costs above 4K of context come from the running measurement only; no presence penalty; the sampler stays outside the step graph (gain below 0.5% of a round, estimated).
