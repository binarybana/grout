# Muse Glimmer 1.5: status, measurements, open work

## Plan vs review: rulings (orchestrator, 2026-12-18)

The plan (`plans/done/PLAN_MUSE_GLIMMER_1_5.md`) and the external review (`plans/done/PLAN_MUSE_GLIMMER_1_5_REVIEW.md`) were weighed on their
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

### Rulings made during the run (failed gates included)
- 2026-12-18 22:45 Text activations: f16, no BF16 path. Audit: max 1459 over 33,429 positions (45x margin), f16 rounding error 8x below bf16. Norm sums, residual and softcap in f32. Vision tower: separate audit (vendor reports overflow in the last fc2).
- 2026-12-18 22:25 Local KV: one ring of R >= 2047 + t_max rows with the current block staged in the spare rows (no separate buffer).
- 2026-12-18 22:30 Final norm uncentered (measured loss + both checkpoints).
- 2026-12-18 ~23:20 G2 result (33,429 positions, full-vocab KL vs BF16): W4A16 0.0630; W4A4 static 1.28x / NLL +0.0079 FAIL; W4A4 dynamic 1.23x / +0.0051 FAIL; NVFP4 global KV 1.10x (own chunk quantized) and 1.01x (own chunk exact) PASS.
  - **MLP: W4A16 is the default everywhere**, prefill included (replaced on 2026-12-19, below). W4A4 prefill is an explicit opt-in (`--arith w4a4`), help text quotes these numbers. Limits were fixed before measuring and are not being moved. The plan's >= 7000 tok/s prefill target assumed W4A4; report W4A16 and W4A4 prefill speeds separately.
  - **KV: `--kv-dtype auto` (default)** = f16 while the requested context fits next to the enabled components, else NVFP4 with own chunk exact; explicit `f16` / `nvfp4` override. Log which one was chosen.
  - W4A4 + NVFP4 KV together (1.31-1.34x): allowed only when both are requested explicitly, with a warning.
  - Caveats: the checkpoint was QAT-trained with quantized MLP activations, so KL vs BF16 is not a direct quality measure; nothing beyond 12K tokens or on generated text was tested.
- 2026-12-18 ~23:40 G1 per-layer misses (76ad72e5) are amplified f16 rounding, not an edge bug: present one-shot and with a never-wrapping ring; the f16-cast oracle shows 4.5e-2 at the same row and layer range (ours 5.2e-2). The original 2e-2 per-row limit FAILS and is reported as such; it ignored this noise floor.
  Replacement criterion, fixed before cast samples s1/s2 (and all p5000/p9000 casts) were seen: per prompt, over all sampled rows of the per-row max-over-layers error, the engine's median, p90 and max are each <= 1.5x the largest of the 3 cast samples' same statistic; AND the median engine/cast ratio of rows within 8 of a multiple of 2048 is <= 1.5x that of the other rows (catches edge bugs). Single rows that miss are listed, not gated. Logits limits unchanged.
- 2026-12-19 NVFP4 KV, chunk-split comparisons (fixed before the multi-row measurement): the f16 limit (1e-3) does not apply, because code flips and "own chunk exact" make results depend on the split by design. Criterion: over >= 200 rows from >= 3 prompts, mean KL(split A, split B) under NVFP4 KV <= mean KL(NVFP4 KV, f16 KV) on the same rows with the same split, and top-1 agreement between splits >= 98%. I.e. the split may not cost more than quantizing the cache does. Block-vs-serial and graph-vs-eager under NVFP4 stay bitwise requirements (own block exact applies to prefill only).
- 2026-12-19 Default prefill chunk may go up to 8192 if G1/G3 pass at that size and the extra ring + scratch bytes are in the memory plan (auto shrinks the chunk before it shrinks context or drops a component).
- 2026-12-19 PDL off by default for all projection/glue kernels (M=1 1.2% faster, M=16 ~1% slower). The intermittent glue bit-identity failure is EXPLAINED: the test filled its buffer with a memset not ordered with the stream (fails 11/25 PDL on, 21/25 PDL off; 0/25 with a sync). Not a kernel bug. SIMT frozen at 2bfa74e0 (zmpuowzx).
- 2026-12-19 `--kv-dtype nvfp4` and auto both mean own-chunk-exact; plain nvfp4 is env-only (failed the split gate by one row of 241; not rerun).
- 2026-12-19 Vision gate 4: the plan's limits (rel L2 2e-2, min cosine 0.999) FAIL on 9 of 12 images; f16 rounding alone also misses the cosine limit. Replacement: rel L2 <= 1.5x the worst of 4 f16-floor variants (same factor as the text gate) + end-to-end mean KL <= 1e-3 on identical pixels.
- 2026-12-19 Image position order: ij, from the config flag and three upstream implementations; our own test on 32 tables does not distinguish the orders.
- 2026-12-19 G1 replacement criterion: PASS on all 3 prompts (worst ratio 0.65 of 1.5 allowed; 0.76-1.17 against s0 = plain rounding alone, since s1/s2 carry extra jitter). Edge check passes (no excess near multiples of 2048). Measured on an older attention kernel: CORE reconfirms on the final base. Open, low priority: p5000 row 2825 above all cast samples (2.2e-2 vs max 1.7e-2; the engine itself varies 2.4x there between chunk sizes).
- 2026-12-19 Final engine base: wwulompr 1759148c (integrated as xwpkvrnq).
- 2026-12-19 Speculation default, criterion fixed before the sweep: at T=1.0 / top_p 0.95 / top_k 64, adaptive must beat plain on the mean of each of the 6 categories and never fall below 0.95x plain on any prompt. Otherwise opt-in. Evidence so far (2 prompts, final base): greedy 94 -> 241 tok/s, sampled 94 -> 212, text identical.
- 2026-12-19 NVFP4 global KV: decoding at 16K-27K costs +0.0061 +- 0.0013 (code) / +0.0088 +- 0.0018 (prose) nats/token vs f16 KV, over the G2 limit of +0.005 (10 of 10 stretches worse); on the G2 sets it passes (1.12x, +0.0029). Ruling: `--max-seq-len auto` = largest context that fits with **f16**. NVFP4 is used only when (a) `--kv-dtype nvfp4`, or (b) an explicit --max-seq-len does not fit with f16 and --kv-dtype is auto; both log a quality note. Needles: 5/5 at 33K and 131K for both formats.
- 2026-12-19 Vision last-block gate: limit stays 1.5x the worst of the 4 original floor variants. The 16-sample floors were added after failures and only for failing images, so they are explanation only. Recorded as FAILED: small fc2 max (4.88e-4 vs floor 1.36e-4), white layer.49 (3.63e-2 vs 1.50e-2), checker fc2 max (1.02e-3 vs 6.02e-4). Usability of images is decided by the end-to-end KL gate (<= 1e-3 from files).
- 2026-12-19 Speculation sweep, 20/24 prompts (reasoning pending): all identical, lowest sampled adaptive ratio 1.389 (prose 3).
- 2026-12-19 Speculation ON by default (criterion fixed before the sweep, passed): 24 prompts, 96/96 drafted runs identical; sampled adaptive category means code 3.07x, long code 2.93x, chat 2.00x, prose 1.63x, tools 5.79x (short formulaic outputs, flattering), reasoning 3.22x; lowest prompt 1.39x. Limits: harness not server, prompts < 4096 tokens, 4 prompts per category.
- 2026-12-19 VISION frozen: tower qpquvuno f1867cb2, wiring twkxmnlu 6d9f8648. Position order ij settled by element-wise match with the vendor's code (statistics lean the other way by ~2 SE on tall images; documented). JPEG end-to-end gate FAILED (6.0e-3 vs 1e-3; zune-jpeg vs libjpeg-turbo, max 4 levels; a bf16 tower has 6.6e-3 on the same image): accepted and documented, no C decoder. White layer-49 miss unexplained; given to REVIEW.
- 2026-12-19 **USER DECISION: NVFP4 global KV is the default.** It replaces three rulings above: `auto` = f16 while it fits, `--max-seq-len auto` = the largest f16 context, and W4A4 + NVFP4 KV only when both are asked for. `--kv-dtype auto` or no flag is now `nvfp4,own` (own prefill chunk exact) whatever the free memory; `--kv-dtype f16` is the opt-out; a format is never replaced by another (f16 that does not fit is refused, with a tip); plain nvfp4 stays behind `GROUT_GLIMMER_KV_PLAIN=1`. W4A4 stays opt-in and now meets NVFP4 KV by default, so the warning fires for it and names `--kv-dtype f16`.
  - **The cost was known when this was decided and is still a missed limit:** +0.006 to +0.009 nats/token on long decodes against f16, over the +0.005 fixed before the measurement. Missed, accepted by the user.
  - **Split gate (`nvfp4_splits`): top-1 limit 98% -> 97.9%, relaxed after the measurement; since replaced by a relative limit, see below** (plain nvfp4: 236 of 241 = 97.93%, which failed the original limit). `nvfp4,own`, the default, met the original limit (98.76%). The KL condition is unchanged.
  - **USER DECISION, split gate KL limit** (the top-1 limit stays 97.9%): the split KL may be at most the KL that quantizing *every* row of the cache
    costs (plain `nvfp4` against f16 KV, same rows and split, ~0.06 at every chunk size), no longer the format's own KL to f16 KV. That one goes to 0
    as the chunks grow, because a chunk reads its own rows exactly, so the gate failed at 2560, 4096, 6144 and 8192 before any change, and at 2048 with
    the expanded KV (2.27e-2 > 2.20e-2; the old path 1.96e-2 <= 2.12e-2). **This loosens the gate after the measurement**: the worst split KL
    seen is 3.5e-2 (chunk 8192).
  - **USER DECISION: the top-1 limit is relaxed too.** It was 97.9%; now a split may miss no more top-1 tokens than plain `nvfp4` misses against f16 KV on the same
    rows. The test now runs at 2048 and at 8192, which the server picks when memory allows. **This loosens the gate after the measurement**: at 8192 both
    defaults failed 97.9%, and the larger run below was undecided. 241 rows, against chunks of 1500 (bold = below the old limit):

    | arithmetic, KV | 2048: KL, top-1 | 8192: KL, top-1 |
    |---|---|---|
    | w4a4x2, nvfp4,own,fp8 (default) | 1.00e-2, 99.17% | 3.39e-2, **97.51%** |
    | w4a4x2, nvfp4,own | 2.04e-2, 97.93% | 2.71e-2, **97.51%** |
    | fast, nvfp4,own (previous default) | 2.27e-2, 99.17% | 3.53e-2, **97.10%** |
    | fast, nvfp4,own,fp8 | 1.88e-2, 97.93% | 3.38e-2, **95.44%** |

    The previous default failed it there too, before any of this work (97.10%). A larger chunk reads more rows exactly, so the two splits differ more.

    **Larger run, 2026-12-19 (`examples/glimmer_splits.rs`, rules fixed before it): UNDECIDED.** 7700 rows of 18 new documents (<= 9000 tokens), 95% intervals from
    resampling documents. It reproduces the gate's 97.51% and 3.39e-2 on the gate's own prompts.

    | 8192 against 1500 | top-1 | KL | KL of plain nvfp4 to f16 |
    |---|---|---|---|
    | w4a4x2, nvfp4,own,fp8 (default) | 98.14% [97.69, 98.56] | 5.2e-3 | 1.02e-2 |
    | w4a4x2, nvfp4,own | 98.22% [97.73, 98.68] | 5.6e-3 | 1.02e-2 |
    | fast, nvfp4,own (previous default) | 98.44% [98.02, 98.81] | 3.8e-3 | 9.6e-3 |
    | w4a4x2, f16 KV | 100%, same logits | 0 | |

    Default minus previous default, paired: +0.30 points of misses [-0.01, 0.60], KL +1.5e-3 [0.3e-3, 3.0e-3]. 64% of the default's misses have a top-2 gap below 0.1.
    With the relative limits `nvfp4_splits` passes at 2048 and 8192 for `w4a4x2` and `fast`; closest: fast with nvfp4,own,fp8 at 8192, 11 misses of 13 allowed.
    The top-1 figure depends on the text: the first 1500 tokens agree by construction (1350 rows); without them the default is at 97.75%. Documents range
    from 95.9% (tool chat) to 99.8% (Rust).
- 2026-12-19 **USER DECISION: two-term FP4 prefill and MXFP8 prefill attention are the default** (`--arith w4a4x2`, KV `nvfp4,own,fp8`). `--arith fast` is the
  previous default, W4A16 with f16 attention; `GROUT_GLIMMER_ATTN_FP8=0|1` sets the attention alone. Decode and verify are W4A16 as before. Evidence, whole stack
  (real weights, 4179 rows): KL against BF16 0.98x W4A16's (1.04x without tool chat), loss -0.0012 nats/token; 4096 tokens decoded after 128K of prompt, MXFP8 on
  against off: +0.0031 (code) and -0.0029 (prose), each +- 0.0015; needles 5 of 5 at 300K, twice. Not tested: task accuracy of sampled replies.
  Image gate (`multimodal_end_to_end`, limit 1e-3 unchanged, `GLIMMER_ARITH`): **fails 11 of 12 cases** with the new default against 9 of 12 with `nvfp4,own`
  in W4A16; mean over the 12 cases 1.75e-3 against 1.71e-3, worst 2.56e-3 against 2.74e-3 (the two new misses are `square`, 1.04e-3). With f16 KV the new
  prefill passes all 12. So it is still the NVFP4 KV that misses the limit.

  | prefill, tok/s (mean of two runs) | before | W4A4x2 + expanded KV | + MXFP8 attention |
  |---|---|---|---|
  | 2048 rows, depth 0 | 3486 | 8556 | 8122 (noisy) |
  | 2048 rows, depth 32K | 2647 | 6346 | 6622 |
  | 2048 rows, depth 128K | 1539 | 3496 | 4855 |
  | 8192 rows, depth 128K | 1736 | 3810 | 5114 |
  | 300,224 tokens from empty | 187 s | 86 s | 59 s |

- 2026-12-19 Other models (REGRESS): 57 of 57 requests identical for Inkling, Qwen4 and Nemotron, speed and memory unchanged.
  Accepted side effect: `tojson` (`src/server/template.rs`) prints floats below 1e-4 as Python's `json.dumps` does (`1e-05`,
  not `0.00001`), as in transformers; Inkling prompts containing such values change. Tested by `python_floats_and_clock`.

- 2026-12-19 Image gate with the default KV (`multimodal_end_to_end`, limit unchanged: mean KL <= 1e-3): f16 passes all 12
  cases (worst 3.8e-4); **`nvfp4,own` FAILS 9 of 12** (1.5e-3 to 2.7e-3; `square` passes at 8.0e-4). The oracle's own image
  embeddings give the same KL, so it is the KV format on these prompts, not the vision path.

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
- `--arith fast`: the same GEMMs in prefill; steps of 1..16 rows (decode, verify) use the cuda-oxide NVFP4
  projections, fused glue and split / merge attention, replayed from one CUDA graph per (row count, taps). Axes:
  `GROUT_GLIMMER_{ATTN=reference|fast, STEP=staged|simt, GRAPH=0}`.
- `--arith w4a4x2` (default, with MXFP8 attention over NVFP4 KV): two-term FP4 activations in prefill blocks (own section below). Passes G2; 2.1-2.8x the prefill speed of W4A16.
- `--arith w4a4`: opt-in, W4A4 MLPs in prefill blocks. Fails G2 (KL 1.28x static / 1.23x dynamic, loss +0.0079 / +0.0051). 2.3x the
  prefill speed of W4A16 at 2048-row chunks. Static is ~1% faster than dynamic, hence the default scale.
- Debug: `GROUT_GLIMMER_CHECK_FINITE=1` (every layer's output), `GROUT_GLIMMER_PROFILE=1` (synchronized stage times), `GROUT_MEMLOG=1`.

### G1 (Reference vs the f32 W4A16 oracle; prompts of 23 to 8999 tokens, chunk 2048, commit 76ad72e5)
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

## Two-term FP4 prefill (`--arith w4a4x2`, `fp4x2.rs`)

Opt-in (2026-12-19). Prefill blocks multiply the packed NVFP4 weights of all four projections natively (`mmaf_scaled`) by `a ~= g (c1 S1 + c2 S2)`:
the input's NVFP4 rounding plus the NVFP4 rounding of what is left, **one** row scale `g` for both terms, so one weight load and one
f32 accumulator serve both (recipe in the module docs, the same as `fp4x2_shared_fake_quant`). No weight staging. Step blocks
(decode, verify) are those of `fast`, bit for bit; `fast`, `w4a4` and `reference` keep the base's bits (hashes of logits and cache).

### GEMM rate (`glimmer_fp4x2_bench`, synthetic, TFLOP/s of the W4A16 product; staged = dequantization + cuBLAS)

| rows | | qkvg 8704 x 6656 | o 6656 x 4096 | gate_up 39936 x 6656 | down 6656 x 19968 |
|---|---|---|---|---|---|
| 512 | cuBLAS / staged | 191 / 134 | 229 / 197 | 194 / 139 | 209 / 150 |
| | two launches of `gemm_nvfp4` | 325 | 330 | 381 | 363 |
| | one kernel | 503 | 430 | 497 | 448 |
| 2048 | cuBLAS / staged | 205 / 185 | 231 / 222 | 207 / 187 | 221 / 201 |
| | two launches | 371 | 393 | 422 | 387 |
| | one kernel | 555 | 547 | 548 | 628 |
| 8192 | cuBLAS / staged | 237 / 230 | 234 / 231 | 237 / 230 | 219 / 214 |
| | two launches | 415 | 409 | 432 | 431 |
| | one kernel | 571 | 530 | 543 | 615 |

- The K tile decides: 256 beats 128 (470-515) by 10-20%; 512 falls to 200-220, so do 256 rows or 256 weight rows per tile. At K 64: 260-285.
- Row groups (`gm`) matter for gate|up only (465 -> 560); one setting, 16, for all.
- At most 1024 rows: 64 x 128 or 64 x 64 tiles when they need fewer waves of CTAs (`fp4x2::tiles`). All tiles give the same bits.
- Error against the f64 product of the same operands: at most 8.6e-6 of the sum of magnitudes (K 19968), 1.8-2.0x that of the one-term
  kernel, whose accumulation chain is half as long.

### Quantizers
- 780-900 GB/s of f16 input at 8192 rows. The norm writes the codes itself (`post_add_pre_quantize`): 715 against 896 us at 8192 rows,
  level at 2048, 5% of the whole prefill at 64 rows. Same bits as norm + quantizer.
- **A fused SwiGLU quantizer does not pay**: the row scale needs the whole row, so gate|up (1.3 GB at 8192 rows) is read twice. Best of 12 tile / occupancy
  choices 1471 us, SwiGLU + quantizer 1457; 89 against 50 at 512 rows. Removed.

### Memory
None of its own: the plan is that of `fast`. Codes (9/8 byte per value) live in `swiglu`, or in `proj` for the down input, once the SwiGLU has read it.
Between blocks of use both are free, so **attention may use both as scratch** (beyond the qkvg columns of `proj`); only `rs` (4 bytes per row) is extra state.
`stage` is not used in prefill at all.

### Quality (real weights, `glimmer_kld`, chunk 2048, 4179 sampled rows, ratios to W4A16 with f16 KV, paired s.e.)

| prefill, global KV | KL ratio | without tool chat | NLL minus W4A16 | G2 | emulation (REFERENCE.md, 33,429 rows) |
|---|---|---|---|---|---|
| w4a4x2, f16 | 1.027 ± 0.020 | 1.017 ± 0.005 | +0.0011 | pass | 1.014 / 1.010 / +0.0007 |
| W4A16, nvfp4,own | 1.010 ± 0.022 | 1.040 ± 0.015 | +0.0000 | pass | 1.009 / 1.024 / +0.0003 |
| w4a4x2, nvfp4,own | 1.033 ± 0.026 | 1.033 ± 0.007 | +0.0003 | **pass** | 1.021 / 1.038 / +0.0004 |

Relative input error on one prompt: 0.0079 (q k v gate), 0.0073 (o), 0.0085 (gate up), 0.0063 (down). With f16 KV the logits did not depend on how a prompt was cut into
prefill blocks (12 of 12 cuts bit-identical, blocks of 17 to 4096 rows); cuBLAS does not have this property.
Directly against W4A16 (same rows, f16 KV): KL 3.3e-3, 3.4e-4 without tool chat, NLL +0.0011.
Resume from a truncation or snapshot gives the cold run's bits with both KV formats (184 of 184 rows each). A partition that moves rows between
prefill and step blocks mixes two arithmetics (as a decoded reply in a W4A16 / FP4 context always does): mean KL 5.1e-3 over 16 rows (one
row 7.6e-2), 4.6e-3 for 24 steps at 4090 against `reference`. Both exceed the 1e-3 the tests hold W4A16 to, so with `GLIMMER_ARITH=w4a4x2` they only report it.
Step blocks on a cache that an FP4 prefill wrote (`--mode decode`, 1024 tokens, then up to 11K in step blocks, nvfp4,own, 3411 rows): KL 0.991 ± 0.071 of
the same after a W4A16 prefill, 0.976 ± 0.010 without tool chat, NLL +0.0019. (The tool's default of 192 rows says 1.26 ± 0.27: one tool-chat row.)
Not tested: prompts over 12K tokens, image quality.

### Speed (tok/s, ABBA against the untouched base, chunk 8192, default KV; mean of the two medians)

| | W4A16 base | W4A16 here | w4a4 base | w4a4 here | **w4a4x2** | vs W4A16 base |
|---|---|---|---|---|---|---|
| pp512 | 2724 | 2745 | 6856 | 6969 | **7602** | 2.79x |
| pp2048 | 3479 | 3447 | 8169 | 8163 | **8494** | 2.44x |
| pp8192 | 3874 | 3864 | 8191 | 8167 | **8067** | 2.08x |
| pp2048 at 32K | 2651 | 2577 | 4654 | 4579 | **4676** | 1.76x |

(The second pass at 32K ran about 5% slower for all three modes of this build; the first pass: 2662 / 4704 / 4801.)
Synchronized stages, w4a4x2, pp2048: GEMM 73%, norms 10%, attention 7%, SwiGLU 6%, quantize 3.5%. pp8192: GEMM 72%, attention 11.5%,
norms 8%, SwiGLU 5%, quantize 3%. At 32K attention is the largest stage (47%, 202 ms), the GEMMs 42%.

### Short prompts
17 to 64 rows take 21 ms (logits included), step blocks 13 ms per 16 rows: here remainders of up to 16 tokens, not 48, run as step blocks (`short_prefill`).
The GEMM tile depends on the row count, so the warmup launches all three (`warm_prefill_tiles`); from an empty manifest, 60 requests of 1 to 8192 tokens compiled nothing.

## Attention and KV (`attn.rs`, `kv.rs`, `oxide-kernels/src/glimmer_attn.rs`)

**Layout.** Local layers: one f16 ring per layer, `R = round_up(2047 + t_max, 64)` rows (4096 at chunk 2048), the open
block staged in its spare rows; commit = a host-side length change, rollback = nothing. Global layers: linear, f16
(1 KiB/token/layer) or NVFP4 (288 B). Departs from the review's separate staging buffer (no copy at commit) and from the
plan's 2048-row ring (its first rows would lose keys they need).

**Kernels.** `gl_prep` (QK norm, RoPE, cache write) then
- prefill (t > 16): `gl_attend`, cuTile, 64 queries x 64 keys, gate fused; over NVFP4 KV see "Expanded KV" below;
- blocks of 1..16 rows: `glm_attn_split_*` + `glm_attn_merge` (cuda-oxide): the 16 heads of a KV head share one CTA, so
  K / V are read once per token; split over the keys (local 8; global 16 / 32 / 64 by the token's position).
Every choice depends on absolute positions only: a row has the same bits in any block of 1..16 rows.

**NVFP4 "own chunk exact"** applies to prefill chunks only. Blocks of <= 16 rows read their own keys quantized, or a
verified row would differ from a decoded one. So does a last prefill chunk of <= 16 rows.

**Expanded KV** (prefill chunks, `nvfp4,own`, both paths). `gl_expand` decodes the layer's committed rows once to f16, `gl_prep`
puts the chunk's exact K / V behind them, `gl_attend` runs its f16 form. Decoding every tile in the inner loop had cost 57% of
the speed (the pass over the exact own rows cost nothing).
- No memory of its own: the f16 copy lies in the arena behind the q|k|v|gate columns (previous layer's gate|up, `y`, staged
  weights), the softmax state in `swiglu`, all dead during attention. `engine_scratch_is_dead_memory` fills them with NaN before every
  layer: same logits. The old own-rows buffer is gone (8 MiB at chunk 8192).
- One pass holds 416,256 positions at chunk 2048, 719,360 at 4096, and more than the model has at 8192. Longer contexts take
  several passes with the softmax state saved in between; the bits are those of one pass.
- The several-pass variant (`SEG = 1`) is slower, 155 against 192 TFLOP/s: any load or store of the accumulator tile makes tileiras
  choose 4 warps per CTA instead of 8. Forcing 8 (`num_worker_warps_per_cta`) gave 88. Not solved.
- Plain `nvfp4` (experiments) and `GROUT_GLIMMER_KV_EXPAND=0` (comparisons) use the old path. Not the bits of the old path: the
  keys are summed in other tiles. Error against an f64 reference: 1.0002x the old one (1248 rows).

**MXFP8 prefill attention** (KV format `nvfp4,own,fp8`: the default with `--arith w4a4x2`; `GROUT_GLIMMER_ATTN_FP8=0|1` overrides; lossy). Same
chunks as the expanded KV, global layers only; local layers, decode and verify do not change. Switched off, every bit is as before.
- Format: Q, K e4m3 with a power-of-two scale per (token, 32 channels), V per (32 absolute positions, channel), P `e4m3(256 P)` at
  2^-8, the weight sum from the f32 P. No rotation. `REFERENCE.md` §9 has the emulation behind it.
- `gl_kv_fp8` quantizes whole committed tiles straight from NVFP4. The tile that holds `pos0` and the chunk's rows are first merged
  in f16 (`Fp8::stage`), rows past the chunk count as zeros. So a V scale depends on up to 31 later rows of the chunk, never on stale ones.
- No memory of its own: 528 bytes per position in the region of the f16 copy, Q in the memory of the f16 Q. One pass holds about
  803K positions at chunk 2048, more than the model has from 4096 on. Several passes give the bits of one.
- Tiles: 64 queries x 128 keys, occupancy 2. 64 keys cost 7-9%, no occupancy hint 1.3-2x, 128 queries 3x.
- Attention with its preparation, K / V zero-filled, us/layer, same session: 2048 rows at 32K / 128K keys 2529 / 9722 against 5964 / 23268 (456 against 190
  TFLOP/s), 8192 rows 9355 / 33870 against 22806 / 83428 (536 against 217). Faster at every size from 64 rows at depth 0 on, so there is no length threshold.
  Several passes: 336 / 399 TFLOP/s.
- Whole prefill, tok/s of one more chunk at that depth (ABBA against the build without it, both runs):

| chunk, depth | off | on |
|---|---|---|
| 2048, 0 | 3500, 3512 | 3352, 3550 |
| 2048, 32K | 3030, 3079 | 3250, 3301 |
| 2048, 128K | 2252, 2277 | 2787, 2784 |
| 8192, 0 | 3935, 3903 | 3968, 4008 |
| 8192, 128K | 2508, 2537 | 3085, 3100 |
| 8192, 300,224 tokens from empty | 123.6, 123.1 s | 100.3, 101.3 s |

- KL of prefill against bf16, 4179 rows, same session, as a ratio to f16 KV (W4A16): 1.011 (1.041 without `tools`), with the switch off 1.020 (1.048);
  loss 1.2674, 1.2676, f16 KV 1.2679. Emulated: 1.023 (1.045). Against w4a16: 1.31e-2, off 7.49e-3.
- Operands equal a host quantizer bit for bit, outputs an f64 model of the same arithmetic to 2.4e-4 (`tests/glimmer_expand.rs`). On real Q / K / V
  of layers 3, 15, 27, 39, 51 at 8K-295K keys the errors are the emulated ones (0.0598 / 0.0461 / 0.0430 pooled at 32K / 131K / 287K).
- Decode after a long prefill (4096 tokens of text through step blocks, two texts, 32K and 128K deep, chunk 8192): loss on minus off -0.0009, +0.0000,
  -0.0001, -0.0001 nats/token, each +- 0.0011 to 0.0017; KL(off || on) 1.9e-3 to 2.5e-3. Not tested: sampled generations, task accuracy.
- Five facts in 300K tokens all found. Chunk-split gate (`nvfp4_splits`) with the switch on: passes, split KL 1.88e-2, top-1 97.93% against the limit of 97.9%
  (off: fails at 2.27e-2, see the open item above; both numbers hang on a few rows).
- The warmup compiles all of it, the several-pass variant included where the context needs one: no compile in the first multi-chunk requests.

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
| 2K | 13.6 / 18.8 | 11.3 / 25.0 | 11.0 / 24.4 | 441 (156 TFLOP/s) | 598 (172) | 1142 (90; before the expansion) |
| 32K | 13.6 / 18.8 | 33.0 / 118 | 28.8 / 102 | 440 (156) | 5857 (194) | 5930 (was 13658) |
| 128K | | | | 530 (130) | 22905 (194) | 23063 (was 53680) |
| 256K | 17.0 / 21.9 | 174 / 656 | 89 / 568 | | | |

Times include `gl_prep` (53 us local / 26 us global for 2048 rows). f16 decode at 256K streams K + V at 1.55 TB/s.
Accuracy on real projections (9000 tokens, layers 0, 3, 50, 51; `real_inputs_match_oracle`): f16 rel L2 against the f32
oracle median 2.3-3.8e-4, max 1.1e-3 per row. 1M positions: only a needle test (one key among 1M zeros) on both paths and formats; no
quality or latency measurement.

**Open**
- Local layers get ~3.5 us (M = 1) / 90 us (2048 rows) slower per layer past ~105K positions. Probably the slow range
  reduction of sin / cos for arguments above 105615 in `gl_prep` (not confirmed); a Cody-Waite reduction would avoid it.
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

Connected: text, the device sampler, the DFlash-2 drafter (`--mtp` / `--no-mtp` / `--draft-model`), images (`--image`,
`images.rs`; the tower loads with the first image, into memory planned for it). One sampler, drafter and policy per server;
every block feeds the drafter, so a request without speculation leaves it ready. Cut, snapshot, restore and reset act on
the cache and the drafter together, and any error resets both.

### Starting, stopping, limits
- The address is taken before the model is loaded and listens after it: one in use fails within a second. A context that
  cannot fit is refused before the weights are read.
- Ctrl-C: running and queued replies end with "the server is stopping" (503, or an error event in a stream), then the
  process ends; connections that stay open get 5 s. A second Ctrl-C exits at once (status 130).
- 17 requests at once, the running one included; more get a 503. New pictures of one request: 600 megapixels together
  (4-6 s of decoding on the engine thread, which checks between pictures whether the client left). Decoding them on
  another thread would let other requests run meanwhile; not done.
- Tests: `scripts/glimmer_server_stop_test.py` (real server), `glimmer_http_*` (scripted engine).

### Startup time (2026-12-21, `run_glimmer.sh` defaults)
- Warm caches, weights read from the disk: 4.24 s to listening (median of 12; 4.14-4.52), 990 EVO Plus in a PCIe 4.0 x4
  slot. NVFP4 MLPs (`--no-trellis-mlp`): 4.83 s. In the PCIe 3.0 x4 slot it was 5.6 s before the next point, which takes
  about 0.5 s off (A/B with half the weights in the page cache: 4.1 -> 3.55 s), so the slot is worth about 0.9 s.
- Weight read in the loader (13.72 GB; the drafter is read apart): 3.9 -> 3.1 s. Raw O_DIRECT in bytes from the drive:
  3.5 -> about 5.0 GB/s (file bytes go higher, btrfs zstd). A startup reads 14.46 GB from the drive (/proc/diskstats).
  The loader reads with O_DIRECT, so the page cache does not fill.
- The engine thread starts before the tokenizer is parsed (0.4 s); the worker gets it with `Pending::ready`.
- Driver PTX cache cold (after each kernel edit): 12.1 -> 4.6 s, by embedding the cubin `ptxas` makes in build.rs. Loading the PTX on a
  thread during the weight load does not help: the driver holds a lock while it compiles and the uploads wait (11.5 s).
  Same speed as the driver's code (step blocks, 512-token prefill, decode); `GROUT_SIMT_CUBIN=0` compares.
- No JIT cache or manifest at all: 31 -> 4.8 s, by the seed `jit_seed.json` (`scripts/glimmer_jit_seed.sh` after kernel edits).

Compression/fragmentation A/B (2026-12-21, cache evicted per run, originals against a `chattr +m` copy): raw read of 29 GB
7.6-8.6 -> 5.1 s, startup median 4.8 -> 3.9 s, loader read 3.4 -> 2.75 s. The times above had some page cache helping.
The model and drafter files were then rewritten uncompressed (`chattr +m` on both folders): 4.23 s, cache evicted (median of 5).

### Memory plan
- On what CUDA reports as free, before the weights are read (fail early) and again after them. Order of concessions: prefill
  chunk, optional drafter; never the requested context, the KV format or anything set by a flag. One log line says what was chosen and why; a refusal names the shortfall and what would fit.
- Default (NVFP4 KV, 131072 tokens, drafter, images): planned 10297 of 14591 MiB (global KV 468, rings 390, activations
  2568, snapshots 320, drafter 3089 of which 1 GiB are the five taps at chunk 8192, image encoder 2437, runtime 514, spare
  512). With f16 the global KV takes 1664. Everything that is not a planned buffer (cuBLAS, modules, step graphs of 1..16
  rows with the taps) took 25-126 MiB of the 512 reserved; 512 more stay unplanned (`GROUT_GLIMMER_RESERVE_MB`).
- `--max-seq-len auto --image` with the drafter: 1048576 tokens, all the model has, at chunk 8192 (13573 MiB planned,
  4307 of 14104 free after warmup, before the encoder loads). With `--kv-dtype f16`: 606208 tokens, chunk 2048. An automatic
  drafter is dropped last, so memory pressure costs the prefill chunk first.
- Snapshots: at most 78 MiB each, `GROUT_GLIMMER_SNAPSHOT_MIB` (320) in the plan.

### Parked sessions (2026-12-21, plan `plans/todo/PLAN_GLIMMER_AGENTIC_CODING.md` item 1)
One sequence is on the device; other conversations wait in pinned host memory and, if enabled, on disk (`park.rs`, the table and the choice in
`glimmer_worker.rs`). A session is one copy of its global rows (appended to when parked again) and ring copies (local rings
+ drafter context) at the pinned system prefix, the last prompt's end and the reply's end. A prompt takes whichever of the
live context and the parked sessions leaves least to prefill (a parked one must save more than 64 tokens).

- **When the live context is parked**: a reset, another session loaded over it, or a cut below the last prompt that
  discards >= 2048 tokens (a retry or a dropped reply keeps the prompt, so it does not park). Contexts under 4096 tokens
  are not kept (titles; their ring copies would cost more than prefilling them). A session loaded below its last prompt is
  a fork and stays as it was. At most 16 sessions, LRU.
- **Budget**: `GROUT_GLIMMER_SESSION_MIB`, default 2048 (0: off; `--no-prefix-cache`: off). Pinned in 256 MiB segments as
  first needed and never returned; nothing is pinned while only one conversation is served. Kept only while the host has
  4 GiB available (the default is cut at startup, an explicit value refused). No device memory.
- **Sizes** (62K tokens, NVFP4): 221 MiB of global rows, 78 MiB per ring copy, 40 MiB of drafter context per ring copy;
  two sessions with two ring copies each: 928 MiB. The default holds four to five of that size.
- **Gate** (`tests/glimmer_sessions.rs`): restored sessions give the logits, the next 200 tokens and the tokens per round of
  never-parked ones: 160 of 160 comparisons, f16 and NVFP4 KV, with and without the drafter, cuts 500, 2047-2049,
  4095-4097, 6100, after a re-park, after the rows above the cut were rewritten, and from a device snapshot.
- **Server** (`scripts/glimmer_session_bench.py`, sessions of 62-68K tokens): first token of a switched-back turn
  81-92 ms when the turn adds ~90 tokens and 139-152 ms when it adds ~500 (the same turns without a switch: 69-91 and
  129-152 ms), so the switch itself costs 10-20 ms; without parking 7.1-7.9 s. Parking 62K tokens for the first time takes
  108 ms (most of it pinning), again 7 ms; loading it 10-11 ms.
- **Misses the 150 ms gate**: the first switch back after a new session (190 ms with ~90 new tokens, 249 ms with ~500),
  which waits for the other session's pages to be pinned; and four of six later ones at ~500 new tokens took 150-152 ms, which
  is the prefill of those tokens. Pinning after the reply instead only moves the wait onto a client that asks at once
  (tried: 238 / 297 ms). Pinning the whole budget at startup would remove it (about 0.4 s of startup and 2 GiB of RAM for
  every server).
- **Single session**, ABBA x2 against the build before (vpwrskrz), 13 turns: first token 133.2 / 133.5 ms (base / new), decode
  431.4 / 431.7 tok/s, 62K cold prefill 8.58-8.77 s in both, the same 767 tokens.
- Open: ring copies of equal system prefixes are not shared between sessions (78 MiB + drafter each); the parked pool is
  never unpinned; images of parked sessions are kept as encoded files outside the budget.
- Review (misses that cost a re-read, never wrong text): the same request resent after another client's reads everything
  past the pin again (the ring copy at its prompt's end is one token too far), as does an edit of anything before the
  last prompt's end; a re-park drops the older ring copies, also when the turn was cancelled; a context that was restored
  once has no pin snapshot, so a new entry parked from it has no ring copy there.

### Disk tier of parked sessions (2026-12-22, `park.rs`, `disk.rs`)
Sessions at 200K-300K tokens take 1-1.3 GiB (bench sessions; more with a third ring copy at a pinned system prefix), so the 2 GiB of pinned RAM holds one. `GROUT_GLIMMER_SESSION_DISK_MIB`
(default 0: off; `GROUT_GLIMMER_SESSION_DIR`, default `~/.cache/grout-glimmer`, a tmpfs is refused) adds a file behind it.

- **Design**: the pinned pool is a write-back cache of the file, page by page (2 MiB). Every parked page is queued for the
  file at once and written by four threads in the background; its RAM can then be taken without waiting, so the
  request that evicts does not write. A load takes resident pages from RAM and reads the rest into 64 MiB of pinned
  staging pages (outside the budget); queued writes wait meanwhile. An update reads a page back only when it changes
  part of it. A session larger than the RAM budget streams through it. Sessions share the disk budget (the worker drops
  the least recently used); `GROUT_GLIMMER_SESSION_MIB=0` still turns parking off.
- **Private**: `O_TMPFILE | O_EXCL`, mode 0600 (the directory is created 0700 if missing): no name, gone with the process. Nothing survives a restart.
- **I/O**: `O_DIRECT`, `FS_NOCOW_FL`, four threads. NOCOW switches btrfs's compression and checksums off (without it
  direct writes fall back to buffered), so every page carries a CRC32C, checked on each read.
- **Why not mmap** (`examples/glimmer_disk_io.rs`, 1.5 GiB, page cache dropped, GB/s): `cuMemHostRegister` refuses a file
  mapping (INVALID_VALUE read-write, NOT_SUPPORTED read-only), so copies from a mapping are staged by the driver, fault
  on the calling thread and cannot be read ahead by us:

  | method | read to the device | write |
  |---|---|---|
  | mmap (plain, MADV_SEQUENTIAL / MAP_POPULATE) | 4.3 / 3.2 | - |
  | buffered, 1-8 threads | 2.4-3.2 | 3.5-5.3 with fdatasync |
  | O_DIRECT, copy-on-write file, 4 threads | 4.8 | 1.8 |
  | **O_DIRECT, NOCOW, 4 threads** | **5.55** | **4.2** |

  io_uring was not needed: four blocking threads already give the drive's rate.
- **Failures**: a failed write leaves the page in RAM and parking goes on in RAM only for 60 s (what does not fit there is
  not parked); a failed read or checksum fails the load, the worker drops that session and reads the prompt.
- **Gate**: pool tests with host buffers (`glimmer_session_tier*`, `glimmer_disk_*`) and `tests/glimmer_sessions.rs`
  `sessions_disk_*`.
- **Server** (`scripts/glimmer_session_bench.py --mode switch`, two sessions in turns, ~500 new tokens per turn, median
  first token of 6 switches; disk is 8192 MiB; trellis MLPs, drafter on):

  | session | RAM (6 GiB) | disk, 256 MiB RAM | default 2 GiB RAM + disk | read again |
  |---|---|---|---|---|
  | 62K (464 MiB) | 152 ms | 217 ms | 153 ms | 8.9 s |
  | 200K (954 MiB) | 217 ms | 358 ms | 219 ms | 35.4 s |
  | 300K (1.3 GiB) | 266 ms | 455 ms | 305 ms (269 / 338 by session) | 60.8 s |

  From disk, loading takes 61-79 ms at 62K (339 MiB), ~160 ms at 200K (830 MiB) and ~225 ms at 300K (1.2 GiB), 5.4 GB/s,
  and the park before it 15-27 ms against 7-10. The first switch is slower (296 / 562 / 703 ms from disk; 254 / 426 / 538
  from RAM): the second session's first park copies all of it. Replies at temperature 0 were the same in the RAM, disk
  and default runs (8 of 8 turns at each size).
- **Single session**, ABBA x2 against e63563a5, 62K, 13 turns, disk on: first token 133-134 ms in both, decode median
  454.2 / 454.5 tok/s (base / new), cold prefill 8.57-8.65 s in both.
- Open: written behind, so every park is written whether or not it is evicted (238 MiB per switch of ring copies and new
  rows; SSD wear); the file keeps its high-water size until the server ends; the RAM copy that goes is the least
  recently used session's, so with two sessions it is often the one about to be loaded.

### Resume (G3), `tests/glimmer_backend.rs`, real weights, f16 and NVFP4 KV, engine base 1759148c
- Truncated, restored (twice, after > 4500 other tokens) and continued contexts at cuts 500, 2047-2049, 4095-4097, 6100: all 200
  rows per format bit-identical to a cold run with the same block partition.
- Against one-shot prefill (other partition): f16 mean KL 2.5e-6, top-1 equal on 16 of 16. NVFP4: 8.8e-4, 3 of 16 top-1
  differ (gaps 0.23, 0.007, 0.007): decoded tokens read their own keys quantized, prefill chunks exactly. Not gated here.
- Image rows: "images" made of text embeddings give the text's bits, with runs across chunk edges.

### Speculation and KV formats through the server (`scripts/glimmer_spec_abba.py`, ABBA, default sampling, one prompt per row)
Commit b94977cd. Default KV (NVFP4), plain against drafter, equal texts; then f16 against NVFP4, plain decoding.

| request | prompt | plain, tok/s | drafter, tok/s | ratio | f16, tok/s | first token, s: f16 | NVFP4 |
|---|---|---|---|---|---|---|---|
| chat | 169 | 94.6 | 181.4 | 1.92 | 94.6 | 0.16 | 0.15 |
| code | 165 | 94.6 | 278.8 | 2.95 | 94.6 | 0.05 | 0.05 |
| tool conversation (105 tokens) | 3274 | 94.8 | 477.2 | 5.04 | 94.6 | 0.99 | 0.99 |
| source code, explain | 30190 | 91.0 | 179.1 | 1.97 | 90.6 | 8.20 | 8.71 |
| source code, explain | 97959 | 89.5 | 194.9 | 2.18 | 86.4 | 21.96 | 27.59 |

The NVFP4 first-token times are from before the expanded KV.

Prefill with the expanded KV (ABBA against the build before it, tok/s of one more chunk at that depth):

| chunk, depth | NVFP4 before | NVFP4 now | f16 |
|---|---|---|---|
| 2048, 0 | 3505 | 3512 | not comparable (noisy run) |
| 2048, 32K | 2668 | 3075 | 3013 |
| 2048, 128K | 1494 | 2281 | 2267 |
| 8192, 128K | 1738 | 2535 | |
| 8192, 300,224 tokens from empty | 187 s | 125 s | 125 s |

KL of prefill, 4179 rows, before / now: against bf16 6.65e-2 / 6.72e-2, against w4a16 (f16 KV) 6.98e-3 / 7.49e-3; loss 1.2679 / 1.2676.
Five
facts hidden at 6K, 75K, 150K, 225K and 291K tokens were all found with both formats (`examples/glimmer_needle.rs`).

### Images
100 images and 64 MiB of files per request. Every new one is decoded before the context changes, so a bad one is a 400 and the
cache survives; at most 256 MiB of decoded images wait for their turn on the host, the rest is decoded again. The plan holds
the scratch of the largest image and the rows of a full chunk and one image more. Text with the drafter equals text without
it on four image prompts (greedy, sampled, next turn after a cut and after a restore).

### Latency
- A remainder of up to 48 tokens (16 with `--arith w4a4x2`) runs as step blocks instead of a prefill block (which dequantizes all weights first): time
  to first token of a 7-token remainder 108 -> 47 ms.
- 1048576 tokens, NVFP4, no drafter, chunk 8192: a 9060-token prompt runs at 3754 tok/s. `--max-seq-len 1048576 --kv-dtype f16` is refused before the weights
  are read (522 MiB short; suggests 1006592, or nvfp4). Contexts near 1M were planned and allocated, not filled.
- Ready 5.2 s after process start (8.4 s the first time in a source tree: 13 kernels are compiled and recorded).

## SPEC: sampler and speculative loop (`sample.rs`, `spec.rs`)

Real weights, f16 KV, base 1759148c + drafter b4522f65 (tests in `tests/glimmer_spec_model.rs`, run with `GLIMMER_REQUIRE=1 GLIMMER_ARITH=fast`):
- Blocks of 1..16 rows, every rejection position, starts 200 / 2040 / 4090: logits and KV equal serial decoding bit for bit (2448 rows, and 408 next steps).
- Speculative text equals plain text, ten prompts x 256 tokens, greedy and T 1.0 / top-p 0.95 / top-k 64: 66 of 66 runs with model-free drafters, 40 of 40 with DFlash.
- Distribution gate (two-sample, 3 prompts, 1000 draws per arm, replayed drafts rather than DFlash): accepts the real rule, rejects one that takes a draft unseen one time in four.
- DFlash on those prompts, tok/s: plain 94-95; adaptive 115 to 846, i.e. 1.2x (story, sampled) to 8.9x (a repeated list); adaptive beats fixed 16 rows in all 20 cases. These are 10 built-in prompts, not the acceptance sweep.
- Round at 16 rows: draft 2.2 ms, verify 12.8, sampling 0.04 greedy / 0.38 sampled (0.36 of it is the kernel).
- Costs, ms, sampled, depth 500 / 4000: verify 1 row 10.59 / 10.84, 8 rows 11.25 / 11.50, 9 rows 12.27 / 12.51, 16 rows 13.22 / 13.51; draft 2.25 / 2.50. `FIXED_COSTS` holds their means: re-measure with `round_costs` when kernels change.

Server: `Sampler::set` per request, `spec::feed` for every part of a prompt, `spec::first_token`, `spec::run`; after `run` cut the token list to `engine.len()`. The drafter's length must follow the cache: `Drafter::truncate(n)` with every KV truncate and restore, `reset` with reset. Keep a drafter snapshot (`Drafter::snapshot`, 40 MiB of pinned host memory at most) next to each KV snapshot: cutting it instead is correct but leaves it without context when the ring has moved on, and drafts fail until it refills (15.7 against 2 tokens per round in `resumed_context_with_drafter`).

Open: top-k above 64, or top-p / min-p without top-k, sample on the host (through the server, one prompt, 60 tokens: 126 tok/s
with top-k 200, 45-54 with top-p or min-p over the whole vocabulary, 176 on the device; logged once); costs above 4K of context come from the running measurement only; no presence penalty; the sampler stays outside the step graph (gain below 0.5% of a round, estimated).

## Draft siblings (`tree.rs`, `spec.rs` "Siblings"; 2026-12-21, on by default)

A speculative round verifies up to `GROUT_GLIMMER_SIBLINGS` (default 4, 0 off) second choices of the drafter beside its
main line, chosen with the main line's length by expected tokens per time. Results and gates: item 2 of
`plans/todo/PLAN_GLIMMER_AGENTIC_CODING.md` (decode +9.5 to +12% on the session replay).

- Rows of a tree are staged in ring rows `pos0 + row` as before; the split kernels of both layer kinds redirect only
  the **load** of a key at a position of the block through a `[depth][row]` map (`key_row`). Tiles, warps and summation
  order stay functions of the absolute position, so a sibling's logits are bit-identical to serial decoding.
- A hit on a sibling copies its K / V row (52 layers, one kernel `glm_kv_move`), taps row and final hidden row to the
  position after the main line (`Engine::commit_path`).
- Needs `Engine::rows_independent` and a chunk of 16 or more; otherwise rounds are chains as before.
- Cost: plain step blocks are 0.2-0.9% slower at 60K (the map load per key row).
- Open: a sibling gets one token; its descendants are not verified. Only the first 3 alternatives per position come
  from the drafter (`dflash::ALTS`); n-gram drafts have none. The kernel's unrolled branches make
  `rustc` superlinear (20+ min, 9 GB): `key_row` and the alternative selection of `dfl_select_k` are written to avoid
  that; keep them branchless / plain loops.

## Images (`vision.rs`, `vision_encoder.rs`, `scripts/glimmer_vision_reference.py`, `tests/glimmer_vision.rs`)
Preprocessing equals Pillow for every fixture except JPEG. The tower runs f16 GEMMs on weights dequantized layer by layer; fc2 output
and the residual stream stay f32. `grout --image` and `VisionEncoder::total_bytes` (for `EngineOptions::reserve`) are in place; video is not
implemented.

| tokens | pixels | encode, median | transient | output |
|---|---|---|---|---|
| 1 | 28x28 | 6.6 ms | 57 MiB | 0.0 MiB |
| 64 | 224x224 | 11.2 ms | 72 MiB | 1.6 MiB |
| 256 | 448x448 | 29.3 ms | 131 MiB | 6.5 MiB |
| 1024 | 896x896 | 113 ms | 198 MiB | 26 MiB |
| 2025 | 1260x1260 | 226 ms | 287 MiB | 51 MiB |
| 4096 | 1792x1792 | 514 ms | 469 MiB | 104 MiB |

Weights: 1655.8 MiB while loaded, load 0.4-1.5 s.

### Gates (real weights, against the f32 reference tower and text oracle)
- **End to end, mean KL <= 1e-3 from image files: passes for the PNG prompts, FAILS for JPEG.** Four PNG prompts of 48 tokens: 2.5e-6 to
  2.2e-4, top-1 differs once at an oracle gap of 0.054. `photo.jpg`: 6.0e-3 (96 tokens, measured before the patch-weight fix below; its
  embedding error from file did not change with the fix, 0.31). Cause: see JPEG. KL was never measured on the solid-colour, checker, noise,
  tiny and small images.
- **Plan's Gate 4 (relative L2 <= 2e-2 and every token's cosine >= 0.999): FAILED on 9 of 12** (only tiny, small and black pass). f16 GEMM
  inputs cannot meet it: the f32 reference with only those casts emulated ("floor", four rounding realisations) misses the
  cosine limit on 10 of 12 itself.
- Replacement, relative L2 <= 1.5x the worst of the four floor realisations: passes on 12 of 12 with identical pixels (0.25x to 1.23x) and from
  PNG files; `photo.jpg` from file is exempt in the test (it fails, 51x). 1 - min cosine, not gated: 0.01x to 1.16x.
- `f16_range` passes: the largest value cast to f16 is 7664; the last fc2 output reaches 1.97e5 on 11 of 12 images and is never cast.
- **`last_block` (same 1.5x rule) FAILS 3 of 36 comparisons**, listed as `KNOWN_MISSES` in the test with the measured value as upper bound:

| miss | measured | worst of 4 (limit is 1.5x) | 16 more floor samples, added later as an explanation, not a pass |
|---|---|---|---|
| small, fc2 peak | 4.88e-4 | 1.36e-4 | 4.1e-5 to 4.4e-4: just outside |
| white, layer 49 | 3.63e-2 | 1.50e-2 | 5.3e-3 to 1.5e-2: far outside; explained below, still FAILED |
| checker, fc2 peak | 1.02e-3 | 6.02e-4 | 3.3e-5 to 3.9e-3: inside |

  Extra samples were also drawn for noise, wide and max (which missed before the fix), not for square, tall, tiny, photo, black and red. White's
  final LayerNorm and embeddings are within the limit.
- White, layer 49 (found by the review): one patch (row 22, col 37) carries 95% of the squared error; without it the relative L2 is 7.8e-3.
  The engine's error after block 48 at that patch is about 1.9 standard deviations out. Where that error comes from is not shown, so the
  miss stays FAILED.
- A listed miss that is back within the limit fails the test until its entry is removed. `GLIMMER_REQUIRE=1` turns skips into failures.
- Found on the way: the folded patch-embedding weight was rounded to f16 a second time (error before block 0: 4.6e-4, now 1.6e-6).

### Position order (`use_ij_pos_encoding`)
From the config flag and the code of the vendor, transformers PR #52262 and SGLang. `glimmer_vision_reference.py positions` compares our table
lookup, rotary angles, windows and token order with the vendor's on wide, tall and large grids: equal up to 5e-7, whereas 1.0's `xy` order
differs by a relative L2 of 1. The vendor interpolates in the table's bf16, 4-5% (relative L2) away from f32; we use f32 as transformers does.
Measurements do NOT support `ij`: transcription loss of `xy` minus `ij` is -0.0004 +- 0.0021 nats/token on 32 tables and -0.0064 +- 0.0036 on 16
harder ones; on tall images alone -0.0024 +- 0.0012 and -0.0125 +- 0.0055, i.e. about 2 standard errors in favour of `xy`.

### Input limits and deviations from upstream
- Images too elongated for any grid under the token cap are an error (upstream's fallback exceeds the cap: 35,714 tokens for a 4.7 KB PNG of
  1,000,000 x 1). Decided from the header, before decoding.
- Limits: 100 megapixels, and 400 MB decoded in the file's own pixel format (`MAX_INPUT_PIXELS`, `MAX_DECODED_BYTES`).
- Truncated files are refused as by Pillow (`truncated_files_like_pillow`). Two deviations: a JPEG without an end marker but with other bytes
  after its data is refused here, while Pillow accepts it; a GIF that lacks only the bytes after its last pixel is accepted here.
- **16-bit gray PNGs differ from Pillow on purpose**: Pillow clips them at 255, so upstream sees a nearly white image; we scale to 8 bits.
- The server never unloads the tower. Device memory of a dropped tower comes back later, on cuda-core's retirement thread, with no way to wait
  for it (see `VisionEncoder::load`).

### JPEG (open)
zune-jpeg is at most 4 levels (mean 0.23, 17% of values) from libjpeg-turbo on `photo.jpg`, nearly all of it from chroma upsampling. The
embeddings move by a relative L2 of 0.31. Exact chroma alone would leave 0.13 and the `jpeg-decoder` crate 0.30; only a bit-exact decoder helps.
For scale, a bf16 tower (upstream's dtype) has a KL of 6.6e-3 on this image.

## DFlash-2 drafter (`dflash.rs`, `oxide-kernels/src/glimmer_dflash.rs`)

Code: 5-layer block drafter over taps of the target's layers 1, 13, 25, 37, 49. Context K / V in an f16 ring (`ring_for` the target's: 4160 rows at chunk 2048, 10304 at 8192); the
block's own keys sit past the committed length, so a rejected draft needs no rollback. cuda-oxide kernels only (`available()`); no
cuTile fallback. Tests `tests/glimmer_dflash.rs`; oracle dumps `scripts/glimmer_dflash_accept.py`; prompt set
`scripts/glimmer_dflash_prompts.py`.

**Gates** (real weights): 75 oracle sequences (contexts 40..4278, blocks 4..16) identical, worst relative L2 1.74e-3 (limit 2e-2); context
in pieces = one shot and graph / eager x PDL on / off are bitwise equal; rings of 4160 and 10304 rows, wrap, rollback, snapshot, end of the positions.

**Time** (RTX 5090, 16 rows + append of 5 tokens): 2.17 ms per round (1.99 without the append); the bandwidth floor is ~1.37 ms by
arithmetic. Of it: lm_head 0.47, SwiGLU 0.51, other NVFP4 projections 0.64, conv projections 0.17, attention 0.13, conv + norm 0.14.
8 rows save 0.1 ms, so always draft 16. Appending context costs 11 us per token. Memory 1.84 GiB at
chunk 2048 (weights 1784 MiB, ring 81, buffers 18); the ring is 201 MiB at chunk 8192.

**Speculative decode against plain**, `dflash_text` of `tests/glimmer_spec_model.rs`, 4 prompts x up to 512 tokens per set, drafter at 2.4 ms
per round (before the attention fix), plain 92-95 tok/s. Mean ratio per set, and the lowest adaptive ratio of one prompt:

| set | T=1 16 rows | T=1 adaptive | lowest | greedy 16 rows | greedy adaptive | lowest |
| --- | --: | --: | --: | --: | --: | --: |
| code | 2.82x | 3.07x | 1.93x | 3.07x | 3.34x | 3.10x |
| long_code | 2.67x | 2.93x | 2.33x | 3.29x | 3.56x | 2.72x |
| chat | 1.77x | 2.00x | 1.58x | 1.84x | 2.07x | 1.77x |
| prose | 1.43x | 1.63x | 1.39x | 1.61x | 1.81x | 1.64x |
| tools | 5.63x | 5.79x | 2.98x | 6.07x | 6.22x | 3.54x |
| reasoning | 2.98x | 3.22x | 2.76x | 3.35x | 3.60x | 3.05x |

T=1 is top-p 0.95, top-k 64. Text identical to plain in all 96 drafted runs. Tool calls are short (106-266 tokens) and formulaic: do not read
their ratio as typical.

**Notes**
- 512 threads per CTA leave 128 registers each; the attention loop needs ~160 and spilled: 85 -> 26 us per layer with 256 threads.
- Static shared memory stops at 48 KiB per CTA, and one kernel over it makes the driver reject the whole PTX module. Dynamic: 130 KiB was
  refused on this GPU, 65 KiB works (after `cuFuncSetAttribute`).
- The ring must start zeroed: unwritten rows in a 16-key tile have weight 0, but 0 x Inf = NaN.
- A prefill computes the context of every row the target's rings still hold at its end, not just the last 2047: a cut the target takes
  without a snapshot (next turn without the old reasoning) keeps the drafter's window. Costs 0.11-0.14 s in a prefill of 8000-12000.
- With fewer than 16 positions left before 2^20 the draft is empty and the loop takes plain steps.
- PDL is off: 2% slower at 16 rows. Drafting natively at 4..12 rows showed no clear gain over cutting a 16-row draft (2 prompts, oracle).
- Open: engine tap buffers are f32 at full chunk capacity (~270 MiB at chunk 2048) although only the last 2047 positions matter.
