# Inkling-2-Mini: open work, performance notes, history

One file for the Inkling work (replaces `TGIVING_TODO.md` and
`src/inkling/PERF_TODO.md`, merged 2026-11-29). Open items first; measurements
and the plan behind them in the performance notes; finished projects under
History.

## Open work

Speed (details in the plan table under "Decode and verify breakdown"):
- Decode MoE GEMV tiling: 288 / 144 CTAs per visit at 0.9-1.0 TB/s, ~0.5 ms
  per step (+8%). Plan item 2.
- `gemv_q8` tiling (q_side < 1 wave, k/v launches at 0.66 TB/s), ~0.3 ms.
  Plan item 3.
- Fewer reductions after the PDL wait in `depth_attn_rows`, then the norm
  fusion (mix_norm) where no message gate follows. Plan item 4.
- More graph branches: the three global-visit input norms (8 visits), and
  the verify graph's k/v and gate chains.
- Verify: `msg_gate_apply_rows` over all rows per CTA, fold `conv_history`
  into the conv kernels, MXFP8 dedup MoE (~1.2 ms per round); `gemm_q8_rows`
  0.79 -> 1.4 TB/s (~1 ms per round). Plan items 6-7.
- Router as a cuTile GEMV fused with `route_topk` (~0.1 ms). Plan item 8.
- Tile <-> SIMT interop (prototype in jj change `vppswuyr`, workspace
  `../grout-simt`, not merged): works with PDL and graph capture but gives no
  gain for glue kernels (launch floor ~2 us); the candidate is a whole-kernel
  SIMT Q8_0 GEMV. cuTile 0.5's SIMT path is a preview (no shared memory,
  warp-only sync).
- Host overlap: enqueue step N+1 before reading token N (token feedback in
  the graph).
- Spec free-form prose: 2.05 tokens/round after the fusion merge vs 2.25 in
  the 11-27 build (148.5 -> 143.4 t/s at T=0, single prompt; the greedy
  trajectory changed). Check on a wider prompt set before acting.

- Speculation leftovers: prefill with the draft head is 2.6% slower (draft
  context K/V per prompt token); a 2-row verify round still costs ~1.8
  plain steps (11.6 vs 6.4 ms), so 1-2 draft windows never pay. Draft
  confidences (the Markov head's top-1 probability per draft, Basalt's
  "stated chance") would let the window be picked after drafting.

Features and capacity:
- The >500K-token session (int8 KV should fit to ~600K). Plan and commands
  under History, "KV cache space". MTP turns itself off there (see "MTP on
  by default" under History).
- DSpark draft KV at long context: f16 `[8, max_seq, 128]` x 3 layers (12
  KiB/token) caps default-on MTP at ~150K on a 32 GB card next to the
  desktop. Rings for its sliding layers 0 and 2 plus int8 for layer 1 (~2
  KiB/token) would keep it on to ~400K. Also: chunk the LM-head fold in
  `load_mtp` (1.1 GiB transient f16 unembedding + f32 result).
- Device-side top-p / min-p (those requests still decode on the host path,
  ~21% slower, without speculation).
- Batched decode across sessions (agentic plan item 6), shared-prefix
  snapshots, free retries (snapshot at `len - 1`).
- Forced tokens / jump-forward and stop strings (agentic plan item 5).
- Long-context decode: re-tune global attention split counts (~113 t/s at
  128K).
- Startup leftovers: `load_mtp` (0.6 GB) still on the host path (~0.45 s),
  ~1 s of tokenizer + CUDA init before the load.

Bugs and test hygiene:
- `tests/inkling_prefix_cache.rs` `prefix_cache_matches_fresh_prefill_mtp`
  flakes on its sampled turn (~1 in 3; a near-tie between cached and fresh
  paths): seed the turn or compare top-k instead of argmax.
- Model-loading tests need `-- --ignored --test-threads 1`.
- `speculative_sampling_reproduces_plain_sampling` (`tests/inkling_mtp.rs`)
  runs with f16 KV: with int8, verify and plain decode break near-ties
  differently (10/18 vs 12/18 identical runs).

# Performance notes

Numbers are from an RTX 5090 (2026-11-26), with `inkling_bench` for grout
(each line a fresh process, 4096-token prefill chunks) and `llama-bench` for
llama.cpp (Unsloth build `b12588-mix-c0c3de8`, `-ngl 99 -fa on`, measured
2026-11-22).

| Test | grout 11-22 | 11-25 (decode + DSpark) | basalt (prefill) | combined (11-26) | integrated (11-29) | llama.cpp UD-Q4_K_XL | llama.cpp UD-Q8_K_XL |
|---|--:|--:|--:|--:|--:|--:|--:|
| pp512 | ~3540 | 3516 | 7121 | 7084 |  | 2733 | 2489 |
| pp2048 | ~3790 | 3750 | 9512 | 9349 |  | 2837 | 2572 |
| pp4096 | | 3733 | 10161-10187 | 10194 |  | | |
| pp16384 | | 3650 | 9699 | 9688 |  | | |
| tg128 | ~87 | 140.5 | 122.8 | 145.8 | 177.7 | 95 | 85 |
| tg128 @ d4096 | ~81 | 136.5 | 116.7 | 141.7 | 170.4 | 94 | 84 |
| tg128 @ d16384 | ~70 | 131.5 | 110.3 | 135.9 |  | 91 | - |

The 11-29 column is the integrated build (fusion: PDL + graph branches, int8
KV; decode only, interleaved with the 11-27 build at 153.0 / 147.3); @ d32768
is 157.6. The 11-25 column ran with its default 1024-token prefill chunks. Prefill
runs a few percent apart from one process to the next (pp4096 / pp16384 are
from interleaved reruns).

How the precisions compare: UD-Q4_K_XL keeps the checkpoint's NVFP4 experts
(layers 0-19) and stores everything else as Q8_0 (MXFP8 experts in layers
20-23, attention, embeddings, lm_head). Grout uses NVFP4 + MXFP8 experts
(prefill against two-term FP4 / MXFP8 activations), Q8_0 for q/k/v/o and
the unembedding, and f16 for the rest. UD-Q8_K_XL is NVFP4 + BF16 (its KL
divergence from the checkpoint is 0).

## Done (2026-11-25)

- **Host time between steps** (~1.7 ms/step to ~0): softcap and next-token
  selection run in the decode graph (`logits_select` + `select_reduce`:
  argmax, or Gumbel-max for plain temperature sampling). A step copies back
  4 bytes; the logits are copied (to a pinned buffer) only when asked for or
  for top-k / top-p. The decode graph is captured and launched through the
  driver API (`RawGraph`), because `CudaGraph::launch` re-acquired a lease on
  each of ~1000 captured buffers per replay (~0.3 ms).
- **The ordering effect** (tg slowing down after earlier prefill work, and
  eager launches slowing down over a process's lifetime): the engine ran eager
  work on one long-lived `ExecutionContext`, which keeps an access lease on
  every buffer it touches until dropped, and each allocation scans its live
  leases on every access. Eager chunks now use a fresh context per chunk.
- **Q8_0 dense GEMVs** (`gemv_q8`, ~1.6x faster than cuBLAS f16 per GEMV): see
  `inkling_gemv_bench`. Since the merge with the basalt work every dense
  projection is stored as Q8_0 only; prefill dequantizes per GEMM.
- **Decode attention**: `attention_split_grouped` handles a whole GQA group
  (and every token of a short chunk) per CTA with `mma` for QK^T and PV, so
  each KV head is read once. Global layers use 32 splits, sliding layers 16
  (`GROUT_INKLING_ATTN_SPLITS{,_SLIDING}`); empty splits exit early.
- **MoE GEMV tiles**: gate_up 64 x 256 with `occupancy = 4`, down 128 x 64
  (from 32 x 128): ~200 -> ~1000 GB/s at decode shape
  (`inkling_gemv_bench --moe`).
- **Message gate**: for short chunks the two RMS norms are fused with the
  rank-64 down projection (now basalt's `msg_gate_down_rows`, which replaced
  an equivalent `msg_gate_down`), replacing prep + cuBLAS `dot_kernel` +
  `reduce_1Block`.

## Decode and verify breakdown, and the fusion question (2026-11-27)

Question: should more decode kernels be fused to use memory bandwidth
better? Short answer: the decode step is not short of bandwidth between
kernels. It loses time in about 1000 tiny latency-bound kernels and in
weight-streaming kernels that run at ~1 TB/s. PDL (done, below) and faster
single kernels fix the first; tiling fixes the second. Fusing pairs of tiny
kernels saves ~1.5-2 us per removed launch, not bandwidth.

### Plain decode, d4096 (nsys, graph nodes, before this change)

Step span 7.02 ms: kernels 6.75 ms, gaps between the 1285 graph kernels only
0.27 ms (0.21 us each; an earlier note here put them at 1.4 ms).
`cuGraphLaunch` costs 55 us of host time and overlaps the GPU (wall time per
step is ~0.1 ms over the span). Bytes are what each kernel class must read
(Q8_0 1.0625 B/weight, NVFP4 0.5625, MXFP8 1.03, f16 KV).

| Class | ms/step | launches | MB/step | TB/s | Bound by |
|---|--:|--:|--:|--:|---|
| MoE NVFP4 up (8 x 36 CTAs) | 1.02 | 44 | 1052 | 1.03 | tiling (c) |
| MoE NVFP4 down (8 x 18) | 0.58 | 44 | 526 | 0.90 | tiling (c) |
| MoE MXFP8 up + down | 0.19 | 8 | 263 | 1.35 | |
| `gemv_q8` q_side (103 CTAs) | 0.64 | 48 | 770 | 1.21 | < 1 wave (c) |
| `gemv_q8` o_proj (144) | 0.34 | 48 | 361 | 1.07 | (c) |
| `gemv_q8` k, v (128-132) | 0.37 | 96 | 245 | 0.66 | launch-size (a)/(c) |
| `gemv_q8` unembedding | 0.31 | 1 | 492 | 1.60 | fine |
| attention split, 40 sliding | 0.31 | 40 | 168 | 0.54 | 128 CTAs, latency |
| attention split, 8 global (4K) | 0.18 | 8 | 134 | 0.74 | |
| **weight/KV streaming total** | **3.95** | 337 | **4010** | **1.02** | |
| `depth_attn` | 0.72 | 120 | ~10 | - | 9-36 CTAs, latency |
| `msg_gate_down_rows` | 0.35 | 96 | 57 | 0.16 | latency |
| `rms_norm_f16out` | 0.28 | 153 | ~3 | - | latency |
| `hidden_conv` | 0.28 | 96 | ~4 | - | latency |
| `kv_conv_cache` | 0.21 | 96 | ~2 | - | latency |
| `msg_gate_apply_rows` | 0.20 | 96 | 113 | 0.55 | latency |
| `rel_table`, `q_post` | 0.25 | 96 | ~2 | - | latency |
| router (cuBLAS) + `route_topk` (1 CTA) | 0.33 | 96 | 28 | - | latency |
| attention merge, `moe_combine` | 0.17 | 96 | ~2 | - | latency |
| **glue total** | **2.80** | ~1045 | **< 0.25** | | |

At d32768 the step is 7.68 ms: global attention grows to 0.82 ms (1.31 TB/s,
102 us per visit); everything else is unchanged.

ncu (application replay) on `depth_attn` (grid 1 x 1 x 9): 8.9 us under the
profiler, ~1K SM-active cycles averaged over 170 SMs out of 25K elapsed, 9.3
cycles per issued instruction, 12.9% achieved occupancy (255 registers, 76 KB
shared memory per CTA): each CTA's serial load-reduce-softmax-load chain is
the cost, not bytes. Smaller stats chunks (256, 512) were slower, 2048 about
the same as 1024.

So, by effect:
- **(a) launch / ramp / tail** of small kernels: ~2.8 ms of glue kernels plus
  the ramp and tail of the 337 streaming kernels. PDL attacks this directly.
- **(b) redundant activation traffic**: at t = 1 the activations are KB-sized
  and sit in L2; even re-read 64x (msg gate) they are < 0.25 GB per step.
  Fusing for bandwidth saves < 0.15 ms. It matters for verify (below), where
  per-token CTAs re-read weights once per row.
- **(c) streaming below peak**: 4.0 GB at 1.02 TB/s. At 1.5 TB/s (what the
  unembedding already reaches) that is 2.67 ms, ~1.3 ms less.

Basalt groups a visit into ~9 PDL kernels: `mix_norm` (depth attention + norm
+ q8_1 quantization of the GEMV input, weights and old states loaded before the
PDL wait, one 768-thread CTA per row), the loop controllers (down, up, blend),
one projection launch, `prepare` (k/v conv + cache write + q post + relative
states, one CTA per KV head), attention, o_proj, `post_attn` (o conv +
residual + MLP mix + norm), router/experts, `moe_finish` (combine + conv +
residual). Grout runs ~27 per visit (21 for a plain sliding visit, +9 with
messages).

### Speculative verify, 8 rows (nsys, `--spec` graphs, ctx ~1.5K, before)

Round: verify 14.3 ms span (0.35 ms gaps, 1570 kernels, 87 us host launch),
draft 1.47 ms (67 kernels), commit 65 us.

| Class | ms/round | Notes |
|---|--:|---|
| NVFP4 dedup MoE (up 3.48, down 1.87) | 5.35 | near bandwidth with ~50 distinct experts |
| `gemm_q8_rows` (all dense + unembed) | 2.38 | 1.87 GB at 0.79 TB/s (c) |
| `msg_gate_down_rows` (8 x 64 CTAs) | 1.21 | each CTA re-reads its row's activations twice: L2-bound (b) |
| `depth_attn` | 1.04 | |
| MXFP8 per-assignment MoE (4 layers) | 0.76 | reads an expert per assignment (b) |
| `msg_gate_apply_rows` | 0.55 | gate weights re-read per row (b) |
| `conv_history` (192 launches) | 0.50 | fold into the conv kernels (a) |
| norms, convs, routing, attention, rest | 2.5 | |

### Prototyped (this change)

- **PDL on every cuTile kernel of the t = 1 step but the attention split**
  (`GROUT_INKLING_PDL=0` turns it off): each kernel starts with `gdc_wait_tko`, installs the token on
  its activation tensors (`set_token`; weights stay unordered so their loads
  can start early), and calls `gdc_launch_dependents_tko`; the engine launches
  them with `programmatic_dependent_launch` (`pdl!`). It captures into the
  decode graph fine with the cuBLAS router GEMV and slot memcpys in between.
  Greedy output identical with it on and off. ABAB x3 against the untouched
  build (`inkling_bench -p 0 -n 128 -d 0,4096 -r 3`): tg128 152.5 -> 162.4
  (+6.5%, -0.40 ms/step), d4096 147.0 -> 153.8 (+4.7%, -0.30 ms). Under nsys
  the uncovered time between kernels drops 0.27 -> 0.03 ms; the rest of the
  win is ramp and launch latency hidden inside kernel durations. (With PDL,
  nsys kernel durations include the spin at the wait, so per-kernel numbers
  overlap; compare spans, or per-kernel times with `GROUT_INKLING_PDL=0`.)
- **`route_topk` in one step**: ranks all 128 experts at once (count of
  experts that beat each one, ties to the lower index) instead of 8 serial
  arg-max rounds of three block reductions. Same selection and weights.
- **`msg_gate_down_rows` in one pass**: the two RMS norms scale the dot
  products afterwards, so the activations are read once (rounding changes at
  the last bit, as in Basalt's `ctrl_down`); verify runs 4 rank rows per CTA
  (8-row call 11.7 -> 8.0 us, ~0.36 ms per 8-row verify).

All three together, ABAB x2 (`final` vs the untouched build, and `final` with
`GROUT_INKLING_PDL=0`), then `final` vs this change: see the table below. nsys at d4096: span 7.02 -> 6.40
ms. KL against the fp32 reference (wikitext 4K): decode 1.412e-3 / top-1
98.14% (was 1.406e-3 / 98.12%), verify 1.430e-3 / 98.19% (was 1.470e-3 /
98.17%). The 300-token CLI greedy test diverges ~100 tokens in ("then
access" vs "maybe evict"), from the message-gate rounding change (PDL and
the top-k rewrite alone are bit-identical).

| Build (interleaved) | tg128 | @ d4096 | @ d32768 |
|---|--:|--:|--:|
| untouched (`base`), mean of 2 | 152.9 | 146.9 | 135.2 |
| PDL on attention too (`final`) | 164.9 | 156.0 | 141.4 |
| `final` with `GROUT_INKLING_PDL=0` | 152.4 | 145.0 | 132.2 |
| this change (attention split launched normally), 1 ABAB round vs `final` | 163.8 vs 164.1 | 157.1 vs 155.6 | 143.8 vs 141.1 |
| direct ABAB x2, untouched vs this change | 152.7 -> 164.0 | 146.9 -> 156.9 | 135.0 -> 143.9 |

So +7.4% / +6.9% / +6.6% over the untouched build (d4096: 6.81 -> 6.37
ms/step). Without PDL the kernel changes alone are slightly slower than the
base: nsys at d32768 shows `route_topk` 3.56 -> 2.20 us and the message gate
3.67 -> 3.36 us, but `attention_split_grouped` 5-22% slower with its KV-cache
loads token-ordered after the wait (worse load pipelining). That kernel now
has no wait and is launched normally (one serialized boundary per visit).

Speculative (`--spec --forced --ngram off`, ABAB): `json` (same text, 4.10
tokens per round) 256.7 -> 271.0 tok/s (+5.6%; `GROUT_INKLING_PDL=0` 270.6,
so this is the message-gate change: verify is mostly not PDL'd yet); `free`
rounds 15.3 -> 14.6 ms (its greedy text differs between builds).

### Second round (2026-11-27 afternoon): depth_attn, graph branches, verify PDL

All interleaved in one GPU hold per comparison (`inkling_bench -p 0 -n 128
-r 3`, 2 rounds, means), against the first-round build (`kept`):

| Step | tg128 | @ d4096 | @ d32768 | Notes |
|---|--:|--:|--:|---|
| `kept` (PDL, top-k, msg gate) | 163.9 | 157.4 | 144.3 | |
| + `depth_attn_rows` (blocks before the PDL wait) | 163.5 | 156.8 | | no gain |
| + mix_norm (norm fused into it) | 156.5 | 150.3 | | -4.4%: off by default |
| + graph branches (mix_norm off) | **177.8** | **169.8** | **154.0** | **+8.4% / +7.9% / +6.7%** |

Against the untouched build that is 152.7 -> 177.8 (+16%), 146.9 -> 169.8
(+16%), 135.0 -> 154.0 (+14%); d4096 6.81 -> 5.89 ms/step. nsys at d4096:
span 6.36 (`kept`) -> 6.38 (rows) -> 5.89 ms (branches). Greedy output is
bit-identical to the first-round build for every step (mix_norm too); KL
against fp32 unchanged (decode 1.412e-3, verify 1.430e-3); `inkling_kernels`,
`inkling_sessions`, `inkling_mtp` pass. The CLI sample decodes at 178 tok/s.

- **`depth_attn_rows`** (t < 16): reads and reduces the 8 block slots and the
  queries before `gdc_wait_tko` (they come from slot copies at least two
  launches back) and only the partial state after it. Bit-identical to
  `depth_attn`. It did not help: without PDL it is 6.33 vs 5.94 us a call, and
  the work left after the wait (three loads of the partial, ~10 block-wide
  reductions, the softmax scalar chain, the output) is still the cost. To go
  further, cut the block reductions after the wait (one stacked reduction for
  the partial's two sums, one tile for the row) or have the producer kernel
  hand over the partial's sums. Basalt's `mix_norm` is one 768-thread CTA per
  row holding everything in registers, with warp-shuffle reductions.
- **mix_norm** (`GROUT_INKLING_MIX_NORM=1`): each CTA recomputes all 9 chunks
  of the mixed row after the wait for the norm's sum of squares; 49 launches
  fewer but each fused one is much slower. A Gram-matrix form (block x block
  products before the wait, block x partial after) would avoid the re-read.
- **Graph branches** (`GROUT_INKLING_BRANCHES=0` turns them off). Dependency
  structure of a visit:
  - every visit: depth_attn -> norm -> {q GEMV -> q_post, rel_table} ||
    {k GEMV -> k conv/cache} || {v GEMV -> v conv/cache} -> attention split
    -> merge -> o GEMV -> post-attn conv -> MLP depth_attn -> norm -> router
    -> top-k -> experts up -> down -> combine -> post-MLP conv: only the
    projection fan-out is parallel;
  - loop visits (24, pass > 0): the message depth attention reads only slots
    copied at the pass start, so it is independent of the attention-input
    depth attention; gates 0-2 (down -> apply) and their norms are three
    independent chains; gate 3 sits on the MLP path;
  - global visits: three independent input norms (not branched yet).
  Estimate from the first-round per-kernel times: ~6-8 us per visit from the
  k/v chains and ~15 us per loop visit from the message work, ~0.6 ms per
  step before PDL, ~0.4 after. Measured: 0.46 ms at d4096. The decode graph
  is captured with two side streams (event fork/join): k and v chains on the
  sides, the query chain on the main stream, joined before the attention
  split (which is not PDL'd anyway); the message depth attention on side 0
  beside the attention-input one; gates 1 and 2 + norms on the sides with
  their own rank-64 scratch (`g64_side`; all four gates shared `g64`).
  Inside each stream the kernels stay PDL-chained; the edges across streams
  are full dependencies. The side contexts live outside the capture
  (`side_ctx`) so their leases are released with the streams idle (a context
  dropped while capturing leaks its leases). Eager decode and verify do not
  branch.
- **Verify PDL** (plan item 5, launch mechanics only): `gemm_q8_rows`,
  `conv_history`, the NVFP4 dedup MoE kernels and `moe_dedup_pos`, and the
  taps' `rms_norm_f32out` now wait on and launch with PDL (the verify graph
  already used PDL for the kernels it shares with decode). `--spec --forced
  json` 273.1 -> 278.0 tok/s (+1.8%, ABAB x2). The argmax / selection kernels
  were left alone (rejection-sampling work touches them).

Next, from these: branch the three global-visit norms (8 visits); try branches
in the verify graph (its k/v and gate chains are 8-16 rows, more work per
branch); rework `depth_attn_rows` as above.

### Plan, by expected win per effort

| # | Item | Effect | Est. saving | Effort / risk |
|--:|---|---|---|---|
| 1 | PDL on decode (done) | a | measured 0.3-0.4 ms, +4.7-6.5% | done |
| 2 | MoE GEMV tiling: 288 / 144 CTAs per visit at 0.9-1.0 TB/s; repack expert tiles, 2-4 rows of experts per CTA, or split K | c | 1.6 -> ~1.1 ms: ~0.5 ms (+8%) | medium; tile-shape cliffs |
| 3 | `gemv_q8` tiling: q_side runs 103 CTAs (< 1 wave), k/v 2.5 MB launches at 0.66 TB/s; one k+v launch, BR 32 for q_side | c/a | ~0.3 ms | small-medium |
| 4 | `depth_attn` rewrite (latency-bound single CTA chain); then fuse the norm (mix_norm) where no message gate follows (~49 launches) | a | tried: PDL split 0, mix_norm -0.3 ms; needs fewer reductions after the wait | medium |
| 4b | Concurrent graph branches (k/v chains, message attention + gates) | a | measured 0.46 ms, +8% (done) | done |
| 5 | PDL for the verify graph (`gemm_q8_rows`, dedup MoE, `conv_history`, argmax) | a | measured +1.8% spec (done, argmax left out) | done |
| 6 | Verify: `msg_gate_apply_rows` over all rows per CTA; fold `conv_history` into `kv_conv_cache` / `hidden_conv`; MXFP8 dedup | b/a | ~1.2 ms per round | small-medium |
| 7 | Verify `gemm_q8_rows` 0.79 -> 1.4 TB/s | c | ~1 ms per round | medium |
| 8 | Router: replace cuBLAS with a cuTile GEMV that PDLs; fuse with `route_topk` (last-CTA-done) | a | ~0.1-0.15 ms | small |
| 9 | Basalt-style glue: `prepare` (k/v conv + q_post + rel), `post_attn` (o conv + MLP mix + norm), `moe_finish` (combine + conv) | a | ~1.5 us x ~10 launches x 48 = ~0.7 ms before PDL, maybe half after | large; per-kernel numerics checks |

Items 2-4 are where the remaining gap to Basalt (~3.8 ms/step) mostly is:
glue ~2.8 ms -> ~1 ms needs fewer, faster kernels under PDL, and streaming
3.95 -> ~2.7 ms needs better tiles. Fusion for its own sake (b) is small at
t = 1.

## Ideas

- **MoE GEMVs**: tile shape changes swing throughput 5x (64 x 64 runs at
  ~200 GB/s, 128 x 64 at ~1000), and occupancy hints behave erratically, so
  the cuTile code generation is worth a closer look (register spills? TMA
  box limits for the 8-16 byte scale tiles?). Repacking each expert's
  weights and scales into contiguous per-CTA tiles at load time might help.
  1.6 GB at 1.6 TB/s would be ~1.0 ms.
- **`depth_attn`**: at t = 1 one CTA per query streams 9 x 2304 floats twice.
  Splitting columns across CTAs (each recomputes the dot products from L2)
  and fusing the following `rms_norm_f16out` would cut ~0.5 ms.
- **Launch count** (1285 kernels per step): see the plan above; PDL is in
  (every t = 1 cuTile kernel), so a removed launch now saves less than the
  ~1.5-2 us it did.
- **Host overlap**: `cuGraphLaunch` of the ~1650-node graph takes ~160 us of
  host time per step. With token feedback in the graph (`select_reduce`
  writing `b.ids`, the position incremented on the device), generation could
  enqueue step N+1 before reading token N.

## Speculative decoding (DSpark; on by default since 2026-11-29, `--no-mtp`)

A round is one draft (3 dense layers + 7 Markov steps) and one 8-token
verify forward. `--mtp` wins only on high-acceptance text: on the CLI (128
tokens, 2026-11-26) plain decode runs at ~152 tok/s and `--mtp` at ~162
tok/s for ~3.1 tokens/round but ~123 tok/s for ~2.4.

**2026-11-26/27:** verify's NVFP4 MoE runs expert-deduplicated kernels
(`moe_up_nvfp4_dedup` / `moe_down_nvfp4_dedup`: one CTA per distinct expert
dequantizes each weight tile to f16 once and runs an MMA over every row of
the block). Eager verify + commit at ctx 2048, ABBA: 8 rows 19.0 -> 15.3 ms,
16 rows 29.1 -> 20.4 ms (BR=128, BK=128; `GROUT_INKLING_MOE_DEDUP=0` for the
old path). MXFP8 layers (20-23) still use the per-assignment GEMVs. Long
n-gram copies verify 16 rows (`VERIFY_ROWS`), see "N-gram speculator" under History.

Before that, verify ran its MoE on the per-assignment GEMVs (decode's kernels):
with the basalt merge the old f16-MMA grouped verify kernels are gone, and
the block-scaled prefill kernels pad each expert's one or two verify rows to
a 64-row tile: ~25 vs ~19 ms per round (that option has since been removed).
The table below predates that change (old grouped verify).

nsys, Moon prompt (2.36 tokens/round), GPU time per round (2026-11-25):

| Phase | ms | Notes |
|---|--:|---|
| verify | ~18 | vs ~7 ms for a t=1 decode step |
| - NVFP4 grouped MoE | ~9.8 | ~51 distinct experts per layer visit vs 8 for decode; ~1 TB/s |
| - MXFP8 grouped MoE | ~0.9 | |
| - `gemm_q8_rows` | ~2.6 | 8-row Q8_0 dense + unembed; `gemv_q8` reads the same bytes in ~1.6 ms |
| draft | ~1.0 | Markov steps (7 x ~63 us read the 103 MB folded head), base logits |
| commit | ~0.06 | conv rollback + draft context K/V |

Ideas:
- **Adaptive draft length**: verify cost grows with rows through the MoE
  (more distinct experts), so verifying fewer rows when the draft's top-2
  margins are small should win at low acceptance. Below ~2.8 accepted
  tokens per round plain decode is faster outright, so falling back to it
  (per prompt, from running acceptance) is the simplest version.
- **Verify MoE**: the per-assignment GEMVs read an expert once per
  assignment, not once per distinct expert (the basalt workspace found
  block-scaled MMA at N < 64 2-3x slower per FLOP, so tensor cores don't
  help at 8 tokens). A GEMV-style kernel that reads each distinct expert
  once for all its tokens should get closer to the ~6 ms bandwidth bound.
- **`gemm_q8_rows`**: 64-row tiles are best of 32 / 64 / 128 (32 is 4x
  slower); it dequantizes to f16 before the MMA. Tune it with
  `inkling_gemv_bench` like `gemv_q8`.
- `conv_history` is 192 tiny launches per verify; fold the history write
  into `kv_conv_cache` / `hidden_conv`, which already read the same rows.
- Draft: fp8 for the folded Markov head `wf` would halve the Markov steps.

## Prefill and decode kernel work (2026-11-26, from the `basalt` workspace)

- **Prefill MoE on the block-scaled tensor cores.** NVFP4 experts (layers 0-19)
  run `mmaf_scaled` on the release's codes and scales against two-term FP4
  activations (the rounding plus the rounding of what it leaves, under one
  per-token scale); MXFP8 experts (20-23) run block-scaled FP8 against two-term
  MXFP8 activations. cuTile 0.5 reaches ~660 TFLOP/s for FP4 at 128x64x128 tiles.
- **Device-side expert plan.** `moe_count` (atomic ranks), `moe_plan` (scan into
  64-row tiles per expert), `moe_pack_*` (quantize each token once, write its 8
  padded rows). Expert kernels take a worst-case grid; surplus tiles do no work.
  No host sync inside a prefill chunk, and `prefill` enqueues every chunk
  without waiting.
- **4096-row chunks** by default (CLI and bench), about 2 GB of activations.
- **Q8_0 dense weights** (q/k/v/o, head), stored as Q8_0 only: `gemv_q8` for
  decode, `gemm_q8_rows` for verify-sized chunks, dequantize to f16 + cuBLAS
  for longer chunks.
- **Token-blocked `msg_gate_apply` / `rel_table`** for prefill (f16 hi+lo split
  products on the tensor cores; f32 `mma` in cuTile is very slow).
- **Decode kernel work:** per-channel-chunk grids for `depth_attn`, `rms_norm`
  and the message gate (one CTA per row was latency-bound); message-gate prep +
  rank-64 down projection fused (drops the cuBLAS dot/reduce pair); conv-state
  advance folded into `kv_conv_cache` / `hidden_conv`; MoE GEMV tiles retuned
  (superseded by the 64 x 256 / 128 x 64 tiles above). 1283 kernels per
  decode step in that workspace (was 1859).

Accuracy against the fp32 transformers reference is at the level of the old
engine (decode logits rel err mean 1.6e-2 short / 5.0e-2 long, against 1.4e-2 /
5.6e-2 before; prefill logits 5.7e-3 / 1.5e-2 against 2.0e-3 / 9.8e-3). The
long-prompt run fails the test's 0.03 decode-mean gate both before and after.

## cuTile 0.5 performance pitfalls found

- Block-scaled MMA with N (token) tiles of 16 or 32 is 2-3x slower per FLOP than
  64, enough that 64-row expert tiles win even for 512-token chunks.
- `mma` on f32 tiles is far slower than f16; split into f16 hi + lo instead.
- MXFP8 `mmaf_scaled` with BK = 128 and two activation terms spills; BK = 64.
- `CompileOptions::occupancy(2)` on the FP4 expert kernels made the JIT hang.
- PDL needs every predecessor-dependent load token-ordered after `gdc_wait_tko`
  (plain partition loads are not); `tensor.set_token(gdc_wait_tko(None))` at
  the top of the kernel does it for every later view of that tensor.

## Still open (from the Basalt comparison)

- **Decode small kernels:** graph gaps are only ~0.27 ms; the ~2.8 ms of
  latency-bound glue kernels is the target (PDL done; see the plan in the
  2026-11-27 section).
- **Decode MoE GEMVs** run at ~0.85 TB/s with 144 CTAs per assignment set.
- **L2 prefetch of next-visit experts**, and **int8/FP8 tensor cores for the
  prefill dense GEMMs** (now ~13% of prefill).
- ~~**128K context**~~: done with sliding-window rings and int8 global KV
  (2.86 GiB of KV at 128K).

## Agentic workloads (plan, 2026-11-26; status 2026-11-29: 1, 2, 3 done, 4 partly)

Agent loops look different from `pp` / `tg`: a long, growing, mostly
append-only context (system prompt + tool declarations + history), many short
turns (a 200-2000 token tool result in, a short reply or tool call out),
lots of verbatim copying (file contents, paths, JSON keys), sampling with
top-p, and sometimes several agents at once. In priority order:

1. **Session KV reuse.** `generate_ids` calls `reset()` on every call, so a
   turn re-prefills the whole conversation. At 20K context + 500 new tokens +
   300 generated that is ~2.1 s of prefill and ~2.1 s of decode; feeding only
   the new 500 tokens is ~0.07 s (about 2x per turn, ~30x TTFT). The chat
   template renders `tool_declare` first with sorted keys and keeps
   `reasoning_content` if the client sends it back, so turns really are
   append-only.
   - Keep the fed token history; feed only what follows the longest common
     prefix. KV is position-indexed, so truncating it is setting `pos`.
   - Conv states cannot be truncated: snapshot `conv_kv` / `conv_hid` + parity
     (~4 MB) at turn boundaries, restore the newest snapshot at or before the
     divergence point and re-feed from there.
   - The DSpark draft context K/V follows the same rules.
   - Later: device-resident snapshots of shared prefixes (system prompt +
     tools) so sub-agents and new sessions start warm.
2. **Ring KV for sliding layers.** All 48 layer visits get a full `max_seq`
   cache (192 KiB/token). Only 8 visits are global (layers 5 and 23, plus 11
   and 17 three times each); the 40 sliding visits need a 1024-entry ring.
   128K context then needs ~4.2 GB instead of ~24 GB, and a prefix snapshot is
   32 KiB/token + ~160 MB of rings. The CLI default `max_seq` (8192) is too
   small for agent work.
3. **Speculation for agent text.**
   - Prompt-lookup / n-gram drafting: free drafts, high acceptance on copied
     text. Pick n-gram or DSpark per round by match / recent acceptance.
   - A verify round costs ~19 ms vs ~7 ms per plain step, so speculation
     loses below ~2.8 tokens/round: adaptive draft length and falling back to
     plain decode should be the default.
   - Speculation with sampling (rejection sampling); `--mtp` is ignored with
     `--sample` today, and agent harnesses usually run at temperature > 0.
4. **Device-side top-k / top-p.** With either set, each step copies 200K
   logits back, filters and sorts on the host, and syncs, losing the greedy
   path's device selection. Measure the gap first.
5. **Forced tokens and stops.** Feed grammar- or template-forced tokens (tool
   call scaffolding, `<|end_message|>` + next role token) as one chunk
   (jump-forward); stop strings so generation ends at the end of a tool call.
6. **Batched decode across sessions.** An 8-row verify forward costs ~19 ms
   against ~56 ms for 8 plain steps (expert weights are read once), so
   decoding several sessions together should give 2-3x aggregate
   throughput. Needs per-sequence pos / KV / conv state and per-row
   attention indexing; builds on the session state from 1 and 2.
7. The single-stream items above (MoE GEMV bandwidth, launch fusion / PDL,
   host overlap) still matter: reasoning tokens dominate agent decode time.

Measured with `inkling_bench --agentic` (see How to measure): a session
starts from `-d` tokens of context and runs `--turns` turns of "append `-p`
tokens, generate `-n`". `replay` resets and re-feeds the whole history each
turn (what `generate_ids` does); `reuse` feeds only the new tokens through
the low-level `feed` / `decode` API (the ceiling for item 1).

Baseline (RTX 5090, 2026-11-26, `-p 512 -n 256 --turns 6 -r 1`; "append t/s"
is appended tokens over TTFT, so for `replay` it includes the re-prefill):

| test | mode | TTFT ms | append t/s | tg t/s | turn ms | session s |
|---|---|--:|--:|--:|--:|--:|
| d4096 | replay | 669 | 797 | 145.6 | 2421 | 14.53 |
| d4096 | reuse | 77.5 | 6608 | 145.8 | 1827 | 10.96 |
| d16384 | replay | 1993 | 258 | 140.5 | 3808 | 22.85 |
| d16384 | reuse | 84.8 | 6041 | 140.5 | 1900 | 11.40 |

### Done (2026-11-26, `perf` workspace)

- **Sliding-window KV rings (item 2).** The 40 sliding visits keep
  `window + t_max` rows (5120 at the default chunk), rounded to 64-key
  tiles; `kv_conv_cache` writes row `p % ring`, and both attention kernels
  read logical key tile `jt` from cache tile `jt % ring_tiles` with masks on
  logical positions. A chunk writes all its keys before attending, which is
  why the ring needs `window + t - 1` rows. Bit-identical to full caches past
  the wrap (`tests/inkling_sessions.rs`; `GROUT_INKLING_KV_RING=0` turns
  rings off). KV at 128K: 4.79 GiB (was ~24). The CLI default `max_seq` is
  now 65536.
- **Session reuse (item 1).** `generate_ids` keeps the caches between calls:
  the engine records the tokens in its caches (`cached_tokens()`; appended
  wherever `pos` advances, at commit time for speculative rounds) and up to 4
  device snapshots of the current conv-state half (~3.8 MB each), taken at
  the end of each prompt. A prompt that extends the history feeds only the
  new tokens; one that diverges restores the newest snapshot at or before
  the first differing token (at most `ids.len() - 1`, so a retry of the same
  prompt resumes at the previous turn's snapshot), or starts over. With
  rings, a snapshot at `pos` is dropped once anything at or past
  `pos + ring - window + 1` is written, because the ring no longer holds its
  window. `InklingOutput::cached_tokens` reports the reuse and `prompt_tps`
  counts only fed tokens. Tests replay each turn's chunk sequence through
  the low-level API and require bit-identical logits.

After both (RTX 5090, 2026-11-26), no change to cold prefill or decode:

| Test | t/s |
|---|--:|
| pp512 / pp4096 / pp16384 | 7379 / 10161 / 9654 |
| tg128 @ d0 / d4096 / d16384 | 151.6 / 147.1 / 141.2 |
| tg128 @ d65536 / d131072 (new: did not fit before) | 124.2 / 106.8 |

`inkling_bench --agentic` `reuse` numbers are what `generate_ids` now does
(the bench drives the low-level API so it controls the generated length):
d16384 TTFT 1993 -> 84.5 ms per turn, a 6-turn session 22.9 -> 11.5 s.

Follow-ups:
- A retry of the exact same prompt re-feeds the whole last turn, because the
  snapshot at its end is past its last token. Snapshotting at `len - 1`
  (feeding the last token separately, ~7 ms) would make retries free.
- Shared-prefix snapshots across sessions (system prompt + tools): with
  rings these are 32 KiB/token for the global caches plus ~800 MB of ring
  rows at the default chunk, so keeping more than a few on the device wants
  a smaller `t_max` or host offload.
- Long-context decode now drops to ~107 tok/s at 128K: global attention over
  8 visits dominates there (32 splits; worth re-tuning for long contexts).

## How to measure

```bash
cargo build --release --features benchmarks --bin inkling_bench --bin inkling_gemv_bench
flock /tmp/gpu.lock ./target/release/inkling_bench -p 512,2048,4096,16384 -n 0 -r 3
# decode, each depth in its own process:
flock /tmp/gpu.lock ./target/release/inkling_bench -p 0 -n 128 -d 0 -r 3
flock /tmp/gpu.lock ./target/release/inkling_bench -p 0 -n 128 -d 4096 -r 3

# agent turns: 16K starting context, 8 turns of +512 tokens in / 256 out
flock /tmp/gpu.lock ./target/release/inkling_bench --agentic -d 16384 -p 512 -n 256 --turns 8 -r 1

# GEMV kernels in isolation (L2-defeating weight rotation):
flock /tmp/gpu.lock ./target/release/inkling_gemv_bench --configs 8:256:2,16:256:2,64:256:2
flock /tmp/gpu.lock ./target/release/inkling_gemv_bench --moe --configs 64:256:2,128:64:2

# per-kernel decode breakdown (kernels launched from the decode graph):
flock /tmp/gpu.lock nsys profile --cuda-graph-trace=node --trace=cuda -o tg \
  ./target/release/inkling_bench -p 0 -n 128 -r 2 --warmup 1
```

Filter the exported sqlite on `CUPTI_ACTIVITY_KIND_KERNEL.graphNodeId IS NOT
NULL` to separate decode kernels from the prefill that sets up the context;
`embed_norm` starts each step.

Correctness: `tests/inkling_reference.rs` against a
`scripts/inkling_reference.py --dtype float32` dump (also with
`GROUT_INKLING_CHUNK=8` for the short-chunk paths) and
`tests/inkling_kernels.rs`. The default prompt has a 0.007-logit near-tie at
teacher-forced step 4, so 23/24 argmax agreement and an early free-running
divergence there are expected with any rounding change.


# History

## Variable draft length per round (done 2026-11-29)

`draft_policy.rs` replaces the binary speculate / fall-back rule (after
Basalt's `spec/draft_policy.hpp`; our own code). Each round verifies `k`
of the 7 drafts (`k + 1` rows), `k = 0` being a plain step, or a 16-row
n-gram copy:
- Pick: `k` maximizing `E(k) / cost(k)`, `E(k) = 1 + a_1 + a_1 a_2 + ...`
  with `a_j` the running chance draft `j` is accepted given the earlier
  ones were (decayed counts per position, prior 0.6). An n-gram copy round
  is taken while its EMA tokens / measured 16-row cost beat the best
  window.
- Costs are measured: `cost(k) = scale * base[k]`, the scale following
  every round (EMA 0.1), each base its own rounds (EMA 0.02 once seeded),
  so sizes not taken lately move with depth and kernel changes.
  `warm_spec_graphs` seeds them by timing each size at startup (server,
  CLI, `inkling_bench --spec`).
- Plain steps observe no acceptance, so they come in runs (16, doubling to
  256 while probes lose), each followed by a 3-round whole-block probe on
  acceptance counts cut to 2 rounds' worth; a plain run starts only when it
  beats the best window by 3% (`PLAIN_MARGIN`). Every 8th speculative
  round verifies 2 more drafts (exploration); every 64th does one plain
  step when plain is within 15% of winning, so an overestimated plain cost
  gets re-measured. A long n-gram match ends a plain run.
- Calibration pitfall: timing the plain step with a commit in front of it
  (7.0 vs 5.7 ms) made plain look slower than it is, and a size the policy
  never picks is never re-measured: free prose ran at 160 vs 175 t/s. That keeps the fallback's run / probe structure but decides it
  from the same rates as the window; without it (the first version: probes
  of 3 drafts, plain whenever its rate won) requests stuck in plain decode
  (code 2606 s1: 77% plain, 164 vs 247 t/s).
- Applies to greedy too (the old fallback was T > 0 only).
  `GROUT_INKLING_SPEC_K=0..7` fixes `k` (7 = the old always-on rounds) for
  benchmarks; `GROUT_INKLING_SPEC_FALLBACK` is gone.
- Verify graphs for 2..=8 and 16 rows, both parities (18 + 4 commit / draft
  / step graphs), are captured at warmup: +1 JIT kernel, 0.2 s with a warm
  JIT cache. Commits always write 8 (or 16) draft-context rows, so there
  are two Commit graphs.
- `Phase::Step` was ~10% slower than `decode_step` because spec graphs were
  captured without the decode graph's concurrent branches; they now are
  (`InklingEngine::capture_graph`): fixed-`k = 0` decode at 2K / 16K
  167.5 / 162.5 t/s vs plain 168.8 / 163.4.

Round cost per drafts verified (server, T=1, ms per round incl. commit,
draft, verify, readback; plain = ms per token of `--no-mtp`):

| k (rows) | 2.6K | 16K | 58K |
| --- | --: | --: | --: |
| plain | 6.0 | 6.2 | 6.9 |
| 1 (2) | 11.6 | 11.9 | 12.8 |
| 2 (3) | 12.4 | 13.0 | 13.6 |
| 3 (4) | 13.6 | 14.4 | 14.8 |
| 5 (6) | 14.4 | 14.7 | 15.6 |
| 7 (8) | 16.0 | 15.7 | 16.0 |
| n-gram (16) | ~20 | ~20.5 | ~22 |

A/B on the stats change's 18 seeded requests (6 prompts at 2.5K-59K x
seeds 1-3, T=1, 512 tokens; two server runs per arm, decode t/s geomean):

| arm | geomean | min / max vs plain |
| --- | --: | --- |
| plain (`--no-mtp`, 3 runs) | 151.8 | |
| retuned fallback (`unmsrpvu --mtp`) | 195.7 | 0.92 / 1.97 |
| always-on (k = 7) | 205.1 | 1.05 / 2.17 |
| policy, first version (plain whenever it wins, 3-draft probes; 1 run) | 193.8 | 0.94 / 2.07 |
| policy, 4-round probes, runs to 128 | 217.1 / 209.4 (two builds) | 1.09 / 2.08, 1.06 / 1.95 |
| policy as merged (3-round probes, runs to 256) | 208.1 | 1.06 / 2.12 |

Run-to-run spread of one arm is up to 20% on a request (timing-dependent
picks) and ~4% on the geomean, so the last three rows are one result. The
merged constants keep free prose closest to plain (below).

Low acceptance (`inkling_bench --spec --tasks free,rename -n 1000 -r 4`,
seeds 0-4, t/s; free prose is ~1.7-2 tok/round):

| task | plain | policy | always-on (k=7) |
| --- | --: | --: | --: |
| free T=1 | 175.3 | 170.8 (0.97x) | 124.3 |
| free greedy | 174.7 | 170.8 (0.98x) | 129.1 |
| rename T=1 | 170.1 | 313 +- 128 | 353 +- 53 |
| rename greedy | 170.0 | 406.8 | 411.4 |

(4-round probes with runs to 128: free 168.0 / 164.0, 0.96x / 0.95x.)

Gates (final build): tests inkling_kernels, inkling_rejection,
inkling_mtp (now also 2..7-row verify + commit vs decode), inkling_sessions,
inkling_prefix_cache all pass; draft_policy unit tests; pi at server
defaults inventory 5/5 (3.0-4.8 s), ledger 5/5 (6.6-8.5 s).
The remaining 2-3% on free prose is the probes (3 rounds of 13.6 ms for
~1.8 tokens each after every plain run).

## MTP on by default (done 2026-11-29)

`grout-server` and `grout` load the DSpark head by default (`MtpMode`,
`dspark.rs`): `--mtp` now means "require it" (fail without it), `--no-mtp`
turns it off, and the default (`Auto`) loads it when `mtp.safetensors`
and the config's `mtp_config` exist and it fits, else logs one
"speculative decoding off: ..." line and decodes plainly (also when the load
itself fails). The CLI skips it silently for top-k / top-p / min-p.
- Fit: `mtp_device_bytes` estimates what the head keeps (file size + folded
  head + RoPE tables + 12 KiB/token draft KV + staging; 2.66 GiB estimated vs
  2.66 measured at 147456) and `Auto` requires `cuMemGetInfo` free memory
  after the target's load to cover it plus 1.5 GiB (`MTP_RESERVE`, which also
  covers the fold's 1.1 GiB transient). With ~3.7 GB of desktop GPU use:
  131072 and 147456 load it (139K-token prompt + 256 tokens served, 2.0 GB
  of the card left); 393216 skips it ("needs 5.53 GiB ... 0.65 GiB free")
  and serves plainly; 540672 OOMs with or without MTP (the desktop holds
  ~2 GB more than when the 528K estimate was made).
- Warmup: `warm_spec_graphs` runs every phase (8 / 16-row verify and
  commit, draft, the fallback's `Phase::Step`) eagerly and captures its
  graphs for both conv parities (+16 kernels, ~3 s cold, recorded in the
  JIT manifest so later starts prewarm them). Replaces the eager 16-row
  verify + commit of the stats change, which left the graphs and the plain
  step to the first request.
- Server A/B, MTP on (default) vs `--no-mtp`, ABBA (two server runs each),
  on top of the stats / fallback retune change (`unmsrpvu`): 12 prompts
  (wikitext summaries and grout-code explanations at 1.8-2.7K, 16-21K and
  54-59K tokens, 512 tokens out), seeds 11 and 22 at the server default T=1
  plus greedy. A fixed seed gives the same text on both arms, so each pair
  repeats to +-3% across runs. Decode t/s geomean: T=1 157.3 -> 198.8
  (+26%), greedy 156.8 -> 224.3 (+43%). Per-pair on / off:

  | depth | T=1 mean (min-max) | greedy mean (min-max) |
  | --- | --- | --- |
  | 2K | 1.34 (1.07-1.80) | 1.38 (1.19-1.73) |
  | 16-21K | 1.23 (0.92-1.61) | 1.48 (1.09-1.95) |
  | 54-59K | 1.31 (0.96-1.94) | 1.54 (0.99-1.98) |

  Losses, all prose: wikitext 16183 at T=1 0.95 / 0.92 (1.4-1.5 tok/fwd,
  45-54% of tokens from the fallback's plain steps), 16361 seed 22 0.95
  (36% plain), 59012 seed 11 0.96 (43% plain), greedy 58252 0.99 (no
  fallback for greedy; 2.40 tok/round). Code always wins (1.10-1.98).
  Prefill with the draft head (taps + draft context K/V per prompt token)
  is 2.6% slower on average (0.89-1.02 per request).
  Gates: tests inkling_kernels (10), inkling_rejection (2), inkling_mtp (3),
  inkling_sessions (4), inkling_prefix_cache (2) all pass; pi at server
  defaults (MTP on, T=1) inventory 5/5 (3.6-5.4 s), ledger 5/5 (5.9-7.9 s).
  CLI: default loads the head, `--no-mtp` and a model dir without
  `mtp.safetensors` decode plainly, `--mtp` there exits with an error.
  Open: the fallback's `Phase::Step` is ~10% slower than `decode_step`, which
  is most of the T=1 prose loss; and greedy has no fallback by default.

## N-gram speculator, combined with DSpark (done 2026-11-27)

**Done (2026-11-27), as long-copy rounds, not a forced prefix.** Results
from `inkling_bench --spec --forced` (copy-heavy prompts; every setting
teacher-forced to the same reference reply), tok/s, mean of 2:

| task | DSpark | + n-gram l12 | |
| --- | --: | --: | --: |
| rename (whole-file rewrite) | 403 | 475 | +18% |
| edit (whole-file rewrite) | 352 | 401 | +14% |
| json edit | 412 | 457 | +11% |
| quote (test log) | 414 | 412 | 0 |
| free writing | 126 | 127 | 0 |

(These include the MoE dedup speedup in both columns; plain DSpark itself
went e.g. free 99 -> 120, rename 292 -> 359 tok/s from it.)

What the data showed:
- DSpark already copies well (5.3-6.9 tokens/round of 8 on copy tasks); at
  7 tokens the n-gram beat it at no matched-suffix length (offline sim over
  traced rounds), and forcing an n-gram prefix (`GROUT_INKLING_NGRAM=N`,
  kept off by default, Markov kernel skips forced steps) lowered
  throughput at N = 3 and 8.
- The win is past the 8-token cap: a suffix match of >= 12 tokens
  (`GROUT_INKLING_NGRAM_LONG`, 0 = off) verifies 16 copied rows with no
  draft (~14 tokens/round on file rewrites). A 16-row round costs ~1.3x a
  DSpark round, so an EMA of tokens per n-gram round below 9 backs off to
  32-token matches (protects text with repeated prefixes, like test logs).
- Greedy outputs drift between settings (16-row verifies round
  differently), so untreated A/B runs are confounded: compare with
  `--forced`.
- Not done: n-gram-only without `mtp.safetensors`; MXFP8 dedup.
- **Sampling done (2026-11-27, see item 7):** plain-temperature requests
  (the server default, T=1) now speculate with both drafters by exact
  rejection sampling, plus an adaptive fallback to plain decoding.

## Sampling at T > 0 and rejection sampling for speculation (done 2026-11-27)

**Done (2026-11-27): it was a sampler bug, not the model.** The device
Gumbel-max sampler (`logits_select`, `kernels.rs`) built its uniform as
`(h24 + 0.5) / 2^24` in f32. Above 2^23, `h24 + 0.5` needs 25 bits and
rounds, so `h24 = 2^24 - 1` gave `u = 1.0` and noise `-log(-log u) = +inf`:
that token won whatever its logit. Over 200,058 vocabulary entries this
replaced 1.19% of all sampled tokens with a uniformly random one, mostly
non-Latin script pieces, which is the garbage seen in tool arguments.
- Evidence: `tests/inkling_kernels.rs`
  `logits_select_matches_softmax_full_vocab` (full vocab, 20K draws). Before
  the fix, tail mass 1.16% against 0.0014% expected (440 sd). After: tail
  within 1.5 sd and chi-square 7.1-7.6 on 5 dof, at T = 1 and 0.6. The old
  5000-token test missed it (one bad draw per ~3400).
- Fix: 23-bit uniform (max 1 - 2^-24, exact in f32), with `-log u` floored
  above 0.
- Host sampler (`pick`, top-k / top-p): it was correct. It's now f64, applies
  min-p after top-p (transformers' order), and has a chi-square unit test
  against the exact truncated softmax (5 settings, 100K draws each).
- Plumbing checked: request temperature / top_p / top_k are honored, and
  `--temperature` / `--top-p` set the defaults. pi sends no temperature, so
  the server defaults apply. Speculative decoding stays greedy-only and
  uploads `inv_temp = 0` itself. Sampled and greedy decoding share one
  `select_next` on the same logits buffer; only `inv_temp` differs.
- Added `min_p` and `seed` (request fields; `--min-p` on both CLIs, `--seed`
  on `grout`). A request that sets only a temperature now gets the server's
  top-k / top-p / min-p defaults.
- Gate: pi on two tasks, every run an independent random seed. `inventory`
  fixes 5 bugs in a small module (`gate.sh`). `ledger` implements 6 functions
  from docstrings (`gate2.sh`). Both use the scratchpad `sampling/` dir from
  the 2026-11-27 session.

  | setting | inventory | ledger | decode t/s |
  |---|---|---|---|
  | pre-fix binary, T=1 | 2/5 | 0/5 | 142 |
  | fixed, T=1 top_p=1 (defaults) | 13/13 | 10/10 | 141 |
  | greedy | 10/10 | 10/10 | 147 |
  | greedy + `--mtp` | 5/5 | - | - |
  | fixed, T=1 min_p=0.05 | - | 10/10 | 111 (host path) |

  The pre-fix failures were tool calls like `{"name قطع","args":...}` and
  `{"nameGuangxi",...}`.
- Defaults unchanged (T=1, top_p=1, as in generation_config.json): with the
  fix they match greedy and stay on the fast device path. min-p is available
  but costs ~21% decode on the host path, with no measured benefit here.
- Left: device-side top-p / min-p, if anyone uses them (a second pass with
  the max from `select_reduce` would do min-p); those requests still decode
  without speculation.

**Rejection sampling for speculative decoding (done 2026-11-27).** Requests
at plain temperature (any T > 0, no top-k / top-p / min-p; pi and Claude
Code send no sampling fields, so the server's T=1 default) use `--mtp` and
the n-gram drafter. Design (`dspark.rs` module doc):
- Both drafters are deterministic, so q is a point mass and rejection
  sampling reduces to: sample `y ~ p_i` in verify row `i`, accept the draft
  iff `y == x_i`, else emit `y` (accept w.p. p(x); y | y != x is p with x
  removed). The host loop is the greedy one unchanged; only the verify
  selection samples (`sample_partial`, `dspark_kernels.rs`, in the verify
  graph, branching on `inv_temp == 0` to the old argmax). No extra syncs,
  no logit copies.
- RNG: each row's Gumbel noise is keyed exactly like plain decoding,
  hash(seed, fed position, token). So every committed token is the same
  function of (context, seed) as in plain sampling: speculation reproduces
  plain sampling's text for a seed up to verify-path numerics, and
  exactness holds through 16-row n-gram rounds, rollback, EOS and the
  capped final commit with no case analysis. Separate accept / residual
  streams aren't needed (one draw per row does both).
- Phase two, Gumbel-coupled drafting: DSpark samples its drafts with the
  same noise (`markov_logits_argmax`, `GROUT_INKLING_GUMBEL_DRAFT=0` turns
  it off). It needs no draft probabilities and can't affect the output.
  Measured at T=1, 6 reps x 2: free 1.73 vs 1.64 tokens/round (114.6 vs
  108.0 t/s, +6%), json 5.98 vs 5.84, rename 3.74 vs 3.75: a small win,
  kept on; nothing like vLLM's 15-25% for probabilistic drafting (that is
  for its own drafter; first-draft accept here is 0.46 vs 0.40 on prose).
- Adaptive fallback (new; there was none before): at T > 0, EMAs of tokens
  per DSpark round and of round / step wall time switch to plain decode
  steps (`Phase::Step`: a t=1 forward that also writes the token's draft
  context, so rounds can resume) for 32 tokens, doubling to 128 while 4-round
  probes keep losing; an 8-token n-gram match ends a plain run.
  `GROUT_INKLING_SPEC_FALLBACK=1` enables it for greedy too (free greedy
  124.8 -> 146.6 t/s), off by default there to keep greedy output unchanged.

Gates:
- Unit (`tests/inkling_rejection.rs`, 200,058 vocab): verify-row samples
  equal the plain sampler at the same position 960/960; accepted-length
  distribution, row-0 replacement and bonus vs the exact host computation,
  20K draws: chi2 6.2 (7 dof), 9.6 (3), 3.3 (4) at T=1; 6.4, 3.9, 6.6 at
  T=0.6.
- Distribution (`examples/inkling_spec_dist.rs` + `scripts/spec_dist_chi2.py`,
  2500 plain vs 2500 speculative draws, disjoint seeds, first 8-12 tokens):
  free prose T=1 / T=0.6 and a copy prompt with random slots (n-gram rounds
  in 81-99% of rounds) at T=1 / T=0.6: every test p >= 0.09 (min p
  0.091 over 40 position / joint tests), joint first-3 p = 0.14-0.85. Same-seed pairs agree
  through 8 tokens in 295-300 of 300.
- `tests/inkling_mtp.rs` `speculative_sampling_reproduces_plain_sampling`:
  12/18 runs (96 tokens) identical to plain sampling, the rest diverge at
  near-ties (verify numerics), like greedy.
- Greedy: `inkling_bench --spec` token dumps (4 tasks x off/l12, 1219-1500
  tokens each) byte-identical to the parent build.
- pi gate at server defaults with `--mtp` (T=1): inventory 18/18, ledger
  18/18; plain T=1 5/5 + 5/5. Wall time per task 4.6 vs 7.2 s (inventory),
  7.7 vs 15.4 s (ledger); decode 282-297 vs 147 t/s, 5.3-5.6 tok/round.

Speed at T=1, `inkling_bench --spec --temp 1 -n 2000`, seeds 0-2, tok/s,
two interleaved rounds (identical to +-1%):

| task | plain | spec (DSpark) | spec + n-gram l12 | no fallback (DSpark / l12) | greedy spec (DSpark / l12) |
| --- | --: | --: | --: | --: | --: |
| rename | 147 | 317 | 328 | 315 / 325 | 382 / 480 |
| quote | 148 | 441 | 414 | 442 / 415 | 432 / 419 |
| json | 148 | 398 | 459 | 410 / 466 | 394 / 419 |
| free | 151 | 147 | 148 | 114 / 118 | 123 / 127 |

Tokens per round at T=1 (DSpark): rename 5.7, quote 7.2, json 6.8, free
1.7-2.1 (greedy: 6.0, 7.0, 6.6, 1.9). Accept rate per draft position at T=1:
0.9-0.98 on quote / json, 0.75-0.9 on rename, 0.35-0.6 on prose.
Free-form text was slower than plain decoding without the fallback, also
greedy (that predates this change). Long n-gram rounds at T=1 help json
(+15%) but not quote / rename. Varies a lot with the seed (rename reps
135-363 t/s): the thinking part is prose.

## KV cache space for long context (int8 default done 2026-11-27; >500K session open)

`max_position_embeddings` is 1,048,576. After the sliding rings, KV is 32 KiB
per token for the 8 global layer visits (layers 5 and 23, plus 11 and 17 three
times each from the loop), plus ~800 MB of fixed ring rows. At 1M that is
~32 GiB, on a 32 GB card that already holds 16.7 GiB of weights.
- Quantized global KV: FP8 (16 GiB at 1M) or 4-bit with per-block scales
  (~8 GiB). Check the accuracy cost against the reference (item 4).
  Measured by emulation (16K wikitext, KL vs fp32; sliding rings stay f16):

  | global KV | KiB/token | GiB at 500K | KV alone | with Q8_0 weights |
  | --- | --- | --- | --- | --- |
  | f16 | 32 | 15.6 | 0.56e-3 | 2.33e-3 |
  | int8, f16 scale / 64 | 16.5 | 8.1 | 1.47e-3 | 2.27e-3 |
  | fp8 E4M3, scale / 32 | 16.5 | 8.1 | 2.18e-3 | |
  | fp8 E4M3, unit scale | 16 | 7.8 | 2.32e-3 | |
  | K int8 / V int4 (g32) | 12.75 | 6.2 | 3.32e-3 | 3.59e-3 |
  | K int4 / V int8 | 12.75 | 6.2 | 4.47e-3 | |
  | int4, f16 scale / 32 | 9 | 4.4 | 5.17e-3 | 5.33e-3 |

  int8g64 is free on top of the Q8_0 weights; int4 is not (top-1 98.0 ->
  96.8%). Quantizing the sliding rings too roughly doubles int8's cost.
  Goal: >500K tokens on the 5090. ~10 GiB is free for global KV, so int8g64
  fits to ~600K; 1M needs int4 (or a smaller prefill chunk and rings).
  **Done (2026-11-27): int8g64 is the default.** Opt out with
  `GROUT_INKLING_KV=f16` or `grout-server --kv-dtype f16` (flag > env >
  int8). Group size kept at 64: the emulation already shows it free on top
  of the Q8_0 weights, so blocks of 32 (+0.5 KiB/token) weren't measured.
  Results (details in `src/inkling/NUMERICS.md`):
  - Grout against grout (f16-KV run as the reference, wikitext): int8 KL
    1.76e-3 at 128K and 1.82e-3 at 192K, top-1 98.28 / 98.26%; f16 at another
    prefill chunk (the noise floor) is 1.79e-3 / 1.85e-3. No growth with
    depth (128K-192K bucket 1.92e-3 vs 1.95e-3 floor). f16 KV at 262K didn't
    fit next to the KL harness, so 192K is the deepest comparison.
  - Speed at 128K (A B B): decode 105.8 -> 112.9 / 113.9 tok/s (+7%),
    pp4096 @ d131072 4974 -> 4852 / 4913 (-1-2%), whole 128K prefill 6578 ->
    6601 / 6579. KV at 128K: 4.81 -> 2.86 GiB.
  - The `true_div` lead: it lowers to `divf approx` + flush-to-zero, but
    alone it changed only 2 of 3,704 bad codes. The real write-path bugs were
    an unclamped f32 -> int8 conversion that wrapped (130 -> -126) in groups
    with an f16-subnormal scale (amax < 7.8e-3), and `x * inv + 0.5` double
    rounding at ties. Fixed (IEEE `/`, clamp, exact rounding); bit-exact test
    `kv_int8_rounding_matches_exact_host`. Real K / V groups are almost never
    that small, so KL didn't move (16K vs fp32: 2.26e-3, was 2.28e-3).
  - The KL harness' host side is pipelined and parallel now (128K scoring
    172.6 s -> 47.4 s, bit-identical output).
- **Not done: the >500K session** (stopped to free the shared GPU). Estimate
  for `--max-seq-len 540672` (528K), plain decode: weights 16.7 GiB + int8
  global KV 8.5 GiB + rings 0.8 GiB + prefill activations ~2 GiB (chunk 4096)
  + CUDA context ~0.5 GiB = ~28.5 GiB (~30.6 GB), next to ~1.6 GB of desktop
  GPU use on a 32.6 GB card: it should just fit; `--prefill-chunk 2048` buys
  ~1.3 GB (smaller activations and rings, 5120 -> 3072 ring rows) if not.
  ~600K is the ceiling. `--mtp` does not fit: the DSpark draft KV is f16
  `[8, max_seq, 128]` for all 3 draft layers (12 KiB/token, 6.2 GiB at 528K);
  the smallest fix is rings for its sliding layers 0 and 2 (window-sized)
  plus int8 for layer 1 (-> ~2 KiB/token). Expected (extrapolated, not
  measured): prefill ~2.5 min, decode ~65 tok/s at 520K depth. To run
  (scripts in `../hf_models/kld/results/long_session/`: `make_long_txt.sh`
  builds the ~976K-token corpus, `needle.py` sends a prompt with three facts
  planted at the start and one third in, `server_session.sh` does it all
  and logs GPU memory):
  ```sh
  flock /tmp/gpu.lock systemd-run --user --scope -q -p MemoryMax=9G -p MemorySwapMax=0 -- \
    target/release/grout-server --model ../hf_models/inkling_2_mini --max-seq-len 540672
  python3 needle.py long.txt 2050000 8080 200     # ~520K-token prompt
  ```
- Offload old KV pages to host memory, or use sparse / top-k page selection
  for the global layers, if quantization alone isn't enough.
- Smaller footprint elsewhere at long context: the prefill chunk (~2 GB of
  activations at 4096; also sizes the rings), the DSpark draft KV (its
  sliding layers 0 and 2 could use rings too, and layer 1 is 4 KiB/token).
- Decode cost at 1M: global attention reads all of that KV every token
  (113 tok/s at 128K with int8). Re-tune the split counts for long contexts.

## Server startup (done 2026-11-26: 33-35 s -> 7.3-8.5 s to listening)

The weight upload took ~11.5 s for 16.67 GiB (now ~5 s cold, see the
streaming loader below), and cuTile JITs
kernels on first use (the first request pays for it, and graph capture).
- Measure first: break startup into file reads, format conversion, H2D copy,
  JIT, graph capture and the first request.
- Ideas: a pre-converted device-format weight file (no conversion at load)
  read with large pinned staging buffers or O_DIRECT across several streams,
  or GPUDirect Storage; a persistent disk cache of compiled cuTile kernels;
  warm up / capture graphs in the background, after the server is listening.
- A floor to keep in mind: 16.7 GiB from a ~7 GB/s NVMe drive is ~2.5 s
  cold, so 1-2 s needs the file in the page cache (PCIe 5 H2D is much faster)
  or smaller weights to read.

Findings so far (2026-11-26, `startup` workspace `../grout-startup`):
- Disk is slower than assumed: O_DIRECT reads of the checkpoint top out at
  ~3.5 GB/s (1, 4 or 8 readers alike; 990 EVO Plus on btrfs with
  `compress=zstd:1`, so decompression may be the cap). Cold floor for
  16.7 GiB is ~5 s. Store any device-format file uncompressed (`chattr +m`
  on its directory before writing) and re-measure.
- Page cache can't be relied on: 31 GB RAM, the 18.2 GB checkpoint was 4.7 GB
  resident, ~10 GB available. 1-2 s needs a host that keeps the file
  resident, or a smaller file. Report cold and warm numbers separately.
- `weights::load` is fully serial: per tensor it faults in the mmap,
  converts on the host (bf16 -> f32 -> Q8_0 for q/k/v/o and the
  unembedding), copies into a fresh pageable `Vec`, and does a synchronous
  H2D. Nothing overlaps.
- JIT: the cuTile disk cache is content-addressed on the *bytecode*
  (`jit_cache::l2_key`), so a hit still runs the frontend (stage 1). Stage 1
  also builds the launch-check validator, so a pre-frontend cache in cuTile
  would have to persist that too. Alternatives: run stage 1 for all kernels
  in parallel (24 cores; `compile_from_context` is public but needs each
  kernel's exact generics/spec args), or listen first and warm up in the
  background.
- Instrumented: `weights::load` prints convert / h2d / other time, and
  `GROUT_LOAD_PREFAULT=1` reads the whole mmap first and times that alone.

Measured breakdown (grout-server --mtp, process start to listening; JIT
disk cache warm):

| phase | partly cached (7.9 of 18.2 GB) | cold (after drop_caches) |
| --- | --- | --- |
| tokenizer, CUDA init | 1.0 s | 1.0 s |
| weights: host conversion | 9.5 s | 9.0 s |
| weights: H2D (sync, pageable) | 1.85 s | 1.7 s |
| weights: other | 0.5 s | 0.5 s |
| KV alloc + DSpark | 1.5 s | 1.4 s |
| warmup: JIT stage 1 (118 disk hits) | 15.8 s | 14.8 s |
| warmup: runs, graphs, tileiras/load | 5.3 s | 4.9 s |
| total | 35.4 s | 33.4 s |

- Conversion is CPU-bound: 9.5 s even after prefaulting the whole file
  (prefault alone 6.0 s). Disk reads are fully hidden today, even cold
  (18.2 GB in 11.3 s = 1.6 GB/s, under the 3.5 GB/s cap); they become the
  floor once conversion moves offline.
- Slowest stage 1 compiles: six `attention_split_grouped` variants at
  ~0.6 s each, then `attention_prefill` (0.5 s) and `moe_pack_fp4` (0.3 s).

Streaming loader (2026-11-26, `startup` workspace; no new file format):
- `weights::load` now plans every large tensor as a job (file range ->
  device address) and `inkling/upload.rs` streams them in file order: one
  reader thread per pinned staging buffer (4 x 64 MiB) preads chunks while
  the main thread issues async H2D copies in order on the load stream.
  Pages already in the page cache (`mincore`) are read buffered in parallel
  2 MiB pieces; the rest goes O_DIRECT as one large pread per run
  (~4 GB/s, vs ~3 GB/s as parallel 2 MiB requests and ~2 GB/s buffered).
- Experts (NVFP4 / MXFP8) are copied straight into their tensors. Dense bf16
  weights land in a device scratch buffer (largest tensor, 0.93 GB, freed
  after the load) and cuTile kernels convert them: `load_bf16_to_f16`
  (embedding) and `load_bf16_to_q8` (unembedding, q/k/v/o, written at row
  offsets of the fused q-side and k/v-side weights, so nothing is
  concatenated). Both take flat views, so they JIT once each (~0.1 s,
  hidden behind the reads). Small tensors (< 4 MiB: norms, convs, router,
  message gates, queries) stay on the host path, prefetched in parallel.
- Env: `GROUT_LOAD_LEGACY=1` (old host path), `GROUT_LOAD_DIRECT=0|1`
  (all buffered | all O_DIRECT; default hybrid), `GROUT_LOAD_BUFFERS`,
  `GROUT_LOAD_CHUNK_MB`, `GROUT_LOAD_PIECE_KB`. Note the hybrid default never
  adds the checkpoint to the page cache; on a host with RAM to keep it
  resident, use `GROUT_LOAD_DIRECT=0` so the next start is warm.
- Correctness: `examples/inkling_load_check.rs` loads both ways and compares
  a hash of every device tensor: 809 tensors / 16.67 GiB identical.
  `tests/inkling_kernels.rs::load_conversions_match_host_bit_for_bit` checks
  bf16->f16 on all 65536 bit patterns and Q8_0 on 40 binades incl. ties
  (a tie-rounding mutation fails it). Greedy `grout` output (160 tokens,
  plain and `--mtp`) is identical new vs legacy.
- Results (A/B interleaved, 4-7 GB of the 18.2 GB file resident):

  | | legacy | streaming |
  | --- | --- | --- |
  | `weights::load`, partly cached | 12.0-12.9 s | 4.9-5.3 s |
  | all O_DIRECT (= cold) | - | 4.8-4.9 s |
  | warm (page cache -> GPU rate) | - | ~1.45 s est. |

  Cold is at the disk floor (18.8 GB read, 0.93 GB more than uploaded since
  bf16 is read for Q8_0, at ~4 GB/s); the planning before the stream is
  ~0.25 s. The page cache here can't hold the file, so warm is measured with
  `inkling_load_check --warm-bench mtp.safetensors 29` (17.2 GiB of a
  resident file through the same pipeline): 1.42 s = 13 GB/s, flat across
  buffer / chunk / piece / thread settings, so likely memory bandwidth
  (page cache -> pinned -> DMA crosses DRAM three times). Going lower would
  need DMA straight from the page cache (`cuMemHostRegister` on mmap
  windows) or a smaller file.
- Not done: `load_mtp` (0.6 GB, ~0.45 s) still uses the host path.

Plan:
1. (done) Breakdown, partly cached and cold.
2. (done without a new format, see above) Streaming loader. A device-format
   file would now only save the 0.93 GB of extra bf16 reads (~0.25 s cold).
3. (done, `src/jit_prewarm.rs`) JIT: parallel precompile from a manifest.

Combined (merge `vymyzssw`, grout-server --mtp, interleaved with the
pre-change build, JIT disk cache warm, 4-5 GB of the checkpoint resident):

| | baseline | merged, 12-thread pool | merged, 8-thread pool |
| --- | --- | --- | --- |
| `weights::load` | 11.2-12.0 s | 5.8-6.4 s | 5.3-5.4 s |
| warmup | 19.4 s | 0.5 s | 0.5 s |
| process start to listening | 33.0-33.8 s | 8.0-8.5 s | 7.3 s |

- Greedy output identical (two 96-token prompts at T=0, through the API).
- The 12-thread pool slows the streaming load by ~0.5-1 s; 8 threads (the
  P-core count) is better here, n=2. The pool always finished first (it
  never made the warmup wait).
- After any edit to a kernel module, that module's manifest entries are
  stale: the first start compiles them serially (15.7 s warmup here) and
  re-records them.
- Left: ~1 s before the load (tokenizer x2, CUDA init), ~0.5 s DSpark
  (`load_mtp` still on the host path), 0.5 s warmup runs.

JIT results (2026-11-26, `jit` workspace `../grout-jit`):
- Yes, cuTile 0.5 compiles different kernels in parallel: the frontend has
  no global lock (pure-Rust IR, no MLIR context), the in-memory cache is a
  `DashMap` of single-flight slots, and the module ASTs are built per call
  on the calling thread. Standalone, all 118 kernels from the disk cache
  (`examples/jit_prewarm_bench.rs`): 1 thread 19.4 s, 2 9.9 s, 4 5.2 s,
  8 3.2 s, 12 3.0 s, 24 2.8 s (i9-12900K: 8 P-cores; per-kernel stage 1
  inflates from ~0.12 s to ~0.4 s past 8 threads). The serial 19.4 s is
  more than the 15 s stage 1 sum: ~37 ms per kernel goes to re-parsing the
  module ASTs (`CUDATileModules::from_kernel`), outside the timed stages.
- How: `jit_prewarm::record()` lists cuTile's L1 keys after warmup
  (`retain_kernels` with an always-true predicate; all key fields are pub
  except the source hash, which comes from each module's `_SOURCE_HASH`)
  and writes `~/.cache/grout/jit_manifest.json`, merged with the previous
  manifest's still-valid entries. `jit_prewarm::start()` (first thing in
  `worker::load`) compiles it with the public `compile_from_context` on a
  niced pool (`GROUT_JIT_PREWARM_THREADS`, default half the CPUs), while
  the weights load. Same inputs give the same `TileFunctionKey`, so the
  launch is an L1 hit: in the logs, all 118 key hashes and launch-check
  counts (`checks_hoisted` etc.) match a natural warmup, the warmup does
  `jit +0`, and the validator is the one the compile produced, so launch
  checks are still enforced. An entry whose module source changed is
  skipped. Greedy output is byte-identical. `GROUT_JIT_PREWARM=0` turns it
  off.
- grout-server --mtp, interleaved runs, JIT disk cache warm: warmup 19.6-20.7 s
  -> 0.5 s; process start to listening 34.2-35.4 s -> 14.9-16.4 s. The pool
  (4.0-4.4 s on 12 threads) is fully hidden behind the weight load, but
  slows that load by ~1 s (12.0-13.0 s -> 12.9-13.8 s; 4 threads: ~0.7 s;
  niceness barely helps, so it is probably contention for memory bandwidth, not CPU).
  Cold (empty cubin cache): warmup 58.8 s -> 0.5 s, listening 73.5 s -> 17.2 s
  (tileiras also runs on the pool, 8.9 s).
- Remaining JIT cost: ~3 s of wall time on 12 threads. It reaches the
  critical path only once the weight load is faster than that. It could be cut further by
  (a) dropping the ~48 same-generics variants (upper bound: some differ in
  tensor spec bits, not only in scalar hints; ~4.7 s of serial stage 1),
  (b) caching the parsed module ASTs across compiles (needs cuTile:
  `from_kernel` re-parses the dependency modules on every compile), or (c) a
  stage 1 cache in cuTile keyed on the `TileFunctionKey` that stores
  bytecode plus a serialized validator (not prototyped; not needed while
  the weights take more than 3 s).
- Listening first and warming up in the background would also work now
  (the warmup itself is 0.5 s), but it doesn't make the first fast response
  arrive any sooner.

## Numerics study against the fp32 reference (done 2026-11-26)

Gold reference: transformers fp32 via `scripts/inkling_reference.py`
(`--dtype float32`; run under `systemd-run --user --scope -p MemoryMax=24G`,
see the inkling-validation notes; stock loading OOMs the machine).
- Known: decode logits rel err mean 1.6e-2 (short) / 5.0e-2 (long), and the
  long-prompt run fails the test's 0.03 decode-mean gate.
- Metrics: per-token KL divergence and top-1 agreement over a corpus
  (teacher-forced), like llama.cpp's KLD runs, so the numbers compare to
  UD-Q4_K_XL / UD-Q8_K_XL.
- Coverage: short and long contexts, past 1024 (window, ring wrap) and 8192
  (log-scaled queries), 32K+; prefill at several chunk sizes, decode, MTP
  verify, session resume.
- Attribution: which approximation costs what (two-term FP4 / MXFP8
  activations in prefill MoE, Q8_0 dense weights, f16 for the rest, f16 KV).

Results (2026-11-26; full tables in `src/inkling/NUMERICS.md`). Harness: `scripts/inkling_kld_reference.py` (fp32
top-256 reference; `--emulate`, `--kv` round the reference like grout would)
and `examples/inkling_kld.rs` (scores grout's prefill / decode / verify).
KL(fp32 || x), 4K wikitext unless noted:
- grout: 1.4-1.55e-3, top-1 ~98.2%, about the same for prefill at chunks
  256-4096, decode, verify, and verify with partial commits (rollback is clean).
- Isolated: Q8_0 q/k/v/o 1.40e-3 (all of it); Q8_0 head 1e-5; f16 for the
  rest 4e-7; grout's kernels (incl. FP4 prefill activations) add ~1-3e-4.
  transformers bf16 is 1.9e-3.
- 16K: KL rises past 8192 (wikitext 3.2e-3) and the code corpus has outliers
  (pos 13657: KL ~7), but Q8_0 emulation and transformers bf16 show the same,
  so they are sensitive positions, not grout bugs. The long-prompt rel-err
  gate failure is that sensitivity, not a correctness bug.
- The fp32 reference OOMs past ~20K tokens (KV growth); deeper checks have to
  be grout against grout.
