# Inkling-2-Mini: open work, performance notes, history

One file for the Inkling work (replaces `TGIVING_TODO.md` and
`src/inkling/PERF_TODO.md`, merged 2026-11-29). Open items first; measurements
and the plan behind them in the performance notes; finished projects under
History.

## Open work

Speed (details in the plan table under "Decode and verify breakdown"):
- Depth-independent decode / verify costs (2026-11-30, section of that name
  below): expert guess + L2 prefetch, routed down-weight prefetch, two-row
  NVFP4 GEMVs, two-launch SIMT message gates, down weights before the PDL
  wait. tg128 230 -> 266 t/s (d4096 219 -> 252, d32768 198 -> 225), verify
  rounds -2.5 to -5% (plain step in the spec loop -13%). Left: post_attn (~5 us a visit), router into
  post_attn, verify's dedup MoE and draft.
- DSpark draft fixed cost (2026-11-30 round 3, section "DSpark draft fixed
  cost and decode glue"): cuda-oxide Markov / norm kernels, an L2
  `evict_last` Markov head, Q8_0 draft layers: rounds -0.30 to -0.49 ms
  (r2 -6 to -8%, r8 -2 to -3%) at 2.6K-131K, same acceptance. Left: the
  base-logits pass (unembedding at bandwidth), Markov logits 2x their
  isolated time in the graph; router-into-post_attn fusion measured no gain.
- Whole-SIMT decode GEMVs (`GROUT_INKLING_SIMT_GEMV`, 2026-11-29, see
  "Whole-SIMT decode GEMVs" below): +7-12% decode, KL unchanged. On by
  default since build.rs builds and embeds the cuda-oxide PTX
  (`oxide-kernels/`, README "cuda-oxide kernels"); `=0` turns it off. Left: NVFP4 experts
  still ~1.3 TB/s (fixed ~3 us per launch: wait -> expert ids -> weights),
  `q_side` under the k/v graph branches ~1.25 TB/s combined. Plan items 2-3.
- Basalt-style glue fusion as whole cuda-oxide kernels (`GROUT_INKLING_FUSE`,
  2026-11-29, below): +11-14% decode; `all` (mix, post, finish, prep) is the
  default whenever the PTX is embedded (2026-11-29: fusion + SIMT GEMVs
  together tg128 175 -> 231 t/s, d4096 167 -> 217). Next: fold `prepare` into the attention split (Basalt's
  `attn_fused_kernel`), find why the grid-barrier message gate loses, and
  fuse `moe_finish` into the next visit's `mix_norm`.
- More graph branches: the three global-visit input norms (8 visits).
- Verify-round MoE (2026-11-30 round 3, "Verify-round MoE: streaming
  tensor-core dedup kernels" below): `moe_*_nvfp4_dedup_mma2` for 2-16 rows
  at ~1.4-1.6 TB/s (was 1.0-1.5); round cost -0.1 to -0.7 ms at 2-5 rows,
  -1.0 to -1.3 at 6-8, -2.4 to -2.8 at 16. Left: MXFP8 at 16 rows.
- Verify (done 2026-11-29, `GROUT_INKLING_SIMT_VERIFY`, see "Speculative
  verify cost" under History): a 2-row round 9.8 -> 6.3 ms, 8 rows 12.3 ->
  10.7, 16 rows 18.0 -> 14.6 at 2.6K. Left: NVFP4 MoE at 8-16 rows, the
  draft's cuBLAS layers and base-logits unembedding (~0.65 ms).
- Prefill dense GEMMs (2026-11-29, "Prefill dense GEMMs" below): cuBLAS is
  already at the f32-accumulate tensor peak and the dequant pass is 0.7%, so
  a fused W8A16 kernel has nothing to win (cuTile's ran 0.66x). f16
  accumulation (merged q/k/v launch) is +2-4% prefill but +5-15% mean KL, so
  it was not integrated; the kernels live in `inkling_dense_bench` only.
- Prefill at depth (2026-11-30, "Long-context prefill: split-K far
  attention" below): split-K far attention, 1.1-2.5x per append at 65-250K
  (most for short appends). f16-accumulate far attention is ~+13-19%
  at 131-245K (lossy, under the 20% bar). Short appends are GPU-bound, not
  host-launch-bound (round 2, "Short prefill chunks" below): 16-128-token
  chunks at depth now run the decode / verify attention kernels.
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
  context K/V per prompt token). Draft confidences now pick the window
  after drafting (2026-11-30 round 2, "Speculative round cost and yield"
  below); left there: the first Markov step's DRAM read of the (now int8,
  51 MB) head and the base logits' 490 MB unembedding pass, a verify NVFP4 MoE
  near 1.3 TB/s (the tensor-core dedup attempt lost), the two-tile
  attention kernel at one CTA per SM, and the round's host gap (device-side
  acceptance + commit would let round N+1's commit and draft be enqueued
  behind verify N).

Features and capacity:
- The >500K-token session (int8 KV should fit to ~600K). Plan and commands
  under History, "KV cache space". MTP turns itself off there (see "MTP on
  by default" under History).
- MTP at long context: default-on MTP reaches ~250K (~320K with
  `--prefill-chunk 2048`) on a 32 GB card next to ~3.9 GB of desktop use
  (History, "MTP memory: chunked fold, measured reserve"; was ~210K / ~285K
  at that desktop use with the old 1.5 GiB reserve). Past that, what limits
  it is the target: its int8 global KV (16.5 KiB/token) and the prefill
  activations (~1.5 GiB from chunk 4096 -> 2048, for ~4% prefill t/s).
  Picking a smaller chunk automatically when only the activations stand in
  the way needs the MTP fit decided before the target allocates them (an
  estimate of the target's footprint ahead of `load_with_kv`); not done.
  Int8 for the global draft layer would add ~25K.
- Device-side top-p / min-p (those requests still decode on the host path,
  ~21% slower, without speculation). Dropped for now (2026-11-30): the
  user's pi sends plain temperature 1.
- Batched decode across sessions (agentic plan item 6), shared-prefix
  snapshots, free retries (snapshot at `len - 1`; since the ring backups
  of 2026-11-30 a retry resumes at the previous turn's snapshot and
  re-prefills only the last turn, see "Engine and server for agent loops").
- Agent-loop replay benchmark: `scripts/agent_replay.sh` (History,
  "Engine and server for agent loops"). Decode is ~72% of an agent
  session's wall at T=1 and kernel-bound; TTFT ~26%, almost all GPU prefill.
- Forced tokens / jump-forward and stop strings (agentic plan item 5).
- Long-context decode (2026-11-30, History "Long-context decode / verify
  attention"): the int8 global attention is a cuda-oxide kernel at ~1.6
  TB/s (plain 170 t/s at 131K, 134 at 280K). Left: the DSpark draft's f16
  global layer (~0.4-0.8 ms per drafted round at 131-280K; an int8 draft
  cache or a faster draft-mode kernel), 8-16-row verify reads the KV once
  per 16-row tile (L2 absorbs most of it), and the block-sparse toggle's
  accuracy (KL 9-20x the dense run at 128K).
- Startup leftovers: `load_mtp` (0.6 GB) still on the host path (~0.45 s),
  ~1 s of tokenizer + CUDA init before the load.
- Image input (`--image`, History "Image input"): http(s) image URLs
  (data URLs only today); the Hugging Face `{"type": "image", "image": url}`
  part form; a faster encoder (unfused
  f32 glue between cuBLAS GEMMs); the golden test prints the per-stage
  errors but asserts only the pooler gates; no engine-level regression test
  for a changed image without a snapshot (needs the full model).

Bugs and test hygiene:
- `--mtp` decoding is not bit-reproducible run to run by default:
  `draft_policy` picks each round's window from measured round times, so
  verify row counts (and the rounding of committed tokens' KV / conv state)
  vary, and output can differ at near-ties (seen in
  `tests/inkling_prefix_cache.rs`: 1 of 4 runs). `--deterministic` /
  `GROUT_INKLING_DETERMINISTIC=1` fixes that (History, "Deterministic
  mode"); so does a fixed `GROUT_INKLING_SPEC_K`. Plain decode and prefill
  are bit-identical. Kernels themselves are deterministic.
- `FIXED_MS` (`draft_policy.rs`) is an RTX 5090 measurement of the current
  kernels: re-bake it (`inkling_verify_bench <model> 2600,16000,58000,140000
  30 1,2,3,4,5,6,7,8,16`) when verify / decode costs move. Stale shape costs
  speed in deterministic mode only, never correctness.
- Model-loading tests need `-- --ignored --test-threads 1`.
- `speculative_sampling_reproduces_plain_sampling` (`tests/inkling_mtp.rs`)
  runs with f16 KV: with int8, verify and plain decode break near-ties
  differently (10/18 vs 12/18 identical runs). It no longer counts
  identical runs (History, "Deterministic mode").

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
| 2 | MoE GEMV tiling: 288 / 144 CTAs per visit at 0.9-1.0 TB/s | c | 1.6 -> ~1.1 ms: ~0.5 ms (+8%) | done as whole-SIMT kernels (with 3: +7-12% decode, env switch) |
| 3 | `gemv_q8` tiling: q_side runs 103 CTAs (< 1 wave), k/v 2.5 MB launches at 0.66 TB/s | c/a | ~0.3 ms | done as whole-SIMT kernels (k+v already concurrent via graph branches) |
| 4 | `depth_attn` rewrite (latency-bound single CTA chain); then fuse the norm (mix_norm) where no message gate follows (~49 launches) | a | tried: PDL split 0, mix_norm -0.3 ms; needs fewer reductions after the wait | medium |
| 4b | Concurrent graph branches (k/v chains, message attention + gates) | a | measured 0.46 ms, +8% (done) | done |
| 5 | PDL for the verify graph (`gemm_q8_rows`, dedup MoE, `conv_history`, argmax) | a | measured +1.8% spec (done, argmax left out) | done |
| 6 | Verify: `msg_gate_apply_rows` over all rows per CTA; fold `conv_history` into `kv_conv_cache` / `hidden_conv`; MXFP8 dedup | b/a | ~1.2 ms per round | small-medium |
| 7 | Verify `gemm_q8_rows` 0.79 -> 1.4 TB/s | c | ~1 ms per round | medium |
| 8 | Router: replace cuBLAS with a cuTile GEMV that PDLs; fuse with `route_topk` (last-CTA-done) | a | ~0.1-0.15 ms | small |
| 9 | Basalt-style glue: `prepare` (k/v conv + q_post + rel), `post_attn` (o conv + MLP mix + norm), `moe_finish` (combine + conv) | a | measured 0.84 ms, +13-15% with mix_norm (done as cuda-oxide kernels, `GROUT_INKLING_FUSE=all`, default with the embedded PTX) | done |

Items 2-4 are where the remaining gap to Basalt (~3.8 ms/step) mostly is:
glue ~2.8 ms -> ~1 ms needs fewer, faster kernels under PDL, and streaming
3.95 -> ~2.7 ms needs better tiles. Fusion for its own sake (b) is small at
t = 1.

### Basalt-style fusion as whole cuda-oxide kernels (2026-11-29, `GROUT_INKLING_FUSE`)

Audit of Basalt's decode visit (`src/models/inkling2/kernels/{glue.cu,prep.cuh,
attn.cu,experts.cu}`, `session.cpp` `run_layer`) against grout:

| Basalt kernel | grout kernels it replaces | tried in tile before | why tile could not match it |
|---|---|---|---|
| `mix_norm` (depth attention over the blocks + RMS norm + q8_1 rounding; 768-thread CTA per row, blocks and weights loaded before the PDL wait; an extra CTA prefetches the visit's KV into L2) | `depth_attn(_rows)` + 1 or 3 `rms_norm_f16out` | `depth_attn_rows` pre-wait split: 0; tile mix_norm: -4.4% | the norm needs the whole mixed row: one tile CTA walks 9 chunks serially, and chunk CTAs each recompute the row; no CTA-wide shared-memory reduction / broadcast in cuTile 0.5 |
| `ctrl_down` / `ctrl_up` / `ctrl_blend` (loop controllers, 3 streams per launch) | per gate `msg_gate_down_rows` + `msg_gate_apply_rows` + `rms_norm_f16out` (12 launches a loop visit, 3 branches) | one-pass down (done), graph branches (done) | blend + norm needs the row again (same as above); Basalt batches the 3 streams per launch |
| one fused q/k/v MMVQ launch | 3 `gemv_q8` (branched) | - | GEMV agent's area |
| `prepare` (k/v conv + clip/norm + cache write + q post + relative states, one CTA per row x KV head, 4 warps), or folded into `attn_fused_kernel` (cluster of 8 split CTAs) | `q_post` + `rel_table` + 2 `kv_conv_cache` | not tried | needs per-warp roles in one CTA (keys, values, queries); tile has one program for the whole CTA |
| attention split + combine | `attention_split_grouped` + `attention_merge_grouped` | PDL on the split: -5-22% | - (not attempted here) |
| `post_attn` (o conv + residual + MLP depth attention + norm into the experts' rows) | `hidden_conv` + boundary `copy_slot` + `depth_attn` + `rms_norm_f16out` | not tried | as `mix_norm`, plus the conv output must stay in registers for the mix |
| `router_logits` + `router_select_plan` (top-k + expert plan) | cuBLAS GEMV (no PDL) + `route_topk` | one-step rank top-k (done) | - |
| experts, with `moe_finish` (combine + conv + residual) run by the down kernel's last-ticket CTAs | `moe_combine` + `hidden_conv` | not tried | folding into the down kernel is the GEMV agent's; standalone it is elementwise and fine in tile, the win is one launch |

Built (`simt/grout_simtk`, now `oxide-kernels/`, launched from `src/inkling/simt.rs` with PDL on the
engine's stream, captured in the decode graph; `GROUT_INKLING_FUSE=` a comma list):

- `mix`: `mix_norm_k`, one 768-thread CTA per (row, query), 3 channels a thread
  in registers; blocks, query and norm weights before `griddepcontrol.wait`,
  the partial state after; the 18 sums in one pass of warp shuffles + one
  shared-memory step, softmax on one warp, then the norm (a second block sum).
  Also replaces every short-chunk `depth_attn` (message attention, loop-visit
  inputs) without the norm.
- `post`: `post_attn_k`, the conv rows of the o_proj output after the wait (the
  ring rows and the residual before), the boundary block copy done in-kernel (no
  memcpy node), the MLP mix of the conv output still in registers, the norm.
- `finish`: `moe_finish_k`, (T, 9) x 256: combine + conv + residual, the combined
  row also stored to `SLOT_TMP` for the verify conv history.
- `prep`: `prepare_k`, (T, 8 KV heads) x 544 threads: warp 0 keys, warp 1
  values (static / dynamic conv, clip / RMS, f16 or exact int8 rounding, conv
  state), warps 2-4 the three query heads, warps 5-16 their 1024-entry relative
  bias rows (16 x 1024 f16 profile bank preloaded as packed pairs before the
  wait). Runs after the k/v GEMV branches join.
- `gate`: `msg_gate_k`, one launch per message gate: 64 CTAs per row, rank r of
  the down projection, grid barrier, 36 channels of up + blend, grid barrier,
  their norm (all weights in registers before the wait). Correct, but **10%
  slower** (nsys: 23 us a call vs ~13 us for the three kernels; GEMVs on the
  other branches also slowed 12.6 -> 14.7 us). Likely the three concurrent
  gates' 192 spinning CTAs and the barrier latency; not in `all`. Grid order
  is (64, T) so a row's CTAs are co-resident; limited to T <= 2.
- `route`: `router_k`, router GEMV (warp per expert, weights in registers before
  the wait) + last-CTA top-8 on one warp, replacing cuBLAS + `route_topk`:
  neutral (190.5 vs 190.6 tok/s); not in `all`.

`all` = `mix,post,finish,prep`. Per visit: 21 -> 14 launches (sliding, no
messages); decode graph 1285 -> 990 kernels.

Numerics: `tests/inkling_simt.rs` `fused::*` compare each kernel with its
tile chain on synthetic data (f32 outputs to 1-2e-6 of the row scale; f16 GEMM
inputs and caches to 1 f16 ulp; int8 KV codes within 1 at <= 0.1% of entries;
conv states bit-equal). Not bit-identical: different sum orders, `ex2.approx`,
`rsqrt.approx`, f32 FMA for the relative bias instead of the split f16 mma.
Greedy text diverges from the tile path ~100-130 tokens in (as with any
rounding change). KL against fp32 (wikitext 4K, int8 KV): decode 1.468e-3 /
98.27% -> 1.454e-3 / 98.34%, verify 1.536e-3 / 97.92% -> 1.518e-3 / 98.02%.
`inkling_kernels`, `inkling_mtp`, `inkling_sessions`, `inkling_simt` pass with
`GROUT_INKLING_FUSE=all` and without.

A/B (`inkling_bench -p 0 -n 128 -d 0,4096,32768 -r 3`, interleaved in one GPU
hold, 2 rounds each; the GPU is shared, so rounds drift ~3-5%):

| run | variant | tg128 | @ d4096 | @ d32768 |
|---|---|--:|--:|--:|
| A | off | 176.9 / 169.7 | 168.4 / 164.4 | 154.2 / 154.1 |
| A | mix,post,finish | 199.2 / 199.1 | 186.1 / 186.5 | 173.2 / 169.1 |
| A | + prep | 197.4 / 201.9 | 188.0 / 191.5 | 167.4 / 176.5 |
| B | off | 168.1 / 170.7 | 160.8 / 163.5 | 148.5 / 151.4 |
| B | mix,post,finish,prep | 190.2 / 193.4 | 186.3 / 195.0 | 173.3 / 175.0 |
| B | + gate | 175.4 / 174.8 | 168.6 / 172.9 | 155.9 / 158.9 |
| C | off | 170.2 / 164.3 | 163.9 / 157.9 | 151.8 / 146.7 |
| C | mix,post,finish,prep | 191.5 / 190.6 | 182.6 / 180.3 | 167.2 / 172.1 |
| C | + route | 191.3 / 190.5 | 181.5 / 180.1 | 167.1 / 167.7 |

`all` vs off, mean of runs B and C: tg128 168.3 -> 191.4 (+13.7%), d4096 161.5
-> 186.1 (+15.2%), d32768 149.6 -> 171.9 (+14.9%); run A alone +12-13%. nsys
at d4096 (PDL on): step span 6.06 -> 5.22 ms. Prep alone is within noise
(+0-2%): it shortens the q chain by one kernel but runs after the k/v join.

Remaining gap to Basalt (264 tok/s, ~3.8 ms): weight streaming (~3.9 ms at
~1 TB/s, the GEMV agent), the attention split + merge (~0.6 ms, Basalt fuses
prepare into it), the loop controllers (~1 ms of `msg_gate_*` + norms on 24
visits), and the router (cuBLAS, ~3.3 us + top-k 2.4 us per visit).

## Speculative round cost and yield (2026-11-30 round 2, `grout-coredecode`)

Goal: agent-session decode t/s = tokens per round / round cost. Baseline
(kxmsnqnm, `scripts/agent_replay.sh` agent-t1, T=1, to 201K): decode 246
t/s, 10053 DSpark rounds at 2.49 tokens / 10.3 ms, 83% of them at 100-200K
context, windows mostly 2-3 drafts (k1-7 84/1604/5578/1677/774/219/117),
plain steps 5.5 ms. A 4-row round at 150K (nsys, 9.76 ms): NVFP4 dedup MoE
2.69 ms, global attention 1.58 (one 16-row tile: same as a plain step),
dense Q8_0 MMA 1.26, draft attention 0.67 (f16 global layer, tile kernel
at ~0.9 TB/s), unembeddings 0.30 + 0.30 (verify + draft base logits),
draft cuBLAS 0.36, MXFP8 0.47, gates / norms / glue the rest.

What went in (each a switch, defaults on):

- **Draft-confidence windows** (`GROUT_INKLING_CONF_WINDOW`, default
  `margin`): `markov_logits_argmax` also writes per-block confidence
  partials (runner-up score, max / sum-exp of the tempered capped logits,
  `z` at the block's pick) and `markov_conf` reduces them per Markov step
  to the draft's probability `q` and its score margin over the runner-up
  (Gumbel scores at T > 0, logits when greedy). Each DSpark round drafts
  the whole block, reads the 16 floats (one extra sync: measured 0.01 ms,
  the verify graph launch is cheap), and verifies the window maximizing
  `E(k) / cost(k)`, `E` from per-bin acceptance (16 bins of
  `4 log2(1 + margin)`, decayed counts, shared by all positions; probes
  observe them too, no exploration rounds). Plain-step decisions use
  `max(per-position rate, EMA of the picks' expected rates)`.
  Data (`GROUT_MTP_CONF=trace`, k = 7 forced, agent + chat replay, 5099
  rounds): acceptance AUC 0.81 (q) / 0.83 (margin); acceptance by margin
  decile 0.26 ... 0.99. Offline simulation with the 50K round costs: best
  fixed window 281 t/s, margin windows 302 (+7.5%, incl. the extra Markov
  steps), 2D q x margin 309 before step costs, position x margin no better,
  oracle 353. `target/f2/tools/conf.py` in the workspace.
- **Int8 draft global cache** (`GROUT_INKLING_DRAFT_KV8`): the draft's
  global layer stores K / V like the target's int8 caches (`head_norm_rope`
  quantizes with `kv_conv_cache`'s exact rounding: f16 scale per 64
  channels), 2.1 instead of 4 KiB per token (MTP fits ~0.6 GB more at
  300K), and its block attention is `attn_decode_i8_mt` in draft mode.
  Round cost (`inkling_verify_bench`, ms, ABAB, pairs within 0.03):
  150K r2/r3/r4/r8 9.02/9.72/10.27/13.56 -> 8.63/9.33/9.88/13.15 (-0.39),
  250K 10.34/11.20/11.92/15.48 -> 9.68/10.55/11.26/14.83 (-0.66); 10K
  unchanged.
- **Two-tile verify attention** (`GROUT_INKLING_ATTN_MT`,
  `oxide-kernels/src/attn_mt.rs`): `attn_decode_i8` with two 16-row tiles
  per CTA (eight warps; each group of four takes the same key blocks through
  L1-allocating loads), so verify blocks of 6-10 rows (> 16 rows of the GQA
  group) stream the int8 cache once per CTA instead of once per tile; 16
  splits. r6 / r8 at 250K 14.46 / 15.53 -> 14.00 / 15.18, at 150K 11.94 /
  13.23 -> 11.82 / 13.17. 16 rows (three tiles) lost (19.52 -> 20.28: the
  256-thread CTAs at 236 registers run one per SM), so only two-tile
  blocks use it; splits 32 lost to 16. The DSpark draft's 8-row block (24
  rows) is the same shape.
- The opt-in f16 SIMT draft attention (`GROUT_INKLING_SIMT_ATTN=draft`)
  ran 16 query rows (three tiles, 8 of them padding): now 8, -0.14 / -0.19
  ms per round at 150K / 250K vs the tile kernel (it was +0.23 / +0.41).
  It also read the queries with a row stride of 24 heads while the draft's
  `q16` rows hold 40 head slots (queries, keys, values of
  `head_norm_rope`), so every row past the anchor attended with the wrong
  query: drafts stayed plausible but acceptance fell (a replay turn on
  identical text: 4.61 -> 3.53 tokens per round with the int8 path, which
  had copied the call). Fixed for both; the kernel test now uses the
  engine's `q16` layout. Output was never affected (drafts only).

End to end (`scripts/agent_replay.sh` agent-t1, T=1, to ~200K; base and
this change back to back in one GPU hold, two holds; this build without
the int8 Markov head, which adds ~1.5%):

| run | decode t/s | DSpark tok/round | ms/round | plain-step tokens |
|---|--:|--:|--:|--:|
| base 1 | 280.8 | 2.76 | 10.14 | 356 |
| new 1 | 324.9 (+15.7%) | 3.17 | 10.20 | 65 |
| base 2 | 248.8 | 2.39 | 9.54 | 1207 |
| new 2 | 288.3 (+15.9%) | 2.71 | 9.57 | 56 |

The replies differ between runs (T=1 sampling is the same function of
the seed, but verify-row rounding breaks near-ties differently), so two
base runs alone are 12% apart; turns that hit the 4096-token limit
(degenerate repeats, 3 / 4 / 0 / 1 per run) inflate both. Without them:
276.8 -> 287.7 and 247.1 -> 284.2 t/s. The round cost stays the same
while tokens per round rise ~14%, and the plain-step fallback almost
disappears.

Measured on the final build (one GPU hold, interleaved, single reps):
- `inkling_bench --spec --forced --tasks json,free,rename -n 384 --ngram
  off` (greedy, teacher-forced, the policy picking windows), t/s: base
  404.8 / 395.6 / 250.2 (rename / json / free); this change with
  `GROUT_INKLING_CONF_WINDOW=off` 418.8 / 387.8 / 249.5; default (margin
  windows) 438.5 / 426.0 / 271.8, i.e. +8.3 / +7.7 / +8.6% over base.
- Same with `GROUT_INKLING_SPEC_K=7` (acceptance only), tokens per round:
  base 4.38 / 4.43 / 2.21, int8 draft cache off 4.21 / 4.39 / 2.21, on 4.21
  / 4.44 / 2.21: the int8 draft cache costs no acceptance (rename's
  teacher text differs slightly between the two builds: 378 vs 380 tokens).
- Round cost per size (`FIXED_MS`, re-baked; ms, r1 = plain step):

| depth | r1 | r2 | r3 | r4 | r5 | r6 | r7 | r8 | r16 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 2.6K base | 3.97 | 6.01 | 6.65 | 7.47 | 8.42 | 9.30 | 9.80 | 10.27 | 13.59 |
| 2.6K new | 3.96 | 6.46 | 7.03 | 7.78 | 8.63 | 9.32 | 9.75 | 10.16 | 13.57 |
| 140K new | 5.43 | 8.31 | 9.07 | 9.72 | 10.73 | 12.26 | 12.56 | 13.19 | 17.49 |

  (base at 100K / 200K: r2 7.66 / 9.10, r4 9.40 / 10.60, r8 13.32 /
  14.50, r16 17.14 / 18.56.) Short windows cost more at shallow depth now
  (every round drafts 7 steps, ~65 us each, plus ~0.1 ms of confidence
  kernels and the sync); the int8 draft cache and two-tile attention pay
  it back at depth.

KL (verify mode, 8-row blocks, which take the two-tile kernel): wt2_4k
1.440e-3 / 1.512e-3 -> 1.440e-3 / 1.475e-3 (0-1K / 1K-4K; positions < 1K
are bit-identical, one key tile per split either way), rust 131K
(grout-vs-grout int8 ref, decode-from 126976) 3.510e-3 -> 3.534e-3, top-1
98.41 -> 98.49%: unchanged within noise. The draft changes (int8 cache,
windows) never change outputs, only acceptance.

Tests (final build, defaults): `inkling_kernels` simt_attn (4: the
two-tile kernel against the host attention for 1-16 verify rows, and in
draft mode against the tile `draft_attn_split` with the engine's `q16`
layout), `inkling_simt` 9, `inkling_simt_verify` 2 (with the tensor-core
dedup check), `inkling_mtp` 5, `inkling_sessions` 7, `inkling_rejection` 2,
`inkling_prefix_cache` 2, `draft_policy` unit tests 5 (new:
`confidence_windows_follow_the_bins`); with the int8 Markov head (since
made the default) `inkling_mtp` 5, `inkling_sessions` 7 and
`inkling_prefix_cache` 2 again. `FIXED_MS` was baked with the f16 head
(r2 / r4 ~0.1 ms higher; ratios barely move). One earlier `inkling_simt` run sat
at 100% CPU in `mix_norm_matches_tile` for 8 minutes with the GPU idle
(killed); the rerun passed in 17 s.

- **Int8 folded Markov head** (`GROUT_INKLING_MARKOV_Q8`, `rows_to_q8`):
  per-row int8 codes + f32 scale, 51 instead of 102 MB, so it stays in L2
  across a draft's 7 Markov steps (each f16 step re-reads the head from
  DRAM, ~64 us). Same build, interleaved: round cost 10K r2 / r4 6.77 /
  8.14 -> 6.63 / 8.04, 150K 8.51 / 9.77 -> 8.37 / 9.67 (r8 unchanged);
  forced k = 7 tokens per round identical (4.21 / 4.44 / 2.21); forced
  with the policy 434.9 / 428.7 / 270.5 -> 441.7 / 434.2 / 276.5 t/s
  (+1.3-2.2%). An earlier, confounded run (with the q16 stride bug below)
  had suggested an acceptance loss; it was the bug.
- **`markov_step` with 8 state lanes per CTA** (32 CTAs; was 8 CTAs of
  32 lanes, latency-bound): a 7-step draft -0.08 to -0.16 ms per round at
  10K (16 lanes ties).
- Costs found on the way: every Markov step re-reads the 102 MB f16
  folded head from DRAM (~64 us, it does not fit in L2 next to the rest),
  so drafting the whole block for a confidence window costs ~0.065 ms per
  extra step (r2 at 10K 6.16 -> 6.72 ms with the confidence kernels); the
  first `markov_conf` (a chunk loop in one CTA) cost ~60 us per step, the
  one-shot version (all 3126 partials in one 4096-wide tile) ~3 us.

Tried and dropped:
- Tensor-core dedup NVFP4 verify MoE (`oxide-kernels/src/moe_mma.rs`,
  opt-in `GROUT_INKLING_MOE_MMA=<rows>`): a warp computes 16 weight rows x
  8 tokens with `mma.sync.m16n8k16`; each e2m1 nibble times its block's
  e4m3 scale is exact in f16 (at most 8 significant bits, multiples of
  2^-18 after a 2^6 pre-scale), so only the f32 summation order differs
  (test: up within 2e-3 of the f16 outputs' peak, down within 1e-5).
  Lost at every size (10K, ms per round, SIMT / tile dedup -> MMA): r2
  6.55 -> 6.91, r3 7.17 -> 7.76, r4 7.80 -> 8.29, r6 9.61 -> 10.51, r8 10.70
  -> 12.05, r16 14.89 -> 16.37 (150K the same deltas). One 16-row tile per
  CTA of 4 (up) / 2 (down) warps; the next try should give a CTA several
  row tiles (activations in shared memory once per CTA) and more loads in
  flight, and check it with nsys before the round bench.
- A context-restricted draft vocabulary (base logits and Markov passes
  over the tokens seen so far): deep agent turns emit only 95.7% of their
  tokens from the context's ~4.2K distinct tokens (158K context), 92.6%
  over the whole replay, so it needs a measured frequency table on top
  (the ids are not frequency ordered); the win would be ~0.3 ms a round.
- A host sync between draft and verify costs ~0.01 ms (r2-r8 at 10K /
  100K within 0.02 ms), so picking the window after drafting is free.

## DSpark draft fixed cost and decode glue (2026-11-30 round 3, `grout-glue`, agent K)

Goal: the per-round cost of the DSpark draft head and the remaining
per-visit decode / verify glue. Profiles (nsys, verify bench r2 at 2.6K,
base ltopkylt): the draft phase (commit + draft, before the verify graph)
was 1.29 ms of a 6.4 ms r2 round: base logits (`gemm_q8_rows`, 490 MB
unembedding, 300 us, at bandwidth), 3 draft layers of cuBLAS f16 (~345
us, 1.45 TB/s), 7 Markov steps at ~52 us each (`markov_logits_argmax`,
not bandwidth-bound: 51 MB in 52 us) plus `argmax_final` 3.1 + `markov_conf`
3.0 + `markov_step` 2.4 us each, 14 tile norms (`add_rms_norm`,
`mix_rmsnorm`: one CTA per row looping over 256-channel chunks) at ~9-10
us each, draft attention ~65 us.

What went in (each a switch, defaults on with the cuda-oxide PTX):

- **cuda-oxide draft kernels** (`GROUT_INKLING_SIMT_DRAFT`, `markov`,
  `norm`; `oxide-kernels/src/draft.rs`, host `src/inkling/simt_draft.rs`):
  `markov_logits_k` does a Markov step's logits over the int8 head, the
  argmax and the confidence in one launch (per-CTA argmax / runner-up /
  online-softmax partials, the last CTA reduces them; lane groups of 16
  per row, one lane per row for the epilogue; one wave of 3 CTAs an SM
  grid-striding over 256-row chunks), `markov_step_k` the recurrent step
  (weights before the PDL wait), `draft_add_norm_k` / `draft_mix_norm_k`
  whole-row norms (768 threads, ~1.5 us instead of ~9.5). Tests:
  `tests/inkling_simt_draft.rs` against the tile kernels (same draft ids for
  greedy, Gumbel T = 0.7 and forced steps; norms within 4e-3 f16).
  Isolated at full vocab the logits pass is 16.6 us vs 59.9 for the tile
  kernel (+ 6.4 us of argmax / conf launches); in the graph ~38 us a step
  (the head comes from DRAM after the base-logits pass evicts it).
- **Int8 Markov head with an L2 `evict_last` policy**
  (`GROUT_INKLING_MARKOV_L2`, default `last`; `createpolicy` +
  `ld.global.nc.L2::cache_hint`): steps 2-7 read it from L2. -0.1 ms a
  round at 2.6K / 65K / 131K, no cost at r8 (it does pin 51 MB of the 96 MB
  L2 through the verify graph; measured neutral there).
- **Q8_0 draft block projections** (`GROUT_INKLING_DRAFT_Q8`): q/k/v, o,
  gate/up, down rounded to Q8_0 on the device at load
  (`q8_from_f16_k`, bit-identical to `weights::quantize_q8_0`, tested) and
  run on the verify Q8_0 MMA kernels (`dense(.., verify = true)`); the f16
  copies are dropped (draft 0.59 -> 0.38 GiB; `mtp_device_bytes` counts it).
  -0.14 ms a round. Acceptance unchanged: `inkling_bench --spec --forced
  --ngram off` with `GROUT_INKLING_SPEC_K=7`, tokens/round rename / json /
  free 4.21 / 4.44 / 2.21 with and without (the round-1 Q8_0 experiment
  that lost acceptance, 3.19 -> 2.95, used its own SIMT MMA GEMM; this one
  reuses the verify path's kernels and Q8_0 rounding).
- **Conv-state copy from registers** in `post_attn_k` / `moe_finish_k`: the
  decode step's `new[i] = old[i + 1]` re-loaded `old` after the stores
  (aliasing); the values are already in registers. Bit-identical; post_attn
  alone 5.86 -> 5.31 us (nsys, no PDL, `examples/inkling_glue_bench`), no
  measurable tg change.

Round cost (`inkling_verify_bench`, CHUNK=2048, ms, medians of 20, base /
this change interleaved, 2 runs each, run-to-run within ~0.05 except one
noisy pair):

| depth | r1 | r2 | r4 | r8 |
|---|--:|--:|--:|--:|
| 2.6K base | 3.95 | 6.34 | 7.69 | 10.16 |
| 2.6K new | 3.91 | 5.85 (-7.7%) | 7.27 (-5.5%) | 9.85 (-3.1%) |
| 65K base | 4.60 | 7.19 | 8.69 | 11.64 |
| 65K new | 4.57 | 6.73 (-6.4%) | 8.29 (-4.6%) | 11.34 (-2.6%) |
| 131K base | 5.29 | 7.95 | 9.51 | 12.89 |
| 131K new | 5.26 | 7.49 (-5.8%) | 9.11 (-4.2%) | 12.59 (-2.3%) |

Final build vs base, one GPU hold, interleaved (A B B A):
- Plain decode (`inkling_bench -p 0 -n 128 -r 3`): d0 256.9 / 255.6 ->
  255.6 / 255.4, d32768 228.6 / 227.3 -> 229.1 / 227.9, d131072 186.8 /
  182.9 -> 187.0 / 187.7 t/s: unchanged (the draft is not in plain decode;
  the conv-copy fix is below the noise). This hold ran ~4% slower than the
  earlier ones (base 266-269 at d0 there).
- Speculative, the policy picking windows (`inkling_bench --spec --forced
  --tasks json,free,rename -n 384 --ngram off`, t/s): rename 428.6 / 427.3
  -> 454.1 / 444.1 (+4.8%), json 404.4 / 410.3 -> 462.5 / 447.7 (+11.7%),
  free 260.3 / 251.2 -> 296.8 / 284.3 (+13.6%); tokens/round about equal
  (3.85-3.97 vs 3.93; the cheaper rounds also shift the policy's windows).
- Outputs: bit-identical by construction (drafts only change which tokens
  are proposed; the conv copy moves the same values); `inkling_mtp` (greedy
  and sampled speculation match plain decoding), `inkling_sessions`,
  `inkling_prefix_cache` pass. No KL run (no target numerics changed).
- Round costs from the final build at 2.6K / 16K / 58K / 140K, sizes 1-8
  and 16 (`inkling_verify_bench` CHUNK=2048, 30 reps; the slow hold above,
  so absolute values ~3% high): 4.10 6.09 6.85 7.74 8.63 9.34 9.86 10.33
  14.14 / 4.30 6.48 7.08 7.96 8.81 10.12 10.67 11.17 15.75 / 4.71 7.06 7.87
  8.39 9.16 10.87 11.25 12.17 17.10 / 5.61 8.28 9.16 9.85 10.73 12.52 12.72
  13.40 19.07. `FIXED_MS` not re-baked here (merged on top of another
  re-bake; re-bake after the merge).

Tests (final build): `inkling_simt_draft` 4 (new), `inkling_simt` 9,
`inkling_kernels` 19, `inkling_simt_gemv` 2, `inkling_simt_verify` 2,
`inkling_mtp` 5, `inkling_sessions` 8, `inkling_prefix_cache` 2,
`inkling_rejection` 2.

Tried and dropped:
- **Router folded into `post_attn_k`** (redundant row CTAs, 6 per half,
  router rows prefetched into L2, bit-identical to `post_attn_k` +
  `router2_k`, tested): tg128 268.5 / 269.0 -> 268.3 / 268.9 (no gain);
  standalone the fused kernel takes 10.9 us vs 5.3 + 4.6 for the two.
  The router's post-wait chain (weights after the norm, the counter, the
  last-CTA top-k), not the kernel boundary, is the cost. A cluster
  (DSMEM + cluster barrier instead of the counter) version: cuda-async
  refuses PDL together with cluster launch, and standalone it was no
  faster (10.9 us). Code saved in the round-3 workspace history only.
- The opt-in SIMT f16 draft attention (`GROUT_INKLING_SIMT_ATTN=i8,draft`):
  r2 / r4 / r8 within 0.01 ms of the tile kernel at 2.6K and 65K.
- A frequency-restricted draft vocabulary: merge-rank order is no
  frequency proxy (top 65K by merge rank covers 51% of tokens of a code
  corpus), and context tokens + top 65K still miss 2.2% of emitted
  tokens (`target/k3/vocab/cov.py`): each miss ends a draft, about what
  the 0.3 ms base-logits saving buys back.
- The last visit's cuBLAS router + `route_topk` (lead 3): 2.8 + 2.4 us once
  a step (0.15%), and switching changes its rounding; left.
- `markov_logits_k` with one CTA per 256 rows (1.5 waves, 142 registers,
  1 CTA an SM) was ~47 us a step; 3 CTAs an SM ~41; the grid-stride wave
  ~38 (-0.02 ms a round).

Left (largest first):
- The draft's cuBLAS-free floor is now base logits 300 us + Q8 layers
  ~190 us + Markov ~6 x 25 us; the base logits are the unembedding at
  bandwidth (only a smaller vocabulary helps, see above).
- `markov_logits_k` in the graph is still 2x its isolated time: the head
  is read from DRAM on step 1 and the CTAs share SMs with the early
  (PDL) `markov_step_k`.
- Decode glue per visit: `post_attn_k` ~5 us, `router2_k` ~4.5 us,
  `gate_apply_k` ~2.7 us: each is a single latency chain (wait -> L2 loads
  -> block reductions -> counter -> last CTA); fusing two chains does not
  shorten them. The next step would be fewer L2 round trips inside each
  (e.g. the router's top-k without the logits store/reload).

## Depth-independent decode / verify costs (2026-11-30, `grout-coredecode`)

Goal: the per-step cost every decode step and every verify round pays at any
depth. Start: tg128 231 t/s (4.32 ms step span, nsys), Basalt 264.

Breakdown first (nsys, default env, per-visit attribution of the step span
by kernel end times, `target/prof/visits.py` in the workspace): a plain
visit was ~72.5 us (mix_norm 3, q/k/v GEMVs ~13 at ~1.7 TB/s, prepare 2,
attention split + merge 6, o_proj 5.7, post_attn 4.5, router (cuBLAS) 3.3,
`route_topk` 2.2, NVFP4 up 20.5 (24 MB, 1.18 TB/s), down 11.4 (12 MB,
1.05 TB/s), moe_finish 1.2); a loop visit (24 of 48, message gates) ~92 us:
the attention-input gate chains (down 3.7 + apply 2.4 + norm 1.8 us) plus a
join and a re-fork before the projections, and gate 3 before the router.
So: the experts' "wait -> ids -> weights" latency and the gate chains were
the two big depth-independent costs.

What went in (each a switch; all default on with the cuda-oxide PTX):

- **Expert guess + L2 prefetch** (`GROUT_INKLING_GUESS=up`, Basalt's
  guess): `router2_k` runs this visit's router (= `router_k`: GEMV + top-8
  by the last CTA) and, in 16 more CTAs, the *next* visit's router on this
  visit's MLP input; its top 8 go to `guess_idx[visit]`. At the next visit,
  after the attention (`GROUT_INKLING_GUESS_AT=attn`), a third graph stream
  (`Branches::pf`, joined once at the end of the step) runs
  `expert_prefetch_k`: `cp.async.bulk.prefetch.L2` of the guessed experts'
  gate/up weights + scales (24 MB) in 32 KiB pieces. The gate/up GEMV then
  reads mostly from L2: its attributed time 20.5 -> ~9.6 us.
  Measured (tg128 d0 / d4096 / d32768): cuBLAS router 235 / 223 / 202 ->
  guess forked after q/k/v 238 / 222 / 200 (it slows the attention's KV
  reads), after attention **245 / 232 / 209**, after o_proj 242 / 229 /
  207. On the main stream instead of its own stream the prefetch kernel
  stalls the chain (its CTAs live until the bulk copies land): -4%. Also
  prefetching the down weights (`GUESS=all`): -1%; prefetching the MXFP8
  layers' experts: +0.2% (noise, left out). Verify rows (`router2_k` over
  the rows, each row's best `8 / rows`, `GROUT_INKLING_GUESS_VERIFY=4`,
  `GROUT_INKLING_GUESS_N`): r2 6.06 -> 5.98 ms, r4 7.52 -> 7.45, r8 and
  16 experts in all no gain.
- **`router_k` instead of cuBLAS + `route_topk`** (comes with the guess):
  +0.8% alone (it was neutral on 11-29, before the guess).
- **Down GEMV weights before the PDL wait** (`moe_down_*_simt`): the expert
  ids are two launches back (router, then up), so the ids and the first
  (only) weight batch load before `griddepcontrol.wait`; bit-identical.
  +1.1% decode. The verify SIMT dedup down kernel does its dedup and an L2
  prefetch of its rows before the wait the same way.
- **Two rows per lane group in the NVFP4 expert GEMVs**
  (`moe_up2_nvfp4_simt`, `moe_down2_nvfp4_simt`, `GROUT_INKLING_MOE_R2`):
  NVFP4 reads 64 activation bytes per 16 weight bytes, so one row per lane
  group was load-issue bound (MXFP8, with 2x the weight bytes, streamed
  faster). The (gate, up) pair shares each activation load (no SwiGLU
  shuffle); bit-identical. Microbench (L2-defeating) up 17.4 -> 16.5 us;
  decode +1.7% (247.8 -> 251.8). The same for the verify dedup kernels
  was 168 registers and lost (r2 6.07 -> 6.25 ms): not kept.
- **Message gate as two SIMT launches** (`gate_down_k`, `gate_apply_k`;
  `GROUT_INKLING_GATE2`): `msg_gate_k`'s phases without the grid barriers;
  the input norm is done by the row's last CTA (counter + a fixed-order sum
  of the 64 CTAs' partial sums of squares), so a chain is 2 launches
  instead of 3 (down, apply, `rms_norm_f16out`). Weights in registers
  before the PDL wait, precise `tanh` (not `tanh.approx`). +2.5% decode
  (246.2 -> 252.3), verify r2 6.20 -> 6.06, r16 14.00 -> 13.68.
- **Gate chains feed the projections directly** (`GROUT_INKLING_GATE_CHAIN`):
  on loop visits the k / v GEMVs follow gates 1 / 2 on their side streams
  (PDL edges) instead of a join and a re-fork: +0.4% (noise level).
- **Down weights of the routed experts into L2** (`GROUT_INKLING_PF_DOWN`):
  right after routing, `expert_prefetch_k` on the prefetch stream with the
  real ids (`topk_idx`); DRAM is free while the gate/up GEMV reads the
  guessed experts from L2. 261.4 / 247.6 / 221.7 -> 266.9 / 252.6 / 225.4
  (+2.1%). Decode only: on 2-4 verify rows it cost ~0.1 ms a round (r2
  5.99 -> 6.08).
- **Eager loop visits norm each gate as the branched graph does**: with the
  two-launch gate, eager steps (no branches: the first decode step, prefill
  chunks) ran the gates unnormed + `rms_norm_f16out`, a different
  arithmetic than the captured steps, which broke
  `session_append_and_rollback_match_replay` (eager first step vs replayed
  graph steps, bit for bit). Fixed: both run `message_gate_normed`.

Result, interleaved in one GPU hold (`inkling_bench -p 0 -n 128 -r 3`, 2
rounds, untouched build `base` vs this change, run-to-run noise ~0.5%):

| | tg128 | @ d4096 | @ d32768 |
|---|--:|--:|--:|
| base | 229.6 | 219.0 | 198.3 |
| this change | 266.3 (+16.0%) | 252.0 (+15.1%) | 225.3 (+13.6%) |

(Before the routed down prefetch, against another base run: 231.3 / 219.6
/ 198.5 -> 261.3 / 247.5 / 221.6.) nsys step span 4.32 -> 3.79 ms before
the down prefetch (990 -> 890 kernels/step); Basalt's 264 t/s is ~3.79 ms.
`inkling_bench --spec --ngram off` (3 tasks, 256 tokens, 2 reps, same
text): rename 382 -> 389, json 336 -> 341, free 253 -> 259 t/s.

Verify rounds (`inkling_verify_bench`, 2.6K, ms, medians, interleaved):

| rows | 1 | 2 | 3 | 4 | 6 | 8 | 16 |
|---|--:|--:|--:|--:|--:|--:|--:|
| base | 4.57 | 6.28 | 6.99 | 7.87 | 9.53 | 10.55 | 14.17 |
| this change (final) | 3.98 | 6.00 | 6.65 | 7.48 | 9.24 | 10.29 | 13.74 |

(2 interleaved pairs, medians of 30 rounds, pairs within 0.03 ms.) Steps on
the way: before the verify guess and the routed down prefetch 4.05 / 6.06 /
6.67 / 7.52 / 9.21 / 10.25 / 13.68; the verify guess (<= 4 rows) -0.07 ms
at r2-r4. `FIXED_MS` (`draft_policy.rs`) re-baked from this build at 2.6K /
16K / 58K / 140K.

KL against fp32 (wikitext 4K, int8 KV; old = `GROUT_INKLING_GUESS=0
GROUT_INKLING_GATE2=0`, same binary; the rest is bit-identical): decode
1.281e-3 / 1.488e-3 (0-1K / 1K-4K) -> 1.264e-3 / 1.428e-3 (final build),
top-1 97.95 -> 98.15%; verify 1.420e-3 / 1.556e-3 -> 1.418e-3 /
1.491e-3. Unchanged within noise.

Tests (final build, defaults): `inkling_simt` 9 (the message-gate case
covers the two-launch gate at 1, 2, 5, 8 rows), `inkling_simt_gemv` 2
(covers the two-row NVFP4 kernels), `inkling_simt_verify` 2,
`inkling_kernels` 13, `inkling_rejection` 2, `inkling_mtp` 5 (sampling
13/18 identical runs), `inkling_sessions` 5, `inkling_prefix_cache` 2 pass.
`inkling_reference` not run (no reference dump on disk; the KL harness
covers it).

Tried and dropped (numbers above): q/k/v weight prefetch at the start of a
visit (`PF_QKV`, -7% / -17% at d0 / d4096: it competes with the gate chains
and evicts the guess), o_proj weight prefetch after q/k/v (-6%), the
depth-mix sums of the block states before the PDL wait in
`mix_norm_k` / `post_attn_k` (-0.7%, as `depth_attn_rows` on 11-27), the
expert guess on the main stream, the 2-row dedup verify kernels.

Left (largest first):
- post_attn_k ~4.5-6 us after o_proj (one 768-thread CTA; Basalt's design).
- `router2_k` ~4.5 us: fold the router into post_attn (redundant row CTAs).
- Verify: the dedup NVFP4 MoE (r2 ~1.8 ms a round, DRAM-bound on ~14
  distinct experts), the draft (~1.1 ms: base logits 0.3, f16 layers ~0.4,
  Markov steps 60 us each over the 102 MB folded head). Q8_0 draft layers
  (SIMT MMA GEMM, `target/prof/patches/draft_q8.patch` in the workspace)
  cut a round by 0.14 ms but acceptance fell (tokens/round rename 3.19 ->
  2.95, free 2.75 -> 2.42, same text): net slower, not kept.
- A frequency-restricted draft vocabulary would cut the base logits and
  Markov passes, but the tokenizer's ids are not frequency ordered (" the"
  is 149876): it needs a measured frequency table.

## Verify-round MoE: streaming tensor-core dedup kernels (2026-11-30 round 3, `grout-verifymoe`)

Goal: the NVFP4 expert GEMVs of a verify round (each distinct expert of
the block read once for all rows routed to it) at DRAM bandwidth for 2-16
rows.

Measured first (2.6K, nsys with PDL, per MoE visit from the router's end
to the down kernel's end; 44 NVFP4 visits a round) and the real number of
distinct experts per visit (README text; counted by a debugging kernel):

| rows | distinct experts | bytes | MoE window | effective | kernels |
|---|--:|--:|--:|--:|---|
| 2 | 11.7 | 52 MB | 34 us | 1.54 TB/s | SIMT dedup |
| 4 | 18.7 | 84 MB | 61 us | 1.38 TB/s | SIMT dedup |
| 8 | 27.7 | 124 MB | 112 us | 1.11 TB/s | tile dedup (cuTile MMA) |
| 16 | 38.5 | 172 MB | 170 us | 1.01 TB/s | tile dedup |

(At 65K the same text gives 12.6 / 22.5 / 33.7 / 47.8 distinct.) The
ceiling, measured with a plain CUDA read kernel over the same expert
blocks (two launches per layer like up + down, no L2 reuse,
`target/prof/stream/stream.cu` in the workspace): 1.55 TB/s at 12 experts,
1.59 at 19, 1.65 at 55; one contiguous 573 MB read 1.69 TB/s. So 2 rows
were already at the ceiling (the verify guess prefetch helps), 4 rows 10%
under, 8-16 rows 30-40% under.

New microbenchmark `examples/inkling_moe_verify_bench.rs`: one layer's up +
down on 128 random experts (0.57 GB, so DRAM-resident), routing modelled
on verify blocks (`KEEP` / `REUSE`, the defaults give about the distinct
counts above), the last iterations' experts excluded so nothing comes from
L2. Variants `simt`, `mma` (the round-2 tensor-core kernels), `mma2:..`.

What went in: **`moe_{up,down}_nvfp4_dedup_mma2_*`** (`oxide-kernels/src/
moe_mma.rs`, host `simt_verify::moe_mma2`, `GROUT_INKLING_MOE_MMA2`, default
on for 2-16 rows). The round-2 tensor-core arithmetic (e2m1 nibble -> f16
times 2^-14, times the e4m3 block scale times 64 in f16, both exact;
`mma.sync.m16n8k16` with the k index permuted so a lane's weights and
activations are contiguous), laid out for streaming instead of one 16-row
tile per small CTA with a K split:
- each warp owns one 16-row m-tile over the whole of K (no shared-memory
  reduction), a CTA 4 m-tiles (64 rows) of one expert;
- a lane loads 16 contiguous weight bytes per row (rows g and g + 8) per
  128-value "double span" (`ld.global.nc.L1::no_allocate.v4`, two scale
  blocks, one u16 of scales), `NB` double spans in flight (6 up to 8 rows,
  3 for 16), refilled after each batch;
- down: the dedup and the first weight batch before `griddepcontrol.wait`
  (the ids are two launches back), as the SIMT kernel;
- 8 tokens per n-tile, 1 n-tile up to 8 rows, 2 for 16.
Not bit-identical to decode (exact products, f32 sums in the MMA's order),
like the tile kernels it replaces at 6-16 rows; at 2-5 rows it replaces the
SIMT kernels, which were. Test: `inkling_simt_verify`
`verify_dedup_moe_matches_per_assignment` (up within 2e-3 of the f16
outputs' peak, down within 1e-5, at 2-16 rows incl. an expert with all 16).

Microbenchmark (us per layer up + down, routing as in the table):

| rows | SIMT dedup | round-2 MMA | mma2 (nb 6, 4 warps) | mma2 GB/s |
|---|--:|--:|--:|--:|
| 2 | 34.2 | 46.6 | 33.1 | 1405 |
| 4 | 53.4 | 64.6 | 41.7 | 1531 |
| 6 | 80.6 | 78.7 | 50.2 | 1563 |
| 8 | 105.0 | 90.9 | 57.5 (nb 3) | 1590 |
| 16 | 202.2 | 140.1 | 85.3 (nb 3) | 1589 |

Round cost (`inkling_verify_bench`, CHUNK=2048, ms, medians of 30, base =
untouched vsnvzuxl build, ABBA: base, new, new, base; pairs within 0.05):

| depth | | r1 | r2 | r3 | r4 | r5 | r6 | r8 | r16 |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 2.6K | base | 3.96 | 6.36 | 6.96 | 7.73 | 8.60 | 9.32 | 10.19 | 13.62 |
| | new | 3.96 | 6.21 | 6.63 | 7.25 | 7.92 | 8.28 | 9.04 | 11.23 |
| | delta | +0.00 | -0.15 | -0.32 | -0.48 | -0.67 | -1.04 | -1.15 | -2.38 |
| 65K | base | 4.64 | 7.42 | 8.25 | 8.83 | 9.54 | 10.98 | 11.85 | 16.39 |
| | new | 4.64 | 7.30 | 8.17 | 8.65 | 9.19 | 9.80 | 10.60 | 13.64 |
| | delta | -0.00 | -0.12 | -0.08 | -0.18 | -0.35 | -1.18 | -1.25 | -2.74 |
| 200K | base | 6.04 | 8.93 | 9.66 | 10.47 | 11.39 | 13.07 | 14.11 | 18.72 |
| | new | 6.04 | 8.79 | 9.65 | 10.34 | 11.05 | 11.92 | 12.84 | 15.93 |
| | delta | +0.00 | -0.14 | -0.01 | -0.13 | -0.34 | -1.15 | -1.27 | -2.79 |

The gain at 3-4 rows shrinks with depth (r3: -0.32 at 2.6K, -0.08 at 65K,
0 at 200K; r4 -0.48 / -0.18 / -0.13), while 6-16 rows gain as much or more
at depth. Not profiled; the likely cause is the verify guess prefetch
(rounds of <= 4 rows): at depth the attention before the MoE is longer, so
the guessed experts are in L2 by the time the up GEMV runs and the old
SIMT kernels' latency is hidden there too. Raising the guess to rounds of up
to 8 rows (`GROUT_INKLING_GUESS_VERIFY` 4 -> 8, now the default) gives r5
-0.09, r6 -0.10, r8 -0.12 to -0.14 ms at every depth (16 rows: +0.2, so
not 16); the guess at 2-4 rows is still worth 0.15-0.2 ms with mma2 (off:
r2 6.22 -> 6.37 at 2.6K, 8.79 -> 8.96 at 200K).

KL (wikitext 4K vs fp32, verify mode = 8-row blocks, same binary with
`GROUT_INKLING_MOE_MMA2=off` as base): 1.466e-3 -> 1.493e-3 (0-1K 1.440 ->
1.475, 1K-4K 1.475 -> 1.499), top-1 98.19 -> 98.39%; paired per-position
difference +2.7e-5 +- 3.4e-5 (SE): unchanged within noise.

End to end, `scripts/agent_replay.sh` agent-t1 (T=1, to ~205K), base
(untouched vsnvzuxl) and this change (final build, guess up to 8 rows)
alternating in one GPU hold, B A A B B A:

| run | decode t/s | DSpark rounds | tok/round | ms/round | n-gram ms/round | k1-7 |
|---|--:|--:|--:|--:|--:|---|
| base 1 | 308.4 | 10623 | 2.89 | 9.67 | 16.40 | 261/3090/4228/1515/80/320/1129 |
| new 1 | 318.3 | 8558 | 2.86 | 9.36 | 14.10 | 207/1898/3333/1600/208/394/918 |
| new 2 | 299.6 | 8600 | 2.73 | 9.37 | 14.39 | 101/1899/3590/1642/353/277/738 |
| base 2 | 310.3 | 8859 | 2.91 | 9.77 | 16.71 | 297/2556/3311/1432/70/337/856 |
| base 3 | 304.0 | 7895 | 2.85 | 9.78 | 17.03 | 245/2149/3276/1197/48/335/645 |
| new 3 | 340.4 | 11003 | 3.09 | 9.48 | 14.07 | 85/1978/4114/2311/449/489/1577 |

The round cost falls 3.6% (9.74 -> 9.40 ms) although the policy now picks
longer windows more often (k = 5 drafts 48-80 -> 208-449 rounds), n-gram
rounds 15% (16.7 -> 14.2 ms). Decode t/s: base 307.6 mean, new 319.4
(+3.8%), but T=1 replies differ run to run (tokens per round 2.73-3.09) and
new 3 had 3 turns hit the 4096-token limit (degenerate repeats; base 1 one):
without new 3, 307.6 -> 309.0. The rate is within the noise of 3 + 3 runs;
the per-round cost is the reliable number.

`inkling_bench --spec --forced --tasks json,free,rename -n 384 -r 2
--warmup 1 --ngram off,l16` (greedy, teacher-forced, B A A B; build before
the guess change; rename and json/off rows lost to a log truncation), t/s:
json l16 435.5 / 429.9 -> 472.2 / 471.7 (+9%), free off 265.2 / 271.3 ->
266.3 / 264.5 (-1%, noise ~2%), free l16 260.5 / 254.6 -> 265.3 / 265.2
(+3%).

Tests (final build, incl. the re-baked `FIXED_MS`): `inkling_simt_verify` 2 (new mma2 checks at 2-16 rows,
2 / 4 / 8 warps, both loads-in-flight settings), `inkling_simt` 9,
`inkling_mtp` 5 (greedy: 2 of 4 prompts diverge at near-ties 0.027 / 0.132
logits; sampling 13/18 identical, gaps <= 0.17), `inkling_rejection` 2,
`inkling_sessions` 7, `inkling_prefix_cache` 2: all pass.

`FIXED_MS` (`draft_policy.rs`, deterministic mode) re-baked from the final
build (2 runs, within 0.02 ms): 2.6K r1-r8 / r16 3.95 6.20 6.63 7.24 7.82
8.17 8.55 8.90 / 11.25; 140K 5.40 7.93 8.71 9.32 9.96 10.60 11.04 11.51 /
14.47 (was 5.43 8.31 9.07 9.72 10.73 12.26 12.56 13.19 / 17.49).

Tried and dropped (all bit-identical to decode, all in the microbenchmark,
none beat the one-row SIMT dedup kernels; sources in the workspace's jj
evolution of this change, commit 633c2b40):
- Register blocking (`moe_rb`): a lane group takes R adjacent rows x TG
  tokens, sharing activation conversions across rows and weight decodes
  across tokens. 98-255 registers; every R / TG / loads-in-flight variant
  was 5-30% slower than SIMT at 2-8 rows (r2t4n1 at 4 warps -10% at 16).
  The one-row kernels were not L1/activation bound after all.
- The same with an L2 prefetch of the CTA's rows first: slower still.
- A fused persistent up + down kernel (global work queue of (expert, row
  block) items, down items wait on a per-expert counter of finished up
  items, so there is no kernel boundary): 1.2-2.6x slower at 340-2720 CTAs
  (an atomic + two barriers per small item; too few loads in flight).
- Shared-memory staging with `cp.async.bulk` + mbarrier (each CTA copies its
  whole row block, then computes from shared memory): 30-35% slower.
- Tile dedup kernel tunables (in-graph): `GROUT_INKLING_MOE_DEDUP_BR=64` /
  `32`, `BK=64` all slower; `GROUT_INKLING_MOE_LATENCY=3` -0.05 / -0.27 ms at
  r8 / r16 (moot now). SIMT dedup for 6-16 rows (`GROUT_INKLING_MOE_SIMT_MAX`,
  new knob): r8 +0.5 ms, r16 +2.4 ms vs tile.
- An ncu run over a graph-replayed verify bench took the GPU lock for 20
  minutes (every kernel serialized): use the microbenchmark instead.

Left:
- MXFP8 layers (4 visits, per-assignment SIMT GEMVs): at bandwidth up to 8
  rows thanks to L2 sharing; at 16 rows ~252 us a visit vs ~200 for a
  dedup kernel (~0.2 ms per 16-row round). An mma2-style MXFP8 kernel needs
  the e8m0 block scale applied per 32-value block (two MMAs into a zero
  accumulator, then an f32 FMA, like the Q8_0 MMA GEMM).
- Native block-scaled MMA (`mma.sync ... kind::mxf8f6f4 / mxf4nvf4
  .block_scale`, 1-2 PFLOP/s on sm_120a per agent L's MathDx probe) would
  skip the f16 conversion, but needs FP8 / FP4 activations (lossy, breaks
  verify ~ decode). Not needed: mma2 is DRAM-bound (~1.55-1.6 TB/s), not
  conversion-bound.
- The up kernel cannot load weights before the router finishes (~3 us a
  visit of wait -> ids -> first bytes); the guess prefetch covers part of it
  at <= 4 rows.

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
- **L2 prefetch of next-visit experts.** (int8 tensor cores for the prefill
  dense GEMMs: rejected 2026-11-29, int8 activations raise KL; see below.)
- ~~**128K context**~~: done with sliding-window rings and int8 global KV
  (2.86 GiB of KV at 128K).

## Long-context prefill: split-K far attention (2026-11-30, `grout-longprefill`)

Measured with `inkling_bench --sweep --mtp --prefill-chunk 2048` (one
session: fill to each `-d` depth in timed pieces, then time appends of each
`-p` size, feed + next token, as a reused agent session sees them; the draft
head loaded as the server does). Before: an append at depth was dominated by
the 8 global visits' far attention (`attention_prefill_far`, 67% of all
kernel time at 245K); the DSpark head's prefill work is ~0.5 ms a chunk and
`kv_dequant` 1-4%. Two problems in the far kernel: a short append has few
query blocks (256 tokens: 4 x 24 = 96 CTAs for 340 resident slots, each
streaming all 245K keys), and a 2048 chunk's 768 CTAs per segment run in 3
waves of 340 (75% efficient). At full occupancy the kernel runs at ~190-200
TFLOP/s, near the 5090's f16 x f16 -> f32 tensor rate (~210).

Done (`GROUT_INKLING_FAR_SPLIT=0` restores the old path):
- **Split-K far attention**: per KV segment, `attention_prefill_far_split`
  covers each query block's far tiles in `z` splits (picked by `far_splits`
  for 2 resident CTAs per SM: waves x (tiles per CTA + 2)), each writing a
  partial online-softmax state to a slot; `attention_far_merge` folds the
  slots into the running state when they run out or before a near kernel
  (so usually one or two merges a visit, not one per segment).
  `kv_dequant_kv` dequantizes K and V in one launch. A segment now costs 2
  launches instead of 3-4 (the near kernel runs only on segments that reach
  the near range).
- The partial accumulators and the second running-state accumulator are
  views of `b.expert_out` (dead during attention): no new device memory
  beyond ~0.4 MiB of `m` / `l`.
- Bug found on the way (cuTile 0.5): a short kernel that loads the running
  state and stores the result back to the same tensor gave wrong
  accumulators now and then (`m` and `l` right, `acc` off by O(1),
  different elements each run; host syncs between launches did not help).
  `attention_far_merge` reads one state set and writes the other
  (`KvSegments::st`, ping-pong). The chained kernels (`attention_prefill`,
  `attention_prefill_far`) still load and store the same state with a long
  loop in between, and test clean, but are the same pattern.
  Caught only by KL at depth (1.7e-2 vs 1.9e-3) and by
  `far_split_matches_chained_at_engine_shapes` with peaked queries; random
  q (flat attention) hid it.

Numbers (RTX 5090, ABAB; the 256 / 2048 / 8192 rows are means of two
rounds each, the 21 / 64 / 1024 rows one round of 3 appends each; runs agree
within ~1%), ms per append:

| append @ depth | before | after | gain |
|---|--:|--:|--:|
| 21 @ 65K | 49.4 | 30.0 | 1.65x |
| 64 @ 65K | 53.8 | 33.7 | 1.60x |
| 256 @ 65K | 71.6 | 57.7 | 1.24x |
| 2048 @ 65K | 236.7 | 219.9 | 1.08x |
| 21 @ 197K | 98.4 | 39.0 | 2.52x |
| 64 @ 197K | 102.2 | 42.1 | 2.43x |
| 256 @ 197K | 115.0 | 72.8 | 1.58x |
| 1024 @ 198K | 255.1 | 200.4 | 1.27x |
| 256 @ 131K | 90.2 | 61.8 | 1.46x |
| 2048 @ 131K | 324.0 | 290.3 | 1.12x |
| 256 @ 246K | 135.5 | 83.1 | 1.63x |
| 2048 @ 246K | 476.6 | 420.9 | 1.13x |
| 8192 @ 248K | 1931.8 | 1717.4 | 1.12x |

Cold fill at chunk 2048 (pieces of 32K tokens from 32K to 245K): 6105 ->
6740 t/s overall; piece at 240K 4470 -> 4940 t/s.
KL (prefill, chunk 2048): wt2 16K 2.385e-3 (fp32 ref), code 16K 4.895e-3;
131K wikitext against grout's f16-KV chunk-4096 dump 1.913e-3 vs 1.895e-3
with `GROUT_INKLING_FAR_SPLIT=0` (the chunk-size noise floor is ~1.8e-3).

Tried, not kept:
- **Far attention straight from int8** (dequantize each tile in registers,
  no scratch, no segments): 0.55-0.7x the f16 kernel's speed in cuTile 0.5
  (90-108 TFLOP/s vs 154-188, 255 registers), also with the scales applied
  outside the MMAs (int8 -> f16 convert only, two 64-wide halves) or 32-key
  tiles. `inkling_far_bench` has the f16 path; the int8 variants were removed.
- **f16 accumulation in the far kernel** (QK^T and PV MMAs into f16, added
  to f32 per tile): 1.36x on the far kernel at 131K / 2048 (17.7 -> 13.0 ms
  a visit, 253 TFLOP/s), 1.22x at 256 tokens. End to end that is ~+13% at
  131K and ~+19% at 245K, under the 20% bar for a lossy change; KL not
  measured cleanly (the run predates the merge fix). Not integrated.
- `load_pipelined` K/V loads (latency 1-4) in the far kernel: within 2%.
- `kv_dequant` tile shapes (16/32/64 rows, occupancy 2/4): all ~22 us per
  256-tile launch; ncu shows it at ~2 TB/s of DRAM+L2 traffic, i.e. it is
  already bandwidth-bound (16 MB int8 in, 32 MB f16 out per segment).
- More splits for 4096 chunks: z=3 vs z=2 is 2.5% on the far kernel.
- Smaller query tiles for tiny appends (`FAR_BM` in `inkling_far_bench`, far
  split + merge at BM 32 / 16, near kernel unchanged): a 21-token append at
  197K goes 2.04 -> 1.53 ms a visit at BM 32 (~4 ms of ~39 ms per append),
  48 and 128 tokens lose. Only 16-32-token appends gain; not wired up.

Chunk 2048 vs 4096 at depth (after this change, ABAB, 8192-token appends
and 57K fill pieces): 4096 is only +1.5-2% (append at 65K 9190 -> 9388 t/s,
131K 6917 -> 7045, 197K 5531 -> 5638; fills the same). At depth the far
attention is per-token work, so the chunk only moves the fixed part, while
2048 frees ~1.56 GiB for KV / MTP: keep 2048 for long contexts; an
adaptive chunk is not worth building for prefill speed.

Still open:
- (Measured in round 2: short appends are GPU-bound, the GPU idles 0.5-3%;
  see "Short prefill chunks".)
- (Done in round 2: int8 Q K^T + f16-accumulate P V as a cuda-oxide
  kernel reading the int8 cache, GQA-shared; see "int8 tensor-core far
  attention".)

## Short prefill chunks: launch overhead and the short-chunk paths (2026-11-30 round 2, `grout-longprefill`)

Brief: short appends (tool results, user turns) were thought host-launch-
bound (~2100-2400 eager cuTile launches a chunk) and CUDA graphs per length
bucket the fix. Measured first, and they are not:

- nsys of warm appends (`inkling_bench --sweep --mtp`, chunk 2048, base
  build): GPU busy / wall = 15.4 / 15.9 ms (8 tokens at 16K), 23.9 / 24.6
  (21), 27.6 / 28.3 (64), 42.2 / 43.0 (256); at 98K 33.5 / 34.0 (64), 61.9 /
  62.3 (300), 86.1 / 86.6 (500), 144.1 / 144.6 (1000), 267.8 / 268.4
  (2048). The GPU idles 0.5-3% of an append; host enqueue (7-10 us a
  launch, ~2 us of it in `cuLaunchKernel`) runs ahead of the GPU and the
  queue fills ("host enqueue" ~50% of the total is the host blocked on the
  full launch queue, not host cost).
- Same in grout-server (`GROUT_PROMPT_TIMING=1`, agent replay T=1 to 200K):
  303-1747-token appends enqueue in about half their feed time (e.g. 457 at
  103K: 50.5 of 93.5 ms; 1300 at 198K: 127 of 246), GPU-bound like the
  bench. The round-1 number (21 tokens at 15K, 26.8 ms enqueue of 38) was
  probably taken with the host loaded by other agents' builds.
- So graphs (or a cheaper launch path) could win at most the 0.5-3% idle.
  Not built. Where the GPU time of a short chunk goes instead (21 tokens at
  16K, 25 ms of kernels): MoE expert GEMMs 11 ms (reading every touched
  expert, ~1.65 TB/s: inherent per chunk), `q8_dequant` + cuBLAS 4.5 ms,
  attention 3 ms (and +6 ms at 98K, +14 ms at 197K from the far path's
  fixed per-chunk costs), ~2000 glue launches ~6 ms; 300 tokens at 98K (64
  ms): far attention 21 ms (at the tensor peak), MoE 18, dense 6.5, glue
  ~15 (`msg_gate_apply` 3.1 ms on 27 CTAs, `attention_far_merge` 1 ms on
  120 CTAs).

KL (prefill, all-off env vs default; mean): wt2 16K chunk 21 2.352 ->
2.330e-3, chunk 100 2.447 -> 2.364e-3; code 16K chunk 100 5.307 ->
5.293e-3; wikitext 131K against grout's f16-KV chunk-4096 dump, chunk 100,
1.873 -> 1.887e-3 (chunk-size noise floor ~1.8e-3): unchanged. (These ran
before the 8K gate, so every chunk took the new path.)

Done (all on by default; env toggles restore the old paths):
- **Short-chunk attention on the decode / verify kernels**
  (`GROUT_INKLING_SHORT_ATTN`, default 128): chunks of 22-128 tokens run
  the int8 global layers on `simt_attn::attn_decode_i8` (int8 codes read
  in place, 16-row tiles of `t * 3` rows, split-K + the tile
  `attention_merge_grouped`) instead of segment dequantize + far split +
  merge + near kernel, from 8K tokens of context on (`SHORT_ATTN_MIN_POS`:
  below that it gains <= 1 ms, and applied there it moved
  `inkling_prefix_cache`'s snapshot check from cosine 0.99996 to 0.99981,
  KL 2e-9, under its 0.9999 bound: the decode kernel's split-K
  boundaries depend on the chunk's last position, so a resumed tail and a
  fresh prefill round differently). The partials (`[8 * 64, 384, 128]`
  f32) are views of the far-split partials in `b.expert_out`: no new
  memory (engines with a small `t_max` allocate their own). And
  `PREFILL_ATTN_MIN_TOKENS` 16 -> 22 (`GROUT_INKLING_PREFILL_ATTN_MIN`):
  16-21-token chunks run every layer (sliding too) on the split-K grouped
  kernels, as chunks under 16 already did.
- **Grids for short chunks (bit-identical)**: `msg_gate_apply` takes
  fewer token blocks per CTA below 1024 tokens until the grid has 340 CTAs
  (`GROUT_INKLING_MSG_MIN_CTAS`; 300 tokens: 27 -> 171 CTAs); at 2048 the
  8-block CTAs stay (smaller blocks were +1%). `attention_far_merge` splits
  the 128 channels over 4 CTAs (`GROUT_INKLING_MERGE_CW`, default 32), each
  running the same m / l recurrence. KL at chunk 300 and 2048 identical to
  the last digit with and without.

Numbers (RTX 5090, `inkling_bench --sweep --mtp --prefill-chunk 2048 -d
16384,98304,196608 -r 3`, feed + next token per append, median of reps
2-3, base build A1 / A2 interleaved with this change N1 / N2; A-A spread
<= 1%), ms:

| append | 16K base | 16K new | 98K base | 98K new | 197K base | 197K new |
| --: | --: | --: | --: | --: | --: | --: |
| 8 | 15.7 | 15.7 | 16.5 | 16.5 | 17.7 | 17.9 |
| 16 | 21.6 | 19.6 | 28.1 | 20.7 | 35.5 | 22.1 |
| 21 | 24.4 | 22.0 | 30.8 | 23.3 | 38.5 | 25.2 |
| 32 | 25.0 | 23.6 | 31.3 | 25.4 | 39.1 | 27.7 |
| 64 | 28.4 | 26.6 | 34.5 | 30.2 | 42.4 | 34.4 |
| 100 | 33.0 | 30.6 | 40.8 | 35.5 | 51.2 | 42.0 |
| 128 | 34.2 | 32.0 | 42.7 | 38.9 | 52.9 | 47.0 |
| 256 | 42.5 | 40.2 | 56.0 | 53.8 | 73.0 | 70.6 |
| 512 | 62.2 | 60.8 | 87.2 | 85.3 | 117.4 | 115.7 |
| 1000 | 97.5 | 98.2 | 143.9 | 144.6 | 200.3 | 201.5 |
| 2048 | 176.5 | 177.0 | 265.5 | 265.5 | 375.7 | 376.8 |

(1000 / 2048: within the A-A spread. The grid changes alone, bit-identical,
were -2 to -8% at 48-512 tokens; the attention dispatch is the rest.)

Tried, not kept:
- **Q8_0 tensor-core dense for 9-64-token chunks** (q/k/v/o on
  `gemm_q8_mma` with new 32- / 64-row variants instead of `q8_dequant` +
  cuBLAS): -1.5 to -2 ms a chunk (9 tokens 17.5 -> 15.5 ms at 16K, 21:
  24.1 -> 22.2, 64: 27.3 -> 26.4), but past 64 rows it loses (one launch per
  64 rows re-reads weights and activations: 200 tokens +5 ms, 512 +15 ms),
  and prefill KL rose in 4 of 5 cells (mean, off -> on: wt2 16K chunk 48
  2.268 -> 2.440e-3, chunk 64 2.415 -> 2.454e-3; code 16K chunk 48 5.004 ->
  5.269e-3, chunk 64 4.788 -> 5.456e-3; wt2 4K chunk 32 1.495 -> 1.501e-3;
  medians -4 to +5%). Under the 20% bar for a lossy change, so dropped.

grout-server, agent replay (T=1 to ~205K) + chat scenario, base vs this
change, one run each (`GROUT_PROMPT_TIMING=1`): agent TTFT 26.1 s / 177.9K
prefilled (6815 t/s) vs 25.0 s / 173.2K (6929 t/s), within replay noise
(the replies differ); appends of 300-1750 tokens unchanged (302 at 28K
62.1 vs 60.5 ms, 1267: 130.3 vs 125.6, 535 at 150-165K 114.3 vs 115.9).
Chat user turns at ~20K: 19 tokens 35.4 -> 24.2 ms, 22: 38.2 -> 34.0, 32-33:
39.2 -> 34.0, 42-43: 37.5 -> 42.0 (single samples; the server's host
enqueue jitters by 5-10 ms, see below).

The one place the host does matter: in grout-server, short appends
enqueue at ~13 us a launch (19-43 tokens: 22-32 ms of 35-42 ms total)
against ~7 us in `inkling_bench` (13-17 of 25 ms), so a 20-40-token user
turn there is ~10-15 ms above its GPU time. Not investigated (CPU
frequency after the idle gap between requests? lease scans over the
server's larger allocation set?): `perf` on the server's engine thread
during a chat replay is the next step; if it is launch cost, prefill
graphs for short chunks pay there.

Not done / leads (each small for the agent loop, where short chunks are
~3% of a session's wall: appends are 200-20000 tokens and only the last
chunk of each is short):
- CUDA graphs for prefill chunks: <= 0.5-3% (GPU idle share), more only on
  a loaded host.
- A real W8A16 tensor-core GEMM for 65-512 rows (activations staged in
  shared memory): the dequant pass (~2 ms a chunk) is what is left; cuBLAS
  is at the f32-accumulate peak (see "Prefill dense GEMMs").
- Sliding-window attention of 22-128-token chunks still runs the prefill
  `attention_prefill` (24-120 CTAs, ~46-55 us a launch); a split-K form
  would take ~1-2 ms a chunk.
- Small glue kernels at 100-500 tokens (`rms_norm_f16out` 9.4 us on 300
  CTAs, `depth_attn_ns`, `hidden_conv`, MoE quant/pack/combine): ~9 ms of a
  300-token chunk, mostly one-wave latency.

## int8 tensor-core far attention for prefill at depth (2026-11-30 round 2, `grout-longprefill`, `GROUT_INKLING_FAR_I8`)

Goal: the far attention of the 8 global-layer visits (~67% of prefill
kernel time at 245K) was at ~190-200 TFLOP/s, near the RTX 5090's f16 x f16
-> f32 tensor rate, so only lower-precision tensor math could speed it up.

Measured `mma.sync` rates on the 5090 (a CUDA C loop of 8 independent MMAs per warp, nvcc,
TFLOP/s, 4-16 warps/CTA alike): f16 -> f32 248, f16 -> f16 494, s8 -> s32
984, e4m3 -> f32 493, e4m3 -> f16 985, s4 -> s32 ~100 (emulated). So int8 is
4x the f32-accumulate f16 rate, f16 accumulation 2x, and FP8 has no edge over
int8 (and loses precision on both sides: V codes up to 127 are not exact in
e4m3).

Done: `attn_far_i8` (cuda-oxide, `oxide-kernels/src/far.rs`, host side
`src/inkling/simt_far.rs`), on by default with the PTX
(`GROUT_INKLING_FAR_I8=qk`; `h` = f16-accumulate P V; `0` = the old
`kv_dequant_kv` + `attention_prefill_far_split` path):
- One launch covers every far key tile of every query block (split along
  keys, `simt_far::splits` picks the count for 1 CTA per SM) and writes the
  tile split kernel's partial layout, so `attention_far_merge` folds it and
  the near kernels run unchanged; segments that are only far are no longer
  dequantized at all (only the near segment still goes through
  `kv_dequant_kv`).
- CTA = 64 tokens x the 3 heads of a KV head (12 warps, one 16-row MMA tile
  each), so K / V tiles are shared by the GQA group. Three shared-memory
  stages (90 KB): K codes + scales by `cp.async`; V codes read two tiles
  ahead into registers and stored dequantized to f16 one tile ahead
  (`round_f16(code * scale)`, exactly as `kv_dequant`, via prmt + f16x2
  math). Per stage a "full" mbarrier (every thread's V stores + its
  `cp.async.mbarrier.arrive`) and an "empty" one (one arrival per warp when
  done reading), instead of a `bar.sync` per tile: the warps drift apart and
  one warp's softmax overlaps another's MMAs. With the CTA barrier all 12
  warps ran in lockstep (ncu: 20% barrier stalls, tensor pipe 68% busy) and
  `qk` was 1.32x slower (12.5 vs 9.45 ms below); `h` gained only 2% from
  it. Shared rows are padded (K 192 B, V 272 B) instead of swizzled: with
  XOR swizzles LLVM hoisted ~48 per-lane offsets out of the loop
  (168-register cap, 250 B of spills, 226 TFLOP/s); padded, every offset is
  an immediate on one base register (259 TFLOP/s, barrier version).
- Q K^T: Q quantized in the kernel to int8 per (token, head, 64 channels)
  (amax / 127, round to nearest even), `mma.m16n8k32.s8` into one int32
  accumulator per scale group (exact), the accumulators started at the f32
  bits of 1.5 * 2^23 so the int -> float conversion is one FADD (no I2F),
  then the Q and K group scales in f32. Softmax in base 2 with the state
  rescaled only when a row of the warp gets a new max (exact: alpha = 1
  otherwise).
- P V: P in f16 (as the tile kernel), V f16; `qk` accumulates in f32 (the
  tile kernel's products); `h` accumulates each 64-key tile in f16 (`mma
  ... f16.f16.f16.f16`, P <= 1) and adds it to the f32 state per tile.
  With the pipeline both run at ~350 TFLOP/s, so the default is `qk`.

Kernel (`inkling_far_bench 131072 2048`, far tiles of a 2048-token chunk,
incl. the merge and a sync; ABAB): tile split path 17.3-17.6 ms (187-190
TFLOP/s); pipelined `qk` 9.44-9.51 ms (347-349), `h` 9.41-9.47 (348-351);
the barrier version was `qk` 12.4-12.5 ms (263-265), `h` 9.6-9.7 (338-344).
256 tokens at 245760: split 5.35 ms, `qk` 2.27-2.29 (barrier 2.89), `h`
2.22-2.24. ncu of the barrier version (`qk`): tensor pipe 68% busy, barrier
stalls 20% of cycles; (`h`): tensor 56% (HMMA 37%, IMMA 19%), barrier 5%,
math-pipe throttle and fixed-latency waits lead, 35% issue-slot use. Error
against the f16 chained path on random data: rel rms 2.0e-3 (both modes).

End to end (`inkling_bench --sweep --mtp --prefill-chunk 2048 -d
131072,245760 -p 512,2048,8192 -r 2 --fill-piece 32768`, one binary,
`GROUT_INKLING_FAR_I8=0` / `qk` / `h` in the order A1 Q1 H1 H2 Q2 A2), ms:

| kind | tokens @ context | base A1 / A2 | `qk` Q1 / Q2 | `h` H1 / H2 | `qk` | `h` |
| --- | --- | --: | --: | --: | --: | --: |
| fill | 32768 @ 32768 | 3231.1 / 3296.8 | 2916.1 / 2928.9 | 2893.6 / 2889.6 | 1.12x | 1.13x |
| fill | 32768 @ 65536 | 3820.8 / 3898.2 | 3267.5 / 3326.2 | 3216.0 / 3214.0 | 1.17x | 1.20x |
| fill | 32768 @ 98304 | 4410.7 / 4546.3 | 3623.6 / 3720.5 | 3547.6 / 3543.1 | 1.22x | 1.26x |
| append | 512 @ 131584 | 94.0 / 94.5 | 78.2 / 78.6 | 76.1 / 75.9 | 1.20x | 1.24x |
| append | 2048 @ 132096 | 291.4 / 301.5 | 234.1 / 236.4 | 227.3 / 228.0 | 1.26x | 1.30x |
| append | 2048 @ 134144 | 296.3 / 306.2 | 237.7 / 241.0 | 232.0 / 231.5 | 1.26x | 1.30x |
| append | 8192 @ 136192 | 1211.5 / 1250.5 | 968.4 / 1012.9 | 944.9 / 944.3 | 1.24x | 1.30x |
| append | 8192 @ 144384 | 1249.2 / 1279.5 | 992.1 / 1055.3 | 967.3 / 966.3 | 1.24x | 1.31x |
| fill | 32768 @ 152576 | 5400.4 / 5534.1 | 4219.1 / 4351.0 | 4109.7 / 4108.4 | 1.28x | 1.33x |
| fill | 32768 @ 185344 | 5995.1 / 6094.5 | 4592.1 / 4678.8 | 4445.5 / 4448.4 | 1.30x | 1.36x |
| fill | 27648 @ 218112 | 5540.2 / 5679.6 | 4173.8 / 4209.5 | 4029.2 / 4038.3 | 1.34x | 1.39x |
| append | 512 @ 245760 | 129.6 / 133.3 | 96.2 / 98.3 | 94.2 / 93.5 | 1.35x | 1.40x |
| append | 512 @ 246272 | 129.8 / 139.4 | 96.8 / 97.2 | 93.9 / 94.1 | 1.39x | 1.43x |
| append | 2048 @ 246784 | 421.7 / 424.8 | 314.5 / 315.7 | 301.3 / 303.0 | 1.34x | 1.40x |
| append | 2048 @ 248832 | 427.5 / 431.5 | 319.8 / 321.0 | 306.9 / 310.0 | 1.34x | 1.39x |
| append | 8192 @ 250880 | 1735.9 / 1778.8 | 1296.6 / 1312.5 | 1246.9 / 1248.9 | 1.35x | 1.41x |
| append | 8192 @ 259072 | 1772.2 / 1822.9 | 1319.8 / 1330.9 | 1268.3 / 1304.7 | 1.36x | 1.40x |

Cold fill 32K -> 245K (the six pieces): base 28.72 s, qk 23.00 s (1.25x), h 22.24 s (1.29x).
(Pipelined kernel; the first 512 append at 131072 pays ~1 s of one-off
warmup in every run and is left out. A1 / A2 differ by 2-4% in this
session; the barrier version measured `qk` 1.15-1.19x at 131K and 1.23-1.27x
at 245K, `h` as now.)

grout-server agent replay (`scripts/agent_replay.sh`, agent-t1, T=1, grows
to ~200K, `GROUT_PROMPT_TIMING=1`; one binary, env 0 / `qk` / `qk` / 0):
TTFT 23.71 s for 176.1K prefilled tokens (7428 t/s) and 25.62 s / 185.2K
(7230 t/s) off, 21.65 s / 185.2K (8555 t/s) and 20.17 s / 173.7K (8613 t/s)
with `qk`: prefill +17% over a whole session (it mixes depths 0-200K and
includes short appends below the far range). Same with the barrier `h`
kernel earlier: 7277 / 7255 -> 8849 / 8759 t/s (+21%). Wall times vary with
the T=1 replies (78-127 s).

KL (prefill mode, chunk 2048 unless noted; mean, the medians move <10%):

| set | off (tile path) | off, chunk 4096 (noise) | `qk` | `h` |
| --- | --: | --: | --: | --: |
| wt2 16K (fp32 ref) | 2.385e-3 | 2.303e-3 | 2.361e-3 | 2.330e-3 |
| code 16K (fp32 ref) | 4.895e-3 | 5.201e-3 | 5.174e-3 | 5.036e-3 |
| wt2 131K (grout f16-KV chunk-4096 ref) | 1.913e-3 | (~1.8e-3, round 1) | 1.919e-3 | 1.930e-3 |
| rust 131K (grout int8 ref) | 2.256e-3 | 2.822e-3 (1024: 2.780e-3) | 2.675e-3 | 2.566e-3 |

Both modes sit inside the chunk-size noise floor on every set (the rust
reference was made at chunk 2048 by the old path, so `off` there is not a
noise-free baseline: changing only the chunk moves it more than `qk` / `h`
do). The pipelined kernel computes the same values as the barrier version
these KL runs used (same per-warp order; wt2 16K `qk` rechecked). `qk`
passes the lossy-change bar (>20% at 131K-250K, KL within noise) and is the
default; its only loss is Q's int8 rounding (int32 Q K^T is exact, P V as
before).

Tests: `simt_far_i8_matches_host` (tests/inkling_kernels.rs) against a host
emulation of the int8 Q rounding (peaked queries, 2048 tokens at ~20K and a
ragged 300 at ~70K, 1-40 splits, a value channel that flags missed or doubled
tiles): worst rel err 1e-4 (`qk`), 1e-3 (`h`); inkling_kernels, inkling_sessions,
inkling_prefix_cache, inkling_mtp pass with `h` on.

Tried, not kept (barrier version):
- 32 tokens x 3 heads per CTA (6 warps, 2 CTAs per SM, 32-key tiles): `qk`
  +5%, `h` -10%; 64 tokens with 32-key tiles: -6 / -12%.
- One Q scale per row (both channel groups) so a score is two FFMAs: +1-2%,
  ~3% more error. Not kept.
- `fmax` as compare + select compiled to FSETP + FSEL; `max.f32` (FMNMX)
  +2%. The int -> f16 V dequantize via prmt instead of I2F: same speed,
  same bits (kept, fewer instructions).

Leads (ranked):
- `qk` at ~350 TFLOP/s is ~88% of its MMA bound (int8 at 984 + f16 -> f32
  at 248: ~396), so it is done; more needs f16 accumulation, and `h` at the
  same ~350 is only 53% of its bound (~660): it is now limited elsewhere
  (168-register cap, 96 B of spills, fixed-latency waits on the 2-deep IMMA
  chains). A producer warp is not possible (no setmaxnreg on sm_120).
- The near segment still dequantizes 16K keys and runs the f16 tile kernel;
  an int8 near kernel would drop `kv_dequant_kv` entirely (~1-4% of prefill).

## Prefill profile and glue fixes (2026-11-29, `grout-prefill` workspace)

nsys of a 61K prefill (4096 chunks; no host gaps). Per 4096-token chunk at d0,
base -> now (ms): MoE GEMMs 96 -> 96, dense (dequant + cuBLAS) 55 -> 55,
depth_attn 52 -> 22 (`depth_attn_ns`: only the aligned run of valid block
slots, occupancy 2), MoE glue 52 -> 27 (`moe_quant_fp4_rb`, occupancy 2 on
`moe_combine`), kv_conv_cache 33 -> 4 and q_post 31 -> 3 (token-blocked),
msg gate 28 -> 15 (apply reuses split weights over 8 token blocks), attention
30 -> 29, rel_table 13.5, rms_norm 11 -> 9.5, hidden_conv 9. Global attention
at 57K: 23.8 -> 18.8 ms a visit (`attention_prefill_far`: mask- and bias-free
far key tiles, occupancy 2, ~165 TFLOP/s). Total ~411 -> ~295 ms a chunk.

Still open, with estimates (per 4096 chunk at d0, ~295 ms):
- **Relative bias in the attention kernel** (Basalt: an MMA on a 96 x 16 band
  per key tile) instead of a 384 MiB f32 table: rel_table 13 ms plus part of
  the sliding attention; ~15 ms. An f16 table would halve both (numerics TBD).
- **int8 dense GEMMs:** rejected. Rounding the f16 GEMM inputs to per-32
  int8 (what an int8 x int8 GEMM sees) raised prefill KL 1.48e-3 -> 1.62e-3
  (4K) and 2.30e-3 -> 2.67e-3 (16K).
- **GQA-shared attention** (one CTA per kv head, 3 q heads) and a pipelined
  int8-in-smem K/V path for global layers at depth (Basalt ~165 TFLOP/s on a
  PRO 5000); ours is ~165 on the 5090, so maybe 1.2x on 140 ms at 57K.
- **Chunk 2048** is ~4% slower than 4096 (was ~10%): +7 ms MoE GEMMs (64-row
  expert tiles padded, 25% vs 12.5% waste), +5 ms cuBLAS tile choice, +3 ms
  attention, per 4096 tokens. The "cuBLAS" part is +2.1 ms of `q8_dequant`
  (once per chunk, so twice per 4096 tokens) and o_proj on a slower cuBLAS
  kernel (185 vs 215 TFLOP/s, +1.6 ms); see "Prefill dense GEMMs".
- **Dense GEMMs: fused W8A16 / merged q/k/v** (2026-11-29): no f32-exact win
  available (cuBLAS is at the f32-accumulate peak); f16 accumulation is
  not integrated (kernels kept in `inkling_dense_bench`), see "Prefill dense GEMMs".
- **Activation memory at 4096 (~2.6 GiB):** slots 900 MiB (25 f32 slots;
  slots 4-6 unused by this model), rel 384, expert_out 360, MXFP8 planes 278,
  FP4 planes 152, taps 144, qs 102, moe_h 90. Aliasing the MoE buffers with
  the attention-phase ones (rel, qs, ks/vs, q16, attn16, kv_seg: ~650 MiB) as
  Basalt does, and FP4 with MXFP8 planes (never live in the same layer,
  ~150 MiB), would save ~0.8 GiB.

## Prefill dense GEMMs (2026-11-29, `grout-dense` workspace)

Goal was a fused W8A16 GEMM (Q8_0 tiles dequantized in registers feeding f16
tensor-core MMA) plus one merged q/k/v launch. Measured first (nsys, PDL=0,
`-p 16384` at chunk 4096 / 2048, per chunk of 48 layer visits):

| per chunk | 4096 | 2048 |
| --- | --: | --: |
| `q8_dequant` (all dense weights) | 2.1 ms | 2.1 ms |
| cuBLAS q_side 6552x2304 | 28.5 ms (594 us, 208 TFLOP/s) | 14.4 (300 us, 206) |
| cuBLAS o_proj 2304x3072 | 13.0 (270 us, 215) | 7.5 (157 us, 185, `Kernel2`) |
| cuBLAS k/v 1024x2304 (80) | 8.1 (101 us, 191) | 4.1 (51 us, 190) |
| cuBLAS k/v 1056x2304 (16) | 1.8 (113 us, 182, `Kernel2`) | 0.8 (51 us, 200) |

cuBLAS (nvjet `hss` 144x192 / 256x112 / 128x208) already runs at the RTX
5090's f16-input, f32-accumulate tensor rate (~210 TFLOP/s; GeForce parts
accumulate in f32 at half the f16-accumulate rate). The dequant pass is 0.7%
of a chunk. So an f32-exact kernel can save at most the dequant plus some k/v
wave quantization: ~3 ms a 4096 chunk (1%), ~5 ms per 4096 tokens at 2048.

Standalone (`inkling_dense_bench`, L2-warm weights, TFLOP/s; rows 512 / 2048 /
4096; spread between runs ~5%):

| kernel | q_side | k/v 1056 | o_proj | q+k+v 1056 |
| --- | --- | --- | --- | --- |
| cuBLAS f16 (f32 acc) | 210 / 209 / 205 | 121 / 187 / 172 | 160 / 187 / 209 | 188 / 208 / 202 (3 calls) |
| dequant + cuBLAS | 175 / 193 / 196 | 112 / 166 / 170 | 128 / 169 / 196 | |
| fused W8A16 cuTile (best 64x128x64) | - / - / 142 | | | |
| f16 tile GEMM, f32 acc (128x128x32) | 119 / 194 / 196 | 42 / 157 / 153 | 88 / 173 / 172 | |
| hacc 128x128x64 lat4 | 178 / 275 / 271 | 58 / 222 / 230 | 138 / 248 / 245 | 241 / 261 / 258 (merged) |
| hacc 64x128x64 lat4 | 206 / 230 / 231 | 117 / 193 / 193 | 223-236 / 203 / 222 | 197 / - / - (merged) |

- The fused W8A16 kernel (`gemm_w8a16`, bench only) is bit-identical to
  dequant + cuBLAS but 0.5-0.66x its speed: tileiras puts the int8 -> f16
  conversion and scaling between the loads and the MMA. Even the plain f16
  tile GEMM with f32 accumulation tops out at ~200, below cuBLAS. A whole
  cuda-oxide kernel (mma.sync, ldmatrix, cp.async pipeline) would have to
  match cuBLAS at the hardware peak to gain the ~1%; not attempted.
- 128x256 / 256x128 tiles collapse (28-88 TFLOP/s); BK = 128 is slower than 64.
- `unchecked_accesses = true` on the merged kernel cost 17% (the bounds
  facts feed tileiras); it indexes the query weight with `pid.1 + q0` (q0 =
  0 at run time) so the checker does not demand the whole grid axis fit `wq`.
- Merged q/k/v (`gemm_f16_hacc_qkv`: weight tiles split into q, k, v
  segments, each with its own input row block and output) beats three
  launches at 512 rows (241 vs 117-161 TFLOP/s: the k/v launches are 1-2
  waves) and ties them at 2048-4096. One concatenated weight tensor instead
  of three was no better. Graph branches (decode/verify) are unchanged.

**f16 accumulation (measured, not integrated: kernels and the engine switch
were dropped to avoid dead code; `inkling_dense_bench` keeps the kernels and
jj change trynwpux has the engine integration).** `gemm_f16_hacc`
MMAs each 64-wide K step into a zeroed f16 tile and adds it to an f32
accumulator: the f16-accumulate rate (~270 TFLOP/s, 1.3x cuBLAS; all-f16
accumulation ~300). Rounding is RNE, unbiased, rms ~3.3e-4 of the output rms
(about one extra f16 rounding of each output; promoting every 32 instead:
2.5e-4 at 245 TFLOP/s). The trial applied it to q/k/v (merged) and o_proj,
not the unembedding; per-projection KL attribution is below.

KL (prefill, fp32 reference; mean / median):

| | 4K wt2 | 16K wt2 c4096 | 16K wt2 c2048 | 16K code c4096 | 16K code c2048 |
| --- | --- | --- | --- | --- | --- |
| cuBLAS | 1.476e-3 / 6.14e-4 | 2.305e-3 / 7.19e-4 | 2.362e-3 / 7.31e-4 | 4.946e-3 / 3.52e-5 | 4.961e-3 / 3.48e-5 |
| hacc | 1.696e-3 / 6.63e-4 | 2.527e-3 / 7.22e-4 | 2.337e-3 / 7.08e-4 | 5.183e-3 / 3.72e-5 | 5.313e-3 / 3.53e-5 |

Noise control: cuBLAS at chunk 2048 scores 1.571e-3 on the 4K set (vs
1.476e-3 at 4096), so single 4K numbers move by ~0.1e-3 from rounding order
alone. Attribution on 4K: hacc on q only 1.566e-3, k/v only 1.512e-3, o_proj
only 1.505e-3. Means rise 5-15% (3 of the 4 16K cells, all of 4K), medians
barely move: the same order as the int8 activations that were rejected, so
hacc is not the default.

Whole prefill, interleaved A/B (`inkling_bench -p 512,4096 -n 0 -d
0,16384,57344 -r 3`, 3 rounds, t/s mean [min-max]):

| chunk | test | cuBLAS | hacc (merged q/k/v) | delta |
| --: | --- | --- | --- | --: |
| 4096 | pp4096 | 14166 [14040-14240] | 14638 [14433-14816] | +3.3% |
| 4096 | pp4096 @ d16384 | 12364 [12293-12466] | 12526 [12356-12613] | +1.3% |
| 4096 | pp4096 @ d57344 | 9257 [9082-9479] | 9410 [9372-9445] | +1.7% |
| 4096 | pp512 | 9476 [9418-9516] | 9507 [9386-9624] | +0.3% |
| 4096 | pp512 @ d16384 | 7690 [7461-7806] | 7818 [7733-7890] | +1.7% |
| 4096 | pp512 @ d57344 | 5783 [5716-5903] | 5848 [5783-5903] | +1.1% |
| 2048 | pp4096 | 13457 [13192-13595] | 13960 [13814-14051] | +3.7% |
| 2048 | pp4096 @ d16384 | 11652 [11427-11773] | 12022 [11857-12112] | +3.2% |
| 2048 | pp4096 @ d57344 | 8853 [8677-8945] | 9053 [8901-9131] | +2.3% |
| 2048 | pp512 | 9395 [9203-9526] | 9518 [9451-9577] | +1.3% |
| 2048 | pp512 @ d16384 | 7716 [7535-7821] | 7752 [7560-7868] | +0.5% |
| 2048 | pp512 @ d57344 | 5745 [5528-5854] | 5810 [5741-5868] | +1.1% |

Run-to-run spread on this desktop is 1-3% (one run of each pair moved 5%), so
only the pp4096 rows are clearly above noise: hacc buys ~2-4% of prefill,
~9 ms of the ~50 ms of dense GEMMs a 4096 chunk. An earlier round with
separate (unmerged) hacc launches was 4-7% *slower* at pp512 (k/v and o_proj
at 512 rows on 128-row tiles: 1-2 waves); merged q/k/v plus 64-row tiles for
single launches at <= 512 rows fix that (the table above predates the
64-row rule; with it, pp512 ABAB 9386 / 9232 -> 9645 / 9286, noise +-3%). 128K prefill (`-p 131072`, chunk 4096, ABAB): cuBLAS 9159 / 9075 t/s, hacc
9276 / 9202 (+1.3%; global attention dominates at depth).

Gates (default path: cuBLAS, bit-identical to before): inkling_kernels 14/14
(new `dense_hacc_matches_host_and_merged_matches_single`), inkling_mtp 5/5
(speculative_sampling 15/18; with hacc also 5/5 at 13/18), inkling_sessions
5/5, inkling_prefix_cache 2/2.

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

# prefill at depth in one session (fill pieces timed, then appends at each
# depth; --mtp loads the draft head as the server does). GROUT_BENCH_PROFILE=1
# brackets the deepest depth's appends for nsys --capture-range=cudaProfilerApi.
GROUT_JIT_PREWARM=0 gpu-run -m sweep -M 14 -- ./target/release/inkling_bench --sweep --mtp \
  --prefill-chunk 2048 -d 65536,131072,245760 -p 256,2048,8192 -r 1 --fill-piece 32768
# far attention alone (int8 cache segments, split-K vs chained):
cargo run --release --example inkling_far_bench -- 245760 2048 0,1,2,3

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

## Image input (`--image`, 2026-12-02)

`grout-server --image` loads the vision tower (`src/inkling/vision.rs`
preprocessing, `vision_encoder.rs` forward, `vision_kernels.rs` glue) and
injects its output into the prefill. Implemented by inkling-2-mini itself
from a phased plan (jj changes `vision phase 1` .. `phase 5 follow-up`),
then reviewed and fixed.

The model (transformers `models/inkling2/modeling_inkling2.py`
`Inkling2Vision*`, `image_processing_inkling2.py`, `vision_utils.py`; the
Python code wins over this summary):
- 23-layer pre-LN ViT, D 1024, 16x64 heads, exact (erf) GELU MLP 4096,
  LayerNorm eps 1e-5, layer scale `ls_1` / `ls_2` gamma, no final norm;
  318M params, 0.6 GiB as f16. `pre_layernorm` replaces the stream.
- Preprocessing: alpha composited on an 8-px checkerboard (204/153); pad to
  multiples of 40 px with -1 on the 0..255 scale, then `2v/255 - 1`. One LM
  token per 40x40 tile, raster order; its 4 20x20 patches are consecutive
  (block-major: (0,0), (0,1), (1,0), (1,1)), each flattened (py, px, c).
  The reference never resizes; grout downscales (CatmullRom) to fit
  `GROUT_IMAGE_MAX_TOKENS`.
- Row 0 is the class token (`class_embedding + cls_position_embedding`).
  Patch positions: bilinear resample of the 32x32 learned grid
  (align_corners=False, clamped). Rope: 2D axial, theta 10000, 32 pairs,
  width pairs first, patches 1-indexed, class at (0, 0); q and k only.
- Merger: drop the class row, view `[P, 1024]` as `[N, 4096]`,
  `gelu(z @ proj_in^T) @ proj_out^T` -> `[N, 2304]`, no biases.
- LM side: the template emits one placeholder (id 200054) per image; the
  server repeats it N times. Those rows of the residual stream are replaced
  by the image rows, which skip `embed_norm`. Positions stay 1D.

Validation (`scripts/inkling_vision_reference.py`: CPU float32 reference
with the real processor and `strict=True` loading of only `model.visual.*`;
golden files in `~/.cache/grout/vision_ref/`):
- `tests/inkling_vision.rs` `encode_golden` (ignored): pooler rel-L2
  1.2e-3 / 1.06e-3 / 1.8e-3 on small / alpha / medium, min row cosine
  >= 0.99994; per-layer rel-L2 <= 6.5e-4, growing smoothly (rounding).
  `fmha_prefill_causal_mapped` with CAUSAL=0: max abs error <= 3.5e-4 at
  S = 5 / 64 / 77 / 769.
- `examples/inkling_image_check.rs --embeds-from`: teacher-forced against
  the reference embeddings, mean KL 1e-5, same top-1 at all 16 steps.
- At the 1024-token cap (S = 4097) a prompt takes 0.13 s. The encoder's
  weights take 0.60 GiB, allocated before the KV caches. Its activations
  (299 MiB at the cap) are placed in the engine's idle scratch
  (`InklingEngine::idle_scratch`: `expert_out`, the MoE hidden plane, the
  attention-side projection buffers; 0 MiB of own allocation at chunk 4096
  and 2048). With `--deterministic`, text answers after image requests are
  byte-identical to a text-only server at both chunk sizes.

Bugs found in review (fixed):
- `reset()` cleared the request's pending images. `resume` resets when a
  changed image has no snapshot before it, so the prompt was prefilled with
  raw placeholder rows and the model described an imaginary image. Seen only
  with two different images in one server process.
- The cuBLAS handle cache held one stream per thread. The engine thread
  alternates the encoder's stream and its own, so each image request leaked
  two handles with their workspaces (128 MiB per request). Now per stream.
- JIT prewarm: entries recorded under the root `kernels` module before the
  vision module got its own name failed every start ("Undefined function")
  and were never dropped, since the module's source hash didn't change.
  `record` now drops entries that failed to compile in this process.
- Every request re-decoded and re-encoded every image in its history. The
  HTTP side now reads only image headers (grid and hash); the worker asks
  `resume_point` where the prefill will start and decodes / encodes only
  the images that end past it (`ImageSpan::embeds` is `None` otherwise, and
  prefill fails rather than inject nothing if it was wrong).

## Long-context decode / verify attention (2026-11-30, `GROUT_INKLING_SIMT_ATTN`, `GROUT_INKLING_SPARSE`)

Workspace `grout-longdecode`. Kernels in `oxide-kernels/src/attn.rs`, host
side `src/inkling/simt_attn.rs`, tests `tests/inkling_kernels.rs`
(`simt_attn_*`). Measured with `examples/inkling_verify_bench.rs` (now
`CHUNK=` and one incremental fill for ascending depths: a 280K run costs
one fill, not one per depth).

Before (2026-11-30 baseline build, chunk 2048, ms per round, r1 = plain
step): 2.6K 4.57; 65K 5.61; 131K 6.54; 200K 7.54; 280K 8.69. Plain decode
grew 14.9 ns per token of context, i.e. the global attention read its
16.5 KiB/token of int8 KV at ~1.1 TB/s; nsys at 200K: 3.04 ms of a 7.5 ms
step in `attention_split_grouped` (8 launches, 0.38 ms each), and verify
was much worse: 16 rows 1.06 ms per launch (8.5 ms of a 24 ms round), the
`BM = 64` tile kernel compute-bound. `GROUT_INKLING_ATTN_SPLITS` 16/64
moved plain steps -1..-6% only.

What changed (all whole cuda-oxide kernels, PTX embedded by build.rs):
- `attn_decode_i8` replaces `attention_split_grouped` for int8 global
  caches (decode and 2-16-row verify). CTA = (16-row tile, key split, KV
  head), 4 warps on interleaved 16-key blocks, each with its own online
  softmax (base 2), merged in shared memory; same partials, so the tile
  `attention_merge_grouped` is unchanged. QK^T and PV on `mma.sync
  m16n8k16` with the int8 codes converted to f16 exactly (`prmt` +
  `sub.f16x2`); the k index inside each MMA is permuted so each lane loads
  16 contiguous key bytes per scale group; one f32 accumulator per
  64-channel group, so the K scales multiply f32 dot products (no f16
  rounding of `code * scale` as in the tile dequant); the V scale is
  folded into P (two A fragments, one per group; the PV output channels
  are permuted so tiles 0-7 / 8-15 use one group each). Blocks more than
  `rel_extent` before the first query skip every mask and bias lookup. The
  next block's K / V / scales are loaded before the current one is used,
  and with PDL the first block (old keys only) before
  `griddepcontrol.wait`.
- `attn_decode_f16`: the same for f16 caches (sliding-window rings, the
  `--kv-dtype f16` global caches) and, in draft mode, the DSpark block
  attention (`draft_attn_split`'s semantics and partial layout: every row
  sees `[max(p - window, 0), p + 8)`; one CTA per KV head instead of one
  per query head, so each key is read once rather than three times).
- `GROUT_INKLING_SIMT_ATTN` = comma list of `i8`, `f16`, `draft` (default
  see below; `0` = the tile kernels).
- Block-sparse (lossy, opt-in `GROUT_INKLING_SPARSE=<budget>[,<local>]`,
  Quest-style): `ksum_update` keeps per 64-key block the channel max / min
  of the dequantized keys (`[kv_heads, blocks, 256]` f16 per global cache,
  refreshed for the blocks every forward call writes, prefill included);
  per decode / verify call `sparse_score` bounds each far block's score
  (`sum_c max(q_c max_c, q_c min_c)`, max over the KV head's query rows)
  and `sparse_select` (one CTA per KV head, radix select in shared memory)
  lists the top `budget` blocks plus the last `local` blocks (dense when
  there are no more than that); `attn_decode_i8` walks the list. Far blocks
  past 8192 (512K keys) are not ranked. Memory: 8 B per token per global
  cache (~154 MB at 300K for the 8 caches).

Defaults: `GROUT_INKLING_SIMT_ATTN=i8` only (with the PTX). The f16
sliding-window kernel (`f16`) and the DSpark draft mode (`draft`) are
correct (tests) but measured slower than the tile kernels, so they are
opt-in: at 2.6K `i8,f16,draft` vs `i8` r1 4.60 vs 4.56, r8 10.58 vs 10.48;
at 280K r2 (drafted) 10.90 vs 10.45 and `i8,draft` alone r2 10.86 vs
10.45 ms. (Draft mode: every CTA runs 3 row tiles for the 16 padded block
rows, and the f16 loop issues the next block's loads only after QK^T / PV:
no full prefetch at 242 registers.) A fused split merge (the last CTA of
each KV head merging the splits, no `attention_merge_grouped` launch) lost
too (r1 +0.10, r4 +0.3 ms at 2.6K: the merge runs serially at the end of
the kernel) and was removed.

Results (interleaved A B A, `inkling_verify_bench` chunk 2048, 20 rounds,
medians in ms; second pass of the new build within 0.05 ms of the first):

| ctx | build | r1 (plain) | r2 | r4 | r8 | r16 |
|---|---|--:|--:|--:|--:|--:|
| 2.6K | base | 4.57 | 6.26 | 7.86 | 10.46 | 14.13 |
| 2.6K | new | 4.55 | 6.24 | 7.85 | 10.48 | 14.00 |
| 65K | base | 5.62 | 7.81 | 9.73 | 13.41 | 18.78 |
| 65K | new | 5.24 | 7.46 | 9.43 | 12.89 | 16.96 |
| 131K | base | 6.57 | 9.01 | 10.88 | 14.88 | 21.51 |
| 131K | new | 5.89 | 8.36 | 10.23 | 13.86 | 17.96 |
| 200K | base | 7.55 | 10.15 | 11.93 | 16.15 | 24.14 |
| 200K | new | 6.61 | 9.22 | 11.02 | 14.68 | 18.95 |
| 280K | base | 8.73 | 11.69 | 13.44 | 18.16 | 27.10 |
| 280K | new | 7.45 | 10.43 | 12.14 | 16.08 | 19.70 |

Plain decode: +7% t/s at 65K, +12% at 131K (152 -> 170 t/s), +14% at 200K,
+17% at 280K (115 -> 134 t/s); verify rounds -4..-11% (2-8 rows) and
-10..-27% (16 rows). The plain step now grows 10.4 ns per token of
context (was 14.9): the global attention reads its KV at ~1.6 TB/s (nsys
at 200K: 0.267 ms per launch, was 0.38; a 16-row verify 0.37 ms, was
1.06). Short contexts are unchanged. `GROUT_INKLING_ATTN_SPLITS` 16/64 on
the old kernel moved plain steps by 1-6% only.

KL (lossless check, int8 KV default, `inkling_kld`, chunk 2048; KL mean /
top-1): 16K wikitext vs fp32, decode from 12288, 4096 steps: base 3.359e-3
/ 98.19%, new 3.374e-3 / 98.02%; verify mode 3.442e-3 / 98.00% vs
3.401e-3 / 98.02%; 128K wikitext vs grout's f16-KV prefill reference,
decode from 126976, 4096 steps: 1.495e-3 / 98.02% vs 1.518e-3 / 98.05%.
All within run-to-run noise (rounding order only: the int8 kernel
multiplies the K scale into f32 dot products instead of rounding `code *
scale` to f16). Tests: `inkling_kernels` (16, incl. `simt_attn_i8`,
`_draft`, `_sparse`), `inkling_mtp` (5), `inkling_sessions` (5) pass.

`FIXED_MS` (deterministic draft policy) re-baked with the new kernel.

Block-sparse (`GROUT_INKLING_SPARSE`, opt-in, lossy). Speed (with the f16 /
draft kernels on, so compare with that build: r1 4.60 / 5.94 / 7.49):
budget 64 + local 32 blocks, r1 4.65 at 2.6K, 4.76 at 131K, 4.84 ms at
280K (+54% plain t/s over the dense new kernel at 280K, +24% at 131K);
drafted rounds r2 7.52 / 8.28 ms at 131K / 280K (the DSpark draft's own
global attention is then the largest depth cost). But the accuracy cost is
large: 128K wikitext decode KL 1.518e-3 (dense) -> 3.17e-2 / top-1 91.2%
(budget 64) and 1.30e-2 / 94.4% (budget 256 = 16K keys + 2K local).
On Rust code (new reference `../hf_models/kld/rust_131k_grout_int8_k128.safetensors`,
grout's own int8 prefill over `../hf_models/corpora/rust_long.txt`, decode
from 126976, 4096 steps): dense base 3.359e-3 / 98.63%, dense new
3.593e-3 / 98.73%, budget 64 6.05e-2 / 93.97%, budget 256 1.83e-2 /
96.34%.
Not recommended as is; kept behind the toggle for further work (better
selection than the channel max / min bound with GQA max, e.g. per-head
selection, larger blocks budget, or a learned / landmark score).
Round 2 (next section) found the reason: the global layers' attention is
too diffuse for any block selection to meet the KL bar with a speedup.



## Accurate sparse / approximate global attention at 128K-300K (2026-11-30 round 2, `grout-longdecode`, agent G)

Goal: >20% faster decode / verify at 200-300K with KL within ~25% of dense
and top-1 within ~0.3 points (128K wikitext and Rust code). **Result: not
reachable on this model; nothing shipped as a default.** The global
layers' attention is too diffuse for block selection, and even the best
precision-reduction scheme tops out below the speed bar at the KL bar.

Tooling (kept):
- `examples/inkling_attn_dump.rs` + `InklingEngine::attn_dump_begin` /
  `attn_dump_take` / `global_cache`: feeds a reference's tokens, then
  records the last 64 rows' queries (as the attention kernel sees them),
  sink logits and relative bias for all 8 global visits, plus the 8 int8
  caches, as `.npy` (128K: 2.2 GB; keep it under `target/`).
- `scripts/sparse_attn_analysis.py` (selectors vs dense: missed mass and
  relative output error per budget; adaptive block counts),
  `scripts/sparse_attn_heads.py` (per visit / KV head),
  `scripts/sparse_attn_precision.py` (high-nibble precision for low-weight
  tiles), `scripts/sparse_attn_reuse.py` (exact-tile set from the previous
  step).
- Calibration: across Quest budgets and the precision emulation, grout's
  KL increase over dense is ~1x the square of the mean relative output
  error of the global attention (err 4.8e-2 -> +2.0e-3, Quest err 1.0e-1 ->
  +1.15e-2, 1.7e-1 -> +3.0e-2; the 67% runs below suggest up to ~2x). The
  KL bar (+25% of 1.6e-3 on wikitext) is therefore err <~ 1.5-2e-2, and
  top-1 is the tighter limit (Quest 67%: -0.76 points at +0.84e-3 KL).

What the dumps show (128K wikitext / Rust, 196K wikitext; 64 decode rows):
- Far attention (older than the last 32 tiles) holds 44% (wikitext) / 48%
  (Rust) of each head's mass on average (p90 81-85%); sinks ~1.5%.
- Heads split into sharp ones (effective keys 3-500, |q| ~ 25-29) and
  diffuse ones (5K-83K effective keys over 129K, |q| ~ 5-15, score std
  0.8-2.5: near-uniform averaging over the whole context). Every KV head of
  layers 5 and 23 has a diffuse query head; layers 11/17 are sharper but
  still mixed. GQA means one diffuse head forces the KV head to be read.
- Oracle (exact block masses, union over the 3 query heads) blocks needed
  so the missed far mass is < 1e-2: 59% of far blocks at 128K wikitext,
  62% Rust, 55% at 196K; < 1e-3: 80% / 85% / 77%. Per KV head the best
  case is 10% (eps 1e-2) / 30% (1e-3).
- Output error by selector (mean over visits / rows, local 32 tiles):

  | ctx, corpus | selector | 25% of far blocks | 50% | 67-76% |
  |---|---|--:|--:|--:|
  | 128K wt | Quest (GQA max) | 6.7e-2 | | |
  | 128K wt | oracle | 3.3e-2 | | |
  | 128K Rust | Quest | 1.67e-1 (12%) | 4.4e-2 | 1.4e-2 (76%) |
  | 128K Rust | oracle | 7.4e-2 (12%) | 1.3e-2 | 3.1e-3 (76%) |
  | 196K wt | Quest | 4.1e-2 (34%) | | 1.2e-2 (67%) |
  | 196K wt | oracle | 1.9e-2 (34%) | | 4.2e-3 (67%) |

  Per-head selection variants (sum of per-head exp bounds instead of GQA
  max, centroid scores) were within 10% of Quest. Block-mean V for the
  dropped blocks (with exact masses) did not help (3.21e-2 vs 3.27e-2 at
  512): within a block the weights correlate with V.
  So a selector must keep roughly 2/3 of the blocks to meet the bar: at
  most ~1/3 of the attention bytes saved.
- Precision instead of selection: tiles whose weight is low read only the
  high nibble of the int8 codes (`16 (c >> 4) + 8`, i.e. int4), tiles with
  a weight above tau (relative to the full softmax sum) the full codes.
  Two-pass (approximate scores first): tau 1e-3 -> 3-5% of tiles exact,
  err 1.1-2.0e-2 (128K, row-dependent; 1.6e-2 at 196K), ~56% of the bytes;
  tau 1e-4 -> 16-22% exact, err 4-7e-3, ~68% of the bytes. Using the
  previous step's exact set (one pass) costs ~1.5x the error. Without
  exact tiles (all far tiles at 4 bits) err 4.8e-2.

KL and speed (inkling_kld decode from 126976, 4096 steps, chunk 2048;
`inkling_verify_bench` chunk 2048, 20 rounds, medians in ms; this build's
dense numbers, which moved a little with the round-2 integration: 128K
wikitext 1.604e-3 / 97.83% (round 1: 1.518e-3 / 98.05%), Rust 3.433e-3 /
98.32% (round 1: 3.593e-3 / 98.73%)). Bar: wikitext <= 2.0e-3 / >= 97.53%,
Rust <= 4.3e-3 / >= 98.02%:

| setting | wt KL / top-1 | Rust KL / top-1 | r1 131K | r1 200K | r1 280K | r2 280K |
|---|--:|--:|--:|--:|--:|--:|
| dense | 1.604e-3 / 97.83% | 3.433e-3 / 98.32% | 5.32 | 6.05 | 6.85 | 10.24 |
| Quest 67% of far blocks (`GROUT_INKLING_SPARSE=67%`) | 2.441e-3 / 97.07% | 4.631e-3 / 98.12% | 5.04 | 5.61 | 6.20 | 9.58 |
| Quest 50% | 3.483e-3 / 97.10% | | 4.81 | 5.23 | 5.70 | 9.08 |
| far tiles high nibble K+V (`GROUT_INKLING_HI_EMU=3`) | 3.537e-3 / 96.88% | 6.939e-3 / 98.15% | | | | |
| ... K only (`=1`) | 2.994e-3 / 97.27% | | | | | |
| ... V only (`=2`) | 2.392e-3 / 97.39% | | | | | |
| half of each far row read (`=4`, timing bound for any 4-bit far scheme) | (wrong values) | | 4.77 | 5.19 | 5.60 | 8.98 |

(dense r1 is the mean of two runs, 0.03-0.05 ms apart.) Quest at 67% is
+10% plain t/s at 280K (+8% at 200K, +6% drafted r2) for +52% / +35% KL;
at 50% +20% / +16% / +13% for 2.2x the dense KL. The `=4` row is
the ceiling of every precision scheme that reads 4 bits for far tiles
(+22% plain t/s at 280K, +17% at 200K, +12% at 131K, +14% for drafted r2
rounds at 280K) and its accuracy is far off the bar; the accurate two-pass
variant would read ~56-68% of the bytes plus a selection pass, i.e. at
most ~+13-17% at 280K, and needs the int8 cache stored as nibble planes
(every int8 reader changes: `kv_conv_cache`, the prefill segment dequant,
the tile fallback). Not pursued.

Draft side (lossless, tried and removed): limiting the DSpark draft's
global layer to the last 8192 keys (only acceptance can change). Teacher-
forced on the Rust corpus at 32K (`generate_ids` with a spec reference),
tok/round 3.88 -> 3.58 and decode 297.6 -> 291.8 t/s; at 64K / 129K this
corpus ran mostly plain steps (18 drafted rounds per 1024 tokens either
way), so no gain could be shown and the toggle was dropped.

Changes kept (all off by default; the dense default path is unchanged,
ABBA below): the dump hook and example, `GROUT_INKLING_SPARSE=<pct>%`
(fractional budgets, `sparse_select`'s new `budget_frac`), and the
study-only `GROUT_INKLING_HI_EMU` emulation in `attn_decode_i8` (two extra
kernel arguments, one compare per 16-key block when off).
Default path ABBA (`inkling_verify_bench` chunk 2048, base-r2 / this
build / base-r2 / this build, ms): 2.6K r1 3.97 / 3.96 / 3.96 / 3.95; 131K
r1 5.31 / 5.31 / 5.33 / 5.31, r4 9.70 / 9.69 / 9.67 / 9.64; 280K r1 6.88 /
6.87 / 6.87 / 6.87, r2 10.23 / 10.22 / 10.18 / 10.18 (no change). Tests:
`inkling_kernels` (18, incl. `simt_attn_i8` / `_draft` / `_sparse`) pass.

Leads, ranked (none reaches the >20% / KL bar on its own):
1. Nibble-planar int8 caches + two-pass importance-adaptive precision
   (above): ~+13-17% plain at 280K at err ~1-2e-2 (KL bar borderline);
   invasive.
2. Draft-side approximation (int8 draft global KV, a window): lossless for
   the output, but the 8K window lost acceptance at 32K and the deeper
   test was inconclusive (above).
3. Selection reuse across steps / verify-row unions: moot while a selector
   must keep ~2/3 of the blocks.


## Engine and server for agent loops (2026-11-30, `grout-engine` workspace)

Replay benchmark: `scripts/agent_replay.py` drives grout-server's OpenAI API
like pi's openai-completions provider (streaming + include_usage, pi's
system prompt and read/bash/edit/write tool declarations, assistant messages
sent back with `reasoning_content` and JSON-string tool arguments, every
tool call answered). Tool results are 200-20000 tokens (log-uniform) of repo
files, grep output, diffs, cargo JSON diagnostics and test logs, from a
fixed jj revision and a fixed seed, so the context grows the same way each
run until `--target` (default 200K); only the model's replies vary. Also
`--scenario chat`, `--retry-every N` (same request twice),
`--abort-every N` (ask for a long verbatim copy, drop the connection after
`--abort-after` deltas, steer with a user message; pi drops aborted
assistant messages). Per turn: prompt / cached / new tokens, prefix-cache
misses, TTFT, decode t/s, the server's SpecStats line; JSON report.
`scripts/agent_replay.sh OUTDIR [NAME:ARGS...]` starts the server as run.sh
does (300K, chunk 2048), runs scenarios, stops it, with startup and
scenario timeouts; run it under one `gpu-run`. The server logs host time per
request (`grout-server: host: parse / render / encode / queue / output
parse`) and, when a prompt leaves the cached history early, the tokens on
both sides (`prompt leaves the cached history at token ...`).

Where the time goes (baseline, T=1, template default effort, 33 turns to
205K, RTX 5090 with other agents' idle processes): wall 116 s = TTFT 30.6 s
(26%) + decode 83.7 s (72%); 185K tokens prefilled at 6.1K t/s, 20.2K
generated at 241 t/s. Greedy loops on repeated tool calls (82-token turns),
so it is 70% TTFT. Chat (8 turns to 20K): 92% decode, TTFT 30-60 ms.
- Speculation pays at every depth: DSpark rounds 8.5 ms (10K) -> 12.1 ms
  (200K) for 2.2-2.7 tokens at T=1, plain steps 4.8 -> 7.7 ms (~1.4x at
  200K). MTP is on at 300K (1.1 GiB free after warmup). Round host
  overhead is small: measured ms/round matches `FIXED_MS` GPU times.
- Prefix cache: 0 misses in 70 normal turns (pi-style reasoning round trip
  is exact); one natural miss in ~130 turns (a 2828-token reply re-rendered
  differently from its first token). Retries and aborts were the problem:
  a snapshot was dropped once ~t_max (2048) tokens were written past it, so
  an abort or a retry after a long reply re-prefilled everything (76K
  tokens / 7.6 s in the replay; ~40 s at 200K).
- Host per request: JSON parse 0.3-1 ms, template render 0.3-6 ms, output
  parse + detokenize 0.5-3 ms per reply, queue 0.1 ms; tokenizer encode of
  the whole prompt 9 ms at 5K, 40 ms at 52K, 65-70 ms at 130K, 90-155 ms at
  190-205K (2.1 s per 200K session, ~7% of TTFT, more than the GPU prefill
  of a short tool result).
- First long prompt after every start paid 0.63 s of cuTile frontend
  (`attention_prefill` / `_far` 64x64 specializations never recorded: the
  server records the JIT manifest only after warmup, and is stopped by a
  signal, so record-on-drop never runs). Turn-0 TTFT 1.24 s -> 0.40 s.

Changes (all on by default, lossless):
- Segment-cached prompt encoding (`src/server/encoder.rs`): the tokenizer
  splits at special tokens and encodes the pieces independently, so only
  segments not in the previous prompt are encoded (new ones in parallel).
  Tests: incremental == full encode (growing conversation, edits, look-alike
  specials, unicode) and the transformers reference ids for every template
  case. Encode 90-155 ms -> 0.4-27 ms at 200K (27 ms = a new ~20K-token tool
  result); 2.1 -> 0.3 s per session. `GROUT_SERVER_SEGMENT_ENCODE=0` off.
- Prefill t/s seen by the client (prefilled / TTFT, includes host time),
  agent-t1 ABBA: baseline 6273 / 6472, new 6576 / 6694 (+4.1%; A-A spread
  3%). Decode unchanged within T=1 run variance (251/249 vs 244/248).
- Snapshot ring backups (engine.rs `backup_snapshot`): before the sliding
  rings (target and draft) overwrite rows a prefix snapshot needs, those
  rows (`window` positions, ~165 MiB) are copied to pinned host memory
  (2D copies on the stream, ~7 ms once per snapshot) and restored on
  resume. The newest 2 backed-up snapshots are kept
  (`GROUT_INKLING_SNAPSHOT_BACKUPS`, 0 = old behavior); ~330 MiB pinned host
  memory. Tests (`inkling_sessions`): resume past the wrap and a retry
  match a replay bit for bit; draft-ring sessions with a long reply then an
  abort match full draft caches exactly. Replay: retry TTFT 7.8 s -> 3.1 s
  (resumes at the previous turn's snapshot, 76K -> 26K re-prefilled);
  aborts after long replies (>2048 tokens) 0.97-1.15 s full re-prefills at
  12-14K -> 0.07-0.11 s; the natural 2828-token miss resumed at the prompt
  end instead of re-prefilling 58K.
- JIT manifest recorded after any request that compiled kernels.
- Overlapped MTP feed (`feed_with_draft_context`): with the draft loaded,
  `feed` synced after every chunk and every draft-context write; now all
  are enqueued back to back like the plain feed. Bit-identical (test);
  +0.6% prefill t/s (7880/7899 -> 7929/7936, appends >= 2048 tokens), i.e.
  host enqueue was already mostly hidden. `GROUT_INKLING_FEED_SYNC=1` old.
- CUDA init race: the JIT prewarm thread and `InklingEngine::load` both
  called `Context::new(0)` (primary context retain) at once and deadlocked
  server startup now and then; the prewarm now retains it on the caller's
  thread before spawning. `agent_replay.sh` gives up after 150 s.
- `finish_reason` is `length` for a reply cut off inside a tool call.

Short appends are host-launch-bound (`GROUT_PROMPT_TIMING=1` prints
resume / feed / snapshot times and the feed's host enqueue time): a
21-token tool result at 15K context spends 26.8 ms enqueueing launches and
38 ms in all (16 tokens at position 0: 7.6 of 20 ms); 300-1300-token
appends at 27-30K: 38-75 ms enqueue of 66-131 ms. Long chunks enqueue at
GPU speed (the launch queue fills). The int8 global caches' segmented
prefill attention adds launches per 4K-key segment, so this grows with
depth (462 tokens at 189K took 160 ms). Prefill-path work, for whoever
owns it: fewer launches per segment, or graphs for short chunks. (Round 2
measured these GPU-bound: the GPU idles 0.5-3% of an append; see "Short
prefill chunks".)

pi end to end (pi 0.x, `PI_CODING_AGENT_DIR` recipe, T=1 server default,
thinking medium): read two files, edit one, bash `wc -l`: correct results,
every turn appended to the cache (the second `pi -p` session starts over:
no snapshot at the end of the shared system prompt + tools, 1.7K tokens).

Not done / leads (each < 3% of an agent session here):
- Snapshot at the end of the shared prefix (system prompt + tool
  declarations) so new sessions / sub-agents start warm (1.7K tokens for
  pi; more with big AGENTS.md files). Done in round 3 ("grout-server
  latency polish").
- Free exact retries: snapshot at `len - 1` (one extra t=1 forward per
  request, ~8 ms at 200K) would make a retry ~free instead of re-feeding
  the last turn.
- Backups could be taken eagerly on a side stream right after the
  snapshot (hides the ~7 ms copy); not measurable here. Done in round 3,
  at the end of the reply instead (right after the snapshot it delays the
  generation's readbacks).
- Round host syncs (`upload_spec` sync + two pageable D2H readbacks): GPU
  idle ~50-100 us per 9-12 ms round.
- Jump-forward of tool-call scaffolding: DSpark already drafts it at high
  acceptance; ~2-3 rounds per turn.
- Gumbel-coupled drafting vs Leviathan rejection at T=1: the Gumbel-max
  coupling's match probability is within a few % of 1 - TV on small worked
  examples, so not pursued.

## grout-server latency polish (2026-11-30 round 3, `grout-latency`, agent J)

Scope: end-to-end latency of grout-server for agent loops (pi, T=1) and
chat; engine scheduling, snapshots, server code. All changes lossless (no
kernel or numerics change; outputs identical to a replay of the same feed
split), on by default, each with an env switch.

Done:
- **Pinned shared-prefix snapshot** (`GROUT_SERVER_PREFIX_SNAPSHOT`,
  `InklingEngine::set_prefix_mark`): the server marks where a prompt's
  leading system messages (system prompt, `tool_declare`, effort) end
  (`SpecialTokens::system_prefix_len`); when a prefill crosses the mark
  from >= 512 tokens before it (`PREFIX_MARK_MIN`), it stops there for a
  snapshot flagged `pinned`: outside the `MAX_SNAPSHOTS` count and the
  ring-backup limit, kept until a prompt diverges before it. A new session
  of the same client (a second `pi -p`, a sub-agent) then resumes at the
  mark instead of position 0. Replay (system prompt 4787 tokens, 3 short
  sessions per server, ABBA): turn-0 TTFT of sessions 2-3 0.40 s -> 0.05 s
  (70 tokens fed); the first session's first prefill costs one extra
  chunk, 0.44 / 0.45 -> 0.50 / 0.51 s TTFT. pi end to end (1729-token
  prefix): the second session feeds 43 tokens at 1729 (36 ms) instead of
  1772 from 0. Test `session_prefix_snapshot_starts_new_sessions_warm`
  (long session past several wraps, then a new session: same tokens,
  rounds and accepted drafts as from a reset engine, deterministic MTP).
- **Eager ring backups** (`GROUT_INKLING_EAGER_BACKUP`,
  `InklingEngine::eager_backup`, called by the server worker after the
  reply's `Done`): the newest and the pinned snapshot's sliding-ring rows
  (~165 MiB) are copied to pinned host memory on a side stream while the
  client works; when the next prefill wraps the rings past them,
  `backup_snapshot` promotes the copy (the main stream waits on its event)
  instead of stopping for a ~5-7 ms copy. Greedy `--deterministic` replay to
  60K, identical prompts in all 4 servers (off / on / on / off), ms per
  prompt: 2684-token append 245.9 / 245.6 -> 241.0 / 240.6, 4209: 404.3 /
  405.1 -> 398.7 / 398.7, 4031: 420.1 / 418.9 -> 415.5 / 415.3, 2412: 286.4
  / 285.6 -> 280.9 / 281.3, 22275: 2519.9 / 2520.3 -> 2514.3 / 2516.7;
  appends that don't wrap unchanged. A first version copied right after
  the prompt's snapshot: that put 3.2 ms on every TTFT (the first
  readback, `next_token`, queued behind the 165 MiB D2H on the one D2H
  copy engine), so the copy now waits for the end of the reply. Up to one
  more ~165 MiB pinned buffer (plus the pinned snapshot's, smaller when
  the prefix is under the window); the first calls allocate them (tens of
  ms after the reply, off the critical path).
- **Parallel exact encoding of long segments**
  (`GROUT_SERVER_PARALLEL_ENCODE`, `encoder.rs` `line_cuts`): new prompt
  segments are cut every ~4 KiB at a line start whose first character is
  ASCII graphic and not `/` and the pieces encoded in parallel. For this
  pre-tokenizer no pre-token crosses such a point (argument in the code;
  enabled only when the tokenizer's Split regex is exactly the known one);
  test: piecewise == whole over the repo's sources (also cut at every
  eligible line) and edge strings. Isolated: 20 KB 3.8 -> 1.5 ms, 60 KB
  12 -> 3.5 ms, 2 MB 469 -> 71 ms. In the replay servers (run under
  gpu-run, see below) per-request encode times were noisy (no clear win).
- **One sync for a round's readbacks** (`read_u32_pair`, pinned) and no
  sync in `upload_spec` (pageable H2D copies are staged before the call
  returns). nsys of spec decode (`inkling_bench --spec --temp 1`): the GPU
  idles 0.56-0.86% of decode, so this is the ceiling of the whole
  host-gap lead; `inkling_bench --spec --forced` ABAB (t/s, rename /
  json / free): base 448.0 / 436.8 / 275.9 and 442.1 / 432.7 / 266.4, new
  449.7 / 436.9 / 276.3 and 439.5 / 435.6 / 267.0: within noise.

End to end (`scripts/agent_replay.sh` agent-t1 to ~200K + chat-t1, base
vsnvzuxl vs this change, ABBA, one server each): agent prefill t/s seen by
the client base 7481 / 7224, new 7149 / 7333; decode 329 / 284 vs 298 /
287 t/s; chat TTFT median 44 / 51 vs 50 / 39 ms: all within T=1 run
noise, as expected (the replay is one session, so the prefix snapshot
never fires, and eager backups save ~5 ms on ~20 turns).

Lead 1 (short user turns enqueue at ~13 us a launch in the server vs ~7
in the bench): not a server effect.
- `perf` on the engine thread over a chat replay: it is 100% busy (CUDA
  spin-waits in sync, 85% in libcuda), no migrations; `sched_getcpu`
  around every feed: always a P-core (0-15), in every run.
- P-core affinity for the engine thread, ABBA on chat-t1 (2 + 2 servers):
  no difference; 19-42-token turns at ~20K enqueue in 12.5-31.5 ms of
  21-43 ms in both arms, with no migration in either.
- gpu-run runs its command at nice 5, other agents' builds at nice 0, so
  server timings measured under gpu-run carry host contention (the
  engine's enqueue, the rayon encode pieces); `run.sh` doesn't. Most warm
  chat turns were GPU-bound (enqueue 12-20 ms of 21-32 ms total).
- The first chat turns in a new tree paid cuTile JIT (38 tokens at 0:
  1.4 s; 32 tokens at 19.7K, the short-chunk int8 attention path: 0.25 s);
  the server records them in the prewarm manifest, so later starts don't.
  The warmup ladder runs at position 0 and can't reach the >= 8K paths.

Not done / leads (each < 1% of an agent session here):
- Snapshot at `len - 1` for free exact retries: needs an extra 1-token
  forward per request (~5-8 ms on every turn) or a kernel writing the
  conv state one token back; retries are rare. Not done.
- Device-side acceptance / commit (round N+1's commit and draft queued
  behind verify N): bounded by the 0.6-0.9% GPU idle measured above.
- CUDA graphs for short prefill chunks: only pays when the host is
  loaded (<= 5-10 ms a short turn); the launch structure depends on depth
  (segments, splits, short-attn threshold), so graphs need keys beyond
  the length.
- The end-of-reply eager commit of the last round (`commit` is eager, a
  few ms before `Done`): could use the commit graph.

## MathDx tile libraries and cuBLASDx (2026-11-30 round 3, `grout-mathdx`, agent L)

Question: can NVIDIA's MathDx device libraries (the new MathDx Tile
`.tilelib`s and the classic header-only cuBLASDx) be building blocks for the
Inkling kernels on the RTX 5090, and do they beat what we have? Short
answer: **no GEMM building block from MathDx beats ours**; the MMA-rate
survey turned up one useful fact (block-scaled FP8 MMA runs at the full FP8
rate with f32 accumulation), and the short-chunk dense path got a
dequant-free kernel (in cuda-oxide, not cuBLASDx) that is on by default.

The CUDA C++ benches are in `benchmarks/mathdx/` (`mma_peak.cu`,
`dx_gemm.cu`, `dx_w8a16.cu`, `dx_pdl_{kernel,host}.cu`; build line in each
header). The downloaded wheels (`target/mathdx/dl/`) and the doc-check crates
(`target/tilelib-doc/`) stayed in the grout-mathdx workspace's target/.

### What is installed / what is needed

- CUDA 13.5 (nvcc + tileiras V13.5.37) is installed; no MathDx was. Two
  small PyPI wheels hold everything: `nvidia-libmathdx-cu13` 0.5.0.7 (16 MB:
  MathDx Tile's `cublasdx/cufftdx/cusolverdx/nvcompdx.tilelib` +
  `libmathdx.so.0`) and `nvidia-mathdx` 25.6.0 (23 MB: the cuBLASDx 0.4 /
  cuFFTDx / cuSolverDx / nvCOMPDx C++ headers + CUTLASS). Unzipped under
  `target/mathdx/dl/`; nothing installed system-wide.
- **MathDx Tile has no GEMM.** `cublasdx.tilelib`'s interface (extracted
  from its `.nvtlifc` section and disassembled with `tileirdisasm
  --preview=simt`) declares only `trsm`; `cusolverdx.tilelib` has the
  factorizations / solves / eig / svd; the Python `nvmath.tile.linalg` docs
  say "real float32/float64 tiles with compile-time, power-of-two shapes"
  only. So nothing for f16/int8/fp8/fp4 matmuls through TileLib.
- cuTile Rust 0.5.0 calls the real MathDx Tile providers fine: the
  `cutile-book` `cholesky` declaration, verbatim, against
  `cusolverdx.tilelib` (`TileLibrarySpec::new(..).dependency(libmathdx.so.0)`)
  factors a 32x32 f64 SPD matrix, info 0, |LL^T - A| 2e-14, with `<_, _, _>`
  inference and with `<1, 32, f64>`. (The provider dlopens libmathdx.so.0 via
  RUNPATH $ORIGIN; no env needed.)
- Classic cuBLASDx 0.4 (MathDx 25.06) supports sm_120 by forwarding every
  SM120 config to the **SM89** database (`database/configs.hpp`): register
  `mma.sync` only; no `kind::f8f6f4`, no block-scaled MMA, no FP4 types
  (`Precision` accepts e4m3/e5m2, f16, bf16, tf32, f32, f64, 8-64-bit ints).
  It is CUDA C++ only: usable from grout as an nvcc-compiled kernel loaded as
  PTX (what we do with the cuda-oxide PTX) or linked into cuda-oxide via
  LTOIR (`cuda-oxide/.../examples/mathdx_ffi_test`; its README claims
  cuBLASDx emits empty PTX on sm_120 ("BUG-004"): not what we see, our
  sm_120a builds have real HMMA/IMMA/QMMA and are exact). Not callable from
  a cuTile kernel: a block GEMM needs shared memory, which TileLib exports
  (and `#[tile_export]`) cannot have.
- PDL + graphs: a cuBLASDx GEMM kernel compiled to PTX, loaded with
  `cuModuleLoadData` and launched twice (second launch with programmatic
  stream serialization, `griddepcontrol.wait` / `launch_dependents` in the
  kernel) inside a captured CUDA graph, 10 replays: exact
  (`benchmarks/mathdx/dx_pdl_*.cu`). Same mechanism as the oxide kernels, so it would
  integrate the same way. The TileLib path itself already works under PDL
  and in graphs (2026-11-27 interop study).

### MMA rates on the 5090 (mma.sync, register-only loop, dense TFLOP/s)

| instruction | TFLOP/s |
| --- | --: |
| f16 x f16 -> f32 (m16n8k16) | 246 |
| bf16 x bf16 -> f32 | 247 |
| f16 x f16 -> f16 | 493 |
| s8 x s8 -> s32 (m16n8k32) | 984 |
| e4m3 x e4m3 -> f32 (m16n8k32, also `kind::f8f6f4`) | 493 |
| e4m3 x e4m3 -> f16 | 985 |
| **`kind::mxf8f6f4.block_scale` e4m3 x e4m3 -> f32, ue8m0 scales** | **982** |
| `kind::mxf4nvf4.block_scale.scale_vec::4X` e2m1 -> f32, ue4m3 scales | 1968 |

The GeForce halving of f32 accumulation applies to f16 and plain FP8, but
**not to the block-scaled instructions**: with every ue8m0 scale = 127
(2^0) the MXFP8 MMA is an exact e4m3 x e4m3 -> f32 MMA at 2x the plain
e4m3 -> f32 rate (4x f16 -> f32). cuBLASLt's e4m3 -> f32 GEMM (820 TFLOP/s
at 4096^3) is above the plain-instruction cap, so it presumably uses this.
Relevant to FP8 P.V in attention (lossy: P and V in e4m3) and to any MXFP8
expert GEMM that wants f32 accumulation. Agrees with agent H's numbers.

### cuBLASDx GEMMs vs cuBLAS(Lt) (4096^3, simple 3-stage cp.async kernel per tile)

| precision | cuBLASLt | cuBLASDx block GEMM (best tile) |
| --- | --: | --: |
| f16 -> f32 | 231 | 180 (128x128x32) |
| f16 -> f16 | 441 | 290 |
| s8 -> s32 | 804 | 541 (128x128x128) |
| e4m3 -> f32 | 820 | 370 (capped by the SM89 instruction at 493) |
| e4m3 -> f16 | - | 561 |

55-75% of the instruction peaks, below cuBLAS and below agent H's
hand-written int8 far-attention kernel (348 effective, ~88% of its bound).
cuBLASDx's value is the tuned smem layouts/swizzles, not new instructions;
on sm_120 it offers nothing our cuda-oxide `mma.sync` + `ldmatrix` kernels
can't do, and it would add an nvcc + MathDx-headers build dependency.

### Per question

- **(a) far prefill attention, low precision:** answered by agent H's
  `attn_far_i8` (int8 QK^T at the s8 rate, 348 TFLOP/s effective). cuBLASDx
  does not beat it (s8 block GEMM 541 at best in a plain GEMM, i.e. less
  headroom than H already uses). Open lead for H: P.V in e4m3 with f32
  accumulation via the block-scaled instruction (982) instead of f16 -> f32
  (248) or f16 -> f16 (494); lossy (P and V rounded to e4m3), needs KL.
- **(b) verify-round MoE (2-16 rows x NVFP4 / MXFP8):** memory-bound (16 rows
  x 2 FLOP per 0.56-byte NVFP4 weight is ~100 TFLOP/s at full bandwidth, far
  below any MMA rate), so the MMA instruction is not the limit; the
  conversion ALU and the weight stream are. cuBLASDx cannot read e2m1 or
  block scales on sm_120 at all. The native block-scaled MMAs need the
  activations quantized too (`mxf4nvf4`: e2m1 activations;
  `mxf8f6f4`: e4m3/e2m1 activations with ue8m0 per-32 scales, and NVFP4's
  e4m3 per-16 weight scales do not fit it), i.e. lossy and different from
  decode's numerics. Nothing to hand to agent I beyond the rate table.
- **(c) short prefill chunks, Q8_0 dense:** a fused W8A16 cuBLASDx kernel
  (int8 tile + scales cp.async'd to smem, dequantized to an f16 B tile,
  cuBLASDx f16 -> f32 block GEMM; bit-identical to dequant + cuBLAS where
  cuBLAS doesn't split K) **loses everywhere**: 0.1-0.95x of dequant + cuBLAS
  at 64-2048 rows (too few CTAs for k/v and o_proj at
  short chunks, ~130-160 TFLOP/s at long ones; `benchmarks/mathdx/dx_w8a16.cu`). What did win is a cuda-oxide
  kernel in the `gemm_q8_mma` (verify) mould with the prefill path's
  numerics, below.
- **(d) cuFFTDx / cuSolverDx / nvCOMPDx:** nothing in the model. No FFTs (the
  short causal convs are a few taps, direct is cheaper than any transform),
  no factorizations or solves anywhere in inference, and nvCOMPDx's LZ4/ANS
  chunks would only pay for compressing KV or weights, which are already 4-8
  bits of near-incompressible codes and must be read at full bandwidth inside
  attention / GEMV kernels.

### Done: dequant-free dense projections for 9-64-token chunks (`GROUT_INKLING_Q8D`, default 64)

Short prefill chunks (9+ tokens; up to 8 run the Q8_0 rows kernel) ran every
dense projection as `q8_dequant` of the whole weight to an f16 scratch
(about 2 ms a chunk over all layers, whatever the chunk length) + cuBLAS.
`gemm_q8d_mma_*` (`oxide-kernels/src/q8d.rs`, host `src/inkling/simt_dense.rs`)
is `gemm_q8_mma`'s layout (16 weight rows a CTA, 4-8 warps splitting K,
weights streamed straight to registers, one Q8_0 block = 2
`mma.m16n8k16`), but it dequantizes with the prefill path's rounding: int8
-> exact f16, `mul.rn.f16x2` by the f16 block scale (the product of an
int8 and an f16 is exact in f32, so this is `q8_dequant`'s single RN
rounding), then f16 x f16 -> f32 MMAs accumulating straight into f32 (8-row
n-tiles, up to 64 rows). Same weights as the cuBLAS path; only the f32
summation order differs (max rel diff vs dequant + cuBLAS 3e-7 - 3.5e-6,
the same order as cuBLAS's own algorithm choices across row counts). Each
output is a fixed-order sum, independent of the chunk length.

Microbench (`inkling_dense_bench --q8d --rows ...`, 8 weight copies
rotated, us; dequant + cuBLAS -> q8d):

| shape | 9 rows | 16 | 32 | 48 | 64 | 128 (not used) |
| --- | --- | --- | --- | --- | --- | --- |
| q_side 6552 x 2304 | 26.5 -> 15.5 | 26.4 -> 15.7 | 28.1 -> 19.1 | 34.9 -> 27.8 | 35.1 -> 34.2 | 47.5 -> 69.3 |
| o_proj 2304 x 3072 | 14.1 -> 6.6 | 14.0 -> 7.9 | 14.5 -> 9.8 | 17.0 -> 14.0 | 17.2 -> 15.5 | 24.8 -> 33.1 |
| k/v 1056 x 2304 | 8.2 -> 4.3 | 7.7 -> 4.5 | 7.8 -> 5.2 | 9.2 -> 7.3 | 9.2 -> 7.9 | 11.4 -> 21.4 |

Past 64 rows the activations (re-read once per 16 weight rows) cost more
than the dequant saves, so the default stops at 64.

End to end (`inkling_bench --sweep --mtp --prefill-chunk 2048 -d
16384,98304 -r 3`, append = feed + next token, median of reps 2-3,
interleaved off / on / on / off; A-A spread <= 0.5 ms), ms:

| append @ depth | off A1 | on B1 | on B2 | off A2 | on vs off |
| --- | --: | --: | --: | --: | --: |
| 12 @ 16K | 18.9 | 17.2 | 17.1 | 18.9 | -1.8 ms (-9.3%) |
| 21 @ 16K | 22.1 | 20.8 | 20.4 | 22.1 | -1.6 ms (-7.1%) |
| 33 @ 16K | 24.4 | 23.4 | 22.9 | 24.5 | -1.3 ms (-5.3%) |
| 48 @ 16K | 25.7 | 24.6 | 24.6 | 25.5 | -1.0 ms (-3.8%) |
| 64 @ 16K | 27.0 | 26.5 | 26.2 | 27.4 | -0.8 ms (-2.9%) |
| 100 @ 16K | 30.4 | 30.8 | 30.4 | 30.5 | +0.2 ms (+0.6%) (path not taken) |
| 128 @ 16K | 32.2 | 33.0 | 32.4 | 32.4 | +0.4 ms (+1.1%) (path not taken) |
| 256 @ 16K | 40.4 | 40.5 | 40.1 | 40.2 | +0.0 ms (+0.1%) (path not taken) |
| 12 @ 98K | 20.4 | 18.4 | 18.4 | 20.2 | -1.9 ms (-9.6%) |
| 21 @ 98K | 23.9 | 21.6 | 21.5 | 23.6 | -2.2 ms (-9.4%) |
| 33 @ 98K | 27.1 | 24.9 | 25.1 | 26.6 | -1.8 ms (-6.6%) |
| 48 @ 98K | 28.6 | 26.9 | 27.4 | 28.1 | -1.3 ms (-4.5%) |
| 64 @ 98K | 30.6 | 29.4 | 29.8 | 30.1 | -0.8 ms (-2.6%) |
| 100 @ 98K | 36.0 | 35.5 | 35.5 | 35.8 | -0.4 ms (-1.1%) (path not taken) |
| 128 @ 98K | 39.1 | 38.6 | 38.6 | 38.6 | -0.2 ms (-0.6%) (path not taken) |
| 256 @ 98K | 54.3 | 53.8 | 54.0 | 54.0 | -0.3 ms (-0.6%) (path not taken) |

KL (prefill, fp32 references, mean / median; off = `GROUT_INKLING_Q8D=off`,
chunk sizes chosen so every chunk takes the new path):

| ref | chunk | off mean | q8d mean | q8d-w4 mean | q8d - off (95% CI) | q8d - w4 (control) | median off / q8d |
| --- | --: | --: | --: | --: | --: | --: | --: |
| wt2_16k | 16 | 2.345e-03 | 2.481e-03 | 2.335e-03 | +1.36e-04 (+5.4e-05, +2.4e-04) | +1.46e-04 | 7.170e-04 / 7.444e-04 |
| wt2_16k | 32 | 2.296e-03 | 2.424e-03 | 2.339e-03 | +1.28e-04 (+3.0e-05, +2.5e-04) | +8.42e-05 | 7.169e-04 / 7.319e-04 |
| wt2_16k | 48 | 2.383e-03 | 2.321e-03 | 2.306e-03 | -6.17e-05 (-1.7e-04, +4.3e-05) | +1.55e-05 | 7.153e-04 / 7.108e-04 |
| wt2_16k | 64 | 2.329e-03 | 2.454e-03 | 2.323e-03 | +1.25e-04 (+2.7e-05, +2.3e-04) | +1.31e-04 | 7.064e-04 / 7.318e-04 |
| code_16k | 16 | 5.019e-03 | 5.133e-03 | 5.113e-03 | +1.14e-04 (-1.2e-04, +3.4e-04) | +2.07e-05 | 3.614e-05 / 3.527e-05 |
| code_16k | 32 | 5.127e-03 | 5.422e-03 | 5.302e-03 | +2.95e-04 (-9.7e-05, +8.2e-04) | +1.20e-04 | 3.556e-05 / 3.541e-05 |
| code_16k | 48 | 5.141e-03 | 5.308e-03 | 5.196e-03 | +1.66e-04 (-1.2e-04, +4.8e-04) | +1.12e-04 | 3.598e-05 / 3.454e-05 |
| code_16k | 64 | 5.118e-03 | 5.040e-03 | 5.194e-03 | -7.81e-05 (-3.8e-04, +2.4e-04) | -1.54e-04 | 3.403e-05 / 3.415e-05 |
| wt2_16k | all | 2.338e-03 | 2.420e-03 | 2.326e-03 | +8.17e-05 (+2.3e-05, +1.3e-04) | +9.42e-05 | 7.137e-04 / 7.306e-04 |
| code_16k | all | 5.101e-03 | 5.226e-03 | 5.201e-03 | +1.24e-04 (-4.5e-05, +3.1e-04) | +2.44e-05 | 3.547e-05 / 3.479e-05 |

(`inkling_kld --mode prefill --chunk 16 / 17 / 33 / 64 --dump`; the engine
rounds `t_max` up to a multiple of 16, so 17 and 33 run 32- and 48-token
chunks. CI = per-position paired bootstrap.) `q8d-w4` is the same kernel
with K summed in 4 parts instead of 8 (`GROUT_INKLING_Q8D_W4=1`): an
order-only control. Reading: the q8d - off differences (pooled +3.5% wt2,
+2.4% code; medians +2.4% / -1.9%) are the size of the q8d - q8d-w4
differences (+4.0% / +0.5%), which share identical arithmetic, and of the
off path's own chunk-size spread (wt2 2.30-2.38e-3, code 5.02-5.14e-3).
Each row's sums are the same function for every chunk length, so the
cells of one variant are one rounding realization seen at four chunkings,
not four samples: the wt2 shift of the 8-warp variant is consistent across
chunk sizes for that reason, while the 4-warp realization sits on the off
path. KL unchanged within summation-order noise, as expected for the same
f16 weights and f32 accumulation.

Tests: new `inkling_simt_dense` (every variant against the host product of `q8_dequant`'s weights and against cuBLAS, rows below / past the chunk untouched, each row bit-identical across chunk lengths) 1/1; `inkling_kernels` 19/19, `inkling_sessions` 8/8, `inkling_prefix_cache` 2/2, `inkling_mtp` 5/5 (all `--include-ignored`, default config).

Not done / leads:
- The DSpark draft head's prefill (`dspark.rs`) still dequantizes its Q8_0
  weights per chunk; the same kernel would apply (~0.2-0.5 ms a short chunk,
  not measured).
- 65-512 rows need activation reuse across weight rows (smem-staged x, a
  real tiled W8A16 GEMM with split-K for the small k/v / o_proj grids); the
  cuBLASDx attempt shows the mainloop must reach cuBLAS's ~210 TFLOP/s to
  gain, and the dequant is only ~2 ms a chunk there (<= 3-4% of a 256-512
  append, <1% of a 2048 chunk).
- FP8 P.V via the block-scaled MMA (see the rate table) for agent H.

### TileLib documentation check (user's report of a doc bug)

Followed the documented steps end to end on this box: `cargo oxide tilelib
--arch sm_120 [--print]` on a copy of `tilelib_relu`, the Tile C++ caller
(`nvcc --enable-tile --tile-preview simt -Xtileiras=-l=...`, 3/3 PASS; the
implicit output-only form of `relu` without its `relu_out` parameter also
compiles), the cuTile Rust caller per `cutile-book/guide/tile-libraries.md`
(relu / scale_in_place / warp_sum PASS, per-launch and
`set_default_tile_libraries`; no library -> the documented error naming
`relu`), the book's pointer-operand example compiles against the 0.6 source
tree, and the book's `cholesky` declaration against the real MathDx Tile
provider. Every step works. What is wrong in the text (patch:
`target/mathdx/tilelib-doc-fix.patch`, against /home/jason/src/cuda-rust):
1. cuda-oxide book, `advanced/tile-libraries.md`, "Compile-Time Rules":
   "**Inputs before outputs:** All `in` parameters must precede `&mut`
   (`inout`) parameters". The checker (`oxide-tile-export`,
   `TileExportError`, from tileiras's "out/inout fragment args must be one
   contiguous run") only rejects an `in` parameter *between* outputs; the
   book's own `scale(x: &mut f32, factor: f32)` example breaks the stated
   rule and builds (so does any `fn f(a: &mut f32, b: f32)`); only
   `fn f(a: &mut f32, b: f32) -> f32` fails (the return slot is an `out`
   after `b`). Fix: state the contiguous-run rule.
2. The same page says cuTile Rust caller support is "to follow" (intro) and
   "planned" (Current Limitations); `cutile` 0.5.0 has `#[cutile::foreign]`
   and runs these libraries (grout has used it since 2026-11-27).
3. `tilelib_relu/README.md`, "Current export limitations": "Static
   libraries are supported; on-demand linkage providers are not",
   contradicting the same README's `--provider` steps.
4. cutile-book "Configuring tile libraries": the provider example names
   `lib/solver.tilelib`, `lib/libmathdx_tile.so` and version `26.01`; MathDx
   Tile 0.5.0 ships `lib/cusolverdx.tilelib` + `lib/libmathdx.so.0`, and a
   `.dependency()` on a missing file fails the launch (it is hashed). The
   chapter calls the paths illustrative, but copying it fails.
Which of these the user meant is not known; 1 is the only one that misstates
a rule a reader would follow.

## Deterministic mode (2026-11-29)

`--deterministic` (server and CLI; `GROUT_INKLING_DETERMINISTIC=1`) makes
MTP output a function of (model, prompt, sampling params, seed, max_seq /
prefill chunk), plus the cached prefix a request resumes from.
- What was timing-dependent: only `DraftPolicy`'s costs, i.e. the warmup
  `calibrate`, every round's `observe_cost`, and the plain refresh step
  every 64 rounds (which exists to re-measure). Probes, plain runs,
  exploration and the n-gram EMA are functions of acceptance and tokens once
  costs are fixed. Cross-request state: `new_request` kept 30% of the
  acceptance counts, so a repeat in the same server could pick differently.
- Replacement: `FIXED_MS`, round costs per size at 2.6K / 16K / 58K / 140K
  context (`inkling_verify_bench`, medians of 30), interpolated in depth
  (`at_depth(p)` each round); calibrate / observe_cost are no-ops, no
  refresh steps, acceptance reset per request. Unseeded sampling uses seed 0.
  The picks use cost ratios only, and the ratios barely move with depth
  (r8/r1 2.33 at 2.6K, 2.23 at 140K), so the frozen table loses nothing.
- Evidence (`target/det` scripts in the workspace): 4 requests (2.6K code
  greedy and T=1 seed 7, 1.8K prose greedy and T=1 unseeded; 384 tokens) x
  5 repeats x 6 fresh servers, 2 of them with a GPU burner running (decode
  ~2x slower): one sha per request. Adaptive control (3 servers): 2-5
  distinct outputs per request per server, greedy included.
- Speed (18 seeded requests, 2.5K-59K prompts, 512 tokens, 2 servers per
  arm ABBA, decode t/s geomean): adaptive 265.7, deterministic 270.4,
  `--no-mtp` 195.9; det/plain 1.08-1.74 per request (adaptive 1.00-1.82).
  Deterministic t/s also repeats within ~3% between servers.
- `tests/inkling_mtp.rs` now runs speculative generations deterministic and
  checks each first divergence from plain decoding instead of counting
  identical runs (`first_divergence`): replay plain decode to the
  divergence, recompute both tokens' scores (logits, or the Gumbel-max
  score with a host copy of the device noise, `hash(seed, fed pos, id)`),
  require the plain token to be the host's pick, the speculative one in the
  top 3, and the gap < 1 logit (the prefix-cache test's decode-vs-prefill
  bound). 96 sampled runs (`GROUT_TEST_SEEDS=16`): 59 identical, 37
  divergences, all rank 2-3, gap median 0.03, max 0.62. Injected bugs fail:
  accepting the first draft unchecked (greedy 2.39 logits, sampled rank 4 /
  1.64), verify noise keyed at pos + 1 (1.20 on the third run). The old
  >= 12/18 count would have failed this 96-run sweep (59/96 < 2/3).

## Prefix-cache test flake (fixed 2026-11-29)

`tests/inkling_prefix_cache.rs` failed ~1 in 3-4 runs, mostly on the
sampled turn's argmax (200001 vs 200006), once on cosine (0.99891 < 0.999).
Causes: the sampled turn was unseeded (`SamplingParams::default()` draws
from the OS), so each run checked different prompts, some of them
near-ties between the two end-of-turn tokens; and with `--mtp` the
timing-driven draft window changes verify shapes run to run. Kernels are
deterministic: plain greedy logits (cached and fresh) are bit-identical
across runs, and so is `--mtp` with `GROUT_INKLING_SPEC_K=4`.

Decode-vs-prefill rounding over ~100 decoded tokens is larger than the old
bounds allowed: across ~100 checks cosine went down to 0.99883, max |diff|
up to 3.9 logits, single-position KL up to 0.44 (at the near-tie). The
test now seeds the sampled turn and checks, per path: cosine and max
|diff| (decoded prefixes > 0.998 and < 6; the snapshot path, which only
differs in prefill chunking, > 0.9999 and < 1.5, measured 0.99996 / 0.62),
KL < 1, and argmax equal or a near-tie (each in the other's top 3, gap
< 1 logit). Injected bugs: dropping one reused token gives max |diff|
9.2 (fails at the first check); skipping the conv-snapshot restore gives
snapshot cosine 0.99944 / 0.99887 (fails; the old 0.999 bound missed it on
the plain variant). KL alone catches neither (the next token is near
certain), so it is a backstop, not the main check.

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

## MTP memory: chunked fold, measured reserve (done 2026-11-29)

`MtpMode::Auto` loaded the head only if free memory after the target's load
covered `mtp_device_bytes` plus `max(MTP_RESERVE = 1.5 GiB, fold scratch =
1.1 GiB)`. Both are smaller now, so the cutoff moves by ~37K tokens.
- Fold (`fold_markov_head`): `wf = f16(U @ Wh)`, `bf = U @ bh` ran as one
  pass over the vocab (f16 copy of the whole Q8_0 unembedding, 0.86 GiB, f32
  result 0.2 GiB, D2H + host f16 rounding + H2D). Now on the device in
  40960-row chunks: `q8_dequant` of the chunk, the two cuBLAS GEMMs, and
  `f32_to_f16_amax` (round to f16 in place in `wf`, per-16-row max |x| for
  the overflow check, one small D2H at the end). Scratch 220 MiB
  (`fold_scratch_bytes`). The last chunk ends at `vocab` and overlaps the
  one before, so every GEMM has the same shape.
- Bit-identity is a cuBLAS shape question: FNV hashes of `wf` / `bf` against
  the pre-change fold (wf 9cb170127249e821, bf 10b5fee5283e02ff). With a
  short tail chunk, `wf` differed at every chunk size (the tail's GEMM picks
  another kernel); with equal-shape chunks `wf` matches for any chunk >=
  4096 rows. The `U @ bh` GEMV (m = 1) is pickier: it matches for chunks of
  36864..98304 rows but not 32768 or below, nor 131072. Hence 40960; the
  test `inkling_mtp::markov_fold_chunking_is_bit_identical` checks the
  loaded head and chunks of 36864 / 40960 / 65536 / 98304 against a single
  pass (`GROUT_INKLING_FOLD_ROWS` overrides the chunk for experiments).
- Head load time (KV caches line -> "DSpark draft ready", 200000 tokens,
  ABAB): warm 0.55 / 0.58 s new vs 0.60 / 0.60 / 1.02 s old; cold page cache
  0.68 / 0.74 vs 0.87 s; start to warmup 6.3-6.5 s vs 6.4-8.1 warm, 7.6 vs
  7.9 cold. (Listening times in the ABAB were 12-16 s for both: alternating
  binaries invalidate each other's JIT manifest; one binary alone listens
  at 6.2-9.0 s.)
- Headroom profile (`GROUT_MEMLOG=1` logs cuMemGetInfo after every request,
  `GROUT_WARMUP_LOG=1` after every warmup step; nvidia-smi at 10 Hz).
  Session: 195K-233K-token needle prompt (greedy, 256 out), a sampled
  follow-up, an n-gram copy turn (700 out, 16-row rounds), a top-p turn,
  a 512-token greedy needle turn, a short unrelated prompt. Free MiB:

  | run | after head | greedy | sampled | top_p | spec graphs | prefill ladder | requests (min) |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 229376, chunk 4096, reserve 0 | 1188 | 1007 | 1005 | 997 | 937 | 937 | 935 |
  | 229376, chunk 2048 | 2826 | 2637 | 2637 | 2629 | 2569 | 2569 | 2567 |
  | 245760, chunk 4096 (new cutoff) | 870 | | | | | 614 (warm) | 583 |
  | 229376, chunk 4096, MTP off | 3113 | 2891 | | | | 2891 | 2889 |

  Post-load growth is 250-290 MiB, nearly all in the warmup's first greedy
  generation (JIT modules, decode graph, cuBLAS; ~220 MiB of it happens
  without MTP too) and the spec graphs (60 MiB); requests add 2-32 MiB (a
  top-p turn at 234K). No transient: the 10 Hz samples stay flat (+-2 MiB)
  through 195K-303K-token prefills. Desktop use (niri, hamilvox 1330 MiB,
  Chrome ~390 MiB, ...) was flat within each run but drifted 3.35 -> 3.98
  GB over the day. `MTP_RESERVE` = 768 MiB: ~290 MiB measured growth plus
  ~480 MiB the desktop can still grow by once the server is warm
  (`GROUT_INKLING_MTP_RESERVE_MIB` overrides it).
- Cutoffs (binary search in 8192 steps, `--skip-prefill-warmup`, ~3.98 GB
  used on the card besides grout): chunk 4096: 245760 on (2.79 -> 0.85 GiB
  free), 253952 off ("needs 2.04 GiB ... 2.67 GiB free"); chunk 2048:
  319488 on (3.17 -> 0.97), 327680 off. The old reserve at the same desktop
  use: 229376 off (3.04 GiB free < 1.93 + 1.5), i.e. ~210K / ~285K.
- Long sessions at the new cutoffs, default settings: 245760 / chunk 4096,
  233301-token prompt (5241 t/s prefill) and all turns (180 t/s on the 512-token
  needle turn, 2.34 tok/fwd), 583 MiB left at the end; 319488 / chunk 2048,
  303004-token prompt (4406 t/s), 743 MiB left. Both answer all three needle
  questions.
- Prefill chunk trade-off at 195K tokens, MTP on: chunk 4096 5675 t/s,
  2048 5450 t/s (-4%); 2048 frees 1.56 GiB (~75K tokens of MTP cutoff).
- Gates: inkling_kernels (10), inkling_mtp (5, with the new fold test),
  inkling_sessions (5); pi at server defaults inventory 5/5 (2.6-3.5 s),
  ledger 5/5 (5.1-8.4 s).

## DSpark draft KV rings (done 2026-11-29)

The draft head has 3 layers (`mtp_config`): 0 and 2 sliding (window 1024,
`local_layer_ids`), 1 global. The draft context K/V was f16
`[8, max_seq, 128]` for all three (12 KiB/token + 0.5 KiB of RoPE tables).
Now the sliding layers keep rings like the target's: position `p` at row
`p % ring`, `ring = window + t_max + VERIFY_ROWS` rounded to 64-row key
tiles (5184 at `t_max` 4096, 40 MiB for both layers; `draft_ring_rows`).
`head_norm_rope` stores at `p % ring`, `draft_attn_split` reads cache tile
`jt % ring_tiles` with logical-position masks; the global layer passes
`NO_RING`. `GROUT_INKLING_KV_RING=0` turns these rings off too.
- Sizing: the draft at anchor `p` reads keys `p - 1024 .. p + 8` (it writes
  its block's own 8 first); one launch writes at most a `t_max` prefill
  chunk or a 16-row commit (stale rows past the accepted ones land far
  behind the window), so `window + 16` would do. The extra `t_max` keeps
  prefix snapshots alive as long as the target's rings do:
  `note_kv_write` also asks `draft_ring_keeps` (resume at `pos` needs
  `pos - 1024 ..`, the draft / commit write up to 16 rows past `end`), and
  with this size the target's rule is always the stricter one.
- Prefill writes only the sliding layers' last `window` positions of each
  `feed` (`write_draft_context(.., feed_end)`): drafting resumes at the
  feed's end (the next token, or a snapshot there; snapshots are only taken
  at feed ends), so earlier rows are never read, with or without rings.
  The row offset reaches `mix_rmsnorm` / `head_norm_rope` as f32
  (`hint_free`): as an i32 its divisibility hint keyed new JIT variants, and
  the first 2.5K / 16K prompts of a server A/B stalled (2054 vs 8991 t/s
  prefill).
- Bytes: 12.5 -> 4.5 KiB/token (global layer K/V + RoPE tables), plus the
  fixed rings; `mtp_device_bytes` estimates 1.93 GiB at 229376 vs 1.91
  measured. Cutoff of `Auto` with 3.5 GB of desktop GPU use: ~172K ->
  ~231K at the default chunk (229376 loads it with 3.54 GiB free; 237568
  skips it: "needs 1.97 GiB ... 3.35 GiB free"); with `--prefill-chunk 2048`
  294912 loads it (4.00 -> 1.87 GiB free), cutoff ~313K.
- Tests: `inkling_mtp::draft_ring_matches_full_draft_caches` (3000-token
  prompt at `t_max` 512, ring 1600: 48 low-level draft / verify / commit
  rounds, drafts, draft hidden rows and base logits bit-identical to full
  draft caches; a deliberately wrong ring index fails it in round 0) and
  `inkling_sessions::session_draft_rings_match_full_draft_caches` (fixed
  `GROUT_INKLING_SPEC_K=7`, three turns past the wrap with append and a
  rollback to a snapshot: tokens, rounds and accepted drafts identical).
- Server, `--max-seq-len 147456 --mtp`, 136825-token needle prompt, greedy,
  two runs per arm interleaved: old head (lokvnmvx) prefill 6046 / 6031 t/s,
  rings 6349 / 6336, `--no-mtp` 6442 / 6427. The head's prefill cost drops
  from 6.2% to 1.4% (it was "2.6% slower" on the 2-59K A/B prompts).
  Decode identical: 215 tokens, 41 DSpark rounds at 2.56 tok/round, same
  text, 177.5 vs 176.5-178.1 t/s (`--no-mtp` 152).
- Long context, `--max-seq-len 229376` (MTP off there before), 213797-token
  needle prompt: MTP 176.1 t/s (2.32 tok/fwd, DSpark 3.20 tok/round, 22%
  plain) vs `--no-mtp` 129.0 t/s; prefill 5345 vs 5347 t/s; both answer
  all three needle questions (TANGERINE-4471, Odalys Fenwick, Juniper).
- Server A/B at the defaults (65536, MTP auto), old head (lokvnmvx) vs
  rings, ABBA, 18 seeded T=1 requests (2.5-59K-token code / prose, 512
  out): decode geomean 230.2 vs 233.1 t/s, prefill geomean 8475 vs 8640
  t/s; the head takes 1.23 instead of 1.69 GiB.
- Not done: int8 for the global draft layer (4 -> ~2 KiB/token, ~+25K of
  cutoff); see Open work for what limits MTP at long context.

## MTP on by default (done 2026-11-29)

`grout-server` and `grout` load the DSpark head by default (`MtpMode`,
`dspark.rs`): `--mtp` now means "require it" (fail without it), `--no-mtp`
turns it off, and the default (`Auto`) loads it when `mtp.safetensors`
and the config's `mtp_config` exist and it fits, else logs one
"speculative decoding off: ..." line and decodes plainly (also when the load
itself fails). The CLI skips it silently for top-k / top-p / min-p.
- Fit: `mtp_device_bytes` estimates what the head keeps (file size + folded
  head + RoPE tables + 12 KiB/token draft KV + staging; 2.66 GiB estimated vs
  2.66 measured at 147456; 4.5 KiB/token since the draft rings, 1.93 vs 1.91
  measured at 229376) and `Auto` requires `cuMemGetInfo` free memory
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
  activations at 4096; also sizes the rings), the DSpark draft KV (rings
  done; the global layer 1 is 4 KiB/token f16, int8 would make it ~2).
- Decode cost at 1M: global attention reads all of that KV every token
  (170 tok/s at 131K, 134 at 280K with int8 and the cuda-oxide kernel,
  2026-11-30); block-sparse attention exists behind `GROUT_INKLING_SPARSE`
  but costs too much accuracy (the global attention is diffuse: ~2/3 of
  the blocks are needed at the KL bar; see the round-2 section).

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

## Whole-SIMT decode GEMVs (2026-11-29, `GROUT_INKLING_SIMT_GEMV`)

`oxide-kernels/src/gemv.rs` (cuda-oxide `#[kernel]`s, PTX built and
embedded by build.rs), launched from `src/inkling/simt_gemv.rs` with
`AsyncKernelLaunchBuilder` (PDL when `GROUT_INKLING_PDL` is on; captured in
the decode graphs). `GROUT_INKLING_SIMT_GEMV=q8|moe|all` switches the t = 1
`dense` GEMV and the per-assignment expert GEMVs (`experts`: decode, and
verify's MXFP8 layers / `GROUT_INKLING_MOE_DEDUP=0`). Default `all` when
the PTX is embedded (was off until 2026-11-29); `0` turns it off.

Design (llama.cpp / Basalt MMVQ, our own code): `LPR` lanes per weight row
(Q8_0 16 or 32, NVFP4 up 8 / down 4, MXFP8 up 16 / down 8), each lane loads
16-byte chunks `lane, lane + LPR, ...` with `ld.global.nc.L1::no_allocate.v4`
and issues a whole batch (4-12 chunks) before consuming any; f16
activations (`ld.global.v4`, coherent), f32 FMAs (ptxas fuses the f16
widening into `FHFMA`), per-block scale, then a shuffle reduction over the
row's lanes. Gate/up rows sit in adjacent lane groups, so SwiGLU is one
shuffle. Q8_0 issues its first weight batch *before* `griddepcontrol.wait`;
the MoE kernels cannot (the expert ids come from the router) and read the
expert id directly (assignment = CTA row: the GEMV `order` is the
identity). E2M1 decode without a table: nibbles `k` and `k + 4` of a word
sit 16 bits apart, so one shift + mask per pair yields f16x2 bits scaled by
2^-14 (exact), ~11 integer ops per 8 values (a per-byte version was 2x that
and cost ~3%). No `dp4a` / q8_1 activations: nothing here is ALU-bound
(MXFP8, with more conversion work per value, streams faster than NVFP4),
so the activation quantization would cost numerics for no bandwidth.

`inkling_gemv_bench` (L2-defeating rotation; us, GB/s; `--pdl` = launches
under PDL, back to back):

| shape | best tile | tile, PDL | SIMT | SIMT, PDL | SIMT kernel |
|---|--:|--:|--:|--:|---|
| q_side 6552 x 2304 | 13.60 (1179) | | 11.02 (1456) | 9.82 (1634) | l16_nb4, 1 warp |
| k/v 1056 x 2304 | 4.30 (601) | 3.57 (724) | 3.99 (648) | 2.75 (939) | l16 (12 loads in flight), 8 warps |
| o_proj 2304 x 3072 | 7.36 (1022) | | 5.92 (1270) | 5.50 (1367) | l32, 1 warp |
| unembed 200058 x 2304 | 312 (1569) | | 288 (1701) | 288 (1699) | l16, 8 warps |
| MoE NVFP4 up, 8 experts | 22.5 (1061) | 22.2 (1078) | 18.4 (1300) | 17.7 (1351) | 2 warps |
| MoE NVFP4 down | 12.5 (953) | 12.2 (981) | 9.5 (1263) | 8.9 (1336) | 2 warps |
| MoE MXFP8 up | 29.1 (1505) | | 29.2 (1502) | 28.8 (1520) | 2 warps |
| MoE MXFP8 down | 14.9 (1469) | | 14.1 (1554) | 14.3 (1531) | 2 warps |

Errors against the dequantized host reference are the tile kernels' (Q8_0
1-2e-6 relative); against the tile kernels, `tests/inkling_simt_gemv.rs`:
Q8_0 and expert down < 2e-6 relative (summation order), expert up (f16 out)
1e-4 NVFP4 / 6e-4 MXFP8 of the max (one f16 rounding, `tanh` via `exp`).

In the engine (nsys, PDL and branches off, kernel durations): q_side 13.3 ->
11.2 us, o_proj 7.1 -> 7.2, k/v 3.9 -> 4.5, NVFP4 up 23.1 -> 20.9, down 12.8
-> 10.5; kernel sum -0.25 ms/step. With PDL and branches on (the default)
the step gains more than the kernel sums suggest: the Q8_0 weights are in
flight before the wait, and the q/k/v branch kernels overlap differently.
Note that with PDL a kernel's nsys duration includes its time waiting on
its predecessor (down at 31 us = most of the up), so compare without PDL.

Whole step, `inkling_bench -p 0 -n 128 -d 0,4096,32768 -r 3`, 4 interleaved
off/all pairs (2 rounds; the second in one lock hold), t/s mean (range):

| | tg128 | tg128 @ d4096 | tg128 @ d32768 |
|---|--:|--:|--:|
| off | 169.8 (164.6-177.6) | 164.2 (158.6-168.6) | 151.6 (144.4-156.6) |
| `all` | 189.4 (182.6-195.5) | 181.1 (176.1-185.6) | 162.3 (159.4-164.1) |
| gain | +11.6% | +10.3% | +7.1% |

Single runs (round 1): `q8` alone 179.0 / 170.8 / 159.9, `moe` alone 182.7
/ 174.9 / 159.4; the two together gain more than the sum.

KL (`inkling_kld`, wt2_4k fp32 ref, int8 KV): decode off 1.468e-3 (top-1
98.27%) -> all 1.385e-3 (98.36%); verify all 1.489e-3 (98.02%; off was
1.536e-3). Numerically a wash, as expected for a summation-order change.

## Speculative verify cost (2026-11-29, `GROUT_INKLING_SIMT_VERIFY`)

Goal: the fixed cost of a speculative round (draft + 2-16-row verify +
commit), which decides whether short draft windows pay now that the plain
step is ~4.5 ms. Measured with `examples/inkling_verify_bench.rs` (round
cost per verify size as the loop runs it, captured graphs, the block = the
text's next tokens; `MODE=verify` for the verify graph alone, `GAP=s` to
split an nsys profile; `target/prof/seg.py` in the workspace splits the
sqlite on idle gaps).

Breakdown before (nsys, PDL and branches off, verify graph only, ctx 2.6K,
FUSE + SIMT_GEMV on; ms per verify): plain step 5.23 kernels; 2 rows 8.52
(+3.3), 8 rows 11.38, 16 rows 18.80.

| class | step (1) | 2 rows | 8 rows | 16 rows | note |
|---|--:|--:|--:|--:|---|
| dense Q8_0 (q/k/v/o, 192 launches) | 1.28 (SIMT GEMV) | 2.26 | 2.29 | 2.55 | `gemm_q8_rows` pads to 8 / 16 rows, 0.8 TB/s |
| NVFP4 MoE | 1.35 (SIMT) | 2.64 | 4.70 | 8.27 | tile dedup MMA; bytes grow with distinct experts |
| MXFP8 MoE (4 layers) | 0.18 | 0.29 | 0.69 | 1.12 | per-assignment |
| router | 0.25 (cuBLAS + top-k) | 0.62 | 0.21 | 0.53 | cuBLAS picks a 10.7 us kernel at 2-4 rows |
| `conv_history` (192 launches) | - | 0.39 | 0.49 | 0.69 | |
| message gate down + apply | 0.52 | 0.84 | 1.21 | 1.78 (prefill tiles) | 2-4 rows: 32 CTAs |
| unembedding | 0.29 | 0.29 | 0.29 | 0.29 | 492 MB, at bandwidth |
| 16 rows on the prefill-tiled glue | | | | ~2.5 | `t < TOKEN_BLOCK` excluded 16 |

The draft (~1.1 ms) always ran all 7 Markov steps, even when the round
verifies 1-3 drafts, and the verify graph had no concurrent branches.

Built (each an entry of `GROUT_INKLING_SIMT_VERIFY`, default `all` when the
cuda-oxide PTX is embedded, else `draft,gate`; kernels in
`oxide-kernels/src/verify.rs`, host `simt_verify.rs`):
- `q8`: `gemm_q8_mma_w{W}_n{NT}`, a tensor-core multi-row Q8_0 GEMM written
  as a cuda-oxide kernel with `mma.sync.m16n8k16` (f16 x f16 -> f32): int8 ->
  f16 exactly (`prmt` into `0x64XX`, minus 1152 as f16x2), the k index
  permuted inside each MMA so a lane's 8 weight bytes and 8 activations are
  contiguous, one Q8_0 block = two MMAs into a zero accumulator scaled by the
  row's block scale (products exact; only the f32 summation order differs),
  `W` warps splitting K (8; k/v has only 66 16-row tiles). Time is flat in
  rows: k/v 8.1 -> 3.8 us, o_proj 11 -> 7.2-8.1, q_side 12.2-13.8 -> 10.8-11.5
  (2-8 rows; 16 rows stay on the tile there). The unembedding stays on the
  tile except at <= 4 rows, where an FMA multi-row kernel
  (`gemm_q8_rows_l16_nb4_r4`, decode's lane layout: bit-identical per row to
  the decode GEMV) reads it in 277-281 vs 300-310 us. The FMA kernels are
  ALU/convert-bound past 2-4 rows (q_side 34 us at 16 rows): f16 activations
  are converted per row per chunk.
- `route`: the SIMT router (`router_k`) for verify rows: 5.1 us vs 10.7 +
  2.2.
- `hist`: `prepare_k`, `post_attn_k`, `moe_finish_k` write verify's conv
  history (`hist_rows!`), so no `conv_history` launches (-192 per verify).
- `draft`: one Draft graph per window, running only the `rows - 1` Markov
  steps the round verifies (-0.6 ms at 1 draft).
- `gate`: the message gate's down projection one rank row per CTA at 2-4
  rows (`GROUT_INKLING_GATE_RB`, 6.7 -> ~3.5 us), and `msg_gate_apply_rows_n`
  (4 rows per CTA, the gate weights read once per 4 rows).
- `moe`: expert-deduplicated SIMT NVFP4 GEMVs (`moe_{up,down}_nvfp4_dedup_simt`,
  decode's lane layout and arithmetic per token, same region layout as the
  tile dedup kernels) for verifies of <= 5 rows (`DEDUP_SIMT_MAX_ROWS`): up +
  down per layer 60 -> 40 us at 2 rows, 76 -> 65 at 4; 8 rows 107 -> 119 and
  16 rows 188 -> 239 lose (an expert with more than 4 of the rows is
  re-streamed per group of 4). A 16-token unrolled mask with 9 loads in
  flight was 152 registers and 4x slower than the tile; groups of 4 with 3
  loads in flight: 90-120 registers. MXFP8 stays per-assignment (SIMT dedup
  within 5% of it at every size).
- `rows16`: the 16-row n-gram verify on the per-row kernels and fused glue
  (`row_path`) instead of the prefill tiles: 17.9 -> 16.0 ms per round.
- `branch`: the decode graph's side-stream branches (k / v chains, message
  gates) in the verify graphs: -0.35 to -0.6 ms per round.

Per-size round cost (`inkling_verify_bench`, ms per round incl. upload,
commit, draft, verify, readback; median of 30; r1 = a plain step):

| rows (drafts) | 2.6K before | 2.6K after | 58K before | 58K after |
|---|--:|--:|--:|--:|
| 1 (plain) | 4.56 | 4.58 | 5.49 | 5.52 |
| 2 (1) | 9.79 | 6.30 | 11.06 | 7.65 |
| 3 (2) | 10.11 | 7.16 | 11.58 | 8.36 |
| 4 (3) | 10.82 | 7.91 | 12.32 | 9.43 |
| 6 (5) | 11.77 | 9.71 | 13.65 | 11.78 |
| 8 (7) | 12.26 | 10.72 | 14.51 | 13.32 |
| 16 (n-gram) | 17.96 | 14.63 | 21.78 | 18.44 |

Steps at 2.6K, one switch added at a time (r2 / r4 / r8 / r16): before
9.64 / 10.64 / 12.10 / 18.71; + q8 8.97 / 10.08 / 11.62 / 18.00; + route
8.55 / 9.62 / 11.51 / 17.93; + hist 8.20 / 9.22 / 11.03 / 17.91; + draft
7.58 / 8.81 / 11.03 / 17.92; + rows16 7.58 / 8.81 / 11.04 / 16.02; + gate
(rb 1) 6.62 / 8.42 / 10.91 / 15.59; + moe 6.64 / 8.45 / 11.08 / 14.80 (the
dedup threshold); + branch 6.28 / 7.88 / 10.55 / 14.16.

After, the 2-row round (nsys, PDL off, ms): verify ~4.9 (dense 1.33, NVFP4
1.77, message gate 0.92, attention 0.37, unembedding 0.30, router 0.25),
draft ~1.1 (its own base-logits unembedding 0.30, the 3 f16 layers' cuBLAS
GEMMs ~0.36, norms / attention ~0.25), commit 5 us. A 2-row round is now
1.4x a plain step (was 2.1x).

Numerics: `tests/inkling_simt_verify.rs` (MMA kernels within 3e-6 of the
decode GEMV per row; FMA kernels and the dedup MoE bit-identical to the
decode GEMVs), `tests/inkling_simt.rs` checks the folded history rows. KL
against fp32 (wikitext 4K, verify mode = 8-row blocks): 1.528e-3 / top-1
98.07% -> 1.522e-3 / 98.36%.

The draft policy re-times every size at warmup, so it picks the cheaper
windows by itself: `warm_spec_graphs`' table (ms per round, drafts 0..7, ng)
before 4.4 / 9.7 / 10.2 / 10.7 / 11.4 / 11.7 / 12.0 / 12.3 / 17.9, after 4.4
/ 6.2 / 7.0 / 7.7 / 8.5 / 9.3 / 9.8 / 10.4 / 14.0; it now verifies shorter
windows (tokens per round drops, tokens per second rises).

`inkling_bench --spec --forced --tasks json,free,rename -n 384 -r 2
--warmup 1 --ngram off,l16`, before / after interleaved (2 passes each,
t/s): rename off 276.4, 278.2 -> 370.0, 337.0; rename l16 272.1, 274.3 ->
368.4, 338.2; json off 331.6, 333.3 -> 409.3, 387.0; json l16 322.0, 324.8
-> 394.6, 394.1; free off 212.5, 218.3 -> 237.7, 235.3; free l16 213.7,
219.5 -> 236.4, 237.0. So +17-34% on copy-heavy text, +9-11% on free prose.

Server A/B (the 18 seeded requests of "MTP on by default": 6 prompts at
2.5K-59K x seeds 1-3, T=1, 512 tokens; ABBA, two server runs per arm;
decode t/s geomean): plain (`--no-mtp`) 196.2, MTP before 236.9 (0.95-1.71x
plain per request), MTP after 297.3 (1.20-2.24x plain; +25.5% over before).
Prose, which used to lose to plain decode at 16K, now wins: 16K prose
198-213 -> 244-276 vs plain 206-210; 58K prose 172-191 -> 235-267 vs
174-182.

Gates (defaults, PTX embedded): `inkling_simt` (9), `inkling_simt_gemv`
(2), `inkling_simt_verify` (2), `inkling_kernels` (10), `inkling_rejection`
(2), `inkling_mtp` (3), `inkling_sessions` (4), `inkling_prefix_cache` (2)
pass; pi at server defaults inventory 5/5 (3.1-4.1 s), ledger 5/5 (5.9-7.6
s).

Left: the NVFP4 MoE at 8-16 rows (tile dedup, near bandwidth for the
distinct experts); the draft's 3 f16 layers on cuBLAS (~0.36 ms) and its
second full unembedding pass for the base logits (0.30 ms); the message
gate down projection at 8 rows (6.8 us x 96); the q_side MMA at 16 rows.

## Tile <-> SIMT interop (2026-11-27; prototype code carried in this change, `GROUT_INKLING_SIMT`)

cuTile 0.5 can call SIMT device functions from a tile kernel
(`#[cutile::foreign]` + a `.tilelib`, linked by `tileiras --preview=simt
-l`), and cuda-oxide kernels can run on the same stream. Both work here
(RTX 5090, CUDA 13.5): the dev helper `simt/build.sh` builds
`simt/grout_simtlib` (`#[tile_export]` functions ->
`target/simt/grout_simtlib.tilelib`); the whole `#[kernel]`s (first in
`simt/grout_simtk`, now `oxide-kernels/`) are built and embedded by build.rs;
`src/inkling/simt.rs` declares and launches them; `tests/inkling_simt.rs`
checks a per-element call, a warp-shuffle call, a call under PDL, and
`route_topk_simt` bit for bit against `route_topk`.

What crosses the boundary (intra-kernel call): 1D tiles of f16/f32/f64/ints
(no bf16, no 2D: reshape), as per-thread register fragments; scalars as
rank-0 tiles. Sync scope is "none" or "warp": shuffles, `redux.sync`, ballot
work; shared memory, `__syncthreads`, cross-warp reductions and pointer
operands (cuTile 0.6 adds those) do not. Each call is a full memory-ordering
point for the kernel. NVIDIA's docs call custom SIMT implementations
unsupported in 13.5, and 13.5 preview bytecode will not run on 13.6+. A whole
cuda-oxide kernel has none of these limits (shared memory, block sync,
atomics, `dp4a`, cooperative grid sync, PDL via `AsyncKernelLaunchBuilder`).

Prototype, `route_topk` (`GROUT_INKLING_SIMT=1`: tile kernel with the top-8
on one warp via `topk8_128`; `=2`: whole SIMT kernel `route_topk_warp`).
`simt_topk_microbench`, us per kernel in a 200-launch graph:

| T | tile (8 serial rounds) | tile rank (grout-fusion) | tile + SIMT call | SIMT call, 1-warp CTA | whole SIMT kernel |
|--:|--:|--:|--:|--:|--:|
| 1 | 3.29 | 1.97 | 2.38 | 2.22 | 2.54 |
| 8 | 3.34 | 2.01 | 2.43 | 2.27 | 2.59 |
| 64 | 3.42 | 2.09 | 2.51 | 2.34 | 2.64 |
| 4096 | 72.79 | 39.70 | 9.83 | 9.45 | 4.22 |

JIT: the SIMT-call kernel takes ~57 ms frontend + ~150 ms tileiras (with
the library link), against ~78 + ~98 ms for `route_topk` and ~97 + ~198 ms
for the rank version; the disk cache keys it on the library's path and
SHA-256.

The tilelib version is bit-identical (selection only on the warp; sigmoid,
weight sum and scaling stay in tile code). The whole kernel picks the same
experts; ~1/3 of its weights differ in the last bit (libdevice `expf`, its
own sum order). Decode in the engine (`inkling_bench`, ABAB):

| `GROUT_INKLING_SIMT` (2 interleaved rounds, mean) | pp512 | tg128 | pp512 @ d4096 | tg128 @ d4096 |
|---|--:|--:|--:|--:|
| 0 (tile `route_topk`) | 7326 | 153.25 | 6811 | 147.34 |
| 1 (tile + SIMT call) | 7364 | 154.09 | 6858 | 148.18 |
| 2 (whole SIMT kernel) | 7370 | 154.01 | 6860 | 148.14 |

+0.5% decode (-0.035 ms/step, 48 visits x ~0.9 us, as the microbench
predicts) and +0.5-0.7% prefill; this workspace has no PDL. The rank tile
kernel from grout-fusion would save ~1.3 us per visit, more than either SIMT
version. Greedy 300-token CLI output: mode 1 identical to mode 0 (plain and
`--mtp`); mode 2 diverges after a few lines (last-bit weight differences).

Conclusions:
- At t = 1 every variant sits at the ~2 us per-kernel floor of a graph
  launch; the tile rank formulation is already the fastest. SIMT does not
  lower the floor, so latency-bound glue (norms, convs, gates, routing,
  `depth_attn`) is better served by PDL, fusion and wider grids in tile.
- SIMT wins where the work is real: route_topk at T = 4096 is 17x faster as a
  whole SIMT kernel (but that is ~3 ms of a ~400 ms 4096-token chunk).
- The big decode lever SIMT opens is weight streaming: whole-kernel
  MMVQ-style GEMVs (vector loads, warp per row, chosen occupancy, optional
  `dp4a`) for `gemv_q8` (0.66-1.21 TB/s) and the NVFP4 MoE GEMVs (~1 TB/s),
  where tile shape cliffs cap us; ~1.3 ms/step at 1.6 TB/s. Next to that,
  device top-k / top-p sampling (today a host round trip) and block scans.
- Intra-kernel calls are not worth productizing yet: preview-only, no
  measured gain, a second toolchain (pinned rustc 1.99.1 + rustc-dev,
  RUSTC_BOOTSTRAP) and out-of-cargo artifacts. Revisit when NVIDIA's CCCL
  Coop (sort / scan / top-k) tile libraries ship.

Update (2026-11-29): the "SIMT does not help latency-bound glue" conclusion
above held for one kernel replaced by one kernel. Replacing *chains* with
whole-row SIMT kernels (one CTA per row, shared-memory block reductions,
weights before the PDL wait) is +13-15% decode; see "Basalt-style fusion as
whole cuda-oxide kernels".
