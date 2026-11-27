# Inkling-2-Mini performance notes

Numbers are from an RTX 5090 (2026-11-26), with `inkling_bench` for grout
(each line a fresh process, 4096-token prefill chunks) and `llama-bench` for
llama.cpp (Unsloth build `b12588-mix-c0c3de8`, `-ngl 99 -fa on`, measured
2026-11-22).

| Test | grout 11-22 | 11-25 (decode + DSpark) | basalt (prefill) | combined (11-26) | llama.cpp UD-Q4_K_XL | llama.cpp UD-Q8_K_XL |
|---|--:|--:|--:|--:|--:|--:|
| pp512 | ~3540 | 3516 | 7121 | 7084 | 2733 | 2489 |
| pp2048 | ~3790 | 3750 | 9512 | 9349 | 2837 | 2572 |
| pp4096 | | 3733 | 10161-10187 | 10194 | | |
| pp16384 | | 3650 | 9699 | 9688 | | |
| tg128 | ~87 | 140.5 | 122.8 | 145.8 | 95 | 85 |
| tg128 @ d4096 | ~81 | 136.5 | 116.7 | 141.7 | 94 | 84 |
| tg128 @ d16384 | ~70 | 131.5 | 110.3 | 135.9 | 91 | - |

The 11-25 column ran with its default 1024-token prefill chunks. Prefill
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

## Where decode time goes now (d4096, ~7.5 ms/step)

From `nsys` (see below), roughly:

| Kernels | ms/step | Notes |
|---|--:|---|
| NVFP4/MXFP8 MoE GEMVs | ~1.9 | ~1 TB/s; 1.6 GB of expert bytes per token |
| `gemv_q8` | ~1.6 | 1.1-1.65 TB/s; small shapes are latency bound |
| `depth_attn` | ~0.9 | 120 calls, 1-4 CTAs each at t = 1 |
| message gates | ~0.6 | |
| attention | ~0.55 | at 4K context |
| norms, convs, routing, q/rel post | ~1.4 | ~600 launches of 1-3 us |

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
- **Launch count** (~1650 kernels per step): fuse the per-layer chains of
  tiny kernels (q_post + rel_table, route_topk + router GEMV; the conv
  state updates are already fused into `kv_conv_cache` / `hidden_conv`). PDL is
  available in cuTile 0.5 (`programmatic_dependent_launch`, `gdc_wait_tko`)
  but needs every dependent load token-ordered after the wait.
- **Host overlap**: `cuGraphLaunch` of the ~1650-node graph takes ~160 us of
  host time per step. With token feedback in the graph (`select_reduce`
  writing `b.ids`, the position incremented on the device), generation could
  enqueue step N+1 before reading token N.

## Speculative decoding (`--mtp`)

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
n-gram copies verify 16 rows (`VERIFY_ROWS`), see `TGIVING_TODO.md` item 1.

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
  (plain partition loads are not), so it means rewriting each decode kernel.

## Still open (from the Basalt comparison)

- **Decode gaps and small kernels:** ~1.4 ms of the 8.3 ms step is time between
  1283 graph kernels. Next steps: PDL (token-threaded loads), a fused
  `mix_norm` (depth attention + norm + f16 out), one launch for k and v
  projections, `q_post` folded into `rel_table`.
- **Decode MoE GEMVs** run at ~0.85 TB/s with 144 CTAs per assignment set.
- **L2 prefetch of next-visit experts**, and **int8/FP8 tensor cores for the
  prefill dense GEMMs** (now ~13% of prefill).
- **128K context:** every one of the 48 layer visits keeps a full-length KV
  cache, so 128K needs ~25 GB; sliding layers only need 1024-entry rings.

## Agentic workloads (plan, 2026-11-26)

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
