# Inkling-2-Mini performance TODO

Numbers are from an RTX 5090 (2026-11-25), with `inkling_bench` for grout
and `llama-bench` for llama.cpp (Unsloth build `b12588-mix-c0c3de8`,
`-ngl 99 -fa on`, measured 2026-11-22).

| Test | grout (11-22) | grout (11-25) | llama.cpp UD-Q4_K_XL | llama.cpp UD-Q8_K_XL |
|---|--:|--:|--:|--:|
| pp512 | ~3540 | ~3430-3550 | 2733 | 2489 |
| pp2048 | ~3790 | ~3670-3800 | 2837 | 2572 |
| tg128 | ~87 | ~140 | 95 | 85 |
| tg128 @ d4096 | ~81 | ~133 | 94 | 84 |
| tg128 @ d16384 | ~70 | ~126 | 91 | - |

(Prefill ranges: the same build measures a few percent apart from one run to
the next; the 11-22 commit measured 3390 / 3640 on 11-25.)

Grout now decodes 1.4-1.5x faster than llama.cpp Q4_K_XL and still prefills
1.2-1.3x faster.

How the precisions compare: UD-Q4_K_XL keeps the checkpoint's NVFP4 experts
(layers 0-19) and stores everything else as Q8_0 (MXFP8 experts in layers
20-23, attention, embeddings, lm_head). Grout uses NVFP4 + MXFP8 experts, Q8_0
for the decode GEMVs of q/k/v/o and the unembedding, and f16 for the rest
(including the prefill GEMMs). UD-Q8_K_XL is NVFP4 + BF16 (its KL divergence
from the checkpoint is 0).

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
  `inkling_gemv_bench`. lm_head is stored as Q8_0 only (0.46 GB instead of
  0.92 GB); q/k/v/o keep f16 copies for prefill (+0.7 GB).
- **Decode attention**: `attention_split_grouped` handles a whole GQA group
  (and every token of a short chunk) per CTA with `mma` for QK^T and PV, so
  each KV head is read once. Global layers use 32 splits, sliding layers 16
  (`GROUT_INKLING_ATTN_SPLITS{,_SLIDING}`); empty splits exit early.
- **MoE GEMV tiles**: gate_up 64 x 256 with `occupancy = 4`, down 128 x 64
  (from 32 x 128): ~200 -> ~1000 GB/s at decode shape
  (`inkling_gemv_bench --moe`).
- **Message gate**: for short chunks, `msg_gate_down` fuses the two RMS norms
  with the rank-64 down projection (the norms factor out of the dot
  products), replacing prep + cuBLAS `dot_kernel` + `reduce_1Block`, and
  `msg_gate_apply` runs on 36 CTAs per token instead of 9. Prefill keeps the
  prep + GEMM path: the fused kernel re-reads the projection per token.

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
  tiny kernels (q_post + rel_table, kv_conv_cache + conv_state_update,
  hidden_conv + conv_state_update, route_topk + router GEMV). PDL is
  available in cuTile 0.5 (`programmatic_dependent_launch`, `gdc_wait_tko`)
  but needs every dependent load token-ordered after the wait.
- **Host overlap**: `cuGraphLaunch` of the ~1650-node graph takes ~160 us of
  host time per step. With token feedback in the graph (`select_reduce`
  writing `b.ids`, the position incremented on the device), generation could
  enqueue step N+1 before reading token N.
- **Speculative decoding** with the DSpark MTP head (see the `mtp`
  workspace).

## How to measure

```bash
cargo build --release --features benchmarks --bin inkling_bench --bin inkling_gemv_bench
flock /tmp/gpu.lock ./target/release/inkling_bench -p 512,2048 -n 128 -d 0,4096 -r 5
flock /tmp/gpu.lock ./target/release/inkling_bench -p 0 -n 128 -d 0,4096,16384 -r 5

# GEMV kernels in isolation (L2-defeating weight rotation):
flock /tmp/gpu.lock ./target/release/inkling_gemv_bench --configs 8:256:2,16:256:2,64:256:2
flock /tmp/gpu.lock ./target/release/inkling_gemv_bench --moe --configs 64:256:2,128:64:2

# per-kernel decode breakdown (kernels launched from the decode graph):
flock /tmp/gpu.lock nsys profile --cuda-graph-trace=node --trace=cuda -o tg \
  ./target/release/inkling_bench -p 0 -n 128 -d 4096 -r 2 --warmup 1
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
