# Inkling-2-Mini performance TODO

Where grout's Inkling decode still trails llama.cpp, and ideas for closing the
gap. Numbers are from an RTX 5090 (2026-11-22), with `inkling_bench` for grout
and `llama-bench` for llama.cpp (Unsloth build `b12588-mix-c0c3de8`,
`-ngl 99 -fa on`).

| Test | grout | llama.cpp UD-Q4_K_XL | llama.cpp UD-Q8_K_XL |
|---|--:|--:|--:|
| pp512 | ~3540 | 2733 | 2489 |
| pp2048 | ~3790 | 2837 | 2572 |
| tg128 | ~87 | 95 | 85 |
| tg128 @ d4096 | ~81 | 94 | 84 |
| tg128 @ d16384 | ~70 | 91 | - |

Grout prefills ~1.3-1.5x faster; llama.cpp decodes 1.1-1.3x faster.

How the precisions compare: UD-Q4_K_XL keeps the checkpoint's NVFP4 experts
(layers 0-19) and stores everything else as Q8_0 (MXFP8 experts in layers
20-23, attention, embeddings, lm_head). Grout uses NVFP4 + MXFP8 experts and f16
for the rest. UD-Q8_K_XL is NVFP4 + BF16 (its KL divergence from the
checkpoint is 0).

## 1. Host time between decode steps (~1.2-1.7 ms/step, ~12%)

Every `decode_step` (`engine.rs`, `read_logits`):

- allocates a fresh zeroed 800 KB `Vec<f32>` (200K vocab),
- copies the logits into it from pageable memory with `memcpy_dtoh_async`,
- runs `tanh` softcapping over all 200K values on the CPU,
- and then `pick` runs argmax or sampling on the host.

nsys shows the GPU idle for 1.2-1.7 ms between graph replays. Kernel time
inside the graph does not change.

The host gap also seems to explain an ordering effect: in a single long
`inkling_bench` process, tg128 @ d4096 drops from ~81 to ~69 tok/s after many
earlier prefill tests. GPU kernel time is unchanged and only the time between
steps grows. Allocator state is a plausible cause but has not been confirmed.

Ideas:
- Do softcap + argmax (and top-k/top-p sampling) on the device, as the Qwen3
  path already does with `--device-argmax`. Copy back only the token id, and
  the full logits only when a caller asks for them.
- If full logits are still needed, reuse a pinned host buffer instead of
  allocating per step.
- Capture the token feedback in the graph (argmax writes `b.ids` directly)
  so greedy decode needs no host round trip.

## 2. Decode attention at long context (~1 ms/step at 16K)

`attention_split` + `attention_merge` fixed the 24-CTA serial loop: attention
is now flat up to ~4K and ~1 ms/step at 16K. It costs 8 global-attention
applications per token (layers 5, 11x3, 17x3, 23) over the full context.

Remaining inefficiencies:
- Each of the 24 query heads loads its own K/V, so every KV head (GQA group
  of 3) is read 3x. L2 catches some of that.
- QK and PV are CUDA-core f32 multiply/reduce.

Idea: follow cutile-kernels' `attention_decode_kernel_grouped`
(`cuda-rust/cutile-rs/cutile-kernels/src/experimental/attention.rs`). One
CTA per (KV head, split) processes the whole query group, with `mma` for QK^T
and PV. The group of 3 probably needs padding to 4. P rounded to f16 for PV
matches the prefill kernel, but has to pass `inkling_reference` (decode logit
rel err mean < 0.03).

Also worth trying: different split counts for sliding layers (at most 1024
keys) and global layers, and a split count that follows context length
instead of a fixed `GROUT_INKLING_ATTN_SPLITS`. The decode graph fixes the
grid, so this needs an upper bound with empty splits exiting early, as today.

## 3. Dense weights read as f16 (~1.6 GB/token more than Q8_0)

Every decode step reads all dense weights in full: attention q/k/v/o/gate/rel
projections across 48 layer applications (the looped layers re-read theirs),
plus the 0.46B-parameter lm_head: ~1.75B elements, 3.5 GB as f16 vs ~1.9 GB
as Q8_0. Grout stores these as f16 and llama.cpp's Q4_K_XL stores them as
Q8_0, which likely explains most of its ~10% edge at short context (a 1.6 GB
difference is ~1 ms/step at ~1.6 TB/s).

Ideas:
- FP8 (e4m3 with per-channel or per-block scales) or int8 weights for the
  dense projections and lm_head, with cuTile/cuBLAS GEMV that dequantizes
  on the fly. Watch precision: the model is sensitive to MoE routing
  near-ties, so gate on `inkling_reference` as before.
- Fuse the tiny decode GEMVs where possible. cuBLAS split-K reduce
  (`splitKreduce_kernel`) and `dot_kernel` show up as separate launches per
  layer.

## How to measure

```bash
cargo build --release --features benchmarks --bin inkling_bench
flock /tmp/gpu.lock ./target/release/inkling_bench -p 512,2048 -n 128 -d 0,4096 -r 5
# run each tg test in its own process to avoid the ordering effect in item 1:
flock /tmp/gpu.lock ./target/release/inkling_bench -p 0 -n 128 -d 0,4096,16384 -r 5

# per-kernel decode breakdown (kernels launched from the decode graph):
flock /tmp/gpu.lock nsys profile --cuda-graph-trace=node --trace=cuda -o tg \
  ./target/release/inkling_bench -p 0 -n 128 -d 4096 -r 2 --warmup 1
```

Filter the exported sqlite on `CUPTI_ACTIVITY_KIND_KERNEL.graphNodeId IS NOT
NULL` to separate decode kernels from the prefill that sets up the context.
