# Muse Glimmer 1.5: status, measurements, open work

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
