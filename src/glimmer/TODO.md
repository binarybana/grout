# Muse Glimmer 1.5: status, measurements, open work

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

### Gates (base commit of change wwulompr, real weights, chunks 8192 and 2048)
- **G1** (Reference vs the f32 W4A16 oracle, prompts of 23 to 8999 tokens). Logits pass: mean KL per prompt <= 8.6e-5 (limit 1e-3),
  worst row 3.3e-3, top-1 100%, prefill and 16 teacher-forced steps.
- **The original per-layer limit (every row <= 2e-2) is not met** on p2600, p5000 and p9000 (6 rows; worst 4.6e-2). A few rows
  amplify f16 activation rounding by two orders of magnitude over layers 17-50: the error stays with the token when chunk edges
  move, is unchanged with a ring that never wraps, and the oracle with f16 casts shows the same (`GLIMMER_DRIFT=1`, `rounding_or_edge`).
  Replacement rule (`compare_with_casts`): median, p90 and max of the row errors <= 1.5x the largest of three f16-cast oracle runs,
  and rows near a multiple of 2048 no worse than others. Passes: 0.26 to 0.57 of the limits.
- **G3** (partitioning, rollback, snapshots) passes for Reference and for Fast with every KV format. In Fast, step blocks of 1..16
  rows equal serial decoding bit for bit, and graph replay equals eager.
- **NVFP4 chunk splits** (`nvfp4_splits`): `nvfp4,own` passes (top-1 98.8%, split KL 1.96e-2 <= 2.12e-2 against f16). Plain `nvfp4`
  **fails** by one row (97.9% < 98%), so it is for experiments only (`GROUT_GLIMMER_KV_PLAIN=1`) and this test fails as a whole.

### Quality of `nvfp4,own` KV (G2 limits: KL <= 1.15x that of f16 KV, loss <= +0.005 nats/token)
| KL against BF16 | f16 KV | nvfp4,own | plain nvfp4 |
|---|---|---|---|
| prefill, 4179 rows | 0.0659 | 0.0665 (1.01x), loss -0.00002 | 0.0675 (1.02x), loss +0.0031 |
| decode (prompt 2048, then up to 10K tokens in step blocks), 2736 rows | 0.0541 | 0.0607 (1.12x), loss +0.0029 | - |

- Decode is the real mix (prompt chunks read themselves exactly, generated rows are read back quantized): it passes, with less
  margin than the prefill figure suggests.
- Plain `nvfp4` has 3x the KL of `nvfp4,own` **against f16 KV** (prefill 2.1e-2 vs 7.0e-3) but only 1.5% more against BF16: the first
  isolates the KV rounding, the second is dominated by the W4A16 weights (0.066). 86% of the 2.1e-2 is the tool-chat set, where a few
  rows amplify any perturbation. The cause is the current chunk's own rows, which plain reads quantized and `own` exactly.
- Long context, KL(f16 || nvfp4,own) over 512 decoded rows: 6.0e-3 / 3.3e-3 / 2.3e-3 at 16K / 64K / 128K tokens of source code.
- **Decode at 16K to 27K tokens misses the loss limit.** Against f16 KV, 5 stretches of 2048 decoded tokens per text: +0.0061 +- 0.0013
  nats/token on source code and +0.0088 +- 0.0018 on technical prose (paired standard error, tokens taken as independent), KL 4.4e-3
  and 8.5e-3. All 10 stretches are worse than f16. Not explained: the G2 sets (up to 12K tokens) show +0.0029. Prefer f16 KV
  whenever it fits; `--kv-dtype auto` does so for a given context length, but `--max-seq-len auto` picks nvfp4,own.
- Needles (`examples/glimmer_needle.rs`, documents of 33K and 131K tokens, depths 2% to 97%): 5 of 5 with f16 and with nvfp4,own.

### Speed (W4A16, PDL off; f16 / nvfp4,own KV, ABBA, chunk 8192)
| depth | prefill from empty, tok/s | decode, tok/s | step of M = 1 / 2 / 4 / 8 / 16 rows, ms (f16) |
|---|---|---|---|
| 0 | - | 94.9 / 94.9 | 10.55 / 10.80 / 10.89 / 11.11 / 13.00 |
| 2K | 3512 / 3505 | 92.9 / 92.8 | 10.77 / 11.00 / 11.09 / 11.33 / 13.29 |
| 32K | 3700 / 3473 | 90.5 / 90.8 | 11.04 / 11.30 / 11.44 / 12.05 / 14.49 |
| 128K | 3090 / 2453 | 83.7 / 87.7 | 11.94 / 12.19 / 12.73 / 14.09 / 17.79 |

- nvfp4,own steps are 0 to 5% faster than f16 at 32K and beyond; its prefill is 6% slower at 32K and 21% slower at 128K.
- pp8192 from empty by chunk 1024 / 2048 / 4096 / 8192: 3219 / 3418 / 3621 / 3895 tok/s. At 2048 rows: cuBLAS 82% (at its peak), dequant
  9% (a fixed ~55 ms per chunk, why larger chunks help), attention 3.5% (17% at depth 32K).

### Open
- Why nvfp4,own costs more loss at 16K to 27K than on the G2 sets, and whether keeping the most recent generated rows in f16 removes it.
- Tool-chat position 4120: KL against the W4A16 oracle 0.07 to 0.22 depending on the chunk size (0.32 with an earlier attention
  kernel). f16 casts alone give 0.007 / 0.092 / 0.059 there, so the row is sensitive, but the largest values are not proven to be rounding.
- Context beyond 131K tokens was allocated, never run.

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
