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
