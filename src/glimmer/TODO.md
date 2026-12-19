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
