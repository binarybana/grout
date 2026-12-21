# Muse Glimmer: faster prefill attention over the NVFP4 KV cache

Status: **done 2026-12-19** (expanded KV, then MXFP8 attention; results in `src/glimmer/TODO.md`, "Attention and KV"). The text below is the
original proposal. Written for an independent review; see
[Questions for the reviewer](#questions-for-the-reviewer).

Numbers marked **measured** come from `src/glimmer/TODO.md` and the benchmark logs behind it (RTX 5090, final or
near-final kernels). Numbers marked **est.** are arithmetic and have not been tested.

## Summary

- **Problem:** with the default NVFP4 global KV cache, prefill attention on the global layers runs at less than half the
  speed of the f16 cache. At 128K depth, a 2048-token prefill chunk runs at 1554 tok/s instead of 2257.
- **Likely cause:** `gl_attend` expands every cached K / V tile from NVFP4 to f16 once per query tile and head. For a
  2048-token chunk that is 512 times per tile, always with the same result.
- **Proposal:** for each global layer, expand the cache once into an f16 scratch buffer shared by all global layers,
  then run the existing f16 attention kernel on it.
- **Upper bound on the gain:** the f16 cache's speed, about 1.45x at 128K depth.
- **Main open problem:** the buffer takes 1 KiB per token of context, so 1 GiB at 1M tokens. That does not quite fit
  the current memory plan for the largest automatic configuration.

## Background

### Model and cache

- 52 text layers in the pattern local, local, local, global: 39 local and 13 global.
- 32 query heads, 2 KV heads, head dimension 128. Each KV head serves 16 query heads.
- Local layers use f16 rings (window 2048). **They are not affected by this proposal.**
- Global layers have a linear cache with 4 blocks per layer (K and V for each of the 2 KV heads):

| format | tensors per layer | bytes per token per layer |
|---|---|---|
| f16 | `kv [4, rows, 128]` | 1024 |
| NVFP4 | `kv4 [4, rows, 64]` + `kv4s [4, rows, 8]` | 288 |

NVFP4 here means e2m1 codes with one e4m3 scale per 16 channels and a global scale of 1.

### Fixed decisions

- NVFP4 is the default global KV format, in the variant `nvfp4,own` ("own chunk exact"). This is a user decision and
  is not up for review here. `--kv-dtype f16` opts out.
- "Own chunk exact": queries in a prefill chunk read that chunk's own keys and values as exact f16. Keys from earlier
  chunks are read quantized.
- Blocks of 1 to 16 rows (decode and speculative verify) read their own keys quantized, so that a verified row has the
  same bits as a decoded one. They use separate kernels (`glm_attn_split_nvfp4`, `glm_attn_merge`). **Those must not
  change.**

### Current prefill path

All in `src/glimmer/attn.rs`, for blocks of more than 16 rows:

1. `gl_prep` normalizes Q and K. On global NVFP4 layers it encodes K / V into `kv4` / `kv4s`, and it also writes the
   exact f16 rows to `GlimmerKv::own [4, t_max, 128]`. Row 0 of `own` is position `pos0`, the chunk's first position.
2. `gl_attend` runs one CTA per 64 query tokens x 1 head. Each CTA:
   - walks the cache in 64-key tiles up to `pos0`, calling `load_tile` -> `nvfp4_decode` for K and again for V;
   - then walks the tiles of `own`;
   - keeps a running softmax (`m`, `l`, `acc`) over all tiles;
   - applies the output gate.

The kernel has compile-time switches `LOCAL`, `NV` and `OWN`. An f16 global cache uses the same kernel with all three
set to 0.

## The problem

### Measurements

`examples/glimmer_attn_bench.rs`, one global layer, 2048-row prefill chunk, K / V zero-filled, times including `gl_prep`
(26 us) (**measured**):

| context | f16 | NVFP4, own exact |
|---|---|---|
| 2K | 0.598 ms (172 TFLOP/s) | 1.142 ms (90) |
| 32K | 5.857 ms (194) | 13.608 ms (83) |
| 128K | 22.905 ms (194) | 53.352 ms (83) |

Whole model, W4A16 arithmetic (**measured**):

| test | f16 | NVFP4, own exact |
|---|---|---|
| 2048 tokens, empty cache | 3519 tok/s | 3512 tok/s |
| 2048 tokens at depth 32K | 3078 tok/s | 2668 tok/s |
| 2048 tokens at depth 128K | 2257 tok/s | 1554 tok/s |
| 97,959-token prompt, time to first token | 21.96 s | 27.59 s |
| 300,224-token prompt | 124.8 s | 183.9 s |

The two sets agree: the kernel gap at 128K is 30.4 ms x 13 layers = 396 ms, and the whole-model gap is about 410 ms.

### Likely cause

A 2048-token chunk has 32 query tiles and 32 heads, so 1024 CTAs. The 16 heads of a KV head read the same K / V, so
each cached tile is decoded 32 x 16 = **512 times per chunk**. With 8192-token chunks it is 2048 times.

The f16 and NVFP4 cases use the same kernel source, tile sizes and occupancy hint. They differ in the decode, the size
of the loads, and the separate pass over `own`. The decode has not been isolated from side effects such as register
pressure. The proposal avoids both, because it runs the f16 specialization.

### Already tried or known

- cuTile `unpack` + `convert_tile` from e2m1 is much slower (19 TFLOP/s) than the current integer bit tricks (75 at the
  time of that comparison).
- Tile sweep for f16: 64 x 64 at occupancy 2 is best. Sharing K / V between heads in one CTA loses: 8 tokens x 16 heads
  reaches 55-58 TFLOP/s, 4 x 16 reaches 121-139. That sweep used f16; sharing would save more work with NVFP4.
- `src/glimmer/TODO.md` dismisses "a decoded f16 copy per layer" because it needs the memory NVFP4 is meant to save.
  This proposal differs: **one** copy, reused by all 13 layers.

## Proposal

Add one scratch tensor `kv_x [4, rows, 128]` in f16, with the layout of an f16 global cache. For each global layer of a
prefill chunk (more than 16 rows, `nvfp4,own`):

1. **Encode, as now.** `gl_prep` writes the chunk's K / V to `kv4` / `kv4s`.
2. **Expand.** A new kernel, `gl_expand`, decodes rows `[0, pos0)` of `kv4` / `kv4s` into `kv_x`.
3. **Add the exact rows.** The chunk's f16 K / V go to rows `[pos0, pos0 + t)` of `kv_x`. This replaces `own`.
4. **Attend.** `gl_attend` runs with `LOCAL = NV = OWN = 0` on `kv_x`.

The next global layer overwrites `kv_x`. Nothing in it needs to survive between layers or chunks, so rollback,
truncation, snapshots and resume are unaffected.

### Cost of expanding

At 128K, each layer reads 36 MiB and writes 128 MiB. At about 1.5 TB/s that is ~0.1 ms (**est.**), against a saving of
~30 ms. Re-expanding the whole prefix for every chunk is therefore acceptable: for a 300K prompt with 8192-token
chunks, the total is under 100 GB of traffic, or ~0.06 s (**est.**).

### Implementation points

- **The tile that contains `pos0`.** `pos0` need not be a multiple of 64. Steps 2 and 3 can then write the same 64-row
  tile, so they need either masked writes or a strict order (expand first, exact rows second).
- **Who writes the exact rows.** `gl_prep` already has `scatter_rows`, which handles arbitrary positions and dead rows.
  It could write to `kv_x`, but then it runs before `gl_expand`, which must not touch rows at or past `pos0`.
- **Kernel ordering.** The cuTile kernels contain programmatic dependent launch calls (`gdc_wait`,
  `gdc_launch_dependents`). With `gl_expand` between `gl_prep` and `gl_attend`, the attention must still see the
  finished writes of both. `gl_expand` should wait before it releases its dependents.
- **Buffer stride.** `gl_prep` and `gl_attend` derive the block stride or tile count from `cache_rows`. The simplest
  version gives `kv_x` as many rows as the cache. A smaller buffer needs its own row count.
- **Expand only what is needed.** The grid should cover `pos0` rows, not the capacity.
- **Kernel compilation.** NVFP4 mode would need the f16 global specialization of `gl_attend` plus `gl_expand`. Both
  must be covered by JIT prewarming, or the first request pays for compilation.
- **Keep the current kernel** for the fallback below, for plain `nvfp4`, and for the reference path at 16 rows or fewer.

### Memory

| context capacity | `kv_x` |
|---|---|
| 128K | 128 MiB |
| 300K | ~300 MiB |
| 1M | 1024 MiB |

Removing `own` gives back 2 MiB at chunk 2048, or 8 MiB at chunk 8192.

**This is the weakest part of the proposal.** The automatic configuration with images and the drafter plans 1,048,576
tokens at chunk 8192 using 13,581 of 14,591 MiB (**measured**). That leaves 1010 MiB, slightly less than the ~1016 MiB
net increase. The planner would then shrink the prefill chunk (it drops the drafter last), which could cost part of
the gain. The planned total already includes a 512 MiB "spare" item, so the shortfall is a matter of reserve policy, not
proof that it cannot run. Options:

| option | for | against |
|---|---|---|
| A. Size for full capacity; use today's kernel if it does not fit | simplest | no gain in the largest automatic configuration |
| B. Cap at S tokens: f16 tiles below S, NVFP4 decode above | bounded memory, partial gain at any depth | a second load path in the hot loop, which has been costly in this kernel before |
| C. Allocate or grow on demand | short prompts pay little | allocation can fail mid-request; works against the fixed memory plan |
| D. Process the keys in segments, saving `m`, `l`, `acc` between passes | small buffer at any depth, full benefit | state is 130 f32 per query row and head: ~34 MiB at chunk 2048, ~136 MiB at 8192; larger kernel change |

My suggestion is A first, because it tests the main idea with the least code. Then B or D if long automatic contexts
matter in practice. In A, the planner should treat `kv_x` as optional and give it up **before** the chunk size or the
drafter.

## Expected result

The f16 column above is the ceiling. Expanding costs a little, so expect to land just below it.

| test | now | ceiling | gain |
|---|---|---|---|
| 2048 tokens at depth 32K | 2668 tok/s | 3078 tok/s | 1.15x |
| 2048 tokens at depth 128K | 1554 tok/s | 2257 tok/s | 1.45x |
| 97,959-token prompt | 27.6 s | 22.0 s | 1.26x |
| 300,224-token prompt | 183.9 s | 124.8 s | 1.47x |

There is almost no gain below a few thousand tokens, and none for decode. The saving is independent of the MLP
arithmetic, so it would add to a switch to W4A4 prefill, where attention is a larger share of the time.

## Numerics

- `nvfp4_decode` is documented as exact in f16. `kv_x` should therefore hold exactly the values attention uses today.
- **Output bits may still change.** Today the chunk's own keys form tiles counted from `pos0`, after the cached tiles.
  In `kv_x` they form tiles at absolute positions. When `pos0` is not a multiple of 64, keys are grouped differently,
  so sums are rounded differently. The result should match the f16 path's summation order.
- No change is expected in KL beyond rounding noise. This has to be measured.

## Validation

1. **Expansion:** `kv_x` equals a host decode bit for bit, for random codes and scales, including zero and extreme
   scales.
2. **Boundaries:** `pos0` at 0, 1, 63, 64, 65 and large unaligned values; chunks of 17, 64, 2047, 2048 and 8192 rows.
   Fill stale rows with NaN first, to catch reads past the live range and ordering mistakes.
3. **Attention:** compare with today's kernel and with the f32 oracle (`tests/glimmer_attn.rs`). Require no larger
   error against the oracle than today.
4. **Cache behaviour:** `tests/glimmer_kv.rs` (rollback, truncation, snapshots, partitions).
5. **Model:** `nvfp4_splits` and the logit and resume gates in `tests/glimmer_reference.rs`; KL against BF16 with
   `examples/glimmer_kld.rs`; `examples/glimmer_needle.rs` at 300K.
6. **Decode unchanged:** identical bits for blocks of 1 to 16 rows.
7. **Speed:** old and new builds in ABBA order at depths 0, 32K and 128K, plus a full 300K prompt.
8. **Memory:** plans and actual use for the automatic, 1M, image and drafter configurations.

**Proposed acceptance:** at least 90% of f16 speed at depths 32K and 128K, no slowdown at depth 0, all existing gates
at their current status, and no configuration losing chunk size, context or drafter because of the buffer.

## Alternatives

- **Faster decode inside `gl_attend`.** Needs no memory, but still decodes each tile hundreds of times.
- **Sharing one decoded tile among several heads or query tiles in a CTA.** Needs no global buffer. The f16 sweep was
  discouraging, but it was not repeated for NVFP4, where sharing saves more.
- **Low-precision attention** (block-scaled FP4 or FP8 multiplies directly on the cached codes). Could beat f16 speed,
  but it changes the arithmetic and needs its own quality gate. Nemotron-Decision has an FP8 attention kernel at ~412
  TFLOP/s (`src/nemotron_decision/fmha_fp8.rs`).
- **Use `--kv-dtype f16` when it fits.** Already available. Costs 13 KiB per token instead of 3.66.

## Questions for the reviewer

Please check the claims against the code instead of relying on this document.

1. Is repeated decoding really the main cost, or could something else explain the gap (register pressure, occupancy,
   the separate pass over `own`)? Is there a cheap experiment to settle it first?
2. Is the ordering between `gl_prep`, `gl_expand` and `gl_attend` safe, especially in the tile that contains `pos0`?
3. Which memory option is best, given that the largest automatic configuration does not quite fit? Is there a better
   one?
4. Could low-precision attention on the stored codes make this change obsolete? If so, is this still worth doing first?
5. Are there consumers of `own`, `kv4` or the attention variants that this plan overlooks (drafter, images, snapshots,
   CUDA graph capture, prewarming)?
6. Are the validation steps and acceptance limits sufficient?

## Code map

| what | where |
|---|---|
| Attention dispatch, `variant`, `prep`, `attend` | `src/glimmer/attn.rs` |
| `gl_prep`, `gl_attend`, `nvfp4_encode`, `nvfp4_decode`, `load_tile`, `load_own` | `src/glimmer/attn.rs`, module `glimmer_attn_kernels` |
| Cache layout, `own`, block protocol, snapshots | `src/glimmer/kv.rs` |
| Layer loop | `src/glimmer/engine.rs`, `forward_block` |
| Memory plan | `src/glimmer/memplan.rs` |
| Decode / verify attention | `oxide-kernels/src/glimmer_attn.rs` |
| JIT prewarming | `src/jit_prewarm.rs` |
| Measurements, rulings and gates | `src/glimmer/TODO.md`, `src/glimmer/REFERENCE.md` |
