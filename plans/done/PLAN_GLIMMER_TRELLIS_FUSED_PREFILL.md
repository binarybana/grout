# Muse Glimmer: trellis prefill optimization (L2 staging, stream overlap, and optional fused GEMM)

Status: **done 2026-12-21** (0a, 0b and Phase 1 merged; 0c, the second stream, gave nothing and was dropped; results in
`src/glimmer/TRELLIS.md` §5e). The text below is the plan as revised after independent review, 2026-12-20. See
[Review decisions](#review-decisions) for answers to the original review questions and why Phase 0 was expanded ahead of a new fused kernel.

Numbers marked **measured** are from an RTX 5090 (logs: `~/.cache/grout-glimmer/trellis/fp8/out`, tables in
`src/glimmer/TRELLIS.md`). Numbers marked **est.** are arithmetic or extrapolation and have not been tested.

## Summary

- **Problem:** with trellis MLPs, prefill is ~16–20 ms slower than with NVFP4 MLPs across **48 to 2048 tokens** (38 vs 21 ms at 48,
  43 vs 27 ms at 128, 86 vs 68 ms at 512, 268 vs 240 ms at 2048). `grout-server` already routes 1–48 token text remainders through
  step blocks (~10 ms at 1–16, ~23 ms at 17–32, ~35 ms at 33–48), so the practical gap is largest at 33–512 tokens (and image prefills > 16 tokens).
- **Cause:** `linear_fp8` unpacks all 7.8 GiB of trellis weights to 1 byte/weight in device memory (20.7 GB), then runs `glm_gemm_fp8`
  to read them back. Unpacking costs 16–19 ms at *every* block size, and at short blocks (48–128) the read-back adds another ~13 ms.
- **Proposal (ordered by priority / ROI):**
  1. **Phase 0 (higher priority — helps 48–2048+ tokens, no new kernel family):**
     - **0a.** Speed up `t3_dequant8_body` (replace software `to_e4m3` + 8-inst nibble sum with hardware `cvt.rn.satfinite.e4m3x2.f32`
       and `decode_3inst_int`'s nibble sum) and add L2 eviction policies (`L2::evict_first` on packed loads, `L2::evict_last` on unpacked stores).
     - **0b.** Add small-`T` tile/split-K support to `glm_gemm_fp8` (fixing `down`'s current 52-CTA underfill on 170 SMs), then sweep
       24–48 MB L2-resident slices.
     - **0c.** Double-buffer the existing 115.87 MB `a.stage` buffer into two ~48 MB halves (zero extra VRAM) and overlap `t3_dequant8`
       with compute-bound `glm_gemm_fp8` on a second stream for medium/long prefills (256–2048+ tokens).
  2. **Phase 1 (only if Phase 0 still leaves >5–8 ms at 48–128 tokens):** a fused FP8 register-decode GEMM for 17–256 tokens,
     using **pre-scaled e4m3 weights** (halving accumulator register pressure and matching `fp8.rs` KL) and **shared-memory activation staging**
     with N-split warps.
- **Possible gain (est.):** ~10–18 ms across **48–2048 tokens** from Phase 0 alone; up to ~15–20 ms at 48–128 tokens if Phase 1 is also built.
- **Who notices:** users of the opt-in `--trellis-mlp`, as faster TTFT on both short chat turns and medium/long prompts (256–2048 tokens).

## Terms

- **T:** tokens in the block. **N:** outputs of a matrix. **K:** inputs of a matrix.
- **CTA:** thread block. **Warp:** 32 threads of a CTA.
- **Decode:** turning trellis symbols into numbers. **Unpack:** decoding into device memory.

## Background

### The matrices

52 layers, two trellis matrices each, 20.7 billion weights in total:

| matrix | N | K | followed by |
|---|---:|---:|---|
| `gate_up` | 39936 (two halves of 19968) | 6656 | SwiGLU: `silu(gate) * up` |
| `down` | 6656 | 19968 | norm |

Attention projections stay NVFP4 and are not part of this plan.

### The format

`3inst` trellis, R = 5, 6 or 7 bits per pair of weights. A block is 128 consecutive weights of one row, with one f16 scale.
Blocks of 8 rows are stored together as a tile of `64 R + 32` bytes, laid out so that each thread of a warp finds its bits at its
own index. A weight is `q * scale / sqrt(85)`, with `q` an integer in -30..=30 computed from a hash; no lookup table.

### Today's paths

| tokens in the block | path | weights |
|---|---|---|
| 1-16 | `trellis_body` in `oxide-kernels/src/glimmer.rs` | decoded in registers, f16 `mma.sync` |
| 17-48, text remainder | up to three blocks of the path above | same |
| more, and any other block above 16 | `Engine::linear_fp8` | unpacked to e4m3 (`t3_dequant8_body`), then `glm_gemm_fp8` (`src/glimmer/fp8.rs`) |

### Where the time goes (measured)

R = 6, `w4a4x2` prefill, default KV, depth 0. `GROUT_GLIMMER_PROFILE=1` synchronizes after every stage, so the stages add up to a
few ms more than a normal run.

| tokens | unpack | FP8 GEMM | **trellis MLPs** | NVFP4 MLPs | whole block, trellis / NVFP4, unprofiled |
|---:|---:|---:|---:|---:|---:|
| 48 | 16.4 ms | 12.7 ms | **29.1 ms** | ~10.1 ms | 38 / 21 ms |
| 128 | 16.9 | 16.2 | **33.1** | ~14.7 | 43 / 27 |
| 256 | 16.6 | 28.0 | **44.6** | ~24.3 | - |
| 512 | 16.1 | 46.0 | **62.1** | ~43.8 | 86 / 68 |
| 2048 | 18.9 | 145.6 | **164.5** | ~143.6 | 268 / 240 |

(The NVFP4 column is its FP4 GEMM total minus the trellis run's FP4 GEMM time, which is attention only. Activation quantization
is not included in either.)

At 17-48 tokens the GEMM's time hardly changes (13.0, 12.7 ms): it reads 20.7 GB at about 1.6 TB/s. That is the read-back cost, and
L2-resident slices or a fused kernel would avoid it as well as the unpacking write-back.

Notice also that **unpacking (16.1–18.9 ms) is almost the entire MLP gap at 256, 512, and 2048 tokens** (16.1 ms of the 18.3 ms gap
at 512; 18.9 ms of the 20.9 ms gap at 2048). Meanwhile, in `grout-server`, text remainders of 1–48 tokens already take step blocks
(`short_prefill`), which cost ~9.6–11.7 ms for 1–16 tokens (faster than NVFP4), ~23.4 ms for 17–32 (nearly tied with NVFP4's 21 ms),
and ~35.1 ms for 33–48. Optimizing the staged FP8 path therefore has a much broader payoff than a short-only fused kernel alone.

For comparison, the in-register path takes 6.0 ms for all 104 matrices at 8 tokens and 7.6 ms at 16 (measured, kernels alone).

## Does split-K reduce the number of decodes?

**Not directly.** For the `N x K x T` product, each weight takes part in T multiplications. It is decoded once for every separate
group of tokens that a decoding unit handles:

    decodes per weight = ceil(T / T_unit)

`T_unit` is the number of tokens covered by the warp that decodes, or by the whole CTA if it shares decoded weights through shared
memory. Cutting K, or cutting N, gives each unit *different* weights; neither changes how often one weight is decoded. Only a
larger `T_unit` does.

**Indirectly it can help, in two ways:**

1. **Between the warps of a CTA.** The existing kernel already does this: warp `i` of `W` takes every `W`-th block of K. Each warp
   decodes its own weights and nothing passes through shared memory. The cost is one set of partial sums per warp, added at the end.
   Splitting N between warps instead also decodes each weight once, needs no final sum, and lets warps share activations.
2. **Between CTAs.** A larger `T_unit` needs more accumulators (`N_unit * T_unit`), so `N_unit` must shrink or work per CTA grows, and
   fewer CTAs remain. `down` is the case that matters: with 64 outputs per CTA it has 104 CTAs for 170 SMs. Split-K by 2 gives
   208. It costs a second f32 output buffer and an addition.

So the design rule is: make `T_unit` as large as registers allow, and use split-K only to keep all SMs busy.

## Phase 0: optimize the staged FP8 path first (highest priority)

The staged FP8 path (`t3_dequant8_body` + `glm_gemm_fp8`) has three concrete, low-risk bottlenecks that together explain most of the
16–20 ms gap across **48–2048 tokens**. Fixing them avoids a new trellis kernel family, preserves `fp8.rs` KL, and improves medium/long
prompts where Phase 1 gives nothing.

### Phase 0a: remove the hidden ALU ceiling and add L2 cache policies in `t3_dequant8_body`

Today `t3_dequant8_body` (`oxide-kernels/src/glimmer.rs`) reads 8.4 GB (R = 6) and writes 20.7 GB (29.1 GB total) in 16.4 ms (~1.77 TB/s,
HBM-bound). However, it currently uses a ~14-instruction software `to_e4m3(f32)` per weight plus an 8-instruction nibble sum (~50
instructions/pair, ~518B instructions per block). If Phase 0b keeps the 20.7 GB write in L2, `t3_dequant8_body` will hit an **ALU ceiling
(~8–12 ms)** and mask the L2 speedup.

- **Replace software `to_e4m3` + nibble sum** with `decode_3inst_int`'s 4-instruction nibble sum and hardware `cvt.rn.satfinite.e4m3x2.f32`
  (1 instruction per pair on `sm_120`, exact same round-to-nearest-even finite semantics -> bit-identical). Cuts ALU by ~3x in ~20 lines.
- **Add L2 cache policies** using `createpolicy.fractional` (same pattern already used in `oxide-kernels/src/draft.rs`):
  `L2::evict_first` on packed weight loads (`t3_load` in dequant) and `L2::evict_last` on unpacked stores (`st_v4`). Without
  `L2::evict_first`, the 8.4 GB of streaming packed weights competes for L2 ways against the unpacked slice.

### Phase 0b: L2-resident slices (24–48 MB) + small-`T` SM occupancy in `glm_gemm_fp8`

Today's unpacked slices are 88.6 MB (`gate_up`, 3 slices) and 66.5 MB (`down`, 2 slices), against a 96 MB L2, so most of each slice spills
to HBM and is read back.

- **Fix `down` SM underfill first.** `glm_gemm_fp8` (`src/glimmer/fp8.rs`) currently has minimum `BN = 64` and no split-K. Even today's
  66.5 MB `down` slice (3328 rows) launches only `3328 / 64 = 52` CTAs at `T <= 64` on 170 SMs (30% occupancy; 104 CTAs at `T = 128`).
  Shrinking slices to 16 MB without changing `glm_gemm_fp8` would drop `down` to 13 CTAs and give a false negative. Add `BN = 32`
  and/or split-K (2–4x) for `T <= 128` in `glm_gemm_fp8` before sweeping slice sizes.
- **Sweep 24, 32, 40, and 48 MB slices** (not just 8–16 MB). Slices of 32–48 MB fit comfortably inside the 96 MB L2 while keeping launch
  counts reasonable (~430–650 pairs instead of ~1300 at 16 MB) and giving 2–3x more tiles per slice than 16 MB.
- **Same results:** slicing along N is bit-identical (and `BN = 32` is bit-identical; split-K only changes reduction order for small `T`).

### Phase 0c: double-buffered stream overlap for medium/long prefills (256–2048+ tokens)

At 256–2048 tokens, `glm_gemm_fp8` is tensor-core compute-bound (28–146 ms), while `t3_dequant8` uses no tensor cores and takes 16–19 ms.
The existing staging buffer `a.stage` is already `STAGE_ELEMS * 2 = 115.87 MB`, which holds **two ~48 MB FP8 slices with zero extra VRAM**.

- Unpack slice `i + 1` into the other half of `a.stage` on a second CUDA stream while `glm_gemm_fp8` runs on slice `i`, synchronized with
  lightweight CUDA events.
- At 48–128 tokens (bandwidth-bound) this won't hide bandwidth, so Phase 0b's L2 residency does the work there; at 256–2048+ tokens
  (compute-bound) it directly hides the 16–19 ms unpack cost — cutting the trellis gap on medium/long prefills from ~18–28 ms to near zero.

If Phase 0 brings 48 and 128 tokens within about 5–8 ms of NVFP4, stop here and skip Phase 1.

## Phase 1: fused kernel (only if Phase 0 leaves >5–8 ms at 48–128 tokens)

### Choice A (recommended): FP8 with pre-scaled weights

Same inputs as today's GEMM: `glm_quant_fp8` gives e4m3 activations and one scale per token.

1. Decode a pair of weights to integers `q` as now (9 instructions per pair), as f16x2.
2. Multiply by `f16x2(block_scale * inv_fp8_alpha)` (`hmul2`, 1 instruction per pair) and convert to e4m3x2 with
   `cvt.rn.satfinite.e4m3x2.f16x2` (1 instruction per pair, plus packing).
3. Multiply with `mma.sync.m16n8k32` on e4m3 operands, accumulating **directly into `acc`** across all K blocks (no separate per-block `blk`
   accumulator).
4. At the end multiply by `fp8_alpha` and the token's activation scale.

**Why pre-scale instead of converting raw integers `q` to e4m3:**
- **Halves accumulator register pressure:** accumulating per-block into `blk[NTI][4]` before `acc = fma(blk, block_scale, acc)` doubles
  accumulator registers (128 regs instead of 64 at `T_unit = 128, RM = 1`), forcing 1 CTA/SM and making `RM = 2` spill past the 255-register
  hardware limit. Pre-scaling eliminates `blk[NTI][4]` completely.
- **Already-validated precision:** `block_scale * inv_fp8_alpha <= 448 / 30 = 14.93`, so `q * scale` stays in `[-448, 448]` (fits f16 with
  headroom; anything underflowing f16 already underflows e4m3 subnormals) and produces the **same e4m3 weight values as `t3_dequant8_body`**,
  matching `fp8.rs`'s measured KL without introducing odd-integer bias on large `q`.
- **Instruction count:** adds 32 `hmul2` per 128-block (two rows × 16 pairs) while saving `4 * NTI` FMAs (exact break-even at `T_unit = 64`,
  net fewer instructions at `T_unit = 128`).

**Binding:** `cuda-oxide` at our pinned revision has the conversion, but no dense e4m3 `m16n8k32`. It would need a `ptx_asm!` wrapper.

### Choice B: f16

Extend `trellis_body` to more tokens (larger `NTI`). Least new code, no conversion, weights exact. But an f16 MMA covers half the K per
instruction. Extrapolating the measured 8 -> 16 token step (1.55 ms per 8 tokens, all layers):

| tokens | today | f16 fused (est.) | FP8 fused (est.) |
|---:|---:|---:|---:|
| 48 | 29.1 ms | ~14 | ~10 |
| 128 | 33.1 | ~29 | ~18 |
| 256, two groups | 44.6 | ~59 | ~36 |
| 512, four groups | 62.1 | ~117 | ~71 |

(FP8: 6 ms per pass over the weights plus 0.74 ms per 8 tokens, the slope of today's FP8 GEMM from 128 to 256 tokens. f16: the same 6 ms plus
1.55 ms per 8 tokens. Both assume linear scaling and no loss from loading activations, so they are more likely too low than too high.)

On these numbers FP8 stops paying between 256 and 512 tokens, and f16 soon after 128.

### Geometry to start from

- **Tokens:** `T_unit` = 32, 64 and 128 as variants, handled by every warp itself, so decoded weights never leave registers.
- **Outputs:** one or two 16-row m-tiles per warp. With `blk` eliminated by pre-scaling, accumulators take 64 registers/thread at
  `T_unit = 128, RM = 1` (or `T_unit = 64, RM = 2`), keeping register pressure well under the 255-register ceiling.
- **Warps & shared-memory activations:** 8 warps per CTA, **collaboratively staging the `[T_unit, 128]` FP8 activation tile in shared memory**
  (16 KB at `T_unit = 128`, 32 KB double-buffered; decoded weights stay in registers).
  - For `gate_up`: **split N across all 8 warps** (`W = 1`). With `RM = 1..2`, each CTA covers 128–256 output rows, cutting activation L2
    traffic by 4–8x (to ~14 GB total instead of ~41–110 GB with K-split warps) and eliminating the inter-warp reduction (`RED`) completely.
  - For `down` (`N = 6656`): 128 outputs/CTA gives only 52 CTAs, so use a hybrid split (e.g. 4 warps N × 2 warps K = 104 CTAs, with CTA
    split-K = 2 for 208 CTAs; or 2 warps N × 4 warps K = 208 CTAs) while still sharing the activation tile in shared memory.
- **Epilogue:** `gate_up` writes `silu(gate) * up` as f16, which replaces the separate SwiGLU step.

**Main risk: activations (mitigated above).** Without shared-memory activation staging and N-split warps, `RM = 1` with K-split warps
(`W = 4` on `gate_up`, `W = 8` on `down`) would produce only 32 / 16 outputs per CTA, inflating activation reads at 128 tokens to ~110 GB
over all layers. Staging `[T_unit, 128]` FP8 activations in shared memory across 8 N-split warps cuts this to ~14–28 GB.

## What must not change

- Blocks of 1-16 tokens: same kernels, same bits. Speculative verify depends on it.
- Long blocks: `linear_fp8` stays for everything above the crossover.
- NVFP4 MLPs: no change at all.
- No runtime compilation after warmup, and no extra device memory beyond the current arena (split-K partial sums must fit in it).

**One property would be lost.** Today all blocks above 16 tokens use the same arithmetic, so the result should not depend on how a prompt
is cut into them. A fused path sums in another order, so a 100-token remainder would differ in the last bits
from the same tokens inside a larger block. The same already happens between step blocks and prefill blocks.

## Steps and gates

| step | work | continue if |
|---|---|---|
| 0a | Optimize `t3_dequant8_body` (`cvt.rn.satfinite.e4m3x2.f32`, `decode_3inst_int` nibble sum, `L2::evict_first`/`evict_last` policies) | bit-equal to current `t3_dequant8`; proceed to 0b |
| 0b | Add `BN = 32` / split-K for small `T` in `glm_gemm_fp8`, then sweep 24–48 MB slices in `linear_fp8` at 48, 128, 256, 512, 2048, 8192 tokens | proceed to 0c |
| 0c | Double-buffer `a.stage` (two ~48 MB halves) and overlap `t3_dequant8` with `glm_gemm_fp8` on a second stream for `T >= 256` | **stop here** if 48 and 128 tokens are within ~5–8 ms of NVFP4; else proceed to Phase 1 |
| 1 | Microbenchmark (`examples/glimmer_trellis_bench.rs`, random matrices over 400 MB): pre-scaled FP8 fused `gate_up` (N-split warps + SMEM activations), R = 6, T = 48 and 128 | at least 25% faster than the Phase 0 staged version |
| 2 | `down` (hybrid N/K warp split, with and without CTA split-K); R = 5 and 7; T = 32, 64, 128 | same |
| 3 | Engine: dispatch by token count, warmup, profiler stage, `GROUT_GLIMMER_TRELLIS_FUSED=0` to switch off | at least 6–8 ms saved on a 128-token prefill over Phase 0 |
| 4 | Tune the crossover, and the 48-token limit of `short_prefill` in `src/glimmer/backend.rs` | - |

### Checks

- Kernel output against an f64 product of host-decoded weights, all formats, T = 17, 33, 48, 64, 100, 128, 256.
- The same bits for a token at every position and for every T in the kernel's range.
- KL and loss against BF16 on the six text sets, cut into blocks of 128 so that the new path is used. Limits as for the current FP8
  default: at most 1.15x the KL and 0.005 nats/token more loss than f16 MLPs.
- The six backend tests with R = 6, and a real-server run.
- Speed A/B against the untouched build in mirrored order (ABBA): kernel timings here spread by up to 12% between processes.

## Alternatives and lower-priority trellis work

- **Do nothing beyond Phase 0.** Likely the best outcome if Phase 0 brings 48–2048 tokens within ~5–8 ms of NVFP4, avoiding a new
  24-variant `ptx_asm!` kernel family for an opt-in format.
- **Share decoded weights through shared memory,** so that a CTA covers more tokens than one warp can. Raises `T_unit` past 128, at the cost of
  shared-memory traffic and barriers. Worth it only if the crossover proves to matter (note: staging *activations* in shared memory is much
  cheaper and already part of Phase 1).
- **Decode into FP4 instead of FP8.** Not possible without large errors: e2m1 has 8 magnitudes, the codebook 31.
- **Fuse `post_add_pre` + `fp8::quantize` for `gate_up` (lower priority):** NVFP4 fuses norm + quantize for `gate_up` (105 `quantize`
  calls vs 157 for trellis), but `fp8::quantize` is cheap; total `quantize` time is ~3.8 ms for both, so this saves at most ~1 ms.
- **Trellis on attention projections (`attn.q`, `attn.gate`, `attn.o`; lower priority):** 2.32 GiB NVFP4 / 1.58 ms M = 1 decode. Would save
  ~0.5–0.8 GiB VRAM and ~0.3–0.4 ms decode, but carries higher quality/KV risk than MLPs; decode is already 13–28% faster than NVFP4.

## Review decisions

Answers to the original review questions, folded into the revised plan above:

1. **Decode-count argument:** Correct (`ceil(T / T_unit)`). Splitting K or N partitions weights without lowering decodes per weight; only
   a larger `T_unit` (registers, shared memory, or L2/HBM staging) reduces decodes.
2. **Will 16–32 MB slices stay in L2?** Not without three prerequisites now added to Phase 0: (a) `L2::evict_first` on packed weight
   loads and `L2::evict_last` on unpacked stores so streaming packed weights don't evict the slice; (b) replacing software `to_e4m3` in
   `t3_dequant8_body` with hardware `cvt.rn.satfinite.e4m3x2.f32` so unpack doesn't hit an ~8–12 ms ALU ceiling once writes hit L2; and
   (c) adding `BN = 32` / split-K to `glm_gemm_fp8` so `down` doesn't starve 170 SMs. Sweep 24–48 MB rather than 8–16 MB to limit launch overhead.
3. **FP8 or f16 first?** Neither before upgraded Phase 0 (0a–0c). If Phase 1 is still needed afterward, go straight to FP8: `grout-server`
   already covers 1–32 tokens near NVFP4 speed via step blocks, and f16 stops paying off around 128 tokens.
4. **Rounding raw integers to e4m3 vs splitting odd values over two MMAs?** Neither — pre-scale by `f16x2(block_scale * inv_fp8_alpha)`
   before `cvt.rn.satfinite.e4m3x2.f16x2`. This eliminates the per-block `blk[NTI][4]` accumulator (halving accumulator registers from 128
   to 64 at `T_unit = 128, RM = 1`) and matches the already-validated KL of `fp8.rs`.
5. **For `gate_up`, split N or K between warps?** Split N across all 8 warps and stage the `[T_unit, 128]` FP8 activation tile in shared
   memory (16 KB at `T_unit = 128`). Cuts activation L2 traffic 4–8x and eliminates the inter-warp shared-memory reduction.
6. **Is losing cut-independence for short blocks acceptable?** Acceptable if Phase 1 is built, though Phase 0a–0c preserves it (modulo
   optional small-`T` split-K in `glm_gemm_fp8`).
7. **Is 15–20 ms on short turns worth a new kernel family?** Not as the first move. Phase 0a–0c is far smaller, requires no new trellis
   kernel family, and attacks the 16–19 ms unpack gap across **48–2048+ tokens** (including medium/long prefills). Only build Phase 1 if
   Phase 0 still leaves >5–8 ms on the table at 48–128 tokens.
