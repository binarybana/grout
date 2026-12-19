# Review: Muse-Glimmer-1.5 implementation plan

Reviewed document: [`PLAN_MUSE_GLIMMER_1_5.md`](PLAN_MUSE_GLIMMER_1_5.md).

Scope: correctness gating, implementation sequencing, performance, memory accounting, and integration risks. This review includes spot-checks of existing grout kernels and speculative-decoding code. Model-specific claims have **not** been independently verified against the upstream checkpoint/reference.

## Summary

The overall architecture looks sound: a dedicated engine, staged W4A16 prefill, hybrid local/global KV storage, and deferring vision/speculation until text works are sensible choices.

**Revise the plan before implementation in three areas: KV-cache state semantics, the definition of numerical parity, and measurable correctness gates.** There are also concrete performance and memory-accounting issues.

The highest-value changes are:

1. Specify transactional KV handling for chunked prefill, speculation, and prefix-cache restoration.
2. Retain a slow, all-W4A16 reference path before introducing W4A4 and aggressive fusion.
3. Separate implementation correctness from quantization quality, with executable gates for each.
4. Treat decode/verify equivalence and small-M performance as things to measure, not consequences of choosing W4A16.
5. Distinguish memory capacity at 1M context from long-context correctness and usable latency.

## 1. Highest-priority correctness issues

### 1.1 A 2048-entry SWA ring is insufficient for naïve chunked prefill or speculative verification

**Relevant plan sections:** §2c, Phase 1 attention, Phase 3 prefix caching, Phase 5 rollback.

Suppose a full ring contains the previous 2048 tokens and the engine writes the next 2048-token chunk before computing attention. The first query in that chunk still needs most of the previous ring, which has just been overwritten.

The same issue occurs with a 16-token verify block, even before rejection: early queries need old entries overwritten by later speculative tokens.

Specify the storage/commit protocol now. For example:

- Keep committed local KV in the ring.
- Keep the current prefill/verify block in separate staging.
- Attention reads the union with absolute-position causal/window masks.
- Commit only the required suffix after attention; for speculation, commit only accepted rows.

An oversized position-tagged ring is another option, but its required capacity and lifetime invariants need to be explicit.

**Restoring ring offsets alone does not restore overwritten KV.** Phase 3 currently suggests that it does. Likewise, “recompute the last ≤2048 tokens” in §5 is not generally sufficient without a valid earlier state: those tokens themselves depend on earlier local and global context.

Add tests for:

- Positions around 2048 and 4096, including multiple wraps.
- Chunks smaller than, equal to, and larger than the window.
- Rejection at every speculative position.
- Prefix-cache resume after generation has overwritten the saved prefix's ring.

This is the most important design correction.

### 1.2 “W4A16 in both paths” does not establish identical arithmetic

**Relevant plan sections:** §2b and Gate 5.

The existing implementations illustrate the problem:

- `src/nemotron_decision/dequant.rs` specifies rounding each fully scaled weight to F16 before GEMM.
- The `FMT_NVFP4` path in `oxide-kernels/src/gemv.rs::row_dot` accumulates code products and applies block scales to partial sums.

Those are mathematically related, but they are not the same floating-point computation. A new MMA verify kernel adds different accumulation/reduction ordering.

Consequently, this implication is too strong:

> W4A16 decode + W4A16 verify ⇒ identical target distribution.

Matching activation precision removes one major discrepancy; it does not establish equivalence.

Add an explicit numerical contract covering:

- Weight dequantization and rounding order.
- Activation casts.
- Scale application.
- Accumulation precision and reduction behavior.
- Attention and normalization differences between single-token and block execution.

Then gate **serial teacher-forced decode versus block verification at every block size 1–16**, including logits and resulting KV state—not just a few free-running greedy sequences.

If strict greedy identity is mandatory, keep a canonical serial verification fallback. Otherwise, describe token identity as an empirical regression gate, not a consequence of choosing W4A16.

The same distinction applies to folding `qk_scale_factor` into the softmax scale: mathematical equivalence does not imply bit-level equivalence after casts, RoPE, and reductions.

### 1.3 Sandwich norms prohibit ordinary GEMM residual accumulation

**Relevant plan sections:** §2b, shared-component table, Phase 2 GEMV variants.

The model computes:

```text
h_new = h + post_norm(W @ x)
```

not:

```text
h_new = post_norm(h + W @ x)
```

Therefore, the usual `beta = 1` GEMM residual epilogue cannot directly accumulate O/down projection output into `h`.

Keep projection output separate, then fuse:

```text
post_norm → residual_add → next_pre_norm
```

The plan mentions the correct fused sequence elsewhere, but the `beta = 1` language is an implementation trap. Also, the referenced `src/cublas.rs::gemm_f16_f32out_raw` helper does not itself expose a beta argument.

### 1.4 The F16 safety argument overlooks an existing cast

**Relevant plan section:** §2d.

`src/dense_fp4.rs::silu_mul_tile` computes SwiGLU in F32, **then casts the result to F16 before NVFP4 quantization**. Therefore, F32 computation inside the fused kernel does not protect its output from F16 overflow.

Audit actual cast boundaries, not only nominal buffer types. Include:

- Finite-value checks before and after casts.
- Underflow/zeroing and saturation rates, not just maximum magnitude.
- Quantizer block-scale saturation.
- BF16-versus-F16 error even when neither overflows.

Make BF16 fallback an explicit implementation requirement: the existing `nvfp4_to_f16` and F16 cuBLAS path do not automatically become BF16-capable by changing a configuration flag.

## 2. Make the correctness gates executable

### 2.1 Separate implementation correctness from quantization quality

Phase 0 currently allows “BF16 **or** W4A16 NVFP4” as the baseline. These answer different questions:

| Comparison | What it establishes |
|---|---|
| Engine vs independent reference using the same checkpoint and arithmetic policy | Implementation correctness |
| Quantized reference vs original BF16 model | Checkpoint/quantization quality |
| Static W4A4 vs dynamic W4A4 vs W4A16 | Serving-policy tradeoff |
| NVFP4 KV vs unquantized KV | Incremental cache-quantization cost |

Keep these as separate reports. If BF16 is unavailable, explicitly mark quality attribution as unverified rather than substituting another baseline silently.

Pin the full checkpoint revisions and reference-library commits/versions. Norm-weight means are useful sanity checks, but the upstream forward implementation should determine centered versus uncentered normalization.

### 2.2 Define metrics and thresholds before optimization

“Within tolerance,” “passes KLD,” and “coherent answers” are not yet gates.

Specify:

- Per-op/per-layer absolute and relative error criteria.
- Mean and tail KL, top-1 disagreement, and teacher-forced loss delta.
- Dataset, prompt lengths, sample counts, seeds, and arithmetic modes.
- Separate short-context and long-context thresholds.

**Top-k logprobs alone do not provide full-vocabulary KL.** Either compute full-vocabulary KL online and save aggregates, or clearly label a top-k-plus-tail metric as a coarse-grained lower bound. Renormalized top-k KL can hide substantial tail errors.

Two or three prompts are good smoke tests, not enough to select precision policies. Add coding, tool-heavy histories, repeated text, multilingual inputs, and long-context retrieval.

### 2.3 Test execution partitioning and cache representation explicitly

The W4A4-prefill/W4A16-decode policy means the result can depend on whether a token was prefetched, decoded, or recovered from a prefix cache.

Add a matrix comparing:

- One-shot versus chunked prefill.
- Different chunk sizes, especially the final short chunk.
- Cold execution versus cached-prefix continuation.
- Serial decode versus block verification.
- Eager versus CUDA graphs.

For deliberately different arithmetic policies, measure and budget the drift rather than require bit equality.

For NVFP4 KV, specify whether attention sees the current chunk's quantized KV or an unquantized temporary copy. The existing Qwen4 implementation supports an “own chunk” distinction; copying its implementation without choosing the semantics can introduce another chunk-size dependency.

### 2.4 Specify the speculative sampling algorithm

The existing `src/qwen4/engine_spec.rs` uses **point-mass drafts**: sample from the target, accept when that sample equals the draft, otherwise emit the target sample. This is a valid exact method for deterministic proposals.

If DFlash's candidate selector is deterministic, that is a good initial implementation. If proposals are stochastic, their actual conditional proposal probabilities must be available for general rejection sampling. Unary softmax probabilities are not automatically the distribution induced by the selector.

Also:

- Apply all sampling transforms consistently to target distributions.
- Define RNG indexing by logical position, independently of draft/verify scheduling.
- Test EOS, stop sequences, output limits, cancellation, and rejection rollback.

`scripts/spec_dist_chi2.py` currently prints statistics; it does not enforce a failing exit status. Treat it as a diagnostic until sample-size, significance, multiple-testing, and failure rules are added. A non-significant result alone is not proof of equivalence.

## 3. Recommended implementation sequencing

Keep the broad milestones, but change their internal order:

1. **P0: freeze the reference and numerical contracts.** Include tiny golden fixtures for dequantization, quantization codes/scales, normalization, RoPE, masks, and tokenization.
2. **P1a: implement a slow, all-W4A16 text baseline.** Use staged dequantization and simple kernels. Avoid introducing W4A4 activation quantization and aggressive fusion at the same time as the architecture.
3. **P1b: establish cache semantics.** Complete ring wrap, chunking, snapshot, commit/rollback, and absolute-position tests.
4. **P1c: introduce W4A4 prefill as a separately gated optimization.** Retain the baseline behind a debug/reference option.
5. **P2: optimize one axis at a time.** SIMT GEMV → fusion → NVFP4 KV → sampler → graphs, with parity and performance checks after each.
6. **Bring a minimal server path forward once text is correct.** Template/parser work can run independently of GPU optimization. This provides useful coding-agent testing earlier.
7. **Implement a small target-only verify/rollback harness before the full drafter.** Feed predetermined candidate blocks through it. Do not discover numerical and cache-rollback problems after implementing all of DFlash.

Vision and DFlash can remain later, or be reordered according to which capability matters more.

The day estimates look optimistic for the stated scope. In particular, exact verification semantics, long-context attention, and DFlash state handling deserve separate milestones rather than being hidden inside kernel implementation estimates.

## 4. Performance and memory improvements

### 4.1 Avoid dequantizing the whole LM head for one token

**Relevant plan section:** Phase 1, step 5.

The F16 LM head is:

```text
202048 × 6656 × 2 bytes ≈ 2.505 GiB
```

It does not fit in the proposed ~110 MiB staging buffer.

For last-token logits, use the native NVFP4 GEMV from the start, or explicitly tile the vocabulary through staging. Computing one activation row does not mean reading only one weight row.

### 4.2 Correct the attention dequantization cost estimate

For one layer's fused QKVG and O matrices, packed reads plus F16 writes are approximately:

```text
(8704 + 4096) × 6656 × (0.5625 + 2)
≈ 218 MB
```

At 1.79 TB/s, that is already **~0.122 ms/layer**, before conversion overhead and before cuBLAS reads the expanded weights. Thus the stated `<0.1 ms/layer` is below this simple bandwidth floor.

Staging is still a reasonable initial strategy. Benchmark the full **dequantize + GEMM** pipeline.

### 4.3 Treat small-M W4A16 performance as a hypothesis

A bandwidth roof does not establish that the proposed MMA kernel will attain it. Decode, dequantization instructions, register pressure, tile reuse, and occupancy can dominate.

Build early microbenchmarks for the actual shapes at `M = 1, 2, 4, 8, 16, 32`, comparing:

- SIMT.
- Register-dequantizing MMA.
- Staged cuBLAS.
- W4A4 where permitted.

Choose crossovers from measurements rather than fixing them at `M = 16`.

Also prioritize **GQA KV reuse across the 16 query heads sharing a KV head**. Cache capacity savings do not automatically translate into proportional bandwidth savings if kernels repeatedly load the same KV.

### 4.4 Separate “fits at 1M” from “usable at 1M”

The memory calculation is encouraging, but 13 full-attention layers still make prefill quadratic.

At 1,048,576 tokens, causal QK+AV work for those global layers alone is approximately **117 PFLOP**:

```text
2 × 13 layers × 32 query heads × 128 head dimension × sequence_length²
```

Even assuming sustained 210 TFLOP/s, that is roughly **nine minutes**, excluding linear layers and other overhead.

Publish separate results for:

- Allocatable context.
- Successfully executed context.
- Long-context accuracy.
- TTFT and decode latency at that context.

A 32K accuracy gate does not validate a 1M-context claim.

### 4.5 Expand peak-memory accounting

Include:

- Vision activations at maximum image size.
- Verify logits and hidden-state taps.
- Prefix snapshots and rollback/staging buffers.
- Draft context and convolution state.
- Graph pools, allocator overhead, and loading/fusion temporaries.

Use CUDA-reported capacity/free memory for `--max-seq-len auto`, rather than deriving device capacity from the marketed “32 GB” label. Reserve memory for optional components before allocating a maximal KV cache.

For speculation, replace assumed acceptance with measured:

```text
emitted tokens / (draft + verify + commit + sampling + synchronization time)
```

Keep speculation opt-in until it demonstrates net benefit on representative workloads.

## 5. Smaller additions

- **Vision:** Pillow `resample = 1` is LANCZOS, not bilinear. When padding head dimension 96→128, retain attention scaling by `1/sqrt(96)`.
- **Parser:** test arbitrary stream splits, unfinished headers, literal ATEM-looking text, malformed parameters, and cancellation. Do not emit ambiguous recipient text as user content before classification.
- **Templates:** freeze the clock in golden tests; explicitly distinguish passing a JSON schema in the prompt from enforcing constrained JSON output.
- **Configuration:** validate the actual layer schedule and tensor manifest, not just divisibility.
- **Scope language:** remove “NVFP4 is strictly better” than INT4 unless supported by measurements for these checkpoints and implementations.

## Bottom line

The plan is a strong starting point. Make transactional KV handling, a retained slow reference path, and explicit numerical/quality gates prerequisites for optimization. Those changes should reduce debugging risk substantially without changing the overall architecture.
