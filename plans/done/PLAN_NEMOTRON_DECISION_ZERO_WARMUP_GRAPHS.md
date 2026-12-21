# Nemotron-3.5-Decision: Length-Independent CUDA Graphs & Zero-DivHint JIT Warmup Plan

Status: **done 2026-12-18** (host-dispatched regime graphs, not conditional ones; results: `src/nemotron_decision/TODO.md`).

## 1. Problem Statement & Motivation

Today `grout-decision` pays two separate length-dependent warmup costs:

1. **cuTile JIT specialization explosion (`server/engine_exec.rs`):**
   - Every native kernel takes tensor views of exact shape `&[t, ...]` (and `a.k`/`a.v` with head stride `t * HEAD_DIM`, plus `fmha` scalar `t as i32` and `even_k`).
   - cuTile keys its in-memory L1 cache on `shape_div`, `stride_div`, and `scalar_hints` (`odd, 2, 4, 8, 16, 32, 64+`). Combined with G1/G2 small-`M` tile cutoffs (`128 / 256 / 320 / 512`), `PREWARM_ACCURACY` (18 lengths) + `PREWARM_PACKED` (5) + `PREWARM_FP8_OFFSETS` (6) runs **29 serial synthetic forward passes** at startup (**~10–13.5 s** even with a warm disk cache and mimalloc; ~20 s without mimalloc).
   - Lengths outside the prewarm list (e.g. `107..119` tokens below the minimal prompt template, or unseen batch lengths) still trigger **0.2–0.5 s** on-demand JIT stalls.
   - `nemotron_decision` is also not yet wired into `src/jit_prewarm.rs` (parallel manifest prewarm).

2. **Exact-length CUDA graph cache (`engine.rs`, C2):**
   - C2 captures one `RawGraph` (341 nodes) per exact `T <= 2048` on a length's 2nd read, kept in a 32-entry LRU (`GROUT_NEMO_GRAPH_CACHE`).
   - One-off lengths never get graphs; traffic with >32 recurring lengths thrashes the LRU (~3 ms host recapture with GPU idle); startup prewarm lengths don't help real traffic.
   - Padded buckets were previously rejected because running full GEMM K-loops on dummy rows cost `+1.9 ms` at `T=140`.

### Core Insight
Both problems have the **exact same root cause**: kernels are coupled to exact `T` via tensor shapes, strides, and scalar `i32` arguments.

If kernels instead take **fixed-shape, 128-aligned arena views** + a **1-word device-side `d_T: &Tensor<i32, { [1] }>`** (the same `StepParams` pattern `qwen4` uses) and guard excess CTAs with an immediate early-exit (`if row0 >= t { return; }`):
1. **`shape_div` and `stride_div` become constant (`64+`)**, and scalar `t` disappears — collapsing 29 prewarm lengths to **1 per tile regime** (~4–6 total) and eliminating length-dependent JIT stalls on *all* lengths (including `107..119`, packed, and batched).
2. **One graph per tile regime** — or **one single explicit CUDA Graph with `SWITCH`/`IF` conditional nodes** — covers *every* `T <= GRAPH_MAX_T` with **zero padding compute**, **zero LRU thrashing**, and **zero per-length capture stalls**.

---

## 2. Architecture

### 2.1 Device-Side Length & Fixed-Shape Arena Views

Add a tiny persistent 1-word device buffer `d_t: Tensor<i32>` (4 bytes, or a small `Params` buffer `[t, ...]` in `Arena`, `src/nemotron_decision/memplan.rs`) updated via `memcpy_htod_async` from pinned staging alongside `ids` before each forward (zero extra syncs).

For any forward (or graph regime) with capacity `cap` (a multiple of `128`, e.g. regime max `T` for graphs, or `t.next_multiple_of(128)` / `max_seq` for eager):
- **Constant aligned shapes (`shape_div = 64+`):** Pass `&[cap, hidden]`, `&[cap, qkvn]`, `&[cap, inter]`, `&[cap, 2 * inter]`, etc. instead of `&[t, ...]`.
- **Constant head stride on `a.k` / `a.v` (`engine.rs:1262`):** Currently `kst = [t * HEAD_DIM, HEAD_DIM, 1]`, which changes `stride_div` and breaks graph replay across `T`. Change to `kst = [cap * HEAD_DIM, HEAD_DIM, 1]` (or `arena_cap * HEAD_DIM` — `a.k`/`a.v` are already allocated for `max_seq`).
- **Constant NVFP4 scale offset (`engine.rs:1100`):** Currently `native_scale_off(rows, k)` depends on `rows`. Use `native_scale_off(cap, k)` so the scale pointer inside `a.xq` is constant for all `T <= cap`.
- **No Q-pad `memset_d8_async` needed per-`T`** if `fmha` masks `q_row >= d_t` (or keep the lightweight `memset` only for `t..tp` outside the graph as today).

### 2.2 Early-Exit CTA Guard (Zero Padding Compute)

Every kernel in the native short-read path is launched with the `gridDim` of `cap`, reads `t = d_t[0]` (4 bytes, L2-cached across all CTAs), and exits immediately if its row tile starts at or past `t`:

```rust
// At top of each kernel (cuTile):
let t: i32 = d_t.load([0i32]); // or 1-element tile load
if pid_m * BM >= t {
    return;
}
```

*Why early-exit instead of padded buckets?*
- A padded bucket runs the full `K`-loop (`K = 4096..14336`) on dummy rows (`+1.9 ms` at `T=140`).
- An early-exit CTA reads one cached `i32` from L2 and returns immediately (~1–2 µs across the whole grid).
- Partial tail tiles (`pid_m * BM < t < (pid_m + 1) * BM`) still execute normally; rows `t..cap` in scratch buffers (`resid`, `xn`, `xq`, `qkv`, `q`, `k`, `v`, `att`) are never read by `fmha` (which masks `k_pos >= t`) and never read by host `readout` (`readout_rows < t`).
- **Bit-identity:** Because every active row `0..t` performs the exact same K-tile MMA chain and exact same quantization as exact-length execution (and `fmha` masks keys `>= t` identically), outputs for rows `0..t` are **bit-identical**.

#### Kernels to update (native short-read path)
| File | Kernels | Change |
|---|---|---|
| `src/nemotron_decision/engine.rs` | `nemo_embed_bf16`, `nemo_rms_f32_to_f16` | Add `d_t: &Tensor<i32, { [1] }>`; early-exit `if pid.0 >= t { return; }`. |
| `src/dense_fp4.rs` | `dense_rms_quant_nvfp4`, `dense_rms_quant_fp8`, `dense_quant_nvfp4_f16`, `dense_quant_fp8_f16`, `dense_silu_mul_quant_nvfp4`, `dense_silu_mul_quant_fp8`, `dense_gemm_nvfp4`, `dense_gemm_nvfp4_acc`, `dense_gemm_fp8`, `dense_gemm_fp8_acc` | Add `d_t: &Tensor<i32, { [1] }>`; early-exit `if tile_m * BM >= t { return; }` (watch CTA swizzle / `group_m` mapping: compute `tile_m` first, then exit before the K-loop / store). |
| `src/nemotron_decision/rope.rs` | `qkv_rope_pack` | Add `d_t`; early-exit `if tb * BR >= t { return; }`. |
| `src/kernels.rs` (or a dedicated `nemo_fmha_f16` in `src/nemotron_decision/`) | `fmha_prefill_causal_mapped` (non-causal path) | Read `kv_len = d_t[0]` from device tensor instead of host `t as i32`; early-exit `if q_block * BM >= kv_len { return; }`; always use `EVEN_K = 0` (masked tail) so `t % FMHA_BN` is not a compile-time generic. |

*(Optional Phase 2 extension for long/packed reads: apply the same aligned-view + `d_t` / `hint_free` treatment to `fmha_masked.rs`, `fmha_fp8.rs`, and `packed.rs::gather_rows_f32` to eliminate the remaining 5 packed + 6 FP8 prewarm lengths.)*

### 2.3 Tile Regimes & Explicit Conditional CUDA Graph

On RTX 5090 (170 SMs, Nemotron-Decision `N ∈ {4096, 6144, 14336, 28672}`), `dense_fp4`'s G1/G2 dispatch produces a small, finite set of tile regimes for `T <= 2048`:

| Regime | `T` range | `o`/`down` GEMM | `qkv` GEMM | `o` NVFP4 quant | SwiGLU FP8 quant | Max grid `cap` |
|---|---|---|---|---|---|---|
| R0 | `1..=128` | `64×64` | `64×128` (`64×64` for `<=64`) | `16×256` | `16×128` | `128` |
| R1 | `129..=192` | `64×128` | `64×128` | `16×256` | `16×128` | `192` |
| R2 | `193..=256` | `64×128` | `128×128` | `16×256` | `16×128` | `256` |
| R3 | `257..=320` | `64×128` | `128×128` | `64×256` | `16×128` | `320` |
| R4 | `321..=512` | `128×128` | `128×128` | `64×256` | `16×128` | `512` |
| R5 | `513..=1024` | `128×128` | `128×128` | `64×256` | `64×256` | `1024` |
| R6 | `1025..=2048` | `128×128` | `128×128` | `64×256` | `64×256` | `2048` |

*(Regime boundaries are computed dynamically from `dense_fp4::sm_count()` and `Dims` rather than hardcoded, so any GPU SM count works. Splitting `513..2048` into `R5 (1024)` + `R6 (2048)` bounds worst-case early-exit CTA ratio to ≤ 2×; measure whether R5+R6 can merge into a single `2048` regime.)*

#### Graph Dispatch: Two Options (Compare in Benchmark)

- **Option A — Host-dispatched regime graphs (5–7 static `RawGraph`s, simplest):**
  - Keep a fixed array `regime_graphs: Vec<Option<RawGraph>>` indexed by regime (no LRU, no eviction, ≤ 7 graphs total, ≤ ~10 MiB VRAM).
  - Host selects `r = regime_for(t)`, copies `t` into `d_t` alongside `ids`, and replays `regime_graphs[r]`.
  - Captured lazily on first use of each regime (or optionally at startup in ~20 ms total).
- **Option B — Single explicit CUDA Graph with `SWITCH` / `IF` conditional nodes (CUDA 12.4+ / 12.8+):**
  - Build one top-level `CUgraph` via driver API:
    1. **Router kernel node** (1 thread): reads `d_t[0]`, computes regime index `r`, and calls `cudaGraphSetConditional(handle, r)` (for `CU_GRAPH_COND_TYPE_SWITCH` on CUDA 12.8+, or sets the matching `IF` handle on CUDA 12.4+).
    2. **Conditional node** with child graphs `R0..R6`, each populated by capturing `embed + 34 layers` at that regime's `cap` using `cuStreamBeginCaptureToGraph` into the conditional node's `phGraph_out`.
  - **One `cuGraphLaunch` handles every `T ∈ 1..=2048`.**
  - Note: Check driver/toolkit version on target machines (`cuGraphConditionalHandleCreate` requires CUDA 12.4+; `CU_GRAPH_COND_TYPE_SWITCH` requires CUDA 12.8+). Option A and Option B share 100% of Phases 1–2; Option B only wraps Option A's regime graphs in one top-level conditional graph.

---

## 3. Phased Implementation Plan

### Phase 0 — Microbenchmark Gate (Before Touching Engine)
1. **Early-exit CTA overhead:** In `examples/dense_fp4_bench.rs`, add a `d_t` early-exit variant of `dense_gemm_nvfp4` / `dense_gemm_fp8` and measure `T=129` on `cap=192`, `T=257` on `cap=320`, `T=513` on `cap=1024` and `cap=2048` vs. exact-grid `T`.
   - **Gate:** Early-exit overhead ≤ 2% (≤ 0.1 ms end-to-end). If `T=513` on `cap=2048` is measurably slower than `cap=1024`, keep R5/R6 split.
2. **FMHA `EVEN_K = 0` + device `d_t` overhead:** Measure `fmha` at `T = 128, 256, 512, 1024` with `EVEN_K = 0` + device `kv_len` vs. current `EVEN_K = (t % BN == 0)`.
   - **Gate:** ≤ 0.1 ms delta at `T = 128..1024`.
3. **Verify CUDA driver support** for `cuGraphConditionalHandleCreate` / `CU_GRAPH_COND_TYPE_SWITCH` if pursuing Option B.

### Phase 1 — Fixed-Shape Views + Device `d_t` (Solves JIT Explosion First)
**Files:** `src/dense_fp4.rs`, `src/nemotron_decision/rope.rs`, `src/nemotron_decision/engine.rs`, `src/nemotron_decision/memplan.rs`, `src/kernels.rs` (or `src/nemotron_decision/fmha_f16.rs`)
1. Allocate `d_t: Tensor<i32>` (1 element) in `Arena` (`memplan.rs`) and add a 4-byte pinned host staging slot in `Staging` (`engine.rs`), copied async alongside `ids`.
2. Add `d_t` early-exit to `dense_fp4` GEMM/quantizer kernels, `nemo_embed_bf16`, `nemo_rms_f32_to_f16`, and `qkv_rope_pack`.
   - Verify cuTile compiles `if tile_m * BM >= t { return; }` cleanly without hurting register pressure / occupancy (check `tileiras` / bench throughput).
3. Add device-`kv_len` non-causal `fmha` (always `EVEN_K = 0`, early-exit `q_block * BM >= kv_len`).
4. Update `Engine::layer` & `linear_native` to pass 128-aligned shapes (`cap`), fixed `a.k`/`a.v` head stride (`cap * HEAD_DIM`), and fixed `native_scale_off(cap, k)`.
5. **Test gate:** Bit-identical option logits across all 14 C1 fixtures (`63..20000` tokens, odd and aligned) + `nemo_fp4_gemm`, `nemo_engine`, `nemo_packed`, `nemo_server`.
6. **JIT check:** Run `nemo_run --bench <1 per regime>,<probe 107..5001>` and confirm **0 JIT compiles** on all probe lengths (including `107..119`).

### Phase 2 — Regime Graphs & Shrink Startup Prewarm
**Files:** `src/nemotron_decision/engine.rs`, `src/nemotron_decision/server/engine_exec.rs`
1. Replace `GraphCache`'s 32-entry exact-length LRU with regime-indexed `RawGraph`s (`R0..R6`) keyed by `(regime_idx, cap)`.
   - Keep `GROUT_NEMO_GRAPH=0` escape hatch and `GROUT_NEMO_GRAPH_LOG=1` logging.
   - Replay works on the **1st read** of any length in an already-captured regime (no 2nd-read wait for new lengths!).
2. Shrink `PREWARM_ACCURACY` in `src/nemotron_decision/server/engine_exec.rs` from 18 lengths down to **1 length per tile regime** (+ long chunked shape): e.g. `[128, 192, 256, 320, 512, 1024, 4096]` (7 lengths instead of 18; even fewer if `R0..R6` coalesce).
3. Measure startup time reduction (expected: accuracy prewarm drops by **~60–70%**, from ~6–8 s to ~2–3 s).

### Phase 3 — Explicit Conditional CUDA Graph (Option B, Optional)
**Files:** `src/inkling/engine.rs` (extend `RawGraph` or add `ConditionalGraph`), `src/nemotron_decision/engine.rs`, tiny router kernel (cuTile or AOT PTX)
1. Implement `ConditionalGraph` wrapper using CUDA driver API:
   - `cuGraphCreate` → `cuGraphConditionalHandleCreate` → add 1-thread router kernel node (sets handle from `d_t[0]`) → `cuGraphAddNode` (`CU_GRAPH_NODE_TYPE_CONDITIONAL`, `SWITCH` or nested `IF`) → `cuStreamBeginCaptureToGraph` for each regime body → `cuGraphInstantiate`.
2. Benchmark Option B (1 conditional graph) vs. Option A (host-dispatched regime graphs) on `T = 128, 140, 256, 512, 1024` (ABBA).
   - Keep Option B if it matches or beats Option A with simpler host dispatch; keep Option A if driver version compatibility or conditional-node latency favors host dispatch.

### Phase 4 — Parallel JIT Prewarm & Remaining Paths (Follow-up)
**Files:** `src/jit_prewarm.rs`, `src/nemotron_decision/server/engine_exec.rs`, `src/nemotron_decision/fmha_masked.rs`, `src/nemotron_decision/fmha_fp8.rs`
1. Register `nemotron_decision` + `dense_fp4` `#[cutile::module]`s in `src/jit_prewarm.rs` (`Model::NemotronDecision`) and call `jit_prewarm::start(Model::NemotronDecision)` at the start of `EngineExecutor::load`, overlapping the remaining ~2–3 s of cuTile frontend work with the ~1.6 s weight load.
2. Apply aligned-shape + `hint_free`/`d_t` views to `fmha_masked` and `fmha_fp8` so `PREWARM_PACKED` (5 → 1) and `PREWARM_FP8_OFFSETS` (6 → 1) collapse the same way.
3. With Phases 1–4 complete, warm server startup drops from **~13.5 s → ~2–3 s** (dominated by weight load), with **zero** length-dependent JIT stalls and **zero** per-length CUDA graph captures at runtime.

---

## 4. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| cuTile `if ... { return; }` inside `#[cutile::entry]` increases register pressure or fails `tileiras` lowering | Test in Phase 0 microbenchmark first; fallback is `if tile_m * BM < t { ... }` structured guard instead of early `return`. |
| `group_m` CTA swizzling in `dense_fp4` maps `pid` differently than linear `tile_m` | Compute swizzled `tile_m` first, then guard `if tile_m * BM >= t { return; }`; validate with `tests/nemo_fp4_gemm.rs` bit-identity tests across odd/prime `M`. |
| `a.k`/`a.v` fixed stride `cap * HEAD_DIM` increases memory footprint | Arena already allocates `max_seq * nkv * HEAD_DIM`; for `cap <= max_seq` this uses **0 extra bytes**. |
| `EVEN_K = 0` in `fmha` regresses long-read f16 attention | Only use device-`d_t` `EVEN_K = 0` for `T <= GRAPH_MAX_T` (or everywhere if Phase 0 shows negligible delta; `T >= 8192` already uses FP8 attention). |
| CUDA 12.8 `SWITCH` conditional node unavailable on older drivers | Fall back to nested `IF` (CUDA 12.4+) or Option A (host-dispatched regime graphs, works on all CUDA versions). |

---

## 5. Verification Gates

1. **Bit-identity:** `nemo_run --mode native --prepared` option logits across all 14 fixtures (odd, prime, aligned, `63..20000` tokens, packed, FP8 attention) must be **bit-identical** to `0e0c5880`.
2. **Test suite:** `nemo_fp4_gemm`, `nemo_engine`, `nemo_packed`, `nemo_server`, `nemo_server_e2e` all pass (default and `GROUT_NEMO_GRAPH=0`).
3. **Zero runtime JIT:** `nemo_run --bench` probing arbitrary lengths `107..5001` after the reduced prewarm reports **0 JIT compiles**.
4. **Zero LRU thrashing:** 100 consecutive requests with 100 distinct lengths `T ∈ 128..2048` report **0 recaptures** after the ≤7 regime graphs are captured.
5. **Performance (ABBA):**
   - Single-read latency at `T = 128, 140, 256, 512, 1024` matches or beats C2 exact-length graphs (no >1% regression on any length; beats C2 on non-repeated lengths since graphs apply on the 1st read).
   - Server warm startup (`grout-decision` ready time) drops from ~13.5 s to ≤ 5 s (Phase 2) and ≤ 3 s (Phase 4).
