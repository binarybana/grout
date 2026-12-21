# Nemotron-3.5-Decision: Short-Read Single-Request Latency Optimization Plan

Status: **done 2026-12-17** (results and rejected tracks: `src/nemotron_decision/TODO.md`, "Short-read latency").

Target workload: **1 short read per request** (`T = 128..1024` tokens, sequential / low-concurrency latency) in the default **`native` (W4A4 / W8A8)** mode on RTX 5090 (170 SMs, ~1.7 TB/s DRAM, 96 MiB L2).

## 1. Baseline & Roofline

Current measured single-read native latency (`src/nemotron_decision/TODO.md`, `nemo_packed_bench` / `nemo_run`):

| `T` | Current native (1 read) | Weight-BW floor (4.60 GiB @ 1.65 TB/s) | Compute floor (~750 TF/s blended + f16 attn) | Ratio vs. floor |
|---|---|---|---|---|
| 128 | **9.5 ms** (13.5K tok/s) | ~2.9 ms | ~2.5 ms | **3.2x** |
| 256 | **11.6 ms** (22.1K tok/s) | ~2.9 ms | ~5.1 ms | **2.3x** |
| 512 | **17.1 ms** (29.9K tok/s) | ~2.9 ms | ~11 ms | **1.6x** |
| 1024 | **33.0 ms** (31.0K tok/s) | ~2.9 ms | ~23 ms | **1.4x** |

Multi-read batching already demonstrates 2.3–2.9x GPU headroom at `T = 128` and 1.5–1.76x at `T = 256`. The single-read gap comes from two primary bottlenecks:
1. **SM underutilization & wave quantization** in `dense_fp4` GEMMs (`128×128` tiles launch only 32–48 CTAs on 170 SMs at `T = 128`, 64–96 at `T = 256`, and bad tail waves at `T = 512, 1024`).
2. **Host launch overhead, inter-kernel gaps, and extra stream syncs** across **341 kernel launches per forward** (10/layer × 34 + embed), each allocating `Vec<String>` generics and `Vec<i32>` tensor views on the CPU.

---

## 2. Stage 0 — Profile & Sweep First (Gating)

**Owner:** 1 agent (read-only / temporary instrumentation). Must complete before starting Tracks G, C, A, S so we only build what the data justifies.

1. **Per-stage GPU-event vs. wall-time breakdown** at `T = 128, 256, 512, 1024` (native mode, preallocated arena, warm JIT):
   - Measure total wall time vs. GPU-only CUDA-event time for the 34-layer loop (quantifies exact host launch + sync overhead).
   - Break down GPU time per layer across: `rms_quant`, `qkv` GEMM, `qkv_rope_pack`, `fmha`, `o_quant`, `o` GEMM, `gate_up` GEMM, `silu_mul_quant`, `down` GEMM, plus `embed` and `readout`.
   - Measure server end-to-end headers (`x-grout-prepare-ms`, `x-grout-queue-ms`, `x-grout-service-ms`, `x-grout-total-ms`) via `scripts/decision_bench.py --concurrency 1` at `T = 128, 256, 512, 1024`.
2. **Small-`M` GEMM tile sweep** using `examples/dense_fp4_bench.rs`:
   - Run `--rows 128,256,512,1024` sweeping `BM×BN` ∈ `{64×64, 64×128, 128×64, 128×128}`, `BK` ∈ `{128}` (NVFP4) / `{64}` (FP8), `lat` ∈ `{2, 3, 4}`, `gm` ∈ `{1, 4, 8}`.
   - Record TFLOP/s and µs/call for all 4 shapes (`qkv`, `o`, `gate_up`, `down`) in both NVFP4 and FP8.

### Stage 0 Decision Gates
- **Proceed with Track G1 (small `BM`/`BN`)** if any `64×*` / `*×64` tile beats `128×128` by ≥ 10% on `o`, `down`, or `qkv` at `M ∈ {128, 256, 512}`.
- **Proceed with Track G3 (Split-K)** if, even with the best G1 tile, `down` (`K=14336`) or `o`/`qkv` (`K=4096`) at `M = 128..256` remain < 50% of their `M = 8192` efficiency (or < 170 CTAs).
- **Proceed with Track C2 (CUDA Graphs)** if host launch + gap overhead is ≥ 1.0 ms at `T = 128` (≥ 10% of read time).
- **Proceed with Track A (FMHA `BM=32`)** only if `fmha` accounts for ≥ 10% of total GPU time at `T = 128..512`.
- **Proceed with Track S (server path)** only if `total - service` exceeds 1.0 ms (or shows tail spikes) at `T = 128..512`.

---

## 3. Parallelizable Workstreams

File ownership is disjoint across tracks so swarm agents can work in parallel after Stage 0.

### Track G — `dense_fp4` Small-`M` Kernels
**Files:** `src/dense_fp4.rs`, `examples/dense_fp4_bench.rs`, `tests/nemo_fp4_gemm.rs`

1. **G1: Small-`M` GEMM tile dispatch** (bit-identical to `128×128`)
   - Add shape/row-aware tile selection in `gemm_nvfp4` and `gemm_fp8` (e.g. `NVFP4_TILES_SMALL` / `FP8_TILES_SMALL` for `M <= threshold`, tuned per Stage 0 sweep).
   - Verify `N % bn == 0` and `K % bk == 0` for all Nemotron-Decision shapes (`4096`, `6144`, `14336`, `28672`).
   - Add parity tests in `tests/nemo_fp4_gemm.rs` verifying bit-exact match vs. `128×128` on `M = 1, 37, 128, 200, 256, 512, 1024` for both store and `accumulate = true`.
2. **G2: Small-`M` quantizer tile dispatch** (bit-identical)
   - `dense_quant_{nvfp4,fp8}_f16` currently uses `QBR = 64, QBK = 256` (`32` CTAs at `T=128`, `64` at `T=256` for O-proj `K=4096`).
   - Benchmark `QBR = 16` and `32` for `M <= 512` (and for `dense_silu_mul_quant_*` if Stage 0 shows a win) and dispatch by `M`.
   - Keep `check_act_nvfp4` / `QBK = 256` contract unchanged.
3. **G3: Deterministic Split-K GEMM** *(gated on Stage 0 + G1)*
   - Target `down` (`N=4096, K=14336`) and optionally `o` / `qkv` (`K=4096`) for `M <= 512`.
   - Split `k_tiles` into `S` slices (`S ∈ {2, 4, 8}`, chosen so `grid_x * grid_y * S` fills ~1–2 waves of 170 SMs).
   - Each slice writes its f32 partial to a small arena scratch `[S, M, N]` (~8 MiB for `M=128, N=4096, S=4`, L2-resident), followed by a deterministic reduction kernel (`out (+)= alpha * sum_s partial[s]`).
   - **Accuracy gate:** Split-K changes K-reduction order. Run `nemo_kld --mode native` across `GROUT_NEMO_QK_SCALE_ULP ∈ {0, -1, -2, +3}` and confirm mean KL vs. BF16 and top-1 stay within the existing native-mode noise band (`src/nemotron_decision/TODO.md`: mean KL ~0.0147, top-1 ~58/59).

### Track C — Engine Execution, Sync Elimination & CUDA Graphs
**Files:** `src/nemotron_decision/engine.rs`, `src/nemotron_decision/memplan.rs`, `src/nemotron_decision/server/engine_exec.rs`
*(Coordinate with Track G: C1 is independent; C2 graph capture should integrate after G1/G2/G3 tile dispatch settles.)*

1. **C1: Eliminate mid-forward syncs & pageable H2D stall** (bit-identical)
   - In `Engine::forward_with` (`engine.rs:545-566`), `memcpy_htod_async` from pageable `ids` forces `s.synchronize()` right after `nemo_embed_bf16`.
   - Allocate small persistent pinned host staging buffers (for `ids` up to e.g. `max_seq` or `4096` and readout rows) so `H2D -> embed -> 34 layers -> D2H readout` runs in **one stream submission with 1 sync** (removing the embed sync and the redundant pre-D2H sync in `read_rows_t`).
2. **C2: Bucketed CUDA Graphs for short reads** *(gated on Stage 0; bit-identical)*
   - Reuse `cutile::cuda_async::cuda_graph::CudaGraph` (see `src/model.rs` for the `KernelGraphOp` pattern).
   - Bucket single accuracy reads with `T <= 1024` (or `<= 2048`) to fixed bucket sizes (e.g. `128, 256, 384, 512, 768, 1024` — refine bucket granularity from Stage 0).
   - Copy `ids[0..T]` into the fixed arena `a.ids` buffer (pad `T..B` with `0`), write `actual_len = T as i32` into a 1-element device buffer, and have `fmha` read `kv_len` from that device scalar (or update the graph's `fmha` kernel-node `kv_len` arg via `cuGraphExecKernelNodeSetParams`) so keys `>= T` are masked out.
   - All other ops (embed, RMSNorm+quant, GEMMs, RoPE, SwiGLU+quant) are row-independent, so rows `0..T` are **bit-identical** to exact-length execution.
   - Verify interaction with `Engine::read_rows`, `dump_rows` (bypass graph when `dump_rows.is_some()`), `packed` (bypass graph for packed/batched forwards initially), and `GROUT_NEMO_GRAPH=0` escape hatch.
   - **Prewarm benefit:** Update `EngineExecConfig::prewarm_reads` (`server/engine_exec.rs`) so short reads only prewarm/capture the bucket sizes rather than all divisibility classes (`127, 130, 132, 136, 144, ...`) when graphs are enabled.
3. **C3: Reduce non-graph CPU launch overhead** *(fallback if C2 is skipped or for `T > graph_max`)*
   - Pre-format static generic `Vec<String>` slices (or cache them) instead of calling `.to_string()` 6–9 times per kernel launch × 340 launches.

### Track A — Short-Read FMHA Tuning *(Optional, gated on Stage 0)*
**Files:** `src/nemotron_decision/engine.rs` (and `src/kernels.rs` if `BM=32` needs support)
- At `T = 128`, `FMHA_BM = 64` launches only `2 × 32 = 64` CTAs on 170 SMs (`128` at `T = 256`).
- Only if Stage 0 shows `fmha` ≥ 10% of `T = 128..512` time: test `FMHA_BM = 32` for `T <= 512` and verify bit-identity / parity against `BM = 64`.

### Track S — Server End-to-End Short-Request Overhead *(Optional, gated on Stage 0)*
**Files:** `src/nemotron_decision/server/http.rs`, `src/nemotron_decision/weights.rs`, `src/nemotron_decision/readout.rs`
- If Stage 0 shows `total - service` > 1.0 ms or tail jitter on single short requests:
  - Skip `tokio::task::spawn_blocking` in `http.rs` for tiny request bodies (e.g. `< 4 KiB`) to avoid thread-pool wakeup latency while still respecting `prepare_slots` / `request_timeout`.
  - Add `madvise(MADV_WILLNEED)` (or page-touch) on mmap'd `HostBf16Rows` (`lm_head`) at load time to eliminate cold-page-fault tail spikes in `readout.rs`.

---

## 4. Explicitly Out of Scope (Already Measured / Declined)
- **O-projection quantize fusion into FMHA epilogue:** Upper bound already measured in `src/nemotron_decision/TODO.md` at `-1.1..1.9%` (noise level) and declined.
- **`qkv_rope_pack` tiling:** Already launches `8 × 48 = 384` CTAs at `T = 128` (well saturated).
- **FP8 attention for short reads (`T < 8192`):** Already measured in `src/nemotron_decision/TODO.md` (`-2%` at 1K, Q/K/V quantize overhead dominates below ~4–8K).

---

## 5. Verification & Benchmark Gates

Every merged track must pass:

1. **Correctness & Parity**
   - Unit & kernel tests: `cargo test --release --test nemo_fp4_gemm --test nemo_engine --test nemo_packed --test nemo_server`
   - Bit-identity (required for G1, G2, C1, C2): `nemo_run --mode native --prepared` option logits across short (`T <= 1024`, odd and aligned lengths) and long fixtures must be **bit-identical** to the base commit.
   - End-to-end accuracy (required for G3 Split-K and final integration):
     - `nemo_kld --mode native --ref emulated` (Gate 4: KL mean ≤ 0.03, top-1 ≥ 93%).
     - `nemo_kld --mode native --ref bf16` (within native-mode noise band).
     - `cargo test --release --test nemo_server_e2e` (under `gpu-run`).
2. **Performance (ABBA protocol, under `gpu-run`)**
   - Engine: `nemo_run --mode native --prealloc --max-seq 131072 --bench 128,256,512,1024,8192 --repeat 7` (ABBA interleaved base vs. new; verify wins at `128..1024` and **no regression** at `8192` or `65536`).
   - Server single-request latency: `scripts/decision_bench.py --concurrency 1 --repeat 10` at `T = 128, 256, 512, 1024` (report wall p50/p90, prepare, service).
   - Server concurrent regression check: `scripts/decision_bench.py --concurrency 32 --repeat 8` at `T = 256, 1024` (ensure multi-read batching throughput does not regress).
3. **Record results**
   - Append measured ABBA numbers, chosen thresholds/buckets, and any rejected variants to `src/nemotron_decision/TODO.md`.
