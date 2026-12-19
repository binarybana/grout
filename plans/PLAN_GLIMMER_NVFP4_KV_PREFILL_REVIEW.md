# Review & Optimization Roadmap: Muse Glimmer Prefill on RTX 5090

Response to `PLAN_GLIMMER_NVFP4_KV_PREFILL.md`. All code references and baseline numbers were checked against
`src/glimmer/{attn,kv,engine,backend,memplan,TODO}.md/.rs`, `src/dense_fp4.rs`, `src/nemotron_decision/{fmha_fp8.rs,TODO.md}`,
and `src/jit_prewarm.rs`.

---

## Executive Verdict

1. **Is NVFP4 KV prefill attention the right problem to fix *right now*?**
   **Yes, as a tactical fix.** Decode on the RTX 5090 is already near the DRAM bandwidth ceiling (1.50–1.70 TB/s out of
   ~1.79 TB/s peak, plus 2–3.2x from DFlash-2), and W4A16 prefill GEMMs are already saturating SM120's ~210–225 TFLOP/s
   FP16→FP32 tensor core ceiling. Because `nvfp4,own` is now the default KV format specifically to enable 128K–1M
   contexts on a 32 GiB GPU, leaving a 2.3x attention penalty (83 vs. 194 TFLOP/s) in the default path is a clear
   regression—eating 53% of chunk time at 128K, ~60% of a 300K prompt (~59 s lost), and ~84% at 1M. Fixing it is small,
   carries zero quality risk, and directly prepares the pipeline for Phase 2.

2. **Is it the biggest overall prefill opportunity on an RTX 5090?**
   **No.** The defining performance asymmetry of consumer Blackwell (SM120 / RTX 5090) is that **FP16×FP16→FP32 runs at
   ~210–237 TFLOP/s**, whereas **MXFP8/FP8×FP8→FP32 (`mmaf_scaled`) has already been measured in this repo at
   412–415 TFLOP/s in attention (`nemo_fmha_fp8`) and 569–646 TFLOP/s in dense GEMMs (`dense_fp4_bench`)**.
   Once the NVFP4 KV regression is cleared, the real 2–4x prefill wins on a 5090 come from moving off the FP16→FP32
   pipe onto the MXFP8 `mmaf_scaled` pipe:
   - **Phase 2:** Expand `kv4`/`kv4s` directly to **MXFP8** instead of f16 + causal `mmaf_scaled` attention (**~2x faster
     than f16 attention**, half the scratch memory).
   - **Phase 3:** **W4A8 (MXFP8) prefill GEMMs**—stage NVFP4 weights to MXFP8 (`e4m3` + per-32 `e8m0`) and dynamically
     quantize activations to MXFP8 (**~2.2–2.3x faster prefill at depth 0**, matching `--arith w4a4` speed while
     targeting G2 quality).

3. **Verdict on the proposed f16 expansion solution:**
   The core idea (one shared scratch tensor across all 13 global layers, then run the 194 TFLOP/s `LOCAL=NV=OWN=0`
   kernel) is sound. Three concrete changes make it much stronger:
   - **Eliminate the 1 GiB memory problem completely** by aliasing already-dead buffers in `Engine`'s `Arena` (up to
     1.6 GiB idle during `attn::attention` at chunk 8192), or combining that with segmented expansion (Option D) inside
     `a.stage` (110.5 MiB) + `a.swiglu` (78–312 MiB) for **0 extra VRAM at every chunk size and context up to 1M+**.
   - **Reverse the launch order to `gl_expand` → `gl_prep` → `gl_attend`** to eliminate a subtle CUDA PDL race and avoid
     masked boundary writes in `gl_expand`.
   - **Fix the warmup blind spot** in `src/glimmer/backend.rs` (`WARM_PREFILLS` always runs with `pos0 == 0`, which
     would skip compiling/recording `gl_expand` during warmup).

---

## 1. RTX 5090 Roofline & Projected End-to-End Impact

Measured hardware throughput on this exact RTX 5090 in grout (`src/glimmer/TODO.md`, `src/nemotron_decision/TODO.md`,
`src/dense_fp4.rs:522`):

| Operation | Measured on RTX 5090 | Source |
|---|---|---|
| GDDR7 streaming (SIMT GEMV / f16 KV decode / quantizers) | 1.50–1.70 TB/s | `glimmer/TODO.md`, `nemotron_decision/TODO.md` |
| cuBLAS `f16 × f16 → f32` GEMM | 210–237 TFLOP/s | `dense_fp4_bench`, `glimmer` W4A16 |
| `gl_attend` f16 global attention (`f16 × f16 → f32`) | 194 TFLOP/s | `glimmer_attn_bench` |
| `gl_attend` current NVFP4 global attention | 83–90 TFLOP/s | `glimmer_attn_bench` |
| `nemo_fmha_fp8` MXFP8 attention (`mmaf_scaled`, f32 acc) | **412–415 TFLOP/s** | `nemo_fmha_fp8_bench` |
| `dense_gemm_fp8` MXFP8 GEMM (`mmaf_scaled`, f32 acc, `gm=16`) | **569–646 TFLOP/s** | `dense_fp4_bench` (`dense_fp4.rs:522`) |
| `dense_gemm_nvfp4` NVFP4 GEMM (`mmaf_scaled`, f32 acc) | **828–875 TFLOP/s** | `dense_fp4_bench` (G2 fails for Glimmer MLPs) |

Projected whole-model prefill across the three phases (W4A16 baseline numbers marked **measured** from
`src/glimmer/TODO.md`; others estimated from the measured kernel rates above):

| Workload | Now (W4A16 + NVFP4 KV) | Phase 1 (+ f16 `kv_x`) | Phase 2 (+ MXFP8 attn) | Phase 3 (+ W4A8 GEMMs + MXFP8 attn) |
|---|---|---|---|---|
| Depth 0, chunk 8192 (`pp8192`) | 3,895 tok/s (**meas.**) | ~3,895 tok/s (1.0x) | ~3,895 tok/s (1.0x) | **~8,600 tok/s (~2.2x)** |
| Depth 128K, chunk 2048 | 1,554 tok/s (**meas.**) | ~2,250 tok/s (1.45x) | ~2,730 tok/s (1.76x) | **~4,700 tok/s (~3.0x)** |
| 300,224-token prompt TTFT | 183.9 s (**meas.**) | ~125 s (1.47x) | ~99 s (1.86x) | **~59 s (~3.1x)** |
| 1M-token prompt TTFT (est.) | ~27–28 min | ~14.5 min (~1.9x) | ~9.2 min (~3.0x) | **~6.8 min (~4.0x)** |

*Sanity check on the 300K prompt:* 13 global layers over 300,224 tokens require 9.60 PFLOP of attention. At 194 TFLOP/s
that is 49.5 s; subtracting from the measured 124.8 s f16 TTFT leaves ~75.3 s for linear projections + local attention +
norms (~3,987 tok/s, matching `pp8192 = 3,895 tok/s`). In Phase 2, global attention drops to ~23.5 s (total ~99 s). In
Phase 3, the ~67 s of cuBLAS GEMMs (~89% of the 75.3 s at chunk 8192) drop to ~25.4 s at ~580 TFLOP/s, bringing linear +
local + quant overhead to ~35 s (total ~59 s).

---

## 2. Code-Level Review of `PLAN_GLIMMER_NVFP4_KV_PREFILL.md`

Addressing the proposal's six review questions directly against the code:

### Q1. Root cause & cheap experiment first

Looking at `nvfp4_decode::<BN>` (`src/glimmer/attn.rs:413–434`), each `64 × 128` tile expands `[64, 64] u8` into multiple
live `[64, 64] i32` tiles (16 KiB each), running ~45K INT32 ops + ~16K FP16 muls per tile on the SIMT pipe, twice per
iteration (K and V). In addition, `OWN == 1` wraps both `load_pipelined::<LAT>` calls in a runtime `if from_own == 0`
branch (`attn.rs:642–650`, `680–704`), which can inhibit software pipelining and increase register pressure.

**30-second experiment before writing any code:**
1. Run `glimmer_attn_bench --fmt nvfp4 --ctx 32768,131072 --t 2048` (`OWN=0`) vs. `--fmt nvfp4,own` (`OWN=1`) to isolate
   the `OWN=1` branch overhead from `nvfp4_decode`.
2. Inspect register usage and local memory spills on the compiled cubins (`cuobjdump --dump-resource-usage`) for
   `(NV=0, OWN=0)`, `(NV=1, OWN=0)`, and `(NV=1, OWN=1)`.

Regardless of how the gap splits between decode ALU, spills, and `OWN=1` branching, running `gl_attend` with
`LOCAL=NV=OWN=0` removes all three simultaneously.

### Q2. Kernel ordering, `pos0` boundary tile, and a subtle PDL race

The proposal schedules `gl_prep` → `gl_expand` → `gl_attend`. That has two hazards in `src/glimmer/attn.rs`:

1. **PDL race:** `gl_prep` calls `gdc_launch_dependents_tko(Some(gtok))` at the *start* of the kernel (`attn.rs:488`),
   before writing `q_out`, `kv4`/`kv4s`, or `kv`. Under CUDA PDL, `gl_attend`'s `gdc_wait_tko(None)` waits only for its
   **immediate predecessor** (`gl_expand`). If `gl_expand` overlaps `gl_prep` and finishes *first*—likely whenever
   `pos0` is small (e.g., 64) and `t` is large (e.g., 8192)—`gl_attend` can pass `gdc_wait_tko` while `gl_prep` is still
   writing `q_out` and `kv_x[pos0..pos0+t]`.
2. **Boundary masking:** Running `gl_expand` after `gl_prep` forces `gl_expand` to mask stores (`row < pos0`) so it
   does not overwrite exact rows `[pos0, ceil(pos0, 64))` written by `gl_prep`.

**Fix: launch `gl_expand` FIRST → `gl_prep` → `gl_attend`.**
- `gl_expand` has **no dependency on `gl_prep`**: it reads only committed rows `[0, pos0)` of `kv4`/`kv4s` and `step`
  (uploaded before the layer loop).
- `gl_expand` writes full, unmasked 64-row tiles `0 .. ceil(pos0 / 64)` into `kv_x` using fast `partition_full_mut`
  stores (safe because `KvConfig::global_rows()` rounds capacity up to `KV_TILE = 64`). Any stale rows in
  `[pos0, ceil(pos0, 64))` are overwritten next.
- `gl_prep` already calls `gdc_wait_tko(None)` on line 486 and threads `gtok` into `scatter_rows`, so it strictly waits
  for `gl_expand` to finish, then writes exact f16 rows `[pos0, pos0 + t)` to `kv_x` using the **existing
  `scatter_rows::<f16, BT, 128>` path** (passing `kv_x`'s own row stride if different from `l.rows`).
- `gl_attend` waits for `gl_prep` via its existing `gdc_wait_tko(None)`, transitively guaranteeing both `gl_expand` and
  `gl_prep` are complete.
- When `pos0 == 0`, skip `gl_expand` altogether.

### Q3. Memory: Option A's flaw & a zero-VRAM solution via `Arena` aliasing + Option D

Option A ("drop `kv_x` if full capacity doesn't fit") fails on the exact configuration that needs it most:
`--max-seq-len auto --image` with the drafter (1M context, 1010 MiB free vs. 1024 MiB needed). Option A also
contradicts removing `kv.own`: if Option A falls back to today's `NV=1, OWN=1` kernel when `kv_x` does not fit, that
kernel still requires `kv.own`.

Inspecting `Arena` in `src/glimmer/engine.rs:206–225` during `attn::attention` (`run_layers`, lines 714–724) reveals a
much better option. At the moment `attn::attention` runs, **almost the entire activation arena is dead**:

| `Arena` buffer | Size @ chunk 2048 | Size @ chunk 8192 | Live during `attn::attention`? |
|---|---:|---:|---|
| `proj[0 .. cap*8704]` (`qkvg`) | 68 MiB | 272 MiB | **Live** (`Q/K/V` in `gl_prep`, `gate` in `gl_attend`) |
| `proj[cap*8704 .. cap*39936]` | **244 MiB** | **976 MiB** | **Dead** (only used by `gate_up`) |
| `swiglu` (`[cap, 19968]` f16) | **78 MiB** | **312 MiB** | **Dead** (only between `gate_up` and `down`) |
| `y` (`[cap, 6656]` f32) | **52 MiB** | **208 MiB** | **Dead** (written by `o` after attention) |
| `stage` (`STAGE_ELEMS` f16) | **110.5 MiB** | **110.5 MiB** | **Dead** (weight staging, written after attention) |
| `resid[cur ^ 1]` + `x` | **78 MiB** | **312 MiB** | **Dead** (`qkvg` already consumed `x`) |
| **Total dead scratch** | **~562 MiB** | **~1,918 MiB** | — |

*(Note: CUDA-graphed `run_step` only executes for `t <= 16` and uses `attend_block`, never `gl_attend` / `kv_x`, and
`probe` only reads `qkvg` and `attn_gated` around attention.)*

This gives two clean zero-VRAM designs:
- **Recommended (0 extra VRAM for *every* chunk size and *every* context up to 1M+): Option D (segmented expansion)
  aliased onto `a.stage` + `a.swiglu`.**
  - Place a `65,536`-token (64 MiB) or `98,304`-token (96 MiB) `kv_x` segment inside `a.stage` (110.5 MiB at all chunk
    sizes—zero `Arena` layout refactor needed!).
  - Place the `(m, l, acc)` partial softmax state (`[chunk, 32, 130]` f32 = 34 MiB at chunk 2048, 136 MiB at chunk 8192)
    inside `a.swiglu` (78–312 MiB) or the dead tail of `a.proj` (244–976 MiB).
  - Contexts ≤ 64K–96K run in **one pass** (zero state I/O). At 128K (2 passes), saving/reloading 34 MiB once adds
    ~0.045 ms/layer (<0.2% of 22.9 ms); at 300K, ~0.18 ms/layer (<0.3%).
  - Zero changes to `memplan.rs` or `engine.rs::resolve_in`, no fallback kernel for `nvfp4,own`, and the 1M auto config
    keeps full speed, chunk 8192, drafter, and images.
- **Alternative if you want zero changes to `gl_attend` in Phase 1:** Allocate `proj`, `swiglu`, `y`, `stage` from one
  contiguous `D<u8>` slab in `Arena` and borrow `kv_x` from the dead tail (`1,606 MiB` contiguous at chunk 8192 → full
  1M context with 0 extra VRAM; `858 MiB` at 4096; `484 MiB` at 2048).

### Q5. Overlooked consumers & interactions

1. **Warmup blind spot (`src/glimmer/backend.rs:309, 379`):** `WARM_PREFILLS = [1, 16, 100]` calls `self.reset()` before
   each entry, so `pos0` is **always `0`** during warmup. If `gl_expand` is skipped when `pos0 == 0`, it will never
   compile or be recorded into the JIT manifest during warmup, causing a JIT stall on the first multi-chunk or
   multi-turn request. Fix: run a follow-up prefill of >16 tokens (e.g., 20 tokens) *without* resetting after the
   100-token warmup prefill (which also exercises unaligned `pos0 = 100`). *(Note: `glimmer_attn_kernels` is already
   registered in `src/jit_prewarm.rs:133`, contrary to the stale note in `src/glimmer/TODO.md`.)*
2. **Two memory planners:** If `kv_x` ever adds dedicated VRAM instead of aliasing `Arena`, update both
   `src/glimmer/memplan.rs` (server) and `src/glimmer/engine.rs::resolve_in` (standalone `Engine`). Also note
   `memplan::tests::known_sizes` (`memplan.rs:294`) asserts `local rings == 398 MiB`, because `c.bytes() - global`
   currently folds the 8 MiB `kv.own` tensor into `"local rings"`.
3. **`--arith reference` (`AttnPath::Reference`):** `src/glimmer/TODO.md` designates `reference` as an unoptimized
   yardstick. Decide explicitly whether `AttnPath::Reference` stays on the existing `gl_attend(NV=1, OWN=1)` path (in
   which case keep `kv.own` for reference mode) or also uses `kv_x`. In either case, `t <= 16` under
   `AttnPath::Reference` has `own == 0` (`attn.rs:181`) and must keep reading `kv4`/`kv4s` directly.
4. **Standalone callers:** `examples/glimmer_attn_bench.rs` and `tests/glimmer_util/mod.rs` call `attn::attention`
   without an `Engine`/`Arena`. Pass `kv_x` (and Option D's partial buffer) as an explicit scratch slice or on
   `AttnScratch` rather than embedding it in `GlimmerKv`.

### Q6. Validation & acceptance adjustments

- **NaN-poison `kv4s` with `0x7F` (e4m3 NaN) specifically in `[pos0, ceil(pos0, 64))`** for unaligned `pos0` tests
  (`1, 63, 65`) so any ordering/overwrite bug on the partial tile immediately surfaces as NaN rather than quiet drift.
- **Tighten the speed acceptance bar from 90% to ≥95% of f16** on `glimmer_attn_bench` at 32K and 128K. At 128K,
  ~0.1 ms of `gl_expand` on top of 22.9 ms of `gl_attend` is <0.5% overhead; landing at 91% indicates a bug (such as
  expanding full capacity instead of `pos0`, or low `gl_expand` bandwidth). Also microbenchmark `gl_expand` standalone
  (expect ≥1.2 TB/s).

---

## 3. Deep Dive: Phase 2 — Expanding `kv4`/`kv4s` to MXFP8 + `mmaf_scaled` Attention

### Why SM120 makes MXFP8 expansion the natural successor to f16 `kv_x`

A common question (Proposal Q4) is whether SM120's native block-scaled FP4/FP8 tensor cores could consume `kv4`/`kv4s`
directly without any expansion scratch. **They cannot for `P × V`:**

- `kv4`/`kv4s` stores `e2m1` codes with one `e4m3` scale per **16 channels along `head_dim = 128`**.
- In `Q × K^T`, the reduction axis is `head_dim = 128`, which aligns with `kv4s`—so `NVFP4 Q × NVFP4 K` *could* run
  natively, **if** you accepted 4-bit quantization of `Q` (which risks failing G2 just as 4-bit MLP activations did).
- In `P × V`, the reduction axis is the **sequence/key dimension (`BN = 64`)**, which is **orthogonal** to `kv4s`'s
  channel-aligned scales. SM120's `mmaf_scaled` requires block scales along the reduction axis (`T`), so `V` *must* be
  decoded and re-blocked along `T` regardless—exactly as `nemo_kv_quant_fp8` in `src/nemotron_decision/fmha_fp8.rs`
  produces `vs [nkv, ceil(T/32), D]`.

Therefore, expanding `kv4`/`kv4s` once per global layer into a shared **MXFP8** scratch buffer—and running a causal,
gated port of `nemo_fmha_fp8`—is the optimal architecture for RTX 5090.

### Layout, memory, and bandwidth vs. f16 `kv_x`

Per token of context in the shared scratch (2 KV heads, `D = 128`, MX block size 32):

| Tensor | Shape (per global layer scratch) | Dtype | Bytes / token |
|---|---|---|---:|
| `k8` | `[2, rows, 128]` | `f8e4m3fn` | 256 |
| `ks` | `[2, rows, 4]` | `f8e8m0fnu` | 8 |
| `v8` | `[2, rows, 128]` | `f8e4m3fn` | 256 |
| `vs` | `[2, ceil(rows / 32), 128]` | `f8e8m0fnu` | 8 |
| **Total MXFP8 scratch** | — | — | **528 B/tok** (vs. **1024 B/tok** f16) |

- **Memory:** 528 MiB at 1M tokens (vs. 1024 MiB f16)—fits in `a.proj`'s dead tail at chunk 8192 with ~450 MiB to spare,
  or **33 MiB** for a 64K-token Option D segment inside `a.stage` (110.5 MiB) at *any* chunk size.
- **Expansion cost:** At 128K, `gl_expand_fp8` reads 36 MiB (`kv4`/`kv4s`) and writes 66 MiB (`k8`/`ks`/`v8`/`vs`) =
  102 MiB total → **~0.065 ms/layer** at 1.5 TB/s, against a **~38 ms/layer** saving vs. current NVFP4 (and **~12 ms/layer**
  faster than f16 KV!).

### Key design details

1. **Handling the unaligned `pos0` boundary for `vs` (32-token blocks):**
   - For `K`, scales are per-token (`[2, rows, 4]`), so cached rows `[0, pos0)` and exact rows `[pos0, pos0 + t)` never
     share a scale block.
   - For `V`, each `vs` entry covers 32 consecutive tokens (`[32b, 32b + 32)`). When `pos0 % 32 != 0`, the single
     32-token block containing `pos0` mixes cached NVFP4 rows (`< pos0`) and exact chunk rows (`>= pos0`).
   - Cleanest protocol:
     1. `gl_prep` computes normed `Q` → quantizes directly to `q8`/`qs` (`[t, 32, 128]` + `[t, 32, 4]`), encodes chunk
        `K`/`V` into `kv4`/`kv4s`, writes chunk exact `K` as `k8`/`ks` at `[pos0, pos0 + t)` (or into `own`), and writes
        chunk exact f16 `V` into `own` (only 1–4 MiB for V alone, or dead `Arena`).
     2. `gl_expand_fp8` runs over 32-token (or 64-token) tiles up to `pos0 + t`:
        - Tiles `< pos0 / 64`: decode `kv4`/`kv4s` → `k8`/`ks` and `v8`/`vs`.
        - Tiles `>= ceil(pos0 / 64)`: quantize `own` V → `v8`/`vs` (zeroing rows `>= pos0 + t`, matching
          `nemo_kv_quant_fp8`).
        - The single boundary tile containing `pos0`: select `row < pos0 ? nvfp4_decode(kv4, kv4s) : own[row - pos0]`,
          zero rows `>= pos0 + t`, then compute `v8`/`vs` across the merged tile.
   - Bonus: because `gl_expand_fp8` zeroes `v8` for all rows `>= pos0 + t`, every `v8` row in the active range is
     guaranteed finite (never stale NaN/Inf). With causal masking setting `p = exp2(-2e38) = 0` for `kp > prow`, **`p8`
     for masked positions is exactly 0 and `0 × finite = 0`**, eliminating the `partial > 0` V-zeroing branch in the
     attention hot loop!

2. **Softmax & `P × V` arithmetic:**
   Reuse `nemo_fmha_fp8`'s proven recipe (`src/nemotron_decision/fmha_fp8.rs:318–355`):
   - `Q × K^T` via `mmaf_scaled(tq, k_t, qk, tqs, ks_t)` (f32 accumulate), causal mask with `-2e38` (or `-1e30`).
   - Online softmax in f32 (`m_i`, `l_i` kept in f32).
   - `p8 = convert_tile(p * 256.0)` (`f8e4m3fn`) with constant `p_sc = 2^-8` (`f8e8m0fnu`) so probabilities down to
     `2^-14` stay normal.
   - `acc = mmaf_scaled(p8, v_tile, acc, p_sc, vs_tile)` (f32 accumulate), followed by `acc / l_i * sigmoid(gate)`.
   - Tile config: `BM=64, BN=64, LAT=2, occ=2` (already tuned to 412–415 TFLOP/s on this GPU).

3. **Do Glimmer's global layers need the 128×128 Hadamard rotation (`ROT=1`)?**
   `nemo_fmha_fp8` needed Hadamard rotation specifically to spread large RoPE outlier channels across the four 32-dim
   MXFP8 blocks (`fmha_fp8.rs:11`). Glimmer's global layers are **NoPE (`layer_rope_theta == 0`)** and **post-QK-norm**
   (unit RMS), and cached `K` is already 4-bit quantized—so rotation may be unnecessary, OR it may still help `Q` and
   own-chunk `K`. Test both `ROT=0` and `ROT=1` in Python against `scripts/glimmer_kld_reference.py` before writing the
   kernel. Note that if `ROT=0` passes, `gl_expand_fp8` avoids an extra MMA per tile; if `ROT=1` helps, it costs only
   ~0.03 ms/layer on `Q` and `K`.

4. **Quality expectation (`nvfp4,own` + MXFP8 attention):**
   - Cached tokens are *already* 4-bit NVFP4 (`e2m1 × e4m3`). Re-encoding them to MXFP8 (`e4m3 × e8m0`) rounds only the
     3 of 7 nonzero codes `{1.5, 3, 6}` by at most 1/2 ULP of `e4m3` (relative RMS ~1% on weights already carrying ~10%
     4-bit quantization noise).
   - Own-chunk tokens are quantized to MXFP8 (8-bit, ~9e-4 KL in Nemotron-Decision) rather than 4-bit NVFP4, preserving
     nearly all of `nvfp4,own`'s accuracy advantage over plain `nvfp4`.
   - Gate: full-vocab KL vs. BF16 and vs. f16 attention via `examples/glimmer_kld.rs`, long-decode NLL at 16K–27K,
     `nvfp4_splits`, and `examples/glimmer_needle.rs` at 300K.

---

## 4. Deep Dive: Phase 3 — W4A8 (MXFP8) Prefill GEMMs

### Why W4A8 is the missing piece for Glimmer on RTX 5090

Today Glimmer has an awkward gap in prefill linear projections:
- **W4A16 (default):** Stages NVFP4 weights to f16 (`nvfp4_to_f16`, 2 B/weight, ~55 ms/chunk) and calls cuBLAS
  `f16 × f16 → f32` at **210–237 TFLOP/s** → **3,519–3,895 tok/s** at depth 0.
- **W4A4 (`--arith w4a4`, opt-in):** Native NVFP4 `mmaf_scaled` at **~850 TFLOP/s** → **2.3x faster (~8.5K tok/s)**,
  but **failed G2** (KL 1.28x static / 1.23x dynamic vs. 1.15x limit; NLL +0.0079 / +0.0051 vs. +0.005 limit) because
  4-bit MLP activations are too coarse—and it only covers MLP projections anyway (`qkvg` and `o` have no `input_scale`).

**W4A8 using SM120 MXFP8 `mmaf_scaled` bridges this exact gap:**
- `src/dense_fp4.rs` already demonstrates **569–646 TFLOP/s** for `f8e4m3fn × f8e4m3fn → f32` (`mmaf_scaled`) on this
  exact RTX 5090 (**2.5x–3.0x cuBLAS f16→f32**).
- Unlike W4A4 static, **dynamic MXFP8 activations** (one `e8m0` scale per 32 elements along `K`, reusing `mx8_rows` from
  `fmha_fp8.rs`) require **no calibration `input_scale`** and apply to **all four projections** (`qkvg`, `o`,
  `gate_up`, `down`), covering 100% of the 50.33 GFLOP/token of prefill linear work!

### How `NVFP4 → MXFP8` weight staging works (and why direct mixed FP8×FP4 doesn't)

SM120 has a mixed-precision `kind::mxf8f6f4.block_scale` MMA (`e4m3 × e2m1`), **but it requires MX block size 32 with
`ue8m0` scales**, whereas Glimmer's checkpoint weights are **NVFP4** (block size 16 with `e4m3` scales + per-tensor
`weight_scale_2`). You therefore cannot feed Glimmer's `weight_scale` bytes straight into a mixed `mxf8f6f4` MMA without
re-blocking anyway.

Instead, replace `nvfp4_to_f16` in `Engine::linear_staged` with **`nvfp4_to_mxfp8`**:
- For each 32-element block along `K` (two adjacent 16-element NVFP4 blocks):
  1. Decode the two 16-element NVFP4 blocks (`code * e4m3_scale`; `weight_scale_2` stays folded into the GEMM's scalar
     `alpha` epilogue, just like `dense_gemm_nvfp4`!).
  2. Compute one shared `e8m0` exponent scale: `ws = e8m0_ceil(max(|w_32|) / 448.0)`.
  3. Store 32 `f8e4m3fn` codes (`clamp(w / ws, ±448)`) + 1 `f8e8m0fnu` scale byte.

**Why the precision is much better than W4A4:**
- **Activation precision:** 8-bit `e4m3` with per-32 `e8m0` block scales has 3 mantissa bits + 8-bit exponent range per
  32 channels (eliminating outlier-induced clipping across channels, unlike per-tensor FP8, and orders of magnitude
  more accurate than 4-bit `e2m1`!).
- **Weight conversion error:** In each 16-element NVFP4 block, `{0, 0.5, 1, 2, 4}` are powers of 2 and multiply the
  `e4m3` block scale **exact to the bit** in `e4m3`. Only `{1.5, 3, 6}` can produce a 4th mantissa bit that rounds to
  3 bits in `e4m3` (~1.2% RMS weight perturbation). Because `e4m3` has ~15 powers of 2 of normal+subnormal dynamic
  range, even if the two adjacent 16-element NVFP4 blocks have scales differing by 100x, the smaller block stays
  normal under the shared 32-element `e8m0` scale.
- **Staging overhead drops in half:** `nvfp4_to_mxfp8` writes **1.03125 B/weight** (56.9 MiB for `qkvg`) vs.
  **2.0 B/weight** (110.5 MiB) for `nvfp4_to_f16`—cutting the ~55 ms/chunk dequant time to **~28 ms/chunk** and freeing
  ~53 MiB of staging memory (or letting larger N-slices fit per staging pass).

### Kernel & engine changes needed for W4A8

Almost all building blocks already exist in the repo:

1. **Weight staging (`nvfp4_to_mxfp8`):** New ~40-line cuTile kernel alongside `nemo_nvfp4_to_f16` in
   `src/nemotron_decision/dequant.rs` (or `src/glimmer/kernels.rs`), writing `w8: Tensor<f8e4m3fn>` and
   `ws: Tensor<f8e8m0fnu>` into `a.stage`.
2. **Dynamic MXFP8 activation quantization (`quant_mxfp8_f16`, plus optional fusion into `rms` and `silu_mul`):**
   Direct reuse of `mx8_rows` from `src/nemotron_decision/fmha_fp8.rs:155–173`. Runs at ~1.6 TB/s (~0.05–0.2 ms per
   projection at chunk 8192). Stores `a8` + `as` into `a.qc`/`a.qs` (or dead `a.stage` tail).
3. **Block-scaled MXFP8 GEMM (`dense_gemm_mxfp8` in `src/dense_fp4.rs`):**
   Look at `fp8_tile_product` in `src/dense_fp4.rs:435–457`: it **already** calls `mmaf_scaled(av, wt, acc, sa, sw)` on
   SM120! It only passes constant `1.0` for `sa`/`sw` because Nemotron-Decision's FP8 weights used per-tensor scales.
   Replacing `constant(1.0)` with `as_part.load_pipelined::<LAT>([mt, kk])` and `ws_part.load_pipelined::<LAT>([nt, kk])`
   (3.1% extra load bytes) turns the existing 569–646 TFLOP/s kernel into a full MXFP8 GEMM!
   - Keep `Tiles { bm: 128, bn: 128, bk: 64, lat: 4, gm: 16 }` (`WIDE_GM = 16` is what lifted `gate_up` from 375 →
     569 TFLOP/s in `dense_fp4.rs:522`; sweep `bk: 128` as well since `bk = 64` has only 2 MX scale columns per tile).
   - Every Glimmer `K` dimension (`6656 = 208 × 32`, `4096 = 128 × 32`, `19968 = 624 × 32`) is a multiple of 128 and 64
     (and `32` for MX blocks)—no tail-K complexity.
4. **Decode / verify untouched:** Step blocks (`t <= 16`) stay on the existing W4A16 SIMT kernels (`oxide-kernels`),
   preserving decode bit-identity and speculative verification invariants.

### Mandatory first step before writing any W4A8 kernel: Python G2 check

Before writing CUDA/cuTile code, add a ~20-line MXFP8 emulation mode to `scripts/glimmer_kld_reference.py` (emulating
`nvfp4 → mxfp8` weights and per-32 `mxfp8` activations on all 4 projections, and on MLP-only as an ablation) and run G2
on the 33,429-position benchmark against BF16:
- **Go criterion for default:** KL ≤ 1.15x W4A16 (≤ 0.0725) and NLL delta ≤ +0.005 nats/token (same pre-fixed G2 bar
  that rejected W4A4).
- If all-4-projections misses slightly while MLP-only passes (or vice versa, e.g., if `qkvg` or `o` is sensitive), you
  learn that in 10 minutes before writing a single kernel—MLP alone is 82% of linear FLOPs (`398.7M / 483.9M` params
  per layer).

---

## 5. Recommended Execution Order

| Phase | Scope | Expected Win (RTX 5090) | Quality / Risk | Gate before next phase |
|---|---|---|---|---|
| **0. Quick diagnostic** (30 min) | Bench `--fmt nvfp4` vs `nvfp4,own` + dump cubin regs/spills; run Python G2 emulation for **MXFP8 attention** and **W4A8 MXFP8 GEMMs** | Informs Phases 1–3 with zero kernel risk | None | Confirm G2 pass/fail for Phase 2 and Phase 3 |
| **1. f16 `kv_x` expansion** (1–2 days) | `gl_expand` → `gl_prep` → `gl_attend(0,0,0)` using dead `Arena` (Option D in `a.stage` + `a.swiglu` for 0 extra VRAM everywhere); fix `backend.rs` warmup (`pos0 > 0`) | **1.45–1.47x** at 128K–300K; **~1.9x** at 1M; 0 extra VRAM | Zero KL risk (exact same f16 values) | ≥95% of f16 `glimmer_attn_bench` at 32K/128K; NaN-poison boundary tests pass; 1M auto config keeps chunk 8192 + drafter + images |
| **2. MXFP8 global attention** (3–5 days, if Phase 0 G2 passes) | Replace f16 `kv_x` with 528 B/tok MXFP8 (`gl_expand_fp8` + causal/gated `gl_attend_fp8` modeled on `nemo_fmha_fp8`) | **1.76–1.86x** vs now (**1.25x faster than f16 KV**) at 128K–300K; **~3.0x** at 1M | Needs G2 + 16K–27K decode NLL + 300K needle | ≥380 TFLOP/s on `glimmer_attn_bench`; G2 + `nvfp4_splits` + needle pass |
| **3. W4A8 MXFP8 prefill GEMMs** (3–5 days, if Phase 0 G2 passes) | `nvfp4_to_mxfp8` staging + dynamic `quant_mxfp8` + `dense_gemm_mxfp8` (`mmaf_scaled` with real `e8m0` scales) | **~2.2x** at depth 0 (~8.6K tok/s); **~3.1x** at 300K (~59 s); **~4.0x** at 1M (~6.8 min) | Needs G2 (≤1.15x W4A16, ≤+0.005 nats) | ≥520 TFLOP/s effective GEMM rate; G2 passes so it can replace W4A16 as default prefill |

**Why this order:**
- Running **Phase 0's Python G2 emulations first** de-risks Phases 2 and 3 immediately. If Phase 2 (MXFP8 attention)
  clears G2 cleanly right away, you could even choose to jump straight from Phase 0 to Phase 2—though Phase 1 is small
  enough (~1 day) and completely lossless, making it an ideal clean baseline and safety net (including for `--kv-dtype
  f16` parity and `--arith reference`).
- **Phase 3 (W4A8)** is completely orthogonal to Phases 1–2 and delivers the largest win for everyday prompts (<64K),
  while **Phase 2 (MXFP8 attention)** delivers the decisive win for 128K–1M prompts. Together they move Glimmer's
  entire prefill pipeline onto the RTX 5090's fast MXFP8 tensor cores.
