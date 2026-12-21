# Follow-Up Optimization Plan: Trellis Beyond Fused Prefill

Status: **done 2026-12-21** (tracks 1-4 merged, track 5 measured and dropped; results in `src/glimmer/TRELLIS.md` §5e).

This plan covers high-leverage optimization opportunities for Muse Glimmer 1.5 trellis quantization **beyond** the prefill pipeline in `PLAN_GLIMMER_TRELLIS_FUSED_PREFILL.md`.

Context from `src/glimmer/TRELLIS.md` and the current implementation (`oxide-kernels/src/glimmer.rs`, `src/glimmer/trellis.rs`, `src/glimmer/engine.rs`, `src/glimmer/weights.rs`):
- Trellis MLPs already beat NVFP4 on plain decode by **13–28%** (`97.9 / 103.8 / 111.2` vs `86.8 tok/s` for `R = 7 / 6 / 5`) and save **1.8–4.2 GiB** VRAM.
- Remaining bottlenecks and headroom fall into five independent tracks:
  1. **Decode / DFlash-verify kernel (`trellis_body`)**: redundant activation reloads across `RM` tiles, missing L2 eviction hints, and 575 W power-cap pressure.
  2. **Mixed-bitrate trellis (`GRTREL03`)**: uniform `(L, R)` across all 52 layers and both `gate_up`/`down` leaves easy quality/speed Pareto gains on the table — testable immediately from existing checkpoints.
  3. **Activation-aware (diagonal Hessian) quantization**: zero-inference-cost quality improvement to close the KL gap vs QAT NVFP4 (`0.0795` vs `0.0630` at `R=7`; `0.0906` at `R=6`) and recover DFlash acceptance at `R=6`/`R=5`.
  4. **Fused `oxide-kernels` Viterbi quantizer**: cuts 52-layer quantization time from **~53 min** to **~2–3 min**, unblocking rapid iteration on Tracks 2, 3, and 5.
  5. **Broader model coverage (`attn.o`, `attn.qkvg`, `lm_head`, and optionally DFlash drafter MLPs)**: extends trellis to the remaining **20.7% of text parameters** (`5.77B`, `3.02 GiB` NVFP4, `2.03 ms` M=1 decode = ~21% of an `R=6` decode step).

---

## Priority Order & Summary

| Track | Primary Target | Effort | Expected Impact | Runtime / Format Risk |
|---|---|---:|---|---|
| **1. `trellis_body` decode/verify kernel** | DFlash verify (`nr = 9..16`) & power-capped decode | Small (1–2 days) | 3–4× fewer activation loads at `nr=9..16`, less L2 eviction, lower wattage under 575 W TDP | Zero (bit-identical math, unchanged file format) |
| **2. Mixed-bitrate trellis (`GRTREL03`)** | Quality / VRAM / speed Pareto frontier | Small (1 day) | Near-`R7` KL & DFlash acceptance at ~`3.45 bpw` / `~101–102 tok/s` (or ~`2.95 bpw` / `~108 tok/s`) | Low (per-entry `(l, r)` header; existing kernels) |
| **3. Diagonal Hessian Viterbi** | KL vs BF16 & DFlash acceptance at `R=6` and `R=5` | Medium (2–3 days) | Potential 25–40% KL reduction with **zero** runtime/kernel/VRAM overhead | Zero at inference (quantizer-only change) |
| **4. Fused `oxide-kernels` Viterbi** | Quantization turnaround (`53 min -> 2–3 min`) | Medium (2–3 days) | 15–30× faster quantization; enables fast sweeps for Tracks 2, 3, 5 | Zero at inference (bit-exact vs cuTile Viterbi) |
| **5. Attention + `lm_head` (+ drafter) trellis** | Remaining `2.03 ms` M=1 decode & `3.02 GiB` NVFP4 | Medium (3–4 days) | Extra `-0.5` to `-0.9 GiB` VRAM, `+3–5%` decode tok/s (`0.25–0.50 ms/step`) | Quality-gated per projection (`o`, `qkvg`, `lm_head`) |

Recommended execution order: **Track 1** and **Track 2** first (both small, immediate wins with existing checkpoints), then **Track 4** so **Track 3** and **Track 5** can iterate in minutes instead of hours.

---

## Track 1: `trellis_body` Decode & DFlash-Verify Kernel Optimizations

**Where:** `oxide-kernels/src/glimmer.rs` (`trellis_body`, `t3_load`, `ld_v2`, `ld_u32`, `ld_u16`, `ld_z`).

**Observed bottlenecks (`TRELLIS.md` §5):**
- Back-to-back trellis GEMVs draw **550–590 W** against the RTX 5090's **575 W** power limit, causing SM clocks to bounce between 2.2 and 2.8 GHz (8–10% speed swings). Under a power cap, every redundant instruction or memory transaction directly reduces SM frequency.
- At `nr = 9..16` (DFlash verify, the primary high-throughput decode path at 250–280 tok/s), activations no longer fit in L1 (`16 × 19968 × 2 B = 639 KB` on `down`).

### 1a. Hoist activation loads outside the `RM` loop (`wd`-outer, `r`-inner)
Compare `w4_body` (NVFP4, `oxide-kernels/src/glimmer.rs:135–160`) with `trellis_body` (`oxide-kernels/src/glimmer.rs:753–783`):
- `w4_body` loops `for wd in 0..4` on the **outside**, loads `xp[0..NTI]` **once** into registers, and reuses it across `for r in 0..R`.
- `trellis_body` loops `for r in 0..RM` on the **outside** and `for wd in 0..4` on the **inside**, re-issuing `ldg_v4` for the exact same activation rows **`RM` times** (`4×` on `gate_up` `nr = 9..16`, `3×` on `down` `nr = 9..16`, `2×` on `gate_up` `nr <= 8`).

**Change:**
- Unpack `(wa[r], sa[r], wb[r], sb[r])` for `r in 0..RM` (or load `xv[0..NTI]` once per `wd` across `r in 0..RM`) and accumulate into `blk[RM][NTI][4]`, applying `sa[r]` / `sb[r]` after the `wd` loop.
- Register budget check (target `<= 128` regs/thread for 2 blocks/SM):
  - `down` (`RM = 3, NTI = 2`): `acc` (24) + `blk` (24) + `wa/wb` (24) = 72 regs + temps → fits comfortably under 128.
  - `gate_up` (`RM = 4, NTI = 2`): `acc` (32) + `blk` (32) + `wa/wb` (32) = 96 regs + temps → check `ptxas --verbose` for spills; if spilling, test `RM = 3` or `NB = 1` or unpacking `wa/wb` from `qv` on the fly inside `r`.
- **Expected gain:** 3–4× fewer activation `ldg_v4` instructions and L1/L2 reads during DFlash verify (`nr = 9..16`), plus lower LSU wattage under the 575 W TDP cap.

### 1b. Add L2 cache eviction policies (`evict_first` on weights, `evict_last` on activations)
- `ld_v2`, `ld_u32`, `ld_u16`, `ld_z` currently emit `ld.global.nc.L1::no_allocate.*` with **no L2 eviction hint**. Streaming 7–9 GiB of trellis weights through the 96 MB L2 evicts hot activations (especially at `nr = 9..16`) and KV cache lines.
- Use `createpolicy.fractional.L2::evict_first.b64` for weight loads in `t3_load` and `L2::evict_last` for activation `ldg_v4` loads (using the exact PTX pattern already proven in `oxide-kernels/src/draft.rs`).

### 1c. Merge `t3_load` predication and remove redundant K-tail checks
- Each helper (`ld_v2`, `ld_u32`, `ld_u16`, `ld_z`) currently emits its own inline-asm `setp.ne.b32 q, %ok, 0;` — 6 to 8 redundant predicate compares per m-tile. Combine `t3_load` into a single predicated asm block per `RBITS`.
- On `gate_up`, `K = 6656` (`n_ds = 52`) and `W = 4`, so `n_ds % W == 0`: there are **zero** tail K-blocks in the main loop (predication is only needed for row-tail `live[r]`, which is loop-invariant!). Specializing or hoisting `ok` trims integer ALU and power draw.

### Verification (Track 1)
- `glimmer_trellis_bench`: 12/12 correctness checks bit-identical (`rel_l2 < 1e-3`, row-0 invariance across `nr = 1, 4, 8, 9, 16`), plus rotated-matrix microbenchmark and power/clock telemetry (`nr = 1, 8, 16`).
- `glimmer_bench -p 512 -n 128 --depth 0 --blocks 1,4,8,16` (interleaved ABBA runs against current `trellis_body`).

---

## Track 2: Mixed-Bitrate Trellis (`GRTREL03`) Across Layers & Projections

**Where:** `src/glimmer/trellis.rs` (`PackedTrellisReader`, `PACKED_MAGIC`), `src/glimmer/engine.rs` (preload loop), `src/glimmer/memplan.rs` (`weight_bytes_with`), `examples/glimmer_trellis.rs`.

**Why:**
- Currently all 52 layers and both `gate_up` and `down` use the same `(L, R)`.
- `mlp.down` is only **1/3** of MLP parameters (`6.91B` vs `13.82B` for `gate_up`) and writes directly into the residual stream; early layers (`0..3`) and late layers (`48..51`) are typically 2–5× more sensitive to quantization error than middle layers.
- `PackedTrellisWeight` **already** stores `spec: TrellisSpec` per matrix, and all `R ∈ {5, 6, 7}` kernels are already compiled.

### Design
1. **Per-entry `(l, r)` in `GRTREL03`** (keep `GRTREL01` and `GRTREL02` readable):
   - Add `(l: u32, r: u32)` to each `PackedEntry` in the file header (the 4th `u32` in each `GRTREL02` entry is currently unused padding `_`, so `(l << 16) | r` fits in the exact same 16-byte entry struct!).
   - Update `memplan::weight_bytes_with` to accept exact total MLP bytes from `PackedTrellisReader::probe` rather than assuming one `bytes_per_block` across all matrices.
   - Update `Engine::new` (`src/glimmer/engine.rs:460`) to preload kernels for every distinct `(spec, swiglu)` pair present across all 52 layers (not just layer 0).
2. **Zero-quantization splice tool (`glimmer_trellis --splice`)**:
   - Splice matrices directly from the existing `mlp_l16_r7.trellis`, `mlp_l16_r6.trellis`, and `mlp_l14_r5.trellis` files on disk in <10 seconds (no GPU needed!).
3. **Immediate Pareto sweep on `glimmer_kld` + `dflash_fixed_texts`:**
   - **Candidate A (~3.45 bpw, ~8.3 GiB):** `R=7` on all `down` + layers `0..4, 48..51` `gate_up`; `R=6` on middle `gate_up`. Targets near-`R7` KL & ~0.995× DFlash acceptance at ~101–102 tok/s.
   - **Candidate B (~2.95 bpw, ~7.1 GiB):** `R=6` on all `down` + layers `0..4, 48..51` `gate_up`; `R=5` on middle `gate_up`. Targets huge KL recovery over pure `R=5` (`0.1470`) at ~107–108 tok/s.
   - **Data-driven layer sensitivity**: run a quick per-layer KL sensitivity pass (swapping 4 layers at a time from `R7` to `R6`/`R5`) to allocate bits optimally instead of guessing boundary layer counts.

---

## Track 3: Activation-Aware (Diagonal Hessian) Trellis Quantization

**Where:** `src/glimmer/trellis.rs` (`trellis_viterbi_step`, `trellis_traceback`, `make_block_candidates`), `examples/glimmer_trellis.rs`.

**Why:**
- Current data-free trellis (`min ||w - q||_2^2`) already beats QAT NVFP4 in NLL at `L=16, R=7` (`1.2568` vs `1.2677`), **but** trails NVFP4 in KL (`0.0795` vs `0.0630`), and `L=16, R=6` (`3.25 bpw`) sits at `KL = 0.0906` with `-1.7%` DFlash acceptance (`0.983×`).
- Weighting the Viterbi distortion by per-input-channel activation variance `h_j = E[x_j^2]` (diagonal Hessian) aligns quantization error with actual layer output error `|| (W - Q) x ||_2^2 ≈ Σ_j h_j (w_j - q_j)^2`.
- **Crucial property:** **Zero inference overhead.** The packed `.trellis` file format, VRAM footprint, and every decode/prefill kernel remain 100% unchanged.

### Design
1. **Calibration pass (~1–2 min on GPU):**
   - Run ~128–256 diverse calibration sequences (e.g., mixed prose/code/tools/multilingual, distinct from the KLD eval corpora) through BF16/NVFP4 prefill, accumulating `h_j = E[x_j^2]` for each layer's `pre_ff_norm` output (`gate_up` input, `K = 6656`) and `swiglu` output (`down` input, `K = 19968`) — and `pre_attn`/`attn_gated` if Track 5 is enabled.
   - Save `[layers, K]` f32 vectors to a compact calibration file (`~5.5 MB` for 52L MLPs).
2. **Weighted Viterbi DP + weighted scale refinement:**
   - Pass `h_blocks: [num_blocks, 128]` into Viterbi:
     - Step `t` distortion becomes `h[2t] * (x0 - c0)^2 + h[2t+1] * (x1 - c1)^2`.
     - Pass 1 candidate MSE uses the same weighted cost (`s^2 * min_state(cost)`).
     - Closed-form scale refinement becomes `s* = (Σ_j h_j w_j q_j) / (Σ_j h_j q_j^2)`.
     - Candidate scale generator (`Smart5`) uses weighted RMS `sqrt((Σ h_j w_j^2) / (Σ h_j))` alongside top-k weighted outliers.
3. **Optional 3b — Block-128 RHT (`k128`) + Diagonal Hessian:**
   - Only explore if Track 3 alone does not push `L=16, R=6` below NVFP4's KL (`0.0630`).
   - `TRELLIS.md` §3 showed `k128` RHT cuts `max_err` by 2–3×. With diagonal Hessian, `k128` equalizes channel salience within each 128-weight block.
   - At runtime, a 128-point FWHT on activations is 7 warp-shuffle butterfly stages and can be fused into `simt_gemv::glue` (for `gate_up`) and the `SwiGlu` epilogue of `gate_up` (for `down`), keeping activation overhead tiny. Gate strictly on KL gain vs added kernel complexity.

### Target Gate (Track 3)
- `L=16, R=6` (`3.25 bpw`, `103.8 tok/s`): KL vs BF16 **<= 0.068** (matching/beating NVFP4 W4A4x2) and DFlash fixed-text acceptance **>= 0.993×**.
- `L=14, R=5` (`2.75 bpw`, `111.2 tok/s`): KL vs BF16 **<= 0.105** (approaching current `R=6` quality at `-1.2 GiB` and `+7%` speed).

---

## Track 4: Fused `oxide-kernels` Viterbi Quantizer (`53 min -> ~2–3 min`)

**Where:** new kernel module in `oxide-kernels/src/` (e.g., `trellis_quant.rs`), wired into `TrellisQuantizer` in `src/glimmer/trellis.rs`.

**Why:**
- Full 52-layer quantization at `L=16, R=6` or `L=16, R=7` currently takes **52–53 minutes** (`TRELLIS.md` §4).
- Root causes in the cuTile quantizer (`src/glimmer/trellis.rs:340–460`):
  1. **64 separate kernel launches per chunk** (because cuTile 0.5.0 aliasing required disjoint `cost_in`/`cost_out` global buffers per step), writing and reading `num_blocks × num_cands × S × 4 B` to/from DRAM at every single step `t = 0..64`.
  2. **Global memory codebook LUT reads (`cb0`, `cb1` = 512 KB)** inside the inner `for d in 0..DEG` loop, even though `3inst` is a 5-instruction register hash.

### Design
- One CTA per `(block, cand)` (Pass 1) or per `block` (Pass 2), 256 threads (8 warps):
  - **Shared memory `cost[2][S]` (double-buffered ping-pong):**
    - `L=16, R=7` (`S = 512`): `2 × 512 × 4 B = 4 KB` SMEM → high occupancy (4+ CTAs/SM).
    - `L=16, R=6` (`S = 1024`): `2 × 1024 × 4 B = 8 KB` SMEM → high occupancy (4+ CTAs/SM).
    - `L=14, R=5` (`S = 512`): `4 KB` SMEM.
  - **All 64 Viterbi steps in a single kernel launch** with `__syncthreads()` between steps — **zero** global memory traffic for `cost`.
  - **Register-only `3inst` decode** (`decode_3inst` inline) — **zero** codebook LUT memory traffic.
  - **Pass 2 backpointers** (`64 × S` bytes = `32 KB` for `S=512`, `64 KB` for `S=1024`) can even stay in SMEM for `S=512` (so Pass 2 + traceback + weighted scale refinement run in **one single kernel launch** with zero intermediate global buffers!).
  - Support optional diagonal Hessian weights `h[128]` from Track 3 directly inside the same kernel.

### Verification (Track 4)
- Bit-exact match (or exact MSE tie-breaking match within `1e-6`) against `viterbi_block_cpu` and existing `glimmer_trellis --selftest` for `(L=14, R=5)`, `(L=16, R=6)`, `(L=16, R=7)`.
- Target wall time: **< 3 minutes** for all 52 layers at `L=16, R=6` or `L=16, R=7` on RTX 5090.

---

## Track 5: Extend Trellis to Attention Projections, `lm_head`, and DFlash Drafter

**Where:** `src/glimmer/weights.rs`, `src/glimmer/engine.rs`, `oxide-kernels/src/glimmer.rs` (`LOGITS` epilogue in `trellis_body`), `src/glimmer/memplan.rs`, `src/glimmer/dflash.rs`.

**Why (`TRELLIS.md` §1):**
After MLPs (`20.73B`, 74.4%), the remaining linear projections in the text model are:
| Projection | Shape × Layers | Params | % Model | NVFP4 GiB | M=1 Decode (52L) |
|---|---|---:|---:|---:|---:|
| `attn.qkvg` | `[8704, 6656] × 52` | 3.01B | 10.8% | 1.58 | 1.05 ms |
| `attn.o` | `[6656, 4096] × 52` | 1.42B | 5.1% | 0.74 | 0.53 ms |
| `lm_head` | `[202048, 6656] × 1` | 1.34B | 4.8% | 0.70 | 0.45 ms |
| **Total non-MLP** | | **5.77B** | **20.7%** | **3.02** | **2.03 ms** |

- All `K` dims (`6656`, `4096`) divide cleanly by 128 (`52`, `32` blocks/row) and all `N` dims (`8704`, `6656`, `202048`) divide cleanly by `2 * TILE_ROWS = 16`.
- At `R=6` plain decode (`9.59 ms/step`), these three projections are **~21% of total step time**. Quantizing them to `R=7` (3.75 bpw) or `R=6` (3.25 bpw) saves **0.50–0.84 GiB** VRAM and **~0.25–0.50 ms/step** (**+3–5% end-to-end decode tok/s**).

### Staged Rollout (Quality-Gated per Component)
1. **Stage 5a — `attn.o` (`0.74 GiB`, `0.53 ms`):** Safest non-MLP target (writes to residual stream, does not alter KV cache). Test `L=16, R=7` (with Track 3 diagonal Hessian) on `glimmer_kld`.
2. **Stage 5b — `attn.qkvg` (`1.58 GiB`, `1.05 ms`):** `k` and `v` are only `512 / 8704` (`5.9%`) of the rows (`q`: 4096, `k`: 256, `v`: 256, `gate`: 4096). Test full `qkvg` at `L=16, R=7` first; if `k`/`v` quantization hurts long-context KL, either give `k`/`v` higher Hessian weight or keep the tiny `512 × 6656` `kv` slice in NVFP4/f16 (`0.10 GiB` total across 52 layers!) and trellis-quantize `q` + `gate`.
3. **Stage 5c — `lm_head` (`0.70 GiB`, `0.45 ms`):** Add the 3-line `LOGITS` softcap epilogue (`p1 * tanh_f32(div_rn_f32(v * p0, p1))`, copied from `w4_body`) to `trellis_body`. Gate strictly on top-1 miss and KL (output heads are often sensitive; keep NVFP4 if `R=7` + Hessian degrades KL by >5%).
4. **Stage 5d — DFlash drafter MLPs (optional, `src/glimmer/dflash.rs`):** The 5-layer drafter (`HIDDEN = 6656, INTER = 19968`) has ~2.0B MLP params (`~1.05 GiB` NVFP4). Trellis-quantizing drafter MLPs at `R=6`/`R=7` saves another `~0.2–0.3 GiB` and speeds up draft rounds, gated on fixed-text acceptance rate staying within `0.995×`.

### Prefill Interaction
- Extending trellis to `attn.qkvg` / `attn.o` reuses the exact same FP8 prefill / fused prefill kernel from `PLAN_GLIMMER_TRELLIS_FUSED_PREFILL.md` — so implementing the fused prefill kernel first ensures extending trellis to attention does not regress prefill throughput.

---

## Explicitly Lower-Priority / Deferred Ideas
- **Fusing `mlp.down` with `simt_gemv::glue` (post-FF norm + residual add + pre-attn norm):** `glue` requires a full-row RMS reduction over `HIDDEN = 6656` before writing `pre_attn_norm(h)`, so fusing it into `down` would require grid-level sync or atomic partial sums across CTAs. With PDL already overlapping `down` and `glue` and `a.y` fitting in L2 (`26–426 KB`), the upside is small relative to complexity.
- **16-byte padded tile layout (`48 B` for `R=5`, `64 B` for `R=7`):** Already evaluated and superseded by the sector-aligned `pack_tile` layout in `TRELLIS.md` §5; padding wastes 6.7–9% DRAM bandwidth for minimal load-count savings once Track 1c merges `t3_load` predication.
- **Full off-diagonal Hessian (Cholesky / LDLDL GPTQ-style error propagation):** Much more complex than diagonal Hessian (Track 3) and interacts non-trivially with Viterbi's dynamic program; only consider if Track 3 (diagonal Hessian) + Track 2 (mixed bitrate) still leaves a meaningful KL gap vs QAT NVFP4.
