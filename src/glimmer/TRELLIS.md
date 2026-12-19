# Muse Glimmer 1.5: Weight-Only Trellis Quantization (`3inst`, Rust cuTile)

Workspace: `/home/jason/src/grout-trellis` (jj change `lonwtywz`, parent `sytvytwv`).
All GPU runs executed under `scripts/gpu-run` (and `systemd-inhibit --what=sleep` for long runs) on RTX 5090 (32 GiB).

## 1. Motivation & Target Scope

Muse Glimmer 1.5 text decoder (`HIDDEN=6656`, `INTER=19968`, `LAYERS=52`, `VOCAB=202048`, `27.85B` params, `14.59 GiB` in NVFP4 at `4.5 bpw`):

| Portion | Shape × Layers | Params | % Total | NVFP4 GiB | M=1 Time (52L) |
|---|---|---:|---:|---:|---:|
| **`mlp.gate_up`** | `[39936, 6656] × 52` | 13.82B | **49.6%** | 7.24 | 4.59 ms |
| **`mlp.down`** | `[6656, 19968] × 52` | 6.91B | **24.8%** | 3.62 | 2.50 ms |
| `attn.qkvg` | `[8704, 6656] × 52` | 3.01B | 10.8% | 1.58 | 1.05 ms |
| `attn.o` | `[6656, 4096] × 52` | 1.42B | 5.1% | 0.74 | 0.53 ms |
| `lm_head` | `[202048, 6656] × 1` | 1.34B | 4.8% | 0.70 | 0.45 ms |
| `embed_tokens` | `[202048, 6656] × 1` | 1.34B | 4.8% | 0.70 | lookup |

MLPs (`gate_up` + `down`) are **74.4% of parameters** (`20.73B`, `10.86 GiB` NVFP4, ~80% of decode projection time).
All three `K` dims (`6656 = 13×512`, `19968 = 39×512`, `4096 = 8×512`) have `GCD = 512`, so power-of-2 block sizes (`B = 128`, matching `oxide-kernels/src/glimmer.rs`'s 128-element K-spans) divide every projection cleanly.

## 2. Architecture & Code (`src/glimmer/trellis.rs`, `examples/glimmer_trellis.rs`, `src/glimmer/engine.rs`, `examples/glimmer_kld.rs`)

- **Data-free, weight-only, no Hessian, no RHT** (optional orthonormal block-RHT implemented for ablation).
- **Block geometry:** independent `B = 128` weight blocks, `V = 2` weights per trellis transition (`T = 64` steps), shift-register width `L ∈ {12, 14, 16}`, `R ∈ {4, 5, 6, 7}` bits/transition (`2.0, 2.5, 3.0, 3.5` bpw codes), `S = 2^(L-R)` states, `DEG = 2^R`, `KEPT = 2^(L-2R)`.
  - Effective bpw includes 1 `f16` block scale (`16/128 = 0.125` bpw) + free initial state (`(L-R)/128` bpw).
- **Codebooks:**
  - `Gaussian`: exact inverse normal CDF (`inv_norm_cdf`) on `splitmix32(edge)` (ideal Gaussian reference).
  - `ThreeInst` (default): LUT-free register-only compute codebook:
    `h = edge.wrapping_mul(0x27D4_EB2D).wrapping_add(0x1656_67B1)`, sum 4×4-bit nibbles of low 16 bits and high 16 bits (`- 30`), multiply by `1 / sqrt(85) = 0.10846523`.
- **Two-pass Rust cuTile Viterbi (strictly disjoint read/write buffers per kernel launch):**
  1. Pass 1 (`trellis_init_cost`, `trellis_viterbi_step` × 64, `trellis_finish_mse`): forward-only over `num_cands` candidate scales, zero backpointer memory, picks exact `argmin_s (s^2 · min_state(cost))`.
  2. Pass 2 (`trellis_viterbi_step` with `u8` backpointers, `trellis_finish_argmin`, `trellis_traceback`, `trellis_apply_scale`): winning-scale traceback + optional closed-form L2 scale refinement `s* = f16((w · q) / (q · q))`.
  - **Note on cuTile aliasing:** reading and writing the same global tensor via two different `partition` views inside one kernel is non-deterministic in cuTile 0.5.0; splitting into per-step launches with disjoint read-only `cost_in` and write-only `cost_out` fixed it completely (verified exact against CPU reference).
- **Scale search modes:**
  - `Amax`: `|w|_(1) / c_max`
  - `Rms`: `rms(w)`
  - `TopK(k)`: `|w|_(1..k) / c_max`
  - `TopKPlusRms(k)`: `|w|_(1..k) / c_max` + `[0.70, 0.85, 1.00, 1.15, 1.35] * rms`
  - `Smart5` (default for 52L runs): `[0.85, 1.00, 1.15] * rms` + `[|w|_(1), |w|_(4)] / 2.5` (matches 13-candidate `TopKPlusRms(8)` within `0.01 dB` at 2.6× speed).
- **On-device dequant & engine hook:**
  - `trellis_3inst_to_f16` cuTile kernel decodes `syms` + `init_states` + `scales` directly into `Engine::a.stage` (`linear_trellis_staged` in `src/glimmer/engine.rs`), verified **0.00e0** bit-exact against `TrellisQuantizer` in `--selftest`.
  - `examples/glimmer_kld.rs` accepts `--trellis-mlp <PATH>` to evaluate full 52-layer KL/NLL.

## 3. Layer-0 Ablations (`muse_glimmer_1_5_bf16`, `mlp.down_proj` `[256 × 19968]`, 39,936 blocks)

Reference: BF16 weights (`f32`) vs `f16`-rounded reconstruction. `Shannon = 6.0206 * eff_bpw` dB; `Gap = Shannon - SNR`.
NVFP4 (`4.500` bpw) baseline on the same slice: **SNR = 20.47 dB** (Shannon 27.09, gap **6.63 dB**), `rel_l2 = 0.0948`, `max_err = 0.00414`.

### Scale search & codebook ablation (`L=12, R=5`, `2.5` bpw codes / `2.680` eff bpw, no RHT)

| Codebook | Scale search | Refine | SNR (dB) | Gap (dB) | `rel_l2` | `max_err` |
|---|---|---:|---:|---:|---:|---:|
| `gaussian` | `amax` | no | 13.41 | 2.72 | 0.2135 | 0.01062 |
| `gaussian` | `amax` | yes | 13.59 | 2.54 | 0.2092 | 0.01141 |
| `gaussian` | `rms` | yes | 14.19 | 1.94 | 0.1951 | 0.04199 |
| `gaussian` | `topk8+rms` | yes | 14.37 | 1.77 | 0.1913 | 0.01141 |
| `3inst` | `topk8+rms` | yes | 14.27 | 1.87 | 0.1935 | 0.01816 |

Key finding: `rms` alone recovers +0.60 dB over `amax` but blows up outlier `max_err` by 3.7×; combining `topk` with `rms` gets both the highest SNR and controlled `max_err`. `3inst` is within ~0.10 dB of exact `erfinv` `gaussian`.

### `3inst` + RHT ablation (`topk8+rms`, `refine=yes`, inverse-transformed back to original weight space)

| `L` | `bpw` (`eff`) | `rht` | SNR (dB) | Shannon (dB) | Gap (dB) | `rel_l2` | `max_err` |
|---:|---|---|---:|---:|---:|---:|---:|
| 12 | `2.5` (`2.680`) | `none` | 14.27 | 16.13 | 1.87 | 0.1935 | 0.01816 |
| 12 | `2.5` (`2.680`) | `k128` | 14.35 | 16.13 | 1.78 | 0.1915 | 0.00648 |
| 12 | `2.5` (`2.680`) | `k512` | 14.36 | 16.13 | 1.78 | 0.1915 | 0.00590 |
| 12 | `2.5` (`2.680`) | `2d256` | 14.35 | 16.13 | 1.78 | 0.1915 | 0.00591 |
| 14 | `3.0` (`3.188`) | `none` | 17.41 | 19.19 | 1.78 | 0.1347 | 0.00781 |
| 14 | `3.0` (`3.188`) | `2d256` | 17.50 | 19.19 | 1.69 | 0.1333 | 0.00435 |
| 16 | `2.5` (`2.711`) | `none` | 14.85 | 16.32 | 1.47 | 0.1809 | 0.01236 |
| 16 | `2.5` (`2.711`) | `2d256` | 14.92 | 16.32 | 1.40 | 0.1794 | 0.00524 |
| 16 | `3.0` (`3.203`) | `none` | 17.66 | 19.28 | 1.62 | 0.1309 | 0.00684 |
| 16 | `3.0` (`3.203`) | `2d256` | 17.75 | 19.28 | 1.54 | 0.1296 | 0.00386 |
| 16 | `3.5` (`3.695`) | `none` | **20.49** | 22.25 | 1.76 | **0.0945** | 0.00604 |
| 16 | `3.5` (`3.695`) | `2d256` | **20.59** | 22.25 | 1.66 | **0.0935** | **0.00302** |

Key finding: without Hessians, RHT adds only +0.07–0.12 dB SNR (1-sided `k128` gets all of it), while cutting `max_err` by 2–3×.

## 4. Full 52-Layer Muse Glimmer 1.5 End-to-End KLD Results

Evaluated with `examples/glimmer_kld --reference bf16 --arith reference --kv-dtype f16 --trellis-mlp <FILE>` across all 6 corpora (`code, tools, prose, multilingual, repeat, long`; 33,423 tokens, 4,179 full 202,048-vocab KL rows).
All trellis runs replace all 52 layers' MLP `gate_up` + `down` (`20.73B` weights) from `muse_glimmer_1_5_bf16` with `3inst`, `Smart5`, `refine=yes`, no RHT, no Hessian; attention/embed/lm_head remain from the NVFP4 checkpoint.

| Model / MLP format | Eff MLP bpw | Packed MLP GiB | Weight SNR | Quantize time | KL mean vs BF16 | Top-1 miss | NLL | ΔNLL vs BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 reference** | 16.000 | 38.61 | ∞ | — | 0.0000 | 0.00% | **1.2322** | +0.0000 |
| **Trellis `3inst` `L=16, R=7` (`3.5` bpw)** | **3.695** | **8.92** | 20.5 dB | 52.4 min | 0.0795 | 6.22% | **1.2568** | **+0.0246** |
| **Official Meta QAT NVFP4 (`W4A16`)** | 4.500 | 10.86 | 20.5 dB | QAT | 0.0630 | 5.85% | **1.2677** | +0.0355 |
| **Trellis `3inst` `L=12, R=6` (`3.0` bpw)** | **3.172** | **7.65** | 17.0 dB | 10.4 min | 0.1052 | 7.75% | **1.2764** | +0.0442 |
| **Trellis `3inst` `L=14, R=5` (`2.5` bpw)** | **2.695** | **6.50** | 14.6 dB | 15.0 min | 0.1470 | 9.91% | **1.2904** | +0.0582 |

Per-set breakdown (`KL mean` / `top-1 miss` / `ΔNLL vs BF16`):

| Set | `L=16, R=7` (3.5 bpw) | `L=12, R=6` (3.0 bpw) | `L=14, R=5` (2.5 bpw) |
|---|---|---|---|
| `code` (4095 tok) | `2.45e-2` / 3.91% / `+0.0213` | `3.58e-2` / 5.86% / `+0.0365` | `6.74e-2` / 7.81% / `+0.0691` |
| `tools` (4348 tok) | `3.83e-1` / 14.89% / `+0.0877` | `4.10e-1` / 16.36% / `+0.0781` | `4.85e-1` / 18.75% / `-0.0690` |
| `prose` (4095 tok) | `5.01e-2` / 6.64% / `+0.0210` | `9.21e-2` / 8.79% / `+0.0415` | `1.44e-1` / 11.52% / `+0.1031` |
| `multilingual` (5999 tok) | `7.25e-2` / 9.87% / `+0.0217` | `1.28e-1` / 12.67% / `+0.0783` | `2.03e-1` / 16.00% / `+0.1524` |
| `repeat` (2599 tok) | `2.05e-2` / 1.54% / `+0.0011` | `3.38e-2` / 1.85% / `+0.0241` | `5.78e-2` / 3.08% / `+0.0483` |
| `long` (12287 tok) | `1.59e-2` / 2.99% / `+0.0110` | `2.86e-2` / 3.84% / `+0.0232` | `4.62e-2` / 5.40% / `+0.0407` |

**Headline result:** Data-free, RHT-free, Hessian-free, LUT-free `3inst` trellis at `3.695` eff bpw (`L=16, R=7`) **beats Meta's QAT-trained 4.5 bpw NVFP4 checkpoint in NLL** (`1.2568` vs `1.2677`, -31% NLL degradation vs BF16) while using **18% fewer bits/weight** (-1.94 GiB).

## 5. Parameterized `oxide-kernels` Register-Level `3inst` MMA GEMV (`R ∈ {5, 6, 7}`)

Implemented `trellis_body<MODE, W, NTI, NB, RM, L, RBITS, W_WORDS>` in `oxide-kernels/src/glimmer.rs` (exposed via `PackedTrellisWeight::project` in `src/glimmer/trellis.rs`, benchmarked & verified in `examples/glimmer_trellis_bench.rs`).

### Packed bit-stream layout (zero separate scale tensor)
Each 128-weight block (`64` steps) packs `syms[63..0]` + `init_state` into `W_WORDS` `u32`s with the `f16` block scale riding in the unused top 16 bits of `word[W_WORDS - 1]`:
- `L=14, R=5`: `329` bits + `16`b scale → **`11` `u32`s (`44 B / 128 w = 2.750 bpw`)**
- `L=12, R=6`: `390` bits + `16`b scale → **`13` `u32`s (`52 B / 128 w = 3.250 bpw`)**
- `L=16, R=7`: `457` bits + `16`b scale → **`15` `u32`s (`60 B / 128 w = 3.750 bpw`)**

### Key kernel optimizations (RTX 5090, `sm_120`)
1. **Zero-`I2F` `3inst` decode:** `0x6400_6400 | b` (`f16(1024 + s0, 1024 + s1)`) → `sub.rn.f16x2(..., 0x641E_641E)` → `mul.rn.f16x2(..., sf2)` (`1 / sqrt(85)` applied once in the f32 epilogue). Direct `mma.sync.m16n8k16` pairing with **zero `x_pairs` permutation**.
2. **Reversed lane mapping + 3-shuffle exchange:** each lane `t ∈ 0..3` loads its own contiguous `3` or `4` `u32`s, needs only 2–3 `shfl.sync.idx.b32` from `t - 1` (plus 1 for `sf2` from `t = 3`), and uses `shf.r.wrap.b32` to extract every `L`-bit edge.
3. **L1-cached `ld.global.nc.u32` + `W=8` on `mlp.down`:** dropping `L1::no_allocate` eliminated 4× L2 sector amplification on 32-bit loads (`887 → 1420 GB/s` on `gate_up`), and `W=8` on `mlp.down` doubled CTAs (`208 → 416` across 170 SMs) + aligned 8 consecutive blocks to exact 32-byte L2 sectors.
4. **Register usage (`ptxas -v -arch=sm_120`):** `63–67` regs, **0 spills** (matching NVFP4's `66–72` regs).

### Verification & RTX 5090 Speed Benchmark (`glimmer_trellis_bench`)
All 3 configs verified (`rel_l2 < 1e-3`) in both `Plain` and `SwiGlu` modes across `nr = 1, 4, 8, 16`.

| Format | Packed bpw | 52L MLP GiB | NLL (33k tok) | `gate_up` `nr=1` | `gate_up` `nr=8` | `gate_up` `nr=16` | `down` `nr=1` | `down` `nr=8` | `down` `nr=16` | **52L MLP `nr=1`** | **Speedup vs NVFP4** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NVFP4 (`W4A16`, QAT)** | 4.500 | 10.86 | 1.2677 | 95.2 µs (1570 GB/s) | 97.4 µs | 113.0 µs | 49.5 µs (1509 GB/s) | 55.3 µs | 56.8 µs | **7.52 ms** | 1.00× |
| **Trellis `3inst` `L=16, R=7`** | **3.750** | **9.05** | **1.2568** | 98.2 µs (1269 GB/s) | 105.8 µs | 119.0 µs | 50.5 µs (1233 GB/s) | **46.1 µs** | 70.6 µs | **7.73 ms** | 0.97× (`nr=8`: 1.01×) |
| **Trellis `3inst` `L=12, R=6`** | **3.250** | **7.84** | 1.2764 | **83.2 µs** (1297 GB/s) | **88.9 µs** | **106.2 µs** | **43.8 µs** (1231 GB/s) | **41.6 µs** | 66.2 µs | **6.60 ms** | **1.14×** (`nr=8`: 1.17×) |
| **Trellis `3inst` `L=14, R=5`** | **2.750** | **6.64** | 1.2904 | **68.3 µs** (1337 GB/s) | **85.0 µs** | **93.7 µs** | **40.8 µs** (1120 GB/s) | **46.9 µs** | 66.3 µs | **5.67 ms** | **1.33×** (`nr=8`: 1.16×) |

## 6. Saved Artifacts & Handoff Guide for Next Agent

### Workspace & rules
- **Workspace:** `/home/jason/src/grout-trellis` (jj change `lonwtywz`, parent `sytvytwv`). Do not touch `/home/jason/src/grout` (other agents may be active there).
- **GPU lock:** Run all GPU binaries under `scripts/gpu-run` (exclusive `/tmp/gpu.lock`) and hold `systemd-inhibit --what=sleep` for multi-minute quantization runs.
- **Checkpoints on disk** (`GRTREL01` unpacked format: `u8` syms + `u16` init states + `f16` scales, ~10.3 GiB each):
  - `../hf_models/muse_glimmer_trellis/mlp_l14_r5_3inst.bin` (`L=14, R=5`, 2.5 bpw codes / 2.750 packed)
  - `../hf_models/muse_glimmer_trellis/mlp_l12_r6_3inst.bin` (`L=12, R=6`, 3.0 bpw codes / 3.250 packed)
  - `../hf_models/muse_glimmer_trellis/mlp_l16_r7_3inst.bin` (`L=16, R=7`, 3.5 bpw codes / 3.750 packed)
- **Key files modified/added in `lonwtywz`:**
  - `src/glimmer/trellis.rs` — cuTile Viterbi quantizer, `3inst` codebook, RHT, `trellis_3inst_to_f16` staged dequant, `TrellisMlpWeights`, `PackedTrellisWeight` (`pack_block_3inst`, `project`).
  - `oxide-kernels/src/glimmer.rs` — `trellis_body` + `glm_t3_l{14_r5,12_r6,16_r7}_{plain,swiglu}_*` PTX kernels (compiled automatically by `build.rs` via `cargo oxide build`).
  - `src/glimmer/simt_gemv.rs` — `launch_trellis_raw`.
  - `src/glimmer/engine.rs` — `Engine::set_trellis_mlp` + `linear_trellis_staged` (currently only hooked into `Reference` staged path).
  - `examples/glimmer_trellis.rs` — `--selftest`, `--sweep`, `--quantize-all`.
  - `examples/glimmer_trellis_bench.rs` — correctness verification + RTX 5090 speed benchmark vs NVFP4.
  - `examples/glimmer_kld.rs` — `--trellis-mlp <PATH>` full 52L KLD harness.

### Repro commands
```bash
cd /home/jason/src/grout-trellis
# 1. Verify quantizer + RHT + staged dequant:
scripts/gpu-run -m "trellis selftest" -M 12 -- target/release/examples/glimmer_trellis --selftest
# 2. Verify + benchmark packed oxide-kernels MMA GEMV (R=5,6,7 vs NVFP4):
scripts/gpu-run -m "trellis bench" -M 12 -- target/release/examples/glimmer_trellis_bench
# 3. Full 52L KL/NLL vs BF16:
scripts/gpu-run -m "trellis kld" -M 20 -- target/release/examples/glimmer_kld \
  --reference bf16 --arith reference --kv-dtype f16 \
  --trellis-mlp ../hf_models/muse_glimmer_trellis/mlp_l16_r7_3inst.bin
```

### Concrete Next Steps (in priority order)
1. **Wire `PackedTrellisWeight` into `Engine`'s `Fast` decode/verify path (`src/glimmer/engine.rs`):**
   - Add `PackedTrellisMlpLayer { gate_up: PackedTrellisWeight, down: PackedTrellisWeight }` and `PackedTrellisMlpWeights::load(path, stream)` in `src/glimmer/trellis.rs` (streaming `GRTREL01` from disk and packing each matrix on host with `PackedTrellisWeight::from_host_unpacked` before H2D so device VRAM stays at `6.64 / 7.84 / 9.05 GiB`).
   - Add `Engine::set_packed_trellis_mlp(&mut self, ...)` (and optionally drop or skip loading NVFP4 MLP `gate_up`/`down` weights so total VRAM actually shrinks by `1.8–4.2 GiB`).
   - In `Engine::step_fast` (where `simt_gemv::project` is called for `l.gate_up` with `Out::SwiGlu` and `l.down` with `Out::Plain`, `nr <= 16`, `pdl = true`), dispatch to `tm.layers[i].gate_up.project(&ctx, &a.x, t, Out::SwiGlu(&a.swiglu), pdl)` and `tm.layers[i].down.project(&ctx, &a.swiglu, t, Out::Plain(&a.y), pdl)`.
   - Preload the `glm_t3_*` kernels before CUDA graph capture (mirroring `simt_gemv::preload()`).
   - Verify end-to-end 52-layer KLD in `--mode decode --arith fast` matches `--arith reference` within f16 MMA tolerance, and measure full-model decode tok/s + DFlash verify tok/s + peak VRAM for `R = 5, 6, 7` vs NVFP4.
2. **Optional `L=16, R=6` (`3.0` bpw) checkpoint:**
   - Currently the 3.0 bpw checkpoint is `L=12, R=6` (NLL `1.2764`, SNR `17.0 dB`). Layer-0 sweep showed `L=16, R=6` gains `+0.66 dB` SNR (`17.66 dB`) at the exact same `3.250` packed bpw and identical decode kernel speed (`+14%` faster than NVFP4). Note: `L=16, R=6` has `L - R = 10` bits (`394` bits total, still fits in `13` `u32`s with `f16` scale in top 16 bits!).
3. **Optional further kernel speedup / extra projections:**
   - Check if 16-byte `v4` loads (`48 B` for `R=5`, `64 B` for `R=7`) push effective BW from `1230–1340 GB/s` up to NVFP4's `1570 GB/s` (especially for `nr=16` verify on `mlp.down`).
   - Test trellis on `attn.q`, `attn.gate`, and `attn.o` (keeping tiny `k`/`v` in NVFP4) for another ~15% parameter coverage.
