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
| **Trellis `3inst` `L=16, R=6` (`3.0` bpw)** | **3.203** | **7.73** | 17.6 dB | 53.4 min | 0.0906 | 7.08% | **1.2638** | **+0.0317** |
| **Official Meta QAT NVFP4 (`W4A16`)** | 4.500 | 10.86 | 20.5 dB | QAT | 0.0630 | 5.85% | **1.2677** | +0.0355 |
| **Trellis `3inst` `L=12, R=6` (`3.0` bpw)** | **3.172** | **7.65** | 17.0 dB | 10.4 min | 0.1052 | 7.75% | **1.2764** | +0.0442 |
| **Trellis `3inst` `L=14, R=5` (`2.5` bpw)** | **2.695** | **6.50** | 14.6 dB | 15.0 min | 0.1470 | 9.91% | **1.2904** | +0.0582 |

`L=16, R=6` (KL / top-1 miss / ΔNLL): code 3.34e-2 / 4.88% / +0.0355; tools 3.73e-1 / 13.97% / +0.0322; prose 6.42e-2 / 8.40% / +0.0388;
multilingual 1.05e-1 / 11.47% / +0.0474; repeat 2.61e-2 / 2.46% / +0.0213; long 2.49e-2 / 3.78% / +0.0223. Decode, fast arithmetic
(§5b's 384 rows): KL 0.0748, ΔNLL +0.0058. Same packed size as `L=12, R=6` (7.84 GiB) and better on every total: use it instead.

Per-set breakdown of the others (`KL mean` / `top-1 miss` / `ΔNLL vs BF16`):

| Set | `L=16, R=7` (3.5 bpw) | `L=12, R=6` (3.0 bpw) | `L=14, R=5` (2.5 bpw) |
|---|---|---|---|
| `code` (4095 tok) | `2.45e-2` / 3.91% / `+0.0213` | `3.58e-2` / 5.86% / `+0.0365` | `6.74e-2` / 7.81% / `+0.0691` |
| `tools` (4348 tok) | `3.83e-1` / 14.89% / `+0.0877` | `4.10e-1` / 16.36% / `+0.0781` | `4.85e-1` / 18.75% / `-0.0690` |
| `prose` (4095 tok) | `5.01e-2` / 6.64% / `+0.0210` | `9.21e-2` / 8.79% / `+0.0415` | `1.44e-1` / 11.52% / `+0.1031` |
| `multilingual` (5999 tok) | `7.25e-2` / 9.87% / `+0.0217` | `1.28e-1` / 12.67% / `+0.0783` | `2.03e-1` / 16.00% / `+0.1524` |
| `repeat` (2599 tok) | `2.05e-2` / 1.54% / `+0.0011` | `3.38e-2` / 1.85% / `+0.0241` | `5.78e-2` / 3.08% / `+0.0483` |
| `long` (12287 tok) | `1.59e-2` / 2.99% / `+0.0110` | `2.86e-2` / 3.84% / `+0.0232` | `4.62e-2` / 5.40% / `+0.0407` |

**Result, mixed:** `L=16, R=7` has a *worse* KL against BF16 than NVFP4 (0.0795 vs 0.0630) and more top-1 misses (6.22% vs 5.85%), but a better NLL. Data-free, RHT-free, Hessian-free, LUT-free `3inst` trellis at `3.695` eff bpw (`L=16, R=7`) beats Meta's QAT-trained 4.5 bpw NVFP4 checkpoint in NLL (`1.2568` vs `1.2677`, -31% NLL degradation vs BF16) while using **18% fewer bits/weight** (-1.94 GiB).

## 5. Parameterized `oxide-kernels` Register-Level `3inst` MMA GEMV (`R ∈ {5, 6, 7}`)

Implemented `trellis_body<MODE, W, NTI, NB, RM, L, RBITS>` in `oxide-kernels/src/glimmer.rs` (exposed via `PackedTrellisWeight::project` in `src/glimmer/trellis.rs`, benchmarked & verified in `examples/glimmer_trellis_bench.rs`).

### Packed layout (no separate scale tensor)
A block of 128 weights (64 steps) is `syms[63..0]`, the initial state and the f16 scale: 44 / 52 / 60 B for `R` = 5 / 6 / 7, i.e. 2.750 /
3.250 / 3.750 bpw (`pack_block_3inst`). Since 2026-12-19 the blocks of 8 rows are stored together as one tile of `64 R + 32` bytes, whole
32-byte sectors, at the same bpw (`pack_tile`). MMA lane `l = 4 row + t` finds its 64 + 32 + 16 bits at its own index, so a lane needs one
8-byte load, one 4-byte load (`R` >= 6) and one 2-byte load (`R` odd), and the last sector holds each row's initial state and scale.
Tiles are ordered `[n / 8, k / 128]`. The `GRTREL01` file is unchanged.

### Kernel (RTX 5090, `sm_120`)
1. **Integer decode:** the four nibble sums of one edge give two exact f16 integers in 9 instructions per pair (before: about 12-14).
2. **Scale after the MMA:** each block accumulates from zero, then `acc = fma(block, scale, acc)` in f32. No f16 rounding of scaled weights.
3. **One shuffle** per row block, for the bits that cross into the next lane.
4. **`RM` m-tiles per warp:** a warp decodes the `RM` tiles of one k, then moves to the next k, so they share activations through L1.
5. **Uniform loop:** every warp runs the same trip count; blocks past the end load nothing and have scale 0.
6. Row bits depend only on `W` (4 for `gate_up`, 8 for `down`), which is the same for every `nr`. Geometries: `PackedTrellisWeight::kernel`.

### Kernel speed, 2026-12-19 (supersedes the table in the next section)
The table in the next section used one zero-filled matrix per case, small enough (`down`, and `R=5` `gate_up`) to be served from the 96 MB L2. The
bench now rotates random matrices (over 400 MB per case), launches from a CUDA graph and logs clock and power. Microseconds, old kernels ->
new kernels, median of 4 processes each in ABBA order (4 rounds per process); the process medians of one build spread by up to 12%:

| | NVFP4 | L16 R7 | L16 R6 | L12 R6 | L14 R5 |
|---|---:|---:|---:|---:|---:|
| `gate_up` nr=1 | 91.5 | 98.7 -> 85.5 | 94.4 -> 74.3 | 92.8 -> 74.6 | 87.5 -> 65.8 |
| `gate_up` nr=8 | 93.2 | 118.9 -> 86.9 | 112.0 -> 75.9 | 111.5 -> 76.3 | 110.6 -> 68.3 |
| `gate_up` nr=16 | 116.9 | 132.2 -> 97.5 | 128.1 -> 92.8 | 127.4 -> 93.1 | 124.3 -> 87.5 |
| `down` nr=1 | 47.9 | 53.5 -> 43.4 | 50.0 -> 38.7 | 50.5 -> 38.4 | 49.4 -> 34.3 |
| `down` nr=8 | 49.5 | 61.9 -> 45.0 | 56.8 -> 40.1 | 57.0 -> 40.5 | 55.0 -> 37.7 |
| `down` nr=16 | 58.1 | 77.6 -> 53.9 | 75.9 -> 53.0 | 75.6 -> 52.5 | 73.7 -> 51.0 |

Full engine (`glimmer_bench -p 512 -n 128 --depth 0 --blocks 1,4,8,16`), old -> new, median of the process medians (NVFP4 4 runs, R7 6 + 6, R5 4 + 4,
R6 2 + 2, interleaved; the new kernels' ranges overlap neither the old ones' nor NVFP4's at any block size):

| | NVFP4 | L16 R7 | L16 R6 | L12 R6 | L14 R5 |
|---|---:|---:|---:|---:|---:|
| Block of 1 row, ms | 11.54 | 11.95 -> 10.32 | 11.38 -> 9.57 | 11.42 -> 9.15 | 10.62 -> 9.04 |
| Block of 4 rows, ms | 11.74 | 12.79 -> 10.67 | 12.23 -> 9.49 | 12.25 -> 9.46 | 11.84 -> 9.45 |
| Block of 8 rows, ms | 11.08 | 12.97 -> 10.79 | 12.23 -> 9.69 | 12.26 -> 9.68 | 12.65 -> 9.69 |
| Block of 16 rows, ms | 13.93 | 15.35 -> 12.71 | 15.03 -> 12.25 | 15.22 -> 12.25 | 14.37 -> 11.90 |
| Plain decode, tok/s | 88.9 | 84.1 -> 96.0 | 88.7 -> 103.9 | 88.4 -> 106.7 | 89.8 -> 110.5 |

Prefill is unchanged within noise. DFlash: §5b.

**What limits the kernels.** GEMVs back to back draw 550-590 W against the 575 W limit and the SM clock moves between 2.2 and 2.8 GHz; during
engine runs the driver reported software power capping. That fits the two speeds seen 8-10% apart. With the decode removed, the new kernels
gain only about 10%. At 9-16 rows the activations do not fit L1; `RM` = 3-4 is what made the difference there, and more is slower again.

**Dequantization (prefill).** One warp per tile, with the GEMV's lane mapping. Decoding one row per warp from the tiled layout cost 3.5% of
pp512 at R = 7; other row orders, loads issued early and L1 caching did not recover it.

### Verification & RTX 5090 Speed Benchmark (`glimmer_trellis_bench`)
All 3 configs verified (`rel_l2 < 1e-3`) in both `Plain` and `SwiGlu` modes across `nr = 1, 4, 8, 16`.

| Format | Packed bpw | 52L MLP GiB | NLL (33k tok) | `gate_up` `nr=1` | `gate_up` `nr=8` | `gate_up` `nr=16` | `down` `nr=1` | `down` `nr=8` | `down` `nr=16` | **52L MLP `nr=1`** | **Microbenchmark speedup vs NVFP4 (zero weights; not seen end to end, §5b)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NVFP4 (`W4A16`, QAT)** | 4.500 | 10.86 | 1.2677 | 95.2 µs (1570 GB/s) | 97.4 µs | 113.0 µs | 49.5 µs (1509 GB/s) | 55.3 µs | 56.8 µs | **7.52 ms** | 1.00× |
| **Trellis `3inst` `L=16, R=7`** | **3.750** | **9.05** | **1.2568** | 98.2 µs (1269 GB/s) | 105.8 µs | 119.0 µs | 50.5 µs (1233 GB/s) | **46.1 µs** | 70.6 µs | **7.73 ms** | 0.97× (`nr=8`: 1.01×) |
| **Trellis `3inst` `L=12, R=6`** | **3.250** | **7.84** | 1.2764 | **83.2 µs** (1297 GB/s) | **88.9 µs** | **106.2 µs** | **43.8 µs** (1231 GB/s) | **41.6 µs** | 66.2 µs | **6.60 ms** | **1.14×** (`nr=8`: 1.17×) |
| **Trellis `3inst` `L=14, R=5`** | **2.750** | **6.64** | 1.2904 | **68.3 µs** (1337 GB/s) | **85.0 µs** | **93.7 µs** | **40.8 µs** (1120 GB/s) | **46.9 µs** | 66.3 µs | **5.67 ms** | **1.33×** (`nr=8`: 1.16×) |

## 5b. End to end in the engine (2026-12-20 numbers first; the 2026-12-19 ones are for the old kernels)

### Current kernels (2026-12-20)
`glimmer_bench`, default KV, chunk 2048, depth 0, mean of the medians of two runs per format in mirrored order. DFlash: harmonic mean of
12 prompts x 256 tokens, mean of two runs. Logs: `~/.cache/grout-glimmer/trellis/merged`.

| | NVFP4 | L16 R7 | L16 R6 | L14 R5 |
|---|---:|---:|---:|---:|
| Weights, GiB | 14.60 | 12.79 | 11.58 | 10.37 |
| GPU peak, MiB (desktop included) | 19326 | 17471 | 16223 | 15006 |
| Prefill 8192, tok/s | 3166 | 3204 | 3211 | 3154 |
| Plain decode, tok/s | 86.8 | 97.9 | 103.8 | 111.2 |
| Block of 1 / 4 rows, ms | 10.94 / 11.90 | 10.31 / 10.32 | 9.59 / 9.92 | 8.70 / 9.47 |
| Block of 8 / 16 rows, ms | 12.13 / 14.05 | 10.99 / 12.85 | 10.07 / 11.70 | 9.40 / 11.52 |
| DFlash adaptive, greedy, tok/s | 269 | 266 | 273 | 281 |
| DFlash adaptive, sampled, tok/s | 236 | 253 | 247 | 256 |
| DFlash tokens per round vs NVFP4, greedy (95% CI over prompts) | 1 | 0.93 (0.85-1.02) | 0.87 (0.82-0.92) | 0.90 (0.81-0.99) |
| same, sampled | 1 | 1.00 (0.86-1.17) | 0.91 (0.83-1.00) | 0.93 (0.86-1.02) |

Plain decode is 13-28% faster than NVFP4. DFlash rounds are also faster, but mostly fewer drafted tokens are accepted, so its throughput is
level with NVFP4: every per-prompt 95% interval of the speed ratio includes 1. The formats write different texts, and 12 prompts do not
separate that from the drafter fitting the trellis model less well.

**Acceptance on fixed texts (2026-12-20, `dflash_fixed_texts`).** Each format answered 24 prompts (greedy and sampled, up to 384 tokens); every
format then drafted and verified a full block every 8 tokens of all 192 answers, 8114 contexts shared by all formats. Tokens per round
against NVFP4, 95% bootstrap CI over prompts:

| | L16 R7 | L16 R6 | L14 R5 |
|---|---:|---:|---:|
| greedy | 0.998 (0.978-1.016) | 0.981 (0.960-1.003) | 0.958 (0.937-0.979) |
| sampled | 0.997 (0.977-1.017) | 0.984 (0.966-1.003) | 0.988 (0.971-1.006) |
| both | 0.997 (0.980-1.013) | 0.983 (0.964-1.001) | 0.973 (0.956-0.988) |

So the drafter fits R7 as well as NVFP4 and loses about 2-3% at R6 and R5; most of the 7-13% greedy drop in the table above came from the texts. With
the round times above this predicts DFlash at about +8-9% (R7), +11-14% (R6), +14-16% (R5) over NVFP4 on equal texts (predicted, not timed).
Logs and analysis: `~/.cache/grout-glimmer/trellis/fixed` (`run.sh`, `an.py`).

Correctness: 12/12 kernel checks; prefill KL as in §4; strict `blocks_match_serial_decoding` passes for all four; DFlash text equals plain
text in 48 of 48 comparisons per run. `L=12, R=6` was not rerun (superseded).

### Old kernels (2026-12-19)

`EngineOptions::trellis_mlp` / `LoadOptions::trellis_mlp` (`--trellis-mlp` in `glimmer_kld` and `glimmer_bench`, `GLIMMER_TRELLIS` in
`tests/glimmer_spec_model.rs`) loads a `GRTREL01` file *instead of* the NVFP4 MLPs. Both step blocks (`PackedTrellisWeight::project`)
and prefill (`glm_t3_*_dequant` into the staging buffer, then cuBLAS) read the packed form; no unpacked copy is on the device. No W4A4 prefill.
`grout-server --trellis-mlp FILE`: §5c.

**Correctness.** Packed dequant is bit-equal to `trellis_3inst_to_f16`; prefill reproduces every TOTAL of the §4 table. `glimmer_trellis_bench`
now also checks K = 6656 and 19968 (the W=8 `down` kernels were untested before) and that row 0 has the same bits for nr = 1, 4, 8, 9, 16.
`blocks_match_serial_decoding` passes strictly for all formats; DFlash text equals plain text in 48 of 48 runs per format.
Decode KL against BF16 (`--mode decode --decode-n 512`, 384 KL rows), fast / reference arithmetic:

| | NVFP4 | L16 R7 | L12 R6 | L14 R5 |
|---|---:|---:|---:|---:|
| KL fast | 0.0311 | 0.0641 | 0.0928 | 0.1469 |
| KL reference | 0.0309 | 0.0639 | 0.0928 | 0.1466 |

**Memory and speed.** `glimmer_bench`, default KV, chunk 2048, depth 0, two runs per format in mirrored order, mean of the run medians.
Steps flip between two speeds 8-10% apart within a process (cause unknown), so differences under ~5% mean nothing here.

| | NVFP4 | L16 R7 | L12 R6 | L14 R5 |
|---|---:|---:|---:|---:|
| Weights, GiB | 14.60 | 12.79 | 11.58 | 10.37 |
| GPU peak, MiB (desktop included) | 19327 | 17495 | 16255 | 15007 |
| Prefill 8192, tok/s | 3157 | 3138 | 3159 | 3177 |
| Plain decode, tok/s | 86.8 | 84.8 | 86.6 | 89.9 |
| Block of 1 / 4 rows, ms | 11.08 / 11.93 | 11.53 / 12.29 | 11.25 / 11.88 | 11.17 / 11.57 |
| Block of 8 / 16 rows, ms | 11.61 / 14.06 | 13.33 / 15.60 | 12.90 / 15.42 | 12.56 / 14.42 |
| DFlash adaptive, greedy, tok/s | 272 | 236 | 242 | 242 |
| DFlash adaptive, sampled, tok/s | 231 | 207 | 203 | 213 |

(DFlash: harmonic mean of 12 prompts x 256 tokens, one run; texts differ between formats, accepted tokens per round 3.9-5.0.)

**Reading (old kernels only):** the trellis saves 1.8-4.2 GiB but does not speed up the model. Plain decoding is level within noise (R=5 perhaps +3-4%), and
DFlash, the default, is 8-13% slower because verify blocks are. The §5 microbenchmark speedups (zero-filled weights) do not carry over.

## 5c. `grout-server --trellis-mlp FILE` (2026-12-20)

Opt-in; NVFP4 stays the default. The file replaces the NVFP4 MLPs, which are not loaded, and the memory plan counts the packed size, so the
saved memory goes to a longer `--max-seq-len auto` or a larger chunk. Header and length are checked before anything is loaded; `--arith w4a4`
and other models are refused. The file does not say which checkpoint it was made from. `GLIMMER_TRELLIS=FILE` runs `tests/glimmer_backend.rs`
with it.

Checked: six backend tests (resume, drafter, replies ending inside a round, images) with L16 R6 and L14 R5; a real server per format (chat, second
turn from the prefix cache, tool call, 18K-token prompt, streaming). Device memory in use with the defaults and `--image`: NVFP4 24162,
R7 22242, R6 21045, R5 19780 MiB. (Before §5d; loading then took 8-10 s, the file being packed on the host.) Logs: `~/.cache/grout-glimmer/trellis/server`.

## 5d. Packed files and FP8 prefill (2026-12-20)

**Packed files** (`GRTREL02`, `mlp_*.trellis`): the device format, read straight into device memory. `glimmer_trellis --pack OLD --out NEW` converts a
`--quantize-all` file without requantizing (10-14 s, no GPU); both formats load. R7 / R6 / R5: 9.7 / 8.4 / 7.1 GB instead of 11.0. Weights
load in 3.6 s instead of 10.0 (R6); all KL output is identical between the two files.

**Prefill.** With the W4A4x2 default the attention projections run in two-term FP4 and attention in MXFP8, as with NVFP4 MLPs. FP4 cannot hold the
decoded weights, so trellis MLPs run in FP8 (`fp8.rs`): each slice is unpacked to e4m3 with one scale per matrix, activations are e4m3 with one scale per
token. `GROUT_GLIMMER_TRELLIS_FP8=0` unpacks to f16 for cuBLAS instead. tok/s, chunk 8192, default KV:

| Tokens | NVFP4 | R6, f16 MLPs | R6, FP8 MLPs |
|---|---:|---:|---:|
| 48 / 128 | 2288 / 4750 | 734 / 1787 | 1264 / 2971 |
| 512 / 2048 | 7531 / 8546 | 3136 / 3892 | 5966 / 7630 |
| 8192 | 8180 | 4196 | 8149 |

8192 tokens at depth 0 / 131072 in a later run: NVFP4 8305 / 5182, R7 8089 / 5077, R6 8137 / 5121, R5 8077 / 5066. A 300K read: 61.1 s NVFP4, 62.3 s R6.
Unpacking takes 16-19 ms per block, and up to 48 tokens the GEMM needs another 13 ms, mostly to read the unpacked weights back (profiled, R6).
That kernel was built on 2026-12-21: §5e.

KL / loss against BF16 (33,423 tokens, f16 KV, `--arith w4a4x2`):

| | NVFP4 | R7 | R6 | R5 |
|---|---:|---:|---:|---:|
| f16 MLPs | - | 0.0778 / 1.2564 | 0.0890 / 1.2635 | 0.1474 / 1.2906 |
| FP8 MLPs | - | 0.0801 / 1.2608 | 0.0950 / 1.2641 | 0.1495 / 1.2940 |
| NVFP4 (two-term FP4) | 0.0676 / 1.2690 | | | |

Checked after the merge: the six backend tests with NVFP4 and with R6, the `glimmer_fp4x2` tests, kernel tests against a host reference
(`tests/glimmer_trellis_fp8.rs`), real-server runs with NVFP4, R7 and R6.

FP8 adds 1.5-6.7% KL and at most 0.0044 nats/token, inside the limits for a default (1.15x, 0.005), so it is the default.
Logs: `~/.cache/grout-glimmer/trellis/fp8`.

## 5e. File formats, quantizer, mixed bitrates, fused FP8 prefill, verify GEMV (integrated 2026-12-21)

Merged from `plans/done/PLAN_GLIMMER_TRELLIS_FUSED_PREFILL.md` (0a, 0b, Phase 1) and tracks 1-4 of `plans/done/PLAN_GLIMMER_TRELLIS_OPTIMIZATIONS.md`.

**File formats** (all little endian; every packed format still loads):

| Magic | What | Made by |
|---|---|---|
| `GRTREL01` | unpacked symbols, states, scales of all 52 MLPs; one `(L, R)` | `glimmer_trellis --quantize-all` (old) |
| `GRTREL02` | packed device words of the MLPs, one `(L, R)`, each matrix at a 4096-byte boundary, read straight into device memory | `--quantize-all`, `--pack OLD` |
| `GRTREL03` | as `GRTREL02` with `(L, R)` per matrix (`L << 16 \| R`), header `L`, `R` = 0 | `--splice` |

**Quantizer.** The Viterbi search runs in one fused cuda-oxide launch (`oxide-kernels/src/trellis_quant.rs`, `src/glimmer/trellis_quant.rs`):
all 64 steps of 20 (block, scale) problems per CTA, costs in shared memory, the traceback repeating the comparisons on the winning path. R5 155 s for
52 layers (was 15 min), R6 about 7 min (was 53). Same output as the cuTile search except ties within f32 rounding (about 5e-5 of the blocks).
`--importance FILE` weights each column's squared error by `E[x^2]` of its input per layer (BF16 pass over 80K calibration tokens,
`scripts/glimmer_trellis_calibration.py`; texts outside the KL sets and the acceptance prompts); `--importance-power 0` is unweighted. The `_hm` files
(`mlp_l16_r7_hm.trellis` etc.) are made this way. Reference-arithmetic KL vs BF16: R7 0.0795 -> 0.0596 (NVFP4 0.0659), R6 0.0906 -> 0.0764,
R5 0.1470 -> 0.1174; draft acceptance vs NVFP4 R6 0.980 -> 0.998, R5 0.973 -> 0.987, R7 1.000.

**Mixed bitrates.** `glimmer_trellis --splice BASE --take FILE@gate_up|down|mlp:LAYERS --out NEW` copies matrices byte for byte into a
`GRTREL03` file; `glimmer_kld --splices LIST` scores allocations in one run without writing files. Layers 0-19 are a third as sensitive as 20-51, and
`gate_up` and `down` cost the same KL per byte. `mlp_mix_8.28g` (R5 `gate_up` + R6 `down` in layers 0-19, R7 after) and `mlp_mix_7.38g`
(R5 in 0-19, R6 after) sit below the line between the uniform files. The files kept are the importance-weighted splices of these
(`mlp_mix_8.28g_hm.trellis`, `mlp_mix_7.38g_hm.trellis`, made from the `_hm` files on 2026-12-21); the unweighted ones were deleted. The memory plan takes the file's exact size; the engine preloads the kernels
of every format in the file (GEMV, unpacking and fused), and `real_no_compilation_after_warmup` (`tests/glimmer_fp4x2.rs`, `GLIMMER_TRELLIS`) checks
that nothing compiles or is looked up after the warmup. Both the fused and the staged prefill pick each matrix's own `(L, R)`.

**Options** (2026-12-21, the files kept; main-workspace build; KL / loss vs BF16 `--arith w4a4x2` chunk 128 as above; speed `glimmer_bench` and
DFlash as below, 2 mirrored rounds, logs `~/.cache/grout-glimmer/trellis/final`). DFlash speeds include each format's own text and acceptance.

| MLPs | MLP GiB | KL | loss delta | tg128 tok/s | 16-row block ms | DFlash greedy / sampled tok/s | prefill 48 / 512 / 2048 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| NVFP4 (checkpoint) | 10.86 | 0.0676 | +0.037 | 95.0 | 12.93 | 281 / 241 | 21.0 / 66.3 / 235 |
| `mlp_l16_r7_hm` | 9.05 | 0.0644 | +0.030 | 106.1 | 11.16 | 311 / 265 | 22.5 / 76.0 / 249 |
| `mlp_mix_8.28g_hm` | 8.28 | 0.0761 | +0.038 | 111.0 | 10.99 | 305 / 276 | 22.3 / 75.5 / 248 |
| `mlp_l16_r6_hm` | 7.84 | 0.0827 | +0.032 | 114.6 | 10.62 | 323 / 264 | 21.6 / 74.8 / 249 |
| `mlp_mix_7.38g_hm` | 7.38 | 0.0901 | +0.032 | 117.2 | 10.58 | 318 / 286 | 21.5 / 74.8 / 247 |
| `mlp_l14_r5_hm` | 6.64 | 0.1228 | +0.054 | 121.8 | 10.32 | 326 / 287 | 21.7 / 75.0 / 247 |

The two mixed `_hm` files are new splices: KL, speed and the DFlash plain-text test only (no fixed-text acceptance or server run yet).

**FP8 prefill path** (`fp8.rs`, `engine.rs::linear_fp8`):
- *Unpacking* (0a): hardware e4m3 conversion and `evict_last` stores; the same codes bit for bit (`tests/glimmer_trellis_fp8.rs` checks every codebook
  value times every finite f16 block scale).
- *Plan* (0b): `fp8::plan` picks rows per slice and the GEMM tile per block length and matrix with a small cost model (waves, L2 reads, launches,
  unpacking). Every choice gives the same bits. `glimmer_bench --fp8 GATE_UP:DOWN` overrides it.
- *Fused* (Phase 1): blocks of up to 160 rows multiply the packed weights without unpacking them (`oxide-kernels/src/glimmer_fused.rs`, `glm_t3f_*`):
  each weight block is decoded in registers, its e4m3 bytes go to per-warp shared memory and the block-scaled `m16n8k32` MMA multiplies them by the
  `fp8::quantize` activations, K in the staged GEMM's order, so the output is bit-identical to unpack + `fp8::gemm` (`fused_matches_staged_and_host`).
  Above 160 rows staging is as fast. Formats with fused kernels: `(14, 5)`, `(12, 6)`, `(16, 6)`, `(16, 7)`; others stage. The oxide kernels are
  built for `sm_120a` (`GROUT_OXIDE_ARCH`). With fused prefill, short text remainders run as step blocks only up to 16 tokens, as with NVFP4.
- Environment: `GROUT_GLIMMER_TRELLIS_FP8=0` unpacks to f16 for cuBLAS instead of FP8; `GROUT_GLIMMER_TRELLIS_FUSED=<rows>` the most rows that run
  fused (0: never); `GROUT_GLIMMER_FUSED_GEOM=<gate_up>:<down>` geometries for tuning (`n{rn}_m{mt}_w{warps}_s{stages}_b{nb}`,
  `glimmer_trellis_bench --fused`).

**Verify GEMV** (track 1, `trellis_body` in `oxide-kernels/src/glimmer.rs`): a warp loads a k span's activations once and keeps them in registers
for all `RM` m-tiles (they were reloaded per tile and served by L1). The 16-row `down` kernels (`KF`) also load them one k ahead and run every 4
activation words through all tiles before the next 4. Same arithmetic and order per row: `glimmer_trellis_bench --bits` prints hashes of the
output bits for 30 cases (3 formats, `gate_up` / `down`, nr 1, 4, 8, 9, 16), equal to the build before.

**Checked after the merge** (logs `~/.cache/grout-glimmer/trellis/int/m1`): `tests/glimmer_trellis_fp8.rs` 6/6, the packed-file lib tests
(`pack_file_roundtrip`, `splice_roundtrip`), `glimmer_trellis_bench` verify (12/12) and `--bits` (30/30 equal), the six backend tests with R6, R7_hm
and `mlp_mix_8.28g`, `real_no_compilation_after_warmup` with R6, R7_hm and the mixed file, draft acceptance on the fixed texts (equal to the
pre-merge builds), a real server with R7_hm. KL / loss vs BF16 (`--arith w4a4x2`, default KV, 33,423 tokens), every value equal to the pre-merge runs:

| | chunk 128, fused | chunk 128, staged | chunk 128, f16 MLPs | default chunk |
|---|---:|---:|---:|---:|
| R6 (`mlp_l16_r6`) | 0.09500 / 1.2641 | 0.09500 / 1.2641 | 0.08857 / 1.2633 | |
| R7, importance (`mlp_l16_r7_hm`) | 0.06443 / 1.2625 | 0.06443 / 1.2625 | 0.05961 / 1.2637 | |
| mixed (`mlp_mix_8.28g`) | 0.08345 / 1.2576 | | | 0.08345 / 1.2576 |

**Speed after the merge** (2026-12-21, RTX 5090, `glimmer_bench`, ABBA in mirrored order, one process per run, median over processes; "before" is the
build before 0a (`uproluwu`); NVFP4 is the same build without trellis files). Prefill: whole block at depth 0, chunk 8192, `--policy w4a4x2`,
6 processes per arm (R6) or 4 (R7). Decode: `-p 512 -n 128 --blocks 1,4,8,16`, 4 processes. DFlash: `dflash_text_is_plain_text`, 12 prompts x
256 tokens, adaptive, harmonic mean, 2 processes. Logs `~/.cache/grout-glimmer/trellis/int/abba`.

| Prefill block, ms | NVFP4 | R6 before | R6 now | R7_hm before | R7_hm now |
|---|---:|---:|---:|---:|---:|
| 17 tokens | 20.8 | 37.6 | 20.9 | 38.5 | 21.8 |
| 48 | 20.9 | 37.4 | 21.6 | 38.2 | 22.5 |
| 128 | 27.1 | 42.3 | 29.1 | 43.2 | 29.2 |
| 256 | 39.0 | 57.3 | 48.8 | 57.9 | 50.4 |
| 512 | 67.0 | 85.4 | 74.8 | 85.7 | 76.1 |
| 2048 | 240.9 | 259.0 | 248.5 | 258.8 | 249.8 |

| Decode | NVFP4 | R6 before | R6 now | R7_hm before | R7_hm now |
|---|---:|---:|---:|---:|---:|
| Block of 1 / 4 rows, ms | 10.54 / 10.88 | 8.80 / 9.11 | 8.77 / 9.08 | 9.52 / 9.83 | 9.48 / 9.79 |
| Block of 8 / 16 rows, ms | 11.10 / 13.01 | 9.33 / 11.37 | 9.27 / 10.77 | 10.02 / 11.76 | 9.97 / 11.31 |
| Plain decode tg128, tok/s | 95.0 | 113.7 | 114.1 | 105.0 | 105.5 |
| DFlash greedy / sampled, tok/s | 280.2 / 240.1 | 284.8 / 264.6 | 288.1 / 267.9 | 305.6 / 261.0 | 308.5 / 263.5 |

Short prefill is now within 0.1-1.6 ms of NVFP4 up to 48 tokens and 2 ms at 128; from 256 tokens the trellis MLPs stage and cost 8-12 ms more than
NVFP4. The 16-row verify block is 4-5% faster than before (track 1), which gives DFlash about +1%. The texts differ between NVFP4 and trellis
runs, so DFlash speeds compare builds of one format, not formats (§5b, fixed-text acceptance).

## 5f. MLP formats at long context (2026-12-21/22, plan `plans/todo/PLAN_GLIMMER_TRELLIS_COMPARISON.md`)

Base: the merged stack `vunswwmp` (sibling drafts on by default, FP8 step attention off). References: BF16 logits of three 131,072-token sets
(`scripts/glimmer_kld_reference.py long`, `muse_glimmer_ref/kld_long`): `code` (Rust, starts as the set `long`), `tools` (a synthetic coding
session over public crate sources) and `prose` (wikitext, starts as `prose`). At 12,288 tokens the reference path matches the stock-path
reference `long` (KL 6e-10 mean, same top-1 on every row). Engine: server defaults (`nvfp4,own,fp8` KV, chunk 8192; prefill `--arith w4a4x2`,
decode `--arith fast --block 16`). Intervals: 95%, resampled stretches, paired (`scripts/glimmer_kld_depth.py`, whose bands were fixed
before measuring). Logs, rows and analyses: `~/.cache/grout-glimmer/agentic/trellis_depth`.

**Read the pooled numbers with care.** `tools` carries almost all of the pooled KL (NVFP4: 0.91 against 0.011 for `code` and 0.028 for
`prose`; median row 0.05, p99 7.5) and all of the trellis files' loss advantage. Its read_file results are numbered listings, on which the
NVFP4 checkpoint is at times certain and wrong (BF16 loss 0.01, NVFP4 15 nats). One synthetic session is weak evidence about real ones.

### Prefill KL, ratio to NVFP4 MLPs (three sets pooled, 900 rows per band)

| depth | NVFP4 KL | R7_hm | mix_8.28g | R6 | mix_7.38g | R5 |
|---|---:|---|---|---|---|---|
| 8K | 0.202 | 1.000 (0.85-1.18) | 1.117 (1.01-1.23) | 1.114 (0.98-1.35) | 1.334 (1.19-1.59) | 1.367 (1.16-1.76) |
| 32K | 0.233 | 0.993 (0.83-1.16) | 1.108 (0.97-1.30) | 1.168 (1.01-1.39) | 1.131 (0.97-1.33) | 1.222 (1.06-1.45) |
| 64K | 0.406 | 0.846 (0.68-1.00) | 0.998 (0.83-1.20) | 0.943 (0.84-1.06) | 1.038 (0.87-1.25) | 1.117 (0.94-1.36) |
| 96K | 0.325 | 0.987 (0.90-1.08) | 1.082 (0.96-1.27) | 1.093 (0.91-1.29) | 1.043 (0.83-1.27) | 1.169 (1.00-1.36) |
| 128K | 0.208 | 0.815 (0.71-0.92) | 0.881 (0.73-1.13) | 0.910 (0.78-1.11) | 0.934 (0.74-1.24) | 1.196 (1.03-1.41) |
| all | 0.275 | 0.922 (0.86-0.99) | 1.037 (0.96-1.12) | 1.037 (0.97-1.12) | 1.083 (0.99-1.19) | 1.196 (1.11-1.30) |

By set, all depths:

| set (NVFP4 KL) | R7_hm | mix_8.28g | R6 | mix_7.38g | R5 |
|---|---:|---:|---:|---:|---:|
| code (0.011) | 1.27 (1.11-1.47) | 1.35 | 1.72 | 2.02 | 2.83 |
| tools (0.78) | 0.90 (0.84-0.98) | 1.02 | 1.00 | 1.03 | 1.11 |
| prose (0.028) | 1.28 (1.07-1.57) | 1.43 | 1.87 | 2.07 | 2.89 |

The ratios on `code` and `prose` do not grow steadily with depth (R7_hm `code`: 1.36, 1.50, 1.01, 1.06, 1.59 from 8K to 128K), and their
absolute KL stays small (0.01-0.05).

### Prefill loss minus NVFP4's, nats/token (every token of 4K-16K, 16K-48K, 48K-80K, 80K-112K, 112K-end)

| depth | R7_hm | mix_8.28g | R6 |
|---|---:|---:|---:|
| 8K | -0.032 | -0.013 | -0.081 |
| 32K | -0.029 | -0.026 | -0.049 |
| 64K | -0.063 | -0.057 | -0.066 |
| 96K | -0.080 | -0.086 | -0.086 |
| 128K | -0.083 | -0.099 | -0.087 |

All five files are better than NVFP4 on pooled loss at every depth (R5 -0.070 to -0.111). That is `tools`: R7_hm by set over all depths is
`code` +0.0046 (+0.0034 to +0.0059), `prose` +0.0027, `tools` -0.182. R7_hm on `code` is over the 0.005 limit at 8K (+0.0109) and 32K
(+0.0062).

### Decode KL, ratio to NVFP4 MLPs (1,024 tokens from each start, three sets pooled)

| from | NVFP4 KL | R7_hm | mix_8.28g | R6 | R7_hm loss - NVFP4 |
|---|---:|---|---|---|---|
| 32K | 0.310 | 0.976 (0.89-1.08) | 1.019 (0.85-1.18) | 1.011 (0.87-1.13) | -0.019 (-0.052 +0.011) |
| 64K | 0.412 | 0.907 (0.87-0.98) | 1.049 (0.96-1.15) | 0.966 (0.88-1.07) | -0.092 (-0.138 -0.055) |
| 120K | 0.402 | 0.754 (0.67-0.83) | 0.730 (0.65-0.79) | 0.879 (0.77-0.97) | -0.197 (-0.235 -0.158) |

R7_hm on `code` in decode: 1.03, 1.09, 1.06; on `prose`: 1.05, 1.21 (1.06-1.39), 1.09.

### The same with f16 global KV

Prefill, pooled, at 8K / 32K / 64K / 96K / 128K: R7_hm 1.07 / 0.93 / 0.76 / 0.84 / 0.79, mix_8.28g 1.18 / 0.97 / 0.97 / 0.96 / 0.90, R6
1.14 / 1.02 / 0.82 / 0.99 / 0.99 (only R6 at 8K has its interval, 1.04-1.31, above 1.00, and it includes 1.05). Decode from 120K: R7_hm 0.73
(0.63-0.82), mix_8.28g 0.79, R6 0.89. So NVFP4 KV hides no disadvantage of the trellis files.

### Needles

`glimmer_needle --trellis-mlp`, five facts, document of 32,992 / 131,296 / 300,224 tokens (public wikitext and Rust), global KV
`nvfp4,own,fp8`, chunk 8192: NVFP4 and all five trellis files find 5 of 5 at every length.

### Image gate (`multimodal_end_to_end`, `GLIMMER_TRELLIS`)

It fails with every MLP format, NVFP4 included (NVFP4 KV, limit 1e-3). Mean KL over its 12 cases, against the oracle:

| arithmetic | KV | NVFP4 MLPs | R7_hm MLPs |
|---|---|---:|---:|
| reference | f16 | 1.1e-4 (2 top-1 flips) | 1.14e-2 (15) |
| reference | nvfp4,own | 1.7e-3 (6) | 1.36e-2 (15) |
| w4a4x2 | f16 | 1.3e-4 (1) | 1.17e-2 (15) |
| w4a4x2 | nvfp4,own,fp8 | 1.8e-3 (4) | 1.43e-2 (15) |

**This does not rate R7_hm.** The oracle is the torch forward with the checkpoint's NVFP4 weights, so R7_hm's column is its distance from
NVFP4, not an error; there is no BF16 image reference. It does show that R7_hm moves image prompts about as far from NVFP4 as two
quantizations of the MLPs differ on text, with no sign of breakage.

### Draft acceptance on fixed texts at 64K and 100K

`dflash_fixed_texts` with `GLIMMER_FIXED_PREFIX` (64,000 or 100,000 tokens of public Rust ahead of each of the 24 questions), NVFP4, R7_hm,
mix_8.28g and R6 writing the texts (192 per depth), every format drafting and verifying a full block every 8 tokens of all of them (about 8,180
contexts per depth; no siblings in this test). Tokens per round against NVFP4, 95% from resampling prompts:

| context | NVFP4 tok/round | R7_hm | mix_8.28g | R6 | mix_7.38g | R5 |
|---|---:|---|---|---|---|---|
| 64K | 4.73 | 0.992 (0.984-1.001) | 0.993 (0.982-1.004) | 0.992 (0.979-1.005) | 0.985 (0.972-0.998) | 0.977 (0.966-0.988) |
| 100K | 4.78 | 0.997 (0.985-1.009) | 0.994 (0.983-1.006) | 1.001 (0.989-1.013) | 0.995 (0.981-1.006) | 0.982 (0.968-0.996) |

So the drafter fits R7_hm, mix_8.28g and R6 as well as NVFP4 at depth; R5 loses about 2%. (`an.py` in the logs' `fixed/`.)

### Speed at depth

`glimmer_bench`, chunk 8192, `--policy w4a4x2`, `nvfp4,own,fp8`, one process per run, ABBA over the six formats (mean of the two runs;
the pairs differ by at most 0.6%, except NVFP4's prefill at 1K and 64K, 2.9% and 1.3%). Block times in ms (rows with attention and logits):

| rows @ depth | NVFP4 | R7_hm | mix_8.28g | R6 | mix_7.38g | R5 |
|---|---:|---:|---:|---:|---:|---:|
| 1 @ 1K / 64K / 128K | 10.79 / 11.19 / 11.55 | 9.60 / 9.98 / 10.34 | 9.19 / 9.59 / 9.94 | 8.90 / 9.31 / 9.66 | 8.72 / 9.13 / 9.48 | 8.42 / 8.83 / 9.19 |
| 8 @ 1K / 64K / 128K | 11.35 / 12.72 / 13.89 | 10.06 / 11.43 / 12.60 | 9.71 / 11.06 / 12.27 | 9.39 / 10.75 / 11.97 | 9.24 / 10.63 / 11.87 | 9.00 / 10.43 / 11.67 |
| 16 @ 1K / 64K / 128K | 13.07 / 15.40 / 17.47 | 11.48 / 13.96 / 16.03 | 11.21 / 13.66 / 15.72 | 10.96 / 13.43 / 15.48 | 10.86 / 13.31 / 15.37 | 10.75 / 13.21 / 15.27 |
| prefill 8192 @ 1K / 64K / 128K, tok/s | 8110 / 6274 / 5045 | 7816 / 6117 / 4971 | 7816 / 6125 / 4977 | 7824 / 6110 / 4975 | 7822 / 6118 / 4980 | 7820 / 6119 / 4984 |
| prefill 300,000, tok/s | 4865 | 4800 | 4805 | 4808 | 4811 | 4810 |

R7_hm's blocks are 11-12% faster than NVFP4's at 1 row and 9-10% at 8 and 16 rows at 128K (13-14% at 1K with 16 rows): the gap narrows with
depth, as expected. Its prefill is 1.3-3.6% slower (FP8 trellis GEMMs against two-term FP4).

### Verdict against the plan's rules (fixed before measuring)

The plan does not say how to combine the three sets. Both readings:

- **Pooled over the three sets** (as the earlier gates did): R7_hm meets the KL limit at every prefill and decode depth (ratios 0.75-1.00)
  and its loss is lower than NVFP4's everywhere. mix_8.28g and R6 meet it too, partly through wide intervals (R6 at 32K: 1.17, 1.01-1.39).
  mix_7.38g and R5 miss at 8K.
- **On `code` and `prose` only** (without the synthetic tool session): **R7_hm misses** the KL limit in prefill at 96K (1.37, 1.08-1.71) and
  128K (1.90, 1.33-2.83), and the loss limit in prefill at 8K (+0.0054) and in decode at 32K (+0.013, interval -0.003 to +0.030). At 8K and
  32K prefill and at 32K-120K decode its KL ratio is 0.98-1.20, each interval reaching 1.05 or below. mix_8.28g (1.22-1.88 in prefill) and
  R6 (1.59-1.99) miss clearly. The absolute KL stays small (NVFP4 about 0.02 on these two sets).

Needles and draft acceptance show no loss at depth; the image gate fails for NVFP4 too and cannot rate R7_hm; **agent tasks (step 4) were
not run**. The default is unchanged (R7_hm, `run_glimmer.sh`). Whether the `code` / `prose` misses matter is open: agent tasks or a tool set
from real-looking sessions would tell more than further KL on these texts.

## 6. Saved Artifacts & Handoff Guide for Next Agent

### Workspace & rules
- **Workspace:** merged into `/home/jason/src/grout` (2026-12-21, `rtpotykk`); the agent workspaces are gone. The text below the file list is the
  original handoff and names old paths.
- **GPU lock:** Run all GPU binaries under `scripts/gpu-run` (exclusive `/tmp/gpu.lock`) and hold `systemd-inhibit --what=sleep` for multi-minute quantization runs.
- **Files on disk** in `../hf_models/muse_glimmer_trellis`, all importance-weighted (§5e table "Options"): `mlp_l16_r7_hm.trellis`,
  `mlp_mix_8.28g_hm.trellis`, `mlp_l16_r6_hm.trellis`, `mlp_mix_7.38g_hm.trellis`, `mlp_l14_r5_hm.trellis`. The unweighted files (strictly worse at
  the same size) and the `GRTREL01` originals were deleted; `--quantize-all` (with or without `--importance`) and `--splice` make them again.
  The attention/head trellis experiment (track 5, `GRTREL04`, `--trellis-proj`) was not merged and its files were deleted: `attn.qkvg` and
  `lm_head` at R7 passed the prefill KL gates, but decode-mode KL rose 13% for 0.37 GiB and +2.7% decode; `attn.o` failed at R7 and R6
  (the most sensitive projection, not the least). Change `ukposons` (abandoned) has the code.
- **Key files modified/added in `lonwtywz`:**
  - `src/glimmer/trellis.rs` — cuTile Viterbi quantizer, `3inst` codebook, RHT, `trellis_3inst_to_f16` staged dequant, `TrellisMlpWeights`, `PackedTrellisWeight` (`pack_block_3inst`, `project`).
  - `oxide-kernels/src/glimmer.rs` — `trellis_body` + `glm_t3_l{14_r5,12_r6,16_r7}_{plain,swiglu}_*` PTX kernels (compiled automatically by `build.rs` via `cargo oxide build`).
  - `src/glimmer/simt_gemv.rs` — `launch_trellis_raw`.
  - `src/glimmer/engine.rs` — `mlp_staged` (prefill) and `mlp_step` (decode, verify); `weights.rs` — `MlpWeight`.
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
  --trellis-mlp ../hf_models/muse_glimmer_trellis/mlp_l16_r7_hm.trellis
```

### Concrete Next Steps (in priority order)
1. **DONE, see §5b.** Wire `PackedTrellisWeight` into `Engine`'s `Fast` decode/verify path (`src/glimmer/engine.rs`):
   - Add `PackedTrellisMlpLayer { gate_up: PackedTrellisWeight, down: PackedTrellisWeight }` and `PackedTrellisMlpWeights::load(path, stream)` in `src/glimmer/trellis.rs` (streaming `GRTREL01` from disk and packing each matrix on host with `PackedTrellisWeight::from_host_unpacked` before H2D so device VRAM stays at `6.64 / 7.84 / 9.05 GiB`).
   - Add `Engine::set_packed_trellis_mlp(&mut self, ...)` (and optionally drop or skip loading NVFP4 MLP `gate_up`/`down` weights so total VRAM actually shrinks by `1.8–4.2 GiB`).
   - In `Engine::step_fast` (where `simt_gemv::project` is called for `l.gate_up` with `Out::SwiGlu` and `l.down` with `Out::Plain`, `nr <= 16`, `pdl = true`), dispatch to `tm.layers[i].gate_up.project(&ctx, &a.x, t, Out::SwiGlu(&a.swiglu), pdl)` and `tm.layers[i].down.project(&ctx, &a.swiglu, t, Out::Plain(&a.y), pdl)`.
   - Preload the `glm_t3_*` kernels before CUDA graph capture (mirroring `simt_gemv::preload()`).
   - Verify end-to-end 52-layer KLD in `--mode decode --arith fast` matches `--arith reference` within f16 MMA tolerance, and measure full-model decode tok/s + DFlash verify tok/s + peak VRAM for `R = 5, 6, 7` vs NVFP4.
2. **DONE (§4; `mlp_l16_r6.trellis`, 53 min), speed in §5b.** `L=16, R=6` (`3.0` bpw) checkpoint:
   - Currently the 3.0 bpw checkpoint is `L=12, R=6` (NLL `1.2764`, SNR `17.0 dB`). Layer-0 sweep showed `L=16, R=6` gains `+0.66 dB` SNR (`17.66 dB`) at the exact same `3.250` packed bpw and identical decode kernel speed (`+14%` faster than NVFP4). Note: `L=16, R=6` has `L - R = 10` bits (`394` bits total, still fits in `13` `u32`s with `f16` scale in top 16 bits!).
3. **Kernel speedup DONE (§5); attention not started.**
   - (done another way) Check if 16-byte `v4` loads (`48 B` for `R=5`, `64 B` for `R=7`) push effective BW from `1230–1340 GB/s` up to NVFP4's `1570 GB/s` (especially for `nr=16` verify on `mlp.down`).
   - Test trellis on `attn.q`, `attn.gate`, and `attn.o` (keeping tiny `k`/`v` in NVFP4) for another ~15% parameter coverage.
