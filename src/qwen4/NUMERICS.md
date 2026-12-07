# Qwen4-35B-A3B numerics: where the KL floor comes from

Question (P2 integration): grout's KL vs the emulated fp32 reference (1.2e-2 grouped / 7.3e-3 GEMV at 4K
wikitext) sits at grout's own chunk-2048-vs-512 floor (7.9e-3), with X diverging ×~1.2 per layer. Is that
amplification intrinsic to the model or added by grout? Measured 2026-12-05, RTX 5090.

**Verdict: intrinsic.** The amplifier is the discrete MoE top-8 routing (a near-tied router; see the ranges
below) plus sequence mixing, which spreads each flipped token's error to every later token. The fp32 reference
shows the same amplification from a 1e-4 or 1e-5 perturbation, or from f16 block inputs alone. With routing
forced to the same experts, nothing amplifies, in the reference or in grout. Grout's own kernels are close to
exact: with the reference's routing forced, the GEMV path scores KL 1.7e-6 against the reference. The one
smooth cost grout adds is the grouped path's FP4 activations (KL 2.6e-4 with routing forced).

**Update 2026-12-06 (Phase P, §4):** the default prefill MoE is now **W4A16** (f16 activations, exact NVFP4
weight decode), which removes that cost: forced KL 1.68e-6 (GEMV level), free-running 7.05e-3 at 4K wikitext,
inside the 1.1e-2 gate. The two-term FP4 W4A4 path is opt-in (`GROUT_QWEN4_MOE_W4A4=1`).

## Method

- **Reference sensitivity:** `scripts/qwen4_sensitivity.py` imports F's `qwen4_reference.py` (from
  `../grout-q4-ref/scripts`, unchanged) and runs it on the GPU in fp32. TF32 is off. The MoE combine is
  deterministic (a per-slot buffer summed in slot order), and QSA uses `qsa_chunked`'s math with an
  option to force top-k groups. Each layer loads once, and several *variants* of the residual stream go
  through it in lockstep. Each variant is compared with its comparison run: per-token rel-L2 of X after
  each half, MoE top-8 set differences, QSA selection differences, then full-vocab KL and top-1 at the
  end. `base2` (base run again) is bit-identical: KL 0, X diff 0. The GPU base vs F's CPU reference
  (`kld/qwen4_wt2_4k_emu_k256`) gives KL 7.6e-7 at 2K. At 4K it gives 2.0e-4 (median 7.7e-7, top-1
  99.73%): two fp32 implementations already differ by 2e-4 there.
  ```
  gpu-run -m "qwen4 numerics" -M 10 -- uv run scripts/qwen4_sensitivity.py --tokens 2048 \
      --out ../hf_models/qwen4_ref/numerics/sens_wt2_2k.json [--variants ...] [--save-trace F] [--score-against REF]
  ```
- **Grout attribution:** `examples/qwen4_numerics.rs` runs two teacher-forced prefills of the same tokens,
  A at `--chunk-a` (2048) and B at `--chunk-b` (512). It compares X after every half at positions 0, 8,
  16, … with each other and with the reference trace (`--save-trace`: the reference's top-8 ids per layer
  and X per half). It counts routing flips and can force routing through the new `Probe::router` hook
  (`Qwen4Engine::feed_all_logits_probe`, `moe::moe_block_hooked`). When forcing, a row whose own top-8
  set differs from the target gets every other routed logit set to -1e30. The target ids are then
  picked, and their weights still come from the row's own logits. The reference's `*_fr` variants force
  the same way.
- Corpus: wikitext-2 test from offset 0, 2048 tokens (≤ 2051, so QSA is dense and selects every group)
  and 4096 tokens. Logs and JSON are in `../hf_models/qwen4_ref/numerics/` (`sens_wt2_{2k,2k_b,4k}.*`,
  `grout_*.log`).

## 1. The fp32 reference amplifies on its own

Each variant vs base at 2K. "pert" = Gaussian noise of that relative size per token on X after layer 0
(p4L20 / p4L39: after layer 20 / 39). "fr" = MoE ids forced to base's. "flips" = (row, layer) pairs whose
top-8 set differs from base, summed over 40 layers (2048 rows per layer).

| variant | flips | X L39 median rel | KL mean | KL median | top-1 |
|---|---:|---:|---:|---:|---:|
| pert 1e-6 | 30 | 2.4e-4 | 4.9e-6 | 3.1e-8 | 100% |
| pert 1e-6, fr | 0 | 1.8e-6 | 3.2e-8 | 7e-11 | 100% |
| pert 1e-5 | 4,471 | 2.9e-2 | 1.9e-3 | 1.4e-4 | 98.3% |
| **pert 1e-4** | 8,960 | 5.2e-2 | **5.7e-3** | 5.6e-4 | 97.8% |
| **pert 1e-4, fr** | 0 | 1.1e-4 | **6.1e-8** | 8.6e-9 | 100% |
| pert 1e-3 | 15,140 | 7.7e-2 | 1.0e-2 | 1.9e-3 | 96.1% |
| pert 1e-2 | 23,996 | 9.9e-2 | 1.6e-2 | 3.4e-3 | 96.0% |
| pert 1e-4 after L20 | 264 | 1.2e-3 | 1.0e-4 | 2.6e-7 | 99.9% |
| pert 1e-4 after L39 | 0 | 1.0e-4 | 4.6e-8 | 8e-9 | 100% |
| **m16** (f16 block inputs, nothing else) | 8,983 | 5.2e-2 | **5.3e-3** | 5.8e-4 | 97.5% |
| m16, fr | 0 | 3.2e-4 | 2.2e-7 | 7e-8 | 99.95% |
| m16 + pert 1e-6, vs m16 (grout-vs-grout analogue) | 7,901 | 4.9e-2 | 3.9e-3 | 5.0e-4 | 98.0% |
| same, fr | 0 | 3.9e-4 | 2.9e-7 | 1e-7 | 99.9% |
| m16, router fed the f32 m | 8,919 | 5.2e-2 | 5.7e-3 | 6.1e-4 | 97.4% |
| bf16 block inputs | 14,700 | 7.3e-2 | 9.2e-3 | 1.5e-3 | 97.0% |

At 4K: pert 1e-4 6.5e-3, m16 5.5e-3, m16+1e-6 vs m16 5.3e-3, bf16 1.0e-2, every fr variant ≤ 2.6e-7.
Pert 1e-6 gives 1.2e-6. The QSA selections differ too (about 15K (row, layer) pairs for p4 / m16).

- Without flips the model is not chaotic. The per-layer growth with forced routing is 1.00-1.02 per half,
  and a 1e-4 kick stays at 1.1e-4.
- With flips, the KL saturates. 1e-6 → 5e-6, 1e-5 → 1.9e-3, 1e-4 → 5.7e-3, 1e-2 → 1.6e-2. Any engine
  whose activations carry ≥ ~1e-5 relative error everywhere lands at **KL ≈ 5e-3 (2K) / 5.5e-3 (4K)**,
  which is f16 block inputs alone. The early layers matter: the same kick after layer 20 costs 1e-4.
- f16 rounding is itself an amplifier. A 1e-6 difference with fp32 m gives KL 5e-6; with f16 m it gives
  3.9e-3, because rounding turns sub-ulp differences into whole-ulp ones. This is the "f16 m + routing
  flips" mechanism the integrator suspected, and it lives in the model's format, not in grout's kernels.
- The cause is a near-tied router. The median logit gap between the 8th and 9th expert is 0.02-0.034, and
  2-3% of tokens per layer have a gap < 1e-3 (18-30% have < 1e-2). In the free runs the per-token median
  X grows in the attention half (gain ~1.25 per half for m16+1e-6, vs 1.04 for the MoE half). The flips
  hit a few tokens hard, and GDN / QSA carry their error to every later token.

## 2. Attribution inside grout (2K, chunk 2048 = A vs 512 = B)

| configuration | flips A vs ref | flips B vs A | X L39 median, B vs A | X L39, A vs ref | KL(ref ‖ A) | KL(A ‖ B) |
|---|---:|---:|---:|---:|---:|---:|
| GEMV MoE, free | 11,428 | 11,396 | 6.1e-2 | 6.4e-2 | 6.5e-3 (top-1 97.3%) | 8.5e-3 |
| GEMV, B forced to A's routing | | 299 forced | **8.3e-4** | | | **1.2e-6** |
| GEMV, A forced to ref, B to A | 278 forced | 292 forced | 8.2e-4 | **7.9e-4** | **1.7e-6 (top-1 99.95%)** | 1.1e-6 |
| grouped FP4 (default), free | 17,043 | 17,225 | 8.5e-2 | 8.3e-2 | 1.23e-2 (96.9%) | 1.09e-2 |
| grouped, B forced to A | | 4,228 forced | 1.4e-2 | | | 4.6e-4 |
| grouped, A forced to ref, B to A | 3,282 forced | 4,140 forced | 1.4e-2 | 1.1e-2 | **2.6e-4 (99.3%)** | 4.4e-4 |

(GEMV = `GROUT_QWEN4_MOE_GROUPED_MIN=100000`.)

- **(a) Routing flips: all of it.** Forcing B onto A's routing removes the whole grout-vs-grout floor
  (8.5e-3 → 1.2e-6) and the ×1.2 per layer growth (per-half gains 1.15 attn / 1.10 MoE free → 1.04 /
  1.08 forced; the X diff stops at 8e-4). Forced to the reference's routing, the GEMV engine is at
  KL 1.7e-6 from the fp32 reference. QSA selection is not a factor at 2K (dense). At 4K the reference shows
  QSA selection differences that move with the MoE flips; grout does not force them yet.
- **(b) Activation precision.** f16 `m` is the dominant reason the tiny chunking differences turn into
  flips. But the reference shows that fixing it would not lower KL vs the reference. Grout's remaining
  error per layer (Q8_0 dequant rounded to f16 for t > 16 GEMMs, f16 intermediates: X vs ref 2-3e-4 at
  L0 with forced routing) is above the 1e-5 level where the saturation starts. A router fed the f32 m
  gains nothing (5.7e-3 vs 5.3e-3), because the upstream X already differs. So no f32/bf16 `m` hack was
  built in grout: the reference variants answer the question more cleanly.
- **(c) GDN / scan accumulation order.** Not an amplifier. With routing forced, B (four GDN chunks, other
  cuBLAS shapes) stays at ≤ 8e-4 from A after 40 layers.
- **(d) Dynamic range.** Fine for f16 (reference, 2K): max |m| 95 (layer 0 attention input; MoE inputs
  ≤ 10.5), max |y| 32, max |X| 85. f16 subnormals are ≤ 0.27% of `m` values (layer 0), and the f16
  rounding error of `m` is a flat 2.1e-4 per token on every layer. Stream RMS ranges from 0.01 (stream 0,
  early layers) to 3.3 (stream 1, L39); X stays f32 and hc_norm normalizes per stream. There is no
  overflow and no underflow problem.
- **Grouped FP4 activations: the one grout-added cost.** With routing forced, they add a smooth error
  (L0 MoE half 2.0e-3 vs 2.1e-4 for GEMV; L39 1.1e-2) worth KL 2.6e-4. FP4 rounding is also a coarse
  rounding amplifier: grout-vs-grout with forced routing is 4.6e-4, against 1.2e-6 for GEMV. Free-running,
  this puts grouped at 1.23e-2, ~2.2× the reference's own m16 floor (GEMV: 1.2-1.3×).

## 3. Recommendation: re-base the gates (the floor is intrinsic)

Free-running KL vs the emulated reference cannot go much below ~5e-3 at 2-4K for any engine with f16-level
activations: the fp32 reference with f16 block inputs and nothing else is there. Even a single 1e-5 kick at
layer 0 gives 1.9e-3. PLAN's G3 (5e-3 layerwise) and G4a (1e-3 KL, top-1 98.5%, prefill-vs-decode 2e-4)
measure routing chaos, not kernel correctness. Proposed:

- **Correctness gates with forced routing** (`qwen4_numerics --trace … --force-a ref`, 2K, dense QSA):
  - G3': X median rel-L2 vs ref ≤ 2e-3 at every layer, no half with a gain > 1.5. Measured: GEMV
    7.9e-4; grouped 1.1e-2, so grouped needs its own bound of ≤ 2e-2.
  - G4a': KL(ref ‖ grout) ≤ 1e-5 on the GEMV path (measured 1.7e-6), ≤ 5e-4 on the grouped path (2.6e-4);
    top-1 ≥ 99.9% / 99%.
  - Chunking and prefill-vs-decode: KL(A ‖ B) with B forced to A ≤ 1e-5 for GEMV (1.2e-6), ≤ 1e-3 for
    grouped (4.6e-4).
- **Free-running gates** (`qwen4_kld`, what users see): KL(ref ‖ grout) ≤ 2× the reference's m16 floor
  (≤ 1.1e-2 at 4K, ≤ 1.05e-2 at 2K) and top-1 ≥ 96.5%. Today GEMV passes (7.3e-3 at 4K) and grouped is
  just over (1.22e-2 at 4K, 1.23e-2 at 2K). Report KL(grout c2048 ‖ c512) next to it as the noise floor.
  At 16K (G4b), take the floor from `qwen4_sensitivity.py --variants base,m16` at that length;
  `qsa_chunked` handles T > 4096 but has not been run here.
- **Optional precision change:** only the grouped path's FP4 activations are worth it, and only to bring
  grouped from ~2.2× to ~1.3× the floor. The option is FP8 (e4m3) activations × FP4 weights (sm_120's mixed
  `mxf8f6f4` MMA), for ~2x the activation bytes. Not measured. f32/bf16 `m` everywhere would not help
  (bf16 is worse: 9.2e-3), and keeping `m` f32 only saves the f16 ulp-flip amplification
  between two grout runs, not the distance to the reference.

## 4. Prefill MoE default: W4A16 (2026-12-06, Phase P, user decision)

PLAN_NEXT §P.2's FP8-activation × FP4-weight variant cannot be built on sm_120: the mixed `mxf8f6f4` MMA
takes ue8m0 scales per 32 elements, while NVFP4 weights carry e4m3 scales per 16, so the weight scales cannot
go into the MMA. The variant built instead is **W4A16** (`moe::experts_w4a16`): NVFP4 weight tiles decoded to
f16 in-tile (E2M1 × e4m3 is exact in f16; the per-expert f32 scale after the MMA), the f16 rows of `m`
gathered per padded row, f16 tensor cores with f32 accumulation, f32 expert rows into `combine`. The
activations are the same f16 values the GEMV path reads, so the only difference from GEMV is accumulation
order (`tests/qwen4_moe.rs w4a16_path_matches_gemv`: rel-L2 4-7e-5 vs GEMV at 32-2048 rows).

Gates (chunk 2048; QSA token-blocked attention and the HC fusion on; c512 = chunk-512 noise control):

| gate | W4A16 (default) | W4A4 (opt-in) | bound |
|---|---|---|---|
| G3' forced, X median vs ref L39 | 7.8e-4 | 1.08e-2 | GEMV ≤ 2e-3 / grouped ≤ 2e-2 |
| G4a' forced KL(ref ‖ A), top-1 | **1.68e-6**, 99.95% | 2.82e-4, 99.07% | GEMV ≤ 1e-5 / grouped ≤ 5e-4 |
| G4a' forced chunking KL(A ‖ B) | 1.08e-6 | 4.78e-4 | GEMV ≤ 1e-5 / grouped ≤ 1e-3 |
| G4a free, wt2 4K | **7.05e-3**, 96.75% (c512 6.48e-3) | 1.152e-2, 96.00% | ≤ 1.1e-2, ≥ 96.5% |
| G4a free, code 4K | 5.87e-3, 97.17% | 9.10e-3, 95.73% | |
| G4b free, wt2 16K | 7.92e-3, 96.75% | 1.187e-2, 95.97% | |
| G4b free, code 16K | 4.34e-3, 98.30% (c512 4.64e-3) | 6.87e-3, 97.60% | |

W4A16 meets the GEMV-path bounds everywhere and the free-running 4K gate (the grouped W4A4 path was 2.2× the
reference's m16 floor; W4A16 is ~1.3×, like GEMV). Cost: the MoE takes ~2× W4A4's time, pp2048 ~12.4K vs
~15.5K t/s (Phase P bench, RTX 5090; TODO.md "P").
