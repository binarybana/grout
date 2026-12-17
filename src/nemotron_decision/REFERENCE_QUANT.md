# Nemotron-Decision NVFP4 checkpoint: frozen quantization contract (P0, agent Q)

Status: frozen for P1 (2026-12-16). Owner of this file: P0 quant oracle (agent Q). Semantics of the model itself
(YaRN, q-scale, masks, readout, answers) live in `REFERENCE.md`.

Sources:
- ModelOpt 0.48.0 (the checkpoint's `producer`), wheel `nvidia_modelopt-0.48.0-py3-none-any.whl`
  sha256 `bfcfd425eab15e05eccf065b58d11cc33f9c27b4859a6efb78aba74bfb9f225c`:
  - weight dequant `torch/quantization/qtensor/nvfp4_tensor.py` (`NVFP4QTensor.dequantize`, `_unpack_tensor`);
  - NVFP4 activation fake quant (the QAT/QAD training forward) `torch/kernels/quantization/gemm/fp4_kernel_hopper.py`
    (`fp4_fake_quant_kernel`) + `common/nvfp4_quant.py` (`fp8_quantize_scale`, `nvfp4_scalar_quant`,
    `fp4_round_magnitude`), selected by `tensor_quant._dynamic_block_quantize_impl`;
  - FP8 activation fake quant `torch/quantization/tensor_quant.py` (`_fp8_eager` / CUDA `fake_e4m3fy`).
- vLLM main (2026-12-16): `csrc/quantization/fp4/nvfp4_utils.cuh` (`cvt_warp_fp16_to_fp4`),
  `csrc/quantization/w8a8/fp8/common.cuh`, `vllm/model_executor/layers/quantization/modelopt.py`.
- Measurements: `scripts/nemotron_decision_quant_inventory.py`, `scripts/nemotron_decision_quant_oracle.py`
  (numerics in `scripts/nemotron_decision_quant.py`), `scripts/nemotron_decision_vllm_check.py`.

## 1. Inventory (`testdata/nemotron_decision/quant_inventory.json`)

`config.json` `quantization_config`: `quant_method: modelopt`, `quant_algo: MIXED_PRECISION`, producer modelopt
0.48.0, `kv_cache_quant_algo: null`, `ignore: [lm_head, model.embed_tokens]`. Per-module format comes from
`quantized_layers[<module>].quant_algo` (`FP8` | `NVFP4`); `config_groups` agrees (group_0 FP8 W8A8 static,
99 targets; group_1 NVFP4 W4A4, group_size 16, static input scale, 139 targets). There is no `hf_quant_config.json`.

| format | count | tensors per module |
|---|---|---|
| NVFP4 | 139 | `weight` U8 `[N, K/2]`, `weight_scale` F8_E4M3 `[N, K/16]`, `weight_scale_2` F32 `[]`, `input_scale` F32 `[]` |
| FP8 | 99 | `weight` F8_E4M3 `[N, K]`, `weight_scale` F32 `[]`, `input_scale` F32 `[]` |
| BF16 | — | `model.embed_tokens.weight`, `lm_head.weight`, `model.norm.weight`, `input_layernorm`, `post_attention_layernorm` |

FP8 set = PLAN §1.2 exactly: attention (q, k, v, o) in layers 0–18, 22, 25; MLP (gate, up, down) in layers
0–3, 33. Every attention block and every MLP block is format-uniform (no layer mixes formats inside q/k/v/o or
gate/up/down). Shapes: q/o `[4096, 4096]`, k/v `[1024, 4096]`, gate/up `[14336, 4096]`, down `[4096, 14336]`.

Scale sharing (all 34 layers): `input_scale` is bit-identical across q/k/v and across gate/up; the weight global
scale (`weight_scale_2` for NVFP4, `weight_scale` for FP8) is also bit-identical across q/k/v and across gate/up
(ModelOpt export syncs fused groups). o and down have their own scales. Notable input scales: layer 3 down 3.893,
layer 18 down 0.2917, layer 32 down 0.6786, layer 33 down 21.0 (massive-activation inputs; FP8 range up to
~9400).

Legal fusions:
- dequant-f16: `q|k|v` and `gate|up` row fusion is legal in every layer (each part decoded independently; the
  decoded f16 rows are what they would be unfused).
- emulated: one activation quantization of the shared norm output may feed the fused `q|k|v` (resp. `gate|up`)
  GEMM in every layer of this checkpoint, because format, `input_scale` and block layout are identical.
  The loader must still check this per layer (compare formats and `input_scale` bits) and split the quantization
  when they differ (P1 unequal-scale test).
- native (P4): additionally the weight global scale is shared, so one scalar epilogue
  `input_scale * weight_scale_2` (or `input_scale * weight_scale`) per fused GEMM is legal in this checkpoint.

## 2. Weights

### 2.1 NVFP4 decode
- Packing: byte `j` of row `n` holds elements `2j` (low nibble, `b & 0xF`) and `2j+1` (high nibble, `b >> 4`).
- Code → value (e2m1): `[0, 0.5, 1, 1.5, 2, 3, 4, 6]` for codes 0–7; codes 8–15 are the negatives (8 = −0.0).
- Block: 16 consecutive elements along K (`k / 16` indexes `weight_scale[n, k/16]`). `weight_scale` is
  `float8_e4m3fn` (finite, no NaN encodings present: measured 0 NaN, 0 zero block scales; range 1.625–448).
- Global: `weight_scale_2` f32.
- **Frozen dequant-f16:** `w16 = f16_rne( f32( f32(e2m1[code] * e4m3_to_f32(scale)) * weight_scale_2 ) )`.
  `e2m1 * e4m3` is exact in f32, so this is one f32 rounding followed by one f16 rounding. ModelOpt's own order
  `code * f32(e4m3 * ws2)` differs in f32 for 447M of 4.5G elements but gives **bit-identical f16 for every element
  of this checkpoint** (measured, all 139 modules), so either order is conforming.
- f16 range: no NVFP4 weight is an f16 subnormal (min nonzero |w| 1.43e-4 > 2^-14) and none overflows; max relative
  f16 rounding error 4.2e-4 (= 2^-11 bound).

### 2.2 FP8 decode
- `w16 = f16_rne( f32(e4m3_to_f32(w) * weight_scale) )`, e4m3fn (no NaN codes present).
- Subnormal underflow (measured over all 99 FP8 modules): 7,596,614 of 1.65G nonzero weights (0.46%) become f16
  subnormals (|w| < 2^-14 = 6.1e-5; min nonzero |w| 6.7e-7), with up to 3.4% relative rounding error on those tiny
  values; **none underflows to zero**. Normal-range f16 error ≤ 4.2e-4. This loss is part of the frozen
  dequant-f16 contract (the oracle has it too). A loader that keeps codes exact (f16 e4m3 values, scale folded into
  the GEMM alpha) is more accurate but is *not* bit-compatible with the oracle; use it only with the tolerances of
  §5 and say so.

## 3. Activations (emulated mode)

All quantizers act on the f16 projection input `x16` (the engine's f16 activation: RMSNorm output, attention
output, SiLU·up output), element-wise in f32, and return f16. Real tests must hit these *exactly* (§5).

### 3.1 NVFP4 W4A4 activation (static global scale `s = input_scale`, f32)
Per row, per block of 16 along K:
1. `amax = max |x|` over the block (f32; exact).
2. `d = amax / f32(6.0 * s)` — `6.0 * s` rounded to f32 first, then an **IEEE round-to-nearest f32 division**.
3. `d = min(d, 448.0)`; `S = e4m3fn_rne(d)` (round-to-nearest-even; anything ≤ 2^-10 becomes 0; no lower clamp —
   unlike the weight export path, which clamps at 2^-9).
4. `scale = f32(S) * s` (one f32 rounding).
5. If `scale == 0` (zero or underflowed block): every output is +0.0 and every code is 0.
6. Else `a = |x| / scale` (IEEE f32 division) and `m = e2m1_rne(a)` with saturation:
   `a <= 0.25 → 0; < 0.75 → 0.5; <= 1.25 → 1; < 1.75 → 1.5; <= 2.5 → 2; < 3.5 → 3; <= 5 → 4; else 6`
   (ties to even mantissa; same as PTX `cvt.rn.satfinite.e2m1x2.f32`).
7. `code = idx(m) | (x < 0) << 3`; `xq = sign(x) * (m * scale)` in f32 (negative `x` that rounds to 0 gives
   −0.0), then `xq16 = f16_rne(xq)` feeds the f16 GEMM.

**Why exact division matters here:** `input_scale = calib_amax / 2688` with a BF16/f16 `calib_amax`, so
`amax / (6 s)` lands *exactly* on e4m3 rounding midpoints and `|x|/scale` on e2m1 midpoints far more often than
chance. On real layer-20 activations, a vLLM-style reciprocal-multiply form (exact reciprocals) disagrees with the
frozen division form on 0.19% of down_proj block scales and ~1.4e-4 of codes (`quant_detail/detail_summary.json`
`quantizer_form_diffs`). Implement steps 2 and 6 with true IEEE division (cuTile: the true-division op, not an
approximate reciprocal; see memory `inkling-int8-kv-default.md`, "true_div"), and compute `6.0 * s` and
`f32(S) * s` as single f32 products in that order.

Saturation: blocks with `amax > 6 * 448 * s` keep scale 448 and their largest elements clip to `±6 * scale`.
Measured on the test set: a few dozen to ~100 saturated blocks per read out of ~7M–55M (§6 `quant_stats`), i.e.
static scales almost never clip; no dynamic-scale fallback is needed (PLAN §2d).

### 3.2 FP8 W8A8 activation (per-tensor static `s = input_scale`, f32)
- `q = e4m3fn_rne( clamp( x / s, −448, 448 ) )` with IEEE f32 division; `xq = f32(q) * s`; `xq16 = f16_rne(xq)`.
- Saturating (clamp before the cast; PTX `cvt.rn.satfinite.e4m3x2.f32` is equivalent). e4m3 subnormals kept.
- ModelOpt's training form computes `x * (448 / amax)` and `* (1 / (448 / amax))` with `amax = 448 s`; on real
  activations it differs from the division form in ~4e-6 of codes (2 of 540,672 in layer-0 q/k/v), so the division
  form is frozen (it is also what vLLM's non-inverted path does).

### 3.3 Where the quantizers sit (PLAN §2d)
Every projection input: Q/K/V and gate/up after their RMSNorms (one quantization per fused group, §1), O on the
f16 attention output, down on the f16 SiLU(gate)·up. Residual, norms, RoPE, attention, SiLU stay as in
dequant-f16 mode. Embeddings and lm_head are BF16 (never quantized).

### 3.4 Differences from NVIDIA's training and serving stacks (documented, not emulated)
- QAD trained with BF16 activations into the fake quantizer; grout (and the oracle) quantize f16 activations
  produced in an f32-residual model. vLLM serves with a BF16 residual stream and real FP4/FP8 GEMMs
  (alpha = `input_scale * weight_scale_2`, f32 accumulate) plus `rcp.approx` in its NVFP4 activation quantizer.
- vLLM fuses q/k/v and gate/up with `max()` of the scales; identical here, so no effect.

## 4. Oracle arithmetic (what "same mode" means)

`scripts/nemotron_decision_quant_oracle.py` (independent of grout code): remote-code `NemotronForDecision` built on
the meta device, every quantized linear replaced by `QLinear`:
- residual stream f32; embeddings BF16 rows widened; RMSNorm f32 (`w * x̂`, weights widened);
- projection input `x16 = f16_rne(x)`; emulated mode applies §3 to `x16`; weights per §2;
- GEMM `torch.mm(x16, w16.T, out_dtype=f32)` (cuBLAS f16 inputs, f32 accumulate/output = grout's
  `gemm_f16_f32out_*`), O/down outputs added to the f32 residual;
- RoPE + q-scale in f32 (HF formulas), q/k/v rounded to f16; attention f16 SDPA (flash; f32 softmax), output f16;
- gate/up f32, SiLU·up in f32, rounded to f16 at the down input;
- readout: final norm f32 at the readout rows, f32 dot with BF16 lm_head rows, softmax / temperature
  (`option_*_f32_<q>` = grout's host readout; `option_*_<q>` = upstream `decide` path, identical here).

Dumps: `/home/jason/src/hf_models/nemotron_decision_ref/{dequant_f16,emulated}/<name>.safetensors` + `.json`
(shared dump format; layer rows = `default_sample_rows`: all rows ≤ 1024, else first/last 8, readout, 64 spread,
chunk and q-scale boundaries); `{dequant_f16,emulated}_alt/` = noise-control variant; `quant_detail/`:
- `weights.safetensors`: raw bytes (`packed_u8`, `weight_scale_e4m3_bits`, `weight_e4m3_bits`), scales, and decoded
  rows (`deq_f32`, `deq_f16`) for rows {0, 1, 2, N/2, N−2, N−1} of l0 q (FP8), l0 down (FP8), l20 q, l20 k, l20 down
  (NVFP4), l33 down (FP8, input_scale 21);
- `card_pipeline_<mode>.safetensors` (case `card_pipeline` read 0, T = 132, all rows): for every projection of
  layers 0 (FP8) and 20 (NVFP4): `<module>.x16` (f16 input), `.xq16` (quantized input, emulated), `.act_codes` +
  `.act_block_scale_e4m3_bits` (NVFP4) / `.act_codes_e4m3_bits` (FP8), `.y` (f32 GEMM output), `.input_scale`;
  full hidden states `layer_<l>_hidden_full` for l in {0, 2, 3, 19, 20, 21, 22, 32, 33} and `embed_full`
  (teacher-forced single-layer tests: input `layer_{l-1}` → output `layer_l` for l in {0, 3, 20, 22, 33});
- `detail_summary.json`: answers, quant stats, module/GEMM/single-layer noise floors, quantizer-form diffs.
- `testdata/nemotron_decision/quant_vectors.json` (committed, small): edge-case vectors for both activation
  quantizers (ties on every e2m1/e4m3 boundary, zero/−0 blocks, scale underflow to 0, min-subnormal scale,
  saturated scale, random normal/wide/large-scale data) as f16 bit patterns with expected codes, block scales and
  f16 outputs.

## 5. Parity tolerances (grout vs the same-mode oracle)

Method. Noise control = the same oracle run as variant `alt` (f32×f32 GEMM of the same f16-valued operands, i.e.
a different f32 summation order; SDPA efficient instead of flash; 3000- instead of 8192-row GEMM chunks), over all
60 P fixtures with reads (65 reads, 99 questions; `len_131072` excluded by the 32K PyTorch cap). Each of these is a
legal implementation difference of the kind grout has (cuBLAS algorithm, cuTile fmha, chunking, host RoPE
tables). Tolerance = **4× the maximum measured floor** unless stated. Machine-readable copy (incl. the per-layer
arrays): `testdata/nemotron_decision/quant_tolerances.json`; raw floors: `<ref>/quant_report.json`,
`<ref>/quant_detail/detail_summary.json`.

| check (grout vs same-mode oracle) | floor (measured) | tolerance |
|---|---|---|
| dequantized f16 weights (both formats, `quant_detail/weights.safetensors` + any rows from safetensors) | — | **bit-exact** |
| activation codes, e4m3 block scales, `xq16` on identical f16 input (`quant_vectors.json`, captured `.x16` of l0/l20) | 0 (deterministic) | **bit-exact** (a reciprocal-multiply quantizer fails this by design: 0.19% scale / 1.4e-4 code mismatches) |
| projection output `y` on identical f16 operands (cuBLAS f32 out) | rel-L2 6.6e-6; max\|Δ\|/row-max 1.5e-5 | rel-L2 ≤ 2e-5; max\|Δ\|/row-max ≤ 1e-4 |
| teacher-forced single layer (input `layer_{l-1}_hidden_full`, l ∈ {0,3,20,22,33}), dequant-f16 | rel-L2 6.2e-5; worst row 2.7e-4 | rel-L2 ≤ 2.5e-4; worst row ≤ 1.1e-3 |
| teacher-forced single layer, emulated | rel-L2 2.9e-3; worst row 3.9e-2 | rel-L2 ≤ 1.2e-2; worst row ≤ 0.16 |
| dequant-f16 end-to-end layer states (sampled rows, per read) | per layer, max over reads: 1.2e-4 (l0) … 9.2e-4 (l3–11) … 8.7e-3 (l25) … 4.3e-3 (l33) | per-layer array = 4× floor: 4.8e-4 (l0), 3.6e-3 (l3–10), 1.2e-2 (l14), 3.5e-2 (l25), 1.7e-2 (l33) |
| dequant-f16 final-norm readout rows | rel-L2 5.0e-4 | ≤ 2e-3 |
| dequant-f16 option logits (f32 readout) | max\|Δ\| 5.7e-3 | ≤ 0.025 |
| dequant-f16 option probabilities | max\|Δ\| 1.1e-3; KL ≤ 2.8e-6 | max\|Δ\| ≤ 5e-3; KL ≤ 2e-5 per question; top-1 must agree when the oracle's top-2 margin > 0.02 |
| emulated end-to-end (set level, all fixtures) | KL mean 0.011, median 1.6e-3, max 0.091; top-1 96.0% (4/99 flips) | KL mean ≤ 0.03, median ≤ 8e-3; top-1 ≥ 93% |

Long reads: the dequant-f16 floors for reads > 16K (6 reads, 16384–32000 tokens) are inside the all-reads
floors (layer rel-L2 ≤ 3.0e-3, probs ≤ 1.1e-3), so one table covers them. The oracle covers both FP8 and NVFP4
attention/MLP layers (layers 0–3 FP8 only; 20 all NVFP4; 22/25 FP8 attention + NVFP4 MLP; 33 NVFP4 attention +
FP8 MLP).

**Emulated mode is chaotic end to end.** In W4A4/W8A8 emulation, ulp-level differences (GEMM order, attention
kernel) flip activation codes and block scales at rounding boundaries; each flip is a whole quantization step, and
the noise compounds layer by layer: main vs alt layer-state rel-L2 grows from 2.4e-3 (l0) to 0.17 median / 0.33 max
(l33), and the option probabilities differ by up to 0.21 (KL up to 0.09, 4/99 top-1 flips), about as much as the
whole emulated-vs-BF16 drift. Real W4A4 hardware (vLLM) has the same property. Therefore, for emulated mode:
1. the quantizers must be bit-exact (vectors + captured activations);
2. GEMMs on identical quantized operands and teacher-forced single layers are the real parity tests;
3. end-to-end emulated results can only be checked statistically (last row). A wrong per-module scale could hide
   inside that band, so 1 and 2 are mandatory.

BF16 quality thresholds are separate (§6); BF16 drift never stands in for same-mode parity.

## 6. Quality drift vs BF16 (CHECKPOINT A input)

Drift of each oracle mode vs agent R's BF16 reference (`<ref>/bf16`, upstream remote code in BF16 on the GPU),
f32 readout fields `option_probs_f32_<q>` on both sides, all 60 fixtures with reads (65 reads, 99 questions;
`<ref>/quant_report.json`). R's BF16 noise floor (SDPA backend changes): KL ≤ 2.7e-4, hidden-state rel-L2
1.4–4.9%.

| vs BF16 | KL mean | KL median | KL max | top-1 agree | max \|Δp\| | layer-33 rel-L2 max |
|---|---|---|---|---|---|---|
| dequant-f16 | **0.0092** (34× BF16 floor) | 1.05e-3 | 0.239 (`floats_json`) | **98.99%** (1/99: `tp_20_questions` q5) | 0.31 | 0.30 |
| emulated | 0.0120 (44× BF16 floor) | 1.85e-3 | 0.240 (`score_256_levels`) | 95.96% (4/99) | 0.33 | 0.39 |
| emulated own noise floor (main vs alt) | 0.0110 | 1.60e-3 | 0.091 | 95.96% | 0.21 | 0.23 |
| dequant-f16 vs emulated | 0.0120 | 1.35e-3 | 0.546 | 96.97% | 0.50 | 0.22 |

By length: reads ≤ 1024 tokens: dequant KL mean 0.0073 / emulated 0.0077; reads > 1024: 0.0122 / 0.0185; reads
> 16K (6): 0.0028 / 0.0028. Static activation scales almost never clip (per read a few dozen to ~100 saturated
NVFP4 blocks of 7M–55M, ≤ 10 clipped FP8 values; no f16 overflow anywhere; no NVFP4 block scale underflows on real
data).

**vLLM black-box check** (`scripts/nemotron_decision_vllm_check.py`; image `vllm/vllm-openai:nemotron-3.5-decision-8b`
digest `sha256:63551efc48aedc623bfc6e9fbb99a5d6a4db385aed8e50b10a5f425b5af51979`, real NVFP4/FP8 GEMMs, BF16
residual, `/v1/systemone`, max-model-len 32769; results `<ref>/vllm/`). 92 questions (control-token cases excluded:
vLLM's request path prepares them differently from upstream `prepare_decisions`, KL 0.25–0.51 against every mode
including BF16; `min_score`/`instructions_null` are rejected by vLLM for duplicate option names):

| vLLM vs | KL mean | KL median | KL p90 | KL max | top-1 |
|---|---|---|---|---|---|
| oracle dequant-f16 | **0.0081** | 1.1e-3 | 0.016 | 0.165 | **98.9%** |
| oracle emulated | 0.0120 | 2.3e-3 | 0.033 | 0.162 | 95.7% |
| BF16 reference | 0.0147 | 2.2e-3 | 0.027 | 0.517 | 97.8% |

NVIDIA's own W4A4 serving stack lands closer to dequant-f16 than to emulation, and its distance to emulation
equals emulation's own noise floor.

**Recommendation for CHECKPOINT A:** ship **dequant-f16** as the MVP mode. It is numerically stable (two legal
implementations agree to KL ≤ 3e-6), testable with tight same-mode tolerances, closer to BF16 (KL 0.0092 vs
0.0120, top-1 99.0% vs 96.0%) and closer to vLLM (0.0081 vs 0.0120). Emulated mode adds no measurable quality,
only implementation noise; keep it as the parity reference for P4 native W4A4 kernels (whose end-to-end results
will show the same chaotic band, so P4 parity must also use bit-exact quantizers + single-layer tests).
