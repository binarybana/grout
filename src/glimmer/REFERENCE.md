# Muse-Glimmer-1.5: reference semantics

What the model computes, checked against upstream code and run on the real checkpoints. When this file and a plan disagree,
this file wins.

Sources. "HF" = `transformers` 5.27.1, `models/muse_glimmer/modeling_muse_glimmer.py`. "SGL" = sglang PR #59492 head
`871b8b40bbc7`, `python/sglang/srt/models/muse_glimmer.py`. "VND" = ExecuTorch `examples/models/muse-glimmer` at
`3c0b0e2a0cee`, the submodule pinned by `meta-models/muse-inference`.

Scripts (all `uv run`, checkpoints in `$GROUT_HF_MODELS`, default `../hf_models`):

| script | purpose |
|---|---|
| `scripts/glimmer_reference.py` | text oracle: `selftest` (CPU, against the stock upstream model), `norm-check`, `generate`, `dump` |
| `scripts/glimmer_kld_reference.py` | `run`: gate G2, full-vocabulary KL against BF16, engine reference files; `audit`: f16 ranges |
| `scripts/glimmer_dflash_reference.py` | drafter reference, acceptance and ablations |
| `scripts/glimmer_fixtures.py` | `testdata/glimmer/fixtures.safetensors`; tensor list in its docstring |
| `scripts/glimmer_ref_lib.py` | shared code |

## 0. Where the plan (or a doc) is wrong / traps
1. **Final norm: the plan's sanity check is invalid.** `language_model.norm.weight` has mean **-0.011**, min -4.8, max 5.4,
   50.3% negative, mean |w| = 2.98. It is NOT ~1.0. It is still **uncentered** (`w * rms(x)`): HF:444 uses
   `MuseGlimmerRMSNorm` (HF:88-106), SGL:403 says "weight is the scale, not an offset". The signs are a gauge freedom with
   the lm_head columns. The BF16 checkpoint has the same gain (mean -0.011, max 5.406). Do not assert "mean ~ 1" in the loader, do not add 1. Evidence: VND converter `norm_gain`
   (`loaders/convert_hf_checkpoint.py:301-304`: center 1.0 for every layer norm, 0.0 for `output_norm`); teacher-forced NLL of the oracle
   with `w` vs `1+w`: wikitext 2.0764 vs 2.1056, code 1.0757 vs 1.0839 (1499 positions each).
2. **Vision: `vision_adapter` has a second GELU**: `act(fc2(act(fc1(x))))` (HF:873). The plan's `fc1 -> gelu -> fc2 ->
   projection` misses the one after fc2.
3. **HF 5.27.1 does not implement `use_ij_pos_encoding`** (it always swaps h/w, the 1.0 behaviour). 1.5 needs the open PR
   #52262 (2026-12-18) / SGL: position table is read at (h, w), not (w, h). Text is unaffected.
4. **RoPE pairing is half-split** (NeoX / `rotate_half`) for these HF-format weights (HF:191-221). SGL has a comment "pairs
   adjacent elements (GPT-J)", which applies only to the original-format checkpoint; for HF configs it sets
   `rope_is_neox_style=True` (`configs/muse_glimmer.py:209`).
5. Config key is `hidden_activation`, and `sliding_attention` window = 2048 *including* the query token (see §2).
6. RMSNorm eps is *inside* the sqrt, added to the mean square: `x / sqrt(mean(x^2) + eps)`.
7. Post norms are in the middle of the residual branch: `h += post(W x)`; no beta=1 accumulate (review 1.3 correct).

## 1. Text forward (one layer, all verified in source)
Norms (all computed in f32, cast back):
- uncentered / weightless `R(x, eps) = x * (mean(x^2, -1) + eps)^-0.5`, then `* w` if it has a weight (HF:97-106)
- centered `C(x, w, eps) = x * rsqrt(mean(x^2) + eps) * (1 + w)` (HF:115-123). `1 + w` formed in f32.

| norm | kind | eps |
|---|---|---|
| embed_norm (HF:420), perception_emb_norm (HF:886) | weightless | 1e-5 |
| qk_norm, over each 128-element head (HF:298) | weightless | 1e-5 |
| input_layernorm, pre_feedforward_layernorm (HF:357,359) | centered | 1e-5 (`rms_norm_eps`) |
| post_attention_layernorm, post_feedforward_layernorm (HF:358,360) | centered | **1e-8** (`post_norm_eps`) |
| language_model.norm (HF:444) | **uncentered** `w * R` | 1e-5 |

```
h = R(embed[ids], 1e-5)                                   HF:422-423; image/video positions: id 0 is embedded instead,
                                                          then overwritten with the vision features (HF:992-1016)
per layer l:
  u = C(h, w_in, 1e-5)
  q = R(Wq u per head) * 3.87 ;  k = R(Wk u per head) ; v = Wv u          HF:313-318
  local layers only: (q, k) = rope(q, k, pos)                             HF:321-323   (after norm and after the 3.87)
  KV cache stores k (post-norm, post-rope) and v                          HF:325-326
  a = softmax(q k^T * 128^-0.5 + mask) v     (softmax in f32)             HF:249-255
  a = a * sigmoid(Wgate u)       gate is per element (4096), from the SAME u, applied BEFORE o_proj      HF:344-346
  h = h + C(Wo a, w_post_attn, 1e-8)                                      HF:385-386
  u = C(h, w_pre_ff, 1e-5)
  h = h + C(Wdown(silu(Wgate_mlp u) * (Wup u)), w_post_ff, 1e-8)          HF:388-392
h = w_final * R(h, 1e-5)                                                  HF:506
logits = 20 * tanh((lm_head h) * 0.19611613513818404 / 20)                HF:1156-1163
```
- Effective softmax scale: `3.87 / sqrt(128) = 0.34206630`. SGL folds it (SGL:190, `scaling`) and never multiplies q, so
  folding is what a serving engine does; the plan's 0.3420629 is a rounding typo. Use f32 for the scale.
- GQA 16:1: kv head j serves q heads 16j..16j+15 (`repeat_kv`, HF:224-233).
- RoPE (HF:174-195): `inv_freq[i] = 500000^(-2i/128)`, i = 0..63; `angle = pos * inv_freq`;
  `x'[i] = x[i] cos_i - x[i+64] sin_i`, `x'[i+64] = x[i+64] cos_i + x[i] sin_i`. Positions are absolute, 0-based.
  NoPE layers (l % 4 == 3) skip it entirely (`layer_rope_theta == 0`, HF:500). `rope_parameters.rope_theta` supplies the value.
- Positions are plain 1-D (0..n-1) for multimodal prompts too (no mrope) (HF:474-477).

## 2. Masks
- global: causal, kv <= q.
- local: `kv <= q AND kv > q - 2048` (`masking_utils.py:96`). So **q - kv <= 2047: 2048 visible entries including the query
  itself**; the entry at distance exactly 2048 is NOT visible. SGL agrees (window size 2047 previous tokens, SGL:123-124).
  Ring capacity of 2048 is therefore exact for single-token decode *after* the current token is written; for a block of M the
  union needs up to 2047 + M entries.

## 3. NVFP4 weights
- Byte j of a row: **low nibble = element 2j, high nibble = element 2j+1**; E2M1 code `s eem`: magnitudes
  {0, .5, 1, 1.5, 2, 3, 4, 6}, bit 3 = sign. `weight_scale` F8_E4M3 `[N, K/16]`, one per 16 consecutive K elements.
- `w = code * weight_scale * weight_scale_2`; `weight_scale_2 = amax/2688` is a **multiplier** (2688 = 6*448). Shape `[]` on
  MLP modules, `[1]` elsewhere.
- Checked on every layer: weight_scale_2 is equal across q,k,v,gate and across mlp gate,up (and input_scale across gate,up).
  o_proj and down_proj have their own.
- Same layout as `nemotron_decision/dequant.rs` expects.
- Oracle W4A16 = weights `f16(f32(code * scale) * ws2)` (grout's `nvfp4_to_f16` order), everything else f32 unless stated.

## 4. Activation quantization
Static (ModelOpt serving), only MLP gate/up/down inputs (`input_scale` exists only there), s = input_scale = amax_calib/2688,
same multiplier convention. SGL: `input_scale_inv = 1/input_scale`, output `alpha = input_scale * weight_scale_2`
(`modelopt_quant.py:2121-2126`). Per token, per 16 consecutive elements of x:
```
S = e4m3_rne(clamp(amax_block / (6 s), 2^-9, 448))      codes = e2m1_rne(x / (S * s)), saturating at +-6
xq = code * S * s
```
Dynamic per-token (QAT spec `qat_quantization_spec.json` "activations.mlp"): same with `s_row = clamp(row_amax, 1e-12)/2688`,
row = one token's full input vector (6656 for gate/up, 19968 for down).
Block-scale rounding: e4m3 round-to-nearest-even after clamp to [2^-9, 448] (spec "weight_scale ... clamped to"). Grout's
`dense_fp4.rs` §3.1 clamps only above (min 448) and yields zero codes when S == 0; that differs only for blocks whose
amax/(6s) < 2^-10: measured at 1e-9 of blocks for down_proj and none for gate/up, so the difference is irrelevant.
KV (global layers only, QAT spec "kv_cache"): k after qk_norm (no RoPE on these layers, so "post-norm" = the cached value),
v after v_proj, blocks of 16 along head_dim, **global scale 1.0**: `S = e4m3(clamp(amax/6, 2^-9, 448))`, code = e2m1(x/S).
Default serving keeps KV in BF16 (`kv_cache_quant_algo: null`).

## 5. Vision (source-verified; run by agent VISION)
Third source, first-party: "VND" = ExecuTorch `examples/models/muse-glimmer` at `3c0b0e2a0cee`, the submodule pinned by
`meta-models/muse-inference`.
- **Resize** (`image_processing_muse_glimmer.py:55-87`, VND `compute_grid_size` identical): cell = 28 px
  (`patch 14 * merge 2`), `max_tokens = 4096` merged tokens.
  `ih = H/28, iw = W/28, r = iw/ih; if ih*iw > 4096: ih = sqrt(4096/r), iw = ih*r`; candidates =
  {floor,ceil}(ih) x {floor,ceil}(iw) with both >= 1 and product <= 4096 (else `(max(1,round ih), max(1,round iw))`);
  choose argmin |ch/cw - H/W|. Output `(28*ch, 28*cw)`. Images are upscaled too only through ceil (no minimum size).
  Python iterates a `set`, so exact ties depend on set order; avoid relying on one.
- resample = 1 = **LANCZOS** (antialias on). VND checks its resize against PIL Lanczos on uint8 (`tests/gen_resize_golden.py`); HF 5.27
  uses torchvision Lanczos. The engine follows Pillow. Then x/255, (x - .5)/.5.
- **Patchify** (HF `patchify`): raster order over the (H/14, W/14) grid; patch vector is `(temporal=2, channel=3, 14, 14)`
  flattened = 1176, the frame duplicated along temporal. Layout is (T, C, y, x), not (C, T, y, x).
- **Position table** 32x32, bilinear, align_corners = False, zeros padding (edge patches lose weight outside the grid, not
  renormalised): `src = (i + .5) * 32/grid - .5` per axis (`vision_utils.py:191-228`).
  **1.5 reads it at (row from h, col from w)**; three sources agree that 1.0 swaps and 1.5 (`use_ij_pos_encoding: true`) does
  not: SGL (`muse_glimmer_bilinear_pos_embed_lookup`), transformers PR #52262, VND (`pos_emb_ij`). Released
  transformers 5.27.1 has only the swapped form. **The choice rests on those sources, not on measurement**: VISION's caption-loss test on
  32 strongly non-square images (1560x320 and 416x1408) cannot tell them apart (xy minus ij: -0.0004 +- 0.0021 nats/token, ij
  better on 18 of 32), so a mistake here would cost little and would not show up in outputs either.
- Range: the stream's row norm jumps from ~700 to ~10^4 in the last block, as the vendor warns; VISION runs the tower on an f32 stream.
- `x = patch_embed + pos; x = ln_pre(x)`; then tokens are reordered into 32x32-patch windows (HF:828-838): pad the grid to
  multiples of 32, windows in raster order, tokens raster within a window, padding dropped, so edge windows are just shorter.
- 2D RoPE (HF:699-753): head_dim 96, 24 freqs `10000^(-2i/48)`, **positions start at 1**; angle vector of 48 =
  `[(x+1)*f_0..23, (y+1)*f_0..23]` (w first, then h), applied half-split over 96 (`cat(freq, freq)`, rotate_half). q and k.
- blocks: `x += proj(attn(norm1 x)); x += fc2(gelu(fc1(norm2 x)))`, LayerNorm eps 1e-5, exact (erf) gelu, all biases.
  attention scale 1/sqrt(96), non-causal. `window_attention` layers attend within one window; `full_attention` layers
  ((i+1)%4==0 and i = 49) over the whole image, both in the *window-permuted* order (positions travel with the tokens).
- undo the permutation, `ln_post`, then **pixel shuffle**: per 2x2 block in (row, col) order, output vector is channel-major:
  `out[d*4 + j] = x[patch j][d]`, j = 0..3 (`view(-1,4,dim).permute(0,2,1)`, HF:806-811). NOT concatenation of 4 vectors.
- adapter `gelu(fc2(gelu(fc1 x)))` (no bias) -> `vision_projection` (no bias) -> weightless RMSNorm eps 1e-5.
- **f16 hazard (VND `vision_tower.py`): the final block's fc2 output can exceed the f16 range in 1.5**; VND keeps that tail in f32.
- Image tokens: one `<|patch|>` (200092) per merged cell, wrapped by the processor (see HF `processing_muse_glimmer.py`).
- MXFP8: `w = e4m3 * 2^(weight_scale_inv - 127)`, one byte per 32 consecutive K elements (despite the name it multiplies).

## 6. DFlash-2 (three sources agree unless noted)
**Script:** `scripts/glimmer_dflash_reference.py`
(needs `glimmer_ref_lib.py`, `glimmer_reference.py`). `selftest` matches the vendor's `dflash2.py` conv + selector exactly (0.0 difference,
random weights). `run` = greedy speculative generation with the W4A16 oracle, dumps in `../hf_models/muse_glimmer_ref/dflash/
{code,prose,longctx,wiki}.{first,mid,last}.safetensors` (+ `.seq`, `summary.json`): n, anchor, ctx (projected context, last <= 2047 rows),
taps/ctx_rows (last 32 rows), block_embed, hidden.{0..4}, L{i}.{attention_conv,mlp_conv}.{in,delta,prepared,sublayer,finished},
final, unary, cand, hproj, score, draft, target_argmax, accepted.
Real weights, W4A16 oracle, greedy, drafts accepted out of 15 (fixed anchors: every 8th position of the same text, 20-21 per prompt):

| | code | prose | longctx | wiki | mean |
|---|---|---|---|---|---|
| prompt / new tokens | 177 / 165 | 169 / 160 | 4083 / 161 | 3049 / 161 | |
| accepted per round, live | 4.66 | 1.94 | 4.00 | 2.90 | 3.38 |
| fixed anchors: as specified | 4.62 | 3.00 | 6.75 | 3.10 | 4.37 |
| fixed anchors: taps = layer inputs | 4.19 | 2.85 | 6.15 | 2.65 | 3.96 |
| fixed anchors: embed_norm on | 2.90 | 2.30 | 6.15 | 2.65 | 3.50 |
| fixed anchors: unary x output_multiplier | 3.05 | 2.15 | 5.55 | 1.60 | 3.09 |
| fixed anchors: unary softcapped | 2.48 | 1.90 | 5.55 | 1.60 | 2.88 |
| fixed anchors: no selector | 4.33 | 2.35 | 6.15 | 3.05 | 3.97 |

The specified form wins on every prompt, so layer outputs as taps, no embed_norm and raw logits are right. Samples are small: the live
average depends mostly on the text, and the gain from the selector is only ~0.4 tokens here.
- Taps: concat along features of the residual stream **after** layers 1, 13, 25, 37, 49 (output of layer i, before any later norm):
  HF `hidden_states[i+1]` (candidate_generator.py:1578,1642), SGL maps ids to i+1 for this architecture
  (`spec_aux_hidden_state.py:22-29`), VND `dflash_loader.py:367-394`. `ctx = hidden_norm(fc(concat))`, 33280 -> 6656.
- All drafter norms are **plain uncentered** `w * x / sqrt(mean(x^2) + 1e-5)`, including hidden_norm, q_norm, k_norm, norm.
- Input: target `embed_tokens` rows of `[anchor, mask x 15]` (mask 201818) **without embed_norm**, scale 1.
- Positions: committed target positions 0..P-1 are context; the anchor (last sampled, not yet run through the target) sits at
  position P, masks at P+1..P+15. Drafted token i comes from row i (row 0 is discarded).
- Per layer: 
  `h = input_layernorm(x); (h, cA) = attention_conv.prepare(h); h = o_proj(attn(h, ctx)); x += attention_conv.finish(h, cA);
  h = post_attention_layernorm(x); (h, cM) = mlp_conv.prepare(h); h = mlp(h); x += mlp_conv.finish(h, cM)`; at the end `norm(x)`.
- Attention: `q = q_norm(Wq h)`, `k = k_norm(Wk [ctx ; h])`, `v = Wv [ctx ; h]`, RoPE theta 5e5 half-split at true positions, scale
  1/sqrt(128), 32 Q / 8 KV heads (4:1), no gate, no 3.87. Context K/V use the same k/v projections and k_norm and can be
  cached per layer once. Block rows see all 16 block rows.
  Window: SGL and VND: |q - k| < 2048; HF's generic bidirectional mask: <= 2048. One edge key; use < 2048 (VND, first party).
- Conv, with `delta = kernel_projection(h)` reshaped `[2 sides, 2 taps, 416 groups]`, computed ONCE from the prepare input:
  `coef[side, tap, c] = base_kernel[side, tap, c] + delta[side, tap, c / 16]`;
  `out[t, c] = coef[side,0,c] * x[t, c] + coef[side,1,c] * x[t-1, c]`, with x[-1] = 0 at the **start of the 16-row block**
  (never reaches into the context). side 0 = prepare (on h), side 1 = finish (on the sublayer output, same delta row t).
- Unary logits: raw `lm_head(h)` of the target head. **No output_multiplier, no softcap** (absent from this `dflash_config`;
  SGL `dflash_utils.py:800-803` defaults, VND `dflash_loader.py:403` "never the target's"). The ranking is the same either
  way, but the scale matters against the pair scores: using the target's 0.196 would underweight unary by 5x.
- Selector (VND `dflash2.py`, SGL `_score_edges`): for rows 1..15, `cand = top16(unary)`,
  `g = hidden_projection(h_row)` (256), `score[i, p, c] = unary[i, c] + sum_r A[pred(i,p)]_r * g_r * B[cand(i,c)]_r`,
  A = predecessor_codebook, B = successor_codebook, pred(1, .) = anchor, pred(i, p) = cand(i-1, p).
  Greedy walk: `p_1 = argmax_c score[1, 0, c]`, then `p_i = argmax_c score[i, p_{i-1}, c]` (not Viterbi). Deterministic, so point-mass
  acceptance is exact. (SGL samples softmax(score/T) for T > 0 and then accepts with that q.)
- VND keeps conv inputs/outputs in f32 accumulate with bf16 storage; the f16 warning in the plan is plausible: see audit later.

## 7. Dumps
`../hf_models/muse_glimmer_ref/text/{short,p600,p2600,p5000,p9000}.safetensors` (+ `manifest.json`), from
`scripts/glimmer_reference.py dump`. f32 arithmetic, f16-rounded weights, W4A16, KV unquantized, one-shot prefill.
| tensor | shape | meaning |
|---|---|---|
| input_ids | [T] i64 | includes BOS |
| rows | [R] i64 | sampled positions (first 4, last 8, +-3 around 2048/4096/6144/8192, 24 evenly spaced) |
| embed_norm | [R, 6656] | after embed_norm |
| hidden.{l} | [R, 6656] | residual stream after layer l, l = 0..51 |
| final_norm, logits | [R, 6656], [R, 202048] | logits after multiplier + softcap |
| argmax, top2_gap, next_logprob | [T], [T], [T-1] | every position |
| gen_tokens, gen_logits | [16], [16, 202048] | greedy continuation, one token at a time; gen_logits[i] produced gen_tokens[i] |
| L{0,3}.* | [R, ...] | input_norm; q,k,v,gate (projection outputs); q_attn (post norm, x3.87, rope); k_cache, v_cache [R,256] (as cached, head-major); attn (before gate); attn_gated (= o_proj input); o; post_attn_norm; resid_mid (after attention add); pre_ff_norm; mlp_gate; mlp_up; down_in (= silu*up); down; post_ff_norm |

KL references: `../hf_models/muse_glimmer_ref/kld/{code,tools,prose,multilingual,repeat,long}.{w4a16,bf16}.safetensors`:
input_ids [T], rows (every 8th position), logits [len(rows), 202048] (full vocabulary, post softcap), topk_ids/topk_logprobs [T, 256],
tail_mass [T], next_logprob [T-1]. Full-vocab KL at `rows`; top-k + merged tail at all T is a **lower bound**.

**f16 noise floor:** `../hf_models/muse_glimmer_ref/text_f16_s{0,1,2}/{p2600,p5000,p9000}.safetensors`, from `dump --cast f16 --seed N`: the same oracle with
f16 rounding where the engine stores f16 (projection inputs, gated attention output, Q at unit RMS, K/V cache, lm_head input). Softmax weights
stay f32, unlike the engine. Seeds 1, 2 jitter each value by up to half an ulp first. No gen_* keys. `compare text_f16_s0` prints errors against `text/`.
Single rows amplify rounding by up to 100x, so a fixed per-row limit of 2e-2 cannot be met reliably by any f16 engine: the cast oracle breaks it
on every prompt. Logit KL stays tiny (seed 0: mean 8.7e-5 / 9.2e-6 / 1.6e-5, top-1 equal on all 144 rows).

Engine (Reference, chunk 2048, run of 2026-12-18 23:38) under the replacement criterion: per prompt, median, p90 and max over rows of each row's
worst-layer relative L2 must be <= 1.5x the largest of the three samples.

| prompt | statistic | engine | cast s0 / s1 / s2 | engine / largest | engine / s0 |
|---|---|---|---|---|---|
| p2600 | median | 2.00e-3 | 2.63e-3 / 3.06e-3 / 3.02e-3 | 0.65 | 0.76 |
| | p90 | 1.00e-2 | 9.30e-3 / 1.73e-2 / 1.12e-2 | 0.58 | 1.08 |
| | max | 5.20e-2 | 5.09e-2 / 1.19e-1 / 6.94e-2 | 0.44 | 1.02 |
| p5000 | median | 1.40e-3 | 1.20e-3 / 1.92e-3 / 2.32e-3 | 0.60 | 1.17 |
| | p90 | 8.20e-3 | 1.00e-2 / 9.01e-3 / 1.59e-2 | 0.52 | 0.82 |
| | max | 2.30e-2 | 2.05e-2 / 4.77e-2 / 2.25e-2 | 0.48 | 1.12 |
| p9000 | median | 1.60e-3 | 1.54e-3 / 3.51e-3 / 2.63e-3 | 0.46 | 1.04 |
| | p90 | 6.90e-3 | 7.86e-3 / 1.23e-2 / 1.59e-2 | 0.43 | 0.88 |
| | max | 2.70e-2 | 2.78e-2 / 6.69e-2 / 3.01e-2 | 0.40 | 0.97 |

All pass. Jitter adds noise of its own, so s1 and s2 make the limit looser than plain rounding would; the engine is also within 1.5x of s0 alone.
Median engine/cast ratio near multiples of 2048 vs elsewhere: 0.32 vs 0.59, 0.51 vs 0.54, 0.48 vs 0.61, so no edge effect.
Open: p5000 row 2825 is 2.2e-2 in the engine, above all three samples (1.0e-2, 5.4e-3, 1.7e-2). Rounding the softmax weights too
(`--cast f16p`, one sample) gives 1.8e-2: closer, still below.

The same test on the KL `tools` set (`kld-cast`, 544 rows, `kld/tools.f16casts.safetensors`): mean KL(f32 || f16 casts) 1.7e-4 / 5.1e-4 / 5.6e-4, median
about 1e-6, max 5e-2 to 1e-1. A handful of rows carry the mean; the worst are 1712, 4120, 3040 and 752.

## 8. f16 range audit
33,429 positions (code, tool chat, prose, ten languages, repeated text, 12K-token Rust), W4A16 oracle in f32, text model only
(`scripts/glimmer_kld_reference.py audit`). `->0` = nonzero values that become 0 in f16; relerr = rms rounding error / rms.
```
op                            max abs layer       rms  f16 inf       ->0 subnormal f16 relerr bf16 relerr nonfinite
embed_norm                      45.73    -1    0.9987        0  0.00e+00  0.00e+00   2.11e-04    1.74e-03 0
input_norm                     125.30    48    1.2862        0  2.31e-08  7.09e-05   2.07e-04    1.66e-03 0
q                               81.28     9    1.3990        0  3.12e-08  6.44e-05   2.07e-04    1.66e-03 0
k                               36.75    43    1.8758        0  2.92e-08  5.23e-05   2.07e-04    1.66e-03 0
v                               40.74    43    0.8457        0  2.02e-08  8.39e-05   2.08e-04    1.66e-03 0
gate                            18.88    49    2.2430        0  4.92e-09  1.45e-05   2.09e-04    1.67e-03 0
attn_gated                      30.05     5    0.1504        0  1.81e-06  3.62e-03   2.07e-04    1.66e-03 0
o                               30.43     3    0.1036        0  7.14e-07  1.49e-03   2.07e-04    1.66e-03 0
post_attn_norm                 211.39    51    0.9311        0  5.25e-08  1.13e-04   2.08e-04    1.66e-03 0
pre_ff_norm                     73.87    50    1.0419        0  2.31e-08  6.42e-05   2.07e-04    1.66e-03 0
mlp_gate                        28.33    45    1.3594        0  2.72e-08  5.31e-05   2.09e-04    1.67e-03 0
mlp_up                          27.59     4    0.5794        0  5.55e-08  1.12e-04   2.07e-04    1.66e-03 0
down_in (silu*up)              300.14     4    0.2173        0  1.75e-06  2.05e-03   2.08e-04    1.66e-03 0
down                           532.80     2    0.5221        0  2.06e-07  4.14e-04   2.08e-04    1.67e-03 0
post_ff_norm                   414.60    51    1.3142        0  4.03e-08  8.81e-05   2.07e-04    1.66e-03 0
q_attn (norm*3.87, rope)        42.91    27    3.8700        0  5.34e-09  2.00e-05   2.08e-04    1.66e-03 0
attn                            30.06     5    0.6096        0  1.00e-07  2.05e-04   2.08e-04    1.66e-03 0
residual                      1458.89    44    3.1655        0  1.00e-08  3.35e-05   2.08e-04    1.66e-03 0
final_norm                      61.45    52    2.3140        0  1.35e-08  3.43e-05   2.07e-04    1.66e-03 0
lm_head raw                    309.24    52   57.2927        0  0.00e+00  1.94e-07   2.08e-04    1.66e-03 0
```
**Verdict: f16 storage is safe for every text tensor, and 8x more precise than bf16; nothing overflowed.** Smallest headroom: residual stream
max 1459 (layer 44), 45x below the f16 limit. Conditions: (a) RMSNorm must square and sum in f32 (1459^2 overflows f16);
(b) raw lm_head logits stay below 310, so f16 output is in range, but accumulate and softcap in f32; (c) this is a sample, not a bound.
The vision tower is NOT covered (the vendor reports an f16 overflow in the fc2 of its last block).

## 9. Precision policies, gate G2
`scripts/glimmer_kld_reference.py run`, 33,429 teacher-forced positions, KL(BF16 || variant) over the full vocabulary. Gate, fixed beforehand:
mean KL <= 1.15x that of W4A16 and NLL not worse by > 0.005 nats/token. BF16 NLL is 1.2322, W4A16 1.2677.

| variant | KL mean | ratio | KL p99 | top-1 disagree | NLL minus W4A16 (± s.e.) | ratio without tool chat | per set: code / long / multi / prose / repeat / tools | G2 |
|---|---|---|---|---|---|---|---|---|
| W4A16 (baseline) | 0.0630 | 1.000 | 1.22 | 5.85% | +0.0000 ± 0.0000 | 1.000 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 / 1.00 |  |
| W4A4 MLP, static scale | 0.0803 | 1.276 | 1.45 | 7.14% | +0.0079 ± 0.0021 | 1.544 | 1.53 / 1.48 / 1.57 / 1.56 / 1.55 / 1.12 | FAIL |
| W4A4 MLP, dynamic scale | 0.0773 | 1.227 | 1.43 | 7.07% | +0.0051 ± 0.0021 | 1.532 | 1.43 / 1.55 / 1.57 / 1.46 / 1.55 / 1.05 | FAIL |
| W4A16 + NVFP4 KV, own chunk quantized | 0.0694 | 1.103 | 1.39 | 6.28% | +0.0034 ± 0.0015 | 1.102 | 1.26 / 1.18 / 1.04 / 1.08 / 1.10 / 1.10 | pass |
| W4A16 + NVFP4 KV, own chunk exact (2048) | 0.0636 | 1.009 | 1.22 | 5.97% | +0.0003 ± 0.0010 | 1.024 | 1.05 / 1.06 / 1.00 / 1.04 / 1.00 / 1.00 | pass |
| static + NVFP4 KV | 0.0841 | 1.335 | 1.57 | 7.38% | +0.0080 ± 0.0022 | 1.632 | 1.68 / 1.71 / 1.61 / 1.60 / 1.63 / 1.16 | FAIL |
| dynamic + NVFP4 KV | 0.0823 | 1.307 | 1.50 | 7.32% | +0.0063 ± 0.0022 | 1.609 | 1.71 / 1.66 / 1.57 / 1.55 / 1.78 / 1.13 | FAIL |
| W4A16, inputs and Q/K/V in f16 | 0.0630 | 1.000 | 1.23 | 5.88% | +0.0000 ± 0.0001 | 1.000 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 / 1.00 | pass |
| W4A16, inputs and Q/K/V in bf16 | 0.0629 | 0.999 | 1.22 | 5.85% | -0.0003 ± 0.0004 | 1.001 | 1.01 / 1.00 / 1.00 / 1.00 / 1.00 / 1.00 | pass |
| final norm as 1 + w (wrong) | 0.0853 | 1.354 | 1.43 | 7.30% | +0.0223 ± 0.0014 | 1.712 | 1.57 / 1.66 / 1.69 / 1.88 / 1.81 / 1.15 | FAIL |

- **W4A4 MLP activations fail G2 with both scales.** Dynamic misses the loss limit only narrowly (+0.0051), but its KL is 1.23x pooled and
  about 1.5x on everything except tool chat. Default = W4A16 in prefill too; W4A4 only as an explicit opt-in. Static and dynamic are too close to rank.
- **NVFP4 KV on the 13 global layers passes both ways.** The exact-own-chunk figure is for 2048-token chunks; a decoded token sees an
  almost entirely quantized history, so the own-chunk-quantized row is the fair figure for decode. That row exceeds 1.15x on two
  of six sets (code, long Rust). It saves memory (13 -> 3.66 KiB/token), so use it when context needs it, f16 otherwise.
- Rounding inputs and Q/K/V to f16 costs nothing measurable.
- The tool-chat set has ~10x the KL of the others and dominates the pooled mean. By role (W4A16, every 8th row): system turn 0.47 (118
  rows), tool outputs 0.40 (287), user 0.11 (69), **assistant 0.007 (69)**. So the divergence sits in text the model only reads, plausibly
  because such turns are excluded from the training loss (not verified). Its small W4A4 ratio *hides* the damage seen in the other sets.
- KL against BF16 is the chosen yardstick, not a direct quality measure: the NVFP4 checkpoint was trained with quantized MLP activations.
- Not covered: generated (non-teacher-forced) text, contexts over 12K tokens, task accuracy.
- Reference files `../hf_models/muse_glimmer_ref/kld/` are described in §7.

### Candidate prefill arithmetic (phase 0 of the prefill work, 2026-12-19)
Same script, sets and gate, only the prefill arithmetic emulated (`check` tests the emulated formats). Ratios are against W4A16 in the same run, which
reproduced 0.0630 every time; the controls reproduced the table above (dynamic W4A4 0.0773 / +0.0051, NVFP4 KV own exact 0.0636).
**mx8** = MXFP8: e4m3 codes, power-of-two scale per 32 along K (`mx8_rows` of `nemotron_decision/fmha_fp8.rs`); weights re-blocked from NVFP4 with
`weight_scale_2` left outside the codes. **fp4x2** = exact NVFP4 weights, input ~ NVFP4(a) + NVFP4(a - first term), a dynamic per-token scale each.
**all** = q, k, v, gate, o, mlp gate, up, down; **MLP** = the last three. **KV4** = NVFP4 KV, own chunk exact (2048), the default.
**att8** = KV4 and MXFP8 attention on the 13 global layers (cached rows NVFP4 -> MXFP8, own rows exact -> MXFP8); **rot** = Hadamard rotation of Q, K.

| linears | global KV / attention | KL mean | ratio (± s.e.) | ratio without tool chat | / KV4: pooled, no tools | KL p99 | top-1 disagree | NLL minus W4A16 (± s.e.) | code / long / multi / prose / repeat / tools | G2 |
|---|---|---|---|---|---|---|---|---|---|---|
| W4A16 | KV4 | 0.0636 | 1.009 ± 0.010 | 1.024 | 1.000, 1.000 | 1.22 | 5.97% | +0.0003 ± 0.0010 | 1.05 / 1.06 / 1.00 / 1.04 / 1.00 / 1.00 | pass |
| W4A4 MLP, dynamic (control) | f16 | 0.0773 | 1.227 ± 0.019 | 1.532 | 1.216, 1.495 | 1.43 | 7.07% | +0.0051 ± 0.0021 | 1.43 / 1.55 / 1.57 / 1.46 / 1.55 / 1.05 | FAIL |
| mx8 all | f16 | 0.0651 | 1.035 ± 0.015 | 1.127 | 1.025, 1.100 | 1.23 | 6.26% | +0.0014 ± 0.0015 | 1.14 / 1.17 / 1.11 / 1.11 / 1.15 / 0.98 | pass |
| mx8 MLP | f16 | 0.0671 | 1.066 ± 0.011 | 1.084 | 1.056, 1.059 | 1.35 | 6.14% | +0.0011 ± 0.0011 | 1.09 / 1.11 / 1.07 / 1.08 / 1.10 / 1.06 | pass |
| mx8 inputs only, all | f16 | 0.0666 | 1.058 ± 0.014 | 1.077 | 1.048, 1.052 | 1.32 | 6.20% | +0.0013 ± 0.0014 | 1.14 / 1.08 / 1.06 / 1.07 / 1.13 / 1.05 | pass |
| mx8 inputs only, MLP | f16 | 0.0646 | 1.026 ± 0.010 | 1.049 | 1.016, 1.024 | 1.27 | 6.06% | -0.0009 ± 0.0010 | 1.03 / 1.06 / 1.04 / 1.05 / 1.09 / 1.01 | pass |
| mx8 weights only, all | f16 | 0.0649 | 1.031 ± 0.009 | 1.047 | 1.021, 1.023 | 1.26 | 5.96% | +0.0003 ± 0.0009 | 1.07 / 1.05 / 1.04 / 1.04 / 1.05 / 1.02 | pass |
| mx8 weights only, MLP | f16 | 0.0643 | 1.021 ± 0.008 | 1.025 | 1.011, 1.001 | 1.30 | 5.99% | +0.0000 ± 0.0007 | 1.02 / 1.02 / 1.03 / 1.03 / 1.04 / 1.02 | pass |
| fp4x2 all | f16 | 0.0636 | 1.011 ± 0.008 | 1.007 | 1.001, 0.984 | 1.23 | 5.96% | +0.0004 ± 0.0007 | 1.02 / 1.01 / 1.01 / 1.00 / 1.00 / 1.01 | pass |
| fp4x2 MLP | f16 | 0.0632 | 1.003 ± 0.004 | 1.005 | 0.994, 0.982 | 1.23 | 5.93% | -0.0001 ± 0.0004 | 1.00 / 1.00 / 1.01 / 1.01 / 1.02 / 1.00 | pass |
| W4A16 | att8 | 0.0644 | 1.023 ± 0.015 | 1.045 | 1.013, 1.021 | 1.24 | 6.05% | +0.0002 ± 0.0012 | 1.06 / 1.14 / 1.01 / 1.05 / 1.00 / 1.01 | pass |
| W4A16 | att8 rot | 0.0653 | 1.037 ± 0.014 | 1.047 | 1.027, 1.022 | 1.24 | 6.04% | +0.0012 ± 0.0012 | 1.11 / 1.10 / 1.01 / 1.06 / 1.00 / 1.03 | pass |
| mx8 all | KV4 | 0.0678 | 1.077 ± 0.015 | 1.159 | 1.067, 1.132 | 1.35 | 6.37% | +0.0004 ± 0.0016 | 1.17 / 1.27 / 1.12 / 1.15 / 1.15 / 1.03 | pass, **only with tool chat** |
| mx8 all | att8 | 0.0689 | 1.094 ± 0.018 | 1.170 | 1.084, 1.143 | 1.34 | 6.39% | +0.0020 ± 0.0017 | 1.25 / 1.27 / 1.12 / 1.15 / 1.14 / 1.05 | pass, **only with tool chat** |
| mx8 MLP | att8 | 0.0658 | 1.046 ± 0.017 | 1.121 | 1.036, 1.095 | 1.27 | 6.25% | +0.0003 ± 0.0015 | 1.18 / 1.19 / 1.08 / 1.12 / 1.16 / 1.00 | pass |
| mx8 MLP, fp4x2 q k v gate o | KV4 | 0.0659 | 1.047 ± 0.015 | 1.101 | 1.037, 1.075 | 1.28 | 6.23% | +0.0004 ± 0.0014 | 1.09 / 1.14 / 1.07 / 1.13 / 1.13 / 1.02 | pass |
| mx8 MLP, fp4x2 q k v gate o | att8 | 0.0661 | 1.050 ± 0.015 | 1.136 | 1.040, 1.109 | 1.29 | 6.25% | -0.0008 ± 0.0015 | 1.22 / 1.20 / 1.09 / 1.15 / 1.11 / 1.00 | pass |
| fp4x2 all | KV4 | 0.0637 | 1.011 ± 0.012 | 1.036 | 1.002, 1.012 | 1.18 | 6.01% | -0.0007 ± 0.0011 | 1.05 / 1.09 / 1.01 / 1.04 / 1.01 / 1.00 | pass |
| fp4x2 all | att8 | 0.0647 | 1.027 ± 0.014 | 1.055 | 1.018, 1.030 | 1.29 | 6.11% | -0.0014 ± 0.0013 | 1.12 / 1.11 / 1.02 / 1.05 / 1.01 / 1.01 | pass |

Relative rms errors (all layers, all sets): mx8 inputs 0.0265 everywhere, mx8 weights 0.0214-0.0218; fp4x2 inputs 0.0082 (q, k, v, gate), 0.0080 (o),
0.0086 (mlp gate, up), 0.0068 (down), against 0.093 / 0.073 for one NVFP4 term. MXFP8 attention: Q 0.027, K 0.024 (0.026 rotated), V 0.024, P 0.019,
attention output 0.041 (0.032 rotated).

- **Every candidate passes the fixed gate** (the W4A4 control fails, as before). It is a pooled mean, and tool chat dominates it: **MXFP8 on all linears together with KV4 passes only
  because of that set** (1.16x without it, 1.17x with att8). All other candidates stay below 1.15x without tool chat too.
- fp4x2 is close to lossless. For mx8 both halves count: inputs alone 1.077, weights alone 1.047, together 1.127 without tool chat.
- att8 costs little over KV4, and the rotation gives no gain in KL (these layers have no RoPE), although it lowers the attention output error.
- Differences of 0.01-0.02 in the pooled ratio are within its standard error (positions taken as independent, so the real error is larger).
- Depth, one 32,768-token Rust text (`--long 32768`, outside the gate): KV4 1.076x W4A16, KV4 + att8 1.104x, fp4x2 all + KV4 + att8 1.099x, NLL within
  +0.001. By 8192 positions the att8 ratio is 1.10 / 1.10 / 1.08 / 1.14 and that of KV4 alone 1.05 / 1.08 / 1.07 / 1.11: no extra growth from att8.
  But `e4m3(P * 256)` drops weights below 2^-18 of the running maximum, and the lost softmax mass grows with the number of keys: mean 1.1e-4, worst row
  0.9% on the sets; 3.5e-4 and 2.3% in the 32K text (sampled in every fourth chunk). **Nothing beyond 32K was tested**, nor long decodes after such a prefill.
- **fp4x2 with one global scale per token for both terms** (arithmetic of `moe_pack_fp4`, variant `fp4x2s_all`; allows one f32 accumulator): KL 0.0638,
  1.014 ± 0.006x (1.010x without tool chat), NLL +0.0007 ± 0.0006; with KV4 0.0643, 1.021 ± 0.012x (1.038x), +0.0004 ± 0.0011; with
  att8 0.0645, 1.025 ± 0.014x (1.054x), -0.0018 ± 0.0013. All pass, and the two
  scale forms do not differ beyond the noise. Per row g = amax / 2688 (1 if 0), per 16 S = e4m3(amax / 6) without floor, residual in units of g.
- Raw tables: `../hf_models/muse_glimmer_ref/kld/g2p_{A,B,C,D,F,G,H,E_rust32k}.json`, printed by `scripts/glimmer_kld_reference.py report g2p_A ...`.

### MXFP8 attention at 8K-295K keys (attention only)
`scripts/glimmer_long_attn.py`. Real Q / K / V of global layers 3, 15, 27, 39, 51 from a W4A16 forward of 294,912 tokens (alternating 8192-token blocks of
WikiText and Rust, exact f16 KV, f16 attention; NLL of the last blocks 1.68 and 0.44, so the model still works there). 256 query rows x 32 heads per layer and
position. Error = relative L2 of the attention output (before the gate) against exact attention, pooled over the five layers. KV4 as above.

| keys (text) | KV4, exact attention | exact KV, MXFP8 | KV4 + MXFP8, exact P | KV4 + MXFP8 as `nemo_fmha_fp8` | only P rounded | softmax mass rounded to 0: mean / worst |
|---|---|---|---|---|---|---|
| 32,768 (Rust) | 0.0517 | 0.0281 | 0.0595 | 0.0597 | 0.0037 | 3.1e-4 / 1.6% |
| 122,880 (wiki) | 0.0411 | 0.0250 | 0.0493 | 0.0496 | 0.0033 | 4.6e-4 / 4.1% |
| 131,072 (Rust) | 0.0357 | 0.0266 | 0.0458 | 0.0461 | 0.0034 | 9.6e-4 / 5.0% |
| 286,720 (wiki) | 0.0326 | 0.0256 | 0.0428 | 0.0430 | 0.0035 | 1.1e-3 / 8.9% |
| 294,912 (Rust) | 0.0391 | 0.0246 | 0.0478 | 0.0481 | 0.0036 | 1.1e-3 / 7.1% |

- The mass lost by `e4m3(P * 256)` grows with the number of keys, but it hardly matters: rounding P adds at most 0.0003 to the total error at every depth.
  Even in the 1.5-1.7% of (row, head) pairs that lose over 1% at ~290K, the error is 0.097-0.099 against 0.093-0.097 with exact P.
- Fixes: a power-of-two P scale per (row, 32 keys), or per (row, 64 keys) from the tile's score maximum, cuts the lost mass to ~1e-6 / 6e-6; dividing by the sum
  of the rounded P lowers the P-only error from ~0.0035 to ~0.0025. Neither changes the total by more than 0.0003. **Keep the plain recipe** (constant 2^-8, f32 row sum).
- The loss is not concentrated in diffuse rows. At ~290K its mean is 0.5-0.7e-3 for rows with fewer than 10 effective keys (exp of the entropy), 0.8-1.1e-3 for 10-100,
  1.3-1.4e-3 for 100-1000 and 1.1e-3 above; the most diffuse rows have the smallest output error (0.03 against 0.05-0.07).
- MXFP8 raises the attention error by 15% (32K) to 32% (287K) over NVFP4 KV alone; that is Q / K / V rounding. The total does not grow with depth.
  The Hadamard rotation lowers the total by 4-7% from 16K on; KL on the sets showed no gain.
- Not covered: how the error compounds over layers beyond 32K, the other 8 global layers, and decode after such a prefill.
