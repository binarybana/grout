# Muse-Glimmer-1.5-30B-NVFP4 in grout: implementation plan

Status: **done 2026-12-19** (text, images, DFlash-2, server; video deferred). Rulings and results: `src/glimmer/TODO.md`. The text below is
the draft of 2026-12-18.

Checkpoints:
- Main model: `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (ModelOpt 0.39.0 `MIXED_PRECISION`, 5 shards, 17.40 GB / 16.21 GiB, rev `10be8b0abc62`).
- Optional speculative drafter: `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`DFlash2DraftModel`, W4A16 NVFP4, 1 shard, ~1.9 GB / 1.77 GiB).
- Full-precision reference (for Phase 0 oracle / KLD attribution): `meta-models/Muse-Glimmer-1.5-30B` (BF16, 59.6 GB).

Inputs surveyed:
- `meta-models/Muse-Glimmer-1.5-30B-NVFP4`: `config.json`, `hf_quant_config.json`, `qat_quantization_spec.json`, `generation_config.json`, `processor_config.json`, `tokenizer_config.json`, `chat_template.jinja`, `model.safetensors.index.json`, and all 5 safetensors shard headers (2,778 tensors).
- `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`: `config.json` and `model.safetensors` header (153 tensors).
- `meta-models/Muse-Glimmer-1.5-30B`: `GETTING_STARTED.md` and `README.md`.
- `grout` codebase: `src/dense_fp4.rs`, `src/nemotron_decision/dequant.rs`, `oxide-kernels/src/gemv.rs`, `src/qwen4/{qsa.rs,qsa_fa.rs,sample.rs,vision_encoder.rs}`, `src/inkling/{engine.rs,simt_gemv.rs,simt_attn.rs,dspark.rs}`, `src/server/{mod.rs,template.rs,qwen_parse.rs,qwen_http.rs,qwen_worker.rs}`, `PLAN_NEMOTRON_DECISION.md`, and `PLAN_QWEN3_5.md`.

When this plan and the pinned Python reference (`transformers` `modeling_muse_glimmer.py` / `qat_quantization_spec.json`) disagree, the reference wins. Facts marked *(verify P0)* come from public docs/headers and must be confirmed against a reference run in Phase 0.

**Approach in one line:** build a dedicated dense NVFP4 engine in `src/glimmer/` on top of grout's existing Blackwell primitives (`src/dense_fp4.rs` W4A4 GEMMs, `nemotron_decision::dequant` NVFP4 dequant + cuBLAS for W4A16 prefill, `oxide-kernels` SIMT NVFP4 GEMVs for decode, and `qwen4`'s unit-scale NVFP4 KV-cache pattern), wired into `grout` and `grout-server` with a dedicated recipient/ATEM streaming parser, followed by the mixed MXFP8/NVFP4 vision tower and DFlash-2 speculative drafter.

---

## 1. The model

`MuseGlimmerForConditionalGeneration`, `model_type: "muse_glimmer"` (`text_config.model_type: "muse_glimmer_text"`, `vision_config.model_type: "muse_glimmer_vision"`). ~29.6B dense parameters (~27.8B text + ~1.8B vision).

```
Text decoder (52 layers):
  hidden_size 6656 (52 × 128), intermediate_size 19968 (156 × 128), vocab_size 202048 (3157 × 64, untied)
  max_position_embeddings 1048576 (1M)
  attn: 32 Q heads, 2 KV heads (GQA 16:1), head_dim 128, no bias, output sigmoid gate (gate_proj [4096, 6656])
  schedule: 13 × [Local, Local, Local, Global]
    - 39 local layers:  sliding_attention (window 2048), RoPE theta = 500000.0 (default)
    - 13 global layers (3, 7, 11, ..., 51): full_attention, NoPE (layer_rope_theta = 0)
  MLP: dense SwiGLU (silu(gate_proj(x)) * up_proj(x) -> down_proj)
  norms:
    - embed_norm (weightless RMSNorm, eps 1e-5) on embed_tokens output
    - perception_emb_norm (weightless RMSNorm, eps 1e-5) on vision_projection output
    - qk_norm (weightless RMSNorm, eps 1e-5) on Q and K; Q *= qk_scale_factor (3.87)
    - per-layer sandwich norms (ALL FOUR centered: (1 + w) * rms(x)):
        input_layernorm, pre_feedforward_layernorm:        rms_norm_eps  = 1e-5
        post_attention_layernorm, post_feedforward_layernorm: post_norm_eps = 1e-8
    - final language_model.norm: uncentered w * rms(x), rms_norm_eps = 1e-5
  logits: T * tanh((lm_head(h) * output_multiplier) / T)
          output_multiplier = 0.19611613513818404 (= 1 / sqrt(6656 / 256) = 1 / sqrt(26))
          final_logit_softcapping T = 20.0
  recommended sampling: temperature = 1.0, top_p = 0.95, top_k = 64
  special tokens: bos = 200000 (<|begin_of_text|>), eos = [200001 (<|end_of_text|>), 200008 (<|eot|>)],
                  eom = 200007 (<|eom|>), pad = 200018, start = 200022, message = 200023,
                  video_token_id = 200091 (<|video|>), image_token_id = 200092 (<|patch|>)
```

### 1.1 Exact text decoder layer forward math
For token ids $x$:
1. $h = \text{RMSNorm}_{\text{no\_scale}}(\text{embed\_tokens}[x], \epsilon = 10^{-5})$.
   (For multimodal inputs, visual embeddings pass through `perception_emb_norm` — identical weightless RMSNorm — and overwrite `<|patch|>` positions in $h$.)
2. For each layer $l \in 0..52$:
   - $u = \text{CenteredRMSNorm}(h, w_{\text{in}}, \epsilon = 10^{-5})$
   - $q, k, v, g = W_q u, W_k u, W_v u, W_{\text{gate}} u$ (shapes `[4096]`, `[256]`, `[256]`, `[4096]`)
   - Per-head weightless QK-RMSNorm ($\epsilon = 10^{-5}$):
     $q \leftarrow \text{RMSNorm}_{\text{no\_scale}}(q) \cdot \text{qk\_scale\_factor}$, $k \leftarrow \text{RMSNorm}_{\text{no\_scale}}(k)$.
     *(Note: folding `qk_scale_factor = 3.87` into the attention softmax scale `3.87 / sqrt(128) = 0.3420629` is mathematically equivalent because RoPE is norm-preserving, and keeps Q unit-RMS; verify bit-level equivalence in P0.)*
   - If local layer ($l \bmod 4 \ne 3$): apply RoPE ($\theta = 500000$) to $q$ and $k$. Global layers ($l \bmod 4 = 3$): NoPE.
   - Store $k$ (post `qk_norm`, post RoPE if local) and $v$ into KV cache.
   - Attention: causal sliding window (`2048`) on local layers; full causal on global layers. GQA 16:1 (32 Q / 2 KV heads, `head_dim = 128`).
   - Output gate: $a \leftarrow a \odot \sigma(g)$, then $o = W_o a$.
   - $h \leftarrow h + \text{CenteredRMSNorm}(o, w_{\text{post\_attn}}, \epsilon = 10^{-8})$.
   - $u = \text{CenteredRMSNorm}(h, w_{\text{pre\_ff}}, \epsilon = 10^{-5})$.
   - $m = W_{\text{down}}(\text{silu}(W_{\text{gate\_mlp}} u) \odot W_{\text{up}} u)$.
   - $h \leftarrow h + \text{CenteredRMSNorm}(m, w_{\text{post\_ff}}, \epsilon = 10^{-8})$.
3. Final norm & logits (last token only during prefill/decode; all `K` tokens during spec verify):
   - $h = \text{RMSNorm}(h, w_{\text{final}}, \epsilon = 10^{-5})$ (**no `+1` offset** — verify mean of `model.language_model.norm.weight` ≈ 1.0 vs layer norms ≈ 0.0 in P0).
   - $\text{logits} = 20.0 \cdot \tanh(\frac{W_{\text{lm\_head}} h \cdot 0.19611613513818404}{20.0})$.

**Load-time norm folding:** fold `+1.0` in f32 into the 4 per-layer sandwich norm weights at load time (`w_eff = 1.0 + w`), and leave `model.language_model.norm.weight` unfolded. Then all weighted RMSNorms use the same kernel (`w_eff * rms(x, eps)`), passing `eps = 1e-5` for pre/final norms and `eps = 1e-8` for post norms.

### 1.2 Quantization (`ModelOpt 0.39.0 MIXED_PRECISION`)
Verified from `config.json`, `hf_quant_config.json`, `qat_quantization_spec.json`, and all 5 safetensors headers:

| Module group | Quant algo | Safetensors tensors per linear | Shapes (text / vision) | Activations |
|---|---|---|---|---|
| Text MLP (`52 × {gate,up,down}`) | `NVFP4` (W4A4, `group_size=16`) | `.weight` (`U8`), `.weight_scale` (`F8_E4M3`), `.weight_scale_2` (`F32 []`), `.input_scale` (`F32 []`) | gate/up: `[19968, 3328]` + `[19968, 416]`; down: `[6656, 9984]` + `[6656, 1248]` | NVFP4 (checkpoint has static `input_scale`; QAT trained with dynamic per-token scale `2688 / amax`) |
| Text Attn (`52 × {q,k,v,gate,o}`) | `W4A16_NVFP4` (`group_size=16`) | `.weight` (`U8`), `.weight_scale` (`F8_E4M3`), `.weight_scale_2` (`F32 [1]`) — **no `input_scale`** | q/gate: `[4096, 3328]`; k/v: `[256, 3328]`; o: `[6656, 2048]` | Unquantized (BF16/F16) |
| `embed_tokens`, `lm_head` | `W4A16_NVFP4` (`group_size=16`) | `.weight` (`U8 [202048, 3328]`), `.weight_scale` (`F8_E4M3 [202048, 416]`), `.weight_scale_2` (`F32 [1]`) | `[202048, 6656]` logical | Gather (`embed_tokens`), unquantized (`lm_head`) |
| Vision `mlp.fc1` (`50 ×`) | `W4A16_NVFP4` (`group_size=16`) | `.weight` (`U8 [8960, 768]`), `.weight_scale` (`F8_E4M3 [8960, 96]`), `.weight_scale_2` (`F32 [1]`), `.bias` (`BF16 [8960]`) | `[8960, 1536]` logical | Unquantized |
| Vision `attn.{q,k,v,proj}`, `mlp.fc2` (`250 ×`) | `MXFP8` (`group_size=32`) | `.weight` (`F8_E4M3`), `.weight_scale_inv` (`U8` E8M0), `.bias` (`BF16`) — **no `input_scale`** | attn: `[1536, 1536]` + `[1536, 48]`; fc2: `[1536, 8960]` + `[1536, 280]` | Unquantized (or dynamic MXFP8) |
| Norms, `patch_embedding`, `position_embedding_table`, `vision_adapter.{fc1,fc2}`, `vision_projection` | Unquantized | `BF16` | various (75.1M params total) | Unquantized |

Key facts from `qat_quantization_spec.json` and header inspection:
- `weight_scale_2` is stored as `amax / 2688.0` (standard ModelOpt convention, matching `src/dense_fp4.rs` and `src/nemotron_decision/dequant.rs` — **note** `weight_scale_2` is scalar `[]` on MLP and 1-element `[1]` on W4A16 modules; loader must accept both).
- `weight_scale_2` is **shared** across `[q_proj, k_proj, v_proj, gate_proj]` and across `[mlp.gate_proj, mlp.up_proj]`! That means we can **fuse `q|k|v|gate` (`[8704, 6656]`) and `gate|up` (`[39936, 6656]`)** at load time with a single `weight_scale_2` (assert equality at load time; fall back to separate if ever unequal)!
- **Static vs dynamic MLP activation scales:** `qat_quantization_spec.json` notes that QAT trained MLP inputs with dynamic per-token scales (`2688 / clamp(row_amax, 1e-12)`), while the serving package also provides calibrated static `input_scale` for standard ModelOpt W4A4 kernels (`src/dense_fp4.rs`). Phase 0/1 will measure KLD of both (static `input_scale` vs dynamic per-token vs W4A16) against the BF16 reference.
- **KV cache quantization:** `kv_cache_quant_algo` is `null` in `config.json` (BF16 default), but the model was QAT-trained for **NVFP4 global KV** on the 13 global NoPE layers: `fp4_e2m1`, block size 16 along `head_dim`, `fp8_e4m3fn` block scales, **unit global scale = 1.0 (no dynamic global scale)**, placed post `qk_norm` for K and post `v_proj` for V. The 39 SWA-2048 layers always stay BF16/F16.
- **Dimension divisibility check for `dense_fp4.rs`:**
  - `K % 128 == 0` holds for EVERY text and vision linear (`6656 = 52×128`, `19968 = 156×128`, `4096 = 32×128`, `1536 = 12×128`, `8960 = 70×128`).
  - `N % 128 == 0` holds for every text linear EXCEPT `lm_head` (`202048 = 3157 × 64`, divisible by 64, not 128 — `lm_head` is W4A16 anyway, and only computes 1 row in decode or `K` rows in verify).

### 1.3 Vision tower (Perception Encoder, ViT-G/14)
- 50 layers, `hidden_size = 1536`, `intermediate_size = 8960`, `num_attention_heads = 16` (`head_dim = 96`), `gelu`, `layer_norm_eps = 1e-5`, `patch_size = 14`, `patch_temporal = 2`, `merge_size = 2`.
- `patch_embedder.patch_embedding.weight`: `BF16 [1536, 1176]` (`14 × 14 × 3 × 2 = 1176`; for single images, the frame is duplicated along the temporal axis `2`, as in Qwen3-VL / Qwen4).
- `position_embedding_table.weight`: `BF16 [1024, 1536]` (`32 × 32` grid) with **row-major `ij` bilinear interpolation** (`use_ij_pos_encoding: true`, critical for non-square images!).
- `ln_pre` → 50 transformer blocks (`norm1` → attention with 2D RoPE `theta = 10000`, 3:1 `window_attention` / `full_attention` with layers 48=window, 49=full → `norm2` → `fc1` (W4A16_NVFP4) → `gelu` → `fc2` (MXFP8)) → `ln_post`.
- Spatial 2×2 merge (`1536 × 4 = 6144`) → `vision_adapter.fc1 [4096, 6144]` → `gelu` → `vision_adapter.fc2 [4096, 4096]` → `vision_projection [6656, 4096]` → `perception_emb_norm` (weightless RMSNorm, `eps = 1e-5`).
- Image preprocessing (`processor_config.json`): RGB, rescale `1/255`, normalize `mean = [0.5, 0.5, 0.5]`, `std = [0.5, 0.5, 0.5]`, `max_image_tokens = 4096`, `resample = 1` (LANCZOS/bilinear — verify exact PIL enum & smart-resize math in P0).
- Video (`video_compression_ratio = 4`, `fps = 2.0`, `max_video_frame_tokens = 256`, `num_frames = 600`): deferred to Later (§4).

### 1.4 DFlash-2 speculative drafter (`Muse-Glimmer-1.5-30B-NVFP4-assistant`)
- `DFlash2DraftModel` (`model_type: "qwen3"`), 5 layers, `hidden_size = 6656`, `intermediate_size = 19968`, `num_attention_heads = 32`, `num_key_value_heads = 8`, `head_dim = 128`, `sliding_window = 2048` on all 5 layers, `is_causal = false` (block-bidirectional over the 16-token draft block + causal into context KV).
- `dflash_config`: `block_size = 16` (1 anchor + 15 masked tokens with `mask_token_id = 201818`), `target_layer_ids = [1, 13, 25, 37, 49]`, `conv_kernel_size = 2`, `conv_group_size = 16`, `selector_rank = 256`, `selector_top_k = 16`.
- Target hidden taps: 5 layers concatenated (`[5 × 6656 = 33280]`) → `fc` (`W4A16_NVFP4 [6656, 16640]` U8) → `hidden_norm` (`BF16 [6656]`) → projected into draft context KV.
- Shares frozen target `embed_tokens` (**bypassing `embed_norm`** — verify in P0!) and target `lm_head`.
- Per draft layer: `input_layernorm`, `attention_conv` (`base_kernel [2, 2, 6656]`, `kernel_projection [1664, 6656]` BF16), `self_attn` (`W4A16_NVFP4` `q/k/v/o` + `q_norm/k_norm [128]` BF16), `post_attention_layernorm`, `mlp_conv`, `mlp` (`W4A16_NVFP4` SwiGLU).
- `candidate_selector`: `hidden_projection [256, 6656]`, `predecessor_codebook [202048, 256]`, `successor_codebook [202048, 256]` (all BF16). Traces a coherent 15-token draft sequence left-to-right over top-16 unary logits.
- **Precision pitfall:** upstream DFlash-2 docs warn that running `attention_conv.finish` / `mlp_conv.finish` in FP16 can overflow/NaN; keep draft residual stream, norms, and convs in **F32** (or BF16).

### 1.5 Chat template, tokenizer & tool-calling protocol
- BPE tokenizer (`tokenizer.json`, 200,000 BPE + 2,048 special tokens).
- `chat_template.jinja` features:
  - System prompt builder with `cutoff_date` (`2026-02-28`), `current_date` (`strftime_now('%Y-%m-%d')`), `reasoning_effort` (`low`: 8, `medium`: 32, `high`: 256, `xhigh`: 512; default `xhigh`), tool definitions (including deferred/namespace tools), JSON schema `response_format`, and valid recipients list.
  - Message framing: `<|start|>role<|message|>...<|eot|>` (or `<|eom|>` between consecutive messages of the same role).
  - Assistant turns use explicit recipients:
    - `<|start|>assistant to=self<|message|>...<|eom|>` → `reasoning_content`
    - `<|start|>assistant to=commentary<|message|>...<|eom|>` → intermediate user-visible text
    - `<|start|>assistant to=<tool_name><|message|><atem:function_calls>\n<atem:invoke name="...">\n<atem:parameter name="...">...</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>/<|eot|>` → OpenAI `tool_calls`
    - `<|start|>assistant to=user<|message|>...<|eot|>` → final assistant response
  - **Minijinja compatibility to verify in P0:** `chat_template.jinja` uses `strftime_now`, `unique(case_sensitive=true)`, `sort(case_sensitive=true)`, and `is sameas false`. `src/server/template.rs` already handles `tojson`, `raise_exception`, and `{% generation %}`, and will likely need small extensions for `strftime_now` and `case_sensitive` kwargs (or a verified golden-test pass against `transformers` `apply_chat_template`).

### 1.6 Memory budget on RTX 5090 (32 GB = 29.8 GiB)
Every figure in binary GiB/MiB (1 GiB = 1024³ B):

| Component | Size (GiB) | Notes |
|---|---|---|
| Text MLP weights (52 × `{gate\|up, down}`, NVFP4) | 10.86 | 9.65 GiB U8 codes + 1.21 GiB E4M3 scales |
| Text Attn weights (52 × `{q\|k\|v\|gate, o}`, NVFP4) | 2.32 | 2.06 GiB U8 codes + 0.26 GiB E4M3 scales |
| `embed_tokens` (NVFP4) | 0.70 | Optional: can host-gather from mmap to save 0.70 GiB |
| `lm_head` (NVFP4) | 0.70 | Resident on GPU for decode GEMV |
| Text norms (209 × 6656 f32) | 0.005 | Folded `+1` for per-layer sandwich norms |
| **Subtotal text weights** | **14.58** | (13.88 GiB if `embed_tokens` host-gathered) |
| Local SWA-2048 KV rings (39 layers, F16/BF16, 2 KV heads) | 0.076 | Fixed 78 MiB regardless of `--max-seq-len` |
| Global NoPE KV (13 layers, 2 KV heads, F16) | 13.0 KiB/tok | 64K: 0.81 GiB · 128K: 1.62 GiB · 256K: 3.25 GiB |
| Global NoPE KV (13 layers, 2 KV heads, **NVFP4 unit-scale**) | **3.66 KiB/tok** | 128K: 0.46 GiB · 256K: 0.91 GiB · 512K: 1.83 GiB · **1M: 3.66 GiB** |
| Prefill scratch + W4A16 dequant staging (`C = 2048`) | ~0.70 | Residual f32 (52 MiB), MLP/attn scratch (~0.5 GiB), 1-layer attn f16 staging (110 MiB) |
| Vision tower (50-layer ViT-G/14, MXFP8 + W4A16_NVFP4) | 1.62 | Lazy-loaded on first image / `--image` flag |
| DFlash-2 drafter (`-assistant`, 5 layers + selector) | 1.77 | Optional; auto-enabled when it fits next to `--max-seq-len` |
| CUDA context + cuBLAS workspace + JIT reserve | ~1.50 | Measured on 5090 in Qwen4/Nemotron |

**Totals on RTX 5090 (29.8 GiB total, ~26–28 GiB usable):**
- Text + 128K F16 KV: **~18.5 GiB** (comfortable).
- Text + Vision + DFlash-2 + 256K NVFP4 KV: **~21.2 GiB**.
- Text + Vision + DFlash-2 + **1M NVFP4 KV**: **~23.9 GiB** (fits on a single 32 GB RTX 5090!).

### 1.7 Throughput roofs on RTX 5090 (`sm_120`, 1.79 TB/s HBM)
- **Decode (batch 1, no speculation):**
  - Weight traffic per token: `10.86 + 2.32 + 0.70 = 13.88 GiB` (**14.90 GB/tok**).
  - HBM bandwidth roof: `1790 / 14.90` = **120 tok/s** (target at 75–82% BW efficiency: **~90–98 tok/s**).
  - Global KV traffic at 128K context (NVFP4): `0.46 GiB = 0.49 GB/tok` (~3% overhead vs weights).
- **Decode with DFlash-2 (`block_size = 16`):**
  - Weight traffic per round (16-token draft + 16-token verify): `~1.5 + 14.9 = 16.4 GB` (~9.2 ms BW floor).
  - At typical DFlash-2 acceptance `τ ≈ 4–7` tokens/round: **~350–600 tok/s** (limited by launch/attention overhead and verify GEMM efficiency at `M = 16`).
- **Prefill (`chunk = 2048`, short context):**
  - MLP FLOPs: `52 × 3 × 2 × 6656 × 19968 = 41.47 GFLOP/tok` on NVFP4 tensor cores (~800 TF/s measured in `dense_fp4.rs`) → **~0.052 ms/tok**.
  - Attention linear FLOPs: `52 × 2 × (8704 + 4096) × 6656 = 8.86 GFLOP/tok` on FP16 cuBLAS (~210 TF/s) → **~0.042 ms/tok**.
  - Attention FLOPs: 39 SWA-2048 layers (constant cost past 2K) + 13 global layers (only 1/4 of depth).
  - Combined short-context prefill roof: **~8,000–10,000 tok/s**.

---

## 2. Decisions for the user (CHECKPOINT 0)

### (a) Code layout. Recommend: new `src/glimmer/` module + arms in `grout` and `grout-server`.
- New `src/glimmer/` with `config.rs`, `weights.rs`, `kernels.rs`, `attn.rs`, `engine.rs`, `sample.rs`, `vision.rs`, `vision_encoder.rs`, `dflash.rs`.
- Dispatch `"muse_glimmer"` / `"muse_glimmer_text"` in `src/main.rs` and `src/server_main.rs` (matching the Qwen4 pattern: separate engine and server worker `src/server/glimmer_{parse,worker,http}.rs`, no cross-model trait).
- Shared new kernels live in shared modules: `src/dense_fp4.rs` (if dynamic per-token NVFP4 quant or MXFP8 GEMM is added) and `oxide-kernels/src/gemv.rs` (dense NVFP4 W4A16 GEMV + small-M verify GEMM).
- Rejected: folding into `Qwen3Engine` (f16-only, no NVFP4, no SWA/NoPE/gated-attn) or `Qwen4Engine` (GDN/MoE/HC/QSA-specific).

### (b) Linear execution strategy. Recommend: native W4A4 for MLP prefill + staged W4A16 cuBLAS for Attn prefill + SIMT W4A16 GEMV for decode.
- **Prefill (`M >= 16`):**
  - MLP (`gate|up`, `down`): `src/dense_fp4.rs` `gemm_nvfp4` (W4A4 block-scaled MMA, ~800 TF/s). Start with the checkpoint's static `input_scale`; add dynamic per-token scale if Phase 0/1 KLD shows static `input_scale` degrades quality beyond the QAT budget.
  - Attention (`q|k|v|gate`, `o`) and `lm_head`: dequantize one layer's NVFP4 weights into a single reusable ~110 MiB f16/bf16 staging buffer (using `nemotron_decision::dequant::nvfp4_to_f16`), then call cuBLAS `gemm_f16_f32out` (with `beta = 1.0` where applicable). Costs <0.1 ms/layer at 1.79 TB/s, uses 0 permanent f16 weight VRAM, and gives exact W4A16 precision.
- **Decode (`M = 1`) and Verify (`M = 2..16`) — MUST use the same arithmetic:**
  - All linears (MLP + Attn + `lm_head`): **W4A16 NVFP4** in both decode (`M = 1`) and verify (`M = 2..16`) so the target distribution is identical across plain decode and speculative verification (required for the greedy token-identical gate and sampled `spec_dist_chi2.py` rejection-sampling test).
  - Decode (`M = 1`): whole-SIMT weight-streaming NVFP4 W4A16 GEMV in `oxide-kernels/src/gemv.rs` (extending the existing `FMT_NVFP4` MoE path to dense `[N, K]` matrices + fused `silu_mul` / `beta=1` variants), with cuTile fallback when `--no-default-features`.
  - Verify (`M = 2..16`): small-M W4A16 NVFP4 MMA kernel in `oxide-kernels/` (dequantizing NVFP4 in registers to f16 + `mma.sync` f16×f16→f32, following `oxide-kernels/src/q8d.rs` / `moe_mma.rs`). At `M = 16`, verify is still HBM-bandwidth-bound on RTX 5090 (11.66 GB MLP weights → 6.5 ms BW floor vs 3.1 ms FP16 tensor-core compute), so W4A16 matches W4A4 speed while avoiding both cuTile's slow `BM = 16` block-scaled MMA tiles and activation quantization error.
  - *Alternative (W4A4 everywhere):* quantize MLP activations to NVFP4 in `M = 1` decode as well (fused into `pre_ff_norm` / `silu_mul`) so prefill, decode, and verify all share W4A4. Consider only if Phase 0 KLD shows W4A4 is closer to the QAT target than W4A16.
- Rejected: permanently dequantizing any weights to f16 at load (would exceed 32 GB VRAM: 28B × 2B = 56 GB).

### (c) KV cache format. Recommend: hybrid — F16/BF16 SWA-2048 rings + F16 global first, then unit-scale NVFP4 global as default.
- 39 local layers: fixed-size circular ring buffers (`[2, 2048, 128]` per layer, 78 MiB total across all 39 layers), always F16 (or BF16 if §2d requires it).
- 13 global NoPE layers: implement F16 first in Phase 1 (exact baseline), then add unit-scale NVFP4 (`group_size = 16`, E4M3 block scales, global scale = 1.0, matching `qat_quantization_spec.json` and `qwen4/qsa.rs::nvfp4_encode`) in Phase 2 as the default (`--kv-dtype f16|nvfp4`, env `GROUT_GLIMMER_KV`).
- Supports `--max-seq-len auto` (up to 1M with NVFP4 KV).

### (d) Activation precision. Recommend: F32 residual stream + F16 activations/KV (gated by Phase 0 dynamic-range check; BF16 fallback if overflow found).
- Matches `grout`'s entire cuTile/cuBLAS/oxide stack (f32 residual stream & norms, f16 GEMM operands & KV).
- Phase 0 explicitly records max abs values of every activation tensor (pre-norm, Q/K/V, gate, SwiGLU intermediate, post-norm, logits) on reference prompts. Because `embed_norm` and `qk_norm` normalize to unit RMS and `dense_silu_mul_quant_nvfp4` computes SwiGLU in f32, f16 is expected to be safe for the text model; if any tensor approaches 65504, switch that buffer to BF16.
- DFlash-2 drafter (Phase 5): keep residual stream, norms, and `GroupedDynamicCausalConv` strictly in **F32** (never F16).

### (e) Scope & milestone order. Recommend: 5 gated phases (Text eager → Fast decode + NVFP4 KV → Server → Vision images → DFlash-2), video deferred.
- Text + server + images + DFlash-2 cover the full local coding/agentic workflow on RTX 5090.
- Video input (`MuseGlimmerVideoProcessor`, `ffmpeg` decoding, `video_compression_ratio = 4`) is out of scope for v1 and tracked under Later.

---

## 3. Reusable `grout` components vs new code

| Subsystem | Existing in `grout` | Needed for Muse Glimmer 1.5 |
|---|---|---|
| NVFP4 W4A4 prefill GEMM + quantizers | `src/dense_fp4.rs` (`Nvfp4Weight`, `gemm_nvfp4`, `silu_mul_quantize_nvfp4`, `rms_quantize_nvfp4`) | Add `H = 6656` variant to `rms_quantize_nvfp4` (if fused); optionally add dynamic per-token scale quantizer if P0 KLD requires it; autotune `dense_fp4_tuned.rs` for `(6656, 19968)` shapes |
| NVFP4 load-time / staging dequant | `src/nemotron_decision/dequant.rs` (`nvfp4_to_f16`, host reference `nvfp4_row_host`) | Reuse directly (move/re-export or call via `nemotron_decision::dequant`), plus MXFP8 (`e4m3 × e8m0`) dequant for vision tower |
| Dense W4A16 NVFP4 decode GEMV | `oxide-kernels/src/gemv.rs` (has `FMT_NVFP4` for MoE experts, `ldg_nc_v4`, PDL) | New dense `gemv_nvfp4_l{8,16,32}` (+ small-M verify kernel) in `oxide-kernels/src/gemv.rs`, plus cuTile fallback in `src/glimmer/kernels.rs` |
| cuBLAS f16→f32 GEMM | `src/cublas.rs` (`gemm_f16_f32out_raw`, `beta = 1.0`) | Reuse directly for W4A16 attention prefill & vision tower |
| Prefill & decode attention | `src/kernels.rs` (`fmha_prefill_causal_mapped`), `src/qwen4/qsa.rs` (`nvfp4_encode` unit-scale), `oxide-kernels/src/attn.rs` (`attn_decode_i8`, `attn_decode_f16`) | New `src/glimmer/attn.rs` + oxide decode kernel for GQA 16:1 (`head_dim = 128`, 32Q/2KV), SWA-2048 ring buffer, NoPE global NVFP4 KV cache, and fused sigmoid output gate |
| Norms, RoPE, Softcap | `src/kernels.rs`, `src/qwen4/dense.rs` | Small cuTile/oxide kernels in `src/glimmer/kernels.rs`: weightless RMSNorm (`embed_norm`, `perception_emb_norm`, `qk_norm`), `add + centered_rms_norm` (two eps: `1e-5` / `1e-8`), RoPE `theta = 500000` (local layers only), `output_multiplier + tanh(20)` softcap |
| Device sampler | `src/qwen4/sample.rs` (device top-k/top-p/min-p + Gumbel-max, `SAMPLE_K_MAX = 32`) | Generalize/clone for `VOCAB = 202048` and `SAMPLE_K_MAX = 64` (recommended `top_k = 64`) |
| Weight loader / HF cache | `src/hf_cache.rs`, `src/inkling/upload.rs` (pinned streaming) | New `src/glimmer/weights.rs`: mmap 5 shards, fuse `q|k|v|gate` and `gate|up` (asserting shared `weight_scale_2`), fold `+1` into sandwich norms, keep `embed_tokens` NVFP4 (GPU or host-gather) |
| Server & chat template | `src/server/{api.rs,template.rs,http.rs,image.rs,qwen_worker.rs,qwen_parse.rs}` | Extend `template.rs` (`strftime_now`, `case_sensitive` on `sort`/`unique`, `sameas` if missing); add `src/server/glimmer_{parse,worker,http}.rs` for recipient headers + `<atem:function_calls>` + `reasoning_effort` |
| Vision encoder | `src/qwen4/vision_encoder.rs`, `src/server/image.rs` | New `src/glimmer/vision.rs` & `vision_encoder.rs`: `patch_size = 14`, `temporal = 2`, `use_ij_pos_encoding`, `head_dim = 96` (padded to 128 for `fmha` as Qwen4 does for 72→128!), 3:1 window/full attention, MXFP8 + W4A16_NVFP4 weights, `vision_adapter` + `vision_projection` + `perception_emb_norm` |
| Speculative decoding | `src/inkling/{dspark.rs,draft_policy.rs}`, `src/qwen4/{engine_spec.rs,engine_verify.rs}` | New `src/glimmer/dflash.rs`: 5-layer `DFlash2DraftModel` (`GroupedDynamicCausalConv`, `CandidateSelector`, `block_size = 16`), exact rejection sampling & prefix rollback |

---

## 4. Phased implementation plan, gates & checkpoints

Conventions: as `PLAN_NEMOTRON_DECISION.md`:
- `jj` workspaces per agent, changes described `glimmer P<n> <area>: ...`, no bookmarks.
- Build outside the GPU lock; run GPU tests/benchmarks under `scripts/gpu-run`.
- Python reference scripts: check `free -g` first and run one >8 GB job at a time (`flock /tmp/ram.lock`).
- Large checkpoints/dumps go under `../hf_models/`, never `/tmp`.
- cuTile rules: pass variable lengths as `f32` (`hint_free`), ping-pong read+written tensors, fresh `ExecutionContext` per prefill chunk.

### Phase 0: References, inventory & dynamic-range audit (~0.5–1 day, no engine code)
1. Download `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (and `-assistant`) into `../hf_models/muse_glimmer_1_5_nvfp4{,_assistant}` via `grout-download`.
2. Inspect `transformers` `modeling_muse_glimmer.py`, `image_processing_muse_glimmer.py`, and `sglang` PR #59492 / `vllm` PR #75696 to record exact verified formulas in `src/glimmer/REFERENCE.md`:
   - Confirm `language_model.norm.weight` mean ≈ 1.0 (uncentered) vs per-layer sandwich norms ≈ 0.0 (centered `+1`).
   - Confirm `qk_norm` + `qk_scale_factor` vs folded softmax scale (`3.87 / sqrt(128)`), and whether `qk_norm` happens before RoPE and before NVFP4 KV quantization.
   - Confirm `embed_tokens` NVFP4 dequantization + `embed_norm` order (and that DFlash-2 bypasses `embed_norm`).
   - Confirm exact `vision_tower` window-attention partitioning, 2D RoPE layout, `ij` position-embedding interpolation (`align_corners`, `antialias`), and `MuseGlimmerImageProcessor` smart-resize rounding.
   - Confirm exact `DFlash2DraftModel` forward math (`fc` concat order of `target_layer_ids = [1, 13, 25, 37, 49]`, `GroupedDynamicCausalConv` channel grouping & `prepare`/`finish` formulas, `CandidateSelector` tie-breaking).
3. Write `scripts/glimmer_reference.py` (uv PEP 723): runs the NVFP4 checkpoint (dequantized W4A16 + emulated W4A4 static/dynamic MLP modes) on 2–3 short reference prompts (including a prompt > 2048 tokens to exercise SWA-2048 boundary!), dumping:
   - token IDs, post-`embed_norm` hidden states, per-layer hidden states (layers 0, 1, 3, 25, 51), final logits, and greedy next-16 tokens;
   - **activation max-abs audit** per op (to verify f16 safety for §2d).
4. Write `scripts/glimmer_kld_reference.py`: teacher-forced top-k logprobs reference comparing:
   - BF16 (or W4A16 NVFP4) baseline,
   - W4A4 static `input_scale` MLP vs W4A4 dynamic per-token MLP,
   - F16 global KV vs unit-scale NVFP4 global KV.
5. Write `scripts/glimmer_chat_reference.py`: golden test cases from `transformers` `apply_chat_template` (plain chat, `reasoning_effort` levels, tools, namespaces/deferred tools, parallel tool calls, images, `response_format`), identifying any `minijinja` gaps in `src/server/template.rs`.

### Phase 1: Text decoder — config, loader & eager forward (~2 days)
Can split into two parallel agents after `config.rs` lands: Agent A (loader + norms + MLP) and Agent B (attention + engine + CLI).
1. `src/glimmer/config.rs`: parse `MuseGlimmerConfig` (`text_config`, `vision_config`, `quantization_config`). Validate supported invariants (`head_dim == 128`, `K % 128 == 0`, `group_size == 16`, `layer_types` ∈ `{sliding_attention, full_attention}`, `layer_rope_theta` matches local/global).
2. `src/glimmer/weights.rs`:
   - Stream-load all 5 shards via `memmap2` + pinned staging; read per-module quantization from `quantization_config` (accepting scalar `[]` and `[1]` for `weight_scale_2`).
   - Fuse `[q, k, v, gate]` (`[8704, 6656]`) and `[gate, up]` (`[39936, 6656]`) after asserting identical `weight_scale_2` (and `input_scale` for `[gate, up]`).
   - Fold `+1.0` in f32 into the 4 per-layer sandwich norms; keep `language_model.norm` unfolded.
   - Keep `embed_tokens` and `lm_head` in native NVFP4; write a fast NVFP4 row-gather + `embed_norm` kernel (GPU gather or host-gather option).
3. `src/glimmer/kernels.rs`:
   - Weightless RMSNorm (`embed_norm`, `qk_norm`), weighted RMSNorm (`eps = 1e-5` and `1e-8`), fused `post_norm + residual_add + next_pre_norm` (f32 residual stream).
   - RoPE (`theta = 500000`, `head_dim = 128`, local layers only) fused with `qk_norm` + KV cache write.
   - Gated attention epilogue (`attn_out * sigmoid(gate)`).
   - Logit post-processing (`output_multiplier` + `tanh` softcap `20.0`).
   - Unit tests (`tests/glimmer_kernels.rs`) against host f32 references.
4. `src/glimmer/attn.rs`:
   - Prefill: chunked causal FMHA (`head_dim = 128`, GQA 16:1) supporting both **SWA-2048 ring** (39 local layers, masking `pos_q - pos_k >= 2048`) and **global full causal** (13 global layers, F16 KV first).
   - Decode (eager baseline): split-K GQA 16:1 attention over F16 SWA ring and F16 global KV.
5. `src/glimmer/engine.rs`:
   - Prefill (`chunk = 2048` default): MLP via `dense_fp4::gemm_nvfp4` (static `input_scale` or dynamic per-token per Phase 0); Attention via per-layer NVFP4→F16 staging dequant (`nemotron_decision::dequant::nvfp4_to_f16`) + cuBLAS `gemm_f16_f32out`; `lm_head` last-token NVFP4→F16 + GEMV.
   - Decode (eager baseline): cuTile W4A16 NVFP4 GEMV fallback (before Phase 2 SIMT GEMV).
   - Greedy + sampled (`temperature`, `top_p`, `top_k`, `min_p`, `seed`) generation.
6. `src/main.rs`: add `"muse_glimmer"` / `"muse_glimmer_text"` dispatch arm + `--kv-dtype` / `--reasoning-effort` / `--prefill-chunk`.
- **Gate 1a (layer parity):** `tests/glimmer_reference.rs` matches Phase 0 per-layer hidden states and logits (including across the 2048-token SWA boundary) within tolerance, and greedy tokens match reference.
- **Gate 1b (KLD):** `examples/glimmer_kld.rs` passes KL-divergence and top-1 agreement gates against `glimmer_kld_reference.py` in both prefill and decode modes.
- **CHECKPOINT A:** review static vs dynamic MLP `input_scale` KLD, f16 vs bf16 dynamic range, and `GROUT_MEMLOG` peak VRAM before optimizing decode.

### Phase 2: Fast decode, SIMT NVFP4 GEMV, CUDA graphs & hybrid NVFP4 KV cache (~2–3 days)
Can parallelize: Agent A (SIMT NVFP4 GEMV + decode glue in `oxide-kernels/`) and Agent B (NVFP4 global KV cache + CUDA graph capture).
1. **SIMT dense NVFP4 W4A16 GEMV (`oxide-kernels/src/gemv.rs` + `src/glimmer/simt_gemv.rs`):**
   - Weight-streaming MMVQ-style `gemv_nvfp4_l{8,16,32}` reading 16-byte non-caching chunks (`ldg_nc_v4`), E2M1 unpack + E4M3 block scale + `weight_scale_2` × f16 activation → f32 accumulate.
   - Variants for: plain output, fused `gate|up` → SwiGLU (`silu(gate) * up`), and `beta = 1` / post-norm residual integration.
   - Small-M (`M = 2..16`) NVFP4 W4A16 GEMM for Phase 5 DFlash-2 verification.
   - PDL (`griddepcontrol.wait`) overlapping initial weight loads with the previous kernel.
   - Parity test (`tests/glimmer_simt_gemv.rs`) vs cuTile/host reference; microbenchmark targeting ≥75% of RTX 5090 1.79 TB/s roof.
2. **SIMT decode glue (`oxide-kernels/src/glimmer.rs`):**
   - Fuse per-layer decode glue (`post_attn_norm + residual_add + pre_ff_norm`, `post_ff_norm + residual_add + next_input_norm`, `qk_norm + rope + kv_write`, `attn_gate`) to cut launch count from ~15/layer to ~7–8/layer.
3. **Hybrid NVFP4 global KV cache (`src/glimmer/attn.rs` + `oxide-kernels/src/attn.rs`):**
   - Unit-scale NVFP4 KV encode/decode on the 13 global NoPE layers (`group_size = 16`, E4M3 block scales, global scale = `1.0`, matching `qat_quantization_spec.json` and `qwen4/qsa.rs::nvfp4_encode`).
   - 39 local SWA-2048 layers stay F16 circular rings (78 MiB).
   - Both prefill (`qsa_fa`-style token-blocked tile kernel reading NVFP4 global KV) and decode (SIMT `attn_decode_nvfp4_gqa16` split-K).
   - Wire `--kv-dtype f16|nvfp4` (default `nvfp4`) and `--max-seq-len auto` (up to 1M).
4. **Device sampler (`src/glimmer/sample.rs`):**
   - Port `qwen4/sample.rs` for `VOCAB = 202048` and `SAMPLE_K_MAX = 64` (so default `top_k = 64, top_p = 0.95, T = 1.0` runs fully on-device inside the decode CUDA graph with 4-byte UVA token readback).
5. **CUDA graph capture & `jit_prewarm`:**
   - Capture the 52-layer decode step + device sampler as a single CUDA graph driven by `StepParams` (matching `Qwen4Engine` / `InklingEngine`).
   - Wire `src/jit_prewarm.rs` for fast cold starts.
- **Gate 2a (accuracy):** NVFP4 KV KLD vs F16 KV passes gate at short (2K) and long (32K+) context; CUDA-graph decode matches eager decode deterministically.
- **Gate 2b (performance & memory):** benchmark (`benchmarks/src/bin/glimmer_bench.rs`) hits ≥85–95 tok/s raw decode at short context, ≥7,000 tok/s short prefill, and `GROUT_MEMLOG` verifies 256K+ (and 1M text-only) fits in 32 GB.
- **CHECKPOINT B:** review decode t/s, prefill t/s, NVFP4 KV KLD, and VRAM headroom.

### Phase 3: `grout-server` integration (~1–1.5 days)
1. **`src/server/template.rs`:** add any missing Jinja2 helpers identified in Phase 0 (`strftime_now`, `case_sensitive` kwarg on `sort`/`unique`, `sameas` test); gate with `glimmer_chat_reference.py` golden cases in `cargo test --lib server::`.
2. **`src/server/glimmer_parse.rs`:** streaming state-machine parser for Muse Glimmer 1.5's recipient protocol:
   - Splits `<|start|>assistant to=self<|message|>...<|eom|>` → `reasoning_content` delta;
   - `to=commentary` and `to=user` → `content` delta;
   - `to=<tool_name>` with `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>` → OpenAI `tool_calls` (with JSON coercion for non-string parameter values per schema / template rules, and regex/state-machine tolerance for unescaped XML as specified in the template).
   - Unit tests covering streaming chunk boundaries, multi-line parameters, parallel tool calls across consecutive `<|eom|>` messages, and malformed tool blocks.
3. **`src/server/glimmer_worker.rs` & `glimmer_http.rs`:**
   - Single-GPU worker thread with append-only prefix caching (snapshot/restore SWA ring offsets + global KV length — simpler than Inkling/Qwen4 because there is no GDN/conv state!).
   - Request handling: `reasoning_effort` (`low`/`medium`/`high`/`xhigh`, default `xhigh`), sampling defaults (`temperature = 1.0`, `top_p = 0.95`, `top_k = 64`), `tools`, `response_format`, stop tokens (`200001`, `200008`).
   - Dispatch `"muse_glimmer"` in `src/server_main.rs`.
- **Gate 3:** `cargo test --lib server::` passes all golden template & parser tests; end-to-end streaming OpenAI `/v1/chat/completions` test (reasoning + multi-turn tool call + prefix resume) passes against live `grout-server`.

### Phase 4: Vision encoder — images (~2 days)
1. **`src/glimmer/vision.rs`:** CPU image preprocessing (`MuseGlimmerImageProcessor`: RGB, smart resize respecting `patch_size = 14`, `merge_size = 2`, `max_image_tokens = 4096`, rescale + normalize `mean = std = 0.5`, temporal duplication `2`, 2D `ij` position-embedding interpolation indices, window-attention partition metadata, 2D RoPE tables). Unit tests against `transformers` `MuseGlimmerImageProcessor` outputs.
2. **`src/glimmer/vision_encoder.rs`:**
   - Lazy-load shard 5 vision weights (~1.62 GiB):
     - `mlp.fc1` (`W4A16_NVFP4`) and `attn.{q,k,v,proj}` / `mlp.fc2` (`MXFP8`: `F8_E4M3` × `U8` E8M0 `weight_scale_inv` per 32) — dequantize per layer into a tiny reusable f16 staging buffer (~27 MiB for `[8960, 1536]`) + cuBLAS `gemm_f16_f32out` + BF16 bias.
     - `patch_embedding`, `ln_pre`, `ln_post`, `norm1/2`, `vision_adapter.{fc1,fc2}`, `vision_projection` in f16/f32.
   - Attention: pad `head_dim = 96` → `128` (zero-padded lanes, same proven pattern as `src/qwen4/vision_encoder.rs` for 72→128) to reuse `fmha_prefill_causal_mapped` (`CAUSAL = 0`) for both `window_attention` (batched per window) and `full_attention`!
   - Spatial 2×2 merge → `vision_adapter` (`gelu`) → `vision_projection` → `perception_emb_norm` (weightless RMSNorm, `eps = 1e-5`) → scatter into text `inputs_embeds` at `<|patch|>` (`200092`) token positions.
3. Wire `--image` in `src/main.rs` and `image_url` data URLs in `src/server/glimmer_http.rs` (reusing `src/server/image.rs`).
- **Gate 4:** `tests/glimmer_vision.rs` matches `scripts/glimmer_vision_reference.py` post-`perception_emb_norm` embeddings on both square and non-square images (explicitly verifying `use_ij_pos_encoding`), and end-to-end multimodal prompt produces coherent answers.

### Phase 5: DFlash-2 speculative decoding (~2–3 days)
1. **`src/glimmer/dflash.rs`:**
   - Load `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`--draft-model` or auto-detected sibling directory; opt-out via `--no-mtp`).
   - Target model captures hidden-state taps at layers `[1, 13, 25, 37, 49]` during prefill/verify into a small ring buffer, projects `[5 × 6656] → [6656]` via `fc` (`W4A16_NVFP4`) + `hidden_norm`, and writes draft context KV (5 layers × 8 KV heads × `sliding_window = 2048` = 40 MiB fixed!).
   - Draft forward over `block_size = 16` tokens (1 anchor + 15 `mask_token_id = 201818`), using target `embed_tokens` **without `embed_norm`**:
     - Per layer (in **F32** residual stream to avoid FP16 overflow): `input_layernorm` → `GroupedDynamicCausalConv::prepare` → block-bidirectional attention (attending to draft context KV + the 16-token block) → `attention_conv::finish` + residual → `post_attention_layernorm` → `mlp_conv::prepare` → SwiGLU MLP (`W4A16_NVFP4`) → `mlp_conv::finish` + residual.
     - Final `norm` → target `lm_head` (16 rows) → `CandidateSelector` (`hidden_projection`, `predecessor_codebook`, `successor_codebook`, `selector_top_k = 16`, `selector_rank = 256`) tracing 15 coherent draft tokens left-to-right.
   - Target verify pass (`M = 16`): runs target model over `[anchor, d_1..d_15]` using the **same W4A16 NVFP4 arithmetic as `M = 1` decode** (small-M W4A16 MMA kernel in `oxide-kernels/` for both MLP and Attn — never mixing W4A4 verify with W4A16 decode), applies exact rejection sampling (greedy or sampled with seeded Gumbel/uniform, reusing `src/qwen4/engine_verify.rs` / `src/inkling/draft_policy.rs` patterns), and rolls back SWA ring + global KV length to the accepted count.
   - Capture draft + verify steps in CUDA graphs.
- **Gate 5:**
  - Draft logits & candidate-selector sequence match `scripts/glimmer_dflash_reference.py` (`tests/glimmer_dflash.rs`).
  - Speculative greedy output is **token-identical** to plain greedy decode; sampled output passes chi-squared distribution check (`scripts/spec_dist_chi2.py`) and `--deterministic` reproducibility.
  - Benchmark measures acceptance length `τ` and net speedup (target ≥2.5–4× over plain decode, i.e., **~250–400+ tok/s** on RTX 5090).

### Later (out of scope for initial plan)
- **Video input:** `MuseGlimmerVideoProcessor` (`ffmpeg` frame extraction, `fps = 2.0`, `video_compression_ratio = 4`, `<|vid_start|>`/`<|vid_frame_separator|>`/`<|vid_end|>`).
- **`Muse-Glimmer-1.5-30B-INT4` checkpoint:** asymmetric INT4 `group_size = 256` + dynamic INT8 activations (primarily for pre-Blackwell / Apple Silicon; NVFP4 is strictly better in both speed and quality on RTX 5090).
- **W4A4 dynamic per-token activation quantization** for MLP if Phase 0 shows static `input_scale` is already within KLD budget (otherwise promoted into Phase 1).

---

## 5. Risks & open questions to resolve in Phase 0

1. **Static vs dynamic MLP `input_scale` KLD:** `qat_quantization_spec.json` notes QAT used dynamic per-token activation scales while the ModelOpt checkpoint exports static calibrated `input_scale`. If static `input_scale` hurts KLD on coding/agentic prompts, implement dynamic per-token scale in `dense_fp4.rs` (one row-amax reduction fused into `rms_quantize_nvfp4` / `silu_mul_quantize_nvfp4`, and per-row `alpha[m]` in `dense_gemm_nvfp4`).
2. **F16 dynamic range on text activations:** verify no intermediate exceeds ±65504 on long/adversarial prompts; if any does, use BF16 for that tensor.
3. **`qk_scale_factor` folding vs explicit Q scaling:** confirm folding `3.87 / sqrt(128)` into softmax scale matches `transformers` (especially with NVFP4 K quantization).
4. **SWA-2048 ring + prefix cache interaction:** verify exact sliding-window inclusion boundary (`pos_q - pos_k < 2048` vs `<= 2048`) and ensure prefix-cache rollback / truncation restores valid ring entries for the 39 local layers (either by keeping a small snapshot or recomputing the last ≤2048 tokens on rollback if the ring wrapped past the resume point).
5. **Minijinja template parity:** verify `chat_template.jinja` renders byte-identically to `transformers` across all tool/namespace/reasoning-effort edge cases.
6. **DFlash-2 `embed_norm` bypass & `lm_head` scaling:** verify whether DFlash-2 applies `output_multiplier` / `final_logit_softcapping` to draft unary logits before `CandidateSelector`, and whether `fc` takes pre-norm or post-norm hidden states from `target_layer_ids`.
