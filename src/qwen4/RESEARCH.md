# Qwen4-35B-A3B: research notes for a from-scratch grout port

Written 2026-12-05 (model released 2026-12-04). Every number here was read from the files or pages cited.
None of it comes from memory. No weights were downloaded; tensor shapes come from safetensors/GGUF
headers fetched with HTTP Range requests.

Primary sources:
- Model card and config: https://huggingface.co/Qwen/Qwen4-35B-A3B (`config.json`, `generation_config.json`,
  `model.safetensors.index.json`, `tokenizer_config.json`, `tokenizer-compat/chat_template.jinja`, `README-tokenizer.md`)
- FP8 checkpoint: https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8
- Reference implementation: transformers `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`
  (https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py),
  generated from `qwen4_exp` (the Qwen3.8-Flash-Next architecture). Masks live in `masking_utils.py`
  (`build_attention_mask_from_topk`, `create_compression_mask`).
- llama.cpp: `src/models/qwen4exp.cpp` and `conversion/qwen4exp.py` on master. Qwen4 support was added by
  https://github.com/ggml-org/llama.cpp/pull/33626, which added only small changes to the existing `qwen4exp` arch.
- vLLM: `vllm/models/qwen4_exp/{common,nvidia}/…` (MTP: `nvidia/mtp.py`, NVFP4 KV: `nvidia/ops/qsa_nvfp4.py`),
  recipe `recipes/models/Qwen/Qwen4-35B-A3B.yaml`.
- SGLang: `python/sglang/srt/models/qwen4_exp.py`, `qwen4_exp_mtp.py`.
- Unsloth: https://unsloth.ai/docs/models/qwen4 (markdown at `…/qwen4.md`), https://unsloth.ai/docs/models/mtp,
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF (+ `engram/README.md`).
- HF blog: https://huggingface.co/blog/qwen4

---

## 1. Headline

Qwen4-35B-A3B is a 40-layer hybrid MoE built on the Qwen3.5 GDN layers, with four new pieces:

1. **Layout**: 10 × [3 × (Gated DeltaNet → MoE), 1 × (Qwen Sparse Attention → MoE)]. This is the Qwen3-Next/3.5 3:1
   pattern, but each full-attention layer is now **QSA**, a sparse attention layer. A small MQA "indexer"
   mean-pools its keys in groups of 4 tokens and scores the groups. Each query picks the top 512 groups (2048 tokens)
   plus the ≤3 tokens of its own unfinished group. It then runs ordinary gated GQA attention over those tokens.
2. **Hyper-connections** in place of every layer norm (the "Gated Residual"). The residual is 4 streams × 2048 = 8192
   wide. Before each block, a gated low-rank mixer collapses the 4 normed streams into one 2048 input. The block output
   is added back to each stream with a learned per-stream weight in (0, 2). The final norm is also a mixer. There is
   **no `input_layernorm`, `post_attention_layernorm` or `model.norm`** anywhere.
3. **PLE / "engram"**: a 20.48B-parameter hashed n-gram embedding table (160,003,584 rows × 128, bf16 41 GB) read at
   **decoder layer index 1** (the 2nd layer). Each token gathers 16 rows: 8 bigram hashes and 8 trigram hashes. The
   result is gated into each residual stream and passed through a dilated short conv. Every engine keeps this table
   in host RAM or on SSD.
4. **MTP**: one QSA+MoE layer with its own 256 experts. It reads the trunk's 8192-wide residual before the final mixer
   and is "trained with multi-steps", so it can be chained for depth 2-3.

Also: a Qwen3-VL ViT vision tower (27 layers, no deepstack), interleaved M-RoPE (theta 1e7, rotary dim 64 of 256),
vocab 248320 (Qwen3.5 BPE vocabulary), untied embeddings, 1,048,576 native context, and a model trained with
**QAT for an NVFP4 KV cache** (vLLM recipe).

---

## 2. Repos and files

| repo | what | size |
|---|---|---|
| `Qwen/Qwen4-35B-A3B` | BF16 reference, 33 shards, `Qwen4MoeForConditionalGeneration`, model_type `qwen4_moe` | 113.65 GB (56.8B params incl. table) |
| `Qwen/Qwen4-35B-A3B-FP8` | official FP8 (block FP8; the n-gram table is FP8 too) | ~56 GB; vLLM: "39.7 GB model and 20.5 GB N-gram table" |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | ModelOpt: routed experts NVFP4 W4A4 gs16 (main 40 layers), n-gram table FP8 E4M3 + scalar F32 scale, **everything else BF16, byte-identical to the source, incl. MTP (its experts stay BF16) and vision** | 46.9 GB, 11 shards |
| `local-inference-lab/Qwen4-35B-A3B-NVFP4` | ModelOpt mixed: experts NVFP4 gs16; GDN in/out projections + QSA q/k/v/o **MXFP8** (e4m3 + u8 e8m0 per 32); table FP8 (BF16[1] scale); rest BF16; MTP experts BF16 | 45.7 GB ("23.4 GiB GPU weights + 19.1 GiB FP8 PLE") |
| `unsloth/Qwen4-35B-A3B-GGUF` | Dynamic v3.1 GGUFs, arch `qwen4exp`; every quant = 2 files, file 2 = engram table | see §9 |
| `unsloth/Qwen4-35B-A3B-MLX-4bit` | MLX, text only, no MTP | 34.0 GB |
| `ggml-org/Qwen4-35B-A3B-GGUF` | Q4_K_M / Q6_K / Q8_0 | – |
| `bartowski/Qwen4-35B-A3B-GGUF`, `turboderp/Qwen4-35B-A3B-exl3`, `mlx-community/*` | community quants | – |

Other files in the Qwen repo: `tiktoken.model` (4.8 MB) and `tokenization_qwen4.py` / `encoding_qwen4.py`
(the reference tokenizer + chat encoder, `trust_remote_code`). `tokenizer-compat/` holds a conventional
`tokenizer.json` + Jinja template. `processing_qwen4.py`, `preprocessor_config.json`, `video_preprocessor_config.json`.
There is **no `tokenizer.json` at the repo root**.

---

## 3. Exact config (text_config of `Qwen/Qwen4-35B-A3B/config.json`)

```
architectures            Qwen4MoeForConditionalGeneration   transformers_version 5.26.0.dev0
hidden_size              2048
num_hidden_layers        40
layer_types              [lin,lin,lin,full] × 10   (full at layers 3,7,…,39; full_attention_interval 4)
vocab_size               248320          tie_word_embeddings false
max_position_embeddings  1048576
rms_norm_eps             1e-6            hidden_act silu
bos/eos/pad (text cfg)   bos=eos=248044 (<|endoftext|>), pad null
dtype                    bfloat16        mamba_ssm_dtype float32

# QSA (full_attention layers)
num_attention_heads 16, num_key_value_heads 2, head_dim 256, attention_bias false
output gate: q_proj emits [q|gate] per head (8192 = 16 × 256 × 2)
rope_parameters: rope_type default, rope_theta 1e7, partial_rotary_factor 0.25 (→ 64 rotary dims),
                 mrope_interleaved true, mrope_section [11,11,10]
indexer_n_heads 4, indexer_kv_heads 1, indexer_head_dim 128, indexer_budget 2048 (tokens),
indexer_compress_ratio 4  (→ 512 groups)

# Gated DeltaNet (linear_attention layers)
linear_num_key_heads 16, linear_num_value_heads 32, linear_key_head_dim 128, linear_value_head_dim 128,
linear_conv_kernel_dim 4, output_gate_type "sigmoid"   ← differs from Qwen3-Next/3.5 (silu)

# MoE (every layer)
num_experts 256, num_experts_per_tok 8, moe_intermediate_size 512,
shared_expert_intermediate_size 512, norm_topk_prob (class default) true, router_aux_loss_coef 0.001

# Hyper-connections
hc_count 4, hc_lowrank 256   (class default is 320; the config says 256)

# PLE / n-gram embedding
ple_layer_ids [2]  (ONE-indexed → decoder layer index 1), ple_embed_dim 2048, ple_conv_kernel_size 4,
ngram_size 3, heads_per_ngram 8 (→ 16 heads × 128 dims), ngram_vocab_size_base 10_000_000,
make_ngram_vocab_size_divisible_by 512, split_ngram_parts 128, seed (class default) 1234

# MTP
mtp_num_hidden_layers 1, mtp: {hybrid true, layer_types ["full_attention"], rope_theta 1e7,
mtp_use_hidden_state_from_layer null}, mtp_use_dedicated_embeddings false

# top level
image_token_id 248056, video_token_id 248057, vision_start 248053, vision_end 248054
vision_config: depth 27, hidden 1152, heads 16, intermediate 4304, gelu_pytorch_tanh, patch 16,
temporal_patch 2, spatial_merge 2, out_hidden_size 2048, num_position_embeddings 2304 (48×48),
deepstack_visual_indexes []
```

`generation_config.json`: `do_sample true, temperature 1.0, top_k 20, top_p 0.95, eos_token_id [248046, 248044],
pad 248044, bos 248044`.

Parameter census from the BF16 headers (my tally):

| part | params | bf16 GB |
|---|---:|---:|
| routed experts (40 layers) | 32.212 B | 64.42 |
| n-gram table | 20.480 B | 40.96 |
| GDN (30 layers) | 1.012 B | 2.02 |
| MTP experts | 0.805 B | 1.61 |
| lm_head | 0.509 B | 1.02 |
| embed_tokens | 0.509 B | 1.02 |
| vision | 0.447 B | 0.89 |
| hyper-connections (81 mixers + final) | 0.343 B | 0.69 |
| QSA q/k/v/o (10) | 0.273 B | 0.55 |
| shared experts | 0.126 B | 0.25 |
| MTP non-expert | 0.053 B | 0.11 |
| PLE dense (key/value proj, norms, conv) | 0.021 B | 0.04 |
| routers | 0.021 B | 0.04 |
| QSA indexers | 0.013 B | 0.03 |

The "2B MTP" on the card ≈ MTP 0.86B + the shared embedding 1.02B. Active per token: ≈1.0B routed + ~2.3B dense
(GDN 1.0B, lm_head 0.5B, HC 0.34B, QSA 0.27B, shared 0.13B) ≈ 3.3B. The HF blog says ~3.8B.
**For decode, the dense weights cost more bytes than the active experts** (see §10).

---

## 4. Tensor inventory (BF16 checkpoint; `[out, in]` for linears)

Prefix `model.language_model.` unless noted. All BF16 except the I64 hash constants.

Global:
```
embed_tokens.weight                               [248320, 2048]
lm_head.weight (no prefix)                        [248320, 2048]   (untied)
hyper_connection_mixer.hc_norm.weight             [8192]           (final mixer = output norm)
hyper_connection_mixer.input_mix_weight_down.weight [256, 8192]
hyper_connection_mixer.input_mix_weight_up.weight   [8192, 256]
```
Every layer N (0..39):
```
attn_hyper_connection.hc_norm.weight              [8192]
attn_hyper_connection.input_mix_weight_down.weight [256, 8192]
attn_hyper_connection.input_mix_weight_up.weight   [8192, 256]
attn_hyper_connection.block_inject_weight.weight  [4, 8192]
mlp_hyper_connection.{same four}
mlp.gate.weight                                   [256, 2048]       router
mlp.experts.gate_up_proj                          [256, 1024, 2048] rows 0..511 = gate, 512..1023 = up
mlp.experts.down_proj                             [256, 2048, 512]
mlp.shared_expert.gate_proj.weight / up_proj      [512, 2048]
mlp.shared_expert.down_proj.weight                [2048, 512]
mlp.shared_expert_gate.weight                     [1, 2048]
```
GDN layers (30; N % 4 != 3):
```
linear_attn.in_proj_qkv.weight  [8192, 2048]   rows: q(16×128) | k(16×128) | v(32×128)
linear_attn.in_proj_z.weight    [4096, 2048]
linear_attn.in_proj_b.weight    [32, 2048]
linear_attn.in_proj_a.weight    [32, 2048]
linear_attn.conv1d.weight       [8192, 1, 4]   depthwise over the qkv channels
linear_attn.dt_bias             [32]
linear_attn.A_log               [32]
linear_attn.norm.weight         [128]          gated RMSNorm, plain weight (NOT 1+w)
linear_attn.out_proj.weight     [2048, 4096]
```
QSA layers (10; N = 3,7,…,39):
```
self_attn.q_proj.weight   [8192, 2048]   per head: [q(256) | gate(256)] interleaved by head
self_attn.k_proj.weight   [512, 2048]
self_attn.v_proj.weight   [512, 2048]
self_attn.o_proj.weight   [2048, 4096]
self_attn.q_norm.weight   [256]   self_attn.k_norm.weight [256]
self_attn.indexer.index_qk_proj.weight [640, 2048]   rows: q 4×128 | k 1×128
self_attn.indexer.q_layernorm.weight   [128]
self_attn.indexer.k_layernorm.weight   [128]
```
PLE (layer 1 only):
```
layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight [1250028, 128]  (concat by index = 160,003,584 rows)
layers.1.ple.ple_embedding.layer_multipliers   I64 [3]  = [23703573157769, 20109073645365, 8052911324071]
layers.1.ple.ple_embedding.ngram_heads_offsets I64 [16] = [0, 10000019, 20000098, 30000201, 40000322, 50000461,
        60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
layers.1.ple.ple_embedding.ngram_heads_vocab_sizes I64 [16] = [10000019, 10000079, 10000103, 10000121, 10000139,
        10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
layers.1.ple.key_proj.weight   [8192, 2048]
layers.1.ple.value_proj.weight [2048, 2048]
layers.1.ple.norm_key.weight / norm_query.weight / norm_conv.weight [8192]  (grouped per 2048, 1+w)
layers.1.ple.conv1d.weight     [8192, 1, 4]   (dilation 3)
```
(I checked that the multipliers reproduce from seed 1234 with the splitmix64 recipe in `_build_layer_multipliers`.
The vocab sizes are the 16 primes after 10,000,000 - 1. Read the constants from the checkpoint and do not round them
through f32. The llama.cpp converter has a comment about exactly that.)

MTP (prefix `mtp.`):
```
fc_embedding.weight [2048, 2048]   fc_hidden.weight [2048, 2048]
pre_fc_norm_embedding.weight [2048]   pre_fc_norm_hidden.weight [8192]  (ONE RMS over all 8192, 1+w)
hyper_connection_mixer.{hc_norm [8192], input_mix_weight_down [256,8192], input_mix_weight_up [8192,256]}
layers.0.{attn,mlp}_hyper_connection.*  (as above)
layers.0.self_attn.* incl. indexer (as a QSA layer)
layers.0.mlp.experts.gate_up_proj [256,1024,2048], down_proj [256,2048,512], gate, shared_expert*, shared_expert_gate
```
No MTP lm_head or embedding: the MTP layer shares `embed_tokens` and `lm_head`.

Vision (`model.visual.`): `patch_embed.proj` Conv3d [1152,3,2,16,16] + bias; `pos_embed.weight` [2304,1152];
27 × `blocks.N.{norm1,norm2 (LayerNorm w+b), attn.qkv [3456,1152]+b, attn.proj [1152,1152]+b, mlp.linear_fc1 [4304,1152]+b,
mlp.linear_fc2 [1152,4304]+b}`; `merger.{norm LN 1152, linear_fc1 [4608,4608]+b, linear_fc2 [2048,4608]+b}`.

NVFP4 repos (RadixArk / local-inference-lab), per expert e (separate gate/up, not fused):
```
layers.N.mlp.experts.e.{gate_proj,up_proj}.weight        U8 [512, 1024]   (2 E2M1 per byte)
layers.N.mlp.experts.e.{gate_proj,up_proj}.weight_scale  F8_E4M3 [512, 128]  (one per 16)
layers.N.mlp.experts.e.down_proj.weight                  U8 [2048, 256]
layers.N.mlp.experts.e.down_proj.weight_scale            F8_E4M3 [2048, 32]
*.weight_scale_2  F32 []  (global)     *.input_scale F32 [] (static activation scale for W4A4)
ngram_embedding.shard_S.weight  F8_E4M3 [1250028,128] + ngram_embedding.weight_scale (F32[1] RadixArk, BF16[1] LIL)
```
These use the same ModelOpt NVFP4 convention grout already loads for Inkling: e2m1 × e4m3 × fp32 global.
local-inference-lab dense MXFP8: `weight` F8_E4M3 [out,in] + `weight_scale` U8 (e8m0) [out, in/32]. QSA k/v also carry
`k_scale`/`v_scale` F32.

---

## 5. Forward pass (from the transformers reference, checked against llama.cpp/vLLM/SGLang)

### 5.1 Norm conventions
- `RMSNorm(x; w)` (`Qwen4MoeTextRMSNorm`): computed in fp32 as `x * rsqrt(mean(x²) + 1e-6) * (1 + w)`, then cast
  back. It is **zero-centred (1+w)**. Used for hc_norm, q_norm, k_norm, indexer q/k norms, PLE norms and the MTP
  pre_fc norms. The llama.cpp converter folds +1 into the weights.
- Grouped variant (`group_size=2048`): an 8192 vector is normed as 4 independent 2048 slices, then each slice is scaled
  by its own 2048 piece of the 8192 gamma.
- GDN output norm (`RMSNormGated`): `y = w * rmsnorm(x) ; y *= sigmoid(z)`. The weight is plain (init ones), per
  128-dim head, fp32 math, and the activation is **sigmoid** (`output_gate_type`). llama.cpp: "the one numerical
  difference from Qwen3.5's GDN: sigmoid output gate, not silu".

### 5.2 Top level
```
ids: [T]
e = embed_tokens[ids]                         # [T, 2048]
X = repeat(e, 4)                              # [T, 4, 2048] = 8192-wide residual, 4 identical copies
for l in 0..39:
    if l == 1: X += PLE(X, ids)               # §5.6
    m, inj = HC_pre(X, attn_hc[l])            # §5.3
    y = GDN(m) if l%4 != 3 else QSA(m)        # §5.4 / §5.5
    X = X + inj[:, :, None] * y[:, None, :]   # per-stream scaled add
    m, inj = HC_pre(X, mlp_hc[l])
    y = MoE(m)                                # §5.7
    X = X + inj[:, :, None] * y[:, None, :]
H_mtp = X                                     # 8192-wide, fed to MTP
out = HC_final(X)                             # mixer without inject; this IS the final norm
logits = lm_head(out)                         # [T, 248320]
```

### 5.3 Hyper-connection mixer (`Qwen4MoeTextGatedResidual`, hc=4, rank 256)
```
xn   = grouped_rmsnorm(X, hc_norm)                         # [T, 8192]
lo   = silu( W_down(xn) / 4 )                              # [T, 256]   (W_down [256,8192])
g    = sigmoid( W_up(lo) )                                 # [T, 8192]  (W_up [8192,256])
mix  = mean_over_s( g[s] * xn[s] )                         # [T, 2048]  (s = 4 streams)
inj  = 2 * sigmoid( W_inject(xn) / 4 )                     # [T, 4]     (W_inject [4,8192]); absent in final mixer
```
The add-back uses the **un-normed** X, as in §5.2. llama.cpp fuses `W_down` and `W_inject` into one [260, 8192] matmul
(`hc_*_down_inject`). Per mixer that is a [8192→260] GEMV, a [256→8192] GEMV and elementwise work: 81 mixers per
token, plus 2 in MTP.

### 5.4 Gated DeltaNet (Qwen3.5 GDN, output gate = sigmoid)
```
qkv = in_proj_qkv(m)            # [T, 8192]
z   = in_proj_z(m)              # [T, 32, 128]
b   = in_proj_b(m); a = in_proj_a(m)     # [T, 32] each
qkv = silu( causal_depthwise_conv1d(qkv, conv1d.weight, k=4) )   # state = last 3 inputs (pre-conv) per channel
q,k,v = split(qkv, [2048, 2048, 4096]) → q,k [T,16,128], v [T,32,128]
beta = sigmoid(b)
g    = -exp(A_log) * softplus(a + dt_bias)        # fp32; log-decay per v-head
q,k  = l2norm(q), l2norm(k)  (eps 1e-6, over 128); q *= 128^-0.5
GQA: qk head h serves v heads 2h, 2h+1 (repeat_interleave)
per v-head recurrence (state S [128_k, 128_v], fp32):
    S = S * exp(g_t)
    kv = S^T k_t ;  delta = beta_t * (v_t - kv)
    S = S + k_t ⊗ delta
    o_t = S^T q_t
o = RMSNormGated(o, z)  per head (w * rms(o) * sigmoid(z))
y = out_proj(o.reshape(T, 4096))
```
Prefill uses the chunked delta rule (chunk 64 in the reference). State per layer: 32×128×128 fp32 = 2 MiB, plus conv
state 3×8192. The config says `mamba_ssm_dtype float32`; the SGLang command in the HF blog uses `--mamba-ssm-dtype
bfloat16` to save memory. Keep fp32 unless KL says otherwise.

### 5.5 QSA: Qwen Sparse Attention (gated GQA + group indexer)
Main path:
```
qg = q_proj(m).view(T, 16, 512);  q = qg[..., :256];  gate = qg[..., 256:]   # per-head interleave
q = rmsnorm(q, q_norm)   (per head 256, 1+w)
k = rmsnorm(k_proj(m).view(T,2,256), k_norm);  v = v_proj(m).view(T,2,256)
rope(q, k) on dims [0:64) only, NeoX rotate_half within those 64 (pairs i, i+32), dims 64..255 untouched
store k (post-RoPE), v in the KV cache (all positions are kept; sparsity is in compute, not memory)
sel = INDEXER(m, positions)          # ≤ 2048 + 3 token indices per query
o = softmax( q·k_sel / 16 ) v_sel    # scale 256^-0.5, GQA 8 q-heads per kv-head
o = o.reshape(T, 4096) * sigmoid(gate.reshape(T, 4096))
y = o_proj(o)
```
RoPE: `inv_freq[j] = 1e7^(-2j/64)`, j = 0..31. With interleaved M-RoPE, frequency j takes the T position when j%3==0,
H when j%3==1 and j<33, and W when j%3==2 and j<30 (otherwise T). For text, T=H=W=pos, so it is plain RoPE. Vision
tokens use Qwen3-VL 3D positions (`get_rope_index`).

Indexer (`Qwen4MoeTextQSAIndexer`; one per QSA layer, also in MTP):
```
qk  = index_qk_proj(m)                     # [T, 640]
iq  = rmsnorm(qk[:, :512].view(T,4,128), q_layernorm) ; iq = rope(iq) (same cos/sin, first 64 dims)
ik  = qk[:, 512:]                           # [T,128] RAW (no norm, no rope) per token
groups of 4 consecutive tokens (by valid-token count from sequence start):
    pooled_k[g] = rope( rmsnorm( mean(ik[4g .. 4g+3]) , k_layernorm ), pos = position of the group's FIRST token )
score[t, g] = sum_{h<4} relu( iq[t,h] · pooled_k[g] ) / sqrt(128)       # unweighted heads
visible groups: complete groups only, i.e. g < floor(count_t / 4), where count_t = #tokens ≤ t
pick top-(2048/4 = 512) groups by score → expand to their 4 tokens each
tail: the tokens of t's own incomplete group up to t (≤ 3 tokens, incl. t itself) are always added
```
Notes:
- With ≤ 512 complete groups (context < ~2048) every group is chosen, so attention is dense.
- **Edge case**: when t closes a group (count_t % 4 == 0), the tail is empty and t's own group competes in top-k like
  any other. t can then miss attending to itself. That is the reference behaviour, and llama.cpp mirrors it.
- Cache per QSA layer: K, V for every position, plus one pooled indexer key per complete group (32 values per token).
  The partial-group sum also has to persist. llama.cpp keeps raw + pooled keys per cell; HF keeps cos/sin of the group
  start in the tail.
- Prefill cost of the indexer is O(T²/4 × 4 heads × 128). At 1M tokens that is ~1.3e17 MAC. The scores run at
  [T × T/4] granularity, then top-512 per row. llama.cpp uses its "lightning indexer" op with all head weights = 1/√128.

### 5.6 PLE / engram (layer index 1, before its attn mixer)
N-gram ids (`Qwen4MoeTextNGramEmbedding`); all integer math in i64/u64. No overflow: multiplier × 248320 < 2^63.
```
s0 = tok[t], s1 = tok[t-1], s2 = tok[t-2]
  - before sequence start → EOS (248044 = <|endoftext|>; NOT <|im_end|>)
  - looking back never crosses an EOS: once a lookback hits an EOS, it and everything earlier read as EOS
  - padding positions → EOS; image/video placeholder positions keep the <|image_pad|> id (248056)
    (llama.cpp writes `ple.image_token_id` for embeddings-only batches)
bigram  = (s0*m0) XOR (s1*m1)
trigram = (s0*m0) XOR (s1*m1) XOR (s2*m2)
heads 0..7 : row = bigram  % V[h] + OFF[h]       heads 8..15: row = trigram % V[h] + OFF[h]
emb = concat_h table[row_h]                       # [T, 16×128 = 2048]
```
Gating and conv (`Qwen4MoeTextPLELayer`):
```
key   = grouped_rmsnorm( key_proj(emb), norm_key ).view(T,4,2048)     # key_proj 2048→8192
val   = value_proj(emb)                                               # 2048→2048
qry   = grouped_rmsnorm( X, norm_query ).view(T,4,2048)
s     = sum(key*qry, -1) / sqrt(2048)                                  # [T,4]
s     = sign(s) * sqrt(max(|s|, 1e-6))
gv    = sigmoid(s)[..., None] * val[:, None, :]                        # [T,4,2048] → flat 8192
gvn   = grouped_rmsnorm(gv, norm_conv)
out   = gv + silu( dilated_causal_depthwise_conv(gvn; k=4, dilation=3) )   # taps at t-9, t-6, t-3, t
X    += out
```
State: the last 9 `gvn` rows (8192 each) and the last 2 token ids. Both need rollback on speculative rejects.

The **table must be gathered before layer 1 runs**, so in decode the sampled token id has to reach whoever does the
gather. If the table lives on the host, every step pays a GPU→host→GPU round trip before layer 1, unless the GPU reads
pinned host memory directly. llama.cpp gathers on the CPU (`-ot per_layer_token_embd=CPU`, mmap from SSD). vLLM has
`host_staged_embedding.py`. Per token the gather is 16 rows = 4 KiB bf16 / 2 KiB fp8 / ~1.1 KiB IQ4_NL.

### 5.7 MoE (same as Qwen3-Next/3.5)
```
logits = router(m)                           # [T,256]
p = softmax(logits, fp32); top8 = topk(p, 8); w = top8 / sum(top8)   (norm_topk_prob)
routed = Σ_i w_i * down_e( silu(gate_e m) * up_e m )        # gate/up = rows [0:512] / [512:1024] of gate_up_proj
shared = sigmoid( shared_expert_gate(m) ) * down_s( silu(gate_s m) * up_s m )
y = routed + shared
```
Unlike Inkling's sigmoid+bias router, this is softmax-then-topk with renormalisation. There is a shared expert, and
grout has no shared-expert path yet.

### 5.8 MTP (one draft layer; not in transformers, which ignores `mtp.*`; from SGLang/vLLM/llama.cpp)
Inputs at draft position i: H (8192, the target's pre-final-mixer residual at position i, or the previous draft step's
MTP residual) and the embedding of the next token x_{i+1}.
```
eh  = fc_embedding( rmsnorm(embed[x_{i+1}], pre_fc_norm_embedding) )        # [2048]
hn  = rmsnorm(H, pre_fc_norm_hidden)            # ONE RMS over all 8192 (not grouped), 1+w
X   = eh[None,:] + fc_hidden( hn.view(4,2048) ) # fc_hidden shared across the 4 streams → [4,2048]
X   = QSA+MoE decoder layer with hyper-connections on X (own KV + indexer cache, no PLE)
H'  = X                                          # fed to the next draft step
logits = lm_head( HC_final_mtp(X) )              # mtp.hyper_connection_mixer
```
llama.cpp folds this into `eh_proj = cat([fc_embedding, fc_hidden], dim=1)` applied to `[enorm(e); hnorm(h)_s]`
per stream. The MTP layer has its own KV cache for all positions (≈ +10% KV). vLLM's
`index_share_for_mtp_iteration: true` runs the indexer top-k once at MTP step 0 and reuses it for later draft steps.

Acceptance (Unsloth, greedy, UD-Q4_K_XL): **~0.89 at depth 1, 0.68 at depth 2, 0.48-0.51 at depth 3**. Speedup
~1.2-1.3x in llama.cpp. vLLM/SGLang recipes use 2-3 draft tokens.

### 5.9 Vision
llama.cpp calls it "an unmodified Qwen3-VL ViT": 27 pre-LN blocks, LayerNorm with bias, fused qkv with bias,
gelu_tanh MLP, 2D axial RoPE over the full head dim (72), learned 48×48 `pos_embed` interpolated to the grid,
16×16 patches, temporal patch 2, 2×2 merge → `merger` (LN 1152 → reshape 4608 → fc1 → exact GELU → fc2 → 2048).
`deepstack_visual_indexes` is empty, so there are no deepstack injections. Image tokens are `<|vision_start|><|image_pad|>…<|vision_end|>`.
Processor: mean/std 0.5, `min/max` pixels from `size` {shortest_edge 65536, longest_edge 16777216}.

---

## 6. Differences vs models grout already has

| feature | Qwen3-MoE | Qwen3-Next / Qwen3.5 | Inkling (grout) | **Qwen4-35B-A3B** |
|---|---|---|---|---|
| residual | plain + pre-RMSNorm | plain + (1+w) RMSNorm | plain | **4-stream hyper-connections, no layer norms, final mixer = norm** |
| attention layers | all full | 3 GDN : 1 full gated attn | sliding/global + conv | 3 GDN : 1 **QSA** (gated GQA over indexer-selected 2048+3 tokens) |
| GDN output gate | – | silu(z) | – | **sigmoid(z)** |
| GDN heads | – | 16 qk / 32 v ×128 (3.5-35B) | – | 16 qk / 32 v ×128, separate in_proj_qkv / in_proj_z (Qwen3.5 layout, not Next's interleaved qkvz) |
| full-attn heads | | 16q/2kv ×256, output gate | | same 16q/2kv ×256 + output gate + q/k norm |
| RoPE | full | partial 25%, M-RoPE interleaved (3.5) | none | partial 64/256, interleaved M-RoPE [11,11,10], theta **1e7** |
| MoE | 128 experts top-8, no shared | 512/256 experts top-10/8 + shared | 128 top-8 sigmoid, no shared | **256 experts top-8 softmax + 1 sigmoid-gated shared**, inter 512 |
| extra embeddings | – | – | – | **20.5B hashed n-gram table at layer 1** |
| MTP | – | 1 layer | DSpark drafter | 1 QSA+MoE layer on the 8192 residual, multi-step trained |
| KV | – | bf16 | int8 global | QAT **NVFP4** K/V (+ FP8 indexer cache in vLLM) |
| vocab | 151936 | 248320 | – | 248320, untied |

---

## 7. Tokenizer and chat template

- Same BPE vocabulary as Qwen3.5. The reference is a **tiktoken** tokenizer (`tiktoken.model` +
  `tokenization_qwen4.py`); `tokenizer-compat/tokenizer.json` has `"ignore_merges": true`. llama.cpp maps
  `tokenizer.ggml.pre = "qwen4"` to the Qwen3.5 pre-tokenizer + `ignore_merges = true`, `clean_spaces = false`.
  Pre-tokenize regex (from `tokenizer_config.json`):
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
- Special ids: 248044 `<|endoftext|>` (pad; the PLE reset token), 248045 `<|im_start|>`, 248046 `<|im_end|>` (eos
  for chat), 248053/248054 vision start/end, 248055 `<|vision_pad|>`, 248056 `<|image_pad|>`, 248057 `<|video_pad|>`,
  248058/248059 `<tool_call>`/`</tool_call>`, 248066/248067 `<tool_response>`/`</tool_response>`, 248068/248069
  `<think>`/`</think>`, 248070-248076 audio/tts. fim tokens 248060-248065 are non-special.
- **Anti-injection**: the reference encoder tokenizes message text with `allow_special=false`, so `<think>` typed by a
  user becomes ordinary text tokens (` <`, `think`, `>`). Jinja + HF tokenizer gives different ids (`<th`, `ink`). The
  Qwen card recommends the reference tokenizer. The engine should tokenize text and control tokens separately.
- Template (compat Jinja):
  ```
  <|im_start|>system\nReasoning effort is set to {xhigh|high|low|off}.[\n\n# Tools … <tools>…</tools> … format]<|im_end|>\n
  (a user-supplied system message is a SEPARATE <|im_start|>system block after this one)
  <|im_start|>user\n{content}<|im_end|>\n
  <|im_start|>assistant\n<think>{reasoning}</think>{content}{tool_calls}<|im_end|>\n
  <|im_start|>tool\n{content}\n<|im_end|>\n
  generation prompt: <|im_start|>assistant\n<think>            (effort off: <|im_start|>assistant\n<think></think>)
  ```
  No newline after `<think>`. `preserve_thinking` defaults to **true** (past reasoning is kept in history; with false,
  reasoning survives only from the last user turn on). `enable_thinking=false` ≡ `reasoning_effort="off"`. Default effort
  is `high`. Tool call format:
  `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>`.
- Stop on 248046 (and 248044).

---

## 8. Sampling defaults (Qwen card = Unsloth, verbatim)

| | Thinking | Non-thinking |
|---|---:|---:|
| temperature | 1.0 | 0.7 |
| top_p | 0.95 | 0.80 |
| top_k | 20 | 20 |
| min_p | 0.0 | 0.0 |
| presence_penalty | 0.0 | 1.5 |
| repetition_penalty | 1.0 | 1.0 |

- Qwen: "you can adjust the presence_penalty parameter between 0 and 2 to reduce endless repetition. However, using a
  higher value may occasionally result in language mixing and a slight decrease in model performance."
- Unsloth: "When using smaller quants like UD-IQ1_S, UD-IQ1_M and UD-IQ2_XXS, set `min_p=0.01` and use a
  `presence_penalty=1.5` … We found smaller quants to sometimes loop."
- Output length: "Reasoning Content: 262,144 tokens. Final Response: 131,072 tokens."
- Long video: set `longest_edge` 469762048 in `video_preprocessor_config.json` (~224K video tokens).

---

## 9. Unsloth recommendations (https://unsloth.ai/docs/models/qwen4)

- Hardware table (RAM+VRAM): 1-bit 10-11 GB, 2-bit 12-16, 3-bit 17-19, **4-bit 21-25**, 5-bit 26-28, 6-bit 29-31,
  8-bit 41 GB. "For 12GB RAM+VRAM devices, use UD-IQ2_XXS. For 16GB, RTX 5080 - UD-Q3_K_XL. For 24GB GPUs and RAM
  setups, UD-IQ4_XS and **32GB and Macs: UD-Q4_K_XL**."
- Engram on SSD: "Qwen4 stores the n-gram embedding table (engram) on SSD … Unsloth automatically moves it in SSD to
  save over 30% of RAM and VRAM usage". llama.cpp flags: `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`
  "reads the engram from SSD on demand".
- Engram precision swap (`engram/` folder, `--ple <file>` in llama.cpp, PR #31185):

  | table | size | rel. RMSE vs BF16 | mean KLD with UD-Q4_K_XL |
  |---|---:|---:|---:|
  | BF16 | 40.96 GB | 0 | 0.0352 |
  | Q8_0 | 21.76 GB | 0.0053 | 0.0352 |
  | Q5_1 | 15.36 GB | 0.0377 | 0.0358 |
  | IQ4_NL | 11.52 GB | 0.0758 | 0.0375 (bundled with ≤Q4 quants) |

  "A Q8_0 table reduced mean KLD by about 6% on `UD-Q4_K_XL` and BF16 showed no improvement vs Q8_0. Dropping
  `UD-Q8_K_XL` to IQ4_NL raised mean KLD by 33%." Rows are 128 wide, so K-quants can't be used for the table.
- MTP: "Every Qwen4 GGUF includes the MTP head, so there is no separate MTP file". `--spec-type draft-mtp
  --spec-draft-n-max 2`. "Draft depth 2 is the recommended default", "Depth 3 and 4 were slower than depth 2", and
  "Try `1` when experts spill to CPU". MTP head precision: Q4_K (≤Q3 quants, 0.49 GB), **Q5_K (IQ4/Q4 quants,
  0.59 GB)**, Q6_K (Q5, 0.71 GB), Q8_0 (Q6, 0.92 GB), BF16 (Q8_K_XL, 1.72 GB).
- **RTX 5090 numbers (UD-Q4_K_XL, greedy, thinking off, mainline llama.cpp)**: no draft 174.9 (code) / 168.6 (prose)
  tok/s; n-max 1: 224.0 (1.28x) / 205.3 (1.22x); n-max 3: 221.2 / 174.9. B200 llama-bench (engram on CPU):
  UD-Q4_K_XL pp4096 7533 t/s, tg128 167.3 t/s. **These are the baselines grout has to beat.**
- When the model does not fit: `--moe-cache-mib` keeps MoE weights in a GPU cache, 2x faster (24 GB: 131-138 vs 69-72).
- Dynamic v3.1 per-layer recipe, read from the UD-Q4_K_XL GGUF header (imatrix, 93 chunks):
  - routed gate/up: Q4_K in layers 0-23, **Q5_K in layers 24-39** and MTP
  - routed down: **Q5_K in layers 0-15, Q6_K in 16-39**, Q5_K in MTP
  - all GDN projections (`attn_qkv_gate` = qkv|z fused, `ssm_out`, `ssm_beta_alpha`), QSA q/k/v/o, hyper-connection
    down/up/inject, shared experts: **Q8_0** (Q5_K in the MTP block)
  - **indexer q/k projections and PLE key/value projections: BF16**; routers (`ffn_gate_inp`), shared-expert gate,
    norms, ssm_a/dt/conv: F32; `ple_conv1d` F16
  - `output.weight` (lm_head): **Q6_K**; `token_embd`: IQ4_NL; final mixer down/up: Q8_0
  - The MLX 4-bit recipe is similar: "routed experts and the engram tables in 4-bit (the experts' down projection in
    5-bit), every other layer in 8-bit, and the MoE router kept in BF16".
- Quant quality (mean KLD / top-1 vs BF16): UD-IQ4_XS 0.0532 / 91.83%, UD-IQ4_NL 0.0474 / 92.34%, UD-Q4_K_S 0.0429 /
  92.72%, UD-Q4_K_M 0.0387 / 93.20%, **UD-Q4_K_XL 0.0375 / 93.20%**, UD-Q5_K_XL 0.0278 / 94.20%, UD-Q6_K_XL 0.0247,
  UD-Q8_K_XL 0.0171. Accuracy: UD-Q4_K_XL 95.0% vs BF16 95.3% (GSM8K, MATH-500, CRUXEval-O, MMLU-Pro). Standard
  `mlx_lm.convert -q` 4-bit: KLD 0.3356, which shows naive uniform 4-bit is bad on this model.
- GGUF sizes (file 1 = model + MTP; file 2 = engram table):

  | quant | file 1 | file 2 (table) |
  |---|---:|---:|
  | UD-IQ4_XS | 20.52 GB | 11.52 (IQ4_NL) |
  | UD-IQ4_NL | 21.58 | 11.52 |
  | UD-Q4_K_S | 22.66 | 11.52 |
  | UD-Q4_K_M | 23.66 | 11.52 |
  | **UD-Q4_K_XL** | **24.72** | 11.52 |
  | UD-Q5_K_XL | 27.84 | 15.36 (Q5_1) |
  | UD-Q6_K_XL | 30.45 | 21.76 (Q8_0) |
  | UD-Q8_K_XL | 40.53 | 21.76 |
  | `mmproj-BF16.gguf` | 0.90 | |
  | `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (standalone) | 2.01 | |

- No KV-cache guidance and no "known bugs" section on the page. The upstream llama.cpp conversion note: tokenizer.json
  lives in `tokenizer-compat/`, and tokenizer-pre is `qwen4` (ignore_merges).

---

## 10. Memory math (RTX 5090: 32607 MiB = 31.84 GiB)

KV / state bytes per token:

| | per QSA layer | × 10 layers | + MTP layer | 1M tokens |
|---|---:|---:|---:|---:|
| K+V bf16 (2 kv heads × 256 × 2) | 2048 B | | | |
| indexer pooled key bf16 (128 per 4 tokens) | 64 B | | | |
| **bf16 total** | 2112 B | 21,120 B | 23,232 B (22.7 KiB) | 23.2 GB |
| int8/fp8 K/V (+ per-64 scale) + fp8 pooled key | ~1072 B | 10,720 | 11,792 B | 11.8 GB |
| **NVFP4 QAT K/V** (128 B codes + 16 B e4m3 scales per 256-row, ×4 rows) + fp8 pooled key | 608 B | 6,080 | 6,688 B (6.5 KiB) | 6.7 GB |

Fixed recurrent state: 30 GDN layers × (2 MiB fp32 state + 48 KiB conv) + PLE conv 144 KiB ≈ 62 MiB per sequence.
Spec-decode rollback snapshots multiply this by the draft depth.

NVFP4 KV format (vLLM `qsa_nvfp4.py`, "Write post-RoPE K or V as packed E2M1 plus one E4M3 scale per 16 values"):
per 16 values `scale = e4m3(clamp(amax/6, 2^-9, 448))` with **no per-tensor global scale**. The E2M1 codes use
round-to-nearest-even against the rounded scale (thresholds 0.25/0.75/1.25/1.75/2.5/3.5/5 × s). The vLLM recipe:
"The model is trained with quantization-aware training for a native NVFP4 KV cache … about 3.6x smaller than BF16
K/V; the QSA indexer cache uses FP8". This maps directly onto grout's block-scaled FP4 path.

**grout's default (checkpoint N, user decision 2026-12-06): NVFP4 K/V + fp8 pooled indexer keys** (`QsaFormat::
NVFP4_FP8`, 608 B per token per QSA layer; the current chunk's own rows are attended from an exact f16 copy). f16 and
int8 stay selectable (`--kv-dtype f16|int8|nvfp4[:own]`, `--indexer-dtype f16|fp8`, `GROUT_QWEN4_KV` /
`GROUT_QWEN4_INDEXER`); the KL tools (`qwen4_kld`, `qwen4_numerics`) and the reference-comparison tests pin f16. The
MTP draft layer's cache stays f16. Its KL cost over f16 (wt2 4K +1.2e-3, 16K +2.9e-3, 64K grout-vs-grout +3.8e-3) is
over the +5e-4 gate and accepted; a 512K needle test (3/3 needles at 5/50/95% depth in real text) passed. With it
`--max-seq-len auto` reaches ~500K at 5 GiB free, 685K at 6 GiB (TODO.md).

GPU weight footprints and KV headroom. Assumptions: 1 GiB reserved for CUDA context/cuBLAS, 1 GiB activations/scratch,
62 MiB state, MTP KV included. Larger prefill chunks need more scratch.

| configuration | weights | free for KV | bf16 KV | int8 KV | NVFP4 KV |
|---|---:|---:|---:|---:|---:|
| RadixArk NVFP4 experts + dense BF16→Q8_0 at load + lm_head Q8_0 + embed bf16 on GPU + MTP experts bf16, no vision | 23.3 GB (21.7 GiB) | 8.1 GiB | 373K | 735K | 1.29M (capped at 1,048,576) |
| same + vision tower bf16 | 24.2 GB (22.6 GiB) | 7.2 GiB | 334K | 659K | 1.16M |
| same, MTP experts re-quantized to NVFP4 at load, embed on host | 21.1 GB (19.6 GiB) | 10.1 GiB | 469K | 923K | full 1M |
| GGUF UD-Q4_K_XL file 1 (24.72 GB) | 23.0 GiB | 6.8 GiB | 312K | 616K | 1.08M |
| GGUF UD-Q4_K_M file 1 | 22.0 GiB | 7.7 GiB | 358K | 705K | 1.24M |
| GGUF UD-IQ4_XS file 1 | 19.1 GiB | 10.7 GiB | 493K | 972K | full 1M |

The engram table stays off the GPU in all of these (FP8 20.5 GB / BF16 41 GB / IQ4_NL 11.5 GB). This machine has
31 GB RAM with swap usually full. The FP8 table cannot be pinned, and it won't fit in the page cache alongside
everything else, so plan on mmap from NVMe or a host-side 4-bit re-encode (~11.5 GB). Each token reads 16 random
128-wide rows.

Decode bytes per token (RadixArk + Q8_0 dense): active experts 8 × 40 × 3.15M params × 0.5625 B ≈ 0.57 GB. Dense
Q8_0 ≈ 1.92 GB (GDN 1.0B is the biggest) plus lm_head Q8_0 0.54 GB: **≈ 3.0 GB/token**, a ~1.7-1.9 ms bandwidth floor
on the 5090 (~500+ tok/s ceiling before launch/latency overheads). llama.cpp achieves 175 tok/s. Dense precision
dominates decode bandwidth, the opposite of Inkling.

---

## 11. Recommended download targets for grout

grout loads safetensors only. It has no GGUF reader and no k-quant kernels, but it does have ModelOpt NVFP4 expert
kernels and load-time BF16→Q8_0 dense conversion. So:

1. **Primary: `RadixArk/Qwen4-35B-A3B-NVFP4`** (46.9 GB, 11 shards + `model.safetensors.index.json`).
   - Routed experts are NVFP4 gs16 in the Inkling format (`weight` U8, `weight_scale` e4m3, `weight_scale_2` f32,
     `input_scale` f32). Every non-expert tensor is the original BF16, so grout's existing BF16→Q8_0 path applies
     unchanged, and KL against BF16 isolates expert quantization.
   - MTP experts are BF16 (1.61 GB). Either keep them, or quantize to NVFP4/Q8_0 at load (grout lacks load-time FP4).
   - The n-gram table is FP8 E4M3 with a scalar F32 scale (128 shards, ~20.5 GB): the host-side table.
   - Download with `grout-download` / `hf download RadixArk/Qwen4-35B-A3B-NVFP4`. Check the disk is on NVMe (the table is
     read randomly).
2. **Alternative: `local-inference-lab/Qwen4-35B-A3B-NVFP4`** (45.7 GB, 7 shards). Same experts, but GDN/QSA
   projections are MXFP8 (e4m3 + e8m0 per 32), which would need dense MXFP8 GEMV/GEMM. Its card shows LiveCodeBench
   v6 78.5 vs 77.2 BF16 and GPQA-D 86.0 vs 86.9.
3. **Reference / KL ground truth: `Qwen/Qwen4-35B-A3B`** (BF16, 113.6 GB). Needed for a bf16 reference harness like
   Inkling's. A full transformers load needs far more than 31 GB of host RAM, so a per-layer streaming reference is
   required (memory guard rules apply).
4. **llama.cpp baseline: `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL/*`** (24.72 + 11.52 GB). This is what Unsloth
   recommends for 32 GB, and the 5090 numbers in §9 come from it. Optionally swap in `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`
   with `--ple` (−6% KLD).

Unsloth's 32 GB pick is UD-Q4_K_XL. For grout, the NVFP4 safetensors are the natural equivalent: experts at 4.5 bits
versus Unsloth's mixed 4.5-6.6 bit K-quants. Unsloth keeps dense layers at 8 bits, which matches grout's Q8_0. One gap:
Unsloth keeps layers 24-39 gate/up at Q5_K and down at Q6_K, while NVFP4 is uniform. Measure KL early.

---

## 12. Open questions and possible blockers

1. **PLE table placement and decode latency.** The table can't fit on the GPU next to the weights. A host-side gather
   needs the sampled token id on the host before layer 1, which forces a per-step sync that breaks the CUDA-graph
   pipelining used for Inkling. Options: GPU zero-copy reads from a pinned 4-bit host table (~11.5 GB pinned on a
   31 GB host is tight), CPU gather with the token read back (cheap if sampling is already host-side), or
   speculative prefetch for draft tokens. Biggest design decision.
2. **NVFP4 KV during prefill.** vLLM attends over the QAT-quantized K/V ("inline QAT NVFP4 KV") while transformers is
   bf16. Is the current chunk's own K/V also quantized in the training-time forward? Decide by KL against the bf16
   reference.
3. **QSA self-visibility** when a token closes its group (§5.5): reference behaviour, faithfully mirrored by llama.cpp.
   Keep it, but add a test.
4. **MTP details**: exact positions for chained draft steps, how the MTP KV/indexer cache is populated during target
   prefill (presumably by running the MTP layer over the prompt's (h_i, x_{i+1}) pairs, as for Qwen3.5 MTP; not
   verified in code), and whether to adopt `index_share_for_mtp_iteration`.
   SGLang/vLLM/llama.cpp code is the only reference; transformers has none.
5. **GDN chunked prefill kernel**: grout has no delta-rule scan (CODEBASE_MAP). It is required (also for Qwen3.5).
   Decode is a simple per-head recurrence. State dtype: fp32 per config, SGLang demo uses bf16.
6. **Top-k selection kernel** over up to 262,144 groups per query (1M ctx), 512 picks per query per QSA layer, and the
   indexer score GEMM. For contexts ≤ ~2K, selection can be skipped (dense).
7. **Router**: softmax top-8 of 256 plus a shared expert. Inkling's routing kernels are hard-coded to 128/sigmoid, so
   they need generalising.
8. Tokenizer: `ignore_merges` tiktoken semantics plus control-token separation. Check grout's Qwen tokenizer against the
   ids printed in `README-tokenizer.md`.
9. Vision RoPE theta is not in config.json (class default; Qwen3-VL uses 10000). Confirm before enabling images.
10. `hc_lowrank` is 256 in config.json but defaults to 320 in the class: always read it from config.
