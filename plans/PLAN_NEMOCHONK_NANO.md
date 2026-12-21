# NemoChonk-Nano-95B-A7B-Preview in grout: implementation plan

Status 2026-12-18: **draft, awaiting CHECKPOINT 0 decisions (§2).** No code or build changes made.

Checkpoint: [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(Mistral 5 Nano Preview, released 2026-12-17, 95.2B total / 6.7B active, ~57.6 GiB / 63.3 GB on disk,
Mistral sharded consolidated format: `params.json`, `tekken.json` v15, `consolidated.safetensors.index.json`,
4 shards).

Inputs surveyed (2026-12-18):
- Official HF repo `mistralai/NemoChonk-Nano-95B-A7B-Preview`: model card, `params.json`, and
  `consolidated.safetensors.index.json`.
- Official reference vLLM fork [`mistral/Mistral5-NemoChonk-Preview`](https://github.com/mistral/Mistral5-NemoChonk-Preview):
  `vllm/transformers_utils/configs/mistral.py`, `vllm/models/mistral/common/layer_pattern.py`, and
  `vllm/models/mistral/mistral_large5/nvidia/{fp8_scales.py,mtp.py,sparse_mqa_fp8_cache.py}`.
- Standalone PyTorch / HF reference `mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF/modeling_nemochonk.py`
  and `chat_template.jinja`.
- Offloaded MoE reference implementation [`V3sr/chonk.cpp`](https://github.com/V3sr/chonk.cpp) (README,
  `docs/V2_ROAD_TO_200TPS_SPEC.md`, `patches/`): device-side 8-class decayed-frequency LRU expert cache,
  side-stream `__ldcs` mapped-host `cache_fill`, per-bank (`w1`/`w2`) split-join, shortcut-MoE overlap across
  mixer + shared FFN, selective prefill streaming with borrowed cache lease, compact 24 MiB GDP3 rollback,
  and Q8_0-MXFP4 fidelity receipts.
- Existing grout engines and kernels: `src/qwen4/` (GDN, QSA + streaming top-k indexer, MoE, MTP, vision),
  `src/inkling/` (MXFP8/NVFP4 experts, Q8_0 GEMVs, CUDA graphs, SIMT), `src/server/`, `src/tok.rs`,
  `PLAN_QWEN3_5.md`, `PLAN_NEMOTRON_DECISION.md`.

When this plan and the pinned Python reference (`mistral/Mistral5-NemoChonk-Preview` / `modeling_nemochonk.py`)
disagree on model or tokenizer semantics, the reference wins. Facts marked *(verify P0)* come from the survey
and must be confirmed against the local safetensors headers and a reference forward pass in Phase 0.

**Approach in one line:** build a dedicated `src/nemochonk/` engine on top of grout's proven Qwen4/Inkling
primitives (chunked-WY GDN → 3-step GDP, QSA streaming top-k → DSA Lightning Indexer, MXFP8/MXFP4 block-scaled
MoE, sequential MTP, Pixtral vision), with a **two-tier weight residency architecture** so the engine runs
full-resident on ≥80 GiB GPUs (H100/H200/RTX PRO 6000/B200) **and** runs on this workstation's 32 GiB RTX 5090
via a VRAM expert cache backed by mmap'd shards + **shortcut-MoE overlapped async H2D prefetch**.

---

## 1. The model

Mistral 5 Nano Preview (`MistralLarge5ForConditionalGeneration` / `mistral_large5` in vLLM).
`hybrid_layer_pattern` has 72 sublayers (`n_layers: 72`) which group into **40 decoder blocks** (each block is
one mixer `M` or `*`, plus an optional FFN `-` or `E`):

```
Pattern (72 sublayers -> 40 blocks):
  M- M- M  *E ME ME M  *E ME ME ME M  *E ME ME ME M  *E ME ME ME M  *E ME ME ME M  *E ME ME M  *E ME M- M-

  Mixers (40): 32x GDP linear attention ('M'), 8x NoPE Sparse MQA ('*')
               Sparse MQA at block indices: 3, 7, 12, 17, 22, 27, 32, 36
               (Megatron sublayer indices:  5, 12, 21, 30, 39, 48, 57, 64)
  FFNs   (32): 4x Dense FFN ('-') at blocks 0, 1, 38, 39
               28x Latent Shortcut MoE ('E')
               8x mixer-only ('none') at blocks 2, 6, 11, 16, 21, 26, 31, 35 (always right before '*')

Core dims:
  hidden = 3072, vocab = 262144 (untied lm_head, unemb_logits_in_fp32 = true)
  max_position_embeddings = 1048576 (1M context), rms_norm_eps = 1e-5 (plain w * x_hat, NO +1)
  residual: 3-stream Wide Residual (S = 3, max_forget = 0.1, wide_embedding = false)
  activation: Clamped ReLU^2 = relu(16.0 * tanh(x / 16.0))^2  (2-matrix FFN w1/w2, NOT SwiGLU)

GDP (32 blocks):
  24 QK heads, 24 V heads (1:1), Dk = 128, Dv = 64, num_householder P = 3, conv_kernel_size = 4
  d_q = 3072, d_k = 9216 (24*3*128), d_v = 4608 (24*3*64), d_o = 1536 (24*64)
  beta: 72 (24*3), decay: 24, output_gate = "mamba2" (norm_before_gate = false), softplus decay

Sparse MQA + DSA Lightning Indexer (8 blocks):
  16 Q heads, 1 KV head (MQA 16:1), head_dim = 256, NoPE (no RoPE), scale = 256^-0.5
  DSA indexer: 4 heads, head_dim = 128, topk = 2048, norm_eps = 1e-6, NoPE, sharing = "full" (no sharing)
  fp8_indexer = true, fp8_kv_cache = true (528 B/tok/layer: K_e4m3[256] | V_e4m3[256] | 4x f32 scales)

Latent Shortcut MoE (28 trunk blocks + 1 MTP block):
  512 routed experts, top-10, normalized sigmoid + score-space load-balancing bias, routed_scale = 3.16
  latent bottleneck: 3072 -> 768 -> experts (768 -> 4096 -> 768) -> RMSNorm(768) -> 3072
  shortcut_moe_pos1 = true: routed branch reads streams_pre (BEFORE mixer writes)
  shared expert (1): reads streams_mid (AFTER mixer writes), 3072 -> 4096 -> 3072

MTP (built into checkpoint):
  1 shared sequential layer repeated depth = 3 times; single residual stream (S = 1)
  norm_strategy = "megatron" (mtp_norm_e, mtp_norm_h before mtp_linear [3072, 6144])
  Sparse MQA (DSA topk=2048, fp8_indexer=true, fp8_kv_cache=false) + Latent Shortcut MoE (512 experts)
  shares target embed_tokens and lm_head

Vision (Pixtral, BF16):
  30 layers, hidden = 2048, 16 heads (head_dim = 128), SwiGLU inter = 6144, 2D interleaved RoPE (theta = 1e4)
  patch_size = 14, max_image_size = 1540, spatial_merge_size = 2 (channel-major unfold), gelu_tanh adapter
  tokens: [IMG] = 10, image_break = 12, image_end = 13
```

### 1.1 Verified mathematical details (differences from Qwen4 / Inkling)

1. **Wide Residual (3 streams, static scalars — much simpler than Qwen4 HC):**
   - Init: broadcast `embed_tokens(ids)` (f32) to `[T, 3, 3072]`.
   - `Reader`: `α = sigmoid(read_logit)` (`[3]`, f32), `x = Σ_s α[s] * streams[:, s, :]`.
   - `Writer`: `w = 2 * sigmoid(write_logit)`, `γ = 1 - 0.1 * sigmoid(-retention_logit)`,
     `streams'[:, s, :] = γ[s] * streams[:, s, :] + w[s] * update`.
   - Final readout before final `RMSNorm`: `wide_residual_readout(streams)`.
2. **Shortcut MoE reads `streams_pre` before the mixer writes:**
   - Inside every `E` block, `x_sc = shortcut_moe_pre_norm(shortcut_moe_reader(streams_pre))` is independent
     of the mixer output `u_mix`.
   - Meanwhile, the shared expert reads `x_ffn = ffn_norm(ffn_connection.reader(streams_mid))` *after* the
     mixer writes `streams_mid`.
   - **Systems win:** routing (`gate(x_sc)` + top-10) can run *before* the mixer, exposing the 10 active expert
     IDs early so PCIe/NVMe prefetch (or GPU cache lookup) overlaps with the entire GDP or Sparse MQA mixer.
3. **GDP (Gated DeltaProduct) vs Qwen4 GDN:**
   - **Head-before-Householder axis order:** `k` reshapes to `[T, 24, 3, 128]`, `v` to `[T, 24, 3, 64]`,
     `beta = sigmoid(b)` to `[T, 24, 3]`.
   - **3 sequential rank-1 Householder updates per token:** state `S` (`[24, 64, 128]`, f32) is decayed once
     per token (`S *= exp(g)`), then updated for `p = 0, 1, 2`:
     `S += ((v[p] - S @ k[p]) * beta[p]) ⊗ k[p]`, then queried once: `o = S @ q`.
   - **Output gate order (`norm_before_gate = false`):** `u = o * silu(z)`, then per-head RMSNorm over
     `Dv = 64` (`eps = 1e-5`), then multiply by `o_norm` (`[1536]`). (Qwen4 does `w * rms(o) * sigmoid(z)`.)
   - **L2 norm:** `q` and each `k[p]` are L2-normalized in f32 (`eps = 1e-6`), with `q` scaled by `128^-0.5`.
4. **DSA Lightning Indexer + Sparse MQA:**
   - Indexer uses `LayerNorm` (mean-subtracted + bias, `eps = 1e-6`) on `q_input_norm` (`3072`) and `k_norm`
     (`128`), unlike the rest of the model's `RMSNorm`.
   - Indexer score: `s(t, j) = Σ_{h=0..3} (weights_proj(x)[t, h] / sqrt(512)) * ReLU(q_idx[t, h] · k_idx[j])`.
   - Top-2048 causal selection is active whenever `kv_len > 2048`; below 2048 it is dense causal MQA.
   - No RoPE anywhere in the text backbone or indexer.
5. **Clamped ReLU²:** `relu(16.0 * tanh(x / 16.0))^2` in f32. Both dense FFN, shared experts, and routed
   experts have only 2 weight matrices (`w1`, `w2`) — no `w3` gate projection.
6. **Router:** f32 `gate(x_sc)`, `scores = sigmoid(logits)`, `sel = scores + router_biases` (score space),
   top-10 of `sel`, gather `scores[topk]`, `w = (scores / sum.clamp_min(1e-20)) * 3.16`.
7. **Quantization map in `mistralai/NemoChonk-Nano-95B-A7B-Preview` (verified from `fp8_scales.py` & index):**
   - **OCP MXFP4** (E2M1 nibbles `[N, K/2]` U8, low nibble = even col, high nibble = odd col; UE8M0 block-32
     scales `[N, K/32]` U8 = `2^(e - 127)`): **all 512 routed experts** in all 28 trunk MoE layers + 1 MTP layer.
   - **OCP MXFP8** (E4M3 `[N, K]` + `qscale_weight` UE8M0 block `(1, 32)`): Sparse MQA `{wq, wk, wv, wo,
     indexer.wq_b}`, Dense FFN `{w1, w2}`, Shared experts `{w1, w2}`, and MTP `{mtp_linear, attention, shared_experts}`.
   - **BF16 (no `qscale_weight`):** `tok_embeddings`, `output` (`lm_head`), all 32 GDP mixers (`wq, wk, wv, wo,
     wo_gate, w_beta, w_decay`), `indexer.{wk, weights_proj}`, `routed_expert_{down,up}_proj`, router `gate`,
     conv1d weights, norms, and the entire Pixtral vision encoder.
   - **FP32:** `router_biases`, `A_log`, `dt_bias`, `wide_residual` logits *(verify P0 exact dtypes from shard headers)*.
8. **Checkpoint naming (`layer_naming_convention: "megatron"`):**
   - Index inspection shows `layers.0.attention.*` + `layers.1.ffn.ffn.*` for `M-` blocks, while `*E` blocks
     have `layers.5.attention.*` + `layers.5.shared_experts.*` + `layers.5.experts.*` under the same index.
     Phase 0 must dump and verify the exact key mapping from `vllm/models/mistral/mistral_large5/nvidia/model.py`
     against `consolidated.safetensors.index.json`.

### 1.2 Memory budget (exact byte breakdown)

| Component | Format in checkpoint | Native size | Q8_0 / host-embed variant | Active read / decode tok (1 tok) |
|---|---|---:|---:|---:|
| `tok_embeddings` `[262144, 3072]` | BF16 | 1.50 GiB | 0.00 GiB VRAM (host mmap) | 6 KiB |
| `output` (`lm_head`) `[262144, 3072]` | BF16 | 1.50 GiB | 0.80 GiB (Q8_0) | 1.50 / 0.80 GiB |
| GDP mixers ×32 (7 linears/layer) | BF16 | 3.67 GiB | 1.95 GiB (Q8_0) | 3.67 / 1.95 GiB |
| Sparse MQA ×8 (`wq/k/v/o`, `wq_b` + `wk/wp`) | MXFP8 + BF16 | 0.22 GiB | 0.22 GiB (keep MXFP8) | 0.22 GiB |
| Dense FFN ×4 (`w1`, `w2`) | MXFP8 | 0.29 GiB | 0.29 GiB (keep MXFP8) | 0.29 GiB |
| Shared experts ×28 (`w1`, `w2`) | MXFP8 | 0.68 GiB | 0.68 GiB (keep MXFP8) | 0.68 GiB |
| Latent down/up + router ×28 | BF16 | 0.33 GiB | 0.18 GiB (Q8_0) | 0.33 / 0.18 GiB |
| **Trunk non-expert subtotal** | | **8.19 GiB** | **4.11 GiB VRAM** | **6.69 / 4.11 GiB** |
| **Trunk routed experts ×28 (512/layer)** | **MXFP4** | **44.62 GiB** | **44.62 GiB (1.59 GiB/L)** | **0.87 GiB** (10/L × 3.19 MiB) |
| MTP non-expert (1 layer + `mtp_linear`) | MXFP8 + BF16 | 0.08 GiB | 0.08 GiB | 0.08 GiB / draft |
| MTP routed experts ×1 (512 experts) | MXFP4 | 1.59 GiB | 1.59 GiB | 0.03 GiB / draft |
| Pixtral vision encoder (30L + projector) | BF16 | 3.11 GiB | 3.11 GiB (on-demand) | prefill only |
| **Total checkpoint (computed)** | | **57.60 GiB** | (61.85 GB; index 63.28 GB) | **7.56 / 4.98 GiB/tok** |

Dynamic state sizes:
- **GDP conv + recurrent state (32 layers, f32):** `32 × (3×16896 + 24×64×128) × 4 B` = **30.2 MiB** (constant in context length).
- **Sparse MQA KV cache (8 layers, `fp8_ds_mla`, 528 B/tok/layer):** `4.12 MiB / 1K tok` → **0.52 GiB at 128K**, **4.12 GiB at 1M**.
- **DSA Indexer K cache (8 layers, FP8, 132 B/tok/layer):** `1.03 MiB / 1K tok` → **0.13 GiB at 128K**, **1.03 GiB at 1M**.
- **MTP KV cache (1 layer, F16, 1024 B/tok) + FP8 indexer (132 B/tok):** **0.14 GiB at 128K**, **1.10 GiB at 1M**.

### 1.3 Hardware reality, offload physics, and throughput roofs

This workstation has **1× RTX 5090 (32 GiB VRAM, ~1.79 TB/s HBM, sm_120)**, **31 GiB host RAM**, and
**Samsung PM9A1/980PRO NVMe (~7 GB/s)**. The 44.62 GiB of trunk routed experts **fits in neither 32 GiB VRAM
nor 31 GiB host RAM alone**.

Reference point from `chonk.cpp` (Q8_0 trunk + MXFP4 routed experts + MTP-2 on 64+ GiB RAM hosts, PCIe
mapped-host offload):
- **RTX 5090 (32 GB):** **122.0 tok/s** diverse 4K decode, **171.4 tok/s** warm short code, **1,883 tok/s**
  diverse 4K prefill.
- **RTX 3090 (24 GB, 12.5 GiB GPU expert cache = 3,924 pairs):** **85.8% GPU cache hit rate**, ~100–118 MiB
  PCIe fill/output, **108.2 tok/s** diverse 4K decode, **1,661 tok/s** prefill.
- **RTX PRO 6000 Max-Q (96 GB, 100% resident):** **266.3 tok/s** (1-user), **637.4 tok/s** (8-user).
- **Quality:** Q8_0 trunk + MXFP4 experts vs BF16-MXFP4 measured **+0.17% WikiText-2 PPL** (`0.00211` mean
  KLD, `98.1%` top-1 agreement).

| Regime | Placement | Bottleneck | Expected decode range |
|---|---|---|---|
| **Resident (≥80 GiB GPU: H100 / PRO 6000 / H200 / B200)** | All 52.8 GiB text weights in VRAM (54.5 GiB w/ MTP) | HBM bandwidth (5.0–7.6 GiB/tok) | ~230–400 t/s (H100/PRO 6000), ~700+ t/s (B200) |
| **Tiered cache — 64+ GiB RAM (RTX 5090 32 GiB + pinned RAM)** | 4.11 GiB non-expert trunk in VRAM; **~20–22 GiB GPU L1 cache (~6,400–6,900 experts)**; all 44.62 GiB in `cuMemHostRegister` mapped host RAM | Zero-sync GPU-side `__ldcs` PCIe fills overlapped with mixer + shared FFN; >88–92% L1 hit rate | **~120–170+ t/s** (with MTP-2/3 & CUDA graphs, per `chonk.cpp` RTX 5090 receipts) |
| **Tiered cache — 32 GiB RAM (this workstation: 32 GiB VRAM + 31 GiB RAM + NVMe)** | 4.11 GiB non-expert trunk in VRAM; **~20–22 GiB GPU L1 cache** + **~16–18 GiB pinned-RAM L2 cache** (~38 GiB combined = **~85% of all experts in VRAM+RAM**); remaining ~15% mmap'd from NVMe | L1 hits: HBM; L1-miss/L2-hit: PCIe overlapped with mixer + shared FFN; L2-miss: NVMe page-in (~7 GB/s) | **~50–100+ t/s** warm (working set fits in 38 GiB L1+L2), **~15–30 t/s** cold NVMe |

Prefill on RTX 5090 (chunk `T = 1024..2048`): selective layer-wise streaming (borrowing a slice of the cache
slab without thrashing hot decode slots, plus 1-layer lookahead prestaging) reads only unique selected
experts per layer — ~**1,500–2,000+ tok/s** from RAM, ~**300–600 tok/s** cold from NVMe.

---

## 2. Decisions for the user (CHECKPOINT 0)

### (a) Execution model & weight-offload strategy. Recommend: **unified engine with three residency tiers** — Resident (≥80 GiB GPU), Zero-Sync Mapped-RAM Cache (32 GiB GPU + ≥64 GiB RAM, `chonk.cpp` design), and 3-Tier L1-VRAM + L2-Pinned-RAM + L3-NVMe Cache (32 GiB GPU + 32 GiB RAM).

Adopting the proven `chonk.cpp` offload architecture directly into grout's Rust/cuTile/SIMT stack:
1. **Resident mode** (`--expert-residency resident`, auto when free VRAM ≥ 56 GiB): uploads all 44.62 GiB
   MXFP4 experts to VRAM; zero host I/O; full CUDA-graph decode.
2. **Device-side GPU L1 hot-expert cache** (`--expert-residency cache`, auto on 32 GiB RTX 5090):
   - Non-expert trunk (4.11 GiB Q8_0/MXFP8, `embed_tokens` host-gathered) + KV/GDP states stay in VRAM.
   - Fixed VRAM slab (~20–22 GiB, configurable via `--expert-cache-gb`) holds ~6,400–6,900 contiguous
     `3.19 MiB` MXFP4 expert pairs (`w1` + `w2` + UE8M0 scales).
   - **Cache directory & eviction live on the GPU** (`cache_assign` + `cache_victim` + `cache_book`):
     - Deduplicates expert IDs across batch/verify rows on device; builds a compact miss list; **skips
       hit-only layers with zero host involvement**.
     - **8-class decayed-frequency LRU** (128-row half-life, ranking eligible heads by `age / 2^class`,
       retaining decayed frequency across evictions — proven 85.8% hit rate at 12.5 GiB in `chonk.cpp`).
3. **Host backing store (auto-selected by available host RAM):**
   - **64+ GiB RAM (`--host-backing pinned`, zero-sync CUDA-graphable):** register all 44.62 GiB of routed
     experts via `cuMemHostRegister` (mapped pinned memory). A dedicated **4-CTA `cache_fill` CUDA kernel on
     a side stream** reads the device miss list and copies missing experts via unrolled `__ldcs` streaming
     loads directly into VRAM slots. **Zero host syncs per layer**, 100% **CUDA-graph compatible**!
   - **32 GiB RAM (`--host-backing tiered`, default on this 31 GiB workstation):** because 44.62 GiB cannot
     be pinned in 31 GiB RAM, allocate a **~16–18 GiB pinned-RAM L2 expert cache** (`cuMemHostRegister`,
     ~5,000–5,600 experts) backed by **`MADV_RANDOM` mmap'd safetensors shards (L3 NVMe)**.
     - L1 hits and L2 hits run completely zero-sync on the GPU via `cache_fill` (`__ldcs`).
     - Only an L1+L2 double-miss (~15% of the expert universe; far lower on warm working sets) triggers a
       host-side NVMe page-in into an L2 pinned slot before `cache_fill` reads it.
     - Together, **L1 (22 GiB VRAM) + L2 (16 GiB RAM) = ~38 GiB (~85% of all 14,336 experts)** stay in fast
       RAM/VRAM with zero disk I/O!
4. **Full shortcut-MoE overlap + per-bank split-join:**
   - Exploit `shortcut_moe_pos1`: run the router (`gate(x_sc)` + top-10) and `cache_assign` + side-stream
     `cache_fill` **before the mixer** on every `E` block.
   - Run **both** the mixer (`GDP` or `Sparse MQA`) **and** the shared FFN (`ffn_norm` + `shared_w1` +
     clamped ReLU² + `shared_w2`) on the compute stream **in parallel with `cache_fill`** on the copy stream.
   - **Per-bank split-join (`w1` vs `w2`):** fill `w1` tensors first and signal event `E_w1`, then fill `w2`
     tensors and signal `E_w2`. Compute waits only on `E_w1` to start `w1` GEMV + Clamped ReLU², overlapping
     the `w2` PCIe transfer with `w1` compute!
5. **Selective prefill streaming with borrowed cache lease:**
   - For prefill chunks (`T > 32` rows), do **not** thrash the decode hot-expert LRU cache.
   - Borrow a contiguous slice of the L1 cache slab as a double-buffered streaming bank (invalidating only
     the borrowed slots afterward), stream only the unique selected experts per layer (with optional 1-layer
     lookahead prestaging), and run grouped MXFP4 MMA.
- Rejected:
  - Requiring ≥80 GiB GPU only (cannot run or gate on the local RTX 5090).
  - Host-driven per-layer sync + `cuMemcpyHtoDAsync` on every miss (28 host fences/token breaks CUDA graphs
    and adds severe launch/sync stalls; only fall back to host on L2 NVMe misses in 32 GiB RAM mode).
  - Offloading experts to CPU compute (31 GiB RAM cannot hold 44.62 GiB without thrashing swap, and CPU
    dequant+GEMV is far slower than GPU MXFP4 on fetched bytes).
  - Re-quantizing cold experts to IQ3_XXS / 2-bit (defer per `chonk.cpp` analysis: quality risk and extra
    matmul paths; exact MXFP4 already clears 120–170 tok/s on RTX 5090).

### (b) Code layout. Recommend: new `src/nemochonk/` module + dispatch in `grout` and `grout-server`.
- New module `src/nemochonk/`:
  - `config.rs` (`params.json` + optional HF `config.json` parser, `hybrid_layer_pattern` block specs),
  - `tok.rs` (Tekken v15 loader + Mistral chat template / parser),
  - `weights.rs` + `expert_cache.rs` (consolidated safetensors loader, MXFP8/MXFP4/Q8_0 upload, GPU expert LRU
    cache + async prefetch),
  - `wide_res.rs` (3-stream wide residual reader/writer),
  - `gdp.rs` + `gdp_wy.rs` (GDP conv1d + 3-Householder recurrent scan + chunked-WY prefill),
  - `dsa.rs` + `dsa_idx.rs` (NoPE Sparse MQA, FP8 `528 B` KV cache, DSA Lightning Indexer + streaming top-2048),
  - `moe.rs` + `moe_kernels.rs` (OCP MXFP4 routed experts, clamped ReLU², latent bottleneck, shortcut routing, shared expert),
  - `dense.rs` (MXFP8 & Q8_0/F16 dense linears, f32 `lm_head`),
  - `mtp.rs` (sequential depth-3 MTP + verify),
  - `vision.rs` + `vision_encoder.rs` (Pixtral 30L + 2×2 PatchMerger),
  - `engine.rs` (forward loop, prefill/decode/verify, prefix snapshots, sampling).
- Wire into `src/main.rs` (detect `params.json` with `hybrid_layer_pattern`+`gdp`, or `config.json` with
  `model_type == "nemochonk"`) and `src/server/` (`nemochonk_worker.rs` + `nemochonk_parse.rs` for
  `[THINK]...[/THINK]` and `[TOOL_CALLS]name[ARGS]{...}`, keeping Inkling and Qwen4 workers untouched).
- Rejected:
  - Folding into `src/qwen4/` (Wide Residual, 3-Householder GDP, NoPE MQA + LayerNorm DSA, 2-matrix clamped
    ReLU², latent shortcut MoE, and Tekken v15 differ in almost every layer).
  - A separate binary (NemoChonk is a standard chat/multimodal LLM that belongs in `grout` and `grout-server`).

### (c) Weight arithmetic formats. Recommend: **native OCP MXFP4 experts + MXFP8 trunk kept native + Q8_0 (or F16 opt-in) for BF16 trunk linears**.
- **Routed experts (44.62 GiB):** keep native OCP MXFP4 (E2M1 + UE8M0 block-32). Add `mxfp4` GEMV (decode)
  and grouped block-scaled MMA (prefill, `f4e2m1fnx2` × `f8e8m0` / `f8e4m3` on Blackwell sm_120/sm_100).
- **MXFP8 trunk linears (1.19 GiB):** keep native OCP MXFP8 (E4M3 + UE8M0 block-32), reusing Inkling's
  MXFP8 GEMV/MMA kernels (`moe_up_mxfp8` / `quantize_rows_mx8` patterns) or dequant-to-f16 for MVP P1.
- **BF16 trunk linears (GDP 3.67 GiB, latent+router 0.33 GiB, `lm_head` 1.50 GiB):**
  - Default on 32 GiB GPU: **Q8_0 at load** (saves 2.58 GiB VRAM → more GPU expert cache slots; `lm_head`
    accumulates in f32 per `unemb_logits_in_fp32`).
  - Opt-in (`GROUT_NEMOCHONK_TRUNK=f16`): F16 cuBLAS (default on ≥80 GiB GPUs, and used for P1 numerical
    parity gating before turning on Q8_0).
- **Small tensors:** norms, `A_log`, `dt_bias`, `conv1d`, `router_biases`, `wide_residual` logits stay FP32.

### (d) Checkpoint format & tokenizer. Recommend: **support official `params.json` + `tekken.json` directly**, with optional HF `tokenizer.json` fallback.
- `mistralai/NemoChonk-Nano-95B-A7B-Preview` does **not** ship `config.json`, `tokenizer.json`, or
  `chat_template.jinja`.
- Write a self-contained Rust `tekken.json` v15 loader in `src/nemochonk/tok.rs` that parses Tekken's
  `config`, `vocab` (base64 token bytes), and `special_tokens`, and builds a `tokenizers::Tokenizer` in
  memory (or runs byte-level BPE directly with `fancy-regex`), plus ships the Mistral v15 chat template
  (`reasoning_effort` = `low` | `high` | `max`, `[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`,
  `[INST]`, `[IMG]`, `[THINK]`, `[TOOL_CALLS]`, `[TOOL_RESULTS]`).
- If `tokenizer.json` is present alongside `tekken.json`, allow loading it for fast startup / A/B testing.
- Rejected: requiring users to convert the 63 GB checkpoint to HF format before running `grout`.

### (e) Scope & milestone order. Recommend: **Text-only dense-fallback MVP first, then sparse DSA, chunked-WY GDP, MTP, server, vision, and SIMT/graphs**.
- Basic milestone (P0–P3): text-only CLI generation with exact parity against Python reference, working on
  RTX 5090 (tiered cache) and resident mode, with sparse DSA + FP8 KV cache and chunked-WY GDP prefill.
- Full milestone (P4–P7): depth-3 MTP speculative decoding, `grout-server` OpenAI chat/tools/reasoning,
  Pixtral vision encoder, and Resident CUDA graphs + `oxide-kernels` SIMT decode fusion.

---

## 3. Reusable grout infrastructure vs new work

| Subsystem | Reusable from grout | New work in `src/nemochonk/` |
|---|---|---|
| Download & HF cache | `grout-download` (`*.json`, `*.safetensors`), `src/hf_cache.rs` | None (works on `mistralai/NemoChonk-Nano-95B-A7B-Preview` as-is) |
| Config & safetensors | `safetensors`, `memmap2`, `src/inkling/upload.rs` pinned streaming | `params.json` + `consolidated.safetensors.index.json` loader; Megatron sublayer-to-block key mapper |
| Tokenizer & chat | `src/tok.rs` (`tokenizers` 1.0), `src/server/template.rs` (`minijinja`) | `tekken.json` v15 loader; Mistral v15 chat template + `[THINK]`/`[TOOL_CALLS]` parser |
| Residual & norms | `src/qwen4/hc.rs` patterns, RMSNorm kernels | 3-stream static `WideResidualReader`/`Writer` (f32); `LayerNorm` for DSA indexer |
| Linear attention (GDP) | `src/qwen4/gdn.rs`, `gdn_wy.rs`, `gdn_ring.rs` (conv1d + WY scan + prefix snapshots) | 3-Householder unrolled scan & WY prefill (`P=3`, `Dv=64`, `Dk=128`, 1:1 heads); Mamba2 `norm_before_gate=false` silu gate |
| Sparse attention (DSA) | `src/qwen4/qsa.rs`, `qsa_fa.rs`, `qsa_idx.rs` (streaming 4-stage top-k) | NoPE MQA (16:1, `D=256`), DSA ReLU-weighted indexer (`H=4, D=128, topk=2048`), `fp8_ds_mla` 528-byte KV cache + FP8 indexer K cache |
| MoE (MXFP4 + shortcut) | `src/inkling/kernels.rs` (sigmoid+bias routing, MXFP8), `src/qwen4/moe.rs` (grouped 64-row plan, shared expert) | OCP MXFP4 (E2M1 + UE8M0 block-32) GEMV & grouped MMA; clamped ReLU²; 768-dim latent bottleneck + norm; **GPU LRU expert cache + shortcut-MoE async H2D prefetch** |
| Dense linears & LM head | `src/cublas.rs`, `src/qwen4/dense.rs` (`linear_q8`), `src/dense_fp4.rs` | OCP MXFP8 dense linear (E4M3 + UE8M0 block-32); f32-accumulated `lm_head` |
| Sampling | `src/qwen4/sample.rs`, `sample_rows.rs`, `src/inkling/engine.rs` (`min_p`, `top_p`, `temp`) | Default recommended sampling (`temp=1.0, top_p=1.0, min_p=0.005`) |
| MTP speculative | `src/qwen4/mtp.rs`, `engine_mtp.rs`, `engine_spec.rs`, `engine_verify.rs`, `draft_policy.rs` | Single shared layer repeated `depth=3`, `megatron` norms, Sparse MQA + F16 KV + Shortcut MoE |
| Vision (Pixtral) | `src/qwen4/vision.rs`, `vision_encoder.rs`, `src/server/image.rs` | 14×14 patch conv, 2D interleaved RoPE, 30L SwiGLU ViT, channel-major 2×2 `PatchMerger` + `gelu_tanh` adapter |

---

## 4. Phases, gates, and checkpoints

Conventions: follow `PLAN_QWEN3_5.md` / `PLAN_NEMOTRON_DECISION.md`:
- jj workspaces per agent, changes described `nemochonk P<n> <area>: …`.
- Build outside the GPU lock; run GPU tests/benchmarks under `scripts/gpu-run`.
- Python reference scripts: check `free -g` first and run one >8 GB job at a time (`flock /tmp/ram.lock`).
- Large checkpoints and reference dumps live under `../hf_models/`, never `/tmp`.
- cuTile rules: f32 length scalars (`hint_free`), ping-pong read+written tensors, fresh `ExecutionContext` per chunk.

### Phase 0: checkpoint audit, reference harness, and tokenizer (~1 day, no engine code)
1. Download `mistralai/NemoChonk-Nano-95B-A7B-Preview` to `../hf_models/nemochonk_nano_95b/` via
   `grout-download` (63.3 GB).
2. **Checkpoint header audit:** write a small script `scripts/nemochonk_inspect.py` that reads the 4 shard
   safetensors headers (no weight loading, <100 MB RAM) and emits `src/nemochonk/REFERENCE.md` containing:
   - Exact tensor names, shapes, and dtypes for every sublayer type (`M`, `*`, `-`, `E`, `mtp_*`, `vision_*`),
     confirming Megatron sublayer-to-block indexing and confirming which tensors have `qscale_weight` vs BF16 vs FP32.
   - Exact byte count verification against §1.2.
   - Verification of `tekken.json` v15 schema and special token IDs (`<s>`, `</s>`, `[INST]`, `[/INST]`,
     `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `[TOOL_RESULTS]`, `[/TOOL_RESULTS]`, `[IMG]`, etc.).
3. **Reference forward dumps (layer-by-layer on 32 GiB RAM):**
   - Because the full 95B model does not fit in 31 GiB host RAM in Python, write `scripts/nemochonk_reference.py`
     using **streaming layer-by-layer execution** from the mmap'd safetensors shards (loading 1 block at a time,
     dequantizing only the active 10 experts per token in fp32/bf16, freeing each block before the next — peak
     RAM < 6 GiB!).
   - Produce golden reference dumps in `../hf_models/nemochonk_ref/`:
     - `tok_cases.json`: token IDs from `mistral-common` v15 for text, system prompt, `reasoning_effort`
       (`low`/`high`/`max`), tools, multi-turn, and image placeholders.
     - `short_prompt.bin` (~64 tokens, 4 decode steps): per-block 3-stream outputs, GDP recurrent states,
       Sparse MQA outputs, router top-10 IDs & weights, final logits (fp32), and MTP depth-3 draft logits.
     - `long_prompt_4k.bin` (~4096 tokens, triggers DSA `kv_len > 2048`): DSA top-2048 indices, Sparse MQA
       outputs, and final logits.
   - Cross-check `scripts/nemochonk_reference.py` math against `mistral/Mistral5-NemoChonk-Preview` source on
     every op (especially MXFP4 nibble order, UE8M0 scale formula, GDP axis order, Mamba2 output norm, DSA
     LayerNorm eps, and MTP `megatron` norms).

**Gate P0:** `src/nemochonk/REFERENCE.md` complete; `tok_cases.json`, `short_prompt.bin`, and `long_prompt_4k.bin`
generated cleanly under `MemoryMax=12G`; all *(verify P0)* items resolved.

### Phase 1: config, Tekken v15 tokenizer, loader, and GPU expert cache (~1.5 days)
1. `src/nemochonk/config.rs`: parse `params.json` (and optional HF `config.json`), parse `hybrid_layer_pattern`
   into 40 `BlockSpec`s, validate dims and quantization config.
2. `src/nemochonk/tok.rs`: pure-Rust `tekken.json` v15 loader + Mistral v15 chat template.
   - Unit test against `tok_cases.json`: **100% exact token-ID match** on every case.
3. `src/nemochonk/weights.rs`:
   - Consolidated safetensors shard reader (`consolidated.safetensors.index.json`), Megatron sublayer key
     mapping, on-GPU upload for BF16→F16/Q8_0, MXFP8 (keep native or dequant-to-f16 for MVP), and FP32 params.
   - Host-mmap `embed_tokens` gather (0 GiB VRAM).
4. `src/nemochonk/expert_cache.rs`:
   - Contiguous per-expert MXFP4 representation split into two bankable halves (`w1` `[4096, 384]` U8 +
     `w1_scale` `[4096, 24]` U8 = `1,671,168 B`; `w2` `[768, 2048]` U8 + `w2_scale` `[768, 128]` U8 =
     `1,671,168 B`; total `3,342,336 B` = 3.19 MiB/expert) so `w1` and `w2` support per-bank split-join.
   - **Resident backend:** allocates 44.62 GiB on GPU, streams all 14,336 experts once at load.
   - **Device-side L1 GPU hot-expert cache (`chonk.cpp` design):**
     - Allocates configurable VRAM slab (auto: free VRAM minus 4 GiB reserve → ~20–22 GiB / ~6,400–6,900
       slots on RTX 5090).
     - Device-side `cache_assign`, `cache_victim` (8-class decayed-frequency LRU, 128-row half-life,
       multiplicity-aware frequency), and `cache_book` kernels — hit-only layers skip fill with zero host
       involvement.
     - Side-stream **4-CTA `cache_fill` kernel** using unrolled `__ldcs` streaming reads from mapped pinned
       host memory (`cuMemHostRegister`), with **per-bank split-join** (`E_w1` then `E_w2`).
   - **Host backing tiers:**
     - `pinned` (≥64 GiB RAM): all 44.62 GiB registered via `cuMemHostRegister` (zero host syncs, CUDA-graph
       compatible).
     - `tiered` (32 GiB RAM, default on this workstation): ~16–18 GiB pinned-RAM L2 cache (`cuMemHostRegister`)
       + `MADV_RANDOM` mmap'd safetensors L3 NVMe backing; host only intervenes on L1+L2 double-misses.
   - **Selective prefill streaming:** borrows a slice of the L1 slab as a double-buffered streaming bank
     (without thrashing hot decode slots), streaming only unique selected experts per layer.

**Gate P1:** `cargo test --lib nemochonk::` passes tokenizer exact-match tests and synthetic expert-cache
hit/miss/eviction/prefetch tests; loading the real checkpoint on RTX 5090 succeeds within 32 GiB VRAM and
20 GiB host RSS (`GROUT_MEMLOG` verified).

### Phase 2: core kernels & text-only forward parity (MVP, ~3 days)
Implement and unit-test each kernel family against host f32 references before assembling `engine.rs`:
1. **`wide_res.rs`:** `wide_res_init`, `wide_res_read`, `wide_res_write`, `rms_norm` (f32 inner, no `+1`).
2. **`dense.rs`:**
   - OCP MXFP8 GEMV (decode) and GEMM (prefill, or dequant-to-f16 + cuBLAS in MVP, native MXFP8 MMA in P6).
   - Q8_0 / F16 dense linears (reusing `src/qwen4/dense.rs` + `src/cublas.rs`).
   - F32-accumulated `lm_head` projection (`unemb_logits_in_fp32`).
3. **`gdp.rs` (MVP sequential scan):**
   - Causal depthwise conv1d (`W=4`) + `silu` over 16,896 channels + conv-state advance (adapted from `qwen4/gdn.rs`).
   - L2 norm (`eps=1e-6`, `q *= 128^-0.5`), `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)`.
   - 3-Householder recurrent scan over `[24, 64, 128]` f32 state.
   - Mamba2 output gate: `u = o * silu(z)` → per-head RMSNorm (`Dv=64`) → `o_norm` → `wo`.
4. **`dsa.rs` (MVP dense causal MQA + F16 KV cache):**
   - NoPE MQA (`16 Q : 1 KV`, `head_dim = 256`) prefill & decode attention (adapted from `qwen4/qsa_fa.rs`).
5. **`moe.rs` + `moe_kernels.rs`:**
   - Clamped ReLU² (`relu(16 * tanh(x / 16))^2`).
   - Sigmoid + score-space bias top-10 router (`512` experts, renorm × `3.16`).
   - **OCP MXFP4 expert GEMV (decode, `K=768` for `w1`, `K=4096` for `w2`)** reading directly from
     `expert_cache` slot pointers (supports both Resident contiguous array and Cache indirect slot table!).
   - **OCP MXFP4 grouped prefill GEMM** (block-scaled MMA `f4e2m1fnx2` × UE8M0 or W4A16 dequant-in-tile for
     MVP), plus latent `down_proj` / `routed_expert_norm` / `up_proj` and shared expert.
6. **`engine.rs`:**
   - Wire the 40-block forward loop with **shortcut-MoE early routing + `cache_assign` + side-stream
     `cache_fill` overlapped with BOTH the mixer (`GDP` / `Sparse MQA`) AND the shared FFN (`shared_w1` +
     `shared_w2`)**, using per-bank split-join (`w1` waits on `E_w1`, `w2` waits on `E_w2`).
   - Wire into `src/main.rs` (`--model`, `--prompt`, `--max-new-tokens`, `--sample`, `--temperature`,
     `--top-p`, `--min-p`, `--reasoning-effort`, `--expert-residency`, `--expert-cache-gb`,
     `--host-backing`).

**Gate P2 (CHECKPOINT A — MVP correctness):**
- Block-by-block comparison against `short_prompt.bin` (with `GROUT_NEMOCHONK_TRUNK=f16`):
  - Per-block hidden cosine similarity ≥ 0.9999; router top-10 agreement ≥ 99%; greedy argmax matches
    reference on all 4 decode steps; teacher-forced KL(ref || grout) < `5e-3`.
- Compare `GROUT_NEMOCHONK_TRUNK=q8` vs `f16` KL and VRAM savings; decide default trunk format for 32 GiB GPU.
- End-to-end coherent CLI generation on RTX 5090.

### Phase 3: DSA Lightning Indexer, FP8 KV cache, and chunked-WY GDP prefill (~2.5 days)
1. **DSA Lightning Indexer (`dsa_idx.rs`):**
   - `LayerNorm` (`eps=1e-6`) + `wq_b` (MXFP8) + `wk` + `k_norm` + `weights_proj / sqrt(512)`.
   - FP8 indexer K cache (`132 B/tok/layer`: 128 e4m3 + 1 f32 scale).
   - Materialized ReLU-weighted score + top-2048 for short/decode (`kv_len > 2048`), and **4-stage streaming
     top-2048** (adapted from `src/qwen4/qsa_idx.rs`) for long prefill chunks (`kv_len` up to 1M) so score
     matrices `[T, kv_len]` are never materialized.
   - Sparse MQA gather-attention (prefill & split-K decode) over the 2048 selected KV indices.
2. **FP8 KV cache (`fp8_ds_mla`, `528 B/tok/layer`):**
   - Exact writer matching `sparse_mqa_fp8_cache.py`: 2 groups of 128 per K and V, power-of-two ceil-to-exp2
     f32 scale (`(u32 + 0x7FFFFF) & 0x7F800000`), clamp `[-448, 448]` to E4M3.
   - Sparse MQA reader dequantizing 528-byte rows on the fly (`--kv-dtype fp8|f16`, default `fp8`).
3. **Chunked-WY GDP prefill (`gdp_wy.rs`):**
   - Unroll each chunk of `T` tokens into `3T` micro-steps (decay on `p=0`, query read on `p=2`) and run
     chunked-WY matrix-multiply scan (adapted from `src/qwen4/gdn_wy.rs`), replacing the sequential loop for
     prefill (`T >= 16`).

**Gate P3:**
- `long_prompt_4k.bin` parity: DSA top-2048 recall ≥ 99.5% vs fp32 reference; Sparse MQA output cosine ≥ 0.999;
  chunked-WY GDP matches sequential GDP within `1e-4` max-abs.
- Memory & length gate: 128K-token context fits comfortably on RTX 5090 alongside ~20 GiB expert cache
  (KV + indexer K = 0.64 GiB).

### Phase 4: Sequential MTP speculative decoding (configurable depth 2/3) & compact GDP3 rollback (~2 days)
1. `src/nemochonk/mtp.rs`:
   - Load `mtp_norm_e`, `mtp_norm_h`, `mtp_linear` (MXFP8), `mtp_layers.0.*` (Sparse MQA + F16 KV + FP8
     indexer + Latent Shortcut MoE with 512 MXFP4 experts), `mtp_norm`.
   - Share target `embed_tokens` and `lm_head`.
   - On RTX 5090 (tiered cache), MTP's 512 experts (1.59 GiB) share the same `ExpertCache` slab (tagged as
     layer `40`) so they need zero extra dedicated VRAM!
2. Speculative loop (reusing `src/qwen4/engine_spec.rs` / `engine_verify.rs` / `draft_policy.rs`):
   - Support configurable draft depth `--mtp-depth 2|3` (default `2` in offloaded mode, `3` in resident mode:
     `chonk.cpp` found MTP-2 beats MTP-3 on offloaded GPUs because the 3rd serial draft step + extra verify
     misses cost more than its marginal acceptance; measure both at Gate P4).
   - **Multi-slot compact GDP3 rollback (`24 MiB` per rollback slot for `[32, 24, 64, 128]` f32):** retain
     per-verify-row GDP3 state snapshots so draft rejection selects the exact accepted slot in O(1) without
     recomputing GDP state (matching `chonk.cpp` PR 06).
   - Verify `1 + depth` tokens in one target forward pass: deduplicating expert IDs across verify rows
     amortizes expert cache misses by up to 3–4× on RTX 5090 — a **major throughput multiplier** in
     tiered-cache mode!

**Gate P4:**
- MTP draft logits match `short_prompt.bin` reference; exact rejection sampling passes distribution chi² test
  (`scripts/spec_dist_chi2.py` pattern); `--no-mtp`, `--mtp-depth`, and `--deterministic` flags work; compare
  MTP-2 vs MTP-3 acceptance rate and end-to-end tok/s on RTX 5090.

### Phase 5: `grout-server` integration (chat, reasoning, tool calls, prefix cache) (~1.5 days)
1. `src/server/nemochonk_parse.rs`: streaming parser for Mistral v15 output format:
   - `[THINK]...[/THINK]` → OpenAI `delta.reasoning` / `message.reasoning`
   - `[TOOL_CALLS]fn_name[ARGS]{...}` → OpenAI `delta.tool_calls` / `message.tool_calls`
   - `reasoning_effort` (`low` | `high` | `max`, default `high`), recommended sampling defaults (`min_p`).
2. `src/server/nemochonk_worker.rs`: wire `NemoChonkEngine` into `grout-server` with prefix snapshot caching
   (GDP conv+recurrent state + Sparse MQA KV/indexer length + MTP KV length), SSE streaming, and cancellation.
3. Golden template & parser tests in `src/server/testdata/nemochonk_chat_cases.json`.

**Gate P5:** `cargo test --lib server::` passes; `grout-server` passes curl/OpenAI SDK smoke tests for
streaming chat, `reasoning_effort`, and multi-turn tool calling.

### Phase 6: Pixtral vision encoder (~1.5 days)
1. `src/nemochonk/vision.rs` + `vision_encoder.rs`:
   - Image preprocessing (resize preserving aspect ratio up to `1540` px, divisible by `28 = patch_size * merge`,
     ImageNet/Mistral normalization *(verify P0 exact mean/std from `preprocessor_config.json` / `mistral-common`)*).
   - 14×14 `patch_conv` → `ln_pre` → 30× ViT layers (2D interleaved RoPE `theta=10000`, block-diagonal
     multi-image attention via grout's non-causal FMHA, SwiGLU 6144) → `pre_mm_projector_norm` → channel-major
     2×2 `PatchMerger` → `w_in` → `gelu_tanh` → `w_out`.
   - On-demand weight loading (or offload after image encoding) so the 3.11 GiB vision tower does not permanently
     steal expert cache VRAM on RTX 5090.
   - Splice projected embeddings into `[IMG]` (id 10) token positions before the 40-block text forward.
2. Wire `--image` in `src/main.rs` and `image_url` in `nemochonk_worker.rs`.

**Gate P6:** Vision features match Python reference (cosine ≥ 0.9999); multimodal CLI & server smoke test
accurately describes test images.

### Phase 7: performance optimization (CUDA graphs, native MXFP8/MXFP4 MMA, SIMT, prewarm) (~2–3 days)
1. **Prefill speed:** native OCP MXFP4 (W4A8 / W4A4) and OCP MXFP8 block-scaled tensor-core GEMMs in cuTile
   (following `src/dense_fp4.rs` and `src/qwen4/moe_kernels.rs`), plus autotuning records under
   `benchmarks/tuning/sm_120/` (and `sm_100/` when available).
2. **Decode speed (Resident & Pinned-RAM Cache modes):**
   - Single-token and 3/4-token-verify **CUDA graphs** (works in *both* Resident mode and 64+ GiB pinned-RAM
     cache mode thanks to device-side `cache_assign` + `__ldcs` `cache_fill` with fixed buffer addresses!).
   - `oxide-kernels` SIMT fusion for wide-residual read/write, compact GDP3 3-Householder decode step,
     4-CTA `__ldcs` `cache_fill`, and MXFP4 indexed GEMV (handling 1–4 verify rows cleanly without falling
     back to padded grouped MMA).
3. **Decode & prefill speed (Tiered-cache tuning):**
   - Profile copy-stream vs compute-stream overlap in `nsys` across mixer + shared FFN + `w1`/`w2` split-join;
     log per-request cache hit rate, unique lookups, L1/L2/L3 miss bytes, and exposed wait ms.
   - Evaluate 1-layer lookahead prestaging for selective prefill streaming (proved +7.4% prefill on RTX 3090
     in `chonk.cpp`).
   - Optionally explore prompt-lookup / n-gram speculative drafting (`src/inkling/ngram.rs`) combined with
     MTP-2 fallback for coding/edit workloads (gated on strict greedy parity).
4. **JIT prewarm:** register `Model::NemoChonkNano` in `src/jit_prewarm.rs` for fast server startup.

**Gate P7:** Documented `benchmarks/src/bin/nemochonk_bench.rs` throughput table (prefill & decode, 1K / 32K /
128K context, with and without MTP) and KL gate confirmed bit-identical or within tolerance.

---

## 5. Known risks and pitfalls

1. **OCP MXFP4 vs NVFP4 scales:** Qwen4/Inkling NVFP4 uses FP8 E4M3 scales per 16 elements + per-tensor f32
   scale (`weight_scale_2`). NemoChonk uses **OCP MXFP4** (E2M1 nibbles + **UE8M0** power-of-two exponent
   scales per **32** elements, no `weight_scale_2`). Do not mix the two scale formats or block sizes.
2. **Megatron sublayer indexing:** `params.json` has `n_layers: 72` (sublayers), while the model has 40 blocks.
   `*E` blocks share a sublayer index between attention and MoE, whereas `M-` blocks use consecutive indices.
   Always derive the tensor-name table from `hybrid_layer_pattern` and assert 100% of checkpoint tensors are
   accounted for at load.
3. **GDP subtle differences from Qwen4 GDN:**
   - Head axis comes **before** Householder axis (`[H, P, D]`, not `[P, H, D]`).
   - Output norm is **after** `silu(z)` gating (`norm_before_gate = false`), not before.
   - `Dv = 64` while `Dk = 128` (non-square state `[64, 128]`), unlike Qwen4's square `[128, 128]`.
4. **32 GiB RAM + 32 GiB VRAM double constraint on RTX 5090:**
   - Loading must stream one shard / tensor at a time without copying all 63 GB into host heap.
   - Never run full-model PyTorch in Python on this machine; Phase 0 reference script must stream block-by-block
     under `MemoryMax=12G`.
   - Vision tower (3.11 GiB) should load on-demand (or release after encoding) so it doesn't evict ~1,000
     routed experts from the GPU cache during text-only serving.
5. **`unemb_logits_in_fp32` and recommended sampling:** accumulating `lm_head` in f16 can shift logits on a
   262k vocab; always accumulate logits in f32. Mistral notes `top_p < 1.0` (e.g. `0.95`) increases endless
   generations — default to `temperature=1.0, top_p=1.0, min_p=0.005`.
6. **DSA Lightning Indexer key precision (`chonk.cpp` PR #35101):** preserve full key precision in the 4-head
   DSA Lightning Indexer accumulation (f32 dot products after FP8 dequant); precision loss there degrades
   top-2048 recall at long context.
7. **cuTile 0.5 pitfalls (from `src/inkling/TODO.md`):** pass sequence lengths as `f32` (`hint_free`) to
   avoid JIT explosion, use fresh `ExecutionContext` per chunk, keep block-scaled MMA token tiles at 64, and
   avoid `[4096, 16]` compare tiles in `dsa_idx.rs` (ptxas RAM blowup).
