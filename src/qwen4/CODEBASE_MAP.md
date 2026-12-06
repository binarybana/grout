# grout codebase map (for the Qwen4 port)

Written 2026-12-05 by an exploration agent; line numbers are approximate and drift.

## 1. Structure and model-family selection
- `src/lib.rs`: pub `hf_cache`, `inkling`, `jit_prewarm`, `kernels`, `model`, `server`; private `config`, `cublas`, `flash_decode`, `loader`.
- `src/model.rs` (6.5K lines): `Qwen3Engine` (:1491), StepGraph op list (`GraphOp` :839, `StepGraph` :1040, `TensorPool` :1199); single-token decode captured as a CUDA graph (`DecodeCudaGraphRunner` :532); per-GPU tuning (`TunedDefaults` :262, `benchmarks/tuning/sm_XY`).
- `src/config.rs`: `Qwen3Config` (:7, dense only), `SafetensorsIndex`, `GenerationConfig`.
- `src/loader.rs`: `WeightLoader`, mmaps shards, **requires `model.safetensors.index.json`** (:29), host-casts F16/BF16/F32/F64 to f16 (`cast_to_f16` :107).
- `src/kernels.rs`: Qwen3 cuTile kernels (`#[cutile::module] kernels` :61).
- `src/flash_decode.rs`: split-K GQA decode attention (`attention_decode_kernel_grouped` :49), model.rs only.
- `src/cublas.rs`: cuBLAS via cudarc: `gemv_f16_op` :439, `gemm_f16_op` :478, `GemvInPlace` :576, `gemm_f16_f32out_raw` :682 (shared with Inkling engine.rs:2519 and vision).
- `src/hf_cache.rs`: `--model org/name` -> HF cache snapshot path. `src/download_main.rs` = `grout-download`.
- `src/jit_prewarm.rs`: records compiled cuTile variants, recompiles them in parallel next startup; wired into `InklingEngine::load` only (`RecordOnDrop`).
- `oxide-kernels/`: cuda-oxide SIMT kernels; `build.rs` compiles to sm_120 PTX and embeds; loaded by `src/inkling/simt.rs:217` (`ptx_source`) or `GROUT_SIMT_PTX`. `simt/` = tile-library prototype (experiments only).
- `src/inkling/`:
  - `config.rs`: config parse validated against **hard-coded constants** (:281-304: HIDDEN=2304, NUM_EXPERTS=128, TOP_K=8, INTERMEDIATE=1152).
  - `weights.rs`: `ModelWeights`, `LayerWeights`, `ExpertWeights`, `Q8Weight`.
  - `upload.rs`: pinned-buffer streaming + on-GPU conversion.
  - `kernels.rs` (3.6K lines): cuTile kernels for all non-GEMM ops.
  - `engine.rs` (5.9K lines): `InklingEngine` (forward, caches, CUDA graphs, prefix snapshots, sampling, generate loop).
  - `dspark.rs`, `dspark_kernels.rs`: speculative decoding with the checkpoint's draft head (`mtp.safetensors`).
  - `draft_policy.rs` (drafts per round), `ngram.rs` (prompt-lookup drafter).
  - `simt_gemv.rs`, `simt_verify.rs`, `simt_attn.rs`, `simt_far.rs`, `simt_dense.rs`, `simt_draft.rs`: cuda-oxide host wrappers. `simt.rs`: PTX loader + interop experiments.
  - `vision.rs`, `vision_encoder.rs`, `vision_kernels.rs`: image input.
  - `TODO.md`, `NUMERICS.md`: design notes and accuracy study.
- **Selection: no trait/enum; separate engines.** `src/main.rs` reads `model_type` (:96-101), matches (:184-188): `"inkling2_loop"` -> `run_inkling` (:116), `"qwen3"`/empty -> `Qwen3Engine::load`, else error. `src/server_main.rs` is **Inkling-only** (`server/worker.rs:5,110-136` builds `InklingEngine` directly). A new family = new match arm + generalized server worker or an engine trait.

## 2. Existing Qwen support
- Dense Qwen3 only (`Qwen3Engine`; benchmarked qwen3_4b / qwen3_32b). No MoE, Qwen3-MoE/Next/3.5, no gated DeltaNet/linear attention anywhere.
- Limits: sliding window rejected; head_dim must be 128 (`ROPE_BLOCK`, checked ~:1530).
- f16 weights, q/k/v and gate/up concatenated at load, projections via cuBLAS.
- KV: contiguous f16 `[kv_heads, max_seq, head_dim]` per layer (:1643); no paging, no int8.
- Hard-coded ChatML when `<|im_start|>` in vocab (:1537, :2352). Host sampling (`sample_next` :2362) or GPU argmax.

## 3. Weight loading / quantization
- Safetensors only, **no GGUF reader** (`../hf_models/inkling_2_mini_gguf` exists for llama.cpp comparisons).
- Qwen3 path: all f16 on host.
- Inkling (`weights.rs:1-18`, `load` :642): bf16 -> f16, or **Q8_0 at load** (int8 + f16 scale per 32) for q/k/v/o and unembedding. Host `quantize_q8_0` :108; bit-identical GPU `load_bf16_to_q8` (inkling kernels.rs:3605); `load_bf16_to_f16` :3584. fp32 params stay fp32.
- Experts stay in checkpoint format: **NVFP4** (E2M1 + e4m3 per 16 + per-expert f32) or **MXFP8** (e4m3 + e8m0 per 32) (`ExpertWeights` :151).
- `GROUT_LOAD_LEGACY=1` = host loading path; `examples/inkling_load_check.rs` checks both give same bytes.
- Dequant inside kernels except `q8_dequant` (:2617) before cuBLAS in prefill.
- Missing: AWQ, k-quants, load-time FP4/FP8 expert quantization (prefill only quantizes activations: `quantize_rows_fp4` :2782, `quantize_rows_mx8` :2849).

## 4. Kernel inventory (G = generic, I = Inkling-specific)
- Dense GEMM/GEMV: G cuBLAS; I `gemv_q8` (:3351), `gemm_q8_rows` (:3396); cuda-oxide `gemv.rs` (`gemv_q8_l*`), `verify.rs` (`gemm_q8_rows_*`), `q8d.rs` (`gemm_q8d_mma_*`). G unused: `group_gemm_f16_nt_desc`, `gemm_persistent_f16` (kernels.rs:153, :71), microbenchmarks only.
- MoE (I; sigmoid routing; patterns reusable):
  - Routing `route_topk` (:2098) hard-coded 128 experts / top-8, sigmoid+bias, renorm+scale; oxide `route_topk_warp`, `router_k`, `router2_k`.
  - Decode: per-assignment expert GEMVs `moe_up_nvfp4` :2200, `moe_up_mxfp8` :2261, `moe_down_*` :2309/:2547; SIMT `gemv.rs` `moe_*_simt`.
  - Verify: dedup kernels (:2421+; `verify.rs` `*_dedup_simt`; `moe_mma.rs`).
  - Prefill: device planning (`moe_count` :2658, `moe_plan` :2693, 64-row tiles/expert), block-scaled FP4/FP8 tensor-core GEMMs (`moe_up_fp4` :3158, `moe_down_fp4` :3205, `moe_up_mx8` :3241, `moe_down_mx8` :3275), `moe_combine` :3308.
  - Activation: softcapped SwiGLU (:2157). **No shared-expert path** (config rejects `n_shared_experts != 0`, ~:159).
  - Engine dispatch: `experts` (engine.rs:4637), `experts_grouped` :4327, `experts_dedup` :4479.
- Attention:
  - G (Qwen3, f16, RoPE): `fmha_prefill_*` (kernels.rs:949-2439), `fmha_decode_gqa_split_mapped` :2889 + `splitk_reduce_merge_mapped` :3048, `flash_attn_causal_seq_*`, `flash_decode.rs`.
  - I (no RoPE; rel bias, sink logit, output gate): `attention_split_grouped` :1327, `attention_merge_grouped` :1524, `attention_prefill` :1596, `attention_prefill_far(_split)` :1806/:1894 + merge :1975; oxide `attn_decode_i8`, `attn_decode_i8_mt`, `attn_far_i8`.
  - int8 KV (codes + f16 scale per 64; `KvDtype` engine.rs:372) only for Inkling global layers; sliding = f16 rings. No paged KV.
- Norms: G `rms_norm_mapped_f16` :312, `add_rms_norm_*` :3135-3252, `qk_norm_mapped_f16` :3310, fused QK-norm+RoPE+KV-write :3375-3841 (D=128, f16). I `rms_norm_f16out` :382, `embed_norm` :82; oxide fused glue `mix_norm_k`, `post_attn_k`, `moe_finish_k`, `prepare_k`.
- RoPE: G `rope_f16`, `rope_seq_f16`, `rope_seq_dynpos_f16` (:538-617), full rotary D=128 only. I `head_norm_rope` (dspark_kernels.rs:405). Qwen4 M-RoPE: `qsa::mrope_posf` (per-frequency T/H/W positions from `StepParams` words 18/19 + `QsaScratch::rope`; agent V, `engine_vision.rs`).
- Causal short conv (I) — closest to a DeltaNet conv1d: `kv_conv_cache` :839/:969, `hidden_conv` :1255 (4 taps, f32, rolling state), `advance_conv_state` :1230, `conv_history`/`conv_commit` for spec rollback (dspark_kernels.rs:78, :112). Ping-pong conv state, snapshotted for prefix cache (`ConvSnapshot` engine.rs:423). **No recurrent-state scan / chunked delta-rule kernel.**
- Sampling: I in-graph `logits_select` :3459, `select_reduce` :3543 (softcap, argmax or Gumbel-max); `sample_partial`/`argmax_final` for rejection sampling; host top-k/top-p/min-p `pick` engine.rs:5646. G `argmax_blocks_f16` :352, `lm_head_argmax_blocks_f16` :409.

## 5. Testing / validation
- `tests/`: `kernels.rs` (Qwen3 kernels), `e2e_generation.rs` (Qwen3 CLI smoke, ignored), `inkling_kernels.rs` (kernels vs host ref on synthetic data), `inkling_primitives.rs` (FP4/FP8 probes), `inkling_simt*.rs` (oxide vs tile). Model-needing, `--ignored --test-threads 1`: `inkling_reference.rs`, `inkling_mtp`, `inkling_prefix_cache`, `inkling_sessions`; `inkling_rejection` GPU only.
- Reference scripts (uv PEP 723): `scripts/inkling_reference.py` (transformers ids/hidden/logits dump; `GROUT_INKLING_REF=... cargo test --test inkling_reference -- --ignored`); `scripts/inkling_kld_reference.py` (fp32 top-k teacher-forced ref; `--emulate`, `--kv`).
- `examples/inkling_kld.rs --ref X --mode prefill|decode|verify --chunk N`: KL(ref||grout) + top-1 agreement — **main accuracy harness**; method in `NUMERICS.md`.
- Other examples: per-path benches, `inkling_mtp_dump` + `scripts/inkling_dspark_reference.py`, `inkling_spec_dist` + `scripts/spec_dist_chi2.py`.
- `benchmarks/`: `grout_bench` (Qwen3), `inkling_bench` (`-p/-n/-d`, `--agentic`, `--sweep`), `--features benchmarks`; microbenches in `benchmarks/src/bin`; vLLM/SGLang/llama.cpp/TRT-LLM comparison scripts; tuning records.
- `run.sh` builds + starts grout-server for Inkling. `scripts/agent_replay.{py,sh}`. `scripts/gpu-run` = flock GPU lock with telemetry — always take it.
- Server golden test: `scripts/chat_template_reference.py` -> `src/server/testdata/chat_template_cases.json`, `cargo test --lib server::`.

## 6. Docs and pitfalls
Read `README.md`, `src/inkling/TODO.md` ("Open work" :8, "cuTile 0.5 performance pitfalls" :1203, "How to measure" :1848, numerics :3408), `src/inkling/NUMERICS.md`, `kernel_analysis.md` (41 oxide kernels).
- JIT variants: one per power-of-two divisibility class of each i32 scalar arg; pass lengths as f32 (`hint_free`, engine.rs:621). New prefill lengths pay JIT; server warmup ~90 s or prewarm manifest.
- PDL: dependent loads after `gdc_wait_tko` (`set_token` at kernel top; `pdl!` macro engine.rs:528).
- Fresh `ExecutionContext` per chunk (engine.rs:5165) or launches slow over time.
- Block-scaled MMA: token tiles 16/32 are 2-3x slower than 64; f32 mma slow (split f16 hi+lo); MXFP8 BK=128 spills; `occupancy(2)` on FP4 hung JIT; MoE GEMV tile shape swings 5x.
- Accuracy: Q8_0 q/k/v/o = almost all KL (1.4e-3); f16-acc prefill GEMMs rejected (+5-15% KL); int8 activations rejected.
- Tests: reference prompt near-tie at step 4; spec decoding not reproducible without `--deterministic`; re-measure `FIXED_MS` in draft_policy.rs after kernel changes; model tests `--test-threads 1`.
- Memory: fp32 transformers ref OOMs past ~20K tokens (use systemd-run MemoryMax); 32 GB card is the constraint.
- cuda-oxide needs cargo-oxide at pinned commit or silently falls back to cuTile.

## 7. Server
- `server_main.rs`: `ChatTemplate::from_model_dir`, `tokenizer.json`, `SpecialTokens::from_tokenizer` (:129-134), `worker::spawn` (one engine thread, serial jobs), axum `router` (`http.rs:45`: `/v1/chat/completions` SSE, `/v1/models`, `/health`).
- Generic: `template.rs` (minijinja, transformers extensions), `api.rs::template_context` (:75), `http.rs` (SSE, usage, 400 on context overflow).
- Inkling-tied: `parse.rs` (Inkling special-token segments; `SpecialTokens` :39-75) — Qwen `<think>`/`<tool_call>` needs a new parser; `encoder.rs` parallel encode assumes Inkling pre-tokenizer (checked, can fall back); `worker.rs` calls `load_with_kv`, `resume_point`, `set_prefix_mark`, `generate_ids_streaming`, `eager_backup`, `reset`; `reasoning_effort` in template ctx; `http.rs:4` uses `inkling::engine::SamplingParams`.
- Engine interface a Qwen4 server needs: `encode`, `generate_ids_streaming(ids, max, on_token)`, `reset`, `cached_tokens`/`resume_point`, `set_sampling`, stop tokens.

## Gaps for Qwen4-35B-A3B (pending RESEARCH.md confirmation of the architecture)
- MoE: softmax top-k routing, shared experts, configurable expert count/top-k.
- Linear attention: gated DeltaNet recurrent + chunked scan with conv1d state (reuse Inkling short-conv snapshot/rollback ideas).
- Attention: partial rotary / M-RoPE, head_dim != 128 (e.g. 256).
- Config/loader without hard-coded constants; load-time quantization of bf16 experts (only Q8_0 at load exists today).
- Server: Qwen output parser; engine trait or generalized worker.
