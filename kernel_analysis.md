# grout kernel analysis

## 1. cuda-oxide kernels

There are **41 cuda-oxide `#[kernel]`s** in this repository, all in the separate `oxide-kernels/` crate (compiled to PTX by `build.rs` via `cargo oxide build --arch sm_120`, embedded in the `grout` binary). The `simt/grout_simtlib/` prototype is a separate cuda-oxide project, but it exports `#[tile_export]` device functions (3 of them) for cuTile — not standalone kernels — so they are not counted.

### `oxide-kernels/src/main.rs` — 7 decode-glue / router kernels

Loaded by `grout::inkling::simt`, launched on the engine's stream between cuTile kernels with PDL.

- `route_topk_warp` — whole-kernel top-8 expert routing per token (one warp per token): sigmoid scores, order-preserving keys, 8-round warp redux max, renormalized weights.
- `mix_norm_k` — depth attention (`depth_mix`) + weighted RMS norm (Basalt's `mix_norm`) for one row and query; one CTA per row, 3 channels per thread.
- `post_attn_k` — post-attention short conv (+ residual), boundary block copy, and the MLP-input depth attention + norm (Basalt's `post_attn`).
- `moe_finish_k` — MoE combine + post-MLP short conv + residual (Basalt's `moe_finish`).
- `prepare_k` — attention preparation (Basalt's `prepare`): keys/values (short conv, static or dynamic, L2 clip / RMS norm, f16 or int8 cache + conv state), three query heads (`q_post`), and relative-bias rows (`rel_table`).
- `msg_gate_k` — loop message gate (`Inkling2LoopMessageGate`) + input norm (down/up/blend controllers) in one launch, with two grid barriers over 64 CTAs per row.
- `router_k` — router GEMV (`logits = router . x`, f16 weights/input, f32 sums) + `route_topk` in one launch; last CTA per row ranks the 128 logits.

### `oxide-kernels/src/gemv.rs` — 12 decode GEMV kernels

- `gemv_q8_l16`, `gemv_q8_l32`, `gemv_q8_l8`, `gemv_q8_l16_nb4`, plus the `q8_variant!`-generated `gemv_q8_l16_nb2`, `gemv_q8_l16_nb6`, `gemv_q8_l32_nb3`, `gemv_q8_l8_nb4` — Q8_0 int8-weight GEMVs with different lane-per-row (LPR) and batch-size (NB) layouts for the dense Q8_0 projections.
- `moe_up_nvfp4_simt`, `moe_down_nvfp4_simt`, `moe_up_mxfp8_simt`, `moe_down_mxfp8_simt` — expert gate_up (+ softcapped SwiGLU) and down GEMVs in NVFP4 / MXFP8 formats for the MoE layers.

### `oxide-kernels/src/verify.rs` — 22 verify (multi-row) kernels

For speculative decoding (each weight read once per block of rows).

- 10 `gemm_q8_rows_*` (via `q8_rows_variant!`): Q8_0 dense projection for 4/8/16-row verify blocks, in LPR/NB variants (`l16_nb4_r4/r8/r16`, `l16_nb2_r8/r16`, `l32_nb3_r4/r8/r16`, `l8_nb4_r8/r16`).
- 8 `gemm_q8_mma_*` (via `q8_mma_variant!`): tensor-core (`mma.sync.m16n8k16`) Q8_0 multi-row GEMM, warps-per-CTA (W) × activation-tiles (NT) variants (`w1/2/4/8_n1` and `w1/2/4/8_n2`) for 2–16 rows.
- 4 `moe_*_dedup_simt` (`up`/`down` × `nvfp4`/`mxfp8`): expert-deduplicated MoE GEMVs for verify — an expert's first-assignment CTA reads each weight row once for all verify tokens routed to it, keeping the decode GEMV arithmetic bit-identical.

Total: 7 + 12 + 22 = **41**.

## 2. cuTile-rs kernels

### Counts

**`#[cutile::entry]` kernels: 108 in `src/`** (plus 5 benchmark-only).

- `src/kernels.rs` — **41** (Qwen3/Qwen-path tile kernels): `gemm_persistent_f16`, `group_gemm_f16_nt_desc`, `add_vec_f16`, `add_2d_f16`, `silu_mul_vec_f16`, `silu_mul_2d_f16`, `rms_norm_mapped_f16`, `argmax_blocks_f16`, `lm_head_argmax_blocks_f16`, `argmax_reduce_blocks_to_u32`, `gather_row_f16`, `rope_f16`, `rope_seq_f16`, `rope_seq_dynpos_f16`, `embedding_f16`, `embedding_batch_f16`, `kv_cache_update_f16`, `kv_cache_update_seq_mapped_f16`, `kv_cache_update_seq_dynpos_mapped_f16`, `flash_attn_causal_seq_mapped_f16`, `fmha_prefill_causal_mapped`, `fmha_prefill_gqa_mapped`, `fmha_prefill_gqa_lpt_checked`, `fmha_prefill_gqa_lpt_raw_resurrected`, `fmha_prefill_gqa_lpt_unchecked_twin`, `fmha_prefill_gqa_lpt_split`, `prefill_splitk_reduce_merge`, `flash_attn_causal_seq_dynpos_mapped_f16`, `fmha_causal_mapped`, `fmha_decode_gqa_split_mapped`, `splitk_reduce_merge_mapped`, `add_rms_norm_mapped_f16`, `add_rms_norm_decode_bounded_f16`, `add_rms_norm_rows_bounded_spec_f16`, `qk_norm_mapped_f16`, `qk_rope_dynpos_mapped_f16`, `q_norm_rope_prefill_wide_f16`, `q_norm_rope_prefill_f16`, `k_norm_rope_v_prefill_wide_f16`, `k_norm_rope_v_prefill_f16`, `qk_norm_rope_kv_decode_f16`
- `src/inkling/kernels.rs` — **47** (Inkling-2-Mini looped transformer): `embed_norm`, `depth_attn_rows`, `depth_attn_ns`, `rms_norm_f16out`, `msg_gate_prep`, `msg_gate_apply`, `msg_gate_down_rows`, `msg_gate_apply_rows`, `msg_gate_apply_rows_n`, `q_post`, `q_post_tb`, `rel_table`, `kv_conv_cache`, `kv_conv_cache_tb`, `hidden_conv`, `attention_split_grouped`, `attention_merge_grouped`, `attention_prefill`, `attention_prefill_far`, `kv_dequant`, `route_topk`, `moe_up_nvfp4`, `moe_up_mxfp8`, `moe_down_nvfp4`, `moe_up_nvfp4_dedup`, `moe_down_nvfp4_dedup`, `moe_dedup_pos`, `moe_down_mxfp8`, `q8_dequant`, `moe_count`, `moe_plan`, `moe_pack_fp4`, `moe_pack_mx8`, `moe_quant_fp4_rb`, `moe_quant_fp4`, `moe_quant_mx8`, `moe_up_fp4`, `moe_down_fp4`, `moe_up_mx8`, `moe_down_mx8`, `moe_combine`, `gemv_q8`, `gemm_q8_rows`, `logits_select`, `select_reduce`, `load_bf16_to_f16`, `load_bf16_to_q8`
- `src/inkling/dspark_kernels.rs` — **15** (DSpark draft): `rms_norm_f32out`, `conv_history`, `conv_commit`, `sample_partial`, `argmax_final`, `mix_rmsnorm`, `head_norm_rope`, `draft_attn_split`, `draft_attn_merge`, `add_rms_norm`, `silu_mul`, `fill_mask`, `markov_step`, `markov_logits_argmax`, `f32_to_f16_amax`
- `src/flash_decode.rs` — **1**: `attention_decode_kernel_grouped`
- `src/inkling/simt.rs` — **4**: `simt_probe`, `simt_probe_pdl`, `route_topk_simt`, `route_topk_simt_w1` (cuTile kernels embedding the `simt/` tile-library `#[tile_export]` device functions via `#[cutile::foreign]`)
- Benchmarks (not in the engine): `benchmarks/src/bin/simt_topk_microbench.rs` — **1** (`route_topk_rank`); `benchmarks/src/bin/inkling_dense_bench.rs` — **4** (`gemm_w8a16`, `gemm_f16_tile`, `gemm_f16_hacc`, `gemm_f16_hacc_qkv`)

### Comparison with the cuda-oxide kernels

The two families overlap heavily on the Inkling decode path — the cuda-oxide kernels are whole-SIMT replacements for whole-row regions that the cuTile kernels implement tile-wise.

| cuda-oxide kernel | cuTile equivalent(s) |
|---|---|
| `route_topk_warp` (also embedded in `router_k`) | `route_topk` (`src/inkling/kernels.rs`) |
| `router_k` | router GEMV (`gemv_q8`-style) + `route_topk` |
| `mix_norm_k` | `depth_attn_rows`/`depth_attn_ns` + `rms_norm_f16out` |
| `post_attn_k` | `hidden_conv` + `depth_attn_*` + norm |
| `moe_finish_k` | `moe_combine` + conv |
| `prepare_k` | `q_post`/`q_post_tb` + `rel_table` + `kv_conv_cache`(+`hidden_conv`) |
| `msg_gate_k` | `msg_gate_prep`/`msg_gate_apply`/`msg_gate_down_rows`/`msg_gate_apply_rows(_n)` |
| `gemv_q8_*` (7) | `gemv_q8` |
| `gemm_q8_rows_*` (10), `gemm_q8_mma_*` (8) | `gemm_q8_rows` |
| `moe_*_simt` (4) | `moe_up_nvfp4/mxfp8`, `moe_down_nvfp4/mxfp8` |
| `moe_*_dedup_simt` (4) | `moe_up/down_nvfp4_dedup`, `moe_up/down_mxfp8_dedup` |

### Key differences

- **Decomposition**: cuTile kernels are partition/tile-based JIT kernels (checked accesses, per-chunk loops, explicit `partition_full_mut` views, occupancy hints). The oxide kernels are whole `#[kernel]`s holding a whole row in registers (768 threads x 3 channels), launched once per row/query.
- **Dispatch**: oxide PTX kernels are loaded via `load_module_from_ptx` and launched with `AsyncKernelLaunchBuilder` on the engine stream between cuTile kernels with PDL (`griddepcontrol` wait/trigger); the cuTile kernels are JIT-compiled by cutile with the same PDL discipline.
- **Coverage**: cuTile covers the entire model path (Qwen3, Inkling, DSpark draft, flash decode) plus benchmarks; oxide-kernels only cover the Inkling decode glue and the GEMV/verify kernels — the `oxide-kernels` Cargo feature in `Cargo.toml` is exactly what selects them (without it the engine runs its cuTile kernels).
- **Hybrid**: `simt/grout_simtlib/` is a third family — `#[tile_export]` device functions (`relu128`, `warp_sum128`, `topk8_128`) called from the `simt.rs` cuTile kernels via `#[cutile::foreign]` — 3 exports, not standalone kernels.

In short: ~41 whole-SIMT cuda-oxide kernels (all Inkling-specific) vs ~108 cuTile kernels across the engine (plus 5 benchmark-only), with the oxide set being a drop-in, register-resident subset of `inkling/kernels.rs`'s decode-glue kernels.
