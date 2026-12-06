# Qwen4-35B-A3B: status

Plan: `PLAN.md` (§3 phases/gates, §4 interfaces, "Interface changes" at the end). Architecture: `RESEARCH.md`.

## Workstreams

| ws | area | files | status | notes |
|---|---|---|---|---|
| A | GDN | `gdn.rs`, `tests/qwen4_gdn.rs` | stub | |
| B | QSA | `qsa.rs`, `tests/qwen4_qsa.rs` | stub | |
| C | MoE | `moe.rs`, `tests/qwen4_moe.rs` | stub | |
| D | HC + PLE + final mixer | `hc.rs`, `ple.rs`, `tests/qwen4_hc_ple.rs` | stub | |
| E | config / loader / engram / dense | `config.rs`, `weights.rs` (bodies), `engram.rs`, `dense.rs`, `tests/qwen4_engram.rs` | config done; rest stub | |
| F | Python reference | `scripts/qwen4_*reference.py` | not started | |
| G | server (wave 2) | `src/server/qwen_*.rs` | not started | |
| lead | engine, integration | `mod.rs`, `engine.rs`, `weights.rs` structs | skeleton done | `embed_rows` stub; jit_prewarm module list |

## Gates

| gate | what | status |
|---|---|---|
| G0 | inventory matches RESEARCH §4; skeleton builds; engram probe recorded | skeleton builds (`cargo build --release`, `cargo test --no-run`); inventory, probe pending |
| G1 | per-workstream synthetic tests vs host reference | – |
| G2 | real layer weights + F's op dumps, layers 0, 1, 2, 3, 39 | – |
| G3 | layerwise hidden states, 1.5K / 4K prompts | – |
| G4a | KL vs emulated ref, 4K wikitext + code | – |
| G4b | KL at 16K (sparse regime), top-k agreement | – |
| G5 | KL vs BF16 (report only) | – |
| G6 | pi end-to-end | – |

## Integration notes (lead)
- Register each Qwen4 `#[cutile::module]` (distinct names) in `jit_prewarm::modules()` when merging.
- `Qwen4Engine::generate_ids_streaming` always resets; append-only resume is Phase 3.

## Findings

### B: QSA (2026-12-05, change `wzqrpllm`)
- `qsa_core` (prep + pool → scores + top-k → attend) passes G1 (`tests/qwen4_qsa.rs`, 9 tests): f16 outputs vs host f64
  rel-L2 4-6e-4; ≤ 2051 tokens == causal (forced top-k picks every group); top-k at 16K groups == host sort of the GPU
  scores (ties, all-zero rows); chunked / T=1 decode caches bit-identical to one-shot, same `sel`; §12.3 closing query
  skips its own zero-score group. `qsa_block` calls E's `linear_q8` / `linear_f16`; G2 test written, `#[ignore]`d.
- Semantics (transformers `modeling_qwen4_moe.py`): RoPE = NeoX `rotate_half` on dims 0..64 (pairs i, i+32) for q, k,
  indexer q and pooled keys (`mrope_interleaved` is the T/H/W frequency interleave, plain for text); pooled key =
  k_layernorm(f32 mean of 4 raw ik) roped at the group's first position; `sel` = ascending group ids, tail not in sel.
- Ties: `torch.topk` order is unspecified; grout picks the lowest ids. Scores are Σ relu ≥ 0 and exact 0 is common, so
  rows just past 512 groups often have τ = 0 and an arbitrary set of zero-score groups in the reference: G4b's
  "near tie" exemption must include exact ties at 0.
- `config::rope_inv_freq` (f64 then cast) differs by 1 ulp from torch's float32 `1/1e7**(arange(0,64,2)/64)` in 16 of
  32 entries (angle error up to 2e-3 rad at 64K). numpy f32 `power` matches torch; E: compute in f32 or hard-code.
- Timings (`qsa_timings`, kernels only, 5090): prefill 2048 rows @0 0.80 ms (dense path), @30K 2.1 ms (scores+top-k
  0.54, attend 1.48); decode T=1 @4K 0.05 ms, @32K 0.07 ms (≈ 6 launches; top-k chunk 2048 was 3x faster than 256).
- Lead: register `qsa::qwen4_qsa_kernels` in `jit_prewarm::modules()`.
