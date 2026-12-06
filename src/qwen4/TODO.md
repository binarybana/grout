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
- **A (GDN), 2026-12-05.** `gdn_core` = `gdn_prep` (grid T×65: conv+silu+l2norm per 128-channel head, last column
  CTA does beta/g; conv-state advance in the same kernel) → `gdn_scan<BV=32>` (grid 32 v-heads × 4 slices, S slice
  `[128,32]` f32 in registers, sequential loop over t, one state read + write per call) → `gdn_out` (grid T×32,
  `w·rms(o)·σ(z)` → f16). Kernel module `qwen4_gdn_kernels` (register in `jit_prewarm::modules()`). Head mapping
  v-head j ↔ qk head j/2 confirmed in transformers (`repeat_interleave`). G1 vs host f64: o16 rel-L2 ~2.1e-4, S
  ≤ 3e-7, conv history exact, chunk splits bit-identical; G2 (host Q8_0 projections, real L0/L2 weights,
  `ops_wt1538_emu` `attn.y_m16`): rel-L2 1.7e-4, cos 1.0000000, incl. a 64-step T=1 decode tail. Timing (core
  only, wall incl. sync): T=1 0.017 ms, T=2048 2.8 ms/layer (~85 ms/chunk for 30 layers; BV 16: 4.1, 64: 3.1;
  prefetching the next step's q/k/v in the loop was slower, 3.3). Pitfalls: a grid axis larger than a tensor's
  tile count trips the launch check (`pid.1 + c0` with runtime c0 = 0 avoids it); partition loads one row past a
  tensor's end fault (no padding on dim 0). G2 should switch to `gdn_block` once `linear_q8`/`load_layer` land.
