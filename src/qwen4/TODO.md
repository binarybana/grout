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

### MoE (C, 2026-12-05)
- Routing confirmed against transformers `Qwen4MoeTextTopKRouter`/`SparseMoeBlock`: fp32 softmax over 256, top-8,
  renorm (`norm_topk_prob` default true; absent from config.json), no scale/bias; shared = `σ(gate·m) · MLP(m)`, added
  after the routed sum. `route_top8` picks by logit (same order as probs), exact ties to the lower id, weights =
  softmax over the 8 chosen logits (equal to renormalized probs; no 256-wide exp).
- GEMV path (exact decode, f16 SwiGLU act): rel-L2 ~2e-4 vs host f64. Grouped two-term-FP4 path: ~1.5e-2 vs GEMV/host,
  ≤1.1e-4 vs a host that emulates its rounding (so the 1.5e-2 is pure activation rounding: ~1% per FP4-rounded expert
  input, twice). Default switch at t >= 32 (`GROUT_QWEN4_MOE_GROUPED_MIN`); watch G4a prefill-vs-decode KL.
- cuTile: a `store_ptr_tko` scatter of a [64,128] f32 tile per CTA made `moe_down_fp4` 18x slower (3.4 ms/layer at
  T=2048). Padded-order bf16 store + scalar-indexed row loads in `moe_combine_padded` instead (0.17 ms).
- Timings (one layer, MoE kernels only, router/shared projections excluded): T=1 GEMV 25 us; T=16 GEMV 221 /
  grouped 209 us; T=2048 grouped 0.79 ms (up_fp4 ~385 TFLOP/s), GEMV 24 ms. GEMV tiles: Inkling's 64x256 / 128x64 are
  optimal (64x128 up is 4x slower). Scratch at t_max 2048: ~292 MB (expert outputs 134 MB, FP4 planes 95 MB).
