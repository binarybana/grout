# Qwen4-35B-A3B: status

Plan: `PLAN.md` (§3 phases/gates, §4 interfaces, "Interface changes" at the end). Architecture: `RESEARCH.md`.

## Workstreams

| ws | area | files | status | notes |
|---|---|---|---|---|
| A | GDN | `gdn.rs`, `tests/qwen4_gdn.rs` | stub | |
| B | QSA | `qsa.rs`, `tests/qwen4_qsa.rs` | stub | |
| C | MoE | `moe.rs`, `tests/qwen4_moe.rs` | stub | |
| D | HC + PLE + final mixer | `hc.rs`, `ple.rs`, `tests/qwen4_hc_ple.rs` | stub | |
| E | config / loader / engram / dense | `config.rs`, `weights.rs` (bodies), `engram.rs`, `dense.rs`, `tests/qwen4_engram.rs` | config, dense done (G1); rest in progress | `tests/qwen4_dense.rs` |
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
- **E, 2026-12-05: `dense::linear_q8` / `linear_f16` done** (`tests/qwen4_dense.rs`, G1 vs host f64, Qwen4 shapes,
  T ∈ {1,5,16,17,2048}, x rows ≥ t NaN-filled). linear_q8 rel-L2: t=1 (`gemv_q8`) ~1e-7; t>1 (`gemm_q8_rows` and
  dequant→cuBLAS) ~2.2e-4, from the f16 rounding of `q*s` (Inkling's design; same on both t>1 paths). linear_f16
  (cuBLAS f32-acc at every t; no f16 GEMV kernel exists) ≤ 3e-6. Dequant scratch: one `DEQUANT_ELEMS` f16 buffer per
  (device, stream), allocated on first t>16 call, never freed. `out` must be `[>= t, rows]` with row stride = rows.
