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
