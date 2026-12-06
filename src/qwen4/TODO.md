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

### D: HC + PLE + final mixer (2026-12-05, `grout-q4-hc`)
- Formulas checked against transformers `Qwen4MoeTextGatedResidual` / `Qwen4MoeTextPLELayer`: inj from the *normed*
  X, add-back on the un-normed X; final mixer = `use_combine=False`; PLE `sign(0) = 0` (σ(0) = 0.5), conv taps summed
  oldest first. FP8 table value = e4m3 × f32 `weight_scale` (5.127e-3): `fp8 × scale == ple.emb` bit for bit on the
  reference's `ple.rows` (shard `r / 1250028`, row `r % 1250028`). `ple_dequant` keeps raw e4m3 in f16 (exact) and the
  scale is applied to the f32 projection outputs.
- G1 (`tests/qwen4_hc_ple.rs`): m rel-L2 ≤ 3.3e-4, inj ≤ 6.4e-5, hc_inject update 1.5e-7, PLE update 1.8e-7; PLE
  chunk splits (1+7+11+21, 40×1, 9+9+22, 8+2+30) bit-identical in x_out and history; HC rows independent (t rows ==
  t one-row calls via `rows_view`). G2 (ignored, real weights + `ops_wt1538_emu`): L0 attn.m 2.5e-4 / mlp.m 3.4e-4
  (cos ≥ 0.99999994), inj ≤ 7e-5, X_out through hc_inject exact, final.m 2.5e-4, L1 ple.out 2.3e-7 (512 tokens).
- Cost: T=1 hc_pre glue 8.6 µs + gemv_q8 projections ≈ 21.6 µs, hc_inject 3.3 µs, all host-launch bound (~3 µs per
  cuTile launch) → ~2 ms/token for 81 mixers before graphs. T=2048: glue 133 µs, inject 83 µs (~1.6 TB/s);
  `ple_post` 17 µs (T=1) / 0.75 ms (T=2048).
- P4: fuse hc_inject with the next mixer's hc_norm (−81 launches/token), act/mix into the down/up GEMV epilogues.
