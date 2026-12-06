# Qwen4-35B-A3B: status

Plan: `PLAN.md` (§3 phases/gates, §4 interfaces, "Interface changes" at the end); next phases: `PLAN_NEXT.md`
(approved 2026-12-05). Architecture: `RESEARCH.md`. Numerics / gate rationale: `NUMERICS.md`.

## Milestone closed (2026-12-05, change `tlktosll`)

Functional milestone (PLAN Phases 0-3) done: merge of the components (`lupvlxpn`), numerics (`swqnwkqu`) and the
server (`lvukpmtm`). User decisions at CHECKPOINT A: gates re-based on the intrinsic routing floor (G3'/G4a'/G4b',
PLAN §3); keep f16 `m`; MoE prefill default stays grouped W4A4, FP8-activation × FP4-weight grouped variant planned
(PLAN_NEXT §P.2); PLAN_NEXT approved.
- **Measured (RTX 5090, eager, no graphs/MTP):** weights 20.17 GiB, loaded in 5.5-7.2 s; CLI decode 100-166 t/s
  (156 t/s on the closing smoke), CLI prompt 1.1-2.4K t/s on short prompts; server prefill 5.9-8.0K t/s on
  1.5-8K-token suffixes, decode 75-140 t/s at ≤ 2K context and 86-115 t/s at 18-49K; 32K context = 1.87 GiB of
  buffers; `--max-seq-len 131072` fits (3.86 GiB buffers, 1.18 GiB free after warmup with the desktop's ~5.4 GiB);
  server listening 11-16 s after start with a warm JIT cache.
- **Closing test run (`tlktosll`):** `cargo test --lib` 68 pass (server:: incl. Inkling golden template + Qwen4 chat/
  parse goldens, qwen4::, inkling::); `tests/qwen4_{gdn,qsa,moe,hc_ple,dense,engram,load}.rs` and
  `tests/inkling_kernels.rs` pass; ignored G2 tests (GDN L0/L2, QSA L3, MoE L0, HC L0/final/PLE L1), `full_load`,
  `qwen4_engine.rs` `g2_halves_layers_0_4` and `g3_layerwise` pass with the real model + reference. Smoke: CLI greedy
  coherent; one grout-server request each for Qwen4 (151 t/s) and Inkling (MTP 2.62 tok/fwd, 388 t/s).
- **Known issues carried forward:**
  1. No prefix snapshots: any history edit (pi compaction, a different system prompt, preserve_thinking=false) re-
     prefills the whole prompt (~7K t/s); PLAN_NEXT §F.2. A stop-string reply also re-prefills the next turn.
  2. QSA top-k selection is not forced in the numerics probe (`Probe::router` forces MoE only), so forced-routing
     gates are exact only at ≤ 2K (dense QSA); G4b' forced KL waits for it.
  3. `src/server/testdata/qwen4_chat_cases.json` is duplicated with the reference workspace (`grout-q4-ref`,
     `xsrknmsk`, identical today): re-sync / dedupe when that change merges.
  4. Grouped W4A4 MoE prefill is ~2.2× the reference's f16-`m` floor free-running (1.22e-2 at 4K, just over the 1.1e-2
     gate; GEMV 1.2-1.3×). Accepted for now; fix = FP8-activation grouped variant (PLAN_NEXT §P.2).
  5. Server: `tool_choice` other than "none" not enforced; text only; G4a code ref and G4b' 16K not run yet.

## Workstreams

| ws | area | files | status | notes |
|---|---|---|---|---|
| A | GDN | `gdn.rs`, `tests/qwen4_gdn.rs` | done (G1, G2) | module `qwen4_gdn_kernels` |
| B | QSA | `qsa.rs`, `tests/qwen4_qsa.rs` | done (G1, G2 L3) | module `qwen4_qsa_kernels` |
| C | MoE | `moe.rs`, `moe_kernels.rs`, `tests/qwen4_moe.rs` | done (G1, G2 L0) | module `qwen4_moe_kernels` |
| D | HC + PLE + final mixer | `hc.rs`, `ple.rs`, `tests/qwen4_hc_ple.rs` | done (G1, G2) | modules `qwen4_hc_kernels`, `qwen4_ple_kernels` |
| E | config / loader / engram / dense | `config.rs`, `weights.rs` (bodies), `engram.rs`, `dense.rs`, `tests/qwen4_engram.rs` | done: config, dense (G1), engram, loader | `tests/qwen4_{dense,engram,load}.rs`, `examples/qwen4_inspect.rs` |
| F | Python reference | `scripts/qwen4_*reference.py` | running (`grout-q4-ref`) | op dumps, x_*_emu, 4K KL refs (emu, bf16) |
| G | server (wave 2) | `src/server/qwen_{chat,parse,worker,http}.rs`, `run_qwen4.sh` | done, merged (goldens, G6 with pi) | Findings: G |
| N | numerics | `examples/qwen4_numerics.rs`, `scripts/qwen4_sensitivity.py`, `NUMERICS.md` | done, merged | floor is intrinsic |
| lead | engine, integration | `mod.rs`, `engine.rs`, `weights.rs` structs | milestone closed | `tests/qwen4_engine.rs`, `examples/qwen4_kld.rs` |

## Gates

Re-based at CHECKPOINT A (PLAN §3). "Forced" = MoE routing forced to the reference's (`qwen4_numerics --force-a ref`,
2K wikitext, dense QSA). GEMV = MoE GEMV everywhere; grouped = default grouped W4A4 prefill.

| gate | what | status |
|---|---|---|
| G0 | inventory matches RESEARCH §4; skeleton builds; engram probe recorded | **pass**: inventory matches (E), probe p50 83-137 µs < 300 (E) |
| G1 | per-workstream synthetic tests vs host reference | **pass** (A-E) |
| G2 | real layer weights + F's op dumps, layers 0, 1, 2, 3, 39 | **pass**: GDN L0/L2 2.4-2.7e-4, HC L0 ≤ 3.4e-4, PLE L1 1.3e-6, final.m 2.5e-4, QSA L3 4.4e-4 (sel 99.993%), MoE L0 GEMV 1.4e-4 / grouped 3.2e-3 |
| G3' | X median vs ref, forced: ≤ 2e-3 every layer (GEMV), ≤ 2e-2 (grouped); half gain ≤ 1.5 | **pass**: GEMV L39 7.9e-4 (forced per-half gains 1.04 attn / 1.08 MoE, measured B vs A); grouped L39 1.1e-2 |
| G3 free | layerwise X free-running, 1.5K/4K, chunk 2048/512 + decode (report; ≤ 2× grout floor) | **pass**: L39 median 7.2e-2 vs ref, grout-vs-grout floor 8.9e-2, bound 1.8e-1 (`g3_layerwise`) |
| G4a' | KL(ref ‖ grout), forced: ≤ 1e-5 GEMV / ≤ 5e-4 grouped; top-1 ≥ 99.9% / 99% | **pass**: GEMV 1.7e-6 (99.95%), grouped 2.6e-4 (99.3%) |
| G4a' chunk / p-v-d | KL(A ‖ B), B forced to A: ≤ 1e-5 GEMV / ≤ 1e-3 grouped | chunking **pass**: GEMV 1.2e-6, grouped 4.6e-4; prefill vs decode under forcing not measured yet |
| G4a free | `qwen4_kld` 4K: KL ≤ 2× ref m16 floor (≤ 1.1e-2 at 4K, ≤ 1.05e-2 at 2K), top-1 ≥ 96.5%; c2048‖c512 alongside | GEMV **pass** 7.3e-3 (4K), 6.5e-3 / 97.3% (2K); grouped default **over** 1.22e-2 (4K), 1.23e-2 / 96.9% (2K) = 2.2× floor, accepted (FP8 variant planned); floor c2048‖c512 7.9e-3 / 96.7% (4K); code ref pending |
| G4b' | 16K: free KL ≤ 2× ref m16 floor at 16K, top-1 ≥ 96.5%; forced KL once QSA selection is forced; selection agreement ≥ 99.5% | not run (16K refs + 16K m16 floor needed; QSA forcing missing) |
| G5 | KL vs BF16 (report only) | 4K wikitext 5.1e-2, top-1 90.4% (grouped prefill) |
| G6 | pi end-to-end | **pass**: thinking off/high bug-fix tasks (4-5 tool calls), 24K and 49K-token read/summarize sessions (Findings: G) |

## Integration notes (lead)
- Every Qwen4 `#[cutile::module]` is in `jit_prewarm::modules()` (gdn, hc, ple, qsa, moe, engine); add new ones.
- Nice-to-have, not done: gather chunk N+1's engram rows on a rayon thread while the GPU runs chunk N.
- `Qwen4Engine::generate_ids_streaming` always resets; the server's worker does append-only resume itself (`feed` the
  suffix, `next_token`, new `clear_generated()`), see Findings: G.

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
- **E, 2026-12-05: `dense::linear_q8` / `linear_f16` done** (`tests/qwen4_dense.rs`, G1 vs host f64, Qwen4 shapes,
  T ∈ {1,5,16,17,2048}, x rows ≥ t NaN-filled). linear_q8 rel-L2: t=1 (`gemv_q8`) ~1e-7; t>1 (`gemm_q8_rows` and
  dequant→cuBLAS) ~2.2e-4, from the f16 rounding of `q*s` (Inkling's design; same on both t>1 paths). linear_f16
  (cuBLAS f32-acc at every t; no f16 GEMV kernel exists) ≤ 3e-6. Dequant scratch: one `DEQUANT_ELEMS` f16 buffer per
  (device, stream), allocated on first t>16 call, never freed. `out` must be `[>= t, rows]` with row stride = rows.
- **E, 2026-12-05: inventory (`examples/qwen4_inspect.rs`, RadixArk NVFP4).** 124,267 tensors: the 123,903 text tensors
  of RESEARCH §4 all present with the expected shapes and dtypes (every non-expert tensor BF16, incl. `A_log`,
  `dt_bias`, norms; experts U8/F8_E4M3/F32 scalars; table F8_E4M3 `[1250028,128]` × 128; `weight_scale` F32 `[1]` =
  0.005126953); nothing missing or extra; 31 `mtp.*` (BF16 fused experts) and 333 `model.visual.*` skipped. Engram
  i64 constants == RESEARCH; hashed rows 0..160,003,086 of 160,003,584; max multiplier × vocab = 5.886e18 < 2^63.
  - **gate/up `weight_scale_2` are equal for all 10,240 experts** (also `input_scale`); `g13 [E,2]` holds two equal
    columns. weight_scale_2 range [4.5e-5, 1.0e-3].
  - **bf16 → f16 is not bit-lossless but harmless:** router 5,151 / 21.0M values lossy, shared gate 43 / 82K, indexer
    3,821 / 13.1M, PLE key 5,082 / 16.8M, value 2,042 / 4.2M, embed 210,734 / 509M. All lossy values are below the f16
    normal range (|v| < 6.1e-5, f16 subnormal precision; a few flushed to 0); max abs error 3.0e-8 everywhere; no
    overflow (max |v| 3.3 router, 1.2 indexer, 13.0 over all bf16 text tensors). `--all-dense` checks the rest.
- **E, 2026-12-05: engram latency probe** (`qwen4_inspect --engram-probe 10000`; model-00005, 20 table shards; file
  evicted with posix_fadvise(DONTNEED) first; load average ~18 from other agents' builds). Two runs:
  | path | cold p50 | cold p90 | cold p99 | pages read per row | warm p50 |
  |---|---:|---:|---:|---:|---:|
  | pread | 83-84 µs | 125-128 | 486-702 | 1.1 | 0.6 µs |
  | mmap, default readahead | 94-132 µs | 137-183 | 2,400-2,640 | 11.7-12.2 | 0.2 µs |
  | mmap + MADV_RANDOM | 99-137 µs | 147-179 | 542-628 | 1.0 | 0.2 µs |
  Parallel cold gather of a 2048-token prefill chunk (32,768 rows, MADV_RANDOM mmap): 8 threads 403-415 ms, 32
  threads 137-143 ms (~235K rows/s); warm 1-3 ms. The shard files are not btrfs-compressed (filefrag: 0-2 encoded
  extents per file), so the zstd risk is retired. **Cold p50 < 300 µs: read in place, no extraction.** EngramStore
  maps with MADV_RANDOM (default mmap read-around reads ~12 pages per row and has a 2.5 ms p99).
- **E, 2026-12-05: `EngramStore` done** (`tests/qwen4_engram.rs`, host only): row ids == golden ids from transformers'
  own `Qwen4MoeTextNGramEmbedding` (identity table; `testdata/engram_rows.json`), == a literal port of
  `_shift_right_ignore_eos` on 200 random EOS-heavy sequences incl. chunk splits via `hist`, == F's `L1.ple.rows` for
  both op dumps (1538 / 3072 tokens); gathered bytes == independently parsed shard slices; dequantized gather == F's
  `L1.ple.emb` exactly. EOS rule as implemented: `s1 = tok[t-1]`, `s2 = EOS if tok[t-1] == EOS else tok[t-2]` (the
  token itself may be EOS). `gather` parallelizes over all 16 rows of every token (rayon).
- **E, 2026-12-05: loader done** (`weights::{load, load_layer, load_head}`, `tests/qwen4_load.rs`). Every device tensor of
  layers 0-3 (GDN, PLE, GDN, QSA) and of the head is bit-identical to a host conversion of the safetensors bytes
  (`quantize_q8_0`, `f16::from_f32`, +1 folds, lag-major convs, fused rows incl. zero pad rows, interleaved shared
  gate/up, NVFP4 expert assembly with interleaved w13/s13 rows, g13/g2). Full load (`--ignored full_load`): **7.2 s,
  20.17 GiB of weights** (experts 16.88, dense Q8_0 1.74, lm_head 0.50, embed 0.95, f16 0.10, f32 0.006); VRAM
  used 21.23 GiB in that run, of which ~1 GiB was the freed upload scratch kept by the stream-ordered pool: the loader
  now trims the pool (`cuMemPoolTrimTo`), verified on `load_head` (1.475 GiB used for 1.46 GiB of weights). Host peak
  RSS 0.7 GB. Stream: 22.07 GiB in 591 jobs (35 expert file runs read whole into the upload scratch, ≤ 512 MiB each,
  then scattered by device copies; 2D copies interleave gate/up rows). Per layer `load_layer` ≈ 0.4-0.7 s.
  - Experts: the RadixArk file layout groups each layer's per-expert tensors by kind (scalars, scales, weights) in a
    few contiguous runs, so 61,440 expert tensors load as 35 reads. `g13[e, 0] == g13[e, 1]` for every expert.
  - Small tensors (norms, convs, router + shared gate, indexer, A_log, dt_bias, g13/g2) are host-converted from the
    mmap; the load fails if a host-converted bf16 value overflows f16 (none do).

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
- Lead: register `qsa::qwen4_qsa_kernels` in `jit_prewarm::modules()` (done at P2 integration).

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

### Lead: P2 integration (2026-12-05, merge `lupvlxpn` of A/B/C/D/E)
- Engine: `embed_rows` (cuTile, module `qwen4_engine_kernels`; X == reference `X_in` bit for bit), last-row lm_head
  (`gemv_q8`), `feed_all_logits` (final mixer on every row, lm_head in 21 vocab slices of 12,352 rows through
  `dense::linear_q8_slice` = dequant → cuBLAS into a column block, `cublas::gemm_f16_f32out_ldbc_raw`; == `logits()`
  to KL 7e-8), presence penalty now applied for greedy too, `Probe` / `feed_probe` (layers `0..n`, per-half y override,
  X read back after every half). Fit check unchanged (sums every `*Scratch::bytes`); 32K context: buffers 1.87 GiB,
  5.3 GiB free after weights with the desktop's 5.4 GiB.
- CLI: `grout --model …/qwen4_35b_a3b_nvfp4 --prompt …` coherent greedy text (France, prime-check code, Chinese, math
  with thinking). Eager: ~1.1-2.4K t/s prompt on short prompts, 100-166 t/s decode (no graphs yet).
- G2 through the engine (`tests/qwen4_engine.rs g2_halves_layers_0_4`, 1474 prefill + 64 decode): with the MoE
  output taken from the reference, X after every half of layers 0-4 is at 1.4-2.8e-4 per-token median (attention
  halves incl. PLE and QSA L3 are right); all-grout chained: the grouped FP4 MoE adds ~2e-3 at L0 (prefill rows;
  decode rows 1.7e-4).
- **Noise floor.** Same input, only the prefill chunk changed (2048 vs 512; GEMV MoE, so only cuBLAS shapes differ):
  X diverges from 4e-5 at L0 to 7-9e-2 at L39 (×~1.2 per layer, no single-layer step), and KL(grout c2048 ‖ grout
  c512) = 7.9e-3, top-1 96.7% on the 4K wikitext prompt. Runs are deterministic (same config: KL 1e-10). The f16
  `m` turns 1e-7 differences into f16-ulp ones and MoE routing flips amplify them (REFERENCE finding 1). So KL vs the
  emulated ref (7.3e-3 GEMV, 1.2e-2 grouped) sits at grout's own noise floor; PLAN's G3 (5e-3) and G4a (1e-3)
  thresholds are below it. Decision for the user: re-base the gates on the floor, or raise activation precision
  (f32 `m` / bf16 GEMM inputs) and re-measure.
- MoE paths (C's open question): grouped FP4 prefill vs GEMV prefill, KL 1.19e-2 / top-1 95.5%; GEMV decode vs GEMV
  prefill 6.4e-3 (PLAN prefill-vs-decode gate 2e-4 is also below the floor).
- `config::rope_inv_freq` now computed in f32 like torch (B's finding); `rope_inv_freq_matches_torch` pins the bits.

### Numerics: the KL floor is intrinsic (2026-12-05, `NUMERICS.md`)
- The fp32 reference amplifies on its own. A 1e-4 kick on X after L0 gives KL 5.7e-3 at 2K, and f16 block
  inputs alone give 5.3e-3 (5.5e-3 at 4K). With MoE ids forced to the unperturbed run's, both give ≤ 2e-7, and
  the error does not grow. The amplifier is the near-tied router: the 8th/9th logit gap is < 1e-3 for 2-3% of
  tokens per layer. Sequence mixing then spreads each flipped token's error to every later token.
- In grout, forcing chunk 512's routing onto chunk 2048's takes KL(A ‖ B) from 8.5e-3 to 1.2e-6. Forced to the
  reference's routing, the GEMV engine is at KL 1.7e-6 (top-1 99.95%), with X at L39 7.9e-4. The grouped FP4
  activations are the one smooth cost grout adds: 2.6e-4 with routing forced.
- Tools: `scripts/qwen4_sensitivity.py` (the reference on the GPU, with variants) and `examples/qwen4_numerics.rs`
  (A/B runs, flip counts, forced routing through `Probe::router`). Proposed re-based gates are in `NUMERICS.md` §3.

### G: Qwen4 server (2026-12-05, `grout-q4-srv`)
- **Separate path** (decision (d)): `grout-server` reads `config.json` `model_type`; `qwen4_moe` runs
  `server::qwen_http::serve`, everything else Inkling's unchanged path. Shared: `api::{StreamOptions, Usage,
  error_body}`, `parse::{Delta, Detok, new_call_id}` (`Detok`/`new_call_id` made `pub(crate)`), `worker::{Event,
  Stats}`. Inkling-visible changes: server Args `--max-seq-len/--prefill-chunk/--temperature/--top-p/--top-k/--min-p/
  --model-name` became `Option` with the old defaults applied in the Inkling arm; new `--presence-penalty` (Qwen4).
- **Encoder** `qwen_chat.rs`: line-for-line port of `encoding_qwen4.py` (segments with `special` flag; effort mapping
  table; developer→system; `reasoning`→`reasoning_content`; preserve_thinking; tool-result reorder by call id;
  outer-whitespace strip of historical content/reasoning; tool-call body one data segment; `json.dumps` port incl.
  Python float repr). Data is tokenized by a second `Tokenizer` built from `tokenizer-compat/tokenizer.json` with
  `added_tokens` emptied; scaffolding splits on the 33 added-token strings. Long data segments (≥ 256 B) are cached
  from the previous prompt (render+encode of a 49K-token conversation: 1-6 ms). **All 23 chat goldens of
  `scripts/qwen4_chat_reference.py` match segment/text/ids** (incl. anti_injection, conflict error, tools,
  multi-turn preserve/no-preserve, tool round trip), plus the 8 raw-text cases (incl. `special_lookalike`, where the
  compat tokenizer alone fails) — `cargo test --lib server::qwen` (no GPU; skips if the model dir is missing).
- **Parser** `qwen_parse.rs`: switches on `<think>`/`</think>`/`<tool_call>`/`</tool_call>`/`<|im_end|>` ids;
  starts in reasoning when the prompt ends in `<think>`. Tool calls: `ToolCallStart` once `<function=NAME>\n` is
  complete, then one `ToolCallArgs` piece per completed `</parameter>` (`{"k": v`, `, "k": v`, closing `}`), so
  arguments stream as valid-when-concatenated JSON. Values: JSON if they parse (reference `json.loads` fallback),
  **except params the request's schema types `"string"`, kept verbatim** (deviation from the reference, so `"123"` stays
  a string for clients that validate). Whitespace-only content before a call is dropped; markup-less calls surface
  as content. Matches the 5 `parse` goldens.
- **Sampling**: thinking T 1.0 / top_p 0.95 / top_k 20 (generation_config) / presence 0; effort off T 0.7 / top_p
  0.8 / top_k 20 / presence 1.5; server flags override both modes, request fields override all; T 0 = greedy.
  Effort names: off|none, low|minimal, high|medium, xhigh|max; `enable_thinking` top level (pi `thinkingFormat:
  "qwen"`) or `chat_template_kwargs` {enable_thinking, reasoning_effort, preserve_thinking}; conflicts → 400 with the
  reference message. `stop` strings on content (held-back partial matches; closing the channel stops the engine).
- **Host sampler fix** (`inkling::engine::pick`, shared): with top-k it sorted every logit above max−40·T (~all of
  Qwen4's 248K at T=1, ~8 ms/token: sampled decode 50 t/s vs greedy 86). Now `select_nth_unstable` to k first, then
  sort k. Inkling unaffected unless a request sets top_k (`host_sampler_matches_exact_distribution` passes).
- **Append-only resume** (`qwen_worker::plan`, unit-tested): prompt extends `cached_tokens` → feed the suffix; else
  if it continues the previous prompt with a re-rendered last reply whose parse (trimmed reasoning, content, tool
  calls as JSON) equals the generated one, splice the generated ids in (so non-canonical BPE / stripped whitespace
  don't cost a re-prefill); else reset + full prefill (logged with the first differing tokens). In every pi session
  the re-rendered replies tokenized identically (splice never needed); only pi's own context compaction re-prefilled.
- **Warmup**: prewarm (Qwen4 modules already in `jit_prewarm::modules()`) + greedy/sampled + prefill ladder
  {2,7,16,17,31,32,33,100,2100} (2100 reaches QSA's sparse regime). Cold: greedy 33 JIT / 8.9 s, new compiles only at
  t = 2, 16, 32; warm start: listening in 12-16 s from process start, warmup ~1-3 s. No startup deadlock seen.
- **G6 (pi, `compat.thinkingFormat: "qwen"`)** — all runs T=1/top_k 20 defaults, RTX 5090, eager:
  | run | requests | prompt tokens (last) | result |
  |---|---|---|---|
  | bug fix, `--thinking off` | 5 (4 tool calls) | 1,949 | found `len(xs)-1`, edited, tests pass |
  | bug fix, `--thinking high` | 4 (parallel bash+read, edit, bash) | 2,058 | pass; reasoning short (adaptive) |
  | read 5 files + write NOTES.md, medium→high | 9 | 23,659 | accurate 48-line notes, 28 s total |
  | read 9 files + NOTES.md, off, max_seq 131072 | 14 | 48,870 then pi compaction → 23,900 | accurate 98-line notes, 72 s |
  Prefill 5.9-8.0K t/s on 1.5-8K-token suffixes (resumed: 1.6K-45K cached); decode 75-140 t/s at ≤ 2K context,
  86-115 t/s at 18-49K (3,260-token NOTES.md write at 86 t/s, 49K context). `--max-seq-len 131072` passes the fit
  check (3.86 GiB of buffers, 1.18 GiB free after warmup with the desktop's ~5.4 GiB).
- Known issues: (1) no snapshots: any history edit (pi compaction, a different system prompt, preserve_thinking=false
  dropping old reasoning) re-prefills everything (~7K t/s, so 3 s per 24K); (2) a stop-string reply leaves extra
  tokens in the caches and the next turn re-prefills; (3) `tool_choice` other than "none" is not enforced; (4)
  images/video/audio parts are rejected (text-only); (5) the `anti_injection` prompt is encoded as text (goldens) but
  greedy output didn't echo it — model behaviour, not a server issue.

### Lead, Phase N (2026-12-05)
- **Baseline (change `oyqmuzol`, `qwen4_bench`, eager, RTX 5090, other agents' builds running):** tg128 156.4 ± 2.5
  (d0), 154.4 ± 4.9 (d4096), 153.8 ± 1.4 (d32768) t/s; pp2048 6,666 ± 200, pp16384 6,466 ± 37 (d0); at d4096 6,293 /
  6,295; at d32768 5,972 / 5,939. nsys (tg64 at d4096): **1,054 kernels/token**, GPU busy 5.52 ms/token, step span
  7.27 ms/token (137 t/s under nsys); gemv_q8 323/token = 2.81 ms, MoE up/down GEMV 0.85 ms, QSA prep+pool 0.43 ms
  (18-23 µs per call at T=1, unexpectedly slow: a B/N.6 item), HC glue (norm/act/mix/inject) 0.49 ms, cuBLAS f16
  gemvx (router/indexer) 50/token 0.14 ms, PLE cuBLAS 2/token. Baseline binaries: `~/.cache/grout-q4/baseline/`
  (`qwen4_bench`, `qwen4_kld`, `grout`), workspace `../grout-q4-base`.
- **`StepParams` published (change `wywxyzkw`, on `nyqmrqzn` → `oyqmuzol` → merge `wuqmpmqq` of `tlktosll` +
  `xsrknmsk`).** Spec: `src/qwen4/mod.rs` (`StepParams`, `StepBuf`, `SP_*`) and PLAN_NEXT "Interface changes (Phase
  N)" §1. 32 i32 words: 0 pos0, 1 t, 2 count, 3 parity, 4 gdn_slot, 5 conv_len, 6 ple_len, 7 qsa_tail, 8 accepted
  (4-8 Phase S), 9 token, 10/11 seed, 12 flags, 13 top_k, 14-17 temp/top_p/min_p/presence (f32 bits), 18-31
  reserved. Kernels take `step: &Tensor<i32, { [-1] }>` (`sp_get(step, i)`); block fns take `sp: &Tensor<i32>`
  before `t`/`pos0` (`gdn_block(ctx, w, m, sp, t, ..)`, `gdn_core(ctx, w, proj, sp, t, ..)`, `ple_*(.., scale, sp,
  t, ..)`, `qsa_*(ctx, [n,] sp, pos0, t, ..)`); tests use `StepBuf::temp(stream, pos0, t)`. Ping-pong `cur` stays
  host-side for now (graphs per parity). QSA decode (t ≤ 4) always sparse with select-all early-outs.
  Gates: all qwen4 tests (incl. ignored G2/G3 and `cargo test --lib` 68) pass; prefill KL bit-identical to baseline
  (4K wt2/code, 16K wt2: 1.217e-2 / 9.101e-3 / 1.206e-2); decode (from 1536, 1024 steps, crosses 2051) wt2 9.42e-3 →
  1.017e-2, code 3.43e-3 → 3.74e-3 (≤ ×1.10; medians 2.84e-3 → 3.00e-3, 6.4e-5 → 5.9e-5): the attend's key-tile
  split differs from the dense path below 2051 tokens (same keys, different online-softmax order).


### B: QSA KV formats + N.6 decode selection (2026-12-06, changes `omwoszmy`, `lwxpnuzs`)
- Formats (`QsaFormat`, `--kv-dtype f16|int8|nvfp4[:own]`, `--indexer-dtype f16|fp8`, env `GROUT_QWEN4_KV` /
  `GROUT_QWEN4_INDEXER` for bench/kld/server; default f16). B/token/layer incl. pooled keys: f16 2112, int8 1120,
  nvfp4 640, nvfp4+fp8 608 (K/V 2048 / 1056 / 576; pooled 64 f16 / 32 fp8). NVFP4 = vLLM `_store_qat_row` (16-value
  blocks, e4m3 scale = amax/6, no global scale), int8 = Inkling's 64-channel rule, fp8 pooled = plain e4m3 RNE.
  Write path bit-exact vs host (V bytes exact; K codes 0/262144 nvfp4, 4/524288 int8 = f64-vs-f32 RoPE midpoints).
- `:own`: prefill chunks attend their own chunk's K/V from the quantized cache (vLLM); default (no `:own`) keeps an
  exact f16 copy of the chunk (`QsaScratch::kvc`) and writes quantized. Decode/verify chunks (t <= 4) always read
  their own K/V from the cache (`own_eff`; the ref's decode gate is `kvnvfp4own`), saving ~10 us/layer in attend.
- KL, prefill chunk 2048, mean (vs emu ref | vs grout f16 c2048). Control = grout c512 vs c2048.
  | 4K wt2 / code | f16 1.217e-2 / 9.10e-3 | nvfp4 1.339e-2 / 1.128e-2 (7.5e-3 / 5.7e-3) | nvfp4:own 2.35e-2 / 2.05e-2
  (2.43e-2 / 1.94e-2) | int8 1.210e-2 / 9.18e-3 (5.3e-3 / 3.2e-3) | int8:own 1.174e-2 / 8.43e-3 | fp8 idx 1.186e-2 /
  8.92e-3 (6.0e-3 / 3.1e-3) | control 1.22e-2 / 9.46e-3 |
  | 16K wt2 / code | f16 1.206e-2 / 6.49e-3 | nvfp4 1.497e-2 / 1.099e-2 (1.38e-2 / 9.3e-3) | nvfp4:own 2.31e-2 /
  1.64e-2 | int8 1.202e-2 / 6.60e-3 (9.9e-3 / 4.3e-3) | fp8 idx 1.207e-2 / 6.52e-3 | nvfp4+fp8 1.531e-2 | control
  1.224e-2 (wt2) |
  vs the ref agent's NVFP4-emulated refs: grout nvfp4 vs `kvnvfp4` 1.29e-2 (wt2 4K) / 1.02e-2 (code), grout nvfp4:own vs
  `kvnvfp4own` 1.94e-2 / 1.80e-2 (f16 grout vs them: 2.37e-2 / 1.93e-2) = grout's NVFP4 matches the emulation about as
  well as f16 matches f16. Gate (+5e-4 over f16 vs ref): int8 (both), fp8 indexer pass; nvfp4 fails (+1.2e-3..+4.5e-3
  not-own, ~2x f16 with own) but not-own stays under the chunk control at 4K (7.5e-3 < 1.22e-2) and ~equal at 16K.
  16K vs emulated refs: wt2 nvfp4 vs `kvnvfp4` 1.39e-2 (f16 vs it 1.56e-2), nvfp4:own vs `kvnvfp4own` 2.04e-2; code
  9.2e-3 (f16 1.08e-2) / 1.46e-2. Code control (c512) 7.09e-3.
  Decode (1024 steps after a 2048 prefill, 4K refs; decode reads its whole past incl. itself from the cache):
  wt2 / code f16 vs emu 9.18e-3 / 6.32e-3, nvfp4 2.29e-2 / 1.57e-2, int8 1.05e-2 / 8.05e-3, fp8 idx 9.95e-3 / 6.87e-3;
  vs `kvnvfp4own`: f16 2.28e-2 / 1.92e-2, nvfp4 2.04e-2 / 1.75e-2, nvfp4+fp8 1.99e-2 / 1.71e-2 (grout NVFP4 decode
  matches the emulation better than f16 does).
  64K grout-vs-grout (wikitext2, ref `qwen4_wt2_64k_grout_f16_c2048_k256`): c512 control 1.05e-2; int8 9.4e-3,
  fp8 idx 9.9e-3, nvfp4 1.35e-2, nvfp4+fp8 1.37e-2, nvfp4:own 2.08e-2. Logs: ../hf_models/kld/results/qsa_kv/.
- Max context (`engine::tests::max_context_per_format`, the load fit check incl. scratch + 768 MiB reserve, t_max
  2048) at the measured 5.07 GiB free after weights (20.17 GiB weights; desktop holds 1.8 GiB): f16 150K, int8 284K,
  nvfp4 497K, nvfp4+fp8 523K (f16+fp8 152K). Only depths <= 262K are exercised (decode top-k exact at 64K groups,
  tg sweeps to 262K with nvfp4+fp8; f16 at 256K does not fit).
- N.6 decode selection (t <= 4): `qsa_scores` (unchanged), then `qsa_topk_local` (grid rows x 2048-group chunks:
  exact local top-512 + the chunk's 512th and r-th largest key, r = pow2 >= 1024/chunks) and `qsa_topk_merge` (one
  CTA/row: lower bound L = max(max τ512, largest v with >= 512/r chunks' τr >= v), compacts candidates >= L in 2048
  tiles, exact radix select, ordered output). Exact == host sort incl. ties / all-zero rows (multi-tile path) /
  locality-skewed rows (`decode_topk_matches_host_sort`). Launch shapes depend on max_seq only. `GROUT_QWEN4_QSA_DTOPK=0`
  = old single-CTA `qsa_topk`. Also: prep uses a 4-row tile and pool a 1-group tile for t <= 4.
- Per-layer QSA decode kernels (nsys, T=1, random keys; before = `omwoszmy`): 128K f16 ~138 -> 48.5 us (prep 8.3->3.1,
  pool 13.7->1.6, top-k ~95 -> local 10.0 + merge 12.8, scores 10.8, attend 8.2, merge 2.0); 256K f16 ~251 -> 63 us
  (top-k ~200 -> 10 + 19.8; scores 18.3); 256K nvfp4+fp8 ~296 -> ~79 us (prep 30.8->6.5, attend 31->20.7).
  Not at the 15 us/layer target: scores (10.8/18.3 us) and the two radix selects (8 serial 4-bit passes each,
  ~8-10 us) are the floor of this design; next: fuse scores + local top-k (never write score rows), start the radix
  at the common prefix of L and the max key, dequant-free NVFP4 attend (block-scaled mma) — attend is 8.2 us f16 vs
  20.7 nvfp4 / 16.9 int8, the dequant is the cost (integer e2m1 assembly == hardware cvt speed).
- tg128 at depth, nvfp4+fp8, `qwen4_bench --sweep`, ABBA new (`lwxpnuzs`) vs old (`omwoszmy`), eager: 32K 147-152
  vs 132-139 t/s, 128K 144-154 vs 124-128, 256K 140-149 vs 108-111 (+34%): decode is now flat in depth. (An earlier
  run under a CPU-saturating job on the host gave 50-70 t/s for both: decode is host-launch-bound when CPUs are busy.)
  nsys at 128K: GPU kernel time ~5.8 ms/token, of which non-QSA ~4.8 ms (gemv_q8 2.8): the 200 t/s at 256K target
  needs graphs plus non-QSA work, QSA is now ~0.6-0.8 ms/token at 256K.
- Open: `ik_tail` ring for spec rollback not done; the depth test reuses one ExecutionContext (lease drift: use nsys
  kernel times, not its wall numbers); server's `--kv-dtype` is Inkling's, Qwen4 uses the env vars.
