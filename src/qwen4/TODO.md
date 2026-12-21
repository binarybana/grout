# Qwen4-35B-A3B: status

Plan: `plans/done/PLAN_QWEN4.md` (§3 phases/gates, §4 interfaces, "Interface changes" at the end); next phases: `plans/done/PLAN_QWEN4_NEXT.md`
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
  1. ~~No prefix snapshots~~: done (F.2, Findings "G: prefix snapshots"): edits, retries, aborts, stop-string replies
     and new sessions restore the latest snapshot inside the shared prefix; a changed system prompt still re-prefills.
  2. QSA top-k selection is not forced in the numerics probe (`Probe::router` forces MoE only), so forced-routing
     gates are exact only at ≤ 2K (dense QSA); G4b' forced KL waits for it.
  3. `src/server/testdata/qwen4_chat_cases.json` is duplicated with the reference workspace (`grout-q4-ref`,
     `xsrknmsk`, identical today): re-sync / dedupe when that change merges.
  4. ~~Grouped W4A4 MoE prefill is ~2.2× the reference's f16-`m` floor free-running (1.22e-2 at 4K, just over the 1.1e-2
     gate).~~ **Closed 2026-12-06 (Phase P):** the default prefill MoE is W4A16 (7.05e-3 at 4K, inside the gate,
     forced KL 1.68e-6); W4A4 is opt-in (`GROUT_QWEN4_MOE_W4A4=1`). NUMERICS.md §4.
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
| G4a' | KL(ref ‖ grout), forced: ≤ 1e-5 GEMV / ≤ 5e-4 grouped; top-1 ≥ 99.9% / 99% | **pass**: GEMV 1.7e-6 (99.95%), W4A16 default 1.68e-6 (99.95%), W4A4 opt-in 2.8e-4 (99.1%) |
| G4a' chunk / p-v-d | KL(A ‖ B), B forced to A: ≤ 1e-5 GEMV / ≤ 1e-3 grouped | chunking **pass**: GEMV 1.2e-6, grouped 4.6e-4; prefill vs decode under forcing not measured yet |
| G4a free | `qwen4_kld` 4K: KL ≤ 2× ref m16 floor (≤ 1.1e-2 at 4K, ≤ 1.05e-2 at 2K), top-1 ≥ 96.5%; c2048‖c512 alongside | **pass with the W4A16 default** (2026-12-06): wt2 7.05e-3 / 96.75%, code 5.87e-3 / 97.17% (4K); 16K wt2 7.92e-3, code 4.34e-3. W4A4 opt-in over: 1.152e-2 / 96.00% (4K). GEMV 7.3e-3 (4K). NUMERICS.md §4 |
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
  (4-8 Phase S), 9 token, 10/11 seed, 12 flags, 13 top_k, 14-17 inv_temp/top_p/min_p/presence (f32 bits; word 14 renamed `temp` → `inv_temp` in the sampling change), 18-31
  reserved. Kernels take `step: &Tensor<i32, { [-1] }>` (`sp_get(step, i)`); block fns take `sp: &Tensor<i32>`
  before `t`/`pos0` (`gdn_block(ctx, w, m, sp, t, ..)`, `gdn_core(ctx, w, proj, sp, t, ..)`, `ple_*(.., scale, sp,
  t, ..)`, `qsa_*(ctx, [n,] sp, pos0, t, ..)`); tests use `StepBuf::temp(stream, pos0, t)`. Ping-pong `cur` stays
  host-side for now (graphs per parity). QSA decode (t ≤ 4) always sparse with select-all early-outs.
  Gates: all qwen4 tests (incl. ignored G2/G3 and `cargo test --lib` 68) pass; prefill KL bit-identical to baseline
  (4K wt2/code, 16K wt2: 1.217e-2 / 9.101e-3 / 1.206e-2); decode (from 1536, 1024 steps, crosses 2051) wt2 9.42e-3 →
  1.017e-2, code 3.43e-3 → 3.74e-3 (≤ ×1.10; medians 2.84e-3 → 3.00e-3, 6.4e-5 → 5.9e-5): the attend's key-tile
  split differs from the dense path below 2051 tokens (same keys, different online-softmax order).

- **Device sampling + decode f16 GEMV (sampling change, on `wywxyzkw`).** `src/qwen4/sample.rs`: `sample_cands`
  (243 blocks × 1024 vocab, per-block top-32 by z·inv_temp [+ Gumbel in full-vocab mode]) → `sample_final` (top-k
  20 → softmax at T → top-p (exclusive scan < p) → min-p → Gumbel-max; or argmax, lowest id on ties); presence
  penalty from a byte map `[VOCAB_PAD]` (cuTile `shli`/`muli` overflow::None is broken, so no bitset); noise =
  lowbias32(seed, pos, token) with 23-bit u (no u == 1.0). Writes the token to `ids[0]` (device, next step's input)
  and to pinned `host_tok` (zero-copy). Words 10-17 of `StepParams` carry seed/flags/top_k/inv_temp/top_p/min_p/
  presence (set by `set_sampling`/`set_presence_penalty`). Engine `next_token` uses it unless
  `GROUT_QWEN4_DEVICE_SAMPLE=0`; `logits` is now a `[VOCAB_PAD]` buffer (pad = -inf-safe, never read past VOCAB).
  `linear_f16` at t == 1 uses a new cuTile `gemv_f16` (f32 acc) instead of cuBLAS (`GROUT_QWEN4_GEMV_F16=0` reverts):
  takes cuBLAS off the decode path (router, indexer, PLE) for graphs. Gates: `tests/qwen4_sample.rs` (argmax ==
  host incl. cross-block ties and presence; T=1 full-vocab 60K draws chi2 85 / dof 95, tail mass 0.770 vs 0.772;
  top-k/top-p/min-p 40K draws chi2 ≈ dof in 3 configs, 0 picks outside the filtered set); real model greedy CLI text
  device == host argmax on 3 prompts (128 tokens); all qwen4 tests + lib 68 pass; KL prefill bit-identical, decode
  wt2 9.415e-3 / code 3.754e-3 (StepParams 1.017e-2 / 3.738e-3, base 9.417e-3 / 3.433e-3). tg ABBA not clean (load
  avg 20 from other agents, eager decode is host-bound): redo with graphs.
- **Decode CUDA graphs (graphs change, on the sampling change).** `engine.rs` `DecodeGraphs`: per state parity, `g0`
  = embed + layer 0, `g1` = PLE + layers 1-39 + final mixer + lm_head + `sample` + `step_advance` (new 1-CTA
  kernel: pos0/count += t, parity ^= 1, token = ids[0]); RawGraph (driver API, now `pub(crate)` in inkling). Host loop
  (`graph_step`): wait `done` event of the previous g1 → if the fed token == the device-sampled one, the speculative
  g0 (enqueued right after the previous g1, reading `ids[0]` on the device) is reused, else ids H2D + g0 → engram
  gather on the host (overlaps g0) + H2D → g1 → record `done` → host mirror (all `cur` flip, QSA len + 1) → enqueue
  g0 for the next token. Eager chunks / reset / sampling changes drop the graph state (`leave_graph_mode`); single
  engram slot suffices (stream order). Capture 0.52 s at the first T=1 feed. Opt-out `GROUT_QWEN4_GRAPHS=0` /
  `set_graphs`. Gates: `g4_graphs_match_eager` (tests/qwen4_engine.rs): logits + selected token bit-identical over
  256 steps from 1,900 (crosses 2,051), greedy then T=1/top-k 20/top-p 0.95/presence 1.5, every 7th fed token
  overridden; KL decode identical to eager (wt2 9.415e-3, code 3.754e-3), code 16K prefill 6.485e-3; all qwen4
  tests pass. ABBA (B=baseline oyqmuzol, E=new eager, G=graphs; load avg ~21 from other agents, 3 pairs, tg128):
  d0 B 66/104/119, E 108/100/96, G 162/176/176; d4096 B 75/106/111, E 120/87/104, G 181/173/172 t/s ⇒ graphs ≈
  1.7x eager under host contention (re-measure quiet).

- **Merge of K's `wvyzvlrr` (merge change, lead, 2026-12-06).** K's T=1 kernels are captured inside G0/G1 (forward_body's
  per-layer code now lives in `run_layers`). Gates on the merged tree: all qwen4 tests incl. `qwen4_simt`, g2/g3/g4
  (graph == eager bit-identical with the oxide kernels and PDL inside the graphs; capture 0.02 s with a warm JIT
  cache), lib 68. KL (emu refs): prefill unchanged (wt2 1.217e-2, code 16K 6.485e-3); decode wt2 9.023e-3 (pre-merge
  9.415e-3, base 9.417e-3), **code 4.348e-3** (pre-merge 3.754e-3, base 3.433e-3; median 7.27e-5 / 7.52e-5 / 6.42e-5).
  Attribution (code decode): all K switches off 3.754e-3 (= pre-merge exactly), `FUSE_MOE=0` 3.994e-3, `FUSE_HC=0`
  3.608e-3 ⇒ the HC-mixer fusion (m within 1 f16 ulp) moves near-tie positions; mean ×1.16 vs pre-merge, over the
  ×1.10 gate on the mean only (median ×0.97-1.05; wt2 improves). Open for K / coordinator; defaults kept.

### K: cuda-oxide decode kernels (2026-12-05, change `wvyzvlrr`, workspace `grout-q4-oxide`)
- **What (t == 1 only; prefill paths untouched):** `oxide-kernels/src/qwen4.rs` + host `src/qwen4/simt.rs`.
  (1) Q8_0 dense GEMVs via Inkling's `gemv_q8_*` with a per-shape table (`simt::q8_choice`), wired into
  `dense::linear_q8` at T=1; NVFP4 expert up (`q4_moe_up2_nvfp4`, plain SwiGLU, g13 stride 2) + Inkling down2.
  (2) HC mixer in 2 launches: `q4_hc_down_k` (rms-norm + down_inject split-K over the 4 streams, grid (33, 4)) →
  `q4_hc_up_mix_k` (sums parts, act/inject weights, up GEMV, mix). (3) Inject folded into the producers:
  `q4_gemv_q8_inject_*` for GDN/QSA out_proj, `q4_moe_down_k`'s epilogue for MoE (lanes 0..4 write one stream each).
  (4) MoE in 3 launches: `q4_router_k` (router GEMV + last-CTA softmax top-8 renorm, ties to the lower id),
  `q4_moe_up_k` (8 routed NVFP4 rows + shared Q8 expert as rows 8-9), `q4_moe_down_k` (8 routed + shared down,
  fixed-order combine `(y·16384·g2)·w`, `+ sh·σ(gate)`, inject). All PDL-aware: weights (and data ≥ 2 launches old:
  router outputs, inject weights, residual) loaded before `griddepcontrol.wait`.
- **Switches** (each default on when the oxide PTX is present; `0/off` disables, one build for ABBA):
  `GROUT_QWEN4_SIMT_GEMV`, `_SIMT_MOE` (expert GEMVs on the unfused MoE path), `_FUSE_HC`, `_FUSE_INJECT`,
  `_FUSE_MOE`, `_PDL`. All off = greedy text byte-identical to the baseline binary. Load log line `qwen4: cuda-oxide
  kernels (embedded PTX): ...` confirms the PTX is the real one.
- **Kernel gates (`tests/qwen4_simt.rs`, vs the tile chain):** gemv rel ≤ 2.1e-7 (9 shapes incl. lm_head-like
  100001 rows); inject y/X' ≤ 1.6e-7; HC m within 1 f16 ulp (5.3e-4 of max), lo ≤ 7.5e-5, inj ≤ 1.1e-6 (3 cases incl.
  final mixer, repeated for counter reset); experts ≤ 1e-5; fused MoE ids identical, logits/w ~2e-7, y ≤ 1.2e-5.
- **Per-chain (graph captured, µs, tile → oxide):** HC mixer + inject 17.0 → 4.2; out_proj 2048×4096 + inject
  8.0 → 4.3; MoE + inject 33.3 → 13.6 (router 3.0 / up 5.9 / down 4.8). Q8 GEMVs: gdn_proj 20.9 → 15.7, qsa_proj
  15.5 → 11.7, hc_di 8.8 → 5.5, sh_gu 3.2 → 2.5, lm_head 335 → 300. `GROUT_QWEN4_MOE_DOWN_THREADS` 64/128/256 within
  noise (128 kept).
- **Full model:** nsys tg64 d0 (PDL off for nsys): 1,054 → **531 kernels/token**, kernel busy 5.25 → 3.38 ms/token.
  ABBA (`qwen4_bench` tg128 -r 3, same build off/on, 4 interleaved rounds, host load ~22 from other agents so
  absolute numbers sit below the lead's 156 baseline): d0 off 91/100/99/95 vs on 205/196/213/210 t/s; d4096 off
  101/112/106/101 vs on 199/219/220/198 (**~2.1x**; eager decode is host-launch-bound, so halving launches pays
  more than the GPU-time cut alone, 5.25 → 3.38 ms). Earlier `grout` CLI ABBA vs the untouched baseline binary:
  112/148/136 → 258/248/222 t/s.
- **KL (§1.3, 4K wt2, decode mode):** vs emu ref 6.258e-3 final build (6.314e-3 pre-restructure; base 6.428e-3; top-1 97.07 vs 96.80%; one max-KL outlier 1.02 at a near-tie, median 1.22e-3 vs 1.28e-3); vs base prefill
  c2048: 1.210e-2 (final build; 1.219e-2 before the HC restructure) (base decode 1.256e-2; chunk control c512-vs-c2048 1.220e-2). Pass.
- **Open:** (a) GDN proj+prep / QSA proj+indexer fusion not done (gdn.rs/qsa.rs in flux under A/B); the remaining
  big T=1 items are gemv_q8 for GDN/QSA projections (~0.67 ms/token, bandwidth-bound already), lm_head 0.32 ms, QSA
  prep+pool 0.22 ms, GDN prep/scan/out 0.24 ms. (b) N.5 router2 L2 guess not started. (c) Eager decode is host-bound
  (~3.4 ms GPU vs 3.8 ms span at 531 launches): the win should grow under the lead's graphs. (d) The oxide path
  is decode-only (t == 1, no probe); spec verify (t = 2..16) still uses tile chains.

### Boot: startup + VRAM ride-along (T.1-T.4, M.1-M.2; 2026-12-06, `grout-q4-boot`)
- **T.1 per-model manifests.** `jit_prewarm::start(Model::Qwen4 | Model::Inkling)`; files
  `~/.cache/grout/jit_manifest-<tree>-<hash>-{qwen4,inkling}.json`. A process records every kernel it compiled
  into its model's file (shared `inkling_kernels` entries end up in both), so new kernels/variants (N.1 graphs,
  new regimes) are picked up from the first run that launches them; nothing is hand-listed. Inkling's first start
  migrates the old per-tree file minus `qwen4_*` (173 → 139 entries, verified). `GROUT_JIT_MANIFEST` still
  overrides for both models.
- **T.2.** grout-server's Qwen4 path spawns the engine thread first (weight load starts at 0.12-0.17 s, was
  1.35-1.51 s); the HTTP side gets the engine's tokenizer back (`qwen_worker::Pending`) and derives the chat data
  tokenizer from it (`QwenTokenizer::from_tokenizer`, no JSON re-parse; goldens run on both constructions). The
  engine parses its tokenizer on a side thread joined after the weights (engine.rs hunk).
- **T.3.** The prefill ladder is skipped when the manifest's `warmed` list holds this ladder (`qwen4 ladder
  t_max=… [lengths]`), the prewarm had 0 stale/failed entries, and greedy+sampled warmup compiled nothing.
  Otherwise it runs before listening as before (not deferred: dev runs after a kernel edit would otherwise charge
  the ladder's JIT to the first request's TTFT). `GROUT_QWEN4_LADDER=1` forces it. Note: the ladder's 2100-token
  prefill grows device memory +148 MiB (cuBLAS at large shapes); skipping it moves that growth to the first long
  request (accounted in M.2), it is not a saving.
- **T.4 seed.** `src/qwen4/jit_seed.json` (60 entries + the ladder flag), compiled on the pool when no qwen4
  manifest exists; entries of edited modules are skipped by source hash. Regenerate with
  `scripts/qwen4_jit_seed.sh` after Qwen4 kernel edits / N.1 graphs (`qwen4_seed_parses` prints the stale count;
  `qwen4_seed_is_current -- --ignored` is strict). `GROUT_JIT_SEED=0` disables it.
- **Timings** (exec → listening, medians; one gpu-run per run or per ABBA pair; load average 23 from other
  agents' builds the whole time, so the nice-19 prewarm pool was slow: absolute numbers are well above the quiet
  survey, the deltas are the point). base = `tlktosll` build with the 173-entry mixed manifest:
  | case | base | new | notes |
  |---|---:|---:|---|
  | Qwen4 warm (3 ABBA pairs) | 15.6 | 8.2 | weights→listening 7.1 → 0.65 s |
  | Qwen4 cold page cache (3 pairs) | 18.3 | 9.3 | |
  | Qwen4 first-ever, empty JIT cache (2 pairs) | 55.6 | 11.1 | seed prewarm 10-15 s at nice 19, waited 2-6 s |
  | T.1 alone (new binary, old manifest vs own; 1 pair) | 12.6 | 6.9 | |
  | T.3 alone (`GROUT_QWEN4_LADDER=1` vs default; 1 pair) | 7.2 | 6.6 | |
  | Inkling warm, --mtp auto (2 pairs) | 14.1 | 11.9 | 139 vs 173 prewarmed; request OK |
  First token = listening + 1.05 s in every case (survey's 1 s sleep). Greedy text base vs new identical over 256
  tokens of a ~4K prompt at chunk 2048 and 512 (`grout` CLI); no compute path changed.
- **M.1** `GROUT_MEMLOG=1` (`src/qwen4/memlog.rs`): NVML free before the context, `cuMemGetInfo` marks at weights
  start/done, loaded, warm; one category line; growth after each request. 32K:
  `qwen4 process 23242 MiB (driver) = ctx 503 + weights 20656 + pool slack 198 + KV/state 786 + activations 974
  (module scratch 919, engine buffers 55) + warmup 130 [unaccounted -5]; free 3299 MiB`. Pool slack is ~200 MiB
  (plan said ~118). cuTile modules ≈ 0 confirmed: the 150 MiB "173-kernel" difference is the ladder's cuBLAS growth.
- **M.2** at 131072/2048: post-buffer growth 130 (warmup) + 148 (first 106K prefill) = 278 MiB, then flat over
  4096 decode steps and two sampled requests; 10 Hz nvidia-smi peak = idle level (25438 MiB), no transients.
  `feed_all_logits` adds a 64 MiB [64, VOCAB] buffer. `RESERVE_MB` 768 → 416 (278 + 128): +352 MiB ≈ +17K
  f16 tokens of `--max-seq-len` (estimate; cutoffs not re-measured).
- **engine.rs hunks for the lead** (all in `Qwen4Engine::load` + the constant): (1) `jit_prewarm::start()` →
  `start(crate::jit_prewarm::Model::Qwen4)` (signature change: compile error if missed); (2) tokenizer parse
  moved into a `std::thread::spawn` before `start`, joined right after `weights::load`; (3) `RESERVE_MB = 416`.
- **K.2 embed on the host + K.5 fit check (lead, 2026-12-06, on the boot merge).** `embed_to_host`: the f16 embed
  table is copied to pinned host memory after the weight load and `w.embed` becomes a zero-copy view of it (UVA);
  the device table is dropped and the pool trimmed (`weights::trim_mem_pool`; the async free lands within ~8 ms):
  **0.94 GiB device memory freed**, bit-identical (KL wt2 prefill / code decode equal to the merged tree, g4 passes).
  Opt-out `GROUT_QWEN4_EMBED_HOST=0`. +1 GB pinned host RAM. K.5: `--max-seq-len auto` (grout CLI + grout-server;
  `qwen4::engine::parse_max_seq`, `MAX_SEQ_AUTO = 0`) = the largest multiple of 16K ≤ max_position_embeddings that
  fits at the chunk; an explicit length that does not fit halves the chunk down to 512, then errors with the numbers
  (needed at the asked chunk and at 512, reserve, free). One log line `qwen4: fit: max_seq N (auto), chunk C [(stepped
  down from 2048)]: buffers .. (state+KV ..), free .., reserve ..`. Desktop today: auto = **212,992** (163,840
  before K.2), free 6.00 GiB after weights. The server reads the engine's actual max_seq / chunk after load
  (`Pending::ready` returns it; `/v1/models` max_model_len, the length check, the warmup ladder and memlog use it).
  GROUT_MEMLOG is the boot agent's `memlog.rs`. No MTP term yet (Phase S adds it to `need_bytes`).
- **N.2 PDL (not done here):** K's oxide kernels are PDL-aware and run with PDL inside G0/G1; the cuTile kernels
  (gdn/qsa/ple/hc/moe tile paths, sample, embed, gemv_f16) still launch without the PDL attribute. Their files belong
  to A/B/D; wiring `gdc_wait`/`launch_dependents` there is left for the owners (or the lead after their changes land).
- **Phase N lead status (2026-12-06, tip = the K.2/K.5 change).** Launches per decode token: baseline eager 1,054
  kernels + 3 memcpy; now g0 13 + g1 519 = **532 graph nodes**, host side 2 graph launches + 1 engram H2D (+1 ids H2D
  when the fed token is not the device-sampled one) + 1 event record (`qwen4: decode graphs captured ... nodes` log
  line; 1,055 nodes with K's switches off). Final ABBA (`abba3.sh`, B = baseline `oyqmuzol`, E = tip eager
  `GROUT_QWEN4_GRAPHS=0`, G = tip; load avg ~23-25 from other agents, 3 interleaved rounds, tg128 t/s):
  d0 B 78/101/99, E 227/166/201, G 255/261/236; d4096 B 84/81/91, E 218/271/203, G 262/255/261;
  d32768 B 90/87/87, E 222/229/192, G 250/237/216. Graphs over the K-fused eager ≈ 1.1-1.25x (K halved the launches
  first; graphs alone were 1.7x over the unfused eager); tip ≈ 2.6-2.9x the baseline under this load (the baseline
  is host-bound: 156 t/s quiet). Quiet-machine numbers still to take. nsys with `--cuda-graph-trace=node` +
  `--capture-range=cudaProfilerApi` wrote no report (twice); counts above come from `cuGraphGetNodes`.
- **FUSE_HC KL question settled: noise, default kept (lead, 2026-12-06).** Forced routing (NUMERICS §3;
  `qwen4_numerics --chunk-b 1`, B = T=1 decode through the fused kernels forced to A's routing, A = chunk-2048
  prefill, GEMV MoE path via `GROUT_QWEN4_MOE_GROUPED_MIN=100000`; the fused HC/inject paths now also run under a
  probe, `dec = t == 1`): FUSE_HC on vs off — wt2 2K (A forced to the ref trace) KL(ref‖B) 1.520e-6 vs 1.550e-6,
  KL(A‖B) 1.414e-6 vs 1.464e-6; code 2K KL(A‖B) 1.226e-6 vs 1.282e-6 (both at the GEMV floor ≤ 1e-5, the fused
  mixer marginally better). Free-running decode (1024 steps) on vs off, mean / median: wt2 4K 9.02e-3 / 3.19e-3 vs
  1.03e-2 / 3.25e-3 (on better); code 4K 4.35e-3 / 7.27e-5 vs 3.61e-3 / 6.96e-5; wt2 16K 1.066e-2 / 3.14e-3 vs
  1.050e-2 / 3.07e-3; code 16K 7.20e-3 / 2.09e-4 vs 6.16e-3 / 2.07e-4 (max 0.79 vs 0.38: one near-tie position).
  Mixed sign, medians within ±5%, means moved by single near-tie positions ⇒ routing-flip noise, not precision.
- **N.2 PDL for the lead-owned cuTile kernels (lead, 2026-12-06).** PDL prologue (gdc_wait, `set_token` on every
  activation / StepParams tensor, early launch_dependents; weights left untokened so their loads can start early)
  plus `q4pdl!` launches (mod.rs; switch = `GROUT_QWEN4_PDL`, shared with K's oxide kernels) in: `embed_rows`,
  `gemv_f16`, `step_advance` (engine.rs), `sample_cands` / `sample_final`, `hc_norm` / `hc_act` / `hc_mix` /
  `hc_inject`, `ple_dequant` / `ple_gate` / `ple_conv`, `route_top8` / `moe_up_gemv` / `moe_down_gemv` /
  `shared_swiglu` / `moe_combine` (MoE GEMV path; the grouped FP4 prefill kernels are not converted). Gates: PDL on
  == off bit-identical (KL per-position dumps byte-equal: code decode + wt2 prefill with K's fusions on, code decode
  with them off), g4 graph == eager with K's fusions on and off, all qwen4 tests, lib 70. Not done: gdn.rs (A) and
  qsa.rs (B) — after their merges; perf not measured (quiet window). Tools: `~/.cache/grout-q4/tools/pdl_kernels.py`
  (prologue) and `pdl_launch.py` (launch wrapping) for those files.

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
  kernel times, not its wall numbers); (server flags: done in the lead's merge, below).
- **Lead: merged B (qsa, `omwoszmy..lwxpnuzs`), 2026-12-06.** Conflicts only in engine.rs (load: B's `load_with(.., QsaFormat)` +
  the K.5 fit check; `need_bytes` / `fit` now take the format, so `--max-seq-len auto` and the step-down follow it)
  and this file. Server: `grout-server --kv-dtype` is now a string parsed per model (Inkling f16|int8, Qwen4
  f16|int8|nvfp4[:own]), new `--indexer-dtype f16|fp8` (Qwen4; ignored with a log line for Inkling); QwenServeConfig /
  QwenWorkerConfig carry `qsa_fmt`; `Qwen4Engine::qsa_format()`. CLI flags came with B. `max_context_per_format`
  now uses `need_bytes` + `fit` and prints the `auto` pick: at 5.07 GiB free f16 160K, int8 304K, nvfp4 544K,
  nvfp4+fp8 576K (cap = max_position_embeddings 1M); a server run at 6.00 GiB free took 736K with nvfp4+fp8 (warm,
  graphs 13 + 529 nodes, 0.07 GiB free after warmup, greedy/sampled replies fine). Depths past 262K are untested
  (B's tests stop at 64K groups). PDL on qsa.rs (all 8 kernels; norms / inv_freq untokened); `qsa_topk`'s local
  `step` renamed `stride` (it shadowed the StepParams tensor: "cannot rebind a tensor after set_token").
  Gates: all qwen4 tests incl. qsa ignored (g2 layer 3, timings), lib 70; g4 graph == eager (256 steps 1900 -> 2156)
  for f16, nvfp4+fp8, int8:own+fp8, nvfp4 with PDL off; f16 KL dumps byte-identical to the pre-merge tip on wt2p codep
  wt2d coded wt16p code16p wt16d code16d (dumps compared for all but codep/wt16p, whose numbers match); PDL on == off
  byte-identical for f16 (coded, wt2p) and nvfp4 (coded). nvfp4 KL: wt2p 1.339e-2 (= B), coded 1.034e-2.
- **Interim: `--max-seq-len auto` capped at 262144 (lead, 2026-12-06).** `AUTO_CAP` / `auto_cap()` in engine.rs, env
  `GROUT_QWEN4_AUTO_CAP` overrides (bounded by max_position_embeddings 1M); explicit `--max-seq-len N` is only bounded
  by the fit check. The fit log line says "(auto, capped at 262144: ...)" when the cap, not memory, bound it. Reason:
  depths past 262K are unvalidated and the uncapped nvfp4+fp8 pick (736K) left 0.07 GiB free after warmup. At 5.07
  GiB free `auto` is now f16 160K (memory-bound), int8 / nvfp4 / nvfp4+fp8 256K. Lift or move the cap after
  long-context validation (needle + grout-vs-grout KL at 512K) and the user's KV-format / default-context decision
  at checkpoint N. Test: `engine::tests::auto_capped_explicit_not`.

### M1: MTP draft layer (S.1/S.2; 2026-12-06, change `pkpqruxs`, workspace `grout-q4-mtp`)
- **Code.** `mtp.rs` (loader, `Mtp` runtime, hot head), `mtp_kernels.rs` (module `qwen4_mtp_kernels`, in
  `jit_prewarm`), `engine_mtp.rs` (child module of `engine.rs`: `LoadOpts`, prefill hook, pub API),
  `tests/qwen4_mtp.rs`, `examples/qwen4_mtp.rs` (gates A-E), `examples/qwen4_hot_vocab.rs` + `hot_vocab.bits`.
  Flags: `--mtp/--no-mtp` (Qwen4: load only), `GROUT_QWEN4_MTP=1`, `GROUT_QWEN4_MTP_EXPERTS=q8|nvfp4`,
  `GROUT_QWEN4_MTP_HOT=1`.
- **Loader.** The non-expert weights use the trunk formats (Q8_0, f16 router/indexer, f32 norms +1). The BF16
  experts are quantized at load by `nvfp4_amax` + `nvfp4_quant` (per expert and projection; trunk `Nvfp4Experts`
  layout, so every trunk MoE kernel runs them). This is bit-exact against a host port of `nvfp4_quantize_weight`:
  gs bits, e4m3 scales, codes, -0 and midpoints (`tests/qwen4_mtp.rs`). NVFP4 weights take 0.48 GiB; the Q8
  fallback takes 0.85 GiB (`mtp_q8_up/down` GEMVs). Load takes 0.3 s warm. The state at max_seq is
  `QsaCache::bytes + ~1.2 MB`, plus 66 MB for the hot head, and it is included in the fit check and the
  `qwen4: fit:` line.
- **Rows and the API.**
  - Row j = (H_j, x_{j+1}) at position j. `forward_chunk` runs the MTP rows after `head_last` and keeps the last
    H pending.
  - `mtp_step(next)` runs the pending row and drafts step 1. `mtp_draft(k, Exact|Share)` runs chained steps
    2..k. Draft rows write K/V and pooled keys past `len` and use their indexer tails from private buffers, so
    the cache is untouched and rollback is free.
  - Lower level: `Mtp::{set_rows, extend, draft, host_drafts}`, with device `draft_ids`/`draft_conf` and pinned
    host words. These are graph-capturable (`mtp_bench`).
  - Graph decode (`graph_step`) and partial probes mark the MTP stale until `reset`. The spec loop must drive the
    MTP itself.
- **Gates** (code1536 dumps with x_nvfp4 / x_q8 / wt1536 x_nvfp4):
  - Prefill-row H' rel err: median 5.3e-4 at T=1 (GEMV MoE). It is 5.3e-3 on the chunked path; that is the
    grouped MoE's FP4 activations, and `GROUPED_MIN=1e6` gives 6.7e-4.
  - One reference row per dump is off by 8e-2 to 1.6e-1 on every path (rows 586/1191/1343). Not investigated.
  - Step-1 top-1: 99.94% nvfp4 and 100% q8/wt (1600 rows). KL(top16) is about 1.5e-6.
  - Per-depth KL(top256) for exact nvfp4: 5e-7, 1.3e-2, 4e-3. Depths ≥ 2 are dominated by the one start whose
    d1 differs.
  - Teacher-forced acceptance equals the reference exactly: nvfp4 0.844/0.568/0.342 (exact) and
    0.844/0.568/0.370 (share); q8 0.844/0.556/0.370. NVFP4 and Q8 experts are therefore within 0 pt of their
    references.
  - Own trunk (`--own`): 0.833/0.580/0.370.
  - code3072 against the bf16-expert reference: nvfp4 top-1 96.6%, H' err 6.7e-2 (the NVFP4 rounding itself);
    acceptance 0.797/0.423/0.182 vs 0.797/0.423/0.205.
- **Hot head fails its gate (≤ 1 pt).**
  - The hot set is 32K tokens. Hot minus full acceptance: code1536 -2.1/0/0 pt, wt1536 -3.1/-3.6/-2.5,
    code3072 0/0/-2.3.
  - Token miss rate on the gate texts: 1.2% code, 7.8% wikitext. The local corpora (2 MB, 24.5K distinct
    tokens) are too small. The extra code/doc trees add little, and a 32K set cannot cover prose.
  - `hot_vocab.bits` uses tier 1 = corpora counts, tier 2 = extra trees, tier 3 = low ids. Off by default.
    (S2: superseded, the 64K model-derived set + full-head fallback is now the default; see S2 below.)
  - Options: a larger set (64K is ~0.2 ms), model-derived counts (trunk argmax over a big corpus), or a
    full-head fallback when the hot confidence is low.
- **Timing** (graph; eager is +2-8%): extend 1 row + draft(k), 5090, pos 1600, NVFP4.
  - Full head: 0.41 / 0.82 / 1.23 ms for k = 1/2/3. Hot head: 0.155 / 0.31 / 0.46 ms.
  - The full lm_head (0.5 GB of Q8) is ~60% of a step. Exact and share cost the same. Q8 experts are +6%.
- **Pitfalls hit.**
  - `constant(..)` passed inline as an argument needs a typed `let`.
  - 1-D `reduce_*` over axis 0 returns rank 0: reshape to `[1, N]` and reduce axis 1.
  - The `weights.rs` Loader items are now `pub(super)` so `mtp.rs` can reuse them.
- **Lead: merged M1 (mtp, `pkpqruxs`), 2026-12-06.** One `LoadOpts` (engine_mtp.rs) now carries the QSA format too:
  `LoadOpts { qsa, mtp, mtp_experts, hot_vocab }`; `from_env()` is fallible (bad `GROUT_QWEN4_KV` errors);
  `Default` = plain defaults without env (f16/f16, MTP off). `load_with(dir, max_seq, t_max, opts)`;
  `need_bytes(cfg, &opts, ..)` / `fit(cfg, &opts, ..)` count QSA format + MTP state; the fit line shows both and the
  auto cap. CLI: `--kv-dtype/--indexer-dtype/--mtp/--no-mtp` all go into the one LoadOpts; the server uses
  `LoadOpts { qsa, ..Default }` (no MTP: no spec loop yet). M1's mtp.rs was on the pre-B QSA API: its cache is now
  `QsaCache::new(.., MTP_QSA)` = f16 K/V + f16 indexer whatever the trunk's `--kv-dtype` (draft cache not validated
  quantized), and the chained-draft view is `QsaCache::view(tails, len)` (new; clones every format's storage).
  Gates: all qwen4 tests incl. qwen4_mtp, lib 71 + seed checks; g4 graph == eager MTP off, MTP on, MTP on + nvfp4
  KV; f16 KL (MTP off) byte-identical to the pre-merge tip (wt2p, coded, wt16d); M1's example gates on
  mtp_code1536_emu_xnvfp4 reproduce M1's numbers exactly (step-1 top-1 99.94%, KL 1.47e-6, acceptance exact
  0.844/0.568/0.342, share 0.844/0.568/0.370, hot -2.1 pt). jit_seed.json regenerated (59 entries; the server does
  not load MTP, so qwen4_mtp_kernels are not seeded).

### A: chunked-WY GDN prefill + verify rings (2026-12-06, change `myyrpkyz` on `vqrtwopn`)
- **Where the 85 ms/chunk went** (nsys, T=2048, per layer): `gdn_prep` 1.21 ms (one-row CTAs, ~140 GB/s),
  `gdn_scan` 1.17 ms, `gdn_out` 0.41 ms. New 16-row token-blocked `gdn_prep_tb` / `gdn_out_tb` (`gdn_wy.rs`, aligned
  lag tiles via row-offset views of `proj`, occupancy 2): 0.15 + 0.08 ms. They run for t >= 16 only: at t = 1 they
  cost 5.0 + 2.5 µs vs 2.3 + 1.3 µs, so decode keeps the one-row kernels (`GROUT_QWEN4_GDN_TB=0` = all one-row).
- **WY scan** (`gdn_wy_scan`, Auto for t >= 128 = the bench crossover, `GROUT_QWEN4_GDN_WY=0` opt-out,
  `GROUT_QWEN4_GDN_WY_MIN`, `ScanMode` / `gdn_core_mode` for tests): per 64-row chunk and v-head `gdn_wy_chunk`
  builds A = β(KKᵀ)⊙e^{G_i−G_j} (strict lower), (I+A)⁻¹ by forward substitution on the four 16×16 diagonal blocks +
  two block merges, w = Inv(βe^G⊙K), u = Inv(β⊙V); `gdn_wy_state<32>` (32×4 CTAs, sequential over chunks) does
  h_c = S, Δ = u − wS, S = e^{G_63}S + (e^{G_63−G}⊙K)ᵀΔ; `gdn_wy_out<64>` (parallel) o = (e^G⊙Q)h + (QKᵀ⊙M)Δ. All
  matmuls f16 hi/lo 3-term MMA (k fixed scale 4096, others dynamic). g clamped at −80 and split hi/lo (multiple of
  2^-10 + rest) so the prefix sums don't lose ulp(|G|) (S error 2e-5 → 2e-7 at large decays). Sub-batches of 1024
  rows (`GROUT_QWEN4_GDN_WY_SUB`) cap scratch at ~83 MiB. Per-kernel compile options via
  `GROUT_QWEN4_GDN_OPT_<CHUNK|STATE|WOUT|PREP_TB|OUT_TB>=occ[,warps]`.
- **Timing** (`bench_core`, core only, wall incl. sync; scan = sequential scan + TB prep/out): t=128 0.100 / 0.099
  ms, 512 0.342 / 0.265, 1024 0.681 / 0.479, 2048 1.408 / 0.960 (lead's all-one-row path: 2.8 ms). nsys at 2048:
  prep_tb 157 µs, chunk 2×147, state 2×87, wy_out 2×129, out_tb 76 µs. Far from the ≤ 0.5 ms target: the chunk
  kernel is latency-bound (512 CTAs at 255 regs, 1 CTA/SM, ~50 µs each; one v-head per CTA beat two heads sharing
  KKᵀ), and the design moves ~430 MB/layer at f32 (w, u, Δ, h). Next: fuse wy_out into the state kernel's
  neighbourhood or store h/Δ as f16 pairs only where precision allows; bf16 w/u fail the 1e-5 S gate.
- **Full prefill** (`qwen4_bench -p 2048,8192 -n 0 -r 5`, d0, two rounds, load avg 19-31 from other agents, so
  ±5-10%): lead-equivalent (`GROUT_QWEN4_GDN_WY=0 GROUT_QWEN4_GDN_TB=0`) pp2048 5,456 / 5,521, pp8192 5,820 / 5,888;
  TB only (`WY=0`) 6,885 / 6,490, 7,251 / 5,773; default (TB + WY) **6,775 / 7,106, 7,487 / 7,587** t/s, i.e.
  ~373 → ~295 ms per 2048 chunk (−78 ms; the GDN core alone went 30 × 2.8 → 30 × 0.96 ms = −55 ms, the rest is noise
  or L2 effects). An earlier contended run gave scan 11.5K / WY 15.5K pp2048 — compare only within a run.
- **Gates.** G1 (`tests/qwen4_gdn.rs`): WY vs f64 at t ∈ {1, 2, 17, 63, 64, 65, 200, 1000, 2048} o 3.6e-7, S
  2.4e-7, o16 2.1e-4 (scan: 1.9e-7 / 2.0e-7); WY splits vs whole o 1.0e-7, S 1.3e-7; 16K tokens WY vs scan S 1.0e-6,
  o 8.7e-7; edge decay/beta pass. G2 real weights L0/L2 (T=1538 incl. 64 decode steps): scan and WY both rel-L2
  2.43e-4 / 2.66e-4, cos 1.0000000; WY vs scan y 7.5e-6 / 1.7e-5. Full model (`qwen4_kld`, 4K, emu refs): KL(scan
  c2048 ‖ WY c2048) wt2 1.189e-2 / code 8.37e-3 ≤ control KL(scan c2048 ‖ scan c512) 1.263e-2 / 9.95e-3; vs emu ref
  scan 1.138e-2 / 8.92e-3, WY 1.106e-2 / 9.29e-3 (lead's pre-TB build 1.217e-2 / 9.10e-3: routing chaos).
  Forced routing (`qwen4_numerics --tokens 2048 --gdn-a scan --gdn-b wy --force-b a`, wt2): KL(A ‖ B) 4.40e-4,
  top-1 99.02% vs control scan c2048 ‖ scan c512 4.69e-4 / 99.32% (NUMERICS grouped bound 1e-3).
- **`g1_chunk_split_bit_identical` → `g1_chunk_split`:** with TB prep/out for t >= 16 and the one-row kernels
  below, the q/k l2-norm reductions sum in another order: q/k differ by ≤ 3 f32 ulp in split pieces < 16 rows,
  o16 by 1 f16 ulp in 3 of 8M values. v, S and conv stay bit-identical; the test now asserts that plus the ulp
  bounds. (TB at every length would keep bit-identity but costs +3.9 µs/layer at decode.) With WY on (Auto), prefill
  splits were never bit-identical anyway (WY vs scan rounding ~1e-7).
- **Verify rings (`gdn_ring.rs`, Task 2).** `GdnRing { s: [slots·32, 128, 128], conv: [19, 8192] }`, slots = max
  rows + 1 (MTP k=3: 5 slots = 10 MiB/layer; 16-row n-gram: 17 = 34 MiB/layer, 1 GiB over 30 layers). Both rings
  are indexed by `StepParams.pos0` only: the state after p tokens is slot p % slots, conv input of position p is row
  p % 19; `gdn_core_ring` / `gdn_block_ring` (`gdn_prep_ring` + `gdn_scan_ring<32>` storing S after every row +
  `gdn_out`) read pos0/t from `sp` and write slots pos0+1..pos0+t and conv rows pos0..pos0+t−1 (rejected rows are
  overwritten before use). **Commit = `pos0 += accepted` (and `count`) — `gdn_slot` / `conv_len` (words 4/5) are
  not needed;** plain decode through the rings needs no parity (one graph). `ring_load` / `ring_store` convert
  from/to `GdnState` at host-known pos0 (stream-ordered dtod copies). Gate `g1_ring_verify`: random rounds of t ≤ 4
  and ≤ 16 rows with random accept counts and garbage rejected rows, 263 accepted rows each: o16, final S and conv
  bit-identical to one-token plain steps. Not wired into the engine (Phase S lead): it needs one `GdnRing` per GDN
  layer, `ring_load` after each prefill, `ring_store` before the next prefill.
- Pitfalls: cuTile const-generic inference breaks when helper generics share names with `mma`'s M/N/K or each other,
  or with tuple-returning generic helpers (use unique names, single returns); `scan_sum` inside a dynamic `for` makes
  tileiras exit 5 with no message (use a masked reduce); `cargo build --features benchmarks --tests` builds test
  binaries under a different hash than `cargo test --no-run` (I ran a stale binary once).

- **Lead: A (gdn, `myyrpkyz`) rebased onto `vmwkrxlr`, 2026-12-06.** Conflicts only in jit_prewarm (module count -> 15)
  and this file. PDL on gdn.rs (`gdn_prep`, `gdn_scan`, `gdn_out`) and gdn_wy.rs (`gdn_wy_chunk/state/out`,
  `gdn_prep_tb`, `gdn_out_tb`); norm / conv / a_log / dt_bias weights untokened. gdn_ring.rs stays unwired and
  without PDL (Phase S). Decode still runs the one-row kernels (WY needs t >= 128, TB t >= 16). Gates: all qwen4
  tests (gdn 9 + ignored g2/bench), lib 71 + seed checks; g4 graph == eager MTP off, MTP on, PDL off; with
  `GROUT_QWEN4_GDN_WY=0 GROUT_QWEN4_GDN_TB=0` the KL dumps (wt2p, coded, wt16d) are byte-identical to the pre-merge
  tip; PDL on == off byte-identical (wt2p, coded) with the defaults. Defaults (WY + TB) vs pre-merge, mean KL:
  wt2p 1.106e-2 vs 1.217e-2, codep 9.29e-3 vs 9.10e-3 (= A's numbers), wt16p 1.163e-2 vs 1.206e-2, code16p 6.80e-3
  vs 6.49e-3; free-running decode wt2d 1.079e-2 vs 9.02e-3, coded 3.54e-3 vs 4.35e-3, wt16d 1.055e-2 vs 1.066e-2,
  code16d 6.69e-3 vs 7.20e-3: mixed sign, inside A's chunk-size control (scan c2048 vs c512 1.26e-2 / 9.95e-3) =
  noise. jit_seed.json regenerated (65 entries).

### Phase N perf gate (lead, 2026-12-06, quiet machine: no other agents)
Baseline = `oyqmuzol` (pre-N: qwen4_bench, no graphs; `~/.cache/grout-q4/baseline/qwen4_bench`), new = `vzvmmxpm`
(merged tip: StepParams, device sampling, G0/G1 graphs, K's SIMT/fusions, PDL, K.2/K.5, B's QSA, M1 (MTP off), A's WY).
`qwen4_bench`, ABBA (B N N B), one `gpu-run` per process, RTX 5090 with ~2.3 GiB of desktop VRAM. Each cell is
the mean of the arm's runs (individual runs in brackets); tg128 is 128 greedy decode steps after an untimed random
prefill to the depth. pp has 2 ABBA rounds = 4 runs per arm; the cell is the median, the range in brackets.

| test | KV | baseline t/s | new t/s | new/base | target |
|---|---|---:|---:|---:|---|
| tg128 d0 | f16 | 154.1 (151.0, 157.2) | **317.3** (311.1, 323.5) | 2.06x | >= 260 met |
| tg128 @ 4K | f16 | 160.4 (161.3, 159.6) | **291.4** (291.0, 291.9) | 1.82x | |
| tg128 @ 32K | f16 | 153.7 (152.6, 154.9) | **288.8** (285.8, 291.7, 289.5) | 1.88x | >= 230 met |
| tg128 @ 128K | f16 | 136.7 (136.7, 136.8) | **280.0** (281.5, 278.5) | 2.05x | |
| tg128 @ 128K | nvfp4 + fp8 idx | n/a (no formats pre-N) | 271.6 (271.8, 271.4) | | |
| tg128 @ 256K | nvfp4 + fp8 idx | n/a (f16 does not fit) | 259.6 (259.3, 259.9) | | |
| pp2048 | f16 | 6,750 (6,641-10,776) | 9,611 (7,974-13,999) | ~1.4x, noisy | |
| pp16384 | f16 | 7,402 (6,612-10,257) | 9,510 (8,080-11,961) | ~1.3x, noisy | |
| pp65536 | f16 | 8,783 (7,454-10,241) | 8,626 (7,992-10,429) | ~1.0x, noisy | |

- **Decode clears both targets.** It is 1.8-2.1x the baseline and 1.65x llama.cpp's 175 t/s at d0. Decode is now
  nearly flat in depth: 317 (d0), 289 (32K), 280 (128K f16), 260 (256K nvfp4+fp8). The spread between ABBA runs is
  ≤ 4%.
- **pp is not resolvable on this machine.** Random-token prefill reads the 19 GiB of engram tables through the mmap.
  Every process start also streams 20 GiB of weights through the page cache, and the gpu-run scope caps the cache
  at 19 GiB. IO pressure was ~40% "full" during the pp runs.
  - Each arm drifts ±30% between rounds, in the same direction for both arms: e.g. baseline pp2048 was 10.8K in the
    first run and 6.6-6.8K after.
  - The medians favour the new build at 2K/16K (+42%/+28%, in line with A's WY/TB gain on the GDN core) and tie at
    64K. The ranges overlap.
  - A clean pp gate needs the engram rows cached or pinned (or a fixed-token stream) in both arms. Follow-up.
- **Load average.** It was 1.3-10, all from the bench processes themselves (qwen4_bench ~680% CPU in JIT/engram
  threads, btrfs endio kworkers from the mmap reads). Nothing else ran.
- **Peak VRAM, tg128 @ 32K (new, f16).** 22,532 MiB process (nvidia-smi at 5 Hz). Weights 20,804 MiB (memlog), max_seq
  33,792, buffers 1.97 GiB, 5.91 GiB free before buffers.
- **Startup (new grout-server, default 32K, exec → listening).**
  - Warm: 7.99 s, then 6.91 s. The weight read is 5.9-7.3 s; the 44 GB checkpoint never fits the page cache fully.
  - Cold page cache (fadvise DONTNEED on every shard): 8.54 s.
  - The first 8-token reply is done 0.07-0.08 s after listening. Warmup was 0.2-0.4 s: seed/manifest prewarm, ladder
    skipped.
- Logs: `~/.cache/grout-q4/perf/`.

### Checkpoint N follow-up: KV default = NVFP4 + fp8 indexer, auto cap lifted (lead, 2026-12-06)
- **Default.** `QsaFormat::default()` = `QsaFormat::NVFP4_FP8`: NVFP4 K/V, where the chunk's own rows are attended from
  an exact f16 copy (not `:own`), plus fp8 pooled indexer keys. It applies to the CLI, grout-server (`--kv-dtype` /
  `--indexer-dtype` now reach the Qwen4 engine; checked: the default server logs `QSA kv nvfp4, indexer fp8`, and
  `--kv-dtype f16 --indexer-dtype f16` logs `QSA kv f16, indexer f16` and answers), qwen4_bench and qwen4_mtp.
  - f16 and int8 stay selectable through the flags and `GROUT_QWEN4_KV` / `GROUT_QWEN4_INDEXER`.
  - `QsaFormat::resolve_or(kv, ix, fallback)` keeps the env and explicit values and changes only the fallback.
  - Pinned f16 (fallback `QsaFormat::F16`, env still wins): `qwen4_kld` and `qwen4_numerics` (`f16_opts()`), the
    g2/g3 reference tests (`load_engine_fmt(.., true)`), and the qsa tests' f16 baselines.
  - Checked: qwen4_kld's coded dump is byte-identical to before the change.
  - The MTP draft cache stays f16 (`mtp::MTP_QSA`). (S2: now NVFP4 + fp8, see S2 below.)
- **512K needle (CLI greedy, `--max-seq-len 524288`, nvfp4 + fp8).** The haystack is 512,144 prompt tokens of real
  text: wikitext-2 test, then rust_long, then grout_code. Three access-code needles sit at token depths 25.7K /
  256K / 486K (5 / 50 / 95%), and the question comes at the end (`~/.cache/grout-q4/needle/`, `build.py`).
  - Reply: `BLUE: 4817-CRANE / GREEN: 9052-OTTER / RED: 3366-MAPLE`, 3/3 exact.
  - Prefill 4,684 t/s (load avg ~15 from other agents' builds), decode 220 t/s at 512K.
  - The CLI now takes `--prompt @FILE`.
- **64K grout-vs-grout** (ref `qwen4_wt2_64k_grout_f16_c2048_k256`, B's f16 tip), current tip, mean KL:

  | config | mean KL |
  |---|---:|
  | f16 c2048 | 1.054e-2 |
  | nvfp4 + fp8 c2048 | 1.431e-2 |
  | f16 c512 (control) | 1.076e-2 |

  nvfp4 + fp8 is +3.8e-3 over f16; B measured +3.2e-3, and the 4K/16K gaps vs the emu ref are +1.2e-3 / +2.9e-3. The
  gap grows slowly with depth and is in line.
- **Auto cap lifted.** `--max-seq-len auto` = the largest multiple of 1024 (`AUTO_STEP`, was 16K) that fits next to
  the reserve, up to max_position_embeddings (1M).
  - `GROUT_QWEN4_AUTO_CAP` lowers the bound. The fit line says `(auto: the largest that fits)` /
    `(auto, capped at N by GROUT_QWEN4_AUTO_CAP)`. Test: `auto_fit_and_cap`.
  - At 5.07 GiB free after the weights, with the 832 MiB reserve below: f16 143K, int8 270K, nvfp4 473K,
    nvfp4 + fp8 498K. On this desktop (6.07 GiB free) the default picks 685,056.
  - **Contexts past the 512K needle depth are untested.**
- **RESERVE_MB 416 → 832.** At the first uncapped auto pick (756,736) the server OOMed in warmup (`qsa_prep`).
  - GROUT_MEMLOG: warmup now grows +578 MiB (114 prewarmed kernels' modules plus decode-graph instantiation); the boot
    measurement was 130 MiB before graphs, PDL, MTP and WY.
  - At 832: auto 685,056, 385 MiB free after warmup, and a 94.8K-token request adds +2 MiB.
- **Gates.** All qwen4 tests and lib (16 qwen4 incl. ignored), g4 graph == eager with the new default (MTP off and on),
  and g2/g3 (pinned f16). jit_seed.json was regenerated (65 entries, default-format kernels).

### M2: multi-row verify kernels (S.3; 2026-12-06, change `nvppknsp` on `syloxylu`, workspace `grout-q4-verify`)

Everything below is under `GROUT_QWEN4_SIMT_VERIFY` (default `all` when the cuda-oxide PTX is present; `0` / `none`
reverts to the tile path; or a comma list of `q8,hc,moe,inject`). `GROUT_QWEN4_Q8V=tile|fma|mma` forces one dense
family for A/B testing.

**Kernels.** In `oxide-kernels/src/qwen4_verify.rs` (cuda-oxide), host side in `src/qwen4/simt_verify.rs`. The
multi-row kernels are K's one-token kernels with the row folded into the grid, so each row is bit-identical to the
T=1 fused path. Expert dedup is left to L2: the CTAs of one weight block run side by side, so DRAM reads each distinct
expert once.
- **Dense Q8 (`linear_q8_rows`, via `dense::linear_q8` for 2 ≤ t ≤ 16).** Inkling's `gemm_q8_mma` (tensor cores, flat
  in rows) or FMA `gemm_q8_rows`, picked per shape by `q8_rows_choice` (table in its doc comment).
- **`linear_q8_inject_rows`: out_proj + inject epilogue.** `q4v_q8_mma_inj_*`, or `q4v_q8_rows_ld_*` (FMA) at
  1-2 rows: X' = X + inj ⊗ y, with no y and no `hc_inject` launch.
- **`hc_mix_rows`: HC mixer in 2 launches** (`q4v_hc_down_k` split-K, then `q4v_hc_up_mix_k`), via `hc::hc_pre` for
  t > 1. It uses `hc.d` as `[4t, 264]` parts; `hc_rows_fit` gates it, otherwise the tile path runs.
- **`moe_rows`: MoE in 3 launches.**
  - `q4v_router_k`: weights in registers, looped over rows; the last CTA does top-8, one warp per row.
  - `q4v_moe_up_k`: 8 experts + shared per row.
  - `q4v_moe_down_k`: fixed-order combine + inject.
  - Reached via `moe::moe_block` and run_layers (with inject); `moe_rows_fit` gates it.
- **`lm_head_rows`: lm_head into `[rows, ldo]` logits** (`ldo = VOCAB_PAD` for the sampler). FMA up to 4 rows, MMA
  beyond.
- **`sample_rows::RowsSampler`: multi-row device sampler.**
  - Grid (NB, rows) + (rows). Row j samples with the noise position `pos0 + j + 1`, i.e. a plain step's.
  - Presence penalty = the map plus the chunk's drafts `ids[1..=j]`. The map is not updated: the spec loop marks
    accepted tokens.
  - Tokens go to `out[j]` and pinned `host_tok[j]`.
  - cuTile module `qwen4_sample_rows_kernels`: not in `jit_prewarm` / `jit_seed.json` yet (lead).
- **Engine (`engine_verify.rs`).**
  - `head_rows` (final mixer + lm_head over rows 0..t).
  - `bench_verify` (a graph-captured verify block, state restored).
  - `verify_logits`.
  - run_layers: inject fused for 1 < t ≤ 16 (GDN/QSA out_proj, MoE).
- **QSA (`qsa.rs`, B's file; `SHORT_T_MAX = 16`).** Verify-sized chunks (t ≤ 16) now use:
  - split attend (was t ≤ 4);
  - 4-row prep tiles and 1-group pool tiles;
  - own K/V read back from the cache (`own_eff`). With the exact own-chunk copy, 8/16-row NVFP4 blocks differed from
    decode by 1.5e-2 rel-L2.

  Selection stays dtopk for t ≤ 4 and `qsa_topk` above that. Unsplit attend at t = 8 was 213 µs per layer vs 26 µs
  split.

**Exactness.** `tests/qwen4_verify.rs` (6 tests + ignored `verify_chain_timings`) and
`tests/qwen4_qsa.rs::verify_blocks_match_sequential_decode`, all pass:
- **Dense rows, lm_head and inject y** are within 0.9-1.8e-7 of a host f64 reference over the quantized weights, at
  every shape and t. The tile `gemm_q8_rows` is 2.0-2.7e-4 off (it rounds), so tile comparisons are informational
  only. Inject X' is exact from the kernel's own y.
- **HC rows and MoE rows** (ids, weights, router logits, y, X') are bit-identical per row to K's `simt::hc_mix` /
  `simt::moe_fused`. MoE routing equals the tile path's.
- **The row sampler** equals the plain `Sampler` row by row for greedy, full-vocab Gumbel, top-k/p/min-p, and
  presence with drafts, over 2 seeds.
- **QSA blocks of 2/3/4/8/16 rows vs sequential T=1 decode** (f16 and NVFP4 + fp8): bit-identical cache bytes,
  selection and outputs. The other QSA tests all pass.
- **End to end (`qwen4_verify_bench --check R`):** verify row j against plain-decode logits after feeding tokens
  0..=j.
  - The 1-row control is bit-identical.
  - Multi-row blocks differ by 1-8e-2 rel-L2 (random-token blocks; 4 rows at 32K: 5e-2, argmax 4/4; 16 rows at 4K:
    8.1e-2, argmax 15/16). Small kernel-order differences (dense, GDN multi-row) amplify over 40 layers.
  - The pre-existing tile path deviates more: 8.7e-2 at 4 rows, 1.6e-1 / 15/16 at 16.
  - Spec == plain therefore holds token for token only up to near-ties.

**Bug found on the way (affects any code that captures graphs; lead, note for the spec loop).** A per-call
temporary (the verify logits buffer) made the next decode-graph capture fail intermittently with "invalid argument",
each time at a different launch (SIMT GEMV, `gdn_scan`, ...).
- `CUDA_LOG_FILE` showed the real error: `cuMemFreeAsync` of that buffer → "does not refer to an active allocation".
- Cause: cuda-core's `Allocation::drop` defers the free to a completion worker thread (`completion::defer` →
  `free_async` on the allocation's stream). When that lands while the main thread captures the same stream, the
  free fails. The error is recorded on the context and returned by the next launch.
- Fix: no allocations per verify call. `VerifyBufs` (logits `[16, VOCAB_PAD]` + `RowsSampler`) is created once in
  the engine. Rule: never drop a stream-ordered tensor shortly before capturing on its stream.

**Whole verify step** (`examples/qwen4_verify_bench`: embed + 40 layers + head over all rows + the row sampler, graph
replay, nvfp4 + fp8; V(1) = a plain step with the plain head + sampler):

| rows | d4096 before | d4096 now | d32K before | d32K now | now / V(1) at 32K |
|--:|--:|--:|--:|--:|--:|
| 1 | 3.447 | 3.457 | 3.458 | 3.469 | 1.000 |
| 2 | 7.354 | 3.912 | 7.421 | 3.952 | **1.139** |
| 3 | 7.643 | 4.459 | 7.749 | 4.563 | 1.315 |
| 4 | 7.570 | 4.877 | 7.628 | 4.934 | **1.422** |
| 8 | 15.344 | 6.570 | 10.909 | 6.731 | 1.940 |
| 16 | 17.685 | 10.550 | 13.347 | 10.749 | 3.098 |

Times are ms. "Before" is the untouched path (arm `GROUT_QWEN4_SIMT_VERIFY=0`, before the QSA t ≤ 16 change). Targets
are V(2) ≤ 1.15 and V(4) ≤ 1.45: both met at 4K (1.131 / 1.411) and 32K. "Now" at 32K includes the QSA split and
the FMA inject. Graph nodes go from 1098-1218 to 554-577.

**Per chain** (µs/layer, `verify_chain_timings`, L2 not defeated; existing t-row path / verify / rows × T=1 fused):

| chain | 2 | 4 | 8 | 16 |
|---|--:|--:|--:|--:|
| HC mixer | 32.6 / 7.2 / 11.4 | 32.8 / 9.8 / 22.8 | 32.9 / 17.2 / 45.6 | 38.4 / 32.7 / 91.1 |
| out_proj + inject | 14.6 / 7.2 / 13.8 | 14.6 / 8.4 / 27.6 | 16.3 / 8.7 / 55.2 | 17.3 / 13.2 / 110.3 |
| MoE + inject | 43.1 / 26.2 / 39.6 | 55.0 / 43.1 / 79.1 | 81.8 / 75.9 / 158.2 | 124.0 / 129.5 / 316.4 |

**Profile** (nsys, graph nodes, d4096, before the QSA change; µs per step). The remaining t = 4 cost over t = 1:
- MoE up +375 and down +220: distinct experts are about 1.75× at 2 rows and 3× at 4.
- HC +416.
- out_proj inject +164.
- GDN proj MMA +70.

QSA t ≤ 4 is flat in rows on the GPU (55-65 µs per layer at 32K). The linear growth in the eager
`qsa_verify_depth_timings` wall time is host launch cost.

**Open (for the lead / next):**
- MoE at 16 rows is 4% slower than the tile path, but kept for per-row exactness.
- The GDN multi-row path (A's `gdn_ring`) is the lead's to wire.
- jit_seed.json needs the new cuTile variants: `qsa_*` at bt 4 for t ≤ 16, and `sample_rows`.

### Phase S: MTP speculative decoding (lead, 2026-12-06, change `prxqvxsz` on `nvppknsp` (M2), workspace `grout-q4-spec`)
- **Code.**
  - `engine_spec.rs` (child module of `engine.rs`): the spec loop (`generate_spec_streaming`, `decode_spec` for the
    server resume path, `verify_forced` / `verify_commit` for KL and tests), ring mode (`ring_enter` / `ring_leave`),
    verify graphs, the MTP row stash and `SpecStats`.
  - Verify head / selection: with M2's `q8` verify kernels (default with the PTX) `simt_verify::lm_head_rows` at row
    stride `VOCAB_PAD` + `sample_rows::RowsSampler` (persistent buffers in `Spec`); `GROUT_QWEN4_SPEC_ROWS=0` or no
    PTX: the generic `verify::lm_head` + per-row `verify::sample_rows`.
  - `verify.rs`: call sites of the ring verify forward. M2's kernels dispatch inside `dense` / `hc` / `moe`, so these
    reach them unchanged; the ring GDN / QSA arms call `simt_verify::linear_q8_inject_rows` for `t > 1` when
    `inject` is on (M2's `vm.inject`).
  - `draft_policy.rs`: port of Inkling's policy (adaptive k, plain runs + probes, `--deterministic` fixed table).
    Probes cycle the draft depth (`PROBE_KS` = 3, 2, 1, 3, last first) so every window's own cost gets measured
    (with only full-depth probes, k = 1/2 kept the prior shape and the policy under-picked them). `FIXED_MS`
    re-baked with M2's kernels.
  - Rings: `qsa.rs` `qsa_pool_ring` / `qsa_core_ring` / `tail_ring_{new,load,store}` (indexer-key tail ring, 20
    rows); `ple.rs` `ple_conv_ring` / `ple_block_ring` / `ple_ring_{new,load,store}` (conv history ring, 25 rows);
    A's `gdn_ring.rs` for GDN (state slots + conv ring), wired in `run_layers`' ring arms (M2's "wire the GDN ring":
    done here).
  - `sample.rs` `Sampler::launch_with` (explicit presence map / host word).
  - Tools: `examples/qwen4_spec.rs` (greedy / sampled gate on `testdata/spec_prompts.json`, 18 prompts code/chat/
    prose, divergence gap from plain decode's own logits; `--rollback N` exactness test; `--prompts FILE`,
    `testdata/spec_prompts_llama.json` = llama.cpp's bench prompts), `examples/qwen4_spec_dist.rs` (chi-square
    draws, port of `inkling_spec_dist`), `qwen4_kld --mode verify`, `qwen4_bench --spec` (plain vs spec ABBA on real
    text at `-d` depths, `--classes code,prose,chat`; needs `--features benchmarks`).
  - Flags: CLI `--mtp` now speculates (`--no-mtp`, `--deterministic`); server `--mtp` (S2: on by default,
    `--no-mtp` to opt out; warms the spec graphs at startup). Env: `GROUT_QWEN4_SPEC=0` (MTP loaded, no spec),
    `GROUT_QWEN4_SPEC_K=0..3` (fixed depth), `GROUT_QWEN4_SPEC_GRAPH=0` (eager), `GROUT_QWEN4_SPEC_ROWS=0`,
    `GROUT_QWEN4_MTP_SHARE=1` (index share drafts), `GROUT_QWEN4_SPEC_LOG=1` / `_TRACE=1`,
    `GROUT_QWEN4_DETERMINISTIC=1`.
  - `scripts/qwen4_jit_seed.sh` starts the server with `--mtp`, so the seed (94 entries; S2: 90, MTP default) holds the verify / draft /
    extend shapes at k = 0..3: M2's qsa 4-row tiles at t <= 16 and `qwen4_sample_rows_kernels`.
- **Round.** At position P with anchor x_P (MTP rows through P-1 done, draft d_1 in slot 0): draft steps 2..k (graph
  per (k, MTP parity)), sync, host engram gather, verify `[x_P, d_1..d_k]` = t = k+1 rows through the ring forward +
  final mixer + lm_head on every row + per-row device selection (graph per t; one capture serves every position
  because every ring kernel reads positions from the device StepParams), sync, accept n leading matches, commit n+1
  rows (history, QSA len, presence; the rings need nothing), emit y_0..y_n. The MTP rows of the committed positions
  `(H_i, y_i)` go to a stash and run at the start of the next speculative round (one extend over all stashed rows,
  power-of-two chunks, graph per (rows, parity) up to 4 rows), so k = 0 rounds skip the MTP entirely. A stop leaves
  the MTP cache as a chunk would (last row pending), so the server's prefix-cache resume speculates again.
- **Rings / ring mode.** `ring_enter` (after prefill) copies the ping-pong GDN states, QSA ik_tails and PLE history
  into position-indexed rings; `ring_leave` copies back before any other chunk (`forward_chunk`, `graph_step`,
  probes). Rejected rows leave no trace: K/V, pooled keys and the NVFP4 / int8 / fp8 forms are position-indexed and
  rewritten before any read. In ring mode at t = 1 the forward is the plain decode kernels, so k = 0 is bit-identical
  to plain decode.
- **Sampling (T > 0).** Point-mass drafts: row i draws y_i with plain decoding's noise (key = position) over the
  filtered distribution and accepts iff y_i == d_{i+1}: exact rejection sampling. Presence: row i sees the map plus
  d_1..d_i (M2's sampler reads `ids`; the generic path a scratch copy each row's pick lands in); the real map gets
  the emitted tokens at commit.
- **Gates on `nvppknsp` (M2 kernels on, the default; RTX 5090, 18 prompts x 256 tokens, thinking off).**
  - k = 0 == plain greedy: **18/18 byte-identical** (nvfp4+fp8; f16 18/18 on the generic build).
  - Rollback exactness (`--rollback 128`; A = [x, junk x3] commit 1, B = [x_i..x_i+3] commit 1, C = commit 1..4
    cycling, row logits hashed): **0 mismatches of 2304 positions**, nvfp4+fp8 and f16.
  - M2's `tests/qwen4_verify.rs`: 6 pass.
  - MTP greedy (k = 3) vs plain greedy: 1/18 identical. 16 divergences pick plain's rank-2 token, one rank 3; gaps
    0.005-2.7 (median ~0.35; generic verify kernels: 0.02-1.2). Not state corruption (rollback test), verify path
    numerics (multi-row Q8 / MoE / HC kernels vs the t = 1 SIMT kernels):
  - KL vs the fp32 emu reference (f16 KV, 1024 positions from 2048, 4-row verify chunks): M2 verify **6.58e-3 /
    1.096e-2** (code / wt2), top-1 96.88 / 95.22%; generic verify 7.19e-3 / 8.86e-3; decode 7.51e-3 / 1.08e-2.
    Gate (<= decode x 1.1): pass (wt2 1.015x).
  - Acceptance, greedy, k = 3 (cumulative per depth): code **0.943/0.569/0.218** (conditional 0.943/0.603/0.383),
    chat 0.743/0.368/0.116, prose 0.582/0.194/0.049. Gate 0.85/0.65: depth 1 passes on code; depth 2 is **unreachable** (gate S: noted, not required; the
    reference itself is 0.94/0.60/0.37 chained; M1's teacher-forced code numbers 0.844/0.568/0.342).
  - `--deterministic` (CLI, `--mtp --sample` T 0.7 top-k 20, 200 tokens, two processes): identical output.
  - MTP off: CLI output byte-identical to a `syloxylu` build (greedy and T = 1 top-k 20 seed 5, 300 tokens); g4
    graph == eager 0 / 256 mismatching steps with the MTP off and on (checked on the generic build).
  - Chi-square (`qwen4_spec_dist`, k = 3, nvfp4+fp8, first 8 tokens, `scripts/spec_dist_chi2.py`; superseded as
    the gate by the 18-prompt set, "Gate S" below):
    - T = 1 free prose, full vocab, 2000 + 2000 draws: p 0.52-0.94, joint p 0.48, **pass**; paired same-seed
      plain == spec 91/100 through 8 tokens. T = 1 + presence 1.5 (300 draws): pass, joint p 0.40.
    - Chat, T 0.7 / top-k 20 / top-p 0.8 / presence 1.5: **fails with M2's kernels** (positions 5-8 p < 1e-3,
      paired 67/100), **passes with `GROUT_QWEN4_SIMT_VERIFY=0`** (p 0.48-0.91, paired 99/100; and it passed on
      the generic build: p >= 0.16). Same failure with M2's sampler off (`GROUT_QWEN4_SPEC_ROWS=0`), without
      presence, and without top-p, so it is the trunk kernels' numerics, not the selection: this prompt's first 4
      tokens are near-deterministic, so all draws share one or two prefixes, and at that prefix the M2 verify logits
      differ from decode enough to move ~6 points of probability (pos 7: plain 9% vs spec 3% for one token). An
      exact test of the sampler needs the verify and decode logits to agree; this one isolates a numerics gap.
      Bisect (300 draws each, one `GROUT_QWEN4_SIMT_VERIFY` switch at a time): `q8`, `hc`, `moe` and `inject` alone
      each fail at position 7 (p < 1e-3, paired 67-91/100), and so does `all` at k = 1 (t = 2). Every M2 kernel
      moves this one prefix; the rollback test shows verify rows are bit-identical whatever their position in the
      chunk, so nothing leaks between rows. Next: dump decode vs verify logits at that prefix (max |dlogit|, top-p
      set, MoE routing / QSA selection flips) to tell a fragile tie from a kernel that is systematically further
      from decode (the greedy gaps grew too: max 2.7 vs 1.2 on the generic path), and add a chi-square prompt with
      diverse prefixes so one prefix cannot dominate.
- **Speed on `nvppknsp`, M2 kernels.** Per-round costs at d0 (ms, draft + verify): k0 3.3 (= plain), k1 0.44 +
  3.97, k2 0.99 + 4.47, k3 1.33 + 4.93 (generic verify was 7.5-7.9 for every k).
  - `qwen4_bench --spec -n 256 -r 2` (ABBA, code = repo Rust sources + a CSV task, prose = notes + a story task;
    policy = re-baked `FIXED_MS`, a separate run, so plain is the range of both runs):

    | test | plain t/s | spec policy | spec k = 3 |
    |---|--:|--:|--:|
    | code d0 | 317.0-319.8 | **448.9 (1.42x)**, 1.98 tok/round | 446.4 (1.40x) |
    | prose d0 | 312.6-321.4 | **380.3 (1.22x)**, 1.71 | 290.0 (0.90x) |
    | code d4K | 277.6-283.7 | **390.9 (1.41x)**, 2.01 | 372.3 (1.32x) |
    | prose d4K | 278.3-284.6 | **327.2 (1.18x)**, 1.64 | 270.4 (0.95x) |
    | code d32K | 281.4-282.6 | **402.6 (1.43x)**, 2.02 | 389.0 (1.38x) |
    | prose d32K | 282.1-282.7 | **313.6 (1.11x)**, 1.61 | 267.3 (0.95x) |

    Policy before the `FIXED_MS` re-bake (generic-kernel prior shape): code 1.37 / 1.41 / 1.50x, prose 0.96 /
    1.15 / 1.16x at d0 / 4K / 32K.
  - 18-prompt gate, k = 3, geomean: code 1.34x (414 vs 309 t/s), chat 1.11x, prose 0.90x.
  - Like-for-like with the llama.cpp baseline (`~/.cache/llama.cpp/bench/server_spec.py` prompts: red-black tree code,
    printing-press essay; thinking off, greedy, 512 tokens, 3 reps, 32K context; engine-level, `qwen4_spec --prompts
    src/qwen4/testdata/spec_prompts_llama.json -n 512 --no-gap`). Draft acceptance = accepted / verified drafts
    (llama's `draft_n_accepted / draft_n`):

    | | code t/s | code acc | prose t/s | prose acc |
    |---|--:|--:|--:|--:|
    | grout plain | 317-320 | | 315-319 | |
    | grout k = 2 (M2) | **460.3 (1.44x)** | 0.781 | 348.9 (1.09x) | 0.444 |
    | grout k = 3 (M2) | 441.5 (1.39x) | 0.604 | 316.9 (1.00x) | 0.323 |
    | grout policy (M2) | **457.5 (1.46x)** | 0.894 | **361.7 (1.16x)** | 0.613 |
    | grout policy, old prior (M2) | 389.4 (1.23x) | | 349.3 (1.11x) | |
    | grout k = 3, generic verify | 325.7 | 0.647 | 221.8 | 0.329 |
    | llama.cpp plain | 211 | | 211 | |
    | llama.cpp n1 / n2 / n3 | 271 / 298 / 305 | 0.94 / 0.76 / 0.64 | 239 / 238 / 223 | 0.66 / 0.48 / 0.35 |

    Same draft acceptance as llama.cpp at every depth (the MTP layer matches). grout spec beats llama.cpp's best by
    1.5x on code (460 vs 305) and 1.46x on prose (349 vs 239).
  - Generic verify kernels (`GROUT_QWEN4_SIMT_VERIFY=0`, or no PTX): spec is 0.97-1.00x on code and the policy
    0.89-0.93x on prose (bench numbers before the rebase onto M2); the spec path only pays with M2's kernels.
- **Server.** `grout-server --mtp` (two-turn smoke on the generic build: greedy code request, then a streamed T 0.7
  follow-up resumed from the prefix cache): both answer; the resumed request speculates (1.83 tok/round).
- **Policy notes.** Rounds that flush more MTP rows than a round commits (a probe after a plain run) do not update
  the cost model. The first flush of each size in a process pays its JIT (12-24 ms probe rounds); later ones cost a
  normal round. The plain-run length survives `new_request`; it doubles while probes lose and resets when one wins.
- **Open.**
  1. Speed gate (>= 1.35x code, never < 1.0x prose): **met with the policy** (code 1.41-1.46x, prose 1.11-1.22x,
     bench and llama prompts); fixed k = 3 is 0.90-0.95x on prose. Target 350 t/s at d0: met (449-458 code, 362-380
     prose). The policy now mostly picks k = 1-2 (M2's k = 1 round is 4.4 ms vs 3.3 plain).
  2. Chat chi-square with M2's kernels (above): verify numerics vs decode at one prefix; for M2 to chase (bisect
     above). T = 1 (with and without presence) passes on M2.
  3. Done 2026-12-06 (gated verify, below) except device-side accept / commit.
  4. Depth-2 acceptance gate (0.65) is above what the MTP layer gives on the reference itself.
  5. n-gram drafting is not ported.

### M2: verify sampling correctness (2026-12-06, on `prxqvxsz`, workspace `grout-q4-verify`)

**Root cause.** It is numerical drift, not a broken kernel, and the generic path has the same problem. Any
verify-row summation order that differs from plain decode's (M2's MMA / FMA dense rows ~1e-7 relative; the cuTile
chain ~2e-4) is amplified along the forward:
- NVFP4 K/V rounding flips (first QSA layer: 1e-5 → 1e-3);
- MoE routing near-ties (one-row jumps to 2-8e-2 rel-L2 of X; e.g. L33 MLP, row 2 of the fox prefix);
- at the end, the top-p / top-k cutoffs, which drop or admit whole tokens.

The fox prompt failed with M2's kernels and passed with the generic path by luck of the prefix. On a diverse prompt
set **both fail** (see the before table).
- Tools: `examples/qwen4_spec_drift.rs` (ring verify vs plain decode logits along a trajectory, `--plan t:c`
  rollback emulation, TV under the dist filters) and `examples/qwen4_spec_layers.rs` (X after every half, decode
  vs one multi-row chunk; `--router`, `--force-routing`, `--pre-rows`).
- Fox branch-2 prefix (`11179 11129 430 279`, spec sequence = verify 4 commit 2, then row 1):
  - M2 kernels: TV 0.289; the 38813 / 6797 top-2 swap by 0.5 logits.
  - Generic: TV 0.016 here, but TV 0.159 at row 0 of the night-market prompt (p17), where M2's is the same.
- Per family on real layers (`qwen4_spec_layers`):
  - HC and MoE rows were bit-identical already.
  - Dense Q8 rows (MMA / FMA) and `linear_f16` (cuTile / cuBLAS at t rows: QSA indexer, PLE key / value) were the
    only non-identical pieces. With both made exact, X after all 80 halves and the logits are **bit-identical**
    (rel-L2 0) to decode, and the ring verify too (`qwen4_spec_drift`: 24/24 fox rows, the rollback plan, p17).

**Fix (default).**
- Dense Q8 rows run the T = 1 GEMV's arithmetic. `q4v_gemv_q8_rows_*` and `q4v_gemv_q8_inject_rows_*` run
  `row_dot` / `group_sum` per lane, 1/2/4 tokens per weight load (`_x{1,2,4}`), over the same LPR / NB as
  `simt::q8_choice`; the CTA size and tokens per CTA are free (`exact_cfg` table). These cover `linear_q8` (2..16
  rows), the out_proj / o_proj inject and the lm_head.
- `dense::linear_f16` at 2..16 rows runs `engine::gemv_f16` once per row.
- `GROUT_QWEN4_Q8V=fast` restores the old MMA / FMA choice; `t1` runs one T = 1 launch per row.
- Test `exact_rows_bit_identical_to_one_token` checks every Qwen4 shape (incl. the lm_head) and the inject at
  t = 2/3/4/16. `exact_rows_timings` (ignored) sweeps the tokens / warps per CTA.

**After the fix** (nvfp4+fp8, k = 3 for the dist runs; default policy for the gate):

| check | before (M2 kernels) | before (generic) | after |
| --- | --- | --- | --- |
| fox chat chi-square, T 0.7 / k20 / p0.8 / pres 1.5, 300 draws | p 2e-15 (pos 7), paired 67/100 | pass, paired 99/100 | p 0.48-0.97, paired **100/100** |
| 18-prompt set (`--prompts spec_prompts.json`), 200 draws each, 59 position tests | 18 with p < 0.01, min p 3e-27 | 16 with p < 0.01, min p 7e-15 | **0** with p < 0.01 (5 below 0.05, 3.0 expected), min p 0.013, Bonferroni 0.75 |
| paired same-seed plain == spec, 18 x 50 | 20-50 / 50 | 32-50 / 50 | **50/50 on all 18** |
| MTP greedy == plain greedy (`qwen4_spec`, 18 x 256) | 1/18 | - | **18/18 identical** |
| rollback (`--rollback 128`) | 0 mismatches | | 0 mismatches |
| KL vs fp32 emu ref, f16 KV (KL tools pin it), 1024 pos from 2048, 4-row verify (code / wt2) | 6.58e-3 / 1.096e-2 (lead; generic 7.19e-3 / 8.86e-3) | | **7.512e-3 / 1.079e-2 = decode exactly** (decode 7.512e-3 / 1.079e-2) |

- Cost, V(r) at d4096 (ms; fast in brackets): 1 row 3.47; 2 rows 3.93, 1.132x [1.133]; 4 rows 5.08, 1.463x
  [1.414]; 8 rows 8.15, 2.35x [1.90]; 16 rows 14.7, 4.23x [3.05].
- Spec speed (`qwen4_spec`, policy): code 1.44x, chat 1.32x, prose 1.19x geomean; verify 3.9 ms/round, mostly k = 1.
- Where the 4-row extra goes (`exact_rows_timings`, µs at t = 4, exact vs fast):
  - GDN proj 19.8 vs 18.4;
  - QSA proj 16.4 vs 14.0;
  - out_proj 7.5 vs 8.2;
  - shared gate_up 3.1 vs 3.5;
  - lm_head 311 vs 309.
- At 8-16 rows (n-gram) exactness costs more: these kernels re-read weights per token group of 4.
- The KL rows give the same numbers in verify and decode mode: they are the same computation now.

**Open.**
- V(4) 1.463 is just over the 1.45 target. A 4-token-per-lane variant of the GDN / QSA proj (x4 at more warps)
  or an LPR-16 T=1 GEMV for those shapes (it would change decode's bits too) are the next options.
- 8-16 rows: XR = 8 variants (register pressure) if n-gram lands.
- jit_seed / prewarm: no new cuTile kernels (the exact kernels are cuda-oxide PTX; `gemv_f16` is decode's).

### Phase S follow-up: gated verify, one sync per round (lead, 2026-12-06, change on top of `prxqvxsz`)
- **Server smoke (`--mtp`, merged stack):** two-turn resume (445 cached), T 0.7 chat, and a pi session (write + run
  fib.py, 3 requests with tool calls, prefix cache reused) all correct. Server t/s (gated build): 421 / 459 / 358 on
  the chat requests, 437-451 on pi's turns; 1.73-2.64 tok/round.
- **Where a round's time went (nsys, k = 1, one code prompt):** 4.40 ms per round, 248 us of it GPU idle: 144 us
  between the draft and the verify (sync, engram gather, uploads, 33 us `cuGraphLaunch` of the verify graph), 45 us
  after the verify (host accept / commit). The engram gather is page faults on the mapped table: 355 us mean for 4
  tokens at k = 3 (16 random rows per token, rejected drafts included).
- **Gated verify** (`engine_spec.rs` `spec_round`): the verify is split into V0 (embed + layer 0, no engram input)
  and V1 (PLE + layers 1.. + head + selection), one graph each per t. A round enqueues everything at once: MTP flush,
  draft graph, anchor H2D + drafts D2D into `b.ids`, V0, `cuStreamWaitValue32` on a mapped host word (`Gate`), the
  engram H2D, V1. The host gathers each token's engram rows as soon as it is known (anchor first; d_1 after the
  flush's event; d_2.. by polling their mapped draft words, pre-set to -1) and then opens the gate; one stream sync
  per round. Pitfalls: graph capture syncs the stream, so both halves are captured before the gate wait is enqueued
  (the first version hung on its first capture); a flush of several extend chunks writes draft slot 0 once per
  chunk, so d_1 waits for an event, not the word. Eager mode (`GROUT_QWEN4_SPEC_GRAPH=0`) stays ungated.
  `GROUT_QWEN4_SPEC_TRACE=2` prints gather timings.
- **Gates:** k = 0 == plain 18/18; rollback 0 / 2304 (nvfp4+fp8 and f16); k = 3 outputs identical to the ungated
  build (same divergence points on all 18 prompts); g4 graph == eager 0 / 256 with MTP off and on; MTP-off CLI
  byte-identical to `prxqvxsz` (greedy and T = 1 top-k 20 seed 5).
- **Speed:** GPU idle per k = 1 round 248 -> ~110 us; verify ms/round (host view) 5.2 -> 4.6 at k = 3.
  - 18-prompt gate, fixed k = 3: code 414 -> 440 t/s (1.44x), chat 342 -> 367, prose 279 -> 304 (1.00x).
  - llama prompts, policy: code 457.5 -> 459.6 (1.47x), prose 361.7 -> 375.6 (1.20x).
  - `qwen4_bench --spec`, policy:

    | test | plain t/s | spec | before |
    |---|--:|--:|--:|
    | code d0 | 320.5 | 456.8 (1.43x) | 448.9 |
    | prose d0 | 320.7 | 378.4 (1.18x) | 380.3 |
    | code d4K | 284.3 | 399.1 (1.40x) | 390.9 |
    | prose d4K | 284.0 | 333.3 (1.17x) | 327.2 |
    | code d32K | 282.9 | 418.5 (1.48x) | 402.6 |
    | prose d32K | 279.8 | 333.4 (1.19x) | 313.6 |
- **Device-side accept / commit: not done.** The host needs n to enqueue the next round (the MTP extend's row count
  is n + 1 and its graph is per row count), so a device accept would only move the host's compare loop. What is
  left after the verify is ~40 us per k = 1 round (stash copies, MTP StepParams, extend launch; ~1%). Removing it
  needs the next round enqueued before n is known: conditional graph nodes (SWITCH on n), or an MTP tail ring so a
  fixed-shape extend over all t rows can run with junk past n (as the trunk rings do).
- **Left at the gate:** at k = 3 the last draft's gather (cold rows, ~140 us) still outlasts V0 (~90 us) by ~100-250
  us per round. Options: the hot vocabulary's rows pinned / prefetched, or V0 extended to layer 1's GDN part.
- **Draft cost:** the full-vocab draft head is ~60% of an MTP step (0.41 vs 0.155 ms with M1's hot head, which
  cost 2-8 pt acceptance); the policy now mostly picks k = 1-2, so a cheaper head would pay directly.

### Gate S (lead, 2026-12-06, combined stack `nvppknsp` -> `prxqvxsz` -> `nnwtsnoo` -> `rsnvpyst`)
Run once on the combined stack (nvfp4+fp8 KV unless noted, RTX 5090, `~/.cache/grout-q4/spec/gateS/`).

| gate | result |
|---|---|
| k = 0 == plain greedy, 18 prompts x 128 | **pass** 18/18 byte-identical |
| MTP greedy == plain greedy, 18 x 256 | **pass** 18/18 byte-identical (policy; fixed k = 3; policy with f16 KV) |
| Rollback (`--rollback 128`) | **pass** 0 / 2304 mismatches, nvfp4+fp8 and f16 |
| Chi-square, **18-prompt set** (`qwen4_spec_dist --prompts src/qwen4/testdata/spec_prompts.json -n 200 --paired 50`, pooled `spec_dist_chi2.py`) | **pass**. T = 1: 117 tests, 6 below 0.05 (5.9 expected), 0 below 0.01, min p 0.032, Bonferroni 1.0. Chat T 0.7 / top-k 20 / top-p 0.8 / presence 1.5: 59 tests, 5 below 0.05 (3.0 expected), 0 below 0.01, min p 0.013, Bonferroni 0.75. Same-seed plain == spec 50/50 through 8 tokens on all 18 prompts, both settings |
| KL verify <= decode x 1.1 (f16 KV, 1024 pos from 2048) | **pass**: verify 7.512e-3 / 1.079e-2 (code / wt2) = decode exactly |
| g4 graph == eager | **pass** 0 / 256, MTP off and on |
| MTP off byte-identical | **pass**: CLI output identical to a `syloxylu` build (greedy; T = 1 top-k 20 top-p 0.95 seed 5; 300 tokens) |
| Speed >= 1.35x code, never < 1.0x prose (policy) | **pass**. `qwen4_bench --spec`: code 452.6 / 411.5 / 415.6 t/s (1.41 / 1.44 / 1.48x) and prose 387.1 / 362.7 / 349.2 (1.21 / 1.28 / 1.24x) at d0 / 4K / 32K vs plain 320 / 285 / 281. 18-prompt gate: code 1.52x, chat 1.38x, prose 1.27x geomean. llama.cpp prompts: code 464.5 t/s (1.48x), prose 398.7 (1.27x) vs llama.cpp's best MTP 305 / 239 |
| Acceptance 0.85 / 0.65 at depths 1 / 2 | depth 1 **pass** on code (0.94); depth 2 **unreachable**: the reference MTP itself gives 0.60 chained (ours 0.57-0.60 on code), so it is noted, not gated |
| Server `--mtp` smoke | **pass**: two-turn resume (374 cached), T 0.7 chat, pi session with tool calls (fib.py, sum 986, prefix cache reused); 378-439 t/s |

- The chi-square gate is the 18-prompt set (pooled tests, Bonferroni); the single fox prompt is no longer the gate
  (with near-deterministic early tokens one prefix decided it).
- Since `nnwtsnoo` every verify row is bit-identical to plain decode, so MTP output equals plain output and the
  policy's picks cannot change the text.

### llama.cpp local baseline (2026-12-06)
- GGUF: `unsloth/Qwen4-35B-A3B-GGUF` @ `85a51187`, UD-Q4_K_XL (shard 1 = 24.7 GB model + built-in MTP head; shard 2 =
  11.5 GB IQ4_NL engram, mmap'd on CPU, lazy row reads), `../hf_models/qwen4_35b_a3b_gguf/`. GGUF arch `qwen4exp`.
- llama.cpp b13032 = `845648f8a0a74c018feeb2209df046b16cb7522a` (Qwen4 = PR #33626), CUDA 13.5, `120a-real`, Release,
  `~/.cache/llama.cpp/src/build`. The mise (9544) and `~/src/llama_unsloth` (b12588) builds predate Qwen4.
- Flags (Unsloth's): `-ngl 99 -fa on -lm mmap -lzm on -ot per_layer_token_embd=CPU`, b 2048 / ub 512, 8 threads, KV f16
  unless noted. llama-bench, one gpu-run per process, desktop holding ~5.5 GiB of VRAM. Logs: `~/.cache/llama.cpp/bench/logs/`.

| test | KV | llama.cpp t/s | grout t/s (Phase N gate) | grout/llama |
|---|---|---:|---:|---:|
| tg128 d0 | f16 | 211 steady (5-rep mean 204 ± 15; rep 1 cold 192) | 317.3 | 1.50x |
| tg128 @ 4K | f16 | 205.5 ± 0.7 | 291.4 | 1.42x |
| tg128 @ 32K | f16 | 196.2 ± 2.5 | 288.8 | 1.47x |
| tg128 @ 32K | q8_0 | 170.8 ± 1.2 | | |
| tg128 @ 64K | f16 | 186.0 ± 0.5 | | |
| tg128 @ 128K | q8_0 | 120.7 ± 0.5 | 280.0 (f16) / 271.6 (nvfp4+fp8) | 2.3x |
| tg128 @ 128K | f16 | OOM (needs ~0.3 GiB more with 5.5 GiB desktop) | 280.0 | |
| pp2048 | f16 | 8,449 ± 68 | 9,611 (noisy) | ~1.14x |
| pp16384 | f16 | 9,052 ± 276 | 9,510 (noisy) | ~1.05x |

MTP (llama-server `--spec-type draft-mtp --spec-draft-n-max N`, `-c 32768 -np 1 --reasoning off`, greedy, 512 tokens,
mean of 2 warm reps; code = red-black tree prompt, prose = printing-press essay):

| n-max | code t/s | prose t/s | accept code / prose | Unsloth page |
|---|---:|---:|---|---|
| 0 | 204.9 | 202.8 | | 174.9 / 168.6 |
| 1 | 270.9 | 239.0 | 0.94 / 0.66 | 224.0 / 205.3 |
| 2 | 298.1 | 238.1 | 0.76 / 0.48 | |
| 3 | 305.4 | 223.4 | 0.64 / 0.35 | 221.2 / 174.9 |

- Current llama.cpp is ~20% faster than Unsloth's published 5090 numbers (their page gives no depth/prompt/commit).
  Grout's plain-decode lead is 1.42-1.50x at <= 32K (not 1.65x vs 175) and 2.3x at 128K.
- llama.cpp MTP n-max 3 on code (305) ~= grout plain d0 (317); grout MTP must beat ~305 code / ~239 prose.
- llama.cpp decode falls 12% by 64K (f16); q8_0 KV costs 13% at 32K; 128K f16 does not fit next to a 5.5 GiB desktop.
- VRAM: weights 22,724 MiB; KV f16 ~1.6 GiB per 64K (q8_0 ~0.85); RS 63 MiB; compute 526-572 MiB; whole-GPU peak
  incl. desktop 29.1 GiB (d0) to 31.4 GiB (128K q8_0); server MTP @ 32K ctx 31.0 GiB.
- Decode insensitive to host load (4K: 205.9 at load 11, 205.5 at ~5). One unexplained hang before weight upload at
  d=64K (62 min, killed by coordinator); not reproducible, reruns took 28-32 s; runs now use a GPU-context watchdog.
- llama.cpp prefill is steadier (±1-3%) than grout's pp numbers; its engram is IQ4_NL (11 GB) vs grout's FP8 (19 GiB).

### G: prefix snapshots (F.2; 2026-12-06, change `pwsqrpsk` on `kvvrplss`, workspace `grout-q4-snap`)
- **Engine** (`engine_snap.rs`, child of `engine.rs`): `snapshot(pin)`, `restore(pos)`, `prefill_prompt(ids, marks)`,
  `resume_point(ids)` / `plan_resume` (pure), `snapshot_positions`, `pinned_snapshot`, `staged_snapshot`.
  - A snapshot = the current-parity half of every ping-pong state: 30 × GDN `S` + conv, 10 × QSA `ik_tail`, PLE
    `gvn` history, the last row's logits (`logits_pad`, so a snapshot at a prompt's end samples without a feed), MTP
    `pending` + its cache's `ik_tail`; host: parity, MTP len / cache len / cache parity / stale, `StepParams`
    pos0/t/count (the sampling noise key). 64.4 MiB with MTP. QSA K/V, pooled keys and the MTP K/V are
    position-indexed (no backup); engram depends on `history` only.
  - Copies: `snapshot` = ~75 D2D copies into one device staging buffer on the engine stream, then one D2H into a
    pinned slot on a side stream (overlaps what follows). The staging buffer keeps the most recent snapshot on the
    device: restoring it is D2D, anything else H2D from its slot (main stream waits on the slot's D2H event). A new
    snapshot waits for the previous D2H out of staging. Host time: restore 0.1-0.2 ms (stream-ordered).
  - Chain invariant: every kept snapshot is a prefix of `history` whose K/V rows were not rewritten since; `restore(p)`
    drops snapshots past `p`, `reset` drops all. LRU over ≤ `max` (default 6, `GROUT_QWEN4_SNAPSHOTS`), one pinned.
  - `restore` leaves graph mode, drops ring mode (`ring_reset`: the next verify reloads the rings from the restored
    halves), sets every `cur` / `len`, truncates `history`, resets `gs.dev_pos` / `spec_g0`. Decode graphs, verify /
    extend / draft graphs are position- and parity-independent, so none is recaptured.
  - `prefill_prompt`: append / restore / reset, then eager chunks only (`feed_eager`: a 1-token tail through the decode
    graphs would leave the MTP layer stale), cut at each mark past the resume point (pinned only at ≥ 512 tokens, as
    Inkling) and every 8192 fed tokens of a long segment (`GROUT_QWEN4_SNAP_EVERY`; a multiple of every chunk size, so
    chunk boundaries don't move) when ≥ 4096 more follow. Does not touch pending per-prompt inputs (images: V).
  - `LoadOpts::snapshots` (default 0; the fit check adds the staging buffer). grout-server: 6 with the prefix cache.
- **Server** (`qwen_worker.rs`): `plan(history, snaps, ...)` keeps the splice; else `plan_resume`. Marks
  (`snap_marks`): end of the leading system messages (pinned: new sessions of an agent client restore there) and the
  start of the generation prompt (the last `<|im_start|>`): retries, aborted turns (pi drops the aborted reply and
  appends user messages), re-rendered replies and stop-string replies all diverge after it. Cost: the 5-token
  generation prompt runs as its own eager chunk. Logs the restore in the divergence line; `GROUT_QWEN4_SNAP_LOG=1`
  prints the per-request snapshot line. Warmup runs one prompt + its regenerate through the snapshot path.
- **Tests** (`tests/qwen4_snap.rs`, `#[ignore]`, nvfp4 + fp8 KV, MTP off and on, deterministic policy): restore then
  continue vs the same feeds from an empty cache, logits bits + 40-token replies: **all pass** (api: after graph decode
  and spec decode, device and host restores, seeded T=1, restore + feed; sessions: regenerate greedy / seeded,
  edit turn 2's user message (restores turn 1's mark), branch back, branch regenerate, new session (pinned prefix),
  interior 8K snapshot of a 15K prompt). "Same feeds": chunk boundaries change prefill numerics, so the reference
  replays the restored state's segments; restore itself is exact.
- **Agent replay** (`scripts/agent_replay.sh` with Qwen4, `--mtp`, 65536 ctx, chunk 2048, T=1; s1 = 40K-token agent
  session with a retry every 4 turns and an abort + steer every 5; s2 = a new session with the same system prompt +
  tools; driver `~/.cache/grout-q4/snap/replay.sh on|off`, logs `~/.cache/grout-q4/snap/replay_{on,off}/`; off =
  same build with `GROUT_QWEN4_SNAPSHOTS=0` = the old append-only behaviour):

  | | snapshots off | snapshots on |
  |---|---:|---:|
  | s1 prefilled tokens / TTFT sum / wall | 102,277 / 16.21 s / 29.97 s | 34,302 / 6.06 s / 17.82 s |
  | s1 event turns (2 retries + 1 abort): prefilled / TTFT | 72,613 / 10.81 s | 31 / 0.06 s |
  | retry at 20K / 28K (TTFT) | 3.07 s / 4.19 s (full re-prefill) | 0.01 s / 0.01 s (4 tokens after the turn mark) |
  | abort + steer at ~20-24K | 3.55 s (full re-prefill) | 0.04 s (23 tokens) |
  | s2 new session, turn 0 (4,580-token prompt) | 0.62 s (4,580 fed) | 0.04 s (71 fed, pinned 4,509) |

  Replies differ between the runs (T=1 on different prefill paths), so the conversations drift; retried replies
  reproduce the original exactly (same seed, same length). Ordinary append turns: unchanged within noise (the
  separate 4-5-token generation-prompt chunk costs ~6 ms; restore host time 0.1-0.5 ms). Device memory +64 MiB
  (staging), warm free 3.00 → 2.94 GiB. No planned-vs-engine resume mismatches.
- Not done / follow-ups: no snapshot across a compaction that rewrites the system prompt (diverges before the
  pinned mark: full re-prefill, inherent); snapshots past a restore point are dropped (K/V rewritten), so a branch
  back restores the common prefix, not the old branch's end; the vision agent must keep pending images across the
  `reset()` inside `prefill_prompt` and skip cached images via `resume_point(ids).cached()`.

### V: image input (F.1; 2026-12-06, change `qtmturps` on `pwsqrpsk` (G), workspace `grout-q4-vision`)
- **Reference** (`scripts/qwen4_vision_reference.py`, fp32 transformers, `@torch.no_grad()`; dumps under
  `hf_models/qwen4_ref/`): vision rope theta confirmed 10000 (`{'rope_theta': 10000.0, 'rope_type': 'axial'}`); text
  M-RoPE theta 1e7, interleaved `mrope_section` [11, 11, 10] (j % 3 == 1 and j < 33 → H, j % 3 == 2 and j < 30 → W,
  else T). Qwen3-VL-style tower: 27 pre-LN blocks, 1152 hidden, 16 × 72 heads, gelu_tanh MLP 4304, learned 48×48
  pos_embed (bilinear align_corners, 4 taps), 2D axial NeoX rope; merger LN → [N, 4608] → fc1 + erf GELU → fc2 →
  2048. No deepstack.
- **Preprocessing** (`vision.rs`): smart_resize factor 32 (Python round), min 65536 px, max = min(16.7M, max_tokens
  × 1024); CatmullRom resize, alpha on white, (v − 127.5) / 127.5, merge-block patch order. Bit-exact vs the
  reference on both test images.
- **Encoder** (`vision_encoder.rs`): f16 weights (bf16 → f16 with a range check, 1.27 GiB incl. activations for
  1024-token images, loads in 1.4-3.6 s), cuBLAS GEMMs (qkv / fc1 in 1024-row chunks) + 4 small cuTile kernels
  (`vis_ln`, `vis_bias_act`, `vis_add`, `vis_rope`). Attention = `fmha_prefill_causal_mapped` non-causal at head dim
  128: the qkv weight rows / proj weight columns are padded per head half (lanes 0..36, 64..100), so no gather or
  compaction. Fresh `ExecutionContext` per encode. Gate (`examples/qwen4_vision_check.rs`): per-block rel-L2 1.5e-4
  → 2.5e-3, merger rel-L2 1.9e-3 / 4.1e-3, cosine 0.999998 / 0.999991. Encode 13 ms (300 tokens), 39 ms (800).
- **M-RoPE through QSA** (`qsa::mrope_posf`): `StepParams` words 18 / 19 = `img_end` (slot after the last image)
  and `rope_delta` (text rotary position − slot past it); `QsaScratch::rope` = 32 axis words + (T, H, W, 0) per
  slot below `img_end` (`enable_mrope(max_seq)` only with vision, `mrope_bytes` in the fit check). q / k, the
  indexer q and the pooled keys (group's first token) all read it; slots ≥ `img_end` use `slot + delta`. Text only:
  both words 0 → `itof(p)` per frequency, bit for bit the old RoPE. Graph-safe (device `StepParams`, no recapture);
  the MTP layer gets the same words (`Mtp::mrope`). Decode ABBA (512 tokens, plain text): base 296.3 vs new 303.1
  t/s (means of 4): no cost.
- **Engine** (`engine_vision.rs`, child of `engine.rs`): images are queued (`queue_images`, CLI) or attached to the
  prompt (`set_prompt_images(ids, [(grid, bytes)])`, server: decoded lazily when fed); each is a run of
  `grid.tokens()` `<|image_pad|>` ids (`expand_image_pads`). The chunk reaching a run encodes it, uploads its table
  rows and overwrites those rows' embeddings in all 4 streams (`vision_inject`); ids stay 248056 (PLE / engram hash
  the pad id, as transformers). Pending images survive `reset()`. Snapshots: `resume_point` clamps G's plan
  (`vision_clamp_resume`): no restore/append point inside an image, and an image whose bytes changed at the same
  slot forces a restore before it; `restore` truncates the spans (`img_end` / `delta` come back from the last
  surviving span: M-RoPE state lives in the spans, not the snapshot); `prefill_prompt` skips images below the
  resume point (`vision_skip_cached`).
- **CLI / server**: `grout --image a.png --image b.png` (Qwen4; images before the prompt), `--image-max-tokens`.
  grout-server `--image` enables Qwen4 vision (`data:` URLs only; max tokens `GROUT_IMAGE_MAX_TOKENS`, default
  1024); warmup encodes one image through a prompt + one per token-count divisibility class (the first 7×11 image
  after an 8×8-only warmup stalled 1.7 s in the JIT on a cold disk cache).
- **Gates**:
  - Image KL vs the fp32 emu reference (f16 QSA): one image, rows after it mean 4.35e-2 / median 3.0e-3 / top-1
    97.3% (row 317 = `<|vision_end|>` is an outlier at 2.09, same top-1); two images mean 3.73e-2 / median 2.6e-3 /
    top-1 93.8%; pad rows median ~0.07, top-1 ~86% (not predicted). Decode after an image (graphs) KL 7.07e-3,
    top-1 96.1%, ppl 2.236 vs ref 2.217 (text decode gate ~7.5e-3).
  - Text-only vs the base build: KL CSVs (prefill code 4K, decode 256) byte-identical; CLI greedy and T=1 seeded
    300-token replies identical; `g4_graphs_match_eager` 0 / 256 mismatches (before and after the rebase).
  - `tests/qwen4_vision.rs`: `image_graphs_match_eager` 0 mismatches; `image_split_feed_matches_whole` (image split
    across chunks) KL 2.4e-5, top-1 1919 / 1919. G's `tests/qwen4_snap.rs`: 4 pass on the rebased tree.
  - Server (`~/.cache/grout-q4/vision/server_test.sh` + `server_client.py`, `GROUT_MEMLOG=1`, plain and `--mtp`,
    9 turns, all pass): image A; + image B appended (only B encoded); regenerate (snapshot restore at 1271, no
    encode, same reply); B → B' (same size, other pixels: engine restores at 325 before B, encodes B'; the server's
    token-only plan logs `planned Restore(1271), engine did Restore(325)`); text follow-up (append); a different
    first image (reset); text only (reset); two images in one message; http URL → 400. MEMLOG growth since warmup
    +0 / +2 MiB over 8 requests. MTP: acceptance 0.59-0.76 on image turns, replies identical to plain greedy.
  - CLI: two images with `--mtp`, 1137-token prompt at 6.9K t/s, 376 t/s decode.
- **Hunks in G's files** (keep on merge): `engine_snap.rs` (`resume_point` wraps `plan_resume` in
  `vision_clamp_resume`; `restore` calls `vision_truncate`; `prefill_prompt` calls `vision_skip_cached`),
  `qwen_worker.rs` (`QwenJob.images`, `QwenWorkerConfig.vision_tokens`, `LoadOpts.vision_tokens`, `warm_vision` in
  warmup, `generate` → `set_prompt_images`), `qwen_http.rs` (`QwenState` / `QwenServeConfig.vision_tokens`,
  `Prepared.images`, image parts in `prepare`, job images), `server_main.rs` (Qwen4 `--image` no longer rejected).
- **Open**:
  - The MTP layer's input embedding at image rows is the pad embedding, not the image features (vLLM feeds the
    features); acceptance looked fine (0.6-0.77), but it is a deviation.
  - Vision weights stay f16 (1.15 GiB): Q8_0 would need fc2's K = 4304 padded (not a multiple of 32).
  - A snapshot mark inside an image is never used (the clamp moves to the image start).
  - Row-317 (`<|vision_end|>`) KL outlier: same top-1, not investigated.
  - The server's plan (`plan_resume`, tokens only) can't see changed pixels: harmless (the engine's resume wins,
    the line is just logged).
  - Video (temporal patches > 1, timestamps) not done.

### S2: MTP default, draft cache, draft head, policy (2026-12-06, workspace grout-q4-mtp2)

- **MTP on by default** (CLI, grout-server, qwen4_bench): `MtpMode` Auto / `--mtp` (On) / `--no-mtp` (Off), as in
  Inkling (`LoadOpts::mtp_from_flags`: a flag wins, then `GROUT_QWEN4_MTP=1|on|0|off|auto`, else Auto). The fit
  check counts the MTP weights (loaded first, so `free` excludes them), draft cache, hot head and spec buffers
  (`engine_spec::bytes`). Auto turns MTP off (drop the weights, wait for the memory to return, refit; logs
  `qwen4: speculative decoding off: <why>`) when the fit fails or `auto` would be < 32768 (`MTP_AUTO_MIN`); On
  returns the fit error with a `--no-mtp` hint. qwen4_bench: tg stays plain, pp includes the MTP rows; `--spec`
  forces On. Test `auto_fit_with_mtp`. Server lines touched: `qwen_http.rs` ~647 (`mtp: MtpMode`),
  `qwen_worker.rs` ~50 (same) and the warmup's spec loop (warms the full head, i.e. the fallback, then the hot head).
- **Draft cache NVFP4 K/V + fp8 indexer** (`mtp::MTP_QSA`, 608 B/token vs 2112 f16; `GROUT_QWEN4_MTP_KV` /
  `GROUT_QWEN4_MTP_INDEXER` override). k=3 on the 18 prompts, conditional acceptance at depths 1/2/3 (greedy spec ==
  plain, so the variants are paired):

  | draft cache (full head) | all | code | chat | prose |
  |---|---|---|---|---|
  | f16 | 0.748 / 0.516 / 0.294 | 0.928 / 0.628 / 0.368 | 0.757 / 0.513 / 0.272 | 0.611 / 0.397 / 0.194 |
  | nvfp4 + fp8 | 0.751 / 0.517 / 0.298 | 0.935 / 0.632 / 0.385 | 0.756 / 0.526 / 0.262 | 0.616 / 0.382 / 0.188 |
  | int8 + fp8 | 0.748 / 0.517 / 0.297 | | | |

  No loss at d0 / 32K / 128K either (code, prose). Default: nvfp4 + fp8.
- **Hot-vocab draft head, 64K, model-derived, with a full-head fallback** (default; `GROUT_QWEN4_MTP_HOT=0` = full
  head). `examples/qwen4_gen_corpus.rs` samples the model's own replies (100 prompts: code templates x languages,
  chat, prose, multilingual; 2 samples, T 1 / top-k 20 / top-p 0.95, thinking off / high alternating; 117K tokens);
  `qwen4_hot_vocab --generated DIR --size N` ranks those counts first (tier 0), then the old tiers.
  `GROUT_QWEN4_MTP_HOT_FILE` loads another set at runtime (multiple of 1024, <= 256K). Held-out miss rate on
  generated text: old 32K set 9.1% (6-8% English), gen 64K 3.1% (code 0.8, chat 1.9, prose 2.6, CJK ~40%).
  Fallback (`HotCover`, engine_spec.rs): EMA over 64 committed tokens of "not in the hot set"; full head above 6%,
  hot again below 3% (`GROUT_QWEN4_MTP_HOT_FALLBACK=0` disables); draft / extend graph keys include the head.
  Verify always uses the full head. k=3 conditional acceptance, all prompts (depth 1 loss vs full):

  | head | depths 1/2/3 | d1 loss |
  |---|---|---|
  | full | 0.751 / 0.517 / 0.298 | |
  | corpora 32K (old) | 0.702 / 0.497 / 0.287 | -4.9 |
  | gen 48K | 0.732 / 0.507 / 0.284 | -1.9 |
  | gen 64K | 0.739 / 0.515 / 0.287 | -1.2 (code -1.0, chat -1.2, prose -1.5) |
  | gen 64K + fallback (final gate run) | 0.740 / 0.516 / 0.289 | -1.1 |

  Multilingual (6 prompts, k=3, depth 1): full 0.658, hot64 + fallback 0.655, hot64 without fallback 0.384.
  Policy speed (t/s, mean of 2; plain 320 / 284 / 282), nvfp4 draft cache:

  | | full | hot 64K | hot 48K |
  |---|---|---|---|
  | code d0 / 4K / 32K | 462 / 418 / 396 | 487 / 445 / 436 | 479 / 426 / 433 |
  | prose d0 / 4K / 32K | 384 / 361 / 345 | 409 / 368 / 354 | 406 / 375 / 352 |
- **Policy retune.** Fixed-k round times with the new defaults (ms): k0 3.27, k1 3.92, k2 4.91, k3 5.65 (was
  3.30 / 4.41 / 5.46 / 6.26); `FIXED_MS` re-baked. Follow-up: the policy still picks mostly k=1, while fixed k=2
  reaches 510-530 t/s on code (policy ~487).
- **Before / after** (ABBA, `qwen4_bench --spec -n 256 -r 2`, before = Gate S defaults: full head, f16 draft
  cache, old FIXED_MS; t/s and speedup over plain):

  | | before | after |
  |---|---|---|
  | code d0 | 445 (1.41x) | 485 (1.54x) |
  | code 4K | 406 (1.45x) | 434 (1.58x) |
  | code 32K | 402 (1.45x) | 436 (1.55x) |
  | prose d0 | 381 (1.20x) | 403 (1.26x) |
  | prose 4K | 361 (1.28x) | 373 (1.32x) |
  | prose 32K | 345 (1.22x) | 349 (1.24x) |
- **Server auto context** (`--max-seq-len auto`, GROUT_MEMLOG; on/off pairs measured back to back, because the
  desktop's GPU use moves the starting free memory by a few hundred MiB between sessions):

  | build | MTP off | MTP on | on / off | warmup (reserve 832 MiB) |
  |---|---|---|---|---|
  | before (Gate S: `--mtp` opt-in, f16 draft cache, full head) | 719,872 | 430,080 | 0.60 | +590-612 MiB, 377-388 MiB left |
  | after (default on, nvfp4 draft cache, hot head; + snapshot staging 64 MiB) | 663,552 (`--no-mtp`) | 453,632 (default) | 0.68 | +612-622 MiB, 360-382 MiB left |

  The after pair started with 261 MiB less free than the before pair; at the before pair's free memory the default
  would reach ~490K. MTP costs 210K tokens of auto context (was 290K): weights 0.48 GiB + state 0.39 GiB at 454K
  (draft cache 608 B/token, hot head 66 MB, spec buffers 0.32 GiB).
- **JIT seed** regenerated (90 entries; the f16 draft-cache QSA variants are gone, the hot head's
  `mtp_gather_q8` added); the server warmup now also warms the full-head (fallback) draft / extend graphs.
  `qwen4_seed_is_current` passes.
- **Gate S on the new defaults: all pass.** k=0 == plain 18/18; MTP greedy == plain 18/18 (policy nvfp4 KV,
  k=3, policy f16 KV); rollback 0 mismatches (nvfp4 and f16); chi-square 18-prompt set T=1 117 tests, 6 < 0.05,
  0 < 0.01, Bonferroni 1.0; chat 59 tests, 5 < 0.05, 0 < 0.01, Bonferroni 0.75 (identical to Gate S: sampling
  is exact, so the drafter does not change the draws); same-seed plain == spec 50/50 through 8 tokens; g4 graph ==
  eager (MTP off and on); CLI MTP off byte-identical: Gate S build (MTP off) == new `--no-mtp` == new default,
  greedy and seeded T=1 (300 tokens); `tests/qwen4_snap.rs` 4/4 (incl. `sessions_mtp_on`); server smoke (default
  MTP): two-turn resume (445 cached), T 0.7 chat, pi session with tool calls (fib.py, sum 986, prefix reused),
  393-507 t/s.
- Caveats: the acceptance prompts are in the same categories as the generation corpus (disjoint prompts, but
  some optimism); CJK-heavy text runs on the full head (fallback), i.e. at the old speed.
- **On V's vision (`qtmturps`), combined stack: all pass.**
  - **Gate S quick set:** k=0 == plain 18/18; MTP greedy == plain 18/18, with acceptance identical to before the rebase (text M-RoPE is bit-neutral); rollback 0 mismatches; g4 with MTP off and on.
  - **MTP-off byte-identical:** CLI greedy and seeded T=1 replies identical for qtmturps, new `--no-mtp` and new default.
  - **Other tests:** lib tests (84), `tests/qwen4_snap.rs` 4/4, and `tests/qwen4_vision.rs` 2/2 with V's numbers (0 mismatches; split KL 2.365e-5).
  - **Image KL with MTP loaded:** one and two images give CSVs byte-identical to V's; decode after an image KL 7.07e-3, top-1 96.1%.
  - **Image-turn acceptance (default MTP):** 0.65-0.83 at depth 1, vs V's 0.65-0.86 with the f16 draft cache and full head. RoPE / M-RoPE is applied in `qsa_prep` / `qsa_pool` before quantization, for every KV format, so the NVFP4 draft cache follows the image positions.
  - **Two-image CLI (default MTP):** 380 t/s.
  - **V's server test** (9 turns, default MTP): ALL OK, MEMLOG growth +29 MiB over 8 requests.
  - **Text server smoke:** two-turn resume (445 cached), T 0.7 chat and a pi session.
  - **`--image --max-seq-len auto`:** MTP stays on at 240,640 tokens (`--no-mtp`: 416,768). Warmup (vision encoder + both spec heads) +622 MiB, 293 MiB left (reserve 832).
  - **JIT seed:** regenerated (V's M-RoPE made 14 QSA entries stale; 90 entries, `qwen4_seed_is_current` passes). The seed script still starts the server without `--image`, so vision kernels are not seeded.

### P: prefill speed (Phase P, 2026-12-06, changes `smowmrmv` -> `uvytzvqn` -> `xszmkvqr` -> `nortovmy` -> `tpnrpqvm` -> `vuvsmtux`, workspace `grout-q4-prefill`)

- **Bench** (`smowmrmv`): `qwen4_bench --text a,b,c` times real text (wikitext2 + rust_long + grout_code, encoded and
  concatenated), `--engram-mem` gathers the stream's engram rows into host memory once (without it pp65536 swung 28%:
  64K tokens touch ~4 GiB of page cache at a 4 KiB page per 128 B row). Columns: wall t/s ± std, spread, GPU t/s
  (CUDA events per chunk, `Qwen4Engine::chunk_timing`), engram gather ms/chunk, per-rep values; load / io-pressure
  lines before and after. Run-to-run spread <= 0.5% at pp2048 / pp65536, <= 3% at pp16384.
- **Profile (base, nsys, one 2048 chunk):** d0 210 ms = qsa_attend 86 (one token x one kv head per CTA, mma N = 8,
  every token re-reads and re-dequantizes its keys), cuBLAS dense 32.5, GDN 31.3, MoE 28.5, HC 15.7, other 9, dequant
  3.1; 32K 294 ms with qsa_attend 168. So P.4 (attention) came first, not the MoE.
- **QSA FA** (`uvytzvqn`, `qsa_fa.rs`, `GROUT_QWEN4_QSA_FA=0`): 8 tokens x 8 q heads = 64 MMA rows per CTA, grid
  (T/8, 2 kv heads), BN 64 key tiles, online softmax. Dense path (`(pos0+t)/4 <= 512`): causal over aligned tiles with
  partition loads (cache tiles below `pos0`, `kvc` own-chunk tiles when `pos0 % 64 == 0`). Sparse: a bitmap union of
  the 8 tokens' top-512 groups (`qsa_union_scatter`, atomic OR) compacted in order with per-group token masks
  (`qsa_union_compact`), one step per 16 groups, then one exact tail step (`4·n_vis(row) ..= pos`). Swept BQ 4/8/16 x
  BN 32/64/128 and occupancy 2: 8 x 64 wins (BQ 16 -12% at 32K, BN 128 -9%, BQ 4 collapses). Chunk at d0 210 -> 131
  ms, 32K 294 -> 187 ms (qsa_attend_fa 9.2 / 59.5 ms).
- **HC inject + next norm** (`xszmkvqr`, `GROUT_QWEN4_HC_FUSE_NORM=0`): bit-identical (KL equal to all digits);
  inject 6.7 + norm 5.6 -> 8.6 ms. The rest of HC is at DRAM bandwidth (inject 1.8 TB/s, norm 1.45), mix reads L2.
- **Engram pipelining** (`nortovmy`, `GROUT_QWEN4_ENGRAM_PIPE=0`): `feed` gathers chunk N+1 on a scoped thread into a
  second pinned buffer during chunk N. Exact (CLI output identical on/off). Warm page cache: gather wait 0.8 -> 0.1
  ms/chunk, +1%; it matters for cold first prompts (~140 ms/chunk gathers). `feed_all_logits` (KL tool) does not pipe.
- **MoE (d) FP8 x FP4 is not buildable on sm_120**: the mixed `mxf8f6f4` MMA takes ue8m0 scales per 32; NVFP4 weights
  have e4m3 per 16, so the weight scales cannot go into the MMA. Built (b) **W4A16** instead (`tpnrpqvm`,
  `GROUT_QWEN4_MOE_W4A16=1`, opt-in): in-tile E2M1 -> f16 dequant x e4m3 scale (exact), rows of `m` gathered by a
  padded-row map, f16 MMA f32 acc, f32 rows to `combine`. Numerics at GEMV level: forced KL 1.68e-6 (W4A4 2.82e-4),
  chunk A || B 1.08e-6, L39 X 7.8e-4; free-running wt2/code 4K 7.05e-3 / 5.87e-3, 16K 7.92e-3 / 4.34e-3 (W4A4
  1.152e-2 / 9.10e-3 / 1.187e-2 / 6.87e-3), i.e. inside the 1.1e-2 gate. Speed: pp2048 12.9K vs 15.3K t/s, MoE ~2x
  W4A4's time (bar 1.3x), so W4A4 stays default. Dequant variants: E2M1 -> f16 direct 12.37K, via f32 12.19K, bit
  trick on bytes 11.58K; tiles up 256x128 / down 128x128 best. If the lead prefers the KL gate over 17% of prefill,
  flipping the default is one env line. **Flipped (user decision, change `ozwmrylv`):** W4A16 is the default,
  W4A4 opt-in via `GROUT_QWEN4_MOE_W4A4=1` (or `GROUT_QWEN4_MOE_W4A16=0`). New test `w4a16_path_matches_gemv`
  (rel-L2 4-7e-5). ABBA vs base at the new default (pre-rebase, load higher than the table below): pp2048 9,205 ->
  12,432 (1.35x), pp16384 6,825 -> 10,319 (1.51x), pp65536 6,577 -> 9,399 (1.43x). g4 graph == eager 0 / 256.
- **Chunk from the fit check** (`vuvsmtux`): `T_AUTO` (CLI default) takes 4096 when an explicit `max_seq` fits at
  it, else 2048; `auto` context keeps 2048 (memory goes to context). +3-4% at 16K / 32K-deep, +4.5% on an 8.9K CLI
  prompt, for +0.96 GiB scratch. KL at chunk 4096 <= chunk 2048's. Server (`run_qwen4.sh` passes 2048) and benches
  unchanged.
- **Gates.** `qwen4_qsa` 14 pass (twice), `qwen4_moe` 3, `qwen4_hc_ple` 5 (one earlier run hung in
  `hc_inject_matches_host` to the 900 s timeout; the rerun and the single test pass in < 7 s; not reproduced), g4 graph
  == eager pass. KL vs fp32 emu (new / base, chunk 2048): wt2 4K 1.152e-2 / 1.106e-2, code 4K 9.10e-3 / 9.29e-3, wt2
  16K 1.187e-2 / 1.163e-2, code 16K 6.87e-3 / 6.80e-3; base c512 control 1.075e-2 / 6.90e-3. Grout-vs-grout
  KL(base || new) 1.03e-2 (wt2 4K) / 5.2e-3 (code 16K) is below the chunk noise KL(base c2048 || c512) 1.18e-2 /
  6.6e-3. Forced (2K, dense QSA, new default): ref || A 2.82e-4, A || B 4.78e-4, L39 1.08e-2 (pass). Decode KL wt2 /
  code 9.39e-3 / 3.65e-3 (base 1.079e-2 / 3.54e-3). All opt-outs set: CLI output byte-identical to the base build
  (8949-token prompt, greedy and T = 1 top-k 20 seed 5). With the defaults the decode text differs from base
  because the prompt's prefill changed (any prompt > 16 tokens takes the new attention); the decode kernels are not
  touched.
- **Before / after, W4A4 MoE** (ABBA vs a frozen base `qwen4_bench`, `--engram-mem`, chunk 2048, mean of the 2 arms, load 2-8,
  io full 13-63%):

  | test | base t/s | new t/s | x |
  |---|---:|---:|---:|
  | pp2048 | 9,682 | 15,484 | 1.60 |
  | pp16384 | 7,168 | 12,544 | 1.75 |
  | pp65536 | 6,864 | 11,256 | 1.64 |
  | pp262144 | 6,309 | 8,855 (8,308 / 9,402) | 1.40 |
  | pp2048 @ d32768 | 6,832 | 10,732 | 1.57 |
  | pp2048 @ d262144 | 5,894 | 7,989 (7,545 / 8,434) | 1.36 |

  The 256K arms of the new build differ by 11-13% between runs (each run's reps agree to 1%); base did the same
  once (5,546 / 6,014 in one run). Targets (10K d0 / 7K 32K / 3K 256K) met.
- **Next:** at 32K the sparse FA is 59.5 of 187 ms per chunk; it is latency-bound on the pointer-gathered union
  keys (~17 ms of MMA work), with 512 CTAs in ~3 waves. Options: split each block's union across 2 CTAs + merge,
  or register double-buffering of the next step's keys. The indexer grows with depth: scores + top-k 6.7 ms at 32K,
  **55 ms at 256K** (one 2048 chunk at d262144 = 242 ms: qsa_attend_fa 70, qsa_topk 29, qsa_scores 26, union 4, GDN
  43, cuBLAS 33, MoE 29, HC 12), so P.3 (tensor-core scores on fp8 pooled keys + streaming top-k) is the next item
  for long contexts. JIT seed: 14 of 94 entries stale (hc / moe module hashes, new FA kernels); regenerate at
  integration (`scripts/qwen4_jit_seed.sh`).
- **Rebased onto the integration base `uvoxyzzp`** (snapshots + vision + MTP on by default; 2026-12-06). Merges:
  `jit_prewarm::modules()` 17 entries (vision + FA); the engram pipelining also runs in the snapshot path
  (`feed_eager`: `prefill_prompt` segments pipeline inside a segment, a staged gather is used only by the very next
  upload and only if its tokens and 2-token history match, so marks / restores are unaffected); the chunk-4096 rule
  sits inside the MTP-aware fit (checked with the MTP layer, vision and snapshot staging already counted; if 4096
  does not fit, the old MTP fallback runs at 2048). FA reads the same `sc.q` / cache / `kvc` rows `qsa_prep` writes,
  so M-RoPE carries through; the MTP layer's prefill rows take FA too (its cache is NVFP4 + fp8 like the trunk's).
  Gates on the rebased stack (default W4A16):
  - lib 84 pass; `qwen4_qsa` 14, `qwen4_moe` 4 (incl. `w4a16_path_matches_gemv`), `qwen4_hc_ple` 5,
    `qwen4_snap` 4/4, `qwen4_vision` 2/2; g4 graph == eager 0 / 256 with MTP off and on; each change of the
    stack builds on its own.
  - Gate S quick set: k = 0 == plain 18/18; MTP greedy == plain 18/18 (accept depth 1 code / chat / prose 0.921 /
    0.773 / 0.609, S2's gate 0.930 / 0.761 / 0.622); rollback 0 mismatches.
  - KL text: identical to the pre-rebase numbers (wt2 / code 4K 7.05e-3 / 5.87e-3, 16K 7.92e-3 / 4.34e-3; base
    1.106e-2 / 9.29e-3 / 1.163e-2 / 6.80e-3); forced 1.68e-6, A || B 1.08e-6.
  - Image KL (V's refs, new / integration base): one image 0.214 / 0.220 (text after the image 2.68e-2 / 4.35e-2),
    two images 0.258 / 0.307, decode after the image 5.73e-3 / 7.07e-3. With W4A4 + FA the one-image mean is 0.297:
    all of it in the 300 image-pad rows (ppl ~130K, chaotic; median 6.3e-2 vs 7.3e-2), text after the image 4.51e-2
    vs 4.35e-2; with FA off it is bit-identical to the base (0.2199). Chunk 256 / 512 controls reproduce both.
  - Server (default MTP, 32K): two-turn resume, T 0.7 chat, pi session with tool calls (fib.py, sum 986), spec
    2.2-3.0 tok/round; `--image` client (V's 9-turn script: append, snapshot restore, re-encode, two images) ALL OK.
  - ABBA vs `uvoxyzzp` + the bench change (`--engram-mem`, chunk 2048, load 6-12):

    | test | base t/s | W4A16 (default) | x | W4A4 (opt-in) | x |
    |---|---:|---:|---:|---:|---:|
    | pp2048 | 8,720 | 11,907 | 1.37 | 14,497 | 1.66 |
    | pp16384 | 6,350 | 9,820 | 1.55 | 11,477 | 1.81 |
    | pp65536 | 6,120 | 8,878 | 1.45 | 10,197 | 1.67 |
    | pp2048 @ d32768 | 6,022 | 8,435 (7,887-8,711) | 1.40 | | |

    The integration base is slower than the pre-rebase base (8.7K vs 9.7K at pp2048): MTP on by default runs the
    draft layer on every prefill chunk, and the machine was busier (load 6-12).

### V2: vision loose ends (2026-12-06, workspace `grout-q4-vis2`, on `msmpspvp`)

- **`<|vision_end|>` KL outlier (row 317 of V's one-image ref): legitimate, not a bug.** With the W4A16 default the
  row is at KL 1.00 vs the fp32 emu ref (2.09 under W4A4), same top-1 (`<think>` 0.930 ours / 0.586 ref; the ref
  spreads 0.084 on "E" and 0.136 tail mass). Checks:
  - Inputs match the reference: its `position_ids[:, 317]` = (37, 37, 37) = grout's `slot + rope_delta` (317 − 280);
    the image rows are (17, 17 + row, 17 + col) in both (`get_rope_index`: only `<|image_pad|>` is mm type 1, so
    `<|vision_start|>` / `<|vision_end|>` are ordinary text positions); PLE / engram hash the pad id in both (stock
    `ple_input_ids = input_ids`); the reference has no special case for that token. vision_inject covers slots
    17..317 exactly.
  - The row is chaotic under perturbations that change no math (grout vs grout, `qwen4_kld --save-ref` now takes
    `--image`; one image, f16 vision): KL(chunk 2048 ‖ chunk 256) at row 317 = **1.89** (top-1 flips to the code fence
    0.121 / `<think>` 0.110), chunk 128 → `<think>` 0.997 (KL 0.18), the reference's own merger features injected
    instead of ours (rel-L2 1.9e-3) → "0" 0.206 (KL 3.24). Vs the ref the row reads 1.00 / 1.32 / 3.09 / 1.97 for
    chunk 2048 / 256 / 128 / ref features. Every other text row after the image stays ≤ 0.36 in all of them
    (median 2-3e-3): the row after an image (what follows the picture) is the ill-conditioned one, and our KL there
    is inside grout's own chunk noise.
  - Side finding (A's area, not changed): the chunked-WY GDN prefill couples rows inside a 64-row WY chunk at the
    rounding level (operands scaled by `1024 / max|x|` over the chunk before the f16 hi/lo split), so the 17 rows
    *before* the image change when only the image features change (row 0 KL 9e-7 vs 3e-7; near-tie rows 10 / 12
    swing 0.18 / 0.29 → 0.15 / 0.07). `GROUT_QWEN4_GDN_WY=0` makes them identical; the other opt-outs (FA, W4A16,
    HC fuse) do not. Exact in math, so only noise, but chunk-boundary-dependent comparisons see it.
- **MTP image features** (`Mtp::feat_rows`, `engine_vision::mtp_feature_rows`, `GROUT_QWEN4_MTP_IMAGE_FEAT=0` = the
  old pad embedding). SGLang `qwen4_exp_mtp.py` `_prepare_input_embeds` uses `forward_batch.mm_input_embeds` (the
  target's merged embeddings, shifted with the draft's ids; only each extend's last row re-embeds the new token);
  vLLM's target-dependent speculator merges `multimodal_embeddings` into the draft's `embed_input_ids`. So MTP row j
  (`H_j`, token j + 1) takes the image feature when token j + 1 is an image pad. `mtp_after_chunk` uploads those
  feature rows into `b.y` (free between the trunk's last layer and `fc_embedding`), `fuse` normalizes them with
  `mtp_norm_e`'s math (`vis_rms_rows`, f32 input) over the table rows. Features are now kept until the next chunk
  (they were dropped once the run was injected). Hunks in M's files: `mtp.rs` (field `feat_rows` + init, `extend`
  takes it, `fuse` gains `feat: &[(usize, usize)]` and the `rms_rows` loop, `draft` passes `&[]`), `engine_mtp.rs`
  (`mtp_after_chunk`: `vision` in the destructure, one `feat_rows = mtp_feature_rows(..)` line).
  - Acceptance (CLI, greedy, fixed k = 3, 256 tokens, replies identical before / after; depth-1 conditional, then
    tok/round): medium card 0.786 → 0.802 (2.48 → 2.52), two images 0.725 → 0.748 (2.34 → 2.38), cat 0.777 → 0.777
    (2.26, unchanged), bicycle 0.642 → 0.647 (2.02 → 2.04), tomatoes 0.743 → 0.766 (2.26 → 2.30), surfer story
    0.594 → 0.610 (1.83 → 1.86): mean 0.711 → 0.725, +1.3% tok/round. With the policy the k mix moves, so the
    pairs are not comparable there (both 0.59-0.82 at depth 1).
  - Test `image_mtp_rows_use_features` (`tests/qwen4_vision.rs`): H' after the prompt differs from the pad-embedding
    path, and a feed split inside the image (64-row chunks + 2 feed cuts) drafts the same token as the whole feed.
- **Q8_0 vision weights: built, opt-in (`GROUT_QWEN4_VISION_Q8=1`), f16 stays the default** (image KL outside the
  chunk-split noise). The blocks' qkv / proj / fc1 / fc2 and the merger's fc1 / fc2 are quantized at load
  (`quantize_q8_0`, ggml rounding against the f16 scale; fc2's K 4304 padded with zero columns to 4320, the fc2
  input `h16` gets row stride 4320 with zero pad columns), and each GEMM dequantizes its weight once per encode into
  the dense dequant scratch (`dense::dequant_scratch`, shared with the trunk's prefill GEMMs on the engine stream,
  already in the fit check; fc1 + fc2 sit side by side in it) → cuBLAS as before. Patch embed stays f16. With the
  flag off the encoder is the old f16 code path (the f16 image-KL CSV is bit-identical to the base build's).
  - Memory: tower incl. 1024-token activations 1.27 → 0.78 GiB (**−0.49 GiB**); the fit check sees it directly (the
    tower is allocated before `free` is measured): fit `free` 4.81 → 5.14 GiB in the KL tool. Server (V's 9-turn test, default MTP, GROUT_MEMLOG, ALL OK with
    Q8_0 too): process 24754 → 24242 MiB, free after warmup 1680 → 2144 MiB.
  - Encode (warm, `qwen4_vision_check`): 300 tokens 13.5 → 16.9 ms, 800 tokens 38.8 → 42.2 ms (+3.4 ms of dequant).
  - Encoder vs fp32 ref: merger rel-L2 1.9e-3 → 1.6e-2 (300 tok), 4.1e-3 → 2.6e-2 (800 tok); block 26 2.5e-3 →
    1.2e-2; cosine 0.999875 / 0.999658.
  - Image KL vs the fp32 emu refs (f16 → Q8_0): one image mean 0.214 → 0.265 (pad rows median 6.5e-2 → 1.0e-1,
    text after the image 2.68e-2 → 6.53e-2, median 2.7e-3 → 5.5e-3); two images 0.258 → 0.369 (text after 2.08e-2
    → 3.28e-2, top-1 97.5 → 91.3%); decode after the image 5.73e-3 → 7.02e-3 (top-1 96.1 → 94.1%).
  - Noise (chunk-split control): f16 chunk 256 vs ref 0.235 (text after 3.49e-2, median 3.1e-3); grout vs grout
    KL(f16 c2048 ‖ f16 c256) 0.161 (text after 4.12e-2, median 2.9e-3) vs KL(f16 ‖ Q8_0) **0.321** (text after
    9.34e-2, median 5.4e-3). Q8_0 is ~2x the chunk noise on every image measure, so it stays opt-in.
- **JIT seed covers vision** (`scripts/qwen4_jit_seed.sh`: a second server run with `--image` and one generated
  352×224 image request, same manifest; seed 93 → 125 entries: vis_add / bias_act / ln / rope / rms_rows, the
  QSA kernels' M-RoPE table variants). The seed is regenerated with the default f16 tower (the Q8_0 dequant shapes
  are not in it). Cold JIT cache (empty `GROUT_JIT_CACHE_DIR`, no manifest, so the seed is the fallback):
  - CLI `--image` (cat, 16 tokens): wall 20.7 → 15.3 s (prompt 6.8 → 4.8 s, decode 4.1 → 1.0 s).
  - grout-server `--image`: listening after 34.0 → 15.8 s (warm phase 23.5 → 5.7 s); its warmup already encodes
    an image, so the first image request was 0.18 s in both.
  - `qwen4_seed_is_current` passes (`qwen4_seed_parses`: 0 stale).
- Gates (V2, all on the final stack): text-only CLI greedy / seeded T=1 300 tokens (MTP on and off) and
  `qwen4_kld` text prefill + decode CSVs byte-identical to the base build; f16 image KL CSV byte-identical to
  base; image replies identical before / after the MTP change (12 runs); `qwen4_spec -n 256` 18/18 identical;
  `tests/qwen4_vision.rs` (4) and `tests/qwen4_snap.rs` (4) pass; g4 graph == eager with MTP off and on; V's
  9-turn multi-image server test ALL OK under GROUT_MEMLOG with default MTP (growth since warmup ≤ +6 MiB;
  process 24754 MiB = base) and with Q8_0.

### P7: draft policy (agent D, 2026-12-06, workspace `grout-q4-policy`)

- **Why the old policy under-drafted.** It picked one depth per round from per-depth acceptance estimates, but a
  depth's estimate only moved on the rare rounds that picked it, so k = 2 / 3 estimates froze at their priors
  (code: mostly k = 1 while fixed k = 2 was faster). And a fixed pick ignores what each round already knows:
  the draft head's **confidence** (softmax probability of its token, written to host words 8..16 next to the token)
  predicts acceptance well. Calibration (greedy, 18-prompt set + llama.cpp + bench prompts; bins
  < .3 / .5 / .7 / .85 / .93 / .97 / .99 / above): depth 1 0.16 / 0.35 / 0.55 / 0.72 / 0.84 / 0.92 / 0.98 / 0.998,
  depth 2 0.15 .. 0.99, depth 3 0.12 .. 0.85 (T = 1 similar). The previous draft's confidence predicts the next
  one's acceptance only weakly (depth 2 by c1: 0.38-0.61). Traces: `GROUT_QWEN4_SPEC_TRACE=1
  GROUT_QWEN4_SPEC_STEP1=1 GROUT_QWEN4_SPEC_K=3` (one token committed per round, so every position gets a k = 3
  record), replayed offline by `examples/qwen4_policy_sim.rs`.
- **Measured round costs at d0** (`qwen4_bench --spec --arms`): plain 3.27 ms, MTP flush 0.12, draft step 0.18,
  verify rows 1 / 2 / 3 = 0.54 / 0.84 / 0.55 ms (t = 3 runs the 2- and 1-row GEMV variants, so row 2 is the dear
  one). Draft steps are cheap next to verify rows, so deciding per step pays.
- **Chained rounds** (`engine_spec::spec_round_chain`, the policy's path): MTP flush (drafts d1), then as each draft
  and its confidence land on the host, `keep(j)` (verify it: `P_j >= R * vrow_j`, `P_j` = product of calibrated
  confidences) and `more(j)` (draft step j+1: `P_j * a_{j+1} >= R * (step + vrow_{j+1})`, `a` = learned EMA of the
  calibrated confidence at that depth), up to K_MAX = 3; then drafts D2D, V0, gate, V1 as before. `R` = max(realised
  spec rate, plain rate). Calibration per depth and bin (decayed counts over the measured prior), costs as
  `scale * shape` from measured rounds. Draft graphs are now one per step (`(step, parity, share, hot)`), shared by
  the fixed path (`spec_round_fixed`, `GROUT_QWEN4_SPEC_K`, unchanged enqueue-all behaviour). Each chained decision
  costs one host turnaround (pure chain at k = 1 == fixed k = 1: prose 414.6 vs 414.8 t/s). Rounds that captured a
  graph or flushed a big stash are not cost samples; fixed-k rounds (bench arms, server warmup) no longer feed the
  policy (they called `observe` with stale confidences and skewed the calibration: code d0 484 -> 507 t/s after).
  `SpecStats` gains `dropped`/round (drafts made but not verified).
- **K = 4 not done**: `mtp_draft_sp`'s hard-coded rows, sp buffer 4 x SP_WORDS, VERIFY_ROWS_MAX = 4 and ring sizes
  all assume 3; k = 3 is already rarely worth it (row 3 + step ~0.73 ms for ~0.3-0.4 conditional acceptance).
- **Tried and dropped**: always verify d1 (prose dropped-d1 rounds cost ~ the same as k = 1 rounds, but forcing
  d1 did not help: prose 403 vs 408); keep / more factors 0.5-0.85 and higher a2/a3 priors (sweep: none better
  than 1 / 1 / 0.55 / 0.4 across classes); CUDA conditional graph nodes for on-device decisions
  (`cudaGraphSetConditional` needs cudadevrt).
- **Speed** (process-level ABBA, `qwen4_bench --spec -n 256`, new arms policy / k1 / k2 / k3 vs the base build's
  policy; 3 reps at d0 / 4K, 2 at 32K; load 1-8, other agents running; t/s, ratio to plain):

  | test | base policy | new k1 | new k2 | new k3 | new policy | vs base |
  |---|--:|--:|--:|--:|--:|--:|
  | chat d0 | 477.2 (1.52x) | 490.5 | 516.0 | 466.0 | 512.2 (1.61x) | +7% |
  | code d0 | 477.6 (1.51x) | 490.7 | 504.6 | 493.4 | 507.1 (1.59x) | +6% |
  | prose d0 | 395.7 (1.25x) | 383.6 * | 351.6 | 323.3 | 375.9 * (1.23x) | ~0 (408.4 vs 408.1 in the quiet reps) |
  | chat 4K | 403.9 (1.47x) | 413.0 | 400.7 | 369.8 | 422.6 (1.53x) | +5% |
  | code 4K | 412.2 (1.49x) | 423.1 | 432.1 | 409.9 | 450.6 (1.62x) | +9% |
  | prose 4K | 358.6 (1.31x) | 373.8 | 351.5 | 309.5 | 360.4 (1.32x) | +0.5% |
  | chat 32K | 411.5 (1.48x) | 401.0 | 400.2 | 389.2 | 387.4 * (1.43x) | -2% (404.3 in the clean rep) |
  | code 32K | 425.9 (1.53x) | 412.6 | 424.6 | 402.6 | 418.1 (1.54x) | -2% |
  | prose 32K | 344.0 (1.27x) | 352.9 | 320.9 | 283.6 | 347.2 (1.28x) | +1% |

  `*` = one rep hit a desktop hiccup (plain ± 47, spec ± 117 / ± 71). Same-process repeat at d0 (keep1 run, load
  2-5): policy chat 507.8 / code 511.3 / prose 408.5 vs k1 488.8 / 495.1 / 415.3. So: chat and code beat the base
  policy and match or beat fixed k = 2 at d0 / 4K; prose stays ~1-2% under k1 (the cost of probing d2 / dropping
  d1 that the model prices as savings); 32K code / chat are ~2% under the base (2 reps; not resolved).
- **18-prompt set** (`qwen4_spec -n 256`, ABBA processes base / new): chat 1.43 / 1.45x base vs 1.48 / 1.41x new,
  code 1.58 / 1.60x vs 1.65 / 1.53x, prose 1.34 / 1.30x vs 1.32 / 1.27x (fixed k1: 1.44 / 1.59 / 1.34x, k2:
  1.36 / 1.59 / 1.19x). Lowest single prompt 1.20x (never < 1.0x).
- **Gates (all pass)**: k = 0 == plain 18/18; MTP greedy == plain 18/18 (policy chained, fixed k = 3, chained eager
  `GROUT_QWEN4_SPEC_GRAPH=0`, and again after the observe fix); rollback 128: 0 mismatches; chi-square 18-prompt
  set with the policy (`GROUT_QWEN4_SPEC_K=policy`): T = 1 117 tests, 8 < 0.05 (5.9 expected), 1 < 0.01, min p
  0.0053, Bonferroni 0.62; chat T 0.7 / top-k 20 / top-p 0.8 / presence 1.5: 56 tests, 6 < 0.05 (2.8), 1 < 0.01,
  min p 0.0041, Bonferroni 0.23; paired same-seed plain == spec 50/50 through 8 tokens on all 18 prompts, both
  settings. g4 graph == eager 0/256 MTP off and on; qwen4_snap 4/4; MTP-off CLI byte-identical to the base build
  (greedy and T 1 seed 5, 300 tokens; MTP default identical too); `--deterministic` (CLI `--mtp --sample` T 0.7,
  two processes): identical text and identical per-round (k, n) sequence (134 rounds). Server default MTP smoke:
  two-turn resume (445 cached), T 0.7 chat, pi session (fib.py, sum 986, 1749-1807 cached, 481-513 t/s).
- `FIXED_MS` unchanged (fixed-k round times did not move: k1 3.83, k2 4.85 ms at d0). `--deterministic` resets the
  learned next-draft acceptance with the calibration per request; costs come from `FIXED_MS` + `FIXED_VROW`.
- Follow-ups: the 32K gap; dropped-d1 rounds are not cheaper than k = 1 rounds in practice (the t = 1 gated verify
  costs about as much as t = 2) -> learn per-shape costs for kv < kd instead of the static `FIXED_VROW`.

### P7 idx: streaming prefill indexer selection (agent I, 2026-12-06)
- **Profile before** (P's fin_256k, PDL on, per 2048-row chunk, 10 QSA layers x 5 score sub-blocks): `qsa_topk` +
  `qsa_scores` 4.6 + 3.9 ms at 32K, 14.5 + 13.4 at 128K, 29.0 + 26.1 at 256K (of a 191 / 215 / 242 ms span);
  `qsa_attend_fa` 60-70 ms, `union_compact` 0.7-4 ms. Decode (PDL off, graphs, us per layer at 128K / 256K):
  attend 22.6 / 22.8, topk_merge 15.7 / 21.1, scores 10.5 / 18.3, topk_local 10.1 / 10.1, prep 4.9, pool 2.1, merge 1.9
  (QSA 0.68 / 0.81 ms per token of ~3.6 ms kernel time).
- **New path** `src/qwen4/qsa_idx.rs` (module doc has the proof): `qsa_select` takes it for chunks with t > 16 whose
  last row sees > 2048 groups; S1 `qsa_idx_smax` (scores of 16 rows x 128 groups per mma tile, never stored, reduced
  to sub-maxima of S = pow2 >= groups/4096 groups), S2 `qsa_idx_bound` (L = 512th largest sub-maximum <= tau, per-split
  survivor bounds, so capacity 512 (S + splits) per row is guaranteed: no fallback), S3 `qsa_idx_filter` (recompute
  keys, write key > L and the split's first 512 ties == L in id order), S4 `qsa_idx_select` (exact radix + ordered
  compaction over ~600-1300 survivors per row). Work buffers alias `QsaScratch::scores`. The selection is
  bit-identical to `qsa_select_scored` (the old scores + topk path, kept for short / shallow chunks and as the test
  reference), ties included: `stream_select_matches_scored_path` (32K / 64K / 128K / 256K, f16 and fp8 pooled
  keys, random / 40-distinct ties / all-zero / locality / clustered rows; PDL on and off) and
  `topk_at_16k_groups_matches_host_sort` (now runs both paths against the host sort).
  `GROUT_QWEN4_QSA_STREAM=0` restores the old path; tuning env `GROUT_QWEN4_IDX_{BT,BN,NS,OCC,OCC_SEL}`.
- **Tuning** (256K, 512-row sub-block, PDL off): smax / filter 445 / 468 us at default occupancy (255 regs, 1 CTA/SM)
  -> occupancy 2 (128 regs): 265 / 310; bound 38 us, select 27; 2.56 ms per 2048-row layer vs 4.5 for scores + topk.
  Rejected: BT 32, BN 64 / 256, occupancy 3 / 4, 4 warps, 8 splits (vs 16), skipping filter tiles whose sub-maxima
  are all < L (349 us: the check costs more than the mma it saves at 16 rows a tile), and the transposed product
  `K · Q^T` ([BN, BM] tile, reduced in place or transposed back): 25% faster (2.26 ms) but NOT bit-identical to
  `qsa_scores` (1-ulp keys; found as 2 changed rows and a KL shift in a 16K wikitext run, invisible to the
  selection-only test on random data). The exactness test now also checks the key bits of every survivor.
- **Pitfalls hit:** `[4096, 16]` / `[2048, 16]` compare-and-reduce tiles (bound per-split counts, survivor segment
  lookup) made ptxas use 7.6 GiB host RAM per variant (gpu-run memcg OOM, rc 143): split into a two-half radix and
  scalar loops over splits. 2D `scan_sum(x, 1, ..)` scanned dim 0 here (use transpose + scan dim 0); a flattened 1D
  scan crashed tileiras. Integer launch scalars (`rows`, `tps`, `cap`, `s`) must go through `hint_free`: their
  DivHints made a new JIT variant at almost every depth (0.5-1.3 s fill stalls in a `--sweep` run).
- **Profile after** (bench `--sweep -p 2048`, PDL off, per chunk incl. the MTP layer, kernel ms):

  | depth | base scores + topk | new smax + bound + filter + select | saved |
  |---|---:|---:|---:|
  | 128K | 9.7 + 16.6 = 26.4 | 4.8 + 1.6 + 5.9 + 1.7 = 14.0 | 12.4 |
  | 256K | 18.8 + 31.4 = 50.2 | 11.8 + 2.4 + 15.7 + 3.0 = 32.9 | 17.3 |

  (The "new" 256K run had slower clocks: `qsa_attend_fa` 126 vs 118 ms; at the base run's clocks the new kernels
  come to ~29 ms. The rejected transposed variant measured 27.4.)

- **ABBA** vs `msmpspvp` (`qwen4_bench --text ... --engram-mem -p 2048 -r 2`, t/s, mean of the two runs per arm,
  final build; a busier earlier run of the same build was noisy, CV up to 9%, and is not used):

  | test | base | new | x | ms per chunk |
  |---|---:|---:|---:|---:|
  | pp2048 | 12,533 | 12,539 | 1.00 | |
  | pp2048 @ d32768 | 8,937 | 8,991 | 1.01 | 229.2 -> 227.8 |
  | pp2048 @ d131072 | 7,884 | 8,232 | 1.04 | 259.8 -> 248.8 |
  | pp2048 @ d262144 | 7,110 | 7,681 | 1.08 | 288.1 -> 266.6 |
  | tg128 @ d131072 (`--sweep`, 8 runs per arm) | 269.8 | 269.5 | 1.00 | |
  | tg128 @ d262144 | 261.7 | 259.4 (one 246.8 outlier) | 0.99 | |

  Decode kernels are untouched (tg is noise). First use of each S variant (5 up to 256K) costs one JIT compile;
  the JIT seed needs a regenerate to cover `qwen4_qsa_idx_kernels` (added to `jit_prewarm::modules()`).
- **Gates:** qwen4_qsa 15 pass, qwen4_snap 4/4, qwen4_vision 2/2, g4 graph == eager 0 mismatching steps with MTP
  off and on, Gate S quick set (k = 0 == plain 18/18, MTP greedy == plain 18/18, rollback 0 / 0). KL (base = new,
  every digit): wt2 / code 4K 7.050e-3 / 5.874e-3 (path not taken below 8K), 16K 7.924e-3 / 4.336e-3, 64K
  grout-vs-grout (nvfp4 + fp8, c2048) 1.012e-2. `GROUT_QWEN4_IDX_CHECK`-style debugging (both paths per chunk,
  compare) is how the transposed variant's 2 bad rows were found; not kept in the tree.
- **Not done:** decode indexer (already N.6 local top-k + bound-compacted merge; at 256K scores 18 us for an 8 MB
  read and topk_merge 21 us per layer are the targets, ~0.2-0.3 ms per token at best, i.e. <= 5% of tg at 256K);
  FA gather (union split across CTAs / next-step prefetch); `qsa_union_compact` (2.7 ms per chunk at 256K).
