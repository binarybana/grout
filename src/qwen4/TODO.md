# Qwen4-35B-A3B: status

Plan: `PLAN.md` (§3 phases/gates, §4 interfaces, "Interface changes" at the end). Architecture: `RESEARCH.md`.

## Workstreams

| ws | area | files | status | notes |
|---|---|---|---|---|
| A | GDN | `gdn.rs`, `tests/qwen4_gdn.rs` | stub | |
| B | QSA | `qsa.rs`, `tests/qwen4_qsa.rs` | stub | |
| C | MoE | `moe.rs`, `tests/qwen4_moe.rs` | stub | |
| D | HC + PLE + final mixer | `hc.rs`, `ple.rs`, `tests/qwen4_hc_ple.rs` | stub | |
| E | config / loader / engram / dense | `config.rs`, `weights.rs` (bodies), `engram.rs`, `dense.rs`, `tests/qwen4_engram.rs` | done: config, dense (G1), engram, loader | `tests/qwen4_{dense,engram,load}.rs`, `examples/qwen4_inspect.rs` |
| F | Python reference | `scripts/qwen4_*reference.py` | not started | |
| G | server (wave 2) | `src/server/qwen_*.rs` | not started | |
| lead | engine, integration | `mod.rs`, `engine.rs`, `weights.rs` structs | skeleton done | `embed_rows` stub; jit_prewarm module list |

## Gates

| gate | what | status |
|---|---|---|
| G0 | inventory matches RESEARCH §4; skeleton builds; engram probe recorded | done: inventory matches (E), probe p50 83-137 µs < 300 (E) |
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
