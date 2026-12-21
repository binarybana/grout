# Nemotron Decision: status, measured numbers, open work

Orchestrator log of checkpoint calls and merged changes goes here (plan: `plans/done/PLAN_NEMOTRON_DECISION.md`).

## Prompt prep + answers (agent P, P0/P2)
- Done: Gate 2 passes (`cargo test --release --test nemo_prompt`): 77 golden cases (57 prepared, 20 upstream
  rejections with identical error text), 63 reads / 372,167 ids identical id-for-id and position-for-position;
  362 tokenizer strings identical (tokenizers 0.20.4 vs 0.23.3, P0.4 OK, no bump); 6039 `json.dumps` corpus
  entries byte-identical; 97 answers bit-exact from probabilities, 153 from logits within 1e-5.
- Shared edits: `serde_json` feature `float_roundtrip` (needed for byte-exact floats), dev-dependency `flate2`.
- Open: the server (P3) must parse bodies with `pyjson::parse_python_compatible` and strip `model` before
  `Preparer::prepare` (upstream rejects unknown top-level fields). Python-only inputs (lone surrogates,
  integers beyond u64) are rejected, not reproduced. `state_end_token_id = null` path (`"full"` render) is
  untested (this checkpoint always sets 101).
- Prepare cost not measured directly: Gate 2 prepares 372K ids (plus fixture parsing) in ~6 s release, so a
  131K read is at most ~2 s of CPU; measure in P3 (it runs before the GPU read and can overlap the previous one).

## P1 A: loader + dequant + activation emulation (agent A, 2026-12-16)

Done (`config.rs`, `weights.rs`, `dequant.rs`, `quant_emu.rs`, `tests/nemo_dequant.rs`, `tests/nemo_quant_emu.rs`,
`examples/nemo_load.rs`):
- Full load (fresh process, checkpoint in page cache): 14.81 GiB device weights = f16 linears 13.81 + BF16 embed
  1.00 + f32 norms 0.001; transient NVFP4 scale staging 0.33 GiB + 56 MiB upload scratch; load delta on the device
  peak 15.28 GiB, final 15.16 GiB (incl. CUDA module/pool overhead); 6.02 GB read, 0.8 s wall. Cold page cache
  should be ~2 s (3.5 GB/s O_DIRECT). lm_head stays in the mmap (`HostBf16Rows`).
- Gate 1a pieces vs agent Q's oracle (`REFERENCE_QUANT.md`, `quant_detail/`): weight rows (l0 q/down, l33 down
  FP8; l20 q/k/down NVFP4) 0 mismatches; real activations of `card_example` layers 0 (FP8) and 20 (NVFP4), all 14
  projections, T = 132: fake-quant outputs, codes and block scales 0 mismatches; `quant_vectors.json` 15 edge
  cases bit-exact (host + device).
- Every fused q|k|v and gate|up has one input group (identical format and `input_scale` bits) in all 34 layers.

Open:
- A packed-weight (W4/W8 code + scale) mode for P4 is not loaded; `weights.rs` dequantizes only.
- `LoadStats` device figures come from `cuMemGetInfo` on a shared GPU; use them as indicative.

## P0 quant oracle (agent Q), 2026-12-16
Contract and numbers: `REFERENCE_QUANT.md`. Fixtures: `testdata/nemotron_decision/quant_{inventory,vectors,tolerances}.json`.
- Inventory: 139 NVFP4 + 99 FP8 linears; FP8 set = PLAN §1.2 exactly; q/k/v and gate/up share input_scale and
  weight global scale in all 34 layers (fusions legal; loader still checks).
- Dequant-f16: NVFP4 no f16 subnormals, ModelOpt order and frozen order give identical f16; FP8 0.46% subnormal
  f16 weights, none underflow to zero.
- NVFP4 activation quant needs IEEE division (exact e4m3/e2m1 midpoint ties are common with these scales).
- Emulated mode is chaotic end to end (implementation noise KL mean 0.011, 4/99 top-1 flips); dequant-f16 noise
  KL ≤ 3e-6.
- BF16 drift (f32 readout, 99 questions): dequant-f16 KL mean 0.0092, top-1 98.99%; emulated 0.0120, 95.96%.
  vLLM (NVIDIA image) vs dequant-f16 KL 0.0081 / top-1 98.9%; vs emulated 0.0120 / 95.7%.
- Recommendation for CHECKPOINT A: dequant-f16.
- Open: len_131072 has no oracle dump (32K PyTorch cap); grout's 128K read can only be checked against itself /
  chunk-size noise controls.

## P1 engine (agent B), 2026-12-16
Done (`engine.rs`, `rope.rs`, `readout.rs`, `memplan.rs`, additive `cublas::gemm_f16_f32out_beta_raw`,
`tests/nemo_{rope,engine,reference}.rs`, `examples/nemo_{run,kld}.rs`):
- Layer-major prefill engine per PLAN §3 P1.5 (arena grown lazily or `--prealloc`, chunked RMSNorm→QKV GEMM→
  `qkv_rope_pack`, non-causal fmha BM=BN=64 occ 2, O/down GEMMs `beta = 1` into the f32 residual, chunked
  gate|up→SiLU-mul→down). Emulated mode fake-quantizes once per distinct input scale and splits GEMMs per group.
  Chunks: `GROUT_NEMO_CHUNK_QKV` (default 8192) / `GROUT_NEMO_CHUNK_MLP` (4096) or `--chunk*`.
- Server entry points: `Engine::run_read(ids, questions, final_norm, head, cancel)` / `Engine::run_prepared(&PreparedRead, ..)`
  → untempered option logits per question; `forward_cancellable` checks `cancel` between layers (reads ≥ 16384
  tokens sync per layer, so a cancel stops the remaining layers; error `engine::Cancelled`).
- q-scale uses the reference's bf16 constants (REFERENCE.md correction 2); host YaRN tables in torch f32 order
  (inv_freq ≤ 1 ulp from the dump, cos/sin ≤ 1.2e-4 at 131072).
- Gate 1a (vs Q's oracle, `quant_tolerances.json`), all pass:
  - projections on identical operands, layers 0 (FP8) + 20 (NVFP4), 7 parts each: y rel-L2 ≤ 1.9e-6 (tol 2e-5);
    emulated xq16 0 mismatches.
  - teacher-forced layers 0/3/20/22/33: dequant rel-L2 ≤ 7.1e-5 (tol 2.5e-4), worst row 3.0e-4 (1.1e-3);
    emulated ≤ 3.6e-3 (1.2e-2), worst row 3.9e-2 (0.16).
  - dequant end to end, 59 accuracy reads ≤ 32K: KL mean 3.0e-7, max 4.2e-6 (tol 2e-5), max |Δp| 1.4e-3 (5e-3),
    top-1 59/59, worst layer rel-L2 = 0.63 × tolerance, final-norm rel 4.9e-4 (2e-3), |Δlogit| 5.8e-3 (0.025).
  - emulated set level: KL mean 9.7e-3 (≤ 0.03), median 1.2e-3 (≤ 8e-3), top-1 94.9% (≥ 93%).
- Gate 1b vs BF16 (`option_probs_f32`, 59 accuracy questions): dequant KL mean 1.16e-2, median 7.2e-4, top-1
  100%; emulated KL mean 1.46e-2, median 2.3e-3, top-1 98.3%. Chunk noise control (dequant, chunk 1024 vs
  8192/4096): KL mean 7.4e-9, max 4.4e-7.
- CHECKPOINT A numbers (RTX 5090, `nemo_run --bench`, `--prealloc --max-seq 131072`, random ids, forward +
  readout wall, median):

  | T | dequant-f16 | emulated |
  |---|---|---|
  | 1024 | 78.6 ms (12.7 reads/s) | 84.4 ms (11.9 reads/s) |
  | 8192 | 0.744 s (1.34 reads/s) | 0.791 s (1.26 reads/s) |
  | 65536 | 15.4 s | 16.0 s |
  | 131072 | 55.1 s | 56.3 s |

- Memory at 131072 (dequant): weights 14.81 GiB; arena 5.11 GiB (residual 2.0 + Q 1.0 + K/V 0.5 + attn 1.0 +
  chunk scratch 0.61; emulated 5.30); rope tables 0.06 GiB. Device used by the process ≈ 20.1 GiB (23.50 GiB
  device minus 3.38 GiB of other processes); load peak 15.28 GiB over the pre-load level. 128K fits with ~8 GiB
  free. Table: `memplan::plan_table` (`GROUT_MEMLOG=1 nemo_run --bench ...`).
- `len_131072` fixture (no oracle dump exists): runs in 55.5 s, p = [0.5779, 0.4221]; chunk 2048 vs default gives
  the same probabilities to 7 digits.

Open:
- Glue kernels (RMSNorm one row per CTA, `qkv_rope_pack`, SiLU-mul) are untuned; at 1K the read is within ~10% of
  the cuBLAS-linear bound (~72 ms), at 128K attention dominates (~45 s of 55 s).
- JIT warm-up: fmha variants per `kv_len` divisibility class and EVEN_K (P3 prewarm).
- Packed layouts and per-token position ids: done in P5 (see "P5 packed mode").

## Orchestrator checkpoint log

- **CHECKPOINT 0 (user, 2026-12-16):** all PLAN §2 recommendations approved; unattended run, orchestrator decides later
  checkpoints from gate data.
- **CHECKPOINT A (orchestrator, 2026-12-17): ship dequant-f16 (W4A16/W8A16 + cuBLAS f32-acc) as the default mode.**
  Both Gate 1a and 1b pass for both modes. Reasons: dequant-f16 is closer to BF16 (KL mean 1.16e-2 vs 1.46e-2,
  top-1 100% vs 98.3% on 59 accuracy reads; Q's 99-question set 0.0092/99% vs 0.0120/96%), closer to NVIDIA's own
  vLLM serving (KL 0.0081 vs 0.0120), tightly testable (same-mode KL 3e-7 vs a chaotic W4A4 mode whose legal variants
  differ by KL 0.011), and ~4-7% faster than emulated. Emulated stays as an opt-in mode and the reference for P4
  native kernels; native W4A4 can only ship opt-in (it carries the emulated mode's drift).
  Reads (dequant, prealloc 128K): 1K 78.6 ms, 8K 0.744 s, 64K 15.4 s, 128K 55.1 s; 128K peak ≈ 20.1 GiB process
  (weights 14.81 + arena 5.11 GiB) — fits.
- **CHECKPOINT A revised (user, 2026-12-17): native (W4A4/W8A8 on the tensor cores, P4) is the default mode** of
  `grout-decision`, `run_decision.sh` (`MODE`) and `nemo_run`. Speed ~2.3x at 1K / ~1.9x at 8K, -9 GiB device memory,
  KL vs BF16 0.0135 (dequant 0.0116), top-1 100% on the 59 accuracy questions. dequant-f16 remains available as
  `--mode dequant-f16` for the closest-to-BF16 accuracy; oracle tests and tools (`nemo_kld`, `nemo_reference`,
  `nemo_server_e2e` golden / packed / disconnect, `LoadOptions::default`) stay pinned to dequant-f16.

## Server (agent S, P3)
- Done: `grout-decision` (`src/decision_main.rs`, `src/nemotron_decision/server/`, `run_decision.sh`), API frozen in
  `API.md`: `/v1/decisions` + `/api/v1/decisions` (hosted body, transformers answers), `/v1/systemone` (vLLM native
  schema adapter, vLLM answer shapes; fixture `testdata/nemotron_decision/server/systemone_vllm.json` generated in
  the vLLM image by `scripts/decision_systemone_fixtures.py`), `/v1/models`, `/health`. Bounded admission (429),
  queue / request deadlines (503 / 504), read-granularity round-robin, disconnect cancellation, per-request
  token / attention caps, RAII release. Gate 3 CPU part: `cargo test --release --test nemo_server` (13 tests,
  ~1.3 s; mutation-checked: removing round-robin or the disconnect guard fails them).
- Prepare cost (CPU, measured through the mock server, single request, no contention): 1K tokens 12.7 ms, 8K
  106 ms, 64K 847 ms, 128K 1.75 s (~13 us/token). 90% of it is `Preparer::mark_control_tokens`, which tries all
  1000 control tokens at every byte (32K-token state: mark 351 ms vs tokenizer encode 24 ms;
  `cargo test --release --test nemo_server prepare_cost -- --ignored --nocapture`). Fix (prompt.rs, owner P): only
  try tokens at positions whose byte is a first byte of some control token (index tokens by first byte, keeping
  longest-first order); all 1000 added tokens start with `<` or `[`, so ordinary text is skipped in O(1) per byte.
  Preparation overlaps earlier requests' GPU reads (blocking pool, `--prepare-threads 2`) but adds to the latency of
  a lone request (~14% of an 8K MVP read).
- GPU executor wired (`server/engine_exec.rs`; dequant-f16 default, `--mode emulated` opt-in). Gate 3 e2e passes
  (`tests/nemo_server_e2e.rs`, under gpu-run): 50 golden cases / 56 questions up to 32K tokens through the real
  binary vs `nemotron_decision_ref/dequant_f16`, worst max |dp| 1.39e-3 (tol 5e-3), no choice flips; GPU
  disconnect test: worker free 507 ms after the client drops a 20K-token, 3-question request (per-layer cancel),
  later reads never run. Startup ~5.6 s (load 1.6 s from page cache, arena 1.73 GiB at 32K / 2.86 GiB at 64K,
  prewarm 3.8 s). Device use after load 18.5 GiB of 31.4 at 32K.
- JIT first use: the cuTile kernels compile one variant per divisibility class of the read length (odd, 2, 4, 8,
  16, 32, 64+), ~0.2-0.6 s each even from the disk cache. The prewarm runs one synthetic read per class (127, 130,
  132, 136, 144, 160, 192, 256, 1024, 4096; `GROUT_DECISION_PREWARM`); afterwards no request length in 139..5139
  paid a compile (before: 140 -> 474 ms, 144 -> 194 ms on first use).
- Latency (2026-12-17, RTX 5090, dequant-f16 MVP, `--max-seq 65536`, `scripts/decision_bench.py`, one noul
  question, sequential client, 3 samples; service = GPU read, prepare = CPU tokenization):

  | read tokens | wall p50 | prepare | queue | service |
  |---|---|---|---|---|
  | 1022 | 92 ms | 12 ms | 0.1 ms | 79 ms |
  | 8187 | 849 ms | 106 ms | 0.1 ms | 743 ms |
  | 65531 | 16.6 s | 858 ms | 0.1 ms | 15.8 s |

  4 concurrent clients at 1K: wall p50 319 ms = queue 216 ms + service 80 ms + prepare 23 ms (one read at a time).
  Hosted (2026-12-16): Jev 1K ~135 ms / 8K ~160 ms / 64K ~540 ms; Gemini 163 / 265 / 850 ms.

## P5 packed mode (agent T, 2026-12-17)

Code: `fmha_masked.rs` (block-mask attention + host tile plan), `packed.rs` (`PackedBatch`, rope table gather,
`Engine::forward_packed` / `run_packed`), engine hooks in `engine.rs::layer` (per-token rope tables, masked
attention when `Engine::packed` is set), `readout.rs::run_prepared` routes masks, server `read_kwargs` layouts.
Tests `tests/nemo_packed.rs`; benches `examples/nemo_fmha_masked_bench.rs`, `examples/nemo_packed_bench.rs`;
reference `scripts/nemotron_decision_packed_reference.py` -> `nemotron_decision_ref/{bf16,dequant_f16}_packed/`,
fixtures `testdata/nemotron_decision/prepared_packed/` (state 1K/8K/24K x 4/8/32 questions x both layouts).

- Mask model: per token (group, segment); `allowed(i,j) = g_i == g_j && (s_j == 0 || s_i == s_j || all_i)`. One
  group per read (block-diagonal batches), segment 0 = state, `all_i` = state rows of `state_sees_all_questions`.
  Host classifies each (64 q x 64 k) tile full / partial / empty and reduces a q tile to <= 2 k-tile ranges + a
  masked set (range + 3 points); the kernel walks only those, builds the element mask only on masked tiles.
  Pad keys are in no group (no EVEN_K variant). Plan cost 0.2 ms (8K) - 5 ms (39K).
- Unit tests: plan vs brute force (all layouts, tiny/aligned/unaligned blocks, mixed batches); kernel vs f64 host
  reference, max |err| <= 2.7e-4, rel 2.5e-4.
- Kernel throughput (one layer, 32 q / 8 kv heads): per visited tile ~4-5% below the dense non-causal kernel
  (210 vs 221 TFLOP/s; a nested-runs variant was the same, a split masked/unmasked loop was worse: 178).
  State 8K + 8x200: none 6.17 ms vs dense 6.99 ms (0.88x), all 7.15 ms (1.02x); state 32K + 32x200: none 100.3 vs
  113.9 ms (0.88x), all 116.7 (1.03x). Accuracy mode for the same request: 8 x 5.3 = 42 ms / 32 x 82 = 2624 ms.
- RoPE with explicit positions: the engine's position-indexed tables (cos/sin/q-scale) are gathered per token
  (`nemo_gather_rows_f32`) into per-forward tables, then the unchanged `qkv_rope_pack` runs. The q-scale uses each
  token's own restarted position, as upstream.
- Gate 5 (`gate5_packed_vs_oracle`, dequant-f16): 12 packed cases / 128 questions up to 28.9K tokens vs the
  dequant_f16 packed oracle: KL mean 5.9e-7, max 6.4e-6, top-1 100%, max |dp| 1.7e-3 (tol 5e-3), worst |dlogit|
  8.3e-3 (tol 0.025), worst layer rel / tolerance 0.76. Quality vs BF16 packed: KL mean 6.68e-3, top-1 95.3% ==
  the oracle's own drift on the same set (6.66e-3, 95.3%).
- End to end (dequant-f16, `nemo_packed_bench`, accuracy = mean of 2 reads x questions):

  | state x questions | packed T | accuracy | packed none | packed all |
  |---|---|---|---|---|
  | 8K x 8 | 9979 | 7.94 s | 0.93 s (8.5x) | 0.97 s (8.2x) |
  | 8K x 32 | 15259 | 25.1 s | 1.42 s (17.7x) | 1.57 s (16.0x) |
  | 32K x 8 | 34555 | 41.7 s | 5.52 s (7.5x) | 5.69 s (7.3x) |
  | 32K x 32 | 39835 | 166.8 s | 6.42 s (26.0x) | 7.04 s (23.7x) |

- Multi-read batching (block-diagonal `PackedBatch` of accuracy reads; same plan/kernel): reads/s one at a time
  vs batch 4/16/32: 128 tokens 86 -> 105/108/110 (1.28x); 256: 48 -> 52/55/55 (1.14x); 1K: 12.6 -> 13.3 (1.05x).
  Small because a single read is already GEMM-bound at >= 128 tokens (~14K tok/s either way). Not wired into the
  server scheduler (not worth the complexity at these gains); batched logits differ from single reads by <= 1e-3
  (GEMM shape-dependent summation).
- Server: `read_kwargs.decision_attention_layout` (both `/v1/systemone` and, as an extension, `/v1/decisions`)
  accepts `state_sees_no_questions` / `state_sees_all_questions`; the executor runs them via `run_prepared`.
  `nemo_server_e2e packed_requests_match_reference`: 12 packed requests through the real binary, worst |dp|
  1.69e-3, usage counts the state once.

Open:
- Server prewarm covers only the accuracy kernels; the first packed request at a new length divisibility class
  pays the masked-kernel / gather JIT (~0.3-0.5 s). Add packed prewarm reads if packed traffic matters.
- Packed reads are length-limited like accuracy reads (whole read <= max_seq); the request attention-cost limit
  counts T^2 for a packed read (an over-estimate of the block-masked cost).
- Emulated mode: the packed path is mode-agnostic (only rope + attention change) but Gate 5 ran dequant-f16 only
  (no emulated packed oracle dumps).

## P4 native fast linears (agent F), 2026-12-16
- `src/dense_fp4.rs` (shared, outside the model dir): dense NVFP4 W4A4 GEMM (one block-scaled `mmaf_scaled` per K
  tile, checkpoint layout as is: codes U8 `[N, K/2]` + e4m3 `[N, K/16]`, no repack), FP8 W8A8 GEMM (MXFP8 MMA with
  unit e8m0 scales = exact e4m3 products), scalar `alpha` epilogue, store or beta = 1 accumulate (any output row
  stride), NVFP4 / FP8 activation quantizers (f16 or f32 in), and SwiGLU fused with the down-input quantization.
  Tiles: NVFP4 128x128x128 LAT 3; FP8 128x128x64 LAT 4; quantizer 64x256 (sweep in `examples/dense_fp4_bench.rs`:
  NVFP4 BN/BM 256 or BK 256/64 collapse to ~480 TF/s; FP8 BN or BM 256 -> 150 TF/s; quantizer 16x128 ran at 720 GB/s,
  64x256 at ~1.6 TB/s).
- Microbench (`dense_fp4_bench --rows 1024,8192,65536`; 64K = 8 chunks of 8192 rows; random data; TFLOP/s;
  cuBLAS = `gemm_f16_f32out`; quantizer = f16 in -> packed out, us per call):

  | shape (N x K) | rows | cuBLAS f16 | NVFP4 (x cuBLAS) | FP8 (x cuBLAS) | NVFP4 quant | FP8 quant |
  |---|---|---|---|---|---|---|
  | qkv 6144x4096 | 1K / 8K / 64K | 215 / 211 / 210 | 723 / 859 / 859 (3.4 / 4.1 / 4.1) | 494 / 635 / 617 (2.3 / 3.0 / 2.9) | 9 / 51 / 404 | 10 / 43 / 336 |
  | o 4096x4096 | 1K / 8K / 64K | 219 / 225 / 223 | 718 / 866 / 849 (3.3 / 3.8 / 3.8) | 555 / 617 / 593 (2.5 / 2.7 / 2.7) | 9 / 51 / 405 | 10 / 42 / 331 |
  | gate_up 28672x4096 | 1K / 8K / 64K | 210 / 236 / 237 | 799 / 836 / 828 (3.8 / 3.5 / 3.5) | 444 / 365 / 384 (2.1 / 1.6 / 1.6) | 10 / 56 / 406 | 10 / 46 / 331 |
  | down 4096x14336 | 1K / 8K / 64K | 226 / 227 / 218 | 756 / 875 / 846 (3.4 / 3.9 / 3.9) | 563 / 646 / 610 (2.5 / 2.8 / 2.8) | 25 / 199 / 1565 | 21 / 233 / 1840 |

  The quantizers run at ~1.5-1.7 TB/s (DRAM bound); the down input's quantization is fused into the SwiGLU in the
  engine. FP8 gate_up (only layers 0-3, 33) is the weak spot at 1.6x. FP8 is still worth it: 99 linears = ~25% of
  the linear FLOPs.
- Kernel parity (`tests/nemo_fp4_gemm.rs`): quantizer codes + block scales bit-exact vs `quant_emu` host (synthetic
  edge blocks incl. -0, ties, underflow, saturation, f16 subnormals), vs `quant_vectors.json`, and vs the oracle's
  layer 0 / 20 `act_codes` (0 mismatches). GEMMs vs cuBLAS on identical (exactly representable) operands:
  rel-L2 2.6e-8..1.6e-7 (NVFP4, real L20 weights + oracle activations), 5.9e-8..6.4e-6 (FP8, L0), 2-6e-7 synthetic
  (tails M = 1/37/200/333, zero / saturated / subnormal-scale blocks, strided + accumulate output). Native vs the
  emulated f16 GEMM (f16-rounded operands): 1.3-3.6e-4 rel-L2.
- Engine `Arith::Native` / loader `ArithMode::Native` (opt-in; `nemo_run|nemo_kld --mode native`, server
  `--mode native`): packed weights only (`Linear::w = None`), activations packed into the `xq` scratch.
- Gate 4 (native vs emulated oracle): projections L0/L20 1.3-3.6e-4 rel-L2; teacher-forced layers 0/3/20/22/33
  rel-L2 6.7e-3 / 4.5e-4 / 4.5e-3 / 3.7e-3 / 6.1e-3 (tol 1.2e-2), worst row <= 5.4e-2 (tol 0.16); set (59 questions,
  reads <= 32K): KL mean 0.0178 (<= 0.03), median 0.0016 (<= 8e-3), top-1 96.6% (>= 93%). Grout emulated vs the same
  oracle: 0.0097 / 0.0012 / 94.9%.
- Quality vs BF16 (same 59 questions): dequant KL mean 0.0116 / median 7.2e-4 / top-1 100%; emulated 0.0146 /
  2.3e-3 / 98.3%; native 0.0135 / 1.7e-3 / 100%.
- End to end, ABBA (dequant, native, emulated, native, dequant), `nemo_run --prealloc --max-seq 131072 --bench
  1024,8192,65536 --repeat 5`, median s per read: 1K 0.0792/0.0793 dequant, 0.0839 emulated, **0.0348/0.0349 native
  (2.27x)**; 8K 0.744/0.761, 0.791, **0.402/0.405 (1.87x)**; 64K 15.77/15.92, 16.08, **13.02/13.03 (1.22x, attention
  bound)**. Device used after reads: 23.51 GiB dequant, 23.69 emulated, **14.41 native (-9.1 GiB)**; load peak 18.66 ->
  9.01 GiB. Linears 13.81 GiB f16 -> 4.60 GiB packed; the native activation scratch is +0.19 GiB vs dequant (it
  reuses the emulated `xq` buffer, sized for f16, ~2x what packed needs).
- SwiGLU + quantize fusion: 8K 0.395 s fused vs 0.400 unfused (`GROUT_NEMO_NATIVE_FUSE=0`), 1K 0.0344 vs 0.0339
  (noise level; kept on).
- Open: FP8 gate_up tiles (1.6x), fuse the RMSNorm -> NVFP4 quantization (qkv / gate_up inputs) and the attention output -> O quantization;
  FP8 tiles for 1K rows; persistent / stream-K tiles for the 1K tail; offer `dense_fp4` to Qwen4 / Inkling prefill.

## Final integration (orchestrator, 2026-12-17)

Stack (linear): plan xupoyozq → bench rymqwvxk → skeleton xoqmtxxq → P0/P2/P1 merges (loypuqvy, ourutvqs, qwwzrmol)
→ P1 engine mrqmrmpp → CHECKPOINT A ouzyzzrr → P3 server wtulvrpy, trqyttxk → prompt speedup lotvoorn → P5 packed
qqumpmnm → P4 native kozqxtrp → this record.

Re-verified on the final tip (logs `~/.cache/grout-nemo/final/`):
- CPU: nemo_prompt 5/5 (Gate 2), nemo_server 14/14 (Gate 3, mock).
- GPU unit: nemo_rope 3/3, nemo_engine 4/4, nemo_dequant 3/3, nemo_quant_emu 4/4, nemo_fp4_gemm 10/10, nemo_packed 4/4.
- Gate 1a/1b (nemo_reference --ignored): 5/5 pass (dequant same-mode KL mean 3.0e-7, max|dp| 1.39e-3).
- Gate 4 (nemo_kld --mode native --ref emulated): KL mean 1.78e-2 ≤ 0.03, top-1 57/59 = 96.6% ≥ 93%.
- Gate 5 packed: KL mean 5.9e-7 vs oracle, quality equal to the oracle's own BF16 drift.
- Server e2e (real binary): 50 cases/56 questions worst |dp| 1.39e-3; 12 packed requests 1.69e-3; disconnect test pass.

Modes: dequant-f16 is the default (CHECKPOINT A). `--mode native` (W4A4/W8A8 tensor-core GEMMs) is opt-in:
2.27x faster at 1K, 1.85x at 8K, 1.22x at 64K, -9.1 GiB device memory, KL vs BF16 0.0135 vs 0.0116 (top-1 100% both
on 59 questions). Making native the default is a user decision (speed/memory vs slightly higher drift).

Open items:
- Server prewarm doesn't cover the packed (masked fmha + gather) kernels: first packed request per length class pays
  ~0.3-0.5 s JIT. A JIT seed for grout-decision (like qwen4_jit_seed.sh) would cover all.
- Attention-cost request limit counts T² for packed reads (overestimates).
- Multi-read batching (`PackedBatch`) exists in the engine but is not wired into the scheduler (only 1.05-1.28x at ≥128 tokens).
  (Done in the follow-up round, native mode: see "Follow-up: native default + multi-read batching".)
- Native beta=1 epilogue loads and stores the same f32 tensor in one cuTile kernel (known same-tensor hazard, see
  memory cutile-perf-pitfalls); tests pass, watch for drift.
- No PyTorch reference above 32K tokens: q-scale steps ≥2 (positions ≥32768) are only checked vs formula/rope_reference.json.
- (Done in the review round: checkpoint / dump paths default to `../hf_models/...` with `GROUT_NEMO_MODEL` / `GROUT_NEMO_BF16` / `GROUT_NEMO_REF` overrides, in Rust (`eval::model_dir` etc.) and the Python scripts.)
- Later (plan): FP8/FP4 attention for long reads (128K = 55 s, ~83% attention); fuse quantizers into RMSNorm/attn-out;
  FP8 gate_up tile tuning; offer dense_fp4 to Qwen4/Inkling prefill; move fmha_noncausal_bench into benchmarks/.

## Review round, engine / loader (agent E, 2026-12-17)

REVIEW_NEMOTRON_DECISION.md items 1.5-1.7, 1.9, 1.11, 1.12, 2.3, 2.5, 2.6, 2.8, 4.1-4.3, 4.4.1, 4.5, 4.6.
- Bit-identity vs the pre-review build (`nemo_run --prepared`, 8 fixtures incl. 16385 tokens and two packed
  reads, x dequant / emulated / native = 24 runs, 72 option-logit lines): identical, also with
  `GROUT_NEMO_ARENA_POISON=1` (arena filled with NaN bytes: no kernel reads arena memory it did not write, so
  the arena is now allocated without a memset). `rms_norm_eps` is now read from config.json (1e-5 here).
- Gates on the review tip: Gate 1a/1b unchanged (dequant same-mode KL mean 2.98e-7, emulated set 9.73e-3 /
  94.9%, BF16 1.16e-2 / 1.46e-2), Gate 4 (2/2), Gate 5 packed (KL 5.9e-7), unit tests all pass.
- Native arena: `xq` sized for one packed activation (bytes, not the emulated f16 groups) and no SwiGLU `h`
  buffer with the fused quantizer: 5.30 -> 5.06 GiB at 128K (-242 MiB; memlog -226 MiB). Device used after a
  128K prealloc: 22.76 GiB dequant vs 13.51 native (-9.25 GiB). `memplan::plan_table` takes the ArithMode.
- prepare_packed (2.5, not changed): 0.10-0.23 ms per packed forward (T = 256 .. 15K) vs 151 ms (1K state +
  4 questions) / 925 ms (8K + 8): <= 0.1% of a request.
- ABBA (`nemo_run --prealloc --max-seq 131072 --bench 1024,8192 --repeat 5`, medians): dequant 1K 0.0792 /
  0.0788 / 0.0792 / 0.0792 s (A B B A), 8K 0.754 / 0.748 / 0.753 / 0.753; native 1K 0.0348 / 0.0347 / 0.0350 /
  0.0348, 8K 0.402 / 0.401 / 0.401 / 0.401: no change.
- Paths: `eval::{model_dir, bf16_dir, ref_dir}` (`GROUT_NEMO_MODEL` / `GROUT_NEMO_BF16` / `GROUT_NEMO_REF`,
  default `<repo>/../hf_models/...`); the Python scripts use the same variables and defaults.

## Review round: server operations (agent S, 2026-12-17)

REVIEW_NEMOTRON_DECISION.md items 1.2, 1.3, 1.4, 1.8, 3.1, 3.2, 3.4 (http/engine_exec parts):
- `CancelToken` is one `AtomicU8` (started bit + outcome none/done/cancelled/queue/deadline); start, queue timeout,
  deadline, completion and disconnect are each one CAS, so the handler's answer and the worker's totals always
  agree (also for the request deadline vs the last read's completion, not only the queue timeout).
- `request_timeout` covers the body read, the prepare-permit wait and the preparation (504); the body reader
  counts bytes itself (413 for declared and chunked bodies, no error-string sniffing).
- Worker death: a guard marks the worker dead on any exit, `worker_error` holds the panic, queued requests fail
  503 at once; `/health` 503.
- Shutdown: SIGINT or SIGTERM; after axum drains, `Scheduler::shutdown_and_join` waits for the worker so the
  engine (CUDA context) drops on its thread before exit. CLI timeouts validated; `--max-seq` clamped to the
  checkpoint maximum before the arena is sized.
- Prewarm reads are built by the checkpoint's Preparer (real template / labels / readout token); packed
  (`state_sees_no_questions`) prewarm for the odd/2/4/8/16 classes: first packed request per class 390-470 ms ->
  25 ms; worker ready 5.0-5.7 s -> 6.8-6.9 s (A/B with interleaved runs, warm JIT disk cache, loaded host).
  `GROUT_DECISION_PREWARM_PACKED=` (empty) turns it off.

## Review round, kernels (agent K, 2026-12-17)

`REVIEW_NEMOTRON_DECISION.md` items 1.1, 2.4, 2.7.1, 2.7.2, 4.4.2, 4.4.3. Outputs bit-identical to the base on Gate 4
(native, 59 questions: every prob equal) and Gate 5 (packed, 128 questions x 2 runs: every logit bit equal).
- 1.1 masked FMHA running max: the review's mechanism is right (a q tile straddling two reads of a block-diagonal
  batch walks the first read's keys first; the second read's rows took the masked score -1.275e29 as their max,
  `p = 1`, V summed into `acc`) but it never changed an output: every real row sees its own key, and the first
  allowed key rescales by `alpha = exp2(-1.3e29 - m) = 0` exactly. Fixed anyway (floor -1e20, above the masked score,
  bit-identical, no speed change): rows with no allowed key in masked tiles now give 0. Their only instance is
  padding rows (unused). The "inf in V -> NaN" concern is not specific to this: any masked inf in a walked tile gives
  0 * inf in the P·V MMA in every flash kernel. Test: `leading_masked_tile*` cases (key-less padding rows must be 0;
  fails with the old floor).
- 2.4: `MaskPlan::sched` / `runs_base` removed (`stats.runs` still counted; the test checks it by brute force).
  Hoisting the q-row metadata loads out of the k loop measured 1.5-2% slower (ABBA, 8K+8x200 and 32K+32x200), so
  they stay in the masked branch.
- 2.7.1 CTA order: grouped m tiles (`Tiles::gm`, auto 16 for >= 128 n tiles). gate_up 8192 rows: FP8 375 -> 569-597
  TF/s, NVFP4 813 -> 869; narrow shapes (o / down / qkv) keep row-major (grouping lost 1-5% there).
- 2.7.2 RMSNorm -> quantize fusion (`dense_fp4::rms_quantize_*`, engine `rms_quant_native`, off with
  `GROUT_NEMO_NATIVE_FUSE=0`): 8192 x 4096 99 us vs 182 us unfused (needs occupancy 2: 145 us without).
- End to end native, ABBA base/new/new-without-RMS-fusion x2 (`nemo_run --mode native --prealloc --max-seq 131072
  --bench 1024,8192,65536 --repeat 5`, median s): 1K 0.0346/0.0350 -> 0.0337/0.0340 (order only) -> 0.0331/0.0330
  (-5%); 8K 0.397/0.405 -> 0.393/0.395 -> 0.389/0.390 (-3%); 64K 13.00/13.10 -> 12.99/12.95 -> 12.88/12.98 (-1%).
- 4.4.2 beta = 1 same-tensor epilogue: kept, regression test `acc_epilogue_stress` (8192 x 4096 outputs, 2048 CTAs,
  both CTA orders, NVFP4 and FP8: 6 single accumulations exact to one rounding per element vs prev + stored product,
  plus a chain of 5). Removing the pattern needs a second f32 residual (2 GiB at 131K) or a separate add pass.
- 4.4.3: `is_zero3` now broadcasts `is_zero` (quantizer tests bit-exact).

## Follow-up: native default + multi-read batching in the server (agent N, 2026-12-17)

Native mode is the default (CHECKPOINT A revised above). Multi-read batching is wired into the scheduler.

- Batching measured first (native, `nemo_packed_bench` LENS / MIX, 64 distinct synthetic reads per length, random
  filler tokens, one 2-option question, best of 2 passes; reads/s one at a time via `run_prepared` vs
  `Engine::run_batch`):

  | read tokens | one at a time | batch 4 | 8 | 16 | 32 |
  |---|---|---|---|---|---|
  | 128 | 105.8 (9.5 ms) | 2.31x | 2.50x | 2.71x | 2.92x |
  | 256 | 85.9 (11.6 ms) | 1.52x | 1.65x | 1.76x | 1.75x |
  | 512 | 58.4 (17.1 ms) | 1.18x | 1.26x | 1.25x | 1.25x |
  | 1024 | 30.3 (33.0 ms) | 1.14x | 1.13x | 1.13x | 1.13x |
  | 2048 | 14.8 (67.6 ms) | 1.05x | 1.04x | 1.04x | 1.04x |

  Mixed lengths 128..2048 (log-uniform, mean 650, 128 reads, greedy batches in arrival order): 42.8 reads/s ->
  50.6 (8 reads / 4096 tokens, 1.18x), 50.3 (16 / 8192). Native single reads below ~512 tokens are launch / tail
  bound (128 tokens: 13.5K tok/s vs 31K at 1K), which batching fills; dequant mode was GEMM-bound already
  (1.05-1.28x, P5), so batching pays mainly in native mode.
- **Bit-identity.** Packed back to back, mixed-length batches differ from single reads by up to 0.5 in a logit
  (max |dp| 0.11, top-1 flips on near ties): a read starting mid-tile meets its keys in different attention tiles
  (another online-softmax order), and native's activation quantization amplifies the ulp-level differences (the
  chaotic W4A4 behaviour of REFERENCE_QUANT.md). Same-length batches whose reads start on 64-token boundaries
  were bit-identical, and the native GEMMs / quantizers / norms are row-independent, so `PackedBatch::aligned`
  starts every read at a multiple of 64 (the attention tile; padding tokens in groups of their own): **batched
  logits are bit-identical to single reads in native mode**, in any batch order, for accuracy and shared-state
  reads mixed (`nemo_packed multi_read_batch_matches_single_reads`: 18 reads / 43 questions / 20.9K tokens, 0 of
  36 differ; `nemo_server_e2e native_default_vs_bf16_and_batching`: 50 golden requests from 16 concurrent clients,
  40 reads batched, answers equal to the sequential pass). Cost of the alignment: mixed 1.23x -> 1.18x; 200-token
  reads 2.02x -> 1.65x (padded to 256). dequant-f16 batches still differ by <= 2.5e-3 in a logit (cuBLAS picks
  shape-dependent kernels; `--batch-max-reads 1` for strict reproducibility there).
- Scheduler (`server/scheduler.rs` `run_batched`): a head read <= `batch_max_tokens` (aligned length) is joined by
  the next read of further queued requests in queue order (a request whose read does not fit keeps its place),
  then by further reads of the batched requests one per request per pass; all go back to the tail in batch order.
  Admission per request (queue timeout / start CAS / cancellation, so a cancelled request is never pulled in);
  in-batch cancel only when all members are cancelled; `service` = batch time shared by tokens; a failed or
  panicking batch is re-run read by read (`batch_fallbacks`). Defaults `--batch-max-reads 32`,
  `--batch-max-tokens 4096` (load test: 2048 / 4096 / 8192 gave 116 / 120 / 117 req/s at 256 tokens and 32.3 /
  34.6 / 34.2 at 1K; 4096 keeps a batch at ~130 ms). `/health` totals `batches`, `batched_reads`,
  `batch_fallbacks`, and `executor` (`engine native`). Mock tests (`nemo_server`, 5 new): coalescing within limits,
  fairness + token budget (a lone 16-read request runs batches of its own reads; a short request arriving
  meanwhile runs in the next batch), failure / panic fallback, per-request cancellation and queue timeout inside /
  before a batch (mutation-checked: skipping the candidate admission fails it), concurrent mix releases everything.
- Server under load (`scripts/decision_bench.py --concurrency 32 --repeat 8`, one noul question, `--max-seq
  32768`; ABBA A = untouched base build, B = this change; req/s over the timed phase, wall p50 / p90 ms):

  | server | 256 tokens (263) | 1K tokens (1022) |
  |---|---|---|
  | base, default dequant-f16 | 39.5 req/s, 807 / 814 | 12.6 req/s, 2544 / 2547 |
  | base `--mode native` (A1 / A2) | 80.0 / 79.4, 399 / 400 | 30.4 / 30.2, 1051 / 1052 |
  | new `--batch-max-reads 1` | 79.5, 402 / 403 | 30.2, 1058 / 1059 |
  | new default (native + batching, B1 / B2 / B3) | 113.8 / 113.7 / 120.0, 262-296 / 299-391 | 34.0 / 34.0 / 34.6, 923-942 / 925-942 |

  (B1 / B2 counted raw read lengths against the token budget, B3 the 64-aligned lengths now in the code.)
  Sequential latency unchanged (server wall p50 1K / 8K: base native 34.6 / 383.8 and 34.4 / 390.6 ms, new 34.9 /
  388.6, 34.6 / 390.0, 35.0 / 385.7 ms); `nemo_run --prealloc --max-seq 131072` ABBA native 1K 33.0 / 32.9 / 33.0 /
  33.0 ms, 8K 0.3857 / 0.3854 / 0.3856 / 0.3848 s.
- Native memory fit (`GROUT_MEMLOG=1`, server): `--max-seq 32768`: weights 5.60 GiB, arena 1.68 GiB, process
  ~7.6 GiB; a 25K-token read 2.3 s. `--max-seq 131072`: arena 5.06 GiB, process ~11.1 GiB, no growth during a
  125,126-token read (45.0 s). Startup native 10.3-11.1 s vs dequant 6.9-7.3 s (warm JIT disk cache): the prewarm
  takes 8.5-9.1 s vs 5.1 s because the native quantizer / GEMM kernels add ~1.2-1.4 s per length divisibility class
  (127 / 130 / 132 / 136 / 144); load 1.6 s either way.
- Quality of the default through the server (`native_default_vs_bf16_and_batching`, 50 golden cases / 56
  questions <= 32K vs the BF16 sidecars' answers): KL mean 0.0140, top-1 55/56.
- Open: the native prewarm could shrink if the dense_fp4 kernels took their row count as a plain f32 (no
  divisibility variants; not tried).


## Review round, FP8 attention + O-quant fusion (agent A, 2026-12-17)

`REVIEW_NEMOTRON_DECISION.md` 2.7.3 (FP8/FP4 attention for long reads) and the second half of 2.7.2 (fuse the
attention output -> O-projection quantization). Flag off, outputs are bit-identical to the base: Gate 4 (native vs
emulated, 59 questions, every prob equal, KL mean 1.778e-2 57/59 as before), Gate 5 (128 packed questions, every
dumped logit bit equal to agent K's `packed_logits_new.txt`), `nemo_run --prepared` option logits on 8 fixtures x
{dequant, native} equal to a build of the base change; `nemo_engine`, `nemo_packed`, `nemo_fp4_gemm` pass.

- **FP8 attention, opt-in** (`--attn fp8` / `GROUT_NEMO_ATTN=fp8` on `nemo_run`, `nemo_kld` and `grout-decision`;
  `EngineConfig::attn`; `src/nemotron_decision/fmha_fp8.rs`, test `tests/nemo_fmha_fp8.rs`, bench
  `examples/nemo_fmha_fp8_bench.rs`). Both products on the sm_120 MXFP8 block-scaled MMA: Q, K e4m3 with e8m0 scales
  per (token, 32 dims) after a 128 x 128 Hadamard rotation (`GROUT_NEMO_ATTN_ROT=0` off), V e4m3 with e8m0 scales
  per (32 keys, channel), P as e4m3(P * 256) with a constant 2^-8 scale, f32 accumulation, the f16 kernel's online
  softmax. Q/K/V are quantized once per layer into an arena buffer (`kv8`, 0.77 GiB extra at 131K). The packed
  (block-masked) variant uses the `fmha_masked` plan walk; with an accuracy-mode plan it is bit-identical to the plain
  kernel (test).
- Kernel (`nemo_fmha_fp8_bench`, 32 q / 8 kv heads, random data): 8K 4.98 -> 2.67 ms/layer (220 -> 412 TFLOP/s),
  32K 80.0 -> 42.4 ms (220 -> 415 TFLOP/s); quantize 0.16 ms (8K) / 0.60 ms (32K). Tile sweep: 64x64, latency 2,
  occupancy 2 is best (64x128 +1.6%, occupancy 3 344, BM 128 110-150 TFLOP/s).
- End to end native (`nemo_run --mode native --prealloc --max-seq 131072 --bench 1024,8192,65536,131072 --repeat
  3`, ABBA f16/fp8/fp8/f16, median s): 1K 0.0327/0.0331 -> 0.0321/0.0322 (-2%); 8K 0.379/0.390 -> 0.3145/0.3149
  (-18%); 64K 12.80/13.00 -> 7.93/7.98 (-38%); 128K 50.3/50.6 -> 28.75/28.91 (-43%).
- Accuracy, dequant mode (clean, implementation noise ~1e-8): KL(f16 attention || fp8) mean 9.0e-4 over 59
  questions (max 1.4e-2 control_tokens, top-1 59/59); vs BF16 1.362e-2 (f16 1.163e-2), top-1 59/59. Without the
  rotation 1.21e-3 and 57/59 vs BF16.
- Accuracy, native mode vs BF16. Native is chaotic (W4A4 rounding amplifies 1-ulp changes: KL(native f16 || native
  f16 with qk_scale - 1 ulp) = 1.16e-2), so each configuration was run at four qk_scale nudges
  (`GROUT_NEMO_QK_SCALE_ULP` = 0, -1, -2, +3; KL mean, top-1):

  | attention | u0 | u-1 | u-2 | u+3 | mean | top-1 avg | max KL, T >= 16K |
  |---|---|---|---|---|---|---|---|
  | f16 | 0.0135 59/59 | 0.0116 59/59 | 0.0166 58/59 | 0.0171 57/59 | 0.0147 | 58.25 | 2.6e-2 |
  | fp8, no rotation | 0.0234 57/59 | 0.0131 55/59 | 0.0193 57/59 | 0.0242 56/59 | 0.0200 | 56.25 | 4.0e-2 |
  | fp8 (rotated, shipped) | 0.0164 58/59 | 0.0156 58/59 | 0.0107 58/59 | 0.0192 55/59 | 0.0155 | 57.25 | 2.4e-2 |

  The brief's gate (KL mean <= 0.016, top-1 100%) is inside the noise: f16 itself misses top-1 100% at 2 of 4
  nudges. The flips are the same low-margin questions in both (control_tokens margin 0.25 but KL-heavy, len_00192
  0.08, syn_choice_20k 0.07, state_null 0.07). No long-context outlier (max KL at T >= 16K 2.4e-2 vs 2.6e-2).
- Packed (Gate 5 set, dequant, `GROUT_NEMO_ATTN=fp8`): KL vs the f16 packed oracle mean 6.7e-4 (max 5.1e-3, top-1
  99.2%); vs BF16 packed 7.51e-3 / 94.53% (f16 6.68e-3 / 95.31%, oracle drift 6.66e-3), inside Gate 5's quality bar
  (1.5x oracle drift, -2 points). The strict same-arithmetic layer / logit bars fail by design.
- Dropped variants (dequant KL vs f16, kernel TFLOP/s at 8K): f16 P·V 1.28e-3 / 269; second e4m3 term for Q 1.23e-3 /
  343, for K 8.0e-4 / 288; K mean smoothing 4.0e-3 (worse); Q quantized and rotated inside each attention CTA 9.0e-4 /
  308 (the separate Q pass is cheaper).
- Recommendation: make fp8 the native default for long reads (it is within the native-mode noise and 1.7x faster at
  64K-128K), or default for T >= 8K if a strictly unchanged short-read path is wanted. Left opt-in in this round.
- **2.7.2 O-projection quantize fusion: not done (push back).** Upper bound measured with a hack build that skips the
  O-input quantization entirely (wrong outputs, timing only; ABBA, `--max-seq 16384 --bench 1024,8192 --repeat 7`):
  1K 0.0330 -> 0.0324 s (-1.9%), 8K 0.3886 -> 0.3844 s (-1.1%), the same size as run-to-run drift (f16 ABBA arms
  differ 2.7% at 8K). A fused epilogue would recover only part of that and needs quantizing epilogues in three
  attention kernels (the f16 one is shared with Qwen4). Revisit if the attention epilogue changes for other reasons.

## Review + follow-up integration (orchestrator, 2026-12-17)

Merged S, C, E, K (review round) and N, A (follow-up). Merge fixes: K's fused RMSNorm->quantize helper ported to
E's refactor (config `native_fuse`, `rms_eps`, `LinearData`, 256-byte aligned NVFP4 scale offset), K's
`acc_epilogue_stress` test updated for the removed weight-scale fields. Gates on the merged tip, all pass:
unit tests (rope 3, engine 4, dequant 4, quant_emu 4, fp4_gemm 12, fmha_fp8 6, packed 5 incl. Gate 5), Gates 1a/1b
5/5, Gate 4 (native vs emulated, KL mean 1.778e-2, 57/59, unchanged), nemo_server 25/25, nemo_prompt 9/9,
nemo_server_e2e 4/4 (native default vs BF16: KL mean 0.0140, 55/56).
Speed (`nemo_run --prealloc --max-seq 131072`, medians), native: 1K 33.1 ms, 8K 0.388 s, 64K 12.97 s;
native + `--attn fp8`: 1K 32.1 ms, 8K 0.313 s, 64K 7.93 s, 128K 28.8 s (arena +0.77 GiB).
Open decision for the user: FP8 attention as the native default (agent A recommends it, at least for reads >= 8K).

## FP8 attention default for long reads (orchestrator, 2026-12-17)

User decision: FP8 attention becomes the default for longer reads. `AttnPrecision::Auto { min_tokens }` (`--attn
auto`, the default; threshold `GROUT_NEMO_ATTN_FP8_MIN`, default 8192): native mode uses FP8 attention when the
forward's longest single read (`PackedBatch::max_read_len` for packed / batched forwards, so a batch of short reads
stays on f16 and bit-identical to single reads) is >= the threshold; dequant-f16 and emulated resolve `auto` to f16
(`AttnPrecision::for_mode`). `--attn f16|fp8` force one. The server prewarms FP8 reads at threshold + 1/2/4/8/16/0
tokens (`GROUT_DECISION_PREWARM_FP8`): first read per length class at 8K otherwise costs 0.7-2.6 s with a warm JIT
disk cache (of which f16 native costs 0.4-2.4 s too: the long-read chunk shapes were never prewarmed before).

## Short-read latency (Stage 0)

Agent P0, 2026-12-17, base pzxxnklm (`plans/done/PLAN_NEMOTRON_DECISION_SHORT_READ_LATENCY.md` §2). Measurement only; no code left behind.
Raw data, traces and scripts: `~/.cache/grout-nemo/sr/P0/` (`native_short.nsys-rep`/`.sqlite`, `nsys_stages.py`,
`sweep.log` + `sweep_parse.py`, `server_c1.json`, `p0_timing_instrumentation.diff` = the temporary env-gated
event/host timers used for the wall columns). Desktop GPU shared with Chrome and other agents' builds: run-to-run
noise 3-10% (host-side numbers up to 2x under CPU load); trends below are far outside that.

Native, `nemo_run --prealloc`, warm JIT, 1 read. GPU per stage = sum of kernel times per forward (nsys, median of 6):

| stage (x34 unless noted) | T=128 us | % | T=256 us | % | T=512 us | % | T=1024 us | % |
|---|---|---|---|---|---|---|---|---|
| embed (x1) | 2 | 0.0 | 3 | 0.0 | 5 | 0.0 | 8 | 0.0 |
| rms_quant (qkv) | 126 | 1.4 | 161 | 1.4 | 303 | 1.8 | 415 | 1.2 |
| qkv GEMM | 1028 | 11.3 | 1073 | 9.6 | 2307 | 13.7 | 3433 | 10.1 |
| qkv_rope_pack | 99 | 1.1 | 140 | 1.2 | 232 | 1.4 | 400 | 1.2 |
| fmha (f16) | 211 | 2.3 | 347 | 3.1 | 998 | 5.9 | 3662 | 10.8 |
| o_quant | 240 | 2.6 | 245 | 2.2 | 249 | 1.5 | 320 | 0.9 |
| o GEMM (acc) | 1076 | 11.8 | 1156 | 10.3 | 1140 | 6.8 | 2604 | 7.7 |
| rms_quant (gate_up) | 126 | 1.4 | 157 | 1.4 | 301 | 1.8 | 462 | 1.4 |
| gate_up GEMM | 2259 | 24.8 | 3298 | 29.4 | 5777 | 34.4 | 11208 | 33.0 |
| silu_mul_quant | 887 | 9.7 | 1330 | 11.8 | 1918 | 11.4 | 3865 | 11.4 |
| down GEMM (acc) | 3053 | 33.5 | 3048 | 27.1 | 3395 | 20.2 | 6891 | 20.3 |
| **GPU busy** | **9107** | | **11229** | | **16785** | | **33954** | |
| GEMMs / quantizers | 81.4% / 15.1% | | 76.4% / 16.9% | | 75.1% / 16.5% | | 71.1% / 14.9% | |

Layer formats (per projection, layers 0..33): qkv and o FP8 in 21 layers (0-18, 22, 25), NVFP4 in 13; gate_up and
down FP8 in 5 (0-3, 33), NVFP4 in 29. Per-call engine times at T=128: down NVFP4 87.2 / FP8 104.2 us, gate_up 70.2 /
97.5, o 27.7 / 34.2, qkv 23.5 / 34.7, silu_mul_quant NVFP4 28.0 / FP8 14.9 (NVFP4 is 2x the FP8 variant on the same
f32 input: 525 GB/s), o_quant NVFP4 5.0 / FP8 8.3 us. down at T=128..512 is flat (87-96 us NVFP4): latency-bound K
loop on 32-128 CTAs (BW floor ~20 us).

Wall vs GPU (temporary event timers, clean run, medians of 15; nsys for gaps/launches/syncs):

| T | fwd + readout wall ms | layer loop GPU span (events) ms | inter-kernel gaps (nsys) ms | host enqueue of 340 launches ms | ExecutionContext drop ms | readout (D2H + host dot) ms | wall - GPU busy ms |
|---|---|---|---|---|---|---|---|
| 128 | 9.41 | 9.14 | 0.10 (median gap 0.26 us) | 1.55 (1.8-4.1 under CPU load) | 0.2-0.45 (0.6-0.8 loaded) | 0.03 | ~0.3-0.4 (3-4%) |
| 256 | 11.26 | 10.99 | 0.10-0.24 | 1.49 | 0.2-0.4 | 0.03 | ~0.3-0.5 |
| 512 | 16.74 | 16.43 | 0.10 | 1.54 | 0.2-0.5 | 0.03 | ~0.4 |
| 1024 | 33.00 | 32.53 | 0.12 | 1.65 | 0.2-0.5 | 0.04 | ~0.5 |

- The host enqueues all 340 layer launches in ~1.5-1.9 ms while the GPU needs >= 9 ms: the GPU is fed from the first
  launch on (cuLaunchKernel API ~1.8 us each, 0.6 ms total under nsys). Gaps inside the layer loop are 0.1 ms total.
- Syncs per read (`Engine::forward` + `readout`): 4 `cuStreamSynchronize` (after `nemo_embed_bf16`, end of the layer
  loop, before and after the readout D2H in `read_rows_t`), 1 pageable ids H2D, 1 pageable 16 KiB D2H. The embed sync
  costs ~10-15 us (embed->layer-0 gap 9-15 us).
- The biggest host item on the critical path is dropping the forward's `ExecutionContext` after the final sync
  (releases ~340 launches' access leases; `cuStreamIsCapturing` + host frees): 0.2-0.45 ms idle GPU per read, up to
  0.8 ms with other builds running. Deferring that drop (keep the context until the next forward / drop it after the
  readout or on another thread) is a cheap bit-identical C1-style fix.
- Server (`decision_bench.py --concurrency 1 --repeat 20`, private port, 32K max-seq, headers; wall = Python client):

| target | tokens | wall p50 / p90 / max ms | total p50 ms | service p50 / p90 ms | prepare p50 ms | total - service p50 / p90 / max ms | wall - total p50 / max ms | engine `nemo_run` same T ms |
|---|---|---|---|---|---|---|---|---|
| 128 | 140 | 11.93 / 12.68 / 13.46 | 11.55 | 11.26 / 11.78 | 0.20 | 0.32 / 0.37 / 0.53 | 0.35 / 1.28 | 11.5 |
| 256 | 263 | 14.49 / 14.95 / 15.11 | 13.94 | 13.51 / 14.01 | 0.38 | 0.47 / 0.55 / 0.74 | 0.51 / 1.25 | 13.4 |
| 512 | 513 | 21.65 / 22.11 / 22.58 | 21.11 | 20.26 / 20.78 | 0.59 | 0.68 / 1.03 / 1.19 | 0.53 / 1.14 | 20.4 |
| 1024 | 1022 | 36.55 / 37.29 / 37.75 | 36.07 | 35.01 / 35.33 | 0.87 | 0.95 / 1.39 / 1.50 | 0.50 / 1.28 | 34.7 |

  service = engine time for the same length; total - service is mostly prepare (tokenization). Note the
  odd lengths: 140 vs 128 tokens costs +1.9 ms (2 m-tiles in every GEMM), 513 vs 512 +2.5 ms, so the per-M GEMM
  tiles matter more than the server.

Small-M tile sweep (`dense_fp4_bench`, all 36 tiles per format: BMxBN in {64,128}^2, BK 128 NVFP4 / 64 FP8, lat
2/3/4, gm 1/4/8; L2-warm weights and store epilogue, so absolute us are ~20-30% below the engine's). All small tiles
compile and run with the existing kernels: **no code change or JIT error** (only `N % bn`, `K % bk` checks, all met).
Best tile per (format, shape, M), us/call, gain vs the best 128x128 (lat/gm swept):

| fmt | shape | M=128 | M=256 | M=512 | M=1024 |
|---|---|---|---|---|---|
| NVFP4 | qkv | 64x128 l3 g1 15.5 (+43%) | 64x64 l2 g4 32.2 (+51%) | 64x64 l2 g8 53.3 (+29%) | 64x128 l3 g1 94.8 (+4%) |
| NVFP4 | o | 64x64 l2 g4 11.5 (+93%) | 64x64 l2 g1 23.4 (+72%) | 64x64 l2 g1 47.0 (+48%) | 64x64 l4 g1 77.3 (+17%) |
| NVFP4 | gate_up | 64x128 l3 g4 47.8 (+6%) | 128x128 85.9 (0) | 128x128 166.0 (0) | 128x128 315.1 (0) |
| NVFP4 | down | 64x64 l2 g4 32.8 (+107%) | 64x128 l3 g8 48.9 (+42%) | 128x128 77.2 (0) | 128x128 169.2 (0) |
| FP8 | qkv | 64x128 l4 g4 17.0 (+71%) | 128x128 30.4 (0) | 64x128 l4 g4 60.5 (+5%) | 128x128 106.8 (0) |
| FP8 | o | 64x64 l4 g1 13.4 (+117%) | 64x128 l4 g4 19.2 (+54%) | 128x128 35.0 (0) | 128x128 63.4 (0) |
| FP8 | gate_up | 128x64 l4 g1 85.4 (+11%) | 128x128 124.5 (0) | 128x128 241.7 (0) | 128x128 460.2 (0) |
| FP8 | down | 64x64 l4 g4 44.2 (+110%) | 64x128 l4 g1 64.4 (+47%) | 128x128 101.4 (0) | 128x128 215.7 (0) |

Worst tiles are 64x64 at M >= 512 (e.g. FP8 gate_up M=1024 1188 us vs 460) and lat 2 for FP8 (128x128 l2 is
1.5-1.7x slower than l4 on FP8 qkv/o/down). M=8192 best (128x128): NVFP4 qkv 813 / o 782 / gate_up 782 / down 821
TF/s, FP8 602 / 580 / 536 / 599. Projected G1 saving (bench deltas x layer counts): ~2.2 ms at T=128 (down 1.27, o
0.47, qkv 0.34, gate_up 0.14), ~1.4 ms at T=256, ~0.55 ms at T=512.

Quantizer tile probe (`--qtiles`, NVFP4 o input K=4096): QBR 64 -> 16 at M=128 5.0 -> 3.0 us, M=256 5.0 -> 4.5-4.6
(32 or 16), M >= 512 64 stays best (5.3 vs 7.3-7.5). The FP8 and silu-mul quantizers have no tile flag in the bench.

Gates:
- **G1 PASS**: small tiles beat 128x128 by far more than 10% on o / down / qkv at M = 128, 256 (and o/qkv NVFP4 at
  512): NVFP4 down M=128 +107%, FP8 o M=128 +117%. Dispatch must be per (format, shape, M): at M >= 512 128x128 wins
  on gate_up / down / FP8 o; FP8 wants lat 4 everywhere.
- **G3 PASS**: with the best G1 tile, NVFP4 o at M=128/256 reaches 374/367 TF/s = 48%/47% of M=8192 (782), NVFP4
  qkv M=256 400 = 49%; down's best M=128/256 tiles launch only 128 CTAs (< 170) and reach 56%/75% (NVFP4) of M=8192.
  Engine down is flat at 87-96 us from T=128 to 512 (latency-bound K=14336 loop), so split-K on down is the main
  target; o/qkv secondary.
- **C2 FAIL**: host launch + gap overhead at T=128 is ~0.3-0.4 ms (gaps 0.10 ms + out-of-loop host ~0.27 ms, mostly
  the ExecutionContext drop), < 1.0 ms. Enqueue (1.5-1.9 ms) stays below GPU time even after G1/G2/G3 (~6 ms
  projected). Do C1 (syncs, pinned ids, deferred context drop) instead; revisit graphs only if GPU time at T=128
  falls below ~3 ms.
- **A FAIL**: fmha is 2.3% / 3.1% / 5.9% of GPU time at T=128 / 256 / 512 (10.8% only at 1024).
- **S FAIL**: total - service p50 0.32 / 0.47 / 0.68 ms at T=128 / 256 / 512 (p90 0.37 / 0.55 / 1.03; max 1.19 at 512);
  most of it is prepare (tokenize 0.20 / 0.38 / 0.59 ms), which Track S does not touch. No tail spikes in service
  (p90 within 0.5 ms of p50).
- **G2 (not gated) worth it for silu_mul_quant**: quantizers are 15-17% of GPU time at T=128..512; silu_mul_quant
  NVFP4 alone is 0.81 ms (8.9%) at T=128 and 1.25 ms at 256 at ~525 GB/s with 112 / 224 CTAs, while the FP8 variant
  does the same input in half the time: ~0.4-0.6 ms to gain. o_quant is small (0.24 ms total; QBR 16 saves ~2 us x 13
  NVFP4 layers at T=128). rms_quant (3.7 us) is fine.

## Short-read latency (S: server path), 2026-12-17

Gate (plans/done/PLAN_NEMOTRON_DECISION_SHORT_READ_LATENCY.md Track S): implement only if `total - service` > 1.0 ms or tail spikes at
T = 128..512. **Not met; nothing implemented** (agrees with Stage 0). Base pzxxnklm, `grout-decision` native
defaults on a private port, `scripts/decision_bench.py --concurrency 1 --repeat 10` (now also reports
`x-grout-total-ms`, `total - service` p50/p90 and `wall - total`). Medians in ms:

| T | wall p50 / p90 | service | total | total - service p50 / p90 | of which prepare | queue | wall - total |
|---|---|---|---|---|---|---|---|
| 128 | 11.3 / 11.7 | 10.61 | 11.04 | 0.33 / 0.39 | 0.26 | 0.01 | 0.33 |
| 256 | 13.5 / 13.8 | 12.59 | 13.20 | 0.60 / 0.69 | 0.40 | 0.09 | 0.29 |
| 512 | 20.2 / 21.8 | 19.07 | 19.74 | 0.66 / 0.72 | 0.50 | 0.09 | 0.41 |
| 1024 | 36.1 / 38.1 | 34.50 | 35.58 | 1.07 / 1.10 | 0.81 | 0.10 | 0.47 |

- `total - service` is mostly prepare (tokenization, grows with T). Body read + parse + spawn_blocking handoff +
  response building is the residual 0.05-0.16 ms, so skipping `spawn_blocking` for small bodies could save
  < 0.1 ms (< 1% at T = 128). Rejected.
- `wall - total` (0.25-0.6 ms) is client-side Python http.client + JSON + loopback.
- Tail: no spikes in `total - service`. The wall p90 outliers at 512 / 1024 (+1.6 / +3 ms) are all in `service`
  (runs of consecutive slower GPU reads), i.e. Track C/G territory.
- Cold first request after startup (T = 246): prepare 0.6, queue 0.1, service 11.6, total 12.4 ms, no spike: prewarm
  reads use the real label ids, so the lm_head rows readout needs are already faulted in. `madvise(WILLNEED)` on the
  1 GiB lm_head mmap would only add page-cache pressure. Rejected.
- Prepare cost (perf of `grout-decision --mock`, 1000 requests at T = 1024, prepare 0.69 ms): HF `tokenizers`
  internals (NormalizedString alignment vectors, ByteLevel pre-tokenizer, BPE) and malloc/free/memmove (~30% of
  samples) dominate; JSON parse/`check_raw_numbers` ~3%. No cheap bit-identical cut: overlap with the GPU does not
  apply at concurrency 1 (nothing runs while one request prepares; under load preparation already overlaps the
  worker on the blocking pool), caching needs repeated states (benchmarks and most traffic send distinct ones), and
  a faster allocator would save ~0.05-0.15 ms (< 0.5% of wall) at the cost of a new dependency. Not done.
- Concurrency 32 (base reference): T = 256 116.5 req/s, 30.8K read tok/s, 255/256 batched; T = 1024 33.8 req/s,
  34.6K read tok/s, 255/256 batched.
- Logs / raw samples: `~/.cache/grout-nemo/sr/S/runs/{base1,mock}/`; runner `~/.cache/grout-nemo/sr/S/srv_bench.sh`.

## Short-read latency (T: tokenizers 1.0), 2026-12-17

`tokenizers` 0.20.4 -> 1.0.0 (released 2026-12-16; new crate split tk-encode / tk-serialize / tk-convert, SIMD
"bitcannon" pre-tokenizer FSMs for GPT-2 / cl100k / o200k / tekken / kimi patterns, perfect-hash vocab, scratch
pools; read-only `Tokenizer`, ids only (no offsets), no training). Feature `regex` (fancy-regex) is required:
Qwen4's Split pattern has no native FSM and fails at *encode* time without it (Nemotron = tekken and Inkling = o200k
run natively). Adapter `src/tok.rs` (`load`, `TokenizerExt::{encode_ids, decode_ids, added_tokens}`,
`without_added_tokens`, `with_added_special_tokens` for the nemo test); every user ported (nemo prompt, server
encoder / parse / qwen_* / api / http / worker, inkling + qwen4 engines, model.rs, examples, benches).

Parity (0.20.4 vs 1.0.0, `~/.cache/grout-nemo/sr/T/parity`, `tokparity <tokenizer.json> <name> <corpora...>`): per
tokenizer ~124-128K strings / 43 MB (hand-written multilingual + rare-script samples, 60K fragment-fuzz strings
mixing whitespace runs / contractions / digits in several scripts / emoji ZWJ / controls / noncharacters / PUA /
tag chars / added tokens and partial ones, 40K random-scalar strings over ~100 Unicode blocks incl. planes 1-3 and
16, 5K whitespace/digit runs, 10K lossy random-byte strings, whole corpora files of 0.27-1.3 MB and 9K slices):
**0 mismatches** for Nemotron-Decision, Inkling, Qwen4 (tokenizer-compat) in encode (add_special false and true;
`encode` and `encode_into`), decode (skip_special false/true), single-id decode over the whole vocab (131K / 200K /
248K ids), 200K random id sequences (partial UTF-8, specials), streaming TGI-style detok (`server::parse::Detok`) on
~25K id sequences; token_to_id over the vocab and the added-token tables identical. Repo gates: nemo_prompt
`prepared_reads_match_python` 77 cases / 372167 ids identical, `tokenizer_crate_matches_python` 362 corpus strings
(with and without added tokens), server tests (Inkling template + PromptEncoder line cuts, Qwen4 chat/tiktoken/
parse/stream) pass; 77 fixture requests through the server give byte-identical responses on all four builds below.

Prepare microbench (`examples/nemo_prepare_bench`, single thread, median ms of 2000, ABBA base/new/new/base;
"distinct" = 512 different wikitext windows, cold word caches):

| T | filler 0.20 -> 1.0 | varied 0.20 -> 1.0 | distinct 0.20 -> 1.0 |
|---|---|---|---|
| 128 | 0.071 -> 0.0057 | 0.071 -> 0.0057 | 0.072 -> 0.0057 |
| 256 | 0.149 -> 0.0086 | 0.136 -> 0.0077 | 0.136 -> 0.0088 |
| 512 | 0.333 -> 0.0150 | 0.294 -> 0.0129 | 0.286 -> 0.0153 |
| 1024 | 0.694 -> 0.0284 | 0.567 -> 0.0220 | 0.568 -> 0.0259 |

Raw single-thread encode (tokparity, wikitext prefix, µs, 0.20 `encode_fast` -> 1.0 `encode_into`): Nemotron 1000 B
140 -> 2.3, 4000 B 675 -> 8.7, 1 MB 200 ms -> 3.2 ms; Inkling 170 -> 2.3, 825 -> 8.7, 210 ms -> 3.6 ms; Qwen4
(fancy-regex Split, no FSM) 143 -> 18.9, 686 -> 76, 174 ms -> 20 ms (7-9x). grout-server chat tokenization only
gets faster (Inkling 3.3 MB cold PromptEncoder encode 13.6 ms, whole 21.5 ms).

Server (`srv_bench.sh` under gpu-run, c1 x10 at 128..1024 + c32, ABBA base/new/new/base interleaved with the
mimalloc builds; means of 2 runs, ms): prepare header 0.26 / 0.27 / 0.47 / 0.87 -> 0.08 / 0.09 / 0.09 / 0.15;
`total - service` 0.39 / 0.41 / 0.66 / 1.09 -> 0.17 / 0.22 / 0.19 / 0.33; wall p50 11.95 / 13.80 / 20.85 / 35.70 ->
11.40 / 13.70 / 20.30 / 34.95 (wall drifts ~1.5 ms across the session; the CPU-side columns are the clean signal).
c32: T=256 113.4/117.5 -> 111.8/116.5 req/s, T=1024 32.7/33.9 -> 32.2/33.6 req/s (noise), 255/256 batched.
Startup unchanged (15.7-18.6 s vs 15.9-17.8 s, prewarm-dominated); `Preparer::load` 240 -> 600 ms (1.0 load ~290
-> 460 ms plus the added-token-free copy via `to_json` / `from_json`, ~330 ms). RSS at ready 546 -> 636 MiB (glibc
keeps the load transients; with mimalloc 458 -> 461 MiB).

Dependencies: compiled crates 223 -> 244. Gone: onig + onig_sys (C), esaxx-rs (C++), derive_builder / darling,
monostate, macro_rules_attribute, unicode-normalization-alignments, rayon-cond, paste, pkg-config. New: tk-encode /
tk-serialize / tk-convert, bitcannon, hifijson, fancy-regex, ptr_hash (+ bitvec, rand 0.10, rdst, mem_dbg, colored,
tempfile, prefetch-index, fxhash), ahash, wide, unicode-normalization; lock bumps rayon 1.11 -> 1.12, memchr, regex-*.
Clean build of the tokenizers tree alone, -j 8: 12.0 s (0.20.4) vs 11.6 s (1.0.0). No C/C++ build left in it.

### mimalloc for grout-decision (T, 2026-12-17)

Cargo feature `mimalloc` (on by default): `#[global_allocator] mimalloc::MiMalloc` in `src/decision_main.rs` (and
`examples/nemo_prepare_bench`) only; grout, grout-server and the library keep glibc malloc (checked with `nm`).
mimalloc 0.1.52 (libmimalloc-sys 0.1.49, v3, C build via `cc`, no issues with gcc; +2 crates, ~3 s clean build).

2x2 grid {tokenizers 0.20.4, 1.0.0} x {glibc, mimalloc}, same session, ABBA order b / n / n-mi / b-mi / b-mi / n-mi /
n / b, plus a second new vs new-mi run (ABBAAB, c1 x30). Responses to the 77 fixture requests byte-identical in all.

| | prepare µbench T=128 / 1024 (ms) | server prepare 128 / 1024 | service 128 / 256 / 512 / 1024 (x30 runs) | startup | RSS ready / end / HWM (MiB) |
|---|---|---|---|---|---|
| 0.20 glibc | 0.071 / 0.694 | 0.26 / 0.87 | | 15.9-17.8 s | 546 / 571 / 630 |
| 0.20 mimalloc | 0.057 / 0.470 | 0.23 / 0.70 | | 10.8-12.2 s | 457 / 442 / 749 |
| 1.0 glibc | 0.0057 / 0.0284 | 0.08 / 0.15 | 11.38 / 13.68 / 20.41 / 35.22 | 15.7-23.2 s | 636 / 660 / 720 |
| 1.0 mimalloc | 0.0051 / 0.0272 | 0.12 / 0.15 | 10.87 / 13.03 / 19.80 / 34.49 | 11.1-13.1 s | 461 / 434 / 805 |

- With 0.20, mimalloc cuts prepare 20-33% (Track S's ~24% malloc share was right); with 1.0 the tokenizer barely
  allocates and the prepare gain is in the noise.
- The real win is elsewhere: GPU read `service` drops 0.5-0.7 ms at every T (c1 wall p50 12.10 / 14.37 / 21.13 /
  36.03 -> 11.60 / 13.70 / 20.60 / 35.37 ms, each mimalloc run below its glibc neighbours), i.e. host-side
  allocations in the worker's per-read path (per-chunk ExecutionContext / launch setup) cost ~0.5 ms per read on
  glibc. Startup prewarm (cuTile JIT + disk-cache loads) drops 15.5 -> 10.0 s. c32 throughput unchanged (noise).
- Cost: peak RSS +85-120 MiB (HWM 720 -> 805), steady RSS lower. Not profiled further; grout-server's JIT-heavy
  startup would likely gain too (not measured, out of scope).

## Short-read latency (G: dense_fp4 small-M kernels, agent G, 2026-12-17)

Track G of `plans/done/PLAN_NEMOTRON_DECISION_SHORT_READ_LATENCY.md`, base pzxxnklm. Changes: ylqosuyn (G1 GEMM tiles + prewarm lengths), kuovlont
(G2 quantizer tiles). G3 (split-K) built, measured, rejected. Raw data: `~/.cache/grout-nemo/sr/G/` (`sweep/`,
`nsys/` + `nsys_stages2.py`, `abba/`, `bitid/`, `g3_snapshot/` = the split-K code).

- **G1** (`dense_fp4::gemm_tiles`): when the default 128x128 tile launches at most one wave (<= 170 CTAs), use the
  first smaller tile that still fits one wave: 64x64 (NVFP4 lat 2 / FP8 lat 4), else 64x128 (lat 3 / 4). o / down
  (N = 4096): 64x64 to M = 128, 64x128 to 320; qkv (N = 6144): 64x128 for 65..192; gate_up unchanged. Past one
  wave the small tiles lost in the engine (two waves of 64-row tiles vs one of 128x128: o / down +13-30% at T =
  384 / 512, qkv +25% at T = 256), and 64x64 lost to 64x128 when it needed two waves (o / down at T = 140 / 256:
  1957 / 2078 vs 1541 / 1516 us per forward). A 10%-margin wave-cost model picked extra tail-wave pockets (o / down
  at 641..960, qkv 385..448) worth <= 5-10% and was not taken. `GROUT_DENSE_FP4_SMALL=0` turns G1 off.
- **G2** (`quant_tile` / `silu_quant_tile`): standalone quantizer (o input) NVFP4 16x256 to 256 rows (64x256 above),
  FP8 16x128 at every M; fused SwiGLU quantizer NVFP4 32x256 at every M (also 768 -> 630 us at 8192 rows in the
  bench), FP8 16x128 to 512 rows (16x128 lost at T = 1024 in the engine: 355 -> 530 us). The NVFP4 SwiGLU quantizer
  is still ~2x the FP8 one per row; its quantize math, not the tile, is the remaining cost.
- **Bit identity**: small tiles only re-tile the output (same K-tile MMA chain per element), quantizer tiles only
  partition rows / columns. Kernel tests `small_m_tiles_bit_identical` (704 GEMMs: NVFP4 + FP8, store + accumulate,
  M = 1, 37, 128, 140, 200, 256, 512, 1024, N x K = 4096x4096 / 6144x4096 / 4096x14336 / 1024x4096, every small
  tile + the dispatched one vs 128x128) and `quant_tiles_bit_identical` (448 runs). `nemo_run --prepared` option
  logits identical to the base on 22 fixtures (63..20000 tokens incl. odd lengths, multi-question, packed
  throughput layouts, 8193 / 16385). So KL vs BF16 / emulated is unchanged by construction (no KL run needed).
- **Per-stage GPU time** (nsys, us per forward, base -> G1+G2, T = 128 / 256 / 512): down NVFP4 2532 -> 1035 /
  2523 -> 1506 / 2784 -> 2765; down FP8 521 -> 242 / 527 -> 364; o FP8 717 -> 339 / 787 -> 528; o NVFP4 359 -> 152
  / 372 -> 217; qkv FP8 722 -> 460 (128); qkv NVFP4 306 -> 218 (128); silu_mul_quant NVFP4 806 -> 306 / 1240 -> 462
  / 1786 -> 919 (1024: 3521 -> 2098); o_quant FP8 175 -> 43. GPU busy 9.26 -> 5.78 / 11.13 -> 8.47 / 17.23 -> 16.12 ms.
- **Engine ABBA** (`nemo_run --mode native --prealloc --max-seq 131072 --repeat 7`, 2 rounds ABBA, mean of
  medians, ms): T=128 9.85 -> 6.28 (-36%); 140 10.93 -> 7.83 (-28%); 256 12.03 -> 9.25 (-23%); 320 12.85 -> 10.83
  (-16%); 384 14.10 -> 13.20 (-6%); 512 17.80 -> 16.68 (-6%); 513 19.85 -> 18.38 (-7%); 1024 34.35 -> 32.90 (-4%);
  8192 313.2 -> 313.9 (+0.2%, noise); 65536 8023 -> 8028 (+0.1%, noise). G1 alone (1 round ABBA): 128 9.6 -> 6.8,
  140 10.6 -> 8.6, 256 11.5 -> 10.3, 320 12.8 -> 12.0, 512 / 1024 unchanged; the rest is G2.
- **Server** (Track S `srv_bench.sh`, ABBA base/new/new/base, concurrency 1, wall p50 ms): 140 tok 12.0 -> 9.05;
  263 tok 14.35 -> 11.85; 513 tok 21.3 -> 19.8; 1022 tok 36.45 -> 34.9. Concurrency 32 req/s: T=256 115.0 ->
  116.9, T=1024 33.0 -> 33.8 (no regression).
- **JIT / prewarm**: each new tile is a cuTile variant per row-count divisibility class. `PREWARM_ACCURACY`
  (server/engine_exec.rs) gains 120, 122, 124, 129 (small tiles below 128 / odd 64x128) and 513, 514, 516, 520 (the
  128x128 o / down, 64x256 quantizer and FP8 SwiGLU tiles above 320 / 256 / 512 rows, which the base prewarmed at
  127..144). Checked with `nemo_run --bench <prewarm lengths>,<probe lengths>`: no JIT on any probe length
  109..5001 after them (the base also had none). Reads of 107..119 tokens (below the server's minimal prewarm
  prompt, ~120 with the noul template) still compile 1-2 64x64 variants once (~0.2-0.5 s).
- **G3 split-K rejected.** Stage 0's gate passed (o NVFP4 at M = 128 / 256 ~47-48% of its M = 8192 efficiency), so a
  deterministic split-K was built (per-slice f32 partials `[S, Mp, N]` in a 64 MiB per-stream scratch, fixed-order
  reduction kernel with the alpha / beta = 1 epilogue). It lost everywhere on top of G1: bench (us/call, S = 1 / 2 /
  4) NVFP4 down M=128 33 / 40 / 42, M=256 48 / 59 / 67, o M=128 11.6 / 18.6 / 20.5; engine nsys with every GEMM
  split (T = 128): down NVFP4 1028 -> 1296 (S=2) / 1360 (S=4) us, o NVFP4 153 -> 237 / 269, qkv FP8 465 -> 657 /
  632; busy 5.66 -> 6.97 / 7.40 ms. With 64-row tiles the K loop is no longer the limit; the partial store + reduce
  pass cost more than the extra CTAs gain. Not kept (code in `g3_snapshot/`), so no KL gate was needed.

## Short-read latency (C1: syncs, pinned staging, context drop) (agent C, 2026-12-17)

Change `nemo short-read C1` (engine.rs; 3 lines in packed.rs `run_packed`; nemo_run bench loop):
- Token ids go H2D from a persistent pinned staging buffer (grown to a power of two >= 4096 ids), the embedding runs
  in the same `ExecutionContext` as the layers (no sync after the embedding), and `Engine::forward_full(..,
  readout_rows)` enqueues the readout rows' D2H (pinned) behind the last layer, inside the forward's final sync.
  `read_rows` returns those prefetched rows; other rows go through the pinned buffer with one sync (the redundant
  pre-copy sync is gone). `run_read` (server accuracy reads) and `run_packed` (packed / batched) prefetch.
- A per-engine reaper thread (`CtxReaper`) drops each finished forward's (idle) `ExecutionContext` off the critical
  path (Stage 0: 0.2-0.45 ms of lease release per read, 0.6-0.8 ms under CPU load). Still one fresh context per
  forward / per layer (no lease build-up); the engine's drop joins the thread. `GROUT_NEMO_CTX_REAPER=0` = inline.
- `GROUT_NEMO_HOST_TIMING=1` prints each short forward's host enqueue and wall time.
- Syncs (nsys, `cuStreamSynchronize`): 4 per read before (after the embedding, end of the layers, before and after
  the readout D2H) plus a pageable H2D and a pageable D2H; now 1 per `run_read` / `run_packed` read, 2 for
  `forward()` + `readout()`. `prepare_packed` (packed.rs / fmha_masked.rs) still syncs ~7 times per packed forward
  (H2D of positions / mask via `sync_on`, 3 `zeros` allocations): not changed (not this track's files).
- Bit-identical option logits vs the base change on 14 fixtures / 49 questions (63, 127, 128, 129, 193 tokens,
  multi_question, syn_choice_1k, packed card_pipeline_throughput / tp_20_questions / tp_long_state_4q,
  choice_256_options 6632, len_08193 (FP8 attention), len_16385 and syn_choice_20k (per-layer path)).
- Tests: nemo_fp4_gemm 10/10, nemo_engine 4/4, nemo_packed 3/3 + ignored 2/2 (Gate 5, batch == single reads),
  nemo_server 25/25, nemo_server_e2e 4/4 (--ignored).
- ABBA (`nemo_run --mode native --prealloc --max-seq 131072 --bench ... --repeat 7`, bench loop = `run_read`, 2
  rounds, mean of 4 medians per arm): T=128 9.572 -> 9.235 ms (-3.5%), 256 11.585 -> 11.088 (-4.3%), 512 16.947 ->
  16.515 (-2.5%), 1024 33.335 -> 32.725 (-1.8%), 8192 308.5 -> 306.7 (-0.6%); 65536 (1 round, `--bench 65536`)
  7964 -> 8035 ms (+0.9%, inside the A-arm spread 7809-8118).
- Server ABBA (`srv_bench.sh`, c1 wall p50 ms, A1/A4 vs B2/B3): 128: 11.4/11.4 vs 11.1/10.9; 256: 13.5/13.5 vs
  13.3/13.2; 512: 20.5/20.3 vs 19.8/20.0; 1024: 34.6/34.4 vs 34.4/34.1. c32 req/s: 256: 117.4/116.2 vs 116.9/116.9;
  1024: 33.6/33.8 vs 33.4/33.8 (no regression).
- C3 (pre-formatting per-launch generic strings): only the f16 FMHA launch (9 strings x 34 layers) formats generics
  in this track's files; the native layer's other launches live in dense_fp4.rs / rope.rs. Stage 0: the host
  enqueues 340 launches in ~1.5 ms while the GPU needs >= 9 ms, so this cannot move wall time. Not done.

## Short-read latency (C2: CUDA graphs) (agent C, 2026-12-17)

Change `nemo short-read C2` (engine.rs only). Done on the user's request although Stage 0's gate (>= 1 ms host
overhead at T=128) failed.
- Exact-length graphs, no buckets: native-mode single reads with T <= 2048 (`GRAPH_MAX_T`), no dump, not packed /
  batched (those stay eager). The graph holds the embedding + 34 layers (341 nodes); the pinned ids H2D, the Q-pad
  memset and the readout D2H stay eager on the same stream (one sync). Replayed with `inkling::engine::RawGraph`
  (driver API, no per-replay lease tracking). Same kernels and arguments as the eager forward, so bit-identical
  without any kernel change, and whatever tile dispatch `dense_fp4` picks for that M is captured (G1/G2 included).
  Buckets were rejected: padding to 64-row buckets costs real GPU time (Stage 0: 140 tokens +1.9 ms over 128) and
  needs a device-side kv_len in fmha whose cuTile variant depends on the length's divisibility.
- Policy: a length is captured on its second read (the first runs eagerly and JIT-compiles its variants, and
  `dense_fp4::sm_count()` is initialized before any capture); LRU of 32 graphs (`GROUT_NEMO_GRAPH_CACHE`); the cache
  is cleared when the arena is reallocated or released. Capture + instantiate + upload: 2.7-3.7 ms host per length
  (T=300..2000, warm JIT), ~0-2 MiB device per graph. `GROUT_NEMO_GRAPH=0` = off, `=always` = capture on the first
  read (tests; a cold-JIT capture takes ~1.2 s but works), `GROUT_NEMO_GRAPH_LOG=1` logs captures.
- Dequant-f16 / emulated forwards are excluded: they allocate inside the forward (cuBLAS / fake-quant temporaries)
  and their graphs failed to relaunch (`cuGraphLaunch` invalid argument). As a guard, a failed replay disables
  graphs for the engine and falls back to eager. If a future native kernel path allocates inside the forward (e.g.
  split-K scratch from `api::zeros`), this guard turns graphs off; keep scratch in the arena.
- Server prewarm unchanged (`PREWARM_ACCURACY` incl. G's lengths): exact-length graphs gain nothing from prewarm
  lengths that real requests do not repeat. Risk: traffic with > 32 recurring lengths thrashes the LRU (each
  recapture ~3 ms host, GPU idle meanwhile).
- Bit-identical (`GROUT_NEMO_GRAPH=always`, every short read through a graph) on the 14 C1 fixtures, both on top of
  C1 and on C1 + G1 + G2. Tests: nemo_fp4_gemm 12/12, nemo_engine 4/4, nemo_packed 5/5, nemo_server 26/26,
  nemo_server_e2e 4/4, also with `GROUT_NEMO_GRAPH=always`.
- ABBA on C1 + G1 + G2 (scratch merge; `nemo_run ... --bench --repeat 7`, 2 rounds; median / mean of the 4 per-run
  medians, ms): quiet: T=128 5.74 -> 5.535 (mean 5.857 -> 5.613, -4%), 256 8.39 -> 8.40 (8.402 -> 8.390), 512
  15.535 -> 15.39 (15.808 -> 15.723), 1024 31.03 -> 30.755 (31.06 -> 31.55, one 33.95 outlier), 8192 301.1 -> 301.2
  (301.2 -> 302.2). With 8 busy-loop CPU burners: 128 5.855 -> 5.555 (-5%), 256 8.425 -> 8.225, 512 15.535 ->
  15.31, 1024 31.0 -> 30.67. On top of C1 alone (no G), quiet: 128 9.93 -> 9.66, 256 11.83 -> 11.50, 512/1024 flat.
- Server ABBA on C1 + G (`srv_bench.sh`, c1 wall p50 ms, A1/A4 vs B2/B3): 128: 8.1/8.0 vs 7.8/7.7; 256: 10.9/10.8
  vs 10.6/10.6; 512: 18.1/18.1 vs 17.6/18.7; 1024: 32.5/32.6 vs 31.8/31.9. c32 req/s: 256: 120.0/119.9 vs
  120.1/119.9; 1024: 35.1/34.4 vs 34.5/34.7 (flat; batches stay eager).
- Net: ~0.2-0.3 ms per short read (3-5% at T=128 after G), nothing measurable at T >= 8192.

## Short-read latency: integration (orchestrator, 2026-12-17)

Merged: Stage 0 record (tssroyqn), S (ytsvlkqr, bench columns), T (kmvtmtnr tokenizers 1.0, porunmmy mimalloc),
G (ylqosuyn G1 + kuovlont G2; G3 split-K rejected), C (kqxtlxsq C1 + pknvllzm C2). TODO.md conflicts were pure
appends (union). Not done: A (fmha 2-6% of GPU time) and C3 (host already ahead of the GPU).

- Bit-identity: `~/.cache/grout-nemo/sr/C/bitid.sh` (14 fixtures, 63..20000 tokens, packed, FP8-attention and
  per-layer paths) on the merge, default and `GROUT_NEMO_GRAPH=always`: identical to the base build.
- Tests: lib 102, nemo_fp4_gemm 12, nemo_engine 4, nemo_packed 3, nemo_server 25, nemo_prompt 9,
  nemo_server_e2e 4 (--ignored); nemo_engine + nemo_packed also with `GROUT_NEMO_GRAPH=always`. All pass.
- Server ABBA (`srv_bench.sh`, 20 requests per length, order base / merge / merge-no-mimalloc x2 / merge / base),
  concurrency 1 wall p50 ms, base -> merge: 140 tokens 11.2 -> 7.6 (-32%), 263 13.35 -> 10.35 (-22%),
  513 19.95 -> 17.45 (-13%), 1022 34.2 -> 31.5 (-8%). Concurrency 32: 117-120 -> 119 req/s at T=256,
  33.8-34.6 -> 34.5 at T=1024 (flat).
- mimalloc on top of C1: the 0.5-0.7 ms service gain T measured on the base build is gone (merge vs
  merge-no-mimalloc within noise, 0-0.3 ms); C1's context reaper removed the same frees from the critical path.
  It still shortens startup (ready ~13.5 s vs ~20 s with no-mimalloc, prewarm), so it stays on by default.

## Zero-warmup / autotune (cond): Phase 3 conditional-graph primitive (agent B, 2026-12-17)

`grout::cuda_graph_cond` (`src/cuda_graph_cond.rs`, router `src/cuda_graph_cond/router.{cu,ptx}`), independent of
Nemotron types. Tests `tests/cuda_graph_cond.rs`, bench `examples/cond_graph_bench.rs`.

- **Platform:** driver 620.73.04 (CUDA 13.x API), toolkit 13.5. `cuGraphConditionalHandleCreate`,
  `CU_GRAPH_COND_TYPE_SWITCH`, `cuStreamBeginCaptureToGraph`, `cuGraphAddNode_v2` are all in grout's driver bindings
  (`cutile::cuda_core::sys` = cuda-bindings 0.5, bindgen'd from cuda.h, dlopen shims: a missing symbol on an old driver
  returns NOT_FOUND instead of failing to load). `ConditionalGraph::build` checks `cuDriverGetVersion` (SWITCH
  >= 12080, IFs >= 12040); `CondKind::best_supported()`.
- **Router / `cudaGraphSetConditional` from Rust:** it is a CUDA device-runtime builtin. nvcc emits
  `.extern .func cudaGraphSetConditional` and the linked SASS is `CALL.ABS.NOINC` to an absolute address the driver
  patches at module load, so plain `ptxas` / `cuModuleLoadData` on the PTX resolve it: no libcudadevrt link, no
  `-rdc`. The router is a ~20-line CUDA C kernel (`router.cu`, loops fully unrolled so the 112-byte param block stays
  out of local memory), committed as `compute_75` PTX with `.version 8.4` (JIT-compiles on any CUDA >= 12.4 driver,
  any arch >= sm_75); loaded once per device with `load_module_from_ptx` like the cuda-oxide kernels. No nvcc at
  build or run time (regenerate commands in router.cu). cuda-oxide was not needed (and has no binding for the
  builtin); cuTile cannot call it.
- **API:** `ConditionalGraph::build(&stream, d_t_ptr, LenType::{I32,F32}, &bounds /* <= 8, ascending */,
  CondKind::{Switch,Ifs}, |ctx: &ExecutionContext, regime| -> Result<()>)`; `unsafe launch(&stream)`;
  `regime_for(t)` (host mirror: first bound >= t; t < 1 or t > last bound runs no body); `body_node_counts()`.
  Graph = router kernel node (1 thread) -> one SWITCH node (size n), or n size-1 IF nodes in parallel (fallback).
  Bodies are captured with `cuStreamBeginCaptureToGraph` into the node's body graphs, one fresh `ExecutionContext`
  per body, dropped after upload + sync (same lease rule as `RawGraph`). `PlainGraph` = public `RawGraph` twin
  (Option A) for benches/tests.
- **Tests** (`gpu-run -M 6`, 6+1 pass, 0.6 s): every `t` in `0..=2049` plus -5, 4096, i32::MAX picks the right body,
  SWITCH and IFs, one instantiated graph re-launched each time; bodies = a cuTile kernel reading `d_t` launched via
  `.execute(ctx)` (grid = regime cap) + a memset; f32 length word; 64 launches with different `t` queued without
  sync each see their own `t`; `PlainGraph` agrees; bad bounds rejected.
- **Microbench** (`cond_graph_bench <nodes> <iters> <rounds>`, 7 regimes = PLAN §2.3 bounds, body = `nodes`
  dependent trivial cuTile launches over grid cap/64, H2D of `t` from pinned + launch, modes interleaved ABBA,
  medians in us; raw logs `~/.cache/grout-nemo/zw/cond/bench_{1,100,340}.txt`):

  | nodes/body | pattern | enqueue A / SWITCH / IFs | GPU A / SWITCH / IFs | e2e A / SWITCH / IFs |
  |---|---|---|---|---|
  | 340 | T=128 | 3.3 / 4.4 / 8.4 | 253.8 / 261.9 / 268.7 | 258.0 / 266.1 / 273.1 |
  | 340 | T=1024 | 7.7 / 11.0 / 8.8 | 263.9 / 272.0 / 275.0 | 269.1 / 277.3 / 279.5 |
  | 340 | mixed (64 lengths) | 3.9 / 5.0 / 8.8 | 265.9 / 273.2 / 277.3 | 270.2 / 278.2 / 282.3 |
  | 100 | mixed | 3.4 / 4.6 / 8.4 | 81.2 / 89.7 / 93.9 | 85.8 / 94.2 / 98.2 |
  | 1 | mixed | 6.0 / 8.0 / 13.7 | 4.5 / 13.8 / 16.4 | 9.2 / 18.3 / 21.0 |

  SWITCH costs a **fixed ~8 us of GPU time per launch** (independent of body size: +8.1 at 340 nodes, +8.5 at 100,
  +9.3 at 1), IFs ~12-14 us; host enqueue +1-3 us (SWITCH) / +5 us (IFs). Host-dispatch switching between 7
  graphs costs nothing measurable (mixed vs fixed T within noise). nsys (1-node bodies, `--cuda-graph-trace=node`):
  H2D end -> first kernel 1.4 us for a plain graph vs 5.1 us to the router of the conditional graph, router 1.1 us,
  router end -> body kernel 3.5 us. Build: 7 plain 340-node graphs 12.1 ms total vs 20.0 ms for one SWITCH graph
  (19.5 IFs).
- **Verdict:** Option A (host-dispatched per-regime graphs, agent Z) is strictly faster; Option B adds ~8 us per
  short read (~0.15% of a 5.5 ms T=128 read: inside the 1% gate but not "matches or beats A") and has more
  constraints (no event/host/alloc nodes in bodies; PDL edges inside conditional bodies untested). Recommendation:
  ship A; keep B as an available primitive (e.g. for a future device-side loop / CUDA-graph-only server path where
  the host must not know `t`). Not wired into the engine (`engine.rs` is Z's).
- **Integration recipe (if B is wanted later), on top of Z's regime capture:**
  1. Z's engine owns `d_t` (i32, 1 word, arena) written by H2D from pinned staging before each forward, and a
     regime table `bounds[r] = cap_r` (from `dense_fp4::sm_count()` / `Dims`), plus a capture fn
     `capture_regime(ctx, r)` that enqueues `embed + 34 layers` at `cap_r` (kernels read `d_t`).
  2. Build once (lazily on the first short read, or at startup after JIT prewarm of every regime's kernels: capture
     only records, the JIT happens at capture time otherwise):
     `ConditionalGraph::build(&self.stream, dptr(&arena.d_t), LenType::I32, &bounds, CondKind::best_supported()?,
     |ctx, r| self.capture_regime(ctx, r))`. Store it next to the regime graphs; clear it whenever the arena is
     reallocated/released (it references arena buffers, like the regime graphs).
  3. Per read with `t <= bounds.last()`: H2D ids + `t` (as today), `unsafe { g.launch(&self.stream) }`, readout D2H,
     one sync. Fall back to A / eager if `build` fails (old driver, a body op not allowed in conditional bodies) or a
     launch fails. Gate with an env switch (e.g. `GROUT_NEMO_GRAPH=cond`) and bit-identity check: bodies are the same
     captures as A, so logits must match A bit for bit.
- Reproduce: `cargo test --release --test cuda_graph_cond --no-run`, then
  `gpu-run -m cond -M 6 -- target/release/deps/cuda_graph_cond-* --test-threads=1`;
  `cargo build --release --example cond_graph_bench`, `gpu-run -m cond -M 4 -- target/release/examples/cond_graph_bench 340 200 4`.

## Zero-warmup / autotune (tuneattn, agent T2, 2026-12-17)

Autotuning of every Nemotron cuTile kernel outside `src/dense_fp4.rs` (attention + glue) on `cutile::tune`.

Code:
- `src/nemotron_decision/tuned.rs`: per-site launch parameters, precedence env override
  (`GROUT_NEMO_TILE_<SITE>=k=v,...`, e.g. `GROUT_NEMO_TILE_ATTN_FP8=lat=1`; the old `GROUT_NEMO_FMHA8_TILE` still wins
  for FP8 attention) > provenance-checked record `benchmarks/tuning/<arch>/nemo_attn_*.json` / `nemo_glue_*.json`
  (`Record::load_verified` against the site's cuTile module `_SOURCE_HASH`, arch, cutile version; bucket `t=<n>` applies
  from n tokens up; refused / missing record = built-in) > built-in defaults (which carry the winners).
  `GROUT_NEMO_TUNED=0` ignores records, `GROUT_NEMO_TUNED_LOG=1` prints what loaded, `GROUT_TUNING_RECORD_DIR` moves
  the directory (default `benchmarks/tuning` under the cwd, else under the crate root). Loaded once (OnceLock).
  `Site::valid` clamps illegal entries (attention `bn` must be 64 = the block-masked tile, `bm` <= 64 = the arena's
  row padding, quantizer blocks multiples of 32). Sites: `attn_f16` (keyed so Z's device-`d_t` f16 fmha can use the
  same `tuned::attn_f16(cap)`), `attn_fp8`, `attn_fp8_quant`, `attn_masked`, `attn_fp8_masked`, `glue_rope`,
  `glue_embed`.
- Launch sites read their params from it (engine f16 fmha + embed, `rope::launch_qkv_rope_pack`,
  `fmha_fp8::{launch_quant, launch_fmha_fp8, launch_fmha_fp8_masked}`, `fmha_masked::launch_fmha_block_masked`);
  explicit-parameter variants `launch_quant_blocks`, `launch_fmha_fp8_tiles`, `launch_fmha_fp8_masked_lat_occ`,
  `launch_fmha_block_masked_lat_occ` for the tuner. `model::TunedDefaults` (Qwen3) skips `nemo_*` records.
- `examples/nemo_autotune_attn.rs`: sweep = one synthetic layer per bucket at engine shapes, every candidate checked
  for bit-identity against the built-in config first (non-identical legal configs are timed but recorded Invalid),
  trials in cutile `TrialLog`s `~/.cache/grout-nemo/zw/tuneattn/<site>.<bucket>.trials.jsonl` (resumable; a config
  that killed the process is recorded Invalid on restart); emit = per-bucket winners coalesced (one config per run of
  buckets within 1% of each bucket's best, `--pick` to force) -> record. Raw logs / emit tables: same directory
  (`*.log`, `emit.txt`).

Results (microbench medians, ms per launch; full tables in `emit.txt`):
- **FP8 Q/K/V quantizers: token block 64/64 -> 128/128**, bit-identical: 8K 0.161 -> 0.113 ms, 32K 0.604 -> 0.407,
  128K 2.39 -> 1.64 (-30..-33%; per forward 1.6 ms at 8K, 25 ms at 128K). 32 and 256 blocks are slower. New built-in.
- f16 fmha (15 buckets 128..8191, bm 16/32/64 x lat 1-4 x occ 1-4 + bm 128 / bn 32 / bn 128 explore): built-in
  64x64 lat 2 occ 2 is the best bit-identical config everywhere; `lat` has no measurable effect (<0.3%), occ 2 beats
  1/3/4 by 25-90%. **bm 16/32 are not bit-identical** to bm 64 (15-21 bytes of 1M differ at T=128: the MMA shape
  changes the reduction order), so they would break the packed-batch bit-identity (the masked kernel's tile is 64)
  and need a KL gate; they win only at T <= 140 (bm 32: 5.0 vs 5.9 us at 128, 6.7 vs 8.0 at 140; ~30 us per read)
  and lose from 192 up (bm 32 at 1536: 0.246 vs 0.199 ms). bn 32 ties, bn 128 / bm 128 lose. T <= 2048 needs exactly
  one f16 attention choice (no new JIT variants / graph regimes).
- FP8 fmha (8K..128K): occ 2 beats 1/3 by 10-30%; lat 1 is 0.1-1.1% faster than lat 2 at 8K-64K, lat 4 0.9% at
  128K, i.e. inside the microbench noise. Engine A/B on one binary (env override, A B B A, `--repeat 3`): lat 1 vs
  lat 2 at 8K / 32K / 128K: pair 1 -1.8% / -2.3% / -1.5%, pair 2 -0.5% / -0.6% / n.a.; the arms drift 2-3% over the
  session, so not clearly better: built-in kept (lat 2). Explore: bn 128 is 2.5-3% faster at 8K-32K but slower at
  128K (792 vs 759 ms) and would break the packed bit-identity (masked FP8 tile 64) and need a KL gate; bm 32 not
  bit-identical and 40% slower; bm 128 2.6x slower.
- Block-masked f16 (32x128, 16x256, 8x1024 batches, 4K state + 16x192 questions) and FP8 (8K + 8x192, 32K + 32x192):
  lat 2 occ 2 within 0.7% of the best everywhere (lat no effect; occ 1 2.5-3.4x slower). Kept. The 64-token batch
  alignment = masked tile = dense f16 tile invariant is untouched.
- `qkv_rope_pack` BR 4..64 (128..8192 rows): BR 16 within 1% except 512 rows (BR 8 0.2 us faster); launch-bound
  (4 us at 128 rows). Kept. `nemo_embed_bf16` BC 256..4096: 1024 best at 1K, BC 512 5% faster at 64K (50 us of 8 s).
  Kept (no extra JIT variant for that). `gather_rows_f32` and `nemo_rms_f16` have no tile parameter (one row per CTA,
  fixed width): not swept; rms_f16 runs only in dequant / unfused modes, gather once per packed forward. `dequant.rs`
  (dequant-f16 mode) not swept (low priority, native is the default).
- Records committed for all seven sites (winners = built-ins except the quantizer); they refuse to load once the
  kernel module source changes (agents Z / F edit rope.rs, engine.rs kernels, fmha_fp8.rs, fmha_masked.rs), after
  which the built-ins (same values) apply. Re-tune after such merges with
  `nemo_autotune_attn --site <s> --t <buckets>` + `--emit` (logs are keyed by source hash, so they start fresh).

Gates (records + new built-ins active):
- Bit-identity: `bitid.sh` 14 fixtures (63..20000 tokens; 8193 / 16385 / 20K run FP8 attention, i.e. the new
  quantizer blocks) identical to the base. Every swept config of every site was itself checked bit-identical to the
  built-in on its synthetic workload before being timed.
- Tests: `nemo_engine` 4/4, `nemo_packed` 5/5 incl. the ignored `multi_read_batch_matches_single_reads` and
  `gate5_packed_vs_oracle`, `nemo_fmha_fp8` 6/6, `nemo_server` 25/25, lib `nemotron_decision::tuned` 2/2.
- ABBA vs the real base (`wuuvymsm` build in `zw/base`, `nemo_run --mode native --prealloc --max-seq 131072`, median
  s): 128 0.00553/0.00553 vs new 0.00556/0.00553; 140 0.00704/0.00702 vs 0.00709/0.00720; 256 base 0.00837 vs
  0.00831/0.00812. **The base binary failed CUDA-graph capture** in both base arms (`nemo graph capture (T = 256)` /
  `(T = 512)`: driver error 901 "operation failed due to a previous error during capture", in the attention launch /
  embed), so 512..8192 were measured as a same-binary A/B instead (new vs `GROUT_NEMO_TUNED=0
  GROUT_NEMO_TILE_ATTN_FP8_QUANT=qbt=64,kvbt=64` = the base kernels, A B B A, repeat 7): 512 0.01550/0.01539 vs
  0.01546/0.01548; 1024 0.03138/0.03118 vs 0.03131/0.03132; 2048 0.06652/0.06594 vs 0.06633/0.06645; 4096
  0.15136/0.14983 vs 0.15112/0.15093; 8192 0.31166/0.30855 vs 0.31211/0.31223 (-0.7%). Long, vs base (repeat 3):
  32K 2.286/2.327 vs 2.308/2.319; 64K 7.713/7.835 vs 7.797/7.822; 128K 28.589/28.561 vs 28.623/28.640 (+0.2..0.5%,
  inside the arm-to-arm drift; the expected gain is 0.1%).
- Packed (`nemo_packed_bench`, same-binary A/B as above): 8K state x 32 q packed_none 0.573/0.574 s vs 0.588/0.578,
  32K x 8 2.500/2.513 vs 2.573/2.536; the identical-kernel control rows of the same runs (batched 256 / 1024-token
  reads, f16 attention, no config change at all) moved by the same 1-1.5% between the middle and outer arms, so
  this is session drift, not the change. Batched reads stay 32/32 bit-equal to single reads.

Open / not done:
- f16 attention bm 32 for T <= 140 and FP8 bn 128 for 8K-32K need the masked kernels' tile changed consistently
  (plan granularity) plus a KL gate; gains are small (~0.3% of a 128-token read; ~1% of an 8K-32K read).

## Zero-warmup / autotune (core) (agent Z, 2026-12-17)

PLAN_ZERO_WARMUP_GRAPHS Phases 0-2 (Option A, host-dispatched regime graphs).
Logs: `~/.cache/grout-nemo/zw/core/`.

**What changed**
- Device read length `d_t` (one i32 in the arena, `Arena::d_t`), written by an
  async H2D from pinned staging next to the ids (no extra sync). Every row
  kernel of the native path except the GEMMs takes it as its last argument:
  dense_fp4 quantizers / fused RMSNorm-quant / SwiGLU-quant (`*_lim` host
  functions with a `RowLimit { d_t, m, grid_m }`; the old signatures pass an
  unbounded sentinel), `nemo_embed_bf16`, `nemo_rms_f16`, `nemo_silu_mul`,
  `qkv_rope_pack`. Guards are structured `if row0 < d_t[0] { body }` (cuTile
  rejects `return` inside `if`). The GEMMs (`gemm_*_lim`) take a `RowLimit`
  only for the grid, with no device guard: with the guard, the NVFP4
  128x128x128 GEMM ran 5-8% slower at every M (dense_fp4_bench ABBA, `dfb/`:
  qkv 8192 834 -> 790 TF/s, o 1024 690 -> 640; FP8 unchanged), and the
  first end-to-end ABBA was +3..5% at every length, 8192 and 65536 included.
  Removed, since the regimes keep GEMM grids exact.
- Fixed-capacity views on the native path: eager reads use views of
  `cap = T` rounded up to 16 (`CAP_ALIGN`; cuTile shape hints cap at 16, so
  every length gets the same JIT key) with exact grids. Chunk rows now come
  from `chunks.for_len(cap)`. With `for_len(t)` a single-chunk read's views had
  `t` rows, so the shape divisibility (1/2/4/8 vs 16) followed the length and
  every length class re-JITted (found via `SpecializationBits`, 13-28 compiles
  per new class).
- Nemotron-only non-causal f16 attention `fmha_f16.rs` (`nemo_fmha_f16`):
  kv_len from `d_t`, query tiles past it skip (`QEXIT`), mapped `[BM,1,D]`
  output partition, `load_pipelined`, unchecked_accesses=false, occupancy 2,
  the same arithmetic as `fmha_prefill_causal_mapped` (CAUSAL=0). Instead of
  zeroing stale K/V rows in registers (`ZTAIL`, +17..43%), `qkv_rope_pack`
  writes zeros to K/V rows `t..roundup(t,64)` inside the view (the only
  stale rows the last key tile can read; rows past the view load as zeros).
  The output view is the capacity rounded up to 64 (the arena is 64-aligned).
  `src/kernels.rs` is unchanged.
- Regimes (`engine::regimes_for`): runs of T over which every site's tile
  choice (`dense_fp4::gemm_tiles` / `quant_tile` / `silu_quant_tile` and
  `sm_count`, at runtime, never hardcoded) and every GEMM's row-tile count
  match, also cut every 16 rows. So a regime graph launches exactly the
  eager GEMM grids; only the cheap row kernels have CTAs past T. Capacity =
  hi (rounded up to 16). On the 5090 at default chunks that is 128 regimes
  for 1..2048, about 4 ms of capture each and 0-2 MiB of device memory.
  Rejected: run-only regimes with a 64-row alignment (19 regimes, 64- then
  128-wide). The GEMM epilogues store every row of their view, so a replay
  wrote up to 68 padding rows per GEMM. The NVFP4 GEMMs were +4..6% in
  nsys at T=700/140 (`prof/`; base dense_fp4_bench itself: gate_up 768 rows
  take ~9% longer than 700), and end to end +2.3% at T=140, +2.2% at 700,
  +1.1% at 450 (`old/abba2_align64`).
- `GraphCache` is one `Option<RawGraph>` per regime (the 32-entry exact-length
  LRU and `GROUT_NEMO_GRAPH_CACHE` are gone). A regime is captured after its
  first eager read, or all at once with `Engine::capture_graphs()` (server
  prewarm: the 120 regimes the prewarm reads did not capture take 0.53 s
  once the kernels are compiled). Then every
  length in a captured regime replays. `GROUT_NEMO_GRAPH=0|always` and
  `GROUT_NEMO_GRAPH_LOG` are kept. `Engine::record_regime` / `capture_regime`
  are `pub(crate)` for the conditional-graph work (B).
- `PREWARM_ACCURACY` (the old hand list) is replaced by
  `accuracy_prewarm_lengths()`: the first length >= the minimal prompt of each
  tile-choice run (`tile_runs` over all projection shapes, both formats) up to
  the longest f16-attention chunk. That is 8 reads at defaults
  (107,129,193,257,321,513,641,1345), then `capture_graphs()`.

**Phase 0 (`examples/nemo_zw_bench.rs`, `phase0_bench.log`, `diag1.log`)**
- f16 fmha with device kv_len: bit-identical to the mapped kernel at every
  (T, cap) tested (128..2047, caps up to 2048, NaN-poisoned tails). The first
  version (unmapped grid, V load before QK) was 2-4x slower (rejected).
  The final kernel is within +-1.8% of mapped (`q1z0`). Without the query-tile
  exit, a cap grid is +72..86% at T=513/1024 with cap 1024/2048 (`q0z0`), so
  the exit is required.
- GEMM early exit (exact T-row grid vs grid over cap with exiting CTAs):
  about 0% when the padding stays within the last wave, but +3..11% once the
  real CTAs fill the GPU (gate_up 129/192 +5% nvfp4 / +11.5% fp8, gate_up
  513/1024 +9%, o 513/1024 +10.5%, down fp8 1025/2048 +7.4%). Decision: no
  early-exit GEMM CTAs. Regimes are cut at row-tile-count changes (see
  above); only quantizers, RMSNorm, rope, embed and attention have
  early-exit tiles. Rejected: power-of-two regimes (cap <= 2x), which cost up
  to ~10% per GEMM.

**Capture vs context-reaper race (base bug, seen by T1 at T=384, 1 in ~48
reads: `dense_gemm_fp8 failed: DriverError(901 ...previous error during
capture)`)**: a context dropped on the C1 reaper thread runs cuda-async's
`Submission::drop` -> `probe_stream` (cuStreamQuery, and on a busy stream an
enqueued callback) on the engine stream. When that lands inside
`RawGraph::capture`, the capture is invalidated, and the capture right
after an eager read's reap is the common case. Fixes: (1)
`Engine::capture_regime` first `CtxReaper::drain()`s (a flush marker through
the reaper channel, waits for its ack), so no context drop can touch the
stream during a capture. (2) A failed capture is no longer fatal: the
stream's capture state is ended and cleared (`end_stale_capture`), the
failure is logged and counted (`Engine::graph_capture_failures`), and the
read runs (or ran) eagerly. After 8 failures the engine turns graphs off.
Stress test: `nemo_zw_check --stress N` (drop graphs, eager read of 2049..3000
whose context goes to the reaper, then a new regime read (eager + capture
right after the reap), then a replay compared bitwise with the eager engine);
`GROUT_NEMO_CAPTURE_DRAIN=0` is the control without fix (1).

Stress results: 300 iterations (`check3.log`), then a variant with all
regimes captured right behind each eager read's reap and
`GROUT_NEMO_GRAPH=always` (capture at read start, behind the queued H2D
copies; `stress3_*.log`, 3000 captures), and 200 iterations on the final
16-row build (`check4.log`, 12900 captures). Every run: 0 failed captures and
0 replay-vs-eager diffs. The no-drain control was also clean (3000
captures), so the race did not reproduce on this build. Its window is the
gap between `cuStreamIsCapturing` and `cuStreamQuery` / the completion
enqueue in `probe_stream`, and this build captures on an idle stream except
with `=always`. The base binary did fail this way in 2 of my first 2 base
`nemo_run --bench` runs (T=1024, T=180), so base ABBAs ran with
`GROUT_NEMO_CTX_REAPER=0` on both sides (steady-state graph replays create
no contexts). The drain makes the race impossible by construction. The
fallback covers any other capture error.

**Gates**
- Zero runtime JIT and zero recaptures (`nemo_zw_check`, `check4.log`, final
  build): after the 8-read prewarm + `capture_graphs` (2.66 s with a warm
  disk cache, 25 compiles, 128 regime graphs), 125 probe lengths (107..119,
  100 random distinct in 128..2048, 2049..5001): 0 JIT compiles, 0 graph
  captures, 113 replays, eager (`GROUT_NEMO_GRAPH=0`) vs graph logits
  bit-identical on all 125.
- Mid-regime ABBA (`abba2/`, `--repeat 25`, reaper off on both, A = base
  wuuvymsm, B = core, means of 3 runs each, ms): T=140 7.217 vs 7.233
  (+0.2%), 180 7.540 vs 7.550 (+0.1%), 300 10.003 vs 10.020 (+0.2%), 450
  15.070 vs 15.060 (-0.1%), 700 23.590 vs 23.687 (+0.4%), 1500 46.94 vs
  47.14 (+0.4%). These are steady-state replays on both sides: base replays
  an exact-length graph from a length's 2nd read; core replays from the first
  read of any length once the server prewarm has run.
- Single-read ABBA (`abba/`, `nemo_run --mode native --prealloc --max-seq
  131072 --bench ... --repeat 7`, reaper off on both, A = base wuuvymsm, B =
  core, mean of 2 runs each, ms): T=128 5.53 vs 5.56 (+0.5%), 140 7.03 vs
  7.05 (+0.4%), 256 8.37 vs 8.26 (-1.4%), 512 15.25 vs 15.26 (+0.0%), 1024
  30.80 vs 30.99 (+0.6%), 8192 300.5 vs 302.2 (+0.6%), 65536 7789 vs 7817
  (+0.4%). Within run-to-run noise (base alone varied 7.03..7.27 ms at
  T=140 across runs). No piece was abandoned. The 64-row alignment and the
  GEMM guard, the two variants that regressed by more than 1%, were replaced
  as described above.
- Server warm startup (`grout-decision`, warm JIT disk cache, srv_bench c1,
  A B A B B A, `~/.cache/grout-nemo/sr/S/runs/zwcore_*`): base prewarm of 29
  reads 10.8-11.3 s, worker ready 12.4-12.9 s. Core prewarm of 19 reads
  (8 accuracy + F's packed / FP8 lists) 6.8 s including "captured 120 CUDA
  graph regimes in 0.26 s", worker ready 8.4-8.5 s (-4 s, -33%). c1 latency
  p50 is equal (T=128/256/512/1024: 7.7/10.4/17.5/31.8 base vs
  7.7/10.4/17.4/31.7 ms core). p90 is lower on core (base 8.2-8.3 / 10.9-11.1 /
  17.8-18.4 / 32.2-33.0, core 7.7-7.9 / 10.4-10.6 / 17.6-17.9 / 31.8-32.0): base's
  first request of each length runs eagerly and captures on the second.
- Tests (final build, default and `GROUT_NEMO_GRAPH=0`, GPU-ignored tests
  included): nemo_rope 3, nemo_fp4_gemm 12 (+2 ignored benches),
  nemo_engine 4, nemo_packed 5, nemo_server 26, nemo_server_e2e 4: all pass.
- Bit identity (`~/.cache/grout-nemo/zw/bitid.sh`, 14 fixtures from 63
  tokens to 20K incl. 256 options, packed throughput, 8193 / 16385): default,
  `GROUT_NEMO_GRAPH=0`, and `GROUT_NEMO_GRAPH=always` +
  `GROUT_NEMO_ARENA_POISON=1` are all byte-identical to base (`diff -r`, 42
  logit lines each). KL is not needed because the output bits are unchanged.

**Not done / follow-ups**
- Graph bodies cover one chunk (`max_t = min(2048, chunk sizes)`); longer
  reads stay eager (no JIT either: fixed-capacity views).
- `regime_of` is a linear scan over 128 regimes (ns, not measurable).
- The Phase 0 GEMM `--gemm` mode of `nemo_zw_bench` now measures padded
  grids without early exit (the GEMM guard is gone); its fmha mode compares
  the `(QEXIT, ZTAIL)` variants.

## Zero-warmup / autotune (tunegemm) (agent T1, 2026-12-17)

Autotuned the dense_fp4 cuTile kernels (src/dense_fp4.rs) for native mode with
`cutile::tune`: the NVFP4 / FP8 GEMMs (BM/BN/BK/LAT/GM), the quantizers, the
fused SwiGLU quantizers (BR/BC) and the fused RMS-quant occupancy. **The
shipped default is a new built-in rule; the per-bucket records are opt-in.**

### Tuner

`examples/nemo_autotune_gemm.rs` has four commands:

- `sweep`: GPU microbench.
  - Cold L2 (weights rotated across 256 MiB of copies), 20-50 queued
    launches behind a 1 GiB memset, timed with CUDA events.
  - Each trial must be bytes-equal to the 128x128 / (64,256) / occ-2
    reference, otherwise it is recorded Invalid.
  - Resumable JSONL trials under `~/.cache/grout-nemo/zw/tunegemm/trials`,
    keyed by the kernel source hash.
  - Buckets are 64 rows to 2048, then 512 rows to 8192, each measured at
    its upper end (a multiple of 64).
  - Shapes: qkv 6144x4096, o 4096x4096, gate_up 28672x4096, down
    4096x14336.
  - The full sweep is 568 buckets, about 70 min of GPU time.
- `emit`: picks configs by greedy cover within `--tol` (default 2%), then
  writes the records.
- `show`: prints the choices without writing records.
- `regimes`: lists, for the current dispatch:
  - the tile kinds;
  - the CUDA-graph regimes (T ranges where every dispatch choice stays the
    same);
  - which JIT variants (kind × divisibility class) the server's default
    prewarm lengths leave uncompiled.

  `NEMO_PREWARM_NO_CLASS=1` counts kinds only, as for kernels that take
  the row count on device.

### Built-in rules (the default)

- **GEMM (`builtin_gemm_tiles`):** a wave-cost rule.
  - Cost = ceil(CTAs / SMs) × relative tile cost; the cheapest of three
    tiles wins:
    - NVFP4: 64x64x256 l4 (0.35), 64x128x256 l3 (0.55), 128x128x128 (1).
    - FP8: 64x64x128 l5 (0.4), 64x128x64 l5 (0.6), 128x128x64 (1).
  - It replaces G1's "first tile that fits in one wave". BK 256 for small
    NVFP4 tiles was 8-26% faster than BK 128.
  - It also takes 64-row tiles past one wave when a 128x128 wave would be
    mostly empty (o / down at 640-768, 1280-1344 ...).
  - Microbench, summed over the 64-row buckets to 2048: NVFP4 -4.7%, FP8
    -0.9% vs G1.
  - Above 2048 rows (`SMALL_MAX_M`) it keeps 128x128, as before. Without
    the cap, small tiles still won odd wave-quantization cases up to 8192
    (<= ~1% end to end), but each switch adds a server prewarm read: 41
    instead of 24, 17.5 s instead of 4.3 s.
- **Fused RMS-quant occupancy:** 3 instead of 2. It was better at every M
  from 64 to 8192: NVFP4 -8%, FP8 -3% summed.
- **SwiGLU quant FP8:** (8, 256) instead of (16, 128) / (64, 256). It ties
  or wins at every M tried, odd M included.
- **Kept as base:**
  - quant NVFP4 / FP8.
  - SwiGLU quant NVFP4 (32, 256). The sweep's (16, 1024) for 65..896 rows
    was 1.4x slower at odd row counts (dense_fp4_bench, M = 193 / 197) and
    lost 2-4% end to end at T = 193..449. The sweep only measures
    multiples of 64.

### Records (opt-in, not shipped)

- Files: not shipped. The tol-0.02 set from the pre-d_t sweep is kept
  outside the repo (`~/.cache/grout-nemo/zw/tunegemm/nemo_candidates_pre_dt`)
  and is stale after Z's kernel change. Regenerate with `sweep` +
  `emit --out-dir <dir>` (default `benchmarks/tuning/nemo_candidates`) and
  turn on with `GROUT_NEMO_TUNED_DIR=<dir>`.
- They are `cutile::tune::Record`s checked against the kernel source hash,
  tileiras, the space hash and the cutile version. Bucket labels carry the
  SM count.
- `dense_fp4::tuned` loads them once (OnceLock, also at `Engine::new` in
  native mode). `GROUT_NEMO_TUNED=0` turns them off;
  `GROUT_DENSE_FP4_SMALL=0` still forces 128x128.
- `TunedDefaults` (src/model.rs) skips `nemo_*` files.
- **Why they are not the default:**
  - Microbench they beat the rule by only ~1.5% (NVFP4 31273 vs 31802 µs
    summed to 8192; FP8 42682 vs 43160).
  - They use 6-7 GEMM kinds per format plus gm variants. With one JIT
    variant per kind × divisibility class, the server prewarm missed about
    190 variants.
  - Result in c32 serving: first-use stalls of 25-360 ms (service up to
    361 ms vs 8 ms), and -5% req/s at 256 tokens even on a second warm
    pass. That was before Z's computed prewarm (one read per tile-choice
    run), which would now cover them at the cost of more prewarm reads.
  - Z's d_t change altered the kernel source, so these records are stale
    (refused, built-ins apply). Re-run `sweep --site all --m-max 8192` +
    `emit` before trying them, ideally also measuring odd row counts.

### Engine ABBA vs base wuuvymsm

`nemo_run --bench`, median ms. Rows marked * have one base arm only: the
base d1 pass died from the capture race below.

| T | Base | Tunegemm | Change |
|---|---|---|---|
| 128 | 5.61 | 4.96 | -11.5% |
| 140 | 7.14 | 6.28 | -12.1% |
| 193 | 8.21 | 8.04 | -2.1% |
| 197 | 8.24 | 8.05 | -2.3% |
| 256 | 8.20 | 7.96 | -3.0% |
| 321* | 11.80 | 11.79 | -0.1% |
| 384* | 11.99 | 11.88 | -1.0% |
| 449* | 15.18 | 14.92 | -1.7% |
| 512* | 15.37 | 15.14 | -1.5% |
| 768* | 24.75 | 22.68 | -8.4% |
| 1024* | 31.24 | 31.06 | -0.6% |
| 1344* | 42.65 | 40.69 | -4.6% |
| 2048* | 65.96 | 65.10 | -1.3% |
| 4096* | 149.9 | 149.7 | -0.1% |
| 8192* | 309.6 | 309.3 | -0.1% |
| 65536* | 7898 | 7927 | +0.4% |

The previous ABBA (same rule, both base arms) had 4096 / 8192 / 65536 at
-0.0 / +0.1 / +0.1%.

### After the rebase onto yrsppspq (Z + T2 + B)

Engine ABBA vs a yrsppspq build (median ms, A B B A, all arms complete):

| T | yrsppspq | Tunegemm | Change |
|---|---|---|---|
| 128 | 5.58 | 4.98 | -10.8% |
| 140 | 7.08 | 6.21 | -12.3% |
| 193 | 8.12 | 7.88 | -3.0% |
| 256 | 8.36 | 8.02 | -4.1% |
| 384 | 11.96 | 11.84 | -1.0% |
| 768 | 24.62 | 22.54 | -8.5% |
| 1344 | 42.45 | 40.04 | -5.7% |
| 2048 | 65.75 | 64.51 | -1.9% |
| 4096 | 148.7 | 148.6 | -0.1% |
| 8192 | 304.6 | 304.2 | -0.1% |

- bitid (14 fixtures) is identical to the wuuvymsm base.
- `nemo_fp4_gemm`, `nemo_engine` and `nemo_packed` pass.

### Server and graph regimes

- **Server c32** (srv_bench, A B B A, req/s; first pass includes JIT):

  | Tokens | Base | Tunegemm |
  |---|---|---|
  | 256, first pass | 119.2 / 119.7 | 119.3 / 120.4 |
  | 256, second pass | 118.1 / 118.7 | 118.7 / 119.4 |
  | 1024, first pass | 34.4 / 34.5 | 34.5 / 34.7 |
  | 1024, second pass | 34.2 / 34.3 | 34.3 / 34.5 |

  That is about +0.5%, with no stalls. This was measured with the
  intermediate build that still had SwiGLU NVFP4 (16, 1024) for 65..896
  rows; c32 batches are mostly larger.
- **Graph regimes / prewarm after the rebase onto Z (yrsppspq),** from
  `nemo_zw_check`:
  - Regimes stay at 128 for 1..2048, because the 16-row cut dominates.
  - Accuracy prewarm reads: 24 (107, 129, 193, ..., 1985, 2049) instead of
    Z's 8. The wave rule has 23 tile-choice runs up to 2048 vs about 7 with
    G1. Prewarm 4.3 s vs 2.6 s.
  - Probes: 0 JIT compiles, 0 captures, graph vs eager bit-identical.
  - A `TileSite::RmsQuant` site was added to Z's regime probe, so opt-in
    RMS-occupancy records also split regimes. Its choice is constant with
    the built-ins.
  - If prewarm time matters more than the 768 / 1344 gains, the prewarm
    could take one read per distinct tile set rather than per run (most runs
    alternate between the same 3 tiles), or the rule could drop the 64-row
    tiles past one wave (G1 behaviour).

### Not done / rejected, and a bug found

- **Not done / rejected:**
  - BM/BN 256 tiles and stream-K / split-K were not in the search space.
  - The sweep has no odd-M points (see the SwiGLU result above).
  - (8, 128) FP8 quant (-4% of a few µs) was dropped to keep prewarm
    coverage.
- **Found (fixed by Z in yrsppspq, capture drain):** the context-reaper thread
  drops the previous read's `ExecutionContext` while the next read is
  capturing.
  - cuda-async `Submission::drop` then calls cuStreamQuery or enqueues a
    callback on the capturing stream, which invalidates the capture:
    `nemo graph capture (T = ...)`, `DriverError 901`, and the read fails.
  - Seen 3 times in about 10 `nemo_run --bench` passes, including the base
    binary.
  - Fix: drain the reaper before `RawGraph::capture`, or fall back to
    eager on a capture error. `GROUT_NEMO_CTX_REAPER=0` avoids it.

## Zero-warmup / autotune (attn4: PLAN_ZERO_WARMUP_GRAPHS Phase 4 + long/packed lengths), 2026-12-18

This change is rebased onto rnprwnwx (Z core, T2 tuneattn, B cond, T1 tunegemm, and the integration change). It is
bit-identical to base on all 14 bitid fixtures: in a plain run, with `GROUT_NEMO_ARENA_POISON=1`, and, before the
rebase, with `GROUT_NEMO_GRAPH=always`. `nemo_zw_check` on 125 probes: 0 JIT compiles, 0 graph captures, 113 replays,
eager vs graph all bit-identical.

**Phase 4: JIT prewarm manifest.** `jit_prewarm::Model::NemotronDecision` registers `dense_fp4` and the eight
`nemo_*` cuTile modules (27 modules in total).
- `EngineExecutor::load` calls `jit_prewarm::start` right after `enable_jit_disk_cache`, before `Context::new(0)`.
  `start` retains the primary context on the caller's thread, so the 2026-11 startup deadlock cannot happen. The
  replay pool overlaps the weight load.
- `prewarm()` waits for the pool, runs the reads, then records the manifest. `RecordOnDrop` also records at exit.
- The manifest is `~/.cache/grout/jit_manifest-<tree>-nemotron_decision.json`.
- No hangs in 50+ starts.

**Long / packed attention kernels take capacity views and an f32 length.** Integer scalars carry a DivHint in the
JIT key; f32 scalars do not (`fmha_masked::hint_free`).
- `nemo_fmha_fp8` and `nemo_kv_quant_fp8` take `kv_len` / `t_len: f32`. The K/V quantizer zeroes rows >= T in
  its last block, so its codes match an exact-length view.
- The block-masked f16 kernel is unchanged: it already takes its length from the mask plan. It now gets capacity
  views; see "Rejected" below for the in-kernel mask that was tried.
- On the FP8 and packed paths, the engine passes capacity views:
  - `fmha_masked::kv_cap_view`
  - `fmha_fp8::qkv8_shapes`: rows are T rounded up to 64; V scales are rounded up to 512 tokens.
  - Q is `[tp, ...]`.
  - Rope-pack views use capacity rows on every path (`rr = vr`). After the Z rebase, the exact-row rope view
    compiled once per length class on the first packed / FP8 reads.
- K/V layout: the head stride is T rounded up to 64 when the arena has room (`engine::kv_head_stride`), so the
  capacity views are disjoint.
  - The alternative layout (head stride T, view rows above it) was 1-2.5% slower end to end at T = 8192..131072
    (FP8 quantizer).
  - `elements_disjoint` is part of the JIT key. `kv_cap_view` falls back to always-overlapping rows only when the
    arena has no room.
- Packed forwards zero the K/V rows past T once per forward (`fmha_masked::zero_kv_tails`, 1-2 memsets). The masked
  kernel multiplies those rows by p = 0, so a stale NaN would otherwise leak. The kernel tests fill them with NaN.
- `packed::prepare_packed` sizes the per-token rope tables at T rounded up to 128 rows (`TABLE_ALIGN`).
- Prewarm reads:
  - `PREWARM_PACKED` 5 -> 1 ([144]).
  - `PREWARM_FP8_OFFSETS` 6 -> 2 ([0, 1]; +0 covers the `EVEN_K` variant).
  - Server prewarm: 10 reads (base: 18).
- Zero-JIT probe (`GROUT_JIT_PREWARM=0`, server after prewarm, `CUTILE_JIT_TIMING`): 0 compiles on
  - 13 packed lengths 209..1701
  - 5 multi-read batches
  - 9 FP8 reads 8229..19629
  - FP8 chunk remainders r = 2/4/8/16. Before the rebase their `dense_fp4` GEMMs still compiled; Z's capacity views
    fixed that.
  - aligned FP8 lengths 8320..24576
- Re-tuned the FP8 sites, because their kernel source changed and T2's records were refused on `source_hash`. The
  emit sweep ran on `attn_fp8`, `attn_fp8_quant` and `attn_fp8_masked` at T2's buckets. The records keep the same
  configs: built-in within 1%, except `attn_fp8_masked` lat 4 at +1.9% / +0.7%. That one was picked back to lat 2,
  per T2's rule (kernel-level, inside the drift). The `glue_rope` / `glue_embed` records are still stale since Z
  changed those modules; they fall back to the built-ins, which are the same configs.

**Rejected:**
- *EVEN_K = 0 always* (one FP8 attention variant): +1.0% at T = 65536 and +1.6% at 131072 (ABBA). Kept
  `even_k = t % bn == 0` plus the +0 prewarm read.
- *Length mask inside the block-masked f16 kernel* (a `select` on the scores plus a V-row select in the last tile):
  150 instead of 207 TFLOP/s (mask_acc 2.57 -> 3.56 ms/layer). Building the tail tiles only in the last-tile branch
  was still 1.37x slower. Replaced by `zero_kv_tails` with the unchanged kernel.
- *Overlapping K/V capacity views*: see the layout notes above.

**Numbers (RTX 5090; base = rnprwnwx build, ABBA):**
- Server time to /health ready, 5 alternating runs each: base 9.25-9.39 s (18 prewarm reads, 7.1 s) -> new
  3.24-3.27 s (pool of 72 kernels on 8 threads in 1.3 s, overlapping the load; 10 reads, 1.0 s). Before the rebase,
  against wuuvymsm: 13.1 -> 3.0-3.5 s.
- Packed batch throughput (`srv_bench.sh`, A B B A): c32 at 256 tokens 119.1 -> 120.4 req/s; at 1024 tokens
  34.3 -> 34.7 req/s; c1 128..1024 within noise.
- Kernels (`nemo_fmha_masked_bench`, `nemo_fmha_fp8_bench`, A B B A):
  - masked f16: within noise (mask_acc 4096:8, 2.56 vs 2.57 ms/layer)
  - FP8 attention: within noise
  - FP8 K/V quantizer: +1-2% (0.116 -> 0.118 ms/layer at 8193; < 0.05% of a layer)
- Engine prefill (`nemo_run --bench`, A B B A, 5 repeats): T = 8192 0.3032 -> 0.3081 s (+1.6%), 65536 7.847 ->
  7.926 s (+1.0%), 131072 28.80 -> 28.92 s (+0.4%). Follow-up, 2x (A B B A), 9 repeats: T = 8192 0.3008 -> 0.3014 s
  (+0.2%), 16384 0.7852 -> 0.7864 s (+0.15%). The arms drifted +3.5% monotonically over that session (0.295 -> 0.305 s
  at 8192), so the first run's +1.6% at 8192 was mostly drift. The code at an aligned T is the base code except for the
  f32 length scalars.

## Zero-warmup / autotune: integration (orchestrator, 2026-12-18)

Stack on wuuvymsm (plan): B cond pzowvynk + T2 tuneattn oqryxxvo (merge kpnzvwnr) -> Z core ormumyxl (merge yrsppspq;
Z's kernels read T2's `tuned::rope_br` / `embed_bc`; tuner example updated for the d_t signatures) -> T1 tunegemm
srmkzrpl (rebased by T1) -> rnprwnwx (prewarm: one read per distinct (site, tile) pair, not per tile-choice run: T1's
GEMM rule has ~23 runs up to 2048 rows over few tiles, 24 -> 7 reads) -> F attn4 qqskuxpm (rebased by F) -> qwrpzyro
(glue_rope / glue_embed records re-stamped after Z's kernel edits, built-in configs). Logs `~/.cache/grout-nemo/zw/integ/`.

Gates on the final tip (binaries in `integ/bin`):
- Tests: nemo_rope, nemo_fp4_gemm, nemo_engine, nemo_packed, nemo_fmha_fp8, nemo_dequant, nemo_quant_emu,
  cuda_graph_cond (all `--include-ignored`), nemo_prompt, nemo_server, nemo_server_e2e (`--ignored`), lib: all pass.
- Bit identity: 14 fixtures identical to wuuvymsm with graphs default / `GROUT_NEMO_GRAPH=0` / `=always`.
- `nemo_zw_check`: prewarm 7 reads [107, 129, 193, 257, 321, 641, 1345] in 2.95 s, 128 regimes captured; 125 probe
  lengths: 0 JIT, 0 captures, 113 replays, eager = graph; stress 100 iterations / 6450 captures: 0 failures.
- Engine ABBA (8 runs ABBA BAAB, `nemo_run --prealloc --max-seq 131072 --repeat 7`, `GROUT_NEMO_CTX_REAPER=0` on
  both arms because the base has the reaper/capture race; median of run medians, ms): T=128 5.57 -> 4.98 (-10.6%),
  140 7.13 -> 6.25 (-12.3%), 193 8.20 -> 7.92 (-3.4%), 256 8.44 -> 8.13 (-3.6%), 512 15.46 -> 15.21 (-1.6%),
  768 24.76 -> 22.84 (-7.7%), 1024 31.12 -> 31.37 (+0.8%, consistent in all 4 pairs: watch), 2048 66.25 -> 65.57
  (-1.0%), 8192 311.6 -> 311.3, 65536 7979 -> 7993 (+0.2%), 131072 28877 -> 28862.
- Server warm startup (time to /health, 5 alternating runs): base 13.01-13.21 s -> 3.08-3.25 s (first run 5.25 s).

Open after this pass:
- T=1024 +0.8% (within the 1% gate; T1 measured -0.1..-8.5% around it, so likely the GEMM rule's tile at 1024 rows).
- Per-bucket dense_fp4 records (opt-in `GROUT_NEMO_TUNED_DIR`) are stale after Z's kernel edits; regenerate with
  `nemo_autotune_gemm sweep --site all --m-max 8192` (~70 min GPU) + `emit`, and sweep odd M too.
- `nemo_attn_f16` record now tunes the mapped kernel the engine no longer calls (Z's `fmha_f16.rs` replaced it on all
  non-packed paths); retarget the tuner's `attn_f16` site at `fmha_f16` if that kernel's tiles ever change.
- Option B (ConditionalGraph) not wired: +8 us GPU per launch vs host-dispatched regime graphs.
- Inkling / Qwen4 / Qwen3 cuTile kernels were not part of this tuning pass.
