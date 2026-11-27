# Thanksgiving TODO

Items saved for later (2026-11-26). Inkling performance background is in
`src/inkling/PERF_TODO.md`.

Order: 4 (numerics: its KL harness gates 2's KV formats and 3's weight file,
and the long-prompt gate failure may be a bug), then 1, 3, 2. 5 and 6 are done.

## 1. N-gram speculator, combined with the DSpark (MTP) drafter

**Done (2026-11-27), as long-copy rounds, not a forced prefix.** Results
from `inkling_bench --spec --forced` (copy-heavy prompts; every setting
teacher-forced to the same reference reply), tok/s, mean of 2:

| task | DSpark | + n-gram l12 | |
| --- | --: | --: | --: |
| rename (whole-file rewrite) | 403 | 475 | +18% |
| edit (whole-file rewrite) | 352 | 401 | +14% |
| json edit | 412 | 457 | +11% |
| quote (test log) | 414 | 412 | 0 |
| free writing | 126 | 127 | 0 |

(These include the MoE dedup speedup in both columns; plain DSpark itself
went e.g. free 99 -> 120, rename 292 -> 359 tok/s from it.)

What the data showed:
- DSpark already copies well (5.3-6.9 tokens/round of 8 on copy tasks); at
  7 tokens the n-gram beat it at no matched-suffix length (offline sim over
  traced rounds), and forcing an n-gram prefix (`GROUT_INKLING_NGRAM=N`,
  kept off by default, Markov kernel skips forced steps) lowered
  throughput at N = 3 and 8.
- The win is past the 8-token cap: a suffix match of >= 12 tokens
  (`GROUT_INKLING_NGRAM_LONG`, 0 = off) verifies 16 copied rows with no
  draft (~14 tokens/round on file rewrites). A 16-row round costs ~1.3x a
  DSpark round, so an EMA of tokens per n-gram round below 9 backs off to
  32-token matches (protects text with repeated prefixes, like test logs).
- Greedy outputs drift between settings (16-row verifies round
  differently), so untreated A/B runs are confounded: compare with
  `--forced`.
- Not done: n-gram-only without `mtp.safetensors`; MXFP8 dedup; sampling.

Original plan:

Prompt-lookup drafting: match the last 1-4 tokens of the history (prompt
plus generated) against earlier context with a host-side suffix hash map over
the engine's `history`, and propose the tokens that followed. It costs
nothing and works very well on copied text (file edits, paths, JSON keys,
tool output).

Combine it with DSpark as **an n-gram prefix with a DSpark tail**, in the
existing 8-row verify round:
- DSpark's Markov step i reads the previous draft token from `ids[i]`
  (`markov_step`, `dspark_kernels.rs`), and `argmax_final` writes `ids[i+1]`.
  Upload up to 7 forced n-gram tokens with the per-round `upload_spec`. Forced
  steps write the forced token and skip logits/argmax (~63 us each). DSpark
  drafts the rest, conditioned on the forced tokens.
- No match: plain DSpark round. 7-token match: skip the Draft phase (~1 ms).
  Without `mtp.safetensors`: n-gram only, using the same verify/commit path.
- Switching drafters between rounds is free: commit writes DSpark's context
  K/V from the target's verify taps, whoever drafted.
- To measure: when to prefer the n-gram draft over DSpark (start with a
  matched-suffix length of 3 or more), and how accurate the DSpark tail is
  after a forced prefix (its base logits come only from the anchor context).
- Fall back to plain decode below ~2.9 tokens/round (~19 ms verify vs ~7 ms
  per plain step), probing again periodically.
- Later: a 16-row verify graph for long exact copies (an 8-token block caps
  copying at ~400 tok/s), and sampling via rejection with single-token drafts
  (accept with p_target(draft), otherwise sample from the target with the
  draft token removed), which covers both drafters.
- Not tree verification: the causal short convs would need separate conv
  history per branch, and extra rows bring in more distinct experts.
- First: add a copy-heavy agent prompt mode to `inkling_bench` to measure
  acceptance.

## 2. KV cache space for the full context (1M tokens)

`max_position_embeddings` is 1,048,576. After the sliding rings, KV is 32 KiB
per token for the 8 global layer visits (layers 5 and 23, plus 11 and 17 three
times each from the loop), plus ~800 MB of fixed ring rows. At 1M that is
~32 GiB, on a 32 GB card that already holds 16.7 GiB of weights.
- Quantized global KV: FP8 (16 GiB at 1M) or 4-bit with per-block scales
  (~8 GiB). Check the accuracy cost against the reference (item 4).
  Measured by emulation (16K wikitext, KL vs fp32; sliding rings stay f16):

  | global KV | KiB/token | GiB at 500K | KV alone | with Q8_0 weights |
  | --- | --- | --- | --- | --- |
  | f16 (today) | 32 | 15.6 | 0.56e-3 | 2.33e-3 |
  | int8, f16 scale / 64 | 16.5 | 8.1 | 1.47e-3 | 2.27e-3 |
  | fp8 E4M3, scale / 32 | 16.5 | 8.1 | 2.18e-3 | |
  | fp8 E4M3, unit scale | 16 | 7.8 | 2.32e-3 | |
  | K int8 / V int4 (g32) | 12.75 | 6.2 | 3.32e-3 | 3.59e-3 |
  | K int4 / V int8 | 12.75 | 6.2 | 4.47e-3 | |
  | int4, f16 scale / 32 | 9 | 4.4 | 5.17e-3 | 5.33e-3 |

  int8g64 is free on top of the Q8_0 weights; int4 is not (top-1 98.0 ->
  96.8%). Quantizing the sliding rings too roughly doubles int8's cost.
  Goal: >500K tokens on the 5090. ~10 GiB is free for global KV, so int8g64
  fits to ~600K; 1M needs int4 (or a smaller prefill chunk and rings).
  Done: `GROUT_INKLING_KV=int8` (see `src/inkling/NUMERICS.md`): about the
  same accuracy, decode +6% at 131K, prefill within ~1.5% of f16. Next: make
  it the default (and expose it in grout-server), check KL at 128K-500K grout
  against grout, then fit and test a >500K session.
- Offload old KV pages to host memory, or use sparse / top-k page selection
  for the global layers, if quantization alone isn't enough.
- Smaller footprint elsewhere at long context: the prefill chunk (~2 GB of
  activations at 4096; also sizes the rings), the DSpark draft KV (its
  sliding layers 0 and 2 could use rings too, and layer 1 is 4 KiB/token).
- Decode cost at 1M: global attention reads all of that KV every token
  (107 tok/s at 128K today). Re-tune the split counts for long contexts.

## 3. Server startup in 1-2 seconds

Today the weight upload alone takes ~11.5 s for 16.67 GiB, and cuTile JITs
kernels on first use (the first request pays for it, and graph capture).
- Measure first: break startup into file reads, format conversion, H2D copy,
  JIT, graph capture and the first request.
- Ideas: a pre-converted device-format weight file (no conversion at load)
  read with large pinned staging buffers or O_DIRECT across several streams,
  or GPUDirect Storage; a persistent disk cache of compiled cuTile kernels;
  warm up / capture graphs in the background, after the server is listening.
- A floor to keep in mind: 16.7 GiB from a ~7 GB/s NVMe drive is ~2.5 s
  cold, so 1-2 s needs the file in the page cache (PCIe 5 H2D is much faster)
  or smaller weights to read.

Findings so far (2026-11-26, `startup` workspace `../grout-startup`):
- Disk is slower than assumed: O_DIRECT reads of the checkpoint top out at
  ~3.5 GB/s (1, 4 or 8 readers alike; 990 EVO Plus on btrfs with
  `compress=zstd:1`, so decompression may be the cap). Cold floor for
  16.7 GiB is ~5 s. Store any device-format file uncompressed (`chattr +m`
  on its directory before writing) and re-measure.
- Page cache can't be relied on: 31 GB RAM, the 18.2 GB checkpoint was 4.7 GB
  resident, ~10 GB available. 1-2 s needs a host that keeps the file
  resident, or a smaller file. Report cold and warm numbers separately.
- `weights::load` is fully serial: per tensor it faults in the mmap,
  converts on the host (bf16 -> f32 -> Q8_0 for q/k/v/o and the
  unembedding), copies into a fresh pageable `Vec`, and does a synchronous
  H2D. Nothing overlaps.
- JIT: the cuTile disk cache is content-addressed on the *bytecode*
  (`jit_cache::l2_key`), so a hit still runs the frontend (stage 1). Stage 1
  also builds the launch-check validator, so a pre-frontend cache in cuTile
  would have to persist that too. Alternatives: run stage 1 for all kernels
  in parallel (24 cores; `compile_from_context` is public but needs each
  kernel's exact generics/spec args), or listen first and warm up in the
  background.
- Instrumented: `weights::load` prints convert / h2d / other time, and
  `GROUT_LOAD_PREFAULT=1` reads the whole mmap first and times that alone.

Measured breakdown (grout-server --mtp, process start to listening; JIT
disk cache warm):

| phase | partly cached (7.9 of 18.2 GB) | cold (after drop_caches) |
| --- | --- | --- |
| tokenizer, CUDA init | 1.0 s | 1.0 s |
| weights: host conversion | 9.5 s | 9.0 s |
| weights: H2D (sync, pageable) | 1.85 s | 1.7 s |
| weights: other | 0.5 s | 0.5 s |
| KV alloc + DSpark | 1.5 s | 1.4 s |
| warmup: JIT stage 1 (118 disk hits) | 15.8 s | 14.8 s |
| warmup: runs, graphs, tileiras/load | 5.3 s | 4.9 s |
| total | 35.4 s | 33.4 s |

- Conversion is CPU-bound: 9.5 s even after prefaulting the whole file
  (prefault alone 6.0 s). Disk reads are fully hidden today, even cold
  (18.2 GB in 11.3 s = 1.6 GB/s, under the 3.5 GB/s cap); they become the
  floor once conversion moves offline.
- Slowest stage 1 compiles: six `attention_split_grouped` variants at
  ~0.6 s each, then `attention_prefill` (0.5 s) and `moe_pack_fp4` (0.3 s).

Plan:
1. (done) Breakdown, partly cached and cold.
2. Device-format file: one uncompressed blob in upload order, 4 KiB
   aligned, written by a converter example from the safetensors. Load = one
   device allocation, O_DIRECT reads into 2-4 pinned staging buffers,
   async H2D overlapped with the reads, tensors as views into the
   allocation. Gate: bit-identical greedy output (same Q8_0 rounding, done
   offline).
3. (done, `src/jit_prewarm.rs`) JIT: parallel precompile from a manifest.

JIT results (2026-11-26, `jit` workspace `../grout-jit`):
- Yes, cuTile 0.5 compiles different kernels in parallel: the frontend has
  no global lock (pure-Rust IR, no MLIR context), the in-memory cache is a
  `DashMap` of single-flight slots, and the module ASTs are built per call
  on the calling thread. Standalone, all 118 kernels from the disk cache
  (`examples/jit_prewarm_bench.rs`): 1 thread 19.4 s, 2 9.9 s, 4 5.2 s,
  8 3.2 s, 12 3.0 s, 24 2.8 s (i9-12900K: 8 P-cores; per-kernel stage 1
  inflates from ~0.12 s to ~0.4 s past 8 threads). The serial 19.4 s is
  more than the 15 s stage 1 sum: ~37 ms per kernel goes to re-parsing the
  module ASTs (`CUDATileModules::from_kernel`), outside the timed stages.
- How: `jit_prewarm::record()` lists cuTile's L1 keys after warmup
  (`retain_kernels` with an always-true predicate; all key fields are pub
  except the source hash, which comes from each module's `_SOURCE_HASH`)
  and writes `~/.cache/grout/jit_manifest.json`, merged with the previous
  manifest's still-valid entries. `jit_prewarm::start()` (first thing in
  `worker::load`) compiles it with the public `compile_from_context` on a
  niced pool (`GROUT_JIT_PREWARM_THREADS`, default half the CPUs), while
  the weights load. Same inputs give the same `TileFunctionKey`, so the
  launch is an L1 hit: in the logs, all 118 key hashes and launch-check
  counts (`checks_hoisted` etc.) match a natural warmup, the warmup does
  `jit +0`, and the validator is the one the compile produced, so launch
  checks are still enforced. An entry whose module source changed is
  skipped. Greedy output is byte-identical. `GROUT_JIT_PREWARM=0` turns it
  off.
- grout-server --mtp, interleaved runs, JIT disk cache warm: warmup 19.6-20.7 s
  -> 0.5 s; process start to listening 34.2-35.4 s -> 14.9-16.4 s. The pool
  (4.0-4.4 s on 12 threads) is fully hidden behind the weight load, but
  slows that load by ~1 s (12.0-13.0 s -> 12.9-13.8 s; 4 threads: ~0.7 s;
  niceness barely helps, so it is probably contention for memory bandwidth, not CPU).
  Cold (empty cubin cache): warmup 58.8 s -> 0.5 s, listening 73.5 s -> 17.2 s
  (tileiras also runs on the pool, 8.9 s).
- Remaining JIT cost: ~3 s of wall time on 12 threads. It reaches the
  critical path only once the weight load is faster than that. It could be cut further by
  (a) dropping the ~48 same-generics variants (upper bound: some differ in
  tensor spec bits, not only in scalar hints; ~4.7 s of serial stage 1),
  (b) caching the parsed module ASTs across compiles (needs cuTile:
  `from_kernel` re-parses the dependency modules on every compile), or (c) a
  stage 1 cache in cuTile keyed on the `TileFunctionKey` that stores
  bytecode plus a serialized validator (not prototyped; not needed while
  the weights take more than 3 s).
- Listening first and warming up in the background would also work now
  (the warmup itself is 0.5 s), but it doesn't make the first fast response
  arrive any sooner.

## 4. Numerics study against the gold reference

Gold reference: transformers fp32 via `scripts/inkling_reference.py`
(`--dtype float32`; run under `systemd-run --user --scope -p MemoryMax=24G`,
see the inkling-validation notes; stock loading OOMs the machine).
- Known: decode logits rel err mean 1.6e-2 (short) / 5.0e-2 (long), and the
  long-prompt run fails the test's 0.03 decode-mean gate.
- Metrics: per-token KL divergence and top-1 agreement over a corpus
  (teacher-forced), like llama.cpp's KLD runs, so the numbers compare to
  UD-Q4_K_XL / UD-Q8_K_XL.
- Coverage: short and long contexts, past 1024 (window, ring wrap) and 8192
  (log-scaled queries), 32K+; prefill at several chunk sizes, decode, MTP
  verify, session resume.
- Attribution: which approximation costs what (two-term FP4 / MXFP8
  activations in prefill MoE, Q8_0 dense weights, f16 for the rest, f16 KV).

Results (2026-11-26; full tables in `src/inkling/NUMERICS.md`). Harness: `scripts/inkling_kld_reference.py` (fp32
top-256 reference; `--emulate`, `--kv` round the reference like grout would)
and `examples/inkling_kld.rs` (scores grout's prefill / decode / verify).
KL(fp32 || x), 4K wikitext unless noted:
- grout: 1.4-1.55e-3, top-1 ~98.2%, about the same for prefill at chunks
  256-4096, decode, verify, and verify with partial commits (rollback is clean).
- Isolated: Q8_0 q/k/v/o 1.40e-3 (all of it); Q8_0 head 1e-5; f16 for the
  rest 4e-7; grout's kernels (incl. FP4 prefill activations) add ~1-3e-4.
  transformers bf16 is 1.9e-3.
- 16K: KL rises past 8192 (wikitext 3.2e-3) and the code corpus has outliers
  (pos 13657: KL ~7), but Q8_0 emulation and transformers bf16 show the same,
  so they are sensitive positions, not grout bugs. The long-prompt rel-err
  gate failure is that sensitivity, not a correctness bug.
- The fp32 reference OOMs past ~20K tokens (KV growth); deeper checks have to
  be grout against grout.

## 5. Clean up the uncommitted files

The default workspace (`/home/jason/src/grout`, on top of `inkling-combined`)
has uncommitted Qwen3-side edits: `src/kernels.rs`, `src/model.rs`,
`examples/inkling_step_bench.rs` (22+/38-). Decide whether to keep them
(describe and split into their own change) or abandon them. Also clean up the
`perf` workspace (`../grout-perf`), whose work has landed on
`inkling-combined` as `kxypozpy`.

## 6. System-wide CLAUDE.md: always jj, never git (done 2026-11-26)

Added to `~/.claude/CLAUDE.md`: use `jj` for all version
control (status, diff, log, commits, workspaces, rebases), never `git`, even in
colocated repos.
