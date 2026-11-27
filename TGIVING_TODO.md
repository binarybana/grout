# Thanksgiving TODO

Items saved for later (2026-11-26). Inkling performance background is in
`src/inkling/PERF_TODO.md`.

Order: 4 (numerics: its KL harness gates 2's KV formats and 3's weight file,
and the long-prompt gate failure may be a bug), then 1, 3, 2, 7. Done: 1, 3
(7-8 s startup; 1-2 s only with the checkpoint in page cache), 4, 5, 6, 7.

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
- Not done: n-gram-only without `mtp.safetensors`; MXFP8 dedup.
- **Sampling done (2026-11-27, see item 7):** plain-temperature requests
  (the server default, T=1) now speculate with both drafters by exact
  rejection sampling, plus an adaptive fallback to plain decoding.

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
- Lead from the loader work (unchecked): cuTile's `true_div` lowers to an
  approximate divide that flushes subnormals to zero (plain `/` is the IEEE
  divide), and the int8 KV quantization in `kv_conv_cache` uses `true_div`.
  See whether it changes any codes or scales before making int8 the default.
- Offload old KV pages to host memory, or use sparse / top-k page selection
  for the global layers, if quantization alone isn't enough.
- Smaller footprint elsewhere at long context: the prefill chunk (~2 GB of
  activations at 4096; also sizes the rings), the DSpark draft KV (its
  sliding layers 0 and 2 could use rings too, and layer 1 is 4 KiB/token).
- Decode cost at 1M: global attention reads all of that KV every token
  (107 tok/s at 128K today). Re-tune the split counts for long contexts.

## 3. Server startup in 1-2 seconds

The weight upload took ~11.5 s for 16.67 GiB (now ~5 s cold, see the
streaming loader below), and cuTile JITs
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

Streaming loader (2026-11-26, `startup` workspace; no new file format):
- `weights::load` now plans every large tensor as a job (file range ->
  device address) and `inkling/upload.rs` streams them in file order: one
  reader thread per pinned staging buffer (4 x 64 MiB) preads chunks while
  the main thread issues async H2D copies in order on the load stream.
  Pages already in the page cache (`mincore`) are read buffered in parallel
  2 MiB pieces; the rest goes O_DIRECT as one large pread per run
  (~4 GB/s, vs ~3 GB/s as parallel 2 MiB requests and ~2 GB/s buffered).
- Experts (NVFP4 / MXFP8) are copied straight into their tensors. Dense bf16
  weights land in a device scratch buffer (largest tensor, 0.93 GB, freed
  after the load) and cuTile kernels convert them: `load_bf16_to_f16`
  (embedding) and `load_bf16_to_q8` (unembedding, q/k/v/o, written at row
  offsets of the fused q-side and k/v-side weights, so nothing is
  concatenated). Both take flat views, so they JIT once each (~0.1 s,
  hidden behind the reads). Small tensors (< 4 MiB: norms, convs, router,
  message gates, queries) stay on the host path, prefetched in parallel.
- Env: `GROUT_LOAD_LEGACY=1` (old host path), `GROUT_LOAD_DIRECT=0|1`
  (all buffered | all O_DIRECT; default hybrid), `GROUT_LOAD_BUFFERS`,
  `GROUT_LOAD_CHUNK_MB`, `GROUT_LOAD_PIECE_KB`. Note the hybrid default never
  adds the checkpoint to the page cache; on a host with RAM to keep it
  resident, use `GROUT_LOAD_DIRECT=0` so the next start is warm.
- Correctness: `examples/inkling_load_check.rs` loads both ways and compares
  a hash of every device tensor: 809 tensors / 16.67 GiB identical.
  `tests/inkling_kernels.rs::load_conversions_match_host_bit_for_bit` checks
  bf16->f16 on all 65536 bit patterns and Q8_0 on 40 binades incl. ties
  (a tie-rounding mutation fails it). Greedy `grout` output (160 tokens,
  plain and `--mtp`) is identical new vs legacy.
- Results (A/B interleaved, 4-7 GB of the 18.2 GB file resident):

  | | legacy | streaming |
  | --- | --- | --- |
  | `weights::load`, partly cached | 12.0-12.9 s | 4.9-5.3 s |
  | all O_DIRECT (= cold) | - | 4.8-4.9 s |
  | warm (page cache -> GPU rate) | - | ~1.45 s est. |

  Cold is at the disk floor (18.8 GB read, 0.93 GB more than uploaded since
  bf16 is read for Q8_0, at ~4 GB/s); the planning before the stream is
  ~0.25 s. The page cache here can't hold the file, so warm is measured with
  `inkling_load_check --warm-bench mtp.safetensors 29` (17.2 GiB of a
  resident file through the same pipeline): 1.42 s = 13 GB/s, flat across
  buffer / chunk / piece / thread settings, so likely memory bandwidth
  (page cache -> pinned -> DMA crosses DRAM three times). Going lower would
  need DMA straight from the page cache (`cuMemHostRegister` on mmap
  windows) or a smaller file.
- Not done: `load_mtp` (0.6 GB, ~0.45 s) still uses the host path.

Plan:
1. (done) Breakdown, partly cached and cold.
2. (done without a new format, see above) Streaming loader. A device-format
   file would now only save the 0.93 GB of extra bf16 reads (~0.25 s cold).
3. (done, `src/jit_prewarm.rs`) JIT: parallel precompile from a manifest.

Combined (merge `vymyzssw`, grout-server --mtp, interleaved with the
pre-change build, JIT disk cache warm, 4-5 GB of the checkpoint resident):

| | baseline | merged, 12-thread pool | merged, 8-thread pool |
| --- | --- | --- | --- |
| `weights::load` | 11.2-12.0 s | 5.8-6.4 s | 5.3-5.4 s |
| warmup | 19.4 s | 0.5 s | 0.5 s |
| process start to listening | 33.0-33.8 s | 8.0-8.5 s | 7.3 s |

- Greedy output identical (two 96-token prompts at T=0, through the API).
- The 12-thread pool slows the streaming load by ~0.5-1 s; 8 threads (the
  P-core count) is better here, n=2. The pool always finished first (it
  never made the warmup wait).
- After any edit to a kernel module, that module's manifest entries are
  stale: the first start compiles them serially (15.7 s warmup here) and
  re-records them.
- Left: ~1 s before the load (tokenizer x2, CUDA init), ~0.5 s DSpark
  (`load_mtp` still on the host path), 0.5 s warmup runs.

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

## 7. Fix sampling: agents shouldn't need temperature 0

**Done (2026-11-27): it was a sampler bug, not the model.** The device
Gumbel-max sampler (`logits_select`, `kernels.rs`) built its uniform as
`(h24 + 0.5) / 2^24` in f32. Above 2^23, `h24 + 0.5` needs 25 bits and
rounds, so `h24 = 2^24 - 1` gave `u = 1.0` and noise `-log(-log u) = +inf`:
that token won whatever its logit. Over 200,058 vocabulary entries this
replaced 1.19% of all sampled tokens with a uniformly random one, mostly
non-Latin script pieces, which is the garbage seen in tool arguments.
- Evidence: `tests/inkling_kernels.rs`
  `logits_select_matches_softmax_full_vocab` (full vocab, 20K draws). Before
  the fix, tail mass 1.16% against 0.0014% expected (440 sd). After: tail
  within 1.5 sd and chi-square 7.1-7.6 on 5 dof, at T = 1 and 0.6. The old
  5000-token test missed it (one bad draw per ~3400).
- Fix: 23-bit uniform (max 1 - 2^-24, exact in f32), with `-log u` floored
  above 0.
- Host sampler (`pick`, top-k / top-p): it was correct. It's now f64, applies
  min-p after top-p (transformers' order), and has a chi-square unit test
  against the exact truncated softmax (5 settings, 100K draws each).
- Plumbing checked: request temperature / top_p / top_k are honored, and
  `--temperature` / `--top-p` set the defaults. pi sends no temperature, so
  the server defaults apply. Speculative decoding stays greedy-only and
  uploads `inv_temp = 0` itself. Sampled and greedy decoding share one
  `select_next` on the same logits buffer; only `inv_temp` differs.
- Added `min_p` and `seed` (request fields; `--min-p` on both CLIs, `--seed`
  on `grout`). A request that sets only a temperature now gets the server's
  top-k / top-p / min-p defaults.
- Gate: pi on two tasks, every run an independent random seed. `inventory`
  fixes 5 bugs in a small module (`gate.sh`). `ledger` implements 6 functions
  from docstrings (`gate2.sh`). Both use the scratchpad `sampling/` dir from
  the 2026-11-27 session.

  | setting | inventory | ledger | decode t/s |
  |---|---|---|---|
  | pre-fix binary, T=1 | 2/5 | 0/5 | 142 |
  | fixed, T=1 top_p=1 (defaults) | 13/13 | 10/10 | 141 |
  | greedy | 10/10 | 10/10 | 147 |
  | greedy + `--mtp` | 5/5 | - | - |
  | fixed, T=1 min_p=0.05 | - | 10/10 | 111 (host path) |

  The pre-fix failures were tool calls like `{"name قطع","args":...}` and
  `{"nameGuangxi",...}`.
- Defaults unchanged (T=1, top_p=1, as in generation_config.json): with the
  fix they match greedy and stay on the fast device path. min-p is available
  but costs ~21% decode on the host path, with no measured benefit here.
- Left: device-side top-p / min-p, if anyone uses them (a second pass with
  the max from `select_reduce` would do min-p); those requests still decode
  without speculation.

**Rejection sampling for speculative decoding (done 2026-11-27).** Requests
at plain temperature (any T > 0, no top-k / top-p / min-p; pi and Claude
Code send no sampling fields, so the server's T=1 default) use `--mtp` and
the n-gram drafter. Design (`dspark.rs` module doc):
- Both drafters are deterministic, so q is a point mass and rejection
  sampling reduces to: sample `y ~ p_i` in verify row `i`, accept the draft
  iff `y == x_i`, else emit `y` (accept w.p. p(x); y | y != x is p with x
  removed). The host loop is the greedy one unchanged; only the verify
  selection samples (`sample_partial`, `dspark_kernels.rs`, in the verify
  graph, branching on `inv_temp == 0` to the old argmax). No extra syncs,
  no logit copies.
- RNG: each row's Gumbel noise is keyed exactly like plain decoding,
  hash(seed, fed position, token). So every committed token is the same
  function of (context, seed) as in plain sampling: speculation reproduces
  plain sampling's text for a seed up to verify-path numerics, and
  exactness holds through 16-row n-gram rounds, rollback, EOS and the
  capped final commit with no case analysis. Separate accept / residual
  streams aren't needed (one draw per row does both).
- Phase two, Gumbel-coupled drafting: DSpark samples its drafts with the
  same noise (`markov_logits_argmax`, `GROUT_INKLING_GUMBEL_DRAFT=0` turns
  it off). It needs no draft probabilities and can't affect the output.
  Measured at T=1, 6 reps x 2: free 1.73 vs 1.64 tokens/round (114.6 vs
  108.0 t/s, +6%), json 5.98 vs 5.84, rename 3.74 vs 3.75: a small win,
  kept on; nothing like vLLM's 15-25% for probabilistic drafting (that is
  for its own drafter; first-draft accept here is 0.46 vs 0.40 on prose).
- Adaptive fallback (new; there was none before): at T > 0, EMAs of tokens
  per DSpark round and of round / step wall time switch to plain decode
  steps (`Phase::Step`: a t=1 forward that also writes the token's draft
  context, so rounds can resume) for 32 tokens, doubling to 128 while 4-round
  probes keep losing; an 8-token n-gram match ends a plain run.
  `GROUT_INKLING_SPEC_FALLBACK=1` enables it for greedy too (free greedy
  124.8 -> 146.6 t/s), off by default there to keep greedy output unchanged.

Gates:
- Unit (`tests/inkling_rejection.rs`, 200,058 vocab): verify-row samples
  equal the plain sampler at the same position 960/960; accepted-length
  distribution, row-0 replacement and bonus vs the exact host computation,
  20K draws: chi2 6.2 (7 dof), 9.6 (3), 3.3 (4) at T=1; 6.4, 3.9, 6.6 at
  T=0.6.
- Distribution (`examples/inkling_spec_dist.rs` + `scripts/spec_dist_chi2.py`,
  2500 plain vs 2500 speculative draws, disjoint seeds, first 8-12 tokens):
  free prose T=1 / T=0.6 and a copy prompt with random slots (n-gram rounds
  in 81-99% of rounds) at T=1 / T=0.6: every test p >= 0.09 (min p
  0.091 over 40 position / joint tests), joint first-3 p = 0.14-0.85. Same-seed pairs agree
  through 8 tokens in 295-300 of 300.
- `tests/inkling_mtp.rs` `speculative_sampling_reproduces_plain_sampling`:
  12/18 runs (96 tokens) identical to plain sampling, the rest diverge at
  near-ties (verify numerics), like greedy.
- Greedy: `inkling_bench --spec` token dumps (4 tasks x off/l12, 1219-1500
  tokens each) byte-identical to the parent build.
- pi gate at server defaults with `--mtp` (T=1): inventory 18/18, ledger
  18/18; plain T=1 5/5 + 5/5. Wall time per task 4.6 vs 7.2 s (inventory),
  7.7 vs 15.4 s (ledger); decode 282-297 vs 147 t/s, 5.3-5.6 tok/round.

Speed at T=1, `inkling_bench --spec --temp 1 -n 2000`, seeds 0-2, tok/s,
two interleaved rounds (identical to +-1%):

| task | plain | spec (DSpark) | spec + n-gram l12 | no fallback (DSpark / l12) | greedy spec (DSpark / l12) |
| --- | --: | --: | --: | --: | --: |
| rename | 147 | 317 | 328 | 315 / 325 | 382 / 480 |
| quote | 148 | 441 | 414 | 442 / 415 | 432 / 419 |
| json | 148 | 398 | 459 | 410 / 466 | 394 / 419 |
| free | 151 | 147 | 148 | 114 / 118 | 123 / 127 |

Tokens per round at T=1 (DSpark): rename 5.7, quote 7.2, json 6.8, free
1.7-2.1 (greedy: 6.0, 7.0, 6.6, 1.9). Accept rate per draft position at T=1:
0.9-0.98 on quote / json, 0.75-0.9 on rename, 0.35-0.6 on prose.
Free-form text was slower than plain decoding without the fallback, also
greedy (that predates this change). Long n-gram rounds at T=1 help json
(+15%) but not quote / rename. Varies a lot with the seed (rename reps
135-363 t/s): the thinking part is prose.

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

## 7. Fix sampling: agents shouldn't need temperature 0

With grout-server and pi (2026-11-26), agent turns at the checkpoint's
default sampling (temperature 1.0, top_p 1.0, from
`generation_config.json`) put garbage tokens into tool-call arguments and
the task failed; greedy with `--mtp` solved the same task cleanly. The
prefix cache was ruled out (`tests/inkling_prefix_cache.rs`). Whether the
sampler is wrong or T=1 is simply too loose for this model was never
checked.
- Check the sampler first. Plain temperature samples on the device;
  top-k / top-p go to the host (`engine.rs`, around the `greedy` /
  `host_sampling` split, and the host sampler with its 40-temperature
  floor). Draw many samples from fixed logits and compare the empirical
  distribution with softmax(logits / T) (KL or chi-square), for both
  paths. Also check RNG seeding / advancing per step and per verify row,
  and that sampled decoding reads the same logits as greedy.
- Compare with the reference: sample the same agent prompts at T=1 in
  transformers (or a trusted engine) and see how often tool arguments break.
- If the sampler is right: pick server defaults that work for agents (e.g.
  lower temperature, top_p 0.95, or min_p), and make sure per-request
  parameters are honored.
- Speculative decoding (DSpark, n-gram) is greedy-only, so sampled requests
  lose its speedup. Add rejection sampling so sampling keeps it.
- Gate: an agent task run at sampled settings (several seeds) through pi
  succeeds about as often as greedy.
