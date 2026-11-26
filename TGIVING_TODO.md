# Thanksgiving TODO

Items saved for later (2026-11-26). Inkling performance background is in
`src/inkling/PERF_TODO.md`.

## 1. N-gram speculator, combined with the DSpark (MTP) drafter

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
