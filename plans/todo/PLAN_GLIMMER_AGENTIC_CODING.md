# Muse Glimmer 1.5: faster agentic coding

Status: proposal, 2026-12-21. Nothing here is implemented.

Numbers marked **measured** were taken on 2026-12-21 (RTX 5090, `run_glimmer.sh` formats: R7_hm trellis MLPs, NVFP4 KV, DFlash-2 drafter).
Numbers marked **est.** are arithmetic and have not been tested.

## Summary

| # | item | expected gain | first step |
|---|---|---|---|
| 1 | Keep several sessions cached | a turn after another client's request: 8.4 s -> tens of ms (est.) | build it |
| 2 | Verify alternative drafts in unused rows | more tokens per round, mostly in thinking text; size unknown | measure candidate ranks, then decide |
| 3 | Fine-tune the drafter on agent traces | up to 27% decode per extra accepted token (est.) | after the measurement of item 2 |
| 4 | Cheaper verify attention at depth | about 5% decode at typical depth (est.) | profile, then prototype |

Item 1 and the measurement of item 2 are independent and can run in parallel.

## 1. Where the time goes

**Workload**: 1,735 requests of local agent sessions against grout servers, 2026-11-26 to 2026-12-21. Most were served by Inkling, so this
describes the shape of the work, not Glimmer's replies.

| | p25 | median | p75 | p90 |
|---|--:|--:|--:|--:|
| context, tokens | 41K | 67K | 97K | 115K |
| new prompt tokens, follow-up turns | 149 | 557 | 1432 | 2944 |
| output tokens | 97 | 210 | 562 | 1566 |

- Weighted by output, the median token is generated at 82K of context.
- 69% of the output tokens are thinking, 23% tool arguments, 8% text.
- At Glimmer's speeds, decode is about 85% of the engine time and prefill about 15% (est.).

**Decode**: 12 turns of one recorded session replayed through the server, 14K to 62K of context, 2,962 tokens (measured).
- About 280 tok/s overall, 3.8 tokens per round. The two longest replies: 203 and 221 tok/s, 2.6 and 2.9 tokens per round.
- A round takes about 13.4 ms: verify 11.0, draft 2.2, sampling 0.2. It drafts 15 tokens and verifies about 8.

**Depth** (measured, `glimmer_bench --blocks`, chunk 8192):

| depth | 1 row, ms | 8 rows | 16 rows | prefill of 512, tok/s | of 2048 |
|---|--:|--:|--:|--:|--:|
| 1K | 9.50 | 9.95 | 11.22 | 6541 | 8251 |
| 32K | 9.88 | 10.69 | 12.38 | 5705 | 7115 |
| 64K | 9.90 | 11.27 | 13.43 | 5163 | 6307 |
| 96K | 10.03 | 11.79 | 14.32 | 4636 | 5588 |
| 128K | 10.29 | 12.43 | 15.32 | 4232 | 5033 |

## 2. Item 1: keep several sessions cached

### Problem
The engine holds one sequence. A request that shares only the template's preamble (about 45 tokens) with it overwrites the global KV from there on,
and the first session has to be read again. Measured at 61,746 tokens:

| next turn of the session | first token | cached tokens |
|---|--:|--:|
| nothing in between | 0.04 s | 61,745 |
| after a 164-token request with another system prompt | 8.4 s | 42 |

The pinned system-prompt snapshot does not help: `Worker::keep_prefix` drops every snapshot past the divergence, the pinned one too, because its
global rows are about to be overwritten.

### Design
- **Session** = the token history, its images, `LastReply` (for `splice_reply`), one copy of the global rows `[0, len)`, and one or more
  *ring copies* (local rings plus drafter context) at positions `p <= len`. Restoring at `p` takes the global rows below `p` and the ring copy at `p`.
- **Several ring copies per session are needed.** A snapshot holds only the last 2047 local keys, so a restored state cannot be truncated any
  further. A next turn often leaves the history at the previous prompt's end (the replay did so on every turn), so park at least the ring
  copies at the last prompt's end, at the end of the reply, and at the end of the system messages when there is a pin.
- **Resume**: compare the new prompt with the live history and with every parked session, and take the plan that prefills least. Today's
  rules stay for the live one.
- **Park** only when the resume would lose the live session (reset, or a cut that discards at least 2048 tokens, to be tuned). Short
  one-off requests (titles, summaries) should not become sessions themselves: a minimum length decides.
- **Copy only what is new.** Global rows are append-only within a session, so parking again copies the rows since the last time.
- **Place**: pinned host memory, from a pool allocated once (pinning hundreds of MiB per switch is slow). Budget in MiB, `GROUT_GLIMMER_SESSION_MIB`,
  LRU, 0 turns it off. The memory plan must check *host* memory too; pinned pages cannot be swapped.

**Size** (from `kv.rs`): 3,744 bytes per token of global NVFP4 KV, 78 MiB per local ring copy, at most 40 MiB of drafter context.
62K tokens are 220 MiB plus 118 per ring copy. A budget of 4 GiB holds about 7 sessions of 100K tokens with two ring copies (est.).

**What exists**: `GlimmerKv::snapshot` and `restore` already take `Scope::Full` and `Place::Host`, with tests (`tests/glimmer_kv.rs`,
`glimmer_review_soak.rs`). The backend uses `Place::Device, Scope::Local` only. New: separating global rows from ring copies, incremental
copies, the pool, and the session table in `glimmer_worker.rs`.

### Steps
1. Worker: session table and resume choice against the scripted engine (`fake`), no GPU. Extend `glimmer_worker_random_resume` to interleaved clients.
2. `kv.rs`, `dflash.rs`, `backend.rs`: parked globals, ring copies, pool, memory plan.
3. A server benchmark in `scripts/` that interleaves two synthetic sessions and a title request (no recorded text in the repository).

### Gates
- A restored session gives the bits of one that was never parked: logits and next 200 tokens, f16 and NVFP4 KV, with and without the drafter,
  at the cuts of `tests/glimmer_backend.rs`, and after a re-park.
- Tokens per round after a restore equal those without a switch.
- At 62K: first token of a switched-back turn below 150 ms. No measurable cost for a single session (ABBA against the build before).
- Failed or cancelled requests leave parked sessions usable. The host budget is never exceeded.

## 3. Item 2: verify alternative drafts

### Idea
Rounds verify about 8 of 16 possible rows, and the other 8 cost 2.2 ms at 64K. The drafter ranks 16 candidates per position and keeps one.
Verifying the second choice too at uncertain early positions lets a round continue past a wrong draft: the target selects `y` as today, and if `y` is a
sibling that was verified, its row gives one more token. The rule stays exact (the draft tree is deterministic), and the noise is still
indexed by position.

### Step 1: measure (no new kernels)
For recorded contexts and fixed target texts, at each round's first rejected position, take the rank of the target's token among the 16 candidates,
ordered by the **selector score given the predecessor**. `Drafter::candidates()` returns ids and unary logits only, so the scores need
to be exposed or recomputed on the host. `dflash_fixed_texts` in `tests/glimmer_spec_model.rs` is the place to start.
- Report per kind: thinking, text, tool arguments; at 10K, 60K and 100K of context.
- Model tokens per second for 1 to 6 siblings with the block costs of section 1, against the current adaptive policy.
- Recorded sessions are private: keep them and anything derived token by token outside the repository.

**Go** if the model gives at least +10% on thinking text; otherwise stop here. Four siblings cost about 1.1 ms (est., 8% of a round), so they must
bring about 0.3 tokens per round to break even.

### Step 2: build
- **Attention**: a sibling and its descendants have positions that other rows of the block also have. Give each query a map from block
  position to staging row, for the split kernels of both layer kinds.
- **Bit identity**: tiles, warps and summation order are functions of the absolute position today. They must stay so: visit keys by position and
  redirect only the *load* to the staging row. Otherwise a sibling's logits differ in rounding from plain decoding and the text is no longer the same.
- **Commit** is a length change today. When the accepted path leaves the main line, its K / V rows have to be copied to their positions in all 52
  layers first.
- **Drafter context**: `TapRows` takes consecutive rows; an accepted path needs a gather.
- **Policy**: choose siblings and main-line length together by expected tokens per time. Graphs are keyed by row count, so the map must be data.

Gates: the block-against-serial bit tests with random trees; `dflash_text_is_plain_text`; the statistical gate of `spec.rs`; ABBA on the
session replay, no category slower.

## 4. Item 3: fine-tune the drafter

- **Why**: from 3.8 to 4.8 tokens per round at the same cost would be 27% (est.). No other item has that much room, and none is less certain.
- **When**: after step 1 of item 2. If the right token is usually among the 16 candidates, the ranking is weak, and training only the selector
  (small matrices) may be enough. If it is missing, the five layers need training.
- **Data**: Glimmer's own replies on agent prompts, with the taps of layers 1, 13, 25, 37 and 49 from this engine with the R7_hm MLPs. One row of taps is 66 KB
  in f16, so train on taps computed on the fly or on a sample.
- **Constraint**: 32 GB of device memory for target and training together; probably alternating phases. The assistant's license and training
  recipe have to be checked first.
- **Gate**: accepted tokens per round on held-out sessions, thinking and tool arguments apart, no category worse. Exactness does not depend on the drafter.

## 5. Item 4: cheaper verify attention at depth

- From 1K to 96K, 8 rows cost 1.8 ms more and 16 rows 3.1 ms more, against 0.5 ms for 1 row. So this is arithmetic per row, not reading the KV.
- Halving the growth saves about 0.7 ms of a 13.4 ms round at 64K, 5% (est.); more if item 2 fills the rows.
- First profile `glm_attn_split_nvfp4` at 1, 8 and 16 rows. Then the candidate: `Q K^T` and `P V` with FP8 operands, as prefill has them (456-536
  against about 190 TFLOP/s).
- Decode and verify must change together, or a verified row differs from a decoded one. It is lossy, so it needs the decode-mode KL against BF16 and
  long decodes at 64K and 128K, not only the prefill KL.

## 6. Owed checks of the default (R7_hm)

Quality at long context, decode-mode KL, the image gate, a 300K prefill, and success on real agent tasks:
[PLAN_GLIMMER_TRELLIS_COMPARISON.md](PLAN_GLIMMER_TRELLIS_COMPARISON.md).

## 7. Not planned

- **N-gram drafting**: only 7% of the recorded output tokens continue a match of 16 or more tokens. At most 4% faster decode (est.), less in
  practice, because DFlash is already good at copies.
- **More prefill kernels**: a typical turn adds about 560 tokens, 0.1 s.
- **More trellis formats** (comparing the existing ones is planned, section 6): the next smaller file gains 5% on plain decode for 18% more KL.
