# Muse Glimmer 1.5: faster agentic coding

Status: 2026-12-21. Items 1 and 2 are implemented and on by default. Item 3: the selector-only fine-tune gave nothing (stopped);
the five-layer fine-tune is not started. Item 4 is built, off by default, adoption undecided. The four branches are integrated in
one stack and measured together (section 8).

Numbers marked **measured** were taken on 2026-12-21 (RTX 5090, `run_glimmer.sh` formats: R7_hm trellis MLPs, NVFP4 KV, DFlash-2 drafter).
Numbers marked **est.** are arithmetic and have not been tested.

## Summary

| # | item | gain | status |
|---|---|---|---|
| 1 | Keep several sessions cached | a turn after another client's request at 62K: 9.2 s -> 140-155 ms with ~500 new tokens (measured) | built, on by default |
| 2 | Verify alternative drafts in unused rows | decode on the session replay +9 to +12% (measured) | built, on by default |
| 3 | Fine-tune the drafter on agent traces | selector only: none (measured); five layers: unmeasured, at most about +33% (model) | selector: stopped; layers: not started |
| 4 | Cheaper verify attention at depth | 2% of a round at 64K, 4-5% at 128K (measured) | built, off by default; decide on adoption |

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

### Results (2026-12-21): built, on by default (`GROUT_GLIMMER_SESSION_MIB`, default 2048; 0 turns it off)

- Restored sessions are bit-identical to never-parked ones (160 of 160 comparisons, tokens per round equal).
- No measurable single-session cost (ABBA: first token 133.2 / 133.5 ms, decode 431.4 / 431.7 tok/s).
- First token of a switched-back turn at 62K: 81-92 ms with ~90 new tokens, 139-152 ms with ~500, against 7.1-7.9 s without parking.
- **Missed:** under 150 ms on the first switch back after a new session (190-249 ms, pinning).

Details: src/glimmer/TODO.md, "Parked sessions". Numbers with the other items on top: section 8.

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

### Step 1 results (2026-12-21): **go**, by a small margin

The model gives **+11.6% [11.0, 12.3] on thinking text** with up to 4 siblings, over the
gate of +10%. It assumes that verifying a sibling costs only its row. At 100K of context it gives +10.3% [9.4, 11.2], and 0.25 ms of extra
work per round with a sibling would put the pooled figure at +9.5%, below the gate.

**Method** (`examples/glimmer_sibling_ranks.rs`, `scripts/glimmer_sibling_model.py`, `scripts/glimmer_sibling_sessions.py`):
- Contexts: recorded pi sessions (private, kept in `~/.cache/grout-glimmer/agentic/altdraft/`), re-rendered with Glimmer's template
  (stand-in system prompt and tool declarations, reasoning effort high). Glimmer writes its own reply at 10K, 60K and 100K: T 1, top-k 64,
  top-p 0.95, at most 600 tokens (59 of 360 replies cut there). Server defaults: `w4a4x2` prefill, NVFP4 KV, R7_hm trellis MLPs.
- 94 sessions, 360 replies, 108,756 reply tokens. A full draft is made **at every position**, so the model restarts each round exactly where the
  previous one would end. Candidates are ordered by the selector score given the predecessor, recomputed on the host (its first choice
  differs from the drafter's at 1 of 1.6M positions).
- Model: a round is draft 2.2 ms + sampling 0.2 ms + block(rows), block times measured by `glimmer_bench --blocks` (below). A round verifies the
  anchor, `k` drafts and `s` siblings (at most 16 rows), chosen by the rule of `spec::Policy` with probabilities calibrated online. A sibling adds one
  token when the first rejected draft is its position and the target's token is that choice. **Free in the model:** the attention position map, the
  K / V copy of an accepted sibling row in 52 layers, the drafter's gather, choosing the siblings. No plain-decoding fallback in either arm.
- The model's baseline (3.63 tokens per round, 255-313 tok/s) agrees with the replay of section 1 (3.8, 280). Scaling the policy's rate target by
  0.5 to 1.5 changes the baseline by at most 1%, and verifying all 16 rows always is 13-16% slower: the baseline is not a weak one.

| block, ms | 1 row | 2 | 4 | 8 | 9 | 12 | 16 |
|---|--:|--:|--:|--:|--:|--:|--:|
| 10K | 9.66 | 9.91 | 10.16 | 10.30 | 11.04 | 11.41 | 11.71 |
| 60K | 10.08 | 10.38 | 10.40 | 11.13 | 11.91 | 12.76 | 13.25 |
| 100K | 10.06 | 10.34 | 10.91 | 11.86 | 12.87 | 13.54 | 14.45 |

Four rows past 8 cost 1.1 / 1.6 / 1.7 ms (est. above: 1.1). Up to 4 siblings bring 0.45 tokens per round (3.63 to 4.08), over the 0.3 needed.

**Rank of the target's token at the first rejected position** (share of rounds under the baseline's round boundaries, all depths):

| kind | rounds (sessions) | 2nd | 3rd | 4th | 5th-7th | 8th-16th | not among 16 | among 16 [95% over sessions] |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| thinking | 18,104 (88) | 0.276 | 0.136 | 0.081 | 0.130 | 0.115 | 0.262 | 0.738 [0.722, 0.753] |
| text | 1,638 (55) | 0.380 | 0.151 | 0.080 | 0.097 | 0.093 | 0.199 | 0.801 [0.773, 0.825] |
| tool arguments | 7,857 (90) | 0.372 | 0.123 | 0.069 | 0.097 | 0.084 | 0.254 | 0.746 [0.731, 0.764] |

| among 16, by depth | 10K | 60K | 100K |
|---|--:|--:|--:|
| thinking: rounds (sessions), share | 2,532 (41), 0.791 | 8,640 (45), 0.735 | 6,930 (40), 0.722 |
| text | 444 (29), 0.838 | 507 (20), 0.755 | 687 (17), 0.811 |
| tool arguments | 727 (46), 0.791 | 2,651 (47), 0.762 | 4,479 (43), 0.729 |

In thinking text the second choice is the target's token 33 / 27 / 26% of the time at 10K / 60K / 100K (22% by the unary logits alone, pooled).

**Modelled tok/s against the baseline**, percent [95% over sessions], up to K siblings chosen together with the main line:

| | thinking | text | tool arguments | all output |
|---|--:|--:|--:|--:|
| K = 1 | +6.6 [6.2, 7.0] | +5.1 [3.6, 6.8] | +2.6 [2.1, 3.2] | +5.1 [4.7, 5.4] |
| K = 2 | +9.6 [9.1, 10.1] | +7.3 [5.5, 9.3] | +3.5 [2.8, 4.3] | +7.2 [6.7, 7.7] |
| K = 3 | +10.8 [10.3, 11.4] | +8.8 [6.9, 10.8] | +4.0 [3.2, 4.7] | +8.2 [7.6, 8.7] |
| K = 4 | +11.6 [11.0, 12.3] | +8.9 [7.3, 10.7] | +4.0 [3.1, 4.8] | +8.6 [8.0, 9.2] |
| K = 5 | +11.9 [11.2, 12.6] | +8.9 [7.1, 10.8] | +3.9 [3.1, 4.8] | +8.8 [8.1, 9.4] |
| K = 6 | +11.8 [11.1, 12.5] | +8.5 [6.7, 10.4] | +3.9 [3.1, 4.7] | +8.7 [8.1, 9.3] |
| K = 4, thinking at 10K / 60K / 100K | +13.6 / +12.1 / +10.3 | | | |
| K = 4, +0.1 ms per round with a sibling | +10.7 | +7.5 | +3.2 | +7.7 |
| K = 4, +0.25 ms | +9.5 | +6.7 | +2.6 | +6.8 |
| K = 4, +0.5 ms | +7.7 | +4.9 | +1.6 | +5.2 |

- Placing exactly K siblings after the main line was chosen is worse (at best +9.1% on thinking, K = 3): the siblings must be traded against main-line rows.
- Upper bounds, not for the gate: if a hit sibling also got its descendants for free, K = 4 would give +22% on thinking; any of the six other choices at
  every position at no cost, +31%.
- Tool arguments gain little (4%), and in Glimmer's replies here they are half of the output (30-44% thinking), unlike the recorded 69% thinking.
  The whole-output gain to expect is below 9%.
- For step 2: the budget for attention map, commit copy and gather together is about 0.1-0.2 ms per round. Measure that first.

**Item 3's question.** The right token is among the 16 candidates at about three quarters of the first rejections (table above), and missing at one
quarter (20-26% by kind, more at depth for thinking and tool arguments). So the larger part is ranking, the smaller part candidates the five layers do not
produce. How much of the ranking part a selector-only fine-tune can win is not measured: under sampling, many rejections are the target's own draw.

### Step 2 results (2026-12-21): built, **on by default** (`GROUT_GLIMMER_SIBLINGS`, default 4; 0 turns it off)

All design points are in (`src/glimmer/tree.rs`, "Siblings" in `spec.rs`). Decode on the session replay is **+9.5 to
+12%**, with the same output counts in every turn.

**Overhead** (`tests/glimmer_tree.rs` `tree_overhead`, at 10K and 60K): verify and select of a tree against the plain
block -0.001..+0.003 ms, the commit of a sibling row +0.014 ms; together 0.012-0.016 ms per sibling round (limit 0.15).
The drafter's alternatives and the host's choice are not in this figure; they are in the replay.

**Plain blocks are slightly slower**: the split kernels load the map entry for every key row. `glimmer_bench --blocks`,
ABBA against the parent (vpwrskrz), `w4a4x2`, NVFP4 KV, R7_hm:

| block, ms: parent / new | 1 row | 8 | 9 | 16 |
|---|--:|--:|--:|--:|
| 10K | 9.73 / 9.75 | 10.37 / 10.38 | 11.16 / 11.24 | 11.92 / 11.90 |
| 60K | 10.15 / 10.17 | 11.18 / 11.24 | 12.00 / 12.12 | 13.45 / 13.56 |

That is 0.2-0.9% at 60K. It is inside the replay figures below (the replay's parent arm does not pay it).

**Session replay** (`scripts/agent_replay.sh`, ABBA, parent against siblings on, 60K target, `MAX_SEQ_LEN` 131072,
chunk 8192), decode tok/s:

| | parent | siblings | |
|---|--:|--:|--:|
| agent, T 1 | 222.1 / 220.9 | 248.4 / 248.3 | +12.1% |
| agent, greedy | 267.6 / 266.6 | 293.2 / 291.8 | +9.5% |
| chat, T 1 | 240.6 / 240.3 | 263.5 / 264.0 | +9.6% |

Wall time -7%, -4%, -9%. TTFT and prefill are unchanged within the spread of the two parent runs. Of 37 turns one is
slower (-0.5%, greedy, 113 tokens); none of the three scenarios is. Tokens per round 3.10 to 3.52 (+14%). A round with
siblings verifies 2.8 of them on average and a sibling is taken in about every third round.

The model of step 1 was not pessimistic here: these are the replay's synthetic sessions, not the recorded ones, so the
two figures are not the same measurement.

**Gates** (all with `w4a4x2` and R7_hm unless noted):
- Block against serial, random trees (`glimmer_tree`): 12 trees, 386 rows, at positions 200, 2040 and 4089: logits,
  tokens, drafter taps, K / V and the next step bit-identical. Also `blocks_match_serial_decoding`.
- Sibling loop with a replayed drafter: the text is plain decoding's, greedy and sampled.
- `dflash_text_is_plain_text`: identical with and without siblings.
- Statistical gate (`speculative_distribution`, three prompts, 1000 replies each): the sibling arm passes (lowest
  p 0.19 over 15 tests, 315-459 siblings taken per prompt) and the broken rule is still rejected.
- Replay: no scenario slower (above).

## 4. Item 3: fine-tune the drafter

- **Why**: from 3.8 to 4.8 tokens per round at the same cost would be 27% (est.). No other item has that much room, and none is less certain.
- **When**: after step 1 of item 2. If the right token is usually among the 16 candidates, the ranking is weak, and training only the selector
  (small matrices) may be enough. If it is missing, the five layers need training.
- **Data**: Glimmer's own replies on agent prompts, with the taps of layers 1, 13, 25, 37 and 49 from this engine with the R7_hm MLPs. One row of taps is 66 KB
  in f16, so train on taps computed on the fly or on a sample.
- **Constraint**: 32 GB of device memory for target and training together; probably alternating phases. The assistant's license and training
  recipe have to be checked first.
- **Gate**: accepted tokens per round on held-out sessions, thinking and tool arguments apart, no category worse. Exactness does not depend on the drafter.

### Selector-only experiment (2026-12-21): **no gain**, not worth it

Fine-tuning only the candidate selector (`hidden_projection` and both codebooks, the released weights as the start)
does not change accepted tokens per round on held-out sessions.

**Method** (`examples/glimmer_selector_dump.rs`, `scripts/glimmer_selector_{data,train,eval}.py`):
- Data: the 360 Glimmer replies of item 2, replayed teacher forced; at every position the drafter's hidden states, top-16
  unary logits and candidate ids are dumped (108K positions, 21 GB, private, `~/.cache/grout-glimmer/agentic/selector/`).
- Split by session with a hash fixed before training: 58 train (60K positions), 9 validation, 27 test.
- Teacher-forced cross-entropy over the 16 candidates, pulled towards the released weights (L2 to the start). Uniform,
  decayed and reach-weighted (D-PACE-like) positions; all three matrices, `hidden_projection` alone, a shared 256 x 256 map
  per matrix, and a single scale on the pairwise term. Settings and epoch chosen on validation.
- Test: once, with the round model of item 2. The released selector's walk on the dumps reproduces the engine's records on
  all 37,627 test anchors (same accepted length, rank and continuation; confidence within 1e-5).

**Test sessions, trained against released** (change in percent [95% over sessions]):

| kind | tokens/round, released -> trained | change | tok/s change |
|---|---|---|---|
| thinking | 2.12 -> 2.12 | +0.1 [-0.5, +0.7] | +0.2 [-0.3, +0.7] |
| tool arguments | 5.81 -> 5.81 | -0.0 [-0.5, +0.4] | -0.1 [-0.6, +0.4] |
| text | 3.61 -> 3.62 | +0.3 [-1.2, +1.4] | +0.5 [-1.4, +1.4] |
| all | 3.74 -> 3.74 | +0.0 [-0.4, +0.4] | +0.0 [-0.3, +0.4] |

- In tok/s: 270.0 -> 270.1. **The gate is not met.** At 10K of context alone thinking is worse (-1.3% [-3.2, -0.3]).
- With up to 4 verified siblings (item 2) the trained selector changes all output by -0.2% [-0.6, +0.2] (text -1.4%).
  Siblings with the released selector give +12.8% tokens per round and +8.8% tok/s on these test sessions.
- Validation says why. The training loss falls (0.67 -> 0.58-0.65) while the held-out cross-entropy moves by about 1% at most and the
  mean correct draft prefix by 0.3% at most, for every setting. Higher rates make both worse.
- More data is unlikely to change it: with 14, 29 and 58 training sessions the validation prefix is 4.692, 4.690 and
  4.692 (released 4.687) and the cross-entropy 0.814, 0.810, 0.809 (released 0.815). Sets orders of magnitude larger were
  not tried.

**Headroom: what the target itself would draft** (`glimmer_selector_dump --greedy`, `scripts/glimmer_selector_ceiling.py`;
27 sessions, 30K positions). A deterministic drafter's best proposal is the target's most likely token.

| kind | first draft right: drafter | target's argmax | mean correct run: drafter | argmax | rejections where the sampled token was the argmax |
|---|--:|--:|--:|--:|--:|
| thinking | 0.596 | 0.682 | 1.75 | 3.04 | 0.39 |
| tool arguments | 0.910 | 0.950 | 8.24 | 10.98 | 0.67 |
| text | 0.770 | 0.833 | 3.53 | 5.23 | 0.51 |

- With every draft replaced by the argmax the round model gives 3.78 -> 5.25 tokens per round, **+33% tok/s** (thinking +27%).
  That is a perfect drafter. The 3.8 -> 4.8 of the estimate above would need most of this gap.
- In thinking, 6 of 10 rejections are the target sampling something other than its own first choice. No drafter removes those.

**What a full-layer fine-tune would need** (est., none of it tried):
- Data: millions of positions. Teacher-forced taps come at 16 rows a block, so replaying is cheap next to generating replies.
  Taps are 66 KB a token; storing the `fc` output (13 KB) instead freezes `fc`.
- The five layers plus `fc` are about 2.7B weights: with Adam in f32 they do not fit beside the target on 32 GB. Either low-rank
  adapters, or training from stored taps without the target loaded.
- A differentiable torch drafter (`scripts/glimmer_dflash_reference.py` has the forward pass), then re-quantisation to
  W4A16 NVFP4, checked with the quantised weights, since that step may undo a small gain.
- Before starting: a small adapter run that shows any held-out gain at all. The selector shows none.

**License.** The drafter is Apache 2.0. Distributing modified weights needs the license, its notices, and a prominent
statement that the files were changed (section 4); Meta's usage policy also applies. No weights are distributed or
committed, the engine loads only the released checkpoint, and weights trained on private sessions stay private.

## 5. Item 4: cheaper verify attention at depth

Status, 2026-12-22: **on by default** (user decision, after the 200K-300K check below); `GROUT_GLIMMER_ATTN_STEP_FP8=0` turns it off.
The first prototype's status and numbers (2026-12-21) follow.
`GROUT_GLIMMER_ATTN_STEP_FP8=1` switches decode and verify of the 13 global layers (NVFP4 KV only) to
`glm_attn_split_nvfp4_fp8` (`oxide-kernels/src/glimmer_attn.rs`). Numbers below are **measured** (RTX 5090).

### Profile of `glm_attn_split_nvfp4`
One global layer (`glimmer_attn_bench --graph 1`, us), split + merge + prep:

| depth | 1 row | 4 | 8 | 16 |
|---|--:|--:|--:|--:|
| 1K | 10.0 | 12.8 | 13.5 | 21.9 |
| 32K | 29.1 | 34.4 | 61.6 | 102 |
| 64K | 31.5 | 64.0 | 107 | 184 |
| 128K | 50.9 | 106 | 181 | 313 |

- At 64K, 13 layers x (184 - 31) us = 2.0 ms from 1 to 16 rows, of the 3.7 ms a step block grows. The other half is there at 1K too.
- `ncu` on the split launch at 64K, 1 / 8 / 16 rows: 30.9 / 119 / 209 us; tensor pipe busy 18 / 38 / 43% of the elapsed time; heavy
  ALU (NVFP4 decode, `exp`) about a quarter; executed IPC 0.50 / 1.03 / 1.17; L2 hit rate 7 / 85 / 91%; DRAM throughput 35 / 10 / 5%.
- So the growth is neither DRAM nor L2 bandwidth (L2 throughput 23%) nor spilling (none). Each token is its own CTA and streams all keys
  from L2 itself (306 MB per launch at 16 rows), and 191 registers plus 33 KB of shared memory allow 2 CTAs, 8 warps, per SM: the MMAs
  are the busiest pipe but the warps cannot keep it busy.
- f16 KV is slower than NVFP4 (211 against 184 us at 16 rows): reading fewer bytes outweighs the decode.
- Halving the MMA count alone in the f16 kernel (an ablation with wrong results) saved 15% at 16 rows.

### FP8 operands
Q K^T and P V on the MXFP8 `mma.sync.m16n8k32` (the plain e4m3 MMA has half its rate), 128-key tiles, 32 keys per warp. Q and K are
rounded to e4m3 at unit scale, P is `e4m3(256 P)`, V has one power-of-two scale per 32 keys and 16-channel group, taken from the
NVFP4 scales of the keys the row sees. Every operand depends on the row's position alone, so verified rows equal decoded ones.

Kernel time per layer (two ABBA sessions agree to 0.4%; the switch off reproduces the untouched build):

| depth | 1 row | 8 | 16 |
|---|--:|--:|--:|
| 1K | 9.6 (-5%) | 13.7 (+2%) | 19.3 (-12%) |
| 64K | 25.1 (-20%) | 80.4 (-25%) | 141 (-23%) |
| 128K | 37.1 (-27%) | 131 (-28%) | 230 (-27%) |

Step block with trellis MLPs, chunk 8192 (`glimmer_bench --blocks`, ms, ABBA against the untouched build):

| depth | 1 row | 8 rows | 16 rows |
|---|--:|--:|--:|
| 1K | 9.54 -> 9.55 | 10.00 -> 10.02 | 11.36 -> 11.35 |
| 64K | 9.93 -> 9.86 (-0.8%) | 11.32 -> 11.01 (-2.7%) | 13.66 -> 13.23 (-3.1%) |
| 128K | 10.30 -> 10.11 (-1.8%) | 12.45 -> 11.82 (-5.1%) | 15.57 -> 14.66 (-5.8%) |

That is about 2% of a round at 64K and 4-5% at 128K, short of the estimate (5% at 64K): the growth falls by a quarter, not by half.
With e4m3 operands the tensor pipe is 13% busy and the heavy ALU pipe is the busiest (forming the operands); 245 registers, still 2
CTAs per SM. A cheaper NVFP4 -> e4m3 conversion is the next lever; not tried.

### Quality
Limits fixed before the KL runs: decode KL against BF16 at most 1.15x the switch-off run's, loss at most +0.005 nats/token above it.

- Decode mode, all KLD sets after 1024 tokens of prefill (`--arith fast`, R7_hm MLPs, NVFP4 KV, 3411 rows): mean KL against BF16
  6.43e-2 -> 6.97e-2 (**1.08x**; 0.98x without tool chat, whose few large rows carry the difference: +5.3e-3 +- 4.2e-3 per row
  paired). Loss +0.0001 nats/token. **Pass.**
- Long decodes, 4096 tokens after the prefill (`--mode kv`, NVFP4 MLPs, against f16 KV without FP8), off -> on:

  | text, depth | KL to f16 KV | top-1 miss | loss minus f16 KV |
  |---|---|---|---|
  | Rust, 64K | 6.2e-3 -> 6.7e-3 | 1.17 -> 1.07% | +0.0006 -> +0.0010 |
  | Rust, 128K | 3.4e-3 -> 4.1e-3 | 1.20 -> 1.20% | +0.0034 -> +0.0039 |
  | Wikitext, 64K | 3.0e-3 -> 3.5e-3 | 2.27 -> 2.15% | +0.0005 -> -0.0010 |
  | Wikitext, 128K | 2.9e-3 -> 3.3e-3 | 2.12 -> 2.73% | +0.0025 -> -0.0009 |

  Loss on minus off, pooled: -0.001 (each +- 0.0015 to 0.0020). **Pass.**
- Bit identity with the switch on: `rows_do_not_depend_on_block_size`, `graph_replay_equals_eager`, and in `glimmer_spec_model`
  (`GLIMMER_ARITH=fast`) `blocks_match_serial_decoding`, `speculative_text_is_plain_text`, `dflash_text_is_plain_text` (strict,
  40 of 40 runs identical) all pass.
- Against the f64 reference on synthetic inputs a global row's relative L2 is up to 0.16 (test limit with the switch on: 0.25). On real
  projections the NVFP4 KV error dominates: median 3.9e-2 -> 4.9e-2 (layer 3), 1.0e-1 -> 1.1e-1 (layer 51).

The kernel was written before the draft trees of item 2 and did not take their position map; it does now (section 8). The kernel
and block times above were measured without the map.

### FP8 against FP16 at 200K-300K (2026-12-22)

**Limits, fixed before any run of this round.** Arms: switch off (FP16 operands, the default) and on, NVFP4 KV, the server's
MLPs (R7_hm) and KV (`nvfp4,own,fp8`), prefill `w4a4x2`, decode `fast`, 16-row step blocks.
- Decode KL against BF16 over 4,096 rows from 131,072 / 204,800 / 262,144 / 299,008 tokens, sets `code`, `prose`, `tools`:
  KL(on) / KL(off) at most 1.15 and loss(on) - loss(off) at most +0.005 nats/token, **at every depth, pooled and in every set**.
  Judged on the point estimate; an interval (95%, resampled 128-token stretches, paired) that reaches past the limit is called
  out as not settled.
- Needles at 200K and 300K: on finds no fewer facts than off.
- Speed has no limit; it is what is being bought.

**Results** (2026-12-22, base `sprvtlyk`; tools `scripts/glimmer_fp8_depth.sh`, `examples/glimmer_spec_forced.rs`; logs, rows and
references in `~/.cache/grout-glimmer/fp8depth`). Speeds are means of ABBA runs, one process each; the two runs of an arm agree to
0.5% unless noted. "300K" is 307,200 tokens for speed and the rows from 299,008 for KL.

Attention kernel per global layer (`glimmer_attn_bench --graph 1`, split + merge + prep, us), off -> on:

| depth | 1 row | 4 | 8 | 16 |
|---|--:|--:|--:|--:|
| 128K | 51.1 -> 38.8 (-24%) | 108.7 -> 85.4 (-21%) | 188 -> 145 (-23%) | 327 -> 258 (-21%) |
| 200K | 73.2 -> 53.6 (-27%) | 159 -> 125 (-22%) | 278 -> 211 (-24%) | 481 -> 374 (-22%) |
| 256K | 90.3 -> 64.9 (-28%) | 198 -> 154 (-22%) | 347 -> 262 (-25%) | 601 -> 464 (-23%) |
| 300K | 104 -> 74.4 (-28%) | 227 -> 175 (-23%) | 401 -> 302 (-25%) | 696 -> 534 (-23%) |

At 128K with 16 rows the sibling-tree argument costs the FP8 kernel 12% (230 -> 258 us) and the FP16 one 4% (313 -> 327), so the
gain is smaller than first published (-27%).

Whole step block (`glimmer_bench --blocks`, R7_hm, ms), off -> on:

| depth | 1 row | 4 | 8 | 16 |
|---|--:|--:|--:|--:|
| 128K | 10.32 -> 10.15 (-1.7%) | 11.37 -> 11.09 (-2.4%) | 12.53 -> 12.00 (-4.2%) | 15.64 -> 14.90 (-4.7%) |
| 200K | 10.63 -> 10.36 (-2.5%) | 12.06 -> 11.66 (-3.3%) | 13.80 -> 12.95 (-6.1%) | 17.91 -> 16.66 (-7.0%) |
| 256K | 10.88 -> 10.52 (-3.3%) | 12.59 -> 12.06 (-4.2%) | 14.97 -> 13.67 (-8.7%) | 19.61 -> 17.96 (-8.4%) |
| 300K | 11.05 -> 10.66 (-3.6%) | 12.98 -> 12.34 (-4.9%) | 15.47 -> 14.23 (-8.0%) | 20.88 -> 18.99 (-9.0%) |

(The second run of the ABBA, an "on" run, was 12-20% slow throughout, prefill too, and was replaced by a fifth run; the cause
is unknown. 256K, 8 rows, off: the two runs differ by 3%.)

**Speculative decode, end to end** (`glimmer_spec_forced`: the real loop, DFlash drafter, up to 4 siblings, the deterministic
policy, greedy replies of the switch-off run forced in both arms; three texts per depth, 414-768 tokens each), tok/s:

| depth | all three, off -> on | code, explain | code, repeat 30 lines | prose, summary | tokens per round off / on | verify ms per round off -> on |
|---|--:|--:|--:|--:|--:|--:|
| 128K | 318 -> 333 (+4.6%) | +4.9% | +3.0% | +5.3% | 5.11 / 5.13 | 13.8 -> 13.2 |
| 200K | 329 -> 351 (+7.0%) | +7.4% | +7.3% | +5.6% | 5.89 / 5.95 | 15.7 -> 14.7 |
| 256K | 289 -> 312 (+7.8%) | +9.9% | +9.0% | +1.4% | 5.57 / 5.58 | 17.0 -> 15.7 |
| 300K | 239 -> 254 (+6.2%) | +9.8% | +4.7% | +4.6% | 4.69 / 4.62 | 17.4 -> 16.0 |

The spread between texts and depths is mostly drafts accepted (the drafter sees the arm's own hidden states). The draft step
(2.2 ms a round) does not change.

**Quality against BF16.** The references now reach 303,104 tokens (`glimmer_kld_reference.py long --length 303104 --windows ..
--f16`; about 20 min a set, GPU peak 21 GiB); their first 131,072 tokens give the old sets' losses bit for bit. Past the old
length, `code` continues with public crate sources and `prose` with wikitext's head and a crate's changelog. 4,096 rows per
set and depth, KL(on) / KL(off) [95%]; in brackets after the pooled ratio the KL of off and on:

| from | pooled | code | prose | tools |
|---|---|---|---|---|
| 128K | 1.042 [1.008, 1.082] (0.193, 0.201) | 1.037 [1.002, 1.077] | 1.027 [1.007, 1.045] | 1.043 [1.006, 1.086] |
| 200K | 1.014 [0.958, 1.073] (0.221, 0.224) | 0.995 [0.955, 1.050] | 1.023 [1.010, 1.038] | 1.014 [0.952, 1.078] |
| 256K | 1.013 [0.965, 1.058] (0.146, 0.148) | 1.009 [0.927, 1.098] | 1.026 [0.988, 1.062] | 1.012 [0.959, 1.061] |
| 300K | 1.000 [0.962, 1.040] (0.188, 0.188) | 1.028 [0.989, 1.065] | 1.028 [0.921, 1.115] | 0.998 [0.957, 1.040] |

Loss(on) - loss(off), nats/token [95%]:

| from | pooled | code | prose | tools |
|---|---|---|---|---|
| 128K | -0.0127 [-0.025, -0.001] | +0.0013 [-0.001, +0.003] | -0.0004 [-0.003, +0.002] | -0.039 [-0.075, -0.004] |
| 200K | -0.0019 [-0.015, +0.013] | -0.0021 [-0.005, +0.000] | +0.0003 [-0.002, +0.002] | -0.004 [-0.045, +0.039] |
| 256K | **+0.0052** [-0.007, +0.017] | +0.0010 [-0.001, +0.003] | -0.0029 [-0.006, +0.001] | **+0.018** [-0.017, +0.054] |
| 300K | -0.0160 [-0.025, -0.006] | -0.0007 [-0.003, +0.002] | +0.0026 [+0.000, +0.005] | -0.050 [-0.078, -0.020] |

Against the limits: **KL passes everywhere** (no interval reaches 1.15). **Loss misses at 256K**, on the point estimate: pooled
by 0.0002 and `tools` by 0.013, both inside an interval that includes zero; at the other three depths the same figures are
negative, so this is noise of the `tools` set rather than a loss. `code` and `prose` pass at every depth; `prose` at 300K has
an interval that ends at the limit. The KL increase of 1-4% is small but real where intervals exclude 1.

**Needles** (`glimmer_needle`, five facts in the public Rust text and in the wikitext one, 205,024 and 307,424 tokens): 20 of
20 found with the switch off and 20 of 20 with it on. **Pass** (the test is at its ceiling in both arms).

Not run: the image gate, server sessions or task success, sampled replies, the adaptive policy with measured costs and its
cost table with the switch on, and the bit-identity tests (they passed in section 8; the kernel has not changed since).

## 6. Owed checks of the default (R7_hm)

Quality at long context, decode-mode KL, the image gate, a 300K prefill, and success on real agent tasks:
[PLAN_GLIMMER_TRELLIS_COMPARISON.md](PLAN_GLIMMER_TRELLIS_COMPARISON.md).

## 7. Not planned

- **N-gram drafting**: only 7% of the recorded output tokens continue a match of 16 or more tokens. At most 4% faster decode (est.), less in
  practice, because DFlash is already good at copies.
- **More prefill kernels**: a typical turn adds about 560 tokens, 0.1 s.
- **More trellis formats** (comparing the existing ones is planned, section 6): the next smaller file gains 5% on plain decode for 18% more KL.

## 8. The four branches combined (2026-12-21)

Order on vpwrskrz: draft siblings, selector experiment, parked sessions, FP8 step attention. Fixed while integrating:
- `glm_attn_split_nvfp4_fp8` did not take the tree argument of the split kernels, so with `GROUT_GLIMMER_ATTN_STEP_FP8=1` its launch
  was wrong. It now reads keys through the position map.
- `cargo test --lib glimmer`: the two `kernels_compile` tests did not pass the new `shift` tensor.
- The parked-session gate ran without siblings. It now drafts them and reports the parks that followed a committed sibling path.

**Tests** (all pass): `cargo test --lib glimmer` (99, 1 ignored); `glimmer_attn`, `glimmer_backend`, `glimmer_kv`, `glimmer_tree`,
`glimmer_review_spec`, `glimmer_review_rc` (`REVIEW_CFG=image,mtp`), `glimmer_sessions`; in `glimmer_spec_model` the block and
drafted-text tests, the sampling distribution on three prompts and the resume / drafter tests.
- Sessions with siblings: bit-identical, f16 and NVFP4 KV, NVFP4 and R7_hm MLPs; 22 to 24 of 24 parks per run followed rounds that
  had committed a sibling path.
- FP8 step attention with siblings (switch on): random trees equal serial decoding (`w4a4x2` and `fast`), drafted text with siblings
  equals plain, sessions bit-identical.

**Session bench** (`scripts/glimmer_session_bench.py`, 62K, two sessions, ABBA against vpwrskrz), medians of the two runs:

| first token of a turn | vpwrskrz | combined |
|---|--:|--:|
| after the session's own turn, ~500 new | 129-131 ms | 129 ms |
| after a title request | 9.2-9.3 s | 142-143 ms |
| after the other session | 9.2-9.3 s | 152-153 ms |
| the same, ~90 new tokens (one run) | | 84-95 ms |

The first switch back after a new session: 252-254 ms (192 ms with ~90 new), at or above the 190-249 ms of item 1 alone and
still over its 150 ms target. With ~500 new tokens the median after the other session is just over 150 ms.

**Session replay** (`scripts/agent_replay.sh`, ABBA, 60K target, decode tok/s; same output counts in every turn):

| | vpwrskrz | combined | |
|---|--:|--:|--:|
| agent, T 1 | 216.7 / 220.8 | 244.3 / 246.8 | +12.3% |
| agent, greedy | 262.3 / 264.6 | 287.4 / 291.5 | +9.9% |
| chat, T 1 | 239.8 / 237.2 | 259.7 / 261.1 | +9.2% |

Wall time -7%, -4%, -8%. The first turn of a new conversation on a server that holds another one takes 0.12-0.15 s longer: the
old one is parked, pinning its memory for the first time. Other turns' first token is unchanged.
