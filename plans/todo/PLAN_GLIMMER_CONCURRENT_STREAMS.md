# Muse Glimmer 1.5: 2-4 concurrent streams

Status: proposal, 2026-12-21. No engine code written. Step 1a (acceptance with fewer verify rows) is done; **start at step 1b**.

**Measured** numbers come from `src/glimmer/TODO.md`, `src/glimmer/TRELLIS.md` §5e and
[PLAN_GLIMMER_AGENTIC_CODING.md](PLAN_GLIMMER_AGENTIC_CODING.md) (RTX 5090, R7_hm trellis MLPs, NVFP4 KV). **Est.** is arithmetic, not tested.

## Goal

Serve 2-4 requests at once with continuous batching, paged KV shared between them, and offload to host memory. Speculative decoding stays on:
without it, two streams together (about 200 tok/s) are slower than one drafted stream today (about 265).

Not a goal: more than 16 rows per step. That needs a new W4A16 kernel family and only pays well beyond 4 streams.

## Why it is feasible

- Step blocks run 1-16 rows, and a row's bits do not depend on the other rows of its block (`Engine::rows_independent`). The rows are one sequence's
  drafts today, but the projections, the glue and the lm_head do not care whose they are.
- Rows are cheap (measured, ms per block):

| depth | 1 row | 8 rows | 16 rows |
|---|--:|--:|--:|
| 1K | 9.50 | 9.95 | 11.22 |
| 64K | 9.90 | 11.27 | 13.43 |
| 128K | 10.29 | 12.43 | 15.32 |

## Expected throughput

Total / per stream, tok/s, sampled, no prefill running. All est. except the first row.

| streams | no drafting, 1K | drafting one at a time, 1K | batched drafting, 1K | drafting one at a time, 64K | batched drafting, 64K |
|---|--:|--:|--:|--:|--:|
| 1 (measured) | 105 | 265 | | 200-280 | |
| 2 | 205 / 103 | 405 / 200 | 460 / 230 | 355 / 180 | 400 / 200 |
| 3 | 305 / 102 | 470 / 155 | 610 / 200 | 420 / 140 | 530 / 175 |
| 4 | 405 / 101 | 495 / 125 | 720 / 180 | 445 / 110 | 620 / 155 |

Model: `streams * tokens_per_round / (draft + verify + 0.2 ms sampling)`.
- Verify: the table above, all 16 rows used (15 at 3 streams). Draft: 2.2 ms per stream one at a time, 2.5 ms for a batch (est.).
- Tokens per round: 3.2 with 8 rows, 2.8 with 5, 2.5 with 4. Step 1a supports these: see the scaling there.
- Batched drafting assumes that short draft blocks accept as well as the first rows of a full one. **Unknown, and there is a warning**: `DflashDrafter::draft`
  always drafts 16 rows because "a shorter one drafts worse". Step 1b measures how much.
- Not included: different caches do not share L2. For 4 streams at 64K at most about 0.6 ms more per step (est., 1 GB more reads).

## Step 1: acceptance tests (before building anything)

### 1a. Fewer verify rows: DONE, 2026-12-21, no GPU needed
A verify block of `k` rows keeps `min(n, k - 1) + 1` tokens, `n` being the drafts accepted from a full block. So the dumps of `dflash_fixed_texts`
(`~/.cache/grout-glimmer/trellis/fixed/eval_l16_r7.jsonl`, field `n`; the older unweighted R7 file) already hold the answer. Mean tokens per round, sampled, 4,077 contexts:

| rows | 2 | 3 | 4 | 5 | 6 | 8 | 16 |
|---|--:|--:|--:|--:|--:|--:|--:|
| code | 1.79 | 2.43 | 2.93 | 3.36 | 3.73 | 4.35 | 5.61 |
| long code | 1.79 | 2.42 | 2.92 | 3.33 | 3.68 | 4.21 | 5.20 |
| reasoning | 1.85 | 2.56 | 3.17 | 3.68 | 4.12 | 4.82 | 6.43 |
| tools | 1.87 | 2.66 | 3.40 | 4.08 | 4.72 | 5.90 | 9.95 |
| chat | 1.66 | 2.07 | 2.32 | 2.48 | 2.59 | 2.73 | 2.84 |
| prose | 1.56 | 1.86 | 2.03 | 2.14 | 2.19 | 2.23 | 2.32 |

- Harmonic mean over the six sets: 2.7 at 4 rows, 3.0 at 5, 3.6 at 8, 4.25 at 16.
- **These are optimistic.** Contexts lie every 8 tokens, while real rounds start more often where drafting is hard. At 16 rows they predict about 310 tok/s for one
  stream against 265 measured, a factor of 0.85. Applied to the means: 2.3 / 2.6 / 3.1. The model above uses values between the two.
- **Result: 4 rows per stream are enough to keep drafting on.** Chat and prose lose little from short blocks, but gain little from drafting at all; code and tools lose
  the most and still gain most. So rows should go where acceptance is expected, not evenly.

### 1b. Shorter draft blocks: TO DO, small change plus one GPU run
Question: does a drafter block of 4, 5 or 8 rows accept as well as the first 4, 5 or 8 rows of a 16-row block?

1. `Drafter::launch_draft` already takes `rows` in `2..=16`. Add a block-rows setting to `DflashDrafter` (default 16) and an env variable in
   `dflash_fixed_texts` (`tests/glimmer_spec_model.rs`), e.g. `GLIMMER_DRAFT_ROWS=4`. A block of `r` rows proposes `r - 1` tokens.
2. Run the same 192 texts with 16, 8, 5 and 4 rows, R7_hm, `GLIMMER_ARITH=w4a4x2`:
   `GLIMMER_FIXED_TEXTS` = the four `text_*.jsonl`, `GLIMMER_FIXED_OUT` = one file per size. The run script next to the dumps is the template
   (it names an old workspace and old file names). Use `scripts/gpu-run -M 18`; its exit code hides test failures, so grep `test result`.
3. Compare per context, with the 16-row block cut to the same length: `mean(min(n_r, r - 1) + 1) / mean(min(n_16, r - 1) + 1)`, per set, 95% bootstrap over prompts
   (`an.py` next to the dumps does this for formats).

**Decision, fixed before measuring**, on the harmonic mean over sets, sampled:

| ratio | means |
|---|---|
| 4 rows >= 0.83 | build the batched drafter (step 5): at least +15% at 4 streams in the model |
| 4 rows 0.72-0.83 | gain too small for its kernels: keep drafting one at a time |
| 4 rows < 0.72 | batching short blocks loses outright |
| 8 rows >= 0.98 | also use it at 2 streams (at least +10%) |

If short blocks fail, the alternative is full 16-row blocks for several streams in one launch, i.e. drafter projections of 32-64 rows. Estimate that before dropping batched drafting.

### 1c. Agent text at depth: TO DO, can share the run of 1b
The texts above are short. Repeat 1a and 1b behind a 64K prefix (`model(8192, ..)` in the test must grow), split into thinking, text and tool arguments: 69% of the
recorded agent output was thinking. The trellis comparison plan wants the same long-prefix mode. Recorded sessions stay outside the repository.

## Step 2: paged KV and a row table, still one sequence

### Layout
- One pool of refcounted **pages of 256 tokens**, separate for local (f16) and global (NVFP4) layers. A page index is valid for all layers of its kind; each layer has its
  own pool tensor, because element offsets in the tile kernels are `i32`.
- Local layers become pages too, not rings. Pages behind the window are freed. Then a snapshot is a set of page references instead of a 78 MiB copy, and
  a prefill chunk needs no oversized ring per sequence, only transient pages.

| per sequence | size |
|---|--:|
| local window, 9 pages | 88 MiB |
| global KV | 3,744 B/token: 117 MiB at 32K, 234 at 64K, 468 at 128K |
| drafter context, 2,112 rows (its ring is 201 MiB at chunk 8192 today) | 41 MiB |

After the default setup's other buffers about 7 GiB are left for the pool (est.): four 128K sequences take 2.4 GiB, the rest keeps idle sessions on the device.

- **Row table** on the device, one entry per block row: position, committed length of its sequence, page-table address, sampling slot. Step graphs stay keyed by (rows, taps),
  since everything per sequence is read from memory.

### Kernels

| kernel | change |
|---|---|
| `glm_attn_split_{f16,nvfp4}` | position and committed length (`early`) per row; cache address through the page table, one lookup per 64-key tile |
| `glm_attn_merge` | `splits_at` per row |
| `gl_prep`, step blocks | RoPE position and write address per row; probably a new cuda-oxide kernel modelled on `dfl_qkv_k` |
| `gl_prep`, prefill | cache writes through pages |
| `gl_expand`, `gl_kv_fp8` | cache reads through pages |
| new: local gather | window into contiguous scratch before prefill attention, laid out as the ring `gl_attend` expects |

Unchanged: all projections, glue, lm_head, prefill GEMMs, `gl_attend`, `gl_attend_fp8`. f16 global KV reads the cache directly in `gl_attend`: gather it too, or refuse
f16 KV with several streams at first.

### Host
`kv.rs`: page pool, a state per sequence (today `KvState` has one length and one open block), commit = a length change, rollback frees staged pages. Keep the invariants' tests.

### Gates
- Step blocks bit-identical to the ring build: logits, K/V, 1-16 rows, every rejection position, positions around page and window edges (`blocks_match_serial_decoding`).
- Prefill bit-identical at the same chunking. Resume, truncate and restore tests of `tests/glimmer_backend.rs` pass.
- One stream not slower (ABBA against the untouched build): decode, DFlash, prefill at 1K, 64K, 128K. Limit 1%.

## Step 3: several sequences per step, scheduler, no drafting

- **Engine**: `forward_block(ids)` becomes a list of (sequence, token) rows; commit and rollback per sequence.
- **Sampler**: `glm_cands`, `glm_merge`, `glm_pick` take parameters, seed and position per row. Requests that need the host sampler (top-k above 64, top-p or min-p without
  top-k) slow everyone: read back only their rows.
- **Loop**: `spec::run` blocks until the reply ends. Turn it into a state per sequence (history, limits, policy, stats) that a round advances.
- **Scheduler** (`glimmer_worker.rs`): rounds of admit, one prefill chunk, one step, emit. Cancellation per round, an error ends one stream and not all, preemption when the pool is
  full. `GlimmerBackend` changes with it; the scripted engine keeps the tests off the GPU.
- **Prefill**: one prompt at a time at first. Never in the same block as decode: its arithmetic differs. A chunk stalls all streams (measured at depth 0; 512 rows at 64K take about 100 ms):

| chunk | 128 | 256 | 512 | 2048 |
|---|--:|--:|--:|--:|
| ms | 29 | 50 | 76 | 250 |

  Start with 512 while others decode and 8192 when idle. A typical follow-up turn (median 557 new tokens) then costs the others about 0.1 s; a new 67K prompt needs about 130 chunks, so let
  several decode rounds run between chunks and make the ratio a setting.
- **Images**: decoding files (up to 4-6 s) moves off the engine thread; encoding (up to 0.5 s) still stalls everyone.
- **Memory plan**: a pool instead of one context; `--max-seq-len` becomes a limit per request.

Gates: every stream's text equals its solo run with the same chunk boundaries, greedy and sampled, for random arrivals and cancellations; 4 streams reach 95% of the model's plain rate; no page leaks in a soak run.

**Determinism**: with NVFP4 KV, results depend on where prefill chunks end. `--deterministic` needs chunk boundaries that do not depend on load.

## Step 4: drafting for several streams

1. A drafter context per stream. The ring address is baked into the drafter's graphs: pass the slot through its step words. `TapRows::row0` already picks a stream's rows out of a shared block.
2. Draft one stream after the other, verify all in one block of at most 16 rows.
3. **Joint policy**: hand out rows one by one to the stream with the highest calibrated chance `P_j` that its next draft counts, and stop when that no longer pays for the row.
   Decide per stream whether its 2.2 ms draft pays at all; prose at 4 streams may not. Measured costs per total row count replace `Costs::verify`.

Gates: text equals plain decoding (`dflash_text_is_plain_text` with 2-4 streams mixed); not slower than step 3 on any mix of sets; compare with the table above.

## Step 5: batched drafter (only if step 1b says so)

Several short blocks in one 16-row launch. The projections (`simt_gemv`, `dfl_f16_proj_k`), `dfl_norm_k` and the first top-k pass work as they are. To change:
- `dfl_embed_k`: an anchor per block.
- `dfl_prepare_k`, `dfl_finish_k`: the convolution must not reach into the previous block.
- `dfl_qkv_k`, `dfl_attn_k`: ring, position and visible block per stream.
- `dfl_taps_k`: context rows of several streams in one append.
- `dfl_select_k`: one walk per block.

Gates: a block's drafts bit-identical to the same block alone; 4 streams at least 15% faster than step 4.

## Step 6: prefix sharing and host offload

- **Prefix index** over page chains. A resume needs the local window at that point, so only positions whose window pages were kept qualify: ends of prompts, replies and the
  system prefix, as the snapshots do now. Share whole pages; the partial last one is copied.
- **Offload**: `snapshot(Place::Host, Scope::Full)` copies the right data but blocks and allocates each time. Needed: a pinned pool allocated once, a copy stream, copying only new pages, LRU.
  Budget about 8 GiB of the machine's 31. Restoring 32K tokens: about 4 ms at 50 GB/s (est.), against seconds of prefill.

## Relation to the agentic coding plan

- **Its item 1 (keep several sessions cached) overlaps with steps 2 and 6.** Pages keep about 20 idle 67K sessions on the device (est.), which fixes its 8.4 s case without any host copy.
  If this plan is going ahead soon, build the paged KV and skip item 1's ring copies and parking. If not, build item 1 now: its session table and resume choice carry over, the copies do not.
- **Its item 2 (alternative drafts in unused rows) competes for the same rows.** With 3-4 streams there are none to spare. Both change the split kernels' addressing, so design the row table with a
  staging-row field from the start.
- **Its item 4 (cheaper verify attention at depth) gains value here**, since all 16 rows are in use.

## Open questions

- How often do 2-4 requests really overlap? The recorded sessions have timestamps; if overlap is rare, item 1 of the agentic plan is most of the benefit.
- Page size: 256 tokens is a guess (128: 83 MiB per window, 512: 98 MiB). Measure the lookup cost in step 2.
- Does software paging cost the split kernels anything at 1 row, where they are bound by memory bandwidth?

## Picking this up

1. Do step 1b and 1c, and check overlap in the recorded sessions.
2. Decide between this plan and item 1 of the agentic plan.
3. Steps 2 to 4 in order; each leaves a working server. Step 5 depends on 1b; step 6 can come any time after step 3.
