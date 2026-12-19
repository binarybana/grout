# Qwen4-35B-A3B: startup time and VRAM phases (proposal)

> **User decisions 2026-12-05:** T.5 on-disk pre-converted weight cache — **declined** (keep load-time conversion). T.6 VRAM-holder process — **declined**. Disk slot (PCIe 3.0 x4 link, ~3.4 GB/s) — noted only; plan around 3.4 GB/s. Approved to proceed: T.1-T.4, M.1-M.4 per the sequencing below.


Status 2026-12-05: proposal, not yet approved. Adds two tracks to `PLAN_QWEN4_NEXT.md`: **T** (startup) and **M** (VRAM).
They don't repeat §K: KV formats (§K.1/K.3), embed → host (§K.2) and the fit check (§K.5) stay there and are referenced
below. Numbers come from a survey on 2026-12-05: build of 22:34 (`target/release`, copied to `~/.cache/grout-q4/survey/`),
RTX 5090 with ~5.4-5.9 GiB used by the desktop, i9-12900K. The driver `~/.cache/grout-q4/survey/survey.py` timestamps
stderr lines, polls `/v1/models`, and samples nvidia-smi (total and per process) at 10 Hz. Raw JSON is next to it.
"Cold" means `posix_fadvise(DONTNEED)` on all 11 safetensors first (no sudo needed). Unmarked numbers are measured;
"≈" marks estimates.

## 1. Startup: measured

grout-server, `--max-seq-len 32768`, chunk 2048, JIT disk cache warm, default prewarm manifest (one per crate root):

| phase (s from exec) | warm | cold page cache | pruned manifest | first-ever (empty JIT cache) |
|---|---:|---:|---:|---:|
| config + 2 tokenizer loads (server, chat data tokenizer) | 0.0-0.5 | 0.5 | 0.5 | 0.5 |
| engine: 3rd tokenizer load, prewarm `Context::new`, ctx, stream | 0.5-1.0 | 1.0 | 1.0 | 0.8 |
| loader plan (headers, ~1000 allocs, small host-converted tensors) | 0.37-0.45 | **1.11** | 0.39 | 0.24 |
| stream 22.07 GiB (591 jobs; 4 readers) | 5.3 (4.4 GB/s) | **7.0 (3.4 GB/s)** | 5.5 | 5.8 |
| weights done / fit check / buffers | 6.6 / 6.7 | 9.1 / 9.3 | 6.9 / 6.95 | 6.8 / 6.9 |
| waiting for the JIT prewarm (173 kernels, 7.6-9.6 s on 8 threads) | **1.3-2.5** | 0.9 | 0 (60 kernels, 2.4 s) | – |
| warmup: greedy 0.17-0.21, sampled 0.04, prefill ladder ~0.5 (all JIT hits) | 0.7 | 0.7 | 0.7 | **27.6** (60 JIT: 6.9 s frontend + 18.6 s tileiras, serial) |
| **listening** | **8.8-9.4** | **10.9** | **7.7** | **34.8** |

- At 131K context the server listens at 10.1 s, about the same as 32K. The first reply ("hi", 24 tokens, greedy) takes
  0.08 s, plus 1.0 s of driver sleep in these runs.
- `grout --prompt hi -n 16` exits at 9.1 s. The load starts at 0.55 s, weights take 6.4 s, and 1.8 s pass from "loaded" to
  the output. Most of that is the first generation blocking on in-flight prewarm compiles.
- **The disk is the floor.** The Linux NVMe (990 EVO Plus) links at **8 GT/s x4 (PCIe 3.0)** even under load: `dd`
  O_DIRECT gives 3.4 GB/s. The "3.5 GB/s cap" in memory is this link. The Gen4 980 PRO (16 GT/s) holds Windows/NTFS.
  The weight files are mostly btrfs zstd extents: the dense bf16 ranges (~1.2 GB per file) are compressed, so O_DIRECT
  falls back to buffered reads there. That is why ~8 GB stays resident between runs and a "warm" stream reaches 4.4 GB/s.
- **The prewarm is mostly someone else's kernels.** The per-tree manifest holds every kernel any binary of this tree
  launched. Of the 173, 124 are Inkling, DSpark or vision kernels that Qwen4 never launches. They cost 46.3 s of
  frontend CPU, 300-500 ms per kernel for the big modules (`inkling_kernels` 29.5 s, `dspark` 7.2 s). The JIT disk cache
  skips tileiras, but the cuTile frontend still runs once per specialization, because the L2 key is a hash of the
  bytecode. Pointing the manifest at a Qwen4-only file (60 kernels) brought listening from 8.8-9.4 s to 7.7 s.

## 2. Startup targets

| case | today | target | dominant floor |
|---|---:|---:|---|
| warm (JIT cache + manifest, page cache as is) | 8.8-9.4 s | **≤ 6.5 s** | stream 5.3-5.8 s |
| cold page cache | 10.9 s | **≤ 7.0 s** | 21.7 GB at 3.4 GB/s ≈ 6.2 s |
| first-ever start (empty JIT cache) | 34.8 s | **≤ 12 s** | parallel JIT hidden under the load |
| restart with weights kept in VRAM (T.6, opt-in) | – | **≤ 2.5 s** | ctx + buffers + prewarm |
| warm ≤ 5 s without T.6 | | needs the disk on a Gen4 slot (user hardware choice: cold ≈ 3.5-4 s) | |

## 3. Startup work items (track T)

| # | item | gain (≈) | size / risk |
|---|---|---|---|
| T.1 | **Per-model prewarm manifest.** Tag each entry with the engine that launched it (`qwen4`/`inkling`), or key the file by `model_type`. Prewarm only the current model's entries. Loader `load_*` kernels first, as today. | −1.3-2.5 s warm (measured 7.7 vs 8.8-9.4); 37 s less CPU during the load | S; Inkling keeps its behaviour |
| T.2 | **Startup order.** Spawn the engine thread first so ctx + plan start at ~0.05 s. Load the tokenizer once and share it with the chat encoder: today it is parsed 3 times (13 MB JSON), and the data tokenizer is rebuilt from bytes. | −0.6-0.9 s | S |
| T.3 | **Skip the prefill ladder** when greedy + sampled warmup compiled nothing and the manifest has the ladder's keys. Otherwise run it after `listening`, on the engine thread before the first job. | −0.5 s | S |
| T.4 | **Seeded manifest for first-ever starts.** A checked-in Qwen4 manifest (`src/qwen4/jit_seed.json`, entries keyed by module source hash, so edited modules fall back to on-demand). The prewarm pool compiles the 60 kernels during the load: 25.5 s CPU ÷ 8 threads. Regenerated by a script; a test flags missing or stale entries. | 34.8 → ≈ 9-12 s | S-M |
| T.5 | **Device-format weight cache** (`~/.cache/grout/qwen4/<key>.gw`, `chattr +m`, so no btrfs compression and O_DIRECT works). Exactly the device bytes, 2 MiB-aligned, in arena order (needs M.4), with a JSON tensor table. Load = 4-8 large O_DIRECT reads → pinned double buffers → H2D into one arena; no plan, no conversions, no 512 MiB upload scratch. Built by `grout-cache build` or in the background after a normal load (D2H + O_DIRECT write, 20.2 GiB once). Key: safetensors header hashes + sizes + HF commit (`.cache/huggingface` metadata) + `LAYOUT_VERSION`. A test pins a layer-0..3 + head byte hash, so a loader layout change without a version bump fails. | cold 10.9 → ≈ 7.0 s (plan 1.1 → 0, 23.7 → 21.7 GB, all O_DIRECT); warm ≈ same as today | M; costs 20 GB of disk; bit-identity gate |
| T.6 | **Opt-in VRAM weight holder** (`grout-hold --model …`). It allocates the weights arena with `cuMemCreate` (POSIX-FD shareable), loads it, and passes the FD over a unix socket. The server imports and maps it (`cuMemImportFromShareableHandle` + `cuMemMap`). The server never frees what it maps; `grout-hold --release` frees it. | restart ≈ 1.5-2.5 s | M; holds 20 GiB while idle, so it blocks other agents' GPU runs: **user decision** |
| T.7 | **cuTile frontend skip ("L0" cache).** Persist the L1 key → (L2 key, validator) map and fill `kernel_cache_slot` from the cubin store without the frontend. Needs a cuTile patch or upstream API, since `CompiledKernel` + `Validator` must be constructible. Only matters once T.6 or a faster disk puts the 2.4 s prewarm on the critical path; until then, 12-16 prewarm threads. | prewarm 2.4 → ≈ 0.3 s | M-L, upstream |
| T.8 | **Don't regress.** N.1 graph capture (G0/G1, later S draft/verify graphs) runs inside warmup: budget ≤ 0.3 s total, logged by `GROUT_WARMUP_LOG`. Engram `open` + fit check + buffer alloc measure 0.1 s: no work needed. KV is allocated at load and zeroed in ms; deferring it gains nothing. | – | gate only |

Not worth it: more readers or O_DIRECT tuning (the PCIe 3.0 link caps reads at 3.4 GB/s; 1/4/8 readers measured the
same), un-compressing the safetensors (T.5 replaces them), keeping weights in host RAM (31 GB host, engram page cache).

## 4. VRAM: measured (process memory from nvidia-smi, cross-checked with the engine's `cuMemGetInfo` lines)

| component | 32K | 131K | how measured |
|---|---:|---:|---|
| CUDA context (+ streams, prewarm threads) | 580 MiB | 580 | first per-process samples: 498-520 → 580 before weights |
| weights (experts 16.88, dense Q8_0 1.74, embed 0.95, lm_head 0.50, f16 0.10, f32 0.006 GiB) | 20,654 | 20,654 | loader byte count |
| pool slack after `cuMemPoolTrimTo` (~1000 piecewise weight allocs) | ~118 | ~118 | 21,352 after trim − weights − ctx |
| QSA K/V + pooled keys (10 layers, 21,120 B/token) | 660 | 2,640 | `QsaCache::bytes` |
| GDN state (30 × 4.2 MiB) + PLE state | 126 | 126 | |
| activations, t_max 2048: engine 157 · MoE 279 · GDN 209 · QSA 180 / 244 · PLE 152 · HC 99 · dense dequant 48 | 1,124 | 1,188 | `*Scratch::bytes` (sum matches the 1.87 / 3.86 GiB log line) |
| warmup growth (cuBLAS handle + workspace, lazy allocations) | ~130 | ~130 | idle − after-trim − buffers |
| cuTile modules | ~0 | ~0 | 60-kernel and 173-kernel prewarms both idle at 23,392-23,396 MiB |
| **process total, idle and after requests** | **23,392** | **25,444** | free after warmup 3.0-3.2 / 1.22 GiB |
| transient during load: + upload scratch 512 MiB + pool reservation | peak 22,310 | | 0.96 GiB above the post-trim level |

The fit check (reserve 768 MiB) left 1.22 GiB unused at 131K, and post-buffer growth was 130 MiB. The reserve is ~5x what
these runs needed, but requests here were short.

## 5. VRAM targets (no precision changes; §K adds the format gains on top)

At 131K, chunk 2048: our process 24.85 → **≤ 23.6 GiB** (−1.2 GiB). That is +60K tokens of f16 KV, +118K int8, or
+210K NVFP4. Every MiB converts at the §K.1 rate:

| freed | f16 KV (21,120 B/tok) | int8 + fp8 pooled (10,900) | NVFP4 + fp8 (6,080) | with MTP (23,232 / 11,990 / 6,688) |
|---|---:|---:|---:|---:|
| 1 GiB | 50.8K tokens | 98.5K | 176.6K | 46.2K / 89.6K / 160.5K |

## 6. VRAM work items (track M)

| # | item | gain (≈) at 131K, chunk 2048 | notes |
|---|---|---:|---|
| M.1 | **Memory log + report**: Qwen4 `GROUT_MEMLOG=1` (cuMemGetInfo after load stages, warmup, and every request) and one load line by category: ctx, weights, slack, KV, arena, cuBLAS. | – | first; also K.5's input |
| M.2 | **Measured reserve.** Log growth over a 120K prefill + 4K decode, a sampled request and a full-logits run. Set `RESERVE_MB` to max growth + 128 MiB (Inkling went 1.5 GiB → 768 the same way). | +0.4-0.5 GiB | with M.1 |
| M.3 | **One activation arena.** Block scratch is live only inside its block (HC mixer, GDN, QSA, MoE, PLE run one after another), so all of it can share one region sized for the largest block, which is MoE. Engine buffers (x pair, m, y, inj, ids, emb, logits) and state stay separate. Fold the dense dequant scratch into each block's region (only that block's largest weight). Fixed offsets, so graph-safe (N.1). Debug mode `GROUT_QWEN4_ARENA_POISON=1` NaN-fills the arena between blocks to catch cross-block reads. | 1,188 → 444 MiB: **−744 MiB** (−680 at 32K; at chunk 1024: 746 → 301; at 512: 460 → 211) | `Scratch::new` takes an arena slice; module owners (A/B/C/D) review |
| M.4 | **Weights arena**: one allocation sized by the loader plan, sub-allocated 256 B-aligned. Removes the pool slack and is the base for T.5/T.6 (one contiguous image, one exportable handle). Allocate the upload scratch *after* the arena and free it before the fit check (already trimmed). | −~120 MiB steady | changes no bytes; load test compares tensor hashes |
| M.5 | **cuBLAS discipline**: only the main stream calls cuBLAS (N.5 side branches use cuTile/SIMT; Inkling leaked ~64 MiB per handle on stream switches). `cublasSetWorkspace` gets an arena slice. N.1.4 already removes cuBLAS from decode. | −30-60 MiB; prevents growth | ride along with N.1/N.5 |
| M.6 | **Context limits**: read `cuCtxGetLimit(STACK_SIZE / MALLOC_HEAP_SIZE / PRINTF_FIFO)` and check whether any cuda-oxide kernel raises the stack (local memory is reserved per resident thread). Set the minimum that passes the tests. | 0-200 MiB (unknown) | S, measure first |
| M.7 | **QSA score buffer**: the 128 MiB `SCORE_BUDGET` goes away with the streaming score + top-k (§P.4 / N.6). | −128 MiB | owned by B under P.4; counted here |
| M.8 | **Per-phase t_max**: give §K.5's step-down (2048 → 1024 → 512) exact arena sizes from M.3. Decode/verify-only scratch (≤ 16 rows) is ~136 MiB, the floor set by MoE's 256 expert tiles; MTP and verify reuse the arena (they run after the trunk). | feeds K.5 | no own work beyond `bytes()` accuracy |
| M.9 | **Optional features only when enabled**: MTP experts + KV (§S.1, ~0.75 GiB at k=3) and vision (§F.1, 0.45-0.85 GiB) are counted by the fit check and loaded only when on. Embed → host (−0.95 GiB) stays §K.2. | – | cross-reference |

Total without §K: M.2 + M.3 + M.4 + M.5 + M.7 ≈ **1.4-1.5 GiB** (+70-75K f16 tokens). Adding §K.2 embed → host gives ≈ 2.4 GiB.

## 7. Sequencing, owners, gates

**Ride along with Phase N now** (one small agent `SV`, workspace `../grout-q4-sv`, changes `qwen4 P4 sv: …`; no
numerics, no kernel changes):
T.1 (`jit_prewarm.rs`, shared with Inkling); T.2 + T.3 (`server/qwen_{http,worker}.rs`; the `Qwen4Engine::load` part is
a small patch the lead applies, since `engine.rs` is the lead's in Phase N); M.1 + M.2; M.6 measurement. This ships
listening at ≈ 6.5 s warm and gives K.5 measured inputs.

**Slot after N.1 lands, before S starts** (owner: lead or SV): M.3 arena + M.4 weights arena. Both need the graph
buffer layout from N.1 to be fixed. They must land before S adds draft/verify/MTP scratch, which should start out in the
arena. Module owners (A/B/C/D, K for N.3's fused kernels) review their `Scratch` changes.

**Phase T, in parallel with S** (agent `T`, files `weights.rs`, `inkling/upload.rs` (Inkling's API kept), new
`src/qwen4/wcache.rs`, `src/bin/grout-cache.rs`, later `grout-hold.rs`): T.4 → T.5 → (user decision) T.6 → T.7 if T.6
lands. Disk use (20 GB cache) and T.6 need a **user checkpoint**: approve T.5 cache location/size; approve T.6, which
pins 20 GiB of VRAM while idle and so conflicts with other agents' GPU runs. Also tell the user about the Gen4 slot (§1).

**Phase V:** M.9 vision accounting with F.1; M.5 handle audit after vision's second stream.

Gates:
- **Bit-identity:** every T/M item changes no math. Greedy text and logits stay bit-identical over 256 decode steps
  and a 4K prefill at chunk 2048 and 512 (KL (iii) of PLAN_NEXT §1.3). T.5: hash every device tensor after a
  cache load and compare with a fresh conversion (`qwen4_load cache_matches_fresh`, plus the golden layer hash).
  M.3: the poison run passes, and `qwen4_engine g2_halves_layers_0_4` is unchanged.
- **Startup timing:** ABBA with ≥ 3 pairs. Use one binary with env switches (`GROUT_QWEN4_WCACHE=0/1`, manifest path),
  never two alternating binaries (that flips the JIT manifest). Cold runs via `posix_fadvise(DONTNEED)` on the
  checkpoint and cache files. Report exec → listening and exec → first token, with the per-phase table above.
- **VRAM:** cuMemGetInfo deltas from M.1 (nvidia-smi lags ~200 ms, use it only for peaks). The fit-check estimate
  must be within ±64 MiB of measured. Rerun the 131K server session: free after warmup goes up by the claimed amount.
  `--max-seq-len` cutoffs are re-measured at chunk 2048/512.

## 8. Risks

| risk | mitigation |
|---|---|
| Stale device cache → silent wrong weights | Key = header hashes + commit + `LAYOUT_VERSION`; golden layer hash test; `--no-weight-cache`; log the cache key |
| Arena aliasing bug (a block reads another block's stale scratch, or graph branches overlap) | Poison mode; branches stay within a block; bit-identity over prefill + decode |
| T.1 drops a kernel a Qwen4 run needs (e.g. shared Inkling `gemv_q8`) | Tags come from the launching engine, not the module; untagged legacy entries are kept for one release |
| Seed manifest drifts from the source | Entries keyed by source hash; a test lists missing or stale ones; regeneration script |
| T.6 holder starves other GPU users or leaks 20 GiB | Opt-in, `--release`, idle timeout; never the default; `gpu-run` docs |
| Smaller reserve OOMs a long request | Measured growth + 128 MiB; M.1 logs every request; K.5 step-down keeps working |
| Desktop VRAM drift (5.4-5.9 GiB seen during the survey) | Fit check measures free memory at load (K.5); targets quoted as process memory, not card free |
