# Qwen4-35B-A3B: next phases (performance, speculation, context, features)

**Phases N, S, P and V are done (2026-12-06/07)**; results and leftovers (video among them) are in `src/qwen4/TODO.md`.

Status 2026-12-05: approved by the user 2026-12-05 (CHECKPOINT A; §1.1 settled on outcome (a)). Follows `PLAN_QWEN4.md` Phases 0-3 (functional milestone: change
`lupvlxpn` + server G + numerics, merged in `tlktosll`). Replaces `PLAN_QWEN4.md` §3 "Later phases" (P4-P9). Inputs: `src/qwen4/TODO.md` Findings,
`src/qwen4/RESEARCH.md` §5.8/§5.9/§9/§10/§12, Inkling history (`src/inkling/TODO.md`, memory notes). **Every speed and memory
number below is an estimate** until the Phase N measurement step replaces it, except the measured milestone numbers
in §0 (CLI + server, 2026-12-05).

## 0. Baselines to beat and what transfers

| system | decode | notes |
|---|---|---|
| grout today (eager, no graphs) | 100-166 t/s CLI; server 75-140 t/s at ≤ 2K context, 86-115 t/s at 18-49K | measured; prefill 5.9-8.0K t/s on 1.5-8K-token suffixes (server, G6 pi sessions); `--max-seq-len 131072` fits (3.86 GiB of buffers, 1.18 GiB free after warmup with the desktop's ~5.4 GiB). ~1,050 launches/token (80 halves × 6 HC launches + GDN 5 + QSA ~8 + MoE ~8 + PLE/head); confirm with nsys |
| llama.cpp UD-Q4_K_XL, 5090 (Unsloth) | 174.9 code / 168.6 prose | MTP n-max 1: 224.0 / 205.3; n-max 3: 221.2 / 174.9 |
| SGLang cookbook (NVFP4, NEXTN 3/4) | – | 16K total tokens, ~28.8 GiB VRAM, ~25 GiB host RAM resident for the PLE |
| bandwidth floor (§N.0) | ~1.8-2.1 ms/token | 3.2 GB/token at 1.79 TB/s nominal / 1.5 TB/s practical ⇒ 480-560 t/s ceiling |

SGLang recipe flags:
- **Transfer:** `--qsa-indexer-dtype fp8_e4m3` (fp8 pooled indexer keys; memory + long-context decode, §K); NEXTN ≤ 3
  steps / 4 draft tokens / topk 1 (our max depth 3 with an adaptive policy, §S); flashinfer linear-attention prefill
  (our chunked-WY GDN, §P); `--mamba-ssm-dtype bfloat16` (test only, KL-gated, §K.4).
- **Already better:** engram mmap'd (page cache, evictable) instead of 25 GiB resident.
- **Do better:** `--disable-radix-cache` → prefix snapshots for agent sessions (§F.2); `--max-total-tokens 16384` →
  256K-1M (§K); `--chunked-prefill-size 512` → fit check picks 2048/1024/512 (§K.5).
- **Doesn't apply:** `--max-running-requests 4`, `--cuda-graph-max-bs-decode 4` (single sequence, §F.3).

## 1. Dependencies and global rules

1. **Numerics decision: settled on (a) (user, CHECKPOINT A, 2026-12-05).**
   - **(a) chosen:** the 7.9e-3 chunk-size floor is intrinsic (MoE routing near-ties, `src/qwen4/NUMERICS.md`): keep f16 `m`;
     KL gates re-based (`PLAN_QWEN4.md` §3 G3'/G4a'/G4b', §1.3 here).
   - (b) rejected: higher-precision block inputs (bf16 or f32 `m`) would not lower KL vs the reference (bf16 is worse,
     9.2e-3; a router fed f32 `m` gains nothing).
   - `Act`-generic kernels (`type Act`, f16) are no longer required; harmless if a kernel already has them. N.3 is
     unblocked.
   - The one precision change still planned is the grouped MoE prefill's activations (§P.2).
2. **Measurement.** New `benchmarks/src/bin/qwen4_bench.rs` (clone of `inkling_bench`: `-p/-n/-d`, `--spec`,
   `--forced <reply>`, `--temp`, `--sweep`). Every optimization gets a `GROUT_QWEN4_<X>=0` switch for ABBA in one
   build. nsys step span (per-kernel profiling with `GROUT_QWEN4_PDL=0`), Inkling `seg.py`/`kgrid.py`. Perf claims need
   ≥ 3 interleaved pairs vs the untouched baseline. Report tg128 at d0/4K/32K/128K and pp at 2K/16K/64K.
3. **KL gates (every perf change; re-baseline on merge).**
   - (0) Forced-routing correctness gates (`PLAN_QWEN4.md` G3'/G4a', `qwen4_numerics --force-a ref`) for any kernel or
     numerics change; they see regressions far below the free-running floor.
   - (i) KL(emulated ref ‖ new) on 4K wikitext + 4K code + 16K refs, `--mode prefill|decode|verify`: ≤ baseline ×
     1.10, or ≤ baseline + 0.25 × floor. Medians as well as means.
   - (ii) KL(baseline grout ‖ new) ≤ the chunk-size control (c2048 vs c512) at the same length.
   - (iii) Exact paths stay bit-identical: graph vs eager, PDL on/off, rewrites that don't reorder math.
   - Precision changes (KV formats, GDN state dtype, MoE activations, lm_head format) are explicit user decisions
     backed by (i)/(ii).

## N. Phase N: fast decode (plain). Target ≥ 260 t/s tg128 d0 (stretch 300), ≥ 230 @ 32K

### N.0 Bytes and launches per token
- Bytes (Q8_0 = 1.0625 B/param): GDN proj 1.08 GB, lm_head 0.54, active experts 0.57, HC 0.36, QSA 0.29, shared 0.13,
  f16 router/indexer/PLE 0.11, GDN state r+w 0.13 ⇒ **≈ 3.2 GB**. Dense weights dominate (opposite of Inkling).
- Launch target ≈ 480/token: HC 2 per half, GDN 3, QSA ~6, MoE 3-4, PLE 3, head + sampling 5. Inkling did 990 kernels
  in 4.3 ms ⇒ ~480 fused kernels + bandwidth time ≈ 3.3-3.8 ms.

### N.1 Step infrastructure (lead, `engine.rs`; first). Expected 1.3-1.6x over eager
1. **`StepParams` device buffer** (`pos0`, `t`, `count`, GDN/PLE/QSA slot indices, accepted count). Kernels read it
   instead of f32 scalars so graphs don't bake positions; G1 advances it on device. QSA always runs the sparse chain;
   score/top-k early-outs to "select all" when ≤ 512 groups (one graph across the 2051-token boundary; identical
   result).
2. **Device sampling at the end of G1:** argmax, or Gumbel-max over top-k 20 / top-p 0.95 / min-p with temperature;
   presence penalty from a device bitset (31 KB). From Inkling `logits_select`/`select_reduce` + per-block top-20 +
   single-CTA top-p. Noise keyed hash(seed, position, token) so rejection sampling (§S) comes free. Qwen defaults
   (top-k 20, top-p 0.95) must stay on device.
3. **CUDA graphs G0/G1** (RawGraph, driver API). G0 = embed (token from device buffer) + layer 0. G1 = PLE + layers
   1-39 + final mixer + lm_head + sampling; token written to the device buffer and to pinned mapped host memory. Host
   loop: enqueue G0(n+1) after G1(n) → wait on G1(n) event (spin on mapped flag) → hash token, gather 16 rows into a
   double-buffered emb slot, H2D → launch G1(n+1). G0 (~80-90 µs) hides a warm gather (1-3 µs) and the launch; a cold
   miss (p50 ~100 µs, p99 0.5-0.7 ms) is partly exposed. Measure decode page-cache miss rate; if p99 matters, prefetch
   candidate rows (MTP drafts), last resort a GPU row cache.
4. **cuBLAS out of decode:** `linear_f16` at T=1 (router, indexer, PLE key/value) → f16 GEMV kernels.
5. **Gate:** graph logits == eager bit-for-bit over 256 steps; tg ≥ 1.3x eager; KL (iii).

### N.2 PDL everywhere (+5-8%; Inkling +7%)
Every kernel `gdc_wait` + `launch_dependents`, `set_token` on activations, `Some(tok)` on pointer gathers. Load
non-dependent data before the wait: GEMV weight batches, expert ids two launches back, and **the GDN state slice**
(previous step's; scan prefetches 2 MiB/layer under its predecessor — new for Qwen4, ~4% of bytes).

### N.3 Fusion as whole-row cuda-oxide kernels (+20-30% combined). Owner K
`oxide-kernels/src/qwen4_*.rs`, host `src/qwen4/simt.rs`. Inkling lesson: replacing one tile kernel with one SIMT
kernel gains nothing (~2 µs launch floor); whole-row kernels replacing chains do.
1. **HC mixer 6 → 2 launches per half (−320 launches/token; biggest item).**
   - Inject moves into the producer epilogue: `out_proj`, `o_proj`, MoE down write `X'[s,c] = X[s,c] + inj[s]·y[c]`.
   - `hc_down_k`: 4 split-K CTAs per row group (one per stream): sum of squares from X + partial dots of `down_inject`
     on raw X (γ applied in-kernel first; folding γ into Q8 weights is a precision change); last CTA (counter,
     fixed-order sum) applies r_s, silu(·/4) → `lo`, 2σ(·/4) → `inj`.
   - `hc_up_mix_k`: `W_up` rows permuted at load so a CTA owns {c, 2048+c, 4096+c, 6144+c}; epilogue
     `m[c] = ¼ Σ_s σ(g[s,c])·xn[s,c]` (Act). Final mixer = same two without inject. PLE: `ple_k` (dequant + norms +
     gate + conv) + key/value GEMV in one launch.
2. **GDN 5 → 3:** `proj+prep` (Q8 GEMV 12352 rows, CTAs own whole heads, epilogue conv + silu + l2norm + β/g);
   `scan+out` (state prefetched pre-wait; epilogue `w·rms(o)·σ(z)`); `out_proj+inject`.
3. **QSA ~8 → 6:** proj + indexer in one launch; prep (norm, RoPE, KV write, iq, pool); score + top-k; attend
   (split-K); merge; `o_proj+inject`.
4. **MoE ~8 → 3-4:** `router_k` (GEMV + last-CTA softmax top-8 + renorm + shared-gate row, widened to 256); up launch
   (routed `moe_up2_nvfp4` plain SwiGLU + shared Q8 gate/up as a 9th row group); `moe_down_k` (fixed-order sum of 8
   routed + σ(gate)·shared, deterministic, inject epilogue).
5. **Gate:** each kernel vs its tile chain (`tests/qwen4_simt.rs`); KL (i)+(ii); ABBA per kernel.

### N.4 SIMT GEMVs (+7-12%, Inkling)
Reuse `oxide-kernels/src/gemv.rs` (`gemv_q8_l*`, `moe_up2/down2_nvfp4_simt`). Q8_0 identical to Inkling; NVFP4 needs
the plain-SwiGLU flag and `g13` stride. Sweep LPR/NB with L2-defeating rotation; GDN projection (26 MB/layer) should
reach ≥ 1.6 TB/s.

### N.5 Graph branches and L2 expert guess (+5-10%)
Side streams: shared expert beside routed (vanishes if N.3.4 lands), indexer score/top-k beside q/k/v prep, PLE
key/value beside query norm. `router2_k` (this + next layer's router on the same input) prefetches guessed experts into
L2 (`cp.async.bulk.prefetch.L2`; Inkling +3%; 14 MB/layer of active experts fits the 96 MB L2).

### N.6 GDN and QSA decode at depth
- GDN: 30 × 4 MiB state traffic; with N.2 prefetch target ≤ 4 µs/layer; bf16 state halves it (§K.4, precision-gated).
- QSA at depth D: score reads D/4 pooled keys × 256 B/layer (f16) = 160 MB/token at 256K, 640 MB at 1M (more than
  lm_head); attend only ~4 MB/layer. fp8 pooled keys halve scoring; fused score + per-CTA candidate top-k (histogram
  threshold) + merge instead of materialized score rows. Target ≤ 15 µs/layer at 128K, tg ≥ 200 t/s at 256K.

### N gate and checkpoint
tg128 ≥ 260 d0 / ≥ 230 @ 32K (ABBA vs start-of-phase build); KL (i)-(iii); greedy text unchanged on 5 prompts modulo
near-ties. **USER CHECKPOINT N:** numbers vs llama.cpp, KV format decision (§K), whether to bake γ into weights.

> **Checkpoint N (user, 2026-12-06):** N closed (317 t/s d0, 289 @32K, see src/qwen4/TODO.md). KV default = NVFP4 K/V + fp8 indexer; lift the 256K auto cap after a 512K needle test. Phase S approved; GGUF baseline download approved.

## S. Phase S: speculative decoding (MTP/NEXTN). Target ≥ 1.35x plain on code/chat at T=0 (≥ 350 t/s), ≥ 1.2x prose T=1; never < 1.0x

### S.1 Model and memory
- One QSA + MoE layer with its own HC mixers + final mixer, `fc_embedding`/`fc_hidden`, `pre_fc_norm_*` (8192-wide
  RMS), own 256 experts; shares `embed_tokens` and lm_head (RESEARCH §5.8).
- MTP experts are **BF16 in RadixArk** (0.805B params, 1.61 GB): quantize to NVFP4 at load with a new
  `quantize_nvfp4` loader kernel (per-16 amax/6 → e4m3, per-expert global amax/(6·448)) → 0.45 GB, reusing every trunk
  MoE kernel. Fallback Q8_0 (0.86 GB) if acceptance drops > 2 points (Unsloth uses Q5_K). Non-expert MTP weights Q8_0
  (0.06 GB).
- KV: own QSA cache (+10%) + pooled keys, populated in prefill by running the MTP layer over (h_i, x_{i+1}) pairs
  (~+3% prefill; verify against SGLang `qwen4_exp_mtp.py`).
- GDN state slots: 30 × 2 MiB × (k+1) = 0.24 GiB f32 at k=3. Total with MTP ≈ 0.75 GiB + 608 B/token (NVFP4 KV).
- Reference (F): port SGLang's MTP forward to fp32 in `scripts/qwen4_reference.py`, dump 3-step draft logits on 1.5K
  prompts. Gate: grout draft top-1 == ref on ≥ 99% of steps; draft-logit KL reported.

### S.2 Drafting
Chained steps (H′ feeds step i+1). `index_share_for_mtp_iteration` on if the acceptance A/B shows no loss.
**Hot-vocab draft head:** lm_head is ~80% of a draft step's bytes; draft over the 32K most frequent tokens (70 MB row
subset; frequencies from our corpora). Exact, since verify uses the full head. Draft step ≈ 0.1-0.12 ms vs ~0.45 ms;
gate: acceptance drop ≤ 1 point. T>0: Gumbel-coupled drafting with the verify row's noise keys.

### S.3 Verify (V(r) ≈ dense 2.6 GB once + expert union(r) + small)
1. Multi-row dense GEMVs flat in rows: Inkling `verify.rs` mma.sync Q8 (≤ 16 rows), lm_head included.
2. Expert union ≈ 27 distinct/layer at r=4 ⇒ ~1.9 GB vs 0.57: expert-dedup NVFP4 kernels
   (`moe_*_nvfp4_dedup(_mma2)`). Target V(4) ≤ 1.45 × plain, V(2) ≤ 1.15.
3. GDN multi-row scan writes state after every row into slot ring `[k+2, 32, 128, 128]`; device accept count selects
   `cur` (no copy, no host).
4. Position-indexed rings make rollback free (only `len` moves): GDN conv input (3+16 rows), PLE `gvn` history
   (9+16), QSA `ik_tail` ring. QSA K/V and pooled keys are position-indexed: rejected rows get overwritten; a group
   completed by a rejected token is re-pooled. Engram `hist` = host-side truncation.
5. Engram for verify rows: draft tokens reach the host as each draft step finishes (mapped memory); host gathers 16 × k
   rows progressively; verify graph split V0 (embed + layer 0) / V1.
6. Device-side accept + commit → `StepParams`, so round n+1's draft is enqueued behind verify n.

### S.4 Policy, sampling, n-gram
- Port `draft_policy.rs`: k ∈ {0..3} from measured round costs + draft confidences, plain-step fallback on prose,
  refresh every 64 rounds; `--deterministic` fixed cost table (re-bake `FIXED_MS`).
- Cost model (S = 3.6 ms, d = 0.12 ms, acceptance 0.89/0.68/0.50): k=1 ~430 t/s (1.55x), k=2 ~470 (1.7x), k=3 ~445
  (1.6x). Halve these gains for planning.
- Exact rejection sampling at T>0: position-keyed Gumbel noise over the filtered distribution (top-k/top-p/min-p/
  presence applied identically); accept iff equal to draft. Gates: full-vocab chi-square (`inkling_spec_dist` +
  `spec_dist_chi2.py` ported), `tests/qwen4_rejection.rs`, same seed ⇒ same text as plain modulo verify numerics.
- N-gram drafter: reuse `src/inkling/ngram.rs`, long-copy rounds only (suffix match ≥ 12); 16-row verify ~3x a plain
  step here (expert union up to ~80/layer), retune with `qwen4_bench --spec --forced`.

### S gate and checkpoint
Acceptance ≥ 0.85/0.65 (depth 1/2, greedy, code); MTP greedy == plain greedy on 18 prompts modulo near-ties; KL
`--mode verify` ≤ decode KL × 1.1; server 18-request geomean ≥ 1.3x plain; pi 18/18 at T=1. **USER CHECKPOINT S:**
MTP default-on (Auto/`--mtp`/`--no-mtp`), hot-vocab size, NVFP4 vs Q8 MTP experts.

> **Checkpoint S (user, 2026-12-06):** Gate S passed (src/qwen4/TODO.md "Gate S"). MTP **on by default** (CLI + server, `--no-mtp` opt-out). Next: cheaper draft head + draft-cache memory (user: losing 2-4 points of draft acceptance is acceptable for worthwhile memory/speed savings), Phase P prefill, Phase V vision + F.2 snapshots. N-gram drafting not selected.

## P. Prefill. Target ≥ 10K t/s pp2048 @ d0, ≥ 7K @ 32K, ≥ 3K @ 256K
Measured at the milestone: 5.9-8.0K t/s on 1.5-8K-token suffixes resumed at 1.6-45K cached tokens (server).
0. Profile first (`qwen4_bench -p 2048 -n 0 -d 65536` under nsys). Rough per-2048-chunk estimates: GDN sequential scan
   ~85 ms, grouped MoE ~32, dense cuBLAS ~25, HC glue ~17, QSA @ 30K ~21. llama.cpp pp on the 5090 unknown (B200
   pp4096 7533); measure once if the user approves the 36 GB GGUF download.
1. **Chunked-WY GDN** (chunk 64, f16 hi/lo MMA, FLA-style WY/UT, state hand-off). 85 → ~10 ms/chunk; keep sequential
   scan as reference. Gate: G1 vs f64, chunk splits == one-shot within 1e-5, KL (ii) ≤ floor.
2. **MoE precision vs speed** (user, 2026-12-05: default stays (a) grouped W4A4; (d) is planned). (a) two-term W4A4
   (fastest; free-running KL 1.23e-2 at 2K ≈ 2.2× the reference's m16 floor, 2.6e-4 with routing forced; GEMV 1.2-1.3×);
   **(d) FP8 (e4m3) activations × FP4 weights grouped** (sm_120 mixed `f8f6f4` MMA, ~2x activation bytes): target
   ~1.3× the floor; check first how the NVFP4 e4m3/16 weight scales map onto the mixed-kind MMA's scale format (apply
   outside the MMA if needed); becomes default if within the free-running gate at ≤ 1.3x (a)'s time. (b) W4A16 (NVFP4
   dequant to f16 in-tile, f16 MMA f32-acc, ~0.8 ms/layer/chunk ≈ today) is the fallback if (d) can't use the weight
   scales. (c) MX-scaled weights → re-quant (Phase 9), not now. Gates: G3'/G4a' grouped bounds, KL (i)/(ii).
3. **HC prefill glue:** token-blocked norm+inject and act/mix (16 rows/CTA). ~17 → ~6 ms.
4. **QSA:** indexer score GEMM on tensor cores with fp8 pooled keys; streaming score + top-k (never materialize
   `[rows, S/4]`); dense-FA fast path for ≤ 512 groups. At 1M, indexer scoring ≈ 1.4e15 FLOP (~10-20 s of a ~2 min fill).
5. **Engram prefill pipelining:** gather chunk N+1 on rayon while the GPU runs N (cold ~140 ms/chunk, hidden).
6. **Chunk size:** 2048 default, 4096 when the fit check has room, 512 at extreme context (§K.5).

## K. KV cache and context

### K.1 Bytes per token (10 QSA layers; MTP adds one more)
| format | per layer | ×10 | +MTP |
|---|---:|---:|---:|
| today: f16 K/V + f16 pooled | 2048 + 64 | 21,120 B | 23,232 |
| int8 K/V (+f16 scale/64) + fp8 pooled | ~1,090 | 10,900 | 11,990 |
| **NVFP4 QAT K/V** (e2m1 + e4m3/16, no global scale; vLLM `qsa_nvfp4.py`) + fp8 pooled | 608 | 6,080 | 6,688 |

### K.2 Budget (card 31.84 GiB; desktop 5.8 GiB today ⇒ 26.0 GiB for us)
Fixed: weights 20.17 GiB (measured), CUDA ctx/cuBLAS/modules ~1.0, chunk-2048 activations ~1.1 (chunk 512 ~0.3),
state 0.13, reserve 0.75. **Embed → host:** f16 table pinned on host (1 GB) read zero-copy (4 KB/token); bit-identical;
frees 0.95 GiB. Alternative Q8_0 embed on GPU (−0.48 GiB, precision change).

| config (desktop 5.8 GiB) | no MTP | MTP k≤3 |
|---|---:|---:|
| today (f16 KV, embed on GPU, chunk 2048) | ~147K (measured: 131,072 fits, 1.18 GiB free after warmup, desktop ~5.4 GiB) | ~100K |
| + embed host, int8 KV | ~378K | ~280K |
| + embed host, NVFP4 KV + fp8 pooled, chunk 2048 | ~670K | ~500K |
| same, chunk 512 | ~820K | ~620K |
| desktop ≤ 3.5 GiB, NVFP4, chunk 2048 / 512 | 1M (cap) | ~865K / ~1M |

Targets: 256K with MTP as the comfortable default; 512K with MTP at chunk ≤ 1024 on today's desktop; 1M without MTP
when the desktop uses ≤ ~4 GiB. Vision (+0.45-0.85 GiB) loads only with `--image`. Prefix snapshots live in host RAM.

### K.3 NVFP4 K/V (QAT; RESEARCH §10, §12.2)
Write path in `qsa_prep`: packed e2m1 + e4m3 per 16 (RNE thresholds; scale clamped to [2^-9, 448]); bit-exact host
rounding test (Inkling int8 `true_div`/`ftoi` traps). Read path: attend dequantizes in-tile (decode reads ~2051
tokens/layer, no speed cost); prefill FA converts K/V to f16 in shared memory. Open question: does the current chunk
attend to its own quantized K/V? Emulate both in the reference (`--kv nvfp4[:own]`), decide by KL. Gate: 16K KL vs
f16-KV grout ≤ +5e-4 and ≤ chunk control; 64K/128K grout-vs-grout vs chunk control; needle at 256K/512K. Fallback int8.

### K.4 GDN state in bf16 (SGLang's choice; config says f32)
Precision change (S re-rounded every step). Test: reference sensitivity variant → grout KL at 16K → 128K
grout-vs-grout. Capacity gain small (60 MiB live, 120 MiB spec slots), decode ~2%. **Default: keep f32**; bf16 only
for spec slots/snapshots if flat.

### K.5 Fit check (`Qwen4Engine::load`)
Estimate everything before allocating (Inkling MtpMode Auto style, `cuMemGetInfo` after weight load).
`--max-seq-len auto` = largest multiple of 16K that fits with MTP at chunk 2048; explicit `--max-seq-len N` steps down
chunk 2048 → 1024 → 512, then MTP off, then error with numbers. One log line; `GROUT_MEMLOG` /
`GROUT_QWEN4_RESERVE_MB`.

## F. Functionality

### F.1 Vision (Qwen3-VL ViT, RESEARCH §5.9)
Encoder: 27 pre-LN blocks (LN with bias, fused qkv + bias, gelu_tanh, 2D axial RoPE over head dim 72), learned 48×48
`pos_embed` interpolated, patch 16, temporal patch 2 (images duplicate the frame), 2×2 merge → merger → 2048. Features
replace `<|image_pad|>` embeddings before `repeat(e, 4)`; PLE hashes keep id 248056 there. M-RoPE: `pos` becomes [3, T]
(`get_rope_index`), rope position decoupled from cache slot; only QSA q/k, indexer q and pooled keys use it; text
after an image advances by max(h, w)/merge. Confirm vision rope theta first (RESEARCH §12.9). Weights f16 or Q8
(0.45-0.83 GiB), only with `--image`. Reuse Inkling lessons (idle prefill scratch for encoder activations, per-stream
cuBLAS handles, `reset` keeps pending images, cached images skipped via `resume_point`, distinct prewarm module,
multi-image server test with `GROUT_MEMLOG`). Reference: transformers vision tower fp32; KL on an image prompt. Video
later.

### F.2 Server: prefix snapshots for agent sessions
Snapshot = GDN S + conv (~63 MiB f32), PLE `gvn` history, QSA tails/len, engram `hist` (QSA K/V is position-indexed, no
ring backups). Pinned host memory (~3 ms async copy), most recent also on device. Snapshot at the prefix mark, at each
prompt end, optionally every 8K tokens of long tool results; keep ≤ 6 (~380 MB host). Port Inkling `resume_point` /
`set_prefix_mark` / `eager_backup` semantics. Tests like `inkling_sessions`; `agent_replay.sh` with Qwen4.

### F.3 Batching: not now
Decode bytes are 80% dense: batch-2 ≈ 1.25x step for 2x tokens, but the user runs one pi session. S.3 multi-row kernels
are the building block; revisit if parallel agents become common (NVFP4 KV session swap ≈ 25 ms per 100K tokens).

### F.4 Other
Stop strings and jump-forward; lm_head 6-bit/NVFP4 (−4-8% decode bytes; precision); Phase 9 re-quant stays separate.

## G. Sequencing, agents, checkpoints

**Phase N+K (decode + KV foundation)**, ≤ 5 concurrent agents, workspaces `../grout-q4-<area>`, changes `qwen4 P4 <area>: …`.

| agent | scope | files | publishes |
|---|---|---|---|
| lead | N.1 (StepParams, graphs, sampling, engram overlap), N.2 wiring, `qwen4_bench`, integration, K.5 fit check, embed→host | `engine.rs`, `mod.rs`, `benchmarks/src/bin/qwen4_bench.rs` | `StepParams` layout (an `Act` alias is optional now), first change of the phase |
| K oxide | N.3 fused kernels, N.4 SIMT GEMVs, N.5 router2/guess | `oxide-kernels/src/qwen4_*.rs`, `src/qwen4/simt.rs`, `tests/qwen4_simt.rs` | `simt::{hc_down, hc_up_mix, gdn_proj_prep, moe_down_inject, router}` |
| A GDN | N.6 GDN decode, slot-ring state + position-indexed conv rings (for S), P.1 chunked-WY | `gdn.rs`, `tests/qwen4_gdn.rs` | `GdnState { slots, cur via StepParams }` |
| B QSA/KV | K.3 NVFP4 K/V, fp8 pooled, N.6 QSA decode at depth, `ik_tail` ring | `qsa.rs`, `tests/qwen4_qsa.rs` | `KvFormat { F16, Int8, Nvfp4 }`, `QsaCache::bytes(max_seq, fmt)` |
| F Python | MTP reference port (SGLang), NVFP4-KV and bf16-state emulation, sensitivity results | `scripts/qwen4_*` | dumps under `../hf_models/qwen4_ref/` |
| G server → snapshots | F.2 after N.1 exposes `snapshot()`/`restore()` | `src/server/qwen_*.rs` | – |

A and B start against the eager engine with kernel tests only and plug into graphs after N.1. Resource rules: one
full-model GPU run at a time; kernel tests `-M 6`; builds via the 2-slot wrapper; Python ≤ 16 GB under
`/tmp/ram.lock`; no concurrent builds during decode benchmarks (engram page cache). **Gate N+K:** N gate + K.3 gate;
default context decided. **USER CHECKPOINT N**, plus approval for a 36 GB llama.cpp GGUF download for a local baseline.

**Phase S (MTP)**, after N.1 + A's slot ring + B's `ik_tail` ring; prefill items in parallel.

| agent | scope |
|---|---|
| M1 | MTP loader (NVFP4-at-load quantizer), MTP forward reusing blocks, MTP KV population in prefill, hot-vocab head; vs F's dumps |
| M2 | verify kernels: multi-row Q8 mma (port `verify.rs`), dedup NVFP4 MoE (port `moe_mma.rs`/dedup), multi-row QSA decode attention, multi-row sampling |
| lead | spec loop (draft graph, V0/V1, progressive engram gather, device accept/commit), `draft_policy` port, rejection sampling, n-gram |
| P | prefill: P.2 MoE precision A/B, P.3 HC glue, P.4 indexer MMA + streaming top-k, P.5 engram pipelining |
| A | P.1 chunked-WY if not done |

**Gate S**; **USER CHECKPOINT S**.

**Phase V (vision + polish):** F.1 vision (one agent; reference dumps from F), F.2 leftovers, P.6 auto chunk, K.4
bf16-state decision, F.4. Gate: image KL + multi-image server test; no text-path regression. **USER CHECKPOINT V:**
video, batching revisit.

## R. Risks

| # | risk | mitigation |
|---|---|---|
| 1 | Engram round trip on the decode critical path; cold misses stall; page cache squeezed | G0/V0 overlap; measure miss rate in N.1; prefetch draft rows; GPU row cache last resort |
| 2 | ~~Numerics decision changes activation type mid-phase~~ | retired 2026-12-05: f16 `m` kept (§1.1 (a)) |
| 3 | KL floor (7.9e-3) hides small regressions | forced-routing gates (G3'/G4a'), 16K refs, medians, chunk control, bit-identity for exact rewrites |
| 4 | `StepParams` refactor touches every kernel | graph == eager bit-identical over 256 steps, both QSA regimes |
| 5 | MTP has no transformers reference | F ports SGLang MTP to fp32; acceptance sanity vs Unsloth |
| 6 | Verify cost set by expert union (≈1.4-1.5x at r=4) | dedup kernels, adaptive k, hot-vocab draft head |
| 7 | NVFP4 KV own-chunk semantics | KL decides; int8 fallback |
| 8 | bf16 GDN state drift at long context | keep f32 unless 128K KL flat |
| 9 | cuda-oxide pinned preview toolchain; silent cuTile fallback | make it an error for Qwen4 bench builds; keep tile fallback |
| 10 | JIT warmup growth | distinct prewarm modules, device scalars, startup graph capture |
| 11 | Desktop VRAM variance (5.4-5.8 GiB) | measured-free fit check, reserve, auto chunk/MTP step-down |
| 12 | Host OOM | ≤ 5 agents, capped scopes, no ncu kernel replay on the full engine |

Reuse sources: `oxide-kernels/src/{gemv,verify,moe_mma}.rs`, `src/inkling/{draft_policy,ngram,dspark_kernels,kernels}.rs`,
`benchmarks/src/bin/inkling_bench.rs`.

## Interface changes (Phase N)

1. **`StepParams` (lead, 2026-12-05; `src/qwen4/mod.rs`, change `wywxyzkw`).** 32 i32 words in one device tensor per
   engine (`qwen4::StepBuf { dev: D<i32> }`; f32 fields as bits; `SP_*` = word indices). Words: 0 `pos0`, 1 `t`,
   2 `count = pos0 + t`, 3 `parity` (ping-pong `cur` of every state; informational: until slot rings the engine
   captures one graph per parity), 4 `gdn_slot`, 5 `conv_len`, 6 `ple_len`, 7 `qsa_tail`, 8 `accepted` (4-8 reserved
   for Phase S rings / device commit), 9 `token` (last device-sampled token, −1 none), 10/11 `seed_lo/hi`, 12 `flags`
   (bit 0 sample, bit 1 presence), 13 `top_k`, 14 `inv_temp` (1/T), 15 `top_p`, 16 `min_p`, 17 `presence` (f32 bits), 18-31
   reserved (Phase S). Kernels take `step: &Tensor<i32, { [-1] }>` and read a word with a `[1]` partition load
   (`sp_get(step, i)` helper in each module). The host writes it (`StepBuf::set` / `set_chunk`, stream-ordered,
   pageable source) before every eager chunk; the decode graph advances `pos0`/`count`/`parity` on the device.
   - Block signatures gained `sp: &Tensor<i32>` (before `t` / `pos0`): `gdn_block(ctx, w, m, sp, t, st, sc, y)`,
     `gdn_core(ctx, w, proj, sp, t, st, sc)`, `ple_block(.., scale, sp, t, st, sc)`, `ple_block_with`, `ple_post`,
     `qsa_block(ctx, w, m, sp, pos0, t, cache, sc, y)`, `qsa_core(ctx, n, sp, pos0, t, cache, sc, sel)`,
     `qsa_prep_launch`, `qsa_select`, `qsa_scores_launch`, `qsa_attend_launch` (all `(ctx, [n,] sp, pos0, ..)`). Host
     `pos0`/`t` still size grids and check caches; kernels read `pos0`/`t` from `sp` only (`row0` of the QSA score
     sub-blocks stays an f32 scalar). Tests: `StepBuf::temp(stream, pos0, t)`.
   - HC, MoE, dense, embed take no step scalars (T=1 grids are fixed).
   - QSA: chunks of `t <= SPLIT_T_MAX` (decode, verify) always run the sparse chain; the score grid covers every
     group of `max_seq` and `qsa_scores` skips blocks whose rows see ≤ 512 groups, `qsa_topk` selects all of them
     without reading scores. Decode launches are position independent (one graph across 2051 tokens). Prefill chunks
     keep the dense path at ≤ 512 groups (bit-identical prefill).

