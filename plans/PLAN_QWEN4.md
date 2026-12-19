# Qwen4-35B-A3B in grout: implementation plan

Status 2026-12-05: functional milestone (Phases 0-3) closed, see `src/qwen4/TODO.md`. Decisions (user, CHECKPOINT 0): (a) RadixArk NVFP4, (b) engram mmap in place, (c) download BF16 reference, (d) separate Qwen4 server path. Decisions (user, CHECKPOINT A, 2026-12-05): (e) the KL floor is intrinsic (MoE routing near-ties, `src/qwen4/NUMERICS.md`), so G3/G4a/G4b are re-based: strict correctness gates with the reference's MoE routing forced, plus free-running KL ≤ 2× the reference's own f16-`m` floor (§3); (f) keep f16 `m` (no higher-precision activations); (g) MoE prefill default stays grouped W4A4, an FP8-activation × FP4-weight grouped variant is planned (`PLAN_QWEN4_NEXT.md` §P.2); (h) `PLAN_QWEN4_NEXT.md` (approved) replaces the "Later phases" of §3. Inputs: `src/qwen4/RESEARCH.md` (architecture, tensors, memory) and `src/qwen4/CODEBASE_MAP.md` (reuse, gaps). This file
adds scope, decisions, phases, interfaces and gates. When this plan and the Python reference disagree, the reference wins.

---

## 1. Scope

### Milestone "basic" (Phases 0-3)
- Text-only forward through all 40 layers: hyper-connections (HC), GDN, QSA with the real indexer and top-k, MoE with
  shared expert, and the engram/PLE at layer 1. Weights are RadixArk NVFP4 experts plus BF16→Q8_0 dense at load.
- Greedy and sampled generation: `grout --model <qwen4 dir>` CLI, and `grout-server` with `<think>` and tool calls,
  tested end-to-end with pi.
- cuTile kernels only. No cuda-oxide, no CUDA graphs, no PDL. Decode syncs every step. f16 K/V cache. Default
  `max_seq` 32,768, verified up to 65,536. Prefill chunk 2048.
- Correctness: kernel unit tests, then layer-by-layer hidden states, then teacher-forced KL / top-1 (§3 gates).
- Out of scope: MTP, vision, NVFP4/int8 KV, CUDA graphs, SIMT, chunked-WY GDN prefill, long context, prefix snapshots
  (only append-only resume).

### Scope notes (deviations from the first sketch)
1. **QSA top-k selection is in basic.** Up to 512 complete groups (≤2051 tokens) selection covers every token and
   attention is dense; past that the indexer changes the result. Thinking-mode chats pass 2K tokens quickly.
2. **The engram cannot be skipped.** It is part of every forward pass at layer 1. Basic uses the simplest correct
   placement (§2b); the overlap trick moves to Phase 4.
3. **Two references, two questions.**
   - The *correctness* gate is KL against an **emulated** reference: the same NVFP4 expert bits dequantized, dense
     weights Q8_0-rounded, FP8 table. A grout bug shows up as a clear jump.
   - KL against **true BF16** measures *quantization quality*. Reported at USER CHECKPOINT B, drives decision (a); not
     pass/fail (NVFP4 error is probably ~10x kernel error).
4. **Design state for MTP now.** Every recurrent/state buffer (GDN S and conv, PLE conv history, indexer tail) is
   ping-ponged from day one: avoids cuTile same-tensor load/store corruption and gives spec-decode rollback later.
5. **GDN prefill uses an in-kernel sequential scan first** (one kernel for prefill and decode, ~60-120 ms per 2K chunk
   across 30 layers). Chunked WY is the main kernel risk; moved to Phase 5.

---

## 2. Decisions for the user

### (a) Weights format. Recommend RadixArk NVFP4 safetensors for basic; re-evaluate at CHECKPOINT B with BF16-KL data.

| option | new work | quality / size | verdict |
|---|---|---|---|
| RadixArk NVFP4 experts + BF16→Q8_0 dense at load | loader only; Inkling NVFP4 kernels generalize | experts uniform 4.5 bit; dense 8 bit; 21.7 GB GPU | **basic** |
| GGUF reader + k-quant kernels (Unsloth UD-Q4_K_XL) | GGUF parser; Q4_K/Q5_K/Q6_K/IQ4_NL dequant GEMV + prefill (no block-scaled MMA → dequant→f16 or int8 MMA) | measured KLD 0.0375; 24.7 GB | large; only if option 3 can't match |
| Quantize BF16 ourselves with an Unsloth-style dynamic recipe, grout-native formats | offline `grout-quantize` writing safetensors (chattr +m): imatrix-weighted NVFP4 scale search; MXFP8 for most sensitive tensors | tunable; MXFP8 down in 24 layers ≈ +3 GB | **Phase 9 if B says NVFP4 too lossy** |

Unsloth tricks that carry over:
- **Engram off the GPU, at 8-bit.** FP8 ≈ Q8_0 (Unsloth: matches BF16); 4-bit costs +6% KLD. Keep FP8 on the host.
- **Dense layers at 8-bit.** Q8_0 for GDN projections, QSA q/k/v/o, HC down/inject/up (incl. final mixer), shared
  experts, lm_head.
- **Sensitive small tensors high precision:** indexer `index_qk_proj` and PLE key/value proj f16; router and
  shared-expert gate f16 (Unsloth F32; load check that bf16→f16 is lossless); norms, `A_log`, `dt_bias`, convs f32.
- **Later-layer experts at higher precision** (Unsloth Q5_K/Q6_K in layers 16-39): not possible with RadixArk; measure
  in Phase 3, act in Phase 9.
- **Sampling defaults incl. `presence_penalty` 1.5 in non-thinking mode** (server needs presence penalty).
- MTP depth 2 and expert caching: later; expert caching doesn't apply (experts fit).

### (b) Engram placement. Recommend reading FP8 rows in place from the mmap'd RadixArk shards; CPU gathers 16 rows × 128 B per token.
- **Basic (sync):** sample on host → hash (last 2 ids) → gather 2 KiB → H2D → layers. Few µs on page-cache hit,
  ~100 µs on NVMe miss; noise vs an ungraphed decode step.
- **Prefill:** ids known ahead; gather chunk N+1 with rayon (QD ≈ 32) while GPU runs chunk N. Cold ≈ 32K random reads
  per 2K chunk ≈ 0.1-0.2 s, hidden by pipelining.
- **Decode later (Phase 4):** graph G0 (embed + layer 0, token fed back on device) and G1 (layers 1-39 + sampling).
  Host reads the token from pinned mapped memory when sampling's event fires, gathers + copies while G0 runs. MTP
  drafts prefetch their rows.
- **Rejected:** GPU-resident (no room); pinned zero-copy (20 GB locked on 31 GB host); anonymous 4-bit re-encode
  (11.5 GB resident, +6% KLD) — fallback only.
- **Risk:** btrfs `compress=zstd:1` on /home may inflate 128 B random reads into 128 KiB extent decompressions.
  Phase 0 measures cold random-row latency; if p50 > 300 µs, extract to a contiguous `engram_fp8.bin` (`chattr +m`
  on the empty file first, 20.5 GB).

### (c) Reference. Recommend downloading BF16 (113.6 GB ≈ 18 min) and a custom per-layer streaming CPU fp32 reference.
- transformers' own `Qwen4Moe*` layer modules built one layer at a time (meta init + `load_state_dict(assign=True)`
  from safetensors slices), driven by our loop: embed → layers → final mixer → lm_head in vocab slices. Peak RAM ≈ one
  layer fp32 (~3.5 GB) + activations; `MemoryMax=16G`; no GPU lock needed. `--device cuda` optional under `gpu-run`.
- Monkeypatch `Qwen4MoeTextNGramEmbedding` to gather rows from the safetensors mmap; never materialize the 41 GB table.
- One script, `--weights bf16|radixark`; radixark path dequantizes NVFP4 experts (e2m1 × e4m3 × `weight_scale_2`) and
  the FP8 table. `--emulate q8[:gdn,qsa,hc,shared,head],f16` for attribution, as Inkling did.
- fp32 reference reaches 16K tokens; 64K checks are grout-only (prefill/decode consistency, needle).

### (d) Engine integration. **DECIDED (user, 2026-12-05): separate Qwen4 server path** — fork the worker into a Qwen4-only path, leave Inkling's worker untouched (no `ServeEngine` trait). The original trait proposal below is kept for reference.
- `src/server/engine.rs`: `trait ServeEngine` with `encode_chat`, `set_sampling`, `reset`, `resume_point`,
  `set_prefix_mark` (default no-op), `generate_ids_streaming`, `cached_tokens`, `eager_backup` (default no-op),
  `warmup`, `stop_ids`, `output_parser()`.
- Move `SamplingParams` to `src/sampling.rs`. `InklingEngine` gets a forwarding impl; internals untouched. Worker holds
  `Box<dyn ServeEngine>`; vision stays Inkling-only behind `Option`.
- `main.rs` and `server_main.rs` match `model_type == "qwen4_moe"`.
- Not generic engine internals: the models share almost no forward-pass structure; trait calls are per request.

---

## 3. Phases, gates, checkpoints

Conventions for every agent:
- **VCS:** jj only. Change descriptions start `qwen4 P<n> <area>: …`. No bookmarks. One workspace per agent:
  `jj workspace add ../grout-q4-<area> -r <P0 change id>`; forget it after merge.
- **GPU:** build outside the lock (`cargo test --release --no-run --test X`), run under
  `gpu-run -m "<why>" -M <GiB> -- <binary>`. Kernel unit tests `-M 6`; full-model runs `-M $(available-3)`,
  `--test-threads 1`.
- **RAM:** Python reference runs under `systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0`. Only one
  >8 GB host job at a time (`flock /tmp/ram.lock`). Big outputs under `../hf_models/`, never `/tmp`.
- **cuTile rules:** length scalars as f32 (`hint_free`); ping-pong any tensor both read and written; annotate every
  tile `let`; `timeout` around JIT experiments; no `occupancy` hints in basic; fresh `ExecutionContext` per chunk;
  distinct `#[cutile::module]` name per file (JIT prewarm); `Some(tok)` on pointer gathers if PDL is added.
- Kill leftover poll loops before finishing.

### Phase 0: foundations (lead + agents E and F start at once; ~1 day)
1. **Downloads** (lead, no GPU) with `grout-download`:
   - `RadixArk/Qwen4-35B-A3B-NVFP4` → `../hf_models/qwen4_35b_a3b_nvfp4/`
   - `Qwen/Qwen4-35B-A3B` → `../hf_models/qwen4_35b_a3b_bf16/`
   - Copy `tokenizer-compat/`, `tokenizer_config.json`, `generation_config.json`, `tiktoken.model`,
     `tokenization_qwen4.py`, `encoding_qwen4.py` from the Qwen repo into the NVFP4 dir if missing.
2. **Inventory** (`examples/qwen4_inspect.rs`, CPU): diff RadixArk header vs RESEARCH §4 (names, dtypes, shapes, the
   122,880 expert tensors). Report whether gate/up `weight_scale_2` are equal per expert (sets `g13` layout); bf16→f16
   range of routers/indexers; max |v| per layer once F has dumps (f16 K/V safe?).
3. **Engram latency probe** (cold): 10K random 128 B reads, p50/p99 → read-in-place vs extraction (§2b).
4. **Skeleton change** (lead), all files compiling, bodies `bail!("qwen4: <x> unimplemented")`:
   `src/qwen4/{mod,config,weights,dense,engram,hc,ple,gdn,qsa,moe,engine}.rs`, §4 signatures, `*Weights` structs, the
   forward loop in `engine.rs` against the stubs, a `main.rs` arm. Agents edit only their own files; `mod.rs`,
   `engine.rs`, `weights.rs` struct definitions belong to the lead (E fills loader bodies).
5. **USER CHECKPOINT 0:** decisions (a)-(d), approval to start wave 1.
- **Gate 0:** inventory matches; skeleton builds; probe numbers recorded in `src/qwen4/TODO.md`.

### Phase 1: components in parallel (wave 1; §4 owners and interfaces)
- **G1** (each workstream, synthetic data vs host f32/f64 reference in `tests/qwen4_<area>.rs`): outputs within rel-L2
  ≤ 1e-3 (f16 I/O) or ≤ 1e-5 (f32 I/O); state carried across chunk splits bit-identical; listed edge cases pass.
- **G2** (needs E's `load_layer` and F's op dumps): real layer weights + real input `m` → `y` vs emulated reference,
  rel-L2 ≤ 3e-3, cosine ≥ 0.9999. Layers 0, 1 (PLE), 2, 3 (QSA), 39.

### Phase 2: integration → CLI (lead, default workspace)
- Merge A-E as each passes G1 (`jj new <tips…>`). Real bodies; embedding gather, lm_head (last row, or vocab-sliced for
  the harness), host sampling (Inkling's `pick` moved, plus presence penalty).
- `tests/qwen4_reference.rs` (ignored; `GROUT_QWEN4_MODEL`, `GROUT_QWEN4_REF`) and `examples/qwen4_kld.rs` (from
  `inkling_kld.rs`, same ref format).
- **Gates re-based at CHECKPOINT A (user, 2026-12-05).** The original G3 (X ≤ 5e-3 at L39) and G4a (KL ≤ 1e-3, top-1
  ≥ 98.5%, prefill vs decode ≤ 2e-4) sit below the model's own floor: MoE top-8 routing is near-tied, so any f16-level
  activation error flips experts and the flips spread through GDN/QSA (`src/qwen4/NUMERICS.md` §1-2). Grout c2048 vs c512 alone
  is KL 7.9e-3; the fp32 reference with only f16 block inputs ("m16") is 5.3e-3 (2K) / 5.5e-3 (4K). Correctness is
  therefore gated with the reference's MoE routing forced (`examples/qwen4_numerics.rs --force-a ref`, `Probe::router`;
  2K wikitext, dense QSA), and what users see is gated free-running against 2× the reference's m16 floor.
  "GEMV" = MoE GEMV path everywhere (`GROUT_QWEN4_MOE_GROUPED_MIN=100000`); "grouped" = the default grouped W4A4 FP4
  prefill (decode is always GEMV).
- **G3' (layerwise, forced routing):** per-token median rel-L2 of X vs the emulated fp32 ref ≤ 2e-3 after every half of
  every layer on the GEMV path, ≤ 2e-2 on the grouped path; no half with a gain > 1.5. Free-running layerwise X
  (`tests/qwen4_engine.rs g3_layerwise`, 1.5K + 4K, chunk 2048 and 512, decode of the last 64) is reported, gated only
  at ≤ 2× the grout-vs-grout floor.
- **G4a' (KL, forced routing):** KL(ref ‖ grout) ≤ 1e-5 GEMV / ≤ 5e-4 grouped, top-1 ≥ 99.9% / 99%. Chunking and
  prefill vs decode under forced routing (B forced to A's routing): KL(A ‖ B) ≤ 1e-5 GEMV / ≤ 1e-3 grouped.
- **G4a free-running (`qwen4_kld`, 4K wikitext + 4K code, `--mode prefill|decode`):** KL(emulated ‖ grout) ≤ 2× the
  reference's own m16 floor at that length (≤ 1.1e-2 at 4K, ≤ 1.05e-2 at 2K), top-1 ≥ 96.5%. Report KL(grout c2048 ‖
  grout c512) alongside as the noise floor.
- MoE prefill default stays grouped W4A4 even though it lands at ~2.2× the floor free-running (GEMV ~1.3×); an
  FP8-activation × FP4-weight grouped variant is planned to bring it to ~1.3× (`PLAN_QWEN4_NEXT.md` §P.2).
- Smoke: greedy on 5 prompts (prose, code, math, Chinese, thinking chat) coherent; T=1 sampling histograms over full
  vocab (Gumbel-bug lesson).
- **USER CHECKPOINT A:** demo `grout --model … --prompt`, `qwen4_kld` table, per-component KL attribution from
  `--emulate`, baseline prefill/decode t/s.

### Phase 3: server, context, quality (wave 2: agent G + lead + F)
- **G (server):** `ServeEngine` trait, native Qwen4 chat encoder, Qwen output parser, presence penalty, `run.sh` model
  switch. Inkling regression: `cargo test --lib server::`, golden template test, one Inkling grout-server smoke.
- **Lead:** append-only resume (keep state when ids extend `cached_tokens`, else reset + re-prefill); `max_seq` fit
  check; 64K needle test.
- **G4b' (16K wikitext/code, sparse regime, 4096 groups; re-based like G4a'):** free-running KL(emulated ‖ grout) ≤ 2×
  the reference's m16 floor at 16K (`scripts/qwen4_sensitivity.py --variants base,m16` at that length), top-1 ≥ 96.5%,
  grout c2048 ‖ c512 alongside. Forced-routing KL with G4a' bounds once the numerics probe also forces the QSA top-k
  selection (not yet: at > 2K, QSA selection differences move with the MoE flips). Top-k selection agreement on dumped
  rows ≥ 99.5% of groups (rest exact or near ties, incl. exact ties at 0).
- **G5 (quality, report only):** KL(BF16 ref ‖ grout) and top-1 at 4K/16K, attributed to dense Q8_0, NVFP4 experts,
  FP8 table, kernels. (Unsloth UD-Q4_K_XL: 0.0375 / 93.2% by its own method; not directly comparable.)
- **G6:** pi end-to-end: thinking on/off, two tool-call turns, a 30K-token agent session.
- **USER CHECKPOINT B:** (i) perf with RadixArk, (ii) Phase 9 re-quant, order of Phases 4-8.

### Later phases — SUPERSEDED by `PLAN_QWEN4_NEXT.md` (approved 2026-12-05; kept for history)
- **P4 decode perf:** fused HC glue (81 mixers/token dominate launches) + PDL; CUDA graphs split G0/G1 around the
  engram gather; device sampling; SIMT GEMVs (Q8_0 + NVFP4, reuse oxide `gemv.rs`). Target: beat llama.cpp 175 t/s
  (UD-Q4_K_XL, 5090). Bandwidth floor ≈ 1.8 ms/token.
- **P5 prefill perf:** chunked-WY GDN (chunk 64, f16 hi/lo MMA), FP4 MoE tile tuning, indexer score GEMM + fast top-k,
  dense-FA fast path for ≤ 512 groups, chunk 4096. Target: llama.cpp pp4096 on the 5090 (measure first).
- **P6 KV + long context:** NVFP4 QAT K/V (vLLM format, no global scale), fp8 pooled keys, embed to host (gathered with
  the engram), MTP-free fit check, up to 1M (RESEARCH §10). Gate: KL at 16K vs bf16-KV grout ≤ +5e-4; decide by KL
  whether the current chunk's own K/V is quantized (RESEARCH §12.2).
- **P7 MTP:** depth 2, own QSA cache, GDN/PLE snapshot rollback, engram prefetch for drafts,
  `index_share_for_mtp_iteration`. Gate: acceptance ≈ Unsloth 0.89/0.68; exact rejection sampling at T>0.
- **P8 vision:** Qwen3-VL ViT, M-RoPE 3D positions (`pos` becomes [3,T]); confirm vision rope theta (RESEARCH §12.9).
- **P9 weights:** re-quant recipe if CHECKPOINT B asks; MTP experts to NVFP4.

---

## 4. Parallel workstreams and interfaces

Peak concurrency: **5 Rust agents + 1 Python agent** in wave 1 (A-E + F); G starts when the first of A-D merges.
- Builds: `CARGO_BUILD_JOBS=6`; release builds under `systemd-run … MemoryMax=10G`.
- GPU holds are short kernel tests, except E's and the lead's full-model runs (~25 GiB VRAM, one at a time via lock).
- If `free -g` available < 8 GB, pause F or E first.

### Shared conventions (fixed in Phase 0)
- `type D<T> = Arc<Tensor<T>>`; `Q8Weight` reused from `inkling::weights` (int8 + f16 scale per 32 along K). Make
  `inkling::upload` and generic Inkling kernels (`gemv_q8`, `gemm_q8_rows`, `q8_dequant`, `load_bf16_to_q8/f16`,
  `quantize_rows_fp4`, `moe_count`/`moe_plan`) `pub(crate)` (visibility only).
- **Single sequence.** A chunk covers positions `pos0..pos0+t`, `count_t = pos+1`. Kernels take `pos0` and `t` as f32
  scalars. Buffers have `t_max = 2048` rows; rows ≥ t are junk.
- **Activation dtypes:** residual `X` f32 `[T, 4, 2048]` (= `[T, 8192]`, stream-major per token); block input `m` f16
  `[T, 2048]`; block output `y` **f32** `[T, 2048]`; `inj` f32 `[T, 4]`.
- **Norm weights:** loader folds `+1` into every zero-centred RMSNorm (hc_norm, q/k norms, indexer norms, PLE norms),
  stored f32. The GDN gated-norm weight stays plain.
- **Convs** lag-major f32 `[4, C]`: row ℓ multiplies `x[t − ℓ·dil]`, `lag[ℓ][c] = w[c, 0, 3−ℓ]`. GDN dil=1; PLE dil=3.
- **Conv/state histories** oldest-first: GDN `[3, 8192]` = x[t−3..t−1] pre-conv; PLE `[9, 8192]` = gvn[t−9..t−1].
  Every state is `[D<T>; 2]` + `cur`; read `cur`, write `cur^1`; the function flips `cur` on success.
- **RoPE:** `inv_freq[j] = 1/1e7^(2j/64)` for j<32, host f32. Angle = `f32(pos) * inv_freq[j]` in f32 (matches HF).
  NeoX pairs (i, i+32) over dims 0..63 only.
- **Fused Q8_0 projection rows** (one GEMV per block input):
  - GDN `[12352, 2048]` = q 0..2047 | k ..4095 | v ..8191 | z ..12287 | b ..12319 | a ..12351
  - QSA `[9216, 2048]` = per head h: q `h*512+[0,256)`, gate `h*512+[256,512)`; then k 8192..8703, v 8704..9215
  - HC `down_inject [264, 8192]` = down 0..255 | inject 256..259 | zero pad. HC `up [8192, 256]`.
  - shared `[1024, 2048]` rows interleaved (gate_i, up_i) + `down [2048, 512]`
  - lm_head `[248320, 2048]`
- **f16 weights:** router + shared gate `[264, 2048]` (256 routed | 1 shared gate | pad), indexer `[640, 2048]`, PLE
  `key [8192, 2048]` and `value [2048, 2048]`, embed `[248320, 2048]`.
- **Routed experts, NVFP4, per layer:** `w13 [256*1024, 1024]` e2m1x2, rows interleaved (gate_i, up_i) per expert;
  `s13 [256*1024, 128]` e4m3; `g13 [256, 2]` f32 = (gate, up) `weight_scale_2`; `w2 [256*2048, 256]`,
  `s2 [256*2048, 32]`, `g2 [256]`. Static `input_scale` ignored (prefill quantizes activations dynamically).

### Function signatures (`ctx: &ExecutionContext`; all return `Result<()>`)
```rust
// dense.rs (lead/E, P0): T==1 gemv_q8; T<=16 gemm_q8_rows; else q8_dequant→cuBLAS f32-acc (gemm_f16_f32out_raw)
pub fn linear_q8(ctx, w: &Q8Weight, x: &D<f16>, t: usize, out: &D<f32>);
pub fn linear_f16(ctx, w: &D<f16>, rows: usize, x: &D<f16>, t: usize, out: &D<f32>);
// hc.rs (D)
pub fn hc_pre(ctx, w: &HcWeights, x: &D<f32>, t, sc: &HcScratch, m: &D<f16>, inj: Option<&D<f32>>); // None = final mixer
pub fn hc_inject(ctx, x_in: &D<f32>, x_out: &D<f32>, inj: &D<f32>, y: &D<f32>, t);     // x_out = x_in + inj ⊗ y
// ple.rs (D)
pub fn ple_block(ctx, w: &PleWeights, x_in: &D<f32>, x_out: &D<f32>, emb_fp8: &D<u8> /*[T,2048]*/, scale: f32,
                 t, st: &mut PleState, sc: &PleScratch);
// gdn.rs (A)
pub fn gdn_block(ctx, w: &GdnWeights, m: &D<f16>, t, st: &mut GdnState /*S [32,128k,128v] f32 ×2, conv ×2*/,
                 sc: &GdnScratch, y: &D<f32>);
// qsa.rs (B)
pub fn qsa_block(ctx, w: &QsaWeights, m: &D<f16>, pos0: usize, t, cache: &mut QsaCache, sc: &QsaScratch, y: &D<f32>);
pub struct QsaCache { k: D<f16> /*[2,S,256]*/, v: D<f16>, pooled: D<f16> /*[S/4,128] normed+roped*/,
                      ik_tail: [D<f32>; 2] /*[4,128] raw*/, cur: usize, len: usize }
// moe.rs (C)
pub fn moe_block(ctx, w: &MoeWeights, m: &D<f16>, t, sc: &MoeScratch, y: &D<f32>);   // router..combine incl. shared
// engram.rs (E, host)
impl EngramStore { fn open(dir, cfg) -> Result<Self>; fn rows(&self, ids: &[u32], hist: [u32; 2]) -> Vec<[u64; 16]>;
                   fn gather(&self, ids: &[u32], hist: [u32; 2], out: &mut [u8] /*T*2048*/); fn scale(&self) -> f32 }
// weights.rs (E): load(dir, cfg, ctx) -> ModelWeights; load_layer(dir, cfg, l, ctx) -> LayerWeights (tests)
```
Each `*Scratch` has `new(t_max, max_seq)` and `bytes()`; the engine sums `bytes()` into the fit check.

### Workstreams
**A: GDN** (`gdn.rs`, `tests/qwen4_gdn.rs`).
- `gdn_prep`: conv + silu + l2norm(eps 1e-6)·128^-0.5 on q, l2norm on k; beta = sigmoid(b);
  g = −exp(A_log)·softplus(a+dt_bias); writes next conv state.
- `gdn_scan`: in-kernel loop over t; CTA per (v-head, 32-col v slice) holds S in registers; v-head j uses qk head j/2.
- `gdn_out`: w·rms(o)·**sigmoid**(z) → f16 `[T,4096]`; then `out_proj`.
- Edge cases: T ∈ {1,2,63,64,65,1000,2048}; splitting 1+7+… equals one call; g → −∞; beta ∈ {0,1}.
- Optional early real-data check: same core vs cached `Qwen/Qwen3.5-0.8B` GDN (silu gate swapped).

**B: QSA** (`qsa.rs`, `tests/qwen4_qsa.rs`).
- `qsa_prep`: q/gate split, q/k norm, partial RoPE, K/V write at pos; indexer iq norm+rope; raw ik → tail; pooled key =
  rope(norm(mean of 4 raw ik)) at the group's first position, for every group completed in the chunk.
- `qsa_scores`: Σ_h relu(iq·pk)/√128 over g < ⌊count_t/4⌋, else −inf.
- `qsa_topk`: 512 per row by radix/bisection on f32 bits; ascending group ids; all groups when ≤ 512 visible.
- `qsa_attend`: gathered 4-token groups + tail [4⌊count_t/4⌋, t], 8 q-heads per kv head, scale 1/16, online softmax,
  × sigmoid(gate) → f16 `[T,4096]`; then `o_proj`.
- Edge cases: group-closing self-visibility (RESEARCH §12.3); groups spanning chunk boundaries; ≤ 2051 tokens equals
  plain causal attention; top-k at G = 16K matches a host sort except near ties.

**C: MoE** (`moe.rs`, `tests/qwen4_moe.rs`). Copy and generalize Inkling kernels; do not edit Inkling's.
- Router GEMV (f16, 264 rows); `route_softmax_top8` (fp32 softmax over 256, top-8, renorm; shared gate =
  sigmoid(row 256)).
- Decode: per-assignment NVFP4 up GEMV with plain SwiGLU and `g13[e,row&1]`, then down GEMV. Shared expert via
  `linear_q8`; `combine`.
- Second deliverable: grouped FP4 tensor-core prefill (`moe_count/plan`, `quantize_rows_fp4`, `moe_up/down_fp4`,
  TG=64). Until it lands, prefill uses the GEMV path.
- Tests: ties; host decode of random NVFP4 codes; grouped == per-assignment within W4A4 tolerance.

**D: HC + PLE + final** (`hc.rs`, `ple.rs`, `tests/qwen4_hc_ple.rs`).
- HC: grouped RMSNorm (4 × 2048) → xn f16; `down_inject` GEMV; silu(d/4) → lo f16 and inj = 2σ(d/4); `up` GEMV;
  mix = mean_s σ(g_s)·xn_s; `hc_inject`; final mixer.
- PLE: fp8 dequant → f16 emb; key/value via `linear_f16`; grouped norms; s = sign·√max(|s|,1e-6); gv; gvn; dilated
  conv with 9-row history; `X += gv + silu(conv)`.

**E: config / loader / engram / dense** (`config.rs`, `weights.rs`, `engram.rs`, `dense.rs`, `tests/qwen4_engram.rs`).
- Config: parse `text_config`; validate against constants; read `hc_lowrank` and PLE constants from checkpoint/config.
- Loader on `inkling::upload`: assemble per-expert tensors; fold +1 into norms; fused Q8 rows and lag-major convs;
  skip `mtp.*` and `model.visual.*`; memory report.
- Engram: i64 hashing exactly as RESEARCH §5.6 (EOS 248044 boundary rule; constants read from checkpoint as i64);
  shard/row addressing; rayon gather.
- Tests: row ids vs F's `L1.ple.rows`; gather bytes vs safetensors; Q8 host == device.

**F: reference** (Python: `scripts/qwen4_reference.py`, `scripts/qwen4_kld_reference.py`,
`scripts/qwen4_chat_reference.py`). Outputs to `../hf_models/qwen4_ref/` and `…/kld/qwen4_*`.
1. Tokenizer + chat golden ids via `encoding_qwen4.py`: effort levels, tools, preserve_thinking, anti-injection.
2. Op dumps for layers {0,1,2,3,4,7,38,39}: `L{l}.X_in`, `.attn.m/.y/.inj`, `.mlp.m/.y/.inj`,
   `L1.ple.rows/.emb/.out`, `L{qsa}.sel`, `final.m`, `logits_last`. Prompts 1.5K and 3K (crosses the 2048 dense
   limit), emulated.
3. Layerwise `X.{l}` at 64 sampled positions plus all of the last 64, at 4K.
4. KL refs, emulated and bf16: 4K wikitext/code, then 16K.

**G: server** (wave 2; separate Qwen4 server path per decision (d): `src/server/{qwen_worker,qwen_chat,qwen_parse}.rs`; `server_main.rs` dispatches on `model_type`; Inkling worker untouched).
- No `ServeEngine` trait; a Qwen4 worker calling `Qwen4Engine` directly. Share http/SSE/template code where it is already generic.
- Native Qwen4 chat encoder: control ids emitted directly; text encoded with a second `Tokenizer` with special added
  tokens stripped (tokenizers 0.20.4 always matches added tokens). `tokenizer-compat/tokenizer.json`, `ignore_merges`.
- Streaming parser: prompt ends in `<think>` so output starts as reasoning; `<tool_call><function=…><parameter=…>` →
  OpenAI `tool_calls`.
- Presence penalty; generation-config defaults table.
- Tests against F's golden cases with a mock engine (no GPU).

**Integrator:** the lead, default workspace. Order: `engine.rs` loop written against stubs → merge E → D → C → A → B as
each passes G1 → G2 per layer kind → G3/G4a.

---

## 5. Memory budget (basic: no MTP/vision, f16 KV, max_seq 65,536, chunk 2048)

| item | size |
|---|---:|
| routed experts NVFP4 (32.21B × 0.5625 B) | 18.12 GB |
| dense Q8_0: GDN 1.08, QSA 0.29, HC 0.36, shared 0.13 | 1.86 GB |
| lm_head Q8_0 | 0.54 GB |
| embed f16 on GPU (moves to host in P6) | 1.02 GB |
| f16 router/indexer/PLE proj + f32 norms/convs | 0.12 GB |
| **weights** | **21.65 GB = 20.2 GiB** |
| QSA K/V f16 + pooled keys: 10 × 2112 B × 65,536 | 1.29 GiB (128K: 2.58) |
| GDN state ping-pong 30 × (2 MiB + 96 KiB) × 2; PLE 2 × 288 KiB | 0.13 GiB |
| prefill scratch at T=2048 (GDN proj, q/k/v/o, X ×2, xn/g, indexer scores (64K), MoE, dequant) | ~0.8 GiB |
| CUDA ctx + cuBLAS workspace + cuTile modules | ~1.0 GiB |
| **total** | **~23.4 GiB** of 31.8; desktop uses 5.8 GiB → ~2.6 GiB headroom (128K fits only if desktop ≤ 4.5 GiB) |

Host: engine RSS ~2-3 GB; engram FP8 20.5 GB on NVMe, page cache only (evictable, Zipfian); reference runs ≤ 16 GB
(capped, serialized); release builds 4-8 GB each; cold load ~24 GB at ~3.5 GB/s ≈ 7 s + JIT (wire `jit_prewarm` into
`Qwen4Engine::load`).

---

## 6. Risks and when they retire

| # | risk | retired by |
|---|---|---|
| 1 | Reference fidelity: transformers `qwen4_moe` is new; per-layer driving could miss glue (PLE timing, final mixer, masks) | F cross-checks full-model greedy text + logits on 3 prompts vs plain `model.generate` bf16 at 512 tokens (streamed); optional top-1 vs llama.cpp UD-Q4_K_XL. P1 |
| 2 | QSA top-k semantics (ties, self-visibility, pooling order, pooled-key rope position) | B edge tests (G1) + `sel` agreement vs F dumps (G4b). P1/P3 |
| 3 | GDN numerics (sigmoid gate, l2norm eps, head mapping, fp32 state) and scan cost | A G1 + G2 on layers 0/2; sequential scan for basic; WY deferred. P1 |
| 4 | Engram I/O on btrfs zstd: read amplification, page-cache thrash next to builds | P0 probe; extraction fallback; P4 measures gather latency in decode |
| 5 | Uniform NVFP4 experts too lossy vs Unsloth's mixed Q4/Q5/Q6 | G5 attribution at CHECKPOINT B → P9 |
| 6 | f16 range (V cache, `m`, expert activations) | P0/F max-abs report; y and X f32 by contract |
| 7 | MoE routing near-ties make tests flaky | teacher-forced KL/top-1 and median hidden error; free-running greedy only as smoke |
| 8 | VRAM: desktop holds 5.8 GiB | fit check before KV alloc; `max_seq` default 32K; P6 moves embed to host |
| 9 | Host OOM: 6 agents + reference + full-model loads | MemoryMax on heavy jobs, `/tmp/ram.lock`, wave sizing, no ncu kernel replay on full engine (`--replay-mode application`) |
| 10 | cuTile pitfalls: head_dim 256 register pressure, f32 MMA, JIT variant blow-up, same-tensor state corruption | §3/§4 conventions; block-scaled MMA tiles 64; ping-pong everything |
| 11 | gate/up `weight_scale_2` mismatch | P0 inventory; `g13 [E,2]` handles both |
| 12 | Tokenizer: `ignore_merges`, control-token injection | G golden tests vs `encoding_qwen4.py`. P3 |
| 13 | NVFP4 KV QAT semantics (own-chunk quantization) | P6, by KL |
| 14 | MTP cache population in prefill and chained positions (no transformers reference) | P7, from SGLang/vLLM code |

---

## Critical files
- `src/inkling/kernels.rs`: NVFP4 MoE (`moe_up_nvfp4`, `moe_*_fp4`), `route_topk` (widen 128 → 256),
  `gemv_q8`/`gemm_q8_rows`/`q8_dequant`, load converters.
- `src/inkling/weights.rs`, `src/inkling/upload.rs`: `Q8Weight`, `quantize_q8_0`, `ExpertWeights::Nvfp4` (single
  `g13 [E]`; Qwen4 needs `[E,2]`), streaming upload (`pub(super)` → `pub(crate)`).
- `src/inkling/engine.rs`: `dense()` dispatch, `hint_free`, fresh ExecutionContext per chunk, host `pick` sampling,
  server-facing API.
- `src/server/worker.rs`, `src/server_main.rs`, `src/server/parse.rs`, `src/main.rs`: hard-wired to `InklingEngine`;
  `ServeEngine` trait, `qwen4_moe` arm, Qwen output parser.
- `examples/inkling_kld.rs`, `scripts/inkling_kld_reference.py`: KL harness and ref format to clone.

---

## Interface changes

Recorded by the P0 skeleton change (2026-12-05). The code in `src/qwen4/` is authoritative; these are the
deviations from §4 as written above.
1. **Activations are `&Tensor<T>`**, not `&D<T>`, in every block/dense signature. Callers holding `D<T>` pass `&d`
   unchanged (deref coercion); bodies get what the cuTile launchers take. Weights in structs stay `D<T>`.
2. **Allocation takes a stream; sizes are associated fns.** `XScratch::new(stream: &Arc<Stream>, t_max, max_seq) ->
   Result<Self>` and `XScratch::bytes(t_max, max_seq)` (no `self`, so the engine's fit check runs before allocating).
   States: `GdnState::{new(stream), bytes(), reset(stream)}`, `PleState::{new(stream), bytes(), reset(stream)}`,
   `QsaCache::{new(stream, max_seq), bytes(max_seq), reset()}`. Use `qwen4::Alloc` (counts bytes; each `new`
   debug-asserts its own `bytes`). Scratch *fields* are the owning workstream's to change; keep `new`/`bytes`.
3. **Loader takes a stream**: `weights::load(dir, cfg, stream: &Arc<Stream>)`, `load_layer(dir, cfg, l, stream)`
   (matches `inkling::upload::run`), plus `load_head(dir, cfg, stream) -> (embed, final_hc, lm_head)` for tests.
4. **`dense` contract:** reads `x` rows `0..t`, writes `out` rows `0..t`; for `1 < t <= 16` rows up to
   `t.next_multiple_of(16)` may get junk (out needs that many rows; `t_max` buffers do). `dense` owns the prefill
   dequant scratch (`DEQUANT_ELEMS` f16, per device/stream like cuBLAS handles); the fit check adds
   `dense::scratch_bytes()`.
5. **Final mixer** is an `HcWeights` whose `down_inject` rows 256..264 are zero; `hc_pre(.., inj: None)`.
6. **Experts:** Qwen4's own `weights::Nvfp4Experts` (`g13 [E, 2]`), not `inkling::weights::ExpertWeights`.
7. **Engram `hist`** = `[tok[pos0-2], tok[pos0-1]]` oldest first, `EOS_TOKEN` where absent; `EngramStore` applies the
   EOS lookback rule. `rows`/`gather` return no `Result` (as in §4).
8. **Constants and fused-row offsets** live in `config.rs` (`GDN_*0`, `QSA_K0/V0`, `HC_INJ0`, `ROUTER_SHARED`, …);
   `config::rope_inv_freq()` gives the host table, `QsaScratch::inv_freq` its device copy.
9. **Visibility:** Inkling's cuTile launchers (`gemv_q8`, `gemm_q8_rows`, `q8_dequant`, `load_bf16_to_*`,
   `quantize_rows_fp4`, `moe_count`, `moe_plan`, …) were already `pub` via `inkling::kernels`; no change needed.
   Made `pub(crate)`: `inkling::upload` (module + items), `inkling::weights::borrow`, `inkling::engine::{pick, argmax}`.
10. Stubs bail with `qwen4_todo!("<what> (<owner>)")`; `EngramStore::{rows, gather}` use `unimplemented!`.
11. `main.rs`: `--prefill-chunk` is now optional (Inkling default still 4096; Qwen4 2048); `model_type == "qwen4_moe"`
   runs `Qwen4Engine`.
12. (P2 integration) `engine::Probe` + `Qwen4Engine::feed_probe` (partial forwards for layerwise checks),
   `Qwen4Engine::feed_all_logits(tokens, on_rows)` (Inkling's signature, no `Send` bound), `engine::lm_head_rows`,
   `dense::linear_q8_slice` (weight-row slice into an output column block), `cublas::gemm_f16_f32out_ldbc_raw`
   (explicit `ldc`). MoE kernels live in `moe_kernels.rs` (`moe::kernels::qwen4_moe_kernels`).
