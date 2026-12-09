# Qwen3.5-0.8B in grout: implementation plan

Status 2026-12-07: draft, awaiting the user's CHECKPOINT 0 decisions (§2). Inputs: the checkpoint's `config.json` and
safetensors header (HF cache `models--Qwen--Qwen3.5-0.8B`), transformers `models/qwen3_5/modeling_qwen3_5.py`, and
the Qwen4 port (`src/qwen4/`: `PLAN.md`, `PLAN_NEXT.md`, `RESEARCH.md`, `CODEBASE_MAP.md`, `NUMERICS.md`). When this
plan and the Python reference disagree, the reference wins.

**Approach in one line:** build Qwen3.5 out of the Qwen4 port's blocks, not out of the Qwen3 engine. Qwen4 was
built on the Qwen3.5 GDN layers, and its gated full attention, M-RoPE, MTP machinery, vision tower and server are
all the same family. Only `src/model.rs`'s generic infrastructure (loader, cuBLAS, hf_cache, CLI) is shared with Qwen3.

---

## 1. The model

`Qwen3_5ForConditionalGeneration`, `model_type` `qwen3_5` (text config `qwen3_5_text`), BF16 except where noted.

```
hidden 1024, layers 24 = 6 × [3 × GDN, 1 × full attention] (full at 3, 7, ..., 23), vocab 248320, tied embeddings
rms_norm_eps 1e-6, max_position_embeddings 262144
GDN:  16 qk heads, 16 v heads (1:1), dk = dv = 128, conv 4 (6144 channels), A_log f32 [16], norm f32 [128]
      in_proj_qkv [6144,1024], in_proj_z [2048,1024], in_proj_a/b [16,1024], out_proj [1024,2048]
attn: 8 q heads, 2 kv heads, head_dim 256, q_proj [4096,1024] = per head [q | gate], k/v [512,1024], o [1024,2048]
      q_norm/k_norm [256], sigmoid output gate, rope theta 1e7, partial 0.25 (64 dims),
      interleaved M-RoPE [11,11,10]
MLP:  dense SwiGLU 3584
MTP:  1 layer: fc [1024, 2048], pre_fc_norm_embedding, pre_fc_norm_hidden, full-attention layer + dense MLP, norm
ViT:  depth 12, hidden 768, 12 heads (head dim 64), MLP 3072, gelu_tanh, patch 16, temporal 2, merge 2,
      pos_embed 2304, out 1024, no deepstack
```

Facts I verified in `modeling_qwen3_5.py` (they differ from what you might assume):
- `Qwen3_5RMSNorm` (layer norms, final norm, q/k norm): `x̂ · (1 + w)` in f32, weights initialized to zero.
  Fold the +1 at load, as `qwen4/weights.rs` already does for q/k norm.
- `Qwen3_5RMSNormGated` (GDN output norm): `w · x̂ · silu(z)`. There is **no +1**, the gate is **silu** (Qwen4's is
  sigmoid), and the norm is applied before the gate.
- GDN grouping: each qk head serves `v_heads / qk_heads` consecutive v heads (`repeat_interleave`), so v head j
  uses qk head `j / ratio`. Qwen4's kernels hard-code ratio 2 ("qk head j / 2"); the 0.8B needs ratio 1.
- Attention: `q_proj` is split per head into `[q | gate]`, the same layout as Qwen4's QSA (`QSA_*` rows).
  Output is `attn · sigmoid(gate)`.
- Decoder layer: pre-norm, `x += mixer(norm(x)); x += mlp(norm(x))`. No hyper-connections, PLE or MoE.

Still to verify (Phase 0): the MTP head isn't in transformers. Read vLLM `qwen3_5_mtp.py` / `qwen3_next_mtp.py`.
Expected: `fc(cat[pre_fc_norm_embedding(embed(x_{p+1})), pre_fc_norm_hidden(H_p)])` → layer → `mtp.norm` → shared
lm_head. To confirm: the concat order, and whether `H_p` is taken before the final norm.

Size per decode token (Q8_0 dense, 1.0625 B/param): GDN layers 18 × 21.5M, attention layers 6 × 18.4M, tied lm_head
254M, about 752M params ≈ **0.80 GB/token**, so the RTX 5090 bandwidth roof is ≈ 2,200 t/s (f16 weights: ≈ 1.5 GB, ≈
1,200 t/s). GDN state is 1 MiB/layer f32. The real limit will be launches: about 24 layers × ~10 kernels.

---

## 2. Decisions for the user (CHECKPOINT 0)

### (a) Code layout. Recommend: shared blocks + a separate `Qwen35Engine`.
- New `src/qwen35/` with `config.rs`, `weights.rs`, `engine.rs` (forward loop, caches, graphs), `norm.rs`,
  `mlp.rs`, `mtp.rs`.
- It calls Qwen4's `dense`, `gdn`/`gdn_wy`/`gdn_ring`, the dense core of `qsa`/`qsa_fa`, `sample*`, `draft_policy`,
  `engine_spec`/`engine_verify` machinery and `vision_encoder`, after Phase R makes them size-generic.
- Qwen4's engine and server worker stay as they are (matching Qwen4 decision (d): separate paths, no trait).
- Rejected: forking whole files (two copies of GDN/WY to keep in sync); folding Qwen3.5 into `Qwen4Engine` (an HC/
  engram/MoE engine with every feature switched off is harder to read and to make fast).

### (b) Size mechanism. Recommend the middle path.
- **Host side** (buffer sizes, row offsets, scratch math, grids, loop bounds) becomes a runtime `Dims` struct read
  from `config.json`.
- **In-kernel tile shapes** stay const generics, chosen at launch from a small set (`match dims.hidden { 1024 => …,
  2048 => … }`). Qwen4 keeps exactly its current kernel variants.
- Why not the extremes:
  - Everything runtime: one engine for the whole family, but it touches tuned Qwen4 kernels, loses compile-time
    divisibility/bounds facts, adds JIT variants, and every changed kernel needs Qwen4 re-gated.
  - Everything const (`trait Dims { const HIDDEN … }`, engine generic over it): Qwen4 codegen is untouched and the
    compiler finds every size assumption. But each size monomorphizes the whole engine (build time, binary size),
    derived consts in `#[cutile::module]` signatures may not work with the macros (untested), and it still needs
    runtime branches for the structural differences (norms vs HC, MTP shape, tied lm_head).

### (c) Dense weight format. Recommend Q8_0 (as Qwen4), f16 opt-in.
- Q8_0 halves bytes per token. Qwen4/Inkling found Q8_0 q/k/v/o is most of grout's KL.
- On a 0.8B model, f16 (1.5 GB) is affordable and may matter more for quality. Measure both at CHECKPOINT A:
  `GROUT_QWEN35_DENSE=f16|q8`.
- Small tensors stay as Qwen4 does: norms, `A_log`, `dt_bias`, conv f32; `in_proj_a/b` f16.

### (d) Scope. Recommend 0.8B first, with dims generic enough for the dense family.
- Basic milestone: 0.8B only.
- Phase R generalizes the GDN head ratio and hidden size, so 2B/4B/9B/27B should need only a config check. Those
  configs are not read yet; Phase 0 fetches their headers.
- The 35B-A3B MoE (Qwen4 minus HC/engram/QSA plus MoE) is out of scope.

---

## 3. Phases, gates, checkpoints

Conventions: as `src/qwen4/PLAN.md` §3. In short:
- jj workspaces per agent, changes described `qwen35 P<n> <area>: …`, no bookmarks.
- Build outside the GPU lock; run under `gpu-run -m … -M …`.
- Python under `systemd-run --user --scope -q -p MemoryMax=<N>G -p MemorySwapMax=0`.
- Big outputs go under `/home/jason/src/hf_models/`, never `/tmp`.
- cuTile rules: f32 length scalars, ping-pong read+written tensors, fresh `ExecutionContext` per chunk.
- Kill poll loops before finishing. Tell subagents the memory-guard rule.

### Phase 0: references and inventory (~0.5 day, no engine code)
1. Copy the checkpoint into `/home/jason/src/hf_models/qwen3_5_0_8b/` (or point `--model` at the HF cache).
2. `scripts/qwen35_reference.py` (uv, PEP 723, transformers `Qwen3_5ForConditionalGeneration`, fp32). It dumps ids,
   per-layer hidden states, GDN state after the prompt, and logits for the reference prompts. The fp32 model is
   ~3.2 GB, so `MemoryMax=12G` and a CPU run is fine; `--device cuda` is optional under `gpu-run`.
3. `scripts/qwen35_kld_reference.py`: fp32 top-k teacher-forced reference (fork `qwen4_kld_reference.py`).
   `--emulate q8` gives the attribution reference.
4. Resolve the MTP questions (§1) from vLLM / SGLang source. Record the exact formula in `src/qwen35/REFERENCE.md`.
5. **Kernel size audit** (input to Phase R). For every Qwen4 kernel the port will use, list each compile-time
   dependence on `HIDDEN`, `NUM_HEADS`, `GDN_V_HEADS`, `GDN_V_HEADS / GDN_QK_HEADS`, `GDN_QKV`, `*_PROJ_ROWS`, `VOCAB`
   and the vision constants.
   - Classify each as host-only, grid/loop bound (cheap to make runtime), or tile shape (needs a const variant).
   - Known tile-shape cases: `gdn_scan<BV>`, the WY 64×64 chunks, `norm_rope_256`, `int8_encode [R, 256]`,
     `rms_rows<BT, W>`, and the vision `LN_BC` / FMHA tiles.
   - Output: a table in `src/qwen35/PORT_MAP.md`.

### Phase R: size-generic Qwen4 blocks, no behaviour change (~1-2 days; one agent; gates everything after)
- Add `Dims` (runtime) and thread it through the host code of `dense`, `gdn*`, `qsa*` (dense path), `sample*`,
  `vision*` and the MTP/spec machinery. Qwen4 builds `Dims` from its own constants; its config validation stays.
- GDN head ratio becomes a parameter. The `j / 2` index becomes `j / ratio` in `gdn.rs` and `gdn_wy.rs`, as a
  runtime scalar or a const variant per the audit. Add a `GateAct { Sigmoid, Silu }` switch to the gated-norm epilogue.
- Add a const tile variant wherever the audit found a shape tied to hidden 2048 or 16 heads.
- **Gate R** (all three must pass):
  - Qwen4 `--deterministic` output is byte-identical before/after on the reference prompts (greedy and T=1 seeded,
    with and without MTP, plus one image prompt).
  - All `tests/qwen4_*` pass.
  - ABBA decode and prefill benchmarks against the untouched build are within noise (`bench-clean-baseline`).
- Any measurable Qwen4 slowdown blocks the merge: move that size back to a const.

### Phase 1: Qwen3.5 text forward, eager (~2 days; agents A (GDN + norms) and B (attention + MLP + loader) in parallel after R)
1. `config.rs`: parse `text_config`. Validate what the kernels support: GDN dk = dv = 128, `head_dim` 256, partial
   rotary 64, M-RoPE sections summing to 32, interleave 4, conv 4, `v_heads % qk_heads == 0`. No hard equality to
   0.8B sizes.
2. `weights.rs`: BF16 → Q8_0 on the GPU (Qwen4's `load_bf16_to_q8`) for:
   - GDN `in_proj_qkv | z | b | a` fused (Qwen4 layout, `Dims` offsets) and `out_proj`;
   - attention `q|gate | k | v` fused and `o`;
   - MLP `gate|up` fused and `down`;
   - the embedding (tied lm_head = the same Q8_0 rows; the embed gather reads Q8_0 or keeps an f16 copy, decide
     by measurement).
   Norms f32 with +1 folded. **Not** the GDN `norm.weight`, which has no +1.
3. `norm.rs`: fused `add + rms(1+w)` (residual add and next pre-norm in one kernel, f32 residual), and the final norm.
   Kernel unit tests against a host reference.
4. GDN layer: Qwen4 `gdn` with ratio 1 and silu gate. Prefill uses chunked WY (from Qwen4), decode the scan.
5. Attention layer: Qwen4 QSA in forced dense mode with no indexer weights (`Selection::Dense`, no indexer buffers
   allocated), 8 heads. f16 K/V to start; Qwen4's int8/NVFP4 KV formats are later options. Text positions use M-RoPE
   with T = H = W = position.
6. MLP: SwiGLU via `linear_q8` + the shared-expert activation kernel.
7. `main.rs` arm for `qwen3_5` / `qwen3_5_text`: greedy and sampled CLI generation.
- **Gate 1a:** layer-by-layer hidden states vs the fp32 reference (Phase 0 dumps) within the Qwen4 tolerances; GDN
  state after the prompt matches.
- **Gate 1b:** teacher-forced KL vs the emulated (`--emulate q8`) reference at the chunk-split noise floor
  (`NUMERICS.md` method; run grout-vs-grout at two chunk sizes as the noise control). Top-1 agreement reported.
- **CHECKPOINT A (user):** KL vs true fp32 for Q8_0 vs f16 dense → decision (c). First eager t/s.

### Phase 2: fast decode and prefill (~2-3 days)
- Reuse Qwen4 Phase N infrastructure: device `StepParams`, CUDA graph per decode step, PDL, fresh contexts.
- Fused glue where it pays: `add + rms` into the next projection's prologue; GDN prep/conv; norm + rope + KV write.
  SIMT GEMVs (`GROUT_QWEN4_SIMT_GEMV` path) generalized to K = 1024 / 2048 / 3584.
- lm_head is ~1/3 of the bytes per token: test the Qwen4 hot-vocab path (`hot_vocab.bits`, same vocabulary) for
  drafting only; the target keeps the full lm_head.
- Prefill: chunk 2048 default; cuBLAS f32-acc for the dense GEMMs (Inkling/Qwen4 finding); GDN chunked WY.
- Baselines first (same card, same prompts): llama.cpp (Q8_0 GGUF) and vLLM/SGLang if they run Qwen3.5 on sm_120.
  **Targets set at CHECKPOINT B from those baselines and the roofline (§1)**, not before.
- **Gate 2:** graph decode output byte-identical to eager under `--deterministic`; KL unchanged; ABBA numbers
  recorded in `src/qwen35/TODO.md`.

### Phase 3: MTP speculative decoding (~2 days)
- `qwen35/mtp.rs`: the 0.8B MTP layer (fc over the concat, one full-attention layer with its own KV, dense MLP,
  `mtp.norm`, shared lm_head), behind the same runtime API as `qwen4::mtp` (`set_rows`, `extend`, `draft`).
  The spec loop, verify, rejection sampling and draft policy come from Qwen4 unchanged.
- Re-measure the draft-policy cost table for this model (`FIXED_MS` in `draft_policy.rs` is per model).
- **Gate 3:** `--deterministic` greedy MTP output equals plain greedy; T=1 distribution test (`*_spec_dist` + chi²);
  speedup ≥ 1.0x on prose and reported on code/chat. On a launch-bound 0.8B, verify-row cost may dominate; if
  MTP never wins, it ships off by default.

### Phase 4: vision (~1 day)
- `vision_encoder.rs` with `Dims` (depth 12, hidden 768, 12 heads × 64, MLP 3072, out 1024). `HPAD` 128 pads head
  dim 64; measure whether a 64-wide FMHA variant is worth it.
- Image token placement, M-RoPE T/H/W positions and the MTP image-row rule reuse `engine_vision.rs` logic.
- **Gate 4:** vision tower output vs `qwen4_vision_reference.py` adapted for Qwen3.5; image-prompt KL within 2×
  chunk noise.

### Phase 5: server (~1 day)
- `grout-server` arm for `qwen3_5`, a Qwen3.5 worker on the Qwen4 worker's structure (prefix snapshots of GDN state +
  KV come with it if the snapshot code took `Dims` in Phase R).
- Chat encoding: Qwen3.5 ships a Jinja template with `enable_thinking`, `<think>`, `<tool_call>` /
  `<function=…>` / `<parameter=…>`. Tool-call parsing reuses `server/qwen_parse.rs`. The encoder is either a
  native port (like `qwen_chat.rs`) or the existing Jinja path in `server/template.rs`.
  Golden test: `scripts/chat_template_reference.py` cases for Qwen3.5 → `testdata/`.
- **Gate 5:** golden chat encodings match id for id; end-to-end session with pi (memory `grout-server-pi`).
- JIT seed script and `jit_seed.json` for the Qwen3.5 shapes (memory `cutile-jit-warmup-cost`).

### Later (not planned in detail)
- The other dense sizes (2B/4B/9B/27B): config check + KL gate per size; new const tile variants if the audit says so.
- int8 / NVFP4 KV for the 6 attention layers (Qwen3.5 was not QAT'd for NVFP4 KV, unlike Qwen4; measure KL first).
- Qwen3.5-35B-A3B (MoE): Qwen4's MoE kernels with the Qwen3.5 residual/norms.

---

## 4. Testing

- Kernel tests: `tests/qwen35_norm.rs` (add + rms(1+w), final norm), GDN ratio-1 + silu cases added to
  `tests/qwen4_gdn.rs`, the dense attention path without an indexer added to `tests/qwen4_qsa.rs`.
- Model tests (`--ignored --test-threads 1`, need the checkpoint): `tests/qwen35_reference.rs` (Gate 1a),
  `tests/qwen35_engine.rs` (prefill/decode consistency, resume, deterministic graphs), `tests/qwen35_mtp.rs`.
- Accuracy: `examples/qwen35_kld.rs` (fork `qwen4_kld.rs`), modes prefill / decode / verify, `--chunk N`.
- Benchmarks: `qwen35_bench` mirroring `inkling_bench` (`-p/-n/-d`, `--agentic`).
- `src/qwen35/TODO.md` holds measured numbers and open work, as Qwen4's.

---

## 5. Risks

| risk | effect | mitigation |
|---|---|---|
| Phase R slows Qwen4 (lost const-folding, changed tile choice) | regressions in a tuned engine | Gate R: byte-identical + ABBA; keep any size that regresses as a const variant |
| GDN ratio hard-coded beyond `j / 2` (WY scaling constants, smem/tile layouts sized for 32 v heads) | wrong GDN output at ratio 1 | Phase 0 audit; Gate 1a compares GDN state directly |
| Norm convention mix-up (+1 on layer norms, none on the GDN gated norm) | silent quality loss, not garbage | unit tests per norm; Gate 1a per layer |
| Small model is launch-bound; Qwen4 kernels sized for wider rows under-fill 170 SMs at K = 1024 | low t/s vs llama.cpp | Phase 2 baseline first; SIMT GEMV variants; graph branches |
| MTP formula differs from the guess (concat order, pre/post final norm) | low acceptance, no error | Phase 0 reads vLLM; `qwen35_mtp` test vs a reference dump of MTP logits |
| Hidden-size tile variants increase JIT warmup | slow server start | JIT seed per model; prewarm (`jit_prewarm.rs`) |
| Q8_0 tied embedding used for both gather and lm_head changes the embedding KL | quality | measure at CHECKPOINT A; keep an f16 embed table (0.5 GB) if needed |

---

## 6. Sequencing

```
P0 (lead)  ──► R (one agent, Gate R) ──► P1 A ∥ B ──► CHECKPOINT A ──► P2 ──► CHECKPOINT B ──► P3 ∥ P4 ──► P5
```
Phase 0's reference script and KL reference can start immediately; the audit (P0.5) gates R. P3 (MTP) and P4
(vision) are independent after P2. Estimated total: 9-12 working days of agent time.
