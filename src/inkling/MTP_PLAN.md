# Inkling-2-Mini MTP (DSpark speculative decoding) — implementation handoff

Goal: faster **single-user greedy decode** in grout's Inkling engine (`src/inkling/`) using the
checkpoint's own draft head (`mtp.safetensors`). The acceptance rate is assumed good enough, so
skip any offline acceptance study. Measure it end to end once the drafter runs.

## 0. Before you start

- **Workspace:** jj workspace `mtp` at `/home/jason/src/grout-mtp`. Its parent is `1f2e565`. A newer
  Inkling commit is on `default@`'s parent: `vuyyyyvw` "Inkling: split-K decode attention,
  llama-bench-style inkling_bench". It adds `benchmarks/src/bin/inkling_bench.rs` and
  `src/inkling/PERF_TODO.md`, and it touches `engine.rs`/`kernels.rs`. **Rebase onto it first**
  (`jj rebase -s @ -d vuyyyyvw`) so you build on the current engine. Read `PERF_TODO.md` too.
- **GPU:** an RTX 5090 (32 GB) shared with other agents. **Wrap every GPU command in
  `flock /tmp/gpu.lock …`.** The host has 31 GB RAM.
- **Model:** `../hf_models/inkling_2_mini`. `mtp.safetensors` (0.6 GiB) is **not downloaded** yet:
  `hf download thinkingmachines/Inkling-2-Mini mtp.safetensors --local-dir ../hf_models/inkling_2_mini`
- **Eager slowdown bug:** eager (non-CUDA-graph) forwards get up to ~10× slower over a process's
  lifetime. In one process, eager t=1 went 27→288 ms; graph decode only went 13→16 ms. Benchmark
  eager or prefill paths in **fresh processes**. `examples/inkling_step_bench.rs` (uncommitted, in
  this workspace) is the tool that showed it.
- **Memory notes:** `~/.claude/projects/-home-jason-src-grout/memory/` has `inkling-validation.md`
  (reference script, precision gates, cuTile 0.5 pitfalls: annotate every tile type, and masked
  rank-2 loads with a scalar pad don't compile, so use `None` plus `select`) and
  `inkling-mtp-dspark.md`.

## 1. What the MTP head is

It is **not** DeepSeek-style chained MTP. It is a **DSpark/DFlare block drafter**. Each draft round
makes 7 draft tokens in **one** forward of 3 small dense layers, followed by a cheap sequential
"Markov" (GRU-like) correction.

`config.json` → `mtp_config`: hidden 2304, 3 layers, 24 query heads / 8 KV heads, head_dim 128,
SwiGLU intermediate 9216, rms_eps 1e-6, `rope_theta` 1e6, `local_layer_ids` [0, 2], sliding window
1024, `block_size` 8, `markov_rank` 256, `markov_head_type` "rnn_hidden",
`target_layer_ids` [5, 23, 41, 48].

Tensors in `mtp.safetensors`, all bf16, no prefix:

| name | shape |
|---|---|
| `fuse_weight` | [4, 4]: rows = draft layers 0..2 plus the Markov head; cols = taps |
| `mask_embed` | [2304] |
| `norm.weight` | [2304] (final draft norm) |
| `layers.{i}.{input_layernorm,post_attention_layernorm,dflare_norm}.weight` | [2304] |
| `layers.{i}.self_attn.{q_proj [3072,2304], k_proj, v_proj, k_proj_ctx, v_proj_ctx [1024,2304], o_proj [2304,3072]}` | |
| `layers.{i}.self_attn.{q_norm, k_norm, k_norm_ctx}.weight` | [128] |
| `layers.{i}.mlp.{gate_proj, up_proj [9216,2304], down_proj [2304,9216]}` | |
| `markov_head.markov_w1.weight` | [201024, 256] (embedding of the previous token) |
| `markov_head.rnn_proj.{weight [768, 5120], bias [768]}` | |
| `markov_head.hidden_out.{weight [2304, 256], bias [2304]}` | |
| `markov_head.dflare_norm.weight` | [2304] |

The drafter has **no** embedding or LM head of its own. It shares the target's `embed`,
`embed_norm`, and unembed.

### 1.1 Target features ("taps")

`target_layer_ids` are **layer visits**: 48 visits, loop passes counted, in the order grout's
`forward_body` runs them.

- Visits 5, 23, 41: the **running partial-block hidden state at that visit's input** (vLLM:
  `stack[num_blocks]` before the layer runs). Visit 5 = layer 5 pass 0, visit 23 = layer 11 pass 1,
  visit 41 = layer 17 pass 2. None of them are block boundaries, so this should be grout's `h` slot
  on entry to that `layer()` call, i.e. `hidden_dump[visit]`. **Verify this** against vLLM's
  `nvidia/loop.py`.
- Tap 48: the target's **final-norm output** (final depth attention, then `final_norm`), i.e. the
  vector fed to the unembed.

You need these 4×H vectors for **every** token the target processes: prefill chunks and every
verify position.

### 1.2 Mixing

`alpha = softmax(fuse_weight.float(), dim=-1)`, precomputed once.
`mix_r(taps) = RMSNorm(Σ_j alpha[r, j] · tap_j, w = <norm r>)`, with fp32 math. Row r = 0..2
uses `layers.r.dflare_norm`. Row 3 uses `markov_head.dflare_norm` and produces `f_rnn`.

### 1.3 Draft caches (persistent, per draft layer)

For each committed position q with taps:

- `c = mix_i(taps_q)`
- `K = RoPE(RMSNorm_head(c @ k_proj_ctxᵀ, k_norm_ctx), q)`
- `V = c @ v_proj_ctxᵀ` (V gets no norm)

Store K/V at position q. Layer 1 is global and needs every position. Layers 0 and 2 only ever
read the 1024 positions before the block, so a full-length cache is simplest: 3 × 2 × [8, max_seq,
128] f16, about 100 MB at 8K.

### 1.4 Draft forward (one block)

The anchor `a` is the last committed token, at position p. The context covers positions `< p`.

1. `x[0] = embed_norm(embed[a])` (the target's embedding and its `embed_norm`; Basalt and vLLM agree
   on this). `x[1..8] = mask_embed`. Block positions are p..p+7.
2. For each of the 3 layers (pre-norm residual):
   - `y = RMSNorm(x, input_layernorm)`
   - `q, k, v = y @ {q,k,v}_projᵀ`. Apply per-head RMSNorm to q (`q_norm`) and k (`k_norm`); the
     reference rounds these to bf16. Then neox RoPE with theta 1e6 at the absolute positions.
   - Attention is scaled by `1/sqrt(128)`, with **no causal mask inside the block** (bidirectional).
     Each query sees the 8 block keys plus the context keys. Global layer: every context key
     `< p`. Local layers: the `sliding_window_size` (1024) positions before p.
   - `x += o_proj(attn)`, then `x += down(silu(gate(z)) * up(z))` with
     `z = RMSNorm(x, post_attention_layernorm)`.
3. `hN = RMSNorm(x, norm)`.

The block's own K/V are scratch: vLLM writes them into the cache slots p..p+7, and the real
context K/V overwrite those slots after commit.

### 1.5 Markov head (7 sequential steps)

Rows 1..7 of `hN` (the mask positions) predict tokens p+1..p+7. Each position predicts the token
*at its own position*, not the next one. **Confirm the row indexing** against vLLM
`speculator.py` (`sample_indices`) and Basalt `src/models/inkling2/dspark.cpp`.

- `base_i = hN[i] @ unembedᵀ` (bf16 GEMM in the reference). One GEMM covers all 7 rows.
- `f_rnn = mix_3(taps at position p-1)`, the last committed row before the anchor.
- `ctx_i = rnn_proj.bias + rnn_proj.weight[:, 512:] @ [hN[i] ; f_rnn]` (fp32), for all i at once.
- Fold, precomputed at load: `Wf = unembed @ hidden_out.weight` ([V, 256]),
  `bf = unembed @ hidden_out.bias` ([V]). Compute these on the GPU with cuBLAS and store them in
  f16/f32. There are about 100 MB extra.
- The state starts as `s = 0` (256), and `prev = a`. For i = 1..7:
  - `raw = ctx_i + rnn_proj.weight[:, :512] @ [s ; markov_w1[prev]]` (fp32)
  - `g = sigmoid(raw[0:256])`, `c = tanh(raw[256:512])`, `o = raw[512:768]`. The reference rounds
    each step to bf16; see `markov_gate` in vLLM's `ops/dspark.py`.
  - `s = g·s + (1-g)·c`, `latent = tanh(o)`
  - `logits = 30 · tanh(bf16(base_i + Wf @ latent + bf) / 30)` (final_logit_softcapping = 30)
  - `prev = draft_i = argmax(logits[:unpadded_vocab])`

Keep `prev` on the device so the whole draft can be CUDA-graph captured. Every step reads all of
`Wf` (~100 MB), so these 7 GEMVs are a large part of the draft's cost.

### 1.6 Speculative loop (greedy)

```
prefill(prompt)                       # also capture taps -> write draft ctx K/V for 0..n-1
anchor = argmax(prefill logits), p = n
loop:
  d[1..7] = draft(anchor, p)          # f_rnn from taps at p-1
  L[0..7] = target.verify([anchor, d1..d7], positions p..p+7)   # logits for all 8 rows; pos NOT advanced
  k = largest k with d_j == argmax(L[j-1]) for all j <= k        # 0..7
  bonus = argmax(L[k])
  target.commit(k+1)                  # pos += k+1, conv states rolled to snapshot k
  write draft ctx K/V for positions p..p+k from verify taps rows 0..k
  emit d1..dk, bonus                  # the anchor was emitted in the previous round
  anchor = bonus, p += k+1
```

EOS can land inside the accepted run, and `max_new_tokens` can be reached mid-round. Truncate the
output in both cases. Sampling (rejection sampling with the draft probabilities) is **out of
scope**. Run MTP only when sampling is off; the CLI is greedy unless `--sample` is passed.

## 2. Target-side work (`engine.rs`, `kernels.rs`), the main risk

The target's state per (layer, pass) cache slot (48 of them) is:

- **KV caches** `[NUM_KV_HEADS, max_seq, HEAD_DIM]`, full length. Rollback needs nothing: don't
  advance `pos`, and rejected rows get overwritten later.
- **Conv states**: `ConvStates {k, v, attn, mlp}`, ping-pong `[2]` by `parity`, each `[3, C]` (the
  last 3 inputs of a short conv). These are recurrent and **need rollback**.

Tasks:

1. **Tap capture.** Add a device buffer `taps [t_max, 4, H]` (f32, or f16 if you prefer). In
   `forward_body`, copy the `h` slot rows at visits 5, 23, 41 (for all t rows) and the final-norm
   output for all rows. Make this optional so plain decode doesn't pay for it.
2. **Final norm and unembed for all t rows** in verify mode. Today only the last row is normed (into
   `xin` as f16) and unembedded into `b.logits` (sized for one row). Verify needs `[8, vocab]`
   logits and a device-side argmax per row. Read back only the 8 argmax ids and the 7 draft ids.
3. **Conv-state snapshots.** In verify mode, record the conv state after each position (or keep the
   8 raw input rows per conv). `commit(k+1)` then writes the state after position k into the
   next-parity buffer and flips parity. There are 48 × 4 convs, so do it in one batched kernel (or a
   few), not 192 launches. `conv_state_update` and `kv_conv_cache` / `hidden_conv` are the places to
   look.
4. **`verify(tokens: &[u32; 8])` / `commit(n)` API.** Build it on `forward_body` at t=8.
   `upload_inputs` already reads the position from the device, and chunked prefill already handles
   `pos > 0`.
5. **Make verify graph-capturable.** At `t >= GROUPED_MOE_MIN_TOKENS` (= 8) the engine calls
   `group_assignments_by_expert`, which does a D2H copy, a host sort, an H2D copy and 2 syncs per
   layer. That is 48 host round-trips per verify, and it can't be captured. Either keep t=8 on the
   per-assignment GEMV path (raise the threshold, or make it a verify-mode switch) or sort on the
   device. Measure both: the GEMV path re-reads an expert once per assignment, while the grouped
   path reads each expert once.

Measured on 2026-11-22, before the split-K attention commit, ctx 512, fresh processes:

| | t=1 | t=8 |
|---|---|---|
| GPU busy per step | 11.2 ms | 21.0 ms (1.9×) |
| NVFP4 expert up+down | 3.3 ms | 10.7 ms |
| Attention | 1.1 ms | 2.4 ms |

Graph decode: 12.3 ms per step (~86 tok/s).

## 3. Draft-side work (new `src/inkling/dspark.rs`, kernels in `kernels.rs`)

- **Config** (`config.rs`): parse `mtp_config` (optional). Validate `markov_head_type ==
  "rnn_hidden"`, `block_size == 8`, the last tap == 48 == `num_cache_layers()`, and that hidden
  and head shapes match the constants.
- **Weights** (`weights.rs`): load `mtp.safetensors` if present. Fuse `qkv` and `gate|up` if that
  helps the GEMMs. Convert bf16 → f16 like the rest of the engine (check range). Precompute
  `alpha`, `Wf`, `bf`.
- **New kernels:**
  - tap-mix RMSNorm (4 taps, `alpha` row);
  - per-head RMSNorm + neox RoPE (for q/k and ctx-k; grout has no RoPE yet, because the target uses
    a relative bias);
  - block attention: 8 queries × (context keys + 8 block keys), GQA 3:1, optional window, no mask
    inside the block;
  - SiLU-and-multiply;
  - the Markov gate;
  - softcap + argmax over 200K;
  - the anchor/mask block embedding.

  The GEMMs go through the existing cuBLAS wrapper (`gemm_f16_f32out_raw`).
- **Draft entry points:** `write_ctx(taps, positions)` and `draft(anchor, p) -> [u32; 7]`, all
  device-side and capturable.
- **Generation:** add `generate_ids_speculative` (or a mode flag on `generate_ids`) and a CLI flag
  (e.g. `--mtp`) in `src/main.rs`, plus a counter for mean accepted tokens per round. Update the
  README: the download line currently says `mtp.safetensors` is not needed.

## 4. Validation

1. **Draft numerics vs torch.** Write `scripts/inkling_dspark_reference.py` (uv script): a
   plain-torch port of §1.2–1.5 that loads `mtp.safetensors` plus the target's
   embed/embed_norm/unembed. Feed it **grout's own taps**, dumped to safetensors, so the comparison
   isolates the draft kernels. Compare `hN`, the base logits, and the 7 drafted tokens. Running
   torch in fp32 gives the tight reference.
2. **Tap semantics.** The taps at visits 5/23/41 should equal grout's `hidden_dump` at those indices,
   which is already validated against transformers. Draft quality is a strong end-to-end check on
   top of that: wrong taps make acceptance collapse to about 0–1 tokens per round.
3. **Verify/commit consistency.** For a random accepted length k, `verify` + `commit(k+1)` followed
   by plain decode should produce the same logits as feeding those k+1 tokens with sequential
   `step`s, within tolerance and with argmax agreement. Exact equality is impossible because t=8 and
   t=1 take different kernel paths, and MoE routing near-ties (see `inkling-validation.md`) mean you
   should gate on argmax agreement and logit error, not exact sequences.
4. **End to end.** Compare greedy MTP output with plain greedy output on a few prompts. Expect them
   to match for a long prefix, then occasionally diverge because of the near-ties above. Report the
   mean accepted length and decode tok/s next to plain graph decode, using `inkling_bench` or the
   CLI under `flock`.

## 5. Suggested order

1. Rebase, download `mtp.safetensors`, then config and weight loading. Write the torch reference
   early.
2. Target: tap capture, all-row logits, verify/commit with conv snapshots. Test 3 above runs without
   any draft code.
3. Draft kernels and `draft()`, validated against the torch reference.
4. Eager speculative loop: measure acceptance and tok/s.
5. CUDA graphs for verify and draft, and the device-side MoE grouping. Then profile.

Performance reference: Basalt (a C++/CUDA Inkling engine) reports 264 → 347 tok/s on an RTX 5090
with DSpark, +30% over its already-fast plain decode. grout's plain decode is much slower, so the
relative gain here should be larger.

## 6. References (fetch with `gh api repos/<repo>/contents/<path> -H "Accept: application/vnd.github.raw"`)

- vLLM, the clearest math. Directory `vllm-project/vllm` `vllm/models/inkling2/`:
  - `nvidia/dspark.py`: model, Markov head, context K/V
  - `nvidia/ops/dspark.py`: exact rounding of mix_rmsnorm, qk_norm_rope, markov_gate, add_softcap
  - `speculator.py`: the f_rnn row and the sequential Markov sampling loop
  - `configs.py`: `Inkling2DSparkConfig`, tap semantics
  - `nvidia/loop.py`: where the taps are captured (`aux_hidden_state_layers`)
- SGLang: `sgl-project/sglang` `python/sglang/srt/models/inkling2_mtp.py`
- Basalt, the closest in spirit to grout (device-side, graph-captured): `jesdga95/basalt`
  `src/models/inkling2/dspark.cpp`, `src/models/inkling2/kernels/dspark.cu`,
  `include/basalt/models/inkling2/dspark_kernels.hpp`, `src/models/inkling2/kernels/dspark_parity.cpp`
- Also: ollama `mlxrunner/model/inkling2/draft.go`, modular `max/python/max/pipelines/architectures/inkling2/dspark.py`.
- transformers has **no** DSpark implementation, so `scripts/inkling_reference.py` can't produce
  draft references.
