# Qwen4 reference (workstream F)

Python ground truth for the Qwen4-35B-A3B port: what exists, where the files are, the exact semantics of each
dumped tensor, and what the reference taught us. Scripts: `scripts/qwen4_reference.py` (streaming fp32 forward,
op dumps, layerwise dumps, stock-transformers validation, MTP draft dumps, NVFP4-KV / bf16-GDN-state emulation), `scripts/qwen4_kld_reference.py` (KL references),
`scripts/qwen4_chat_reference.py` (tokenizer and chat goldens). Their docstrings repeat the formats.

## How the reference runs

- transformers **5.26.0** (`models/qwen4_moe`, the first release that has it), torch CPU, fp32 throughout.
- **Layer-major streaming.** One `Qwen4MoeTextDecoderLayer` at a time is built on the meta device and filled
  from safetensors slices (`load_state_dict(assign=True)`). The whole sequence goes through it with no cache, and
  then it is freed. Peak anonymous RSS is ~1.5 GB at 1.5K tokens, plus the fp32 lm_head (2 GB). File-backed RSS
  from the shard mmaps grows to ~12 GB but is reclaimable. Run under
  `systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 -- flock /tmp/ram.lock uv run ...`.
- Stock modules are used everywhere except in three places:
  - `StreamExperts` runs the stock expert loop but reads each hit expert from the mmap.
  - `MmapNgramTable` gathers the 16 rows per token from the 128 shards.
  - `qsa_chunked` is used only for T > 4096, where the stock eager path would build [16, T, T]. It is
    checked against the stock forward by `--selftest-qsa`.
- `--weights radixark`: experts are NVFP4, dequantized as e2m1 × e4m3 × `weight_scale_2` (fp32, low nibble
  first). The table is FP8 × `weight_scale`. Every other tensor is the original BF16.
  `--weights bf16`: the BF16 checkpoint (3D `gate_up_proj` / `down_proj`, bf16 table).
- `--emulate q8,f16` rounds weights the way grout stores them. Q8_0 is bit-exact with
  `inkling::weights::quantize_q8_0`: blocks of 32 along K, `d = f16(amax/127)`, and round half away from zero
  like Rust's `f32::round` (torch rounds half to even). It covers GDN in_proj_qkv/z/b/a and out_proj, QSA
  q/k/v/o, the HC down/up/inject weights (final mixer included), the shared expert and lm_head. f16 covers the
  router, shared_expert_gate, indexer index_qk_proj, PLE key/value and embed. Norms, convs, A_log and dt_bias
  stay exact. Activations are never rounded, including the gathered n-gram rows (grout stores them as f16).
  - **"Emulated reference"** = `--weights radixark --emulate q8,f16`. Use it for G2-G4.
  - **"BF16 reference"** = `--weights bf16`. Use it for G5.

## Files (`/home/jason/src/hf_models/qwen4_ref/`, `/home/jason/src/hf_models/kld/`)

| path | what |
|---|---|
| `ops_wt1538_emu/` | op dumps, emulated, 1538 tokens of wikitext-2 test (offset 0). Id 1000 is replaced by `<|endoftext|>` to exercise the PLE boundary rule. T % 4 = 2 |
| `ops_code3072_emu/` | op dumps, emulated, 3072 tokens of `corpora/grout_code.txt`. Crosses the dense limit: rows with count ≥ 2052 select only 512 of up to 768 groups. T % 4 = 0, so the last row closes a group |
| `x_wt1538_emu.safetensors` | layerwise X at sampled positions, same prompt as `ops_wt1538_emu` |
| `x_*_4k_emu.safetensors` | layerwise X at 4K (from the KL runs) |
| `../kld/qwen4_*_k256.safetensors` | KL references (`inkling_kld` format) |
| `mtp_{wt,code}1536_emu/` | MTP dumps (format below): 1536-token prompt + 64-token greedy rollout, emulated, BF16 MTP experts |
| `mtp_{wt,code}1536_emu_x{nvfp4,q8}/` | same tokens and trunk, MTP experts quantized at load (NVFP4 / Q8_0); no `*_m16` |
| `mtp_code3072_emu/` | MTP dumps on 3072 code tokens + 32 rollout: sparse QSA selection in the MTP layer |
| `src_refs/` | SGLang / vLLM / llama.cpp source files the MTP and NVFP4-KV ports were checked against (fetched 2026-12-05) |
| `logs/` | every run's log; `run_p1.sh` .. `run_p5.sh` are the batches (p4 = K.3/K.4 KL refs, p5 = MTP dumps) |

### Op dump format (`ops_*/`)

`index.json` lists each file's tensors (shape, dtype) and the run settings: weights, emulation, T, source,
offset, the transformers/torch versions, and `range_stats` (per-layer max |·|). All tensors are row-major and
little-endian. Floats are f32, ids are i64 and `sel` is i32. Row t is position t, and there is one sequence
starting at position 0 (no BOS is added). Load them with the `safetensors` crate.

`meta.safetensors`:
- `input_ids [T]`: the exact ids that were run.
- `final.m [T,2048]`: output of the final hyper-connection mixer (the model's "final norm"), i.e. the lm_head input.
- `logits_last [248320]`: lm_head(final.m[T-1]).

`L{l}.safetensors` for l ∈ {0,1,2,3,4,7,38,39} (QSA layers: 3, 7, 39):

| tensor | shape | meaning |
|---|---|---|
| `X_in` | [T,8192] | residual entering layer l. Stream s is columns [2048s, 2048s+2048). At l=1 this is before the PLE |
| `attn.m` | [T,2048] | attn-side HC mixer output `mean_s σ(up(silu(down(xn)/4)))_s · xn_s`, with xn the grouped RMSNorm of X (after the PLE at l=1). This is the GDN/QSA block input; grout stores it as f16 |
| `attn.inj` | [T,4] | `2·σ(W_inject(xn)/4)`, the per-stream injection weight, in (0, 2) |
| `attn.y` | [T,2048] | block output: GDN after `out_proj` or QSA after `o_proj`, computed from the f32 `attn.m` |
| `attn.y_m16` | [T,2048] | the same block on `f16(attn.m)` (all T rows, so QSA's K/V come from f16 inputs too). **G2 should compare grout's y with this**, see the findings |
| `mlp.m` / `mlp.inj` / `mlp.y` / `mlp.y_m16` | | the same for the MoE half. The mixer input is X_mid = X_attn_in + attn.inj ⊗ attn.y; `mlp.y` = routed + σ(shared_gate)·shared |
| `X_out` | [T,8192] | X_mid + mlp.inj ⊗ mlp.y. Equal to the next layer's `X_in` (checked bitwise) |
| `sel` (QSA) | [T,512] i32 | for each query row, the group ids picked by the indexer's top-k, ascending and padded with -1. Group g covers tokens 4g..4g+3. Valid entries = min(⌊(t+1)/4⌋, 512). The ≤3-token tail of the query's own incomplete group is always attended and is **not** listed |
| `ple.rows` (l=1) | [T,16] i64 | global n-gram table rows, head offset included. Heads 0-7 are bigram, 8-15 trigram. Row r is shard r // 1250028, local row r % 1250028 |
| `ple.emb` (l=1) | [T,2048] | the 16 gathered rows (fp8 × scale for radixark), concatenated in head order |
| `ple.out` (l=1) | [T,8192] | PLE output. The attn mixer at l=1 sees X_in + ple.out |

### Layerwise format (`x_*.safetensors`)

- `X.{l}` [P,8192] for l = 0..39: X_out of layer l at `positions`.
- `positions` [P] i64: 64 evenly spaced positions in [0, T-65], plus the last 64 (P ≤ 128).
- `final.m` [P,2048] and `input_ids` [T].
- The safetensors metadata holds the settings.

### KL reference format (`kld/qwen4_*.safetensors`)

The same as Inkling's, so `examples/inkling_kld.rs`'s reader works unchanged:
- `input_ids` [T] i64
- `topk_ids` [T,k] i32
- `topk_logprobs` [T,k] f32
- `tail_mass` [T] f32
- `next_logprob` [T-1] f32

The corpus is tokenized raw and run as one no-cache sequence, so there is no reference chunking noise. The
metadata holds the settings and `range_stats`.

## Validation of the streaming driver (PLAN risk #1)

`--validate-hf N` builds the whole stock `Qwen4MoeForCausalLM` on the meta device, with per-layer lazy weights
(pre/post forward hooks). It runs the stock no-cache forward and stock `model.generate` (greedy, `DynamicCache`)
and compares both with the layer-major driver. All runs used `--weights radixark` with no emulation, in fp32. Logs
are in `qwen4_ref/logs/validate_*.log` and `dbg_decode_diff16.log`.

| prompt | prefill: driver vs stock no-cache | stock generate vs driver teacher-forced |
|---|---|---|
| wikitext 512 tok (`<|endoftext|>` at 200), 16 steps | all 40 layers bitwise equal; logits max rel 4.8e-7 | 14/16 argmax; 2 steps flip (see below) |
| code 512 tok, 16 steps | bitwise; logits 5.8e-7 | 16/16, max rel 2.4e-6, max KL 9e-8 |
| chat 42 tok (thinking prompt), 32 steps | bitwise (logits too) | 32/32, max rel 2.0e-6, max KL 1.1e-7 |

The stock `generate` output is coherent. For wikitext it continues `… Tang era poet, Bai J…`. For the chat
prompt it writes `The user wants a short Python function for the n-th Fibonacci number…`.

The two wikitext flips are not a decode-path difference. A teacher-forced stock cached decode of the same 16
tokens matches the driver at **every layer of every step** to ≤ 2e-6 rel (KL ≤ 3e-7, `dbg/decode_diff.py`). That
covers recurrent GDN, conv states, PLE conv and n-gram context, and indexer compression with cache. The flips
came from the validation's driver run at T=527 instead of 528: a different BLAS shape, i.e. the routing near-tie
of finding 1. Conclusions:
- prefill glue, final mixer, masks and PLE timing are exactly the stock model's;
- the stock cached decode path equals the no-cache path to fp32 noise;
- the reference has no prefill/decode semantic difference that grout must mirror.

`--selftest-qsa` checks `qsa_chunked` (used for T > 4096) against the stock QSA forward on layer 3 of the 3072-token
code prompt. The output `y` and every row of `sel` are bitwise identical (rel-L2 0.0).

## Findings

1. **Routing near-ties at fp32 noise level.** I ran the same 12-token prefix as part of a 12-token and a
   15-token sequence. The only difference is BLAS shape, and through layer 19 the gap is 1e-7..1e-6. At layer 20
   one token's experts flip, which gives 4-8% rel-L2 on that token's residual and logit KL up to 1.5e-2 for the
   rest of the network. As with Inkling, gate on per-token medians and KL, never on max or aggregate hidden
   error, and never on free-running greedy text.
2. **f16 rounding of the block input flips routing.** Over all rows, rel-L2(`mlp.y`, `mlp.y_m16`) is
   1.5e-4..5.5e-3, above G2's 3e-3 on most layers. That comes from rows whose top-8 changes. For attention
   (`attn.y` vs `attn.y_m16`) it is only 0.9-2.5e-4. For G2:
   - compare against `*.y_m16`;
   - for MoE, take the per-row median, or drop rows whose top-8 differs (recompute the router from `mlp.m`).
3. **QSA self-visibility (RESEARCH §12.3), confirmed in code.** Each query's tail is
   `4⌊c/4⌋ + {0,1,2}` restricted to `< c` (c = t+1), so it is empty when the query closes a group. That group
   then competes in the top-k. In `ops_code3072_emu` the last row closes group 767 and picks it in layers 3,
   7 and 39.
4. **Sparse selection shape** (3072-token code prompt): group 0 is picked by every sparse row in every QSA
   layer (an attention sink). About 15.7 of the newest 16 groups are picked. A top-k kernel that differs only
   on near ties will show up as a few groups in the middle of the range.
5. **Indexer details** (from `Qwen4MoeTextQSAIndexer`):
   - the pooled key is `k_layernorm(mean_fp32(raw ik of the 4 tokens))`, roped with the cos/sin of the
     group's first position;
   - scores are fp32 `Σ_h relu(iq_h·pk)/√128` with unweighted heads;
   - the query gets `q_layernorm` then rope, and the raw keys get no norm.
   - top-k is `torch.topk` (non-deterministic on exact ties), returning ⌈T/4⌉ candidate groups with the
     incomplete one masked.
6. **PLE / engram** (RESEARCH §5.6):
   - The hashing matches the RESEARCH formula at all 1538 positions of `ops_wt1538_emu`, including the
     EOS-at-1000 boundary (`dbg/check_hash.py`).
   - The checkpoint's i64 multipliers, vocab sizes and offsets equal the class' own derivation from seed 1234.
     This is asserted at every load.
   - The table is the 128 shards concatenated in numeric order, 1,250,028 rows each (transformers'
     `Concatenate` on `ngram_embedding.shard_*`).
   - The boundary token is `text_config.eos_token_id` = 248044.
7. **Tokenizer (RESEARCH §12.8).** For raw text (no specials), `tokenizer-compat/tokenizer.json` gives
   exactly the reference tiktoken ids on the full wikitext-2 test set (297,053 tokens) and on
   `grout_code.txt` (89,849 tokens). It differs only on control-token look-alikes (the compat tokenizer
   matches added tokens inside text). The README-tokenizer example reproduces id for id. Golden cases are in
   `src/server/testdata/qwen4_chat_cases.json` (`scripts/qwen4_chat_reference.py`).
8. **Chat protocol details** (from `encoding_qwen4.py`, which the goldens cover):
   - every historical assistant turn gets exactly one `<think>…</think>` block, empty if it had no reasoning;
   - assistant content and reasoning are stripped at their outer edges;
   - tool results are reordered to the assistant's call order when every `tool_call_id` matches;
   - tool messages render as `<|im_start|>tool\n{content}\n<|im_end|>\n`;
   - `enable_thinking=False` with any effort other than `off` raises;
   - the tool-call body (`<function=…>…</function>\n`) is one data segment, with only `<tool_call>` and
     `</tool_call>` as control tokens.
9. **f16 ranges (PLAN risk 6).**
   - In the 3K code dump, max |m| is 40 (layer 0 attn input), max |y| is 47 (layer 39 MoE) and max |X| is 98
     (layer 39).
   - In the 4K wikitext run, max |m| is 95 and max |X| is 85.
   - QSA K after k_norm (pre-rope) and V, max |·| per layer (4K wikitext, emulated):

     | layer | 3 | 7 | 11 | 15 | 19 | 23 | 27 | 31 | 35 | 39 |
     |---|---|---|---|---|---|---|---|---|---|---|
     | K | 7.9 | 7.3 | 7.1 | 10.5 | 16.9 | 10.0 | 12.2 | 9.3 | 10.0 | 11.9 |
     | V | 5.6 | 7.8 | 87.7 | 39.3 | 23.3 | 49.3 | 50.5 | 18.9 | 18.9 | 13.6 |

   All are far from f16 limits, so an f16 K/V cache is safe. Every KL log prints these.
10. **GDN.** Prefill in the reference is transformers' chunk-64 WY form (fp32, `solve_triangular`), and the
    cached decode is the plain recurrence. The output gate is `w · rms(o) · sigmoid(z)`, with the weight
    applied before the gate and in the activation dtype.
11. **Shapes worth knowing.** `hc_lowrank` is 256 (config; the class default is 320). The final mixer has no
    inject. `X` starts as 4 identical copies of the embedding.

## KL references and quantization attribution (G4 / G5)

Files in `/home/jason/src/hf_models/kld/`, all top-256. Corpora: `corpora/wikitext2_test.txt` (wt2) and
`corpora/grout_code.txt` (code), tokens from offset 0.

| file | weights | use |
|---|---|---|
| `qwen4_{wt2,code}_4k_emu_k256` | radixark + `--emulate q8,f16` | **G4a correctness** (grout should land near 0) |
| `qwen4_{wt2,code}_4k_bf16_k256` | true BF16 | **G5 quality** |
| `qwen4_{wt2,code}_4k_nvfp4_k256` | radixark, no emulation | attribution: experts + table only |
| `qwen4_{wt2,code}_16k_{emu,bf16}_k256` | as above, 16K tokens | G4b / G5 at 16K |

Layerwise X for G3 (from the same emulated runs): `qwen4_ref/x_{wt2,code}_4k_emu.safetensors` and
`qwen4_ref/x_wt1538_emu.safetensors`.

KL(BF16 ‖ X), scored in Python by `--score-against`, fp32 reference compute:

| corpus, tokens | X | KL mean | median | p99 | top-1 | ppl (BF16 → X) |
|---|---|---:|---:|---:|---:|---|
| wt2 4K | emulated grout formats (NVFP4 experts + FP8 table + Q8_0/f16 dense) | 5.08e-2 | 1.67e-2 | 0.59 | 90.63% | 6.144 → 6.239 |
| wt2 4K | NVFP4 experts + FP8 table only | 4.89e-2 | 1.58e-2 | 0.56 | 90.80% | → 6.201 |
| wt2 4K | Q8_0/f16 dense only (BF16 experts) | 1.56e-2 | 4.40e-3 | 0.17 | 95.26% | → 6.159 |
| code 4K | emulated | 3.00e-2 | 6.32e-3 | 0.27 | 93.34% | 3.653 → 3.642 |
| code 4K | NVFP4 experts + FP8 table only | 2.88e-2 | 5.97e-3 | 0.25 | 93.29% | → 3.652 |
| code 4K | Q8_0/f16 dense only | 1.22e-2 | 2.23e-3 | 0.12 | 95.70% | → 3.649 |
| wt2 16K | emulated | 4.84e-2 | 1.36e-2 | 0.58 | 91.91% | 5.194 → 5.248 |
| code 16K | emulated | 2.13e-2 | 5.9e-4 | 0.24 | 95.95% | 2.104 → 2.111 |

- **The NVFP4 experts dominate the quantization error.** Q8_0 dense alone costs 1.2-1.6e-2, about 10x
  Inkling's Q8_0 cost, but it barely adds on top of NVFP4 (4.89 → 5.08e-2). Unsloth reports 3.75e-2 / 93.2% for
  UD-Q4_K_XL on its own corpus and method, so the numbers are not directly comparable. Even so, this is the
  CHECKPOINT B / Phase 9 signal (PLAN §2a): uniform NVFP4 experts cost more than Unsloth's mixed recipe.
- The model is unusually perturbation-sensitive (finding 1). The per-part split and the f16-only floor below
  separate "any small perturbation" from the cost of the format itself.
- G4a for grout is KL against the **emulated** reference. The numbers above are G5 context, not gates.
- At 16K the code corpus' median KL falls to 1e-4 in 8K-16K: the long tail of `grout_code.txt` is repetitive.
  The wikitext rows past 8192 do not rise the way Inkling's did.

Dense Q8_0 attribution (BF16 experts, one part rounded at a time, wt2 4K):

| emulation (vs BF16 ref) | KL mean | median | p99 | top-1 | ppl |
|---|---:|---:|---:|---:|---:|
| `f16` only (activation ranges) | 2.5e-8 | 1.3e-11 | 1.6e-7 | 100.00% | 6.144 |
| `q8:gdn` | 1.09e-2 | 3.15e-3 | 0.131 | 95.70% | 6.162 |
| `q8:qsa` | 9.12e-3 | 2.21e-3 | 0.118 | 96.24% | 6.165 |
| `q8:hc` | 1.46e-2 | 3.65e-3 | 0.187 | 95.31% | 6.150 |
| `q8:shared` | 9.87e-3 | 2.57e-3 | 0.143 | 96.19% | 6.148 |
| `q8:head` | 6.7e-5 | 4.5e-5 | 3.4e-4 | 99.49% | 6.145 |
| all dense parts (`q8`) | 1.56e-2 | 4.40e-3 | 0.170 | 95.26% | 6.159 |

The f16 activation casts are free (KL 2.5e-8). Each trunk part alone (GDN, QSA, HC, shared expert) costs
about 1e-2, and all of them together only 1.56e-2: the parts don't add. Any trunk perturbation of Q8_0 size
flips near-tie routings, and the flips set the KL. So no single part is "the" error, and a cheaper format for one
part should be judged by whether it stays at about 1e-2. The lm_head is different: it sits after all routing, and
Q8_0 there costs only 6.7e-5.

## MTP (NEXTN) reference (PLAN_NEXT S.1)

`class Mtp` in `scripts/qwen4_reference.py`, run with `--mtp-dump DIR [--rollout N] [--mtp-experts bf16|nvfp4|q8]`.
transformers has no MTP. The forward is ported from SGLang `models/qwen4_exp_mtp.py`
(`_fuse_residual_linear_shared` + `Qwen4ExpModel(is_nextn=True)`). vLLM `models/qwen4_exp/nvidia/mtp.py` and
llama.cpp `graph_mtp` in `src/models/qwen4exp.cpp` compute the same thing (sources fetched 2026-12-05, copies in
`qwen4_ref/src_refs/`):

```
e   = embed_tokens[x_{p+1}]                        shared embedding (f16 in grout)
eh  = fc_embedding(rms(e) * (1 + pre_fc_norm_embedding))                       [2048]
hn  = rms(H_p) * (1 + pre_fc_norm_hidden)          ONE RMS over all 8192 (not per stream)
X0  = fc_hidden(hn.view(4, 2048)) + eh             fc_hidden per stream; eh added to every stream, weight 1
H'  = decoder layer(X0)                            QSA + MoE, its own HC mixers / KV / indexer / 256 experts, no PLE
logits = lm_head(mtp.hyper_connection_mixer(H'))   final mixer without inject; lm_head shared
```
- H_p is the trunk residual after layer 39, before the final mixer (8192 wide). SGLang calls it `hc_hidden_states`,
  vLLM `multi_hidden`, llama.cpp `t_h_nextn`. Step k ≥ 2 feeds the previous step's H' (pre-mixer), not final.m.
- The vLLM wording for the eh add is "a missing injection applies the block output to every stream with unit
  weight". llama.cpp folds it into one `eh_proj = [fc_embedding | fc_hidden]` matmul over `[enorm(e); hnorm(h)_s]`.
- The checkpoint names the MTP layer `mtp.layers.0.*`, with exactly the trunk QSA layer's names (transformers
  `layer_type` "indexed_attention"). Its experts are BF16 3D tensors (`gate_up_proj [256,1024,2048]`,
  `down_proj [256,2048,512]`) in both checkpoints. `mtp.hyper_connection_mixer` has no `block_inject_weight`.
- Emulation: `--emulate q8` adds part `mtp` (fc_embedding, fc_hidden). The MTP layer's own q/k/v/o, HC, shared
  expert and router weights match the trunk parts. `--mtp-experts nvfp4` quantizes at load with
  `nvfp4_quantize_weight`, the recipe for grout's `quantize_nvfp4` kernel: per (expert, projection) with gate and
  up separate, gs = amax/(6·448), s = e4m3(amax16/(6·gs)) with 0 → 1, and e2m1 RNE of w/(s·gs).

### MTP KV population and positions (verified in source)
- **vLLM / SGLang.** After every target forward (each prefill chunk, each verify), the drafter runs a "draft
  extend" over the same rows:
  - Inputs are shifted left by one. Row j pairs (H_j, x_{j+1}) at the target position j.
  - The last row of a prompt chunk gets the next prompt token, and the end of the prompt gets the sampled token.
  - This writes the MTP K/V and indexer keys for every position j.
  - The last row's logits are draft d1. Draft step k ≥ 2 is (H'_{k-1}, d_{k-1}) at position p+k-1 and writes its
    own K/V there.
  - After verify, the next draft extend re-runs over the verify rows with target H. vLLM keeps the rejected rows
    as padding so it can reuse the target's attention metadata (`target_dependent_ar/speculator.py`: "the output
    hidden state at position P and the token id at P+1 are used to draft the token at P+2"). The rows overwrite
    the draft-written slots, so rollback costs nothing.
  - The reference does exactly this. `prefill` computes all rows j = (H_j, x_{j+1}) at position j, so step 1 from
    start p is prefill row p (causal). `step` computes steps 2 and 3.
- **llama.cpp** (`common_speculative_impl_draft_mtp::process`) pairs each target token with the previous row's h:
  - Row (h_{q-1}, x_q) sits at position q, a +1 shift versus vLLM/SGLang.
  - `pending_h` starts as zeros, so the first prompt token also gets an MTP row at position 0 with h = 0.
  - Draft steps go at pos0 + i + 1.
  - RoPE is relative, so the shift by itself changes nothing in the dense regime. It does change which positions
    form QSA groups of 4 once selection is sparse (> 2051 tokens). The extra position-0 row is one more key that
    every query sees.
  - grout follows vLLM/SGLang.
- **Index sharing** (vLLM `index_share_for_mtp_iteration`, `topk_positions_buffer`; SGLang
  `should_reuse_mtp_sparse_indices`): draft steps ≥ 2 reuse the step-1 row's top-k blocks, and vLLM also reuses its
  **position**. The attended set (`qsa_selected_tokens`) is therefore exactly row p's blocks plus its open-group
  tail up to p. A shared draft row attends neither itself nor earlier draft rows, though its K/V is still written.
  The dumps carry both modes: `exact` (indexer per step, causal over the MTP cache, earlier draft rows and itself)
  and `share`.

## Planned precision changes: NVFP4 K/V and bf16 GDN state (PLAN_NEXT K.3, K.4)

Flags (both scripts): `--kv nvfp4|nvfp4:own [--kv-chunk 2048]` and `--gdn-state bf16|f32-recurrent`. The formats
are documented in the `qwen4_reference.py` docstring.
- `--kv nvfp4` round-trips K (post-RoPE) and V through vLLM's QAT NVFP4 store (`_store_qat_row`, bit-exact
  rounding rule) for keys in earlier prefill chunks. Each query's own 2048-chunk is attended exact.
  `nvfp4:own` quantizes every key, which is what vLLM does: it writes the cache and attends from it, own chunk
  included. For decode-like rows (MTP draft steps), `nvfp4` means the row's own K/V is exact and every earlier key
  is quantized.
- `--gdn-state bf16` runs the delta rule token by token and rounds the state to bf16 after each token. That is
  SGLang's `--mamba-ssm-dtype bfloat16` decode: the output comes from the f32 state, and then the state is
  rounded. It is the worst case. Grout's chunked prefill would round only at chunk boundaries.
  `f32-recurrent` is the control: the same loop without rounding.

KL(emulated reference ‖ variant), every variant on top of radixark + `--emulate q8,f16`, fp32 compute. Files:
`kld/qwen4_{wt2,code}_{4k,16k}_emu_{kvnvfp4,kvnvfp4own,gdnbf16}_k256` (inkling_kld format, usable directly as
grout KL references for the variant).

| corpus, tokens | variant | KL mean | median | p99 | top-1 | ppl (emu → variant) |
|---|---|---:|---:|---:|---:|---|
| wt2 4K | control: `--qsa-impl chunked` (the path every `--kv` run uses) | 0 | 0 | 0 | 100% | bitwise equal |
| wt2 4K | control: `--gdn-state f32-recurrent` (fp32 reordering only) | 2.10e-3 | 1.2e-7 | 3.6e-2 | 98.76% | 6.239 → 6.239 |
| wt2 4K | `--kv nvfp4` (rows 2048-4095 only: 1.28e-2, median 4.5e-3) | 6.42e-3 | 1.2e-6 | 8.4e-2 | 97.63% | → 6.245 |
| wt2 4K | `--kv nvfp4:own` | 2.22e-2 | 7.07e-3 | 0.231 | 93.87% | → 6.254 |
| wt2 4K | `--gdn-state bf16` | 1.48e-2 | 3.71e-3 | 0.180 | 95.17% | → 6.242 |
| code 4K | control: `--gdn-state f32-recurrent` | 3.21e-4 | 1.2e-8 | 5.9e-3 | 99.51% | 3.642 → 3.640 |
| code 4K | `--kv nvfp4` (rows 2048-4095: 1.22e-2) | 6.12e-3 | 1.5e-7 | 9.0e-2 | 97.58% | → 3.636 |
| code 4K | `--kv nvfp4:own` | 1.86e-2 | 3.89e-3 | 0.158 | 94.39% | → 3.662 |
| code 4K | `--gdn-state bf16` | 1.04e-2 | 1.94e-3 | 0.101 | 95.48% | → 3.658 |
| wt2 16K | `--kv nvfp4` | 1.27e-2 | 2.35e-3 | 0.148 | 96.33% | 5.248 → 5.252 |
| wt2 16K | `--kv nvfp4:own` | 2.13e-2 | 5.98e-3 | 0.235 | 94.65% | → 5.267 |
| wt2 16K | `--gdn-state bf16` | 1.77e-2 | 4.49e-3 | 0.202 | 95.04% | → 5.244 |
| code 16K | `--kv nvfp4` | 9.31e-3 | 6.3e-5 | 0.120 | 97.68% | 2.111 → 2.114 |
| code 16K | `--kv nvfp4:own` | 1.56e-2 | 4.3e-4 | 0.183 | 96.50% | → 2.116 |
| code 16K | `--gdn-state bf16` | 1.07e-2 | 3.0e-4 | 0.136 | 97.25% | → 2.111 |

- **The floor.** Pure fp32 reordering (the recurrent instead of the chunked GDN rule) already costs 2.1e-3 /
  3.2e-4 mean, with medians near 1e-7: a few near-tie routing flips (finding 1). Read every row above against
  that floor and against grout's chunk-size control (7.9e-3, `NUMERICS.md`).
- **NVFP4 K/V costs about as much as one Q8_0 dense part** (~1.2-1.6e-2 on the rows that see quantized keys),
  i.e. about 1.5-2x the chunk control. Perplexity barely moves (+0.004 to +0.006). This is above the K.3 gate
  (≤ +5e-4 vs f16 KV, ≤ chunk control) if that gate is read literally. Expect grout-vs-grout to show the same.
- **Own chunk: do not quantize it.** `:own` costs 1.6-1.8x more than earlier-chunks-only, and it also hits the
  first chunk (wt2 4K rows 0-2047: 0 → ~2e-2). So prefill should attend the current chunk's f16 K/V and
  quantize only on the cache write. Decode reads its whole past from the cache, so per token it behaves like
  `:own` minus the token itself. Gate grout decode KL against `..._kvnvfp4own_k256` and grout prefill KL (chunk
  2048) against `..._kvnvfp4_k256`.
- **bf16 GDN state** (worst case, rounded every token): 1.0-1.8e-2, the same size as NVFP4 K/V, and ppl moves by
  0.00-0.016. That matches K.4's default of keeping f32. If bf16 is used only for spec slots or snapshots, the
  state is rounded a few times rather than at every token, and the cost should approach the floor (not measured).

### MTP results (emulated trunk, `qwen4_ref/mtp_*`)
Prompt = the first 1536 tokens of the corpus, then a 64-token greedy rollout (stock `generate`, same emulation),
T = 1600, 97 starts (32 in the prompt, 65 from the prompt end on). Acceptance is greedy and cumulative per depth,
counted only where the history is the trunk's own greedy:

| dump | depth-1, all 1600 rows (teacher forced) | exact: depth 1/2/3 | share: depth 1/2/3 | evaluable starts |
|---|---:|---|---|---|
| wt1536 (BF16 MTP experts) | 0.737 | 0.78 / 0.42 / 0.14 | 0.78 / 0.40 / 0.11 | 96 / 84 / 79 |
| code1536 | 0.758 | 0.83 / 0.56 / 0.37 | 0.83 / 0.57 / 0.37 | 96 / 81 / 73 |
| code1536, rollout starts only | 0.94 (rollout rows) | 0.94 / 0.60 / 0.37 | 0.94 / 0.60 / 0.39 | 64 / 63 / 62 |

- Depth 1 matches Unsloth's ~0.89 on code (0.94 here on the rollout). Deeper steps fall off faster than Unsloth's
  0.68 / 0.48-0.51 (llama.cpp, own prompts). The rollouts are short and repetitive (the wikitext one degenerates
  into `283 283 ...`), so the sample is small.
- With teacher hidden states (prefill rows p+1, p+2 instead of the chained H') the code rollout would accept
  0.94 / 0.89 / 0.84. The chained H' is the weak link: given a correct d1, the step-2 draft equals the
  teacher-H draft only 66% of the time.
- Every engine chains on H' the same way (SGLang `hc_hidden_states`, vLLM `multi_hidden`, llama.cpp
  `h_nextn`). The step path reproduces prefill row p to 1e-6 when given (H_p, x_{p+1}, prefix rows < p), so the
  fall-off belongs to the model, not the port.
- **exact vs share** (index sharing) give the same acceptance within noise. The drafts agree 92% at step 2 and 76%
  at step 3 on wt, and these 1.6K prompts are in the dense QSA regime. `mtp_code3072_emu` covers the sparse
  regime.
- **Sparse regime** (`mtp_code3072_emu`: 3072 code tokens + a 32-token rollout, T = 3104, 65 starts). 1057
  MTP prefill rows select a full 512 groups. At step 2 the exact and share modes attend different groups for 75%
  of the starts. Acceptance: depth-1 over all rows 0.807; rollout starts exact 0.88 / 0.48 / 0.20, share
  0.88 / 0.55 / 0.17 (31 / 30 evaluable). Index sharing shows no loss at this sample size.
- **MTP expert format** (`_x{nvfp4,q8}`, same trunk and tokens, vs BF16 experts):
  - Q8_0 is lossless: step-1 top-1 99.6-99.9%, KL ~2e-5, acceptance identical.
  - NVFP4 at load: step-1 top-1 96-97%, KL 4.5-5.5e-3. Teacher-forced depth-1 acceptance moves -0.3 / +0.2
    points, and the chained acceptance moves within the ±1-sample noise.
  - So the S.1 "NVFP4 MTP experts unless acceptance drops > 2 points" holds at depth 1. Depth 2-3 need more
    starts to resolve 2 points.
- **Gate for grout (S.1).** Run the same tokens (`ids.json` or `meta.input_ids`), take the MTP rows from your
  prefill, chain steps 2-3 from each start in `chain.starts`, and compare against `{mode}.drafts` /
  `{mode}.topk_*`. Step 1 can be checked on all T rows against `prefill.argmax` / `top16_*`. Intermediates
  (`fuse.*`, `attn.*`, `sel`, `mlp.*`, `X_out`, `final.m`) localise mismatches. Near-tie drafts will disagree
  (finding 1). Compare the dumps' own margins: `topk_logprobs[...,0] - topk_logprobs[...,1]`.
