# Qwen4 reference (workstream F)

Python ground truth for the Qwen4-35B-A3B port: what exists, where the files are, the exact semantics of each
dumped tensor, and what the reference taught us. Scripts: `scripts/qwen4_reference.py` (streaming fp32 forward,
op dumps, layerwise dumps, stock-transformers validation), `scripts/qwen4_kld_reference.py` (KL references),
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
| `logs/` | every run's log; `run_p1.sh` is the batch that made the P1 files |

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
