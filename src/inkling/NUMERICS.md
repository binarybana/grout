# Inkling-2-Mini numerics

How far grout's next-token distributions are from the gold reference, what each
approximation costs, and what the KV cache formats would cost. Measured
2026-11-26 on an RTX 5090.

## Method

- **Gold reference:** transformers' `Inkling2LoopForCausalLM` in fp32, loaded as in
  `scripts/inkling_reference.py`. The experts are dequantized from the release's
  NVFP4 / MXFP8 bits, so the reference reads exactly the expert values grout reads.
  `scripts/inkling_kld_reference.py` runs it teacher-forced over a corpus (raw
  tokens, no chat template, 512- or 1024-token chunks with the cache in between). It
  stores the top-256 log-probs for each position, the remaining tail mass, and the
  log-prob of the actual next token.
- **Metric:** KL(P_ref || Q) per position, with the tail merged into one bucket. That
  is a lower bound, tight when the top-256 holds nearly all of P: the mean tail mass
  is 1.0-1.4% on wikitext and 0.3% on code. The tables also give top-1 agreement
  with the reference's argmax and the ppl on the corpus' next tokens.
- **Grout:** `examples/inkling_kld.rs` feeds the same ids through the engine.
  `--mode prefill` uses `InklingEngine::feed_all_logits`, which returns logits for
  every row of every chunk. `--mode decode` runs graph-replayed single-token steps,
  and `--mode verify` runs 8-token `verify` + `commit` blocks. `--partial-commits`
  commits 1-8 rows in turn, so each later block runs after a conv rollback.
- **Attribution by emulation:** `inkling_kld_reference.py --emulate` rounds the fp32
  reference's weights the way grout stores them, and `--kv` / `--kv-v` round
  K / V right after projection. Rounding there gives the same result as a cache
  format, because grout writes a chunk's keys before attending. With
  `--score-against <ref>`, a run is scored in Python against an earlier dump.
- **Corpora:** wikitext-2 raw test (`../hf_models/corpora/wikitext2_test.txt`) and a
  snapshot of grout's own `engine.rs` + `kernels.rs` + `dspark.rs`
  (`grout_code.txt`).
- **Limit:** the fp32 reference runs out of memory past ~20K tokens (its KV cache,
  next to ~25 GB of model), so 16K is the deepest gold comparison. Deeper checks
  have to compare grout with itself.

Data: references `../hf_models/kld/*.safetensors`; logs and batch scripts
`../hf_models/kld/results/` (`01`'s f16w row predates a fix: it rounded parameters
grout keeps in f32, see `04`).

## Grout against the reference

4K wikitext tokens (`wt2_4k_fp32_k256`):

| Path | KL mean | median | p99 | top-1 |
| --- | ---: | ---: | ---: | ---: |
| prefill, chunk 4096 | 1.554e-3 | 6.07e-4 | 1.40e-2 | 98.15% |
| prefill, chunk 1024 | 1.520e-3 | 6.08e-4 | 1.40e-2 | 98.36% |
| prefill, chunk 256 | 1.515e-3 | 6.06e-4 | 1.35e-2 | 98.22% |
| decode | 1.406e-3 | 5.25e-4 | 1.34e-2 | 98.12% |
| verify | 1.470e-3 | 5.56e-4 | 1.54e-2 | 98.17% |
| verify, partial commits | 1.465e-3 | 5.62e-4 | 1.46e-2 | 98.02% |

16K tokens, by position:

| Run | all | 0-1024 | 1024-8192 | 8192-16384 | top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| wikitext, grout prefill 4096 | 2.40e-3 | 1.42e-3 | 1.67e-3 | 3.17e-3 | 98.10% |
| wikitext, fp32 + Q8_0 emulated | 2.29e-3 | 1.24e-3 | 1.51e-3 | 3.11e-3 | 98.10% |
| code, grout prefill 4096 | 5.24e-3 | 4.91e-3 | 5.65e-3 | 4.92e-3 | 98.24% |
| code, grout decode | 4.77e-3 | 4.36e-3 | 4.87e-3 | 4.73e-3 | 98.30% |
| code, grout verify (partial commits) | 4.72e-3 | 4.22e-3 | 4.78e-3 | 4.74e-3 | 98.36% |
| code, fp32 + Q8_0 emulated | 4.96e-3 | 4.33e-3 | 5.11e-3 | 4.91e-3 | 98.42% |
| code, transformers bf16 | 5.79e-3 | 4.62e-3 | 5.88e-3 | 5.86e-3 | 98.19% |

The rise past 8192 on wikitext and the code outliers reproduce under Q8_0
emulation and in transformers' own bf16 run, so they are not grout bugs. The
largest outlier is position 13657 of the code corpus, which has KL ~7 in every
run. There the reference splits 0.71 / 0.29 between `{` and `alloc`, and any
rounding flips it. The code corpus' mean KL is dominated by a few such positions,
while its median is ~3e-5.

## What each approximation costs

Isolated, 4K wikitext, KL vs the fp32 reference:

| Change | KL mean | top-1 |
| --- | ---: | ---: |
| reference chunk 512 vs 1024 (fp32 noise) | 1.3e-5 | 99.90% |
| f16 for the non-Q8_0, non-f32 weights | 4.0e-7 | 100% |
| Q8_0 output head | 1.0e-5 | 99.93% |
| **Q8_0 q/k/v/o** (incl. rel, gate, sink, conv projection) | **1.40e-3** | 98.24% |
| everything grout rounds in its weights | 1.41e-3 | 98.27% |
| transformers bf16 | 1.89e-3 | 98.19% |
| grout | 1.41-1.55e-3 | ~98.2% |

The Q8_0 attention projections account for nearly all of grout's error. The
model is precision-sensitive: small changes flip near-tied MoE routing, and the
loop passes carry the change on. Grout's kernels add only ~1-3e-4, and that
includes prefill's two-term FP4 / MXFP8 expert activations (prefill vs decode).
Basalt also keeps these projections in Q8_0. It measured BF16 attention at 1.2 GB
more reads per token and did not take it. In grout, f16 q/k/v/o would read
~1.1 GB more per token, an estimated ~10% of decode.

## KV cache formats

Global layers only, emulated at 16K wikitext (sliding rings stay f16). Bytes are
for the 8 global layer visits per token. "With Q8_0" means grout's weight
rounding is emulated as well, which is the realistic total.

| Global KV | KiB/token | GiB at 500K | alone: all | alone: 8192+ | alone: top-1 | with Q8_0 | with Q8_0: top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fp32 | 64 | 31 | 0 | 0 | 100% | 2.29e-3 | 98.10% |
| f16 (grout today) | 32 | 15.6 | 5.62e-4 | 8.34e-4 | 99.18% | 2.33e-3 | 98.09% |
| int8, f16 scale per 64 | 16.5 | 8.1 | 1.47e-3 | 2.02e-3 | 98.52% | 2.27e-3 | 98.03% |
| fp8 E4M3, f16 scale per 32 | 16.5 | 8.1 | 2.18e-3 | 2.89e-3 | 98.35% | | |
| int6, f16 scale per 32 | ~12.5 | ~6 | 2.27e-3 | 2.96e-3 | 98.08% | | |
| fp8 E4M3, unit scale | 16 | 7.8 | 2.32e-3 | 3.10e-3 | 98.00% | | |
| K int8 g64 / V int4 g32 | 12.75 | 6.2 | 3.32e-3 | 4.11e-3 | 97.64% | 3.59e-3 | 97.58% |
| K int4 g32 / V int8 g64 | 12.75 | 6.2 | 4.47e-3 | 5.58e-3 | 97.34% | | |
| int4, f16 scale per 32 | 9 | 4.4 | 5.17e-3 | 6.39e-3 | 97.11% | 5.33e-3 | 96.80% |
| int4, f16 scale per 64 | 8.5 | 4.2 | 6.09e-3 | 7.29e-3 | 96.64% | | |
| int8 g64 on the sliding rings too | | | 2.66e-3 | 3.52e-3 | 97.79% | | |

Code corpus (16K, alone): f16 2.04e-3, int8 g64 4.25e-3, int4 g32 9.08e-3.

- With the Q8_0 weights already in place, int8 g64 adds nothing measurable. int4
  does, and keys are the more sensitive half.
- Basalt agrees on the ordering: on its own base, int8 per 64 adds +0.0004 KLD
  and unit-scale fp8 +0.0015.
- Budget on a 32 GB card: about 31.4 GiB, minus 16.7 GiB of weights, ~0.8 GiB of
  rings, ~2 GiB of prefill activations at a 4096-token chunk, and the CUDA
  context. That leaves roughly 10 GiB for global KV. int8 g64 then fits to
  ~600K tokens, and 1M needs int4 (or smaller prefill chunks and rings at long
  context).
- Not yet measured: these costs past 16K. That needs grout against grout
  (f16 KV vs int8 KV on the same 128K-500K prompt).

## int8 global KV in grout (`GROUT_INKLING_KV=int8`)

Global caches store int8 codes plus an f16 scale for each 64-channel group
(16.5 KiB per token for the 8 global visits, vs 32 KiB in f16). The sliding
rings stay f16.
- **Writes:** `kv_conv_cache` rounds each row once: the scale is `amax / 127`,
  rounded to f16, and each code is rounded half away from zero.
- **Decode / verify reads:** `attention_split_grouped` dequantizes each key
  tile to f16 inline. The product of two f16 values is exact in f32, so doing
  it in f16 rounds exactly once.
- **Prefill reads:** each segment of 16K keys is dequantized once into a
  64 MiB f16 scratch (`kv_dequant`), then `attention_prefill` runs over it.
  The f32 online-softmax state is carried between segment launches, so the
  output is bit-identical for any segment size
  (`GROUT_INKLING_KV_SEG_KEYS`). Dequantizing inline in prefill was 28-36%
  slower, because every (query block, head) CTA redid the work. Keeping f16
  K as raw codes and scaling after two 64-channel MMAs did not help.

Accuracy vs the fp32 reference (16K, `results/09`, `results/11`):

| Run | f16 KV | int8 KV |
| --- | ---: | ---: |
| wikitext, prefill 4096: KL / top-1 | 2.40e-3 / 98.10% | 2.28e-3 / 98.02% |
| code, decode: KL / top-1 | 4.77e-3 / 98.30% | 5.22e-3 / 98.24% |
| code, prefill 4096: KL / top-1 | 5.24e-3 / 98.24% | 5.10e-3 / 98.32% |

Speed, RTX 5090, interleaved runs in A B C C B A order (`results/12`):

| tok/s | f16 | int8 |
| --- | ---: | ---: |
| pp4096 | 10080 / 10055 | 10032 / 10040 |
| pp4096 @ d32768 | 7985 / 8004 | 7937 / 7934 |
| pp4096 @ d131072 | 4994 / 4990 | 4922 / 4923 |
| tg128 | 152.9 / 152.6 | 152.5 / 153.0 |
| tg128 @ d32768 | 134.8 / 135.0 | 137.8 / 137.8 |
| tg128 @ d131072 | 107.4 / 107.2 | 114.1 / 114.2 |

Not yet measured: grout-against-grout KL at 128K+ (`inkling_kld --save-ref`
writes grout's own f16 run as a reference for that), and these numbers
against the untouched parent build. An earlier "f16 3650 tok/s at d131072"
was a build whose attention loops carried int8 branches, not the baseline.

## Reproducing

```sh
# reference (fp32 needs the memory cap; see inkling-validation notes)
cd scripts
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 flock /tmp/gpu.lock \
  uv run inkling_kld_reference.py --model ../../hf_models/inkling_2_mini \
    --text-file ../../hf_models/corpora/wikitext2_test.txt --tokens 16384 --chunk 512 \
    --topk 256 --dtype float32 --out ../../hf_models/kld/wt2_16k_fp32_k256.safetensors
# an emulated variant, scored in Python
uv run inkling_kld_reference.py ... --emulate q8 --kv int8g64 \
    --score-against ../../hf_models/kld/wt2_16k_fp32_k256.safetensors
# grout
flock /tmp/gpu.lock cargo run --release --example inkling_kld -- \
    --ref ../hf_models/kld/wt2_16k_fp32_k256.safetensors --mode prefill --chunk 4096
# grout as its own reference past the fp32 limit, then int8 KV against it
inkling_kld --save-ref ../hf_models/kld/wt2_128k_grout_f16.safetensors \
    --text-file ../hf_models/corpora/wikitext2_test.txt --tokens 131072
GROUT_INKLING_KV=int8 inkling_kld --ref ../hf_models/kld/wt2_128k_grout_f16.safetensors
```
