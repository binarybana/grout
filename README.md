# Grout

Single-GPU LLM inference engine in Rust, with its GPU kernels written in
[cuTile Rust](https://github.com/NVIDIA/cuda-rust/tree/main/cutile-rs) 0.5.0
(now developed in NVIDIA's `cuda-rust` repository) and
[cuda-oxide](https://github.com/NVIDIA/cuda-rust). It runs Qwen3,
Inkling-2-Mini, Qwen4-35B-A3B and Muse-Glimmer-1.5-30B, from a CLI or an OpenAI-compatible server.

## About this fork

This is a personal fork of [huggingface/grout](https://github.com/huggingface/grout).
Upstream is a Qwen3 engine and benchmark harness (everything up to commit
`a7ad2f0`, "Safe kernels, cutile autotuner, and cutile-rs 0.4.0"). The
commits after that are mine and add:

- **Inkling-2-Mini** (`src/inkling/`): a looped MoE model with NVFP4/MXFP8
  experts, int8 KV cache, DSpark (MTP) and n-gram speculative decoding,
  image input, and cuda-oxide SIMT kernels for decode glue, GEMVs and verify.
- **Qwen4-35B-A3B** (`src/qwen4/`): the RadixArk NVFP4 checkpoint, with hybrid
  GDN / QSA sparse attention, hyper-connections, engram/PLE, MTP drafting,
  NVFP4 KV, prefix snapshots and the vision tower.
- **Muse-Glimmer-1.5-30B** (`src/glimmer/`): the dense NVFP4 checkpoint with
  FP4 / FP8 prefill, W4A16 decode, DFlash-2 speculative decoding, prefix resume and image input.
- **`grout-server`** (`src/server/`): OpenAI-compatible chat completions
  (streaming, tool calls, reasoning) for these models, tested with coding
  agents.
- **`grout-download`**: a small Hugging Face downloader (works with Xet).
- An upgrade to cuTile Rust 0.5.0.

Before you build on it, note:

- **Hardware.** It is developed and tuned on one RTX 5090 (sm_120, 32 GB).
  The Inkling and Qwen4 paths assume Blackwell features (FP4/FP8 block-scaled
  MMA) and about 32 GB of device memory, and have not been tested on other
  GPUs. The upstream Qwen3 path also targets B200 (sm_100).
- **It is research code.** Correctness is checked against `transformers`
  reference dumps and KL-divergence gates, not a release process. The
  design notes, measurements and dead ends are in the per-model notes
  (`src/inkling/TODO.md`, `src/inkling/NUMERICS.md`, `src/qwen4/TODO.md`,
  `plans/done/PLAN_QWEN4.md`, `src/qwen4/REFERENCE.md`, `src/qwen4/CODEBASE_MAP.md`).
  Read those before changing a kernel; most of the obvious alternatives
  have been tried there.
- **Tests need local data.** Many tests and examples read checkpoints from
  `../hf_models/` (override with `GROUT_QWEN4_MODEL`, `GROUT_QWEN4_REF`
  etc.) and reference outputs produced by the Python scripts in `scripts/`.
  Most such tests skip or are `#[ignore]`d without it, but not all.
- **Shared-GPU helpers.** `scripts/gpu-run` (a `flock` on `/tmp/gpu.lock`
  plus a memory-capped systemd scope) is how runs were serialized on a
  shared workstation. `run.sh` uses the lock only if it exists.
- **Credits.** Several Inkling decode techniques (Q8_0 MMVQ GEMVs, fused
  per-visit glue kernels, expert prefetch) follow
  [Basalt](https://github.com/jesdga95/basalt) (MIT). The code here is a
  separate implementation.
- Most of this fork was written with AI coding agents (Claude Code) under
  my direction. That's why the notes are so detailed.

The license is Apache-2.0, as upstream (`LICENSE`).

Quick start: [Inkling-2-Mini](#inkling-2-mini) (`./run.sh`) or
[Qwen4-35B-A3B](#qwen4-35b-a3b) (`./run_qwen4.sh`) or
[Muse-Glimmer-1.5-30B](#muse-glimmer-15-30b) (`./run_glimmer.sh`). All need the
[requirements](#requirements) below, including cargo-oxide.

## Requirements

- **CUDA**: 13.2 is the minimum the cuTile compiler accepts for Blackwell;
  13.3 is recommended (and required for FP4 packing and block-scaled MMA in
  cuTile Rust); the DGX Spark tutorial was tested on 13.4. Tuning records
  carry the `tileiras` fingerprint they were produced with and warn (not
  refuse) when the host's toolkit differs.
- **Rust**: stable (`rustup`); the cuda-oxide kernels below also use Rust
  1.99.1 with `rust-src`, `rustc-dev` and `llvm-tools`, which rustup installs
  on first build from `oxide-kernels/rust-toolchain.toml`.
- **cargo-oxide** (for the cuda-oxide kernels, on by default):

  ```bash
  cargo +1.99.1 install --locked --git https://github.com/NVIDIA/cuda-rust.git \
      --rev a0aecbf715c896ddda76c56b0cdbd8072a5c251d cargo-oxide
  ```

  The rev must match the pin in `build.rs` (`OXIDE_REV`) and
  `oxide-kernels/Cargo.toml`. On its first run cargo-oxide fetches that same
  commit and builds its rustc codegen backend into `$CARGO_HOME/cuda-oxide/`
  (about a minute). The kernel crate's host dependencies run `bindgen`, so
  clang / libclang (with its resource headers) must be installed; LLVM itself
  is not needed.

### cuda-oxide kernels

`oxide-kernels/` holds grout's whole-SIMT cuda-oxide kernels (the Inkling
decode glue fusion and SIMT GEMVs). `build.rs` compiles them to PTX with
`cargo oxide build --arch sm_120a` on every `cargo build` where they changed
(a copy of the crate under `target/oxide-kernels/`, with its own toolchain,
target dir and a scrubbed environment) and embeds the PTX in the binary, with
the cubin the toolkit's `ptxas` makes of it (without `ptxas`, the driver
compiles the PTX at the first start, 8 s). They
are on by default (`GROUT_INKLING_FUSE=0` / `GROUT_INKLING_SIMT_GEMV=0` turn
them off at run time; about +30% decode t/s on an RTX 5090). Without the
`oxide-kernels` feature (`cargo build --no-default-features --features
download`), or with a loud build warning when no cargo-oxide at the pinned
commit is installed, no PTX is embedded and the engine runs its cuTile
kernels instead; the startup log says which path is active.
`oxide-kernels/` is not a member of grout's workspace, so `cargo test`,
`clippy` and `--workspace` never compile it for the host. Build-time knobs:
`GROUT_CARGO_OXIDE` (a cargo-oxide binary to use as-is) and
`GROUT_OXIDE_ARCH` (default `sm_120a`); at run time `GROUT_SIMT_PTX=<file>`
loads an external PTX instead of the embedded one (kernel development).

## Setup

Place the model directories alongside this repo:

```
parent/
  grout/        # this repo
  hf_models/
    qwen3_4b/   # RTX 5090 / sm_120 benchmark model
    qwen3_32b/  # B200 / sm_100 benchmark model
    inkling_2_mini/  # thinkingmachines/Inkling-2-Mini (see below)
```

Environment is configured via `.cargo/config.toml`:

| Variable | Default | Purpose |
|---|---|---|
| `CUDA_TOOLKIT_PATH` | `/usr/local/cuda-13` | CUDA toolkit location |
| `GROUT_CUBLAS_COMPUTE16` | auto | cuBLAS accumulation mode for decode GEMVs |
| `GROUT_ATTN_BN_DECODE` | `32` | Attention tile size for decode |

## Build and run

```bash
cargo run --release -- \
  --model "../hf_models/qwen3_4b" \
  --prompt "Hello, how are you?" \
  --max-new-tokens 50
```

The first run compiles all cuTile kernels (MLIR -> PTX -> CUBIN). Subsequent runs use the kernel cache.

## CLI options

| Flag | Default | Description |
|---|---|---|
| `--model <PATH>` | (required) | Path to model directory |
| `--prompt <TEXT>` | (required) | Input prompt |
| `--max-new-tokens <N>` | `128` | Maximum tokens to generate |
| `--max-seq-len <N>` | model default | Override max sequence length |
| `--sample` | `false` | Enable sampling (temperature/top-k) |
| `--raw-prompt` | `false` | Skip chat template wrapping |
| `--device-argmax` | `false` | Run greedy argmax on the GPU |
| `--profile` | `false` | Print prefill/decode step averages; with `GROUT_PROFILE_OPS=1` also a per-op table (StepGraph ops only: prefill and warm-up, since decode replays a CUDA graph) |

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `GROUT_CUBLAS_COMPUTE16` | auto | `1` = fp16 accumulate, `0` = fp32. Auto uses fp16 accumulation |
| `GROUT_CUBLAS_COMPUTE16_MAX_M` | unset | Max M dimension for fp16 accumulation |
| `GROUT_CUBLAS_FAST_ALGO` | `default_tensor_op` | cuBLAS algorithm selection |
| `GROUT_FUSED_LM_HEAD_ARGMAX` | `0` | Experimental greedy decode path that fuses LM-head scoring with block argmax and skips materializing logits |
| `GROUT_ATTN_BN_DECODE` | `32` | KV tile size for decode attention |
| `GROUT_PROFILE_OPS` | `0` | `1` = collect the per-op table printed by `--profile` (StepGraph ops only; graph-replayed decode steps are not itemized) |
| `GROUT_PROFILE_SYNC_OPS` | `0` | `1` = synchronize the stream after each profiled op so per-op times are kernel times rather than launch overhead |
| `GROUT_TUNING_RECORD_DIR` | `benchmarks/tuning` | Root of the per-arch tuning records (`<root>/sm_<xy>/*.json`); a missing arch directory warns and falls back to built-in defaults |
| `GROUT_DEBUG_POOL_ALLOC` | `0` | `1` = log tensor pool fallback allocations |

## Inkling-2-Mini

[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(`model_type = "inkling2_loop"`) is a looped MoE transformer: 24 decoder
layers, of which layers 6-17 run three times with shared weights (48 layer
applications per token), 128 routed experts (top-8) per layer, and a hybrid
of sliding-window (1024) and global attention. `grout` detects it from
`config.json` and runs the text decoder, plus (by default, when the file is present) the checkpoint's
multi-token-prediction head for speculative decoding; the vision tower is
not used.

Download the checkpoint (about 20 GB, plus 0.6 GB for `mtp.safetensors`,
the speculative-decoding head; without it decoding is plain) with the bundled downloader:

```bash
cargo run --release --bin grout-download -- --local-dir ../hf_models/inkling_2_mini
# add `--exclude mtp.safetensors` to skip the MTP head; `--dry-run` lists what it would fetch
```

`grout-download [REPO]` (default `thinkingmachines/Inkling-2-Mini`) fetches the
files grout reads (`*.json`, `*.jinja`, `*.safetensors`, `*.txt`; change with
`--include`/`--exclude`) over plain HTTPS. It resumes interrupted downloads,
checks each large file's sha256 while it streams, and skips files that are
already present. `--local-dir` gives the same layout as `hf download
--local-dir` (the two tools recognise each other's files); without it, files
go into the shared Hugging Face cache (`~/.cache/huggingface/hub`, or
`$HF_HUB_CACHE`/`$HF_HOME`), and `--model thinkingmachines/Inkling-2-Mini`
then finds them there with no network access. It reads `HF_TOKEN` (or the
token `hf auth login` saved) for gated or private repos, and `HF_ENDPOINT`.

The Python CLI works too:

```bash
uvx hf download thinkingmachines/Inkling-2-Mini --local-dir ../hf_models/inkling_2_mini
```

Run it:

```bash
cargo run --release -- --model ../hf_models/inkling_2_mini \
  --prompt "Explain in one sentence why the sky is usually blue." \
  --max-new-tokens 256 --reasoning-effort low
```

The prompt goes through the model's chat template (a system line with the
thinking-effort level, then the user turn); the model answers with a
`<|content_thinking|>` block followed by the reply, and stops at
`<|content_model_end_sampling|>`. The output is printed with special tokens.

Inkling-only flags:

| Flag | Default | Description |
|---|---|---|
| `--reasoning-effort <L>` | `high` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number in [0, 0.99] |
| `--prefill-chunk <N>` | `4096` | Tokens per prefill forward pass (also sizes activation buffers, ~2 GB at 4096) |
| `--max-seq-len <N>` | `65536` | KV-cache capacity: 8 full-length global caches plus 40 sliding-window rings of window + prefill chunk rows (8 heads x 128 dims, f16; ~2.4 GiB at 64K) |
| `--temperature`, `--top-k`, `--top-p` | `1.0`, `0`, `1.0` | Sampling parameters (with `--sample`) |
| `--mtp` / `--no-mtp` | auto | Speculative decoding with the DSpark draft head (see below), greedy or plain-temperature `--sample` (not with top-k / top-p / min-p). Default: on when `mtp.safetensors` exists and fits in device memory; `--mtp` requires it, `--no-mtp` turns it off |
| `--deterministic` | `false` | Reproducible output (also on `grout-server`): the draft policy prices rounds from a fixed cost table instead of measured round times, so output depends only on prompt, sampling settings, seed and `--max-seq-len` / `--prefill-chunk`; unseeded sampling uses seed 0 (see below). Also `GROUT_INKLING_DETERMINISTIC=1` |

The model fits a 32 GB GPU because the experts stay in their checkpoint
formats (NVFP4 for layers 0-19, MXFP8 for 20-23) and are dequantized inside
the MoE kernels; the remaining weights are converted from bf16 to f16.

### What the engine implements

Every block follows transformers' `modeling_inkling2_loop.py`:

- **Attention-residual depth attention** instead of plain residuals: learned
  queries attend over the RMS-normalized inputs of the block-boundary layers
  (every 6th layer) plus the current state, for each layer's attention and
  MLP input and the final output.
- **Loop passes 2 and 3** restart from the pre-loop state and gate their
  q/k/v/MLP inputs with *messages* from the previous pass (depth attention
  over its last block state and final hidden state, then a rank-64
  tanh forget/gain gate). Each (layer, pass) has its own KV cache and conv
  states.
- **Attention** has no RoPE. Position comes from a hidden-state-conditioned
  relative bias (16-dim per-head states mixing a bank of 1024 distance
  profiles), causal short convolutions on keys/values (dynamic, per-token
  taps on global layers), and log-scaled queries past 8192 tokens. Queries
  and keys are L2-clipped, values RMS-normalized, each head has a per-token
  sink logit, and the output is sigmoid-gated.
- **MoE**: sigmoid router with a correction bias, top-8 renormalized and
  scaled by 8, softcapped SwiGLU (`softcap(g, 4) * sigmoid(g) * softcap(u, 25)`),
  plus causal short convolutions after attention and after the MLP.

Activations stay in f32 between ops; every op but the prefill dense GEMMs
(cuBLAS on Q8_0 weights dequantized to f16, f32 accumulation) is a cuTile kernel in
`src/inkling/kernels.rs`. Decode replays two captured CUDA graphs (one per
conv-state ping-pong parity; token id and position are read from device
memory) and copies back only the next token, which the graph selects
(softcap, then argmax or Gumbel-max sampling for a plain temperature). Its
dense projections and the unembedding are Q8_0 GEMVs (int8 + an f16 scale
per 32 inputs, as in llama.cpp), and the experts run as per-assignment GEMVs
that dequantize on the fly. Prefill chunks plan the expert assignments on
the device (64-row tiles per expert, no host round trip, so chunks are
enqueued back to back) and run the experts on the block-scaled FP4 / FP8
tensor cores against two-term FP4 / MXFP8 activations, plus a tensor-core
flash-attention variant with the gathered relative bias.
Decode (and any chunk under 16 tokens) uses split-K attention instead: one
CTA per (KV head, key split) handles every query head of the GQA group on
tensor cores, and a merge kernel combines the splits with the sink logit and
output gate, so decode attention stays cheap as the context grows.

Measured on an RTX 5090 with `inkling_bench` (`cargo build --release
--features benchmarks --bin inkling_bench`), which follows `llama-bench`:
`ppN` prefills N random tokens, `tgN` runs N decode steps, `@ dD` first
fills D tokens of context. Each test runs in a fresh process:

| Test | t/s |
|---|---|
| pp512 / pp2048 | ~7100 / ~9350 |
| pp4096 / pp16384 | ~10200 / ~9700 |
| tg128 | ~267 (11-29: ~231, ~175 with `GROUT_INKLING_FUSE=0 GROUT_INKLING_SIMT_GEMV=0`) |
| tg128 @ d4096 | ~253 |
| tg128 @ d16384 | ~136 (older measurement, before the cuda-oxide kernels) |

Inkling-only environment variables:

| Variable | Default | Description |
|---|---|---|
| `GROUT_INKLING_FUSE` | `all` with embedded PTX, else off | Fused cuda-oxide decode glue kernels: comma list of `mix`, `post`, `finish`, `prep` (= `all`), opt-in `gate`, `route`; `0` turns them off |
| `GROUT_INKLING_SIMT_GEMV` | `all` with embedded PTX, else off | cuda-oxide decode GEMVs: `q8`, `moe`, `all`, or `0` |
| `GROUT_INKLING_GUESS` | `up` with embedded PTX, else off | Expert guess (`router2_k`: the next visit's router on this visit's MLP input) and L2 prefetch of the guessed experts' gate/up weights on a side graph stream; `all` adds down weights, `router` only the router, `0` off (cuBLAS router + `route_topk`) |
| `GROUT_INKLING_GUESS_AT` | `attn` | Where the guess prefetch forks off a visit: `qkv`, `attn`, `o` |
| `GROUT_INKLING_GUESS_VERIFY` | `8` | Guess prefetch also for verify rounds of up to this many rows (`0`: decode only); `GROUT_INKLING_GUESS_N` (8) experts in all |
| `GROUT_INKLING_PF_DOWN` | on (with the guess) | Decode: L2 prefetch of the routed experts' down weights right after routing; `0` off |
| `GROUT_INKLING_MOE_R2` | on | NVFP4 expert GEMVs with two rows per lane group (shared activation loads); `0` off |
| `GROUT_INKLING_GATE2` | on with embedded PTX | Loop message gates as two cuda-oxide launches (down; blend + norm by the last CTA); `0` keeps the cuTile chain |
| `GROUT_INKLING_SIMT_DRAFT` | `all` with embedded PTX, else off | cuda-oxide DSpark draft-head kernels: `markov` (Markov step + logits/argmax/confidence in two launches, int8 head only), `norm` (whole-row draft norms); `0` keeps the cuTile kernels. Changes drafts in near-ties only, never outputs |
| `GROUT_INKLING_MARKOV_L2` | `last` | L2 cache policy of the int8 Markov head's loads in `markov_logits_k`: `last` (`evict_last`, the head stays in L2 across a draft's steps) or `normal` |
| `GROUT_INKLING_DRAFT_Q8` | on with embedded PTX | DSpark draft block projections (q/k/v, o, gate/up, down) as Q8_0 rounded on the device at load, on the verify Q8_0 MMA kernels (0.38 instead of 0.59 GiB, -0.14 ms a round, same acceptance); `0` keeps f16 + cuBLAS |
| `GROUT_INKLING_GATE_CHAIN` | on | Loop visits: the k / v projections follow their message gates on the side streams (no join + re-fork); `0` off |
| `GROUT_SIMT_PTX` | unset | Load the cuda-oxide kernels from this `.ptx` file instead of the embedded PTX |
| `GROUT_SIMT_CUBIN` | `1` | `0`: compile the embedded PTX in the driver (8 s when its cache is cold) instead of loading the cubin built from it |
| `GROUT_INKLING_MOE_{UP,DOWN}_{BR,BK}` | `64`/`256`, `128`/`64` | Decode expert-GEMV tile shape (rows x K per step) |
| `GROUT_INKLING_MOE_LATENCY` | `2` | Load-pipelining hint of the decode expert GEMVs |
| `GROUT_INKLING_ATTN_SPLITS{,_SLIDING}` | `32`, `16` | Key splits of decode attention for global / sliding layers (powers of two <= 64) |
| `GROUT_INKLING_ATTN_MIN_TILES` | `1` | Minimum 64-key tiles per split |
| `GROUT_INKLING_SIMT_ATTN` | `i8` with embedded PTX, else off | cuda-oxide decode / verify attention: `i8` (int8 global caches), opt-in `f16` (sliding rings, f16 global) and `draft` (DSpark block attention), `all`, or `0` (tile kernels) |
| `GROUT_INKLING_SPARSE` | unset (off) | `<budget>[,<local>[,<pct>%]]` or `<pct>%`: lossy block-sparse global attention for decode / verify: the `max(budget, pct% of the far blocks)` 64-key blocks with the highest score bound plus the last `local` (default 32) blocks (study only: see src/inkling/TODO.md, 2026-11-30 round 2) |
| `GROUT_INKLING_HI_EMU` | unset (off) | study only: `<mode>[,<local tiles>]`, the int8 decode attention reads key tiles older than the last `local` with only the high nibble of the codes (mode bits: 1 = K, 2 = V; 4 = load only half of each row, for timing, wrong values) |
| `GROUT_INKLING_ATTN_MT` | `2` with embedded PTX | Verify blocks of 6-10 rows (two 16-row tiles of the GQA group) on the int8 global caches: one `attn_decode_i8_mt` CTA per key range serves both tiles (each key block read from DRAM once); `1` keeps one CTA per tile |
| `GROUT_INKLING_ATTN_MT_SPLITS` | `16` | Key splits of `attn_decode_i8_mt` for verify (power of two <= 64) |
| `GROUT_INKLING_DRAFT_KV8` | on with embedded PTX | The DSpark draft's global layer keeps an int8 KV cache (target's format, ~2.1 KiB/token instead of 4 KiB) read by `attn_decode_i8_mt` in draft mode; `0` keeps f16 (tile `draft_attn_split`). Changes drafts only, never the output |
| `GROUT_INKLING_MARKOV_Q8` | on | The DSpark Markov head's folded LM head as int8 with a scale per row (51 MB, stays in L2 across a draft's Markov steps) instead of f16 (102 MB, re-read from DRAM every step); `0` keeps f16. Drafts only (same acceptance, rounds -0.1 ms) |
| `GROUT_INKLING_MOE_MMA` | unset (off) | Opt-in (with `GROUT_INKLING_MOE_MMA2=off`): verify blocks of at least this many rows run the NVFP4 experts on the tensor-core dedup kernels (`moe_*_nvfp4_dedup_mma_*`: 16 weight rows x 8 tokens per `mma.sync`, each distinct expert read once). Slower than the SIMT / tile dedup kernels at every size as written (r4 +0.5 ms) |
| `GROUT_INKLING_MOE_MMA2` | on | Verify blocks of 2-16 rows run the NVFP4 experts on the streaming tensor-core dedup kernels (`moe_*_nvfp4_dedup_mma2_*`: each warp one 16-row m-tile over all of K, 16-byte weight loads, each distinct expert read once; exact products, f32 sums in MMA order). Round cost at 2.6K r2 -2%, r4 -6%, r8 -11%, r16 -17%. `off` = the SIMT (<= 5 rows) / tile dedup kernels; `<nb 3\|6\|auto>,<up warps>,<down warps>,<min rows>` to tune |
| `GROUT_INKLING_MOE_SIMT_MAX` | `5` | With `GROUT_INKLING_MOE_MMA2=off`: most verify rows on the SIMT dedup NVFP4 kernels (bit-identical to decode), the tile dedup kernels above |
| `GROUT_INKLING_CONF_WINDOW` | `margin` | Draft-confidence windows: draft the whole block, then verify the window with the most expected tokens per second, each draft's acceptance estimated from its confidence bin (`margin`: score margin over the runner-up; `q`: the draft head's probability; `off`: window picked before drafting from per-position acceptance) |
| `GROUT_MTP_CONF` | unset | `trace`: one `mtp-conf` stderr line per DSpark round (drafts' probabilities and margins, accepted count) |
| `GROUT_MTP_TIMING` | unset | `1` prints host-side time per speculative round phase |
| `GROUT_INKLING_SHORT_ATTN` | `128` with embedded PTX | Prefill chunks of 22 to this many tokens at 8K+ tokens of context run the int8 global layers' attention on the decode / verify flash-decode kernel (int8 codes read directly) instead of the segmented dequantize + tensor-core path; `0` off |
| `GROUT_INKLING_FAR_I8` | `qk` with embedded PTX | Prefill far attention of the int8 global layers (keys more than 1024 back) straight from the int8 cache on int8 tensor cores (cuda-oxide `attn_far_i8`: Q quantized to int8 per 64 channels, exact int32 Q K^T, P V in f16 with f32 accumulation): `qk`, `h` (P V accumulated in f16 per 64-key tile, ~1% faster), or `0` (the dequantize + f16 tile path). Lossy (Q rounding), KL within the chunk-size noise floor; prefill +20-26% at 131K, +34-39% at 245K (`h`: +24-31%, +39-43%) |
| `GROUT_INKLING_Q8D` | `64` with embedded PTX | Prefill chunks of 9 to this many tokens (max 64) run the Q8_0 dense projections on `gemm_q8d_mma` (weights dequantized in registers exactly as `q8_dequant`, f16 tensor-core MMAs, f32 accumulate) instead of `q8_dequant` + cuBLAS; `0` / `off` restores the old path (`GROUT_INKLING_Q8D_W4=1`: all on the 4-warp variant, a summation-order control for numerics checks) |
| `GROUT_INKLING_PREFILL_ATTN_MIN` | `22` | Chunks shorter than this (max 22) run every attention layer on the split-K decode / verify kernels |
| `GROUT_INKLING_MSG_MIN_CTAS` | `340` | Prefill `msg_gate_apply` on chunks under 1024 tokens: fewer token blocks per CTA until the grid has this many CTAs (`0`: always 8); same results |
| `GROUT_INKLING_MERGE_CW` | `32` | Channels per `attention_far_merge` CTA (`32`, `64`, `128`); same results |
| `GROUT_INKLING_SPEC_K` | unset | `0`..`7`: verify that many drafts every round instead of the draft policy (`7` = whole block, `0` = plain steps) |
| `GROUT_INKLING_DETERMINISTIC` | unset | `1`: as `--deterministic` (for tests and benches) |
| `GROUT_SERVER_PREFIX_SNAPSHOT` | on | `grout-server`: a pinned snapshot at the end of a prompt's leading system messages (system prompt + tool declarations), so a new session of the same agent (or a sub-agent) resumes there instead of re-prefilling them; splits the first such prefill (>= 512 tokens) there; `0` off |
| `GROUT_INKLING_EAGER_BACKUP` | on | Copy the newest (and the pinned) snapshot's sliding-ring rows to pinned host memory on a side stream when a generation ends, so the next prompt's prefill doesn't stop for the ~7 ms copy when it wraps the rings past them; `0`: copy only when needed, on the main stream |
| `GROUT_SERVER_PARALLEL_ENCODE` | on | `grout-server`: encode long new prompt segments in ~4 KiB pieces cut at line starts in parallel (exact for the Inkling pre-tokenizer; checked against the tokenizer's config at start); `0` encodes each segment whole |
| `GROUT_IMAGE_MAX_TOKENS` | `1024` | `grout-server --image`: most prompt tokens one image may take (one per 40x40 pixels); larger images are downscaled to fit. Also sizes the encoder's activations (borrowed from the prefill scratch) |

### Speculative decoding (DSpark, on by default)

`mtp.safetensors` is not a DeepSeek-style chained MTP head but a
DSpark/DFlare block drafter (`src/inkling/dspark.rs`, after vLLM's
`vllm/models/inkling2/nvidia/dspark.py`). Each round drafts 7 tokens in a
single forward of 3 small dense layers: the last committed token plus 7 mask
embeddings attend bidirectionally to each other and to context K/V that
every draft layer builds from four target features ("taps": the partial
block state at layer visits 5, 23 and 41 and the final-norm output) of every
committed position. A rank-256 recurrent head then corrects the 7 rows'
logits one at a time, conditioned on the previously drafted token.

The target verifies the anchor and the 7 drafts in one 8-token forward that
does not advance it: every row gets logits and a device argmax, and the conv
states are not advanced but their inputs are recorded, so `commit(k + 1)`
can rebuild the state after any accepted prefix with one kernel. The verify
MoE runs decode's per-assignment expert GEMVs, and its dense projections and
unembedding use the same Q8_0 weights as decode (8-row tensor-core GEMM), so
verify logits stay within a few 1e-4 of decode's (more where a routing
near-tie flips an expert). The
commit, draft and verify phases each replay a captured CUDA graph, with one
small upload and one readback per round. Greedy output matches plain greedy
decoding except where MoE-routing near-ties flip a token.

Greedy decode on an RTX 5090 (2026-12-10; CLI `grout`, 256 new tokens, a fresh process per
run, mean of 2 runs; acceptance depends on the text):

| Prompt | tokens/round | plain t/s | MTP t/s | speedup |
|---|--:|--:|--:|--:|
| code: Python CSV parser with type hints, docstring and tests | 2.74 | 267 | 387 | 1.45x |
| chat: TCP vs UDP comparison | 2.11 | 267 | 313 | 1.17x |
| prose: short story about a lighthouse keeper | 1.97 | 266 | 297 | 1.11x |

A verify round costs more than a decode step (startup timing on the same card: 3.8 ms
for a plain step, 5.6 ms for a round with one draft, 8.4 ms with seven), mostly because
more tokens route to more distinct experts per layer. Each round therefore picks how many drafts to verify (0-7, 0 being a plain
decode step) for the most expected tokens per millisecond, from running
per-position acceptance and round costs it measures online, seeded by
timing every size at startup (`src/inkling/draft_policy.rs`).
`GROUT_INKLING_SPEC_K=<0..7>` fixes the count instead.

Because those costs are wall times, the picks, and so the verify batch
sizes, differ run to run, and verify and decode round logits differently:
with the same seed, two runs agree until a near-tie breaks the other way
(greedy and sampled alike). `--deterministic` (`GROUT_INKLING_DETERMINISTIC=1`)
makes the output reproducible: the policy prices rounds from a static
per-depth cost table (`FIXED_MS` in `draft_policy.rs`, measured with
`examples/inkling_verify_bench.rs`; re-bake it after kernel changes) and
reads no clock, and each request starts from the prior acceptance. Every
pick then follows from the context depth and the tokens committed so far.
Same prompt, settings and seed give byte-identical output across server
restarts, repeats and a busy GPU, at the adaptive policy's speed (see
src/inkling/TODO.md). On `grout-server`, a request that reuses cached
tokens (`cached_tokens` > 0) also depends on how they were computed (in
other prefill chunks, or decoded as an earlier reply), so it is a function
of the request sequence; with `--no-prefix-cache` each request stands alone
(an exact repeat of the previous prompt re-prefills it either way).

It is on by default (`--no-mtp` disables it, `--mtp` makes a missing head an
error). Without `mtp.safetensors`, or when the head (~0.9 GiB plus 4.5 KiB per
token of context: the global draft layer's K/V and RoPE tables; the two
sliding-window draft layers keep fixed rings) would not fit next to the KV
caches at a long `--max-seq-len`, the engine logs `speculative decoding off: ...` and decodes plainly. Prefill is
~1.5% slower (the draft context is written for every prompt token; its
sliding-window layers only for the last 1024).

### Validating against transformers

`scripts/inkling_reference.py` runs transformers' own `Inkling2LoopForCausalLM`
on the same checkpoint (keeping the experts quantized, so it fits a 32 GB
GPU) and dumps token ids, per-layer hidden states and logits. The ignored
`inkling_reference` test compares the engine against that dump:

```bash
uv run scripts/inkling_reference.py --model ../hf_models/inkling_2_mini \
  --prompt "Explain in one sentence why the sky is usually blue." \
  --steps 24 --out /tmp/inkling_ref.safetensors          # add --dtype float32 for an fp32 reference
GROUT_INKLING_REF=/tmp/inkling_ref.safetensors \
  cargo test --release --test inkling_reference -- --ignored --nocapture
```

transformers has no DSpark implementation. `scripts/inkling_dspark_reference.py`
is a plain-torch fp32 port of the draft that takes grout's own taps from
`examples/inkling_mtp_dump.rs`, so it checks the draft kernels in isolation
(context K/V, draft hidden state, base logits and the 7 sequential drafts).
The ignored `inkling_mtp` tests check that verify + commit continue exactly
like decode steps (logit error and argmax), and that `--mtp` output matches
plain greedy output up to near-ties:

```bash
cargo run --release --example inkling_mtp_dump -- ../hf_models/inkling_2_mini /tmp/mtp_dump.safetensors
uv run scripts/inkling_dspark_reference.py --model ../hf_models/inkling_2_mini \
  --dump /tmp/mtp_dump.safetensors
GROUT_INKLING_MODEL=../hf_models/inkling_2_mini \
  cargo test --release --test inkling_mtp -- --ignored --nocapture --test-threads 1
```

### OpenAI-compatible server (`grout-server`)

`grout-server` serves Inkling-2-Mini over the OpenAI chat-completions API, enough
for agent harnesses such as [pi](https://github.com/earendil-works/pi):

```bash
cargo build --release --bin grout-server
flock /tmp/gpu.lock ./target/release/grout-server --model ../hf_models/inkling_2_mini \
  --port 8080
```

The default context is 65536 tokens (`--max-seq-len`; 131072 needs about 4.8 GiB of KV
thanks to the sliding-window rings).

- `POST /v1/chat/completions`, streaming (SSE) or not, plus `GET /v1/models` and `/health`.
- The prompt is the checkpoint's own `chat_template.jinja`, rendered on minijinja
  with transformers' extensions (`tojson(sort_keys, separators)`, `raise_exception`,
  `{% generation %}`). `scripts/chat_template_reference.py` regenerates the golden
  renderings that `cargo test --lib server::` checks byte for byte, token ids included.
- Tools: `tools` are declared to the model; its `name<|content_invoke_tool_json|>{"name","args"}`
  messages come back as `tool_calls`, with arguments streamed as they are generated.
  Tool results (`role: tool`) and earlier tool calls (string `arguments`) are accepted.
- Reasoning streams as `reasoning_content` and is accepted back on assistant
  messages (also as `reasoning`). `reasoning_effort` (`none`..`max` or a number in
  `[0, 0.99]`), or `chat_template_kwargs`, sets the template's thinking effort.
- `developer` messages are system messages.
- Images (`--image`): `image_url` / `input_image` / `image` content parts with a
  `data:image/...;base64,` URL (PNG, JPEG, GIF first frame, WebP; http(s) URLs get
  a 400). Each image costs one prompt token per 40x40 pixels; larger images are
  downscaled to fit `GROUT_IMAGE_MAX_TOKENS` (default 1024 tokens, about
  1280x1280). The vision encoder (23-layer ViT + merger, `src/inkling/vision*.rs`)
  runs on the engine thread before the prefill. Its weights take 0.6 GiB of device
  memory, allocated before the KV caches: near the memory limit that is about
  38K fewer tokens of `--max-seq-len` (about 30K with DSpark on). Its activations
  (~300 MiB at the default cap) live in the engine's prefill scratch, idle
  between requests; whatever does not fit there (a small `--prefill-chunk`) gets
  its own allocation, logged at start. The prefix cache keys images by
  content: a follow-up turn neither decodes nor re-encodes the images it already
  holds, and a changed image re-prefills from before it. Without `--image`,
  requests with image parts are rejected with a 400.
- Sampling: `temperature`, `top_p`, `top_k`, `max_tokens` / `max_completion_tokens`.
  Server-side defaults apply when a request sets none: `--temperature` (1.0, the
  checkpoint's generation_config) and so on. Greedy and plain-temperature requests
  (no top-k / top-p / min-p) decode speculatively with the DSpark drafter, sampled
  ones by exact rejection sampling (same distribution as plain sampling), falling
  back to plain decode steps where rounds don't pay; `--no-mtp` disables it,
  `--deterministic` makes it reproducible (fixed costs, unseeded requests get
  seed 0). The
  draft head is skipped, with a log line, when `mtp.safetensors` is missing or it
  doesn't fit next to a long `--max-seq-len` (4.5 KiB per token, keeping 768 MiB
  of device memory spare, `GROUT_INKLING_MTP_RESERVE_MIB`; on a 32 GB card with
  ~3.9 GB of desktop use the limit is around 250K, ~320K with
  `--prefill-chunk 2048`).
- Prefix caching: requests run one at a time on the engine's session reuse
  (`generate_ids` keeps its caches; see src/inkling/TODO.md). A prompt that extends the
  previous prompt plus reply (an agent loop) prefills only the new tokens. One that
  diverges rolls back to the newest conv-state snapshot before the difference.
  `usage.prompt_tokens_details.cached_tokens` reports the reuse. `--no-prefix-cache`
  resets before every request. The ignored `inkling_prefix_cache` test checks that
  resumed logits match a fresh prefill through the `generate_ids` paths the server uses.
- Overlong prompts get `400 context_length_exceeded` ("Input length (N) exceeds model's
  maximum context length (M)."), which pi recognizes for auto-compaction. A client
  disconnect stops generation at the next token.
- Startup warms every prefill kernel variant (~90 s; JIT is not cached across runs).
  `--skip-prefill-warmup` skips that, and the first request of each new chunk-length
  regime then pays a 1-3 s compile.

pi provider entry (`~/.pi/agent/models.json`). `thinkingLevelMap.off = "none"` makes
pi's thinking "off" disable thinking instead of leaving the template default (0.9):

```json
"grout": {
  "baseUrl": "http://127.0.0.1:8080/v1",
  "api": "openai-completions",
  "apiKey": "none",
  "compat": { "supportsDeveloperRole": true, "supportsReasoningEffort": true, "maxTokensField": "max_tokens" },
  "models": [{
    "id": "inkling-2-mini", "name": "Inkling-2-Mini (local grout)",
    "reasoning": true, "thinkingLevelMap": { "off": "none" },
    "input": ["text", "image"], "contextWindow": 65536, "maxTokens": 16384,
    "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
  }]
}
```

Then `pi --model grout/inkling-2-mini --thinking low`. `"image"` in `input` lets pi
send images; start the server with `--image` for that, or use `["text"]`.

Nemotron decision model, as a `classifier` entry on its own provider (different
port and API from the chat server above; pi 1.11+ declares decision models with
`"type": "classifier"` in `models.json`). Start it with `./run_decision.sh`
(default `127.0.0.1:8090`, `--max-seq` 32768):

```json
"grout-decision": {
  "name": "Local Nemotron Decision",
  "baseUrl": "http://127.0.0.1:8090/v1",
  "apiKey": "local",
  "models": [{
    "type": "classifier",
    "id": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
    "name": "Nemotron 3.5 Decision 8B (local grout)",
    "api": "typesafe-system-one", "input": ["text"], "contextWindow": 32768,
    "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
  }]
}
```

pi's `typesafe-system-one` API posts to `<baseUrl>/systemone`, which is
grout-decision's vLLM-native route (`src/nemotron_decision/API.md`); `bool`
questions go out as `noul`. The `id` must match the server's
`--served-model-name` (the default above), and `contextWindow` should track
`--max-seq`. `input` stays `["text"]`: grout-decision rejects image inputs.
Decision models never appear in `/model`; they are reached from `codemode`
scripts via `models.getAvailableOfType("classifier")` / `models.classify()`, so
enable codemode in `~/.pi/agent/settings.json` (`"defaultTools": ["+codemode"]`).

## Qwen4-35B-A3B

Text-only Qwen4-35B-A3B (hybrid GDN / QSA attention, 256-expert MoE, hyper-connections,
engram/PLE) from the RadixArk NVFP4 checkpoint: NVFP4 experts, BF16 dense weights converted
to Q8_0 at load (20.17 GiB on the device). Status, gates and numbers: `src/qwen4/TODO.md`;
next phases: `plans/done/PLAN_QWEN4_NEXT.md`.

```bash
cargo run --release --bin grout-download -- RadixArk/Qwen4-35B-A3B-NVFP4 \
  --local-dir ../hf_models/qwen4_35b_a3b_nvfp4

# CLI (greedy by default; --reasoning-effort off|low|high|xhigh)
./target/release/grout --model ../hf_models/qwen4_35b_a3b_nvfp4 \
  --prompt "Explain in two sentences why the sky is blue." --reasoning-effort off

# OpenAI-compatible server (grout-server picks the Qwen4 path from config.json's
# model_type), model id "qwen4-35b-a3b", 127.0.0.1:8080, 32K context by default
./run_qwen4.sh
MAX_SEQ_LEN=131072 ./run_qwen4.sh --reasoning-effort off
```

`run_qwen4.sh` defaults to `MODEL=../hf_models/qwen4_35b_a3b_nvfp4`; it also reads `PORT`,
`HOST`, `MAX_SEQ_LEN`, `PREFILL_CHUNK`. Thinking is set per request with `reasoning_effort`,
`enable_thinking` or `chat_template_kwargs`; for pi use
`"compat": {"thinkingFormat": "qwen", "supportsReasoningEffort": true}`. Sampling defaults
follow the model card (thinking T 1.0 / top-p 0.95 / top-k 20; off T 0.7 / top-p 0.8 /
top-k 20 / presence 1.5).

Greedy decode on an RTX 5090 (2026-12-10; `qwen4_bench --spec --classes chat,code,prose -n 256
-d 0,4096,32768 -r 2`: the prompt is a task after D tokens of repository text, 256 new
tokens, mean of 2 runs; t/s plain / with MTP):

| Prompt | d0 | d4096 | d32768 |
|---|--:|--:|--:|
| code: Python CSV parser with type hints, docstring and tests | 316 / 493 (1.56x) | 280 / 450 (1.61x) | 278 / 436 (1.57x) |
| chat: TCP vs UDP comparison | 317 / 501 (1.58x) | 279 / 431 (1.54x) | 279 / 417 (1.49x) |
| prose: short story about a lighthouse keeper | 317 / 408 (1.29x) | 280 / 363 (1.30x) | 278 / 342 (1.23x) |

Defaults: decode runs as CUDA graphs (`GROUT_QWEN4_GRAPHS=0` for eager); MTP speculative
decoding is on when the draft layer fits next to the context (`--mtp` / `--no-mtp`); the KV
cache is NVFP4 (`--kv-dtype`); `--max-seq-len auto` picks the largest context that fits; the
server keeps prefix snapshots, so an edited history resumes from the shared prefix instead of
re-prefilling. Images are off unless `--image` is passed. Limits: tested only on an RTX 5090
(32 GB); `tool_choice` values other than `"none"` are not enforced. Measurements and open
items: `src/qwen4/TODO.md`.

## Muse-Glimmer-1.5-30B

Status, gates (also the failed ones) and numbers: `src/glimmer/TODO.md`.

```bash
cargo run --release --bin grout-download -- meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --local-dir ../hf_models/muse_glimmer_1_5_nvfp4
cargo run --release --bin grout-download -- meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir ../hf_models/muse_glimmer_1_5_nvfp4_assistant   # the drafter, optional

cargo build --release --bin grout-server   # again after changing the sources: the script does not build
./run_glimmer.sh          # OpenAI-compatible server, 127.0.0.1:8080, the longest context that fits
./run_glimmer.sh --help   # environment variables, options, a curl example
```

Speculative decoding is on when the drafter is there and fits (`--mtp` / `--no-mtp`); it does not change the text. One
prompt each through the server on an RTX 5090, default sampling, tok/s plain / with the drafter: chat 95 / 181, code
95 / 279, after a 98K-token prompt 89 / 195. `--max-seq-len auto` picks the longest context that fits. The global KV cache is
NVFP4, which costs +0.006 to +0.009 nats/token on long decodes; `--kv-dtype f16` (`KV_DTYPE=f16 ./run_glimmer.sh`) avoids
that for 3.6x the memory per token; both read prompts equally fast (300K tokens in 125 s). The model reasons at effort xhigh unless told otherwise
(`--reasoning-effort`, or `reasoning_effort` per request) and reasoning counts towards `max_tokens`. JPEG input is decoded
slightly differently from libjpeg-turbo, which moves the model's output more than PNG input does; response schemas are
prompted, not enforced.

## Architecture

```
main.rs         CLI (clap + tokio)
config.rs       Qwen3Config deserialization from config.json
loader.rs       SafeTensors weight loading (mmap -> fp16 -> GPU)
kernels.rs      cuTile Rust GPU kernels (#[cutile::module])
cublas.rs       cuBLAS GEMM/GEMV wrapper (via cudarc)
model.rs        Qwen3Engine: StepGraph IR, forward pass, generation loop
inkling/        Inkling-2-Mini: config, weight loading, cuTile kernels, engine,
                DSpark speculative decoding (dspark.rs, dspark_kernels.rs)
server/         OpenAI-compatible server: chat template, output parser,
                engine worker thread, axum routes (binary: server_main.rs)
```

### Execution model

The engine uses a **StepGraph IR** — a sequence of ops (GEMM, RmsNorm, RoPE, Attention, etc.) compiled once per sequence length class (prefill vs decode). For decode, the graph is captured as a **CUDA graph** for replay without CPU overhead.

Key execution path:
1. **Prefill**: Encode the full prompt in one pass (batched GEMM + flash attention)
2. **CUDA graph capture**: Run one decode step to capture the graph
3. **Decode loop**: Replay the captured graph, updating only token ID and position via `memcpy_htod_async`

### Kernels

All GPU kernels are written in cuTile Rust's DSL (`#[cutile::module]`), which compiles Rust to MLIR to PTX:

- `embedding_batch_f16` — batched token embedding lookup
- `rms_norm_f16` — RMS normalization
- `add_rms_norm_f16` — fused residual add + RMS norm
- `add_rms_norm_decode_raw_f16` — decode-specialized fused residual add + RMS norm
- `rope_seq_f16` / `rope_seq_dynpos_f16` — rotary position embeddings
- `kv_cache_update_seq_f16` / `kv_cache_update_seq_dynpos_f16` — KV cache write
- `qk_norm_rope_kv_prefill_raw_f16` / `qk_norm_rope_kv_decode_raw_f16` — fused Q/K norm + RoPE + KV-cache write paths
- `flash_attn_causal_seq_f16`, `fmha_prefill_*`, `fmha_decode_gqa_split` — prefill/decode attention kernels
- `splitk_reduce_merge` — decode split-K attention merge
- `silu_mul_2d_f16` — SiLU activation * up projection
- `add_2d_f16` — element-wise add
- `argmax_blocks_f16` — block-parallel argmax for greedy decoding
- `gather_row_f16` — single-row extraction

cuBLAS handles the linear projections (GEMM/GEMV) via `cublas.rs`.

## Benchmarking

The paper-facing benchmark harness lives in [`benchmarks/`](benchmarks/README.md).
It compares Grout against SGLang and vLLM by default, with llama.cpp and
TRT-LLM available as opt-in baselines.

Run the current RTX 5090 / sm_120 sweeps from the repository root:

```bash
./benchmarks/sweep_tg_sm120.sh
./benchmarks/sweep_pp_sm120.sh
```

Run the B200 / sm_100 profile by overriding the model path as needed:

```bash
MODEL_HF=../hf_models/qwen3_32b ./benchmarks/sweep_tg_sm100.sh
MODEL_HF=../hf_models/qwen3_32b ./benchmarks/sweep_pp_sm100.sh
```

The sweep scripts use driver-controlled clocks by default. They still accept
an optional MHz argument for debugging clock-locked runs, but paper runs should
either leave clocks unlocked or explicitly disclose the lock policy.

### Current result bundles

The paper-facing numbers live in the sweep aggregates, not in manually updated
tables. Use `aggregate.csv` for plots and `aggregate.md` for quick inspection.

- RTX 5090 / Qwen3-4B TG sweep:
  `benchmarks/results/sweep/20260508_111703_plus_115728_tg8192/`
- RTX 5090 / Qwen3-4B PP sweep:
  `benchmarks/results/sweep/20260508_114340/`
- B200 / Qwen3-32B final results:
  `benchmarks/results/final/b200_qwen3_32b/`

The B200 results are also indexed in
[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

For a direct Grout-only run:

```bash
cargo build --release --features benchmarks --bin grout_bench
target/release/grout_bench \
  --model "../hf_models/qwen3_4b" \
  --prompt "Hello, how are you?" \
  --max-new-tokens 512 \
  --max-seq-len 4096 \
  --reps 10 \
  --warmup-reps 3 \
  --ignore-eos \
  --quiet
```

See [`benchmarks/README.md`](benchmarks/README.md) for benchmark
policy, engine versions, and canonical run commands.
