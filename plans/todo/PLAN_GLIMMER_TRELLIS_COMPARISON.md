# Muse Glimmer 1.5: compare the MLP formats at long context

Status: steps 1, 2, 3 and 5 run 2026-12-21/22, results and verdict in `src/glimmer/TRELLIS.md` §5f. Step 4 (agent tasks) is open; the
default is unchanged.

## Question

`run_glimmer.sh` uses the R7_hm trellis MLPs by default. That choice rests on texts of at most 12,287 tokens. Agent sessions decode at a median
depth of about 82K tokens ([agentic coding plan](PLAN_GLIMMER_AGENTIC_CODING.md)). So:

1. Does R7_hm stay at least as close to BF16 as the checkpoint's NVFP4 MLPs at 32K to 128K, in prefill and in decode?
2. Do the smaller files lose more with depth, or could one of them be the better default for long sessions?
3. Does any difference show in agent tasks, not only in KL?

## Formats

Known so far (`src/glimmer/TRELLIS.md` §5e): prefill KL against BF16 over 4,179 rows, speed at small depth.

| MLPs | GiB | KL | loss delta | decode tok/s | DFlash sampled tok/s | role here |
|---|--:|--:|--:|--:|--:|---|
| NVFP4 (checkpoint) | 10.86 | 0.0676 | +0.037 | 95.0 | 241 | baseline |
| `mlp_l16_r7_hm` | 9.05 | 0.0644 | +0.030 | 106.1 | 265 | current default |
| `mlp_mix_8.28g_hm` | 8.28 | 0.0761 | +0.038 | 111.0 | 276 | candidate |
| `mlp_l16_r6_hm` | 7.84 | 0.0827 | +0.032 | 114.6 | 264 | candidate |
| `mlp_mix_7.38g_hm` | 7.38 | 0.0901 | +0.032 | 117.2 | 286 | only if R6 holds up |
| `mlp_l14_r5_hm` | 6.64 | 0.1228 | +0.054 | 121.8 | 287 | lower end, KL only |

The DFlash column includes each format's own text, so it does not compare formats exactly. The KV and prefill formats are the server's
defaults (`nvfp4,own,fp8`, `w4a4x2`, chunk 8192) unless a step says otherwise. NVFP4 KV has its own error, which may hide small differences between MLPs:
repeat the deepest KL point with f16 KV.

## What is missing in the tools

- **References**: the BF16 logits in `muse_glimmer_ref/kld` end at 12,287 tokens. Longer ones have to be made.
- `examples/glimmer_needle.rs` and `examples/glimmer_splits.rs` have no `--trellis-mlp`.
- `glimmer_kld --mode kv` compares two KV formats at any depth without a reference. A counterpart for MLP files does not exist
  (`--splices` compares files in one run, but on the reference sets).
- Nothing measures success on agent tasks.

## Steps

### 1. Long references
Extend `scripts/glimmer_kld_reference.py` with long sets: code, tool conversation and prose, 131,072 tokens each, public or synthetic text only
if anything of it is committed. Store logits of sampled rows (about 300 around each of 8K, 32K, 64K, 96K and 128K).
The script goes layer by layer, so the weights are no problem; check host and device memory for the hidden states and the global attention
at 32K before the full length. Run under `gpu-run -M`.

Sanity check: the first 12K tokens of a long set must give the KL that a 12K run of the same text gives.

### 2. KL and loss by depth
- **Prefill**: all six formats, `glimmer_kld --mode prefill` on the long sets, reported per depth band.
- **Decode**: NVFP4, R7_hm, mix_8.28g and R6, `--mode decode --arith fast --block 16`, 1,024 tokens from 32K, 64K and 120K. In `fast`, blocks of 16 give the bits
  of one-at-a-time decoding.
- Pair the rows of two formats (`--dump-rows`) and give intervals from resampling documents or stretches, not rows. Earlier tool-chat numbers
  hung on a single row, so also give the median and the result without the worst row.

### 3. Behaviour at depth
- **Needles**: five facts at 32K, 131K and 300K, NVFP4 and R7_hm first (after adding `--trellis-mlp`). It catches breakage, not small losses.
- **Draft acceptance on fixed texts** at 64K and 100K of context (`dflash_fixed_texts` with a long prefix): every format scored on the same texts, so that
  tokens per round are comparable.
- **Image gate** (`multimodal_end_to_end`) with R7_hm. It already fails with NVFP4 KV, so report the change against NVFP4 MLPs.

### 4. Agent tasks
A fixed set of small coding tasks with a mechanical check (tests pass), run through the server by an agent client in a sandbox. Same prompts and
seeds for every format, several seeds per task, half of the tasks started behind a long context. NVFP4, R7_hm and the best smaller file.
Fix the number of runs beforehand from the difference worth detecting: 100 runs per format show only differences of about 15-20 points, so
this step can rule out a clear loss, not a small one. Report failures by kind (malformed tool call, wrong edit, gave up, ran out of tokens).

### 5. Speed at depth
`glimmer_bench --blocks 1,8,16` at 1K, 64K and 128K, ABBA, one process per run, and a 300K prefill. For R7_hm on 2026-12-21 (one run): 8 rows 9.95 ms at 1K,
11.27 at 64K, 12.43 at 128K. Global attention costs the same for every format, so the smaller files' advantage shrinks with depth.

## Decision rules (fixed before measuring)

- **R7_hm stays the default** if at every depth its prefill and decode KL are at most 1.05x NVFP4's, or the paired interval includes
  1.05x, its loss is not more than 0.005 nats/token worse, and steps 3 and 4 show no clear loss.
- **A smaller file becomes the default** only if it meets the same limits. By the known KL none does at short context, so this needs a
  different result at depth; otherwise the smaller files stay options for memory and speed.
- **If R7_hm fails at depth only**, look first at which layers and which part (`gate_up`, `down`) cause it: more importance data from long
  texts (`scripts/glimmer_trellis_calibration.py`) costs nothing at run time.

A missed limit is reported as missed, also if the default stays.

## Order

Step 1 blocks step 2. Steps 3 and 5 are independent of it and can go first; step 4 goes last, with the formats that are still candidates.
Results go to `src/glimmer/TRELLIS.md`.
