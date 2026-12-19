# Muse Glimmer 1.5: status, measurements, open work

## SIMT: dense W4A16 projections and residual glue (`simt_gemv.rs`, `oxide-kernels/src/glimmer.rs`)

One kernel family for decode and verify (1-16 rows): e2m1 x e4m3 made exact f16 in registers, `mma.sync.m16n8k16` into f32, K split
over `W` warps, sums added in warp order, then `weight_scale_2`. The arithmetic does not depend on the number of rows, so a verify row has
a decode row's bits (the contract is written out at the top of `simt_gemv.rs`). `W` fixes the bits: never mix `W` for one projection.

Microbenchmark (`glimmer_gemv_bench --pdl`, synthetic weights, launches in a CUDA graph, 2026-12-18), us, plain f32 output:

| projection | best SIMT FMA, 1 row | ours, 1 row (GB/s) | 8 rows | 16 rows | SIMT FMA, 8 rows | staged dequant + cuBLAS, 1 / 16 rows |
| --- | --: | --: | --: | --: | --: | --: |
| qkvg 8704 x 6656 | 20.0 | 20.2 (1617) | 21.0 | 23.3 | 111 | 167 / 170 |
| o 6656 x 4096 | 9.8 | 10.2 (1499) | 10.8 | 13.6 | 38 | 34 / 36 |
| gate_up 39936 x 6656 | 87.4 | 88.2 (1696) | 89.5 | 101.0 | 296 | 899 / 919 |
| down 6656 x 19968 | 45.5 | 48.0 (1558) | 49.2 | 54.7 | 187 | 417 / 437 |
| lm_head 202048 x 6656 | 449 | 453 (1669) | 470 | 498 | 1468 | not run (2.5 GiB) |

- Cost of the bit identity against the fastest 1-row kernel of each shape: 166.6 vs 162.7 us a layer, 2.3% (FMA column = best of all
  sweeps, which flatters it). Under the 3% limit, so there is no separate fast 1-row family.
- SIMT FMA is faster than the tensor cores at 1 row only by that margin and loses from 2 rows on (time grows with the rows).
- 16 rows: the activations no longer fit L1 (213 KB for K = 6656, 639 KB for down), so two 16-row weight tiles share each activation
  load, per CTA (8 warps at W = 4) or per warp (`_r2`). down 66.6 -> 54.7 us.
- `mma.sync` accumulates with a small bias that grows with the length of the chain (max error relative to the largest output: down 3e-5 at
  W = 1, 7.5e-6 at W = 4, FMA 2e-7; staged f16 weights 1.5e-4).
- `tanh.approx` is only good to 2^-11; the softcap goes through `exp`.
- PDL is off by default (`GROUT_GLIMMER_SIMT_PDL=1` turns it on in `project` / `glue`): on every kernel it made the attention-free step
  1.2% slower at 1 row and 0.9% faster at 16. PDL on the glue, SwiGLU and qkvg only was best (9.79 / 11.6 ms); retry with attention.

Frozen version (change `zmpuowzx`), real epilogues, PDL off, us, mean of two runs (% of 1792 GB/s):

| rows | qkvg | o | gate_up (SwiGLU) | down | lm_head (softcap) | step without attention, ms |
| --: | --: | --: | --: | --: | --: | --: |
| 1 | 21.0 (87) | 10.35 (83) | 91.7 (91) | 46.5 (90) | 454 (93) | 9.91 |
| 2 | 21.2 (86) | 10.5 (82) | 92.5 (90) | 46.7 (90) | 458 (92) | 10.32 |
| 4 | 21.4 (85) | 10.65 (80) | 93.4 (89) | 47.2 (88) | 462 (91) | 10.19 |
| 8 | 21.9 (83) | 10.85 (79) | 94.4 (88) | 48.0 (87) | 467 (90) | 10.39 |
| 16 | 25.1 (72) | 13.7 (63) | 110.3 (76) | 55.7 (75) | 498 (85) | 11.77 |

- Bound: 14.9 GB of weights a step = 8.32 ms at 1792 GB/s; the attention-free step is at 84% of it with 1 row.
- 16-row verify round, estimate: 11.77 + ~1.06 ms attention (ATTN's 18.8 / 25.0 us per local / global layer at 2K context) = ~12.8 ms,
  before sampling and drafting; a sum of two separate measurements, not a measured round.
- Open: 2 rows slower than 4 in the whole step (repeats, not explained).
- Glue bit-identity flake (11 of 25 processes), explained: the test's `cuMemsetD8` poison was not ordered with the stream and landed on
  the glue's output. Without a sync it failed in 11 / 25 (PDL on) and 21 / 25 (PDL off) processes, with one in 0 / 50; wrong values were
  always the poison. A loop inside one process did not show it.
- Wrong turn worth remembering: the first sweep showed 2.9-3.7 TB/s for W = 8, above the DRAM limit: the bench launched half the CTAs. It
  now poisons the output and checks it against the host.
