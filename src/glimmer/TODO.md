# Muse Glimmer 1.5: status, measurements, open work

## Text engine (CORE)

Code: `config.rs`, `weights.rs`, `kernels.rs`, `engine.rs`; tests `tests/glimmer_{kernels,reference}.rs`; tools
`examples/glimmer_kld.rs`, `benchmarks/src/bin/glimmer_bench.rs`. RTX 5090, NVFP4 checkpoint, real weights unless stated.

### Arithmetic
- `--arith reference`: staged f16 weights (`nvfp4_to_f16`) + cuBLAS f16 -> f32, cuTile attention, eager. The yardstick; do not
  optimize it.
- `--arith fast` (default): the same GEMMs in prefill; steps of 1..16 rows (decode, verify) use the cuda-oxide NVFP4
  projections, fused glue and split / merge attention, replayed from one CUDA graph per (row count, taps). Axes:
  `GROUT_GLIMMER_{ATTN=reference|fast, STEP=staged|simt, GRAPH=0}`.
- `--arith w4a4`: opt-in, W4A4 MLPs in prefill blocks. Fails G2 (KL 1.28x static / 1.23x dynamic, loss +0.0079 / +0.0051). 2.3x the
  prefill speed of W4A16 at 2048-row chunks. Static is ~1% faster than dynamic, hence the default scale.
- Debug: `GROUT_GLIMMER_CHECK_FINITE=1` (every layer's output), `GROUT_GLIMMER_PROFILE=1` (synchronized stage times), `GROUT_MEMLOG=1`.

### G1 (Reference vs the f32 W4A16 oracle; prompts of 23 to 8999 tokens, chunk 2048, commit ad3423b9)
- Logits pass: mean KL per prompt <= 3.4e-5 (limit 1e-3), max 7.0e-4, top-1 100%, prefill and 16 teacher-forced steps.
- **The original per-layer limit (every row <= 2e-2) fails** at p2600 row 2045 (5.2e-2), p5000 4093 and 2825, p9000 8998. Cause:
  a few rows amplify f16 activation rounding by two orders of magnitude over layers 17-50. Evidence (`GLIMMER_DRIFT=1`,
  `rounding_or_edge`): the error stays with the token when chunk edges move, is unchanged with a ring that never wraps, is there in
  one-shot prefill, and the oracle with f16 casts (no chunks, no ring) has 4.5e-2 at the same row and layers.
  Replacement rule: `compare_with_casts`.
- One row of the G2 tool-chat set has KL 0.32 against the W4A16 oracle (set mean 7.3e-4); see the open items.

### Speed (W4A16)
- Prefill pp8192: 3219 / 3418 / 3621 / 3895 tok/s with chunks of 1024 / 2048 / 4096 / 8192. At 2048 rows: cuBLAS 82%, dequant 9% (a
  fixed ~55 ms per chunk), attention 3.5% (17% at depth 32K), norms 3%, SwiGLU 2%. cuBLAS is at its peak: only fewer dequants
  (larger chunks) helped.
- Decode: 13 tok/s staged -> 95 tok/s fast (depth 0), 93 at depth 8192; first integration, SIMT geometry not final.
