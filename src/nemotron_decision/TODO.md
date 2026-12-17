# Nemotron Decision: status, measured numbers, open work

Orchestrator log of checkpoint calls and merged changes goes here (plan: `PLAN_NEMOTRON_DECISION.md`).

## P0 quant oracle (agent Q), 2026-12-16
Contract and numbers: `REFERENCE_QUANT.md`. Fixtures: `testdata/nemotron_decision/quant_{inventory,vectors,tolerances}.json`.
- Inventory: 139 NVFP4 + 99 FP8 linears; FP8 set = PLAN §1.2 exactly; q/k/v and gate/up share input_scale and
  weight global scale in all 34 layers (fusions legal; loader still checks).
- Dequant-f16: NVFP4 no f16 subnormals, ModelOpt order and frozen order give identical f16; FP8 0.46% subnormal
  f16 weights, none underflow to zero.
- NVFP4 activation quant needs IEEE division (exact e4m3/e2m1 midpoint ties are common with these scales).
- Emulated mode is chaotic end to end (implementation noise KL mean 0.011, 4/99 top-1 flips); dequant-f16 noise
  KL ≤ 3e-6.
- BF16 drift (f32 readout, 99 questions): dequant-f16 KL mean 0.0092, top-1 98.99%; emulated 0.0120, 95.96%.
  vLLM (NVIDIA image) vs dequant-f16 KL 0.0081 / top-1 98.9%; vs emulated 0.0120 / 95.7%.
- Recommendation for CHECKPOINT A: dequant-f16.
- Open: len_131072 has no oracle dump (32K PyTorch cap); grout's 128K read can only be checked against itself /
  chunk-size noise controls.
