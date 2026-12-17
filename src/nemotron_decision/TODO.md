# Nemotron Decision: status, measured numbers, open work

Orchestrator log of checkpoint calls and merged changes goes here (plan: `PLAN_NEMOTRON_DECISION.md`).

## P1 A: loader + dequant + activation emulation (agent A, 2026-12-16)

Done (`config.rs`, `weights.rs`, `dequant.rs`, `quant_emu.rs`, `tests/nemo_dequant.rs`, `tests/nemo_quant_emu.rs`,
`examples/nemo_load.rs`):
- Full load (fresh process, checkpoint in page cache): 14.81 GiB device weights = f16 linears 13.81 + BF16 embed
  1.00 + f32 norms 0.001; transient NVFP4 scale staging 0.33 GiB + 56 MiB upload scratch; load delta on the device
  peak 15.28 GiB, final 15.16 GiB (incl. CUDA module/pool overhead); 6.02 GB read, 0.8 s wall. Cold page cache
  should be ~2 s (3.5 GB/s O_DIRECT). lm_head stays in the mmap (`HostBf16Rows`).
- Gate 1a pieces vs agent Q's oracle (`REFERENCE_QUANT.md`, `quant_detail/`): weight rows (l0 q/down, l33 down
  FP8; l20 q/k/down NVFP4) 0 mismatches; real activations of `card_example` layers 0 (FP8) and 20 (NVFP4), all 14
  projections, T = 132: fake-quant outputs, codes and block scales 0 mismatches; `quant_vectors.json` 15 edge
  cases bit-exact (host + device).
- Every fused q|k|v and gate|up has one input group (identical format and `input_scale` bits) in all 34 layers.

Open:
- A packed-weight (W4/W8 code + scale) mode for P4 is not loaded; `weights.rs` dequantizes only.
- `LoadStats` device figures come from `cuMemGetInfo` on a shared GPU; use them as indicative.
