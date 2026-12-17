# Nemotron Decision: status, measured numbers, open work

Orchestrator log of checkpoint calls and merged changes goes here (plan: `PLAN_NEMOTRON_DECISION.md`).

## Prompt prep + answers (agent P, P0/P2)
- Done: Gate 2 passes (`cargo test --release --test nemo_prompt`): 77 golden cases (57 prepared, 20 upstream
  rejections with identical error text), 63 reads / 372,167 ids identical id-for-id and position-for-position;
  362 tokenizer strings identical (tokenizers 0.20.4 vs 0.23.3, P0.4 OK, no bump); 6039 `json.dumps` corpus
  entries byte-identical; 97 answers bit-exact from probabilities, 153 from logits within 1e-5.
- Shared edits: `serde_json` feature `float_roundtrip` (needed for byte-exact floats), dev-dependency `flate2`.
- Open: the server (P3) must parse bodies with `pyjson::parse_python_compatible` and strip `model` before
  `Preparer::prepare` (upstream rejects unknown top-level fields). Python-only inputs (lone surrogates,
  integers beyond u64) are rejected, not reproduced. `state_end_token_id = null` path (`"full"` render) is
  untested (this checkpoint always sets 101).
- Prepare cost not measured directly: Gate 2 prepares 372K ids (plus fixture parsing) in ~6 s release, so a
  131K read is at most ~2 s of CPU; measure in P3 (it runs before the GPU read and can overlap the previous one).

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
