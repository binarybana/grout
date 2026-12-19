# Muse Glimmer 1.5: status, measurements, open work

## Plan vs review: rulings (orchestrator, 2026-12-18)

The plan (`PLAN_MUSE_GLIMMER_1_5.md`) and the external review (`PLAN_MUSE_GLIMMER_1_5_REVIEW.md`) were weighed on their
merits; neither wins by default. "Checked" means the claim was confirmed in this repo's code or by arithmetic.

| Topic | Ruling | Why |
|---|---|---|
| Local KV ring (rev 1.1) | Review | Writing a chunk into a 2048 ring destroys entries its first rows need, and offsets cannot restore overwritten KV. Staging + commit + real snapshots |
| W4A16 decode == W4A16 verify (rev 1.2) | Third option | Review is right that it is not automatic (checked: f16-rounded weights vs scale-after-sum). But `oxide-kernels` `row_dot_r` already gives multi-row results with single-row bits, so aim for bit identity by construction; serial fallback only if that proves too slow |
| No beta=1 residual for O / down (rev 1.3) | Review | Post-norm sits between projection and residual. (A beta variant does exist, `gemm_f16_f32out_beta_raw`; it is just not applicable) |
| f16 safety of SwiGLU (rev 1.4) | Review on the audit, plan on the default | Checked: `silu_mul_tile` casts to f16. Audit the casts; build a BF16 path only if the audit finds a need |
| Slow reference path first (rev 3) | Review, with the plan's parallelism | Kept permanently as `--arith reference`; SIMT, attention and server work still proceed in parallel |
| W4A4 MLP prefill (plan 2b) | Plan, gated | Default if G2 passes; static vs dynamic scale decided by KL against BF16 |
| Separate correctness / quality gates, full-vocab KL (rev 2.1, 2.2) | Review | Top-k KL hides tail error |
| Partition test matrix (rev 2.3) | Review, trimmed | Test each axis against the baseline, not the full cross product |
| Point-mass acceptance for DFlash (rev 2.4) | Review | Exact for a deterministic selector; `qwen4/engine_spec.rs` already does it |
| chi2 script as gate (plan Gate 5) | Review | Checked: it prints and never fails. Diagnostic plus a real pass/fail rule |
| LM head staging (rev 4.1) | Review | 2.5 GiB in f16 (checked) |
| Attention staging cost (rev 4.2) | Review | ~0.12 ms/layer floor (checked); staging itself stays |
| Small-M kernel choice (rev 4.3) | Review | Microbenchmark, then choose |
| 1M context (rev 4.4) | Review | Report allocatable, executed, accuracy-tested and latency separately; ~117 PFLOP of global attention at 1M (checked) |
| Speculation default (plan: auto-on; rev 4.5: opt-in) | Middle | Auto-on only if it fits and measured throughput is better on representative prompts; otherwise opt-in |
| Milestones | All plan phases done, incl. vision and DFlash-2; video deferred | The user asked for the whole plan; server moved earlier (review) |

## Server (SRV): `src/server/glimmer_{chat,parse,worker,http}.rs`

Status: everything up to the engine seam is done and tested without a GPU (scripted engine, real tokenizer and
template). Not connected to the engine: `run_glimmer` in `src/server_main.rs` ends in an error.

To connect it (the only places to touch):
1. Implement `glimmer_worker::GlimmerBackend` for the engine (contract in the trait's docs). `prefill` takes images
   with `start` relative to the slice; `generate` leaves the KV state at the prompt plus the first `pos - prompt`
   emitted tokens; snapshots are `Scope::Local`; `can_truncate` is the ring test.
2. Build it in `run_glimmer`'s closure (runs on the engine thread); set `image_probe` when `--image` is given:
   `|b| Ok(glimmer::vision::probe_image(b, max_tokens)?.tokens())`, with the same `max_tokens` (4096 upstream) as the
   engine's `prepare_image`. Return `prepare_image` failures as `glimmer_worker::BadInput` (a 400).
3. Reserve the snapshot budget (`snapshot_budget_from_env`, 320 MiB) in the memory plan.
4. Run `scripts/glimmer_server_e2e.py` against the live server.

Decisions:
- **JSON schemas are not enforced.** `response_format` puts the schema into the system prompt (as the template does);
  replies say so in an `x-grout-warning` header and a `warnings` field. Enforcement needs constrained decoding.
- `tool_choice`: `none` drops the tools; a named function starts the reply inside its call (no reasoning); `required`
  works with exactly one function, otherwise 400.
- The model cannot turn reasoning off: effort `none` / `minimal` are `low`.
- Snapshots: one at each prompt's end, one pinned at the end of the system messages (>= 512 tokens), LRU in
  `GROUT_GLIMMER_SNAPSHOT_MIB`. Truncation is preferred while the rings still hold the window.
- Control tokens in user text: the template escapes `<|` to `< |`; we follow it (byte-identical to upstream) and close
  its holes (`upstream_holes` in `testdata/glimmer/chat/cases.json`).
- Arguments of a tool call are valid JSON exactly when the call was complete and well formed.

Upstream, reproduced or worked around: `parse_response` turns a string parameter `123` into a number even when the
schema says string (we keep the string) and drops commentary (we return it as content).

Open: constrained decoding; `n > 1`, logprobs, penalties (refused with 400); one sequence at a time.

## REF: reference oracle and precision policy

Semantics, range audit and the full G2 table are in `REFERENCE.md` (§8, §9). Summary, real weights, 33,429 positions:

- G2 (KL vs BF16, limit 1.15x W4A16 and +0.005 nats): W4A4 MLP static 1.28x / +0.0079 and dynamic 1.23x / +0.0051 **fail**;
  NVFP4 global KV 1.10x / +0.0034 (own chunk quantized) and 1.01x / +0.0003 (own chunk exact) pass.
- f16 holds every text tensor (max 1459 in the residual stream); norms must accumulate in f32.

Open:
- [ ] G1 row p5000/2825: engine 2.2e-2 vs 1.7e-2 at most in three f16-cast samples (1.8e-2 with softmax rounding); unexplained, low priority.
- [ ] G2 on model-generated text and on contexts over 12K tokens (NVFP4 KV error may grow with length).
- [ ] DFlash-2 acceptance in REFERENCE.md §6 comes from four prompts of ~160 tokens; too few to rank selector or tap variants.
- [ ] The oracle has no second independent implementation on real weights; its assembly is checked against stock upstream on a tiny config.
