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
