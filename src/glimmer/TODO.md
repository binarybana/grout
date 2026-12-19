# Muse Glimmer 1.5: status, measurements, open work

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
