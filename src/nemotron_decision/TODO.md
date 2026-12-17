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
