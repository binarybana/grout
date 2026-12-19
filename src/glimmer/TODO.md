# Muse Glimmer 1.5: status, measurements, open work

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
