#!/usr/bin/env bash
# Regenerates src/qwen4/jit_seed.json, the JIT prewarm seed a Qwen4 process
# compiles when it has no manifest yet (first-ever start; see
# src/jit_prewarm.rs). Starts grout-server with an empty manifest and the seed
# off, lets it warm up (greedy, sampled, prefill ladder, and with --mtp the
# speculative verify / draft / extend shapes at k = 0..3), sends one chat
# request, stops it and writes every kernel it compiled, one entry per line.
# Rerun after editing a Qwen4 kernel module or adding launches (the
# `qwen4_seed_parses` test prints how many entries went stale;
# `cargo test --lib qwen4_seed_is_current -- --ignored` is the strict check).
#
# Usage (GPU, ~24 GiB; build first, outside the lock):
#   cargo build --release --bin grout-server
#   gpu-run -m "qwen4 jit seed" -M 12 -- scripts/qwen4_jit_seed.sh
# Env: MODEL (default ../hf_models/qwen4_35b_a3b_nvfp4), PORT (default 18097).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-../hf_models/qwen4_35b_a3b_nvfp4}
PORT=${PORT:-18097}
work=$(mktemp -d "${XDG_CACHE_HOME:-$HOME/.cache}/grout-seed.XXXXXX")
trap 'kill $pid 2>/dev/null || true; wait 2>/dev/null || true; rm -rf "$work"' EXIT

GROUT_JIT_MANIFEST="$work/manifest.json" GROUT_JIT_SEED=0 GROUT_QWEN4_LADDER=1 \
    ./target/release/grout-server --model "$MODEL" --port "$PORT" --max-seq-len 32768 --mtp >"$work/log" 2>&1 &
pid=$!
for _ in $(seq 600); do
    curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
    kill -0 $pid 2>/dev/null || { cat "$work/log"; exit 1; }
    sleep 0.2
done
curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"q","messages":[{"role":"user","content":"Write a haiku about GPUs."}],"max_tokens":32,"stream":true}' >/dev/null
kill -INT $pid
wait $pid || true
python3 - "$work/manifest.json" src/qwen4/jit_seed.json <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
m.pop("root", None)
entries = m.pop("entries")
head = json.dumps(m, separators=(",", ":"))[:-1]
with open(sys.argv[2], "w") as f:
    f.write(head + ',"entries":[\n')
    f.write(",\n".join(json.dumps(e, separators=(",", ":")) for e in entries))
    f.write("\n]}\n")
print(f"wrote {len(entries)} entries, warmed {m.get('warmed', [])} to {sys.argv[2]}")
EOF
