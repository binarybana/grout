#!/usr/bin/env bash
# Regenerates src/qwen4/jit_seed.json, the JIT prewarm seed a Qwen4 process
# compiles when it has no manifest yet (first-ever start; see
# src/jit_prewarm.rs). Starts grout-server with an empty manifest and the seed
# off, lets it warm up (greedy, sampled, prefill ladder, and with --mtp the
# speculative verify / draft / extend shapes at k = 0..3), sends one chat
# request and one ~9K-token prompt (its later chunks see more than 2048
# indexer groups: the streaming QSA indexer, qsa_idx.rs) and stops it; then again with --image (the vision encoder, and the
# QSA kernels' M-RoPE table variants, whose shape differs from the text-only
# one) and one image request, recording into the same manifest. Writes every
# kernel the two runs compiled, one entry per line.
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

# serve EXTRA...: starts a server recording into $work/manifest.json and
# waits until it listens; the caller sends requests, then `stop`s it.
serve() {
    GROUT_JIT_MANIFEST="$work/manifest.json" GROUT_JIT_SEED=0 GROUT_QWEN4_LADDER=1 \
        ./target/release/grout-server --model "$MODEL" --port "$PORT" --max-seq-len 32768 --mtp "$@" >"$work/log" 2>&1 &
    pid=$!
    for _ in $(seq 600); do
        curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && return 0
        kill -0 $pid 2>/dev/null || { cat "$work/log"; exit 1; }
        sleep 0.2
    done
    echo "server not ready"; exit 1
}
stop() {
    kill -INT $pid
    wait $pid || true
}
chat() {
    curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d @- >/dev/null
}

serve
chat <<<'{"model":"q","messages":[{"role":"user","content":"Write a haiku about GPUs."}],"max_tokens":32,"stream":true}'
# ~9K tokens: chunks whose last row sees > 2048 groups (8192 tokens) take the
# streaming indexer selection (the prefill ladder stops at 2100 tokens).
long=$(python3 -c 'print("The quick brown fox jumps over the lazy dog while the agent reads files. " * 600)')
chat <<<'{"model":"q","messages":[{"role":"user","content":"'"$long"'How many times does the fox jump?"}],"max_tokens":4,"stream":true}'
stop
# Image run: a 7x11-token PNG (the warmup covers the other size classes).
serve --image
img=$(python3 -c 'import base64, struct, zlib
w, h = 352, 224
raw = b"".join(b"\0" + bytes((x * 7 + y * 3) % 256 for x in range(w) for _ in range(3)) for y in range(h))
c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
png = b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(raw)) + c(b"IEND", b"")
print(base64.b64encode(png).decode())')
chat <<<'{"model":"q","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,'"$img"'"}},{"type":"text","text":"Describe this image."}]}],"max_tokens":32,"stream":true}'
stop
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
