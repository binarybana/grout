#!/usr/bin/env bash
# Regenerates src/glimmer/jit_seed.json, the JIT prewarm seed a Muse Glimmer process
# compiles when it has no manifest yet (first-ever start; see src/jit_prewarm.rs).
# Starts grout-server as run_glimmer.sh does, with an empty manifest and the seed off,
# once with the trellis MLPs and once with the checkpoint's NVFP4 ones (what a start
# without the trellis file runs). Each warms up and answers a chat request, a ~12K-token
# prompt and an image, recording into the same manifest. Writes every kernel the two
# runs compiled, one entry per line.
# Rerun after editing a kernel module Glimmer uses (the `glimmer_seed_parses` test prints
# how many entries went stale; `cargo test --lib glimmer_seed_is_current -- --ignored` is
# the strict check).
#
# Usage (GPU, ~24 GiB; build first, outside the lock):
#   cargo build --release --bin grout-server
#   gpu-run -m "glimmer jit seed" -M 12 -- scripts/glimmer_jit_seed.sh
# Env: MODEL, TRELLIS_MLP (defaults as in run_glimmer.sh), PORT (default 18097).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-../hf_models/muse_glimmer_1_5_nvfp4}
TRELLIS_MLP=${TRELLIS_MLP:-../hf_models/muse_glimmer_trellis/mlp_l16_r7_hm.trellis}
PORT=${PORT:-18097}
pid=
work=$(mktemp -d "${XDG_CACHE_HOME:-$HOME/.cache}/grout-seed.XXXXXX")
trap '[ -z "$pid" ] || kill $pid 2>/dev/null || true; wait 2>/dev/null || true; rm -rf "$work"' EXIT

chat() {
    curl -sSf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d @- >/dev/null
}
long=$(python3 -c 'print("The quick brown fox jumps over the lazy dog while the agent reads files. " * 800)')
img=$(python3 -c 'import base64, struct, zlib
w, h = 352, 224
raw = b"".join(b"\0" + bytes((x * 7 + y * 3) % 256 for x in range(w) for _ in range(3)) for y in range(h))
c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
png = b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(raw)) + c(b"IEND", b"")
print(base64.b64encode(png).decode())')

# run EXTRA...: one server, warmed up, and its requests.
run() {
    GROUT_JIT_MANIFEST="$work/manifest.json" GROUT_JIT_SEED=0 \
        ./target/release/grout-server --model "$MODEL" --port "$PORT" --max-seq-len auto --image "$@" >"$work/log" 2>&1 &
    pid=$!
    for _ in $(seq 600); do
        ! curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null || break
        kill -0 $pid 2>/dev/null || { cat "$work/log"; exit 1; }
        sleep 0.2
    done
    chat <<<'{"model":"g","messages":[{"role":"user","content":"Write a haiku about GPUs."}],"max_tokens":32,"stream":true}'
    chat <<<'{"model":"g","messages":[{"role":"user","content":"'"$long"'How many times does the fox jump?"}],"max_tokens":4,"stream":true}'
    chat <<<'{"model":"g","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,'"$img"'"}},{"type":"text","text":"Describe this image."}]}],"max_tokens":32,"stream":true}'
    kill -INT $pid
    wait $pid || true
    pid=
    grep -E 'the warmup missed|serving' "$work/log" || true
}

run --trellis-mlp "$TRELLIS_MLP"
run
python3 - "$work/manifest.json" src/glimmer/jit_seed.json <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
m.pop("root", None)
entries = m.pop("entries")
head = json.dumps(m, separators=(",", ":"))[:-1]
with open(sys.argv[2], "w") as f:
    f.write(head + ',"entries":[\n')
    f.write(",\n".join(json.dumps(e, separators=(",", ":")) for e in entries))
    f.write("\n]}\n")
print(f"wrote {len(entries)} entries to {sys.argv[2]}")
EOF
