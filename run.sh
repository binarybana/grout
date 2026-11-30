#!/usr/bin/env bash
# Build and launch the OpenAI-compatible Inkling-2-Mini server with the
# defaults: T=1, MTP (DSpark) speculative decoding on when it fits, int8 KV,
# cuda-oxide fused kernels / SIMT GEMVs / SIMT verify on (PTX embedded at
# build time; needs cargo-oxide, see README "cuda-oxide kernels").
#
# Usage: ./run.sh [extra grout-server args...]
#   ./run.sh                           # 127.0.0.1:8080, 300000-token context
#   ./run.sh --max-seq-len 131072      # shorter context (MTP auto-off past ~245K
#                                      #   at chunk 4096, ~319K at chunk 2048)
#   ./run.sh --no-mtp                  # plain decoding
# Env: MODEL (default ../hf_models/inkling_2_mini), PORT (default 8080),
#      HOST (default 127.0.0.1), MAX_SEQ_LEN (default 300000),
#      PREFILL_CHUNK (default 2048).
# Clients: point an OpenAI client at http://$HOST:$PORT/v1, model "inkling-2-mini".
set -euo pipefail
cd "$(dirname "$0")"

MODEL=${MODEL:-../hf_models/inkling_2_mini}
PORT=${PORT:-8080}
HOST=${HOST:-127.0.0.1}
MAX_SEQ_LEN=${MAX_SEQ_LEN:-300000}
PREFILL_CHUNK=${PREFILL_CHUNK:-2048}

if [ ! -d "$MODEL" ]; then
    echo "model not found at $MODEL; download it with:" >&2
    echo "  cargo run --release --bin grout-download -- --local-dir $MODEL" >&2
    exit 1
fi

cargo build --release --bin grout-server

# Take the shared GPU lock if it exists (other agents/benchmarks use it).
LOCK=()
if command -v flock >/dev/null && [ -e /tmp/gpu.lock ]; then
    LOCK=(flock /tmp/gpu.lock)
fi

exec "${LOCK[@]}" ./target/release/grout-server --model "$MODEL" --host "$HOST" --port "$PORT" --max-seq-len "$MAX_SEQ_LEN" --prefill-chunk "$PREFILL_CHUNK" "$@"
