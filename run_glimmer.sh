#!/usr/bin/env bash
# Build and launch the OpenAI-compatible server for Muse-Glimmer-1.5-30B
# (meta-models NVFP4). grout-server picks the Glimmer path from config.json's
# model_type. Defaults: W4A16 arithmetic, CUDA-graph decode, prefix reuse with
# snapshots, f16 KV while the context fits with it (else NVFP4, with a note: it
# costs +0.006-0.009 nats/token on long decodes), the largest prefill chunk
# that fits. The server prints its memory plan at startup and
# refuses a context that cannot fit.
#
# Usage: ./run_glimmer.sh [extra grout-server args...]
#   ./run_glimmer.sh                          # 127.0.0.1:8080, 131072-token context
#   MAX_SEQ_LEN=auto ./run_glimmer.sh         # largest context that fits with f16 KV
#   KV_DTYPE=f16 ./run_glimmer.sh             # insist on f16 KV
#   ./run_glimmer.sh --reasoning-effort low   # default effort (low, medium, high, xhigh)
# Env: MODEL (default ../hf_models/muse_glimmer_1_5_nvfp4), PORT (default 8080),
#      HOST (default 127.0.0.1), MAX_SEQ_LEN (default 131072, or auto),
#      KV_DTYPE (default auto; f16, nvfp4), PREFILL_CHUNK (default: the
#      largest of 8192 .. 1024 that fits), GROUT_GLIMMER_SNAPSHOT_MIB
#      (prefix snapshots, default 320), GROUT_GLIMMER_RESERVE_MB (device memory
#      left to other programs, default 512).
# Reasoning: the model's default effort is xhigh, which can spend 1500+ tokens on
# a simple question, and max_tokens counts them: a client that allows ~1000 may
# get finish_reason "length" and no content. Lower it for all requests with
# --reasoning-effort low (or medium, high), or per request with the
# "reasoning_effort" field. It cannot be turned off: none / minimal mean low.
# Schemas in response_format are prompted, not enforced.
# Diagnostics: GROUT_WARMUP_LOG=1 (warmup steps and JIT compiles), GROUT_MEMLOG=1
#      (device memory by load stage and after every request), --verbose (prompts
#      and raw replies).
# Clients: point an OpenAI client at http://$HOST:$PORT/v1, model
# "muse-glimmer-1.5-30b".
set -euo pipefail
cd "$(dirname "$0")"

MODEL=${MODEL:-../hf_models/muse_glimmer_1_5_nvfp4}
PORT=${PORT:-8080}
HOST=${HOST:-127.0.0.1}
MAX_SEQ_LEN=${MAX_SEQ_LEN:-131072}
KV_DTYPE=${KV_DTYPE:-auto}

if [ ! -f "$MODEL/config.json" ]; then
    echo "model not found at $MODEL; download meta-models/Muse-Glimmer-1.5-30B-NVFP4 with:" >&2
    echo "  cargo run --release --bin grout-download -- meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir $MODEL" >&2
    exit 1
fi
# TODO(integration): speculative decoding (--mtp / --no-mtp) and image input (--image) are not connected to the
# server yet. With the drafter, check for "${MODEL}_assistant" here and print:
#   cargo run --release --bin grout-download -- meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir ${MODEL}_assistant

cargo build --release --bin grout-server

ARGS=(--model "$MODEL" --host "$HOST" --port "$PORT" --max-seq-len "$MAX_SEQ_LEN" --kv-dtype "$KV_DTYPE")
if [ -n "${PREFILL_CHUNK:-}" ]; then
    ARGS+=(--prefill-chunk "$PREFILL_CHUNK")
fi

# Take the shared GPU lock if it exists (other agents/benchmarks use it).
LOCK=()
if command -v flock >/dev/null && [ -e /tmp/gpu.lock ]; then
    LOCK=(flock /tmp/gpu.lock)
fi

exec "${LOCK[@]}" ./target/release/grout-server "${ARGS[@]}" "$@"
