#!/usr/bin/env bash
# Build and launch the OpenAI-compatible server for Qwen4-35B-A3B (RadixArk
# NVFP4). grout-server picks the Qwen4 path from config.json's model_type.
# Defaults: CUDA-graph decode, MTP speculative decoding on (the draft layer is
# dropped with a log line if it doesn't fit next to the context), NVFP4 KV +
# fp8 indexer keys, prefix snapshots. Text only unless --image is passed.
#
# Usage: ./run_qwen4.sh [extra grout-server args...]
#   ./run_qwen4.sh                          # 127.0.0.1:8080, 350000-token context
#   MAX_SEQ_LEN=auto ./run_qwen4.sh         # largest context that fits (~450-490K with MTP)
#   ./run_qwen4.sh --image                  # accept images (+1.3 GiB; less room for context)
#   ./run_qwen4.sh --no-mtp                 # plain decoding (auto then reaches ~660K)
#   ./run_qwen4.sh --reasoning-effort off   # non-thinking by default
# Env: MODEL (default ../hf_models/qwen4_35b_a3b_nvfp4), PORT (default 8080),
#      HOST (default 127.0.0.1), MAX_SEQ_LEN (default 350000, or auto),
#      PREFILL_CHUNK (default 2048).
# Diagnostics: GROUT_WARMUP_LOG=1 (per-step warmup time + JIT compiles),
#      GROUT_MEMLOG=1 (device memory by load stage, one category line after
#      warmup, growth after every request). Startup compiles the kernels the
#      last Qwen4 run of this tree recorded (~/.cache/grout/jit_manifest-*-qwen4.json),
#      or the checked-in seed src/qwen4/jit_seed.json on a first start.
# Clients: point an OpenAI client at http://$HOST:$PORT/v1, model
# "qwen4-35b-a3b". Thinking: reasoning_effort (off/low/high/xhigh, or
# none/minimal/medium/max), enable_thinking, or chat_template_kwargs; for pi
# use "compat": {"thinkingFormat": "qwen", "supportsReasoningEffort": true}.
set -euo pipefail
cd "$(dirname "$0")"

MODEL=${MODEL:-../hf_models/qwen4_35b_a3b_nvfp4}
PORT=${PORT:-8080}
HOST=${HOST:-127.0.0.1}
MAX_SEQ_LEN=${MAX_SEQ_LEN:-450000}
PREFILL_CHUNK=${PREFILL_CHUNK:-2048}

if [ ! -f "$MODEL/config.json" ]; then
    echo "model not found at $MODEL; download RadixArk/Qwen4-35B-A3B-NVFP4 with:" >&2
    echo "  cargo run --release --bin grout-download -- RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir $MODEL" >&2
    exit 1
fi

cargo build --release --bin grout-server

# Take the shared GPU lock if it exists (other agents/benchmarks use it).
LOCK=()
if command -v flock >/dev/null && [ -e /tmp/gpu.lock ]; then
    LOCK=(flock /tmp/gpu.lock)
fi

exec "${LOCK[@]}" ./target/release/grout-server --model "$MODEL" --host "$HOST" --port "$PORT" \
    --max-seq-len "$MAX_SEQ_LEN" --prefill-chunk "$PREFILL_CHUNK" "$@"
