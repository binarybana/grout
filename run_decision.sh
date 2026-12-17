#!/usr/bin/env bash
# Build and launch grout-decision, the Nemotron-3.5-Decision-8B decision server
# (POST /v1/decisions, /api/v1/decisions, /v1/systemone; contract in
# src/nemotron_decision/API.md).
#
# Usage: ./run_decision.sh [extra grout-decision args...]
#   ./run_decision.sh                         # 127.0.0.1:8090, reads up to 32768 tokens
#   MAX_SEQ=131072 ./run_decision.sh          # full checkpoint read length (memory permitting)
#   MODE=emulated ./run_decision.sh           # checkpoint-emulated activation quantization
#   ./run_decision.sh --mock                  # CPU mock executor (API / load testing, no GPU)
# Env: MODEL (default ../hf_models/nemotron_decision_8b_nvfp4), PORT (8090),
#      HOST (127.0.0.1), MAX_SEQ (32768), MODE (dequant-f16). Every other
#      limit has a flag and a GROUT_DECISION_* env var (./target/release/grout-decision --help).
# Example:
#   curl -s localhost:8090/v1/decisions -H 'Content-Type: application/json' -d '{
#     "model": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
#     "state": "The service is down and all users are affected.",
#     "questions": {"urgent": {"type": "noul", "instructions": "Does the ticket need urgent attention?"}}}'
set -euo pipefail
cd "$(dirname "$0")"

MODEL=${MODEL:-../hf_models/nemotron_decision_8b_nvfp4}
PORT=${PORT:-8090}
HOST=${HOST:-127.0.0.1}
MAX_SEQ=${MAX_SEQ:-32768}
MODE=${MODE:-dequant-f16}

if [ ! -f "$MODEL/decision.json" ]; then
    echo "model not found at $MODEL; download nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 with:" >&2
    echo "  cargo run --release --bin grout-download -- nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 --local-dir $MODEL" >&2
    exit 1
fi

cargo build --release --bin grout-decision

# Take the shared GPU lock if it exists (other agents/benchmarks use it), except for the CPU mock.
LOCK=()
if [[ " $* " != *" --mock "* ]] && command -v flock >/dev/null && [ -e /tmp/gpu.lock ]; then
    LOCK=(flock /tmp/gpu.lock)
fi

exec "${LOCK[@]}" ./target/release/grout-decision --model "$MODEL" --host "$HOST" --port "$PORT" \
    --max-seq "$MAX_SEQ" --mode "$MODE" "$@"
