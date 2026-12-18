#!/usr/bin/env bash
# Build and launch grout-decision, the Nemotron-3.5-Decision-8B decision server
# (POST /v1/decisions, /api/v1/decisions, /v1/systemone; contract in
# src/nemotron_decision/API.md).
#
# Usage: ./run_decision.sh [extra grout-decision args...]
#   ./run_decision.sh                         # 127.0.0.1:8090, reads up to 32768 tokens
#   MAX_SEQ=131072 ./run_decision.sh          # full checkpoint read length (~11 GiB device in native mode)
#   MODE=dequant-f16 ./run_decision.sh        # f16 dequantized weights: closest to BF16, ~2x slower, +9 GiB
#   MODE=emulated ./run_decision.sh           # dequantized weights + fake-quantized activations (reference)
#   ./run_decision.sh --mock                  # CPU mock executor (API / load testing, no GPU)
#   ./run_decision.sh --port 9000 --mode dequant-f16   # flags override the env defaults below
#   ./run_decision.sh --batch-max-reads 1     # no multi-read batching (default: up to 32 short reads /
#                                             # 4096 tokens of queued requests per forward)
# Modes: native (default since 2026-12-17) runs the checkpoint's NVFP4/FP8 weights and activations on the
#      tensor cores (W4A4/W8A8): 33 ms per 1K read, 0.39 s per 8K, ~5.6 GiB weights. dequant-f16 keeps the
#      closest-to-BF16 accuracy (KL vs BF16 0.0116 vs native 0.0135; src/nemotron_decision/API.md "Engine mode").
# Attention: --attn auto (default) = in native mode FP8 attention for reads >= 8192 tokens
#      (GROUT_NEMO_ATTN_FP8_MIN), f16 below: 64K 13.0 -> 7.9 s, 128K ~50 -> 29 s. --attn f16 / fp8 force one.
# Env: MODEL (default ../hf_models/nemotron_decision_8b_nvfp4), PORT (8090),
#      HOST (127.0.0.1), MAX_SEQ (32768), MODE (native); a --model / --host /
#      --port / --max-seq / --mode flag in the args wins over its env value. Every other
#      limit has a flag and a GROUT_DECISION_* env var (./target/release/grout-decision --help).
#      Startup prewarm (JIT) read lengths: GROUT_DECISION_PREWARM (accuracy reads) and
#      GROUT_DECISION_PREWARM_PACKED (shared-state reads), GROUT_DECISION_PREWARM_FP8 (FP8-attention
#      reads, default threshold + 1,2,4,8,16,0), comma-separated; empty = none.
# Stops on Ctrl-C or SIGTERM: finishes requests in flight, then the GPU worker.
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
MODE=${MODE:-native}

# The model dir check follows a --model flag too.
for ((i = 1; i <= $#; i++)); do
    case "${!i}" in
        --model) j=$((i + 1)); MODEL=${!j:-$MODEL} ;;
        --model=*) MODEL=${!i#--model=} ;;
    esac
done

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

# Env-derived defaults, each only when the same flag is not among the extra args
# (clap rejects a flag given twice), so `./run_decision.sh --port 9000` works.
DEFAULTS=()
has_flag() {
    local a
    for a in "${@:2}"; do
        [[ "$a" == "$1" || "$a" == "$1="* ]] && return 0
    done
    return 1
}
has_flag --model "$@" || DEFAULTS+=(--model "$MODEL")
has_flag --host "$@" || DEFAULTS+=(--host "$HOST")
has_flag --port "$@" || DEFAULTS+=(--port "$PORT")
has_flag --max-seq "$@" || DEFAULTS+=(--max-seq "$MAX_SEQ")
has_flag --mode "$@" || DEFAULTS+=(--mode "$MODE")

exec "${LOCK[@]}" ./target/release/grout-decision "${DEFAULTS[@]}" "$@"
