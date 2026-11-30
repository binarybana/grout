#!/usr/bin/env bash
# Starts grout-server the way run.sh does (300K context, prefill chunk 2048),
# runs scripts/agent_replay.py scenarios against it, and stops it. Run the
# whole script under one GPU lock:
#
#   gpu-run -m "agent replay" -M 16 -- scripts/agent_replay.sh OUTDIR [SCENARIO...]
#
# SCENARIO is NAME:ARGS, ARGS being agent_replay.py arguments with commas
# for spaces, e.g.
#   agent-t1:--temperature,1             (default set: agent-t1 agent-greedy chat-t1)
#   agent-greedy:--temperature,0
#   chat-t1:--scenario,chat,--temperature,1
#   short:--temperature,1,--target,60000
# Scenarios run in order on one server (the first resets nothing: each
# scenario starts with a different system prompt/conversation, so it
# re-prefills from scratch).
#
# Env: BIN (default target/release/grout-server), MODEL, PORT (default 8089),
#      MAX_SEQ_LEN (300000), PREFILL_CHUNK (2048), SERVER_ARGS (extra args),
#      plus any GROUT_* variables for the server.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:?usage: agent_replay.sh OUTDIR [SCENARIO...]}
shift
SCENARIOS=("$@")
if [ ${#SCENARIOS[@]} -eq 0 ]; then
    SCENARIOS=("agent-t1:--temperature,1" "agent-greedy:--temperature,0" "chat-t1:--scenario,chat,--temperature,1")
fi
BIN=${BIN:-target/release/grout-server}
MODEL=${MODEL:-../hf_models/inkling_2_mini}
PORT=${PORT:-8089}
mkdir -p "$OUT"
LOG="$OUT/server.log"

# Other jobs' processes sometimes still hold GPU memory right after the lock
# changes hands: wait (up to 60 s) for the card to be mostly free.
for _ in $(seq 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 7000 ] && break
    sleep 1
done

t0=$(date +%s.%N)
"$BIN" --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --max-seq-len "${MAX_SEQ_LEN:-300000}" --prefill-chunk "${PREFILL_CHUNK:-2048}" \
    ${SERVER_ARGS:-} >"$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null || true' EXIT
# Give up if the server isn't listening within STARTUP_TIMEOUT seconds (a
# hung startup must not hold the GPU lock).
deadline=$(( $(date +%s) + ${STARTUP_TIMEOUT:-150} ))
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
    if ! kill -0 $SRV 2>/dev/null; then
        echo "server exited during startup; log:" >&2
        tail -20 "$LOG" >&2
        exit 1
    fi
    if [ "$(date +%s)" -gt "$deadline" ]; then
        echo "server not listening after ${STARTUP_TIMEOUT:-150} s; giving up. log:" >&2
        tail -20 "$LOG" >&2
        kill -9 $SRV 2>/dev/null
        exit 1
    fi
    sleep 0.2
done
t1=$(date +%s.%N)
echo "server ready in $(echo "$t1 - $t0" | bc) s" | tee "$OUT/startup.txt"
grep -E "speculative|warm in|prewarm" "$LOG" | tee -a "$OUT/startup.txt" || true

for sc in "${SCENARIOS[@]}"; do
    name=${sc%%:*}
    args=${sc#*:}
    [ "$args" = "$sc" ] && args=""
    IFS=',' read -r -a argv <<<"$args"
    echo "=== $name ${argv[*]}"
    timeout "${SCENARIO_TIMEOUT:-1800}" python3 scripts/agent_replay.py --url "http://127.0.0.1:$PORT" --server-log "$LOG" \
        --out "$OUT/$name.json" "${argv[@]}" | tee "$OUT/$name.txt"
done
