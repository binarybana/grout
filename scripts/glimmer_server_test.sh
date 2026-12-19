#!/usr/bin/env bash
# Starts grout-server with the Muse-Glimmer checkpoint on a free port, runs scripts/glimmer_server_e2e.py against it and
# stops it. The exit status is the test's. Build first; hold the GPU lock around the whole script:
#
#   cargo build --release --bin grout-server
#   gpu-run -m "glimmer server e2e" -M 14 -- scripts/glimmer_server_test.sh [e2e arguments] [-- server arguments]
#
# Env: MODEL (default ../hf_models/muse_glimmer_1_5_nvfp4), SERVER (the binary), SERVER_LOG (default
# target/glimmer_server_test.log), SOAK (seconds: runs scripts/glimmer_server_soak.py instead).
set -uo pipefail
cd "$(dirname "$0")/.."

MODEL=${MODEL:-../hf_models/muse_glimmer_1_5_nvfp4}
SERVER_LOG=${SERVER_LOG:-target/glimmer_server_test.log}
SERVER=${SERVER:-./target/release/grout-server}
PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
e2e=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do e2e+=("$1"); shift; done
[ $# -gt 0 ] && shift

GROUT_MEMLOG=1 GROUT_WARMUP_LOG=1 "$SERVER" --model "$MODEL" --port "$PORT" "$@" >"$SERVER_LOG" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null; wait "$server" 2>/dev/null' EXIT

t0=$(date +%s.%N)
until python3 -c "import urllib.request as u; u.urlopen('http://127.0.0.1:$PORT/health', timeout=1)" 2>/dev/null; do
    if ! kill -0 "$server" 2>/dev/null; then
        echo "the server exited:" >&2
        tail -n 30 "$SERVER_LOG" >&2
        exit 1
    fi
    # A start takes ~10 s; give up rather than hold the GPU.
    if [ "$(echo "$(date +%s.%N) - $t0 > 150" | bc)" = 1 ]; then
        echo "the server is not listening after 150 s:" >&2
        tail -n 30 "$SERVER_LOG" >&2
        exit 1
    fi
    sleep 0.1
done
echo "server ready after $(echo "$(date +%s.%N) - $t0" | bc) s"
if [ -n "${SOAK:-}" ]; then
    python3 scripts/glimmer_server_soak.py --url "http://127.0.0.1:$PORT" --pid "$server" --seconds "$SOAK" "${e2e[@]}"
else
    python3 scripts/glimmer_server_e2e.py --url "http://127.0.0.1:$PORT" "${e2e[@]}"
fi
rc=$?
echo "--- server log"
cat "$SERVER_LOG"
exit $rc
