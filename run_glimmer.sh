#!/usr/bin/env bash
# Launch the OpenAI-compatible server for Muse-Glimmer-1.5-30B
# (meta-models NVFP4). grout-server picks the Glimmer path from config.json's
# model_type. Defaults: trellis MLPs (below), FP4 / FP8 prefill, W4A16 decode in CUDA graphs, speculative
# decoding with the DFlash-2 drafter in ${MODEL}_assistant if it is there and
# fits (it changes the speed, not the text), image input, prefix reuse with
# snapshots, NVFP4 KV, the largest prefill chunk that fits. The server prints
# its memory plan at startup and refuses a context that cannot fit.
#
# KV format: NVFP4 is the default. It costs +0.006 to +0.009 nats/token on long
# decodes (measured at 16K-27K tokens) against f16, over the +0.005 its quality
# gate allowed. KV_DTYPE=f16 avoids that and takes 3.6x the memory per token.
#
# Prompts are read with two-term FP4 activations and, over NVFP4 KV, MXFP8
# attention: 300K tokens in 59 s, within the quality gate (KL against BF16 at most
# 1.04x that of W4A16). --arith fast reads them in W4A16 with f16 attention (123 s).
#
# MLPs: the importance-weighted 3.5-bit trellis file mlp_l16_r7_hm.trellis replaces
# the checkpoint's NVFP4 MLPs. Against NVFP4 it is closer to BF16 (KL 0.064 vs
# 0.068), takes 1.8 GiB less memory and decodes 12% faster (DFlash about 11%);
# prompts of 256+ tokens prefill 6-15% slower (src/glimmer/TRELLIS.md §5e).
# TRELLIS_MLP=none (or --no-trellis-mlp) keeps the NVFP4 MLPs. Without the file
# the script says so and uses NVFP4.
#
# Build it first, and again after changing the sources; this script does not:
#   cargo build --release --bin grout-server
#
# Usage: ./run_glimmer.sh [extra grout-server args...]
#   ./run_glimmer.sh                          # 127.0.0.1:8080, the largest context that fits
#   MAX_SEQ_LEN=131072 ./run_glimmer.sh       # a shorter context: less memory
#   KV_DTYPE=f16 ./run_glimmer.sh             # f16 KV: more exact, shorter contexts
#   ./run_glimmer.sh --arith fast             # W4A16 prefill: slower, closer to the checkpoint
#   ./run_glimmer.sh --no-image               # text only: 2.4 GiB less memory planned
#   ./run_glimmer.sh --no-mtp                 # plain decoding: same text, slower, 3 GiB less memory
#   ./run_glimmer.sh --no-trellis-mlp         # the checkpoint's NVFP4 MLPs: 1.8 GiB more memory
#   ./run_glimmer.sh --trellis-mlp ../hf_models/muse_glimmer_trellis/mlp_l16_r6_hm.trellis
#                                             # other trellis files: 3 GiB less than NVFP4, faster,
#                                             # lower quality (all options in TRELLIS.md §5e);
#                                             # a relative path starts at this script's directory
#   ./run_glimmer.sh --reasoning-effort low   # default effort (low, medium, high, xhigh)
#   ./run_glimmer.sh --help                   # this text and the server's options
# Ctrl-C ends running replies and stops the server; a second one exits at once.
#
#   curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
#     "messages": [{"role": "user", "content": "Why is the sky blue?"}], "reasoning_effort": "low"}'
#
# Images: "image_url" parts with data: URLs (PNG, JPEG, ..), up to 4096 tokens
# each. The encoder loads with the first one. They are on by default,
# except with KV_DTYPE=f16 and MAX_SEQ_LEN above 524288, where the context needs
# the memory (--image insists).
# Env (the server's own flags --model, --port, --host, --max-seq-len,
#      --kv-dtype and --prefill-chunk do the same and win):
#      MODEL (default ../hf_models/muse_glimmer_1_5_nvfp4, relative to this
#      script), PORT (default 8080),
#      HOST (default 127.0.0.1), MAX_SEQ_LEN (a number of tokens, or
#      auto, the default: the largest that fits),
#      KV_DTYPE (nvfp4, the default, or f16), TRELLIS_MLP (default
#      ../hf_models/muse_glimmer_trellis/mlp_l16_r7_hm.trellis, or none), PREFILL_CHUNK (default: the
#      largest of 8192 .. 1024 that fits), GROUT_GLIMMER_SNAPSHOT_MIB
#      (prefix snapshots, default 320), GROUT_GLIMMER_SESSION_MIB (pinned host
#      memory for parked sessions, default 2048; 0: off. A request of another
#      conversation parks the cached one there, and its next turn loads it back
#      instead of reading it again. Pinned as it is used, never swapped; the
#      default is cut, and an explicit value refused, when the host would be left
#      with less than 4 GiB), GROUT_GLIMMER_SESSION_DISK_MIB (disk for parked
#      sessions, default 0: off. With it, sessions share this much space in a
#      file, and the pinned memory above is a cache of it, so sessions are no
#      longer limited to what fits in RAM: at 200K-300K tokens one takes
#      1-1.4 GiB. Written in the background. The file is readable by you only,
#      has no name, and is gone when the server ends, however it ends),
#      GROUT_GLIMMER_SESSION_DIR (where it goes, default
#      ~/.cache/grout-glimmer; not a tmpfs such as /tmp),
#      GROUT_GLIMMER_RESERVE_MB (device memory
#      left to other programs, default 512), GROUT_GLIMMER_ATTN_FP8 (0:
#      prefill attention in f16, 1: in MXFP8; default: MXFP8 unless --arith
#      asks for something else; NVFP4 KV only), GROUT_GLIMMER_ATTN_STEP_FP8 (0:
#      decode attention in f16 instead of the default FP8, which is lossy and
#      5-8% faster at 128K-300K; NVFP4 KV only), GROUT_GLIMMER_SIBLINGS (most
#      alternative drafts a speculative round verifies beside its main line,
#      default 4; 0 turns them off).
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
SELF=$(realpath "$0")
cd "$(dirname "$SELF")"

# Parked sessions (see --help). Uncomment to change; a value set by the caller still wins.
# export GROUT_GLIMMER_SESSION_MIB=${GROUT_GLIMMER_SESSION_MIB:-2048}      # RAM; 0: no parking, disk included
# export GROUT_GLIMMER_SESSION_DISK_MIB=${GROUT_GLIMMER_SESSION_DISK_MIB:-8192}  # disk tier; 0 (default): off
# export GROUT_GLIMMER_SESSION_DIR=${GROUT_GLIMMER_SESSION_DIR:-$HOME/.cache/grout-glimmer}  # not a tmpfs

ARGS=() IMAGE=auto W4A4=
while [ $# -gt 0 ]; do
    var=
    case $1 in
        -h | --help)
            sed -n '2,/^set -/{/^set -/d;s/^# \{0,1\}//;p}' "$SELF"
            [ ! -x target/release/grout-server ] || exec ./target/release/grout-server --help
            exit 0 ;;
        --image) IMAGE=on ;;
        --no-image) IMAGE=off ;;
        # Flags this script sets itself: the user's value replaces the variable's.
        --model | --model=*) var=MODEL ;;
        --port | --port=*) var=PORT ;;
        --host | --host=*) var=HOST ;;
        --max-seq-len | --max-seq-len=*) var=MAX_SEQ_LEN ;;
        --kv-dtype | --kv-dtype=*) var=KV_DTYPE ;;
        --prefill-chunk | --prefill-chunk=*) var=PREFILL_CHUNK ;;
        --trellis-mlp | --trellis-mlp=*) var=TRELLIS_MLP ;;
        --no-trellis-mlp) TRELLIS_MLP=none ;;
        # Trellis MLPs cannot run with --arith w4a4 (the server refuses).
        --arith=w4a4) W4A4=1; ARGS+=("$1") ;;
        --arith) [ "${2:-}" != w4a4 ] || W4A4=1; ARGS+=("$1") ;;
        *) ARGS+=("$1") ;;
    esac
    if [ -n "$var" ]; then
        case $1 in
            *=*) declare "$var=${1#*=}" ;;
            *)
                [ $# -gt 1 ] || { echo "$1 needs a value" >&2; exit 2; }
                declare "$var=$2"
                shift ;;
        esac
    fi
    shift
done

MODEL=${MODEL:-../hf_models/muse_glimmer_1_5_nvfp4}
PORT=${PORT:-8080}
HOST=${HOST:-127.0.0.1}
MAX_SEQ_LEN=${MAX_SEQ_LEN:-auto}
KV_DTYPE=${KV_DTYPE:-nvfp4}
TRELLIS_DEFAULT=../hf_models/muse_glimmer_trellis/mlp_l16_r7_hm.trellis
if [ -z "${TRELLIS_MLP:-}" ]; then
    TRELLIS_MLP=$TRELLIS_DEFAULT
    if [ -n "$W4A4" ]; then
        TRELLIS_MLP=none
    elif [ ! -f "$TRELLIS_MLP" ]; then
        echo "note: no trellis MLPs at $TRELLIS_MLP, using the checkpoint's NVFP4 MLPs (1.8 GiB more, slower decoding);" >&2
        echo "  make the file with examples/glimmer_trellis --quantize-all --importance (src/glimmer/TRELLIS.md §5e)" >&2
        TRELLIS_MLP=none
    fi
fi
while [[ $MODEL == ?*/ ]]; do MODEL=${MODEL%/}; done # ${MODEL}_assistant
if [ "$MAX_SEQ_LEN" != auto ] && ! [[ $MAX_SEQ_LEN =~ ^[1-9][0-9]{0,8}$ ]]; then
    echo "MAX_SEQ_LEN must be a number of tokens or auto, not '$MAX_SEQ_LEN'" >&2
    exit 2
fi

if [ ! -x target/release/grout-server ]; then
    echo "target/release/grout-server is not built; build it with:" >&2
    echo "  cargo build --release --bin grout-server" >&2
    exit 1
fi
if [ ! -f "$MODEL/config.json" ]; then
    echo "model not found at $MODEL; download meta-models/Muse-Glimmer-1.5-30B-NVFP4 with:" >&2
    echo "  cargo run --release --bin grout-download -- meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir $MODEL" >&2
    exit 1
fi
if [ ! -f "${MODEL}_assistant/config.json" ] && [[ " ${ARGS[*]} " != *" --no-mtp "* ]] && [[ " ${ARGS[*]} " != *" --draft-model"* ]]; then
    echo "note: no drafter in ${MODEL}_assistant, decoding will be slower; get it with:" >&2
    echo "  cargo run --release --bin grout-download -- meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir ${MODEL}_assistant" >&2
fi

if [ "$IMAGE" = auto ] && [ "$KV_DTYPE" = f16 ] && [ "$MAX_SEQ_LEN" != auto ] && [ "$MAX_SEQ_LEN" -gt 524288 ]; then
    echo "note: image input is off at this context length with f16 KV (--image turns it on)" >&2
    IMAGE=off
fi
BASE=(--model "$MODEL" --host "$HOST" --port "$PORT" --max-seq-len "$MAX_SEQ_LEN" --kv-dtype "$KV_DTYPE")
[ "$IMAGE" = off ] || BASE+=(--image)
[ -z "${PREFILL_CHUNK:-}" ] || BASE+=(--prefill-chunk "$PREFILL_CHUNK")
[ "$TRELLIS_MLP" = none ] || BASE+=(--trellis-mlp "$TRELLIS_MLP")

# Take the shared GPU lock if it exists (other agents/benchmarks use it).
LOCK=()
if command -v flock >/dev/null && [ -e /tmp/gpu.lock ]; then
    flock -n /tmp/gpu.lock true || echo "waiting for the GPU: another program holds /tmp/gpu.lock" >&2
    # --no-fork: signals sent to this script's process reach the server.
    LOCK=(flock --no-fork /tmp/gpu.lock)
fi

exec "${LOCK[@]}" ./target/release/grout-server "${BASE[@]}" "${ARGS[@]}"
