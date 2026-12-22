#!/bin/bash
# FP8 against FP16 decode / verify attention at 128K-300K (plan PLAN_GLIMMER_AGENTIC_CODING.md, section 5).
#
#   scripts/glimmer_fp8_depth.sh {attn|block|spec|needle|kld}
#
# Build first (outside the GPU lock):
#   cargo build --release --example glimmer_spec_forced --example glimmer_kld --example glimmer_needle --example glimmer_attn_bench
#   cargo build --release -p benchmarks --bin glimmer_bench
# OUT (default ~/.cache/grout-glimmer/fp8depth) holds:
#   code.txt, prose.txt   the documents (glimmer_kld_reference.py `long_text`)
#   ref/                  BF16 references: glimmer_kld_reference.py long --length 303104
#                         --windows 131072 204800 262144 299008 --span 4096 --f16 --out OUT/ref
# Every GPU process takes the lock on its own. A/B runs are ABBA. Each step checks its output, since gpu-run's
# status can hide a failure.
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-$HOME/.cache/grout-glimmer/fp8depth}
EX=target/release/examples
MODEL=../hf_models/muse_glimmer_1_5_nvfp4
TRELLIS=../hf_models/muse_glimmer_trellis/mlp_l16_r7_hm.trellis
DEPTHS=131072,204800,262144,307200
STARTS="131072 204800 262144 299008"

# run MEM OUTFILE ARM(off|on) CMD..
run() {
    local mem=$1 out=$2 arm=$3 fp8=0
    shift 3
    [ "$arm" = on ] && fp8=1
    echo "== $out ($(date +%T))"
    GROUT_GLIMMER_ATTN_STEP_FP8=$fp8 scripts/gpu-run -m "fp8depth $(basename "$out")" -M "$mem" -- "$@" >"$out" 2>&1 ||
        { echo "FAILED, see $out"; tail -5 "$out"; exit 1; }
}

mkdir -p "$OUT"/{bench,spec,needle,kld}
case ${1:?} in
attn)
    i=0
    for arm in off on on off; do
        i=$((i + 1))
        run 10 "$OUT/bench/attn$i.$arm.log" $arm $EX/glimmer_attn_bench --fmt nvfp4 --graph 1 --ctx $DEPTHS --t 1,4,8,16 --reps 30
    done
    ;;
block)
    i=0
    for arm in off on on off; do
        i=$((i + 1))
        run 14 "$OUT/bench/block$i.$arm.log" $arm target/release/glimmer_bench --trellis-mlp $TRELLIS --policy w4a4x2 \
            --kv-dtype nvfp4,own,fp8 --chunk 8192 --prompt 128 -n 0 --depth $DEPTHS --blocks 1,4,8,16
    done
    ;;
spec)
    args=(--trellis-mlp $TRELLIS --doc "$OUT/code.txt,$OUT/prose.txt" --depths $DEPTHS --texts "$OUT/spec/texts.json")
    [ -f "$OUT/spec/texts.json" ] || run 16 "$OUT/spec/generate.log" off $EX/glimmer_spec_forced "${args[@]}" --generate
    i=0
    for arm in off on on off; do
        i=$((i + 1))
        run 16 "$OUT/spec/run$i.$arm.log" $arm $EX/glimmer_spec_forced "${args[@]}"
    done
    ;;
needle)
    for doc in code prose; do
        for arm in off on; do
            run 16 "$OUT/needle/$doc.$arm.log" $arm $EX/glimmer_needle --trellis-mlp $TRELLIS --text "$OUT/$doc.txt" \
                --tokens 204800,307200 --kv nvfp4
        done
    done
    ;;
kld)
    for d in $STARTS; do
        for arm in off on; do
            run 16 "$OUT/kld/decode${d}_$arm.log" $arm $EX/glimmer_kld --refs "$OUT/ref" --reference bf16 --sets code,prose,tools \
                --mode decode --decode-from $d --decode-n 4096 --block 16 --arith fast --mlp w4a4x2 --kv-dtype nvfp4,own,fp8 \
                --chunk 8192 --trellis-mlp $TRELLIS --dump-rows "$OUT/kld/decode${d}_$arm.rows" --dump-loss "$OUT/kld/decode${d}_$arm.loss"
            grep -E "^(code|prose|tools|TOTAL)" "$OUT/kld/decode${d}_$arm.log"
        done
    done
    uv run scripts/glimmer_kld_depth.py "$OUT/kld" decode on --base off --starts $STARTS --span 4096 --per-set | tee "$OUT/kld/depth.txt"
    ;;
*)
    echo "unknown step $1" >&2
    exit 2
    ;;
esac
