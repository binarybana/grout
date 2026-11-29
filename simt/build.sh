#!/bin/bash
# Dev helper for the tile-library prototype only (GROUT_INKLING_SIMT=1, an
# experiment): builds simt/grout_simtlib (cuda-oxide #[tile_export] functions)
# into target/simt/grout_simtlib.tilelib, which src/inkling/simt.rs and
# tests/inkling_simt.rs find there or at $GROUT_SIMT_TILELIB.
#
# The whole cuda-oxide kernels (oxide-kernels/: fusion + SIMT GEMVs) are NOT
# built here: grout's build.rs builds and embeds them on every `cargo build`.
#
# Needs cargo-oxide at the pinned commit (README.md, "cuda-oxide kernels"; or
# CARGO_OXIDE=<path>) and CUDA 13.5's tileiras. Pass --features redux to use
# redux.sync for the warp max.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cargo_oxide=${CARGO_OXIDE:-cargo-oxide}
out=$here/../target/simt
mkdir -p "$out"
# cargo-oxide touches the crate's sources and writes its intermediates next to
# them: build a copy under target/.
# (named after the crate: `cargo oxide tilelib` names its artifacts after the directory)
stage=$out/grout_simtlib
rm -rf "$stage" && mkdir -p "$stage"
cp -r "$here/grout_simtlib/." "$stage/"
cd "$stage"
env -u RUSTFLAGS -u CARGO_TARGET_DIR -u RUSTUP_TOOLCHAIN \
    CARGO_TARGET_DIR="$out/cargo" "$cargo_oxide" tilelib --arch sm_120 \
    -o "$out/grout_simtlib.tilelib" "$@"
echo "built $out/grout_simtlib.tilelib"
