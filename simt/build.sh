#!/bin/bash
# Builds simt/grout_simtlib (cuda-oxide #[tile_export] functions) into a static
# tile library for sm_120, target/simt/grout_simtlib.tilelib, and
# simt/grout_simtk (whole cuda-oxide kernels) into target/simt/grout_simtk.ptx. Kernels that
# call it (src/inkling/simt.rs) find it there or at $GROUT_SIMT_TILELIB.
#
# Needs the CUDA Rust checkout (CUDA_RUST, default ~/src/cuda-rust) with a
# built cargo-oxide and codegen backend (cd $CUDA_RUST/cuda-oxide &&
# cargo oxide doctor), and CUDA 13.5's tileiras. Pass --features redux to use
# redux.sync (needs a backend built from 2026-11 sources or later; an older
# one misdetects integer redux as the sm_100a f32 form).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
CUDA_RUST=${CUDA_RUST:-$HOME/src/cuda-rust}
oxide=$CUDA_RUST/cuda-oxide
export CUDA_OXIDE_BACKEND=${CUDA_OXIDE_BACKEND:-$oxide/crates/rustc-codegen-cuda/target/x86_64-unknown-linux-gnu/debug/librustc_codegen_cuda.so}
cargo_oxide=${CARGO_OXIDE:-$oxide/target/debug/cargo-oxide}
out=$here/../target/simt
mkdir -p "$out"
cd "$here/grout_simtlib"
CARGO_TARGET_DIR=$out/cargo "$cargo_oxide" tilelib --arch sm_120 \
    -o "$out/grout_simtlib.tilelib" "$@"
# cargo oxide writes its intermediates next to the crate; keep them in target/.
for f in grout_simtlib.ltoir grout_simtlib.iface.tilebc grout_simtlib.impl.tilebc \
         grout_simtlib.tilelib.mlir grout_simtlib.tileexports.json grout_simtlib.ll \
         grout_simtlib.target grout_simtlib.options grout_simtlib.kernels; do
    if [ -e "$f" ]; then mv -f "$f" "$out/"; fi
done
echo "built $out/grout_simtlib.tilelib"

# Whole SIMT kernels (cuda-oxide #[kernel]s) as PTX: target/simt/grout_simtk.ptx.
cd "$here/grout_simtk"
CARGO_TARGET_DIR=$out/cargo-k "$cargo_oxide" build --arch sm_120
for f in grout_simtk.ptx grout_simtk.ll grout_simtk.linked.ll grout_simtk.linked.opt.ll; do
    if [ -e "$f" ]; then mv -f "$f" "$out/"; fi
done
echo "built $out/grout_simtk.ptx"
