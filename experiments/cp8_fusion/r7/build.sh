#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
export HIP_PATH=/public/software/compiler/dtk-26.04/hip ROCM_PATH=/public/software/compiler/dtk-26.04
export HIPCC_COMPILE_FLAGS_APPEND=--gcc-toolchain=/public/software/compiler/gcc-11.4.0
src=s4b-attention-8rank/chain_source/native/dg_hist_score/score.hip
dir=experiments/cp8_fusion/r7
mkdir -p build
for spec in "$@"; do
    flags=()
    case "$spec" in
        linear) ;;
        static) flags=(-DR7_STATIC=1) ;;
        pair) flags=(-DR7_HEAD_PAIR=1) ;;
        *) echo "unknown build $spec" >&2; exit 2 ;;
    esac
    "$ROCM_PATH/bin/hipcc" -O3 -std=c++17 --offload-arch=gfx936 -fPIC -shared \
        -I"$dir" "${flags[@]}" "$src" -o "build/libr7_$spec.so"
    sha256sum "build/libr7_$spec.so"
done
