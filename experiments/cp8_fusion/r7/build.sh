#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
export HIP_PATH=/public/software/compiler/dtk-26.04/hip ROCM_PATH=/public/software/compiler/dtk-26.04
export HIPCC_COMPILE_FLAGS_APPEND=--gcc-toolchain=/public/software/compiler/gcc-11.4.0
dir=experiments/cp8_fusion/r7
mkdir -p build
for spec in "$@"; do
    src=s4b-attention-8rank/chain_source/native/dg_hist_score/score.hip
    flags=()
    case "$spec" in
        split|split_csa|split_replay)
            case "$spec" in
                split) order='' ;;
                split_csa) order=save ;;
                split_replay) order=replay ;;
            esac
            CP8_ORDER="$order" CP8_R7_SPLIT_LDS=1 AICC="$ROCM_PATH/bin/aicc" \
                HYTLASS_ROOT="${HYTLASS_ROOT:-../../../third_party/hytlass}" bash build.sh
            sha256sum "build/libr7_$spec.so"
            continue ;;
        linear) ;;
        static) flags=(-DR7_STATIC=1) ;;
        pair) flags=(-DR7_HEAD_PAIR=1) ;;
        compact) flags=(-DR7_COMPACT=1) ;;
        rot) flags=(-DR7_ROTATE=1) ;;
        rotpair) flags=(-DR7_ROTATE=1 -DR7_HEAD_PAIR=1) ;;
        triple2) flags=(-DR7_ROTATE=1 -DR7_TRIPLE=2) ;;
        triple3) flags=(-DR7_ROTATE=1 -DR7_TRIPLE=3) ;;
        tripcompact) flags=(-DR7_ROTATE=1 -DR7_TRIPLE=3 -DR7_COMPACT=1) ;;
        rotcompact) flags=(-DR7_ROTATE=1 -DR7_COMPACT=1) ;;
        tails) flags=(-DR7_ROTATE=1 -DR7_COMPACT=1 -DR7_TAILS=1) ;;
        proj) src="$dir/proj.hip" ;;
        swz) src="$dir/proj.hip"; flags=(-DR7_SWZ=1) ;;
        direct) src="$dir/proj.hip"; flags=(-DR7_DIRECT=1) ;;
        wide) src="$dir/proj.hip"; flags=(-DR7_SWZ=1 -DR7_WIDE=1) ;;
        dw) src="$dir/proj.hip"; flags=(-DR7_DIRECT=1 -DR7_WIDE=1) ;;
        select) src="$dir/select.hip" ;;
        pages) src="$dir/pages.hip" ;;
        publish) src="$dir/publish.hip" ;;
        dense) src="$dir/dense.hip" ;;
        quant) src="$dir/quant.hip" ;;
        *) echo "unknown build $spec" >&2; exit 2 ;;
    esac
    "$ROCM_PATH/bin/hipcc" -O3 -std=c++17 --offload-arch=gfx936 -fPIC -shared \
        -I"$dir" "${flags[@]}" "$src" -o "build/libr7_$spec.so.new"
    mv "build/libr7_$spec.so.new" "build/libr7_$spec.so"
    sha256sum "build/libr7_$spec.so"
done
