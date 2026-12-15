#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export ROCM_PATH=/public/software/compiler/dtk-26.04
export HIP_PATH="$ROCM_PATH/hip"
export HIPCC_COMPILE_FLAGS_APPEND=--gcc-toolchain=/public/software/compiler/gcc-11.4.0
dir=experiments/cp8_fusion/r8
if [[ $# == 1 && "$1" == release ]]; then
    source "$dir/libraries.sh"
    set -- "${r8_libraries[@]}"
fi
mkdir -p build
for item in "$@"; do
    src=s4b-attention-8rank/chain_source/native/dg_hist_score/score.hip
    flags=(-DR7_ROTATE=1)
    link=()
    if [[ "$item" != dense_* ]]; then
        flags+=(-DR7_COMPACT=1)
    fi
    case "${item#dense_}" in
        tail|tail_v2) src="$dir/tail.hip"; flags=() ;;
        finish) src="experiments/cp8_fusion/r7/select.hip"; flags=(-DR8_FINISH=1) ;;
        finish4) src="experiments/cp8_fusion/r7/select.hip"; flags=(-DR8_FINISH=1 -DR8_BINS=4) ;;
        resample) src="experiments/cp8_fusion/r7/select.hip"; flags=(-DR8_RESAMPLE=1 -DR8_BINS=4) ;;
        aos_select) src="experiments/cp8_fusion/r7/select.hip"; flags=(-DR8_RESAMPLE=1 -DR8_BINS=4 -DR8_AOS=1) ;;
        pair[0-9]*)
            rank=${item:4}
            src="$dir/chunk.hip"
            flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_STATUS=1 -DR8_PACK=1 -DR8_BOUND=1 -DR8_REFINE=1
                    -DR8_GUARD=1 "-DR8_RANK=${rank%_tails}" -DR8_AOS=1 -DR8_EMIT_8=1)
            [[ "$rank" == 24 ]] && flags+=(-DR8_PREFIX_CTA=1)
            [[ "$rank" == *_tails ]] && flags+=(-DR7_TAILS=1) ;;
        undo|hold4|hold8|hold12)
            src="experiments/cp8_fusion/r7/select.hip"
            flags=(-DR8_RESAMPLE=1 -DR8_BINS=4 -DR8_UNDO=1)
            [[ "$item" == hold* ]] && flags+=("-DR8_HOLD=${item#hold}") ;;
        mark) src="experiments/cp8_fusion/r7/select.hip"; flags=(-DR8_RESAMPLE=1 -DR8_BINS=4 -DR8_MARK_SHORT=1) ;;
        replay_tie) src="$dir/replay_tie.hip"; flags=() ;;
        repair) src="$dir/repair.hip"; flags=() ;;
        handoff) src="$dir/handoff.hip"; flags=() ;;
        subset) src="$dir/subset.hip"; flags=() ;;
        fold) src="$dir/fold.hip"; flags=() ;;
        emit4_w|emiteight_w|interior4_w|interioreight_w)
            python3 "$dir/emit_build.py" "$src" "$item"
            flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_STATUS=1 -DR8_PACK=1 -DR8_BOUND=1 -DR8_REFINE=1)
            flags+=("-I$(dirname "$src")")
            src="build/$item.hip" ;;
        rank[0-9]*|fast[0-9]*|live[0-9]*|grid[0-9]*|part[0-9]*|body[0-9]*|pull[0-9]*|both[0-9]*|bits[0-9]*)
            rank=${item:4}
            flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_STATUS=1 -DR8_PACK=1 -DR8_BOUND=1 -DR8_REFINE=1
                    -DR8_GUARD=1 "-DR8_RANK=${rank%_tails}")
            if [[ "$item" == grid* ]]; then
                flags+=(-DR8_EMIT_8=1 -DR8_GROUPING=1)
            elif [[ "$item" == body* ]]; then
                flags+=(-DR8_EMIT_8=1 -DR8_PREFIX_CTA=1)
                src="$dir/chunk.hip"
            elif [[ "$item" == bits* ]]; then
                flags+=(-DR8_EMIT_8=1 -DR8_BITS=1)
                [[ "$rank" == 24 ]] && flags+=(-DR8_PREFIX_CTA=1)
                src="$dir/chunk.hip"
            elif [[ "$item" == pull* || "$item" == both* ]]; then
                flags+=(-DR8_EMIT_8=1)
                if [[ "$item" == pull* ]]; then
                    flags+=(-DR8_PULL=1)
                else
                    flags+=(-DR8_PULL=2)
                fi
                [[ "$rank" == 24 ]] && flags+=(-DR8_PREFIX_CTA=1)
                src="$dir/chunk.hip"
            elif [[ "$item" == part* ]]; then
                flags+=(-DR8_EMIT_8=1)
                src="$dir/chunk.hip"
            elif [[ "$item" == live* ]]; then
                flags+=(-DR8_EMIT_8=1)
            elif [[ "$item" == fast* ]]; then
                python3 "$dir/emit_build.py" "$src" "$item"
                flags+=("-I$(dirname "$src")")
                src="build/$item.hip"
            fi
            [[ "$item" == *_tails ]] && flags+=(-DR7_TAILS=1) ;;
        bins4|bins8|bins16|bins4a|bins8a|bins16a|append)
            src=experiments/cp8_fusion/r7/select.hip; flags=()
            if [[ "$item" == bins* ]]; then
                bins=${item#bins}
                flags+=("-DR8_BINS=${bins%a}")
            fi
            if [[ "$item" == append || "$item" == *a ]]; then flags+=(-DR8_APPEND=1); fi ;;
        safetail) src="$dir/tail.hip"; flags=(-DR8_INTRINSIC=1) ;;
        safejoint) src="$dir/joint.hip"; flags=(-DR8_INTRINSIC=1) ;;
        dual) src="$dir/joint.hip"; flags=(-DR8_INTRINSIC=1 -DR8_DUAL=1) ;;
        front) src="$dir/front.hip"; flags=(-DR8_INTRINSIC=1 -DR8_INDIRECT=1 -DR8_SPLIT=1) ;;
        ceil) src="$dir/ceil.hip"; flags=() ;;
        spread|spread_bound|spread_twin)
            src="$dir/spread.hip"; flags=()
            [[ "$item" == spread_twin ]] && flags+=(-DR8_TWIN=1) ;;
        order512) src="$dir/order512.hip"; flags=() ;;
        gather|checked_gather) src="$dir/gather.hip"; flags=() ;;
        lt_plan) src="$dir/lt_plan.hip"; flags=(); link=(-L"$ROCM_PATH/lib" -lhipblaslt) ;;
        stable_csa)
            CP8_ORDER=save CP8_R7_SPLIT_LDS=1 CP8_R8_CSA_BUILD=stable AICC="$ROCM_PATH/bin/aicc" \
                HYTLASS_ROOT="${HYTLASS_ROOT:-../../../third_party/hytlass}" bash build.sh
            sha256sum build/libr8_stable_csa.so
            continue ;;
        panel4|panel8|panel4d|panel8d|panel4b|panel8b|panel4bd|panel8bd|panel[48]bp|panel[48]bz|panel[48]bpz)
            src="$dir/panels.hip"; flags=("-DR8_PANEL_WAVES=${item:5:1}")
            if [[ "$item" == *b* ]]; then flags+=(-DR8_PANEL_BUILTIN=1); fi
            if [[ "$item" == *bp* ]]; then flags+=(-DR8_PANEL_PIPE=1); fi
            if [[ "$item" == *z ]]; then flags+=(-DR8_PANEL_PROBE=1); fi
            if [[ "$item" == *d ]]; then flags+=(-DR8_PANEL_DELAY=1); fi ;;
        fp8) src="$dir/fp8.hip"; flags=() ;;
        exact) src="$dir/exact.hip"; flags=() ;;
        intrinsic) src="$dir/exact.hip"; flags=(-DR8_INTRINSIC=1) ;;
        d2l) src="$dir/exact.hip"; flags=(-DR8_INTRINSIC=1 -DR8_D2L=1) ;;
        bucket) src="$dir/exact.hip"; flags=(-DR8_INTRINSIC=1 -DR8_D2L=1 -DR8_BUCKET=1) ;;
        bucketh[124]|bucketh[124]l|bucketh[124]lz)
            src="$dir/exact.hip"
            flags=(-DR8_INTRINSIC=1 -DR8_D2L=1 -DR8_BUCKET=1 "-DR8_HEADS=${item:7:1}")
            [[ "$item" == *l* ]] && flags+=(-DR8_LOOK=1)
            [[ "$item" == *z ]] && flags+=(-DR8_ZERO=1) ;;
        bucketz|bucketd|bucketdz|bucketu|bucketu2|bucketwc|bucketww|bucketwc0|bucketww0)
            src="$dir/exact.hip"
            flags=(-DR8_INTRINSIC=1 -DR8_D2L=1 -DR8_BUCKET=1)
            case "$item" in
                bucketz) flags+=(-DR8_ZERO=1) ;;
                bucketd) flags+=(-DR8_DELAY=1) ;;
                bucketdz) flags+=(-DR8_DELAY=1 -DR8_ZERO=1) ;;
                bucketu) flags+=(-DR8_DELAY=1 -DR8_ZERO=1 -DR8_UNROLL=2) ;;
                bucketu2) flags+=(-DR8_ZERO=1 -DR8_UNROLL=2) ;;
                bucketwc*) flags+=(-DR8_COLUMN_TILES=4)
                    if [[ "$item" == *0 ]]; then flags+=(-DR8_ZERO=1); fi ;;
                bucketww*) flags+=(-DR8_INT_WAVES=8)
                    if [[ "$item" == *0 ]]; then flags+=(-DR8_ZERO=1); fi ;;
            esac ;;
        joint|joint_v2) src="$dir/joint.hip"; flags=() ;;
        back) src="$dir/back.hip"; flags=(-DR8_OUTPUT_DESCRIPTOR=1 -DR8_INTRINSIC=1) ;;
        split) src="$dir/joint.hip"; flags=(-DR8_SPLIT=1) ;;
        raw) flags+=(-DR8_RAW=1) ;;
        now) flags+=(-DR8_RAW=1 -DR8_NOW=1) ;;
        late) flags+=(-DR8_RAW=1 -DR8_LATE=1) ;;
        noprio) flags+=(-DR8_RAW=1 -DR8_NO_PRIO=1) ;;
        raw_w) flags+=(-DR8_RAW=1 -DR8_W=1) ;;
        status_w) flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_STATUS=1) ;;
        pack_w) flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_STATUS=1 -DR8_PACK=1) ;;
        pair2_w|pair2static_w|occ_w|occn_w|stat_w|bin_w|bin2_w|bin4_w)
            flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_STATUS=1 -DR8_PACK=1)
            case "$item" in
                bin_w) flags+=(-DR8_BOUND=1) ;;
                bin2_w) flags+=(-DR8_BOUND=2) ;;
                bin4_w) flags+=(-DR8_BOUND=4) ;;
                pair2_w) flags+=(-DR8_W2=1) ;;
                pair2static_w) flags+=(-DR8_W2=1 -DR7_STATIC=1) ;;
                occ_w) flags+=(-DR8_WAVES=2) ;;
                occn_w) flags+=(-DR8_WAVES=2 -DR8_NOW=1) ;;
                stat_w) flags+=(-DR7_STATIC=1) ;;
            esac ;;
        pack_w_tails) flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_STATUS=1 -DR8_PACK=1 -DR7_TAILS=1) ;;
        bin_w_tails) flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_STATUS=1 -DR8_PACK=1 -DR8_BOUND=1 -DR7_TAILS=1) ;;
        stage1_w|stage2_w|stage3_w|stage2f_w)
            flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_STATUS=1 -DR8_PACK=1 -DR8_BOUND=1 -DR8_REFINE=1)
            flags+=("-DR8_STAGE=${item:5:1}")
            [[ "$item" == stage2f_w ]] && flags+=(-DR8_FENCE=1) ;;
        wg4p_w|wg8p_w|wg4d_w|wg4r_w|wg8r_w)
            python3 "$dir/group_build.py" "$src" "$item"
            flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_STATUS=1 -DR8_PACK=1 -DR8_BOUND=1 -DR8_REFINE=1)
            flags+=("-I$(dirname "$src")")
            src="build/$item.hip" ;;
        wlds_w|wlfast_w|wcomb_w)
            python3 "$dir/weight_build.py" "$src" "$item"
            flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_STATUS=1 -DR8_PACK=1 -DR8_BOUND=1 -DR8_REFINE=1)
            flags+=("-I$(dirname "$src")")
            src="build/$item.hip" ;;
        builtin_w|bnow_w|bfree_w|bfence_w|reuse_w|bprio_w|bstat_w)
            python3 "$dir/mmac_build.py" "$src" "$item"
            flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_STATUS=1 -DR8_PACK=1 -DR8_BOUND=1 -DR8_REFINE=1)
            flags+=("-I$(dirname "$src")")
            case "$item" in
                bnow_w) flags+=(-DR8_NOW=1) ;;
                bprio_w|bfree_w) flags+=(-DR8_NO_PRIO=1) ;;
                bstat_w) flags+=(-DR7_STATIC=1) ;;
            esac
            src="build/$item.hip" ;;
        refine_w|refine_w_tails|guard_w|guard_w_tails)
            flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_STATUS=1 -DR8_PACK=1 -DR8_BOUND=1 -DR8_REFINE=1)
            [[ "$item" == guard_* ]] && flags+=(-DR8_GUARD=1)
            [[ "$item" == *_tails ]] && flags+=(-DR7_TAILS=1) ;;
        limit_w) flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_WAVES=3) ;;
        size_w) flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_WAVES=4) ;;
        wave_w) flags+=(-DR8_RAW=1 -DR8_W=1 -DR8_WAVE=1) ;;
        raw_w_tails) flags+=(-DR8_RAW=1 -DR8_W=1 -DR7_TAILS=1) ;;
        wide) [[ "$item" == dense_* ]] || exit 2; flags+=(-DR8_WIDE=1) ;;
        widei|wider|wideni|widens)
            [[ "$item" == dense_* ]] || exit 2
            flags+=(-DR8_WIDE=1 -DR8_W=1)
            case "$item" in
                dense_widei|dense_wideni|dense_widens) flags+=(-DR8_NOW=1) ;;
            esac
            if [[ "$item" != dense_widei ]]; then
                flags+=("-I$(dirname "$src")")
                sed 's/: "=[\&]v"(d) : "v"(a), "v"(b), "v"(c)/: "=v"(d) : "v"(a), "v"(b), "0"(c)/' \
                    "$src" > "build/$item.hip"
                src="build/$item.hip"
            fi
            if [[ "$item" == dense_widens ]]; then flags+=(-DR7_STATIC=1); fi ;;
        w) flags+=(-DR8_W=1) ;;
        qw) flags+=(-DR8_W=1 -DR8_Q=1) ;;
        lanes) flags+=(-DR8_W=1 -DR8_Q=2) ;;
        *) echo "unknown build $item" >&2; exit 2 ;;
    esac
    lib=build/libr8_$item.so
    "$ROCM_PATH/bin/hipcc" -O3 -std=c++17 --offload-arch=gfx936 -fPIC -shared \
        -I"$dir" -Iexperiments/cp8_fusion/r7 "${flags[@]}" "$src" "${link[@]}" -o "$lib.new"
    mv "$lib.new" "$lib"
    sha256sum "$lib"
done
