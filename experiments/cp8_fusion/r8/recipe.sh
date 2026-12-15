#!/bin/bash
# Load the candidate from the source root before choosing a pairing and cache policy.
source experiments/cp8_fusion/r7/recipe.sh
for name in "${!CP8_R8_@}"; do
    case "$name" in
        CP8_R8_TEST|CP8_R8_TRACE) ;;
        *) unset "$name" ;;
    esac
done
for name in joint tail front guard_w guard_w_tails bins4 stable_csa resample spread \
            checked_gather repair subset body24 part24 part36 part36_tails part56 part56_tails \
            live24 live36 live56 live36_tails live56_tails; do
    if [[ ! -s build/libr8_$name.so ]]; then
        echo "missing build/libr8_$name.so" >&2
        return 1
    fi
done
export CP8_R8_QA=joint CP8_R8_Q=hip CP8_R8_OB=joint CP8_R8_RMS=1
export CP8_R8_INDEX=tail CP8_R8_SPARSE=1 CP8_R8_FRONT=graph CP8_R8_FRONT_LOCAL=1
export CP8_R8_BANDS_MODE=batch CP8_R8_SCORE=guard_w CP8_R8_JOIN=16 CP8_R8_MEDIUM=range
export CP8_R8_BINS=4 CP8_R8_EARLY=1 CP8_R8_FAST=both
export CP8_R8_LT=3072 CP8_R8_STABLE=1 CP8_R8_SWA=early
export CP8_R8_EMIT=live CP8_R8_SAMPLE=tight CP8_R8_SPREAD=1
export CP8_R8_READ=1 CP8_R8_META=1 CP8_R8_MAP=1 CP8_R8_DELAY=extra
export CP8_R8_CHUNK=16384 CP8_R8_REPAIR=1 CP8_R8_WAIT=late
export CP8_R8_CPG=1 CP8_R8_WIDE_CP=1 CP8_R8_PAD=1
export CP8_R8_SUBSET=1
export CP8_R8_BODY=long
