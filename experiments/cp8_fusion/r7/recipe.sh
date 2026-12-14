#!/bin/bash
# Source from the eight-rank checkout, before starting any workers.
for name in "${!CP8_R7_@}"; do
    unset "$name"
done
for lib in flashmla_hcu cp8_{pack,csa,replay} r6_small r7_{split,split_csa,split_replay,quant,pages,rotcompact,tails,select,publish}; do
    if [[ ! -s build/lib$lib.so ]]; then
        echo "missing build/lib$lib.so" >&2
        return 1
    fi
done
export CP8_R7_STATE=1 CP8_R7_ROWS=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1
export CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1
export CP8_R7_PAGES=1 CP8_R7_PUBLISH=1 CP8_R7_QUANT=hip CP8_R7_SPLIT_LDS=1
export CP8_R7_ARENA=1 CP8_R7_SPLIT_CSA=1
