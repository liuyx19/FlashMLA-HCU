#!/bin/bash
# Start an eight-shard paired replay from the selected R7 build.
set -euo pipefail
cd "$(dirname "$0")/../../.."
for name in "${!CP8_@}"; do
    unset "$name"
done
case "${1:-r6final}" in
    r6final) export CP8_PAIR=r6final,r7 ;;
    baseline) export CP8_PAIR=baseline,r7 ;;
    warm) export CP8_PAIR=r6final,r7 CP8_R7_KEEP_CACHE=1 ;;
    *) echo "usage: bash $0 [r6final|baseline|warm]" >&2; exit 2 ;;
esac
for lib in flashmla_hcu cp8_{pack,csa,replay} r7_{split,split_csa,split_replay,quant,pages,rotcompact,tails,select,publish}; do
    if [[ ! -s build/lib$lib.so ]]; then
        echo "missing build/lib$lib.so" >&2
        exit 1
    fi
done
export CP8_R7_STATE=1 CP8_R7_ROWS=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1
export CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1
export CP8_R7_PAGES=1 CP8_R7_PUBLISH=1 CP8_R7_QUANT=hip CP8_R7_SPLIT_LDS=1
export CP8_R7_ARENA=1 CP8_R7_SPLIT_CSA=1
export CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9
sbatch --time=00:45:00 --array=0-7 experiments/cp8_fusion/run.sbatch
