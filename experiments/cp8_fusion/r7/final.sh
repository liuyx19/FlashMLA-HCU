#!/bin/bash
# Start an eight-shard paired replay from the selected R7 build.
set -euo pipefail
cd "$(dirname "$0")/../../.."
for name in "${!CP8_@}"; do
    unset "$name"
done
source experiments/cp8_fusion/r7/recipe.sh
case "${1:-r6final}" in
    r6final) export CP8_PAIR=r6final,r7 ;;
    baseline) export CP8_PAIR=baseline,r7 ;;
    warm) export CP8_PAIR=r6final,r7 CP8_R7_KEEP_CACHE=1 ;;
    *) echo "usage: bash $0 [r6final|baseline|warm]" >&2; exit 2 ;;
esac
export CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9
sbatch --time=00:45:00 --array=0-7 experiments/cp8_fusion/run.sbatch
