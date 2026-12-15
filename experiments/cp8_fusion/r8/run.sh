#!/bin/bash
# Execute on a compute node via sbatch. Only explicit R8 flags survive.
#SBATCH --job-name=cp8r8
#SBATCH --partition=hx1hdnormal01
#SBATCH --gres=dcu:8
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=180000M
#SBATCH --time=00:35:00
#SBATCH --output=build/cp8-%j.log
set -eo pipefail
for name in "${!CP8_@}"; do
    case "$name" in
        CP8_R8_*|CP8_CASES|CP8_FIRST_WARM|CP8_SHARDS) ;;
        *) unset "$name" ;;
    esac
done
if [[ ${CP8_R8_RELEASE:-0} == 1 ]]; then
    source experiments/cp8_fusion/r8/recipe.sh
else
    source experiments/cp8_fusion/r7/recipe.sh
fi
case "${CP8_R8_TEST:-warm}" in
    warm) export CP8_PAIR=r7,r8 CP8_R7_KEEP_CACHE=1 ;;
    clean) export CP8_PAIR=r7,r8 ;;
    baseline) export CP8_PAIR=baseline,r8 ;;
    diagnostic|diagnostic8)
        export CP8_VARIANT=r7 CP8_R7_KEEP_CACHE=1
        if [[ "$CP8_R8_TEST" == diagnostic8 ]]; then export CP8_VARIANT=r8; fi
        case "${CP8_R8_TRACE:-stages}" in
            stages) export CP8_PROFILE=1 ;;
            cpu) export CP8_R7_CPU=1 ;;
            bands) export CP8_PROFILE=1 CP8_R8_BANDS=1 ;;
            device) export CP8_R8_DEVICE=1 ;;
            *) exit 2 ;;
        esac ;;
    *) exit 2 ;;
esac
if [[ "${CP8_R8_TRACE:-}" == kv ]]; then
    export CP8_R7_KV=1
elif [[ "${CP8_R8_TRACE:-}" == tail ]]; then
    export CP8_TAIL=1
elif [[ "${CP8_R8_TRACE:-}" == stress ]]; then
    export CP8_R7_STRESS_ALL=1 CP8_R7_STRESS=12
fi
git rev-parse HEAD
source experiments/cp8_fusion/run.sbatch
