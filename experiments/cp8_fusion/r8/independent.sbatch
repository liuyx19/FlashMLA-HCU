#!/bin/bash
#SBATCH -J r8independent
#SBATCH -p hx1hdnormal01
#SBATCH --gres=dcu:8
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=180000M
#SBATCH --time=00:35:00
#SBATCH --output=build/cp8-%j.log
# Launch separate processes on one node to avoid retaining the other arm's arena.
set -eo pipefail
for name in "${!CP8_@}"; do
    case "$name" in
        CP8_CASES|CP8_FIRST_WARM) ;;
        *) unset "$name" ;;
    esac
done
test -n "$CP8_CASES"
hostname
git rev-parse HEAD
source ../../../experiments/flashmla8rank_baseline/native_env.sh
for arm in r7 r8; do
    (
        source "experiments/cp8_fusion/$arm/recipe.sh"
        export CP8_VARIANT="$arm" CP8_R7_KEEP_CACHE=1 CP8_SHARD=0
        export MASTER_PORT=$((21000 + SLURM_JOB_ID % 12000))
        python ../../../experiments/flashmla8rank_baseline/launch_native.py ../replay-bundle/repo \
            --suite --warmup "${WARM:-3}" --repeats "${REPS:-3}" \
            --output "fusion-$SLURM_JOB_ID-$arm"
    )
done
