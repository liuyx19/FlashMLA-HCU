#!/bin/bash
#SBATCH --job-name=cp8fusion
#SBATCH --partition=hx1hdnormal01
#SBATCH --gres=dcu:8
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=180000M
#SBATCH --time=01:30:00
#SBATCH --output=build/cp8-%j.log
set -eo pipefail
source ../../../experiments/flashmla8rank_baseline/native_env.sh
export MASTER_PORT=$((21000 + SLURM_JOB_ID % 12000))
hostname
export CP8_SHARD=${SLURM_ARRAY_TASK_ID:-0}
if [[ ${CP8_VARIANT:-} == r7final && -z ${CP8_PAIR:-} ]]; then
    source experiments/cp8_fusion/r7/recipe.sh
    export CP8_VARIANT=r7
fi
python ../../../experiments/flashmla8rank_baseline/launch_native.py ../replay-bundle/repo \
    --suite --warmup "${WARM:-3}" --repeats "${REPS:-9}" --output "fusion-$SLURM_JOB_ID"
