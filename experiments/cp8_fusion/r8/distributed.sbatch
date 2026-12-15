#!/bin/bash
#SBATCH -J r8dist
#SBATCH -p hx1hdnormal01
#SBATCH --gres=dcu:8
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=96000M
#SBATCH --time=00:12:00
#SBATCH --output=build/cp8-%j.log
set -eo pipefail
source ../../../experiments/flashmla8rank_baseline/native_env.sh
export MASTER_PORT=$((21000 + SLURM_JOB_ID % 12000))
export OMP_NUM_THREADS=2
python -m torch.distributed.run --nnodes=1 --nproc-per-node=8 --master-addr=127.0.0.1 \
    --master-port="$MASTER_PORT" experiments/cp8_fusion/r8/distributed.py
