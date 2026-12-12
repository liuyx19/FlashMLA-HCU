#!/bin/bash
#SBATCH --partition=hx1hdnormal01
#SBATCH --gres=dcu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:08:00
#SBATCH --output=build/peak-%j.log
set -eo pipefail
source ../../../experiments/flashmla8rank_baseline/native_env.sh
hostname
hipcc -O3 --offload-arch=gfx936 experiments/cp8_fusion/int8_peak.hip -o build/peak-$SLURM_JOB_ID
build/peak-$SLURM_JOB_ID
