#!/bin/bash
#SBATCH --partition=hx1hdnormal01
#SBATCH --gres=dcu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:05:00
#SBATCH --output=build/r6-probe-%j.log
set -eo pipefail
source ../../../experiments/flashmla8rank_baseline/native_env.sh
python experiments/cp8_fusion/r6_probe.py
