#!/bin/bash
#SBATCH -J cp8r8single
#SBATCH -p hx1hdnormal01
#SBATCH --gres=dcu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12000M
#SBATCH --time=00:12:00
#SBATCH --output=build/cp8-%j.log
set -eo pipefail
source ../../../experiments/flashmla8rank_baseline/native_env.sh
export PYTHONPATH="$PWD/experiments/cp8_fusion/r7:$PWD/s4b-attention-8rank/python:${PYTHONPATH:-}"
python -u "experiments/cp8_fusion/r8/$1.py" "${@:2}"
