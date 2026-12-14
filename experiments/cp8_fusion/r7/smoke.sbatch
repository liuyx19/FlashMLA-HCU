#!/bin/bash
#SBATCH -J cp8check
#SBATCH -p hx1hdnormal01
#SBATCH --gres=dcu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12000M
#SBATCH --time=00:08:00
#SBATCH --output=build/cp8-%j.log
set -eo pipefail
source ../../../experiments/flashmla8rank_baseline/native_env.sh
case "${R7_TEST:-smoke}" in
    smoke) python -u experiments/cp8_fusion/r7/smoke.py ;;
    compact) python -u experiments/cp8_fusion/r7/test_compact.py ;;
    proj) python -u experiments/cp8_fusion/r7/bench_proj.py ;;
    wire) python -u experiments/cp8_fusion/r7/test_wire.py ;;
    cache) python -u experiments/cp8_fusion/r7/cache.py ;;
    dense) python -u experiments/cp8_fusion/r7/test_dense.py ;;
    quant) python -u experiments/cp8_fusion/r7/test_quant.py ;;
    bounds) python -u experiments/cp8_fusion/r7/bounds.py ;;
    edges)
        python -u experiments/cp8_fusion/r7/test_wire.py
        python -u experiments/cp8_fusion/r7/test_compact.py
        ;;
    *) exit 2 ;;
esac
