#!/bin/bash
#SBATCH --job-name=r8pad
#SBATCH --partition=hx1hdnormal01
#SBATCH --gres=dcu:8
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=180000M
#SBATCH --time=00:16:00
#SBATCH --array=0-4%1
#SBATCH --output=build/cp8-%j.log
set -eo pipefail
for option in "${!CP8_@}"; do unset "$option"; done
export CP8_CASES=length-262147-v6/layer2 CP8_FIRST_WARM=5 WARM=5 REPS=14 CP8_R8_TRACE=tail
case "$SLURM_ARRAY_TASK_ID" in
    0) export CP8_R8_QA=joint CP8_R8_Q=hip ;;
    1) export CP8_R8_OB=joint ;;
    2) export CP8_R8_RMS=1 ;;
    3) export CP8_R8_INDEX=tail ;;
    4) export CP8_R8_QA=joint CP8_R8_Q=hip CP8_R8_RMS=1 CP8_R8_INDEX=tail CP8_R8_OB=joint ;;
    5) export CP8_R8_QA=joint ;;
    6) export CP8_R8_Q=hip ;;
    *) exit 2 ;;
esac
unset SLURM_ARRAY_TASK_ID
source experiments/cp8_fusion/r8/run.sh
