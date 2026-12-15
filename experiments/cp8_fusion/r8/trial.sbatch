#!/bin/bash
#SBATCH -J cp8r8trial
#SBATCH -p hx1hdnormal01
#SBATCH --gres=dcu:8
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=180000M
#SBATCH --time=00:20:00
#SBATCH --output=build/cp8-%j.log
# For screening a separate source snapshot while a release array is live.
set -eo pipefail
for key in "${!CP8_@}"; do
    case "$key" in
        CP8_R8_*|CP8_CASES|CP8_FIRST_WARM) ;;
        *) unset "$key" ;;
    esac
done
source experiments/cp8_fusion/r7/recipe.sh
export CP8_PAIR=r7,r8 CP8_SHARD=0
case "${CP8_R8_TEST:-warm}" in
    warm) export CP8_R7_KEEP_CACHE=1 ;;
    clean) unset CP8_R7_KEEP_CACHE ;;
    *) exit 2 ;;
esac
if [[ "${CP8_R8_TRACE:-}" == tail ]]; then export CP8_TAIL=1; fi
if [[ "${CP8_R8_TRACE:-}" == kv ]]; then export CP8_R7_KV=1; fi
source ../../../experiments/flashmla8rank_baseline/native_env.sh
export MASTER_PORT=$((21000 + SLURM_JOB_ID % 12000))
hostname
git rev-parse HEAD
test -n "$CP8_CASES"
export CP8_R8_STAGE="${CP8_R8_STAGE:-r8trial}"
[[ "$CP8_R8_STAGE" =~ ^r8[a-z]+$ ]]
sha256sum "build/$CP8_R8_STAGE/s4b-attention-8rank/python/"*.py
python -c 'import runpy,sys
from pathlib import Path
import os
suite=(Path("build")/os.environ["CP8_R8_STAGE"]/"s4b-attention-8rank/python").resolve(strict=True)
sys.path.insert(0,str(suite))
import launch_replay
assert Path(launch_replay.__file__).parent==suite
sys.path.insert(0,str(Path("../../../experiments/flashmla8rank_baseline").resolve(strict=True)))
runpy.run_path("../../../experiments/flashmla8rank_baseline/launch_native.py", run_name="__main__")' \
    ../replay-bundle/repo --suite --warmup "${WARM:-3}" --repeats "${REPS:-7}" --output "fusion-$SLURM_JOB_ID${trial_label:-}"
