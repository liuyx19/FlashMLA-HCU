#!/bin/bash
#SBATCH -J cp8r8ablation
#SBATCH -p hx1hdnormal01
#SBATCH --gres=dcu:8
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=180000M
#SBATCH --time=00:40:00
#SBATCH --output=build/cp8-%j.log
# Both treatments use alternating R7 controls with the same allocator policy.
set -eo pipefail
case "$1" in
    swa) flag=CP8_R8_SWA ;;
    lt) flag=CP8_R8_LT ;;
    ltgraph) flag=CP8_R8_LTGRAPH ;;
    emit) flag=CP8_R8_EMIT ;;
    tie) flag=CP8_R8_TIE ;;
    delay) flag=CP8_R8_DELAY ;;
    read) flag=CP8_R8_READ ;;
    route) flag=CP8_R8_ROUTE ;;
    meta) flag=CP8_R8_META ;;
    cpg) flag=CP8_R8_CPG ;;
    widecp) flag=CP8_R8_WIDE_CP ;;
    fold) flag=CP8_R8_FOLD ;;
    splits) flag=CP8_R8_SPLITS ;;
    undo) flag=CP8_R8_UNDO ;;
    fetch) flag=CP8_R8_FETCH ;;
    bits) flag=CP8_R8_BITS ;;
    repair) flag=CP8_R8_REPAIR ;;
    subset) flag=CP8_R8_SUBSET ;;
    wait) flag=CP8_R8_WAIT ;;
    drain) flag=CP8_R8_DRAIN ;;
    handoff) flag=CP8_R8_HANDOFF ;;
    postpone) flag=CP8_R8_POSTPONE ;;
    chunk) flag=CP8_R8_CHUNK ;;
    earlier) flag=CP8_R8_CHUNK ;;
    body) flag=CP8_R8_BODY ;;
    map) flag=CP8_R8_MAP ;;
    *) exit 2 ;;
esac
test -n "${!flag}"
for arm in "${2:-off}" "${3:-on}"; do
    (
        case "$arm" in
            off)
                if [[ "$1" == earlier ]]; then
                    export CP8_R8_CHUNK=16384
                else
                    unset "$flag"
                fi ;;
            on) ;;
            *) exit 2 ;;
        esac
        trial_label="-$arm"
        source experiments/cp8_fusion/r8/trial.sbatch
    )
done
