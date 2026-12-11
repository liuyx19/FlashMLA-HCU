#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: bash run_case.sh <S4b bundle root> [replay options]" >&2
    exit 2
fi
bundle_root=$1
shift
source_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
result_root="${RESULT_ROOT:-$source_root/results}"
for item in case-manifest.json cases blobs runtime/overlay-p runtime/vendor/sglang runtime/controls/suite-plan.json; do
    if [[ ! -e "$bundle_root/$item" ]]; then
        echo "S4b bundle is missing $item in $bundle_root" >&2
        exit 2
    fi
done

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python3 -m torch.distributed.run --nnodes=1 --nproc-per-node=8 \
    --master-port="${MASTER_PORT:-29916}" \
    "$source_root/python/replay_suite_v7.py" --repository "$bundle_root" \
    --result-root "$result_root" "$@"
