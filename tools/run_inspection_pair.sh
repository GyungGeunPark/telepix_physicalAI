#!/usr/bin/env bash
# Run inside ust. All stages are resumable from their hash-checked ledgers.
set -euo pipefail
cd /workspace/isaaclab/ust_ws/telepix
test -f /.dockerenv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export FIVE_RENDERERS="${FIVE_RENDERERS:-4}"
exec 9>runs/.inspection_pair.lock
flock -n 9 || { echo "Pair already active"; exit 3; }
for stage in "$@"; do
    case "$stage" in
      collect|train|evaluate|verify|report) ;;
      *) echo "Unknown stage $stage"; exit 2;;
    esac
    for language in en ko; do
        printf '%s %s %s\n' "$(date --iso-8601=seconds)" "$language" "$stage"
        TELEPIX_LANG=$language bash tools/lab.sh -m inspection5 "$stage"
    done
done
echo "$(date --iso-8601=seconds) completed $*"
