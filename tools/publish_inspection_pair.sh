#!/usr/bin/env bash
# Publish an independent paired analysis after both per-language reports.
set -euo pipefail
cd /workspace/isaaclab/ust_ws/telepix
test -e /.dockerenv
for lang in en ko; do
    base=runs/isaac_20261219_inspection5_$lang
    test -s "$base/audit.json" && test -s "$base/report_summary.json" || {
        echo "Run the $lang report stage first." >&2
        exit 1
    }
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PATH="$PWD/../.runtime/isaaclab3/native/node/bin:$PATH"
TELEPIX_LANG=en bash tools/lab.sh -m inspection5 compare

