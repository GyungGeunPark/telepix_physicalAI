#!/usr/bin/env bash
# GPU Compose mounts both the read-only source and the writable experiment volume.
set -euo pipefail
bash tools/lab.sh tools/clean_release.py auto
exec bash tools/lab.sh "$@"
