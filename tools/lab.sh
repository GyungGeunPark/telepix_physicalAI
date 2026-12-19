#!/usr/bin/env bash
# One interpreter for the web server, workers and CLI. Only enter a running lab.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
workspace=/workspace/isaaclab/ust_ws
project=$workspace/telepix

if [[ -f /.dockerenv && "$root" == "$project" ]]; then
    cd "$project"
    export TELEPIX_IN_UST=1 TZ=Asia/Seoul PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$project:$project/src:$project/.venv/lib/python3.12/site-packages"
    exec "$workspace/.venvs/lerobot/bin/python" -Bu "$@"
fi

# A development lab mounts the workspace, GPU Compose mounts each source directory.
# Check the actual mount before dispatching so a second checkout cannot run the first.
mounted=$(docker inspect --format '{{if .State.Running}}{{range .Mounts}}{{if eq .Destination "/workspace/isaaclab/ust_ws"}}{{.Source}}/telepix{{else if eq .Destination "/workspace/isaaclab/ust_ws/telepix/tools"}}{{.Source}}/..{{end}}{{end}}{{end}}' ust)
if [[ -z "$mounted" || "$(cd -- "$mounted" && pwd -P)" != "$root" ]]; then
    echo 'The running GPU lab must be mounted from this checkout.' >&2
    exit 1
fi
args=()
for arg in "$@"; do
    if [[ $arg == "$root/"* ]]; then arg="$project/${arg#"$root"/}"; fi
    args+=("$arg")
done
options=(-e "TELEPIX_LANG=${TELEPIX_LANG:-en}" -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=4)
if [[ -n ${FIVE_RENDERERS:-} ]]; then options+=(-e "FIVE_RENDERERS=$FIVE_RENDERERS"); fi
exec docker exec -i -w "$project" "${options[@]}" ust bash tools/lab.sh "${args[@]}"
