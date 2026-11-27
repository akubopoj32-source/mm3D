#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"
shared="$(dirname -- "$root")"
gpu_index="${1:-1}"
steps="${2:-2400}"
if [[ ! "$steps" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Training steps must be a positive integer.\n' >&2
    exit 1
fi
exec 9>"$root/closeout.lock"
if ! flock -n 9; then
    printf 'A closeout batch is already running in this directory.\n' >&2
    exit 1
fi
python_bin="${GERAF_SERVER_PYTHON:-$shared/GeRaF-5090/.venv-blackwell/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    printf 'Python unavailable at %s\n' "$python_bin" >&2
    exit 1
fi
job="$root/results/$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$job"
exec > >(tee "$job/run.log") 2>&1
printf 'Results under %s\n' "$job"
sha256sum --check --quiet inputs.sha256

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS="${MAX_JOBS:-2}"
export PATH="$(dirname -- "$python_bin"):$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu_index" --query-gpu=uuid --format=csv,noheader)"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export PYTHONPATH="$root/src:$root/src/tools${PYTHONPATH:+:$PYTHONPATH}"
if ! "$python_bin" -c 'import open3d' >/dev/null 2>&1; then
    version="$("$python_bin" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    site="$shared/mmnorm-spoon/.venv/lib/python$version/site-packages"
    if [[ -d "$site/open3d" ]]; then
        export PYTHONPATH="$PYTHONPATH:$site"
    fi
fi
"$python_bin" - <<'PY'
import open3d
import scipy
import torch
import trimesh
if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
    raise SystemExit("Select a CUDA-capable RTX 5090.")
print(f"GPU={torch.cuda.get_device_name()} torch={torch.__version__} cuda={torch.version.cuda}")
PY
cd "$root/src"
"$python_bin" setup.py build_ext --inplace
"$python_bin" -c 'import torch; from geraf.ops.RFMatchedFilter import _C; from geraf.ops.RFSignalTracer import _C'

completed=0
failed=0
update_progress() {
    "$python_bin" - "$job" "$completed" "$failed" "$1" <<'PY'
import json
from pathlib import Path
import sys
folder = Path(sys.argv[1])
progress = dict(total=8, completed=int(sys.argv[2]), failed=int(sys.argv[3]), stage=sys.argv[4])
temp = folder / "progress.tmp"
temp.write_text(json.dumps(progress, indent=2) + "\n")
temp.replace(folder / "progress.json")
PY
}
run_job() {
    local name="$1"
    shift
    update_progress "$name"
    printf '\nStarting %s\n' "$name"
    if "$python_bin" -u "$@" 2>&1 | tee "$job/$name.log"; then
        completed=$((completed + 1))
        printf '0\n' > "$job/$name.exitcode"
    else
        local code="$?"
        failed=$((failed + 1))
        printf '%s\n' "$code" > "$job/$name.exitcode"
        printf 'Job %s failed with exit %s. See its log.\n' "$name" "$code"
    fi
    update_progress "$name"
}

for grid in 6 12; do
    run_job "eval-grid-$grid" tools/geraf1_depth_scan.py \
        --case "$root/case" --reference "$root/reference.ply" \
        --out "$job/eval-grid-$grid" --ray-grid "$grid" --cross-device --offsets -10 0 5 30
done
for seed in 42 43 44; do
    for grid in 6 12; do
        run_job "train-grid-$grid-seed-$seed" tools/geraf1_closeout.py \
            --case "$root/case" --reference "$root/reference.ply" \
            --out "$job/train-grid-$grid-seed-$seed" --seed "$seed" --ray-grid "$grid" --steps "$steps"
    done
done
"$python_bin" tools/collect_reproduction_closeout.py "$job"
if [[ "$failed" -eq 0 ]]; then
    update_progress "complete"
else
    update_progress "complete_with_failures"
fi
printf '\nFinished %s of 8 jobs, failed %s. Results under %s\n' "$completed" "$failed" "$job"
test "$failed" -eq 0
