#!/usr/bin/env bash
set -Eeuo pipefail
shopt -s nullglob

root="$(cd -- "$(dirname -- "$0")" && pwd)"
repo="$root/mmNorm"
python_bin="$root/.venv/bin/python"
build="$root/build/ray_tracing"
sample='sample_data/025_mug/robot_collected/90_180_230/exp2'
out="$repo/$sample/nlos/processed/radars/77_ghz"
log_dir="$root/logs/mug/nlos"
archive='mug-nlos.tar'

: "${CUDA_VISIBLE_DEVICES:?Select an idle GPU first}"
if [[ ! -x "$python_bin" || ! -f "$root/build/ready" || ! -s "$build/ray_tracing.so" ]]; then
    echo "Run this script next to the existing mmnorm_spoon.sh environment." >&2
    exit 1
fi
first="${1:-normals}"
case "$first" in
    normals|rsdf|opt) ;;
    *) echo "Usage: bash $0 [normals|rsdf|opt]" >&2; exit 2 ;;
esac

export CUDA_HOME="${MMNORM_CUDA_HOME:-/usr/local/cuda}"
export CUDA_ROOT="$CUDA_HOME" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export PYTHONPATH="$build:$repo/src"
export PATH="$CUDA_HOME/bin:$root/.venv/bin:$PATH"

exec 9>"$root/mug.lock"
flock -n 9 || { echo 'A mug run is already active' >&2; exit 1; }
mkdir -p "$log_dir"

if [[ "$first" == normals ]]; then
    (
        cd "$root/incoming"
        sha256sum --check <(tr -d '\r' < "$archive.sha256")
    )
    tar -xf "$root/incoming/$archive" -C "$repo"

    raw="$repo/$sample/nlos/unprocessed/radars/77_ghz"
    bins=("$raw"/radar_data/*.bin)
    robot=("$raw"/continuous*.pkl)
    poses=("$raw"/antenna*.npz)
    if [[ "${#bins[@]}" != 116 || "${#robot[@]}" != 1 || "${#poses[@]}" != 1 ||
          ! -s "$repo/$sample/experiment_info.json" ]]; then
        echo 'Unexpected mug sample layout' >&2
        exit 1
    fi
    "$python_bin" -c 'import torch; import ray_tracing; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
    printf '025_mug NLOS verified 116 ADC files\n'
fi

stage() {
    local label="$1" program="$2"
    printf '\n[%s] 025_mug / nlos / %s\n' "$(date -Is)" "$label"
    (
        cd "$repo/src/data_processing"
        { time "$python_bin" -u "$program" --name mug --id 025 \
            --is_los n --ext "" --overwrite_existing y; } 2>&1
    ) | tee "$log_dir/$label-$(date +%Y%m%d-%H%M%S).log"
}

if [[ "$first" == normals ]]; then
    stage 01-normals mmwave_normal_estimation.py
fi
if [[ "$first" != opt ]]; then
    [[ -s "$out/normals/normal_data.npz" ]]
    stage 02-rsdf sdf.py
fi
[[ -s "$out/sdf/sdf.npz" ]]
stage 03-optimization isosurface_optimization.py

[[ -s "$out/optimization/opt_output_full_data.npz" ]]
"$python_bin" - "$out/optimization/opt_output_optimization_result.npz" \
    "$root/results/mug/nlos/reproduced.ply" <<'PY'
from pathlib import Path
import sys

import numpy as np

source, destination = map(Path, sys.argv[1:])
with np.load(source, allow_pickle=False) as result:
    points = result["points"]
    taus = result["taus"]
if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
    raise ValueError(f"Invalid point cloud in {source}")
if not taus.size or not np.isfinite(taus).all():
    raise ValueError(f"Invalid isosurface offsets in {source}")
destination.parent.mkdir(parents=True, exist_ok=True)
temporary = destination.with_suffix(".ply.part")
with temporary.open("w", encoding="ascii") as file:
    file.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n")
    file.write("property float x\nproperty float y\nproperty float z\nend_header\n")
    np.savetxt(file, points, fmt="%.8g")
temporary.replace(destination)
print(f"Saved {len(points)} points to {destination}")
PY
