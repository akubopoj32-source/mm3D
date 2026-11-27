#!/usr/bin/env bash
set -Eeuo pipefail
shopt -s nullglob

root="$(cd -- "$(dirname -- "$0")" && pwd)"
repo="$root/mmNorm"
python_bin="$root/.venv/bin/python"
build="$root/build/ray_tracing"
sample='sample_data/004_sugar_box/robot_collected/0_0_0/exp2'
: "${CUDA_VISIBLE_DEVICES:?Select an idle GPU before starting}"
if [[ ! -x "$python_bin" || ! -f "$root/build/ready" || ! -s "$build/ray_tracing.so" ]]; then
    echo "The mmNorm environment was not found under $root. Upload this script next to mmnorm_spoon.sh." >&2
    exit 1
fi

export CUDA_HOME="${MMNORM_CUDA_HOME:-/usr/local/cuda}"
export CUDA_ROOT="$CUDA_HOME" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export PYTHONPATH="$build:$repo/src"
export PATH="$CUDA_HOME/bin:$root/.venv/bin:$PATH"

exec 9>"$root/sugar_box.lock"
flock -n 9 || { echo 'A sugar-box run is already active'; exit 1; }

unpack() {
    local mode="$1"
    local archive="sugar-box-$mode.tar"
    (
        cd "$root/incoming"
        sha256sum --check <(tr -d '\r' < "$archive.sha256")
    )
    tar -xf "$root/incoming/$archive" -C "$repo"

    local raw="$repo/$sample/$mode/unprocessed/radars/77_ghz"
    local bins=("$raw"/radar_data/*.bin)
    local robot=("$raw"/continuous*.pkl)
    local poses=("$raw"/antenna*.npz)
    if [[ "${#bins[@]}" != 115 || "${#robot[@]}" != 1 || "${#poses[@]}" != 1 ||
          ! -s "$repo/$sample/experiment_info.json" ]]; then
        echo "Unexpected raw-input layout for $mode" >&2
        return 1
    fi
    printf '004_sugar_box %s: verified 115 ADC files and robot records\n' "$mode"
}

stage() {
    local mode="$1" label="$2" program="$3"
    local is_los=n
    [[ "$mode" != los ]] || is_los=y
    local log_dir="$root/logs/sugar_box/$mode"
    mkdir -p "$log_dir"
    printf '\n[%s] 004_sugar_box / %s / %s\n' "$(date -Is)" "$mode" "$label"
    (
        cd "$repo/src/data_processing"
        { time "$python_bin" -u "$program" --name sugar_box --id 004 \
            --is_los "$is_los" --ext "" --overwrite_existing y; } 2>&1
    ) | tee "$log_dir/$label-$(date +%Y%m%d-%H%M%S).log"
}

export_ply() {
    local mode="$1" optimizer="$2"
    [[ -s "$optimizer/opt_output_full_data.npz" ]]
    "$python_bin" - "$optimizer/opt_output_optimization_result.npz" \
        "$root/results/sugar_box/$mode/reproduced.ply" <<'PY'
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
with temporary.open("w", encoding="ascii") as f:
    f.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n")
    f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
    np.savetxt(f, points, fmt="%.8g")
temporary.replace(destination)
print(f"Saved {len(points)} points to {destination}")
PY
}

run() {
    local mode="$1" first="$2"
    local out="$repo/$sample/$mode/processed/radars/77_ghz"
    case "$first" in
        normals) stage "$mode" 01-normals mmwave_normal_estimation.py ;;
        rsdf|opt) ;;
        *) echo 'Expected normals, rsdf or opt' >&2; return 2 ;;
    esac
    if [[ "$first" != opt ]]; then
        [[ -s "$out/normals/normal_data.npz" ]]
        stage "$mode" 02-rsdf sdf.py
    fi
    [[ -s "$out/sdf/sdf.npz" ]]
    stage "$mode" 03-optimization isosurface_optimization.py
    export_ply "$mode" "$out/optimization"
}

case "${1:-all}" in
    all)
        unpack los
        unpack nlos
        run los normals
        run nlos normals
        ;;
    run)
        mode="${2:-}"
        case "$mode" in
            los|nlos) run "$mode" "${3:-normals}" ;;
            *) echo 'Expected los or nlos' >&2; exit 2 ;;
        esac
        ;;
    *)
        echo "Usage: bash $0 all | run {los|nlos} [normals|rsdf|opt]" >&2
        exit 2
        ;;
esac
