#!/usr/bin/env bash
set -Eeuo pipefail

root="$(cd -- "$(dirname -- "$0")" && pwd)"
repo="$root/mmNorm"
python_bin="$root/.venv/bin/python"
build="$root/build/ray_tracing"
sample='sample_data/031_spoon/robot_collected/180_180_180/exp2'
shared_python='/opt/miniforge3/envs/torch-common/bin/python'
revision='db0db5ece51e10ea8e670e3f1629c8df66f71919'
result='opt_output_optimization_result.npz'

export PYTHONNOUSERSITE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$build:$repo/src"
export CUDA_HOME="${MMNORM_CUDA_HOME:-/usr/local/cuda}"
export CUDA_ROOT="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$root/.venv/bin:$PATH:${shared_python%/*}"
mkdir -p "$root/logs" "$root/reference"

check_archive() {
    (
        cd "$root/incoming"
        sha256sum --check <(tr -d '\r' < "$1.sha256")
    )
}

prepare() {
    : "${CUDA_VISIBLE_DEVICES:?先运行 nvidia-smi 并指定一张空闲 GPU}"
    exec 8>"$root/prepare.lock"
    flock -n 8 || { echo '另一个终端正在准备环境'; return 1; }
    rm -f "$root/build/ready"
    if [[ ! -f "$repo/src/utils/params.json" ]]; then
        check_archive mmnorm-code.tar
        mkdir -p "$repo"
        tar -xf "$root/incoming/mmnorm-code.tar" -C "$repo"
    fi
    printf '%s\n' "$revision" > "$root/logs/source-commit.txt"

    export TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2
    nvcc --version
    nvcc --list-gpu-code | grep -w sm_120
    command -v g++
    if [[ ! -x "$python_bin" ]]; then
        "$shared_python" -m venv --system-site-packages "$root/.venv"
    fi

    "$python_bin" - <<'PY'
import torch
import torchvision

assert torch.cuda.device_count() == 1, "需要恰好一张可见 GPU"
assert torch.cuda.get_device_capability() == (12, 0)
x = torch.ones(8, device="cuda")
assert (x + 1).sum().item() == 16
print("Torch:", torch.__version__, "TorchVision:", torchvision.__version__,
      "CUDA:", torch.version.cuda, "GPU:", torch.cuda.get_device_name(0))
assert torch.version.cuda == "12.8", "请按流程文档安装 CUDA 12.8 版本"
PY

    "$python_bin" -m pip install 'numpy==1.26.4' 'scipy==1.13.1' \
        'scikit-image==0.24.0' 'trimesh==3.22.3' 'open3d==0.19.0' \
        connected-components-3d matplotlib pandas pillow requests tqdm ninja \
        'pycuda==2025.1.2'

    mkdir -p "$build"
    local cuda_src="$repo/src/data_processing/cuda"
    nvcc --cubin -arch=sm_120 --std=c++17 "$cuda_src/imaging_gpu.cu" -o "$cuda_src/imaging_gpu.o"
    nvcc --cubin -arch=sm_120 --std=c++17 "$cuda_src/surface_normal_est.cu" -o "$cuda_src/surface_normal_est.o"

    "$python_bin" - "$repo" "$build" <<'PY'
from pathlib import Path
import sys
from torch.utils.cpp_extension import load

source = Path(sys.argv[1]) / "src/data_processing"
load(
    name="ray_tracing",
    sources=[
        str(source / "cpp/ray_tracing.cpp"),
        str(source / "cuda/ray_tracing_kernel.cu"),
    ],
    build_directory=sys.argv[2],
    verbose=True,
)
PY

    "$python_bin" - "$cuda_src" <<'PY'
import sys
from pathlib import Path
import cc3d, open3d, skimage, trimesh
import torch
import ray_tracing
import pycuda.autoinit
import pycuda.driver as drv

folder = Path(sys.argv[1])
for file, symbol in [("imaging_gpu.o", "cuda_image"), ("surface_normal_est.o", "cuda_sn_est")]:
    module = drv.module_from_file(str(folder / file))
    module.get_function(symbol)
    print("CUDA module:", file, symbol)
assert hasattr(ray_tracing, "ray_matching")
print("ray_tracing:", ray_tracing.__file__)
PY
    "$python_bin" -m pip freeze > "$root/logs/python-packages.txt"
    touch "$root/build/ready"
    echo 'Environment ready'
}

unpack() {
    local archive="spoon-$mode.tar"
    check_archive "$archive"
    mkdir -p "$repo" "$root/reference/$mode"
    tar -xf "$root/incoming/$archive" -C "$repo" --exclude='*/processed/*'
    tar -xOf "$root/incoming/$archive" "$sample/$mode/processed/radars/77_ghz/optimization/$result" \
        > "$root/reference/$mode/$result"
    local raw="$repo/$sample/$mode/unprocessed/radars/77_ghz"
    local expected=115
    [[ "$mode" == los ]] || expected=116
    local bins=("$raw"/radar_data/*.bin)
    local robot=("$raw"/continuous*.pkl)
    local poses=("$raw"/antenna*.npz)
    [[ "${#bins[@]}" -eq "$expected" && -s "${bins[0]}" &&
       -s "${robot[0]}" && -s "${poses[0]}" &&
       -s "$repo/$sample/experiment_info.json" &&
       -s "$root/reference/$mode/$result" ]]
    printf '%s: %s ADC files, robot metadata and reference verified\n' "$mode" "$expected"
}

stage() {
    local label="$1" program="$2" source_ext="$3"
    [[ -x "$python_bin" && -f "$root/build/ready" ]]
    mkdir -p "$root/logs/$run_label"
    local logfile="$root/logs/$run_label/$label-$(date +%Y%m%d-%H%M%S).log"
    cd "$repo/src/data_processing"
    printf '\n[%s] %s / %s\n' "$(date -Is)" "$run_label" "$label"
    { time "$python_bin" -u "$program" --name spoon --id 031 \
        --is_los "$is_los" --ext "$source_ext" --overwrite_existing y; } 2>&1 | tee "$logfile"
}

compare() {
    [[ -s "$out/optimization/opt_output_full_data$1.npz" ]]
    "$python_bin" - "$out/optimization/opt_output_optimization_result$1.npz" \
        "$root/reference/$mode/$result" "$root/results/$run_label" <<'PY'
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

current, reference, output = map(Path, sys.argv[1:])
def read(path):
    with np.load(path, allow_pickle=False) as z:
        points, taus = z["points"], z["taus"]
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all() or not taus.size or not np.isfinite(taus).all()):
        raise ValueError(f"Invalid point cloud or taus: {path}")
    return points, taus

points, taus = read(current)
ref, ref_taus = read(reference)
to_ref = cKDTree(ref).query(points)[0]
to_run = cKDTree(points).query(ref)[0]
precision = float(np.mean(to_ref <= 0.015))
recall = float(np.mean(to_run <= 0.015))
stats = {
    "reproduced_points": len(points),
    "reference_points": len(ref),
    "reproduced_taus_m": taus.tolist(),
    "reference_taus_m": ref_taus.tolist(),
    "mean_run_to_ref_mm": float(1000 * to_ref.mean()),
    "mean_ref_to_run_mm": float(1000 * to_run.mean()),
    "fscore_vs_released_cloud_at_15mm": (
        2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ),
}
output.mkdir(parents=True, exist_ok=True)
for name, data in [("reproduced", points), ("official", ref)]:
    with (output / f"{name}.ply").open("w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(data)}\n")
        f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        np.savetxt(f, data, fmt="%.8g")
formatted = json.dumps(stats, indent=2)
(output / "comparison.json").write_text(formatted + "\n", encoding="utf-8")
print(formatted)
PY
}

run() {
    : "${CUDA_VISIBLE_DEVICES:?请指定这次运行使用的空闲 GPU}"
    [[ -s "$root/reference/$mode/$result" ]]
    exec 9>"$root/$mode.lock"
    flock -n 9 || { echo "该场景已有一个进程在运行"; return 1; }
    run_label="$mode"
    case "${1:-normals}" in
        normals) stage 01-normals mmwave_normal_estimation.py "" ;;
        sdf|opt) ;;
        *) echo '起始阶段应为 normals、sdf 或 opt'; return 2 ;;
    esac
    if [[ "${1:-normals}" != opt ]]; then
        [[ -s "$out/normals/normal_data.npz" ]]
        stage 02-rsdf sdf.py ""
    fi
    [[ -s "$out/sdf/sdf.npz" ]]
    stage 03-optimization isosurface_optimization.py ""
    compare ""
}

fallback() {
    : "${CUDA_VISIBLE_DEVICES:?请指定这次运行使用的空闲 GPU}"
    exec 9>"$root/$mode.lock"
    flock -n 9 || { echo "该场景已有一个进程在运行"; return 1; }
    local file="$root/incoming/spoon-$mode-official-sdf.npz"
    check_archive "spoon-$mode-official-sdf.npz"
    if [[ ! -s "$root/reference/$mode/$result" ]]; then
        local points="spoon-$mode-official-points.npz"
        check_archive "$points"
        mkdir -p "$root/reference/$mode"
        cp "$root/incoming/$points" "$root/reference/$mode/$result"
    fi
    mkdir -p "$out/sdf"
    ln -sfn "$file" "$out/sdf/sdf_official_sdf.npz"
    run_label="$mode-from-official-sdf"
    stage 03-optimization isosurface_optimization.py _official_sdf
    compare _official_sdf
}

case "${1:-}" in
    prepare)
        prepare 2>&1 | tee "$root/logs/prepare-$(date +%Y%m%d-%H%M%S).log"
        ;;
    unpack|run|fallback)
        mode="${2:-}"
        case "$mode" in
            los) is_los=y ;;
            nlos) is_los=n ;;
            *) echo '场景应为 los 或 nlos'; exit 2 ;;
        esac
        out="$repo/$sample/$mode/processed/radars/77_ghz"
        case "$1" in
            unpack) unpack ;;
            run) run "${3:-normals}" ;;
            fallback) fallback ;;
        esac
        ;;
    *)
        echo "Usage: bash $0 prepare | unpack {nlos|los} | run {nlos|los} [normals|sdf|opt] | fallback {nlos|los}"
        exit 2
        ;;
esac
