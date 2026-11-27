#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"
shared="$(dirname -- "$root")"
gpu="${1:-1}"
python_bin="${GERAF_SERVER_PYTHON:-$shared/GeRaF-5090/.venv-blackwell/bin/python}"
sha256sum --check --quiet inputs.sha256
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$(dirname -- "$python_bin"):$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=2
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
export PYTHONPATH="$root/src:$root/src/tools${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
if ! "$python_bin" -c 'import open3d' >/dev/null 2>&1; then
    version="$("$python_bin" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    export PYTHONPATH="$PYTHONPATH:$shared/mmnorm-spoon/.venv/lib/python$version/site-packages"
fi
cd "$root/src"
"$python_bin" setup.py build_ext --inplace
"$python_bin" tools/prepare_paper_alignment.py --case "$root/case" --out "$root/src/configs/paper_aligned"
"$python_bin" - "$root" <<'PY'
import json
from pathlib import Path
import sys
import time
import torch
from train import train

root = Path(sys.argv[1])
out = root / "alignment_benchmark"
if (out / "benchmark.json").exists():
    raise SystemExit("The benchmark is already complete. Inspect alignment_benchmark/benchmark.json.")
torch.cuda.reset_peak_memory_stats()
sys.argv = ["train.py", str(root / "src/configs/paper_aligned/geraf1_real_aligned.py"),
            "--work-dir", str(out), "--max-iters", "10", "--num-workers", "0"]
start = time.perf_counter()
train()
torch.cuda.synchronize()
report = dict(steps=10, gpu=torch.cuda.get_device_name(), elapsed_s_including_setup=time.perf_counter() - start,
              peak_allocated_gb=torch.cuda.max_memory_allocated() / 1024 ** 3,
              peak_reserved_gb=torch.cuda.max_memory_reserved() / 1024 ** 3,
              full_schedule_steps=50000, actual_training_steps=10)
(out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
PY
