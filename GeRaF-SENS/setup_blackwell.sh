#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

base_python="${GERAF_BASE_PYTHON:-/opt/miniforge3/envs/torch-common/bin/python}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
export MAX_JOBS="${MAX_JOBS:-2}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export PATH="$CUDA_HOME/bin:$PATH"

if [[ ! -x "$base_python" || ! -x "$CUDA_HOME/bin/nvcc" ]]; then
    printf 'Check GERAF_BASE_PYTHON (%s) and CUDA_HOME (%s).\n' "$base_python" "$CUDA_HOME" >&2
    exit 1
fi

if [[ ! -x .venv-blackwell/bin/python ]]; then
    "$base_python" -m venv --system-site-packages .venv-blackwell
fi
source .venv-blackwell/bin/activate

python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("This PyTorch environment cannot access CUDA.")
capability = torch.cuda.get_device_capability()
if capability != (12, 0):
    raise SystemExit(f"Select the RTX 5090 before running this script. Found capability {capability}.")
assert torch.ones(1, device="cuda").add(1).item() == 2
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name()}")
PY
nvcc --version
python -m pip install --disable-pip-version-check --timeout 60 --retries 2 \
    'setuptools>=77' ninja einops matplotlib pillow scipy scikit-image trimesh tqdm
python setup.py build_ext --inplace
python tools/smoke_test_geraf.py --device cuda
