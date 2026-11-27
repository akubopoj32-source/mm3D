#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec 9>runner.lock
flock -n 9 || exit 0

base="$HOME/PersonalData/GeRaF-5090-rf-experiments"
python="$base/.venv-blackwell/bin/python"
input="$base/work_dirs/occluding_shell"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
exec >>runner.log 2>&1

state() {
    printf '{"state":"%s"}\n' "$1" > server_state.tmp
    mv -- server_state.tmp server_state.json
}
trap 'rc=$?; if (( rc != 0 )); then state failed; fi' EXIT
state preparing
test -x "$python"
test -f "$input/experiment_report.json"
for op in RFSignalTracer RFMatchedFilter; do
    cp -- "$base/geraf/ops/$op"/_C*.so "geraf/ops/$op/"
done

if [[ ! -f results.tar.gz ]]; then
    while true; do
        applications="$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader)"
        if [[ -z "$applications" ]]; then
            break
        fi
        state waiting_for_gpu_1
        sleep 30
    done
    export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"
    "$python" -c 'import torch; assert torch.cuda.get_device_capability() == (12,0); print(torch.cuda.get_device_name())'
    state running
    "$python" -u tools/inner_batch_experiments.py --run "$input" --out results
    state packing
    tar -czf results.tar.gz.part results runner.log
    mv -- results.tar.gz.part results.tar.gz
fi
state archived
