#!/usr/bin/env bash
# Fixed two-GPU waves; one independent condition per GPU, no distributed gradients.
set -euo pipefail
role="${1:?training-a required}"
repo=/workspace/sparsity-spillover
run="$repo/runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda"
py=/workspace/run073-venv/bin/python
cd "$repo"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
mkdir -p "$run/prelaunch" /workspace/run073-control
mapfile -t workers < <("$py" -c "import sys;sys.path.insert(0,'$run');from run_config import load_config;print('\n'.join(load_config()['runpod']['pod_workers']['$role']))")
[[ ${#workers[@]} -gt 0 ]]
gpu_count="$($py -c "import sys;sys.path.insert(0,'$run');from run_config import load_config;print(load_config()['runpod']['gpu_count'])")"
phase() {
    local script="$1" label="$2" failed=0
    local -a pids=()
    for i in "${!workers[@]}"; do
        CUDA_VISIBLE_DEVICES="$((i % gpu_count))" "$py" "$run/$script" --worker "${workers[$i]}" > "/workspace/run073-control/$label-${workers[$i]}.log" 2>&1 &
        pids+=("$!")
        printf '%s %s %s\n' "$label" "${workers[$i]}" "$!" >> /workspace/run073-control/processes.txt
        if [[ ${#pids[@]} -eq "$gpu_count" ]]; then
            for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
            [[ "$failed" == 0 ]]
            pids=()
        fi
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    [[ "$failed" == 0 ]]
}
phase 05_remote_preflight.py preflight
"$py" "$run/01_validate_preflights.py" --role "$role"
touch /workspace/run073-control/preflight-passed
phase 02_train.py training
touch /workspace/run073-control/completed
