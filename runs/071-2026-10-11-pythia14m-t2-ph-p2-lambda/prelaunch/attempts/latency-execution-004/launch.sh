set -euo pipefail
run=/workspace/sparsity-spillover/runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/inference
control=/workspace/run071-control
test "$(cat "$control/pipeline.exit")" = 1
mkdir "$run/runtime/infra-attempt-003"
mv "$control/pipeline.log" "$control/pipeline.exit" "$control/pipeline.pid" "$run/runtime/infra-attempt-003/"
export PATH=/tmp/run071-latency-venv/bin:/usr/local/cuda/bin:$PATH
export RUN071_ARCHIVE=/tmp/run071-frozen-sources TORCH_EXTENSIONS_DIR=/tmp/run071-extensions CUDA_HOME=/usr/local/cuda
command -v ninja
nohup setsid bash -c '/tmp/run071-latency-venv/bin/python -u "$1/runtime/collection-004.py" "$1" --deadline-epoch 1791742108.588; code=$?; printf "%s\n" "$code" > "$2/pipeline.exit"' run071-collection "$run" "$control" > "$control/pipeline.log" 2>&1 < /dev/null &
echo $! > "$control/pipeline.pid"
date -u
printf 'FROZEN_FULL_COLLECTION_STARTED_NO_BOUND_CHANGE\n'
