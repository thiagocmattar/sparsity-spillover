set -euo pipefail
run=/workspace/sparsity-spillover/runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/inference
control=/workspace/run071-control
test ! -f "$control/pipeline.pid"
test -f "$run/runtime/infra-attempt-001/pipeline.exit"
export PATH=/tmp/run071-latency-venv/bin:/usr/local/cuda/bin:$PATH
export RUN071_ARCHIVE=/tmp/run071-frozen-sources TORCH_EXTENSIONS_DIR=/tmp/run071-extensions CUDA_HOME=/usr/local/cuda
command -v ninja
ls "$control"
nohup setsid bash -c '/tmp/run071-latency-venv/bin/python -u "$1/03_execute.py" --deadline-epoch "$2"; code=$?; printf "%s\n" "$code" > "$3/pipeline.exit"' run071-retry "$run" 1791742108.588 "$control" > "$control/pipeline.log" 2>&1 < /dev/null &
echo $! > "$control/pipeline.pid"
date -u
printf 'RETRY_STARTED_WITH_APPROVED_DEADLINE\n'
