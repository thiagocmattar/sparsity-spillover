set -euo pipefail
run=/workspace/sparsity-spillover/runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/inference
control=/workspace/run071-control
export PATH=/tmp/run071-latency-venv/bin:/usr/local/cuda/bin:$PATH
export RUN071_ARCHIVE=/tmp/run071-frozen-sources TORCH_EXTENSIONS_DIR=/tmp/run071-extensions CUDA_HOME=/usr/local/cuda
test "$(cat "$control/pipeline.exit")" = 1
test -f "$run/runtime/precompile-ready"
for token in 1p5 2 5; do
  test -f "$run/runtime/job-ready-$token"
  /tmp/run071-latency-venv/bin/python "$run/01_prepare.py" verify --job "provenance/jobs/lambda-$token.json"
done
command -v ninja
ninja --version
mkdir "$run/runtime/infra-attempt-001"
mkdir -p "$run/artifacts/infra-attempts/001"
mv "$control/pipeline.log" "$control/pipeline.exit" "$control/pipeline.pid" "$run/runtime/infra-attempt-001/"
mv "$run/runtime/smoke-2-001.log" "$run/runtime/infra-attempt-001/"
mv "$run/artifacts/attempts/smoke-2-001" "$run/artifacts/infra-attempts/001/"
cp "$run/runtime/queue-status.json" "$run/runtime/infra-attempt-001/"
deadline=$(/tmp/run071-latency-venv/bin/python -c 'import json;print(json.load(open("/workspace/run071-control/guard-settings.json"))["deadline_epoch"])')
nohup setsid bash -c '/tmp/run071-latency-venv/bin/python -u "$1/03_execute.py" --deadline-epoch "$2"; code=$?; printf "%s\n" "$code" > "$3/pipeline.exit"' run071-retry "$run" "$deadline" "$control" > "$control/pipeline.log" 2>&1 < /dev/null &
echo $! > "$control/pipeline.pid"
date -u
printf 'ALL_THREE_JOBS_VERIFIED_AND_RETRY_STARTED\n'
