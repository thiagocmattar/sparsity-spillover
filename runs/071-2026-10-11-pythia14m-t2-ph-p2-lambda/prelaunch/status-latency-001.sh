set -e
run=/workspace/sparsity-spillover/runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/inference
control=/workspace/run071-control
date -u
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
if test -f "$control/pipeline.log"; then tail -n 4 "$control/pipeline.log"; fi
if test -f "$control/pipeline.exit"; then printf 'PIPELINE_EXIT '; cat "$control/pipeline.exit"; fi
if test -f "$run/runtime/precompile-status.json"; then cat "$run/runtime/precompile-status.json"; fi
if test -f "$run/runtime/queue-status.json"; then cat "$run/runtime/queue-status.json"; fi
for path in "$run"/runtime/smoke-*.log "$run"/runtime/lambda-*.log; do
  test ! -f "$path" || { basename "$path"; tail -n 2 "$path"; }
done
