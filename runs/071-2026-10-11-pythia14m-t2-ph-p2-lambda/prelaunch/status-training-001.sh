set -e
control=/workspace/run071-control
run=/workspace/sparsity-spillover/runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda
date -u
df -BG /workspace
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
find "$control" -maxdepth 1 -type f -printf '%f\n'
tail -n 12 "$control/pipeline.log"
if test -f "$control/pipeline.exit"; then cat "$control/pipeline.exit"; fi
if test -f "$control/cache-ready"; then
  /workspace/run071-venv/bin/python "$run/04_monitor.py"
  for path in "$control"/preflight-*.log; do test ! -f "$path" || tail -n 1 "$path"; done
fi
