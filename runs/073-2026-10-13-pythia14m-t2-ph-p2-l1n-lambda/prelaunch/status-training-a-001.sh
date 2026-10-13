set -e
date -u +%Y-%m-%dT%H:%M:%SZ
control=/workspace/run073-control
if test -f "$control/pipeline.exit"; then cat "$control/pipeline.exit"; fi
tail -n 12 "$control/pipeline.log"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
df -h /workspace
for log in "$control"/preflight-*.log; do
    if test -f "$log"; then printf '%s\n' "$log"; tail -n 1 "$log"; fi
done
run=/workspace/sparsity-spillover/runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda
if test -d "$run/artifacts/attempts"; then /workspace/run073-venv/bin/python "$run/04_monitor.py"; fi
