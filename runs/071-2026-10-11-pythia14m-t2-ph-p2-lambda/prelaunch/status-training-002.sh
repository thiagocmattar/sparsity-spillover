set -e
control=/workspace/run071-control
run=/workspace/sparsity-spillover/runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda
date -u
du -sh /workspace
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
tail -n 2 "$control/pipeline.log"
if test -f "$control/pipeline.exit"; then printf 'PIPELINE_EXIT '; cat "$control/pipeline.exit"; fi
if test -f "$control/cache-ready"; then
  /workspace/run071-venv/bin/python "$run/04_monitor.py" | /workspace/run071-venv/bin/python -c 'import json,sys; rows=json.load(sys.stdin); print(json.dumps([{k:r[k] for k in ("attempt","status","step","task_loss","throughput","training_remaining_seconds","seconds_since_event_write") if k in r} for r in rows]))'
  /workspace/run071-venv/bin/python - <<'PY'
import json
from pathlib import Path
run=Path('/workspace/sparsity-spillover/runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda')
rows=[]
for path in sorted((run/'prelaunch').glob('remote-preflight-*.json')):
    r=json.loads(path.read_text())
    row={k:r[k] for k in ('worker','status','median_boundary_seconds','predicted_training_seconds','peak_reserved_bytes') if k in r}
    log=Path('/workspace/run071-control')/f'preflight-{r["worker"]}.log'
    if r['status']=='running' and log.exists():row['latest_line']=log.read_text().splitlines()[-1:]
    rows.append(row)
print(json.dumps({'preflights':rows}))
PY
fi
