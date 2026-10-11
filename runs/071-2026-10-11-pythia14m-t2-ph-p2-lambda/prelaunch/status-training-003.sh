set -e
control=/workspace/run071-control
run=/workspace/sparsity-spillover/runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda
date -u
du -sh /workspace
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
if test -f "$control/pipeline.exit"; then printf 'PIPELINE_EXIT '; cat "$control/pipeline.exit"; fi
/workspace/run071-venv/bin/python "$run/04_monitor.py" | /workspace/run071-venv/bin/python -c '
import json,sys
from pathlib import Path
root=Path("/workspace/sparsity-spillover/runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/artifacts/attempts")
rows=[]
for r in json.load(sys.stdin):
    path=root/r["attempt"]
    row={k:r[k] for k in ("status","step","task_loss","throughput","training_remaining_seconds","seconds_since_event_write") if k in r}
    row["condition"]=json.loads((path/"manifest.json").read_text())["condition"]["id"]
    events=[]
    for line in (path/"events.jsonl").read_text().splitlines():
        try:e=json.loads(line)
        except json.JSONDecodeError:continue
        if e.get("event")=="train":events.append(e)
    row["skipped_updates"]=sum(bool(e.get("optimizer_step_skipped")) for e in events)
    row["overflows"]=sum(bool(e.get("gradient_overflow")) for e in events)
    rows.append(row)
print(json.dumps(rows))'
