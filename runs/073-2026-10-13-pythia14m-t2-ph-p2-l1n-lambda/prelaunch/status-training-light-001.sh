set -e
python3 - <<'PY'
import json,time
from pathlib import Path
from statistics import median
root=Path('/workspace/sparsity-spillover/runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda')
control=Path('/workspace/run073-control')
snapshot={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'attempts':[]}
if (control/'pipeline.exit').exists():snapshot['pipeline_exit']=(control/'pipeline.exit').read_text().strip()
for path in sorted((root/'artifacts/attempts').glob('*/manifest.json')):
    manifest=json.loads(path.read_text())
    condition=manifest['condition']
    row={'attempt':path.parent.name,'recipe':condition['pressure_recipe'],'lambda':condition['pressure_weight'],'status':manifest['status']}
    events=path.parent/'events.jsonl'
    updates=[]
    if events.exists():
        for line in events.read_text().splitlines():
            try:event=json.loads(line)
            except json.JSONDecodeError:continue
            if event.get('event')=='train':updates.append(event)
    if updates:
        last=updates[-1]
        row.update(step=last['step'],loss=last['task_loss'],tokens_per_second=last['tokens_per_second'],
            training_remaining_seconds=(712-last['step'])*median(r['step_wall_seconds'] for r in updates[-30:]),
            stale_seconds=time.time()-events.stat().st_mtime,
            skipped=any(r.get('optimizer_step_skipped') or r.get('gradient_overflow') for r in updates))
    snapshot['attempts'].append(row)
print(json.dumps(snapshot))
PY
