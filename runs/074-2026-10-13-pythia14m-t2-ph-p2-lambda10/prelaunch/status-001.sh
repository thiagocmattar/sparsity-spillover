python3 - <<'PY'
from pathlib import Path
import json,subprocess,datetime
control=Path('/workspace/run074-control')
run=Path('/workspace/sparsity-spillover/runs/074-2026-10-13-pythia14m-t2-ph-p2-lambda10')
v={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'flags':{x:(control/x).exists() for x in ['environment-ready','cache-ready','preflight-passed','completed']},'pipeline_exit':(control/'pipeline.exit').read_text().strip() if (control/'pipeline.exit').exists() else None}
v['log_tail']=(control/'pipeline.log').read_text(errors='replace').splitlines()[-3:] if (control/'pipeline.log').exists() else []
v['gpu']=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout.strip().splitlines()
v['preflights']=[{'worker':a.get('worker'),'status':a.get('status'),'step_seconds':a.get('median_boundary_seconds')} for p in (run/'prelaunch').glob('remote-preflight-*.json') for a in [json.loads(p.read_text())]]
from statistics import median
import time
v['training']=[]
for p in sorted((run/'artifacts/attempts').glob('*/manifest.json')):
    m=json.loads(p.read_text());updates=[]
    events=p.parent/'events.jsonl'
    if events.exists():
        for line in events.read_text().splitlines():
            try:a=json.loads(line)
            except json.JSONDecodeError:continue
            if a.get('event')=='train':updates.append(a)
    row={'attempt':p.parent.name,'condition':m.get('condition',{}).get('id'),'status':m['status']}
    if updates:
        last=updates[-1];step_seconds=median(a['step_wall_seconds'] for a in updates[-30:])
        row.update(step=last['step'],task_loss=last['task_loss'],weighted_pressure_loss=last['weighted_pressure_loss'],tokens_per_second=last['tokens_per_second'],median_step_seconds=step_seconds,training_remaining_seconds=(712-last['step'])*step_seconds,seconds_since_event_write=time.time()-events.stat().st_mtime,ol1_cap_active=last.get('ol1_cap_active'),skipped=last['optimizer_step_skipped'])
    v['training'].append(row)
print(json.dumps(v))
PY
