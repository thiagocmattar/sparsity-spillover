python3 - <<'PY'
from pathlib import Path
import json,subprocess,datetime
run=Path('/workspace/sparsity-spillover/runs/074-2026-10-13-pythia14m-t2-ph-p2-lambda10/inference')
control=Path('/workspace/run074-control')
v={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
   'flags':{n:(run/'runtime'/n).exists() for n in ['setup-complete','precompile-ready','job-ready-5','job-ready-10']},
   'venv_ready':Path('/tmp/run074-latency-venv/bin/python').exists(),
   'pipeline_exit':(control/'pipeline.exit').read_text().strip() if (control/'pipeline.exit').exists() else None,
   'pipeline_tail':(control/'pipeline.log').read_text(errors='replace').splitlines()[-8:] if (control/'pipeline.log').exists() else [],
   'gpu':subprocess.run(['nvidia-smi','--query-gpu=name,uuid,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout.strip().splitlines()}
queue=run/'runtime/queue-status.json'
v['queue']=json.loads(queue.read_text()) if queue.exists() else None
v['completed_results']=[]
for p in sorted((run/'artifacts/attempts').glob('*/result.json')):
    a=json.loads(p.read_text());v['completed_results'].append({'attempt':p.parent.name,'qualified':a['qualified'],'loss':a['loss'],'seconds':a['elapsed_seconds']})
print(json.dumps(v))
PY
