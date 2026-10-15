python3 - <<'PY'
from pathlib import Path
import json,datetime,subprocess
run=Path('/workspace/sparsity-spillover/runs/075-2026-10-14-pythia14m-t2-ph-p2-lambda20/inference')
control=Path('/workspace/run075-control')
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'venv_python':Path('/tmp/run075-latency-venv/bin/python').exists(),'flags':{p:(run/'runtime'/p).exists() for p in ('setup-complete','precompile-ready','job-ready-10','job-ready-20')}}
q=run/'runtime/queue-status.json'
out['queue']=json.loads(q.read_text()) if q.exists() else None
out['pipeline_exit']=(control/'pipeline.exit').read_text().strip() if (control/'pipeline.exit').exists() else None
out['log_tail']=(control/'pipeline.log').read_text(errors='replace').splitlines()[-3:] if (control/'pipeline.log').exists() else []
out['precompile_tail']=(run/'runtime/precompile.log').read_text(errors='replace').splitlines()[-2:] if (run/'runtime/precompile.log').exists() else []
out['gpu']=subprocess.run(['nvidia-smi','--query-gpu=name,uuid,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout.strip().splitlines()
print(json.dumps(out))
PY
