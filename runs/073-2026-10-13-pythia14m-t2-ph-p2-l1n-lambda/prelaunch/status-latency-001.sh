set -e
python3 - <<'PY'
import json,time
from pathlib import Path
root=Path('/workspace/sparsity-spillover/runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda/inference')
control=Path('/workspace/run073-control')
read=lambda p: p.read_text() if p.exists() else None
q=root/'runtime/queue-status.json'
value={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
       'setup_complete':(root/'runtime/setup-complete').exists(),
       'precompile_ready':(root/'runtime/precompile-ready').exists(),
       'pipeline_exit':read(control/'pipeline.exit'),
       'queue':json.loads(q.read_text()) if q.exists() else None,
       'pipeline_tail':(read(control/'pipeline.log') or '')[-2200:],
       'precompile_tail':(read(root/'runtime/precompile.log') or '')[-1000:]}
print(json.dumps(value))
PY
