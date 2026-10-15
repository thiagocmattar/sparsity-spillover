python3 - <<'PY'
from pathlib import Path
import json,sys
run=Path('/workspace/sparsity-spillover/runs/076-2026-10-15-pythia14m-t2-ph-p2-lambda50/inference')
sys.path.insert(0,str(run))
from evidence import audit_quality
out=[]
for p in sorted((run/'artifacts/attempts').glob('lambda-*/result.json')):
    value=json.loads(p.read_text());modes,failures=audit_quality(value)
    out.append({'attempt':p.parent.name,'qualified':value['qualified'],'modes':modes,'failures':failures})
print(json.dumps(out))
PY
