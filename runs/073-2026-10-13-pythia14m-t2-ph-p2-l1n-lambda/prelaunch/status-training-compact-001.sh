set -e
date -u +%Y-%m-%dT%H:%M:%SZ
control=/workspace/run073-control
if test -f "$control/pipeline.exit"; then cat "$control/pipeline.exit"; fi
tail -n 2 "$control/pipeline.log"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
/workspace/run073-venv/bin/python - <<'PY'
import json
from pathlib import Path
for path in sorted(Path('/workspace/run073-control').glob('preflight-*.log')):
    lines=path.read_text().splitlines()
    if not lines:
        print(json.dumps({'worker':path.stem.removeprefix('preflight-'),'status':'loading'}));continue
    try:
        row=json.loads(lines[-1])
    except json.JSONDecodeError:
        print(json.dumps({'worker':path.stem.removeprefix('preflight-'),'last_log':lines[-1]}));continue
    keys=('worker','status','phase','step','loss','seconds','median_boundary_seconds','peak_reserved_bytes')
    compact={key:row[key] for key in keys if key in row}
    if 'validation' in row:compact['validation_loss']=row['validation']['loss']
    print(json.dumps(compact))
PY
run=/workspace/sparsity-spillover/runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda
if test -d "$run/artifacts/attempts"; then /workspace/run073-venv/bin/python "$run/04_monitor.py"; fi
