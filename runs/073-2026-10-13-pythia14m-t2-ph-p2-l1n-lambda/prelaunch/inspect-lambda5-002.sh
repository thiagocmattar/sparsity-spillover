set -e
python3 - <<'PY'
import json,os,time
from pathlib import Path
run=Path('/workspace/sparsity-spillover/runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda')
result={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'attempts':[],
        'venv_python_exists':Path('/workspace/run073-venv/bin/python').exists(),
        'venv_python_target':os.path.realpath('/workspace/run073-venv/bin/python')}
for name in ('004-20261013-175631-cf74cbd1','008-20261013-175631-eafc76db'):
    root=run/'artifacts/attempts'/name
    rows=[json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
    updates=[r for r in rows if r.get('event')=='train']
    checkpoints=[]
    for p in sorted((root/'checkpoints').glob('step_*')):
        meta=p/'checkpoint_metadata.json'
        checkpoints.append({'name':p.name,'metadata':json.loads(meta.read_text()) if meta.exists() else None,
                            'files':[{'name':f.name,'bytes':f.stat().st_size} for f in p.iterdir() if f.is_file()]})
    result['attempts'].append({'name':name,'manifest':json.loads((root/'manifest.json').read_text()),
        'update_count':len(updates),'last_update':updates[-1] if updates else None,
        'last_event_types':[{'event':r.get('event'),'step':r.get('step')} for r in rows[-4:]],
        'checkpoints':checkpoints,'metrics_present':(root/'metrics.json').exists()})
print(json.dumps(result))
PY
