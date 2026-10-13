set -e
python3 - <<'PY'
import json,time
from pathlib import Path
run=Path('/workspace/sparsity-spillover/runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda')
control=Path('/workspace/run073-recovery-control-002')
result={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'attempts':[],'controls':{}}
for recipe in ('ph','p2'):
    exitfile=control/f'{recipe}.exit'
    log=control/f'{recipe}.log'
    result['controls'][recipe]={'exit':exitfile.read_text().strip() if exitfile.exists() else None,
        'log_tail':log.read_text()[-2400:] if log.exists() else None}
for p in sorted((run/'artifacts/attempts').glob('1*/manifest.json')):
    m=json.loads(p.read_text());events=p.parent/'events.jsonl'
    rows=[json.loads(line) for line in events.read_text().splitlines()] if events.exists() else []
    updates=[r for r in rows if r.get('event')=='train']
    result['attempts'].append({'name':p.parent.name,'status':m['status'],
        'recipe':m['condition']['pressure_recipe'],'step':updates[-1]['step'] if updates else None,
        'loss':updates[-1]['task_loss'] if updates else None,
        'tokens_per_second':updates[-1]['tokens_per_second'] if updates else None,
        'last_event':rows[-1].get('event') if rows else None})
print(json.dumps(result))
PY
