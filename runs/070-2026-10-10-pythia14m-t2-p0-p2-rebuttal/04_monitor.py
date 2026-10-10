"""Read-only status snapshot for bounded monitoring."""
import json
from statistics import median
from time import time
from run_config import RUN_DIR,load_config

if __name__=='__main__':
    rows=[];config=load_config()
    for path in sorted((RUN_DIR/'artifacts/attempts').glob('*/manifest.json')):
        manifest=json.loads(path.read_text())
        events=path.parent/'events.jsonl'
        latest=None;updates=[]
        if events.exists():
            for line in events.read_text().splitlines():
                try:
                    row=json.loads(line)
                except json.JSONDecodeError:
                    continue  # An active writer may have a partial last line.
                if row.get('event')=='train':latest=row;updates.append(row)
        info={'attempt':path.parent.name,'status':manifest['status']}
        if latest:
            remaining=config['training']['max_steps']-int(latest['step'])
            info.update(step=latest['step'],task_loss=latest['task_loss'],
                input_tokens_seen=latest['input_tokens_seen'],
                throughput=latest['tokens_per_second'],
                training_remaining_seconds=remaining*median(r['step_wall_seconds'] for r in updates[-30:]),
                seconds_since_event_write=time()-events.stat().st_mtime,
                elapsed_seconds=latest['elapsed_seconds'])
        rows.append(info)
    print(json.dumps(rows,indent=2))
