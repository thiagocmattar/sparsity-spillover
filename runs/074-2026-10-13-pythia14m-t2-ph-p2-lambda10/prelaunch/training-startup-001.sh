python3 - <<'PY'
from pathlib import Path
import json,datetime
c=Path('/workspace/run074-control')
v={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'workers':[]}
for line in (c/'processes.txt').read_text().splitlines():
    phase,worker,pid=line.split()
    if phase!='training':continue
    proc=Path('/proc')/pid
    row={'worker':worker,'pid':int(pid),'alive':proc.exists(),
         'log_tail':(c/f'training-{worker}.log').read_text(errors='replace').splitlines()[-10:]}
    if proc.exists():
        row.update(wchan=(proc/'wchan').read_text(),io=(proc/'io').read_text(),
                   command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'))
    v['workers'].append(row)
print(json.dumps(v))
PY
