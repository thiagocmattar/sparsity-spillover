python3 - <<'PY'
from pathlib import Path
import json
run=Path('/workspace/sparsity-spillover/runs/074-2026-10-13-pythia14m-t2-ph-p2-lambda10')
v={'files':[{'name':p.name,'bytes':p.stat().st_size} for p in sorted((run/'transfer').glob('*'))], 'processes':[]}
for p in Path('/proc').glob('[0-9]*'):
    try:
        args=(p/'cmdline').read_bytes().split(b'\0')
        if len(args)<2 or not args[1].endswith(b'15_transfer.py'):continue
        if b'074-2026-10-13' not in args[1]:continue
        v['processes'].append({'pid':int(p.name),'args':[s.decode(errors='replace') for s in args if s],
                               'io':(p/'io').read_text(),'wchan':(p/'wchan').read_text()})
    except (FileNotFoundError,PermissionError,ProcessLookupError):pass
print(json.dumps(v))
PY
