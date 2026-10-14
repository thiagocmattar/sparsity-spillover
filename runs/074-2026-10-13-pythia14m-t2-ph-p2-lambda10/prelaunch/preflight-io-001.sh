python3 - <<'PY'
from pathlib import Path
import json,datetime,subprocess
v={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'processes':[]}
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():continue
    try:
        cmd=(proc/'cmdline').read_bytes().replace(bytes([0]),b' ').decode()
        if '05_remote_preflight.py --worker' not in cmd:continue
        fds=[]
        for f in (proc/'fd').iterdir():
            try:t=str(f.resolve())
            except OSError:continue
            if 'tokens' in t or '.so' in t or 'metadata' in t:fds.append(t)
        v['processes'].append({'pid':proc.name,'command':cmd,'open_files':fds,'io':(proc/'io').read_text()})
    except (OSError,UnicodeDecodeError):pass
print(json.dumps(v))
PY
