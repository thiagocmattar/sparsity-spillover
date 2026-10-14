python3 - <<'PY'
from pathlib import Path
import subprocess,json,datetime
c=Path('/workspace/run074-control')
v={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'preflight_logs':{p.name:p.read_text(errors='replace').splitlines()[-20:] for p in c.glob('preflight-*.log')},'processes':subprocess.run(['ps','-eo','pid,ppid,etimes,pcpu,pmem,stat,wchan:25,args'],capture_output=True,text=True).stdout.splitlines()}
v['processes']=[x for x in v['processes'] if 'run074' in x and 'python3 -' not in x]
v['disk']=subprocess.run(['df','-h','/workspace'],capture_output=True,text=True).stdout.strip()
print(json.dumps(v))
PY
