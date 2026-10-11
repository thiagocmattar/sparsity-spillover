"""Read scoped startup process trees and logs for infrastructure diagnosis."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys

RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run070_inspect_remote',RUN/'10_remote.py')
remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
parser=argparse.ArgumentParser();parser.add_argument('--role',choices=('training-a','training-b','latency'),required=True);args=parser.parse_args()
payload='''
import json,time
from pathlib import Path
control=Path('/workspace/run070-control')
seen=set();processes=[]
def visit(pid):
    if pid in seen:return
    seen.add(pid);proc=Path('/proc')/str(pid)
    try:
        cmd=(proc/'cmdline').read_bytes().replace(bytes([0]),b' ').decode(errors='replace')
        processes.append(dict(pid=pid,command=cmd,status=(proc/'status').read_text().splitlines()[2]))
        for child in (proc/f'task/{pid}/children').read_text().split():visit(int(child))
    except FileNotFoundError:pass
for name in ('pipeline.pid','prefetch.pid'):
    if (control/name).exists():visit(int((control/name).read_text()))
logs={p.name:dict(age_seconds=time.time()-p.stat().st_mtime,tail=p.read_text(errors='replace')[-2000:]) for p in control.glob('*.log')}
cache=Path('/tmp/run070-uv-cache')
print(json.dumps(dict(processes=processes,files=[p.name for p in control.iterdir()],logs=logs,uv_cache_bytes=sum(p.stat().st_size for p in cache.rglob('*') if p.is_file()) if cache.exists() else None)))
'''
client,_=remote.connect(args.role)
try:data=json.loads(remote.execute(client,"python3 - <<'PY'\n"+payload+"\nPY",timeout=45))
finally:client.close()
data.update(role=args.role,utc=datetime.now(timezone.utc).isoformat())
(RUN/'prelaunch/monitoring'/f"startup-{args.role}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json").write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
print(json.dumps(data))
