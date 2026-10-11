"""Read a bounded public vendor wheel prefix on the latency Pod."""
import importlib.util
import json
from pathlib import Path
import sys
RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run070_vendor_remote',RUN/'10_remote.py')
remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
wheel=next(r for r in json.loads((RUN/'prelaunch/wheel-mirror-inventory-001.json').read_text())['wheels'] if r['name']=='nvidia-cublas-cu12')
payload='''
import json,time,urllib.request
url=URL
start=time.monotonic();request=urllib.request.Request(url,headers={'Range':'bytes=0-8388607'})
with urllib.request.urlopen(request,timeout=30) as response:
    count=0
    while count<8388608:
        chunk=response.read(min(1024**2,8388608-count))
        if not chunk:break
        count+=len(chunk)
seconds=time.monotonic()-start
print(json.dumps(dict(bytes=count,seconds=seconds,MiB_per_second=count/1024**2/seconds)))
'''.replace('URL',repr(wheel['mirror_url']))
client,_=remote.connect('latency')
try:data=json.loads(remote.execute(client,"python3 - <<'PY'\n"+payload+"\nPY",timeout=60))
finally:client.close()
(RUN/'prelaunch/vendor-download-probe-001.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8');print(json.dumps(data))
