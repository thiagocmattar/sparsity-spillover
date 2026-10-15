"""Copy the three closed benchmark pipeline controls after successful queue completion."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import sys
RUN=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(RUN))
from run_config import write_json
spec=importlib.util.spec_from_file_location('run076_terminal_latency_transport',RUN/'10_remote.py')
remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
client,lease=remote.connect('latency');root='/workspace/run076-control/'
names=('pipeline.log','pipeline.exit','pipeline.pid');rows=[]
try:
    hashes={line.split()[1]:line.split()[0] for line in remote.execute(client,'sha256sum '+' '.join(shlex.quote(root+n) for n in names)).splitlines()}
    with client.open_sftp() as sftp:
        if sftp.open(root+'pipeline.exit').read().strip()!=b'0':raise ValueError('Terminal pipeline required')
        for name in names:
            raw=sftp.open(root+name).read();sha=hashlib.sha256(raw).hexdigest()
            if sha!=hashes[root+name]:raise ValueError('Control hash differs')
            target=RUN/'prelaunch/control-latency'/name;target.parent.mkdir(exist_ok=True)
            if target.exists() and target.read_bytes()!=raw:raise ValueError('Refuse different capture')
            target.write_bytes(raw);rows.append(dict(path=target.relative_to(RUN).as_posix(),bytes=len(raw),sha256=sha))
finally:client.close()
write_json(RUN/'prelaunch/latency-controls-transfer-001.json',dict(status='hash_verified',pod_id=lease['pod']['id'],files=rows))
print('Three closed latency controls SHA256 verified',flush=True)
