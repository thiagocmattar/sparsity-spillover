"""Retrieve only the four closed production preflight captures, checking remote SHA256."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

RUN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RUN))
from run_config import load_config, write_json
spec = importlib.util.spec_from_file_location('run076_closed_preflight_transport', RUN/'10_remote.py')
remote = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote)
paths = [f'prelaunch/remote-preflight-{w}.json' for w in load_config()['runpod']['pod_workers']['training-a']]
client, lease = remote.connect('training-a')
root = remote.REMOTE+'/runs/'+RUN.name+'/'
try:
    hashes = dict((line.split()[1], line.split()[0]) for line in remote.execute(
        client, 'sha256sum '+' '.join(shlex.quote(root+p) for p in paths)).splitlines())
    rows = []
    with client.open_sftp() as sftp:
        for relative in paths:
            raw = sftp.open(root+relative).read()
            sha = hashlib.sha256(raw).hexdigest()
            if sha != hashes[root+relative] or json.loads(raw)['status'] != 'passed':
                raise ValueError('Closed preflight identity/status differs')
            target = RUN/relative
            if target.exists() and target.read_bytes() != raw:
                raise ValueError('Refuse different local capture')
            target.write_bytes(raw)
            rows.append(dict(path=relative, bytes=len(raw), sha256=sha))
finally:
    client.close()
write_json(RUN/'prelaunch/preflight-transfer-001.json', dict(status='hash_verified', pod_id=lease['pod']['id'], files=rows))
env = dict(os.environ, RUN076_DEADLINE_EPOCH=str(lease['deadline_epoch']))
subprocess.run([sys.executable, str(RUN/'01_validate_preflights.py'), '--role', 'training-a'], cwd=RUN.parents[1], env=env, check=True)
print('Four closed CUDA preflights copied, SHA256 verified and locally validated', flush=True)
