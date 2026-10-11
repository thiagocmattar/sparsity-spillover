"""Time a verified immutable prefix to refine this run's retrieval estimate."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run070_probe_download_remote',RUN/'10_remote.py')
remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
parser=argparse.ArgumentParser();parser.add_argument('--role',choices=('training-a','training-b'),required=True);args=parser.parse_args()
size=16*1024**2
with (RUN/'prelaunch/source-002.bundle').open('rb') as source:expected=hashlib.sha256(source.read(size)).hexdigest()
client,lease=remote.connect(args.role)
try:
    channel=client.get_transport().open_session(window_size=64*1024**2,max_packet_size=1024**2)
    channel.settimeout(60);start=time.monotonic();channel.exec_command(f'head -c {size} /workspace/run070-source.bundle')
    digest=hashlib.sha256();count=0
    while chunk:=channel.recv(1024**2):digest.update(chunk);count+=len(chunk)
    if channel.recv_exit_status()!=0:raise RuntimeError('Prefix stream failed')
    seconds=time.monotonic()-start;channel.close()
    if count!=size or digest.hexdigest()!=expected:raise ValueError('Prefix identity differs')
    row=dict(status='hash_verified',role=args.role,pod_id=lease['pod']['id'],bytes=count,sha256=expected,seconds=seconds,MiB_per_second=16/seconds)
    (RUN/f'prelaunch/download-probe-{args.role}-001.json').write_text(json.dumps(row,indent=2)+'\n',encoding='utf-8');print(json.dumps(row),flush=True)
finally:client.close()
