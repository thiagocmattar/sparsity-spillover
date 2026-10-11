"""Measure a small raw-SSH upload to the owned latency workspace."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import socket
import sys
import time

RUN=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run071_probe_remote',RUN/'10_remote.py')
remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
client,lease=remote.connect('latency')
try:
    remote.execute(client,'mkdir -p /workspace/run071-control')
    payload=(RUN/'inference/bundles/references-002.tar').read_bytes()[:16*1024**2]
    connection=client.get_transport()
    connection.sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,8*1024**2)
    channel=connection.open_session(window_size=64*1024**2,max_packet_size=1024**2)
    channel.settimeout(90)
    code="import sys,hashlib; from pathlib import Path; p=Path('/workspace/run071-control/upload-probe-003.bin'); f=p.open('wb'); remaining=16*1024**2\nwhile remaining:\n b=sys.stdin.buffer.read(min(1024**2,remaining))\n if not b: raise RuntimeError('Incomplete upload')\n f.write(b); remaining-=len(b)\nf.close()\nwith p.open('rb') as f: print(hashlib.file_digest(f,'sha256').hexdigest())"
    started=time.monotonic()
    channel.exec_command('python3 -c '+shlex.quote(code))
    channel.sendall(payload);channel.shutdown_write()
    output=channel.makefile('rb').read().decode().strip()
    error=channel.makefile_stderr('rb').read().decode()
    if channel.recv_exit_status()!=0:raise RuntimeError(error)
    if output!=hashlib.sha256(payload).hexdigest():raise ValueError('Probe hash differs')
    elapsed=time.monotonic()-started
    result=dict(pod=lease['pod']['id'],bytes=len(payload),seconds=elapsed,MiB_per_second=16/elapsed,sha256=output,status='hash_verified')
    (Path(__file__).with_name('result.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
finally:
    client.close()
