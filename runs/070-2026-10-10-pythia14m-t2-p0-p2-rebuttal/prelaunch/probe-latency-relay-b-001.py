"""Measure a small scoped SSH relay transfer; remove the probe after hashing."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import paramiko

RUN=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run070_probe_remote',RUN/'10_remote.py')
remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
relay,_=remote.connect('training-b')
lease=json.loads((RUN/'prelaunch/lease-latency-001.json').read_text())
info=json.loads(subprocess.check_output([str(remote.CLI),'ssh','info',lease['pod']['id']],text=True))
if info['id']!=lease['pod']['id'] or info['name']!=lease['pod']['name']:raise ValueError('Unscoped target')
sock=relay.get_transport().open_channel('direct-tcpip',(info['ip'],info['port']),('127.0.0.1',0),window_size=64*1024**2,max_packet_size=1024**2)
client=paramiko.SSHClient();client.load_host_keys(str(RUN/'prelaunch/known_hosts'));client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(info['ip'],port=info['port'],username='root',key_filename=info['ssh_key']['path'],sock=sock,timeout=20,auth_timeout=20,banner_timeout=20,look_for_keys=False,allow_agent=False)
target='/tmp/run070-relay-b-probe-001.bin'
try:
    channel=client.get_transport().open_session(window_size=64*1024**2,max_packet_size=1024**2)
    channel.settimeout(60);channel.exec_command('test ! -e '+target+' && cat > '+target)
    chunk=bytes(1024**2);start=time.monotonic()
    for _ in range(8):channel.sendall(chunk)
    channel.shutdown_write()
    if channel.recv_exit_status()!=0:raise RuntimeError('Probe stream failed')
    seconds=time.monotonic()-start;channel.close()
    if remote.execute(client,'sha256sum '+target).split()[0]!=hashlib.sha256(chunk*8).hexdigest():raise ValueError('Probe hash differs')
    receipt=dict(status='hash_verified',relay='training-b',bytes=8*1024**2,seconds=seconds,MiB_per_second=8/seconds)
    (RUN/'prelaunch/relay-b-probe-001.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True)
finally:
    remote.execute(client,'rm -f -- '+target)
    client.close();relay.close()
