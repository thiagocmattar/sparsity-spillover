"""Run071-only transport retry through the already-owned training Pod."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
import paramiko

RUN=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run071_latency_relay',RUN/'17_latency_transport.py')
transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
remote=transport.remote

def connect():
    outer,_=remote.connect('training-a')
    outer.get_transport().sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,8*1024**2)
    lease=json.loads((RUN/'prelaunch/lease-latency-001.json').read_text())
    info=json.loads(subprocess.check_output([str(remote.CLI),'ssh','info',lease['pod']['id']],text=True))
    if info['id']!=lease['pod']['id'] or info['name']!=lease['pod']['name'] or not info['name'].startswith('run071-'):
        raise ValueError('Unscoped relay target')
    channel=outer.get_transport().open_channel('direct-tcpip',(info['ip'],info['port']),('127.0.0.1',0),window_size=64*1024**2,max_packet_size=1024**2)
    inner=paramiko.SSHClient();inner.load_host_keys(str(RUN/'prelaunch/known_hosts'));inner.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    inner.connect(info['ip'],port=info['port'],username='root',key_filename=info['ssh_key']['path'],sock=channel,
        timeout=20,auth_timeout=20,banner_timeout=20,look_for_keys=False,allow_agent=False)
    return outer,inner,lease

def send(client,relative):
    local=RUN/'inference'/relative
    receipt=json.loads(local.with_suffix('.receipt.json').read_text())
    target='/workspace/'+local.name
    with paramiko.SFTPClient.from_transport(client.get_transport(),window_size=64*1024**2,max_packet_size=1024**2) as sftp:
        remote.upload(sftp,local,target)
    if remote.execute(client,'sha256sum '+shlex.quote(target)).split()[0]!=receipt['sha256']:
        raise ValueError('Inference archive transfer differs')
    remote.execute(client,f'mkdir -p {transport.TARGET} && tar -xf '+shlex.quote(target)+f' -C {transport.TARGET}',timeout=120)

def probe(client,lease):
    remote.execute(client,'mkdir -p /workspace/run071-control')
    payload=(RUN/'inference/bundles/references-002.tar').read_bytes()[:16*1024**2]
    channel=client.get_transport().open_session(window_size=64*1024**2,max_packet_size=1024**2);channel.settimeout(90)
    code="import sys,hashlib; from pathlib import Path; p=Path('/workspace/run071-control/upload-probe-004.bin'); f=p.open('wb'); remaining=16*1024**2\nwhile remaining:\n b=sys.stdin.buffer.read(min(1024**2,remaining))\n if not b: raise RuntimeError('Incomplete upload')\n f.write(b); remaining-=len(b)\nf.close()\nwith p.open('rb') as f: print(hashlib.file_digest(f,'sha256').hexdigest())"
    started=time.monotonic();channel.exec_command('python3 -c '+shlex.quote(code))
    channel.sendall(payload);channel.shutdown_write()
    output=channel.makefile('rb').read().decode().strip();error=channel.makefile_stderr('rb').read().decode()
    if channel.recv_exit_status()!=0:raise RuntimeError(error)
    if output!=hashlib.sha256(payload).hexdigest():raise ValueError('Relay probe hash differs')
    elapsed=time.monotonic()-started
    result=dict(pod=lease['pod']['id'],bytes=len(payload),seconds=elapsed,MiB_per_second=16/elapsed,sha256=output,status='hash_verified')
    Path(__file__).with_name('result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('probe','prepare','push-job'));p.add_argument('--tag');p.add_argument('--token',choices=('1p5','2','5'));a=p.parse_args()
    outer,client,lease=connect()
    try:
        if a.action=='probe':probe(client,lease)
        else:
            if not a.tag or not a.tag.replace('-','').isalnum():raise ValueError('Unique simple tag required')
            transport.send=send
            if a.action=='prepare':transport.prepare(client,lease,a.tag)
            else:
                if not a.token:raise ValueError('Lambda token required')
                send(client,f'bundles/{a.tag}.tar')
                job=f'provenance/jobs/lambda-{a.token}.json'
                remote.execute(client,f'/tmp/run071-latency-venv/bin/python {transport.TARGET}/01_prepare.py verify --job {job}',timeout=120)
                remote.execute(client,f'touch {transport.TARGET}/runtime/job-ready-{a.token}')
    finally:
        client.close();outer.close()
