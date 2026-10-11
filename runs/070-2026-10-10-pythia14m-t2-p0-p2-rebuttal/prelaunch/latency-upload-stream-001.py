"""Resume the identical reference tar through a raw SSH stream, then normal setup."""
import importlib.util
import json
import socket
import sys
import time
from pathlib import Path
import paramiko

RUN=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run070_latency_transport_stream',RUN/'17_latency_transport.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
client,lease=module.remote.connect('latency')
try:
    transport=client.get_transport()
    transport.sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,8*1024**2)
    transport.sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    client.open_sftp=lambda:paramiko.SFTPClient.from_transport(transport,window_size=64*1024**2,max_packet_size=1024**2)
    local=RUN/'inference/bundles/references-003.tar';target='/workspace/references-003.tar'
    total=local.stat().st_size
    with client.open_sftp() as sftp:offset=sftp.stat(target).st_size
    if not 0<=offset<=total:raise ValueError('Invalid immutable transfer offset')
    channel=transport.open_session(window_size=64*1024**2,max_packet_size=1024**2)
    channel.settimeout(60);channel.exec_command('cat >> '+target)
    start=time.monotonic();last=start;done=offset
    with local.open('rb') as source:
        source.seek(offset)
        while chunk:=source.read(1024**2):
            channel.sendall(chunk);done+=len(chunk);now=time.monotonic()
            if now-last>=30 or done==total:
                print(json.dumps(dict(event='raw_ssh_upload',bytes=done,total=total,MiB_per_second=(done-offset)/2**20/max(.01,now-start))),flush=True);last=now
    channel.shutdown_write()
    if channel.recv_exit_status()!=0:raise RuntimeError('SSH stream incomplete')
    channel.close()
    module.prepare(client,lease,'references-003')
finally:
    client.close()
