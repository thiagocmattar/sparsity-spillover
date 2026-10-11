"""Infrastructure retry: resume the same sealed archive with larger SSH buffers."""
import importlib.util
import json
from pathlib import Path
import shlex
import socket
import sys
import paramiko

RUN=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run071_latency_transport_retry',RUN/'17_latency_transport.py')
transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)

def send(client,relative):
    local=RUN/'inference'/relative
    receipt=json.loads(local.with_suffix('.receipt.json').read_text())
    target='/workspace/'+local.name
    connection=client.get_transport()
    connection.sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,8*1024**2)
    with paramiko.SFTPClient.from_transport(connection,window_size=64*1024**2,max_packet_size=1024**2) as sftp:
        transport.remote.upload(sftp,local,target)
    if transport.remote.execute(client,'sha256sum '+shlex.quote(target)).split()[0]!=receipt['sha256']:
        raise ValueError('Inference archive transfer differs')
    transport.remote.execute(client,f'mkdir -p {transport.TARGET} && tar -xf '+shlex.quote(target)+f' -C {transport.TARGET}',timeout=120)

transport.send=send
client,lease=transport.remote.connect('latency')
try:
    transport.prepare(client,lease,'references-002')
finally:
    client.close()
