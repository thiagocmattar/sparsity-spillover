"""Infrastructure retry: resume identical bytes using the training SSH buffers."""
import importlib.util
import socket
import sys
from pathlib import Path
import paramiko

RUN=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run070_latency_transport',RUN/'17_latency_transport.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
client,lease=module.remote.connect('latency')
try:
    transport=client.get_transport()
    transport.sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,8*1024**2)
    client.open_sftp=lambda:paramiko.SFTPClient.from_transport(
        transport,window_size=64*1024**2,max_packet_size=1024**2)
    module.prepare(client,lease,'references-003')
finally:
    client.close()
