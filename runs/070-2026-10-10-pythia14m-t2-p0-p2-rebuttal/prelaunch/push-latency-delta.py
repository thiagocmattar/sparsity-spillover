"""Send only new verified checkpoint/job bytes through an owned training Pod."""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path
import paramiko

RUN=Path(__file__).resolve().parents[1];INF=RUN/'inference'
sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run070_delta_remote',RUN/'10_remote.py')
remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
parser=argparse.ArgumentParser();parser.add_argument('--token',choices=('0','0p01','0p05','0p1','0p5'),required=True)
parser.add_argument('--relay-role',choices=('training-a','training-b'),default='training-a');args=parser.parse_args()
job=INF/f'provenance/jobs/kappa-{args.token}.json'
subprocess.run([sys.executable,str(INF/'01_prepare.py'),'verify','--job',job.relative_to(INF).as_posix()],check=True)
data=json.loads(job.read_text());checkpoints=[r for r in data['checkpoints'] if r['family'] in ('T2/P0','T2/P2')]
if len(checkpoints)!=2:raise ValueError('Exactly the two new checkpoints required')
paths={job}
for row in checkpoints:
    paths.update(INF/r['path'] for r in row['files']+row['provenance'])
archive=INF/f'bundles/kappa-{args.token}-delta-001.tar'
inventory=archive.with_suffix('.inventory.json')
if not archive.exists():
    records=[]
    for path in sorted(paths):
        with path.open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
        records.append(dict(path=path.relative_to(INF).as_posix(),bytes=path.stat().st_size,sha256=digest))
    inventory.write_text(json.dumps(dict(files=records),indent=2)+'\n',encoding='utf-8')
    with tarfile.open(archive,'w') as package:
        for path in sorted(paths):package.add(path,arcname=path.relative_to(INF).as_posix(),recursive=False)
with archive.open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
receipt=dict(path=archive.relative_to(INF).as_posix(),bytes=archive.stat().st_size,sha256=digest)
archive.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
relay,_=remote.connect(args.relay_role)
lease=json.loads((RUN/'prelaunch/lease-latency-001.json').read_text())
info=json.loads(subprocess.check_output([str(remote.CLI),'ssh','info',lease['pod']['id']],text=True))
if info['id']!=lease['pod']['id'] or info['name']!=lease['pod']['name']:raise ValueError('Unscoped target')
sock=relay.get_transport().open_channel('direct-tcpip',(info['ip'],info['port']),('127.0.0.1',0),window_size=64*1024**2,max_packet_size=1024**2)
client=paramiko.SSHClient();client.load_host_keys(str(RUN/'prelaunch/known_hosts'));client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(info['ip'],port=info['port'],username='root',key_filename=info['ssh_key']['path'],sock=sock,timeout=20,auth_timeout=20,banner_timeout=20,look_for_keys=False,allow_agent=False)
target='/workspace/'+archive.name
try:
    transport=client.get_transport();transport.set_keepalive(20)
    with client.open_sftp() as sftp:
        try:offset=sftp.stat(target).st_size
        except FileNotFoundError:offset=0
    if not 0<=offset<=receipt['bytes']:raise ValueError('Invalid immutable transfer offset')
    channel=transport.open_session(window_size=64*1024**2,max_packet_size=1024**2);channel.settimeout(60);channel.exec_command('cat >> '+target)
    start=time.monotonic();last=start;done=offset
    with archive.open('rb') as source:
        source.seek(offset)
        while chunk:=source.read(1024**2):
            channel.sendall(chunk);done+=len(chunk);now=time.monotonic()
            if now-last>=30 or done==receipt['bytes']:
                print(json.dumps(dict(event='delta_upload',token=args.token,bytes=done,total=receipt['bytes'],MiB_per_second=(done-offset)/2**20/max(.01,now-start))),flush=True);last=now
    channel.shutdown_write()
    if channel.recv_exit_status()!=0:raise RuntimeError('SSH stream incomplete')
    channel.close()
    if remote.execute(client,'sha256sum '+target).split()[0]!=digest:raise ValueError('Archive transfer differs')
    remote.execute(client,'tar --skip-old-files -xf '+target+' -C /workspace/run070-inference',timeout=120)
    relative=job.relative_to(INF).as_posix()
    remote.execute(client,'/tmp/run070-latency-venv/bin/python /workspace/run070-inference/01_prepare.py verify --job '+relative,timeout=120)
    remote.execute(client,'touch /workspace/run070-inference/runtime/job-ready-'+args.token)
    receipt.update(status='remote_archive_and_job_hash_verified',pod_id=lease['pod']['id'],relay_pod_id=json.loads((RUN/f'prelaunch/lease-{args.relay_role}-001.json').read_text())['pod']['id'])
    (RUN/f'prelaunch/pushed-kappa-{args.token}-delta-001.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
finally:client.close();relay.close()
