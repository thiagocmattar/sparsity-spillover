"""Infrastructure transfer retry with larger SSH buffers; frozen job bytes unchanged."""
import argparse
import importlib.util
import json
import shlex
import socket
import paramiko
from run_config import RUN_DIR as RUN

spec=importlib.util.spec_from_file_location('run073_remote',RUN/'10_remote.py')
remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
TARGET='/workspace/sparsity-spillover/runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda/inference'

def send(client,relative):
    local=RUN/'inference'/relative
    receipt=json.loads(local.with_suffix('.receipt.json').read_text())
    target='/workspace/'+local.name
    transport=client.get_transport()
    transport.sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,8*1024**2)
    with paramiko.SFTPClient.from_transport(transport,window_size=64*1024**2,max_packet_size=1024**2) as sftp:
        remote.upload(sftp,local,target)
    if remote.execute(client,'sha256sum '+shlex.quote(target)).split()[0]!=receipt['sha256']:
        raise ValueError('Inference archive transfer differs')
    remote.execute(client,f'mkdir -p {TARGET} && tar -xf '+shlex.quote(target)+f' -C {TARGET}',timeout=120)

def prepare(client,lease,tag):
    send(client,f'bundles/{tag}.tar')
    control='/workspace/run073-control';remote.execute(client,f'mkdir -p {control}')
    with client.open_sftp() as sftp:
        sftp.put(str(RUN/'12_deadline_guard.py'),control+'/12_deadline_guard.py')
        settings=control+'/guard-settings.json'
        with sftp.open(settings,'w') as handle:handle.write(json.dumps(dict(pod_id=lease['pod']['id'],name=lease['pod']['name'],deadline_epoch=lease['deadline_epoch'],control=control)))
        sftp.chmod(settings,0o600)
    remote.execute(client,f'nohup python3 -u {control}/12_deadline_guard.py {settings} > {control}/guard.log 2>&1 < /dev/null &')
    exit_trap = f'code=$?; printf "%s\\n" "$code" > {control}/pipeline.exit'
    wrapper=(f'trap {shlex.quote(exit_trap)} EXIT; set -e; bash {TARGET}/04_setup.sh; export RUN073_ARCHIVE=/tmp/run073-frozen-sources '
        f'TORCH_EXTENSIONS_DIR=/tmp/run073-extensions CUDA_HOME=/usr/local/cuda PATH=/tmp/run073-latency-venv/bin:/usr/local/cuda/bin:$PATH; '
        f'test -f {TARGET}/runtime/precompile-ready || exit 1; '
        f'/tmp/run073-latency-venv/bin/python -u {TARGET}/03_execute.py --deadline-epoch {lease["deadline_epoch"]}')
    remote.execute(client,f'nohup setsid bash -c {shlex.quote(wrapper)} > {control}/pipeline.log 2>&1 < /dev/null & echo $! > {control}/pipeline.pid')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','push-job'));p.add_argument('--tag',required=True)
    p.add_argument('--token',choices=('1','1p5','2','5'));a=p.parse_args()
    if not a.tag.replace('-','').isalnum():p.error('Simple unique tag required')
    client,lease=remote.connect('latency')
    try:
        if a.action=='prepare':prepare(client,lease,a.tag)
        else:
            if not a.token:p.error('--token required')
            send(client,f'bundles/{a.tag}.tar')
            job=f'provenance/jobs/lambda-{a.token}.json'
            remote.execute(client,f'/tmp/run073-latency-venv/bin/python {TARGET}/01_prepare.py verify --job {job}',timeout=120)
            remote.execute(client,f'touch {TARGET}/runtime/job-ready-{a.token}')
    finally:client.close()
