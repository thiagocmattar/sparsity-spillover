"""Run072-only SSH upload/retrieval; API credentials never leave the workstation."""
import argparse
import json
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tarfile
import time
import paramiko

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'inference'))
from io_utils import read, write, sha, record, verify

CLI = ROOT.parents[1]/'tmp/runpodctl-v2.14.0.exe'
TARGET = '/workspace/sparsity-spillover/runs/'+ROOT.name+'/inference'
CONTROL = '/workspace/run072-control'


def connect():
    lease = read(ROOT/'prelaunch/lease-latency-001.json')
    info = json.loads(subprocess.check_output([str(CLI),'ssh','info',lease['pod']['id'],'--verbose'],text=True))
    if info['id'] != lease['pod']['id'] or info['name'] != lease['pod']['name'] or not info['name'].startswith('run072-'):
        raise ValueError('Unscoped SSH target')
    known = ROOT/'prelaunch/known_hosts'
    known.touch(exist_ok=True)
    client = paramiko.SSHClient()
    client.load_host_keys(str(known))
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(info['ip'],port=info['port'],username='root',key_filename=info['ssh_key']['path'],
        timeout=20,auth_timeout=20,banner_timeout=20,look_for_keys=False,allow_agent=False)
    client.get_transport().set_keepalive(20)
    return client, lease


def execute(client, command, timeout=60):
    _, out, err = client.exec_command(command,timeout=timeout)
    stdout, stderr = out.read().decode(errors='replace'),err.read().decode(errors='replace')
    code = out.channel.recv_exit_status()
    if code:
        raise RuntimeError(f'Remote exit {code}: {stdout[-3000:]} {stderr[-3000:]}')
    return stdout+stderr


def upload(sftp, local, remote):
    total = local.stat().st_size
    try: offset = sftp.stat(remote).st_size
    except FileNotFoundError: offset = 0
    if not 0 <= offset <= total:
        raise ValueError('Remote file exceeds sealed archive')
    started = last = time.monotonic()
    done = offset
    with local.open('rb') as source, sftp.open(remote,'ab' if offset else 'wb') as target:
        source.seek(offset)
        target.set_pipelined(True)
        while chunk := source.read(1024**2):
            target.write(chunk)
            done += len(chunk)
            now = time.monotonic()
            if now-last >= 30 or done == total:
                print(json.dumps(dict(event='upload',bytes=done,total=total,
                    MiB_per_second=(done-offset)/1024**2/max(.01,now-started))),flush=True)
                last = now


def prepare(client, lease, tag):
    local = ROOT/f'inference/bundles/inputs-{tag}.tar.gz'
    receipt = read(local.with_suffix('.receipt.json'))
    verify(receipt)
    config_identity = next(row for row in read(local.with_suffix('.inventory.json'))['files']
                           if row['path']=='config.json')
    verify(config_identity)
    execute(client,f'mkdir -p {CONTROL} {TARGET}')
    transport = client.get_transport()
    transport.sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,8*1024**2)
    with paramiko.SFTPClient.from_transport(transport,window_size=64*1024**2,max_packet_size=1024**2) as sftp:
        sftp.put(str(ROOT/'12_deadline_guard.py'),CONTROL+'/12_deadline_guard.py')
        settings = CONTROL+'/guard-settings.json'
        with sftp.open(settings,'w') as handle:
            handle.write(json.dumps(dict(pod_id=lease['pod']['id'],name=lease['pod']['name'],
                deadline_epoch=lease['deadline_epoch'],control=CONTROL)))
        sftp.chmod(settings,0o600)
        execute(client,f'nohup python3 -u {CONTROL}/12_deadline_guard.py {settings} > {CONTROL}/guard.log 2>&1 < /dev/null &')
        remote_archive = '/workspace/'+local.name
        upload(sftp,local,remote_archive)
        if execute(client,'sha256sum '+shlex.quote(remote_archive)).split()[0] != receipt['sha256']:
            raise ValueError('Upload archive hash mismatch')
        execute(client,f'tar -xzf {shlex.quote(remote_archive)} -C {TARGET}',timeout=120)
        deployment = dict(bundle=receipt,deployment_commit=subprocess.check_output(
            ['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
        with sftp.open(TARGET+'/runtime-deployment.json','w') as handle:
            handle.write(json.dumps(deployment,indent=2)+'\n')
    exit_trap = f'code=$?; printf "%s\\n" "$code" > {CONTROL}/pipeline.exit'
    wrapper = (f'trap {shlex.quote(exit_trap)} EXIT; set -e; cd {TARGET}; '
        'mkdir -p runtime; mv runtime-deployment.json runtime/deployment.json; '
        f'bash {TARGET}/04_setup.sh; '
        'export RUN072_ARCHIVE=/tmp/run072-frozen-sources TORCH_EXTENSIONS_DIR=/tmp/run072-extensions '
        'CUDA_HOME=/usr/local/cuda PATH=/tmp/run072-latency-venv/bin:/usr/local/cuda/bin:$PATH; '
        f'test -f {TARGET}/runtime/precompile-ready; '
        f'/tmp/run072-latency-venv/bin/python -u {TARGET}/03_execute.py --deadline-epoch {lease["deadline_epoch"]}')
    execute(client,f'nohup setsid bash -c {shlex.quote(wrapper)} > {CONTROL}/pipeline.log 2>&1 < /dev/null & echo $! > {CONTROL}/pipeline.pid')
    write(ROOT/'prelaunch/upload-latency-001.json',dict(status='uploaded_hash_verified',
        bundle=receipt,deployment=deployment,deadline_epoch=lease['deadline_epoch']))


def install_archive(staging, archive, receipt):
    if archive.stat().st_size != receipt['bytes'] or sha(archive) != receipt['sha256']:
        raise ValueError('Retrieval archive differs')
    extracted = staging/'extracted'
    extracted.mkdir(exist_ok=True)
    with tarfile.open(archive,'r:gz') as bundle:
        bundle.extractall(extracted,filter='data')
    inventory = read(extracted/'transfer/latency-001.tar.inventory.json')
    if inventory['total_bytes'] != sum(r['bytes'] for r in inventory['files']):
        raise ValueError('Inventory byte total differs')
    for row in inventory['files']:
        source = verify(row,extracted)
        target = (ROOT/'inference'/row['path']).resolve()
        if not target.is_relative_to((ROOT/'inference').resolve()):
            raise ValueError('Unscoped retrieval target')
        if target.exists():
            verify(row)
    for row in inventory['files']:
        source = extracted/row['path']
        target = ROOT/'inference'/row['path']
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            source.replace(target)
    write(ROOT/'inference/transfer/inventory-001.json',inventory)
    write(ROOT/'inference/transfer/receipt-001.json',receipt)
    write(ROOT/'prelaunch/retrieved-latency-001.json',dict(status='hash_verified',
        files=len(inventory['files']),receipt=receipt,pod_retained=True,
        sparse_qualification=inventory['sparse_qualification_status']))
    print(f'{len(inventory["files"])} files hash verified; Pod retained until report audit',flush=True)


def retrieve(client):
    exit_code = execute(client,f'cat {CONTROL}/pipeline.exit').strip()
    if exit_code != '0':
        raise ValueError('Complete evidence queue required; failed attempts remain on Pod')
    execute(client,f'cp {CONTROL}/pipeline.log {TARGET}/runtime/control-pipeline.log; '
        f'cp {CONTROL}/pipeline.exit {TARGET}/runtime/control-pipeline.exit; '
        f'cp {CONTROL}/guard.log {TARGET}/runtime/control-guard.log')
    print(execute(client,f'/tmp/run072-latency-venv/bin/python {TARGET}/06_seal.py --tag 001',timeout=120),flush=True)
    staging = ROOT/'retrieval/latency-001'
    staging.mkdir(parents=True,exist_ok=True)
    with client.open_sftp() as sftp:
        receipt = json.loads(sftp.open(TARGET+'/transfer/latency-001.tar.receipt.json').read())
        archive = staging/'latency-001.tar.gz'
        sftp.get(TARGET+'/'+receipt['path'],str(archive))
    install_archive(staging,archive,receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=('prepare','command','retrieve'))
    parser.add_argument('--tag',default='001')
    parser.add_argument('--command-file',type=Path)
    args = parser.parse_args()
    if not args.tag.replace('-','').isalnum():
        parser.error('Simple tag required')
    client, lease = connect()
    try:
        if args.action == 'prepare': prepare(client,lease,args.tag)
        elif args.action == 'retrieve': retrieve(client)
        else:
            if not args.command_file: parser.error('--command-file required')
            print(execute(client,args.command_file.read_text()),flush=True)
    finally:
        client.close()
