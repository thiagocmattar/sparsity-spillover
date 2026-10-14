"""Stream a closed condition directly; verify every member against its trainer inventory."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import tarfile
import time

RUN = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('run075_remote', RUN/'10_remote.py')
remote = importlib.util.module_from_spec(spec)
import sys
sys.path.insert(0, str(RUN))
spec.loader.exec_module(remote)
from run_config import load_config
WORKERS = tuple(load_config()['runpod']['worker_assignments'])


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def retrieve(worker, tag):
    prefix = None
    preflight = 'prelaunch/remote-preflight-'+worker+'.json'
    root = remote.REMOTE+'/runs/'+RUN.name
    staging = RUN/'retrieval'/f'{worker}-{tag}-raw'
    staging.mkdir(parents=True, exist_ok=False)
    archive = staging/'closed-artifacts.tar'
    client, lease = remote.connect('training-a')
    try:
        with client.open_sftp() as sftp:
            matches = []
            for name in sftp.listdir(root+'/artifacts/attempts'):
                candidate = 'artifacts/attempts/'+name
                value = json.loads(sftp.open(root+'/'+candidate+'/manifest.json').read())
                if value.get('condition',{}).get('id') == worker:
                    matches.append(candidate)
            if len(matches) != 1:
                raise ValueError('Exactly one condition attempt required')
            prefix = matches[0]
            manifest = json.loads(sftp.open(root+'/'+prefix+'/manifest.json').read())
            if manifest['status'] != 'completed' or manifest['completed_steps'] != 712 or manifest['condition']['id'] != worker:
                raise ValueError('Exact completed worker required')
            raw_inventory = sftp.open(root+'/'+prefix+'/transfer_inventory.json').read()
            inventory = json.loads(raw_inventory)
            expected = {prefix+'/'+r['path']: {'bytes':r['bytes'], 'sha256':r['sha256']} for r in inventory['files']}
            if len(expected) != len(inventory['files']) or sum(r['bytes'] for r in inventory['files']) != inventory['total_bytes']:
                raise ValueError('Duplicate paths or byte total differs')
            expected[prefix+'/transfer_inventory.json'] = {'bytes':len(raw_inventory), 'sha256':hashlib.sha256(raw_inventory).hexdigest()}
            original_preflight = (RUN/preflight).read_bytes()
            if sftp.open(root+'/'+preflight).read() != original_preflight:
                raise ValueError('Closed preflight differs')
            expected[preflight] = {'bytes':len(original_preflight), 'sha256':hashlib.sha256(original_preflight).hexdigest()}
        channel = client.get_transport().open_session(window_size=64*1024**2, max_packet_size=1024**2)
        channel.settimeout(120)
        channel.exec_command('tar -cf - -C '+shlex.quote(root)+' '+shlex.quote(prefix)+' '+shlex.quote(preflight))
        started = last_report = time.monotonic()
        transferred = 0
        with archive.open('xb') as handle:
            while chunk := channel.recv(1024**2):
                handle.write(chunk)
                transferred += len(chunk)
                if time.monotonic()-last_report >= 30:
                    print(json.dumps({'worker':worker, 'bytes_received':transferred,
                        'MiB_per_second':transferred/1024**2/(time.monotonic()-started)}), flush=True)
                    last_report = time.monotonic()
        if channel.recv_exit_status() != 0:
            raise RuntimeError('Raw stream incomplete')
        channel.close()
    finally:
        client.close()
    extracted = staging/'extracted'
    extracted.mkdir()
    with tarfile.open(archive, 'r:') as bundle:
        members = bundle.getmembers()
        if any(not (m.isfile() or m.isdir()) for m in members):
            raise ValueError('Only regular files/directories permitted')
        file_members = [m for m in members if m.isfile()]
        if len(file_members) != len(expected) or {m.name for m in file_members} != set(expected):
            raise ValueError('Tar coverage differs from closed inventory')
        for m in members:
            if not (extracted/m.name).resolve().is_relative_to(extracted.resolve()):
                raise ValueError('Unscoped member')
        bundle.extractall(extracted, filter='data')
    for relative, row in expected.items():
        source = extracted/relative
        target = RUN/relative
        if not target.resolve().is_relative_to(RUN):
            raise ValueError('Unscoped installation')
        if source.stat().st_size != row['bytes'] or digest(source) != row['sha256']:
            raise ValueError('Member differs: '+relative)
        if target.exists() and digest(target) != row['sha256']:
            raise ValueError('Refuse to replace local evidence')
    for relative in expected:
        source = extracted/relative
        target = RUN/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            source.replace(target)
    receipt = {'status':'hash_verified', 'pod_id':lease['pod']['id'], 'worker':worker,
        'files':len(expected), 'total_member_bytes':sum(r['bytes'] for r in expected.values()),
        'archive':{'path':archive.relative_to(RUN).as_posix(), 'bytes':archive.stat().st_size,
                   'sha256':digest(archive), 'hash_scope':'local received raw archive'},
        'verification':'Every member against the remotely captured completed trainer SHA256 inventory; preflight against previously retained bytes',
        'files_inventory':[{'path':p, **r} for p,r in sorted(expected.items())]}
    remote.write_json(RUN/'prelaunch'/f'retrieved-{worker}-{tag}.json', receipt)
    print(f'{worker}: raw stream and {len(expected)} files hash verified', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--worker', choices=WORKERS, required=True)
    p.add_argument('--tag', default='001')
    a = p.parse_args()
    if not a.tag.isalnum():
        p.error('Simple unique tag required')
    retrieve(a.worker, a.tag)
