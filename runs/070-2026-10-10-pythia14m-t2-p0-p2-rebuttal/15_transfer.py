"""Seal a completed worker only, retrieve and verify it without reading active artifacts."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import tarfile
from run_config import RUN_DIR as RUN, REPO_ROOT, write_json, load_config

def digest(path):
    with path.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()

def seal(worker,tag):
    spec=importlib.util.spec_from_file_location('run070_verify',RUN/'03_verify.py')
    verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)
    matches=[p.parent for p in (RUN/'artifacts/attempts').glob('*/manifest.json')
             if json.loads(p.read_text()).get('condition',{}).get('id')==worker]
    if len(matches)!=1:raise ValueError('Exactly one worker attempt required')
    verifier.verify_attempt(matches[0],load_config())
    paths=[p for p in matches[0].rglob('*') if p.is_file()]
    paths += [RUN/'prelaunch'/f'remote-preflight-{worker}.json']
    pack(paths,worker,tag)

def seal_control(role,tag):
    control=Path('/workspace/run070-control')
    if (control/'pipeline.exit').read_text().strip()!='0':raise ValueError('Successful terminal pipeline required')
    for worker in load_config()['runpod']['pod_workers'][role]:
        if json.loads((RUN/f'artifacts/workers/{worker}/progress.json').read_text())['status']!='completed':
            raise ValueError('All Pod workers must complete before sealing control logs')
    target=RUN/'prelaunch'/f'control-{role}'
    target.mkdir(exist_ok=False)
    for source in control.iterdir():
        if source.is_file() and source.suffix!='.pid' and source.name not in ('guard.log','guard-settings.json'):
            shutil.copyfile(source,target/source.name)
    pack(list(target.iterdir()),f'control-{role}',tag)

def pack(paths,worker,tag):
    inventory=dict(files=[dict(path=p.relative_to(RUN).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(paths)])
    inventory['total_bytes']=sum(r['bytes'] for r in inventory['files'])
    root=RUN/'transfer';root.mkdir(exist_ok=True)
    target=root/f'{worker}-{tag}.tar.gz'
    if target.exists():raise FileExistsError(target)
    inv=root/f'{worker}-{tag}.inventory.json';write_json(inv,inventory)
    with tarfile.open(target,'w:gz',compresslevel=1) as archive:
        for p in paths+[inv]:archive.add(p,arcname=p.relative_to(RUN).as_posix(),recursive=False)
    receipt=dict(path=target.relative_to(RUN).as_posix(),bytes=target.stat().st_size,sha256=digest(target))
    write_json(target.with_suffix('.receipt.json'),receipt)
    print(json.dumps(receipt),flush=True)

def retrieve(worker,tag,role):
    spec=importlib.util.spec_from_file_location('run070_remote',RUN/'10_remote.py')
    remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
    client,_=remote.connect(role);root=remote.REMOTE+'/runs/'+RUN.name
    staging=RUN/'retrieval'/f'{worker}-{tag}';staging.mkdir(parents=True,exist_ok=True)
    name=f'{worker}-{tag}.tar'
    try:
        with client.open_sftp() as sftp:
            receipt=json.loads(sftp.open(root+'/transfer/'+name+'.receipt.json').read())
            archive=staging/(name+'.gz');part=archive.with_suffix('.gz.part')
            if not archive.exists():
                offset=part.stat().st_size if part.exists() else 0
                if not 0<=offset<=receipt['bytes']:raise ValueError('Invalid partial transfer')
                channel=client.get_transport().open_session(window_size=64*1024**2,max_packet_size=1024**2)
                channel.settimeout(120)
                channel.exec_command(f'tail -c +{offset+1} '+shlex.quote(root+'/'+receipt['path']))
                with part.open('ab') as handle:
                    while chunk:=channel.recv(1024**2):handle.write(chunk)
                if channel.recv_exit_status()!=0:raise RuntimeError('SSH stream incomplete')
                channel.close()
                if part.stat().st_size!=receipt['bytes'] or digest(part)!=receipt['sha256']:raise ValueError('Archive hash mismatch')
                part.replace(archive)
            if archive.stat().st_size!=receipt['bytes'] or digest(archive)!=receipt['sha256']:raise ValueError('Existing archive differs')
    finally:client.close()
    extracted=staging/'extracted';extracted.mkdir(exist_ok=True)
    with tarfile.open(archive,'r:gz') as bundle:bundle.extractall(extracted,filter='data')
    inventory=json.loads((extracted/'transfer'/f'{worker}-{tag}.inventory.json').read_text())
    if inventory['total_bytes']!=sum(r['bytes'] for r in inventory['files']):raise ValueError('Byte total differs')
    for row in inventory['files']:
        source=extracted/row['path'];target=RUN/row['path']
        if not source.resolve().is_relative_to(extracted.resolve()) or not target.resolve().is_relative_to(RUN):raise ValueError('Unscoped member')
        if source.stat().st_size!=row['bytes'] or digest(source)!=row['sha256']:raise ValueError('Member differs')
    for row in inventory['files']:
        source=extracted/row['path'];target=RUN/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if digest(target)!=row['sha256']:raise ValueError('Refuse to replace local evidence')
        else:source.replace(target)
    write_json(RUN/'transfer'/f'{worker}-{tag}.inventory.json',inventory)
    write_json(RUN/'prelaunch'/f'retrieved-{worker}-{tag}.json',dict(status='hash_verified',receipt=receipt,files=len(inventory['files']),pod_retained=True))
    print(f'{worker}: archive and {len(inventory["files"])} files hash verified',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('seal','retrieve','seal-control','retrieve-control'));p.add_argument('--worker')
    p.add_argument('--tag',default='001');p.add_argument('--role',choices=('training-a','training-b'))
    a=p.parse_args()
    if not a.tag.isalnum():p.error('Invalid tag')
    if a.action.endswith('control'):
        if not a.role:p.error('--role required')
        if a.action=='seal-control':seal_control(a.role,a.tag)
        else:retrieve(f'control-{a.role}',a.tag,a.role)
        raise SystemExit(0)
    if a.worker not in load_config()['runpod']['worker_assignments']:p.error('Invalid worker')
    if a.action=='seal':seal(a.worker,a.tag)
    else:
        if not a.role:p.error('--role required')
        retrieve(a.worker,a.tag,a.role)
