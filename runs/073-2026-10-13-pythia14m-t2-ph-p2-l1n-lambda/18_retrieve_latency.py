"""Retrieve sealed latency logs/results and verify archive/member hashes."""
import argparse
import importlib.util
import json
import tarfile
from run_config import RUN_DIR as RUN, write_json
from importlib.util import spec_from_file_location, module_from_spec
spec=spec_from_file_location('run073_remote',RUN/'10_remote.py');remote=module_from_spec(spec);spec.loader.exec_module(remote)
spec=spec_from_file_location('run073_transfer',RUN/'15_transfer.py');transfer=module_from_spec(spec);spec.loader.exec_module(transfer)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='001');a=p.parse_args()
    if not a.tag.isalnum():p.error('Simple unique tag required')
    root='/workspace/sparsity-spillover/runs/'+RUN.name+'/inference';staging=RUN/'retrieval'/f'latency-{a.tag}';staging.mkdir(parents=True,exist_ok=True)
    client,_=remote.connect('latency')
    try:
        remote.execute(client,f'/tmp/run073-latency-venv/bin/python {root}/06_seal.py --tag {a.tag}',timeout=120)
        with client.open_sftp() as sftp:
            receipt=json.loads(sftp.open(root+f'/transfer/latency-{a.tag}.tar.receipt.json').read())
            archive=staging/f'latency-{a.tag}.tar.gz'
            sftp.get(root+'/'+receipt['path'],str(archive))
        if archive.stat().st_size!=receipt['bytes'] or transfer.digest(archive)!=receipt['sha256']:raise ValueError('Archive differs')
    finally:client.close()
    extracted=staging/'extracted';extracted.mkdir(exist_ok=True)
    with tarfile.open(archive,'r:gz') as bundle:bundle.extractall(extracted,filter='data')
    inventory=json.loads((extracted/f'transfer/latency-{a.tag}.tar.inventory.json').read_text())
    if inventory['total_bytes']!=sum(r['bytes'] for r in inventory['files']):raise ValueError('Byte total differs')
    for row in inventory['files']:
        source=extracted/row['path'];target=RUN/'inference'/row['path']
        if not source.resolve().is_relative_to(extracted.resolve()) or not target.resolve().is_relative_to(RUN/'inference'):raise ValueError('Unscoped member')
        if source.stat().st_size!=row['bytes'] or transfer.digest(source)!=row['sha256']:raise ValueError('Member differs')
    for row in inventory['files']:
        source=extracted/row['path'];target=RUN/'inference'/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if transfer.digest(target)!=row['sha256']:raise ValueError('Refuse to replace different evidence')
        else:source.replace(target)
    write_json(RUN/'inference/transfer/inventory-001.json',inventory)
    write_json(RUN/'inference/transfer/receipt-001.json',receipt)
    write_json(RUN/'prelaunch/retrieved-latency-001.json',dict(status='hash_verified',files=len(inventory['files']),receipt=receipt,pod_retained=True))
    print(f'Latency: {len(inventory["files"])} files hash verified',flush=True)
