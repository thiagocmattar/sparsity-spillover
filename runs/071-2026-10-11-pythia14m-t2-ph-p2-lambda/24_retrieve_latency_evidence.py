"""Retrieve full latency evidence, retaining every numerical qualification failure."""
import importlib.util,json,sys,tarfile
from pathlib import Path
RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run071_transfer',RUN/'15_transfer.py');transfer=importlib.util.module_from_spec(spec);spec.loader.exec_module(transfer)
spec=importlib.util.spec_from_file_location('run071_remote',RUN/'10_remote.py');remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
def main():
    root='/workspace/sparsity-spillover/runs/'+RUN.name+'/inference'
    staging=RUN/'retrieval/latency-evidence-001';staging.mkdir(parents=True,exist_ok=True)
    client,_=remote.connect('latency')
    try:
        print(remote.execute(client,f'/tmp/run071-latency-venv/bin/python {root}/runtime/seal-evidence.py {root} --tag 001',timeout=120),flush=True)
        with client.open_sftp() as sftp:
            receipt=json.loads(sftp.open(root+'/transfer/latency-001.tar.receipt.json').read())
            archive=staging/'latency-001.tar.gz';sftp.get(root+'/'+receipt['path'],str(archive))
        if archive.stat().st_size!=receipt['bytes'] or transfer.digest(archive)!=receipt['sha256']:raise ValueError('Archive differs')
    finally:client.close()
    verify_and_install(staging,archive,receipt)
def verify_and_install(staging,archive,receipt):
    if archive.stat().st_size!=receipt['bytes'] or transfer.digest(archive)!=receipt['sha256']:raise ValueError('Archive differs')
    extracted=staging/'extracted';extracted.mkdir(exist_ok=True)
    with tarfile.open(archive,'r:gz') as bundle:bundle.extractall(extracted,filter='data')
    inventory=json.loads((extracted/'transfer/latency-001.tar.inventory.json').read_text())
    if inventory['total_bytes']!=sum(r['bytes'] for r in inventory['files']):raise ValueError('Byte total differs')
    for row in inventory['files']:
        source=extracted/row['path'];target=RUN/'inference'/row['path']
        if not source.resolve().is_relative_to(extracted.resolve()) or not target.resolve().is_relative_to(RUN/'inference'):raise ValueError('Unscoped member')
        if source.stat().st_size!=row['bytes'] or transfer.digest(source)!=row['sha256']:raise ValueError('Member differs')
        if target.exists() and transfer.digest(target)!=row['sha256']:raise ValueError('Refuse evidence overwrite')
    for row in inventory['files']:
        source=extracted/row['path'];target=RUN/'inference'/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():source.replace(target)
    for path,obj in [('inference/transfer/inventory-001.json',inventory),('inference/transfer/receipt-001.json',receipt),('prelaunch/retrieved-latency-001.json',dict(status='hash_verified',files=len(inventory['files']),receipt=receipt,sparse_qualification=inventory['sparse_qualification_status'],pod_retained=True))]:
        transfer.write_json(RUN/path,obj)
    print(f'{len(inventory["files"])} files hash verified; qualification failures retained',flush=True)
if __name__=='__main__':main()
