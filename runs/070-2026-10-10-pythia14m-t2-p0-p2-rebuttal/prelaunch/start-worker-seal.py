"""Start a durable archive of exactly one completed, assigned worker."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import sys

RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN))
from run_config import load_config
spec=importlib.util.spec_from_file_location('run070_seal_remote',RUN/'10_remote.py')
remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
parser=argparse.ArgumentParser();parser.add_argument('--worker',required=True);parser.add_argument('--role',choices=('training-a','training-b'),required=True);args=parser.parse_args()
if args.worker not in load_config()['runpod']['pod_workers'][args.role]:raise ValueError('Worker not assigned to this Pod')
client,lease=remote.connect(args.role);root=remote.REMOTE+'/runs/'+RUN.name;control='/workspace/run070-control'
try:
    progress=json.loads(remote.execute(client,'cat '+root+'/artifacts/workers/'+args.worker+'/progress.json'))
    if progress['status']!='completed' or progress['completed_conditions']!=1:raise ValueError('Completed scientific worker required')
    prefix=control+'/seal-'+args.worker+'-001'
    command=f'/workspace/run070-venv/bin/python {root}/15_transfer.py seal --worker {args.worker} --tag 001; code=$?; printf "%s\\n" "$code" > {prefix}.exit'
    # Refuse to overwrite an archive or a previous infrastructure invocation.
    check=f'test ! -e {root}/transfer/{args.worker}-001.tar.gz && test ! -e {prefix}.pid'
    remote.execute(client,check)
    output=remote.execute(client,f'nohup setsid bash -c {shlex.quote(command)} > {prefix}.log 2>&1 < /dev/null & echo $! > {prefix}.pid; cat {prefix}.pid')
    receipt=dict(status='completed_worker_seal_started',worker=args.worker,role=args.role,pid=int(output.strip()),pod_id=lease['pod']['id'],tag='001')
    (RUN/f'prelaunch/seal-started-{args.worker}-001.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8');print(json.dumps(receipt),flush=True)
finally:client.close()
