"""One read-only snapshot of this run's three owned Pods; no polling loop."""
import argparse
import importlib.util
import json
import sys
from datetime import datetime,timezone
from pathlib import Path

RUN=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run070_remote_status',RUN/'10_remote.py')
remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
parser=argparse.ArgumentParser();parser.add_argument('--role',choices=('training-a','training-b','latency'),required=True)
args=parser.parse_args()
root='/workspace/run070-inference' if args.role=='latency' else remote.REMOTE+'/runs/'+RUN.name
payload='''
import json,os,shutil,subprocess,time
from pathlib import Path
from statistics import median
root=Path(ROOT)
control=Path('/workspace/run070-control')
r={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'role':ROLE,'control_files':[p.name for p in control.glob('*') if p.is_file()]}
if (control/'pipeline.exit').exists():r['pipeline_exit']=(control/'pipeline.exit').read_text().strip()
if (control/'pipeline.log').exists():r['pipeline_log_tail']=(control/'pipeline.log').read_text(errors='replace')[-1200:]
if (control/'prefetch.log').exists():r['prefetch_log_tail']=(control/'prefetch.log').read_text(errors='replace')[-1000:]
r['seals']={p.name:dict(exit=(p.with_suffix('.exit').read_text().strip() if p.with_suffix('.exit').exists() else None),log_tail=p.read_text(errors='replace')[-700:]) for p in control.glob('seal-*.log')}
r['free_workspace_bytes']=shutil.disk_usage('/workspace').free
p=subprocess.run(['nvidia-smi','--query-gpu=name,uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
r['gpu']=p.stdout.strip().splitlines()
r['partial_inputs']={str(p):p.stat().st_size for p in [Path('/workspace/references-003.tar'),Path('/workspace/run070-source.bundle'),Path('/workspace/sparsity-spillover/data/tokenized/minipile-pythia-14m-full/train/tokens.int32.bin')] if p.exists()}
r['preflights']=[]
for path in (root/'prelaunch').glob('remote-preflight-*.json'):
    try:
        row=json.loads(path.read_text());r['preflights'].append({k:row.get(k) for k in ('worker','status','median_boundary_seconds','peak_reserved_bytes','total_memory_bytes','gpu')})
    except json.JSONDecodeError:pass
r['training']=[]
r['workers']={p.parent.name:json.loads(p.read_text()) for p in (root/'artifacts/workers').glob('*/progress.json')}
r['completed_metrics']={}
for path in (root/'artifacts/attempts').glob('*/metrics.json'):
    metric=json.loads(path.read_text());worker=metric['condition']['id']
    if r['workers'].get(worker,{}).get('status')=='completed':
        logical=json.loads((path.parent/'diagnostics/logical_products.json').read_text())
        r['completed_metrics'][worker]={'validation_loss':metric['validation']['final']['loss'],'R_model':logical['measured']['R_model']}
for path in (root/'artifacts/attempts').glob('*/events.jsonl'):
    rows=[]
    for line in path.read_text().splitlines():
        try:
            row=json.loads(line)
            if row.get('event')=='train':rows.append(row)
        except json.JSONDecodeError:pass
    if rows:
        last=rows[-1];item={k:last.get(k) for k in ('worker_id','step','task_loss','tokens_per_second','step_wall_seconds','elapsed_seconds','optimizer_step_skipped')}
        item.update(attempt=path.parent.name,remaining_training_seconds=(712-last['step'])*median(x['step_wall_seconds'] for x in rows[-30:]),seconds_since_write=time.time()-path.stat().st_mtime)
        r['training'].append(item)
for folder in ('preflight','training'):
    logs=list(control.glob(folder+'-*.log'))
    r[folder+'_log_tails']={p.name:p.read_text(errors='replace')[-300:] for p in logs}
r['queue']=json.loads((root/'runtime/queue-status.json').read_text()) if (root/'runtime/queue-status.json').exists() else None
if (root/'runtime/precompile.log').exists():r['precompile_log_tail']=(root/'runtime/precompile.log').read_text(errors='replace')[-500:]
if ROLE=='latency':
    cache=Path('/tmp/run070-uv-cache')
    r['uv_cache_bytes']=sum(p.stat().st_size for p in cache.rglob('*') if p.is_file()) if cache.exists() else None
    r['triton_cache']=[]
    for directory in cache.rglob('triton'):
        if directory.is_dir():
            files=[p for p in directory.rglob('*') if p.is_file()]
            r['triton_cache'].append(dict(path=str(directory),bytes=sum(p.stat().st_size for p in files),newest_file_age_seconds=min((time.time()-p.stat().st_mtime for p in files),default=None)))
    verification=root/'runtime/vendor-setup-verification.json'
    r['environment_verification']=json.loads(verification.read_text()) if verification.exists() else None
r['latency_progress']={p.parent.name:p.read_text(errors='replace')[-500:] for p in (root/'artifacts/attempts').glob('*/events.jsonl')}
r['latency_leaves']={}
for path in (root/'artifacts/attempts').glob('*/result.json'):
    leaf=json.loads(path.read_text())
    r['latency_leaves'][path.parent.name]={k:leaf.get(k) for k in ('status','qualified','elapsed_seconds','error','loss')}
r['latency_status']={p.parent.name:json.loads(p.read_text()) for p in (root/'artifacts/attempts').glob('*/status.json')}
print(json.dumps(r))
'''.replace('ROOT',repr(root)).replace('ROLE',repr(args.role))
client,lease=remote.connect(args.role)
try:
    data=json.loads(remote.execute(client,"python3 - <<'PY'\n"+payload+"\nPY",timeout=45))
finally:client.close()
data['pod_id']=lease['pod']['id'];data['lease_remaining_seconds']=lease['deadline_epoch']-datetime.now(timezone.utc).timestamp()
directory=RUN/'prelaunch/monitoring';directory.mkdir(exist_ok=True)
(directory/(args.role+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')).write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
print(json.dumps(data))
