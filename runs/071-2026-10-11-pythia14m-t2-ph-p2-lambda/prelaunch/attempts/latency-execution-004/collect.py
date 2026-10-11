"""Collect the frozen benchmark protocol even when numerical qualification fails.
Exit success means complete evidence collection, not qualification.
"""
import argparse,json,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--deadline-epoch',type=float,required=True);a=p.parse_args()
sys.path.insert(0,str(a.root))
from io_utils import RUN,read,write,record
cfg=read(RUN/'config.json');done=[];failed=[];started=time.monotonic()
def leaf(token,replicate,smoke):
    name=f'smoke-{token}-001' if smoke else f'lambda-{token}-r{replicate}-001'
    dest=RUN/'artifacts/attempts'/name
    if smoke and dest.exists():
        result=read(dest/'result.json')
    else:
        if time.time()+cfg['leaf_timeout_seconds']+cfg['retrieval_reserve_seconds']>=a.deadline_epoch:
            raise RuntimeError('Original deadline reserve reached')
        write(RUN/'runtime/queue-status.json',dict(stage='smoke' if smoke else 'benchmark',attempt=name,completed=done,qualification_failed=failed,pending=[t for t in cfg['lambda_tokens'] if not all(f'lambda-{t}-r{i}-001' in done for i in range(1,4))]))
        cmd=[sys.executable,'-u',str(RUN/'02b_benchmark_hz.py'),'--job',f'provenance/jobs/lambda-{token}.json','--replicate',str(replicate),'--attempt',name]+(['--smoke'] if smoke else [])
        with (RUN/'runtime'/f'{name}.log').open('x') as log:
            call=subprocess.run(cmd,timeout=cfg['leaf_timeout_seconds'],stdout=log,stderr=subprocess.STDOUT)
        result=read(dest/'result.json')
        if call.returncode!=(0 if result.get('qualified') else 1):raise RuntimeError('Unexpected process return code')
    if result['status']!='complete':raise RuntimeError(f'Execution failure: {name}')
    expected=8 if smoke else 338
    if set(result['quality'])!={'ph','p2','ph_l1','p2_l1','base'} or any(q['blocks']!=expected or q['prediction_tokens']!=expected*2047 for q in result['quality'].values()):
        raise RuntimeError('Incomplete validation coverage')
    if not all(q['pass']['native'] and q['pass']['native_graph'] for q in result['quality'].values()):raise RuntimeError('Native execution unqualified')
    print(json.dumps(dict(attempt=name,status='complete',qualified=result['qualified'],elapsed_seconds=result['elapsed_seconds'])),flush=True)
    return name,result
for token in cfg['lambda_tokens']:
    subprocess.run([sys.executable,str(RUN/'01_prepare.py'),'verify','--job',f'provenance/jobs/lambda-{token}.json'],check=True)
    leaf(token,1,True)
    for replicate in range(1,cfg['process_replicates']+1):
        name,result=leaf(token,replicate,False);done.append(name)
        if not result['qualified']:failed.append(name)
write(RUN/'runtime/queue-status.json',dict(stage='complete',completed=done,qualification_failed=failed,qualified=not failed,pending=[],elapsed_seconds=time.monotonic()-started,collection_runner=record(Path(__file__),RUN)))
print('All nine frozen full-validation benchmark processes collected; qualification failures retained',flush=True)
