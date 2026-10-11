"""Seal complete evidence without converting failed qualification into a pass."""
import argparse,json,shutil,sys,tarfile
from pathlib import Path
def check_full(result):
    if result['status']!='complete' or result['arguments']['smoke']:raise RuntimeError('Full completed process required')
    if set(result['quality'])!={'ph','p2','ph_l1','p2_l1','base'}:raise RuntimeError('All five checkpoints required')
    for row in result['quality'].values():
        if (row['blocks'],row['prediction_tokens'])!=(338,691886) or not row['pass']['native'] or not row['pass']['native_graph']:
            raise RuntimeError('Full qualified native coverage required')
    computed=all(all(row['pass'].values()) for row in result['quality'].values())
    if computed!=result['qualified']:raise RuntimeError('Qualification flag differs')
def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--tag',default='001');a=p.parse_args()
    sys.path.insert(0,str(a.root))
    from io_utils import RUN,read,write,record
    if not a.tag.isalnum():raise ValueError('Simple tag required')
    cfg=read(RUN/'config.json');q=read(RUN/'runtime/queue-status.json')
    expected={f'lambda-{t}-r{i}-001' for t in cfg['lambda_tokens'] for i in range(1,cfg['process_replicates']+1)}
    if q['stage']!='complete' or len(q['completed'])!=len(expected) or set(q['completed'])!=expected:raise RuntimeError('Exact complete queue required')
    failures=[]
    for name in q['completed']:
        v=read(RUN/'artifacts/attempts'/name/'result.json');check_full(v)
        if not v['qualified']:failures.append(name)
    if failures!=q['qualification_failed'] or q['qualified']!=(not failures):raise RuntimeError('Queue qualification differs')
    control=Path('/workspace/run071-control')
    if (control/'pipeline.exit').read_text().strip()!='0':raise RuntimeError('Terminal collection required')
    terminal=RUN/'runtime/terminal-control';terminal.mkdir(exist_ok=False)
    for path in control.iterdir():
        if path.is_file() and path.suffix!='.pid' and path.name not in ('guard.log','guard-settings.json'):
            shutil.copyfile(path,terminal/path.name)
    paths=[p for f in ('artifacts','runtime','provenance/jobs') for p in (RUN/f).rglob('*') if p.is_file() and p.suffix not in ('.tmp','.pid')]
    inventory=dict(files=[record(p) for p in sorted(paths)],qualification_failed=failures,collection_status='complete',sparse_qualification_status='failed' if failures else 'passed')
    inventory['total_bytes']=sum(v['bytes'] for v in inventory['files'])
    target=RUN/'transfer'/f'latency-{a.tag}.tar.gz';target.parent.mkdir(exist_ok=True)
    if target.exists():raise FileExistsError(target)
    inv=target.with_suffix('.inventory.json');write(inv,inventory)
    with tarfile.open(target,'w:gz',compresslevel=1) as bundle:
        for path in paths+[inv]:bundle.add(path,arcname=path.relative_to(RUN).as_posix(),recursive=False)
    write(target.with_suffix('.receipt.json'),record(target));print(json.dumps(record(target)),flush=True)
if __name__=='__main__':main()
