"""Seal completed latency evidence for verified local retrieval before teardown."""
import argparse
from pathlib import Path
import tarfile
import shutil
from io_utils import RUN, read, write, record

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tag',default='001');args=parser.parse_args()
    if not args.tag.isalnum():parser.error('Alphanumeric tag required')
    queue=read(RUN/'runtime/queue-status.json')
    config=read(RUN/'config.json')
    expected={f'lambda-{token}-r{replicate}-001'
              for token in config['lambda_tokens']
              for replicate in range(1,config['process_replicates']+1)}
    if queue['stage']!='complete' or len(queue['completed'])!=len(expected) or set(queue['completed'])!=expected:
        raise RuntimeError('Complete queue required')
    for name in queue['completed']:
        r=read(RUN/'artifacts/attempts'/name/'result.json')
        if r['status']!='complete' or not r['qualified']:raise RuntimeError('Complete qualified leaf required')
    control=Path('/workspace/run071-control')
    if (control/'pipeline.exit').read_text().strip()!='0':raise RuntimeError('Terminal successful pipeline required')
    terminal=RUN/'runtime/terminal-control';terminal.mkdir(exist_ok=False)
    for path in control.iterdir():
        if path.is_file() and path.suffix!='.pid' and path.name not in ('guard.log','guard-settings.json'):
            shutil.copyfile(path,terminal/path.name)
    paths=[p for folder in ('artifacts','runtime','provenance/jobs') for p in (RUN/folder).rglob('*') if p.is_file() and p.suffix not in ('.tmp','.pid')]
    inventory=dict(files=[record(p) for p in sorted(paths)])
    inventory['total_bytes']=sum(r['bytes'] for r in inventory['files'])
    target=RUN/'transfer'/f'latency-{args.tag}.tar.gz';target.parent.mkdir(exist_ok=True)
    if target.exists():raise FileExistsError(target)
    inv=target.with_suffix('.inventory.json');write(inv,inventory)
    with tarfile.open(target,'w:gz',compresslevel=1) as archive:
        for path in paths+[inv]:archive.add(path,arcname=path.relative_to(RUN).as_posix(),recursive=False)
    write(target.with_suffix('.receipt.json'),record(target))
    print(record(target),flush=True)

if __name__=='__main__':main()
