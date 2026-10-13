"""Fetch pinned CUDA wheels from their byte-identical official vendor mirrors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request


def fetch(row, directory):
    target=directory/row['filename'];part=target.with_suffix('.whl.part')
    start=time.monotonic()
    if not target.exists():
        with urllib.request.urlopen(row['mirror_url'],timeout=30) as response,part.open('wb') as output:
            while chunk:=response.read(1024**2):output.write(chunk)
        verify(part,row)
        part.replace(target)
    verify(target,row)
    print(json.dumps(dict(event='vendor_wheel_verified',name=row['name'],bytes=row['bytes'],
                          seconds=time.monotonic()-start,sha256=row['sha256'])),flush=True)


def verify(path,row):
    with path.open('rb') as source:digest=hashlib.file_digest(source,'sha256').hexdigest()
    if path.stat().st_size!=row['bytes'] or digest!=row['sha256']:
        raise ValueError('Vendor wheel differs: '+row['name'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--inventory',type=Path,required=True)
    parser.add_argument('--directory',type=Path,required=True);args=parser.parse_args()
    rows=json.loads(args.inventory.read_text())['wheels']
    if len(rows)!=15 or not all(r['mirror_matches_pypi'] for r in rows):
        raise ValueError('Exactly fifteen byte-identical CUDA wheels required')
    args.directory.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(lambda r:fetch(r,args.directory),rows))
    (args.directory/'requirements.txt').write_text('\n'.join(r['name']+'=='+r['version'] for r in rows)+'\n')
    (args.directory/'verified.json').write_text(json.dumps(dict(status='hash_verified',wheels=rows),indent=2)+'\n')
