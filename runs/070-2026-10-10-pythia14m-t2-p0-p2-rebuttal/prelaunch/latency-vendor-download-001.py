"""Fetch only byte-identical pinned CUDA wheels from the official vendor mirror."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request

control=Path('/workspace/run070-control');directory=Path('/tmp/run070-vendor-wheels');directory.mkdir(exist_ok=True)
inventory=json.loads((control/'wheel-mirror-inventory-001.json').read_text())
rows=[r for r in inventory['wheels'] if r.get('mirror_matches_pypi')]
if len(rows)!=15:raise ValueError('Exactly fifteen byte-identical CUDA wheels required')
def download(row):
    target=directory/row['filename'];part=target.with_suffix('.whl.part')
    if not target.exists():
        start=time.monotonic()
        with urllib.request.urlopen(row['mirror_url'],timeout=30) as response,part.open('wb') as output:
            while chunk:=response.read(1024**2):output.write(chunk)
        with part.open('rb') as source:digest=hashlib.file_digest(source,'sha256').hexdigest()
        if part.stat().st_size!=row['bytes'] or digest!=row['sha256']:raise ValueError('Vendor wheel differs: '+row['name'])
        part.replace(target)
        print(json.dumps(dict(event='vendor_wheel_verified',name=row['name'],bytes=row['bytes'],seconds=time.monotonic()-start,sha256=digest)),flush=True)
    with target.open('rb') as source:digest=hashlib.file_digest(source,'sha256').hexdigest()
    if target.stat().st_size!=row['bytes'] or digest!=row['sha256']:raise ValueError('Existing wheel differs')
with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(download,rows))
(control/'vendor-wheels-verified.json').write_text(json.dumps(dict(status='hash_verified',wheels=rows),indent=2)+'\n')
(control/'vendor-requirements.txt').write_text('\n'.join(r['name']+'=='+r['version'] for r in rows)+'\n')
