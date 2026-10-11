"""Verify the exact pinned wheel and its expanded size for setup ETC."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import zipfile
RUN=Path(__file__).resolve().parents[1]
row=next(r for r in json.loads((RUN/'prelaunch/wheel-mirror-inventory-001.json').read_text())['wheels'] if r['name']=='triton')
target=RUN/'inference/bundles'/row['filename'];start=time.monotonic()
if not target.exists():
    with urllib.request.urlopen(row['pypi_url'],timeout=30) as response,target.open('wb') as output:
        while chunk:=response.read(1024**2):output.write(chunk)
with target.open('rb') as source:digest=hashlib.file_digest(source,'sha256').hexdigest()
if target.stat().st_size!=row['bytes'] or digest!=row['sha256']:raise ValueError('Pinned Triton wheel differs')
with zipfile.ZipFile(target) as wheel:expanded=sum(r.file_size for r in wheel.infolist() if r.filename.startswith('triton/'))
receipt=dict(status='hash_verified',path=target.relative_to(RUN).as_posix(),bytes=row['bytes'],sha256=digest,triton_package_expanded_bytes=expanded,seconds=time.monotonic()-start)
(RUN/'prelaunch/triton-wheel-check-001.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8');print(json.dumps(receipt),flush=True)
