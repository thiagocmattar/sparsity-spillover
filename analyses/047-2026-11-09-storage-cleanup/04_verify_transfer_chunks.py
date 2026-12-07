"""Verify obsolete Run019 upload fragments against the retained initialization."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path(__file__).resolve().parent
inventory = json.loads((AUDIT / 'working/before.json').read_text())['files']
source_row = next(row for row in inventory
                  if row['path'].startswith('runs/019-')
                  and row['path'].endswith('/pythia410m-seed1234.safetensors'))
source = ROOT / source_row['path']
records = []
with source.open('rb') as canonical:
    source_sha = hashlib.file_digest(canonical, 'sha256').hexdigest()
    assert source_sha == 'edba25fa7535bef6469228afe7d60db741a1a4ecd6c0c4362989e0b45a8cac51'
    for row in inventory:
        match = re.fullmatch(r'tmp/run019-init-(?:sub)?chunks/init\.part(\d+)(?:\.(\d+))?', row['path'])
        if not match:
            continue
        path = (ROOT / row['path']).resolve()
        assert path.is_relative_to(ROOT) and not path.is_symlink()
        offset = int(match[1]) * 256 * 1024**2 + int(match[2] or 0) * 64 * 1024**2
        canonical.seek(offset)
        with path.open('rb') as fragment:
            remaining = row['bytes']
            sha = hashlib.sha256()
            while remaining:
                part = fragment.read(min(8 * 1024**2, remaining))
                assert part and part == canonical.read(len(part))
                sha.update(part)
                remaining -= len(part)
            assert not fragment.read(1)
        records.append({'path': row['path'], 'bytes': row['bytes'],
                        'allocated': row['allocated'], 'offset': offset,
                        'source': source_row['path'], 'sha256': sha.hexdigest()})
(AUDIT / 'transfer-chunks-verification.json').write_text(
    json.dumps({'source_sha256': source_sha, 'files': records}, indent=2) + '\n')
print(json.dumps({'files': len(records), 'allocated_GiB': sum(r['allocated'] for r in records) / 2**30}))
