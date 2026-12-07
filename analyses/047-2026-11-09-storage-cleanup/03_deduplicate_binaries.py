"""Share byte-identical immutable research binaries using NTFS hard links.

All scientific paths and contents remain available. Different training steps
are never combined unless full SHA-256 matches. Changes are atomic and journaled.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat as stat_flags
import time

ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path(__file__).resolve().parent
WORK = AUDIT / 'working'
spec = importlib.util.spec_from_file_location('storage_inventory', AUDIT / '01_inventory.py')
inventory_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory_module)


def path_for(rel):
    normal = (ROOT / rel).resolve()
    if not normal.is_relative_to(ROOT) or normal == ROOT:
        raise ValueError(rel)
    return Path(chr(92) * 2 + '?' + chr(92) + str(normal))


def signature(stat):
    return stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino


def main():
    started = time.monotonic()
    before_disk = shutil.disk_usage(ROOT)._asdict()
    rows = json.loads((WORK / 'before.json').read_text())['files']
    cache_path = WORK / 'hash-cache.json'
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    groups = defaultdict(list)
    for row in rows:
        parts = row['path'].split('/')
        if (row['bytes'] < 1024**2 or row['tracked']
                or parts[0] not in ('runs', 'data', 'tmp', '.tmp')
                or not row['path'].endswith(('.safetensors', '.pt', '.bin', '.npy', '.npz'))):
            continue
        path = path_for(row['path'])
        if not path.is_file() or path.is_symlink():
            continue
        stat = path.stat()
        with path.open('rb') as stream:
            first = stream.read(65536)
            stream.seek(max(0, stat.st_size - 65536))
            last = stream.read(65536)
        quick = hashlib.sha256(first + last).hexdigest()
        row = dict(row, signature=signature(stat))
        groups[(stat.st_size, quick)].append(row)
    candidates = [group for group in groups.values()
                  if len({tuple(row['signature'][2:]) for row in group}) > 1]
    print(json.dumps({'stage': 'candidate_groups', 'groups': len(candidates),
                      'files': sum(map(len, candidates))}), flush=True)
    journal = AUDIT / 'binary-deduplication.jsonl'
    replacements = 0
    recovered = 0
    inode_hashes = {}
    for group_number, group in enumerate(candidates, 1):
        full = defaultdict(list)
        for row in group:
            path = path_for(row['path'])
            stat = path.stat()
            if signature(stat) != tuple(row['signature']):
                raise RuntimeError('File changed during deduplication planning')
            key = f"{row['path']}:{stat.st_size}:{stat.st_mtime_ns}"
            identity = (stat.st_dev, stat.st_ino)
            if identity in inode_hashes:
                cache[key] = inode_hashes[identity]
            if key not in cache:
                with path.open('rb') as stream:
                    cache[key] = hashlib.file_digest(stream, 'sha256').hexdigest()
                if signature(path.stat()) != signature(stat):
                    raise RuntimeError('File changed during hashing')
            inode_hashes[identity] = cache[key]
            full[cache[key]].append(row)
        for sha, equal in full.items():
            equal.sort(key=lambda row: (
                0 if row['path'].startswith('data/') else
                1 if len(row['path'].split('/')) == 8 and '/artifacts/attempts/' in row['path'] else
                2 if row['path'].startswith('runs/') else 3,
                len(row['path']), row['path']))
            source = equal[0]
            source_path = path_for(source['path'])
            for row in equal[1:]:
                target = path_for(row['path'])
                source_stat = source_path.stat()
                target_stat = target.stat()
                if (source_stat.st_dev, source_stat.st_ino) == (target_stat.st_dev, target_stat.st_ino):
                    continue
                if (signature(source_stat) != tuple(source['signature'])
                        or signature(target_stat) != tuple(row['signature'])):
                    raise RuntimeError('A candidate changed before atomic replacement')
                if not target_stat.st_mode & stat_flags.S_IWRITE:
                    # Respect existing read-only targets; never weaken protection.
                    continue
                os.chmod(source_path, stat_flags.S_IREAD)
                temporary = target.with_name(target.name + f'.cleanup-link-{os.getpid()}')
                if temporary.exists():
                    raise RuntimeError('Unexpected existing temporary link')
                old_allocated = inventory_module.allocated(target)
                os.link(source_path, temporary)
                try:
                    if not os.path.samefile(source_path, temporary):
                        raise RuntimeError('Hard-link creation did not preserve identity')
                    os.replace(temporary, target)
                finally:
                    if temporary.exists():
                        temporary.unlink()
                if not os.path.samefile(source_path, target) or target.stat().st_size != source_stat.st_size:
                    raise RuntimeError('Replacement verification failed')
                freed = old_allocated if target_stat.st_nlink == 1 else 0
                record = {'path': row['path'], 'shared_with': source['path'],
                          'bytes': target_stat.st_size, 'sha256': sha,
                          'old_allocated': old_allocated, 'estimated_freed': freed,
                          'original_mtime_ns': target_stat.st_mtime_ns,
                          'source_mtime_ns': source_stat.st_mtime_ns,
                          'original_inode': target_stat.st_ino,
                          'shared_inode': target.stat().st_ino,
                          'shared_file_read_only': True}
                with journal.open('a', encoding='utf-8') as out:
                    out.write(json.dumps(record) + '\n')
                replacements += 1
                recovered += freed
        print(json.dumps({'stage': 'deduplicating', 'group': group_number,
                          'total_groups': len(candidates), 'replacements': replacements,
                          'estimated_freed_GiB': recovered / 2**30}), flush=True)
        cache_path.write_text(json.dumps(cache), encoding='utf-8')
    result = {'replacements': replacements, 'estimated_freed': recovered,
              'disk_before': before_disk, 'disk_after': shutil.disk_usage(ROOT)._asdict(),
              'seconds': round(time.monotonic() - started, 2)}
    (AUDIT / 'binary-deduplication-summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
