"""Reconcile every baseline path with removals and verify retained evidence."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path(__file__).resolve().parent


def read_lines(name):
    path = AUDIT / name
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def local(rel):
    normal = (ROOT / rel).resolve()
    assert normal.is_relative_to(ROOT)
    return Path(chr(92) * 2 + '?' + chr(92) + str(normal))


def main():
    before = json.loads((AUDIT / 'working/before.json').read_text())
    after = json.loads((AUDIT / 'working/after.json').read_text())
    indexed = {row['path']: row for row in after['files']}
    removed = {}
    for name in ('initial-removed.json', 'bundles-removed.json', 'transfer-chunks-removed.json'):
        for row in json.loads((AUDIT / name).read_text(encoding='utf-8-sig'))['files']:
            removed[row['path']] = row
    archive_removals = read_lines('archives-removed.jsonl')
    for row in archive_removals:
        assert row['path'] not in removed
        removed[row['path']] = row
    duplicates = read_lines('binary-deduplication.jsonl')
    changed_paths = {row['path'] for row in duplicates}
    problems = []
    unchanged = 0
    checkpoint_files = 0
    for row in before['files']:
        name = row['path']
        if name.startswith(('.git/', 'analyses/047-2026-11-09-storage-cleanup/')):
            continue
        if name in removed:
            if name in indexed or local(name).exists():
                problems.append([name, 'recorded removal still present'])
            continue
        present = indexed.get(name)
        if present is None:
            problems.append([name, 'unexpectedly missing'])
        elif present['bytes'] != row['bytes']:
            problems.append([name, 'size changed'])
        elif name not in changed_paths and present['mtime_ns'] != row['mtime_ns']:
            problems.append([name, 'unexpected modification time change'])
        else:
            unchanged += 1
        if '/checkpoints/' in name and name.endswith(('.safetensors', '.pt')):
            checkpoint_files += 1
    source_hashes = {}
    for row in duplicates:
        source = local(row['shared_with'])
        target = local(row['path'])
        assert os.path.samefile(source, target), row['path']
        assert target.stat().st_size == row['bytes']
        assert not target.stat().st_mode & 0o200, row['path']
        if row['shared_with'] not in source_hashes:
            with source.open('rb') as stream:
                source_hashes[row['shared_with']] = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert source_hashes[row['shared_with']] == row['sha256'], row['path']
    archive_index = {row['path']: row for row in read_lines('archive-verification.jsonl')}
    payload_references = 0
    for removal in archive_removals:
        row = archive_index[removal['path']]
        assert row['ready_for_removal']
        for key, hash_key in (('retained_archive', 'retained_sha256'), ('member_inventory', 'member_inventory_sha256')):
            with local(row[key]).open('rb') as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == row[hash_key]
        with gzip.open(local(row['member_inventory']), 'rt', encoding='utf-8') as stream:
            for line in stream:
                member = json.loads(line)
                if 'retained_file' in member:
                    assert local(member['retained_file']).stat().st_size == member['bytes']
                    payload_references += 1
    result = {'passed': not problems, 'problems': problems,
              'baseline_paths_preserved': unchanged,
              'baseline_checkpoint_files_preserved': checkpoint_files,
              'recorded_removed_files': len(removed),
              'hard_link_paths_verified': len(duplicates),
              'hard_link_sources_rehashed': len(source_hashes),
              'removed_archives_with_verified_preservation': len(archive_removals),
              'retained_payload_references_checked': payload_references,
              'final_scan_errors': after['errors']}
    assert not after['errors'], after['errors']
    (AUDIT / 'retention-verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    if problems:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
