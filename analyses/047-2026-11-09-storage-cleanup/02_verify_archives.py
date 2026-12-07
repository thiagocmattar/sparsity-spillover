"""Preserve archive-only evidence and prepare verified transport deletions.

This does not delete source archives. Every regular member is SHA-256 matched
to a retained file, or copied into a smaller retained archive. Links and all
small historical files are retained. No archive member is extracted to disk.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path(__file__).resolve().parent
WORK = AUDIT / 'working'
DETAIL = AUDIT / 'retained-archive-metadata'
MIB = 1024**2
PREFIX = 65536
ARCHIVE_SUFFIXES = ('.tar', '.tar.gz', '.tgz', '.zip', '.bundle')


def checked(rel: str) -> Path:
    path = (ROOT / rel).resolve()
    if not path.is_relative_to(ROOT) or path == ROOT:
        raise ValueError(f'Outside workspace: {rel}')
    # The historical retrieval trees exceed Windows' legacy 260-character limit.
    return Path(chr(92) * 2 + '?' + chr(92) + str(path))


def emit(record: dict) -> None:
    with (AUDIT / 'archive-verification.jsonl').open('a', encoding='utf-8') as out:
        out.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)


class HashedReader:
    def __init__(self, first: bytes, stream):
        self.first = first
        self.stream = stream
        self.hash = hashlib.sha256()
        self.count = 0

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = 8 * MIB
        data = self.first[:size]
        self.first = self.first[len(data):]
        if len(data) < size:
            data += self.stream.read(size - len(data))
        self.hash.update(data)
        self.count += len(data)
        return data


def members(path: Path):
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                info = tarfile.TarInfo(item.filename)
                info.mode = (item.external_attr >> 16) & 0o777
                if item.is_dir():
                    info.type = tarfile.DIRTYPE
                    yield info, None
                else:
                    info.size = item.file_size
                    with archive.open(item) as stream:
                        yield info, stream
    else:
        with tarfile.open(path, 'r|*', bufsize=1024 * 1024) as archive:
            for item in archive:
                yield item, archive.extractfile(item) if item.isfile() else None
            # Some failed transfers have a zero header followed by unparsed data.
            # Do not silently discard a nonzero tail after the tar end marker.
            while tail := archive.fileobj.read(8 * MIB):
                if any(tail):
                    raise tarfile.ReadError('Nonzero data after tar end marker')


def owner(rel: str) -> Path:
    parts = rel.split('/')
    if parts[0] == 'runs':
        return ROOT / parts[0] / parts[1]
    match = re.search(r'run(\d{3})', rel)
    if match:
        found = list((ROOT / 'runs').glob(match[1] + '-*'))
        if len(found) == 1:
            return found[0]
    return AUDIT


def main() -> None:
    WORK.mkdir(exist_ok=True)
    DETAIL.mkdir(exist_ok=True)
    inventory = json.loads((WORK / 'before.json').read_text())['files']
    eligible = [row for row in inventory if row['bytes'] >= MIB
                and not row['path'].split('/')[0].startswith('.')
                and row['path'].split('/')[0] not in ('tmp', 'analyses')
                and not row['path'].endswith(ARCHIVE_SUFFIXES)]
    # Prefer authoritative run artifacts and the pinned token cache.
    eligible.sort(key=lambda row: (
        0 if '/artifacts/attempts/' in row['path'] else 1,
        len(row['path']), row['path']))
    index = defaultdict(list)
    for row in eligible:
        path = checked(row['path'])
        with path.open('rb') as stream:
            prefix_hash = hashlib.sha256(stream.read(PREFIX)).hexdigest()
        index[(row['bytes'], prefix_hash)].append(row)
    cache_path = WORK / 'hash-cache.json'
    hashes = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    def local_hash(row):
        path = checked(row['path'])
        before = path.stat()
        key = f"{row['path']}:{before.st_size}:{before.st_mtime_ns}"
        if key not in hashes:
            with path.open('rb') as stream:
                hashes[key] = hashlib.file_digest(stream, 'sha256').hexdigest()
            after = path.stat()
            if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
                raise RuntimeError(f'Changed while hashing: {path}')
        return hashes[key]

    done = set()
    journal = AUDIT / 'archive-verification.jsonl'
    if journal.exists():
        done = {json.loads(line)['path'] for line in journal.read_text().splitlines()}
    exception_journal = AUDIT / 'archive-exceptions.jsonl'
    if exception_journal.exists():
        done.update(json.loads(line)['path'] for line in exception_journal.read_text().splitlines())
    archives = sorted((row for row in inventory
                       if row['bytes'] >= 16 * MIB and not row['tracked']
                       and row['path'].endswith(('.tar', '.tar.gz', '.tgz', '.zip'))
                       and row['path'] not in done),
                      key=lambda row: row['bytes'], reverse=True)
    if os.environ.get('CLEANUP_ARCHIVE_LIMIT'):
        archives = archives[:int(os.environ['CLEANUP_ARCHIVE_LIMIT'])]
    print(json.dumps({'stage': 'indexed', 'archives': len(archives),
                      'candidate_files': len(eligible)}), flush=True)
    for position, row in enumerate(archives, 1):
        try:
            path = checked(row['path'])
            if not path.is_file():
                continue
            started = time.monotonic()
            before = path.stat()
            identity = hashlib.sha256(row['path'].encode()).hexdigest()[:16]
            destination = owner(row['path']) / 'retained-transfer-metadata' / '2026-11-09'
            destination.mkdir(parents=True, exist_ok=True)
            retained = destination / f'{identity}.tar.gz'
            proof = DETAIL / f'{identity}.members.jsonl.gz'
            pending = {}
            counts = defaultdict(int)
            print(json.dumps({'stage': 'verifying', 'position': position,
                              'total': len(archives), 'path': row['path']}), flush=True)
            with tarfile.open(retained, 'w:gz', compresslevel=6) as out, gzip.open(proof, 'wt', encoding='utf-8') as detail:
                def save_record(record):
                    detail.write(json.dumps(record) + '\n')

                for number, (item, stream) in enumerate(members(path)):
                    counts['members'] += 1
                    if not item.isfile():
                        out.addfile(copy.copy(item))
                        save_record({'member': item.name, 'type': item.type.decode('ascii', errors='replace'),
                                     'link': item.linkname, 'retained_in': str(retained.relative_to(ROOT))})
                        continue
                    counts['regular_members'] += 1
                    counts['payload_bytes'] += item.size
                    first = stream.read(min(PREFIX, item.size))
                    candidates = index.get((item.size, hashlib.sha256(first).hexdigest()), []) if item.size >= MIB else []
                    reader = HashedReader(first, stream)
                    if not candidates:
                        out.addfile(copy.copy(item), reader)
                        if reader.count != item.size:
                            raise RuntimeError(f'Truncated member: {item.name}')
                        counts['preserved_members'] += 1
                        counts['preserved_bytes'] += item.size
                        save_record({'member': item.name, 'bytes': item.size, 'sha256': reader.hash.hexdigest(),
                                     'retained_in': str(retained.relative_to(ROOT))})
                        continue
                    while reader.read(8 * MIB):
                        pass
                    if reader.count != item.size:
                        raise RuntimeError(f'Truncated member: {item.name}')
                    sha = reader.hash.hexdigest()
                    match = next((candidate for candidate in candidates if local_hash(candidate) == sha), None)
                    if match:
                        counts['matched_members'] += 1
                        counts['matched_bytes'] += item.size
                        save_record({'member': item.name, 'bytes': item.size, 'sha256': sha,
                                     'retained_file': match['path']})
                    else:
                        pending[number] = (item.name, item.size, sha)
                # A shared prefix is only a candidate. Unmatched full hashes are
                # preserved in a second sequential pass, never discarded.
                if pending:
                    for number, (item, stream) in enumerate(members(path)):
                        if number not in pending:
                            continue
                        expected_name, expected_size, expected_sha = pending[number]
                        reader = HashedReader(b'', stream)
                        out.addfile(copy.copy(item), reader)
                        if (item.name, reader.count, reader.hash.hexdigest()) != (expected_name, expected_size, expected_sha):
                            raise RuntimeError('Archive changed between passes')
                        counts['preserved_members'] += 1
                        counts['preserved_bytes'] += item.size
                        save_record({'member': item.name, 'bytes': item.size, 'sha256': expected_sha,
                                     'retained_in': str(retained.relative_to(ROOT))})
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError('Source archive changed')
            # Re-open the newly written evidence and verify every copied member.
            expected = defaultdict(list)
            with gzip.open(proof, 'rt', encoding='utf-8') as stream:
                for line in stream:
                    record = json.loads(line)
                    if 'retained_in' in record and 'sha256' in record:
                        expected[record['member']].append(record['sha256'])
            verified = 0
            for item, stream in members(retained):
                if item.isfile():
                    sha = hashlib.file_digest(stream, 'sha256').hexdigest()
                    if not expected[item.name] or sha != expected[item.name].pop(0):
                        raise RuntimeError(f'Preservation verification failed: {item.name}')
                    verified += 1
            if verified != counts['preserved_members'] or any(expected.values()):
                raise RuntimeError('Incomplete retained archive verification')
            with retained.open('rb') as stream:
                retained_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
            with proof.open('rb') as stream:
                proof_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
            ready = (counts['regular_members'] > 0
                     and row['allocated'] - retained.stat().st_size - proof.stat().st_size > 16 * MIB)
            record = {'path': row['path'], 'bytes': before.st_size, 'allocated': row['allocated'],
                      'mtime_ns': before.st_mtime_ns, 'ready_for_removal': ready,
                      'retained_archive': str(retained.relative_to(ROOT)).replace('\\', '/'),
                      'retained_bytes': retained.stat().st_size, 'retained_sha256': retained_sha,
                      'member_inventory': str(proof.relative_to(ROOT)).replace('\\', '/'),
                      'member_inventory_sha256': proof_sha, 'counts': dict(counts),
                      'seconds': round(time.monotonic() - started, 2)}
            emit(record)
            cache_path.write_text(json.dumps(hashes), encoding='utf-8')
        except (OSError, tarfile.TarError, zipfile.BadZipFile, RuntimeError) as error:
            record = {'path': row['path'], 'bytes': row['bytes'],
                      'allocated': row['allocated'], 'reason': str(error),
                      'disposition': 'Original retained; not authorized for removal by verification'}
            with exception_journal.open('a', encoding='utf-8') as log:
                log.write(json.dumps(record) + '\n')
            print(json.dumps({'stage': 'retained_unverified', **record}), flush=True)


if __name__ == '__main__':
    main()
