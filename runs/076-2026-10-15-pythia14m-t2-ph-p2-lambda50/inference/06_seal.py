"""Seal twelve complete processes, including numerical failures, before retrieval."""
import argparse
import tarfile
from io_utils import RUN, fs, read, write, record
from evidence import audit_quality, expected_attempts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', default='001')
    args = parser.parse_args()
    if not args.tag.replace('-', '').isalnum():
        raise ValueError('Simple tag required')
    expected = expected_attempts(read(RUN/'config.json'))
    queue = read(RUN/'runtime/queue-status.json')
    if queue['stage'] != 'complete' or queue['completed'] != expected:
        raise ValueError('Complete unique queue required')
    qualified = []
    for name in expected:
        result = read(RUN/f'artifacts/attempts/{name}/result.json')
        audit_quality(result)
        qualified.append(result['qualified'])
    target = RUN/f'transfer/latency-{args.tag}.tar.gz'
    if target.exists():
        raise FileExistsError(target)
    paths = sorted(p for folder in ('artifacts','runtime') for p in (RUN/folder).rglob('*') if p.is_file())
    inventory = dict(files=[record(p) for p in paths],
        total_bytes=sum(p.stat().st_size for p in paths),
        sparse_qualification_status='passed' if all(qualified) else 'failed')
    inventory_path = target.with_suffix('.inventory.json')
    write(inventory_path, inventory)
    with tarfile.open(fs(target), 'w:gz') as archive:
        for path in paths+[inventory_path]:
            archive.add(fs(path), arcname=path.relative_to(RUN).as_posix(), recursive=False)
    write(target.with_suffix('.receipt.json'), record(target))
    print(record(target), flush=True)


if __name__ == '__main__':
    main()
