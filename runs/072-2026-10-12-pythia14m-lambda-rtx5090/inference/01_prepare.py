"""Copy verified retained Run071 inputs; never train or modify a checkpoint."""
import argparse
from pathlib import Path
import shutil
import tarfile
from io_utils import RUN, REPO, fs, read, write, record, verify, checkpoint_map

SOURCE = REPO/'runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/inference'
FROZEN_IMPLEMENTATION = ('02b_benchmark_hz.py', 'replay_hz.py', 'hz_adapter.py',
                         '00_precompile_hz.py', '20_analyze.py')


def freeze():
    if (RUN/'artifacts').exists():
        raise ValueError('Freeze before execution; executed inputs are append-only')
    paths = {f'provenance/{n}' for n in ('archive.json', 'candidates.json',
             'pip-freeze.txt', 'wheel-mirrors.json', 'references.json')}
    rows = [r['snapshot'] for r in read(SOURCE/'provenance/archive.json')['files']]
    for token in read(RUN/'config.json')['lambda_tokens']:
        job_path = f'provenance/jobs/lambda-{token}.json'
        job = read(SOURCE/job_path)
        checkpoint_map(job)
        paths.add(job_path)
        rows.append(job['validation'])
        rows.extend(r for cp in job['checkpoints'] for r in cp['files']+cp['provenance'])
    identities = {r['path']: r for r in rows}
    for path in paths:
        identities[path] = record(SOURCE/path, SOURCE)
    for row in identities.values():
        original = verify(row, SOURCE)
        target = RUN/row['path']
        fs(target.parent).mkdir(parents=True, exist_ok=True)
        if fs(target).exists():
            verify(row)
        else:
            shutil.copyfile(fs(original), fs(target))
            verify(row)
    implementation = []
    for name in FROZEN_IMPLEMENTATION:
        expected = record(SOURCE/name, SOURCE)
        verify(expected)
        implementation.append(expected)
    write(RUN/'provenance/input-inventory.json', dict(
        source_root=SOURCE.relative_to(REPO).as_posix(),
        files=sorted(identities.values(), key=lambda r:r['path']),
        frozen_implementation=implementation))
    verify_inputs()


def verify_inputs(job=None):
    inventory = read(RUN/'provenance/input-inventory.json')
    for row in inventory['files']+inventory['frozen_implementation']:
        verify(row)
    cfg = read(RUN/'config.json')
    tokens = cfg['lambda_tokens']
    for token in tokens:
        value = read(RUN/f'provenance/jobs/lambda-{token}.json')
        checkpoint_map(value)
        if str(value['pressure_weight']).rstrip('0').rstrip('.').replace('.', 'p') != token:
            raise ValueError('Job lambda identity differs')
    if job and job not in [f'provenance/jobs/lambda-{t}.json' for t in tokens]:
        raise ValueError('Unknown sealed job')
    print(f'Verified {len(inventory["files"])} input identities and '
          f'{len(inventory["frozen_implementation"])} unchanged implementation files', flush=True)


def bundle(tag):
    if not tag.replace('-', '').isalnum():
        raise ValueError('Simple unique bundle tag required')
    verify_inputs()
    target = RUN/'bundles'/f'inputs-{tag}.tar.gz'
    if target.exists():
        raise FileExistsError(target)
    paths = {RUN/r['path'] for r in read(RUN/'provenance/input-inventory.json')['files']}
    paths |= set(RUN.glob('*.py')) | set(RUN.glob('*.sh'))
    paths |= {RUN/'config.json', RUN/'provenance/input-inventory.json'}
    paths = sorted(paths)
    inventory = dict(files=[record(p) for p in paths], bytes=sum(fs(p).stat().st_size for p in paths))
    fs(target.parent).mkdir(parents=True, exist_ok=True)
    with tarfile.open(fs(target), 'w:gz') as archive:
        for path in paths:
            archive.add(fs(path), arcname=path.relative_to(RUN).as_posix(), recursive=False)
    write(target.with_suffix('.inventory.json'), inventory)
    write(target.with_suffix('.receipt.json'), record(target))
    print(record(target), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('freeze', 'verify', 'bundle'))
    parser.add_argument('--job')
    parser.add_argument('--tag', default='001')
    args = parser.parse_args()
    if args.action == 'freeze':
        freeze()
    elif args.action == 'verify':
        verify_inputs(args.job)
    else:
        bundle(args.tag)
