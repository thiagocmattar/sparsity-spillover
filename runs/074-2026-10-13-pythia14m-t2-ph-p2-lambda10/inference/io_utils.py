"""Small run-local identity and atomic JSON helpers."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parent
REPO = RUN.parents[2]
ARCHIVE = Path(os.environ.get('RUN074_ARCHIVE', str(RUN/'archive/root')))


def fs(path):
    """Extended Windows paths only at the filesystem boundary; identities stay portable."""
    path = Path(path).absolute()
    return Path('\\\\?\\' + str(path)) if os.name == 'nt' and not str(path).startswith('\\\\?\\') else path


def read(path):
    return json.loads(fs(path).read_text(encoding='utf-8'))


def write(path, value):
    path = fs(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with fs(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def record(path, root=RUN):
    path = Path(path).resolve()
    if not fs(path).is_file() or fs(path).is_symlink():
        raise ValueError(f'Regular file required: {path}')
    return {'path': path.relative_to(Path(root).resolve()).as_posix(),
            'bytes': fs(path).stat().st_size, 'sha256': sha(path)}


def verify(row, root=RUN):
    root = Path(root).resolve()
    path = (root/row['path']).resolve()
    if not path.is_relative_to(root) or record(path, root) != row:
        raise ValueError(f'Identity mismatch: {row["path"]}')
    return path


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def archived_run(number):
    paths = list((ARCHIVE/'runs').glob(f'{number:03d}-*'))
    if len(paths) != 1:
        raise ValueError(f'Expected one archived Run{number}')
    return paths[0]


def checkpoint_map(job):
    rows = job['checkpoints']
    mapped = {row['benchmark_key']: row for row in rows}
    if len(mapped) != len(rows) or set(mapped) != {'ph','p2','ph_ol1','p2_ol1','base'}:
        raise ValueError('One L1N Ph/P2 pair, same-lambda OL1 pair and Base required')
    if job['kappa'] != 0 or job['pressure_weight'] <= 0:
        raise ValueError('Invalid lambda job')
    for key, row in mapped.items():
        if key == 'base':
            if row['family'] != 'Base':
                raise ValueError('Base identity differs')
            continue
        expected_sites = ['h'] if key.startswith('ph') else ['h','z']
        condition = row['source_condition']
        expected_weight = job['pressure_weight']
        expected_method = 'orthogonal_l1' if key.endswith('_ol1') else 'l1_naive'
        if condition.get('gate_threshold') != 0 or condition['pressure_sites'] != expected_sites:
            raise ValueError('Gate/pressure sites differ')
        expected_budget = 1.0 if expected_method == 'orthogonal_l1' else None
        if (condition['pressure_method'] != expected_method or
                condition['pressure_weight'] != expected_weight or condition['step_budget'] != expected_budget):
            raise ValueError('Pressure method/lambda/budget differs')
    return mapped
