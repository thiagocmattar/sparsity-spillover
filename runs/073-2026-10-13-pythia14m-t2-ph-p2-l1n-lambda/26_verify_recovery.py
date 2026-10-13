"""Verify the eight completed conditions and retain the interrupted originals."""
import hashlib
import importlib.util
import json

from run_config import RUN_DIR as RUN, condition_specs, load_config, write_json


def main():
    config = load_config()
    spec = importlib.util.spec_from_file_location('run073_closeout_verify', RUN / '03_verify.py')
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    selected, excluded = [], []
    for path in sorted((RUN / 'artifacts/attempts').glob('*')):
        manifest = json.loads((path / 'manifest.json').read_text())
        if manifest['status'] == 'completed':
            selected.append((path, manifest))
        else:
            excluded.append(path)
    expected = sorted(row['id'] for row in condition_specs(config))
    ids = [verifier.verify_attempt(path, config) for path, _ in selected]
    if sorted(ids) != expected:
        raise ValueError('Exactly one completed attempt per approved condition is required')
    origins = []
    for path, manifest in selected:
        recovery = manifest.get('infrastructure_recovery')
        if recovery is None:
            continue
        origin = RUN / recovery['source_attempt']
        if origin not in excluded:
            raise ValueError('Interrupted origin must remain present outside the selected cohort')
        inventory = json.loads((path / 'recovery/origin_inventory.json').read_text())
        if inventory['total_bytes'] != sum(row['bytes'] for row in inventory['files']):
            raise ValueError('Origin inventory total differs')
        for row in inventory['files']:
            source = origin / row['path']
            if not source.resolve().is_relative_to(origin.resolve()):
                raise ValueError('Origin inventory path is outside its attempt')
            with source.open('rb') as handle:
                sha = hashlib.file_digest(handle, 'sha256').hexdigest()
            if source.stat().st_size != row['bytes'] or sha != row['sha256']:
                raise ValueError(f'Interrupted origin changed: {source}')
        events = [json.loads(line) for line in (path / 'events.jsonl').read_text().splitlines()]
        origin_events = [json.loads(line) for line in (origin / 'events.jsonl').read_text().splitlines()]
        def prefix(rows):
            return [row for row in rows if row.get('event') == 'train'
                    and row['step'] <= recovery['restored_step']]
        if prefix(events) != prefix(origin_events):
            raise ValueError('Inherited scientific trajectory differs from the interrupted origin')
        resumes = [row for row in events if row.get('event') == 'infrastructure_resume']
        if len(resumes) != 1 or resumes[0]['step'] != recovery['restored_step']:
            raise ValueError('Missing unique recovery boundary')
        origins.append(dict(attempt=origin.name, files=len(inventory['files']),
                            restored_step=recovery['restored_step']))
    if sorted(row['attempt'] for row in origins) != sorted(path.name for path in excluded):
        raise ValueError('Every excluded attempt must be an inventoried recovery origin')
    result = dict(status='verified', condition_count=len(ids), conditions=ids,
                  selected_attempts=[path.name for path, _ in selected],
                  retained_interrupted_origins=origins,
                  measurement_boundary='712 consecutive successful updates per selected condition; original discarded suffixes excluded')
    write_json(RUN / 'artifacts/verification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
