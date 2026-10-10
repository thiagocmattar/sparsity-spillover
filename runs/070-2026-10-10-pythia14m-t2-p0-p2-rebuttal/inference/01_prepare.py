"""Freeze existing kernels/references, then seal one immutable job per threshold."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile
from io_utils import RUN, REPO, fs, read, write, record, verify, sha

TRAIN = RUN.parent
INITIAL = 'ece58512e94ee2f97d17278fe8af4c1abef9c5f7f9dbdd4087e36d7f67d7af57'
SCHEDULE = 'f1755812b4f70806bd137ee900c9338f64c4c2074b6dd8b7661e6bde9b141faa'
KAPPAS = (0., .01, .05, .1, .5)

def token(kappa):
    return f'{float(kappa):g}'.replace('.', 'p')

def copy(source, relative, expected=None):
    target = RUN/relative
    if not target.resolve().is_relative_to(RUN):
        raise ValueError('Unscoped input copy')
    source = Path(source)
    if expected and (fs(source).stat().st_size != expected['bytes'] or sha(source) != expected['sha256']):
        raise ValueError(f'Source differs: {source}')
    fs(target.parent).mkdir(parents=True, exist_ok=True)
    if fs(target).exists():
        if sha(target) != sha(source):
            raise ValueError(f'Refuse to overwrite different input: {relative}')
    else:
        shutil.copyfile(fs(source), fs(target))
    return record(target)

def checkpoint(attempt, identifier, family):
    manifest, metrics = read(attempt/'manifest.json'), read(attempt/'metrics.json')
    if manifest['status'] != 'completed' or manifest['completed_steps'] != 712:
        raise ValueError('Complete step-712 checkpoint required')
    if manifest['initial_parameter_sha256'] != INITIAL or manifest['training_schedule_hash'] != SCHEDULE:
        raise ValueError('Reference initialization/data order differs')
    condition = metrics['condition']
    source = attempt/'checkpoints/step_000712'
    names = ('config.json','model.safetensors','checkpoint_metadata.json','generation_config.json')
    files = [copy(source/name, f'inputs/checkpoints/{identifier}/{name}') for name in names]
    provenance = [copy(attempt/name, f'provenance/originals/{identifier}/{name}')
                  for name in ('manifest.json','config.yaml','metrics.json','diagnostics/logical_products.json')]
    return dict(id=identifier, family=family, dose=float(condition.get('gate_threshold',0)),
        checkpoint=f'inputs/checkpoints/{identifier}', files=files, provenance=provenance,
        source=attempt.relative_to(REPO).as_posix(), source_condition=condition,
        canonical_logical_products=read(attempt/'diagnostics/logical_products.json'),
        canonical_validation_loss=metrics['validation']['final']['loss'],
        final_checkpoint_content_sha256=manifest['checkpoints']['final']['content_sha256'])

def attempts(number):
    folders = list((REPO/'runs').glob(f'{number:03d}-*'))
    if len(folders) != 1:
        raise ValueError(f'Expected one Run{number}')
    return [(p.parent,read(p)) for p in (folders[0]/'artifacts/attempts').glob('*/manifest.json')]

def prepare_references():
    if (RUN/'artifacts/attempts').exists():
        raise ValueError('Freeze references before inference execution')
    base = REPO/'runs/059-2026-10-04-pythia14m-p2-ph-latency'
    archive = read(base/'provenance/archive.json')
    for row in archive['files']:
        item = row['snapshot']
        copy(base/item['path'], item['path'], item)
    write(RUN/'provenance/archive.json', archive)
    for name in ('candidates.json','pip-freeze.txt'):
        copy(base/'provenance'/name, 'provenance/'+name)
    data = REPO/'data/tokenized/minipile-pythia-14m-full/validation'
    metadata = read(data/'metadata.json')
    validation = copy(data/metadata['tokens_path'], 'inputs/validation.int32.bin',
        dict(bytes=metadata['tokens_bytes'],sha256=metadata['tokens_sha256']))
    refs = []
    for kappa in KAPPAS:
        number = 44 if kappa == .5 else 41
        matches = [(p,m) for p,m in attempts(number) if m['status']=='completed'
                   and m.get('condition',{}).get('gate_threshold')==kappa]
        if len(matches) != 1:
            raise ValueError(f'Expected one matched Ph at {kappa}')
        refs.append(checkpoint(matches[0][0],f't2-ph-kappa-{token(kappa)}','T2/Ph'))
    # The recipe-matched Base lives in Run004's retained canonical cohort.
    matches = [(p,m) for p,m in attempts(4) if m['status']=='completed'
               and m.get('condition',{}).get('id')=='gelu-control']
    if len(matches) != 1:
        raise ValueError('Expected one matched Base')
    refs.append(checkpoint(matches[0][0],'base','Base'))
    write(RUN/'provenance/references.json',dict(checkpoints=refs,validation=validation,validation_metadata=metadata))
    print(f'Frozen {len(refs)} references and {len(archive["files"])} source files',flush=True)

def prepare_job(kappa):
    path = RUN/'provenance/jobs'/f'kappa-{token(kappa)}.json'
    if path.exists():
        raise FileExistsError('Use the sealed existing job')
    references = read(RUN/'provenance/references.json')
    rows = []
    for pressure in ('p0','p2'):
        identifier = f't2-{pressure}-kappa-{token(kappa)}'
        matches = [p.parent for p in (TRAIN/'artifacts/attempts').glob('*/manifest.json')
                   if read(p)['status']=='completed' and read(p)['condition']['id']==identifier]
        if len(matches) != 1:
            raise ValueError(f'Exactly one completed {identifier} required')
        # Includes all sealed artifact hashes and scientific checks before inference import.
        import sys, importlib.util
        sys.path.insert(0,str(TRAIN))
        spec=importlib.util.spec_from_file_location('run070_scientific_verify',TRAIN/'03_verify.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        module.verify_attempt(matches[0],module.load_config())
        rows.append(checkpoint(matches[0],identifier,'T2/'+pressure.upper()))
    rows += [r for r in references['checkpoints'] if r['dose']==kappa and r['family']=='T2/Ph']
    if kappa == 0:
        rows += [r for r in references['checkpoints'] if r['family']=='Base']
    job = dict(kappa=kappa, checkpoints=rows, validation=references['validation'],
        validation_metadata=references['validation_metadata'])
    write(path, job)
    print(record(path),flush=True)

def verify_inputs(job=None):
    inputs=read(RUN/(job or 'provenance/references.json'))
    rows=[inputs['validation']]
    rows += [r['snapshot'] for r in read(RUN/'provenance/archive.json')['files']]
    rows += [r for c in inputs['checkpoints'] for r in c['files']+c['provenance']]
    for row in rows:
        verify(row)
    print(f'Verified {len(rows)} identities',flush=True)

def bundle(tag, job=None):
    verify_inputs(job)
    target=RUN/'bundles'/f'{tag}.tar'
    target.parent.mkdir(exist_ok=True)
    if target.exists():raise FileExistsError(target)
    inputs=read(RUN/(job or 'provenance/references.json'))
    paths=[RUN/inputs['validation']['path']]
    paths += [RUN/r['snapshot']['path'] for r in read(RUN/'provenance/archive.json')['files']]
    paths += [RUN/r['path'] for c in inputs['checkpoints'] for r in c['files']+c['provenance']]
    paths += list(RUN.glob('*.py'))+list(RUN.glob('*.sh'))+[RUN/'config.json']+list((RUN/'provenance').glob('*'))
    if job:paths.append(RUN/job)
    paths=sorted(set(p for p in paths if fs(p).is_file()))
    inventory=dict(files=[record(p) for p in paths],bytes=sum(fs(p).stat().st_size for p in paths))
    with tarfile.open(fs(target),'w') as archive:
        for p in paths:archive.add(fs(p),arcname=p.relative_to(RUN).as_posix(),recursive=False)
    write(target.with_suffix('.inventory.json'),inventory)
    write(target.with_suffix('.receipt.json'),record(target))
    print(record(target),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('references','job','verify','bundle'))
    p.add_argument('--kappa',type=float,choices=KAPPAS);p.add_argument('--job');p.add_argument('--tag',default='references-001')
    a=p.parse_args()
    if a.action=='references':prepare_references()
    elif a.action=='job':
        if a.kappa is None:p.error('--kappa required')
        prepare_job(a.kappa)
    elif a.action=='verify':verify_inputs(a.job)
    else:
        if not a.tag.replace('-','').isalnum():p.error('Simple unique tag required')
        bundle(a.tag,a.job)
