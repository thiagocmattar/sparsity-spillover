"""Coverage, pairing and negative-evidence integrity for the approved diagnostic."""
import importlib.util
import json
from copy import deepcopy
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from io_utils import checkpoint_map, module, read
from evidence import audit_quality, timing_modes

reduce = module('run073_timing_reduce', ROOT/'20_analyze.py')
PRIOR = ROOT.parents[1]/'071-2026-10-11-pythia14m-t2-ph-p2-lambda/inference'


def remap(value):
    # Namespace-only conversion of retained negative fixtures, never scientific inputs.
    return json.loads(json.dumps(value).replace('ph_l1','ph_ol1').replace('p2_l1','p2_ol1'))


def fixture():
    return remap(read(PRIOR/'artifacts/attempts/lambda-1p5-r1-001/result.json'))


def test_complete_failed_k050_evidence_is_retained():
    value = fixture()
    modes, failures = audit_quality(value)
    assert not value['qualified'] and modes['ph_native'] and not modes['ph_candidate']
    assert failures['base']['candidate_graph']['failed_blocks'] == 48


@pytest.mark.parametrize('mutation,match', [
    ('qualification','Qualification flag'), ('coverage','coverage'),
    ('duplicate_block','unique numerical'), ('native','Native execution'),
    ('mislabeled_block','mislabeled'), ('smoke','matching smoke')])
def test_invalid_evidence_is_rejected(mutation, match):
    value = fixture()
    if mutation == 'qualification': value['qualified'] = True
    elif mutation == 'coverage': value['quality']['ph']['excluded_tail_tokens'] = 0
    elif mutation == 'duplicate_block': value['quality']['ph']['gates']['candidate_graph'][0]['input_index'] = 1
    elif mutation == 'native': value['quality']['base']['pass']['native_graph'] = False
    elif mutation == 'mislabeled_block': value['quality']['ph']['pass']['candidate_graph'] = True
    else: value['arguments']['smoke'] = True
    with pytest.raises(ValueError, match=match): audit_quality(value)


def test_pairing_uses_input_and_pass_and_rejects_duplicates():
    samples = [dict(mode=m, repeat=0, input_index=i, host_ms=v)
        for m,values in (('a',[1.,9.]),('b',[2.,3.])) for i,v in enumerate(values)]
    ratios = reduce.paired_ratio(list(reversed(samples)), 'a','b',2,1)
    assert ratios == [.5,3.] and reduce.geomean(ratios) == pytest.approx(1.5**.5)
    with pytest.raises(ValueError, match='Unmatched'): reduce.paired_ratio(samples[:-1],'a','b',2,1)
    with pytest.raises(ValueError, match='Duplicate'): reduce.paired_ratio(samples+samples[:1],'a','b',2,1)
    for v in (0.,-1.,float('nan'),float('inf')):
        with pytest.raises(ValueError): reduce.geomean([v])


def test_timing_coverage_rejects_missing_mode_and_nonfinite_cuda():
    samples = remap(read(PRIOR/'artifacts/attempts/lambda-1p5-r1-001/timing.json'))['samples']
    timing_modes(samples, fixture()['quality'])
    with pytest.raises(ValueError, match='Unmatched'): timing_modes(samples[:-1], fixture()['quality'])
    bad = deepcopy(samples);bad[0]['cuda_ms'] = float('nan')
    with pytest.raises(ValueError, match='finite'): timing_modes(bad, fixture()['quality'])


def job():
    rows=[]
    for key in ('ph','p2','ph_ol1','p2_ol1','base'):
        rows.append(dict(benchmark_key=key,family='Base' if key=='base' else 'T2/'+('Ph' if key.startswith('ph') else 'P2'),
            source_condition=dict(gate_threshold=0,pressure_sites=['h'] if key.startswith('ph') else ['h','z'],
                pressure_method='orthogonal_l1' if key.endswith('_ol1') else 'l1_naive',
                pressure_weight=2.,step_budget=1. if key.endswith('_ol1') else None)))
    return dict(kappa=0,pressure_weight=2.,checkpoints=rows)


def test_same_lambda_roles_reject_method_budget_weight_and_collision():
    value=job()
    assert set(checkpoint_map(value))=={'ph','p2','ph_ol1','p2_ol1','base'}
    for key,field,replacement in (('ph','pressure_method','orthogonal_l1'),
            ('ph','step_budget',1.),('ph_ol1','pressure_weight',1.),('p2','pressure_sites',['h'])):
        bad=deepcopy(value)
        next(c for c in bad['checkpoints'] if c['benchmark_key']==key)['source_condition'][field]=replacement
        with pytest.raises(ValueError):checkpoint_map(bad)
    bad=deepcopy(value);bad['checkpoints'][2]['benchmark_key']='ph'
    with pytest.raises(ValueError,match='One L1N'):checkpoint_map(bad)


def test_sealer_requires_twelve_unique_complete_processes(tmp_path, monkeypatch):
    from io_utils import write, record
    from evidence import expected_attempts
    sealer = module('run073_sealer',ROOT/'06_seal.py')
    monkeypatch.setattr(sealer, 'RUN', tmp_path)
    monkeypatch.setattr(sealer, 'record', lambda p:record(p,tmp_path))
    monkeypatch.setattr(sys, 'argv', ['06_seal.py'])
    cfg = dict(lambda_tokens=['1','1p5','2','5'],process_replicates=3)
    write(tmp_path/'config.json',cfg)
    names = expected_attempts(cfg)
    for bad in (names[:-1],names[:-1]+names[:1],names+names):
        write(tmp_path/'runtime/queue-status.json',dict(stage='complete',completed=bad))
        with pytest.raises(ValueError, match='unique queue'): sealer.main()
    for name in names: write(tmp_path/f'artifacts/attempts/{name}/result.json', fixture())
    write(tmp_path/'runtime/queue-status.json',dict(stage='complete',completed=names))
    sealer.main()
    inventory = read(tmp_path/'transfer/latency-001.tar.inventory.json')
    assert inventory['sparse_qualification_status'] == 'failed'
    assert sum(r['bytes'] for r in inventory['files']) == inventory['total_bytes']


def test_report_keeps_failed_candidate_out_of_practical_comparisons(tmp_path,monkeypatch):
    from io_utils import record,write
    import shutil
    report = module('run073_report_checks',ROOT/'21_report.py')
    # Retain actual negative gates/timings, with synthetic same-lambda role metadata.
    for path in list(PRIOR.glob('*.py'))+list(PRIOR.glob('*.sh')):
        shutil.copyfile(path,tmp_path/path.name)
    write(tmp_path/'config.json',read(PRIOR/'config.json'))
    job=remap(read(PRIOR/'provenance/jobs/lambda-1p5.json'))
    for cp in job['checkpoints']:
        if cp['benchmark_key']=='base':continue
        condition=cp['source_condition']
        condition['pressure_weight']=1.5
        condition['pressure_method']='orthogonal_l1' if cp['benchmark_key'].endswith('_ol1') else 'l1_naive'
        condition['step_budget']=1 if cp['benchmark_key'].endswith('_ol1') else None
    job_path=tmp_path/'provenance/jobs/lambda-1p5.json';write(job_path,job)
    source_files=[record(p,tmp_path) for p in sorted(list(tmp_path.glob('*.py'))+list(tmp_path.glob('*.sh')))]
    for replicate in (1,2,3):
        original=PRIOR/f'artifacts/attempts/lambda-1p5-r{replicate}-001'
        target=tmp_path/f'artifacts/attempts/lambda-1p5-r{replicate}-001'
        for path in original.glob('*.json'):
            name=path.name.replace('ph_l1','ph_ol1').replace('p2_l1','p2_ol1')
            value=remap(read(path))
            if name=='result.json':
                value.update(config=record(tmp_path/'config.json',tmp_path),input_manifest=record(job_path,tmp_path),
                    checkpoints=checkpoint_map(job),source_files=source_files)
            write(target/name,value)
    monkeypatch.setattr(report,'RUN',tmp_path)
    monkeypatch.setattr(report,'record',lambda p:record(p,tmp_path))
    row = report.collect_job('1p5',read(PRIOR/'config.json'))
    assert all(mode.endswith('_native') for mode in row['best_qualified_modes'].values())
    assert not row['qualified_modes']['ph_candidate']
    assert 'ph_candidate' not in row['qualified_same_lambda_ol1_comparisons']
    assert row['qualified_paired_comparisons']['ph']['base_best_over_checkpoint_best'] < 1
    assert row['paired_samples_per_comparison'] == 1344
