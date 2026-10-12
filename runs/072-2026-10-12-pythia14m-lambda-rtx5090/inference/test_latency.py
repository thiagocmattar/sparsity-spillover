"""Coverage, pairing and negative-evidence integrity for the approved diagnostic."""
import importlib.util
from copy import deepcopy
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from io_utils import checkpoint_map, module, read
from evidence import audit_quality, timing_modes

reduce = module('run072_timing_reduce', ROOT/'20_analyze.py')
PRIOR = ROOT.parents[1]/'071-2026-10-11-pythia14m-t2-ph-p2-lambda/inference'


def fixture():
    return read(PRIOR/'artifacts/attempts/lambda-1p5-r1-001/result.json')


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
    samples = read(PRIOR/'artifacts/attempts/lambda-1p5-r1-001/timing.json')['samples']
    timing_modes(samples, fixture()['quality'])
    with pytest.raises(ValueError, match='Unmatched'): timing_modes(samples[:-1], fixture()['quality'])
    bad = deepcopy(samples);bad[0]['cuda_ms'] = float('nan')
    with pytest.raises(ValueError, match='finite'): timing_modes(bad, fixture()['quality'])


def test_retained_jobs_reject_reference_collision_and_lambda_drift():
    job = read(ROOT/'provenance/jobs/lambda-2.json')
    assert set(checkpoint_map(job)) == {'ph','p2','ph_l1','p2_l1','base'}
    bad = deepcopy(job);bad['checkpoints'][2]['benchmark_key'] = bad['checkpoints'][0]['benchmark_key']
    with pytest.raises(ValueError, match='Exactly one'): checkpoint_map(bad)
    bad = deepcopy(job)
    next(c for c in bad['checkpoints'] if c['benchmark_key']=='ph_l1')['source_condition']['pressure_weight'] = 2.
    with pytest.raises(ValueError, match='Lambda/budget'): checkpoint_map(bad)


def test_sealer_requires_nine_unique_complete_processes(tmp_path, monkeypatch):
    from io_utils import write, record
    from evidence import expected_attempts
    sealer = module('run072_sealer',ROOT/'06_seal.py')
    monkeypatch.setattr(sealer, 'RUN', tmp_path)
    monkeypatch.setattr(sealer, 'record', lambda p:record(p,tmp_path))
    monkeypatch.setattr(sys, 'argv', ['06_seal.py'])
    cfg = dict(lambda_tokens=['1p5','2','5'],process_replicates=3)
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


def test_report_keeps_failed_candidate_out_of_practical_comparisons(monkeypatch):
    from io_utils import record
    report = module('run072_report_checks',ROOT/'21_report.py')
    monkeypatch.setattr(report,'RUN',PRIOR)
    monkeypatch.setattr(report,'record',lambda p:record(p,PRIOR))
    row = report.collect_job('1p5',read(PRIOR/'config.json'))
    assert all(mode.endswith('_native') for mode in row['best_qualified_modes'].values())
    assert not row['qualified_modes']['ph_candidate']
    assert 'ph_candidate' not in row['qualified_lambda1_comparisons']
    assert row['qualified_paired_comparisons']['ph']['base_best_over_checkpoint_best'] < 1
    assert row['paired_samples_per_comparison'] == 1344


def test_retrieval_rejects_corrupt_member_before_install(tmp_path, monkeypatch):
    import json
    import tarfile
    from io_utils import write, sha, record
    transport = module('run072_transport_checks',ROOT.parent/'10_remote.py')
    target = tmp_path/'run';target.mkdir()
    staging = tmp_path/'staging';staging.mkdir()
    source = tmp_path/'source';source.mkdir()
    write(source/'artifacts/result.json',dict(status='complete'))
    row = record(source/'artifacts/result.json',source)
    inventory = dict(files=[row],total_bytes=row['bytes'],sparse_qualification_status='failed')
    write(source/'transfer/latency-001.tar.inventory.json',inventory)
    (source/'artifacts/result.json').write_text('corrupted\n')
    archive = staging/'latency-001.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for file in source.rglob('*.json'): tar.add(file,arcname=file.relative_to(source).as_posix())
    receipt = dict(bytes=archive.stat().st_size,sha256=sha(archive))
    monkeypatch.setattr(transport,'ROOT',target)
    with pytest.raises(ValueError,match='Identity mismatch'): transport.install_archive(staging,archive,receipt)
    assert not (target/'inference/artifacts/result.json').exists()
