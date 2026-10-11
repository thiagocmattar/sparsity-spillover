"""The reported speed ratio uses matched pairs and rejects missing/duplicate samples."""
import importlib.util
from pathlib import Path
import sys
from copy import deepcopy
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
spec=importlib.util.spec_from_file_location('run071_latency_reduce',Path(__file__).with_name('20_analyze.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def test_pairing_is_by_input_and_pass_not_unpaired_means():
    samples=[dict(mode=mode,repeat=0,input_index=i,host_ms=v)
        for mode,values in (('a',[1.,9.]),('b',[2.,3.])) for i,v in enumerate(values)]
    ratios=module.paired_ratio(list(reversed(samples)),'a','b',2,1)
    assert ratios==[.5,3.]
    assert module.geomean(ratios)==pytest.approx(1.5**.5)
    with pytest.raises(ValueError,match='Unmatched'):module.paired_ratio(samples[:-1],'a','b',2,1)
    with pytest.raises(ValueError,match='Duplicate'):module.paired_ratio(samples+[samples[0]],'a','b',2,1)

def test_nonfinite_or_zero_latency_rejected():
    for value in (0.,-1.,float('nan'),float('inf')):
        with pytest.raises(ValueError):module.geomean([value])


def test_lambda_job_retains_both_references_without_key_collision():
    from io_utils import checkpoint_map
    rows=[]
    for key,sites,weight in [('ph',['h'],2.),('p2',['h','z'],2.),
                              ('ph_l1',['h'],1.),('p2_l1',['h','z'],1.)]:
        rows.append({'benchmark_key':key,'family':'T2/'+key,'source_condition':{
            'gate_threshold':0.,'pressure_sites':sites,'pressure_weight':weight,'step_budget':1.}})
    rows.append({'benchmark_key':'base','family':'Base'})
    job={'kappa':0.,'pressure_weight':2.,'checkpoints':rows}
    assert set(checkpoint_map(job))=={'ph','p2','ph_l1','p2_l1','base'}
    bad=deepcopy(job);bad['checkpoints'][2]['benchmark_key']='ph'
    with pytest.raises(ValueError,match='Exactly one'):checkpoint_map(bad)
    bad=deepcopy(job);bad['checkpoints'][1]['source_condition']['pressure_sites']=['h']
    with pytest.raises(ValueError,match='sites differ'):checkpoint_map(bad)
    bad=deepcopy(job);bad['checkpoints'][3]['source_condition']['pressure_weight']=2.
    with pytest.raises(ValueError,match='Lambda/budget'):checkpoint_map(bad)


def test_seal_requires_all_nine_unique_qualified_processes(tmp_path, monkeypatch):
    import json
    import tarfile
    from io_utils import write, sha
    spec=importlib.util.spec_from_file_location('run071_latency_seal',Path(__file__).with_name('06_seal.py'))
    sealer=importlib.util.module_from_spec(spec);spec.loader.exec_module(sealer)
    root=tmp_path/'inference';control=tmp_path/'control';control.mkdir()
    (control/'pipeline.exit').write_text('0\n')
    monkeypatch.setattr(sealer,'RUN',root)
    monkeypatch.setattr(sealer,'Path',lambda ignored:control)
    monkeypatch.setattr(sealer,'record',lambda path:dict(path=path.relative_to(root).as_posix(),bytes=path.stat().st_size,sha256=sha(path)))
    monkeypatch.setattr(sys,'argv',['06_seal.py','--tag','001'])
    names=[f'lambda-{token}-r{replicate}-001' for token in ('1p5','2','5') for replicate in (1,2,3)]
    write(root/'config.json',dict(lambda_tokens=['1p5','2','5'],process_replicates=3))
    for name in names:
        write(root/'artifacts/attempts'/name/'result.json',dict(status='complete',qualified=True))
    for bad in (names[:-1],names[:-1]+names[:1],names+names):
        write(root/'runtime/queue-status.json',dict(stage='complete',completed=bad))
        with pytest.raises(RuntimeError,match='Complete queue'):sealer.main()
    write(root/'runtime/queue-status.json',dict(stage='complete',completed=names))
    sealer.main()
    inventory=json.loads((root/'transfer/latency-001.tar.inventory.json').read_text())
    assert sum(row['bytes'] for row in inventory['files'])==inventory['total_bytes']
    assert len([row for row in inventory['files'] if row['path'].endswith('result.json')])==9
    with tarfile.open(root/'transfer/latency-001.tar.gz') as archive:
        for row in inventory['files']:
            import hashlib
            payload=archive.extractfile(row['path']).read()
            assert len(payload)==row['bytes'] and hashlib.sha256(payload).hexdigest()==row['sha256']
