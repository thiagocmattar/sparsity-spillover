"""The reported speed ratio uses matched pairs and rejects missing/duplicate samples."""
import importlib.util
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
spec=importlib.util.spec_from_file_location('run070_latency_reduce',Path(__file__).with_name('20_analyze.py'))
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
