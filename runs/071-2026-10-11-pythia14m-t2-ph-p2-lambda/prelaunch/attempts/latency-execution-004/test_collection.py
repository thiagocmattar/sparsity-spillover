import copy,importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('run071_seal_evidence',Path(__file__).with_name('seal.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def fixture():
    return dict(status='complete',arguments=dict(smoke=False),qualified=False,quality={k:dict(blocks=338,prediction_tokens=691886,pass_=None,**{'pass':dict(native=True,native_graph=True,candidate_graph=False,no_skip_graph=False)}) for k in ('ph','p2','ph_l1','p2_l1','base')})
def test_retains_negative_qualification():
    row=fixture();before=copy.deepcopy(row);m.check_full(row);assert row==before and row['qualified'] is False
def test_rejects_missing_coverage_or_mislabel():
    row=fixture();row['quality']['ph']['blocks']=8
    with pytest.raises(RuntimeError):m.check_full(row)
    row=fixture();row['qualified']=True
    with pytest.raises(RuntimeError):m.check_full(row)
    row=fixture();row['quality']['p2']['pass']['native_graph']=False
    with pytest.raises(RuntimeError):m.check_full(row)
