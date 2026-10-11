"""Qualification failures must remain visible during evidence consolidation."""
import importlib.util,sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('run071_negative_report',ROOT/'23_report_latency_evidence.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def fixture():
    q={}
    for key in ('ph','p2','ph_l1','p2_l1','base'):
        gates={mode:[dict(input_index=i,max_abs=0.5 if mode=='candidate_graph' else 0,relative_l2=.002,pass_=None,**{'pass':mode!='candidate_graph'}) for i in range(338)] for mode in ('native_graph','candidate_graph','no_skip_graph')}
        q[key]=dict(blocks=338,prediction_tokens=691886,documents=500,input_tokens=692224,excluded_tail_tokens=1444,gates=gates,**{'pass':dict(native=True,native_graph=True,candidate_graph=False,no_skip_graph=True)})
    return dict(status='complete',arguments=dict(smoke=False),qualified=False,quality=q)
def test_failed_sparse_is_separate_from_qualified_native():
    v=fixture();modes,errors=m.audit_quality(v)
    assert v['qualified'] is False and modes['ph_native'] and not modes['ph_candidate']
    assert errors['ph']['candidate_graph']['failed_blocks']==338
def test_rejects_incomplete_or_mislabeled_qualification():
    v=fixture();v['qualified']=True
    with pytest.raises(ValueError,match='Qualification flag'):m.audit_quality(v)
    v=fixture();v['quality']['ph']['gates']['candidate_graph'].pop()
    with pytest.raises(ValueError,match='Complete unique'):m.audit_quality(v)
    v=fixture();v['quality']['ph']['excluded_tail_tokens']=0
    with pytest.raises(ValueError,match='coverage'):m.audit_quality(v)
