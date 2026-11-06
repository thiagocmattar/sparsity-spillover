"""Independent checks of derived work and paired uncertainty."""
from pathlib import Path
import json
import sys
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runio import module
from work import oracle
structure=module('run077_test_structure_report',ROOT/'report/11_structure.py')
evidence=module('run077_test_evidence_report',ROOT/'report/09_evidence.py')
mechanism=module('run077_test_mechanism_report',ROOT/'report/14_mechanism.py')


@pytest.mark.parametrize('gm',[4,8,16])
@pytest.mark.parametrize('density',[0,.01,.15,.9,1])
@pytest.mark.parametrize('k',[256,1024,2048])
def test_histogram_work_matches_independent_operand_oracle(gm,density,k):
    rng=np.random.default_rng(123)
    x=(rng.random((32,k))<density).astype(np.float32)
    union=x.reshape(32//gm,gm,k).any(1)
    lengths=union.sum(1)
    stats={'row_nnz_hist':np.bincount(x.astype(bool).sum(1),minlength=k+1).tolist(),
           'total':x.size,'exact_zero':int((x==0).sum()),
           f'union{gm}_hist':np.bincount(lengths,minlength=k+1).tolist(),
           f'compact_padded_K_M{gm}_K32':int((((lengths+31)//32)*32).sum()),
           f'empty_M{gm}_K16':int((~union.reshape(32//gm,k//16,16).any(2)).sum())}
    actual=structure.counts(stats,256,gm)
    expected=oracle(x,gm,'packed',32,256,128)
    for a,b in [('packed_product_positions','padded_tensorcore_product_positions'),
                ('same_tiling_dense_product_positions','same_tiling_dense_product_positions'),
                ('packed_row_padding_positions','row_padding_product_positions')]:
        assert actual[a]==expected[b]


def samples():
    return [[{'repeat':repeat,'input_index':i,'mode':mode,'host_ms':scale*(i+1)}
             for repeat in range(7) for i in range(64)
             for mode,scale in [('reference',2),('candidate',1)]]]*3


def test_constant_paired_ratio_and_duplicates():
    data=samples()
    result=evidence.paired_interval(data,'reference','candidate')
    assert result['speedup']==pytest.approx(2)
    assert result['crossed_process_input_95']==pytest.approx([2,2])
    with pytest.raises(ValueError,match='Duplicate'):
        evidence.paired_interval([data[0]+[data[0][0]],*data[1:]],'reference','candidate')


def test_missing_profiler_launch_cannot_be_normalized_as_complete(tmp_path):
    profiles={'sparse':{'replays':4,'kernels':{
        'convert':{'count':4,'total_us':8.},'consume':{'count':4,'total_us':12.}}}}
    (tmp_path/'compiler.json').write_text(json.dumps({'sparse':[{'name':'convert'},{'name':'consume'}]}))
    (tmp_path/'profiles.json').write_text(json.dumps(profiles))
    complete=mechanism.profile_parts(tmp_path)['sparse']
    assert complete['complete'] and complete['instrumented_total_us']==5.
    profiles['sparse']['kernels']['convert']={'count':3,'total_us':6.}
    (tmp_path/'profiles.json').write_text(json.dumps(profiles))
    missing=mechanism.profile_parts(tmp_path)['sparse']
    assert not missing['complete']
    assert missing['instrumented_total_us'] is None
    assert missing['conversion_us'] is None and missing['consumer_us'] is None
