"""P0/OL1 mathematics, actual six-layer ports, coverage and checkpoint serialization."""
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_config import load_config, condition_specs, resolved_condition_config, validate_config, build_schedule, EXPECTED_SCHEDULE_SHA256
from optimizer_boundary import run_recipe_boundary, DynamicLossScaler, build_recipe_adamw
from sparsity_research.capture import ActivationCapture
from sparsity_research.pressure import parse_pressure_config, activation_l1
from sparsity_research.pythia import apply_activation_topology, load_checkpoint_pythia, topology_metadata
from sparsity_research.sites import FixedOneSidedThreshold
from diagnostics import GateInputCapture, SignEnergyAccumulator, OccupancyAccumulator

torch.set_num_threads(1)
CONFIG=load_config();CONDITIONS=condition_specs(CONFIG)

def tiny(condition):
    torch.manual_seed(1234)
    c=GPTNeoXConfig(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=6,
        num_attention_heads=2,max_position_embeddings=32,hidden_dropout=0,attention_dropout=0,use_cache=False)
    c._attn_implementation='eager';c.topology_id='HZ';c.site_gate=None
    c.site_gates=resolved_condition_config(CONFIG,condition)['model']['site_gates']
    return apply_activation_topology(GPTNeoXForCausalLM(c),torch=torch)

@pytest.mark.parametrize('condition',CONDITIONS,ids=[r['id'] for r in CONDITIONS])
def test_exact_ports_and_pressure_boundary(condition,tmp_path):
    model=tiny(condition);batch=torch.arange(32).reshape(2,16)%64
    pressure=parse_pressure_config(resolved_condition_config(CONFIG,condition)['activation_pressure'])
    downstream={};handles=[]
    for i,layer in enumerate(model.gpt_neox.layers):
        for site,module in (('h',layer.mlp.dense_4h_to_h),('z',layer.attention.dense)):
            handles.append(module.register_forward_pre_hook(lambda m,v,key=f'{site}.layer_{i}':downstream.__setitem__(key,v[0])))
    with ActivationCapture(model,['h','z'],torch=torch) as sites,GateInputCapture(model) as before:
        model(input_ids=batch,labels=batch)
        assert len(sites.activations)==12
        for name,x in sites.activations.items():
            assert torch.equal(x,downstream[name])
            assert torch.equal(x,FixedOneSidedThreshold(condition['gate_threshold'])(before.activations[name]))
        expected=activation_l1({name:x for name,x in sites.activations.items()
                                if name.split('.')[0] in pressure.sites}).item()
    for h in handles:h.remove()
    optimizer,_=build_recipe_adamw(model,CONFIG['training'],torch=torch)
    with (ActivationCapture(model,list(pressure.sites),torch=torch) if pressure.enabled else nullcontext(None)) as capture:
        result=run_recipe_boundary(model=model,optimizer=optimizer,batches=[batch],pressure=pressure,capture=capture,
            loss_scaler=DynamicLossScaler(scale=8),gradient_clip_norm=1,torch=torch,device=torch.device('cpu'))
    assert not result['optimizer_step_skipped']
    assert result['ol1_correction_applied']==pressure.enabled
    assert result['pressure_capture_tensor_count']==6*len(pressure.sites)
    assert result['adamw_gradient_norm_post_clip']<=1.00001
    if pressure.enabled:
        assert result['pressure_loss']==pytest.approx(expected,rel=1e-6)
        assert result['pressure_to_task_ratio_final']<=1+1e-8
        assert set(result['pressure_capture_names'])=={name for name in downstream if name.split('.')[0] in pressure.sites}
        assert result['pressure_weight']==condition['pressure_weight']
        assert result['weighted_pressure_loss']==pytest.approx(expected*condition['pressure_weight'],rel=1e-6)
        assert result['ol1_effective_pressure_weight']==pytest.approx(condition['pressure_weight']*result['trust_scale'])
        assert result['ol1_cap_active']==(result['trust_scale']<1)
    else:
        assert result['pressure_loss'] is None and result['gradient_conflict'] is None
        assert not result['pressure_capture_names']
    model.save_pretrained(tmp_path,safe_serialization=True)
    restored=load_checkpoint_pythia(GPTNeoXForCausalLM,tmp_path,torch=torch)
    assert topology_metadata(restored)==topology_metadata(model)
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(),restored.parameters(),strict=True))

def test_p0_matches_accumulated_task_only_adamw():
    class Model(torch.nn.Module):
        def __init__(self):super().__init__();self.w=torch.nn.Parameter(torch.tensor([.2,-.1]))
        def forward(self,input_ids,labels):
            from types import SimpleNamespace
            return SimpleNamespace(loss=((input_ids.float()*self.w).sum()-labels.float().sum()).square())
    model=Model();reference=deepcopy(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.95),weight_decay=.1)
    ref_opt=torch.optim.AdamW(reference.parameters(),lr=.001,betas=(.9,.95),weight_decay=.1)
    batches=[torch.tensor([1,2]),torch.tensor([3,4])]
    for batch in batches:(reference(batch,batch).loss/len(batches)).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(),1);ref_opt.step()
    p0=parse_pressure_config(dict(method='none',sites=[],weight=0))
    row=run_recipe_boundary(model=model,optimizer=opt,batches=batches,pressure=p0,capture=None,
        loss_scaler=DynamicLossScaler(scale=16),gradient_clip_norm=1,torch=torch,device=torch.device('cpu'))
    assert torch.equal(model.w,reference.w)
    for key in ('exp_avg','exp_avg_sq','step'):assert torch.equal(opt.state[model.w][key],ref_opt.state[reference.w][key])
    assert not row['ol1_correction_applied']

@pytest.mark.parametrize('index',[0,5])
def test_overflow_is_atomic(index):
    condition=CONDITIONS[index];model=tiny(condition);initial=[p.detach().clone() for p in model.parameters()]
    next(model.parameters()).register_hook(lambda g:torch.full_like(g,float('inf')))
    optimizer,_=build_recipe_adamw(model,CONFIG['training'],torch=torch)
    pressure=parse_pressure_config(resolved_condition_config(CONFIG,condition)['activation_pressure'])
    with (ActivationCapture(model,list(pressure.sites),torch=torch) if pressure.enabled else nullcontext(None)) as capture:
        row=run_recipe_boundary(model=model,optimizer=optimizer,batches=[torch.ones((1,16),dtype=torch.long)],
            pressure=pressure,capture=capture,loss_scaler=DynamicLossScaler(scale=16),gradient_clip_norm=1,torch=torch,device=torch.device('cpu'))
    assert row['optimizer_step_skipped'] and not row['ol1_correction_applied'] and not optimizer.state
    assert all(torch.equal(a,b) for a,b in zip(initial,model.parameters(),strict=True))

def test_p2_capture_missing_z_rejected():
    condition=CONDITIONS[5];model=tiny(condition);optimizer,_=build_recipe_adamw(model,CONFIG['training'],torch=torch)
    with ActivationCapture(model,['h'],torch=torch) as capture,pytest.raises(RuntimeError,match='capture mismatch'):
        run_recipe_boundary(model=model,optimizer=optimizer,batches=[torch.ones((1,16),dtype=torch.long)],
            pressure=parse_pressure_config(resolved_condition_config(CONFIG,condition)['activation_pressure']),
            capture=capture,loss_scaler=DynamicLossScaler(scale=1),gradient_clip_norm=1,torch=torch,device=torch.device('cpu'))
    assert not optimizer.state

def test_matched_real_schedule_and_validation_contract():
    metadata=json.loads(Path('data/tokenized/minipile-pythia-14m-full/train/metadata.json').read_text())
    starts,sha,details=build_schedule(CONFIG,metadata,np=np)
    assert sha==EXPECTED_SCHEDULE_SHA256 and starts.shape==(712,32,32)
    assert details['wrapped_blocks']==714
    bad=deepcopy(CONFIG);bad['validation']['complete_sequences']=337
    with pytest.raises(ValueError,match='Full validation'):validate_config(bad)
    bad=deepcopy(CONFIG);bad['runpod']['pod_workers']['training-a'].pop()
    with pytest.raises(ValueError,match='exactly one Pod'):validate_config(bad)

def test_native_half_threshold_equality():
    x=torch.tensor([-.1,0,.0999755859375,.2],dtype=torch.float16,requires_grad=True)
    y=FixedOneSidedThreshold(.1)(x);y.sum().backward()
    assert y[2]==x[2] and torch.equal(x.grad,torch.tensor([0,0,1,1],dtype=torch.float16))


@pytest.mark.parametrize('pressure_gradient,capped',[(.1,False),(1.,True)])
def test_lambda_scales_uncapped_correction_and_saturates_at_fixed_budget(pressure_gradient,capped):
    from sparsity_research.pressure import apply_ol1_correction
    corrections=[]
    for weight in (1.5,2.,5.):
        parameter=torch.nn.Parameter(torch.tensor([.2,-.1]))
        initial=parameter.detach().clone()
        optimizer=torch.optim.AdamW([parameter],lr=.01,betas=(.9,.95),eps=1e-8,weight_decay=0)
        optimizer.state[parameter]={'step':torch.tensor(1.),'exp_avg':torch.full_like(parameter,.1),
                                    'exp_avg_sq':torch.full_like(parameter,.05)}
        before={k:v.clone() for k,v in optimizer.state[parameter].items()}
        with torch.no_grad():
            result=apply_ol1_correction(optimizer,[parameter],[torch.ones_like(parameter)],
                [torch.full_like(parameter,pressure_gradient)],pressure_weight=weight,step_budget=1.,eps=1e-12)
        correction=initial-parameter.detach();corrections.append(correction)
        expected=.01*min(weight*pressure_gradient,1.)
        assert torch.allclose(correction,torch.full_like(parameter,expected),atol=2e-8,rtol=1e-6)
        assert (result['trust_scale']<1)==capped
        assert result['pressure_to_task_ratio_raw']==pytest.approx(weight*pressure_gradient,rel=1e-6)
        assert result['pressure_to_task_ratio_final']==pytest.approx(min(weight*pressure_gradient,1.),rel=1e-6)
        assert all(torch.equal(before[k],v) for k,v in optimizer.state[parameter].items())
    if capped:
        assert all(torch.allclose(corrections[0],c,atol=2e-8) for c in corrections[1:])


def test_six_unique_conditions_and_weight_validation():
    assert {(r['pressure_recipe'],r['pressure_weight']) for r in CONDITIONS}=={
        (recipe,weight) for recipe in ('ph','p2') for weight in (1.5,2.,5.)}
    assert len(CONDITIONS)==len({r['id'] for r in CONDITIONS})==6
    assert all(r['gate_threshold']==0 and r['step_budget']==1 for r in CONDITIONS)
    for invalid in (True,0,-1,float('nan'),float('inf')):
        bad=deepcopy(CONFIG);bad['conditions']['pressure_weights']=[invalid]
        with pytest.raises(ValueError,match='finite positive'):validate_config(bad)


def test_two_microbatches_average_pressure_per_tensor_before_weighting():
    condition=CONDITIONS[4];model=tiny(condition)
    batches=[torch.arange(16).reshape(1,16),torch.arange(16,32).reshape(1,16)]
    pressure=parse_pressure_config(resolved_condition_config(CONFIG,condition)['activation_pressure'])
    with ActivationCapture(model,list(pressure.sites),torch=torch) as capture:
        values=[]
        for batch in batches:
            capture.clear();model(input_ids=batch,labels=batch)
            values.append(activation_l1(capture.activations).item())
        optimizer,_=build_recipe_adamw(model,CONFIG['training'],torch=torch)
        result=run_recipe_boundary(model=model,optimizer=optimizer,batches=batches,pressure=pressure,
            capture=capture,loss_scaler=DynamicLossScaler(scale=8),gradient_clip_norm=1,
            torch=torch,device=torch.device('cpu'))
    assert result['pressure_loss']==pytest.approx(sum(values)/len(values),rel=1e-6)
    assert result['weighted_pressure_loss']==pytest.approx(2.*sum(values)/len(values),rel=1e-6)
