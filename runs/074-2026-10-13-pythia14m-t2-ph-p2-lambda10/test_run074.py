"""Joint-objective AdamW, exact post-gate ports, accumulation and atomic overflow."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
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
from diagnostics import GateInputCapture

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
def test_exact_ports_pressure_and_checkpoint(condition,tmp_path):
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
            assert torch.equal(x,FixedOneSidedThreshold(0)(before.activations[name]))
        expected=sum(x.float().abs().mean().item() for name,x in sites.activations.items()
                     if name.split('.')[0] in pressure.sites)/(6*len(pressure.sites))
    for handle in handles:handle.remove()
    optimizer,_=build_recipe_adamw(model,CONFIG['training'],torch=torch)
    with ActivationCapture(model,list(pressure.sites),torch=torch) as capture:
        row=run_recipe_boundary(model=model,optimizer=optimizer,batches=[batch],pressure=pressure,capture=capture,
            loss_scaler=DynamicLossScaler(scale=8),gradient_clip_norm=1,torch=torch,device=torch.device('cpu'))
    assert not row['optimizer_step_skipped'] and row['ol1_correction_applied']==pressure.orthogonal
    assert row['pressure_capture_tensor_count']==6*len(pressure.sites)
    assert row['adamw_gradient_norm_post_clip']<=1.00001
    assert row['pressure_loss']==pytest.approx(expected,rel=1e-6)
    assert row['weighted_pressure_loss']==pytest.approx(expected*condition['pressure_weight'],rel=1e-6)
    if pressure.orthogonal:
        assert row['pressure_to_task_ratio_final']<=pressure.step_budget+1e-8
        assert row['ol1_relative_budget']==pressure.step_budget
    else:
        assert 'trust_scale' not in row and 'ol1_effective_pressure_weight' not in row
    assert set(row['pressure_capture_names'])=={name for name in downstream if name.split('.')[0] in pressure.sites}
    model.save_pretrained(tmp_path,safe_serialization=True)
    restored=load_checkpoint_pythia(GPTNeoXForCausalLM,tmp_path,torch=torch)
    assert topology_metadata(restored)==topology_metadata(model)
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(),restored.parameters(),strict=True))

@pytest.mark.parametrize('weight',[10.])
def test_accumulated_joint_objective_updates_adam_moments(weight):
    class Capture:
        def __init__(self):self.activations={}
        def clear(self):self.activations.clear()
    class Model(torch.nn.Module):
        def __init__(self,capture):
            super().__init__();self.capture=capture;self.config=SimpleNamespace(num_hidden_layers=6)
            self.w=torch.nn.Parameter(torch.tensor([.2,-.1],dtype=torch.float64))
            self.pressure_only=torch.nn.Parameter(torch.tensor(.07,dtype=torch.float64))
        def forward(self,input_ids,labels):
            for i in range(6):self.capture.activations[f'h.layer_{i}']=input_ids*self.w+self.pressure_only
            return SimpleNamespace(loss=((input_ids*self.w).sum()-labels.sum()).square())
    capture=Capture();model=Model(capture);reference=deepcopy(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.95),weight_decay=.1)
    ref_opt=torch.optim.AdamW(reference.parameters(),lr=.001,betas=(.9,.95),weight_decay=.1)
    batches=[torch.tensor([1.,2.],dtype=torch.float64),torch.tensor([3.,4.],dtype=torch.float64)]
    pressure=parse_pressure_config(dict(method='l1_naive',sites=['h'],weight=weight))
    for _ in range(3):
        ref_opt.zero_grad(set_to_none=True)
        for batch in batches:
            loss=reference(batch,batch).loss
            # Direct autograd through the complete scalar objective is the independent oracle.
            penalty=torch.stack([x.float().abs().mean() for x in reference.capture.activations.values()]).mean()
            ((loss+weight*penalty)/len(batches)).backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(),1);ref_opt.step()
        row=run_recipe_boundary(model=model,optimizer=opt,batches=batches,pressure=pressure,capture=capture,
            loss_scaler=DynamicLossScaler(scale=16),gradient_clip_norm=1,torch=torch,device=torch.device('cpu'))
        assert row['gradient_clipping_site']=='combined_task_plus_weighted_pressure_before_adamw'
        assert not row['ol1_correction_applied']
        for parameter,expected in zip(model.parameters(),reference.parameters(),strict=True):
            torch.testing.assert_close(parameter,expected,rtol=1e-6,atol=1e-10)
            for key in ('exp_avg','exp_avg_sq','step'):
                torch.testing.assert_close(opt.state[parameter][key],ref_opt.state[expected][key],rtol=1e-6,atol=1e-10)
        assert row['augmented_loss']==pytest.approx(row['task_loss']+row['weighted_pressure_loss'])

@pytest.mark.parametrize('index',[0,1,2,3])
def test_overflow_is_atomic(index):
    condition=CONDITIONS[index];model=tiny(condition)
    initial=[p.detach().clone() for p in model.parameters()]
    next(model.parameters()).register_hook(lambda g:torch.full_like(g,float('inf')))
    optimizer,_=build_recipe_adamw(model,CONFIG['training'],torch=torch)
    pressure=parse_pressure_config(resolved_condition_config(CONFIG,condition)['activation_pressure'])
    with ActivationCapture(model,list(pressure.sites),torch=torch) as capture:
        row=run_recipe_boundary(model=model,optimizer=optimizer,batches=[torch.ones((1,16),dtype=torch.long)],
            pressure=pressure,capture=capture,loss_scaler=DynamicLossScaler(scale=16),gradient_clip_norm=1,
            torch=torch,device=torch.device('cpu'))
    assert row['optimizer_step_skipped'] and not row['ol1_correction_applied'] and not optimizer.state
    assert all(torch.equal(a,b) for a,b in zip(initial,model.parameters(),strict=True))

def test_p2_rejects_missing_z_capture():
    condition=next(r for r in CONDITIONS if r['pressure_recipe']=='p2');model=tiny(condition)
    optimizer,_=build_recipe_adamw(model,CONFIG['training'],torch=torch)
    with ActivationCapture(model,['h'],torch=torch) as capture,pytest.raises(RuntimeError,match='capture mismatch'):
        run_recipe_boundary(model=model,optimizer=optimizer,batches=[torch.ones((1,16),dtype=torch.long)],
            pressure=parse_pressure_config(resolved_condition_config(CONFIG,condition)['activation_pressure']),
            capture=capture,loss_scaler=DynamicLossScaler(scale=1),gradient_clip_norm=1,torch=torch,device=torch.device('cpu'))
    assert not optimizer.state

def test_matched_schedule_and_method_invariants():
    metadata=json.loads(Path('data/tokenized/minipile-pythia-14m-full/train/metadata.json').read_text())
    starts,sha,details=build_schedule(CONFIG,metadata,np=np)
    assert sha==EXPECTED_SCHEDULE_SHA256 and starts.shape==(712,32,32) and details['wrapped_blocks']==714
    assert {(r['pressure_recipe'],r['pressure_method'],r['pressure_weight']) for r in CONDITIONS}=={(p,m,10.) for p in ('ph','p2') for m in ('l1_naive','orthogonal_l1')}
    bad=deepcopy(CONFIG);bad['conditions']['pressure_methods']['l1n']['step_budget']=1
    with pytest.raises(ValueError,match='Only OL1'):validate_config(bad)
    bad=deepcopy(CONFIG);bad['conditions']['pressure_methods']['ol1']['step_budget']=0
    with pytest.raises(ValueError,match='positive step budget'):validate_config(bad)
    bad=deepcopy(CONFIG);bad['validation']['complete_sequences']=337
    with pytest.raises(ValueError,match='Full validation'):validate_config(bad)

def test_tensor_means_do_not_element_weight_sites():
    assert activation_l1({'h.layer_0':torch.full((1,2,512),2.),'z.layer_0':torch.full((1,2,128),6.)})==4


def test_ol1_uses_task_moments_then_projected_budgeted_correction():
    class Capture:
        def __init__(self):self.activations={}
        def clear(self):self.activations.clear()
    class Model(torch.nn.Module):
        def __init__(self,capture):
            super().__init__();self.capture=capture;self.config=SimpleNamespace(num_hidden_layers=6)
            self.w=torch.nn.Parameter(torch.tensor([.2,-.1]))
        def forward(self,input_ids,labels):
            for i in range(6):self.capture.activations[f'h.layer_{i}']=10*self.w[0]+self.w[1]+5
            return SimpleNamespace(loss=((input_ids*self.w).sum()-labels.sum()).square())
    model=Model(Capture());reference=deepcopy(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.95),eps=1e-8,weight_decay=.1)
    ref_opt=torch.optim.AdamW(reference.parameters(),lr=.001,betas=(.9,.95),eps=1e-8,weight_decay=.1)
    batches=[torch.tensor([1.,2.]),torch.tensor([3.,4.])]
    pressure=parse_pressure_config(dict(method='orthogonal_l1',sites=['h'],weight=10.,step_budget=1.))
    for step in range(1,4):
        ref_opt.zero_grad(set_to_none=True)
        for batch in batches:(reference(batch,batch).loss/2).backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(),1);ref_opt.step()
        state=ref_opt.state[reference.w]
        denom=(state['exp_avg_sq']/(1-.95**step)).sqrt()+1e-8
        task=(state['exp_avg']/(1-.9**step))/denom
        raw=torch.tensor([10.,1.])/denom
        dot=torch.dot(task,raw)
        safe=raw-dot/(torch.dot(task,task)+1e-12)*task if dot<0 else raw
        ratio=10*safe.norm()/(task.norm()+1e-12)
        scale=min(1.,float(1/(ratio+1e-12)))
        with torch.no_grad():reference.w.add_(safe,alpha=-.001*10*scale)
        row=run_recipe_boundary(model=model,optimizer=opt,batches=batches,pressure=pressure,capture=model.capture,
            loss_scaler=DynamicLossScaler(scale=16),gradient_clip_norm=1,torch=torch,device=torch.device('cpu'))
        torch.testing.assert_close(model.w,reference.w,rtol=1e-6,atol=1e-7)
        for key in ('exp_avg','exp_avg_sq','step'):
            torch.testing.assert_close(opt.state[model.w][key],ref_opt.state[reference.w][key],rtol=1e-6,atol=1e-8)
        assert row['projection_applied'] and row['ol1_cap_active']
        assert row['pressure_to_task_ratio_final']==pytest.approx(1,rel=1e-6)
        assert row['gradient_clipping_site']=='task_gradients_before_adamw'
