"""Restart fidelity and exact adaptation scope; no new scientific conditions."""
import ast
from copy import deepcopy
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run073_recovery',RUN/'24_recover_training.py')
recovery=importlib.util.module_from_spec(spec);spec.loader.exec_module(recovery)
from optimizer_boundary import DynamicLossScaler


def boundary(model,optimizer,scaler,step):
    optimizer.param_groups[0]['lr']=0.01/(step+1)
    x=torch.randn(3,4);y=model(x)
    loss=y.square().mean()+5*y.abs().mean()
    optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step();scaler.update(finite=True)


def saved_state(tmp_path):
    torch.manual_seed(4321)
    model=torch.nn.Linear(4,2);optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
    scaler=DynamicLossScaler(growth_interval=3)
    for step in (1,2):boundary(model,optimizer,scaler,step)
    save_file(model.state_dict(),str(tmp_path/'model.safetensors'))
    meta={'step':2,'schedule_hash':recovery.EXPECTED_SCHEDULE_SHA256,
          'loss_scaler':scaler.state_dict(),'optimizer_saved':True}
    (tmp_path/'checkpoint_metadata.json').write_text(json.dumps(meta))
    state={**meta,'optimizer':optimizer.state_dict(),'torch_rng_state':torch.get_rng_state(),'cuda_rng_states':[]}
    torch.save(state,tmp_path/'training_state.pt')
    return model,optimizer,scaler


def cpu_torch():
    return SimpleNamespace(load=torch.load,set_rng_state=torch.set_rng_state,
        cuda=SimpleNamespace(device_count=lambda:0,set_rng_state_all=lambda states:None))


def test_weights_moments_scaler_and_random_future_match_uninterrupted(tmp_path):
    model,optimizer,scaler=saved_state(tmp_path)
    for step in range(3,9):boundary(model,optimizer,scaler,step)
    expected_weights=deepcopy(model.state_dict());expected_optimizer=deepcopy(optimizer.state_dict())
    expected_scaler=scaler.state_dict();expected_next_random=torch.randn(5)
    resumed=torch.nn.Linear(4,2);opt=torch.optim.AdamW(resumed.parameters(),lr=.123)
    scale=DynamicLossScaler(scale=1.,growth_interval=99)
    assert recovery.restore_state(resumed,opt,scale,tmp_path,torch=cpu_torch())==2
    for step in range(3,9):boundary(resumed,opt,scale,step)
    for name,value in expected_weights.items():assert torch.equal(resumed.state_dict()[name],value)
    actual=opt.state_dict()
    assert actual['param_groups']==expected_optimizer['param_groups']
    for key,expected in expected_optimizer['state'].items():
        for field,value in expected.items():assert torch.equal(actual['state'][key][field],value)
    assert scale.state_dict()==expected_scaler
    assert torch.equal(torch.randn(5),expected_next_random)


def test_recovery_rejects_metadata_schedule_drift(tmp_path):
    saved_state(tmp_path)
    meta=json.loads((tmp_path/'checkpoint_metadata.json').read_text());meta['schedule_hash']='changed'
    (tmp_path/'checkpoint_metadata.json').write_text(json.dumps(meta))
    model=torch.nn.Linear(4,2);opt=torch.optim.AdamW(model.parameters())
    with pytest.raises(ValueError,match='metadata/state'):
        recovery.restore_state(model,opt,DynamicLossScaler(),tmp_path,torch=cpu_torch())


def test_adaptation_preserves_boundary_data_lr_and_final_measurements():
    original=ast.parse(inspect.getsource(recovery.frozen.run_condition))
    adapted=deepcopy(original);transform=recovery.Adapt();adapted=transform.visit(adapted)
    ast.fix_missing_locations(adapted)
    names=('run_recipe_boundary','microbatches_for_step','recipe_learning_rate','timed_validation',
           'activation_diagnostic_validation','logical_product_validation')
    def calls(tree,name):return [ast.dump(n,include_attributes=False) for n in ast.walk(tree)
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id==name]
    for name in names:assert calls(original,name)==calls(adapted,name)
    context=SimpleNamespace(adaptation=None)
    function=recovery.adapted_condition(context)
    assert function.__name__=='run_condition'
    assert context.adaptation['edits']=={k:1 for k in ('lifecycle','restore','loop_start',
        'condition_started','first_validation','first_validation_seconds','final_train','step_samples')}


def test_adaptation_retains_recurring_checkpoint_save():
    tree=ast.parse(inspect.getsource(recovery.frozen.run_condition))
    transform=recovery.Adapt();tree=transform.visit(tree)
    saves=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
           and n.func.id=='_save_checkpoint']
    assert len(saves)==1
    assert next(k.value for k in saves[0].keywords if k.arg=='step').id=='step'
    loops=[n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='step']
    assert ast.unparse(loops[0].iter)=='range(_resume.step + 1, max_steps + 1)'
