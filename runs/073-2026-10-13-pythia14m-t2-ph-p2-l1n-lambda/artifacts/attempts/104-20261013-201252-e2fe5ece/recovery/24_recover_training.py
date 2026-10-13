"""Infrastructure continuation of the two interrupted Run073 lambda5 attempts.

Keep the deployed trainer untouched. Adapt only its attempt lifecycle, restored
state, inherited summaries and first loop index; execute its original optimizer
boundary, data schedule, validation and diagnostics. Retain interrupted attempts.
"""
import argparse
import ast
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import shutil

import training as frozen
from run_config import (RUN_DIR, load_config, condition_specs, resolved_condition_config,
    EXPECTED_SCHEDULE_SHA256, build_schedule, load_verified_caches, run_code_identity,
    git_identity, require_cuda, write_json)
from sparsity_research.artifacts import attempt_lifecycle, build_transfer_inventory, config_sha256

ORIGINS={'ph':'004-20261013-175631-cf74cbd1','p2':'008-20261013-175631-eafc76db'}
EVENT_FIELDS={'event','worker_id','condition_id','step','input_tokens_seen','elapsed_seconds',
    'step_wall_seconds','learning_rate','tokens_per_second','peak_gpu_memory_allocated_bytes',
    'peak_gpu_memory_reserved_bytes'}
VALIDATION_FIELDS={'batches','complete_block_coverage','excluded_tail_tokens','input_tokens',
    'loss','sequences','source_tokens'}


def restore_state(model, optimizer, scaler, checkpoint, *, torch):
    """Restore a complete own-training checkpoint, including optimizer and RNG."""
    from safetensors.torch import load_file
    metadata=json.loads((checkpoint/'checkpoint_metadata.json').read_text())
    state=torch.load(checkpoint/'training_state.pt',map_location='cpu',weights_only=False)
    for key in ('step','schedule_hash','loss_scaler','optimizer_saved'):
        if state[key]!=metadata[key]:raise ValueError('Recovery metadata/state mismatch')
    if not state['optimizer_saved'] or state['schedule_hash']!=EXPECTED_SCHEDULE_SHA256:
        raise ValueError('Incomplete recovery state or different schedule')
    if not state['optimizer']['state'] or any(int(value['step'])!=state['step']
            for value in state['optimizer']['state'].values()):
        raise ValueError('AdamW update counters differ from the saved global step')
    weights=load_file(str(checkpoint/'model.safetensors'),device='cpu')
    model.load_state_dict(weights,strict=True)
    optimizer.load_state_dict(state['optimizer'])
    scaler.load_state_dict(state['loss_scaler'])
    torch.set_rng_state(state['torch_rng_state'])
    if len(state['cuda_rng_states'])!=torch.cuda.device_count():
        raise ValueError('Visible CUDA device count differs from recovery checkpoint')
    torch.cuda.set_rng_state_all(state['cuda_rng_states'])
    return state['step']


class Recovery:
    def __init__(self, source, *, config, condition, step, torch):
        self.source=source
        self.step=step
        self.torch=torch
        self.checkpoint=source/'checkpoints'/f'step_{step:06d}'
        self.manifest=json.loads((source/'manifest.json').read_text())
        import yaml
        snapshot=yaml.safe_load((source/'config.yaml').read_text())
        if self.manifest['condition']!=condition or config_sha256(snapshot)!=config_sha256(resolved_condition_config(config,condition)):
            raise ValueError('Interrupted attempt has different scientific inputs')
        if self.manifest['run_code']!=run_code_identity():raise ValueError('Deployed code identity changed')
        all_events=[json.loads(line) for line in (source/'events.jsonl').read_text().splitlines()]
        self.events=[r for r in all_events if (r.get('event')=='train' and r['step']<=step)
                     or (r.get('event')=='validation' and r['step']==1)]
        updates=[r for r in self.events if r['event']=='train']
        if [r['step'] for r in updates]!=list(range(1,step+1)):
            raise ValueError('Recovery prefix lacks consecutive successful boundaries')
        if any(r['optimizer_step_skipped'] or r['gradient_overflow'] or r['ol1_correction_applied'] for r in updates):
            raise ValueError('Recovery prefix contains an invalid L1N update')
        validations=[r for r in self.events if r['event']=='validation']
        if len(validations)!=1:raise ValueError('Missing unique original step1 validation')
        self.first_validation={k:validations[0][k] for k in VALIDATION_FIELDS}
        self.first_validation_seconds=validations[0]['wall_seconds']
        self.final_train={k:v for k,v in updates[-1].items() if k not in EVENT_FIELDS}
        self.step_samples=[r['step_wall_seconds'] for r in updates]
        self.elapsed_seconds=updates[-1]['elapsed_seconds']
        self.origin_inventory=build_transfer_inventory(source)
        self.adaptation=None
        self.adapted_source=None

    @contextmanager
    def lifecycle(self, run_dir, **kwargs):
        kwargs['attempt_sequence']+=100
        extra=deepcopy(kwargs['extra_identity'])
        extra['model'].update(loaded_checkpoint_weights=True,loaded_released_model_weights=False)
        extra['infrastructure_recovery']={
            'source_attempt':self.source.relative_to(RUN_DIR).as_posix(),
            'restored_step':self.step,'source_observed_last_step':max(r['step'] for r in
                [json.loads(line) for line in (self.source/'events.jsonl').read_text().splitlines()] if r.get('event')=='train'),
            'initialization_lineage':'Original pinned random initialization; own-training continuation',
            'restored_state':['model','AdamW','dynamic_loss_scaler','torch_rng','cuda_rng'],
            'discarded_post_checkpoint_prefix':'Retained in the immutable interrupted attempt; never counted twice',
            'adaptation':self.adaptation}
        kwargs['extra_identity']=extra
        with attempt_lifecycle(run_dir,**kwargs) as attempt:
            write_json(attempt.attempt_dir/'recovery/origin_inventory.json',self.origin_inventory)
            shutil.copyfile(RUN_DIR/'24_recover_training.py',attempt.attempt_dir/'recovery/24_recover_training.py')
            (attempt.attempt_dir/'recovery/adapted_run_condition.py').write_text(self.adapted_source+'\n')
            for p in sorted((self.source/'checkpoints').glob('step_*')):
                if int(p.name.split('_')[1])<=self.step:
                    target=attempt.attempt_dir/'checkpoints'/p.name
                    shutil.copytree(p,target)
            for row in self.events:attempt.append_event(row)
            attempt.append_event({'event':'infrastructure_resume','step':self.step,
                'source_attempt':self.source.name,'restored_checkpoint':self.checkpoint.name})
            yield attempt

    def restore(self, *, model, optimizer, scaler, step, include_optimizer, root, schedule_hash, torch):
        if step!=0 or include_optimizer or schedule_hash!=EXPECTED_SCHEDULE_SHA256:
            raise ValueError('Unexpected initial checkpoint call in frozen trainer')
        actual=restore_state(model,optimizer,scaler,self.checkpoint,torch=torch)
        if actual!=self.step:raise ValueError('Restored global step differs')
        # Copied checkpoints retain their original bytes; verify the restored copy.
        original=build_transfer_inventory(self.checkpoint)
        copied=build_transfer_inventory(root/self.checkpoint.name)
        if original!=copied:raise ValueError('Inherited recovery checkpoint copy differs')


class Adapt(ast.NodeTransformer):
    """Exact small edits to the frozen run_condition; reject shape drift."""
    def __init__(self):self.counts={}
    def hit(self,key):self.counts[key]=self.counts.get(key,0)+1
    def visit_Call(self,node):
        node=self.generic_visit(node)
        if isinstance(node.func,ast.Name) and node.func.id=='attempt_lifecycle':
            node.func=ast.parse('_resume.lifecycle',mode='eval').body;self.hit('lifecycle')
        elif isinstance(node.func,ast.Name) and node.func.id=='_save_checkpoint':
            step=next(k.value for k in node.keywords if k.arg=='step')
            if isinstance(step,ast.Constant) and step.value==0:
                node.func=ast.parse('_resume.restore',mode='eval').body;self.hit('restore')
        elif isinstance(node.func,ast.Name) and node.func.id=='range' and len(node.args)==2:
            if isinstance(node.args[0],ast.Constant) and node.args[0].value==1:
                node.args[0]=ast.parse('_resume.step + 1',mode='eval').body;self.hit('loop_start')
        return node
    def visit_Assign(self,node):
        node=self.generic_visit(node)
        if len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id
            expressions={'condition_started':'perf_counter() - _resume.elapsed_seconds',
                'first_validation':'_resume.first_validation','first_validation_seconds':'_resume.first_validation_seconds',
                'final_train':'_resume.final_train'}
            if name in expressions and (name=='condition_started' or isinstance(node.value,ast.Constant) and node.value.value is None):
                node.value=ast.parse(expressions[name],mode='eval').body;self.hit(name)
        return node
    def visit_AnnAssign(self,node):
        node=self.generic_visit(node)
        if isinstance(node.target,ast.Name) and node.target.id=='step_samples':
            node.value=ast.parse('list(_resume.step_samples)',mode='eval').body;self.hit('step_samples')
        return node


def adapted_condition(recovery):
    source=inspect.getsource(frozen.run_condition)
    tree=ast.parse(source)
    transform=Adapt();tree=transform.visit(tree);ast.fix_missing_locations(tree)
    expected={k:1 for k in ('lifecycle','restore','loop_start','condition_started',
                           'first_validation','first_validation_seconds','final_train','step_samples')}
    if transform.counts!=expected:raise ValueError(f'Frozen trainer shape changed: {transform.counts}')
    adapted=ast.unparse(tree)
    recovery.adapted_source=adapted
    recovery.adaptation={'source_file':'training.py','original_function_sha256':hashlib.sha256(source.encode()).hexdigest(),
        'adapted_function_sha256':hashlib.sha256(adapted.encode()).hexdigest(),'edits':transform.counts,
        'optimizer_boundary_data_and_final_diagnostics':'Original function body retained'}
    scope={**frozen.__dict__,'_resume':recovery}
    exec(compile(tree,str(RUN_DIR/'24_recover_training.py'),mode='exec'),scope)
    return scope['run_condition']


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--recipe',choices=('ph','p2'),required=True)
    parser.add_argument('--step',type=int,choices=(512,712),required=True);a=parser.parse_args()
    import torch,numpy as np
    require_cuda(torch)
    config=load_config();condition=next(r for r in condition_specs(config) if r['pressure_recipe']==a.recipe and r['pressure_weight']==5.)
    source=RUN_DIR/'artifacts/attempts'/ORIGINS[a.recipe]
    recovery=Recovery(source,config=config,condition=condition,step=a.step,torch=torch)
    train,val,train_meta,val_meta,cache_seconds=load_verified_caches(config,np=np)
    starts,schedule_hash,schedule_meta=build_schedule(config,train_meta,np=np)
    if schedule_hash!=EXPECTED_SCHEDULE_SHA256:raise ValueError('Data order changed')
    result=adapted_condition(recovery)(config=config,worker_id=condition['id'],condition=condition,
        train_tokens=train,validation_tokens=val,train_metadata=train_meta,validation_metadata=val_meta,
        starts=starts,schedule_hash=schedule_hash,schedule_metadata=schedule_meta,
        cache_verification_seconds=cache_seconds,code_identity=run_code_identity(),repository_identity=git_identity(),torch=torch,np=np)
    write_json(RUN_DIR/f'artifacts/recovery-002/{a.recipe}-completion.json',
        {'status':'completed','attempt':result.name,'source_attempt':source.name,'restored_step':a.step})
    print(json.dumps({'completed_attempt':result.name}),flush=True)
    import importlib.util
    def module(name,file):
        spec=importlib.util.spec_from_file_location(name,RUN_DIR/file)
        loaded=importlib.util.module_from_spec(spec);spec.loader.exec_module(loaded);return loaded
    verifier=module('run073_recovery_verify','03_verify.py')
    verifier.verify_attempt(result,config)
    transfer=module('run073_recovery_transfer','15_transfer.py')
    paths=[p for root in (source,result) for p in root.rglob('*') if p.is_file()]
    paths += [RUN_DIR/'prelaunch'/f"remote-preflight-{condition['id']}.json",
              RUN_DIR/f'artifacts/recovery-002/{a.recipe}-completion.json']
    transfer.pack(paths,condition['id'],'002')


if __name__=='__main__':main()
