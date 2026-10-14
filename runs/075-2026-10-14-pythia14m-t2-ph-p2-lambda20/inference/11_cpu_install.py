"""Native forwards and BF16 adapter installation; no custom CUDA evidence."""
import gc
from copy import deepcopy
from pathlib import Path
import sys
import torch
import transformers
from io_utils import RUN, read, write
import replay_hz as replay
from sparsity_research.sites import TOPOLOGIES, Topology
from sparsity_research.pythia import load_checkpoint_pythia, apply_activation_topology

def check(model,identifier,catalog):
    model.eval()
    with torch.inference_mode():
        logits=model(input_ids=torch.arange(16)[None],use_cache=False).logits
        if logits.shape!=(1,16,50304) or not torch.isfinite(logits).all():
            raise ValueError('Finite native full-logit output required')
    model.to(dtype=torch.bfloat16)
    from sparsity_research.pythia import topology_metadata
    expected=set(topology_metadata(model)['active_sites'])
    installations={}
    for mode in ('k050','k050-no-skip'):
        installed=deepcopy(model)
        installations[mode]=replay.install(installed,replay.final_row(mode,catalog))
        for layer in installed.gpt_neox.layers:
            assert layer._run026_joint.gh==('h' in expected)
            assert layer._run026_joint.gz==('z' in expected)
            assert layer._run026_joint.skip==(mode=='k050')
        del installed
    return dict(checkpoint=identifier,native_forward_finite=True,installations=installations)

def main():
    TOPOLOGIES['HZ']=Topology('HZ',('h','z'))
    torch.set_num_threads(1)
    catalog=read(RUN/'provenance/candidates.json')['configurations'];rows=[]
    for cp in read(RUN/'provenance/references.json')['checkpoints']:
        model=load_checkpoint_pythia(transformers.AutoModelForCausalLM,RUN/cp['checkpoint'],torch=torch)
        rows.append(check(model,cp['id'],catalog));del model;gc.collect()
    sys.path.insert(0,str(RUN.parent))
    from run_config import load_config,condition_specs,resolved_condition_config
    from initialization import apply_pythia_14m_initialization,_BASE
    config=load_config()
    for condition in condition_specs(config):
        c=transformers.GPTNeoXConfig(**_BASE.EXPECTED_ARCHITECTURE)
        c.topology_id='HZ';c.site_gate=None
        c.site_gates=resolved_condition_config(config,condition)['model']['site_gates']
        model=apply_activation_topology(transformers.GPTNeoXForCausalLM(c),torch=torch)
        apply_pythia_14m_initialization(model,torch=torch)
        rows.append(check(model,'untrained-development-'+condition['id'],catalog));del model;gc.collect()
    write(RUN/'prelaunch/cpu-install.json',dict(status='passed',rows=rows,
        scope='Five trained retained lambda10 OL1/L1N/Base references and four untrained development models; native CPU FP32 B1/T16 full logits and BF16 K050/no-skip installation. No custom CUDA execution, GPU memory, full validation or latency qualification.'))
    print('Nine native CPU forwards and BF16 K050/no-skip installations passed',flush=True)

if __name__=='__main__':main()
