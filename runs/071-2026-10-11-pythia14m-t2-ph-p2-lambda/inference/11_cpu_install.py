"""Real architecture/reference forwards and adapter installation; no CUDA execution."""
import gc
from copy import deepcopy
import sys
from pathlib import Path
import torch
import transformers
from io_utils import RUN, read, write
from sparsity_research.sites import TOPOLOGIES, Topology
from sparsity_research.pythia import load_checkpoint_pythia, topology_metadata, apply_activation_topology

TOPOLOGIES['HZ']=Topology('HZ',('h','z'))
torch.set_num_threads(1)
import replay_hz as replay
catalog=read(RUN/'provenance/candidates.json')['configurations']
sys.path.insert(0,str(RUN.parent))
from run_config import load_config, condition_specs, resolved_condition_config
from initialization import apply_pythia_14m_initialization, _BASE
rows=[]

def check(model,identifier):
    with torch.inference_mode():
        logits=model(input_ids=torch.arange(16)[None],use_cache=False).logits
        assert logits.shape==(1,16,50304) and torch.isfinite(logits).all()
    model.to(dtype=torch.bfloat16)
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
    rows.append(dict(checkpoint=identifier,installation=installations,native_forward_finite=True))
    print(identifier+' native FP32 CPU and BF16 K050 installation passed',flush=True)

for checkpoint in read(RUN/'provenance/references.json')['checkpoints']:
    model=load_checkpoint_pythia(transformers.AutoModelForCausalLM,RUN/checkpoint['checkpoint'],torch=torch).eval()
    check(model,checkpoint['id']);del model;gc.collect()
for condition in condition_specs(load_config()):
    architecture=transformers.GPTNeoXConfig(**_BASE.EXPECTED_ARCHITECTURE)
    architecture.topology_id='HZ';architecture.site_gate=None
    architecture.site_gates=resolved_condition_config(load_config(),condition)['model']['site_gates']
    model=apply_activation_topology(transformers.GPTNeoXForCausalLM(architecture),torch=torch).eval()
    apply_pythia_14m_initialization(model,torch=torch)
    check(model,condition['id']+'-random-development-model');del model;gc.collect()
write(RUN/'prelaunch/cpu-install.json',dict(status='passed',rows=rows,
    scope='Three retained reference native forwards and six untrained real-14M forwards; BF16 K050 and h/z-only no-skip installations. No CUDA, full validation, memory-fit or latency qualification.'))
