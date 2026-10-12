"""All nine retained native CPU forwards and BF16 adapter installations."""
import gc
from copy import deepcopy
import torch
import transformers
from io_utils import RUN, read, write, checkpoint_map
import replay_hz as replay
from sparsity_research.sites import TOPOLOGIES, Topology
from sparsity_research.pythia import load_checkpoint_pythia, topology_metadata


def main():
    TOPOLOGIES['HZ'] = Topology('HZ', ('h','z'))
    torch.set_num_threads(1)
    catalog = read(RUN/'provenance/candidates.json')['configurations']
    checkpoints = {}
    for token in read(RUN/'config.json')['lambda_tokens']:
        for cp in checkpoint_map(read(RUN/f'provenance/jobs/lambda-{token}.json')).values():
            checkpoints[cp['id']] = cp
    rows = []
    for identifier, cp in checkpoints.items():
        model = load_checkpoint_pythia(transformers.AutoModelForCausalLM,
            RUN/cp['checkpoint'], torch=torch).eval()
        with torch.inference_mode():
            logits = model(input_ids=torch.arange(16)[None], use_cache=False).logits
            if logits.shape != (1,16,50304) or not torch.isfinite(logits).all():
                raise ValueError('Finite native full-logit output required')
        model.to(dtype=torch.bfloat16)
        expected = set(topology_metadata(model)['active_sites'])
        installations = {}
        for mode in ('k050','k050-no-skip'):
            installed = deepcopy(model)
            installations[mode] = replay.install(installed,replay.final_row(mode,catalog))
            for layer in installed.gpt_neox.layers:
                assert layer._run026_joint.gh == ('h' in expected)
                assert layer._run026_joint.gz == ('z' in expected)
                assert layer._run026_joint.skip == (mode=='k050')
            del installed
        rows.append(dict(checkpoint=identifier, native_forward_finite=True, installations=installations))
        print(identifier+' passed native CPU forward and BF16 installation', flush=True)
        del model, logits
        gc.collect()
    write(RUN/'prelaunch/cpu-install.json', dict(status='passed', rows=rows,
        scope='Nine trained retained checkpoints; native CPU FP32 B1/T16 full logits; BF16 K050/no-skip installation only. No custom CUDA execution, complete validation, GPU memory or timing qualification.'))


if __name__ == '__main__':
    main()
