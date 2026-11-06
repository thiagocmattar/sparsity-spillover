"""Post-hoc explanation of frozen development winners; never promote or retune.

Runs only after the final cohort finishes, under the same exclusive GPU lock.
Uses precisely the original development/confirmation training blocks. Includes
rejected winners, conversion-preserving no-skip and their fixed dense controls.
"""
import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runio import read, write, input_path, source_identity, record, event, module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', choices=['31m','70m'], required=True)
    parser.add_argument('--attempt', required=True)
    parser.add_argument('--selection', required=True)
    parser.add_argument('--deadline-epoch', type=float, required=True)
    parser.add_argument('--local-smoke', action='store_true')
    args = parser.parse_args()
    if not args.local_smoke:
        import fcntl
        lock = (ROOT/'runtime/exclusive-gpu.lock').open('w')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert read(ROOT/'artifacts/pipeline-001/result.json')['status']=='complete'
    dest = ROOT/'artifacts'/args.attempt
    dest.mkdir(parents=True, exist_ok=False)
    cfg = read(ROOT/'config.json')
    selection_path = (ROOT/'artifacts'/args.selection/'selection.json').resolve()
    selection = read(selection_path)
    assert selection['size']==args.size and selection['files']==source_identity()
    write(dest/'provenance.json',{'selection':record(selection_path),
          'local_smoke':args.local_smoke,
          'script':record(Path(__file__)), 'scientific_source':source_identity(),
          'role':'Post-hoc mechanism diagnostic, not an additional selection stage',
          'decision':'Added after 31M policy chose dense at all sites. Examine its frozen development winners, including rejected candidates. Apply the identical rule to 70M. No validation tuning.',
          'scope':'Component host timing includes conversion and consumption. No-skip still converts but consumes original gated X at full K; it is not a pure isolated MMA ablation. CUPTI durations are instrumented and not rescaled to host timing.'})
    import bindings
    replay, previous, old_ops = bindings.setup(args.size,args.local_smoke)
    import torch
    import numpy as np
    from kernels import Linear
    from policy import candidates
    from work import check_operator
    diagnostics = module('run077_posthoc_profiles',ROOT/'diagnostics.py')
    specs = {s['id']:s for s in candidates()}
    manifest = read(ROOT/'provenance/inputs.json')
    data = np.memmap(input_path(manifest['training']),dtype=np.int32,mode='r').reshape(128,2048)
    blocks = [('development',i) for i in range(*cfg['training_development_blocks'])]
    blocks += [('confirmation',i) for i in range(*cfg['training_confirmation_blocks'])]
    cohort = [r for r in manifest['checkpoints'] if r['size']==args.size and r['kappa'] in cfg['selection_thresholds']]
    if args.local_smoke:
        blocks=[('development',0),('confirmation',64)]
        cohort=cohort[:1]
    counters, summaries = {}, {}
    started, done = time.monotonic(), 0
    try:
        with torch.inference_mode(), (dest/'samples.jsonl').open('x') as samples:
            for checkpoint in cohort:
                event(dest,'load',condition=checkpoint['id'])
                model = bindings.load(checkpoint)
                previous(model)
                captured, old, operators, runners = {}, {}, {}, {}
                class Observe:
                    def __init__(self, joint, index):
                        self.joint, self.index = joint, index
                    def __call__(self,h,z,residual):
                        captured[f'h.{self.index}']=h
                        captured[f'z.{self.index}']=z
                        return self.joint(h,z,residual)
                for i, layer in enumerate(model.gpt_neox.layers):
                    old[i]=layer._run026_joint
                    layer._run026_joint=Observe(old[i],i)
                loss_sum, predictions = 0., 0
                for split, index in blocks:
                    if time.time() >= args.deadline_epoch-1200:
                        raise TimeoutError('Preserve retrieval reserve')
                    ids=torch.tensor(data[index].copy(),device='cuda',dtype=torch.long)[None]
                    logits=replay.scaffold.forward(model,ids)
                    loss_sum+=float(torch.nn.functional.cross_entropy(logits[:,:-1].float().reshape(-1,50304),ids[:,1:].reshape(-1),reduction='sum'))
                    predictions+=2047
                    del logits
                    for key, raw in captured.items():
                        site, layer = key.split('.')
                        joint=old[int(layer)]
                        linear=joint.w2 if site=='h' else joint.wo
                        threshold=joint.th if site=='h' else joint.tz
                        x=raw.reshape(2048,-1)
                        if key not in runners:
                            policy=selection['policies'][key]
                            sparse=specs[policy['development_winner']]
                            assert sparse['family']!='dense'
                            choices={'sparse':sparse,'no_skip':{**sparse,'no_skip':True},'dense':specs[policy['dense']]}
                            operators[key]={name:Linear(linear,threshold,s,old_ops) for name,s in choices.items()}
                            runners[key]={name:replay.dense.DenseRunner(op,x.clone(),'graph') for name,op in operators[key].items()}
                            for runner in runners[key].values(): runner.prepare()
                        cell=checkpoint['id']+':'+split+':'+key
                        gated=x.masked_fill(x<float(torch.tensor(threshold,dtype=torch.bfloat16)),0)
                        reference=torch.nn.functional.linear(gated,linear.weight,linear.bias)
                        for name,runner in runners[key].items():
                            runner.stage(x)
                            actual=runner()
                            error=(actual.float()-reference.float()).abs()
                            relative=float(error.norm()/reference.float().norm().clamp_min(1e-20))
                            ok=bool(torch.isfinite(actual).all()) and bool((error<=.25+.02*reference.abs()).all()) and relative<=.02
                            summary=summaries.setdefault(cell+':'+name,{'logs':[],'qualified':True,'max_abs':0.,'max_relative_l2':0.})
                            summary['qualified'] &= ok
                            summary['max_abs']=max(summary['max_abs'],float(error.max()))
                            summary['max_relative_l2']=max(summary['max_relative_l2'],relative)
                            counts=check_operator(operators[key][name],x)
                            accumulated=counters.setdefault(cell+':'+name,{})
                            for field,value in counts.items():
                                if isinstance(value,int): accumulated[field]=accumulated.get(field,0)+value
                                else: accumulated[field]=value
                        def sink(sample):
                            summaries[cell+':'+sample['mode']]['logs'].append(math.log(sample['host_ms']))
                            samples.write(json.dumps({**sample,'cell':cell,'training_block':index})+'\n')
                        replay.dense.paired_probe(runners[key],[x],passes=cfg['component_passes'],seed=cfg['timing_seed']+index,sink=sink)
                        if index==blocks[0][1]:
                            folder=dest/'profiles'/checkpoint['id']/key
                            folder.mkdir(parents=True)
                            diagnostics.profiles(runners[key],[x,x,x,x],folder)
                            compiler={}
                            for name,op in operators[key].items():
                                compiler[name]=[]
                                for number,kernel in enumerate(op.compiled):
                                    for extension in ('ptx','llir'):
                                        if extension in kernel.asm:
                                            (folder/f'{name}-{number}.{extension}').write_text(kernel.asm[extension])
                                    compiler[name].append({'name':kernel.name,'registers':kernel.n_regs,'metadata':str(kernel.metadata)})
                            write(folder/'compiler.json',compiler)
                    done+=1
                    elapsed=time.monotonic()-started
                    event(dest,'diagnostics',condition=checkpoint['id'],blocks=done,total_blocks=len(cohort)*len(blocks),loss=loss_sum/predictions,input_tokens_per_second=done*2048/elapsed,remaining_seconds=(len(cohort)*len(blocks)-done)*elapsed/done)
                    write(dest/'work-progress.json',counters)
                del model, captured, old, operators, runners, runner, raw, x, actual, reference, ids, gated, joint, linear
                gc.collect();torch.cuda.empty_cache()
        for value in summaries.values():
            values=value.pop('logs')
            value.update(host_ms=math.exp(sum(values)/len(values)),observations=len(values))
        write(dest/'summary.json',summaries)
        write(dest/'work.json',counters)
        write(dest/'result.json',{'status':'complete','local_smoke':args.local_smoke,'blocks':done,'elapsed_seconds':time.monotonic()-started})
        event(dest,'complete',blocks=done)
    except Exception as exc:
        write(dest/'result.json',{'status':'failed','error':str(exc),'blocks':done})
        raise


if __name__=='__main__':
    main()
