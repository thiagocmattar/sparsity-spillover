"""Reduce qualified same-input latency pairs, retaining physical-GPU and precision identity."""
import math
from statistics import mean, median
from io_utils import RUN, read, write, record, verify, checkpoint_map

def geomean(values):
    if not values or any(not math.isfinite(v) or v<=0 for v in values):
        raise ValueError('Positive finite values required')
    return math.exp(mean(math.log(v) for v in values))

def paired_ratio(samples,numerator,denominator,inputs,passes):
    grouped={}
    for row in samples:
        key=(row['repeat'],row['input_index'])
        by_key=grouped.setdefault(row['mode'],{})
        if key in by_key:raise ValueError('Duplicate timing pair')
        by_key[key]=row['host_ms']
    expected={(r,i) for r in range(passes) for i in range(inputs)}
    if any(set(values)!=expected for values in grouped.values()):raise ValueError('Unmatched timing coverage')
    if numerator not in grouped or denominator not in grouped:raise ValueError('Missing comparison mode')
    return [grouped[numerator][key]/grouped[denominator][key] for key in sorted(expected)]

def reduce_job(token):
    cfg=read(RUN/'config.json');job_path=RUN/f'provenance/jobs/lambda-{token}.json';job=read(job_path)
    checkpoints=checkpoint_map(job)
    required_modes={p+'_'+m for p in checkpoints for m in ('eager','native','candidate','no_skip')}
    processes=[];host={};cuda={};pairs={};sources=[];indices=None;diagnostics={}
    for replicate in range(1,cfg['process_replicates']+1):
        path=RUN/f'artifacts/attempts/lambda-{token}-r{replicate}-001'
        r=read(path/'result.json');timing=read(path/'timing.json')
        if r['status']!='complete' or not r.get('qualified'):raise ValueError('Complete qualified process required')
        if r['config']!=record(RUN/'config.json') or r['input_manifest']!=record(job_path) or r['checkpoints']!=checkpoints:
            raise ValueError('Config/checkpoint identity differs')
        if r['source_files']!=[record(p) for p in sorted(list(RUN.glob('*.py'))+list(RUN.glob('*.sh')))]:
            raise ValueError('Execution source differs')
        if r['arguments']['replicate']!=replicate or r['arguments']['smoke']:raise ValueError('Fresh scientific replicate required')
        if len(timing['indices'])!=cfg['timing_inputs'] or len(set(timing['indices']))!=cfg['timing_inputs'] or any(not 0<=i<338 for i in timing['indices']):
            raise ValueError('Unique timing inputs required')
        if indices is not None and indices!=timing['indices']:raise ValueError('Timing inputs differ')
        indices=timing['indices']
        if set(row['mode'] for row in timing['samples'])!=required_modes:raise ValueError('Incomplete execution modes')
        for p,q in r['quality'].items():
            if q['blocks']!=338 or q['prediction_tokens']!=691886 or not all(q['pass'].values()):
                raise ValueError('Full numerical qualification required')
        comparisons={'ph_l1_over_ph_sparse':('ph_l1_candidate','ph_candidate'),
                     'p2_l1_over_p2_sparse':('p2_l1_candidate','p2_candidate'),
                     'ph_over_p2_sparse':('ph_candidate','p2_candidate'),
                     'ph_over_p2_native_graph':('ph_native','p2_native')}
        base_mode=min(('base_eager','base_native','base_candidate'),
                      key=lambda mode:median(s['host_ms'] for s in timing['samples'] if s['mode']==mode))
        for p in ('ph','p2'):
            comparisons['base_best_over_'+p+'_sparse']=(base_mode,p+'_candidate')
        for p in checkpoints:
            comparisons[p+'_native_over_sparse']=(p+'_native',p+'_candidate')
            comparisons[p+'_no_skip_over_sparse']=(p+'_no_skip',p+'_candidate')
        local={}
        for name,(a,b) in comparisons.items():
            values=paired_ratio(timing['samples'],a,b,cfg['timing_inputs'],cfg['timing_passes'])
            local[name]=geomean(values);pairs.setdefault(name,[]).extend(values)
        for sample in timing['samples']:
            host.setdefault(sample['mode'],[]).append(sample['host_ms'])
            cuda.setdefault(sample['mode'],[]).append(sample['cuda_ms'])
        processes.append(dict(attempt=path.name,ratios=local,base_best_mode=base_mode,
                              loss=r['loss'],quality=r['quality'],runtime=r['runtime'],elapsed_seconds=r['elapsed_seconds']))
        sources += [record(path/n) for n in ('result.json','timing.json','quality.json','manifest.json')]
        for p in checkpoints:
            diagnostic=path/f'diagnostics-{p}.json'
            if diagnostic.exists():
                d=read(diagnostic)
                if p in diagnostics or d['status']!='complete' or d['coverage']!=dict(blocks=338,documents=500,input_tokens=692224,excluded_tail_tokens=1444):
                    raise ValueError('Complete unique diagnostics required')
                diagnostics[p]=record(diagnostic)
    if set(diagnostics)!=set(checkpoints):raise ValueError('Missing checkpoint diagnostics')
    return dict(kappa=job['kappa'],pressure_weight=job['pressure_weight'],qualified=True,
        paired_ratios={k:geomean(v) for k,v in pairs.items()},
        process_ratio_ranges={k:[min(p['ratios'][k] for p in processes),max(p['ratios'][k] for p in processes)] for k in pairs},
        median_host_ms={k:median(v) for k,v in host.items()},geomean_host_ms={k:geomean(v) for k,v in host.items()},
        median_cuda_ms={k:median(v) for k,v in cuda.items()},
        tokens_per_second_from_median={k:2048*1000/median(v) for k,v in host.items()},
        bf16_losses=processes[0]['loss'],canonical_fp16_losses={p:r['canonical_validation_loss'] for p,r in checkpoints.items()},
        processes=processes,diagnostics=diagnostics,source_files=sources,input_manifest=record(job_path),paired_samples_per_comparison=cfg['timing_inputs']*cfg['timing_passes']*cfg['process_replicates'])

def collect():
    for row in read(RUN/'transfer/inventory-001.json')['files']:verify(row)
    rows=[reduce_job(k) for k in read(RUN/'config.json')['lambda_tokens']]
    uuids={p['runtime']['gpu_uuid'] for row in rows for p in row['processes']}
    if len(uuids)!=1 or 'unavailable' in uuids:raise ValueError('One physical GPU required')
    return dict(status='verified',precision='BF16 inference; canonical FP16 training losses retained separately',
        workload='B1/T2048 uncached causal full forward, all50304 logits; resident inputs; recurring gates/detection/packing included',
        gpu_uuid=next(iter(uuids)),rows=rows,source_script=record(RUN/'20_analyze.py'))

if __name__=='__main__':
    result=collect();write(RUN/'results/latency.json',result);print('Nine paired benchmark processes verified',flush=True)
