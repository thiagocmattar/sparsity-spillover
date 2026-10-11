"""Audit all measured modes, retaining failed qualification as a negative result."""
import importlib.util,json,sys
from pathlib import Path
from statistics import median
from run_config import RUN_DIR as RUN,load_config,condition_specs,write_json
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v);return v
sys.path.insert(0,str(RUN/'inference'))
from io_utils import read,record,verify,checkpoint_map
timing_helper=load('run071_timing_helper',RUN/'inference/20_analyze.py')
training_verifier=load('run071_training_verifier',RUN/'03_verify.py')
site_helper=load('run071_site_helper',RUN/'21_report.py')
def audit_quality(result):
    if result['status']!='complete' or result['arguments']['smoke']:raise ValueError('Full completed evidence required')
    if set(result['quality'])!={'ph','p2','ph_l1','p2_l1','base'}:raise ValueError('Five checkpoints required')
    modes={};failures={}
    for key,q in result['quality'].items():
        if (q['blocks'],q['prediction_tokens'],q['documents'],q['input_tokens'],q['excluded_tail_tokens'])!=(338,691886,500,692224,1444):
            raise ValueError('Full validation coverage required')
        if not q['pass']['native'] or not q['pass']['native_graph']:raise ValueError('Native execution must qualify')
        for mode,flag in [('eager','native'),('native','native_graph'),('candidate','candidate_graph'),('no_skip','no_skip_graph')]:
            modes[key+'_'+mode]=q['pass'][flag]
        failures[key]={mode:dict(failed_blocks=sum(not g['pass'] for g in gates),blocks=len(gates),max_abs=max(g['max_abs'] for g in gates),max_relative_l2=max(g['relative_l2'] for g in gates)) for mode,gates in q['gates'].items()}
        if any(len(gates)!=338 or {g['input_index'] for g in gates}!=set(range(338)) for gates in q['gates'].values()):
            raise ValueError('Complete unique numerical gates required')
    if all(modes.values())!=result['qualified']:raise ValueError('Qualification flag differs')
    return modes,failures
def collect_job(token):
    root=RUN/'inference';cfg=read(root/'config.json');job_path=root/f'provenance/jobs/lambda-{token}.json';job=read(job_path)
    checkpoints=checkpoint_map(job);processes=[];samples=[];diagnostics={};sources=[];indices=None
    for cp in checkpoints.values():
        for identity in cp['files']+cp['provenance']:verify(identity)
    for i in range(1,cfg['process_replicates']+1):
        path=root/f'artifacts/attempts/lambda-{token}-r{i}-001';v=read(path/'result.json');timing=read(path/'timing.json')
        if v['config']!=record(root/'config.json') or v['input_manifest']!=record(job_path) or v['checkpoints']!=checkpoints:raise ValueError('Input identity differs')
        if v['source_files']!=[record(p) for p in sorted(list(root.glob('*.py'))+list(root.glob('*.sh')))]:raise ValueError('Frozen execution source differs')
        if v['arguments']['replicate']!=i or v['arguments']['attempt']!=path.name:raise ValueError('Fresh replicate identity differs')
        modes,failures=audit_quality(v)
        if len(timing['indices'])!=64 or len(set(timing['indices']))!=64 or any(not 0<=x<338 for x in timing['indices']):raise ValueError('Timing coverage differs')
        if indices is not None and indices!=timing['indices']:raise ValueError('Timing inputs differ')
        indices=timing['indices']
        expected_modes={k+'_'+m for k in checkpoints for m in ('eager','native','candidate','no_skip')}
        if {x['mode'] for x in timing['samples']}!=expected_modes:raise ValueError('Missing execution mode')
        timing_helper.paired_ratio(timing['samples'],'ph_l1_native','ph_native',64,7)
        best=min((m for m in ('base_eager','base_native','base_candidate') if modes[m]),key=lambda m:median(x['host_ms'] for x in timing['samples'] if x['mode']==m))
        ratios={k:timing_helper.geomean(timing_helper.paired_ratio(timing['samples'],a,b,64,7)) for k,a,b in (
            ('ph_l1_native_over_ph_native','ph_l1_native','ph_native'),
            ('p2_l1_native_over_p2_native','p2_l1_native','p2_native'),
            ('base_best_qualified_over_ph_native',best,'ph_native'),
            ('base_best_qualified_over_p2_native',best,'p2_native'))}
        processes.append(dict(attempt=path.name,qualified=v['qualified'],qualified_modes=modes,numerical_failures=failures,native_paired_ratios=ratios,base_best_qualified_mode=best,runtime=v['runtime'],loss=v['loss'],elapsed_seconds=v['elapsed_seconds']))
        samples.extend(timing['samples']);sources.extend(record(path/n) for n in ('result.json','timing.json','quality.json','manifest.json'))
        for key in checkpoints:
            p=path/f'diagnostics-{key}.json'
            if p.exists():
                d=read(p)
                if key in diagnostics or d['status']!='complete' or d['coverage']!=dict(blocks=338,documents=500,input_tokens=692224,excluded_tail_tokens=1444):raise ValueError('Diagnostic coverage differs')
                diagnostics[key]=record(p)
    if set(diagnostics)!=set(checkpoints):raise ValueError('Missing diagnostics')
    host={mode:median(x['host_ms'] for x in samples if x['mode']==mode) for mode in expected_modes}
    ratios={k:timing_helper.geomean([p['native_paired_ratios'][k] for p in processes]) for k in processes[0]['native_paired_ratios']}
    ranges={k:[min(p['native_paired_ratios'][k] for p in processes),max(p['native_paired_ratios'][k] for p in processes)] for k in ratios}
    return dict(pressure_weight=job['pressure_weight'],qualified=all(p['qualified'] for p in processes),processes=processes,native_paired_ratios=ratios,native_process_ratio_ranges=ranges,median_host_ms=host,diagnostics=diagnostics,source_files=sources,input_manifest=record(job_path),canonical_fp16_losses={k:v['canonical_validation_loss'] for k,v in checkpoints.items()},paired_samples_per_comparison=1344)
def main():
    root=RUN/'inference'
    for identity in read(root/'transfer/inventory-001.json')['files']:verify(identity)
    jobs=[collect_job(t) for t in read(root/'config.json')['lambda_tokens']]
    uuids={p['runtime']['gpu_uuid'] for j in jobs for p in j['processes']}
    if len(uuids)!=1 or 'unavailable' in uuids:raise ValueError('One physical GPU required')
    gate_rows=[e['candidate_graph'] for j in jobs for p in j['processes'] for e in p['numerical_failures'].values()]
    failure_summary=dict(checkpoint_processes=len(gate_rows),failed_blocks_range=[min(e['failed_blocks'] for e in gate_rows),max(e['failed_blocks'] for e in gate_rows)],max_relative_l2=max(e['max_relative_l2'] for e in gate_rows),max_abs=max(e['max_abs'] for e in gate_rows),max_loss_delta=max(abs(v['candidate_graph']-v['native']) for j in jobs for p in j['processes'] for v in p['loss'].values()))
    write_json(root/'results/latency-evidence.json',dict(status='evidence_verified',sparse_qualified=all(j['qualified'] for j in jobs),gpu_uuid=next(iter(uuids)),sparse_failure_summary=failure_summary,rows=jobs,source_script=record(Path(__file__),RUN)))
    config=load_config();attempts={}
    for p in (RUN/'artifacts/attempts').iterdir():
        if p.is_dir():
            key=training_verifier.verify_attempt(p,config)
            if key in attempts:raise ValueError('Duplicate scientific condition')
            attempts[key]=p
    if set(attempts)!={c['id'] for c in condition_specs(config)}:raise ValueError('Incomplete cohort')
    rows=[]
    for c in condition_specs(config):
        p=attempts[c['id']];j=next(v for v in jobs if v['pressure_weight']==c['pressure_weight']);key=c['pressure_recipe']
        train=[v for v in (json.loads(s) for s in (p/'events.jsonl').read_text().splitlines()) if v['event']=='train']
        d=read(root/j['diagnostics'][key]['path'])
        rows.append(dict(condition=c,canonical_fp16_loss=read(p/'metrics.json')['validation']['final']['loss'],native_graph_ms=j['median_host_ms'][key+'_native'],sparse_ms=j['median_host_ms'][key+'_candidate'],sparse_qualified=all(x['qualified_modes'][key+'_candidate'] for x in j['processes']),sites={s:site_helper.site_counts(d,s) for s in ('h','z')},cap_active_boundaries=sum(x['ol1_cap_active'] for x in train),median_effective_lambda=median(x['ol1_effective_pressure_weight'] for x in train),median_applied_ratio=median(x['pressure_to_task_ratio_final'] for x in train),source_attempt=p.relative_to(RUN).as_posix()))
    write_json(RUN/'results/results.json',dict(status='evidence_verified',sparse_qualification_status='failed' if not all(j['qualified'] for j in jobs) else 'passed',rows=rows,latency=jobs))
    lines=['# Run071: kappa=0, lambda=1.5/2/5, b=1','',
    'All six 14M training conditions completed712 updates with zero skipped updates or overflows. All training/checkpoint and benchmark archives are hash verified locally. Nine full benchmark processes were collected on one RTX PRO6000 Blackwell GPU.','',
    '**Sparse numerical qualification failed.** Frozen K050 and its h/z no-skip diagnostic exceeded the unchanged logit bound. Native eager and native CUDA graph qualified on every checkpoint and all338 validation blocks in every process. Sparse timings below are retained as unqualified diagnostics and establish no sparse speedup.','',
    'Canonical quality: FP16, all500 MiniPile documents,338 complete2048-token blocks,1444-token excluded tail. Timing: BF16,B1/T2048, all50304 logits, resident inputs; synchronized-host full forward includes recurring gates/detection/packing.64 inputs x7 randomized paired passes x3 fresh processes per lambda (1344 pairs). Setup/capture and equal input staging excluded.','',
    '| Recipe | Lambda | FP16 loss | Native graph ms | Sparse ms (unqualified) | h zero % | z zero % | h MMA bypass % | z MMA bypass % | Capped updates |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        c=row['condition'];h,z=(row['sites'][s] for s in ('h','z'))
        lines.append(f"| T2/{'Ph' if c['pressure_recipe']=='ph' else 'P2'} | {c['pressure_weight']:g} | {row['canonical_fp16_loss']:.6f} | {row['native_graph_ms']:.6f} | {row['sparse_ms']:.6f} | {h['sparsity_percent']:.2f} | {z['sparsity_percent']:.2f} | {h['mma_bypass_percent']:.2f} | {z['mma_bypass_percent']:.2f} | {row['cap_active_boundaries']}/712 |")
    lines+=['','Increasing lambda worsened canonical validation loss in both recipes in this seed. Retained lambda1 references have FP16 loss Ph5.128602 and P2 5.276822; Base5.208583. Thus all six higher-lambda points have worse quality than their recipe-matched lambda1 reference. Ph/P2 differ in tensor averaging and eligible global parameter pools, so the cross-recipe difference does not isolate adding z pressure.','',
    'The zero and MMA columns are BF16 full-coverage counters from the executed candidate path. MMA bypass pools integer bypassed/(issued+bypassed) counts across six layers; it includes SIMT substitution and kernel padding. It is arithmetic accounting, not latency gain. Because that path is numerically unqualified, these counters are descriptive and do not establish a deployable implementation. Native BF16 losses and every numerical gate remain in the raw evidence; canonical FP16 losses are separate.','',
    'Paired qualified native ratios, per-process ranges/modes, all checkpoint losses, logit failure counts/extrema and hardware/source identities are in [latency-evidence.json](../inference/results/latency-evidence.json). Frozen kernels were neither retuned nor given relaxed tolerances. The identical candidate/no-skip behavior in the preliminary smoke does not isolate the numerical cause. One training seed, one device and one workload limit inference.','',
    'Source: [23_report_latency_evidence.py](../23_report_latency_evidence.py); [results.json](results.json); [training verification](../artifacts/verification.json); [benchmark transfer inventory](../inference/transfer/inventory-001.json).']
    if (RUN/'results/COST.json').exists():
        cost=read(RUN/'results/COST.json')
        lines+=['',f"Both owned Pods are deleted after verified retrieval. Estimated total cost USD{cost['estimated_total_usd']:.2f}, within USD30; posted billing is incomplete. [Cost assumptions and receipts](COST.md). All72 model snapshots and18 recovery states are retained locally outside Git."]
    lines+=['',f"Candidate qualification failures occur in {failure_summary['failed_blocks_range'][0]}--{failure_summary['failed_blocks_range'][1]} of338 blocks per checkpoint/process. Maximum relativeL2 is {failure_summary['max_relative_l2']:.6f} (bound.02) and maximum pooled loss delta is {failure_summary['max_loss_delta']:.9f} (bound.001). Those small aggregate errors do not override the failed elementwise logit criterion (atol.25/rtol.02).",'', 'Lambda1 Ph/P2 and Base were trained in historical sessions (Runs041/070/004); the six new conditions ran concurrently on separate A100s. Matching initialization/data/order/budget does not remove training-session nondeterminism. These are one-seed descriptive comparisons; all latency controls were retimed on the same physical benchmark GPU.']
    (RUN/'results/REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Six scientific conditions and nine benchmark processes audited; failed sparse qualification remains explicit',flush=True)
if __name__=='__main__':main()
