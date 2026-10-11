"""Consolidate the six verified conditions and matched qualified latency jobs."""
import importlib.util
import json
from statistics import median
from run_config import RUN_DIR as RUN, condition_specs, load_config, write_json


def site_counts(diagnostic,site):
    activations=[r for r in diagnostic['per_site_layer'] if r['name'].startswith(site+'.layer_')]
    if {r['name'] for r in activations}!={f'{site}.layer_{i}' for i in range(6)} or any(r['nonfinite'] for r in activations):
        raise ValueError('Complete finite site coverage required')
    fields=diagnostic['hybrid_counter_fields']
    work=[[diagnostic['hybrid_counts_by_layer'][str(i)][fields.index(site+suffix)]
           for suffix in ('_mma_issued','_mma_bypassed','_simt_products')] for i in range(6)]
    zeros=sum(r['exact_zero_count'] for r in activations);elements=sum(r['total'] for r in activations)
    issued=sum(r[0] for r in work);bypassed=sum(r[1] for r in work)
    return dict(exact_zero_count=zeros,elements=elements,sparsity_percent=100*zeros/elements,
                issued_mmas=issued,bypassed_mmas=bypassed,mma_bypass_percent=100*bypassed/(issued+bypassed),
                simt_products=sum(r[2] for r in work))


def main():
    spec=importlib.util.spec_from_file_location('run071_verify',RUN/'03_verify.py')
    verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)
    config=load_config();latency=json.loads((RUN/'inference/results/latency.json').read_text())
    if latency['status']!='verified':raise ValueError('Verified latency required')
    attempts={}
    for path in (RUN/'artifacts/attempts').glob('*'):
        if path.is_dir():attempts[verifier.verify_attempt(path,config)]=path
    if set(attempts)!={c['id'] for c in condition_specs(config)}:raise ValueError('Complete unique cohort required')
    rows=[]
    for condition in condition_specs(config):
        path=attempts[condition['id']];metrics=json.loads((path/'metrics.json').read_text())
        events=[json.loads(line) for line in (path/'events.jsonl').read_text().splitlines()]
        updates=[r for r in events if r['event']=='train']
        timing=next(r for r in latency['rows'] if r['pressure_weight']==condition['pressure_weight'])
        key=condition['pressure_recipe'];relative=timing['diagnostics'][key]['path']
        diagnostic=json.loads((RUN/'inference'/relative).read_text())
        rows.append(dict(condition=condition,source_attempt=path.relative_to(RUN).as_posix(),
            canonical_fp16_loss=metrics['validation']['final']['loss'],bf16_loss=timing['bf16_losses'][key]['candidate_graph'],
            sparse_host_ms=timing['median_host_ms'][key+'_candidate'],native_graph_host_ms=timing['median_host_ms'][key+'_native'],
            paired_ratios={k:v for k,v in timing['paired_ratios'].items() if key in k},
            sites={site:site_counts(diagnostic,site) for site in ('h','z')},
            ol1=dict(cap_active_boundaries=sum(r['ol1_cap_active'] for r in updates),boundaries=len(updates),
                median_raw_ratio=median(r['pressure_to_task_ratio_raw'] for r in updates),
                median_applied_ratio=median(r['pressure_to_task_ratio_final'] for r in updates),
                median_effective_weight=median(r['ol1_effective_pressure_weight'] for r in updates)),
            latency_input_manifest=timing['input_manifest']))
    write_json(RUN/'results/results.json',dict(status='verified',rows=rows,latency=latency))
    lines=['# T2/Ph and T2/P2 lambda sweep, kappa=0, b=1','',
        'Full 500-document validation: 338 blocks; 1,444-token tail excluded. Training seed 1234. '
        'Canonical FP16 quality is separate from BF16 benchmark quality. Latency: RTX PRO 6000 Blackwell, '
        'B1/T2048, full logits, resident-input synchronized-host full forward.','',
        '| Recipe | Lambda | FP16 loss | Sparse ms | Native graph ms | h zero % | z zero % | h MMA bypass % | z MMA bypass % | Capped updates |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        c=row['condition'];h,z=(row['sites'][s] for s in ('h','z'))
        lines.append(f"| T2/{'Ph' if c['pressure_recipe']=='ph' else 'P2'} | {c['pressure_weight']:g} | "
            f"{row['canonical_fp16_loss']:.6f} | {row['sparse_host_ms']:.6f} | {row['native_graph_host_ms']:.6f} | "
            f"{h['sparsity_percent']:.2f} | {z['sparsity_percent']:.2f} | {h['mma_bypass_percent']:.2f} | "
            f"{z['mma_bypass_percent']:.2f} | {row['ol1']['cap_active_boundaries']}/712 |")
    lines += ['', 'MMA bypass is pooled bypassed/(issued+bypassed), including SIMT substitution. '
        'It is distinct from logical opportunity and latency gain. Compare quality with latency and the '
        'retimed lambda=1/Base controls; old RTX5090 timings are not controls for this GPU. '
        'One training seed; Ph/P2 also differ in tensor averaging and eligible parameter pools.']
    (RUN/'results/REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Six conditions consolidated; interpret the measured frontier before promoting findings.')


if __name__=='__main__':main()
