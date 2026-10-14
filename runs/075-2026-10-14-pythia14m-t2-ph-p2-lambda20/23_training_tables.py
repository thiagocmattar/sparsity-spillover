"""Export the verified four-condition canonical training cohort without inference claims."""
import csv
import hashlib
import json
import math
from pathlib import Path
from run_config import RUN_DIR as RUN, load_config, condition_specs, write_json


def record(path):
    return dict(path=path.relative_to(RUN).as_posix(), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def export(path, rows):
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return record(path)


def main():
    config=load_config();audit=json.loads((RUN/'artifacts/verification.json').read_text())
    if audit['status']!='verified' or sorted(audit['conditions'])!=sorted(c['id'] for c in condition_specs(config)):
        raise ValueError('Complete scientific verification required')
    summaries,layers,weights,sources=[],[],[],[record(RUN/'artifacts/verification.json')]
    for path in sorted((RUN/'artifacts/attempts').iterdir()):
        if not path.is_dir():continue
        metrics=json.loads((path/'metrics.json').read_text())
        activation=json.loads((path/'diagnostics/activation_statistics.json').read_text())
        stored=json.loads((path/'diagnostics/weight_statistics.json').read_text())
        c=metrics['condition'];by_name={r['name']:r for r in activation['rows']}
        common=dict(model_size='14M',recipe='T2/'+('Ph' if c['pressure_recipe']=='ph' else 'P2'),
            pressure_method=c['pressure_method'],lambda_value=c['pressure_weight'],kappa=c['gate_threshold'],attempt=path.name)
        summary=common|dict(fp16_validation_loss=metrics['validation']['final']['loss'],updates=metrics['training']['completed_steps'])
        for site,width in [('h',512),('z',128)]:
            rows=[by_name[f'{site}.layer_{i}'] for i in range(6)]
            if any(r['total']!=338*2048*width or r['nonfinite'] for r in rows):raise ValueError('Full finite coverage required')
            total=sum(r['total'] for r in rows)
            summary[f'{site}_exact_zero_fraction']=sum(r['exact_zero_count'] for r in rows)/total
            summary[f'{site}_rms']=math.sqrt(sum(r['square_sum'] for r in rows)/total)
            layers.extend(common|dict(site=site,layer=i,elements=r['total'],exact_zero_count=r['exact_zero_count'],
                exact_zero_fraction=r['exact_zero_count']/r['total'],near_0p001_count=r['threshold_hits']['0.001'],
                near_0p01_count=r['threshold_hits']['0.01'],rms=r['rms'],l2_norm=r['l2_norm']) for i,r in enumerate(rows))
        boundary=metrics['training']['final_boundary']
        for key in ['task_loss','pressure_loss','weighted_pressure_loss','task_gradient_norm','pressure_gradient_norm',
                    'task_pressure_gradient_dot','task_pressure_gradient_cosine','adamw_gradient_norm_pre_clip','adamw_gradient_norm_post_clip',
                    'trust_scale','pressure_to_task_ratio_raw','pressure_to_task_ratio_final','ol1_effective_pressure_weight']:
            summary[key]=boundary.get(key,'')
        summaries.append(summary);weights.extend(common|r for r in stored['rows'])
        sources.extend(record(path/p) for p in ['metrics.json','diagnostics/activation_statistics.json','diagnostics/weight_statistics.json'])
    if len(summaries)!=len(condition_specs(config)):raise ValueError('Unique complete cohort required')
    output=RUN/'results';output.mkdir(exist_ok=True)
    outputs=[export(output/name,rows) for name,rows in [('training-checkpoints-complete.csv',summaries),
        ('training-layers-complete.csv',layers),('training-weights-complete.csv',weights)]]
    write_json(output/'training-tables-provenance.json',dict(source_script=record(Path(__file__)),sources=sources,outputs=outputs,
        precision='canonical FP16 activations; FP32 stored weights',documents=500,blocks=338,excluded_tail_tokens=1444))
    print(json.dumps(dict(checkpoints=len(summaries),site_layers=len(layers),weights=len(weights))))


if __name__=='__main__':main()
