"""Export the complete canonical training tables after recovery verification."""
import importlib.util
import json
import math
from pathlib import Path

from run_config import RUN_DIR as RUN, write_json


def main():
    spec = importlib.util.spec_from_file_location('run073_table_export', RUN / '23_training_snapshot.py')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    audit = json.loads((RUN / 'artifacts/verification.json').read_text())
    if audit['status'] != 'verified' or audit['condition_count'] != 8:
        raise ValueError('Complete verified training cohort required')
    sources = [helper.record(RUN / 'artifacts/verification.json')]
    summaries, layers, weights = [], [], []
    for name in audit['selected_attempts']:
        path = RUN / 'artifacts/attempts' / name
        metrics = json.loads((path / 'metrics.json').read_text())
        activation = json.loads((path / 'diagnostics/activation_statistics.json').read_text())
        weight = json.loads((path / 'diagnostics/weight_statistics.json').read_text())
        sources.extend(helper.record(path / p) for p in (
            'metrics.json', 'diagnostics/activation_statistics.json', 'diagnostics/weight_statistics.json'))
        condition = metrics['condition']
        common = dict(model_size='14M', recipe='T2/' + ('Ph' if condition['pressure_recipe'] == 'ph' else 'P2'),
                      lambda_value=condition['pressure_weight'], kappa=condition['gate_threshold'], attempt=name)
        by_name = {row['name']: row for row in activation['rows']}
        summary = common | dict(fp16_validation_loss=metrics['validation']['final']['loss'],
            updates=metrics['training']['completed_steps'],
            median_tokens_per_second=metrics['training']['median_tokens_per_second'])
        for site, width in (('h', 512), ('z', 128)):
            rows = [by_name[f'{site}.layer_{layer}'] for layer in range(6)]
            if any(row['total'] != 338 * 2048 * width or row['nonfinite'] for row in rows):
                raise ValueError('Complete finite activation coverage required')
            total = sum(row['total'] for row in rows)
            summary[f'{site}_exact_zero_fraction'] = sum(row['exact_zero_count'] for row in rows) / total
            summary[f'{site}_rms'] = math.sqrt(sum(row['square_sum'] for row in rows) / total)
            for layer, row in enumerate(rows):
                layers.append(common | dict(site=site, layer=layer, total=row['total'],
                    exact_zero_count=row['exact_zero_count'], exact_zero_fraction=row['exact_zero_count'] / row['total'],
                    near_0p001_count=row['threshold_hits']['0.001'], near_0p01_count=row['threshold_hits']['0.01'],
                    rms=row['rms'], l2_norm=row['l2_norm']))
        boundary = metrics['training']['final_boundary']
        for key in ('task_loss', 'pressure_loss', 'weighted_pressure_loss', 'task_gradient_norm',
                    'pressure_gradient_norm', 'task_pressure_gradient_dot', 'task_pressure_gradient_cosine',
                    'adamw_gradient_norm_pre_clip', 'adamw_gradient_norm_post_clip'):
            summary[key] = boundary[key]
        summaries.append(summary)
        weights.extend(common | row for row in weight['rows'])
    output = RUN / 'results'
    outputs = [helper.export(output / name, rows) for name, rows in (
        ('training-checkpoints-complete.csv', summaries), ('training-layers-complete.csv', layers),
        ('training-weights-complete.csv', weights))]
    write_json(output / 'training-tables-provenance.json', dict(status='complete_verified_training',
        source_script=helper.record(Path(__file__)), export_helper=helper.record(RUN / '23_training_snapshot.py'),
        sources=sources, outputs=outputs, precision='canonical FP16 activations; FP32 stored weights',
        documents=500, blocks=338, excluded_tail_tokens=1444))
    lines = ['# Complete Run073 training results', '',
        'Eight L1N conditions completed712 successful updates with no overflow/skipped updates. '
        'Loss and activation statistics use all500 validation documents/338 complete T2048 blocks; '
        '1444 tail tokens are excluded. Fractions pool integer counts before division.', '',
        '| Recipe | Lambda | FP16 loss | h exact zeros | z exact zeros |',
        '|---|---:|---:|---:|---:|']
    lines.extend(f"| {r['recipe']} | {r['lambda_value']:g} | {r['fp16_validation_loss']:.6f} | "
                 f"{r['h_exact_zero_fraction']:.2%} | {r['z_exact_zero_fraction']:.2%} |" for r in summaries)
    lines += ['', '[Checkpoint/gradient table](training-checkpoints-complete.csv), '
        '[layer/near-zero/RMS table](training-layers-complete.csv), '
        '[all stored-weight norms](training-weights-complete.csv), '
        '[source identities](training-tables-provenance.json).', '',
        'FP16 training activations are separate from the BF16 RTX5090 benchmark diagnostics. '
        'Latency and executed MMA/SIMT accounting are reported in the final matched benchmark report. '
        'Logical opportunities and exact zeros establish no runtime gain.', '',
        'Ph was restored at712 for final diagnostics; P2 was restored at512 and completed the unchanged '
        'schedule. Original interrupted trajectories/checkpoints remain retained. GPU continuation is '
        'not claimed bitwise: over183 replayed P2 suffix steps, maximum task-loss difference from the '
        'discarded original suffix was0.00105405. This is one selected complete trajectory per condition, '
        'not an additional scientific replicate.', '', 'Source: [28_training_tables.py](../28_training_tables.py).', '']
    with (output / 'TRAINING-COMPLETE.md').open('x', encoding='utf-8') as handle:
        handle.write('\n'.join(lines))
    print(json.dumps(dict(checkpoints=len(summaries), site_layers=len(layers), weights=len(weights), outputs=outputs)))


if __name__ == '__main__':
    main()
