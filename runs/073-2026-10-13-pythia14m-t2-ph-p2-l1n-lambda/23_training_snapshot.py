"""Retain an explicitly partial, verified training snapshot while billing blocks access."""
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from run_config import RUN_DIR as RUN, load_config, condition_specs, write_json


def record(path):
    return dict(path=path.relative_to(RUN).as_posix(), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def export(path, rows):
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return record(path)


def main():
    config = load_config()
    spec = importlib.util.spec_from_file_location('run073_verify_snapshot', RUN/'03_verify.py')
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    output = RUN/'results'
    output.mkdir(exist_ok=True)
    targets = [output/name for name in ('training-checkpoints-001.csv', 'training-layers-001.csv',
               'training-snapshot-001.json', 'TRAINING-SNAPSHOT-001.md')]
    if any(path.exists() for path in targets):
        raise FileExistsError('Retain the closed snapshot; use the full final report later')
    summaries, layers, sources, identifiers = [], [], [], []
    for path in sorted((RUN/'artifacts/attempts').glob('*')):
        if not path.is_dir() or json.loads((path/'manifest.json').read_text())['status'] != 'completed':
            continue
        identifiers.append(verifier.verify_attempt(path, config))
        metrics_path, activation_path = path/'metrics.json', path/'diagnostics/activation_statistics.json'
        metrics = json.loads(metrics_path.read_text())
        activation = json.loads(activation_path.read_text())
        sources.extend(record(p) for p in (path/'manifest.json', metrics_path, activation_path))
        by_name = {row['name']:row for row in activation['rows']}
        condition = metrics['condition']
        common = dict(recipe='T2/'+('Ph' if condition['pressure_recipe']=='ph' else 'P2'),
                      lambda_value=condition['pressure_weight'], kappa=condition['gate_threshold'])
        summary = common | dict(completed_updates=metrics['training']['completed_steps'],
                  canonical_fp16_validation_loss=metrics['validation']['final']['loss'],
                  median_tokens_per_second=metrics['training']['median_tokens_per_second'])
        for site, width in (('h',512), ('z',128)):
            rows = [by_name[f'{site}.layer_{layer}'] for layer in range(6)]
            if any(row['total'] != 338*2048*width or row['nonfinite'] for row in rows):
                raise ValueError('Complete finite activation coverage required')
            total, zero = sum(row['total'] for row in rows), sum(row['exact_zero_count'] for row in rows)
            if any(not isinstance(row['exact_zero_count'],int) for row in rows) or not 0<=zero<=total:
                raise ValueError('Pool integer counts before division')
            summary[f'{site}_exact_zero_fraction'] = zero/total
            summary[f'{site}_rms'] = math.sqrt(sum(row['square_sum'] for row in rows)/total)
        summary.update(latency_ms='', h_mma_bypass_fraction='', z_mma_bypass_fraction='')
        summaries.append(summary)
        for layer in range(6):
            row = common | dict(layer=layer)
            for site in ('h','z'):
                a = by_name[f'{site}.layer_{layer}']
                row.update({f'{site}_elements':a['total'], f'{site}_exact_zero_count':a['exact_zero_count'],
                            f'{site}_exact_zero_fraction':a['exact_zero_count']/a['total'],
                            f'{site}_near_0p001_count':a['threshold_hits']['0.001'],
                            f'{site}_near_0p01_count':a['threshold_hits']['0.01'],
                            f'{site}_rms':a['rms'], f'{site}_l2':a['l2_norm']})
            layers.append(row)
    if len(identifiers)!=len(set(identifiers)) or not summaries:
        raise ValueError('Unique verified completed conditions required')
    outputs = [export(targets[0],summaries), export(targets[1],layers)]
    missing = sorted(set(c['id'] for c in condition_specs(config))-set(identifiers))
    write_json(targets[2],dict(status='partial_verified_training_snapshot',
               created_utc=datetime.now(timezone.utc).isoformat(), completed_conditions=identifiers,
               missing_conditions=missing, expected_conditions=len(condition_specs(config)),
               precision='FP16 canonical training validation', documents=500, complete_blocks=338,
               excluded_tail_tokens=1444, latency_and_mma_status='not_measured',
               source_script=record(Path(__file__)), verifier=record(RUN/'03_verify.py'),
               sources=sources, outputs=outputs))
    text = ['# Run073 partial training snapshot', '',
            'Six completed conditions were copied and hash-verified locally. This is a closed interim',
            'snapshot, not the complete eight-condition result. The final lambda5 pair was interrupted',
            'by a Pod stop at 2026-10-13 19:06:07 UTC. Last observed progress was Ph708/P2691;',
            'their final saved state cannot be inferred from those counters and remains uninspected.', '',
            'RunPod refused restart because the account balance is too low. The stopped Pod',
            '`u2rf7ly40mkbt5` and its 80GB /workspace volume remain retained for rescue.', '',
            'Canonical task loss uses all500 validation documents /338 complete T2048 blocks,',
            'with1,444 tail tokens excluded. Activations use FP16 training validation; pooled',
            'zero fractions divide summed integer counts. These are activation sparsity measurements.',
            '**RTX5090 latency, qualification and executed MMA/SIMT counters are not measured yet.**',
            'Empty CSV cells denote missing measurements, not zero.', '',
            '| Recipe | lambda | Validation loss | h exact zeros | z exact zeros |',
            '|---|---:|---:|---:|---:|']
    text.extend(f"| {r['recipe']} | {r['lambda_value']:g} | {r['canonical_fp16_validation_loss']:.6f} | "
                f"{r['h_exact_zero_fraction']:.2%} | {r['z_exact_zero_fraction']:.2%} |" for r in summaries)
    text += ['', '[Checkpoint table](training-checkpoints-001.csv), [per-layer table](training-layers-001.csv),',
             '[source and coverage identities](training-snapshot-001.json).', '',
             'Source: [23_training_snapshot.py](../23_training_snapshot.py). Same-lambda OL1/Base',
             'references remain sealed for the later matched RTX5090 benchmark. No speedup or',
             'whole-cohort conclusion is supported by this partial snapshot.', '']
    with targets[3].open('x',encoding='utf-8') as handle:
        handle.write('\n'.join(text))
    print(json.dumps(dict(verified_completed=len(identifiers), missing=missing, outputs=outputs)))


if __name__=='__main__':
    main()
