"""Export measured Run073 tables after the frozen evidence audit."""
import csv
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'inference'))
from io_utils import read, record, verify, write


def export(name, rows):
    path = ROOT / 'results' / name
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return record(path, ROOT)


def fraction(numerator, denominator):
    if not isinstance(numerator, int) or not isinstance(denominator, int):
        raise ValueError('Integer count pooling required')
    if not 0 <= numerator <= denominator or denominator <= 0:
        raise ValueError('Invalid count denominator')
    return numerator / denominator


def main():
    evidence_path = ROOT / 'inference/results/latency-evidence.json'
    evidence = read(evidence_path)
    if evidence['status'] != 'evidence_verified':
        raise ValueError('Frozen evidence audit required first')
    gates = [(mode, row) for job in evidence['rows'] for process in job['processes']
             for modes in process['numerical_failures'].values() for mode, row in modes.items()]
    qualification = {mode: dict(checkpoint_process_checks=sum(m == mode for m, _ in gates),
        failed_blocks=sum(row['failed_blocks'] for m, row in gates if m == mode),
        max_abs=max(row['max_abs'] for m, row in gates if m == mode),
        max_relative_l2=max(row['max_relative_l2'] for m, row in gates if m == mode))
        for mode in sorted({m for m, _ in gates})}
    write(ROOT / 'results/qualification-summary.json', dict(source=record(evidence_path, ROOT),
          source_script=record(__file__, ROOT), gpu_uuid=evidence['gpu_uuid'], modes=qualification,
          blocks_per_check=338, maximum_reserved_gib=max(p['peak_reserved_bytes']
          for j in evidence['rows'] for p in j['processes']) / 1024**3))
    summaries, layers, weights, sources = [], [], [], [record(evidence_path, ROOT)]
    for job in evidence['rows']:
        for key, identity in job['diagnostics'].items():
            path = verify(identity)
            sources.append(record(path, ROOT))
            d = read(path)
            by_name = {row['name']: row for row in d['per_site_layer']}
            pooled = {}
            for site in ('h', 'z'):
                selected = [by_name[f'{site}.layer_{layer}'] for layer in range(6)]
                pooled[site] = fraction(sum(row['exact_zero_count'] for row in selected),
                                        sum(row['total'] for row in selected))
                for row in selected:
                    if row['total'] != 338 * 2048 * (512 if site == 'h' else 128):
                        raise ValueError('Complete per-layer activation coverage differs')
                    if row['finite'] != row['total'] or row['nonfinite']:
                        raise ValueError('Finite complete activations required')
                    if not math.isclose(row['rms'] ** 2, row['square_sum'] / row['total'], rel_tol=1e-12):
                        raise ValueError('Activation RMS identity differs')
            counters = {layer: dict(zip(d['hybrid_counter_fields'], values, strict=True))
                        for layer, values in d['hybrid_counts_by_layer'].items()}
            bypass = {site: fraction(sum(row[f'{site}_mma_bypassed'] for row in counters.values()),
                       sum(row[f'{site}_mma_issued'] + row[f'{site}_mma_bypassed']
                           for row in counters.values())) for site in ('h', 'z')}
            mode = job['best_qualified_modes'][key]
            losses = [process['loss'][key]['native'] for process in job['processes']]
            if len(set(losses)) != 1:
                raise ValueError('Repeated native losses differ; report individually')
            common = dict(model_size='14M', timing_group=job['pressure_weight'], checkpoint=key,
                          recipe='Base' if key == 'base' else ('T2/Ph' if key.startswith('ph') else 'T2/P2'),
                          kappa='' if key == 'base' else 0,
                          pressure_method='none' if key == 'base' else ('orthogonal_l1' if key.endswith('_ol1') else 'l1_naive'),
                          lambda_value='' if key == 'base' else job['pressure_weight'])
            summaries.append(common | dict(fp16_loss=job['canonical_fp16_losses'][key],
                bf16_native_loss=losses[0], qualified_mode=mode,
                host_ms=job['median_host_ms'][mode], cuda_ms=job['median_cuda_ms'][mode],
                native_eager_host_ms=job['median_host_ms'][key+'_eager'],
                native_graph_host_ms=job['median_host_ms'][key+'_native'],
                k050_host_ms=job['median_host_ms'][key+'_candidate'],
                base_native_eager_host_ms=job['median_host_ms']['base_eager'],
                base_native_graph_host_ms=job['median_host_ms']['base_native'],
                base_strongest_qualified_mode=job['best_qualified_modes']['base'],
                base_strongest_qualified_host_ms=job['median_host_ms'][job['best_qualified_modes']['base']],
                base_over_model_paired=job['qualified_paired_comparisons'][key]['base_best_over_checkpoint_best'],
                base_ratio_process_min=job['qualified_paired_comparisons'][key]['process_range'][0],
                base_ratio_process_max=job['qualified_paired_comparisons'][key]['process_range'][1],
                same_lambda_ol1_over_model_paired=job['qualified_same_lambda_ol1_comparisons'][key+'_best']['reference_over_new']
                    if key in ('ph','p2') else '',
                k050_qualified=job['qualified_modes'][key+'_candidate'],
                peak_reserved_gib=max(p['peak_reserved_bytes'] for p in job['processes']) / 1024**3,
                h_exact_zero_fraction=pooled['h'], z_exact_zero_fraction=pooled['z'],
                h_mma_bypass_fraction=bypass['h'], z_mma_bypass_fraction=bypass['z']))
            for layer in range(6):
                row = common | dict(layer=layer)
                for site in ('h', 'z'):
                    activation, counter = by_name[f'{site}.layer_{layer}'], counters[str(layer)]
                    row.update({f'{site}_elements': activation['total'],
                        f'{site}_exact_zero_count': activation['exact_zero_count'],
                        f'{site}_exact_zero_fraction': fraction(activation['exact_zero_count'], activation['total']),
                        f'{site}_near_0p001_count': activation['threshold_hits']['0.001'],
                        f'{site}_near_0p01_count': activation['threshold_hits']['0.01'],
                        f'{site}_rms': activation['rms'], f'{site}_l2': activation['l2_norm'],
                        f'{site}_mma_issued': counter[f'{site}_mma_issued'],
                        f'{site}_mma_bypassed': counter[f'{site}_mma_bypassed'],
                        f'{site}_mma_bypass_fraction': fraction(counter[f'{site}_mma_bypassed'],
                           counter[f'{site}_mma_issued'] + counter[f'{site}_mma_bypassed']),
                        f'{site}_simt_products': counter[f'{site}_simt_products']})
                layers.append(row)
            weights.extend(common | row for row in d['native_weight_statistics'])
    outputs = [export('checkpoint-metrics.csv', summaries), export('per-layer-metrics.csv', layers),
               export('weight-statistics.csv', weights)]
    write(ROOT / 'results/table-provenance.json', dict(source_script=record(__file__, ROOT),
        sources=sources, outputs=outputs, gpu_uuid=evidence['gpu_uuid'],
        rows=dict(checkpoints=len(summaries), layers=len(layers), weights=len(weights))))
    report = ROOT / 'results/REPORT.md'
    text = report.read_text(encoding='utf-8').split('\n## Diagnostics tables')[0]
    text = text.replace('(latency-evidence.json)', '(../inference/results/latency-evidence.json)')
    text = text.replace('(../21_report.py)', '(../inference/21_report.py)')
    text += '\n## Diagnostics tables\n\n'
    text += ('[Checkpoint metrics](checkpoint-metrics.csv) include separate FP16/BF16 losses, '
        'qualified host/CUDA latency, native eager/graph and K050 absolute timings, paired strongest-Base '
        'and same-lambda OL1 comparisons, process ranges, peak process memory and pooled h/z sparsity/MMA bypass. '
        '[Per-layer metrics](per-layer-metrics.csv) retain all six layers, integer exact/near-zero counts, '
        'RMS/L2, issued/bypassed MMA atoms and SIMT products. '
        '[Weight statistics](weight-statistics.csv) retain every native parameter norm. '
        '[Table provenance](table-provenance.json) records verified source/output identities and '
        '[22_tables.py](../22_tables.py).\n\n'
        'Four timing groups use their same-lambda OL1 references and repeat Base; rows are identified by group and checkpoint. '
        'Fractions pool integer counts before division. Near-zero counts include exact zeros. '
        'MMA bypass is bypassed/(issued+bypassed), including padding/SIMT substitution; it is arithmetic accounting. '
        'Peak reserved memory is the process peak across all five checkpoints, not a checkpoint-specific measurement.\n')
    text += ('Native eager is the PyTorch application baseline. Native graph and frozen K050 are retained '
             'qualified implementations; the primary Base comparator is the fastest qualified same-session mode. '
             'Raw K050 latency is reported with its qualification flag and is eligible for mode selection only when qualified. '
             'MMA/SIMT counters describe frozen K050; the selected latency mode may differ.\n')
    text += ('\n[Qualification summary](qualification-summary.json) pools the 60 checkpoint/process checks '
             'per implementation across all338 blocks each.\n')
    report.write_text(text, encoding='utf-8')
    print(f'Exported {len(summaries)} checkpoint rows, {len(layers)} layer rows and {len(weights)} weight rows')


if __name__ == '__main__':
    main()
