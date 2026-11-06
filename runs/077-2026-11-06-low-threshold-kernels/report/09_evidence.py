"""Post-hoc paired uncertainty and scoped work accounting; never choose kernels."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runio import read, write, record


def paired_interval(samples, reference, candidate):
    rows = []
    for trial in samples:
        values = {(s['repeat'], s['input_index'], s['mode']): s['host_ms'] for s in trial}
        if len(values) != len(trial):
            raise ValueError('Duplicate timing cell')
        rows.append([np.mean([math.log(values[j, i, reference]/values[j, i, candidate])
                              for j in range(7)]) for i in range(64)])
    x = np.asarray(rows)
    if x.shape != (3, 64) or not np.isfinite(x).all():
        raise ValueError('Incomplete paired cohort')
    rng = np.random.default_rng(2514)
    # Shared input identities recur across all three processes.
    draws = []
    for _ in range(4000):
        inputs = rng.integers(0, 64, 64)
        processes = rng.integers(0, 3, 3)
        draws.append(x[processes[:, None], inputs[None, :]].mean())
    return {'speedup': float(np.exp(x.mean())),
            'latency_reduction_fraction': float(1-np.exp(-x.mean())),
            'process_speedups': np.exp(x.mean(1)).tolist(),
            'crossed_process_input_95': np.exp(np.quantile(draws, [.025, .975])).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    args = parser.parse_args()
    subprocess.run([sys.executable, str(ROOT/'08_reduce.py'), '--artifacts', str(args.artifacts),
                    '--output', str(args.output)], check=True)
    table = read(args.output/'complete-results.json')
    manifest = read(ROOT/'provenance/inputs.json')
    policy_by_size, source_identities, evidence, sources = {}, set(), {}, []
    expected_inputs = np.random.default_rng(2504).choice(338, 64, replace=False).tolist()
    for checkpoint in manifest['checkpoints']:
        cid = checkpoint['id']
        runs, samples, qualities = [], [], []
        for replicate in (1, 2, 3):
            folder, = args.artifacts.glob(f'final-{cid}-r{replicate}-*')
            result, timing, quality = [read(folder/name) for name in ('result.json', 'timing.json', 'quality.json')]
            if timing['indices'] != expected_inputs:
                raise ValueError('Timing input identities differ')
            rows = [json.loads(line) for line in (folder/'samples.jsonl').read_text().splitlines()]
            if len(rows) != 7*7*64 or any(s['output_shape'] != [1, 2048, 50304] or s['host_ms'] <= 0 for s in rows):
                raise ValueError('Incomplete full-logit timing cohort')
            key = checkpoint['size']
            if policy_by_size.setdefault(key, result['selection_sha256']) != result['selection_sha256']:
                raise ValueError('Policy changed across thresholds')
            source_identities.add(json.dumps(result['source'], sort_keys=True))
            runs.append(result); samples.append(rows); qualities.append(quality)
            sources.extend(record(folder/name, args.artifacts) for name in ('result.json', 'samples.jsonl', 'quality.json'))
        contrasts = {}
        for ref, candidate in [(m, 'new') for m in ('native', 'previous', 'dense', 'no_skip', 'h_dense', 'z_dense')] + [('native', 'dense')]:
            contrast = paired_interval(samples, ref+'_graph', candidate+'_graph')
            contrast['qualified'] = all(r['qualified'][ref+'_graph'] and r['qualified'][candidate+'_graph'] for r in runs)
            contrast['usable_speedup'] = contrast['speedup'] if contrast['qualified'] else None
            contrasts[ref+'_to_'+candidate] = contrast
        diagnostic_folder, = args.artifacts.glob(f'final-{cid}-r1-*')
        diagnostic = read(diagnostic_folder/'diagnostics.json')
        sparse = {k:v for k,v in diagnostic['work'].items() if 'padded_tensorcore_product_positions' in v}
        denominator = sum(v['same_tiling_dense_product_positions'] for v in sparse.values())
        actual = sum(v['padded_tensorcore_product_positions'] for v in sparse.values())
        logical_sparse = sum(v['logical_dense_products'] for v in sparse.values())
        logical_all = sum(v['logical_dense_products'] for v in diagnostic['work'].values())
        checkpoint_rows = [r for r in table['rows'] if r['condition']==cid]
        existing = min((r for r in checkpoint_rows if r['mode'] in ('native','previous') and r['qualified']),
                       key=lambda r:r['latency_ms'])
        new_row = next(r for r in checkpoint_rows if r['mode']=='new')
        evidence[cid] = {'contrasts':contrasts,
            'strongest_existing_reference':existing,
            'new_speedup_vs_strongest_existing':existing['latency_ms']/new_row['latency_ms'] if new_row['qualified'] else None,
            'max_abs_pooled_loss_delta_new':max(abs(r['loss']['new_graph']-r['loss']['native']) for r in runs),
            'new_numerical_checks':{
                'block_evaluations':sum(len(q['gates']['new_graph']) for q in qualities),
                'max_abs_logit_error':max(g['max_abs'] for q in qualities for g in q['gates']['new_graph']),
                'max_relative_l2':max(g['relative_l2'] for q in qualities for g in q['gates']['new_graph']),
                'all_pass':all(g['pass'] for q in qualities for g in q['gates']['new_graph'])},
            'selected_sparse_sites':list(sparse), 'sparse_site_work':sparse,
            'sparse_site_padded_product_positions':actual,
            'sparse_site_same_tiling_dense_positions':denominator,
            'sparse_site_work_bypass_fraction':1-actual/denominator if denominator else None,
            'sparse_site_padded_work_over_ideal_dense_products':actual/logical_sparse if logical_sparse else None,
            'sparse_site_row_padding_positions':sum(v['row_padding_product_positions'] for v in sparse.values()),
            'sparse_site_fraction_of_logical_hz_dense_products':logical_sparse/logical_all,
            'diagnostic_source':record(diagnostic_folder/'diagnostics.json', args.artifacts)}
    if len(source_identities) != 1:
        raise ValueError('Scientific source identity changed within final cohort')
    base_references = {}
    for size in ('31m', '70m'):
        base = [r for r in table['rows'] if r['size']==size and r['kappa'] is None]
        base_references[size] = {'native':next(r for r in base if r['mode']=='native'),
                                 'efficient_dense':next(r for r in base if r['mode']=='dense'),
                                 'strongest_qualified':min((r for r in base if r['qualified']), key=lambda r:r['latency_ms'])}
    write(args.output/'evidence.json', {'conditions':evidence, 'sources':sources,
          'base_references':base_references,
          'gpu_uuid':table['gpu_uuid'], 'policy_sha256_by_size':policy_by_size,
          'method':'Seven paired log-ratios averaged per input; jointly resample 64 shared input identities and three processes, 4000 draws, seed2514. This is conditional on the measured checkpoints, inputs and physical GPU, not training-seed or hardware-population uncertainty.',
          'work_scope':'Padded tensor-core work of selected sparse projections only. Vendor/dense instruction counts are unmeasured. Work bypass is neither a model-wide speedup nor a directly sampled hardware instruction count.',
          'comparison_scope':'Within-checkpoint contrasts are paired. Cross-checkpoint Base ratios in complete-results.json are separate fresh processes in the same hardware session; they are not within-process paired contrasts.',
          'script':record(Path(__file__))})
    print(json.dumps({cid:{name:round(v['speedup'],4) for name,v in e['contrasts'].items()}
                      for cid,e in evidence.items()}, indent=2))


if __name__ == '__main__':
    main()
