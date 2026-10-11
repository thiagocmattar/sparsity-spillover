"""Check source hashes, integer pooling and rendered tables against raw records."""
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN = REPO / 'runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def markdown_tables(name):
    tables = []; current = None
    for line in (HERE / 'results' / name).read_text(encoding='utf-8').splitlines():
        if line.startswith('| '):
            cells = [c.strip().replace(r'\|', '|') for c in re.split(r'(?<!\\)\|', line.strip('|'))]
            if all(c.replace('-', '').replace(':', '') == '' for c in cells):
                continue
            if current is None:
                current = dict(headers=cells, rows=[]); tables.append(current)
            else:
                assert len(cells) == len(current['headers']), (name, cells)
                current['rows'].append(cells)
        else:
            current = None
    return tables


def main():
    data = read(HERE / 'data/tables.json')
    for source in data['sources']:
        p = REPO / source['path']; content = p.read_bytes()
        assert len(content) == source['bytes'], p
        assert hashlib.sha256(content).hexdigest() == source['sha256'], p
    assert data['sparse_qualified'] is False
    assert len(data['models']) == 9 and len(data['benchmark_groups']) == 3
    evidence = read(RUN / 'inference/results/latency-evidence.json')
    canonical_count = 0; bf16_count = 0; boundaries = 0; weight_layers = 0
    for model in data['models']:
        original = REPO / model['source_attempt']
        assert read(original / 'metrics.json')['validation']['final']['loss'] == model['canonical_loss']
        raw = read(original / 'diagnostics/activation_statistics.json')['rows']
        for row in model['canonical_fp16']['canonical']['per_layer']:
            source = next(r for r in raw if r['name'] == f"{row['site']}.layer_{row['layer']}")
            assert row['exact_zero_count'] == source['exact_zero_count']
            assert row['total'] == source['total']
            assert row['threshold_hits'] == source['threshold_hits']
            assert row['square_sum'] == source['square_sum']
            assert math.isclose(row['rms'], math.sqrt(source['square_sum'] / source['finite']), rel_tol=1e-14)
            canonical_count += 1
        group = next(g for g in evidence['rows']
                     if g['pressure_weight'] == (model['lambda'] if model['lambda'] > 1 else 1.5))
        raw_runtime = read(RUN / 'inference' / group['diagnostics'][model['benchmark_key']]['path'])
        for site in ('h', 'z'):
            rows = [r for r in model['runtime_bf16']['per_layer'] if r['site'] == site]
            aggregate = model['runtime_bf16']['pooled'][site]
            for field in ('total', 'finite', 'exact_zero_count', 'mma_issued', 'mma_bypassed',
                          'mma_total', 'simt_products'):
                assert aggregate[field] == sum(r[field] for r in rows)
            assert aggregate['zero_percent'] == 100 * aggregate['exact_zero_count'] / aggregate['total']
            assert aggregate['mma_bypass_percent'] == 100 * aggregate['mma_bypassed'] / aggregate['mma_total']
            for row in rows:
                source = next(r for r in raw_runtime['per_site_layer']
                              if r['name'] == f"{site}.layer_{row['layer']}")
                assert row['total'] == source['total'] and row['exact_zero_count'] == source['exact_zero_count']
                counters = raw_runtime['hybrid_counts_by_layer'][str(row['layer'])]
                for field in ('mma_issued', 'mma_bypassed', 'simt_products'):
                    assert row[field] == counters[raw_runtime['hybrid_counter_fields'].index(site + '_' + field)]
                bf16_count += 1
        b = model['canonical_fp16']['ol1']
        if b:
            updates = [json.loads(line) for line in (original / 'events.jsonl').read_text().splitlines()
                       if json.loads(line)['event'] == 'train']
            assert b['boundaries'] == len(updates) == 712
            assert b['cap_active'] == sum(r['trust_scale'] < 1 for r in updates)
            assert b['pressure_to_task_ratio_raw']['median'] == median(r['pressure_to_task_ratio_raw'] for r in updates)
            boundaries += len(updates)
        logic = model['canonical_fp16']['logical']; measured = logic['measured']
        assert measured['block_zero_product_count'] == sum(r['zero_product_count'] for r in measured['per_operation'].values())
        assert measured['block_product_count'] == sum(r['product_count'] for r in measured['per_operation'].values())
        assert measured['R_model'] == measured['block_zero_product_count'] / measured['model_product_count']
        assert measured['R_block'] == measured['block_zero_product_count'] / measured['block_product_count']
        weights = read(original / 'diagnostics/weight_statistics.json')['rows']
        for row in model['canonical_fp16']['weights']['per_layer']:
            source = [r for r in weights if r['layer'] == row['layer']]
            assert row['all_parameter_l2'] == math.sqrt(sum(r['square_sum'] for r in source))
            for role, norm in row['projection_weight_l2'].items():
                assert norm == math.sqrt(sum(r['square_sum'] for r in source if r['role'] == role))
            weight_layers += 1
    # Match the displayed percentages, rather than checking only the JSON reducer.
    tables = markdown_tables('PER-LAYER-BF16.md')
    assert [len(t['rows']) for t in tables] == [9, 24, 24, 6]
    for model, cells in zip(data['models'], tables[0]['rows']):
        h, z = (model['runtime_bf16']['pooled'][s] for s in ('h', 'z'))
        assert cells[2:6] == [f"{r[field]:.2f}" for field in ('zero_percent', 'mma_bypass_percent') for r in (h, z)]
    for family, section in zip(('T2/Ph', 'T2/P2', 'Base'), tables[1:]):
        expected = []
        for m in data['models']:
            if m['recipe'] != family:
                continue
            for layer in range(6):
                h, z = (next(r for r in m['runtime_bf16']['per_layer'] if r['site'] == s and r['layer'] == layer)
                        for s in ('h', 'z'))
                expected.append([f"{m['lambda']:g}", str(layer), f"{h['zero_percent']:.2f}",
                    f"{z['zero_percent']:.2f}", f"{h['mma_bypass_percent']:.2f}", f"{z['mma_bypass_percent']:.2f}"])
        assert section['rows'] == expected
    quality = markdown_tables('QUALITY.md')[0]['rows']
    assert len(quality) == 9
    for m, cells in zip(data['models'], quality):
        assert cells[2] == f"{m['canonical_loss']:.6f}"
        assert cells[4:6] == [f"{m['bf16_loss'][k]:.6f}" for k in ('native_graph', 'candidate_graph')]
        assert cells[-1] == 'failed'
    timings = markdown_tables('LATENCY.md')
    assert [len(t['rows']) for t in timings] == [15, 6, 60]
    all_timings = [r for g in data['benchmark_groups'] for r in g['timings']]
    assert len(all_timings) == 60 and sum(r['qualified'] for r in all_timings) == 30
    assert {p['runtime']['gpu_uuid'] for g in data['benchmark_groups'] for p in g['processes']} == {data['gpu_uuid']}
    for r, cells in zip(all_timings, timings[2]['rows']):
        assert r['samples'] == 1344
        assert cells[4] == ('passed' if r['qualified'] else 'FAILED')
        assert cells[5:8] == [f"{v:.6f}" for v in (r['host_ms']['median'], r['host_ms']['p90'], r['cuda_ms']['median'])]
    assert canonical_count == 102 and bf16_count == 108 and boundaries == 5696
    assert weight_layers == 54
    base = next(m for m in data['models'] if m['recipe'] == 'Base')
    assert base['canonical_fp16']['canonical']['pooled']['z'] is None
    outputs = [HERE / 'data/tables.json', *sorted((HERE / 'results').glob('*.md'))]
    for p in outputs[1:]:
        assert markdown_tables(p.name), ('No valid Markdown table', p)
    identities = [dict(path=p.relative_to(HERE).as_posix(), bytes=p.stat().st_size,
                       sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in outputs]
    report = dict(status='passed', source_identities=len(data['sources']), checkpoints=9,
        benchmark_processes=9, timing_modes=60, samples_per_mode=1344,
        canonical_site_layer_records=canonical_count, bf16_site_layer_records=bf16_count,
        ol1_boundaries=boundaries, weight_layer_records=weight_layers,
        qualified_native_modes=30, unqualified_custom_modes=30,
        unknown_base_canonical_z_preserved=True, outputs=identities,
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE / 'data/verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('PASS: source hashes, raw counts, 5,696 OL1 boundaries, rendered rates/quality, '
          '60 timing modes and numerical failure labels reconciled.')


if __name__ == '__main__':
    main()
