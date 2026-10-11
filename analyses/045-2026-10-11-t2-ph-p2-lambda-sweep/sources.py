"""Read retained training and benchmark evidence; pool counts before rates."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN = REPO / 'runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda'
INFERENCE = RUN / 'inference'
SOURCES = {}


def read_bytes(path, expected=None):
    data = path.read_bytes()
    identity = dict(path=path.relative_to(REPO).as_posix(), bytes=len(data),
                    sha256=hashlib.sha256(data).hexdigest())
    if expected and any(identity[k] != expected[k] for k in ('bytes', 'sha256')):
        raise ValueError(f'Source identity changed: {path}')
    SOURCES[identity['path']] = identity
    return data


def read(path, expected=None):
    return json.loads(read_bytes(path, expected))


def percentile(values, p):
    values = sorted(values)
    position = p * (len(values) - 1)
    lo = int(position)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def summarize(values):
    return dict(min=min(values), p25=percentile(values, .25), median=median(values),
                p75=percentile(values, .75), p90=percentile(values, .9), max=max(values))


def activation(rows):
    if not rows:
        return None
    if any(r['nonfinite'] or r['finite'] != r['total'] for r in rows):
        raise ValueError('Nonfinite activation evidence')
    fields = ('total', 'finite', 'exact_zero_count', 'square_sum', 'absolute_sum')
    out = {k: sum(r[k] for r in rows) for k in fields}
    out['threshold_hits'] = {k: sum(r['threshold_hits'][k] for r in rows)
                             for k in rows[0]['threshold_hits']}
    out['zero_percent'] = 100 * out['exact_zero_count'] / out['total']
    out['near_zero_percent'] = {k: 100 * n / out['total']
                                for k, n in out['threshold_hits'].items()}
    out['rms'] = math.sqrt(out['square_sum'] / out['finite'])
    out['l2_norm'] = math.sqrt(out['square_sum'])
    out['mean_absolute'] = out['absolute_sum'] / out['finite']
    return out


def runtime_counts(d):
    if d['status'] != 'complete' or d['coverage'] != dict(
            blocks=338, documents=500, input_tokens=692224, excluded_tail_tokens=1444):
        raise ValueError('Incomplete runtime diagnostic')
    out = dict(per_layer=[], pooled={})
    for site in ('h', 'z'):
        rows = [r for r in d['per_site_layer'] if r['name'].startswith(site + '.layer_')]
        if {r['name'] for r in rows} != {f'{site}.layer_{i}' for i in range(6)}:
            raise ValueError('Missing runtime site/layer')
        work = []
        for layer in range(6):
            row = next(r for r in rows if r['name'] == f'{site}.layer_{layer}')
            values = d['hybrid_counts_by_layer'][str(layer)]
            count = {suffix: values[d['hybrid_counter_fields'].index(site + '_' + suffix)]
                     for suffix in ('mma_issued', 'mma_bypassed', 'simt_products')}
            if any(not isinstance(n, int) or n < 0 for n in count.values()):
                raise ValueError('Invalid arithmetic counter')
            count['mma_total'] = count['mma_issued'] + count['mma_bypassed']
            count['mma_bypass_percent'] = 100 * count['mma_bypassed'] / count['mma_total']
            out['per_layer'].append(dict(site=site, layer=layer, **activation([row]), **count))
            work.append(count)
        pooled = {k: sum(r[k] for r in work)
                  for k in ('mma_issued', 'mma_bypassed', 'mma_total', 'simt_products')}
        pooled['mma_bypass_percent'] = 100 * pooled['mma_bypassed'] / pooled['mma_total']
        out['pooled'][site] = dict(**activation(rows), **pooled)
    return out


def training(cp):
    root = REPO / cp['source']
    inventory = read(root / 'transfer_inventory.json')
    identities = {r['path']: r for r in inventory['files']}
    def retained(name):
        return read(root / name, identities[name])
    manifest = retained('manifest.json')
    metrics = retained('metrics.json')
    config = read_bytes(root / 'config.yaml', identities['config.yaml']).decode('utf-8')
    if 'precision: float16_dynamic' not in config:
        raise ValueError('Canonical precision differs')
    if manifest['status'] != 'completed' or manifest['completed_steps'] != 712:
        raise ValueError('Incomplete training')
    if manifest['checkpoints']['final']['content_sha256'] != cp['final_checkpoint_content_sha256']:
        raise ValueError('Training/benchmark checkpoint differs')
    coverage = metrics['validation']['final']
    if (coverage['sequences'], coverage['input_tokens'], coverage['excluded_tail_tokens']) != (338, 692224, 1444):
        raise ValueError('Incomplete canonical validation')
    if coverage['loss'] != cp['canonical_validation_loss']:
        raise ValueError('Canonical quality differs')
    data = read_bytes(root / 'events.jsonl', identities['events.jsonl'])
    events = [json.loads(line) for line in data.splitlines()]
    updates = [r for r in events if r['event'] == 'train']
    if [r['step'] for r in updates] != list(range(1, 713)):
        raise ValueError('Incomplete optimizer boundaries')
    d = retained('diagnostics/activation_statistics.json')
    weights = retained('diagnostics/weight_statistics.json')
    logical = retained('diagnostics/logical_products.json')
    if logical != cp['canonical_logical_products']:
        raise ValueError('Logical evidence differs')
    canonical = dict(per_layer=[], pooled={})
    for site in ('h', 'z'):
        rows = [r for r in d['rows'] if r['name'].startswith(site + '.layer_')]
        if rows and {r['name'] for r in rows} != {f'{site}.layer_{i}' for i in range(6)}:
            raise ValueError('Incomplete canonical site')
        for layer in range(6):
            row = [r for r in rows if r['name'] == f'{site}.layer_{layer}']
            if row:
                canonical['per_layer'].append(dict(site=site, layer=layer, **activation(row)))
        canonical['pooled'][site] = activation(rows)
    roles = ('qkv_projection', 'attention_output_projection', 'mlp_w1', 'mlp_w2')
    layer_weights = []
    for layer in range(6):
        rows = [r for r in weights['rows'] if r['layer'] == layer]
        layer_weights.append(dict(layer=layer,
            all_parameter_l2=math.sqrt(sum(r['square_sum'] for r in rows)),
            projection_weight_l2={role: math.sqrt(sum(r['square_sum'] for r in rows if r['role'] == role))
                                  for role in roles}))
    ol1 = None
    if cp['benchmark_key'] != 'base':
        derived_fields = []
        for r in updates:
            for field, value in (
                ('ol1_effective_pressure_weight', r['pressure_weight'] * r['trust_scale']),
                ('ol1_cap_active', r['trust_scale'] < 1),
                ('ol1_relative_budget', cp['source_condition']['step_budget'])):
                if field not in r:
                    r[field] = value
                    if field not in derived_fields:
                        derived_fields.append(field)
        fields = ('pressure_to_task_ratio_raw', 'pressure_to_task_ratio_final',
                  'ol1_effective_pressure_weight', 'trust_scale',
                  'task_pressure_cosine_before', 'task_pressure_cosine_after')
        ol1 = {k: summarize([r[k] for r in updates]) for k in fields}
        ol1.update(boundaries=len(updates), cap_active=sum(r['ol1_cap_active'] for r in updates),
            projected=sum(r['projection_applied'] for r in updates),
            gradient_conflicts=sum(r['gradient_conflict'] for r in updates),
            eligible_parameter_tensors=sorted({r['eligible_parameter_tensors'] for r in updates}),
            zero_lr_boundaries=sum(r['learning_rate'] == 0 for r in updates),
            derived_fields=derived_fields)
        for r in updates:
            if abs(r['ol1_effective_pressure_weight'] - r['pressure_weight'] * r['trust_scale']) > 1e-10:
                raise ValueError('Effective lambda differs')
            if r['pressure_to_task_ratio_final'] > r['ol1_relative_budget'] + 1e-10:
                raise ValueError('Applied OL1 ratio exceeds budget')
    return dict(canonical=canonical, logical=logical, weights=dict(
        inclusion=weights['inclusion'], global_statistics=weights['pooled'], per_layer=layer_weights),
        ol1=ol1, training=dict(steps=len(updates), input_tokens=manifest['input_tokens'],
            seeds=manifest['seeds'], initial_parameter_sha256=manifest['initial_parameter_sha256'],
            training_schedule_hash=manifest['training_schedule_hash'],
            hardware=manifest['environment']['devices'],
            task_loss_final=updates[-1]['task_loss'],
            median_step_seconds=median(r['step_wall_seconds'] for r in updates),
            median_tokens_per_second=median(r['tokens_per_second'] for r in updates),
            total_seconds=metrics['timing']['total_seconds'],
            overflow_updates=sum(r.get('gradient_overflow', False) for r in updates),
            skipped_updates=sum(r.get('optimizer_step_skipped', False) for r in updates),
            peak_allocated_bytes=max(r['peak_gpu_memory_allocated_bytes'] for r in updates)))


def benchmark(job, evidence, inventory):
    records = {v['path']: v for v in inventory['files']}
    samples = []; process_samples = []; setup = {}; qualifications = []; indices = None
    for process in evidence['processes']:
        root = INFERENCE / 'artifacts/attempts' / process['attempt']
        result = read(root / 'result.json', records[f'artifacts/attempts/{root.name}/result.json'])
        timing = read(root / 'timing.json', records[f'artifacts/attempts/{root.name}/timing.json'])
        if result['input_manifest'] != evidence['input_manifest'] or result['qualified'] != process['qualified']:
            raise ValueError('Benchmark input/qualification differs')
        if result['checkpoints'] != {cp['benchmark_key']: cp for cp in job['checkpoints']}:
            raise ValueError('Benchmark checkpoint identity differs')
        if result['loss'] != process['loss']:
            raise ValueError('Benchmark losses differ from sealed report')
        config = SOURCES[(INFERENCE / 'config.json').relative_to(REPO).as_posix()]
        if any(result['config'][k] != config[k] for k in ('bytes', 'sha256')):
            raise ValueError('Benchmark precision/protocol identity differs')
        if result['runtime']['gpu_uuid'] != process['runtime']['gpu_uuid']:
            raise ValueError('Benchmark hardware differs')
        for key, q in result['quality'].items():
            if (q['blocks'], q['prediction_tokens'], q['documents'], q['input_tokens'],
                    q['excluded_tail_tokens']) != (338, 691886, 500, 692224, 1444):
                raise ValueError('Incomplete numerical qualification')
            if not q['pass']['native'] or not q['pass']['native_graph']:
                raise ValueError('Unqualified native mode')
            for mode, native in [('eager', 'native'), ('native', 'native_graph'),
                                 ('candidate', 'candidate_graph'), ('no_skip', 'no_skip_graph')]:
                if q['pass'][native] != process['qualified_modes'][key + '_' + mode]:
                    raise ValueError('Mode qualification differs')
            for mode, gates in q['gates'].items():
                if len(gates) != 338 or {g['input_index'] for g in gates} != set(range(338)):
                    raise ValueError('Incomplete numerical gates')
                if sum(not g['pass'] for g in gates) != process['numerical_failures'][key][mode]['failed_blocks']:
                    raise ValueError('Numerical failure counts differ')
        by_mode = {}
        for sample in timing['samples']:
            pairs = by_mode.setdefault(sample['mode'], {})
            pair = (sample['repeat'], sample['input_index'])
            if pair in pairs or sample['output_shape'] != [1, 2048, 50304]:
                raise ValueError('Duplicate timing or changed output contract')
            pairs[pair] = sample
        # input_index is a position in the 64-input list, not a validation block ID.
        expected_pairs = {(i, k) for i in range(7) for k in range(64)}
        if (len(timing['indices']) != 64 or len(set(timing['indices'])) != 64
                or any(not 0 <= i < 338 for i in timing['indices'])
                or any(set(v) != expected_pairs for v in by_mode.values())):
            raise ValueError('Incomplete paired timing')
        if indices is not None and indices != timing['indices']:
            raise ValueError('Timing validation inputs differ')
        indices = timing['indices']
        if set(by_mode) != set(process['qualified_modes']):
            raise ValueError('Missing execution modes')
        samples.extend(timing['samples']); process_samples.append(by_mode)
        for key, modes in result['runtime']['setup_seconds'].items():
            for mode, value in modes.items():
                setup.setdefault((key, mode), []).append(value)
        qualifications.append(process['qualified_modes'])
    rows = []
    for key in ('ph', 'p2', 'ph_l1', 'p2_l1', 'base'):
        for mode, setup_mode in [('eager', 'native'), ('native', 'native_graph'),
                                 ('candidate', 'candidate_graph'), ('no_skip', 'no_skip_graph')]:
            name = key + '_' + mode
            current = [r for r in samples if r['mode'] == name]
            host = summarize([r['host_ms'] for r in current])
            if len(current) != 1344 or host['median'] != evidence['median_host_ms'][name]:
                raise ValueError('Absolute timing differs from sealed report')
            rows.append(dict(key=key, mode=mode, host_ms=host,
                cuda_ms=summarize([r['cuda_ms'] for r in current]),
                process_host_medians=[median(v['host_ms'] for v in p[name].values()) for p in process_samples],
                setup_seconds=summarize(setup[(key, setup_mode)]), samples=len(current),
                qualified=all(p[name] for p in qualifications)))
    # Ratios use matched inputs/passes, never ratios of aggregate medians.
    for key in ('ph', 'p2'):
        for numerator, ratio_name in [(key + '_l1_native', key + '_l1_native_over_' + key + '_native'),
            ('base_native', 'base_best_qualified_over_' + key + '_native')]:
            ratios = [a[numerator][pair]['host_ms'] / a[key + '_native'][pair]['host_ms']
                      for a in process_samples for pair in a[key + '_native']]
            ratio = math.exp(sum(math.log(v) for v in ratios) / len(ratios))
            if abs(ratio - evidence['native_paired_ratios'][ratio_name]) > 1e-12:
                raise ValueError('Paired native ratio differs')
    return rows
