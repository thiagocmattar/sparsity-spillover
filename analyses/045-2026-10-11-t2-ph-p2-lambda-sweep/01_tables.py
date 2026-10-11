"""Build Analysis045 tables from verified, retained evidence; no GPU execution."""
import hashlib
import json
from statistics import median
from sources import (HERE, REPO, RUN, INFERENCE, SOURCES, read,
                     runtime_counts, training, benchmark)


def label(key):
    return 'Base' if key == 'base' else 'T2/' + ('Ph' if key.startswith('ph') else 'P2')


def fmt(value, digits=2):
    return '—' if value is None else f'{value:.{digits}f}'


def table(title, description, headers, rows):
    headers = [h.replace('|', r'\|') for h in headers]
    return '\n'.join(['# ' + title, '', description, '',
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] + ['---:'] * (len(headers) - 1)) + ' |',
        *['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows], ''])


def write_tables(data):
    models, jobs = data['models'], data['benchmark_groups']
    dest = HERE / 'results'; dest.mkdir(exist_ok=True)
    def write(name, text):
        (dest / name).write_text(text, encoding='utf-8', newline='\n')
    summary = []; quality = []; pooled = []; logical = []; budget = []; train = []
    for m in models:
        name, lam = m['recipe'], m['lambda']
        h, z = (m['runtime_bf16']['pooled'][s] for s in ('h', 'z'))
        measured = m['canonical_fp16']['logical']['measured']
        ceiling = m['canonical_fp16']['logical']['architecture_maximum']
        native = m['bf16_loss']['native_graph']
        candidate = m['bf16_loss']['candidate_graph']
        quality.append([name, f'{lam:g}', fmt(m['canonical_loss'], 6),
            fmt(m['delta_canonical_loss_vs_lambda1'], 6), fmt(native, 6),
            fmt(candidate, 6), fmt(candidate - native, 9), 'failed'])
        pooled.append([name, f'{lam:g}', fmt(h['zero_percent']), fmt(z['zero_percent']),
            fmt(h['mma_bypass_percent']), fmt(z['mma_bypass_percent']),
            h['simt_products'], z['simt_products']])
        logical.append([name, f'{lam:g}', fmt(100 * measured['R_block'], 4),
            fmt(100 * measured['R_model'], 4), fmt(100 * ceiling['R_model_max_fraction'], 4)])
        t = m['canonical_fp16']['training']
        train.append([name, f'{lam:g}', t['hardware'][0], fmt(t['task_loss_final'], 6),
            fmt(t['median_step_seconds'], 3), fmt(t['median_tokens_per_second'], 0),
            fmt(t['total_seconds'] / 60), fmt(t['peak_allocated_bytes'] / 2**30),
            t['skipped_updates'], t['overflow_updates']])
        b = m['canonical_fp16']['ol1']
        if b:
            raw, applied = b['pressure_to_task_ratio_raw'], b['pressure_to_task_ratio_final']
            budget.append([name, f'{lam:g}', fmt(raw['median'], 4),
                f"{raw['p25']:.4f}–{raw['p75']:.4f}", fmt(raw['max'], 4),
                fmt(applied['median'], 4), f"{b['cap_active']}/{b['boundaries']}",
                fmt(100 * b['cap_active'] / b['boundaries']),
                fmt(b['ol1_effective_pressure_weight']['median'], 4),
                f"{b['projected']}/{b['boundaries']}", f"{b['gradient_conflicts']}/{b['boundaries']}"])
        if lam > 1:
            j = next(j for j in jobs if j['lambda'] == lam)
            modes = {r['mode']: r for r in j['timings'] if r['key'] == m['benchmark_key']}
            summary.append([name, f'{lam:g}', fmt(m['canonical_loss'], 6),
                fmt(m['delta_canonical_loss_vs_lambda1'], 6), fmt(h['zero_percent']),
                fmt(z['zero_percent']), fmt(h['mma_bypass_percent']), fmt(z['mma_bypass_percent']),
                fmt(modes['native']['host_ms']['median'], 6),
                fmt(modes['candidate']['host_ms']['median'], 6)])
    write('SUMMARY.md', table('14M lambda sweep overview',
        'All six new conditions: κ=0, OL1 budget b=1, 712 updates. Loss is canonical FP16. '
        'Zeros and MMA counters are from the full-validation BF16 K050 candidate path. '
        '**Every sparse timing and counter row is numerically unqualified; no sparse speedup is established.** '
        'Native graph timings qualify. Latency is synchronized-host full forward in milliseconds on '
        'one RTX PRO 6000 Blackwell GPU, B=1/T=2048, all 50,304 logits, resident inputs. '
        'Δ loss uses the recipe-matched λ=1 control.',
        ['Recipe', 'λ', 'FP16 loss', 'Δ loss vs λ=1', 'h zero %', 'z zero %',
         'h MMA bypass %', 'z MMA bypass %', 'Native graph ms', 'K050 ms (unqualified)'], summary)
        + '\nSee [quality](QUALITY.md), [per-layer sparsity/MMA](PER-LAYER-BF16.md), '
        '[canonical activation statistics](ACTIVATIONS-FP16.md), [latency](LATENCY.md), '
        '[OL1 budget](OL1.md), [logical products](LOGICAL-PRODUCTS.md), '
        '[weight norms](WEIGHTS.md), and [training](TRAINING.md).\n')
    write('QUALITY.md', table('Full-validation quality',
        'Cross entropy, lower is better. All 500 documents: 338 complete 2,048-token blocks, '
        '691,886 predicted tokens; 1,444-token tail excluded. FP16 canonical evaluation uses the '
        'original training model; BF16 losses use the benchmark path. These are separate precision '
        'contracts. BF16 losses were identical in every retained process of each checkpoint. '
        'λ=1 and Base are historical training controls; all were retimed in the current GPU session. '
        'The failed K050 logit gate persists despite small aggregate loss differences.',
        ['Recipe', 'λ', 'Canonical FP16 loss', 'Δ FP16 vs λ=1', 'Native BF16 loss',
         'K050 BF16 loss (unqualified)', 'K050 minus native', 'K050 qualification'], quality))
    note = ('BF16 candidate path, full 338-block validation; **numerically unqualified**. '
        'Layers use zero-based indices 0–5. h is post-nonlinearity/gate before MLP W2; '
        'z is concatenated PV context/gate before attention Wo. Exact sparsity is zeros/elements. '
        'MMA bypass is bypassed/(issued+bypassed); it includes SIMT substitution and padded MMA work. '
        'Integer numerators/denominators and SIMT products are retained in ../data/tables.json. '
        'These arithmetic counters do not establish runtime gains. λ=1 controls have identical '
        'counter values in all three lambda benchmark groups and are shown once.')
    text = table('Pooled BF16 sparsity and MMA bypass', note,
        ['Recipe', 'λ', 'h zero %', 'z zero %', 'h MMA bypass %', 'z MMA bypass %',
         'h SIMT products', 'z SIMT products'], pooled)
    for family in ('T2/Ph', 'T2/P2', 'Base'):
        rows = []
        for m in models:
            if m['recipe'] != family:
                continue
            for layer in range(6):
                h, z = (next(r for r in m['runtime_bf16']['per_layer']
                             if r['site'] == s and r['layer'] == layer) for s in ('h', 'z'))
                rows.append([f"{m['lambda']:g}", layer, fmt(h['zero_percent']), fmt(z['zero_percent']),
                             fmt(h['mma_bypass_percent']), fmt(z['mma_bypass_percent'])])
        text += '\n' + table(family + ' per-layer BF16 sparsity and MMA bypass', note,
            ['λ', 'Layer', 'h zero %', 'z zero %', 'h MMA bypass %', 'z MMA bypass %'], rows)
    write('PER-LAYER-BF16.md', text)
    rows = []
    pooled_activations = []
    for m in models:
        for site, r in m['canonical_fp16']['canonical']['pooled'].items():
            pooled_activations.append([m['recipe'], f"{m['lambda']:g}", site,
                *(fmt(None if r is None else r[k], 4 if k == 'zero_percent' else 6)
                  for k in ('zero_percent', 'rms', 'mean_absolute', 'l2_norm'))])
        for r in m['canonical_fp16']['canonical']['per_layer']:
            rows.append([m['recipe'], f"{m['lambda']:g}", r['layer'], r['site'],
                fmt(r['zero_percent'], 4), fmt(r['near_zero_percent']['0.001'], 4),
                fmt(r['near_zero_percent']['0.01'], 4), fmt(r['rms'], 6),
                fmt(r['mean_absolute'], 6), fmt(r['l2_norm'], 3)])
    activation_text = table('Canonical FP16 pooled activations',
        'Integer counts and squared magnitudes pool across all six layers before division. '
        'A dash denotes an unmeasured historical Base z statistic; it is not zero.',
        ['Recipe', 'λ', 'Site', 'Exact zero %', 'RMS', 'Mean |x|', 'L2'], pooled_activations)
    activation_text += '\n' + table('Canonical FP16 per-layer activations',
        'All 338 validation blocks. Near-zero mass includes exact zeros, with |x|≤ε '
        'and ε=0.001/0.01 in raw activation units. RMS and L2 pool sums of squares. '
        'These are original model diagnostics and differ from the BF16 K050 operand counters. '
        'Historical Base did not capture the z port; its canonical z statistics are unknown '
        'and omitted here. Base BF16 z counters are available in PER-LAYER-BF16.md.',
        ['Recipe', 'λ', 'Layer', 'Site', 'Exact zero %', '|x|≤.001 %', '|x|≤.01 %',
         'RMS', 'Mean |x|', 'L2'], rows)
    write('ACTIVATIONS-FP16.md', activation_text)
    logical_text = table('Canonical FP16 logical-product opportunity',
        'R_block pools actual zero products in all six block operations; R_model uses the '
        'same numerator and includes dense LM-head products in its denominator. '
        'R_model,max is the analytic all-zero ceiling for the declared active topology '
        'and full T=2048 sequence, independent of the checkpoint. Observed counts include '
        'natural zeros outside selected sites, so they need not be bounded by this ceiling. '
        'All integer counts, operation breakdowns, coverage and ceiling units remain in data/tables.json. '
        'These percentages are logical opportunities, not MMA bypass or speedups.',
        ['Recipe', 'λ', 'R_block %', 'R_model %', 'R_model,max %'], logical)
    operations = ('qkv_projection', 'qk_scores', 'probability_value',
                  'attention_output_projection', 'mlp_w1', 'mlp_w2')
    logical_text += '\n' + table('Per-operation logical zero-product opportunity',
        'Percentage of actual scalar multiplication products with a zero operand. '
        'QK/PV denominators exclude future causal positions. At P2 λ=5, PV has 10.8749% '
        'zero-product opportunity outside the h/z reach ceiling, explaining why measured '
        'R_model exceeds R_model,max. These counts do not identify an executed sparse-kernel gain.',
        ['Recipe', 'λ', 'QKV %', 'Causal QK %', 'Causal PV %', 'Wo %', 'W1 %', 'W2 %'],
        [[m['recipe'], f"{m['lambda']:g}", *(fmt(100 * m['canonical_fp16']['logical']['measured']['per_operation'][op]['zero_product_fraction'], 4)
                                             for op in operations)] for m in models])
    write('LOGICAL-PRODUCTS.md', logical_text)
    write('OL1.md', table('OL1 pressure budget and gradient interaction',
        'All 712 recorded boundaries, including the first zero-learning-rate boundary. '
        'Raw r=λ||w_safe||/(||u||+ε); cap b=1; effective λ=λ×trust_scale. '
        'The IQR spans empirical optimizer boundaries, not confidence across seeds. '
        'Projection counts negative Adam-direction conflicts; gradient conflicts use the '
        'separate task/pressure gradient dot. Full distributions and eligible parameter counts '
        'are in data/tables.json. For historical Ph λ=1, cap activity/effective λ/budget '
        'are derived from logged trust_scale, λ and the recorded b; newer runs logged them directly. '
        'Ph averages six h tensors with 65 eligible parameter tensors; '
        'P2 averages twelve h/z tensors with 69. Cross-recipe differences do not isolate z pressure.',
        ['Recipe', 'λ', 'Median raw r', 'Raw r IQR', 'Max raw r', 'Median applied r',
         'Capped boundaries', 'Capped %', 'Median effective λ', 'Projected', 'Gradient conflicts'], budget))
    write('TRAINING.md', table('Training diagnostics and resource use',
        'All conditions completed 712 updates / 1,493,172,224 input tokens. '
        'Final train loss is the last training minibatch aggregate, distinct from validation loss. '
        'Time is worker total (includes its setup/evaluation/diagnostics), not billed Pod lifetime. '
        'Peak memory is allocated GiB, not reservation or device capacity. Historical controls '
        'have different training sessions/hardware; their throughput is not a causal comparison. '
        'Run071 cost was estimated at USD21.13, with posted billing incomplete; this analysis used no cloud compute.',
        ['Recipe', 'λ', 'Training GPU', 'Final train loss', 'Median step s', 'Median input tokens/s',
         'Worker total min', 'Peak allocated GiB', 'Skipped updates', 'Overflows'], train))
    rows = []
    for m in models:
        for r in m['canonical_fp16']['weights']['per_layer']:
            w = r['projection_weight_l2']
            rows.append([m['recipe'], f"{m['lambda']:g}", r['layer'],
                *(fmt(w[role], 4) for role in ('qkv_projection', 'attention_output_projection', 'mlp_w1', 'mlp_w2')),
                fmt(r['all_parameter_l2'], 4)])
    write('WEIGHTS.md', table('Per-layer parameter norms',
        'L2 norms from retained FP32 model parameters. Projection columns include only each '
        'named weight matrix, excluding biases and normalization. Layer-all includes every parameter '
        'in that transformer layer, including biases/norms, and pools squared norms before square root. '
        'Embeddings and final normalization are outside these layer totals. Global all-parameter '
        'norms and element counts are retained in data/tables.json.',
        ['Recipe', 'λ', 'Layer', 'QKV weight L2', 'Wo weight L2', 'W1 weight L2', 'W2 weight L2', 'Layer-all L2'], rows))
    timings = []; ratios = []; numerical = []; detail = []
    for j in jobs:
        for key in ('ph', 'p2', 'ph_l1', 'p2_l1', 'base'):
            modes = {r['mode']: r for r in j['timings'] if r['key'] == key}
            lam = j['lambda'] if key in ('ph', 'p2') else (0 if key == 'base' else 1)
            timings.append([f"{j['lambda']:g}", label(key), f'{lam:g}',
                *(fmt(modes[mode]['host_ms']['median'], 6) for mode in ('eager', 'native', 'candidate', 'no_skip'))])
            failure = [p['numerical_failures'][key]['candidate_graph'] for p in j['processes']]
            numerical.append([f"{j['lambda']:g}", label(key), f'{lam:g}', 'passed 3/3', 'failed 3/3',
                f"{min(r['failed_blocks'] for r in failure)}–{max(r['failed_blocks'] for r in failure)}/338",
                fmt(max(r['max_abs'] for r in failure), 4), fmt(max(r['max_relative_l2'] for r in failure), 6)])
        for key in ('ph', 'p2'):
            own = key + '_l1_native_over_' + key + '_native'
            base = 'base_best_qualified_over_' + key + '_native'
            ratios.append([label(key), f"{j['lambda']:g}", fmt(j['native_paired_ratios'][own], 6),
                '–'.join(fmt(v, 6) for v in j['native_process_ratio_ranges'][own]),
                fmt(j['native_paired_ratios'][base], 6),
                '–'.join(fmt(v, 6) for v in j['native_process_ratio_ranges'][base])])
        for r in j['timings']:
            lam = j['lambda'] if r['key'] in ('ph', 'p2') else (0 if r['key'] == 'base' else 1)
            detail.append([f"{j['lambda']:g}", label(r['key']), f'{lam:g}', r['mode'],
                'passed' if r['qualified'] else 'FAILED', fmt(r['host_ms']['median'], 6),
                fmt(r['host_ms']['p90'], 6), fmt(r['cuda_ms']['median'], 6),
                '–'.join(fmt(v, 6) for v in (min(r['process_host_medians']), max(r['process_host_medians']))),
                fmt(r['setup_seconds']['median'], 6)])
    text = table('Full-forward latency on RTX PRO 6000 Blackwell',
        'Synchronized-host medians, ms; B=1, T=2048, BF16, all 50,304 logits. '
        'Resident input; recurring gates/detection/packing/logits included; equal staging, '
        'compile/capture/static preparation excluded. Each row pools 64 inputs×7 randomized paired '
        'passes×3 fresh processes = 1,344 samples/mode. Controls remain separate by lambda group; '
        '**K050 and h/z no-skip modes FAILED numerical qualification in every process.** '
        'Native eager and native CUDA graph qualified on all 338 blocks. The no-skip mode is '
        'a same-checkpoint custom-kernel diagnostic, not the native application baseline.',
        ['Benchmark λ group', 'Recipe', 'Model λ', 'Native eager ms', 'Native graph ms',
         'K050 ms (unqualified)', 'No-skip ms (unqualified)'], timings)
    text += '\n' + table('Qualified native paired latency ratios',
        'Geometric mean of same-input/pass native host ratios (1,344 pairs), plus min–max '
        'across three process ratios. Values above 1 mean the new native model is faster than '
        'the named control; below 1 mean slower. Base native CUDA graph was the fastest '
        'qualified Base mode in every process. These compare checkpoints with different trained '
        'gates/quality; they are not an attribution of sparse execution. No sparse speedup is reported.',
        ['Recipe', 'λ', 'λ=1 native / new native', 'Process range',
         'Best qualified Base / new native', 'Process range'], ratios)
    text += '\n' + table('Timing distributions, CUDA events and excluded setup',
        'P90 uses linear interpolation at p×(n−1), over all 1,344 samples. Process range is '
        'the min–max of three host medians, not a confidence interval. Setup is each mode’s '
        'recorded graph/static preparation median in seconds and excludes prior environment '
        'installation/precompilation. eager means native PyTorch; native means native CUDA graph; '
        'candidate means K050 CUDA graph; no_skip means its h/z no-skip diagnostic.',
        ['Group λ', 'Recipe', 'Model λ', 'Mode', 'Qualification', 'Host median ms', 'Host P90 ms',
         'CUDA median ms', 'Process host median range ms', 'Excluded setup median s'], detail)
    write('LATENCY.md', text)
    write('NUMERICAL-QUALIFICATION.md', table('Numerical qualification failures',
        'Per-block elementwise logits require atol=0.25, rtol=0.02; relative L2≤0.02 and '
        'full-validation |Δ loss|≤0.001 are additional criteria. All 45 checkpoint/process '
        'combinations pass the aggregate L2/loss limits but fail the candidate elementwise '
        'criterion. Native eager/graph qualify; candidate and no-skip fail. Counts below are '
        'candidate failed-block min–max across three full processes. Maximum absolute error '
        'is an extremum, not the tolerance itself. The numerical cause remains unresolved.',
        ['Group λ', 'Recipe', 'Model λ', 'Native graph', 'K050', 'K050 failed blocks',
         'Maximum absolute logit error', 'Maximum relative L2'], numerical))


def main():
    config = read(INFERENCE / 'config.json')
    evidence = read(INFERENCE / 'results/latency-evidence.json')
    run_report = read(RUN / 'results/results.json')
    if evidence['status'] != 'evidence_verified' or evidence['sparse_qualified']:
        raise ValueError('Expected verified negative sparse evidence')
    inventory = read(INFERENCE / 'transfer/inventory-001.json')
    models = {}; jobs = []
    for e in evidence['rows']:
        job = read(INFERENCE / e['input_manifest']['path'], e['input_manifest'])
        timings = benchmark(job, e, inventory)
        jobs.append(dict(lambda_=e['pressure_weight'], timings=timings,
            processes=e['processes'], native_paired_ratios=e['native_paired_ratios'],
            native_process_ratio_ranges=e['native_process_ratio_ranges']))
        jobs[-1]['lambda'] = jobs[-1].pop('lambda_')
        for cp in job['checkpoints']:
            key = cp['benchmark_key']; identity = e['diagnostics'][key]
            d = read(INFERENCE / identity['path'], identity)
            counts = runtime_counts(d)
            losses = [p['loss'][key] for p in e['processes']]
            if any(v != losses[0] for v in losses):
                raise ValueError('Process losses differ; preserve separately before reporting')
            model_id = cp['source']
            if model_id in models:
                if counts != models[model_id]['runtime_bf16'] or losses[0] != models[model_id]['bf16_loss']:
                    raise ValueError('Reference diagnostics differ between lambda groups')
                continue
            models[model_id] = dict(recipe=label(key), lambda_=cp['pressure_weight'],
                benchmark_key=key, checkpoint_content_sha256=cp['final_checkpoint_content_sha256'],
                source_attempt=cp['source'], source_condition=cp['source_condition'],
                canonical_loss=cp['canonical_validation_loss'], bf16_loss=losses[0],
                canonical_fp16=training(cp), runtime_bf16=counts, sparse_qualified=False)
            models[model_id]['lambda'] = models[model_id].pop('lambda_')
    models = sorted(models.values(), key=lambda m: (['T2/Ph', 'T2/P2', 'Base'].index(m['recipe']), m['lambda']))
    if len(models) != 9 or len(jobs) != 3:
        raise ValueError('Incomplete cohort')
    if {p['runtime']['gpu_uuid'] for j in jobs for p in j['processes']} != {evidence['gpu_uuid']}:
        raise ValueError('Benchmark physical GPU differs')
    for m in models:
        control = next((r for r in models if r['recipe'] == m['recipe'] and r['lambda'] == 1), None)
        m['delta_canonical_loss_vs_lambda1'] = m['canonical_loss'] - control['canonical_loss'] if control else None
        if m['lambda'] > 1:
            r = next(r for r in run_report['rows'] if r['condition']['pressure_recipe'] == m['benchmark_key']
                     and r['condition']['pressure_weight'] == m['lambda'])
            if r['canonical_fp16_loss'] != m['canonical_loss']:
                raise ValueError('Run report quality differs')
            for s in ('h', 'z'):
                if abs(r['sites'][s]['sparsity_percent'] - m['runtime_bf16']['pooled'][s]['zero_percent']) > 1e-12:
                    raise ValueError('Run report sparsity differs')
                if abs(r['sites'][s]['mma_bypass_percent'] - m['runtime_bf16']['pooled'][s]['mma_bypass_percent']) > 1e-12:
                    raise ValueError('Run report MMA counts differ')
    matched_fields = ('initial_parameter_sha256', 'training_schedule_hash', 'input_tokens', 'seeds')
    for field in matched_fields:
        if any(m['canonical_fp16']['training'][field] != models[0]['canonical_fp16']['training'][field] for m in models):
            raise ValueError('Training match differs: ' + field)
    data = dict(status='verified', model_parameters=14067712, kappa=0, ol1_budget=1,
        sparse_qualified=False, models=models, benchmark_groups=jobs,
        benchmark_protocol=config,
        sparse_failure_summary=evidence['sparse_failure_summary'], gpu_uuid=evidence['gpu_uuid'],
        estimated_run_cost=read(RUN / 'results/COST.json')['estimated_total_usd'])
    write_tables(data)
    dest = HERE / 'data'; dest.mkdir(exist_ok=True)
    for p in (HERE / '01_tables.py', HERE / 'sources.py'):
        SOURCES[p.relative_to(REPO).as_posix()] = dict(path=p.relative_to(REPO).as_posix(),
            bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    data['sources'] = sorted(SOURCES.values(), key=lambda r: r['path'])
    (dest / 'tables.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    print(f'Verified {len(models)} checkpoints, 9 benchmark processes, 60 timing modes, '
          f'108 BF16 site/layer records, {len(SOURCES)} source identities. Sparse failure retained.')


if __name__ == '__main__':
    main()
