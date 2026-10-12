"""Plot the complete 14M T2 grid in one quality-X/latency-Y panel."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from sources import HERE, REPO, RUN, SOURCES, read

OLD = REPO / 'runs/070-2026-10-10-pythia14m-t2-p0-p2-rebuttal'
MATCHED = REPO / 'runs/072-2026-10-12-pythia14m-lambda-rtx5090/inference'
STYLE = {'Ph': ('#009C95', 'o'), 'P2': ('#C56B26', 'D')}


def record(path):
    return dict(path=path.relative_to(REPO).as_posix(), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def old_points():
    report = read(OLD / 'results/results.json')
    assert report['status'] == report['latency']['status'] == 'verified'
    points = []
    for group in report['latency']['rows']:
        assert group['qualified'] and group['paired_samples_per_comparison'] == 1344
        assert len(group['processes']) == 3
        samples = []; process_samples = []; checkpoints = None; indices = None
        for process in group['processes']:
            root = OLD / 'inference/artifacts/attempts' / process['attempt']
            identities = {Path(s['path']).name: s for s in group['source_files']
                          if s['path'].startswith('artifacts/attempts/' + root.name + '/')}
            result = read(root / 'result.json', identities['result.json'])
            timing = read(root / 'timing.json', identities['timing.json'])
            assert result['qualified'] and result['status'] == 'complete'
            assert result['loss'] == process['loss']
            assert result['runtime']['gpu_uuid'] == report['latency']['gpu_uuid']
            assert len(timing['indices']) == len(set(timing['indices'])) == 64
            assert all(0 <= v < 338 for v in timing['indices'])
            if indices is not None:
                assert indices == timing['indices']
            indices = timing['indices']
            expected_pairs = {(r, i) for r in range(7) for i in range(64)}
            for mode in {s['mode'] for s in timing['samples']}:
                current = [s for s in timing['samples'] if s['mode'] == mode]
                assert len(current) == 448
                assert {(s['repeat'], s['input_index']) for s in current} == expected_pairs
                assert all(s['output_shape'] == [1, 2048, 50304] for s in current)
            for q in result['quality'].values():
                assert (q['blocks'], q['documents'], q['input_tokens'], q['excluded_tail_tokens']) == (338, 500, 692224, 1444)
                assert all(q['pass'].values())
            if checkpoints is not None:
                assert result['checkpoints'] == checkpoints
            checkpoints = result['checkpoints']
            samples.extend(timing['samples']); process_samples.append(timing['samples'])
        modes = [('ph', 'Ph'), ('p2', 'P2')]
        if group['kappa'] == 0:
            modes.append(('base', 'Base'))
        for key, family in modes:
            assert checkpoints[key]['canonical_validation_loss'] == group['canonical_fp16_losses'][key]
            selected_modes = ('native', 'candidate') if key != 'base' else (
                min(('eager', 'native', 'candidate'), key=lambda m: group['median_host_ms'][key + '_' + m]),)
            for mode in selected_modes:
                values = [s['host_ms'] for s in samples if s['mode'] == key + '_' + mode]
                per_process = [median(s['host_ms'] for s in rows if s['mode'] == key + '_' + mode)
                               for rows in process_samples]
                assert len(values) == 1344 and median(values) == group['median_host_ms'][key + '_' + mode]
                points.append(dict(gpu='RTX5090', benchmark_run=70, gpu_uuid=report['latency']['gpu_uuid'],
                    family=family, kappa=group['kappa'], lambda_=1 if key != 'base' else 0,
                    mode=mode, qualified=True, latency_ms=median(values), process_medians=per_process,
                    loss=group['canonical_fp16_losses'][key], source_attempt=checkpoints[key]['source'],
                    checkpoint_sha256=checkpoints[key]['final_checkpoint_content_sha256'],
                    benchmark_group='kappa=' + str(group['kappa'])))
    return points


def lambda_points(models):
    """Reconcile Run072's qualified timings with raw processes and training identities."""
    report = read(MATCHED / 'results/latency-evidence.json')
    assert report['status'] == 'evidence_verified'
    inventory = read(MATCHED / 'transfer/inventory-001.json')
    records = {row['path']: row for row in inventory['files']}
    config = read(MATCHED / 'config.json')
    assert config['numerical_bounds'] == dict(logit_atol=.25, logit_rtol=.02,
        logit_relative_l2=.02, validation_loss_atol=.001)
    assert (config['precision'], config['batch_size'], config['sequence_length']) == ('bfloat16', 1, 2048)
    points = []
    for group in report['rows']:
        assert group['paired_samples_per_comparison'] == 1344 and len(group['processes']) == 3
        job = read(MATCHED / group['input_manifest']['path'], group['input_manifest'])
        checkpoints = {row['benchmark_key']: row for row in job['checkpoints']}
        assert job['kappa'] == 0 and job['pressure_weight'] == group['pressure_weight']
        process_samples = []
        indices = None
        for process in group['processes']:
            relative = 'artifacts/attempts/' + process['attempt'] + '/'
            result = read(MATCHED / (relative + 'result.json'), records[relative + 'result.json'])
            timing = read(MATCHED / (relative + 'timing.json'), records[relative + 'timing.json'])
            quality = read(MATCHED / (relative + 'quality.json'), records[relative + 'quality.json'])
            assert result['status'] == 'complete' and result['qualified'] and process['qualified']
            assert result['checkpoints'] == checkpoints and result['loss'] == process['loss']
            assert result['quality'] == quality and result['input_manifest'] == group['input_manifest']
            assert result['runtime']['gpu_uuid'] == report['gpu_uuid'] == process['runtime']['gpu_uuid']
            assert result['runtime']['gpu'] == 'NVIDIA GeForce RTX 5090'
            assert result['config'] == {k: SOURCES[(MATCHED / 'config.json').relative_to(REPO).as_posix()][k]
                                       for k in ('bytes', 'sha256')} | {'path': 'config.json'}
            assert len(timing['indices']) == len(set(timing['indices'])) == 64
            assert all(0 <= i < 338 for i in timing['indices'])
            if indices is not None:
                assert indices == timing['indices']
            indices = timing['indices']
            for q in quality.values():
                assert (q['blocks'], q['documents'], q['input_tokens'], q['prediction_tokens'],
                        q['excluded_tail_tokens']) == (338, 500, 692224, 691886, 1444)
                assert all(q['pass'].values())
                for gates in q['gates'].values():
                    assert len(gates) == 338 and {g['input_index'] for g in gates} == set(range(338))
                    assert all(g['pass'] for g in gates)
            assert {s['mode'] for s in timing['samples']} == set(process['qualified_modes'])
            for mode in process['qualified_modes']:
                rows = [s for s in timing['samples'] if s['mode'] == mode]
                assert len(rows) == 448
                assert {(s['repeat'], s['input_index']) for s in rows} == {(r, i) for r in range(7) for i in range(64)}
                assert all(s['output_shape'] == [1, 2048, 50304] and
                    all(math.isfinite(s[t]) and s[t] > 0 for t in ('host_ms', 'cuda_ms')) for s in rows)
            process_samples.append(timing['samples'])
        for key in ('ph', 'p2', 'ph_l1', 'p2_l1', 'base'):
            lam = group['pressure_weight'] if key in ('ph', 'p2') else (0 if key == 'base' else 1)
            family = 'Base' if key == 'base' else ('Ph' if key.startswith('ph') else 'P2')
            model = next(m for m in models if m['recipe'] == ('Base' if family == 'Base' else 'T2/' + family)
                         and m['lambda'] == lam)
            checkpoint = checkpoints[key]
            assert checkpoint['canonical_validation_loss'] == group['canonical_fp16_losses'][key] == model['canonical_loss']
            assert checkpoint['final_checkpoint_content_sha256'] == model['checkpoint_content_sha256']
            modes = ('native', 'candidate') if key != 'base' else (group['best_qualified_modes'][key][len(key)+1:],)
            for mode in modes:
                name = key + '_' + mode
                assert group['qualified_modes'][name] and all(p['qualified_modes'][name] for p in group['processes'])
                per_process = [median(s['host_ms'] for s in rows if s['mode'] == name) for rows in process_samples]
                values = [s['host_ms'] for rows in process_samples for s in rows if s['mode'] == name]
                assert len(values) == 1344 and median(values) == group['median_host_ms'][name]
                points.append(dict(gpu='RTX5090', benchmark_run=72, gpu_uuid=report['gpu_uuid'],
                    family=family, kappa=0, lambda_=lam, mode=mode, qualified=True,
                    latency_ms=median(values), process_medians=per_process, loss=model['canonical_loss'],
                    source_attempt=model['source_attempt'], checkpoint_sha256=model['checkpoint_content_sha256'],
                    benchmark_group='lambda=' + str(float(group['pressure_weight']))))
    assert len(points) == 27
    return points


def collect():
    points = old_points()
    verification = read(HERE / 'data/verification.json')
    identity = next(r for r in verification['outputs'] if r['path'] == 'data/tables.json')
    data = read(HERE / identity['path'], identity)
    points.extend(lambda_points(data['models']))
    for p in points:
        p['lambda'] = p.pop('lambda_')
    grid = {(p['family'], p['kappa'], p['lambda']) for p in points if p['family'] != 'Base'}
    expected = {(f, k, 1) for f in STYLE for k in (0, .01, .05, .1, .5)}
    expected |= {(f, 0, lam) for f in STYLE for lam in (1.5, 2, 5)}
    assert grid == expected and len(points) == 48
    assert all(p['qualified'] and p['gpu'] == 'RTX5090' for p in points)
    for p in points:
        if p['family'] != 'Base' and p['lambda'] == 1 and p['kappa'] == 0:
            old = next(r for r in points if r['benchmark_run'] == 70 and r['family'] == p['family'] and r['kappa'] == 0)
            assert p['checkpoint_sha256'] == old['checkpoint_sha256'] and p['loss'] == old['loss']
    SOURCES[Path(__file__).relative_to(REPO).as_posix()] = record(Path(__file__))
    data = dict(status='verified', models='14M scalar one-sided T2 only', points=points,
        grid_conditions=len(grid), coordinates='x=canonical FP16 validation loss; y=pooled median BF16 host full-forward ms',
        sources=sorted(SOURCES.values(), key=lambda r: r['path']))
    data['display_selection'] = 'Lowest qualified native graph/K050 median per checkpoint and run/group; all matched Base references'
    data['lambda_benchmark_run'] = 72
    data['plotted_observations'] = len(display_points(data))
    return data


def display_points(data):
    selected = {}
    for p in data['points']:
        if not p['qualified']:
            continue
        key = (p['benchmark_run'], p['family'], p['kappa'], p['lambda'], p['benchmark_group'])
        if key not in selected or p['latency_ms'] < selected[key]['latency_ms']:
            selected[key] = p
    return list(selected.values())


def make_figure(data):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7})
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    fig.subplots_adjust(left=.10, right=.98, bottom=.21, top=.75)
    fig.suptitle('14M T2/Ph and T2/P2: quality-latency trade-off', y=.975, fontsize=14)
    fig.text(.54, .915, 'All measured conditions: λ=1 at κ={0, 0.01, 0.05, 0.1, 0.5}; κ=0 at λ={1, 1.5, 2, 5}',
             ha='center', fontsize=10)
    points = display_points(data)
    for p in points:
        family = p['family']; x, y = p['loss'], p['latency_ms']
        ax.plot([x, x], [min(p['process_medians']), max(p['process_medians'])],
                color='#9A9A9A', lw=.8, zorder=2)
        if family == 'Base':
            ax.scatter(x, y, marker='*', s=125, color='#252525' if p['benchmark_run'] == 70 else '#858585', zorder=6)
            continue
        color = STYLE[family][0]; marker = 'o' if p['benchmark_run'] == 70 else 'D'
        face = color if p['benchmark_run'] == 70 else 'white'
        ax.scatter(x, y, marker=marker, s=47, facecolors=face, edgecolors=color, linewidths=1.2, zorder=4)
    positions = {
        'Ph': {0: (5.100, .601), .01: (5.110, .575), .05: (5.111, .552),
               .1: (5.177, .537), .5: (5.487, .474)},
        'P2': {0: (5.248, .607), .01: (5.231, .574), .05: (5.273, .547),
               .1: (5.323, .529), .5: (5.549, .501)}}
    new_positions = {'Ph': {1.5: (5.158, .612), 2: (5.167, .594), 5: (5.193, .566)},
                     'P2': {1.5: (5.303, .601), 2: (5.316, .575), 5: (5.389, .559)}}
    for family in STYLE:
        color = STYLE[family][0]
        rows = sorted((p for p in points if p['benchmark_run'] == 70 and
                       p['family'] == family and p['mode'] == 'candidate'), key=lambda p: p['kappa'])
        ax.plot([p['loss'] for p in rows], [p['latency_ms'] for p in rows], color=color,
                ls='--' if family == 'Ph' else '-', lw=1, alpha=.55, zorder=1)
        for p in rows:
            ax.annotate(f"κ={p['kappa']:g}", (p['loss'], p['latency_ms']), xytext=positions[family][p['kappa']],
                fontsize=8.5, color=color, arrowprops=dict(arrowstyle='-', lw=.5, color=color))
        new = sorted((p for p in points if p['benchmark_run'] == 72 and p['family'] == family
                      and p['lambda'] > 1), key=lambda p: p['lambda'])
        ax.plot([p['loss'] for p in new], [p['latency_ms'] for p in new], color=color,
                ls=':', lw=1, alpha=.6, zorder=1)
        for p in (p for p in points if p['benchmark_run'] == 72 and p['family'] == family
                  and p['lambda'] > 1):
            ax.annotate(f"λ={p['lambda']:g}", (p['loss'], p['latency_ms']), xytext=new_positions[family][p['lambda']],
                fontsize=8.5, color=color, arrowprops=dict(arrowstyle='-', lw=.5, color=color))
        refs = [p for p in points if p['benchmark_run'] == 72 and p['family'] == family and p['lambda'] == 1]
        target = max(refs, key=lambda p: p['latency_ms'])
        ax.annotate('λ=1 controls', (target['loss'], target['latency_ms']),
            xytext=(5.103, .627) if family == 'Ph' else (5.264, .623), fontsize=8.5, color=color,
            arrowprops=dict(arrowstyle='-', lw=.5, color=color))
    base = max((p for p in points if p['family'] == 'Base' and p['benchmark_run'] == 72),
               key=lambda p: p['latency_ms'])
    ax.annotate('Base references', (base['loss'], base['latency_ms']), xytext=(5.224, .650),
                fontsize=8.5, arrowprops=dict(arrowstyle='-', lw=.5, color='#555555'))
    ax.set(xlim=(5.095, 5.62), ylim=(.46, .670), xlabel='Quality: canonical FP16 validation loss (lower is better)',
           ylabel='Median BF16 full-forward latency (ms; lower is better)')
    ax.set_xticks([5.1, 5.2, 5.3, 5.4, 5.5, 5.6]); ax.set_yticks([.48, .52, .56, .60, .64])
    ax.grid(color='#E7E9EC', lw=.6); ax.set_axisbelow(True)
    handles = [Line2D([], [], color=STYLE[f][0], ls='--' if f == 'Ph' else '-', label='T2/' + f) for f in STYLE]
    handles += [Line2D([], [], marker='o', color='#555555', ls='none', label='κ sweep: Run070 K050'),
        Line2D([], [], marker='D', color='#555555', mfc='white', ls='none', label='λ sweep: Run072 K050'),
        Line2D([], [], marker='*', color='#252525', ms=9, ls='none', label='Base: Run070'),
        Line2D([], [], marker='*', color='#858585', ms=9, ls='none', label='Base: Run072 (3 groups)')]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.54, .831), ncol=3,
               fontsize=9, frameon=False, columnspacing=2.4)
    fig.text(.54, .065, 'RTX5090 in both sessions; K050 recipe timings and native-graph Base references; 16 conditions plus λ=1 retimings.\n'
        'Bars: three process-median ranges. 500 documents / 338 blocks; one seed. BF16 B=1, T=2048, full logits.\n'
        'Separate physical cards/sessions: compare latency ratios only against matched same-session references.',
        ha='center', fontsize=8.5)
    return fig


def main():
    data = collect(); (HERE / 'figures').mkdir(exist_ok=True)
    fig = make_figure(data); output = HERE / 'figures/01-14m-t2-ph-p2-latency-quality.pdf'
    fig.savefig(output, metadata={'Title': '14M scalar T2 Ph/P2 across measured kappa and lambda',
                                 'CreationDate': None, 'ModDate': None})
    plt.close(fig); data['output'] = record(output)
    (HERE / 'data/latency-quality.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    lines = ['# Measured 14M T2 latency-quality coordinates', '',
        'Quality is X (canonical FP16 loss); latency is Y (BF16 full-forward host median), in a single panel. Lambda timings use qualified K050 on Run072 RTX5090; kappa timings retain Run070 RTX5090. All 16 conditions, repeated λ=1 controls and matched Base references remain. Separate physical cards/sessions are identified below; native alternatives are retained but omitted from the figure.', '',
        '| GPU | Run | Recipe | κ | λ | Group | Mode | Qualified | Plotted | Loss | Latency ms | Process median range ms |',
        '| --- | ---: | --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: | --- |']
    displayed = display_points(data)
    for p in data['points']:
        lines.append(f"| {p['gpu']} | {p['benchmark_run']} | {p['family']} | {p['kappa']:g} | {p['lambda']:g} | {p['benchmark_group']} | {p['mode']} | {p['qualified']} | {p in displayed} | {p['loss']:.6f} | {p['latency_ms']:.6f} | {min(p['process_medians']):.6f}-{max(p['process_medians']):.6f} |")
    (HERE / 'results/LATENCY-QUALITY-POINTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print('16 measured grid conditions / 26 qualified plotted observations; 48-row evidence inventory retained.')


if __name__ == '__main__':
    main()
