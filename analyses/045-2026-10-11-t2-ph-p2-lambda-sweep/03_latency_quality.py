"""Plot the complete 14M T2 grid in one quality-X/latency-Y panel."""
import hashlib
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from sources import HERE, REPO, RUN, SOURCES, read

OLD = REPO / 'runs/070-2026-10-10-pythia14m-t2-p0-p2-rebuttal'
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
                points.append(dict(gpu='RTX5090', family=family, kappa=group['kappa'], lambda_=1 if key != 'base' else 0,
                    mode=mode, qualified=True, latency_ms=median(values), process_medians=per_process,
                    loss=group['canonical_fp16_losses'][key], source_attempt=checkpoints[key]['source'],
                    checkpoint_sha256=checkpoints[key]['final_checkpoint_content_sha256'],
                    benchmark_group='kappa=' + str(group['kappa'])))
    return points


def collect():
    points = old_points()
    verification = read(HERE / 'data/verification.json')
    identity = next(r for r in verification['outputs'] if r['path'] == 'data/tables.json')
    data = read(HERE / identity['path'], identity)
    for j in data['benchmark_groups']:
        assert len(j['processes']) == 3
        for key in ('ph', 'p2', 'ph_l1', 'p2_l1', 'base'):
            lam = j['lambda'] if key in ('ph', 'p2') else (0 if key == 'base' else 1)
            family = 'Base' if key == 'base' else ('Ph' if key.startswith('ph') else 'P2')
            model = next(m for m in data['models'] if m['recipe'] == ('Base' if family == 'Base' else 'T2/' + family)
                         and m['lambda'] == lam)
            modes = ['native', 'candidate'] if key != 'base' else [
                min((r for r in j['timings'] if r['key'] == 'base' and r['qualified']
                     and r['mode'] != 'no_skip'), key=lambda r: r['host_ms']['median'])['mode']]
            for mode in modes:
                row = next(r for r in j['timings'] if r['key'] == key and r['mode'] == mode)
                points.append(dict(gpu='Blackwell', family=family, kappa=0, lambda_=lam,
                    mode=mode, qualified=row['qualified'], latency_ms=row['host_ms']['median'],
                    process_medians=row['process_host_medians'], loss=model['canonical_loss'],
                    source_attempt=model['source_attempt'], checkpoint_sha256=model['checkpoint_content_sha256'],
                    benchmark_group='lambda=' + str(j['lambda'])))
    for p in points:
        p['lambda'] = p.pop('lambda_')
    grid = {(p['family'], p['kappa'], p['lambda']) for p in points if p['family'] != 'Base'}
    expected = {(f, k, 1) for f in STYLE for k in (0, .01, .05, .1, .5)}
    expected |= {(f, 0, lam) for f in STYLE for lam in (1.5, 2, 5)}
    assert grid == expected and len(points) == 48
    assert sum(not p['qualified'] for p in points) == 12
    for p in points:
        if p['family'] != 'Base' and p['lambda'] == 1 and p['kappa'] == 0:
            old = next(r for r in points if r['gpu'] == 'RTX5090' and r['family'] == p['family'] and r['kappa'] == 0)
            assert p['checkpoint_sha256'] == old['checkpoint_sha256'] and p['loss'] == old['loss']
    SOURCES[Path(__file__).relative_to(REPO).as_posix()] = record(Path(__file__))
    data = dict(status='verified', models='14M scalar one-sided T2 only', points=points,
        grid_conditions=len(grid), coordinates='x=canonical FP16 validation loss; y=pooled median BF16 host full-forward ms',
        sources=sorted(SOURCES.values(), key=lambda r: r['path']))
    data['display_selection'] = 'Lowest median among qualified native graph/K050 per checkpoint, GPU and benchmark group; all best-qualified Base references'
    data['plotted_observations'] = len(display_points(data))
    return data


def display_points(data):
    selected = {}
    for p in data['points']:
        if not p['qualified']:
            continue
        key = (p['gpu'], p['family'], p['kappa'], p['lambda'], p['benchmark_group'])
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
            ax.scatter(x, y, marker='*', s=125, color='#252525' if p['gpu'] == 'RTX5090' else '#858585', zorder=6)
            continue
        color = STYLE[family][0]; marker = 'o' if p['gpu'] == 'RTX5090' else 's'
        face = color if p['mode'] == 'candidate' and p['qualified'] else 'white'
        ax.scatter(x, y, marker=marker, s=47, facecolors=face, edgecolors=color, linewidths=1.2, zorder=4)
    positions = {
        'Ph': {0: (5.100, .596), .01: (5.161, .581), .05: (5.172, .562),
               .1: (5.177, .537), .5: (5.487, .474)},
        'P2': {0: (5.259, .606), .01: (5.231, .574), .05: (5.273, .547),
               .1: (5.323, .529), .5: (5.549, .501)}}
    new_positions = {'Ph': {1.5: (5.140, .700), 2: (5.162, .683), 5: (5.194, .674)},
                     'P2': {1.5: (5.302, .700), 2: (5.314, .679), 5: (5.383, .674)}}
    for family in STYLE:
        color = STYLE[family][0]
        rows = sorted((p for p in points if p['gpu'] == 'RTX5090' and
                       p['family'] == family and p['mode'] == 'candidate'), key=lambda p: p['kappa'])
        ax.plot([p['loss'] for p in rows], [p['latency_ms'] for p in rows], color=color,
                ls='--' if family == 'Ph' else '-', lw=1, alpha=.55, zorder=1)
        for p in rows:
            ax.annotate(f"κ={p['kappa']:g}", (p['loss'], p['latency_ms']), xytext=positions[family][p['kappa']],
                fontsize=8.5, color=color, arrowprops=dict(arrowstyle='-', lw=.5, color=color))
        for p in (p for p in points if p['gpu'] == 'Blackwell' and p['family'] == family
                  and p['lambda'] > 1):
            ax.annotate(f"λ={p['lambda']:g}", (p['loss'], p['latency_ms']), xytext=new_positions[family][p['lambda']],
                fontsize=8.5, color=color, arrowprops=dict(arrowstyle='-', lw=.5, color=color))
        refs = [p for p in points if p['gpu'] == 'Blackwell' and p['family'] == family and p['lambda'] == 1]
        target = max(refs, key=lambda p: p['latency_ms'])
        ax.annotate('λ=1 controls', (target['loss'], target['latency_ms']),
            xytext=(5.100, .686) if family == 'Ph' else (5.246, .690), fontsize=8.5, color=color,
            arrowprops=dict(arrowstyle='-', lw=.5, color=color))
    base = max((p for p in points if p['family'] == 'Base' and p['gpu'] == 'Blackwell'),
               key=lambda p: p['latency_ms'])
    ax.annotate('Base references', (base['loss'], base['latency_ms']), xytext=(5.224, .644),
                fontsize=8.5, arrowprops=dict(arrowstyle='-', lw=.5, color='#555555'))
    ax.set(xlim=(5.095, 5.62), ylim=(.46, .714), xlabel='Quality: canonical FP16 validation loss (lower is better)',
           ylabel='Median BF16 full-forward latency (ms; lower is better)')
    ax.set_xticks([5.1, 5.2, 5.3, 5.4, 5.5, 5.6]); ax.set_yticks([.48, .52, .56, .60, .64, .68, .70])
    ax.grid(color='#E7E9EC', lw=.6); ax.set_axisbelow(True)
    handles = [Line2D([], [], color=STYLE[f][0], ls='--' if f == 'Ph' else '-', label='T2/' + f) for f in STYLE]
    handles += [Line2D([], [], marker='o', color='#555555', ls='none', label='RTX5090: qualified K050'),
        Line2D([], [], marker='s', color='#555555', mfc='white', ls='none', label='Blackwell: native graph'),
        Line2D([], [], marker='*', color='#252525', ms=9, ls='none', label='Base: RTX5090'),
        Line2D([], [], marker='*', color='#858585', ms=9, ls='none', label='Base: Blackwell (3 groups)')]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.54, .831), ncol=3,
               fontsize=9, frameon=False, columnspacing=2.4)
    fig.text(.54, .065, 'Fastest qualified native graph/K050 per checkpoint and timing group; 16 conditions, λ=1 retimings and Base references.\n'
        'Bars: three process-median ranges. 500 documents / 338 blocks; one seed. BF16 B=1, T=2048, full logits.\n'
        'Absolute timings are GPU-specific; the combined display does not establish cross-GPU speedup.',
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
        'Quality is X (canonical FP16 loss); latency is Y (BF16 full-forward host median), in a single panel. Only the fastest qualified native graph/K050 is displayed per checkpoint, GPU and group. All 16 measured grid conditions, repeated λ=1 controls and Base references remain. The full evidence inventory is retained below; omitted timings are not plotted.', '',
        '| GPU | Recipe | κ | λ | Group | Mode | Qualified | Plotted | Loss | Latency ms | Process median range ms |',
        '| --- | --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: | --- |']
    displayed = display_points(data)
    for p in data['points']:
        lines.append(f"| {p['gpu']} | {p['family']} | {p['kappa']:g} | {p['lambda']:g} | {p['benchmark_group']} | {p['mode']} | {p['qualified']} | {p in displayed} | {p['loss']:.6f} | {p['latency_ms']:.6f} | {min(p['process_medians']):.6f}-{max(p['process_medians']):.6f} |")
    (HERE / 'results/LATENCY-QUALITY-POINTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print('16 measured grid conditions / 26 qualified plotted observations; 48-row evidence inventory retained.')


if __name__ == '__main__':
    main()
