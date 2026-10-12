"""Show quality and absolute latency versus lambda, holding scalar T2 kappa=0."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from sources import HERE, REPO

STYLE = {'Ph': ('#009C95', 'o', '--'), 'P2': ('#C56B26', 'D', '-')}


def record(path):
    return dict(path=path.relative_to(REPO).as_posix(), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def display_lambda(point):
    # Base has no pressure lambda; its X position identifies the timing group.
    return float(point['benchmark_group'].split('=')[1]) if point['family'] == 'Base' else point['lambda']


def collect():
    source = HERE / 'data/latency-quality.json'
    data = json.loads(source.read_text(encoding='utf-8'))
    assert data['status'] == 'verified' and data['grid_conditions'] == 16
    points = [p for p in data['points'] if p['benchmark_run'] == 72 and p['qualified']
              and (p['family'] == 'Base' or p['mode'] == 'candidate')]
    assert len(points) == 15 and all(p['kappa'] == 0 and p['gpu'] == 'RTX5090' for p in points)
    assert all(p['mode'] == ('native' if p['family'] == 'Base' else 'candidate') for p in points)
    assert len({p['gpu_uuid'] for p in points}) == 1
    quality = []
    for family in STYLE:
        for lam in (1, 1.5, 2, 5):
            rows = [p for p in points if p['family'] == family and p['lambda'] == lam]
            assert len({(p['loss'], p['checkpoint_sha256']) for p in rows}) == 1
            p = rows[0]
            quality.append({k: p[k] for k in ('family', 'lambda', 'kappa', 'loss', 'checkpoint_sha256', 'source_attempt')})
    base = [p for p in points if p['family'] == 'Base']
    assert len(base) == 3 and len({(p['loss'], p['checkpoint_sha256']) for p in base}) == 1
    sources = {s['path']: s for s in data['sources']}
    for path in (source, Path(__file__)):
        identity = record(path); sources[identity['path']] = identity
    return dict(status='verified', quality_points=quality, base_loss=base[0]['loss'], latency_points=points,
        benchmark_run=72, gpu_uuid=points[0]['gpu_uuid'],
        scope='14M scalar T2/Ph and T2/P2; kappa=0; lambda=1/1.5/2/5; b=1',
        coordinates=dict(left='x=lambda; y=canonical FP16 validation loss',
                         right='x=lambda (Base: matched timing-group lambda); y=pooled median BF16 host full-forward ms'),
        sources=sorted(sources.values(), key=lambda s: s['path']))


def make_figure(data):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7})
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.2))
    fig.subplots_adjust(left=.085, right=.985, bottom=.24, top=.74, wspace=.28)
    fig.suptitle('14M T2/Ph and T2/P2: λ sweep at κ=0, b=1', y=.975, fontsize=14)
    left, right = axes
    for family, (color, marker, linestyle) in STYLE.items():
        rows = sorted((p for p in data['quality_points'] if p['family'] == family), key=lambda p: p['lambda'])
        left.plot([p['lambda'] for p in rows], [p['loss'] for p in rows], color=color, ls=linestyle, lw=1.2)
        for p in rows:
            left.scatter(p['lambda'], p['loss'], color=color, marker=marker, s=43, zorder=4)
            left.annotate(f"{p['loss']:.4f}", (p['lambda'], p['loss']), xytext=(0, -18 if family == 'Ph' else 9),
                          textcoords='offset points', ha='center', fontsize=8, color=color)
        new = sorted((p for p in data['latency_points'] if p['family'] == family and
                      p['lambda'] > 1), key=lambda p: p['lambda'])
        right.plot([p['lambda'] for p in new], [p['latency_ms'] for p in new],
                   color=color, ls=linestyle, lw=1, alpha=.6, zorder=1)
    left.axhline(data['base_loss'], color='#6B6B6B', ls=':', lw=1)
    left.text(3.05, data['base_loss'] + .006, 'Base (no OL1)', color='#555555', fontsize=8.5)
    for p in data['latency_points']:
        x, y = display_lambda(p), p['latency_ms']
        right.plot([x, x], [min(p['process_medians']), max(p['process_medians'])],
                   color='#8A8A8A', lw=.8, zorder=2)
        if p['family'] == 'Base':
            right.scatter(x, y, marker='*', s=105, color='#555555', zorder=6)
            continue
        color, marker, _ = STYLE[p['family']]
        right.scatter(x, y, marker=marker, s=44, facecolors=color, edgecolors=color, linewidths=1.2, zorder=4)
    right.text(.97, .97, 'RTX5090 · Run072 K050',
               transform=right.transAxes, ha='right', va='top', fontsize=8.5, color='#555555')
    control = next(p for p in data['latency_points'] if p['family'] == 'Ph' and p['lambda'] == 1
                   and p['mode'] == 'candidate' and p['benchmark_group'] == 'lambda=5.0')
    right.annotate('λ=1 controls\n3 timing groups', (1, control['latency_ms']), xytext=(1.1, .615),
                   fontsize=8, color='#555555', arrowprops=dict(arrowstyle='-', lw=.5, color='#555555'))
    left.set(title='(a) λ versus quality', ylabel='Canonical FP16 validation loss (lower is better)', ylim=(5.09, 5.41))
    right.set(title='(b) λ versus latency', ylabel='Median BF16 full-forward latency (ms)', ylim=(.545, .660))
    for ax in axes:
        ax.set(xlim=(.72, 5.30), xlabel='OL1 pressure weight λ')
        ax.set_xticks([1, 1.5, 2, 5], ['1', '1.5', '2', '5'])
        ax.grid(color='#E7E9EC', lw=.6); ax.set_axisbelow(True)
        ax.set_title(ax.get_title(), loc='left', pad=12); ax.set_title('')
    handles = [Line2D([], [], color=c, marker=m, ls=ls, label='T2/' + f)
               for f, (c, m, ls) in STYLE.items()]
    handles += [Line2D([], [], marker='o', color='#555555', ls='none', label='K050: RTX5090'),
                Line2D([], [], marker='*', color='#555555', ls=':', ms=9, label='Base: native graph')]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.535, .864), ncol=4,
               fontsize=9, frameon=False, columnspacing=2.2)
    fig.text(.535, .057, 'Left: eight checkpoints; full 500-document / 338-block FP16 quality; one seed; 1,444 tail tokens excluded.\n'
        'Right: matched RTX5090; BF16 B=1, T=2048, full logits; 1,344 samples per mode. Bars: three process-median ranges.\n'
        'λ=1 controls retain three separate retimings. Base stars are positioned by the matched timing group, not a Base λ.\n'
        'Lines are visual guides between measured settings; all displayed timings passed numerical qualification.', ha='center', fontsize=8.5)
    return fig


def main():
    data = collect(); fig = make_figure(data)
    output = HERE / 'figures/03-14m-t2-ph-p2-lambda-quality-latency.pdf'
    fig.savefig(output, metadata={'Title': '14M T2 Ph/P2 quality and latency versus lambda at kappa zero',
                                 'CreationDate': None, 'ModDate': None})
    plt.close(fig); data['output'] = record(output)
    (HERE / 'data/lambda-quality-latency.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n',
                                                        encoding='utf-8', newline='\n')
    lines = ['# Lambda versus quality and latency at kappa zero', '',
        'Left: eight unique Ph/P2 checkpoints and a constant Base loss reference. Right: 12 qualified K050 recipe observations and three matched native-graph Base observations, all from one Run072 RTX5090. The three λ=1 retimings per recipe remain separate. Base has no OL1 λ; its plotted X identifies the matched timing group.', '',
        '| Recipe | κ | λ | Canonical FP16 loss |', '| --- | ---: | ---: | ---: |']
    for p in data['quality_points']:
        lines.append(f"| {p['family']} | 0 | {p['lambda']:g} | {p['loss']:.6f} |")
    lines += [f"| Base | N/A | N/A | {data['base_loss']:.6f} |", '',
        '| Recipe | λ | Group | X | Mode | Qualified | Latency ms | Process median range ms |',
        '| --- | ---: | --- | ---: | --- | --- | ---: | --- |']
    for p in data['latency_points']:
        lam = 'N/A' if p['family'] == 'Base' else f"{p['lambda']:g}"
        lines.append(f"| {p['family']} | {lam} | {p['benchmark_group']} | {display_lambda(p):g} | {p['mode']} | {p['qualified']} | {p['latency_ms']:.6f} | {min(p['process_medians']):.6f}-{max(p['process_medians']):.6f} |")
    (HERE / 'results/LAMBDA-QUALITY-LATENCY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print('8 quality checkpoints / 15 qualified Run072 RTX5090 timings; K050 lambda variants, controls and Base retained.')


if __name__ == '__main__':
    main()
