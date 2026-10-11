"""Plot the measured 14M scalar T2 grid, separating GPU and qualification."""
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
    return dict(status='verified', models='14M scalar one-sided T2 only', points=points,
        grid_conditions=len(grid), coordinates='x=pooled median BF16 host full-forward ms; y=canonical FP16 validation loss',
        sources=sorted(SOURCES.values(), key=lambda r: r['path']))


def make_figure(data):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.985, bottom=.20, top=.77, wspace=.13)
    fig.suptitle('14M T2/Ph and T2/P2: latency-quality trade-off', y=.975, fontsize=14)
    for ax, gpu in zip(axes, ('RTX5090', 'Blackwell')):
        group = [p for p in data['points'] if p['gpu'] == gpu]
        for p in group:
            family = p['family']
            x, y = p['latency_ms'], p['loss']
            low, high = min(p['process_medians']), max(p['process_medians'])
            ax.plot([low, high], [y, y], color='#9A9A9A', lw=.7, zorder=2)
            if family == 'Base':
                ax.scatter(x, y, marker='*', s=110, color='#252525', zorder=5)
                continue
            color, marker = STYLE[family]
            face = color if p['mode'] == 'candidate' and p['qualified'] else 'white'
            ax.scatter(x, y, marker=marker, s=46, facecolors=face, edgecolors=color, linewidths=1.2, zorder=4)
            if not p['qualified']:
                ax.scatter(x, y, marker='x', s=24, color=color, linewidths=1.05, zorder=5)
        if gpu == 'RTX5090':
            offsets = {'Ph': [(9, -17), (0, 17), (-7, -18), (-5, 12), (8, -13)],
                       'P2': [(8, 8), (-5, -18), (-18, -14), (-18, 7), (8, 5)]}
            for family in STYLE:
                rows = sorted((p for p in group if p['family'] == family and p['mode'] == 'candidate'), key=lambda p: p['kappa'])
                ax.plot([p['latency_ms'] for p in rows], [p['loss'] for p in rows], color=STYLE[family][0], lw=1, alpha=.65, zorder=1)
                for p, offset in zip(rows, offsets[family]):
                    ax.annotate(f"κ={p['kappa']:g}", (p['latency_ms'], p['loss']), xytext=offset,
                        textcoords='offset points', fontsize=8, color=STYLE[family][0],
                        arrowprops=dict(arrowstyle='-', lw=.45, color=STYLE[family][0]))
            base = next(p for p in group if p['family'] == 'Base')
            ax.annotate('Base', (base['latency_ms'], base['loss']), xytext=(7, 9),
                        textcoords='offset points', fontsize=9)
            ax.set_title('(a) RTX5090: λ=1, all five κ values', loc='left', pad=12)
        else:
            locations = {'Ph': {1.5: (.625, 5.163), 2: (.593, 5.115), 5: (.566, 5.192)},
                         'P2': {1.5: (.611, 5.316), 2: (.570, 5.274), 5: (.554, 5.378)}}
            for family in STYLE:
                for p in (p for p in group if p['family'] == family and p['mode'] == 'candidate' and p['lambda'] > 1):
                    ax.annotate(f"λ={p['lambda']:g}", (p['latency_ms'], p['loss']),
                        xytext=locations[family][p['lambda']], fontsize=8, color=STYLE[family][0],
                        arrowprops=dict(arrowstyle='-', lw=.5, color=STYLE[family][0]))
                references = [p for p in group if p['family'] == family and p['lambda'] == 1 and p['mode'] == 'candidate']
                target = max(references, key=lambda p: p['latency_ms'])
                pos = (.64, 5.107) if family == 'Ph' else (.64, 5.252)
                ax.annotate('λ=1 controls', (target['latency_ms'], target['loss']), xytext=pos,
                    fontsize=8, color=STYLE[family][0], arrowprops=dict(arrowstyle='-', lw=.5, color=STYLE[family][0]))
            base = min((p for p in group if p['family'] == 'Base'), key=lambda p: p['latency_ms'])
            ax.annotate('Base controls', (base['latency_ms'], base['loss']), xytext=(.642, 5.23),
                        fontsize=8, arrowprops=dict(arrowstyle='-', lw=.5, color='#252525'))
            ax.text(.025, .98, 'Crossed points: K050 failed logit qualification',
                    transform=ax.transAxes, va='top', fontsize=8.5, color='#873A32')
            ax.set_title('(b) RTX PRO 6000 Blackwell: κ=0, all λ', loc='left', pad=12)
        ax.set(xlim=(.45, .71), ylim=(5.08, 5.64), xlabel='Median BF16 full-forward latency (ms)')
        ax.grid(color='#E7E9EC', lw=.6); ax.set_axisbelow(True)
        ax.set_xticks([.45, .50, .55, .60, .65, .70])
    axes[0].set_ylabel('Canonical FP16 validation loss (lower is better)')
    handles = [Line2D([], [], marker=m, color=c, ls='none', label='T2/' + f) for f, (c, m) in STYLE.items()]
    handles += [Line2D([], [], marker='o', color='#555555', mfc='white', ls='none', label='Native graph: qualified'),
        Line2D([], [], marker='o', color='#555555', ls='none', label='K050: qualified'),
        Line2D([], [], marker='x', color='#555555', ls='none', label='K050: UNQUALIFIED'),
        Line2D([], [], marker='*', color='#252525', ms=9, ls='none', label='Best qualified Base')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.52, .865), ncol=3,
               fontsize=9, frameon=False, columnspacing=2.5)
    fig.text(.52, .04, '14M only; 500 validation documents / 338 blocks; one seed. BF16 B=1, T=2048, full logits.\n'
        'GPU panels retain absolute timings separately. Bars: three process-median ranges; crossed points establish no speedup.',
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
        'Canonical FP16 loss versus BF16 full-forward host median; GPU panels remain separate. All 16 measured grid conditions, repeated λ=1 controls and Base references are retained.', '',
        '| GPU | Recipe | κ | λ | Group | Mode | Qualified | Loss | Latency ms | Process median range ms |',
        '| --- | --- | ---: | ---: | --- | --- | --- | ---: | ---: | --- |']
    for p in data['points']:
        lines.append(f"| {p['gpu']} | {p['family']} | {p['kappa']:g} | {p['lambda']:g} | {p['benchmark_group']} | {p['mode']} | {p['qualified']} | {p['loss']:.6f} | {p['latency_ms']:.6f} | {min(p['process_medians']):.6f}-{max(p['process_medians']):.6f} |")
    (HERE / 'results/LATENCY-QUALITY-POINTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print('16 measured grid conditions / 48 plotted observations; GPU and qualification distinctions preserved.')


if __name__ == '__main__':
    main()
