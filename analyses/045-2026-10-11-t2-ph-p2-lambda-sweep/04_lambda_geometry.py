"""OL1 opposing component and pre-cap budget versus lambda at fixed kappa=0."""
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from sources import HERE, REPO, SOURCES, read

AUDITOR = REPO / 'analyses/021-2026-09-10-training-results-figures/02_ol1_geometry.py'
spec = importlib.util.spec_from_file_location('retained_geometry_auditor', AUDITOR)
geometry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)
STYLE = {'Ph': ('#009C95', 'o', '--'), 'P2': ('#C56B26', 'D', '-')}


def record(path):
    return dict(path=path.relative_to(REPO).as_posix(), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def collect():
    verification = read(HERE / 'data/verification.json')
    identity = next(r for r in verification['outputs'] if r['path'] == 'data/tables.json')
    models = read(HERE / identity['path'], identity)['models']
    points = []
    for model in models:
        if model['recipe'] == 'Base':
            continue
        root = REPO / model['source_attempt']
        manifest = read(root / 'manifest.json')
        pressure = manifest['activation_pressure']
        assert pressure['weight'] == model['lambda'] and pressure['step_budget'] == 1
        assert manifest['condition']['gate_threshold'] == 0
        assert manifest['status'] == 'completed' and manifest['completed_steps'] == 712
        inventory = read(root / 'transfer_inventory.json')
        events_path = root / 'events.jsonl'
        expected = next(r for r in inventory['files'] if r['path'] == 'events.jsonl')
        actual = record(events_path)
        assert all(expected[k] == actual[k] for k in ('bytes', 'sha256'))
        SOURCES[actual['path']] = actual
        rows = [json.loads(line) for line in events_path.read_text(encoding='utf-8').splitlines()]
        rows = [r for r in rows if r['event'] == 'train']
        assert [r['step'] for r in rows] == list(range(1, 713))
        for row in rows:
            geometry.audit_step(row, pressure)
            assert row['pressure_capture_tensor_count'] == (6 if model['recipe'] == 'T2/Ph' else 12)
        opposing = [100 * geometry.opposing_component_ratio(r) for r in rows]
        budget = [r['pressure_to_task_ratio_raw'] / pressure['step_budget'] for r in rows]
        applied = [r['pressure_to_task_ratio_final'] / pressure['step_budget'] for r in rows]
        points.append(dict(family=model['recipe'][3:], lambda_=model['lambda'], kappa=0,
            source_attempt=model['source_attempt'], pressure=pressure,
            eligible_parameter_tensors=sorted({r['eligible_parameter_tensors'] for r in rows}),
            steps=712, zero_lr_boundaries=sum(r['learning_rate'] == 0 for r in rows),
            cap_active_boundaries=sum(r['trust_scale'] < 1 for r in rows),
            trace=dict(opposing_percent=opposing,
                       lambda_weighted_opposing_percent=[model['lambda'] * v for v in opposing],
                       pre_cap_ratio=budget, applied_ratio=applied),
            opposing_percent_quantiles=np.quantile(opposing, [.25, .5, .75]).tolist(),
            pre_cap_ratio_quantiles=np.quantile(budget, [.25, .5, .75]).tolist(),
            applied_ratio_quantiles=np.quantile(applied, [.25, .5, .75]).tolist()))
    for p in points:
        p['lambda'] = p.pop('lambda_')
    assert {(p['family'], p['lambda']) for p in points} == {(f, l) for f in STYLE for l in (1, 1.5, 2, 5)}
    previous = read(REPO / 'analyses/044-2026-10-11-t2-ph-p2-ol1-geometry/data/geometry.json')
    for p in points:
        if p['lambda'] == 1:
            reference = next(r for r in previous['conditions'] if r['family'] == p['family'] and r['kappa'] == 0)
            assert p['trace']['opposing_percent'] == reference['trace']['rho_percent']
            assert p['trace']['pre_cap_ratio'] == reference['trace']['pre_cap_ratio']
    for path in (Path(__file__), AUDITOR):
        SOURCES[path.relative_to(REPO).as_posix()] = record(path)
    return dict(status='verified', conditions=points, audited_boundaries=5696,
        definitions=dict(opposing_percent='100*max(0,-dot(u,w))/(||u||^2+eps); w is UNWEIGHTED; before lambda/cap/LR',
            pre_cap_ratio='lambda*||w_safe||/(||u||+eps)/b; after projection, before norm cap/LR',
            quantiles='linear 25th/50th/75th percentiles of all 712 boundaries, including aligned zeros and first zero-LR boundary',
            weighted_alternative='lambda times opposing_percent is retained in traces but is not the plotted opposing-component definition'),
        sources=sorted(SOURCES.values(), key=lambda r: r['path']))


def make_figure(data):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10.5, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5))
    fig.subplots_adjust(left=.105, right=.985, top=.78, bottom=.27, wspace=.38)
    fig.suptitle('OL1 geometry versus λ on Pythia-14M', fontsize=14, y=.98)
    for family, (color, marker, style) in STYLE.items():
        group = sorted((p for p in data['conditions'] if p['family'] == family), key=lambda p: p['lambda'])
        x = [p['lambda'] for p in group]
        for ax, field in zip(axes, ('opposing_percent_quantiles', 'pre_cap_ratio_quantiles')):
            low, middle, high = np.asarray([p[field] for p in group]).T
            ax.errorbar(x, middle, yerr=(middle - low, high - middle),
                color=color, marker=marker, ls=style, lw=1.5, ms=5.5, mfc=color,
                mec='white', mew=.6, elinewidth=.9, capsize=3)
    axes[0].set_title('(a) Opposing component', loc='left', pad=11)
    axes[0].set_ylabel('Unweighted removed component\n(% of task-direction norm)')
    axes[1].set_title('(b) Pressure budget', loc='left', pad=11)
    axes[1].set_ylabel(r'Pre-cap norm ratio $r/b$')
    axes[1].axhline(1, color='#686D73', lw=.85, ls=(0, (3, 3)))
    axes[1].text(4.9, 1.04, 'Norm cap b=1', color='#686D73', ha='right', fontsize=9)
    for ax, field in zip(axes, ('opposing_percent_quantiles', 'pre_cap_ratio_quantiles')):
        maximum = max(p[field][2] for p in data['conditions'])
        ax.set(xlim=(.85, 5.15), ylim=(0, max(maximum * 1.17, 1.25) if ax is axes[1] else maximum * 1.17),
               xlabel=r'Pressure weight $\lambda$')
        ax.set_xticks([1, 1.5, 2, 5], ['1', '1.5', '2', '5'])
        ax.grid(axis='y', color='#E7E9EC', lw=.6); ax.set_axisbelow(True)
    handles = [Line2D([], [], color=c, marker=m, ls=s, lw=1.5, label='T2/' + f)
               for f, (c, m, s) in STYLE.items()]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.53, .11), ncol=2,
               frameon=False, fontsize=10, columnspacing=3)
    fig.text(.53, .04, 'κ=0 and b=1; medians and IQRs over 712 boundaries per condition; one seed.\n'
             'Opposing component uses unweighted w, before λ and cap; budget ratio includes λ.',
             ha='center', fontsize=8.5)
    return fig


def main():
    data = collect(); (HERE / 'figures').mkdir(exist_ok=True)
    fig = make_figure(data); output = HERE / 'figures/02-14m-t2-ph-p2-ol1-by-lambda.pdf'
    fig.savefig(output, metadata={'Title': 'OL1 opposing component and pressure budget versus lambda, 14M kappa zero',
                                 'CreationDate': None, 'ModDate': None})
    plt.close(fig); data['output'] = record(output)
    (HERE / 'data/lambda-geometry.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    lines = ['# OL1 geometry versus lambda at kappa zero', '',
        'Unweighted opposing component follows Analysis044; pressure-budget ratio includes λ. All 712 boundaries contribute to median/IQR, including aligned zeros and the first zero-LR boundary.', '',
        '| Recipe | λ | Opposing median % | Opposing IQR % | Weighted opposing median % (not plotted) | Median r/b | r/b IQR | Capped / 712 |',
        '| --- | ---: | ---: | --- | ---: | ---: | --- | ---: |']
    for p in data['conditions']:
        a, b = p['opposing_percent_quantiles'], p['pre_cap_ratio_quantiles']
        lines.append(f"| T2/{p['family']} | {p['lambda']:g} | {a[1]:.6f} | {a[0]:.6f}-{a[2]:.6f} | {p['lambda'] * a[1]:.6f} | {b[1]:.6f} | {b[0]:.6f}-{b[2]:.6f} | {p['cap_active_boundaries']}/712 |")
    (HERE / 'results/LAMBDA-GEOMETRY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print('8 conditions / 5,696 audited boundaries; lambda=1 traces exactly match Analysis044.')


if __name__ == '__main__':
    main()
