"""Audit and plot all retained 31M/70M T2/Ph pressure-budget trajectories."""
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDITOR = ROOT / 'analyses/021-2026-09-10-training-results-figures/02_ol1_geometry.py'
STYLE_SOURCE = HERE / '02_pressure_budget.py'


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


geometry = import_file('geometry_audit', AUDITOR)
style = import_file('budget_style', STYLE_SOURCE)
plt = style.plt
STEPS = 712
RUNS = {'31M': ('054-2026-09-24-pythia31m-t2-ph',),
        '70M': ('043-2026-09-20-pythia70m-hz-h-only-ol1',
                '046-2026-09-20-pythia70m-hz-h-only-ol1-kappa05')}


def collect():
    sources = {p.relative_to(ROOT).as_posix(): style.identity(p)
               for p in (Path(__file__), STYLE_SOURCE, AUDITOR)}

    def read(path):
        sources[path.relative_to(ROOT).as_posix()] = style.identity(path)
        return json.loads(path.read_text(encoding='utf-8'))

    selected, excluded = [], []
    for scale, runs in RUNS.items():
        for name in runs:
            run = ROOT / 'runs' / name
            for attempt in sorted((run / 'artifacts/attempts').iterdir()):
                if not attempt.is_dir():
                    continue
                manifest = read(attempt / 'manifest.json')
                if manifest['activation_pressure']['method'] != 'orthogonal_l1':
                    continue
                if manifest['status'] != 'completed':
                    excluded.append(dict(source=attempt.relative_to(ROOT).as_posix(),
                        reason='Retired partial infrastructure attempt; completed replacement selected.'))
                    continue
                selected.append((scale, attempt, manifest))
    assert len(selected) == 10
    assert {(s, m['condition']['gate_threshold']) for s, _, m in selected} == {
        (s, k) for s in RUNS for k in style.STYLES}
    conditions, code, protocols, initializations = [], {}, [], {}
    for scale, attempt, manifest in selected:
        pressure = manifest['activation_pressure']
        kappa = manifest['condition']['gate_threshold']
        assert pressure == dict(method='orthogonal_l1', sites=['h'], weight=1.,
                                step_budget=1., eps=1e-12)
        assert manifest['completed_steps'] == STEPS
        assert manifest['gradient_overflow_steps'] == []
        assert manifest['topology']['active_sites'] == ['h', 'z']
        assert manifest['topology']['site_gates'] == {
            s: dict(operator='one_sided_threshold', kappa=kappa) for s in ('h', 'z')}
        model = manifest['model']
        assert model['architecture'] == f'EleutherAI/pythia-{scale.lower()}-deduped'
        assert model['initialization'] == 'random' and not model['released_weights_loaded']
        initial = dict(sha256=manifest['initial_parameter_sha256'],
                       architecture=model['architecture'], revision=model['revision'])
        assert initializations.setdefault(scale, initial) == initial
        metrics = read(attempt / 'metrics.json')
        inventory = read(attempt / 'transfer_inventory.json')
        events = attempt / 'events.jsonl'
        expected = next(r for r in inventory['files'] if r['path'] == 'events.jsonl')
        actual = style.identity(events)
        assert actual['bytes'] == expected['bytes'] and actual['sha256'] == expected['sha256']
        sources[actual['path']] = actual
        for entry in manifest['run_code']['files']:
            if Path(entry['path']).name not in geometry.CODE_NAMES:
                continue
            base = ROOT if entry['path'].startswith(('runs/', 'src/')) else attempt.parents[2]
            path = (base / entry['path']).resolve()
            raw = path.read_bytes()
            canonical = ('canonical_lf_bytes' in entry or
                         'CRLF to LF' in manifest['run_code'].get('text_normalization', ''))
            if canonical:
                raw = raw.replace(b'\r\n', b'\n')
            assert geometry.hashlib.sha256(raw).hexdigest() == entry['sha256'], path
            code[path.relative_to(ROOT).as_posix()] = dict(
                sha256=entry['sha256'], canonical_lf=canonical)
        rows = [json.loads(line) for line in events.read_text(encoding='utf-8').splitlines()
                if line.strip()]
        rows = [r for r in rows if r.get('event') == 'train']
        assert [r['step'] for r in rows] == list(range(1, STEPS + 1))
        assert {r['condition_id'] for r in rows} == {manifest['condition']['id']}
        for row in rows:
            geometry.audit_step(row, pressure)
            assert row['pressure_capture_tensor_count'] == 6
            assert row['pressure_sites'] == ['h']
            assert row['eligible_parameter_tensors'] == 65
        trace = [r['pressure_to_task_ratio_raw'] / pressure['step_budget'] for r in rows]
        conditions.append(dict(scale=scale, family='T2/Ph', kappa=kappa,
            source_attempt=attempt.relative_to(ROOT).as_posix(), pressure=pressure,
            steps=[r['step'] for r in rows], pre_cap_ratio=trace,
            median=float(np.median(trace)), final=trace[-1],
            minimum=min(trace), maximum=max(trace),
            cap_active_steps=sum(r['trust_scale'] < 1 for r in rows),
            zero_learning_rate_steps=sum(r['learning_rate'] == 0 for r in rows)))
        protocols.append(dict(seeds=manifest['seeds'], input_tokens=manifest['input_tokens'],
            schedule_hash=manifest['training_schedule_hash'],
            schedule=manifest['data']['training_schedule'],
            train=manifest['data']['train'], validation=manifest['data']['validation'],
            optimizer=metrics['recipe_mapping']['optimizer']['mapped_optimizer']))
    assert all(p == protocols[0] for p in protocols)
    return dict(status='verified', boundary_records=10 * STEPS, conditions=conditions,
        excluded_attempts=excluded, matched_protocol=protocols[0],
        initializations=initializations, sources=list(sources.values()),
        verified_geometry_code=code,
        definition='r/b=lambda*norm(w_safe)/(norm(u)+eps)/b; after projection, before cap/LR.',
        plotting='Five unsmoothed traces in each scale panel; shared log axes and kappa key; no median overlay.',
        limits='One seed; separate training sessions and different architecture widths/parameter vectors. '
               'Global adaptive geometry is descriptive; no quality/latency benefit or scaling law established.')


def make_figure(data):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.titlesize': 12, 'axes.labelsize': 11, 'xtick.labelsize': 10,
        'ytick.labelsize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .65, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans'})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.985, top=.80, bottom=.28, wspace=.22)
    fig.suptitle(r'OL1 Pressure Budget: $T_2/P_h$ on Pythia-31M and 70M', fontsize=14, y=.97)
    for ax, scale, title in zip(axes, RUNS, ('(a) Pythia-31M', '(b) Pythia-70M')):
        group = sorted((c for c in data['conditions'] if c['scale'] == scale),
                       key=lambda c: c['kappa'])
        for condition in group:
            kappa = condition['kappa']
            color, linestyle, marker = style.STYLES[kappa]
            ax.plot(condition['steps'], condition['pre_cap_ratio'], color=color,
                    ls=linestyle, marker=marker, markevery=100, ms=3.7,
                    mec='white', mew=.35, lw=1.15, alpha=.95,
                    label=fr'$\kappa={kappa:g}$')
        ax.set(yscale='log', ylim=(.004, 50), xlim=(1, STEPS), xlabel='Optimizer step')
        ax.set_title(title, loc='left', pad=10)
        ax.set_xticks([1, 200, 400, 600])
        ax.set_yticks([.01, .1, 1, 10], ['0.01', '0.1', '1', '10'])
        ax.tick_params(length=3, width=.65, labelleft=True)
        ax.minorticks_off()
        ax.grid(axis='y', color='#E8EAED', lw=.6)
        ax.set_axisbelow(True)
        ax.axhline(1, color='#666B71', lw=.8, ls=(0, (2, 3)))
        ax.text(695, 1.13, 'Norm cap', fontsize=9, color='#666B71', ha='right', va='bottom')
    axes[0].set_ylabel(r'Pre-cap norm ratio $r/b$')
    handles = [style.Line2D([], [], color=c, ls=s, marker=m, ms=4.5,
                   mec='white', mew=.35, lw=1.4, label=fr'$\kappa={k:g}$')
               for k, (c, s, m) in style.STYLES.items()]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.53, .11),
               ncol=5, frameon=False, fontsize=10.5, handlelength=3, columnspacing=1.7)
    fig.text(.53, .038, r'$\lambda=1$, $b=1$; 712 recorded steps per trajectory; one seed.'
             '\nUnsmoothed traces; first zero-learning-rate boundary included.',
             ha='center', fontsize=8.5)
    return fig


def main():
    data = collect()
    figure = make_figure(data)
    output = HERE / 'figures/03-t2-ph-31m-70m-pressure-budget-by-kappa.pdf'
    figure.savefig(output, metadata={'Title': 'T2 Ph OL1 pressure budget: 31M and 70M by kappa',
                                    'CreationDate': None, 'ModDate': None})
    plt.close(figure)
    data['output'] = style.identity(output)
    (HERE / 'data/pressure-budget-scales.json').write_text(
        json.dumps(data, indent=2) + '\n', encoding='utf-8', newline='\n')
    lines = ['# T2/Ph pressure budget: 31M and 70M', '',
        '| Scale | kappa | Median r/b | Final r/b | Range | Cap-active / 712 |',
        '|---|---:|---:|---:|---|---:|']
    for c in data['conditions']:
        lines.append(f"| {c['scale']} | {c['kappa']:g} | {c['median']:.6f} | "
                     f"{c['final']:.6f} | {c['minimum']:.6f}-{c['maximum']:.6f} | {c['cap_active_steps']} |")
    lines += ['', data['limits'], '',
        'All 712 steps per condition, including the first zero-LR boundary; lambda=b=1. '
        'Full traces and source hashes: [pressure-budget-scales.json](../data/pressure-budget-scales.json).']
    (HERE / 'results/PRESSURE-BUDGET-SCALES.md').write_text(
        '\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print('31M and 70M: all five kappas; 7,120 audited boundaries; PDF generated.')


if __name__ == '__main__':
    main()
