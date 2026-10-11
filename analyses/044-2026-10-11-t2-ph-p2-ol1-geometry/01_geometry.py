"""Manuscript-style T2/Ph versus T2/P2 geometry from retained training logs."""
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT/'runs/070-2026-10-10-pythia14m-t2-p0-p2-rebuttal'
AUDITOR = ROOT/'analyses/021-2026-09-10-training-results-figures/02_ol1_geometry.py'
REFERENCE = ROOT/'manuscript/draft/figures/18-14m-70m-ol1-geometry.pdf'
REFERENCE_SCRIPT = ROOT/'analyses/024-2026-09-17-h-only-kernel-latency/29_ol1_appendix.py'
KAPPAS = (0., .01, .05, .1, .5)
STEPS = 712
LINEAR_THRESHOLD = .001  # percent, not a replacement for measured zeros
STYLES = {'Ph': ('#009C95', '--', 'o', r'$T_2/P_h$'),
          'P2': ('#C56B26', '-', 'D', r'$T_2/P_2$')}
spec = importlib.util.spec_from_file_location('retained_ol1_geometry', AUDITOR)
geometry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path):
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                sha256=sha(path))


def read(path, sources):
    sources[path.relative_to(ROOT).as_posix()] = record(path)
    return json.loads(path.read_text(encoding='utf-8'))


def pointwise_median(traces):
    """Keep each optimizer boundary; do not pool time or smooth trajectories."""
    array = np.asarray(traces, dtype=float)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError('Finite condition-by-boundary traces required')
    return np.median(array, axis=0).tolist()


def collect():
    sources = {p.relative_to(ROOT).as_posix(): record(p)
               for p in (Path(__file__), AUDITOR, REFERENCE, REFERENCE_SCRIPT)}
    references = read(RUN/'inference/provenance/references.json', sources)
    selected = [('Ph', r['dose'], ROOT/r['source'], r)
                for r in references['checkpoints'] if r['family'] == 'T2/Ph']
    for attempt in sorted((RUN/'artifacts/attempts').iterdir()):
        if not attempt.is_dir():
            continue
        m = read(attempt/'manifest.json', sources)
        if m['condition']['pressure_recipe'] == 'p2':
            selected.append(('P2', m['condition']['gate_threshold'], attempt, None))
    assert len(selected) == 10
    assert {(f, k) for f, k, _, _ in selected} == {
        (f, k) for f in STYLES for k in KAPPAS}
    conditions, code, protocols = [], {}, []
    for family, kappa, attempt, reference in sorted(selected, key=lambda x: (x[0], x[1])):
        manifest = read(attempt/'manifest.json', sources)
        metrics = read(attempt/'metrics.json', sources)
        inventory = read(attempt/'transfer_inventory.json', sources)
        events = attempt/'events.jsonl'
        expected = next(r for r in inventory['files'] if r['path'] == 'events.jsonl')
        assert expected['bytes'] == events.stat().st_size and expected['sha256'] == sha(events)
        sources[events.relative_to(ROOT).as_posix()] = record(events)
        if reference is not None:
            frozen = next(r for r in reference['provenance'] if r['path'].endswith('/manifest.json'))
            assert frozen['sha256'] == sha(attempt/'manifest.json')
        sites = ['h'] if family == 'Ph' else ['h', 'z']
        pressure = manifest['activation_pressure']
        assert pressure == dict(method='orthogonal_l1', sites=sites,
                                weight=1., step_budget=1., eps=1e-12)
        assert manifest['status'] == 'completed' and manifest['completed_steps'] == STEPS
        assert manifest['gradient_overflow_steps'] == []
        assert manifest['topology']['active_sites'] == ['h', 'z']
        assert manifest['topology']['site_gates'] == {
            s: dict(operator='one_sided_threshold', kappa=kappa) for s in ('h', 'z')}
        for entry in manifest['run_code']['files']:
            if Path(entry['path']).name not in geometry.CODE_NAMES:
                continue
            base = ROOT if entry['path'].startswith(('runs/', 'src/')) else attempt.parents[2]
            path = base/entry['path']
            contents = path.read_bytes()
            canonical = 'canonical_lf_bytes' in entry
            if canonical:
                contents = contents.replace(b'\r\n', b'\n')
            assert hashlib.sha256(contents).hexdigest() == entry['sha256'], path
            code[path.relative_to(ROOT).as_posix()] = dict(
                sha256=entry['sha256'], canonical_lf=canonical)
        rows = [json.loads(line) for line in events.read_text(encoding='utf-8').splitlines()]
        rows = [r for r in rows if r.get('event') == 'train']
        assert [r['step'] for r in rows] == list(range(1, STEPS+1))
        assert {r['condition_id'] for r in rows} == {manifest['condition']['id']}
        for row in rows:
            geometry.audit_step(row, pressure)
            assert row['task_direction_norm']**2 > pressure['eps']
            assert row['pressure_capture_tensor_count'] == 6*len(sites)
            if 'pressure_capture_names' in row:
                assert row['pressure_capture_names'] == sorted(
                    f'{s}.layer_{i}' for s in sites for i in range(6))
        summary = geometry.summarize(rows)
        trace = dict(rho_percent=[100*geometry.opposing_component_ratio(r) for r in rows],
                     pre_cap_ratio=[r['pressure_to_task_ratio_raw']/pressure['step_budget'] for r in rows])
        conditions.append(dict(family=family, kappa=kappa,
            source_attempt=attempt.relative_to(ROOT).as_posix(), pressure=pressure,
            eligible_parameter_tensors=sorted({r['eligible_parameter_tensors'] for r in rows}),
            pressure_capture_tensors=6*len(sites), summary=summary, trace=trace))
        protocols.append(dict(initial_parameter_sha256=manifest['initial_parameter_sha256'],
            training_schedule_hash=manifest['training_schedule_hash'], seeds=manifest['seeds'],
            input_tokens=manifest['input_tokens'], optimizer=metrics['recipe_mapping']['optimizer'],
            architecture=manifest['model']['architecture'], revision=manifest['model']['revision'],
            initialization=manifest['model']['initialization']))
    assert all(p == protocols[0] for p in protocols)
    medians = {f: pointwise_median([c['trace']['pre_cap_ratio'] for c in conditions
                                  if c['family'] == f]) for f in STYLES}
    return dict(status='verified', boundary_records=10*STEPS, matched_protocol=protocols[0],
        conditions=conditions, pointwise_median_pre_cap_ratio=medians,
        sources=list(sources.values()), verified_geometry_code=code,
        definitions=dict(rho_percent='100*max(0,-dot(u,w))/(norm(u)^2+eps), before cap/LR; task-normalized.',
            pre_cap_ratio='lambda*norm(w_safe)/(norm(u)+eps)/b, after projection, before cap/LR.',
            intervals='25th/75th percentiles over all 712 boundaries, including aligned zeros and zero-LR boundary.',
            bold_traces='Unsmoothed pointwise median over the five threshold traces.',
            left_axis='Symmetric log with linear region below .001 percent; measured zeros plotted at zero.'),
        limits='One seed; historical Ph training sessions. Ph averages 6 tensors, P2 12; eligible pools are 65/69 tensors. Global geometry does not isolate z or demonstrate quality/latency gains.')


def make_figure(data):
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
        'axes.titlesize':11.5, 'axes.labelsize':11, 'xtick.labelsize':10,
        'ytick.labelsize':10, 'axes.spines.top':False, 'axes.spines.right':False,
        'axes.linewidth':.65, 'pdf.fonttype':42, 'mathtext.fontset':'dejavusans'})
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 4.15))
    fig.subplots_adjust(left=.125, right=.985, top=.78, bottom=.28, wspace=.38)
    fig.suptitle('OL1 Geometry on Pythia-14M', fontsize=14, y=.98)
    steps = np.arange(1, STEPS+1)
    for offset, (family, (color, style, marker, label)) in zip((-.055,.055), STYLES.items()):
        group = sorted((c for c in data['conditions'] if c['family']==family), key=lambda c:c['kappa'])
        quantiles = np.array([[100*c['summary']['rho_opp'][k] for k in ('p25','median','p75')]
                              for c in group])
        low, med, high = quantiles.T
        left.errorbar(np.arange(5)+offset, med, yerr=(med-low,high-med),
            color=color, ls=style, lw=1.5, marker=marker, ms=5.2, mec='white', mew=.6,
            elinewidth=.8, capsize=2, capthick=.8)
        for c in group:
            right.plot(steps,c['trace']['pre_cap_ratio'],color=color,lw=.45,alpha=.13)
        right.plot(steps,data['pointwise_median_pre_cap_ratio'][family],
                   color=color,ls=style,lw=1.6)
    left.set_yscale('symlog',linthresh=LINEAR_THRESHOLD,linscale=.65)
    left.set(ylim=(-.00015,5),xlim=(-.3,4.3),xlabel=r'Threshold $\kappa$',
        ylabel='Removed opposing component\n'+r'(% of $\Vert u\Vert_2$)')
    left.set_xticks(range(5),['0','0.01','0.05','0.1','0.5'])
    left.set_yticks([0,.001,.01,.1,1],['0','0.001','0.01','0.1','1'])
    left.axhspan(0,LINEAR_THRESHOLD,color='#F2F3F5',zorder=0)
    left.minorticks_off()
    left.set_title('(a) Opposing component',loc='left',pad=10)
    right.set(yscale='log',ylim=(.004,50),xlim=(1,STEPS),xlabel='Optimizer step',
              ylabel=r'Pre-cap norm ratio $r/b$')
    right.set_xticks([1,200,400,600])
    right.set_yticks([.01,.1,1,10],['0.01','0.1','1','10'])
    right.minorticks_off()
    right.axhline(1,color='#666B71',lw=.8,ls=(0,(2,3)))
    right.text(695,1.12,'Norm cap',fontsize=9,color='#666B71',ha='right',va='bottom')
    right.set_title('(b) Pressure budget',loc='left',pad=10)
    for ax in (left,right):
        ax.tick_params(length=3,width=.65)
        ax.grid(axis='y',color='#E8EAED',lw=.6)
        ax.set_axisbelow(True)
    handles=[Line2D([],[],color=c,ls=s,lw=1.6,marker=m,ms=5.2,mec='white',mew=.6,label=l)
             for c,s,m,l in STYLES.values()]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.53,.085),
               ncol=2,frameon=False,fontsize=11,handlelength=2.4,columnspacing=3)
    fig.text(.53,.035,'712 steps per condition; five thresholds; one seed.\n'
             'Left axis: linear below 0.001%; zero medians retained.',ha='center',fontsize=8.5)
    return fig


def main():
    data=collect()
    for folder in ('data','figures'): (HERE/folder).mkdir(exist_ok=True)
    figure=make_figure(data)
    output=HERE/'figures/01-t2-ph-p2-ol1-geometry.pdf'
    figure.savefig(output,metadata={'Title':'T2/Ph and T2/P2 OL1 geometry on Pythia-14M',
                                   'CreationDate':None,'ModDate':None})
    plt.close(figure)
    data['output']=record(output)
    (HERE/'data/geometry.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8',newline='\n')
    lines=['# T2/Ph versus T2/P2 OL1 geometry','',
        '| kappa | Recipe | Removed/task median (%) | IQR (%) | Median r/b | Cap-active / 712 |',
        '|---:|---|---:|---|---:|---:|']
    for c in sorted(data['conditions'],key=lambda c:(c['kappa'],c['family'])):
        s=c['summary'];q=s['rho_opp']
        lines.append(f"| {c['kappa']:g} | {c['family']} | {100*q['median']:.6f} | "
            f"{100*q['p25']:.6f}-{100*q['p75']:.6f} | {s['median_pre_cap_ratio']:.6f} | {s['cap_active_steps']} |")
    lines+=['',data['limits'],'',
        'IQRs describe training-step variation. All aligned zeros and first zero-LR boundaries are included. '
        'The shaded left-axis region is linear below .001%; the right axis is logarithmic. '
        'The retained logs, executed geometry-code identities and full traces are in [geometry.json](../data/geometry.json).']
    (HERE/'results').mkdir(exist_ok=True)
    (HERE/'results/REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('10 conditions / 7,120 audited boundaries; PDF and reduction generated. Visual QA pending.')


if __name__=='__main__':main()
