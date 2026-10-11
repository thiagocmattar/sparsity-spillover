"""Separate Ph/P2 panels with individually identified, unmodified kappa traces."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE / 'data/geometry.json'
REFERENCE = HERE / 'figures/01-t2-ph-p2-ol1-geometry.pdf'
STEPS = 712
# Colorblind-safe colors, reinforced by different line styles and sparse markers.
STYLES = {
    0.: ('#333333', '-', 'o'),
    .01: ('#0072B2', '--', 's'),
    .05: ('#D55E00', '-.', '^'),
    .1: ('#009E73', ':', 'D'),
    .5: ('#CC79A7', (0, (5, 2, 1, 2, 1, 2)), 'v'),
}


def identity(path):
    raw = path.read_bytes()
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest())


def load_data():
    data = json.loads(SOURCE.read_text(encoding='utf-8'))
    assert data['status'] == 'verified' and data['boundary_records'] == 10 * STEPS
    assert len(data['conditions']) == 10
    assert {(c['family'], c['kappa']) for c in data['conditions']} == {
        (family, kappa) for family in ('Ph', 'P2') for kappa in STYLES}
    assert identity(REFERENCE) == data['output']
    # The original reduction already audited the geometry at every boundary.
    # Recheck its retained source identities before reusing the traces.
    for source in data['sources']:
        assert identity(ROOT / source['path']) == source, source['path']
    for condition in data['conditions']:
        trace = np.asarray(condition['trace']['pre_cap_ratio'])
        assert trace.shape == (STEPS,) and np.isfinite(trace).all()
        assert (trace > 0).all()
        assert condition['pressure']['weight'] == condition['pressure']['step_budget'] == 1.
    return data


def make_figure(data):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.titlesize': 12, 'axes.labelsize': 11, 'xtick.labelsize': 10,
        'ytick.labelsize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .65, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans'})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.985, top=.80, bottom=.28, wspace=.22)
    fig.suptitle('OL1 Pressure Budget on Pythia-14M', fontsize=14, y=.97)
    steps = np.arange(1, STEPS + 1)
    for ax, family, title in zip(axes, ('Ph', 'P2'),
                              (r'(a) $T_2/P_h$', r'(b) $T_2/P_2$')):
        group = sorted((c for c in data['conditions'] if c['family'] == family),
                       key=lambda c: c['kappa'])
        for condition in group:
            kappa = condition['kappa']
            color, linestyle, marker = STYLES[kappa]
            ax.plot(steps, condition['trace']['pre_cap_ratio'], color=color,
                    ls=linestyle, marker=marker, markevery=100, ms=3.7,
                    mec='white', mew=.35, lw=1.15, alpha=.95,
                    label=fr'$\kappa={kappa:g}$')
        ax.set(yscale='log', ylim=(.004, 50), xlim=(1, STEPS),
               xlabel='Optimizer step')
        ax.set_title(title, loc='left', pad=10)
        ax.set_xticks([1, 200, 400, 600])
        ax.set_yticks([.01, .1, 1, 10], ['0.01', '0.1', '1', '10'])
        ax.tick_params(length=3, width=.65, labelleft=True)
        ax.minorticks_off()
        ax.grid(axis='y', color='#E8EAED', lw=.6)
        ax.set_axisbelow(True)
        ax.axhline(1, color='#666B71', lw=.8, ls=(0, (2, 3)))
        ax.text(695, 1.13, 'Norm cap', fontsize=9, color='#666B71',
                ha='right', va='bottom')
    axes[0].set_ylabel(r'Pre-cap norm ratio $r/b$')
    handles = [Line2D([], [], color=color, ls=style, marker=marker, ms=4.5,
                     mec='white', mew=.35, lw=1.4, label=fr'$\kappa={kappa:g}$')
               for kappa, (color, style, marker) in STYLES.items()]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.53, .11),
               ncol=5, frameon=False, fontsize=10.5, handlelength=3,
               columnspacing=1.7)
    fig.text(.53, .038, r'$\lambda=1$, $b=1$; 712 recorded steps per trajectory; one seed.'
             '\nUnsmoothed traces; first zero-learning-rate boundary included.',
             ha='center', fontsize=8.5)
    return fig


def main():
    data = load_data()
    fig = make_figure(data)
    output = HERE / 'figures/02-t2-ph-p2-pressure-budget-by-kappa.pdf'
    fig.savefig(output, metadata={'Title': 'T2 Ph/P2 pressure budget trajectories by kappa',
                                 'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    provenance = dict(
        status='generated; visual QA recorded separately',
        sources=[identity(SOURCE), identity(REFERENCE), identity(Path(__file__))],
        output=identity(output), boundary_records=10 * STEPS,
        definition=data['definitions']['pre_cap_ratio'],
        plotting='Two panels with identical logarithmic axes; five unsmoothed traces per panel. '
                 'Same kappa color, line style and marker in both panels; no median overlay.',
        styles=[dict(kappa=k, color=c, line_style=s, marker=m)
                for k, (c, s, m) in STYLES.items()],
        limits=data['limits'])
    (HERE / 'data/pressure-budget-provenance.json').write_text(
        json.dumps(provenance, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('Generated two panels with 5 individually labeled, 712-step traces each.')


if __name__ == '__main__':
    main()
