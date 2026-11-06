"""Single-panel complete-cohort quality/latency figure; PDF output only."""
import argparse
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runio import read, write, record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=ROOT/'results/complete-results.json')
    args = parser.parse_args()
    data = read(args.results)
    rows = data['rows']
    if len(rows) != 84 or len({(r['size'], r['kappa'], r['mode']) for r in rows}) != 84:
        raise ValueError('Complete two-size, six-checkpoint, seven-mode cohort required')
    modes = {
        'native':('Native PyTorch','#666666'),
        'previous':('Previous kernel','#E69F00'),
        'dense':('Efficient dense','#0072B2'),
        'new':('Selected policy','#D55E00'),
        'no_skip':('No-skip diagnostic','#CC79A7'),
        'h_dense':('h-dense ablation','#009E73'),
        'z_dense':('z-dense ablation','#56B4E9')}
    markers = {None:'*', 0.:'o', .01:'s', .05:'^', .1:'v', .5:'P'}
    styles = {'31m':'-', '70m':'--'}
    plt.rcParams.update({'font.size':10, 'pdf.fonttype':42, 'ps.fonttype':42})
    fig = plt.figure(figsize=(11.8, 7.0))
    ax = fig.add_axes([.085, .24, .66, .64])
    for size, style in styles.items():
        for mode in sorted(modes, key=lambda name:name=='new'):
            _,color=modes[mode]
            group = [r for r in rows if r['size']==size and r['mode']==mode]
            threshold = sorted((r for r in group if r['kappa'] is not None), key=lambda r:r['kappa'])
            ax.plot([r['loss_bf16'] for r in threshold], [r['latency_ms'] for r in threshold],
                    color=color, linestyle=style, linewidth=1.1, alpha=.8, zorder=1)
            for r in group:
                y = r['latency_ms']
                ax.errorbar(r['loss_bf16'], y,
                    yerr=[[max(0,y-r['process_min_ms'])], [max(0,r['process_max_ms']-y)]],
                    color=color, elinewidth=.7, capsize=2, zorder=2)
                ax.plot(r['loss_bf16'], y, marker=markers[r['kappa']], linestyle='none',
                    markersize=9 if r['kappa'] is None else 5.5, markeredgewidth=1.1,
                    markeredgecolor=color, markerfacecolor=color if size=='31m' else 'white', zorder=3)
                if not r['qualified']:
                    ax.plot(r['loss_bf16'], y, marker='x', color='black', markersize=9, zorder=4)
    ax.set_xlabel('MiniPile validation loss (BF16; lower is better)')
    ax.set_ylabel('Complete-forward host latency (ms; lower is better)')
    ax.set_ylim(0, max(r['process_max_ms'] for r in rows)*1.08)
    ax.grid(alpha=.18)
    ax.spines[['top','right']].set_visible(False)
    fig.suptitle('T2/Ph (λ=b=1) at 31M and 70M: full quality–latency cohort', y=.975, fontsize=15)
    fig.text(.085, .915, 'One RTX 5090 · B1/T2048 · BF16 · complete 50,304-vocabulary logits', fontsize=10)
    mode_handles = [Line2D([],[], color=color, lw=2, label=label) for label,color in modes.values()]
    legend = ax.legend(handles=mode_handles, title='Implementation', loc='upper left',
                       bbox_to_anchor=(1.02,1.0), frameon=False)
    ax.add_artist(legend)
    architecture = [Line2D([],[], color='black', linestyle=style, marker='o',
                           markerfacecolor='black' if size=='31m' else 'white', label=size.upper())
                    for size,style in styles.items()]
    if any(not r['qualified'] for r in rows):
        architecture.append(Line2D([],[], color='black', marker='x', linestyle='none', label='Unqualified'))
    ax.legend(handles=architecture, title='Model / qualification', loc='upper left',
              bbox_to_anchor=(1.02,.50), frameon=False)
    thresholds = [Line2D([],[], color='black', marker=marker, linestyle='none',
                        label='Base' if k is None else f'κ={k:g}', markersize=8 if k is None else 6)
                  for k,marker in markers.items()]
    fig.legend(handles=thresholds, loc='lower left', bbox_to_anchor=(.085,.12),
               ncol=6, frameon=False, handletextpad=.4, columnspacing=1.2)
    fig.text(.085,.07,'All 84 cells retained; overlapping routes share markers, with selected policy on top. Bars span three process geometric means.',fontsize=8.5)
    fig.text(.085,.035,'Full validation: 500 documents / 338 blocks; 1,444-token tail excluded. 1,344 timing pairs per cell. GPU '+data['gpu_uuid'],fontsize=8)
    dest = ROOT/'figures/01-complete-quality-latency.pdf'
    dest.parent.mkdir(exist_ok=True)
    fig.savefig(dest)
    plt.close(fig)
    write(ROOT/'results/figure-provenance.json', {'source':record(args.results), 'script':record(Path(__file__)),
          'figure':record(dest), 'cells':84, 'layout':'single panel, quality X, latency Y',
          'uncertainty':'Range of three process geometric means; not population confidence intervals',
          'caveats':'No-skip and branch ablations are diagnostics. Canonical FP16 manuscript loss is distinct from measured BF16 loss. Unqualified timings are displayed but cannot support usable-speedup claims.'})
    print(dest)


if __name__ == '__main__':
    main()
