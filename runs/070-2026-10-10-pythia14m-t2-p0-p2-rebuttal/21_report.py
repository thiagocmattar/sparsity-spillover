"""Run-local quality/sparsity/latency tables and PDF with source-linked observation."""
import importlib.util
import json
from pathlib import Path
import sys
from run_config import RUN_DIR as RUN, load_config, condition_specs, write_json

def read(path):return json.loads(path.read_text())

def main():
    spec=importlib.util.spec_from_file_location('run070_verify',RUN/'03_verify.py')
    verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)
    config=load_config();rows=[];sources=[]
    for path in sorted((RUN/'artifacts/attempts').iterdir()):
        if not path.is_dir():continue
        verifier.verify_attempt(path,config)
        m=read(path/'metrics.json');a=read(path/'diagnostics/activation_statistics.json');l=read(path/'diagnostics/logical_products.json')
        pooled={r['name']:r for r in a['pooled_by_site']}
        site={s:dict(exact_zeros=pooled[s]['exact_zero_count'],elements=pooled[s]['total'],
                    exact_zero_fraction=pooled[s]['exact_zero_count']/pooled[s]['total'],rms=pooled[s]['rms']) for s in ('h','z')}
        measured=l['measured']
        if measured['block_zero_product_count']!=sum(r['zero_product_count'] for r in measured['per_operation'].values()):raise ValueError('Counts do not pool')
        if abs(measured['R_model']-measured['block_zero_product_count']/measured['model_product_count'])>1e-12:raise ValueError('Ratio differs from counts')
        rows.append(dict(condition=m['condition'],canonical_fp16_loss=m['validation']['final']['loss'],
            logical_products=measured,architecture_maximum=l['architecture_maximum'],sites=site))
        from sparsity_research.artifacts import build_transfer_inventory
        sources.append(dict(attempt=path.relative_to(RUN).as_posix(),inventory=build_transfer_inventory(path)))
    if {r['condition']['id'] for r in rows}!={r['id'] for r in condition_specs(config)} or len(rows)!=10:raise ValueError('Complete ten-condition cohort required')
    sys.path.insert(0,str(RUN/'inference'))
    spec=importlib.util.spec_from_file_location('run070_latency',RUN/'inference/20_analyze.py')
    latency=importlib.util.module_from_spec(spec);spec.loader.exec_module(latency)
    timing=latency.collect()
    write_json(RUN/'results/results.json',dict(status='verified',training=rows,latency=timing,training_sources=sources,
        limits='One training seed; BF16 resident-input full sequence; no decoding/KV-cache or scaling inference; logical products are opportunities.'))
    text='# T2/P0 versus T2/P2, 14M\n\nAll 500 validation documents; 338 complete blocks, 692,224 inputs; excluded tail 1,444. Training seed 1234. Latency is RTX5090 BF16, B1/T2048, all logits, resident-input full forward.\n\n'
    text+='| κ | Recipe | Canonical FP16 loss | BF16 eager loss | R_model (%) | Native graph (ms) | K050 (ms) | Native/K050 paired ratio | h/z no-skip/K050 ratio |\n|---:|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for t in timing['rows']:
        for p in ('p0','p2','ph'):
            trained=next((r for r in rows if r['condition']['pressure_recipe']==p and r['condition']['gate_threshold']==t['kappa']),None)
            logical=f"{100*trained['logical_products']['R_model']:.4f}" if trained else 'reference'
            text+=f"| {t['kappa']:g} | {p.upper()} | {t['canonical_fp16_losses'][p]:.6f} | {t['bf16_losses'][p]['native']:.6f} | {logical} | {t['median_host_ms'][p+'_native']:.6f} | {t['median_host_ms'][p+'_candidate']:.6f} | {t['paired_ratios'][p+'_native_over_sparse']:.6f} | {t['paired_ratios'][p+'_no_skip_over_sparse']:.6f} |\n"
    text+='\nRaw eager/graph/CUDA timings, all three process values, matched Base execution and numerical bounds remain in results.json and inference artifacts. K050 no-skip is a diagnostic control; practical comparisons include native and the retained Base/Ph references. No finding or manuscript claim is promoted automatically.\n'
    (RUN/'results/REPORT.md').write_text(text,encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for p,color in (('p0','#277da1'),('p2','#d95d39')):
        ordered=sorted((r for r in rows if r['condition']['pressure_recipe']==p),key=lambda r:r['condition']['gate_threshold'])
        axes[0].plot([r['canonical_fp16_loss'] for r in ordered],[100*r['logical_products']['R_model'] for r in ordered],'o-',color=color,label=p.upper())
    for p,color in (('p0','#277da1'),('p2','#d95d39'),('ph','#6a994e')):
        axes[1].plot([r['bf16_losses'][p]['native'] for r in timing['rows']],[r['median_host_ms'][p+'_candidate'] for r in timing['rows']],'o-',color=color,label=p.upper()+' K050')
        axes[1].plot([r['bf16_losses'][p]['native'] for r in timing['rows']],[r['median_host_ms'][p+'_native'] for r in timing['rows']],'x--',color=color,alpha=.65,label=p.upper()+' native graph')
    base=timing['rows'][0]
    best=min(base['median_host_ms']['base_'+m] for m in ('eager','native','candidate','no_skip'))
    axes[1].scatter([base['bf16_losses']['base']['native']],[best],color='black',marker='*',s=100,label='Base best measured qualified mode')
    axes[0].set(xlabel='Canonical FP16 validation loss',ylabel='Logical-product opportunity R_model (%)')
    axes[1].set(xlabel='BF16 native eager validation loss',ylabel='Median synchronized-host latency (ms)')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=7)
    (RUN/'figures').mkdir(exist_ok=True);fig.savefig(RUN/'figures/01-quality-sparsity-latency.pdf');plt.close(fig)
    obs=RUN/'observations';obs.mkdir(exist_ok=True)
    observation='# O001: T2/P0 versus T2/P2 across κ\n\nQuestion: how does h/z OL1 change quality, logical opportunity and measured full-forward latency with T2 gates fixed?\n\nMethod and coverage: ten fresh random-init 14M conditions, seed1234, matched data order and 712-update budget; full500-document validation. Timing uses one physical RTX5090, BF16 B1/T2048, all50304 logits, resident inputs;64 inputs ×7 passes ×3 processes per threshold, with per-checkpoint eager anchors and full numerical qualification.\n\nCaption/legend: left shows canonical FP16 loss versus count-pooled R_model; right shows BF16 eager loss versus K050/native-graph latency for P0, P2 and retained Ph. Black star is the best measured qualified Base mode. Lines connect increasing κ, not a causal interpolation.\n\nResult: exact measurements and signed within-κ differences are retained in [REPORT](../results/REPORT.md) and [results.json](../results/results.json). Interpret both quality and runtime; no automatic success classification.\n\nCaveats: one seed, historical Ph/Base references, one GPU and full-sequence inference. Logical opportunity and diagnostic no-skip gains are separate from practical latency. Canonical FP16 and BF16 qualification losses retain separate identities.\n\nSource script: [21_report.py](../21_report.py); paired timing reducer [20_analyze.py](../inference/20_analyze.py). Figure: [PDF](../figures/01-quality-sparsity-latency.pdf).\n'
    (obs/'001-quality-sparsity-latency.md').write_text(observation,encoding='utf-8')
    (obs/'INDEX.md').write_text('# Observations\n\n- [O001: quality, sparsity and latency](001-quality-sparsity-latency.md).\n',encoding='utf-8')
    print('Complete training/latency report and PDF generated; visual QA still required',flush=True)

if __name__=='__main__':main()
