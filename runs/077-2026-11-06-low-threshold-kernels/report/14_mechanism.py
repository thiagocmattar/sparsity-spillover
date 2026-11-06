"""Reduce the fixed-winner diagnostic; conversion and consumer remain separate."""
import argparse
import csv
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runio import read, write, record


def family_screen(summary,selection,specs):
    """Descriptive development minima within each already tested family."""
    rows=[]
    for site,policy in selection['policies'].items():
        cells={split:[v for k,v in summary.items() if k.endswith(':'+split+':'+site)]
               for split in ('development','confirmation')}
        assert all(len(v)==3 for v in cells.values())
        dense=policy['dense']
        def valid(name,split):
            return all(name in c and c[name]['qualified'] and c[name]['host_ms']>0 for c in cells[split])
        def worst(name,split):
            return max(c[name]['host_ms']/c[dense]['host_ms'] for c in cells[split])
        for family in ('c','packed','blocks'):
            names=[s['id'] for s in specs if s['family']==family and valid(s['id'],'development')]
            winner=min(names,key=lambda n:worst(n,'development')) if names else None
            confirmed=winner is not None and valid(winner,'confirmation')
            rows.append({'size':selection['size'],'site':site,'family':family,'dense':dense,
                         'development_minimax_candidate':winner,
                         'development_worst_latency_ratio':worst(winner,'development') if winner else None,
                         'confirmation_qualified':confirmed,
                         'confirmation_worst_latency_ratio':worst(winner,'confirmation') if confirmed else None,
                         'actual_selected_candidate':policy['selected']})
    return rows


def profile_parts(folder):
    profiles=read(folder/'profiles.json')
    compiler=read(folder/'compiler.json')
    out={}
    for mode,value in profiles.items():
        kernels=value['kernels']
        complete=bool(kernels) and all(v['count']==value['replays'] for v in kernels.values())
        result={'complete':complete,'recorded_kernel_counts':{k:v['count'] for k,v in kernels.items()},
                'expected_replays':value['replays'],
                'instrumented_total_us':sum(v['total_us'] for v in kernels.values())/value['replays'] if complete else None}
        if mode in ('sparse','no_skip'):
            names=[k['name'] for k in compiler[mode]]
            assert len(names)==2 and set(kernels)==set(names)
            for role,name in zip(('conversion','consumer'),names):
                result[role+'_us']=kernels[name]['total_us']/value['replays'] if complete else None
        out[mode]=result
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--artifacts',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    args=parser.parse_args()
    rows,sources,families=[],[],[]
    for size in ('31m','70m'):
        screen,=args.artifacts.glob('screen-'+size+'-*')
        families+=family_screen(read(screen/'summary.json'),read(screen/'selection.json'),read(screen/'source.json')['specs'])
        sources.extend(record(screen/name,args.artifacts) for name in ('summary.json','selection.json','source.json'))
        folder,=args.artifacts.glob('posthoc-'+size+'-*')
        result=read(folder/'result.json')
        assert result['status']=='complete' and not result['local_smoke'] and result['blocks']==96
        summary,work,provenance=[read(folder/name) for name in ('summary.json','work.json','provenance.json')]
        assert len(summary)==216 and len(work)==216
        selection=read(args.artifacts/provenance['selection']['path'].removeprefix('artifacts/'))
        for key in sorted(k for k in summary if k.endswith(':sparse')):
            cid,split,site,_=key.split(':')
            modes={name:summary[f'{cid}:{split}:{site}:{name}'] for name in ('sparse','no_skip','dense')}
            assert all(v['observations']==48 for v in modes.values())
            qualified=all(v['qualified'] for v in modes.values())
            count=work[key]
            ns=work[f'{cid}:{split}:{site}:no_skip']
            assert ns['padded_tensorcore_product_positions']==count['same_tiling_dense_product_positions']
            profile=profile_parts(folder/'profiles'/cid/site)
            rows.append({'size':size,'condition':cid,'split':split,'site':site,
                'candidate':selection['policies'][site]['development_winner'],
                'promoted':selection['policies'][site]['promoted'],
                'dense':selection['policies'][site]['dense'],'qualified':qualified,
                'sparse_us':modes['sparse']['host_ms']*1000,
                'no_skip_us':modes['no_skip']['host_ms']*1000,
                'dense_us':modes['dense']['host_ms']*1000,
                'speedup_vs_dense':modes['dense']['host_ms']/modes['sparse']['host_ms'] if qualified else None,
                'speedup_vs_no_skip':modes['no_skip']['host_ms']/modes['sparse']['host_ms'] if qualified else None,
                'padded_product_positions':count['padded_tensorcore_product_positions'],
                'same_tiling_dense_product_positions':count['same_tiling_dense_product_positions'],
                'ideal_dense_products':count['logical_dense_products'],
                'work_bypass_vs_same_tiling':1-count['padded_tensorcore_product_positions']/count['same_tiling_dense_product_positions'],
                'work_over_ideal_dense':count['padded_tensorcore_product_positions']/count['logical_dense_products'],
                'row_padding_product_positions':count['row_padding_product_positions'],
                'profile_complete':all(v['complete'] for v in profile.values()),
                'conversion_us_first_development_block':profile['sparse']['conversion_us'],
                'consumer_us_first_development_block':profile['sparse']['consumer_us'],
                'no_skip_consumer_us_first_development_block':profile['no_skip']['consumer_us'],
                'dense_profile_us_first_development_block':profile['dense']['instrumented_total_us']})
        for path in (folder/'result.json',folder/'summary.json',folder/'work.json',folder/'provenance.json',
                     *sorted(folder.glob('profiles/*/*/profiles.json')),*sorted(folder.glob('profiles/*/*/compiler.json'))):
            sources.append(record(path,args.artifacts))
    assert len(rows)==144
    write(args.output/'mechanism.json',{'rows':rows,'screen_family_summaries':families,'sources':sources,'script':record(Path(__file__)),
        'family_summary_scope':'Descriptive development minimax candidate within each of the three already tested sparse families, relative to the frozen dense comparator. Confirmation only reports that candidate. This does not change the actual policy or add a new execution/selection stage.',
        'coverage':'Both sizes, three low thresholds, 12 sites, two training splits of 16 blocks; 3 paired timing passes per block. Operands come from the previous implementation used during selection. Conversion buffers checked on every input. Profiles use four replays of the first development block only and are repeated in split rows for reference.',
        'scope':'Frozen development winners, including rejected candidates. No additional selection. Work ratios count padded product positions, not sampled hardware MMA counters. Same-tiling no-skip includes conversion and changes operand access; it is not a pure isolated MMA change. CUPTI timings are separate instrumented measurements, never subtracted from or rescaled to host times. A profile with any kernel launch count differing from the requested four replays is incomplete: its timing breakdown is null, not normalized from missing events. The raw profiles retain all recorded counts.'})
    with (args.output/'mechanism.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print(args.output/'mechanism.json')


if __name__=='__main__':
    main()
