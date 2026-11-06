"""Count-pooled support and counterfactual packed work, without policy tuning."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runio import read, write, record


def counts(stats, n, gm):
    k = len(stats['row_nnz_hist'])-1
    rows = sum(stats['row_nnz_hist'])
    histogram = stats[f'union{gm}_hist']
    groups = sum(histogram)
    assert rows* k == stats['total'] and groups*gm == rows
    assert sum(i*c for i,c in enumerate(stats['row_nnz_hist'])) == stats['total']-stats['exact_zero']
    iterations = sum(((i+31)//32)*c for i,c in enumerate(histogram))
    assert iterations*32 == stats[f'compact_padded_K_M{gm}_K32']
    return {'elements':stats['total'], 'exact_zeros':stats['exact_zero'],
            'rows':rows, 'all_zero_rows':stats['row_nnz_hist'][0],
            'union_features':sum(i*c for i,c in enumerate(histogram)),
            'union_capacity':groups*k,
            'nonempty_16feature_chunks':groups*(k//16)-stats[f'empty_M{gm}_K16'],
            'total_16feature_chunks':groups*(k//16),
            'packed_product_positions':iterations*32*16*n,
            'same_tiling_dense_product_positions':groups*(k//32)*32*16*n,
            'ideal_dense_products':rows*k*n,
            'packed_row_padding_positions':iterations*32*(16-gm)*n}


def ratios(c):
    return {**c,
            'exact_zero_fraction':c['exact_zeros']/c['elements'],
            'all_zero_row_fraction':c['all_zero_rows']/c['rows'],
            'union_retained_fraction':c['union_features']/c['union_capacity'],
            'nonempty_16feature_chunk_fraction':c['nonempty_16feature_chunks']/c['total_16feature_chunks'],
            'packed_work_bypass_vs_same_tiling':1-c['packed_product_positions']/c['same_tiling_dense_product_positions'],
            'packed_work_over_ideal_dense':c['packed_product_positions']/c['ideal_dense_products']}


def summarize(stats, size):
    n = {'31m':256, '70m':512}[size]
    output = {}
    for gm in (4,8,16):
        sites = {key:counts(value,n,gm) for key,value in stats.items()}
        pooled = {}
        for site in ('h','z','hz'):
            selected = [v for key,v in sites.items() if site=='hz' or key.startswith(site+'.')]
            pooled[site] = ratios({key:sum(v[key] for v in selected) for key in selected[0]})
        output[str(gm)] = {'sites':{k:ratios(v) for k,v in sites.items()}, 'pooled':pooled}
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'results/structure-evidence.json')
    args = parser.parse_args()
    output, sources = {}, []
    for size in ('31m','70m'):
        screen, = args.artifacts.glob('screen-'+size+'-*')
        for path in sorted(screen.glob('structure-*.json')):
            cid = path.stem.removeprefix('structure-')
            output[cid] = {split:summarize(stats,size) for split,stats in read(path).items()}
            sources.append(record(path,args.artifacts))
        for folder in sorted(args.artifacts.glob('final-'+size+'-*-r1-*')):
            result = read(folder/'result.json')
            cid = result['checkpoint']['id']
            path = folder/'diagnostics.json'
            output.setdefault(cid,{})['validation'] = summarize(read(path)['activations'],size)
            sources.append(record(path,args.artifacts))
    write(args.output,{'conditions':output,'sources':sources,'script':record(Path(__file__)),
          'scope':'Actual observed support: training operands come from the previous implementation used during selection; validation operands come from the new frozen policy. Counterfactual packed-union work for GM4/8/16, BK32, padded M16. N is divisible by both tested output tiles. Counts pooled before ratios. These are not runtime buffer checks for rejected candidates, not hardware MMA counters and not model-wide work. Nonempty 16-feature chunk fraction excludes the additional BK32 rounding of block-list consumers. No timing or policy selected from validation.'})
    print(args.output)


if __name__=='__main__':
    main()
