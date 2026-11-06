"""Identify the complete 31M h/z stage, including the old inspection prepass."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runio import read, write, record


def reduce_profile(profiles):
    output={}
    for mode in ('previous_graph','new_graph'):
        profile=profiles[mode]
        kernels=profile['kernels']
        replays=profile['replays']
        assert replays==4
        rules={'head':lambda name:name.startswith('_ZN7cutlass6Kernel'),
               'attention':lambda name:name.startswith('void run035_flash::kernel<')}
        if mode=='previous_graph':
            rules.update(inspection=lambda name:name.startswith('void parallel_rows<'),
                         projection_combine=lambda name:name.startswith('void joint<'))
        else:
            rules.update(projection=lambda name:name=='dense_gate',combine=lambda name:name=='combine')
        components={name:{k:v for k,v in kernels.items() if predicate(k)} for name,predicate in rules.items()}
        expected={'head':4,'attention':24,'inspection':24,'projection_combine':24,'projection':48,'combine':24}
        assert all(sum(v['count'] for v in entries.values())==expected[name] for name,entries in components.items())
        assert all(len(entries)==1 for entries in components.values())
        total=sum(v['total_us'] for v in kernels.values())/replays
        times={name:sum(v['total_us'] for v in entries.values())/replays for name,entries in components.items()}
        hz=sum(times[k] for k in ('inspection','projection_combine','projection','combine') if k in times)
        output[mode]={'gpu_active_us':total,'component_us':times,'hz_stage_us':hz,
                      'hz_fraction_of_gpu_active':hz/total,'head_fraction_of_gpu_active':times['head']/total,
                      'kernel_names':{k:list(v) for k,v in components.items()}}
    return output


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--artifacts',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'results/profile-evidence31.json')
    args=parser.parse_args()
    conditions,sources={},[]
    for folder in sorted(args.artifacts.glob('final-31m-*-r1-*')):
        result=read(folder/'result.json')
        assert result['status']=='complete' and result['validation_blocks']==338
        path=folder/'profiles.json'
        conditions[result['checkpoint']['id']]=reduce_profile(read(path))
        sources.append(record(path,args.artifacts))
    assert len(conditions)==6
    write(args.output,{'conditions':conditions,'sources':sources,'script':record(Path(__file__)),
          'scope':'Four instrumented CUDA Graph replays per implementation, replica1, all six31M checkpoints. GPU-active kernel durations only. Previous h/z includes parallel_rows inspection AND joint projection/combination; new h/z includes twelve dense_gate projections AND six combine kernels per forward. Source identities/names and launch counts checked. No rescaling into host latency and no hardware MMA counters.',
          'source_mapping':'Run054 latency/port.py and kernel/joint/joint.py install parallel_rows+joint, run035_flash attention and the CUTLASS128x128x32 full-vocabulary head. Run077 replaces only the joint callable with dense_gate h/z projections and combine; all31M policies chose dense_dot.'})
    print(args.output)


if __name__=='__main__':
    main()
