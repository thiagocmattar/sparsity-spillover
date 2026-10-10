"""Five fixed threshold jobs on one GPU, arriving after verified training retrieval."""
import argparse
import subprocess
import sys
import time
from io_utils import RUN, read, write

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--deadline-epoch',type=float,required=True)
    args=parser.parse_args();cfg=read(RUN/'config.json');done=[]
    started=time.monotonic();pending=set(cfg['threshold_tokens'])
    while pending:
        ready=[k for k in cfg['threshold_tokens'] if k in pending and (RUN/'runtime'/f'job-ready-{k}').exists()]
        if not ready:
            if time.time()+cfg['retrieval_reserve_seconds']>=args.deadline_epoch:
                raise RuntimeError('Deadline reached waiting for remaining training jobs')
            write(RUN/'runtime/queue-status.json',dict(stage='waiting_for_training',completed=done,pending=sorted(pending),elapsed_seconds=time.monotonic()-started))
            time.sleep(min(60,max(1,args.deadline_epoch-time.time()-cfg['retrieval_reserve_seconds'])))
            continue
        for k in ready:
            job=f'provenance/jobs/kappa-{k}.json'
            subprocess.run([sys.executable,str(RUN/'01_prepare.py'),'verify','--job',job],check=True)
            if time.time()+cfg['leaf_timeout_seconds']+cfg['retrieval_reserve_seconds']>=args.deadline_epoch:
                raise RuntimeError('Insufficient reserve for numerical smoke')
            with (RUN/'runtime'/f'smoke-{k}-001.log').open('x') as log:
                subprocess.run([sys.executable,'-u',str(RUN/'02b_benchmark_hz.py'),
                    '--job',job,'--replicate','1','--attempt',f'smoke-{k}-001','--smoke'],
                    check=True,timeout=cfg['leaf_timeout_seconds'],stdout=log,stderr=subprocess.STDOUT)
            for replicate in range(1,cfg['process_replicates']+1):
                if time.time()+cfg['leaf_timeout_seconds']+cfg['retrieval_reserve_seconds']>=args.deadline_epoch:
                    raise RuntimeError('Insufficient reserve for a complete leaf and retrieval')
                attempt=f'kappa-{k}-r{replicate}-001'
                write(RUN/'runtime/queue-status.json',dict(stage='benchmark',attempt=attempt,completed=done,pending=sorted(pending)))
                with (RUN/'runtime'/f'{attempt}.log').open('x') as log:
                    subprocess.run([sys.executable,'-u',str(RUN/'02b_benchmark_hz.py'),
                        '--job',job,'--replicate',str(replicate),'--attempt',attempt],
                        check=True,timeout=cfg['leaf_timeout_seconds'],stdout=log,stderr=subprocess.STDOUT)
                result=read(RUN/'artifacts/attempts'/attempt/'result.json')
                if result['status']!='complete' or not result.get('qualified'):raise RuntimeError('Unqualified leaf')
                done.append(attempt)
            pending.remove(k)
    write(RUN/'runtime/queue-status.json',dict(stage='complete',completed=done,pending=[],elapsed_seconds=time.monotonic()-started))
    print('All fifteen fresh benchmark processes completed and qualified',flush=True)

if __name__=='__main__':main()
