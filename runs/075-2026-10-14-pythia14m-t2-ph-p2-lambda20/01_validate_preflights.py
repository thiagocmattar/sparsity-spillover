"""Validate this Pod's production preflights before fresh training."""
import argparse
import json
import os
import time
from run_config import RUN_DIR, load_config, run_code_identity

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', choices=('training-a',), required=True)
    args = parser.parse_args()
    config=load_config();workers = config['runpod']['pod_workers'][args.role]
    deadline=float(os.environ['RUN075_DEADLINE_EPOCH'])
    projections = {}
    for worker in workers:
        path = RUN_DIR/'prelaunch'/f'remote-preflight-{worker}.json'
        row = json.loads(path.read_text())
        if row['status'] != 'passed' or row['run_code'] != run_code_identity():
            raise RuntimeError(f'Preflight failed or source changed: {worker}')
        if row['median_boundary_seconds'] > config['runpod']['preflight_max_boundary_seconds']:
            raise RuntimeError(f'Placement exceeds the declared slowness warning: {worker}')
        if any(r['optimizer_step_skipped'] for r in row['boundary_health']):
            raise RuntimeError(f'Skipped preflight update: {worker}')
        projections[worker]=row['median_boundary_seconds']*config['training']['max_steps']+2*row['validation_seconds']+sum(row['diagnostic_seconds'].values())+sum(row['checkpoint_seconds'] for _ in config['checkpoints']['model_steps'])+60
    width = config['runpod']['gpu_count']
    projected = sum(max(projections[w] for w in workers[i:i+width]) for i in range(0,len(workers),width))
    if time.time()+projected+config['runpod']['retrieval_reserve_seconds']>=deadline:
        raise RuntimeError('Complete production ETC exceeds lease including retrieval reserve')
    print(f'{len(workers)} production preflights passed', flush=True)
