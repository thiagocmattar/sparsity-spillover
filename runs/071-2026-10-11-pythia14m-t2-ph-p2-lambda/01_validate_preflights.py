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
    deadline=float(os.environ['RUN071_DEADLINE_EPOCH'])
    for worker in workers:
        path = RUN_DIR/'prelaunch'/f'remote-preflight-{worker}.json'
        row = json.loads(path.read_text())
        if row['status'] != 'passed' or row['run_code'] != run_code_identity():
            raise RuntimeError(f'Preflight failed or source changed: {worker}')
        if row['median_boundary_seconds'] > config['runpod']['preflight_max_boundary_seconds']:
            raise RuntimeError(f'Placement exceeds the declared slowness warning: {worker}')
        if any(r['optimizer_step_skipped'] for r in row['boundary_health']):
            raise RuntimeError(f'Skipped preflight update: {worker}')
        projected=row['median_boundary_seconds']*config['training']['max_steps']+2*row['validation_seconds']+sum(row['diagnostic_seconds'].values())+60
        if time.time()+projected+config['runpod']['retrieval_reserve_seconds']>=deadline:
            raise RuntimeError(f'Production ETC exceeds lease with twenty-minute retrieval reserve: {worker}')
    print(f'{len(workers)} production preflights passed', flush=True)
