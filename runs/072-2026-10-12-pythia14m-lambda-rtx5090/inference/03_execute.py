"""Sequential frozen RTX5090 queue; retain complete numerical failures."""
import argparse
import subprocess
import sys
import time
import traceback
from io_utils import RUN, read, write
from evidence import audit_quality, expected_attempts, timing_modes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--deadline-epoch', type=float, required=True)
    args = parser.parse_args()
    cfg = read(RUN/'config.json')
    started = time.monotonic()
    done = []
    status = dict(stage='starting', completed=done)
    (RUN/'runtime').mkdir(exist_ok=True)
    def publish(**fields):
        status.update(fields, elapsed_seconds=time.monotonic()-started)
        write(RUN/'runtime/queue-status.json', status)
        print(status, flush=True)
    def leaf(token, replicate, smoke=False):
        if time.time()+cfg['leaf_timeout_seconds']+cfg['retrieval_reserve_seconds'] >= args.deadline_epoch:
            raise RuntimeError('Insufficient lease for complete leaf and retrieval')
        attempt = f'smoke-{token}-001' if smoke else f'lambda-{token}-r{replicate}-001'
        command = [sys.executable, '-u', str(RUN/'02b_benchmark_hz.py'),
            '--job', f'provenance/jobs/lambda-{token}.json', '--replicate', str(replicate),
            '--attempt', attempt] + (['--smoke'] if smoke else [])
        publish(stage='smoke' if smoke else 'benchmark', attempt=attempt)
        with (RUN/'runtime'/f'{attempt}.log').open('x', encoding='utf-8') as log:
            process = subprocess.run(command, timeout=cfg['leaf_timeout_seconds'],
                                     stdout=log, stderr=subprocess.STDOUT)
        result = read(RUN/f'artifacts/attempts/{attempt}/result.json')
        audit_quality(result, smoke)
        if process.returncode != (0 if result['qualified'] else 1):
            raise RuntimeError('Unexpected benchmark exit code')
        timing = read(RUN/f'artifacts/attempts/{attempt}/timing.json')
        timing_modes(timing['samples'], result['quality'], 4 if smoke else 64, 2 if smoke else 7)
        if not smoke:
            done.append(attempt)
        publish(last_qualified=result['qualified'], last_loss=result['loss'],
                last_process_seconds=result['elapsed_seconds'])
    try:
        subprocess.run([sys.executable, str(RUN/'01_prepare.py'), 'verify'], check=True)
        for token in cfg['lambda_tokens']:
            leaf(token, 1, True)
            for replicate in range(1,cfg['process_replicates']+1):
                leaf(token, replicate)
        if done != expected_attempts(cfg):
            raise RuntimeError('Incomplete queue')
        publish(stage='complete', attempt=None)
        return 0
    except Exception as exc:
        publish(stage='failed', error=str(exc), traceback=traceback.format_exc())
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
