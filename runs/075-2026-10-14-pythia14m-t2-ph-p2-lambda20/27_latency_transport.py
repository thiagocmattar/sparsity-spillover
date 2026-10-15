"""Use the unchanged transport with the approved lambda10/20 CLI arguments."""
import argparse
import importlib.util
from run_config import RUN_DIR as RUN

spec = importlib.util.spec_from_file_location('run075_frozen_latency_transport', RUN/'17_latency_transport.py')
transport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'push-job'))
    parser.add_argument('--tag', required=True)
    parser.add_argument('--token', choices=('10', '20'))
    args = parser.parse_args()
    if not args.tag.replace('-', '').isalnum():
        parser.error('Simple unique tag required')
    if args.action == 'push-job' and not args.token:
        parser.error('--token required')
    client, lease = transport.remote.connect('latency')
    try:
        if args.action == 'prepare':
            transport.prepare(client, lease, args.tag)
        else:
            transport.send(client, f'bundles/{args.tag}.tar')
            job = f'provenance/jobs/lambda-{args.token}.json'
            transport.remote.execute(client, f'/tmp/run075-latency-venv/bin/python {transport.TARGET}/01_prepare.py verify --job {job}', timeout=120)
            transport.remote.execute(client, f'touch {transport.TARGET}/runtime/job-ready-{args.token}')
    finally:
        client.close()


if __name__ == '__main__':
    main()
