"""Infrastructure retry: stream unchanged benchmark bundles to the same Pod."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import time
from run_config import RUN_DIR as RUN, write_json

spec = importlib.util.spec_from_file_location('run075_original_latency_transport', RUN/'17_latency_transport.py')
transport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport)


def send(client, relative):
    local = RUN/'inference'/relative
    receipt = json.loads(local.with_suffix('.receipt.json').read_text())
    if local.stat().st_size != receipt['bytes']:
        raise ValueError('Closed bundle byte count differs')
    with local.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != receipt['sha256']:
            raise ValueError('Closed bundle hash differs')
    target = '/tmp/run075-stream-'+local.name
    channel = client.get_transport().open_session(window_size=64*1024**2, max_packet_size=1024**2)
    channel.settimeout(60)
    channel.exec_command('cat > '+shlex.quote(target))
    started = reported = time.monotonic()
    sent = 0
    try:
        with local.open('rb') as handle:
            while chunk := handle.read(1024**2):
                channel.sendall(chunk)
                sent += len(chunk)
                if time.monotonic()-reported >= 30:
                    print(json.dumps(dict(event='ssh_stream_upload',bundle=local.name,bytes=sent,total=receipt['bytes'],MiB_per_second=sent/1024**2/(time.monotonic()-started))),flush=True)
                    reported = time.monotonic()
        channel.shutdown_write()
        if channel.recv_exit_status() != 0:
            raise RuntimeError('SSH stream failed')
    finally:
        channel.close()
    if transport.remote.execute(client, 'sha256sum '+shlex.quote(target)).split()[0] != receipt['sha256']:
        raise ValueError('Streamed archive hash differs')
    transport.remote.execute(client, f'mkdir -p {transport.TARGET} && tar -xf '+shlex.quote(target)+f' -C {transport.TARGET}', timeout=180)
    result=dict(status='hash_verified',bundle=relative,bytes=sent,sha256=receipt['sha256'],remote_staging=target,seconds=time.monotonic()-started,method='SSH stdin to container tmp, then unchanged archive extraction to persistent workspace')
    write_json(RUN/'prelaunch/transport-002'/f'{local.stem}.json',result)
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('prepare','push-job'))
    parser.add_argument('--tag',required=True)
    parser.add_argument('--token',choices=('10','20'))
    args=parser.parse_args()
    if not args.tag.replace('-','').isalnum():parser.error('Simple unique tag required')
    if args.action=='push-job' and not args.token:parser.error('--token required')
    client,lease=transport.remote.connect('latency')
    try:
        if time.time()+900 >= lease['deadline_epoch']:
            raise RuntimeError('Insufficient lease for transfer, benchmark and retrieval')
        if args.action=='prepare':
            transport.send=send
            transport.prepare(client,lease,args.tag)
        else:
            send(client,f'bundles/{args.tag}.tar')
            job=f'provenance/jobs/lambda-{args.token}.json'
            # Identity verification uses only the stdlib; stage readiness before setup completes.
            transport.remote.execute(client, f'python3 {transport.TARGET}/01_prepare.py verify --job {job}', timeout=120)
            transport.remote.execute(client, f'touch {transport.TARGET}/runtime/job-ready-{args.token}')
    finally:
        client.close()
