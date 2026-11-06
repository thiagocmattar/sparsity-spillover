"""Resume the unchanged launch archive with eight verified SSH streams."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runio import module, read, write, verify, record
cloud = module('run077_cloud_transfer', ROOT/'07_cloud.py')


def main():
    receipt = read(ROOT/'prelaunch/bundle-receipt.json')
    source = verify(receipt)
    client, lease = cloud.connect()
    start = time.monotonic()
    status, lock = {}, threading.Lock()
    try:
        offset = int(cloud.execute(client, 'stat -c %s /workspace/run077-input.tar'))
        assert 0 < offset < receipt['bytes']
        def digest_range(a, count):
            digest = hashlib.sha256()
            with source.open('rb') as handle:
                handle.seek(a)
                while count:
                    data = handle.read(min(count, 8*1024**2))
                    assert data
                    digest.update(data)
                    count -= len(data)
            return digest.hexdigest()
        prefix = digest_range(0, offset)
        assert cloud.execute(client, 'sha256sum /workspace/run077-input.tar').split()[0] == prefix
        write(ROOT/'prelaunch/ingress-single.json', {'status':'superseded', 'verified_bytes':offset,
              'prefix_sha256':prefix, 'reason':'About 0.30MB/s; resume unchanged bytes over eight connections'})

        def transfer(i):
            a = offset+(receipt['bytes']-offset)*i//8
            b = offset+(receipt['bytes']-offset)*(i+1)//8
            path = f'/workspace/run077-tail-{i}.part'
            for attempt in range(1, 6):
                # Discovery writes one shared receipt; serialize only connection setup.
                with lock:
                    connection, _ = cloud.connect()
                try:
                    sent = int(cloud.execute(connection, f'if test -f {path}; then stat -c %s {path}; else echo 0; fi'))
                    assert 0 <= sent <= b-a
                    if sent:
                        assert cloud.execute(connection, 'sha256sum '+path).split()[0] == digest_range(a, sent)
                    with lock:
                        status[i] = {'bytes':sent, 'total':b-a, 'attempt':attempt}
                    initial = sent
                    clock = time.monotonic()
                    stdin, stdout, stderr = connection.exec_command('cat >> '+path, timeout=60)
                    with source.open('rb') as handle:
                        handle.seek(a+sent)
                        while sent < b-a:
                            if time.time() >= lease['deadline_epoch']-1800:
                                raise RuntimeError('Transfer reached budget cutoff')
                            data = handle.read(min(1024**2, b-a-sent))
                            stdin.channel.sendall(data)
                            sent += len(data)
                            with lock:
                                status[i]['bytes'] = sent
                            elapsed = time.monotonic()-clock
                            if elapsed > 60 and (sent-initial)/elapsed < 100_000:
                                raise TimeoutError('Slow connection; reconnect with verified prefix')
                    stdin.channel.shutdown_write()
                    stdout.read()
                    if stdout.channel.recv_exit_status():
                        raise RuntimeError(stderr.read().decode(errors='replace'))
                    digest = digest_range(a, b-a)
                    assert cloud.execute(connection, 'sha256sum '+path).split()[0] == digest
                    with lock:
                        status[i]['verified'] = True
                    return {'stream':i, 'offset':a, 'bytes':sent, 'sha256':digest}
                except (TimeoutError, OSError) as exc:
                    with lock:
                        status[i] = {**status.get(i, {}), 'retry':str(exc)}
                    if attempt == 5:
                        raise
                finally:
                    connection.close()

        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = [pool.submit(transfer, i) for i in range(8)]
            while not all(j.done() for j in jobs):
                time.sleep(30)
                with lock:
                    snapshot = json.loads(json.dumps(status))
                total = sum(s.get('bytes', 0) for s in snapshot.values())
                elapsed = time.monotonic()-start
                rate = total/elapsed
                progress = {'stage':'parallel_upload', 'bytes':offset+total, 'total':receipt['bytes'],
                            'bytes_per_second':rate, 'remaining_seconds':(receipt['bytes']-offset-total)/rate if rate else None,
                            'streams':snapshot}
                write(ROOT/'prelaunch/ingress-progress.json', progress)
                print(json.dumps(progress), flush=True)
            parts = [j.result() for j in jobs]
        names = ' '.join(f'/workspace/run077-tail-{i}.part' for i in range(8))
        cloud.execute(client, 'cat /workspace/run077-input.tar '+names+' > /workspace/run077-input-full.tar', 300)
        assert cloud.execute(client, 'sha256sum /workspace/run077-input-full.tar', 300).split()[0] == receipt['sha256']
        cloud.execute(client, f'test ! -e {cloud.REMOTE} && mkdir {cloud.REMOTE} && tar -xf /workspace/run077-input-full.tar -C {cloud.REMOTE}', 300)
        check = f"""import pathlib,json,hashlib
root=pathlib.Path('{cloud.REMOTE}')
rows=json.loads((root/'prelaunch/bundle-inventory.json').read_text())['files']
for row in rows:
 p=root/row['path']
 assert p.stat().st_size==row['bytes'] and hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==row['sha256'],row['path']
print(len(rows),'members verified')
"""
        print(cloud.execute(client, 'python3 -c '+shlex.quote(check), 300), flush=True)
        with client.open_sftp() as sftp:
            with sftp.open(cloud.REMOTE+'/prelaunch/deployment.json', 'w') as handle:
                handle.write(json.dumps({'lease':lease, 'bundle':receipt, 'ingress':'eight streams; original archive verified'}))
        wrapper = f"export RUN077_DEADLINE={lease['deadline_epoch']}; bash {cloud.REMOTE}/06_setup.sh; code=$?; printf '%s\\n' \"$code\" > {cloud.CONTROL}/pipeline.exit"
        cloud.execute(client, 'nohup setsid bash -c '+shlex.quote(wrapper)+f' > {cloud.CONTROL}/pipeline.log 2>&1 < /dev/null & echo $! > {cloud.CONTROL}/pipeline.pid')
        write(ROOT/'prelaunch/ingress-parallel.json', {'status':'verified', 'offset':offset, 'parts':parts,
              'archive_sha256':receipt['sha256'], 'seconds':time.monotonic()-start, 'script':record(Path(__file__)), 'detached':True})
        print('Verified archive and every member; detached pipeline started', flush=True)
    finally:
        client.close()


if __name__ == '__main__':
    main()
