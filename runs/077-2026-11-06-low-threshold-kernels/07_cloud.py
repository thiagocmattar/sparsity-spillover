"""Scoped SSH upload, status and verified retrieval; no Pod creation/deletion."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import time
import os
import tomllib
import urllib.request
import paramiko
from runio import ROOT, read, write, sha, verify

REMOTE = "/workspace/run077"
CONTROL = "/workspace/run077-control"


def execute(client, command, timeout=60):
    _, stdout, stderr = client.exec_command(command, timeout=timeout)
    out, err = stdout.read().decode(errors="replace"), stderr.read().decode(errors="replace")
    if stdout.channel.recv_exit_status():
        raise RuntimeError(out[-2000:] + err[-2000:])
    return out


def connect():
    lease = read(ROOT / "prelaunch/lease-001.json")
    pod = json.loads(subprocess.check_output(["runpodctl", "pod", "get", lease["id"]], text=True))
    if pod["id"] != lease["id"] or pod["name"] != "run077-low-threshold-001":
        raise ValueError("Pod ownership mismatch")
    discovered = subprocess.run(["runpodctl", "ssh", "info", lease["id"]], capture_output=True, text=True)
    info = json.loads(discovered.stdout or "{}")
    if not info.get("ip") or not info.get("port"):
        # CLI 3.1.0 may report no container while REST v2 exposes a running SSH port.
        config = tomllib.loads((Path.home()/".runpod/config.toml").read_text())
        key = os.environ.get("RUNPOD_API_KEY") or config["apikey"]
        request = urllib.request.Request("https://api.runpod.io/v2/pods/"+lease["id"],
                                         headers={"Authorization": "Bearer "+key})
        with urllib.request.urlopen(request, timeout=30) as response:
            live = json.load(response)
        if live["id"] != lease["id"] or live["name"] != pod["name"]:
            raise ValueError("REST SSH discovery ownership mismatch")
        port = next(p for p in live["runtime"]["ports"] if p["private"] == 22 and p["type"] == "tcp")
        info = {"ip": port["ip"], "port": port["public"]}
        write(ROOT / "prelaunch/ssh-discovery.json", {**info, "pod_id": live["id"],
              "source": "REST v2 fallback; CLI ssh info reported no ready container"})
    client = paramiko.SSHClient()
    known = ROOT / "prelaunch/known_hosts"
    known.touch(exist_ok=True)
    client.load_host_keys(str(known))
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    keys = [str(p) for p in (Path.home()/".ssh/id_ed25519_runpod", Path.home()/".runpod/ssh/runpodctl-ssh-key") if p.exists()]
    client.connect(info["ip"], port=info["port"], username="root", key_filename=keys,
                   look_for_keys=False, allow_agent=False, timeout=20, banner_timeout=20, auth_timeout=20)
    client.get_transport().set_keepalive(20)
    return client, lease


def upload(client, lease):
    receipt = read(ROOT / "prelaunch/bundle-receipt.json")
    source = verify(receipt)
    if time.time() >= lease["deadline_epoch"]-1800:
        raise ValueError("Insufficient lease")
    execute(client, f"test ! -e {REMOTE} && mkdir -p {CONTROL}")
    started, sent, last = time.monotonic(), 0, time.monotonic()
    stdin, stdout, stderr = client.exec_command("cat > /workspace/run077-input.tar", timeout=120)
    with source.open("rb") as handle:
        while data := handle.read(4*1024**2):
            stdin.channel.sendall(data)
            sent += len(data)
            if time.monotonic()-last > 30:
                elapsed = time.monotonic()-started
                print(json.dumps({"stage": "upload", "bytes": sent, "total": receipt["bytes"],
                                  "bytes_per_second": sent/elapsed, "remaining_seconds": (receipt["bytes"]-sent)*elapsed/sent}), flush=True)
                last = time.monotonic()
    stdin.channel.shutdown_write()
    stdout.read()
    if stdout.channel.recv_exit_status():
        raise RuntimeError(stderr.read().decode())
    if execute(client, "sha256sum /workspace/run077-input.tar", 300).split()[0] != receipt["sha256"]:
        raise ValueError("Archive upload hash mismatch")
    execute(client, f"mkdir {REMOTE} && tar -xf /workspace/run077-input.tar -C {REMOTE}", 300)
    code = f"""import pathlib,json,hashlib
root=pathlib.Path('{REMOTE}')
for row in json.loads((root/'prelaunch/bundle-inventory.json').read_text())['files']:
 p=root/row['path']
 assert p.stat().st_size==row['bytes'] and hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==row['sha256'],row['path']
print('All bundle members verified')
"""
    execute(client, "python3 -c " + shlex.quote(code), 300)
    with client.open_sftp() as sftp:
        with sftp.open(REMOTE + "/prelaunch/deployment.json", "w") as handle:
            handle.write(json.dumps({"lease": lease, "bundle": receipt}))
    wrapper = f"export RUN077_DEADLINE={lease['deadline_epoch']}; bash {REMOTE}/06_setup.sh; code=$?; printf '%s\\n' \"$code\" > {CONTROL}/pipeline.exit"
    execute(client, "nohup setsid bash -c " + shlex.quote(wrapper) + f" > {CONTROL}/pipeline.log 2>&1 < /dev/null & echo $! > {CONTROL}/pipeline.pid")
    write(ROOT / "prelaunch/upload-001.json", {"sha256_verified": True, "seconds": time.monotonic()-started,
                                               "bytes": sent, "detached": True})


def status(client):
    code = f"""from pathlib import Path
import json
root=Path('{REMOTE}');control=Path('{CONTROL}')
out={{'exit':(control/'pipeline.exit').read_text() if (control/'pipeline.exit').exists() else None}}
out['statuses']=[{{'attempt':p.parent.name,**json.loads(p.read_text())}} for p in sorted((root/'artifacts').glob('*/status.json'))]
out['log_tail']=(control/'pipeline.log').read_text(errors='replace')[-1800:] if (control/'pipeline.log').exists() else ''
print(json.dumps(out))
"""
    print(execute(client, "python3 -c " + shlex.quote(code)))
    print(execute(client, "nvidia-smi --query-gpu=uuid,name,utilization.gpu,memory.used,memory.total --format=csv,noheader"))


def retrieve(client):
    code = f"""from pathlib import Path
import hashlib,json,tarfile,shutil
root=Path('{REMOTE}');control=Path('{CONTROL}')
assert (control/'pipeline.exit').exists(),'Pipeline still active'
(root/'artifacts/control').mkdir(exist_ok=True)
for p in control.iterdir():
 if p.is_file():shutil.copyfile(p,root/'artifacts/control'/p.name)
paths=list((root/'artifacts').rglob('*'))+[p for p in (root/'runtime').glob('*') if p.is_file()]
paths=sorted(p for p in paths if p.is_file())
rows=[{{'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest()}} for p in paths]
inventory=root/'artifacts/transfer-inventory.json';inventory.write_text(json.dumps({{'files':rows}},indent=2))
archive=Path('/workspace/run077-output.tar.gz')
with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
 for p in paths+[inventory]:tar.add(p,arcname=p.relative_to(root).as_posix(),recursive=False)
print(json.dumps({{'bytes':archive.stat().st_size,'sha256':hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()}}))
"""
    expected = json.loads(execute(client, "python3 -c " + shlex.quote(code), 600))
    folder = ROOT / "transfer"
    folder.mkdir(exist_ok=True)
    archive = folder / "output-001.tar.gz"
    if archive.exists():
        raise ValueError("Fresh retrieval filename required")
    _, stdout, stderr = client.exec_command("cat /workspace/run077-output.tar.gz", timeout=120)
    with archive.open("xb") as handle:
        while data := stdout.read(4*1024**2):
            handle.write(data)
    if stdout.channel.recv_exit_status():
        raise RuntimeError(stderr.read().decode())
    if archive.stat().st_size != expected["bytes"] or sha(archive) != expected["sha256"]:
        raise ValueError("Archive retrieval mismatch")
    extracted = folder / "verified-001"
    extracted.mkdir(exist_ok=False)
    with tarfile.open(archive) as tar:
        tar.extractall(extracted, filter="data")
    inventory = read(extracted / "artifacts/transfer-inventory.json")
    for row in inventory["files"]:
        verify(row, extracted)
    write(folder / "receipt-001.json", {**expected, "files": len(inventory["files"]), "all_hashes_verified": True})
    print("Archive and every retained artifact verified; Pod may now be deleted.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["upload", "status", "retrieve"])
    args = p.parse_args()
    client, lease = connect()
    try:
        if args.action == "upload":
            upload(client, lease)
        elif args.action == "status":
            status(client)
        else:
            retrieve(client)
    finally:
        client.close()
