"""One scoped RTX5090 allocation attempt; never change the scientific workload."""
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runio import read, write

tier = sys.argv[1]
assert tier in ("COMMUNITY", "SECURE")
name = "run077-low-threshold-001"
def query(*args):
    return json.loads(subprocess.check_output(["runpodctl", *args], text=True))

pods = query("pod", "list")
assert not any(p["name"] == name for p in pods), "Owned Pod already exists; inspect it"
assert not (ROOT / "prelaunch/lease-001.json").exists(), "Lease already exists"
gpu = next(g for g in query("gpu", "list", "--include-unavailable")
           if g["gpuId"] == "NVIDIA GeForce RTX 5090")
rate = gpu["communityPricePerHr" if tier == "COMMUNITY" else "securePricePerHr"]
assert rate is not None and rate <= 1.19
assert query("user")["clientBalance"] >= 12
started = time.time()
approval = read(ROOT / "prelaunch/launch-approval.json")
deadline_epoch = approval.get("budget_deadline_epoch", started+8*3600)
assert deadline_epoch-started > 1800, "Insufficient approved time remains"
args = ["runpodctl", "pod", "create", "--name", name,
        "--template-id", "runpod-torch-v280", "--gpu-id", gpu["gpuId"],
        "--gpu-count", "1", "--cloud-type", tier,
        "--container-disk-in-gb", "40", "--volume-in-gb", "60",
        "--volume-mount-path", "/workspace", "--ports", "22/tcp", "--ssh",
        "--min-cuda-version", "12.8"]
result = subprocess.run(args, capture_output=True, text=True)
history = read(ROOT / "prelaunch/allocation-attempts.json")
history["attempts"].append({"tier": tier, "epoch": started, "rate": rate,
                           "exit_code": result.returncode,
                           "result": result.stderr if result.returncode else "created"})
write(ROOT / "prelaunch/allocation-attempts.json", history)
if result.returncode:
    print(result.stderr, flush=True)
    raise SystemExit(result.returncode)
created = json.loads(result.stdout)
pod = query("pod", "get", created["id"])
lease = {k: pod.get(k) for k in ("id", "name", "costPerHr", "imageName", "desiredStatus",
                                "containerDiskInGb", "volumeInGb", "machineId")}
lease.update(start_epoch=started, deadline_epoch=deadline_epoch,
             maximum_total_usd=12, commit="e74b2bbe", cloud_type=tier,
             catalog_gpu_rate=rate)
write(ROOT / "prelaunch/lease-001.json", lease)
history.update(created_pods=history.get("created_pods", 0)+1,
               interpretation="Owned Pod allocated; lease and guard recorded")
write(ROOT / "prelaunch/allocation-attempts.json", history)
deadline = datetime.fromtimestamp(lease["deadline_epoch"], timezone.utc).isoformat()
cli = subprocess.check_output(["where.exe", "runpodctl"], text=True).splitlines()[0]
subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-File", str(ROOT/"13_local_stop_guard.ps1"), "-PodId", lease["id"],
                "-ExpectedName", name, "-DeadlineUtc", deadline, "-Role", "low-threshold",
                "-RunpodctlPath", cli], check=True)
print(json.dumps(lease), flush=True)
