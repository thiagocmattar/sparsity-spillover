set -e
control=/workspace/run073-recovery-control-002
test "$(cat "$control/ph.exit")" = 0
test "$(cat "$control/p2.exit")" = 0
test ! -e "$control/seal.pid"
nohup setsid bash -c '
set -e
cd /workspace/sparsity-spillover
trap '\''code=$?; printf "%s\n" "$code" > /workspace/run073-recovery-control-002/seal.exit'\'' EXIT
/workspace/run073-venv/bin/python - <<'\''PY'\''
import importlib.util,shutil
from pathlib import Path
run=Path("runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda")
paths=[]
for source,name in [(Path("/workspace/run073-control"),"control-interrupted-002"),
                    (Path("/workspace/run073-recovery-control-002"),"control-training-migration-002")]:
    target=run/"prelaunch"/name
    target.mkdir(exist_ok=False)
    for file in sorted(source.iterdir()):
        if file.is_file() and file.suffix!=".pid" and file.name not in ("seal.log","seal.exit"):
            dest=target/file.name
            shutil.copyfile(file,dest)
            paths.append(dest)
spec=importlib.util.spec_from_file_location("run073_control_transfer",run/"15_transfer.py")
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.pack(paths,"control-training-migration","002")
PY
' > "$control/seal.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$control/seal.pid"
cat "$control/seal.pid"
