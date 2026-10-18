set -e
cd /workspace/sparsity-spillover
/workspace/run073-venv/bin/python - <<'PY'
from pathlib import Path
import importlib.util,json,shutil,sys
run=Path('runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda').resolve()
sys.path.insert(0,str(run))
spec=importlib.util.spec_from_file_location('run073_interrupted_transfer',run/'15_transfer.py')
transfer=importlib.util.module_from_spec(spec);spec.loader.exec_module(transfer)
paths=[]
for name in ('004-20261013-175631-cf74cbd1','008-20261013-175631-eafc76db'):
    root=run/'artifacts/attempts'/name
    manifest=json.loads((root/'manifest.json').read_text())
    if manifest['condition']['pressure_weight']!=5.:raise ValueError('Wrong interrupted condition')
    paths.extend(p for p in root.rglob('*') if p.is_file())
    paths.append(run/'prelaunch'/f"remote-preflight-{manifest['condition']['id']}.json")
target=run/'prelaunch/control-interrupted-002'
target.mkdir(exist_ok=False)
for source in Path('/workspace/run073-control').iterdir():
    if source.is_file():
        destination=target/source.name;shutil.copyfile(source,destination);paths.append(destination)
transfer.pack(paths,'interrupted-training','002')
PY
