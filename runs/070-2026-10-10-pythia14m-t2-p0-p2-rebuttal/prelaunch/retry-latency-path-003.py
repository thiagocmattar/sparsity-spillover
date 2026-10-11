"""Expose the installed pinned Ninja executable, then resume frozen compilation."""
import importlib.util
import json
from pathlib import Path
import shlex
import sys
RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run070_path_remote',RUN/'10_remote.py')
remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
client,lease=remote.connect('latency');control='/workspace/run070-control'
try:
    payload='''
from pathlib import Path
root=Path('/workspace/run070-inference');control=Path('/workspace/run070-control')
if (root/'artifacts/attempts').exists() or (control/'pipeline.exit').read_text().strip()!='1':raise ValueError('Expected pre-scientific compiler failure')
saved=root/'runtime/infrastructure-setup-002';saved.mkdir(exist_ok=False)
(root/'runtime/precompile.log').rename(saved/'precompile.log')
(control/'pipeline.log').rename(control/'pipeline-setup-location-002.log')
(control/'pipeline.exit').rename(control/'pipeline-setup-location-002.exit')
'''
    remote.execute(client,"python3 - <<'PY'\n"+payload+"\nPY")
    command=f'export RUN070_ARCHIVE=/tmp/run070-frozen-sources TORCH_EXTENSIONS_DIR=/tmp/run070-extensions CUDA_HOME=/usr/local/cuda PATH=/tmp/run070-latency-venv/bin:/usr/local/cuda/bin:$PATH; ninja --version; /tmp/run070-latency-venv/bin/python -u /workspace/run070-inference/00_precompile_hz.py > /workspace/run070-inference/runtime/precompile.log 2>&1; code=$?; if [ "$code" = 0 ]; then /tmp/run070-latency-venv/bin/python -u /workspace/run070-inference/03_execute.py --deadline-epoch {lease["deadline_epoch"]}; code=$?; fi; printf "%s\\n" "$code" > {control}/pipeline.exit'
    output=remote.execute(client,f'nohup setsid bash -c {shlex.quote(command)} > {control}/pipeline.log 2>&1 < /dev/null & echo $! > {control}/pipeline.pid; cat {control}/pipeline.pid')
    row=dict(status='pinned_ninja_path_retry_started',pid=int(output.strip()),pod_id=lease['pod']['id'],deadline_epoch=lease['deadline_epoch'],path_prefix='/tmp/run070-latency-venv/bin:/usr/local/cuda/bin',scientific_sources_modified=False)
    (RUN/'prelaunch/latency-path-retry-003.json').write_text(json.dumps(row,indent=2)+'\n',encoding='utf-8');print(json.dumps(row),flush=True)
finally:client.close()
