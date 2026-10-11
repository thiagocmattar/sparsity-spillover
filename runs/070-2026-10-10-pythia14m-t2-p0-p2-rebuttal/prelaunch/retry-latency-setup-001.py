"""Replace only the unfinished package installer; preserve source and deadline."""
import importlib.util
import json
from pathlib import Path
import sys

RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run070_vendor_retry_remote',RUN/'10_remote.py')
remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
client,lease=remote.connect('latency');control='/workspace/run070-control'
try:
    check='''
import json,os,signal,time
from pathlib import Path
root=Path('/workspace/run070-inference');control=Path('/workspace/run070-control')
if (root/'artifacts/attempts').exists() or (root/'runtime/precompile-ready').exists():raise ValueError('Scientific/precompiled execution already exists')
pipeline=int((control/'pipeline.pid').read_text());children=(Path('/proc')/str(pipeline)/f'task/{pipeline}/children').read_text().split()
matches=[]
for child in children:
    for pid in (Path('/proc')/child/f'task/{child}/children').read_text().split():
        cmd=(Path('/proc')/pid/'cmdline').read_bytes().replace(bytes([0]),b' ').decode()
        if cmd.startswith('/tmp/run070-bootstrap/bin/uv pip install --python /tmp/run070-latency-venv/bin/python '):matches.append(int(pid))
if len(matches)!=1:raise ValueError('Exactly one scoped installer required')
os.kill(matches[0],signal.SIGTERM)
time.sleep(3)
cmd=Path('/proc')/str(pipeline)/'cmdline'
if cmd.exists() and cmd.read_bytes():raise ValueError('Original pipeline still active')
(control/'pipeline.log').rename(control/'pipeline-setup-original.log')
(control/'setup-original-installer-terminated.json').write_text(json.dumps(dict(pid=matches[0],pipeline_pid=pipeline,action='SIGTERM unfinished package installer; no scientific attempt'),indent=2)+chr(10))
print(json.dumps(dict(installer_pid=matches[0],original_pipeline_pid=pipeline,status='stopped_before_scientific_execution')))
'''
    print(remote.execute(client,"python3 - <<'PY'\n"+check+"\nPY",timeout=30),flush=True)
    with client.open_sftp() as sftp:
        for name in ('wheel-mirror-inventory-001.json','latency-vendor-download-001.py','latency-vendor-setup-001.sh'):
            sftp.put(str(RUN/'prelaunch'/name),control+'/'+name)
    command=f'bash {control}/latency-vendor-setup-001.sh; code=$?; if [ "$code" = 0 ]; then export RUN070_ARCHIVE=/tmp/run070-frozen-sources TORCH_EXTENSIONS_DIR=/tmp/run070-extensions CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH; /tmp/run070-latency-venv/bin/python -u /workspace/run070-inference/03_execute.py --deadline-epoch {lease["deadline_epoch"]}; code=$?; fi; printf "%s\\n" "$code" > {control}/pipeline.exit'
    import shlex
    output=remote.execute(client,f'nohup setsid bash -c {shlex.quote(command)} > {control}/pipeline.log 2>&1 < /dev/null & echo $! > {control}/pipeline.pid; cat {control}/pipeline.pid',timeout=30)
    receipt=dict(status='same_pins_vendor_mirror_retry_started',pid=int(output.strip()),pod_id=lease['pod']['id'],deadline_epoch=lease['deadline_epoch'],original_runtime_sources_modified=False)
    (RUN/'prelaunch/latency-setup-retry-001.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8');print(json.dumps(receipt),flush=True)
finally:client.close()
