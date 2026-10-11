"""Retrieve the sealed archive through the PTY-only proxy, then check every hash."""
import base64,importlib.util,json,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;RUN=HERE.parents[2];sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run071_terminal',HERE/'terminal.py');terminal=importlib.util.module_from_spec(spec);spec.loader.exec_module(terminal)
spec=importlib.util.spec_from_file_location('run071_retrieve_evidence',RUN/'24_retrieve_latency_evidence.py');retrieve=importlib.util.module_from_spec(spec);spec.loader.exec_module(retrieve)
root='/workspace/sparsity-spillover/runs/'+RUN.name+'/inference'
command=f"""set -e
if test ! -f {root}/transfer/latency-001.tar.receipt.json; then
 /tmp/run071-latency-venv/bin/python {root}/runtime/seal-evidence.py {root} --tag 001
fi
printf '\\nRUN071_RECEIPT\\n'
cat {root}/transfer/latency-001.tar.receipt.json
printf '\\nRUN071_ARCHIVE_BEGIN\\n'
base64 -w0 {root}/transfer/latency-001.tar.gz
printf '\\nRUN071_ARCHIVE_END\\n'
"""
c,lease=terminal.connect();started=time.monotonic()
try:value=terminal.execute(c,command,timeout=60)
finally:c.close()
metadata,payload=value.split('RUN071_ARCHIVE_BEGIN\n',1);payload,ending=payload.split('\nRUN071_ARCHIVE_END',1)
receipt=json.loads(metadata.split('RUN071_RECEIPT\n',1)[1])
staging=RUN/'retrieval/latency-evidence-001';staging.mkdir(parents=True,exist_ok=True)
archive=staging/'latency-001.tar.gz';archive.write_bytes(base64.b64decode(payload,validate=True))
retrieve.verify_and_install(staging,archive,receipt)
out=dict(pod=lease['pod']['id'],transport='SSH proxy PTY; base64 archive; unchanged byte identity',seconds=time.monotonic()-started,receipt=receipt,status='archive_and_all_members_hash_verified')
(HERE/'receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
