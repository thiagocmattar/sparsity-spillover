"""Deploy collection-only recovery, preserving the frozen benchmark source."""
import importlib.util,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;RUN=HERE.parents[2]
sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run071_remote',RUN/'10_remote.py');remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
client,lease=remote.connect('latency')
try:
    root='/workspace/sparsity-spillover/runs/'+RUN.name+'/inference'
    with client.open_sftp() as sftp:sftp.put(str(HERE/'collect.py'),root+'/runtime/collection-004.py')
    print(remote.execute(client,(HERE/'launch.sh').read_text()),flush=True)
finally:client.close()
