import importlib.util,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;RUN=HERE.parents[2];sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run071_remote',RUN/'10_remote.py');remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
client,_=remote.connect('latency')
try:
    with client.open_sftp() as sftp:sftp.put(str(HERE/'seal.py'),'/workspace/sparsity-spillover/runs/'+RUN.name+'/inference/runtime/seal-evidence.py')
finally:client.close()
