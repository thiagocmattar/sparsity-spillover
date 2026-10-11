"""Scoped read-only SSH proxy diagnostic; credentials remain local."""
import importlib.util,json,subprocess,sys
from pathlib import Path
import paramiko
HERE=Path(__file__).resolve().parent;RUN=HERE.parents[2];sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run071_remote',RUN/'10_remote.py');remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
lease=json.loads((RUN/'prelaunch/lease-latency-001.json').read_text());info=json.loads(subprocess.check_output([str(remote.CLI),'ssh','info',lease['pod']['id']],text=True))
if info['id']!=lease['pod']['id'] or info['name']!=lease['pod']['name']:raise ValueError('Target identity differs')
proxy=lease['pod']['ssh']['proxy']
client=paramiko.SSHClient();client.load_host_keys(str(RUN/'prelaunch/known_hosts'));client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
try:
    client.connect(proxy['host'],port=22,username=proxy['username'],key_filename=info['ssh_key']['path'],timeout=20,auth_timeout=20,banner_timeout=20,look_for_keys=False,allow_agent=False)
    print(remote.execute(client,(RUN/'prelaunch/status-latency-003.sh').read_text(),timeout=30),flush=True)
finally:client.close()
