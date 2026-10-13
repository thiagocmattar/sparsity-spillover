"""Read-only Run073 monitoring through its provider-reported basic SSH proxy."""
import json
from pathlib import Path
import subprocess
import threading
import time
import paramiko

RUN=Path(__file__).resolve().parent.parent
ROOT=RUN.parents[1]
lease=json.loads((RUN/'prelaunch/lease-training-a-001.json').read_text())
proxy=json.loads((RUN/'prelaunch/proxy-training-a-001.json').read_text())
info=json.loads(subprocess.check_output([str(ROOT/'tmp/runpodctl-v2.15.0.exe'),'ssh','info',lease['pod']['id'],'--verbose'],text=True,timeout=30))
if (info['id'],info['name'])!=(lease['pod']['id'],lease['pod']['name']) or proxy['pod_id']!=info['id'] or not proxy['ssh']['username'].startswith(info['id']+'-'):
    raise ValueError('Proxy target does not match the owned training lease')
client=paramiko.SSHClient()
client.load_host_keys(str(RUN/'prelaunch/known_hosts'))
client.set_missing_host_key_policy(paramiko.RejectPolicy())
timer=threading.Timer(55,client.close)
timer.daemon=True
timer.start()
try:
    client.connect(proxy['ssh']['host'],port=proxy['ssh']['port'],username=proxy['ssh']['username'],
        key_filename=info['ssh_key']['path'],timeout=15,auth_timeout=15,banner_timeout=15,
        allow_agent=False,look_for_keys=False)
    channel=client.invoke_shell(term='dumb',width=4096,height=24)
    channel.settimeout(5)
    channel.sendall("stty -echo; printf '%s\\n' '__RUN073_READY__'\n")
    def until(marker):
        deadline=time.monotonic()+40
        output=b''
        while marker not in output:
            if time.monotonic()>deadline:raise TimeoutError('Proxy monitor deadline')
            try:chunk=channel.recv(65536)
            except TimeoutError:continue
            if not chunk:raise EOFError('Proxy shell closed')
            output+=chunk
        return output.decode(errors='replace')
    until(b'__RUN073_READY__\r\n')
    script=(RUN/'prelaunch/status-training-light-001.sh').read_text().replace('\r\n','\n')
    channel.sendall("bash <<'RUN073_PROXY_STATUS_001'\n"+script+"\nRUN073_PROXY_STATUS_001\nprintf '%s\\n' '__RUN073_DONE__'\n")
    output=until(b'__RUN073_DONE__\r\n')
    offset=output.find('{"utc"')
    if offset<0:raise RuntimeError('No status JSON in proxy shell: '+output[-1000:])
    snapshot,_=json.JSONDecoder().raw_decode(output[offset:])
    print(json.dumps(snapshot),flush=True)
finally:
    timer.cancel()
    client.close()
