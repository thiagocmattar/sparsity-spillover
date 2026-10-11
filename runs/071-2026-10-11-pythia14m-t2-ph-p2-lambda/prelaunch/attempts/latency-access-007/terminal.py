"""Read-only PTY proxy fallback; full-line markers reject echoed commands."""
import base64,importlib.util,json,re,shlex,subprocess,sys,time
from pathlib import Path
import paramiko
HERE=Path(__file__).resolve().parent;RUN=HERE.parents[2];sys.path.insert(0,str(RUN))
spec=importlib.util.spec_from_file_location('run071_remote',RUN/'10_remote.py');remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
def connect():
    lease=json.loads((RUN/'prelaunch/lease-latency-001.json').read_text());info=json.loads(subprocess.check_output([str(remote.CLI),'ssh','info',lease['pod']['id']],text=True))
    if info['id']!=lease['pod']['id'] or info['name']!=lease['pod']['name']:raise ValueError('Target differs')
    proxy=lease['pod']['ssh']['proxy'];c=paramiko.SSHClient();c.load_host_keys(str(RUN/'prelaunch/known_hosts'));c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(proxy['host'],port=22,username=proxy['username'],key_filename=info['ssh_key']['path'],timeout=20,auth_timeout=20,banner_timeout=20,look_for_keys=False,allow_agent=False)
    return c,lease
def execute(c,command,timeout=60):
    channel=c.invoke_shell(width=4096,height=40);channel.settimeout(2)
    deadline=time.monotonic()+10;buf=b''
    while time.monotonic()<deadline:
        if channel.recv_ready():
            buf+=channel.recv(65536)
            if b'# ' in buf or b'$ ' in buf:break
        else:time.sleep(.1)
    begin='RUN071_BEGIN_ACCESS_007';end='RUN071_END_ACCESS_007'
    payload=base64.b64encode(command.encode()).decode()
    wrapper=f'stty -echo; printf "\\n{begin}\\n"; printf %s {shlex.quote(payload)} | base64 -d | bash; code=$?; printf "\\n{end}:%s\\n" "$code"; stty echo\n'
    if len(wrapper.encode())>4000:raise ValueError('Terminal line too long')
    channel.sendall(wrapper);buf=b'';deadline=time.monotonic()+timeout
    pattern=re.compile(rb'\r?\n'+end.encode()+rb':(\d+)\r?\n')
    while time.monotonic()<deadline:
        if channel.recv_ready():
            buf+=channel.recv(65536)
            if pattern.search(buf):break
        elif channel.closed:break
        else:time.sleep(.1)
    channel.close()
    value=buf.decode(errors='strict').replace('\r','')
    match=re.search('\n'+begin+'\n(.*?)\n'+end+r':(\d+)\n',value,re.S)
    if not match:raise RuntimeError('No verified terminal markers: '+value[-1600:])
    if match.group(2)!='0':raise RuntimeError('Remote command failed: '+match.group(1)[-1600:])
    return match.group(1)+'\n'
if __name__=='__main__':
    c,_=connect()
    try:print(execute(c,(RUN/'prelaunch/status-latency-003.sh').read_text(),timeout=45),flush=True)
    finally:c.close()
