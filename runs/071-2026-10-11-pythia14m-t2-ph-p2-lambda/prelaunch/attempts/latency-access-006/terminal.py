"""Read the owned Pod through its PTY-only SSH proxy; verify command markers."""
import importlib.util,json,shlex,subprocess,sys,time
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
    channel=c.invoke_shell(width=160,height=40);channel.settimeout(2)
    deadline=time.monotonic()+10;buf=b''
    while time.monotonic()<deadline:
        if channel.recv_ready():
            buf+=channel.recv(65536)
            if b'# ' in buf or b'$ ' in buf:break
        else:time.sleep(.1)
    begin='RUN071_BEGIN_ACCESS_006';end='RUN071_END_ACCESS_006'
    wrapper='stty -echo; printf "\\n'+begin+'\\n"; bash -c '+shlex.quote(command)+'; code=$?; printf "\\n'+end+':%s\\n" "$code"; stty echo\n'
    if len(wrapper.encode())>4000:raise ValueError('Terminal line too long')
    channel.sendall(wrapper)
    buf=b'';deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if channel.recv_ready():
            buf+=channel.recv(65536)
            if ('\\r\\n'+end+':').encode() in buf or ('\\n'+end+':').encode() in buf:
                if b'\\n' in buf.split((end+':').encode(),1)[1]:break
        elif channel.closed:break
        else:time.sleep(.1)
    channel.close()
    value=buf.decode(errors='replace').replace('\\r','')
    lines=value.splitlines()
    try:i=lines.index(begin);j=next(k for k in range(i+1,len(lines)) if lines[k].startswith(end+':'))
    except (ValueError,StopIteration):raise RuntimeError('No verified terminal markers: '+value[-1600:])
    if lines[j]!=end+':0':raise RuntimeError('Remote command failed: '+ '\\n'.join(lines[i+1:j])[-1600:])
    return '\\n'.join(lines[i+1:j])+'\\n'
if __name__=='__main__':
    c,_=connect()
    try:print(execute(c,(RUN/'prelaunch/status-latency-003.sh').read_text(),timeout=30),flush=True)
    finally:c.close()
