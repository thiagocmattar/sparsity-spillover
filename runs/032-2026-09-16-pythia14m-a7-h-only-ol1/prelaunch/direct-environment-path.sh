set -eu
if test ! -e /opt/run032-venv; then ln -s /workspace/run032-venv /opt/run032-venv; fi
python3 - <<'PY'
import os,signal,subprocess,pathlib
rows=[r.split(None,2) for r in subprocess.check_output(['ps','-eo','pid,ppid,args'],text=True).splitlines()[1:]]
p=pathlib.Path('/workspace/run032-readiness.pid');selected={int(p.read_text())}
while True:
 more={int(pid) for pid,ppid,*_ in rows if int(ppid) in selected}-selected
 if not more:break
 selected|=more
for pid in sorted(selected,reverse=True):
 try:os.kill(pid,signal.SIGTERM)
 except ProcessLookupError:pass
script=pathlib.Path('/workspace/run032-readiness.sh')
script.write_text(script.read_text().replace('/workspace/run032-venv/bin/python','/opt/run032-venv/bin/python'))
PY
nohup bash /workspace/run032-readiness.sh > /workspace/run032-readiness.log 2>&1 < /dev/null & echo $! > /workspace/run032-readiness.pid
echo READINESS_RESTARTED_DIRECT_ENV_PATH
