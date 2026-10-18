set -eu
if test -f /workspace/run032-environment-ready; then echo ENV_ALREADY_READY; exit 0; fi
python3 - <<'PY'
import os,signal,subprocess,pathlib
rows=[r.split(None,2) for r in subprocess.check_output(['ps','-eo','pid,ppid,args'],text=True).splitlines()[1:]]
for name in ['readiness','setup']:
 p=pathlib.Path('/workspace/run032-'+name+'.pid')
 if not p.exists():continue
 parent=int(p.read_text()); selected={parent}
 while True:
  more={int(pid) for pid,ppid,*_ in rows if int(ppid) in selected}-selected
  if not more:break
  selected|=more
 for pid in sorted(selected,reverse=True):
  try:os.kill(pid,signal.SIGTERM)
  except ProcessLookupError:pass
print('Stopped only recorded setup/readiness process trees')
PY
if test -d /workspace/run032-venv; then mv /workspace/run032-venv /workspace/run032-venv-first-setup; fi
ln -s /opt/run032-venv /workspace/run032-venv
nohup env RUN032_ENVIRONMENT=/opt/run032-venv bash /workspace/run032-setup.sh > /workspace/run032-setup.log 2>&1 < /dev/null & echo $! > /workspace/run032-setup.pid
nohup bash /workspace/run032-readiness.sh > /workspace/run032-readiness.log 2>&1 < /dev/null & echo $! > /workspace/run032-readiness.pid
echo RESTARTED_ENV_ON_CONTAINER_DISK
