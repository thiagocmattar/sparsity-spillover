python3 - <<'PY'
import pathlib,json,subprocess
p=pathlib.Path('/workspace')
r={'environment_ready':(p/'run032-environment-ready').exists(),'cache_ready':(p/'run032-cache-ready').exists(),'preflight_ready':(p/'run032-ready').exists()}
for n in ['setup','cache','readiness']:
 f=p/f'run032-{n}.log'
 if f.exists():r[n]=f.read_text(errors='replace').splitlines()[-4:]
r['processes']=subprocess.check_output(['ps','-eo','pid,ppid,etimes,comm'],text=True).splitlines()[-12:]
print(json.dumps(r))
PY
