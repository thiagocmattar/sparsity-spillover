python3 - <<'PY'
import pathlib,json
w=pathlib.Path('/workspace'); d={}
for p in w.glob('run032-*'):
 if p.name.endswith('.exit'):d[p.name]=p.read_text().strip()
for n in ['run032-receive.log']:
 p=w/n
 if p.exists():d[n]=p.read_text(errors='replace').splitlines()[-2:]
print(json.dumps(d))
PY
