set -e
run=/workspace/sparsity-spillover/runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/inference
/tmp/run071-latency-venv/bin/python - "$run" <<'PY'
import json,sys,pathlib
r=pathlib.Path(sys.argv[1]); p=r/'artifacts/attempts/smoke-1p5-001/result.json';v=json.loads(p.read_text())
print(json.dumps({k:v.get(k) for k in ('status','qualified','error','peak_reserved_bytes','memory_fraction','qualification')}))
for key,row in v.get('quality',{}).items():
 print(key, json.dumps({k:row.get(k) for k in ('pass','loss','prediction_tokens','blocks')}))
 for mode,gates in row.get('gates',{}).items():
  bad=[x for x in gates if not x['pass']]
  print(mode,len(bad),json.dumps(bad[:2]))
PY
