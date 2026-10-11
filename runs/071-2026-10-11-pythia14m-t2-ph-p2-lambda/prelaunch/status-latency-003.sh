set -e
run=/workspace/sparsity-spillover/runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda/inference
date -u
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
/tmp/run071-latency-venv/bin/python - "$run" <<'PY'
import json,pathlib,sys
r=pathlib.Path(sys.argv[1]);q=json.loads((r/'runtime/queue-status.json').read_text());print(json.dumps(q))
if q.get('attempt'):
 p=r/'artifacts/attempts'/q['attempt']/'status.json'
 if p.exists():print(json.dumps(json.loads(p.read_text())))
paths=sorted((r/'artifacts/attempts').glob('lambda-*/result.json'))
print('COMPLETE_PROCESSES',len(paths))
for p in paths[-2:]:
 v=json.loads(p.read_text())
 native_ms={k:v['timing'][k+'_native']['median_host_ms'] for k in ('ph','p2')}
 print(json.dumps(dict(attempt=p.parent.name,status=v['status'],qualified=v.get('qualified'),elapsed_seconds=v['elapsed_seconds'],native_losses={k:x['native'] for k,x in v.get('loss',{}).items()},native_graph_ms=native_ms,native_input_tokens_per_second={k:2048000/x for k,x in native_ms.items()})))
p=pathlib.Path('/workspace/run071-control/pipeline.exit')
if p.exists():print('PIPELINE_EXIT',p.read_text().strip())
PY
