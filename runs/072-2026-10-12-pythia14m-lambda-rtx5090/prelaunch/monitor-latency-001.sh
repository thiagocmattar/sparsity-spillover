set -eu
run=/workspace/sparsity-spillover/runs/072-2026-10-12-pythia14m-lambda-rtx5090/inference
control=/workspace/run072-control
date -u +%FT%TZ
if test -f "$control/pipeline.exit"; then cat "$control/pipeline.exit"; fi
if ! test -f "$run/runtime/queue-status.json"; then tail -n 6 "$control/pipeline.log"; fi
python3 - "$run" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]) / 'runtime'
status_path = root / 'queue-status.json'
if status_path.exists():
    status = json.loads(status_path.read_text())
    loss = status.get('last_loss', {})
    print(json.dumps({k: v for k, v in status.items() if k not in ('last_loss', 'completed')}
          | {'completed_count': len(status.get('completed', [])),
             'last_native_loss': {k: v['native'] for k, v in loss.items()}}))
    if status.get('completed'):
        last = status['completed'][-1]
        value = json.loads((root.parent / 'artifacts/attempts' / last / 'result.json').read_text())
        print(json.dumps({'last_full_process': last,
              'last_full_native_loss': {k: v['native'] for k, v in value['loss'].items()}}))
compiled = root / 'precompile-status.json'
if compiled.exists():
    print(json.dumps({'last_precompile': json.loads(compiled.read_text())[-1]}))
leaves = list(root.glob('lambda-*.log')) + list(root.glob('smoke-*.log'))
if leaves:
    leaf = max(leaves, key=lambda p: p.stat().st_mtime)
    print(leaf.name)
    for line in leaf.read_text().splitlines()[-3:]:
        try:
            row = json.loads(line)
            row.pop('timing', None)
            print(json.dumps(row))
        except ValueError:
            print(line[:800])
PY
nvidia-smi --query-gpu=name,uuid,memory.total,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
df -h /workspace /tmp
