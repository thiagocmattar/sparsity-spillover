python3 - <<'PY'
from pathlib import Path
import hashlib,json
c=Path('/workspace/run074-control')
assert (c/'pipeline.exit').read_text().strip()=='0'
print(json.dumps([{'name':n,'bytes':(c/n).stat().st_size,
                  'sha256':hashlib.sha256((c/n).read_bytes()).hexdigest()}
                 for n in ('pipeline.log','pipeline.exit','guard.log')]))
PY
