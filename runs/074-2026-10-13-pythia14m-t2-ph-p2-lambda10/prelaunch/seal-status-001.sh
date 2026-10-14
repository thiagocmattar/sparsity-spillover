python3 - <<'PY'
from pathlib import Path
import json
control=Path('/workspace/run074-control')
print(json.dumps([{'name':p.name,'exit':p.read_text().strip(),
                  'log_tail':p.with_suffix('.log').read_text(errors='replace').splitlines()[-3:]}
                 for p in sorted(control.glob('seal-*.exit'))]))
PY
