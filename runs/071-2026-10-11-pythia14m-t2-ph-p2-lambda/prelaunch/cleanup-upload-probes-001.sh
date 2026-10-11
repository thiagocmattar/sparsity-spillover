python3 - <<'PY'
import hashlib
from pathlib import Path
root=Path('/workspace/run071-control').resolve()
for name in ('upload-probe-003.bin','upload-probe-004.bin'):
    path=(root/name).resolve()
    if not path.is_relative_to(root):raise ValueError('Unscoped probe')
    with path.open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
    if digest!='a8f899b1247dc8abf676ba70fe3bd5f0f8e0bf86e3b3da036a6b80c0145547d1':raise ValueError('Probe identity differs')
    path.unlink()
    print('Removed locally verified temporary probe:',name)
PY
