#!/usr/bin/env bash
set -euo pipefail
run=/workspace/run070-inference
control=/workspace/run070-control
export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
export UV_CACHE_DIR=/tmp/run070-uv-cache TORCH_EXTENSIONS_DIR=/tmp/run070-extensions
timeout 900 python3 -u "$control/latency-vendor-download-001.py"
uv=/tmp/run070-bootstrap/bin/uv
"$uv" pip install --python /tmp/run070-latency-venv/bin/python --no-index --find-links /tmp/run070-vendor-wheels --no-deps -r "$control/vendor-requirements.txt"
"$uv" pip install --python /tmp/run070-latency-venv/bin/python --index-strategy unsafe-best-match --index https://pypi.org/simple --index https://download.pytorch.org/whl/cu128 -r "$run/provenance/pip-freeze.txt"
"$uv" pip freeze --python /tmp/run070-latency-venv/bin/python > "$run/runtime/pip-freeze.txt"
/tmp/run070-latency-venv/bin/python - "$run" <<'PY'
import importlib.metadata,json,sys
from pathlib import Path
run=Path(sys.argv[1]);expected=sorted((run/'provenance/pip-freeze.txt').read_text().splitlines());actual=sorted((run/'runtime/pip-freeze.txt').read_text().splitlines())
if expected!=actual:raise ValueError('Pinned environment freeze differs')
for row in expected:
    name,version=row.split('==')
    if importlib.metadata.version(name)!=version:raise ValueError('Installed version differs')
(run/'runtime/vendor-setup-verification.json').write_text(json.dumps(dict(status='exact_pinned_environment_verified',packages=len(expected),vendor_wheels_sha256_verified=15),indent=2)+'\n')
PY
nvcc --version > "$run/runtime/nvcc.txt"
nvidia-smi -q > "$run/runtime/nvidia-smi-initial.txt"
/tmp/run070-latency-venv/bin/python "$run/05_local_sources.py"
/tmp/run070-latency-venv/bin/python "$run/01_prepare.py" verify
touch "$run/runtime/setup-complete"
RUN070_ARCHIVE=/tmp/run070-frozen-sources /tmp/run070-latency-venv/bin/python -u "$run/00_precompile_hz.py" > "$run/runtime/precompile.log" 2>&1
