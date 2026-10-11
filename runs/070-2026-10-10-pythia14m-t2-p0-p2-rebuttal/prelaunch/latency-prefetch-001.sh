#!/usr/bin/env bash
set -euo pipefail
export UV_CACHE_DIR=/tmp/run070-uv-cache
python3 -m venv /tmp/run070-prefetch-bootstrap
/tmp/run070-prefetch-bootstrap/bin/pip install uv==0.8.15
/tmp/run070-prefetch-bootstrap/bin/uv venv --python python3 /tmp/run070-prefetch-venv
/tmp/run070-prefetch-bootstrap/bin/uv pip install --python /tmp/run070-prefetch-venv/bin/python --index-strategy unsafe-best-match --index https://pypi.org/simple --index https://download.pytorch.org/whl/cu128 -r /tmp/run070-prefetch-requirements.txt
touch /workspace/run070-control/prefetch-complete
