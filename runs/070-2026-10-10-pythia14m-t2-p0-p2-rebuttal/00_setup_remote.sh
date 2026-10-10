#!/usr/bin/env bash
set -euo pipefail
repo=/workspace/sparsity-spillover
run="$repo/runs/070-2026-10-10-pythia14m-t2-p0-p2-rebuttal"
export UV_CACHE_DIR=/workspace/run070-uv-cache UV_HTTP_TIMEOUT=120
mkdir -p /workspace/run070-control
python3 -m venv /workspace/run070-bootstrap
/workspace/run070-bootstrap/bin/pip install uv==0.8.15
uv=/workspace/run070-bootstrap/bin/uv
"$uv" venv --python python3 /workspace/run070-venv
"$uv" pip install --python /workspace/run070-venv/bin/python --index-url https://pypi.org/simple --find-links https://download.pytorch.org/whl/cu128/torch/ torch==2.11.0+cu128 datasets==5.0.0 matplotlib==3.11.0 numpy==2.5.0 pyyaml==6.0.3 safetensors==0.8.0 transformers==5.12.1
"$uv" pip install --python /workspace/run070-venv/bin/python --no-deps -e "$repo"
"$uv" pip freeze --python /workspace/run070-venv/bin/python > /workspace/run070-control/pip-freeze.txt
/workspace/run070-venv/bin/python -c 'import torch,transformers;assert torch.__version__=="2.11.0+cu128";assert transformers.__version__=="5.12.1"'
touch /workspace/run070-control/environment-ready
