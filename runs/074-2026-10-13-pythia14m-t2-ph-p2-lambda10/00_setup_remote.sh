#!/usr/bin/env bash
set -euo pipefail
repo=/workspace/sparsity-spillover
run="$repo/runs/074-2026-10-13-pythia14m-t2-ph-p2-lambda10"
export UV_CACHE_DIR=/workspace/run074-uv-cache UV_HTTP_TIMEOUT=120
mkdir -p /workspace/run074-control
python3 -m venv /workspace/run074-bootstrap
/workspace/run074-bootstrap/bin/pip install uv==0.8.15
uv=/workspace/run074-bootstrap/bin/uv
"$uv" venv --python python3 /workspace/run074-venv
python3 "$run/11_vendor_wheels.py" --inventory "$run/inputs/wheel-mirrors.json" --directory /workspace/run074-vendor-wheels
"$uv" pip install --python /workspace/run074-venv/bin/python --no-index --no-deps --find-links /workspace/run074-vendor-wheels -r /workspace/run074-vendor-wheels/requirements.txt
cp /workspace/run074-vendor-wheels/verified.json /workspace/run074-control/vendor-wheels-verified.json
"$uv" pip install --python /workspace/run074-venv/bin/python --index-url https://pypi.org/simple --find-links https://download.pytorch.org/whl/cu128/torch/ torch==2.11.0+cu128 datasets==5.0.0 matplotlib==3.11.0 numpy==2.5.0 pyyaml==6.0.3 safetensors==0.8.0 transformers==5.12.1
"$uv" pip install --python /workspace/run074-venv/bin/python --no-deps -e "$repo"
"$uv" pip freeze --python /workspace/run074-venv/bin/python > /workspace/run074-control/pip-freeze.txt
/workspace/run074-venv/bin/python -c 'import torch,transformers;assert torch.__version__=="2.11.0+cu128";assert transformers.__version__=="5.12.1"'
touch /workspace/run074-control/environment-ready
