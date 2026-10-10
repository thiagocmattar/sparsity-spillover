#!/usr/bin/env bash
set -euo pipefail
run="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
export UV_CACHE_DIR=/tmp/run070-uv-cache TORCH_EXTENSIONS_DIR=/tmp/run070-extensions
mkdir -p "$run/runtime"
python3 -m venv /tmp/run070-bootstrap
/tmp/run070-bootstrap/bin/pip install uv==0.8.15
uv=/tmp/run070-bootstrap/bin/uv
"$uv" venv --python python3 /tmp/run070-latency-venv
"$uv" pip install --python /tmp/run070-latency-venv/bin/python --index-strategy unsafe-best-match --index https://pypi.org/simple --index https://download.pytorch.org/whl/cu128 -r "$run/provenance/pip-freeze.txt"
"$uv" pip freeze --python /tmp/run070-latency-venv/bin/python > "$run/runtime/pip-freeze.txt"
nvcc --version > "$run/runtime/nvcc.txt"
nvidia-smi -q > "$run/runtime/nvidia-smi-initial.txt"
/tmp/run070-latency-venv/bin/python "$run/05_local_sources.py"
/tmp/run070-latency-venv/bin/python "$run/01_prepare.py" verify
touch "$run/runtime/setup-complete"
RUN070_ARCHIVE=/tmp/run070-frozen-sources /tmp/run070-latency-venv/bin/python -u "$run/00_precompile_hz.py" > "$run/runtime/precompile.log" 2>&1
