#!/usr/bin/env bash
set -euo pipefail
run="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
export UV_CACHE_DIR=/tmp/run076-uv-cache TORCH_EXTENSIONS_DIR=/tmp/run076-extensions
mkdir -p "$run/runtime"
python3 -m venv /tmp/run076-bootstrap
/tmp/run076-bootstrap/bin/pip install uv==0.8.15
uv=/tmp/run076-bootstrap/bin/uv
"$uv" venv --python python3 /tmp/run076-latency-venv
python3 "$run/11_vendor_wheels.py" --inventory "$run/provenance/wheel-mirrors.json" --directory /tmp/run076-vendor-wheels
"$uv" pip install --python /tmp/run076-latency-venv/bin/python --no-index --no-deps --find-links /tmp/run076-vendor-wheels -r /tmp/run076-vendor-wheels/requirements.txt
cp /tmp/run076-vendor-wheels/verified.json "$run/runtime/vendor-wheels-verified.json"
"$uv" pip install --python /tmp/run076-latency-venv/bin/python --index-strategy unsafe-best-match --index https://pypi.org/simple --index https://download.pytorch.org/whl/cu128 -r "$run/provenance/pip-freeze.txt"
"$uv" pip freeze --python /tmp/run076-latency-venv/bin/python > "$run/runtime/pip-freeze.txt"
/tmp/run076-latency-venv/bin/python -c 'import pathlib,sys;run=pathlib.Path(sys.argv[1]);assert sorted((run/"runtime/pip-freeze.txt").read_text().splitlines())==sorted((run/"provenance/pip-freeze.txt").read_text().splitlines()),"Pinned latency environment differs"' "$run"
nvcc --version > "$run/runtime/nvcc.txt"
nvidia-smi -q > "$run/runtime/nvidia-smi-initial.txt"
/tmp/run076-latency-venv/bin/python "$run/05_local_sources.py"
/tmp/run076-latency-venv/bin/python "$run/01_prepare.py" verify
export PATH=/tmp/run076-latency-venv/bin:$PATH
touch "$run/runtime/setup-complete"
RUN076_ARCHIVE=/tmp/run076-frozen-sources /tmp/run076-latency-venv/bin/python -u "$run/00_precompile_hz.py" > "$run/runtime/precompile.log" 2>&1
