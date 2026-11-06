#!/usr/bin/env bash
set -euo pipefail
RUN=/workspace/run077
mkdir -p "$RUN/runtime"
export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
export UV_CACHE_DIR="$RUN/runtime/uv-cache" UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=5 UV_CONCURRENT_DOWNLOADS=2
python3 -m venv "$RUN/runtime/bootstrap"
"$RUN/runtime/bootstrap/bin/pip" install uv==0.8.15
"$RUN/runtime/bootstrap/bin/uv" venv --python python3 "$RUN/runtime/venv"
"$RUN/runtime/bootstrap/bin/uv" pip install --python "$RUN/runtime/venv/bin/python" --index-strategy unsafe-best-match --index https://pypi.org/simple --index https://download.pytorch.org/whl/cu128 -r "$RUN/provenance/pip-freeze.txt"
export PATH="$RUN/runtime/venv/bin:$PATH"
export RUN077_DEPS="$RUN/dependencies/repository"
export PYTHONPATH="$RUN077_DEPS/src"
export TORCH_EXTENSIONS_DIR="$RUN/runtime/extensions" TRITON_CACHE_DIR="$RUN/runtime/triton" MAX_JOBS=2 HF_HUB_OFFLINE=1 TORCH_CUDA_ARCH_LIST=12.0
unset CUBLAS_WORKSPACE_CONFIG
python -m pip freeze > "$RUN/runtime/pip-freeze.txt"
nvcc --version > "$RUN/runtime/nvcc.txt"
nvidia-smi -q > "$RUN/runtime/nvidia-smi-initial.txt"
touch "$RUN/runtime/setup-complete"
exec python -u "$RUN/05_execute.py" --deadline-epoch "$RUN077_DEADLINE"
