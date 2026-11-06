#!/usr/bin/env bash
set -euo pipefail
RUN=/workspace/run077
DEADLINE=$1
trap 'code=$?; printf "%s\n" "$code" > /workspace/run077-control/posthoc.exit' EXIT
export PATH="$RUN/runtime/venv/bin:/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda
export RUN077_DEPS="$RUN/dependencies/repository"
export PYTHONPATH="$RUN077_DEPS/src"
export TORCH_EXTENSIONS_DIR="$RUN/runtime/extensions" TRITON_CACHE_DIR="$RUN/runtime/triton"
export MAX_JOBS=2 HF_HUB_OFFLINE=1 TORCH_CUDA_ARCH_LIST=12.0
unset CUBLAS_WORKSPACE_CONFIG
for size in 31m 70m; do
    remaining=$(python -c 'import sys,time; print(int(float(sys.argv[1])-time.time()-1200))' "$DEADLINE")
    test "$remaining" -gt 300
    timeout --signal=TERM --kill-after=30s "$remaining" python -u "$RUN/report/12_candidate_diagnostics.py" \
        --size "$size" --selection "screen-$size-001" --attempt "posthoc-$size-001" \
        --deadline-epoch "$DEADLINE"
done
