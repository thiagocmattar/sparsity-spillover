#!/usr/bin/env bash
set -euo pipefail
source /opt/sparsity-gpu/activate.sh
RUN=$(cd "$(dirname "$0")/.." && pwd)
export MAX_JOBS=2
exec python -u "$RUN/$@"
