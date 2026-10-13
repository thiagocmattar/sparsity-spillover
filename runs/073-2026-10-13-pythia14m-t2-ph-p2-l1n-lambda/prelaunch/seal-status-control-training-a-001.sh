set -e
date -u +%Y-%m-%dT%H:%M:%SZ
if test -f /workspace/run073-control/seal-control-training-a-001.exit; then cat /workspace/run073-control/seal-control-training-a-001.exit; fi
tail -n 6 /workspace/run073-control/seal-control-training-a-001.log
receipt=/workspace/sparsity-spillover/runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda/transfer/control-training-a-001.tar.receipt.json
if test -f "$receipt"; then cat "$receipt"; fi
