set -e
run=/workspace/sparsity-spillover/runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda
date -u
for path in "$run"/transfer/*.tar.gz; do test ! -f "$path" || stat -c '%n %s bytes' "$path"; done
for path in "$run"/transfer/*.receipt.json; do test ! -f "$path" || cat "$path"; done
for path in /workspace/run071-control/seal-*.log; do test ! -f "$path" || { basename "$path"; tail -n 2 "$path"; }; done
