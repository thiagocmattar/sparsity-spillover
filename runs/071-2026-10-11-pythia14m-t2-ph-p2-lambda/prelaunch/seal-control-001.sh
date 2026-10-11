set -e
run=/workspace/sparsity-spillover/runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda
/workspace/run071-venv/bin/python -u "$run/15_transfer.py" seal-control --role training-a --tag 001
