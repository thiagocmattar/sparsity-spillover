set -eu
control=/workspace/run074-control
nohup setsid bash -c '
cd /workspace/sparsity-spillover
/workspace/run074-venv/bin/python runs/074-2026-10-13-pythia14m-t2-ph-p2-lambda10/15_transfer.py seal --worker t2-ph-ol1-kappa-0-lambda-10 --tag 001
code=$?
printf "%s\n" "$code" > /workspace/run074-control/seal-t2-ph-ol1-kappa-0-lambda-10-001.exit
' > "$control/seal-t2-ph-ol1-kappa-0-lambda-10-001.log" 2>&1 < /dev/null &
nohup setsid bash -c '
cd /workspace/sparsity-spillover
/workspace/run074-venv/bin/python runs/074-2026-10-13-pythia14m-t2-ph-p2-lambda10/15_transfer.py seal --worker t2-ph-l1n-kappa-0-lambda-10 --tag 001
code=$?
printf "%s\n" "$code" > /workspace/run074-control/seal-t2-ph-l1n-kappa-0-lambda-10-001.exit
' > "$control/seal-t2-ph-l1n-kappa-0-lambda-10-001.log" 2>&1 < /dev/null &
printf 'Ph sealed-transfer processes launched\n'
