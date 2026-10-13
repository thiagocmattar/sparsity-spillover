set -e
control=/workspace/run073-control
run=/workspace/sparsity-spillover/runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda
if test -f "$control/seal-p22-001.pid"; then printf '%s\n' 'seal already launched'; exit 0; fi
nohup setsid bash -c '/workspace/run073-venv/bin/python /workspace/sparsity-spillover/runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda/15_transfer.py seal --worker t2-p2-kappa-0-lambda-2 --tag 001; code=$?; printf "%s\n" "$code" > /workspace/run073-control/seal-p22-001.exit' > "$control/seal-p22-001.log" 2>&1 < /dev/null &
echo "$!" > "$control/seal-p22-001.pid"
printf '%s\n' 'sealed-worker verification/archive launched independently of training'
