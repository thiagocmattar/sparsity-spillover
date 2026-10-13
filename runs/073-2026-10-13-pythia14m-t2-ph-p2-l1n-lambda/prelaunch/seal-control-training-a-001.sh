set -e
control=/workspace/run073-control
if test -f "$control/seal-control-training-a-001.pid"; then printf '%s\n' 'control seal already launched'; exit 0; fi
nohup setsid bash -c '/workspace/run073-venv/bin/python /workspace/sparsity-spillover/runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda/15_transfer.py seal-control --role training-a --tag 001; code=$?; printf "%s\n" "$code" > /workspace/run073-control/seal-control-training-a-001.exit' > "$control/seal-control-training-a-001.log" 2>&1 < /dev/null &
echo "$!" > "$control/seal-control-training-a-001.pid"
printf '%s\n' 'terminal pipeline controls archive launched'
