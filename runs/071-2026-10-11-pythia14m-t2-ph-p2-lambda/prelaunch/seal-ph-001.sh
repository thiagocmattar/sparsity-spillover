set -e
run=/workspace/sparsity-spillover/runs/071-2026-10-11-pythia14m-t2-ph-p2-lambda
for worker in t2-ph-kappa-0-lambda-2 t2-ph-kappa-0-lambda-1p5 t2-ph-kappa-0-lambda-5; do
  test ! -e "$run/transfer/$worker-001.tar.gz"
  nohup setsid /workspace/run071-venv/bin/python -u "$run/15_transfer.py" seal --worker "$worker" --tag 001 > "/workspace/run071-control/seal-$worker-001.log" 2>&1 < /dev/null &
  echo $! > "/workspace/run071-control/seal-$worker-001.pid"
  echo "Sealing $worker"
done
