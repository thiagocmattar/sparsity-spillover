set -e
control=/workspace/run073-recovery-control-002
mkdir -p "$control"
test ! -e "$control/p2.pid"
nohup setsid bash -c '
set -e
cd /workspace/sparsity-spillover
control=/workspace/run073-recovery-control-002
trap '\''code=$?; printf "%s\n" "$code" > "$control/p2.exit"'\'' EXIT
seconds=$(python3 -c "import time; print(max(1,int(1791925908.050-time.time())))")
timeout --signal=TERM "$seconds" env CUDA_VISIBLE_DEVICES=1 /workspace/run073-venv/bin/python -u runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda/24_recover_training.py --recipe p2 --step 512
' > "$control/p2.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$control/p2.pid"
cat "$control/p2.pid"
