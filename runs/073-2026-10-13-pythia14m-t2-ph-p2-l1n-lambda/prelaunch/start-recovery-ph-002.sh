set -e
control=/workspace/run073-recovery-control-002
mkdir -p "$control"
test ! -e "$control/ph.pid"
nohup setsid bash -c '
set -e
cd /workspace/sparsity-spillover
control=/workspace/run073-recovery-control-002
trap '\''code=$?; printf "%s\n" "$code" > "$control/ph.exit"'\'' EXIT
seconds=$(python3 -c "import time; print(max(1,int(1791923273.163-time.time())))")
timeout --signal=TERM "$seconds" env CUDA_VISIBLE_DEVICES=0 /workspace/run073-venv/bin/python -u runs/073-2026-10-13-pythia14m-t2-ph-p2-l1n-lambda/24_recover_training.py --recipe ph --step 712
' > "$control/ph.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$control/ph.pid"
cat "$control/ph.pid"
