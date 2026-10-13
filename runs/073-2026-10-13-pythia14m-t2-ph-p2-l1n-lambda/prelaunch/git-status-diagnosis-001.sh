set -e
date -u +%Y-%m-%dT%H:%M:%SZ
cd /workspace/sparsity-spillover
ls -lh .git/index .git/index.lock 2>/dev/null || true
git config --get core.sparseCheckout || true
git config --get index.sparse || true
git ls-files | wc -l
ps -p 1454,1455,1574,1576 -o pid,ppid,stat,etime,pcpu,wchan:28,args
for log in /workspace/run073-control/training-*.log; do
    if test -f "$log"; then tail -n 4 "$log"; fi
done
