set -e
date -u +%Y-%m-%dT%H:%M:%SZ
ps -p 1454,1455 -o pid,ppid,stat,etime,pcpu,args
for log in /workspace/run073-control/training-*.log; do
    if test -f "$log"; then printf '%s\n' "$log"; tail -n 12 "$log"; fi
done
tail -n 8 /workspace/run073-control/processes.txt
if test -f /workspace/run073-control/pipeline.exit; then cat /workspace/run073-control/pipeline.exit; fi
