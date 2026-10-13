set -e
date -u +%Y-%m-%dT%H:%M:%SZ
ps -eo pid,ppid,stat,etime,pcpu,wchan:28,args --forest
for pid in 1454 1455; do
    printf 'PID %s\n' "$pid"
    cat "/proc/$pid/wchan"
    ls -l "/proc/$pid/fd" | tail -n 10
done
