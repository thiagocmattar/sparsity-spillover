printf 'Run 032 encrypted transfer probe\n' > /workspace/run032-transfer-probe.txt
nohup /workspace/run032-runpodctl send /workspace/run032-transfer-probe.txt > /workspace/run032-transfer-probe.log 2>&1 < /dev/null & echo $! > /workspace/run032-transfer-probe.pid
sleep 2
head -n 6 /workspace/run032-transfer-probe.log
