set -eu
curl -fsSL https://github.com/runpod/runpodctl/releases/download/v2.12.0/runpodctl-linux-amd64 -o /workspace/run032-runpodctl
printf '%s\n' 'f273555b935963925e696e95f36a883ca68c5c845efc893db9f8f701749c8474  /workspace/run032-runpodctl' | sha256sum -c -
chmod 700 /workspace/run032-runpodctl
/workspace/run032-runpodctl send --help
/workspace/run032-runpodctl receive --help
