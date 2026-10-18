set -eu
mkdir -p /opt/run032-cache-parent /workspace/sparsity-spillover/data/tokenized
if test ! -e /workspace/sparsity-spillover/data/tokenized/minipile-pythia-14m-full; then
  mkdir -p /opt/run032-cache-parent/minipile-pythia-14m-full
  ln -s /opt/run032-cache-parent/minipile-pythia-14m-full /workspace/sparsity-spillover/data/tokenized/minipile-pythia-14m-full
fi
readlink -f /workspace/sparsity-spillover/data/tokenized/minipile-pythia-14m-full
