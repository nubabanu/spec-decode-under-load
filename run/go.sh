#!/usr/bin/env bash
# Setup, then the whole matrix, one after the other. push.sh starts this in tmux on the VM,
# so it keeps running when the SSH connection drops.
cd "$(dirname "$0")/.." || exit 1
set -o pipefail  # a failed setup must not hide behind tee
mkdir -p results
if bash run/setup.sh 2>&1 | tee -a results/setup.log; then
  bash run/run_all.sh
else
  echo "setup failed, see results/setup.log. Nothing was measured. Fix it or delete the VM."
fi
