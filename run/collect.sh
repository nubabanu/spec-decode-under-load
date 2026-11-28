#!/usr/bin/env bash
# On your PC: copy the results home. Run it as soon as the run says DONE,
# and again any time before the deadline if you want what is there so far.
#     bash run/collect.sh <user> <ip>
set -euo pipefail
cd "$(dirname "$0")/.."
USER_NAME=${1:?usage: bash run/collect.sh <user> <ip>}
IP=${2:?usage: bash run/collect.sh <user> <ip>}
KEY=${KEY:-$HOME/.ssh/nebius_bench}
SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=accept-new "$USER_NAME@$IP")

# Pack on the VM what exists now (also in the middle of a run), without the workload texts.
"${SSH[@]}" 'cd spec-decode-under-load && tar czf /tmp/results-h100.tgz --exclude=workloads --exclude="*.tgz" results'
scp -i "$KEY" "$USER_NAME@$IP:/tmp/results-h100.tgz" results-h100.tgz
mkdir -p results
tar xzf results-h100.tgz
echo "copied: $(du -h results-h100.tgz | cut -f1), $(find results/h100/runs -name '*.json' 2>/dev/null | wc -l) run files in results/h100/runs"
echo "When you have them all: delete the VM in the console (Compute > Virtual machines > the VM > Settings > Delete)."
