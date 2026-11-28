#!/usr/bin/env bash
# On your PC (Git Bash): copy this repository to the VM and start setup and the matrix there.
#     bash run/push.sh <user> <ip>
# The run goes on in a tmux session called "bench" on the VM. Watch it with run/watch.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
USER_NAME=${1:?usage: bash run/push.sh <user> <ip>}
IP=${2:?usage: bash run/push.sh <user> <ip>}
KEY=${KEY:-$HOME/.ssh/nebius_bench}
SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=accept-new "$USER_NAME@$IP")

# Only what git tracks, at the current commit.
ARCHIVE=$(mktemp -d)/spec-decode-under-load.tgz
git archive --format=tar.gz -o "$ARCHIVE" HEAD
scp -i "$KEY" -o StrictHostKeyChecking=accept-new "$ARCHIVE" "$USER_NAME@$IP:spec-decode-under-load.tgz"
"${SSH[@]}" 'mkdir -p spec-decode-under-load && tar xzf spec-decode-under-load.tgz -C spec-decode-under-load'
echo "code copied, commit $(git rev-parse --short HEAD)"

if [ "${START:-1}" = 1 ]; then
  "${SSH[@]}" "cd spec-decode-under-load && mkdir -p results && (command -v tmux >/dev/null || sudo apt-get install -y -qq tmux >/dev/null) && \
    tmux new-session -d -s bench 'BUDGET_MINUTES=${BUDGET_MINUTES:-300} PRICE_PER_HOUR=${PRICE_PER_HOUR:-} CURRENCY=${CURRENCY:-USD} bash run/go.sh 2>&1 | tee -a results/go.log'"
  echo "started in tmux session 'bench' on the VM. Watch: bash run/watch.sh $USER_NAME $IP"
fi
