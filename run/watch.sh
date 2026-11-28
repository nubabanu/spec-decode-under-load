#!/usr/bin/env bash
# On your PC: follow the log of the run on the VM. Ctrl+C leaves; the run goes on.
#     bash run/watch.sh <user> <ip>
USER_NAME=${1:?usage: bash run/watch.sh <user> <ip>}
IP=${2:?usage: bash run/watch.sh <user> <ip>}
KEY=${KEY:-$HOME/.ssh/nebius_bench}
ssh -i "$KEY" -o StrictHostKeyChecking=accept-new "$USER_NAME@$IP" \
  'cat /var/tmp/bench-guard/deadline 2>/dev/null | xargs -I{} date -d @{} "+deadline %H:%M %Z"; tail -n 40 -F spec-decode-under-load/results/go.log'
