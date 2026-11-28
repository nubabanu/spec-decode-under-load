#!/usr/bin/env bash
# Runs as root at the deadline (started by systemd-run in guard.sh).
# Ends the benchmark, then asks the Nebius API to stop this VM.
# The disk stays, so the results can still be copied after a start in the console.

LOG=/var/log/bench-guard.log
GUARD_DIR=/var/tmp/bench-guard
echo "$(date -u '+%F %T UTC') deadline reached" >>"$LOG"
pkill -f "sdload.runner" || true
pkill -f "vllm serve" || true
sync

ID=$(cat "$GUARD_DIR/instance_id" 2>/dev/null || curl -s --max-time 5 -H "Metadata: true" http://metadata.nebius.internal/v1/instance-data/id)
USER_NAME=$(cat "$GUARD_DIR/user" 2>/dev/null || echo root)
if [ -n "$ID" ]; then
  for candidate in "$(command -v nebius 2>/dev/null)" /usr/local/bin/nebius /usr/bin/nebius "/home/$USER_NAME/.nebius/bin/nebius"; do
    [ -n "$candidate" ] && [ -x "$candidate" ] || continue
    # The login user first: the CLI keeps its settings per user.
    if runuser -u "$USER_NAME" -- "$candidate" compute instance stop --id "$ID" >>"$LOG" 2>&1 ||
      "$candidate" compute instance stop --id "$ID" >>"$LOG" 2>&1; then
      echo "$(date -u '+%F %T UTC') stop requested through the API" >>"$LOG"
      exit 0
    fi
  done
fi
echo "$(date -u '+%F %T UTC') self-stop failed; halting the guest. Nebius keeps billing until the VM is stopped or deleted in the console." >>"$LOG"
shutdown -h now
