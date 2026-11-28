# shellcheck shell=bash
# The budget guard. Sourced by setup.sh and run_all.sh on the GPU machine.
#
# The deadline counts from the moment the VM booted, because billing starts then.
# At the deadline the VM stops itself through the Nebius API (guard_fire.sh).
# That only works if a service account with the role compute.instance-power-operator
# is attached to the VM (see the plan). Without it, the VM cannot stop itself.
#
# A shutdown from inside the VM does NOT stop billing on Nebius. Their docs say that
# Compute treats it as a failure, restarts the VM and keeps charging. The
# `shutdown -h` scheduled below is only a backstop that ends the work; the money
# stops when the VM is stopped by the API or deleted in the console.

GUARD_DIR=/var/tmp/bench-guard

guard_deadline() {
  cat "$GUARD_DIR/deadline"
}

nebius_cli() {
  for candidate in "$(command -v nebius 2>/dev/null)" /usr/local/bin/nebius /usr/bin/nebius "$HOME/.nebius/bin/nebius"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

instance_id() {
  curl -s --max-time 5 -H "Metadata: true" http://metadata.nebius.internal/v1/instance-data/id || true
}

arm_guard() {
  local minutes=$1
  sudo mkdir -p "$GUARD_DIR"
  sudo chmod 777 "$GUARD_DIR"
  if [ -f "$GUARD_DIR/deadline" ]; then
    echo "budget guard already armed: deadline $(date -d "@$(guard_deadline)" '+%H:%M %Z')"
    return 0
  fi
  local boot now deadline left
  boot=$(date -d "$(uptime -s)" +%s)
  now=$(date +%s)
  deadline=$((boot + minutes * 60))
  left=$(((deadline - now) / 60))
  if [ "$left" -lt 10 ]; then
    echo "only $left minutes left of a budget of $minutes minutes since boot; not starting"
    exit 1
  fi
  echo "$deadline" >"$GUARD_DIR/deadline"
  echo "$USER" >"$GUARD_DIR/user"
  local repo
  repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
  # 1. At the deadline: stop the benchmark, then stop the VM through the Nebius API.
  sudo systemd-run --unit=bench-guard --on-active="${left}m" /bin/bash "$repo/run/guard_fire.sh" >/dev/null
  # 2. Five minutes later, as a backstop: halt the guest. On Nebius this ends the work but not the billing.
  sudo shutdown -h "+$((left + 5))" >/dev/null 2>&1
  echo "budget guard armed: $minutes minutes since boot, deadline $(date -d "@$deadline" '+%H:%M %Z'), $left minutes from now"

  local cli id
  id=$(instance_id)
  if cli=$(nebius_cli) && [ -n "$id" ] && "$cli" iam whoami >/dev/null 2>&1; then
    echo "SELF-STOP ARMED: at the deadline this VM ($id) stops itself through the Nebius API."
    echo "$id" >"$GUARD_DIR/instance_id"
  else
    echo "SELF-STOP NOT AVAILABLE (no service account on this VM, or no nebius CLI)."
    echo "The VM keeps costing money until you stop or delete it in the console."
    echo "Set a phone alarm for $(date -d "@$deadline" '+%H:%M %Z')."
  fi
}
