#!/usr/bin/env bash
# Run the whole matrix and write the results. On the VM, after setup.sh:
#     bash run/run_all.sh
# Settings (environment variables):
#     BUDGET_MINUTES=300   minutes from boot until the guard stops the VM
#     RESERVE_MINUTES=20   no new step starts if it would end inside this window before the deadline
#     TIERS=core,extra     add ,gated for the optional Llama runs (needs GATED=1 in setup)
#     PRICE_PER_HOUR=      what one GPU hour costs you, taxes included, for the cost table
#     CURRENCY=USD
# The dry run uses ENGINE=mock, DATA, RESULTS, LIMIT and MOCK_TIME_SCALE (see dry_run.sh).
# Safe to start again: finished runs are kept and not repeated.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

ENGINE=${ENGINE:-vllm}
RESULTS=${RESULTS:-results/h100}
DATA=${DATA:-data}
TIERS=${TIERS:-core,extra}
BUDGET_MINUTES=${BUDGET_MINUTES:-300}
RESERVE_MINUTES=${RESERVE_MINUTES:-20}
PRICE_PER_HOUR=${PRICE_PER_HOUR:-}
CURRENCY=${CURRENCY:-USD}
PYTHON=${PYTHON:-python}
mkdir -p "$RESULTS"

GPU_LOG_PID=
if [ "$ENGINE" = vllm ]; then
  # shellcheck disable=SC1091
  . .venv-gpu/bin/activate
  # shellcheck source=run/guard.sh
  . run/guard.sh
  arm_guard "$BUDGET_MINUTES"
  DEADLINE=$(guard_deadline)
  # GPU memory, use, power and clock every 2 seconds, in UTC.
  TZ=UTC nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu,clocks.sm \
    --format=csv,noheader -l 2 >>"$RESULTS/gpu_log.csv" &
  GPU_LOG_PID=$!
else
  DEADLINE=$(($(date +%s) + BUDGET_MINUTES * 60))
  [ -f "$RESULTS/env.json" ] || "$PYTHON" -m sdload.envinfo "$RESULTS/env.json" --mock
fi

echo "=== $(date '+%H:%M:%S') the plan, with estimated minutes per step:"
"$PYTHON" -m sdload.runner --list --tiers "$TIERS"
echo "=== deadline $(date -d "@$DEADLINE" '+%H:%M %Z' 2>/dev/null || echo "$DEADLINE")"

LIMIT_ARGS=()
[ -n "${LIMIT:-}" ] && LIMIT_ARGS=(--limit "$LIMIT")
"$PYTHON" -m sdload.runner --engine "$ENGINE" --results "$RESULTS" --data "$DATA" --tiers "$TIERS" \
  --deadline-epoch "$DEADLINE" --reserve-minutes "$RESERVE_MINUTES" \
  --mock-time-scale "${MOCK_TIME_SCALE:-0.2}" "${LIMIT_ARGS[@]}" 2>&1 | tee -a "$RESULTS/runner.log"

echo "=== $(date '+%H:%M:%S') scoring Spider answers (about 1 min)"
"$PYTHON" -m sdload.score "$RESULTS" "$DATA/spider" | tail -3

echo "=== $(date '+%H:%M:%S') tables and charts"
PRICE_ARGS=()
[ -n "$PRICE_PER_HOUR" ] && PRICE_ARGS=(--price-per-hour "$PRICE_PER_HOUR" --currency "$CURRENCY")
"$PYTHON" -m sdload.analyze "$RESULTS" --out "$RESULTS/report" "${PRICE_ARGS[@]}"

[ -n "$GPU_LOG_PID" ] && kill "$GPU_LOG_PID" 2>/dev/null
# One file to copy home. The workloads hold Spider and MT-Bench text and stay on the VM.
tar czf "$RESULTS.tgz" --exclude="workloads" "$RESULTS"
echo
echo "=== $(date '+%H:%M:%S') DONE. Results: $RESULTS.tgz ($(du -h "$RESULTS.tgz" | cut -f1))"
if [ "$ENGINE" = vllm ]; then
  echo "Now, on your PC: bash run/collect.sh <user> <ip>"
  echo "Then delete the VM in the Nebius console. The deadline is $(date -d "@$DEADLINE" '+%H:%M %Z')."
fi
