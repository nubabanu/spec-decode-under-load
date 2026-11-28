#!/usr/bin/env bash
# The whole pipeline on any machine without a GPU: made-up data, the mock engine,
# the same runner, scoring, tables and charts. Numbers from it mean nothing.
#     bash run/dry_run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/dry-run}
PYTHON=${PYTHON:-python}
rm -rf "$OUT"
"$PYTHON" -m sdload.fixtures "$OUT/data"
ENGINE=mock PYTHON="$PYTHON" RESULTS="$OUT/results" DATA="$OUT/data" TIERS=core,extra \
  BUDGET_MINUTES=${BUDGET_MINUTES:-60} RESERVE_MINUTES=1 MOCK_TIME_SCALE=${MOCK_TIME_SCALE:-0.05} \
  PRICE_PER_HOUR=5.355 CURRENCY=USD bash run/run_all.sh

# The dry run passes only if every run of the matrix produced a valid result file.
"$PYTHON" - "$OUT/results" <<'PY'
import json, sys
from pathlib import Path
from sdload import matrix
from sdload.schema import validate_run
results = Path(sys.argv[1])
expected = [matrix.run_id(c, w, n) for c in matrix.full_matrix(["core", "extra"]) for w, n in c.runs]
missing = [r for r in expected if not (results / "runs" / f"{r}.json").exists()]
for path in (results / "runs").glob("*.json"):
    validate_run(json.loads(path.read_text(encoding="utf-8")))
report = results / "report"
needed = ["tables.md", "summary.json", "runs.csv", "speedup.svg", "throughput.svg", "acceptance.svg"]
absent = [n for n in needed if not (report / n).exists()]
if missing or absent:
    sys.exit(f"dry run incomplete: missing runs {missing[:5]} ({len(missing)}), missing report files {absent}")
print(f"dry run complete: {len(expected)} runs, report in {report}")
PY
