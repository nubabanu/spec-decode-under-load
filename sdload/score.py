# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Score every Spider run by execution accuracy and write one score file per run.

    python -m sdload.score results/h100 data/spider

The same SQL on the same database is run only once, so scoring many runs
that mostly agree is fast.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from sdload.sql import check_answer, extract_sql


def score_runs(results: Path, spider_dir: Path) -> int:
    workload = json.loads((results / "workloads" / "spider.json").read_text(encoding="utf-8"))
    items = {item["id"]: item for item in workload["items"]}
    cache: dict[tuple[str, str, str], tuple[bool, str]] = {}
    scored = 0
    for path in sorted((results / "runs").glob("*__spider__*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        out = results / "scores" / f"{run['run_id']}.json"
        if out.exists():
            continue
        correct, notes = {}, {}
        for record in run["requests"]:
            item = items[record["item_id"]]
            db_id, gold = item["meta"]["db_id"], item["meta"]["gold_sql"]
            predicted = extract_sql(record["text"]) if not record["error"] else ""
            key = (db_id, gold, predicted)
            if key not in cache:
                db_path = spider_dir / "database" / db_id / f"{db_id}.sqlite"
                try:
                    cache[key] = check_answer(db_path, predicted, gold)
                except sqlite3.Error as error:  # the reference query itself failed
                    cache[key] = (False, f"reference failed: {error}")
            correct[record["id"]], note = cache[key]
            if note:
                notes[record["id"]] = note
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"run_id": run["run_id"], "correct": correct, "notes": notes}), encoding="utf-8")
        scored += 1
        print(f"{run['run_id']}: {sum(correct.values())}/{len(correct)} correct")
    return scored


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("spider_dir", type=Path)
    args = parser.parse_args(argv)
    count = score_runs(args.results, args.spider_dir)
    print(f"scored {count} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
