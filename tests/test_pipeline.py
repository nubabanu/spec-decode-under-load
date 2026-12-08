# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Runner, scoring and analysis end to end on the mock engine, with a small part of the matrix."""

import json
from pathlib import Path

import pytest

from sdload import analyze, runner, score
from sdload.schema import validate_run


def test_runner_score_analyze(tmp_path: Path, data_dir: Path) -> None:
    results = tmp_path / "results"
    common = [
        "--engine",
        "mock",
        "--results",
        str(results),
        "--data",
        str(data_dir),
        "--budget-minutes",
        "30",
        "--reserve-minutes",
        "0",
        "--limit",
        "6",
        "--mock-time-scale",
        "0.02",
    ]
    runner.main([*common, "--only", "bf16-none,bf16-ngram-k3,bf16-none-repeat", "--tiers", "core,extra"])
    runs = sorted((results / "runs").glob("*.json"))
    assert len(runs) == 8 + 8 + 3
    for path in runs:
        validate_run(json.loads(path.read_text(encoding="utf-8")))
    server = json.loads((results / "servers" / "bf16-ngram-k3.json").read_text(encoding="utf-8"))
    assert server["status"] == "ok" and server["kv_cache_tokens"] == 123456
    assert (results / "diagnose" / "bf16-none-repeat.json").exists()

    # A second start repeats nothing.
    before = {p.name: p.stat().st_mtime for p in runs}
    runner.main([*common, "--only", "bf16-none", "--tiers", "core"])
    assert {p.name: p.stat().st_mtime for p in sorted((results / "runs").glob("*.json"))} == before

    spider_runs = len([p for p in runs if "__spider__" in p.name])
    assert score.score_runs(results, data_dir / "spider") == spider_runs
    assert score.score_runs(results, data_dir / "spider") == 0  # already scored

    out = tmp_path / "report"
    analyze.main([str(results), "--out", str(out), "--price-per-hour", "5.355"])
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    row = summary["rows"]["bf16-ngram-k3__spider__c1"]
    assert row["speedup"] is not None and row["acceptance_rate"] is not None and "exec_correct" in row
    assert row["cost_per_million_tokens"] > 0
    lossless = [c for c in summary["comparisons"] if c["kind"] == "speculation vs baseline"]
    assert lossless and all(c["identical"] == c["compared"] for c in lossless)
    tables = (out / "tables.md").read_text(encoding="utf-8")
    assert "MOCK ENGINE" in tables and "Where speculation stops paying" in tables
    assert (out / "speedup.svg").read_text(encoding="utf-8").startswith("<svg")


def test_a_tight_budget_skips_work(tmp_path: Path, data_dir: Path) -> None:
    results = tmp_path / "results"
    runner.main(
        [
            "--engine",
            "mock",
            "--results",
            str(results),
            "--data",
            str(data_dir),
            "--budget-minutes",
            "5",
            "--reserve-minutes",
            "4",
            "--limit",
            "4",
            "--only",
            "bf16-none",
            "--tiers",
            "core",
        ]
    )
    assert not list((results / "runs").glob("*.json"))
    events = [json.loads(line) for line in (results / "timeline.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e.get("status") == "skipped" and e.get("reason") == "budget" for e in events)


def test_list_prints_a_plan(capsys: pytest.CaptureFixture[str]) -> None:
    runner.main(["--list", "--tiers", "core"])
    out = capsys.readouterr().out
    assert "bf16-none" in out and "total" in out
