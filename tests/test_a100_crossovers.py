# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Crossovers from the committed A100 runs stay per cell.

Measured loads are 1, 8, 32, and 128. About 112 is the interpolated crossover
for one cell only.
"""

from pathlib import Path
from typing import Any

import pytest

from sdload.analyze import (
    _throughput_ahead_latency_behind,
    cell_name,
    crossover_report,
    format_paired_speedup,
    write_tables,
)

ROOT = Path(__file__).resolve().parent.parent
A100 = ROOT / "results" / "a100"


def test_a100_crossovers_are_labeled_per_cell() -> None:
    report = crossover_report(A100)
    by_cell = {(row["config"], row["workload"]): row for row in report}
    assert len(by_cell) == len(report)

    eagle3 = by_cell[("bf16-eagle3-k3", "mtbench")]
    assert eagle3["loads"] == [1, 8, 32, 128]
    assert eagle3["stops_paying_at"] == pytest.approx(112, abs=1)
    assert eagle3["stops_paying_at"] not in eagle3["loads"]
    assert eagle3["cell"] == "Qwen3-8B BF16, EAGLE-3, 3 draft tokens, MT-Bench"
    assert eagle3["label"] == "Qwen3-8B BF16, EAGLE-3, 3 draft tokens, MT-Bench: about 112 in flight"
    assert sum("about 112 in flight" in row["label"] for row in report) == 1

    fp8 = by_cell[("fp8-eagle3-k3", "mtbench")]
    assert fp8["stops_paying_at"] is not None
    assert fp8["stops_paying_at"] < eagle3["stops_paying_at"]

    one_draft = by_cell[("bf16-eagle3-k1", "mtbench")]
    assert one_draft["loads"][-1] == 128
    assert one_draft["speedups"][-1] > 1
    assert one_draft["stops_paying_at"] is None
    assert one_draft["label"] == "Qwen3-8B BF16, EAGLE-3, 1 draft token, MT-Bench: still ahead at 128"

    drafts = [row for row in report if "draft_model" in row["config"]]
    assert drafts
    for row in drafts:
        assert all(speed <= 1 for speed in row["speedups"])
        assert row["label"].endswith(": never ahead")
        assert "Qwen3-0.6B draft" in row["cell"]


def test_llama_head_configs_have_distinct_cell_names() -> None:
    lk = cell_name(
        {
            "config": "llama-eagle3-lk-k7",
            "family": "llama",
            "precision": "bf16",
            "method": "eagle3",
            "k": 7,
            "workload": "mtbench",
            "batch_invariant": False,
        }
    )
    orig = cell_name(
        {
            "config": "llama-eagle3-orig-k7",
            "family": "llama",
            "precision": "bf16",
            "method": "eagle3",
            "k": 7,
            "workload": "mtbench",
            "batch_invariant": False,
        }
    )
    assert lk == "Llama-3.1-8B BF16, EAGLE-3 (LK head), 7 draft tokens, MT-Bench"
    assert orig == "Llama-3.1-8B BF16, EAGLE-3 (original head), 7 draft tokens, MT-Bench"
    assert lk != orig


def test_write_tables_reports_measured_loads_present_in_summary(tmp_path: Path) -> None:
    summary: dict[str, Any] = {
        "engine": "vllm",
        "currency": "USD",
        "rows": {},
        "crossovers": [
            {
                "config": "llama-eagle3-lk-k7",
                "workload": "mtbench",
                "loads": [1, 32, 128],
                "speedups": [1.8, 1.3, 0.9],
                "label": "Llama-3.1-8B BF16, EAGLE-3 (LK head), 7 draft tokens, MT-Bench: about 90 in flight",
            }
        ],
        "comparisons": [],
        "diagnosis": None,
        "price_per_hour": None,
        "gpu_memory": {},
        "servers": {},
        "session": None,
    }
    write_tables(summary, tmp_path)
    text = (tmp_path / "tables.md").read_text(encoding="utf-8")
    assert "Measured loads are 1, 32 and 128." in text
    assert "Measured loads are 1, 8, 32 and 128." not in text


def test_format_paired_speedup_never_rounds_strict_side_of_one_to_one() -> None:
    assert format_paired_speedup(None) == "–"
    assert (
        format_paired_speedup({"median": 0.9959198904127671, "low": 0.991503502764091, "high": 0.999702749532909})
        == "0.9959 (0.9915 to 0.9997)"
    )
    assert format_paired_speedup({"median": 1.001429, "low": 1.001328, "high": 1.001530}) == "1.001 (1.001 to 1.002)"
    assert format_paired_speedup({"median": 0.9636, "low": 0.9523, "high": 0.9753}) == "0.96 (0.95 to 0.98)"
    assert format_paired_speedup({"median": 1.0, "low": 0.99, "high": 1.01}) == "1.00 (0.99 to 1.01)"
    assert format_paired_speedup({"median": 0.9999992, "low": 0.9999988, "high": 0.9999996}) == (
        "0.9999992 (0.9999988 to 0.9999996)"
    )
    assert format_paired_speedup({"median": 1.0000008, "low": 1.0000004, "high": 1.0000012}) == (
        "1.0000008 (1.0000004 to 1.0000012)"
    )


def test_throughput_ahead_note_excludes_slow_runs() -> None:
    summary: dict[str, Any] = {
        "rows": {
            "slow": {
                "config": "bf16-draft-k3",
                "workload": "spider",
                "concurrency": 128,
                "paired_latency_speedup": {"median": 0.78, "low": 0.75, "high": 0.81},
            }
        },
        "crossovers": [
            {
                "config": "bf16-draft-k3",
                "workload": "spider",
                "loads": [1, 128],
                "speedups": [0.9, 0.8],
                "stops_paying_at": None,
                "label": "Qwen3-8B BF16, draft model, 3 draft tokens, Spider: never ahead",
            }
        ],
    }
    assert _throughput_ahead_latency_behind(summary) == []


def test_a100_two_endpoint_crossover_and_tables_wording() -> None:
    report = crossover_report(A100)
    by_cell = {(row["config"], row["workload"]): row for row in report}

    k5_mt = by_cell[("bf16-eagle3-k5", "mtbench")]
    assert k5_mt["loads"] == [1, 128]
    assert k5_mt["two_endpoint_interpolation"] is True
    assert "two-endpoint log interpolation between 1 and 128" in k5_mt["label"]

    k3_mt = by_cell[("bf16-eagle3-k3", "mtbench")]
    assert k3_mt["two_endpoint_interpolation"] is False
    assert "two-endpoint" not in k3_mt["label"]

    tables = (A100 / "report" / "tables.md").read_text(encoding="utf-8")
    assert "| bf16-eagle3-k1 | spider | 128 | 124.2 | 926 | 1.02 | 0.9959 (0.9915 to 0.9997) |" in tables
    assert "not every cell was measured at all of them" in tables
    assert "output-token throughput speedup (not paired per-request latency)" in tables
    assert "bf16-eagle3-k1 on spider at load 128: 0.9959 (0.9915 to 0.9997)" in tables
    assert "bf16-eagle3-k3-batchinv on spider at load 128: 0.96 (0.95 to 0.98)" in tables
    assert "about 48 in flight (two-endpoint log interpolation between 1 and 128)" in tables
