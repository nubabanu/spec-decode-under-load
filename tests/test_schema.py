# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import copy
from collections.abc import Callable
from typing import Any

import pytest

from sdload.schema import SchemaError, validate_run

GOOD: dict[str, Any] = {
    "schema_version": 1,
    "run_id": "bf16-none__spider__c1",
    "engine": "vllm",
    "server": {"name": "bf16-none", "precision": "bf16", "method": "none", "num_speculative_tokens": 0},
    "workload": {"name": "spider", "max_tokens": 256, "prompts": 1},
    "concurrency": 1,
    "started_at": "2026-11-28T10:00:00Z",
    "wall_seconds": 1.5,
    "requests": [
        {
            "id": "spider-0000",
            "item_id": "spider-0000",
            "ttft": 0.1,
            "latency": 1.2,
            "t_start": 0.0,
            "t_end": 1.2,
            "chunk_times": [0.1, 0.2],
            "text": "SELECT 1",
            "token_ids": [1, 2],
            "finish_reason": "stop",
            "completion_tokens": 2,
            "error": None,
        }
    ],
    "spec_counters": None,
    "versions": {"vllm": "0.33.0"},
}


def test_good_document_passes() -> None:
    assert validate_run(copy.deepcopy(GOOD)) is not None


def mutated(change: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
    document = copy.deepcopy(GOOD)
    change(document)
    return document


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.pop("requests"),
        lambda d: d.update(schema_version=2),
        lambda d: d.update(engine="sglang"),
        lambda d: d["server"].update(method="medusa"),
        lambda d: d.update(concurrency=0),
        lambda d: d.update(requests=[]),
        lambda d: d.update(wall_seconds="fast"),
        lambda d: d.update(concurrency=True),
        lambda d: d["requests"].append(copy.deepcopy(d["requests"][0])),
        lambda d: d["requests"][0].update(completion_tokens=3),
        lambda d: d["requests"][0].update(t_end=-1.0),
        lambda d: d.update(
            spec_counters={
                "num_drafts": 1,
                "num_draft_tokens": 3,
                "num_accepted_tokens": 4,
                "accepted_per_position": [],
            }
        ),
        lambda d: d.update(spec_counters={"num_drafts": 1}),
    ],
)
def test_broken_documents_fail(change: Callable[[dict[str, Any]], Any]) -> None:
    with pytest.raises(SchemaError):
        validate_run(mutated(change))


def test_int_where_float_expected_is_fine() -> None:
    assert validate_run(mutated(lambda d: d.update(wall_seconds=2)))
