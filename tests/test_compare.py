# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

from typing import Any

from sdload.compare import compare_runs, first_divergence, repeats_agree


def record(
    request_id: str,
    tokens: list[int] | None,
    text: str | None = None,
    error: str | None = None,
    item_id: str | None = None,
) -> dict[str, Any]:
    return {
        "id": request_id,
        "item_id": item_id or request_id.split("#", maxsplit=1)[0],
        "token_ids": tokens,
        "text": text if text is not None else " ".join(map(str, tokens or [])),
        "error": error,
    }


def run(run_id: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    return {"run_id": run_id, "requests": records}


def test_first_divergence() -> None:
    assert first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert first_divergence([1, 2, 3], [1, 9, 3]) == 1
    assert first_divergence([1, 2], [1, 2, 3]) == 2
    assert first_divergence([], []) is None


def test_identical_runs() -> None:
    a = run("a", [record("q1", [1, 2]), record("q2", [3])])
    result = compare_runs(a, run("b", [record("q1", [1, 2]), record("q2", [3])]))
    assert result["unit"] == "tokens" and result["compared"] == 2 and result["identical"] == 2


def test_a_split_is_found_with_its_tokens() -> None:
    a = run("a", [record("q1", [1, 2, 3, 4])])
    b = run("b", [record("q1", [1, 2, 7, 8])])
    result = compare_runs(a, b)
    assert result["identical"] == 0
    assert result["divergences"][0] == {
        "id": "q1",
        "position": 2,
        "length_a": 4,
        "length_b": 4,
        "token_a": 3,
        "token_b": 7,
    }


def test_same_text_from_other_tokens_is_still_a_split() -> None:
    a = run("a", [record("q1", [1, 2], text="ab")])
    b = run("b", [record("q1", [12], text="ab")])
    result = compare_runs(a, b)
    assert result["identical"] == 0 and result["identical_text"] == 1


def test_text_is_used_without_token_ids() -> None:
    a = run("a", [record("q1", None, text="SELECT 1")])
    b = run("b", [record("q1", None, text="SELECT 2")])
    result = compare_runs(a, b)
    assert result["unit"] == "text" and result["divergences"][0]["position"] == 7


def test_failed_and_missing_requests_are_not_compared() -> None:
    a = run("a", [record("q1", [1]), record("q2", [2], error="timeout"), record("q3", [3])])
    b = run("b", [record("q1", [1]), record("q2", [2])])
    result = compare_runs(a, b)
    assert result["compared"] == 1 and result["failed"] == 1 and result["only_in_a"] == 1


def test_first_copy_matches_a_run_without_copies() -> None:
    single = run("a", [record("q1", [1, 2])])
    copies = run("b", [record("q1#r0", [1, 2], item_id="q1"), record("q1#r1", [1, 3], item_id="q1")])
    result = compare_runs(single, copies)
    assert result["compared"] == 1 and result["identical"] == 1
    assert repeats_agree(copies) == {"prompts_with_copies": 1, "prompts_whose_copies_differ": 1}
