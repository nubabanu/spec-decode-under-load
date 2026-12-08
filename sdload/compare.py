# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Compare the outputs of two runs, request by request and token by token."""

from collections.abc import Sequence
from typing import Any


def first_divergence(a: Sequence[Any], b: Sequence[Any]) -> int | None:
    """The first position where two sequences differ, or None if they are equal.

    If one sequence is a prefix of the other, the answer is the length of the shorter one.
    """
    for position, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return position
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def _sequence(record: dict[str, Any], use_tokens: bool) -> Sequence[Any]:
    seq: Sequence[Any] = record["token_ids"] if use_tokens else record["text"]
    return seq


def match_key(record: dict[str, Any]) -> str:
    """The first copy of a prompt (#r0) matches the same prompt in a run without copies."""
    return str(record["item_id"] if record["id"].endswith("#r0") else record["id"])


def compare_runs(run_a: dict[str, Any], run_b: dict[str, Any]) -> dict[str, Any]:
    """Match the requests of two runs by id and compare their outputs.

    Token ids are compared when both runs have them, the text otherwise.
    Requests that failed in either run are counted apart and not compared.
    """
    a_by_id = {match_key(r): r for r in run_a["requests"]}
    b_by_id = {match_key(r): r for r in run_b["requests"]}
    common = [i for i in a_by_id if i in b_by_id]
    failed = [i for i in common if a_by_id[i]["error"] or b_by_id[i]["error"]]
    usable = [i for i in common if i not in set(failed)]
    use_tokens = bool(usable) and all(
        a_by_id[i]["token_ids"] is not None and b_by_id[i]["token_ids"] is not None for i in usable
    )
    divergences = []
    same_text = 0
    for request_id in usable:
        a, b = a_by_id[request_id], b_by_id[request_id]
        if a["text"] == b["text"]:
            same_text += 1
        position = first_divergence(_sequence(a, use_tokens), _sequence(b, use_tokens))
        if position is not None:
            divergences.append(
                {
                    "id": request_id,
                    "position": position,
                    "length_a": len(_sequence(a, use_tokens)),
                    "length_b": len(_sequence(b, use_tokens)),
                    "token_a": a["token_ids"][position] if use_tokens and position < len(a["token_ids"]) else None,
                    "token_b": b["token_ids"][position] if use_tokens and position < len(b["token_ids"]) else None,
                }
            )
    return {
        "a": run_a["run_id"],
        "b": run_b["run_id"],
        "unit": "tokens" if use_tokens else "text",
        "compared": len(usable),
        "identical": len(usable) - len(divergences),
        "identical_text": same_text,
        "failed": len(failed),
        "only_in_a": len(a_by_id) - len(common),
        "only_in_b": len(b_by_id) - len(common),
        "divergences": divergences,
    }


def repeats_agree(run: dict[str, Any]) -> dict[str, int]:
    """Within one run, do the copies of the same prompt (#r0, #r1, ...) give the same output?"""
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in run["requests"]:
        if record["error"]:
            continue
        groups.setdefault(record["item_id"], []).append(record)
    repeated = {key: group for key, group in groups.items() if len(group) > 1}
    disagree = 0
    for group in repeated.values():
        first = group[0]
        key = "token_ids" if first["token_ids"] is not None else "text"
        if any(other[key] != first[key] for other in group[1:]):
            disagree += 1
    return {"prompts_with_copies": len(repeated), "prompts_whose_copies_differ": disagree}
