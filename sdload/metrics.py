# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Read vLLM's speculative-decoding counters from its Prometheus /metrics page.

Metric names as in vLLM 0.33.0 (vllm/v1/spec_decode/metrics.py):
    vllm:spec_decode_num_drafts_total
    vllm:spec_decode_num_draft_tokens_total
    vllm:spec_decode_num_accepted_tokens_total
    vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0".."k-1"}

The counters only grow, so the client reads them before and after a run and
keeps the difference.
"""

import re
from typing import Any

PREFIX = "vllm:spec_decode_"
COUNTERS = {
    "num_drafts": "vllm:spec_decode_num_drafts_total",
    "num_draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
    "num_accepted_tokens": "vllm:spec_decode_num_accepted_tokens_total",
}
PER_POSITION = "vllm:spec_decode_num_accepted_tokens_per_pos_total"
LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)")
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse_prometheus(text: str) -> list[tuple[str, dict[str, str], float]]:
    """Every sample as (name, labels, value). Comment lines are skipped."""
    samples = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = LINE.match(line)
        if not match:
            continue
        name, labels_text, value = match.groups()
        labels = dict(LABEL.findall(labels_text or ""))
        samples.append((name, labels, float(value)))
    return samples


def spec_counters(text: str) -> dict[str, Any] | None:
    """The speculative-decoding counters, summed over engines. None if the page has none."""
    found = False
    totals: dict[str, Any] = dict.fromkeys(COUNTERS, 0.0)
    positions: dict[int, float] = {}
    for name, labels, value in parse_prometheus(text):
        if not name.startswith(PREFIX):
            continue
        for key, metric in COUNTERS.items():
            if name == metric:
                totals[key] += value
                found = True
        if name == PER_POSITION and "position" in labels:
            position = int(labels["position"])
            positions[position] = positions.get(position, 0.0) + value
            found = True
    if not found:
        return None
    totals["accepted_per_position"] = [positions[p] for p in sorted(positions)]
    return totals


def counter_delta(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any] | None:
    """What a run added to the counters."""
    if after is None:
        return None
    base: dict[str, Any] = before or (dict.fromkeys(COUNTERS, 0.0) | {"accepted_per_position": []})
    delta: dict[str, Any] = {key: round(after[key] - base[key]) for key in COUNTERS}
    old = base["accepted_per_position"]
    delta["accepted_per_position"] = [
        round(value - (old[i] if i < len(old) else 0.0)) for i, value in enumerate(after["accepted_per_position"])
    ]
    return delta


def acceptance(delta: dict[str, Any] | None) -> dict[str, Any] | None:
    """Acceptance rate, mean acceptance length and the rate at every draft position.

    Acceptance rate = accepted draft tokens / drafted tokens.
    Mean acceptance length = 1 + accepted tokens / drafts: the tokens one
    verification step yields on average, counting the one the target adds itself.
    This is vLLM's own "Mean acceptance length" and the tau of the LK losses paper
    (tau = K * accepted / drafted + 1, with K drafted tokens per draft).
    """
    if not delta or delta["num_drafts"] <= 0 or delta["num_draft_tokens"] <= 0:
        return None
    drafts = delta["num_drafts"]
    return {
        "acceptance_rate": delta["num_accepted_tokens"] / delta["num_draft_tokens"],
        "mean_acceptance_length": 1 + delta["num_accepted_tokens"] / drafts,
        "per_position_rate": [count / drafts for count in delta["accepted_per_position"]],
        "drafts": drafts,
    }


KV_CACHE = re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens")
MAX_CONCURRENCY = re.compile(r"Maximum concurrency for ([\d,]+) tokens per request:\s*([\d.]+)x")


def server_log_facts(log_text: str) -> dict[str, Any]:
    """Facts vLLM prints at start: KV cache size and how many full-length requests fit."""
    facts: dict[str, Any] = {}
    kv = KV_CACHE.findall(log_text)
    if kv:
        facts["kv_cache_tokens"] = int(kv[-1].replace(",", ""))
    concurrency = MAX_CONCURRENCY.findall(log_text)
    if concurrency:
        length, factor = concurrency[-1]
        facts["max_concurrency_at_tokens"] = int(length.replace(",", ""))
        facts["max_concurrency"] = float(factor)
    return facts
