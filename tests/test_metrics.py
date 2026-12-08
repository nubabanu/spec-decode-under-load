# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import pytest

from sdload.metrics import acceptance, counter_delta, parse_prometheus, server_log_facts, spec_counters

PAGE = """# HELP vllm:spec_decode_num_drafts Number of spec decoding drafts.
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{engine="0",model_name="target"} 100.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="target"} 300.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="target"} 180.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="target",position="0"} 80.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="target",position="2"} 40.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="target",position="1"} 60.0
vllm:num_requests_running{engine="0",model_name="target"} 3.0
"""


def test_parse_prometheus_reads_names_labels_values() -> None:
    samples = parse_prometheus(PAGE)
    assert ("vllm:num_requests_running", {"engine": "0", "model_name": "target"}, 3.0) in samples
    assert all(not name.startswith("#") for name, _, _ in samples)


def test_spec_counters_sorts_positions() -> None:
    counters = spec_counters(PAGE)
    assert counters is not None
    assert counters["num_drafts"] == 100
    assert counters["accepted_per_position"] == [80, 60, 40]


def test_two_engines_are_summed() -> None:
    second = PAGE.replace('engine="0"', 'engine="1"')
    counters = spec_counters(PAGE + second)
    assert counters is not None and counters["num_accepted_tokens"] == 360


def test_page_without_speculation() -> None:
    assert spec_counters("vllm:num_requests_running 0.0\n") is None
    assert acceptance(None) is None


def test_delta_and_acceptance() -> None:
    before = spec_counters(PAGE)
    after = spec_counters(
        PAGE.replace(" 100.0", " 150.0")
        .replace(" 300.0", " 450.0")
        .replace(" 180.0", " 300.0")
        .replace('position="0"} 80.0', 'position="0"} 125.0')
    )
    delta = counter_delta(before, after)
    assert delta is not None
    assert delta["num_drafts"] == 50 and delta["num_draft_tokens"] == 150 and delta["num_accepted_tokens"] == 120
    assert delta["accepted_per_position"][0] == 45
    result = acceptance(delta)
    assert result is not None
    assert result["acceptance_rate"] == pytest.approx(0.8)
    # tau = K * accepted / drafted + 1 = 3 * 120 / 150 + 1
    assert result["mean_acceptance_length"] == pytest.approx(3 * 120 / 150 + 1)
    assert result["per_position_rate"][0] == pytest.approx(45 / 50)


def test_delta_from_nothing_counts_everything() -> None:
    delta = counter_delta(None, spec_counters(PAGE))
    assert delta is not None and delta["num_accepted_tokens"] == 180


def test_server_log_facts() -> None:
    log = "INFO GPU KV cache size: 1,234,567 tokens\nINFO Maximum concurrency for 8,192 tokens per request: 150.70x\n"
    assert server_log_facts(log) == {
        "kv_cache_tokens": 1234567,
        "max_concurrency_at_tokens": 8192,
        "max_concurrency": 150.7,
    }
    assert server_log_facts("nothing") == {}
