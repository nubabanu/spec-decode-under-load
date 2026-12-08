# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Internal arithmetic and replay consistency checks for the RX 6950 XT record."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
RX6950XT_DIR = ROOT / "results" / "rx6950xt"
MEASUREMENT_PATH = RX6950XT_DIR / "measurement.json"
VULKAN_QWEN3_PATH = RX6950XT_DIR / "qwen3-vulkan-b13072.json"
ROCM_QWEN3_PATH = RX6950XT_DIR / "qwen3-rocm.json"
REPLAY_PATH = RX6950XT_DIR / "replay.py"


def _load_replay_module() -> Any:
    spec = importlib.util.spec_from_file_location("rx6950xt_replay", REPLAY_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rx6950xt_measurement_decode_rate_matches_timed_token_population() -> None:
    data = json.loads(MEASUREMENT_PATH.read_text(encoding="utf-8"))
    prompts = data["prompts"]
    assert len(prompts) == data["speculative"]["prompts"] == 4

    for row in prompts:
        timed_tokens = row["predicted_n"] - 1
        assert row["predicted_n"] == data["requested_output_tokens_per_prompt"] == 64
        assert timed_tokens == data["timed_decode_tokens_per_prompt"] == 63
        assert row["predicted_per_second"] * row["predicted_ms"] / 1000.0 == pytest.approx(timed_tokens, rel=1e-12)

    generated_total = sum(row["predicted_n"] for row in prompts)
    timed_total = sum(row["predicted_n"] - 1 for row in prompts)
    predicted_ms_total = sum(row["predicted_ms"] for row in prompts)

    assert generated_total == data["generated_output_tokens_total"] == 256
    assert timed_total == data["timed_decode_tokens_total"] == 252
    assert predicted_ms_total == pytest.approx(data["predicted_ms_total"], rel=1e-12)

    expected_rate = timed_total / (predicted_ms_total / 1000.0)
    assert data["timed_decode_tokens_per_second"] == pytest.approx(expected_rate, rel=1e-12)
    assert "output_tokens_per_second" not in data

    prompt_record = data["prompt_record"]
    assert prompt_record["original_prompts_saved"] is False
    assert (ROOT / prompt_record["replay_script"]).resolve() == REPLAY_PATH.resolve()
    assert prompt_record["request_parameters"] == {
        "n_predict": 64,
        "temperature": 0,
        "ignore_eos": True,
    }


def test_rx6950xt_replay_payload_and_aggregation(tmp_path: Path) -> None:
    replay = _load_replay_module()

    default_prompts, default_source = replay.load_prompts(None)
    assert len(default_prompts) == 4
    assert default_source == "built_in_replay_examples"

    json_file = tmp_path / "prompts.json"
    json_file.write_text(json.dumps(["prompt a", "prompt b"]), encoding="utf-8")
    loaded_json, json_source = replay.load_prompts(json_file)
    assert loaded_json == ["prompt a", "prompt b"]
    assert json_source == str(json_file)

    txt_file = tmp_path / "prompts.txt"
    txt_file.write_text("first line\n\nsecond line\n", encoding="utf-8")
    loaded_txt, _ = replay.load_prompts(txt_file)
    assert loaded_txt == ["first line", "second line"]

    payload = replay.build_completion_payload("hello")
    assert payload == {
        "prompt": "hello",
        "n_predict": 64,
        "temperature": 0,
        "ignore_eos": True,
    }

    data = json.loads(MEASUREMENT_PATH.read_text(encoding="utf-8"))
    summary = replay.summarize_prompt_timings(data["prompts"], prompt_source="recorded_test")
    assert summary["generated_output_tokens_total"] == 256
    assert summary["timed_decode_tokens_total"] == 252
    assert summary["predicted_ms_total"] == pytest.approx(data["predicted_ms_total"], rel=1e-12)
    assert summary["timed_decode_tokens_per_second"] == pytest.approx(data["timed_decode_tokens_per_second"], rel=1e-12)


def test_rx6950xt_qwen3_vulkan_record_matches_eval_time_lines() -> None:
    data = json.loads(VULKAN_QWEN3_PATH.read_text(encoding="utf-8"))
    assert data["not_the_a100_result"] is True
    assert data["not_vllm"] is True
    assert data["device"]["selected"] == "Vulkan0"
    assert data["device"]["selected_name"] == "AMD Radeon RX 6950 XT"

    eval_pattern = re.compile(r"eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens.*,\s*([0-9.]+)\s*tokens per second")
    for name, run in data["runs"].items():
        match = eval_pattern.search(run["eval_time_line"])
        assert match is not None, name
        eval_ms = float(match.group(1))
        n_gen = int(match.group(2))
        printed_rate = float(match.group(3))
        assert n_gen == data["sampler"]["n_predict"] == 128
        assert run["tokens_per_second"] == printed_rate
        assert round((n_gen - 1) / (eval_ms / 1000.0), 2) == printed_rate


def test_rx6950xt_qwen3_rocm_record_matches_timings() -> None:
    data = json.loads(ROCM_QWEN3_PATH.read_text(encoding="utf-8"))
    assert data["not_the_a100_result"] is True
    assert data["not_vllm"] is True
    assert data["device"]["selected"] == "ROCm1"
    assert data["device"]["selected_name"] == "AMD Radeon RX 6950 XT"

    for name, run in data["runs"].items():
        predicted_n = int(run["predicted_n"])
        predicted_ms = float(run["predicted_ms"])
        expected_rate = (predicted_n - 1) / (predicted_ms / 1000.0)
        assert predicted_n == data["request"]["n_predict"] == 128, name
        assert run["predicted_per_second"] == pytest.approx(expected_rate, rel=1e-12), name
        assert run["tokens_per_second"] == pytest.approx(expected_rate, rel=1e-12), name
