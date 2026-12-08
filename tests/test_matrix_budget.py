# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import json

import pytest

from sdload import matrix, settings
from sdload.budget import Budget


def test_core_matrix_has_every_method_and_precision() -> None:
    core = matrix.core_matrix()
    assert {(c.precision, c.method) for c in core} == {
        (p, m) for p in ("bf16", "fp8") for m in ("none", "ngram", "draft_model", "eagle3")
    }
    assert all(len(c.runs) == 8 for c in core)
    assert core[0].name == "bf16-none"  # the baseline comes first


def test_names_are_unique_and_run_ids_parse() -> None:
    configs = matrix.full_matrix(["core", "extra", "gated"])
    run_ids = [matrix.run_id(c, w, n) for c in configs for w, n in c.runs]
    assert len(run_ids) == len(set(run_ids))
    assert all(len(r.split("__")) == 3 for r in run_ids)


def test_vllm_command_for_eagle3() -> None:
    config = next(c for c in matrix.core_matrix() if c.name == "bf16-eagle3-k3")
    command = matrix.vllm_command(config, 8000)
    assert command[:3] == ["vllm", "serve", settings.TARGET["id"]]
    spec = json.loads(command[command.index("--speculative-config") + 1])
    assert spec == {
        "method": "eagle3",
        "num_speculative_tokens": 3,
        "model": settings.EAGLE3["id"],
        "revision": settings.EAGLE3["revision"],
    }
    assert "--disable-prefix-caching" in command
    flags = [part for part in command if part.startswith("--")]
    assert set(flags) <= set(matrix.VLLM_FLAGS)


def test_ngram_and_fp8_configs() -> None:
    ngram = next(c for c in matrix.core_matrix() if c.name == "fp8-ngram-k3")
    assert ngram.target == settings.TARGET_FP8
    assert ngram.speculative_config() == {
        "method": "ngram",
        "num_speculative_tokens": 3,
        "prompt_lookup_max": 4,
        "prompt_lookup_min": 2,
    }
    baseline = matrix.core_matrix()[0]
    assert baseline.speculative_config() is None
    assert "--speculative-config" not in matrix.vllm_command(baseline)


def test_gated_part_uses_both_llama_heads() -> None:
    gated = matrix.gated_matrix()
    assert {c.draft["id"] for c in gated if c.draft} == {settings.LLAMA_HEAD_LK["id"], settings.LLAMA_HEAD_EAGLE3["id"]}
    assert all(c.stop_token_ids() == settings.LLAMA_STOP_TOKEN_IDS for c in gated)


def test_estimates_grow_with_work_and_shrink_with_speculation() -> None:
    none, eagle = [c for c in matrix.core_matrix() if c.name in ("bf16-none", "bf16-eagle3-k3")]
    assert matrix.estimate_run_minutes(none, "spider", 1034, 1) > matrix.estimate_run_minutes(eagle, "spider", 1034, 1)
    assert matrix.estimate_run_minutes(none, "mtbench", 80, 1) > matrix.estimate_run_minutes(none, "mtbench", 40, 1)
    assert matrix._by_load({1: 1.0, 4: 3.0}, 2) == pytest.approx(2.0)


class Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_budget_refuses_a_step_that_would_end_in_the_reserve() -> None:
    clock = Clock(0.0)
    budget = Budget(deadline=60 * 60, reserve_minutes=15, clock=clock)
    assert budget.minutes_left() == 45
    assert budget.can_start(30)  # 30 * 1.25 = 37.5 <= 45
    assert not budget.can_start(40)  # 50 > 45
    clock.now = 40 * 60
    assert not budget.can_start(5)


def test_budget_learns_from_finished_steps() -> None:
    budget = Budget(deadline=10_000, clock=Clock(0.0))
    budget.record(10, 20)
    budget.record(10, 30)
    budget.record(10, 10)
    assert budget.correction() == 2.0
    assert budget.corrected(5) == 10
    budget.record(1, 1000)
    budget.record(1, 1000)
    assert budget.correction() <= 4.0


def test_timeout_never_passes_the_deadline() -> None:
    budget = Budget(deadline=600, reserve_minutes=0, clock=Clock(0.0))
    assert budget.timeout_seconds(30) == 600
    assert Budget(deadline=10**6, clock=Clock(0.0)).timeout_seconds(1) == 600  # the 10-minute floor


def test_flag_check_wants_the_option_itself() -> None:
    help_text = (
        "  --enable-prefix-caching, --disable-prefix-caching\n  --tokenizer-revision TOKENIZER_REVISION\n"
        "  --speculative-config SPECULATIVE_CONFIG, -sc SPECULATIVE_CONFIG\n"
    )
    missing = matrix.missing_flags(help_text)
    assert "--disable-prefix-caching" not in missing and "--speculative-config" not in missing
    assert "--revision" in missing  # --tokenizer-revision is another flag


def test_tiers_run_in_the_order_given() -> None:
    names = [c.name for c in matrix.full_matrix(["core", "gated", "extra"])]
    assert names.index("llama-none") < names.index("bf16-none-repeat")
    with pytest.raises(ValueError):
        matrix.full_matrix(["core", "everything"])
