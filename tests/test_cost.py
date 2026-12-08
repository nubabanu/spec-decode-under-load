# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import pytest

from sdload.cost import cost_per_million_tokens, gross_hourly_price, run_cost


def test_vat_on_the_hourly_price() -> None:
    assert gross_hourly_price(4.50, 0.19) == pytest.approx(5.355)
    assert gross_hourly_price(4.50) == 4.50


def test_cost_per_million_tokens() -> None:
    # 1000 tokens/s is 3.6 million tokens an hour, so a million costs 1/3.6 of the hourly price.
    assert cost_per_million_tokens(3.6, 1000) == pytest.approx(1.0)
    assert cost_per_million_tokens(5.355, 100) == pytest.approx(5.355 / 0.36)


def test_doubling_the_speed_halves_the_cost() -> None:
    assert cost_per_million_tokens(5, 2000) == pytest.approx(cost_per_million_tokens(5, 1000) / 2)


def test_run_cost_and_errors() -> None:
    assert run_cost(6.0, 1800) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        cost_per_million_tokens(5, 0)
    with pytest.raises(ValueError):
        gross_hourly_price(-1)
    with pytest.raises(ValueError):
        run_cost(5, -1)
