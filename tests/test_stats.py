# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import math

import pytest

from sdload.stats import bootstrap_interval, crossover, mean_in_flight, median, percentile, sign_test, wilson_interval


def test_percentile_matches_linear_interpolation() -> None:
    values = [1, 2, 3, 4]
    assert percentile(values, 0) == 1
    assert percentile(values, 100) == 4
    assert percentile(values, 50) == 2.5
    assert percentile(values, 95) == pytest.approx(3.85)
    assert median([5]) == 5


def test_percentile_refuses_nonsense() -> None:
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_bootstrap_is_reproducible_and_covers_the_median() -> None:
    values = [float(v) for v in range(1, 101)]
    first = bootstrap_interval(values, seed=3)
    assert first == bootstrap_interval(values, seed=3)
    assert first[0] < median(values) < first[1]


def test_wilson_and_sign_test_as_in_sql_under_compression() -> None:
    low, high = wilson_interval(647, 1034)
    assert (round(100 * low, 1), round(100 * high, 1)) == (59.6, 65.5)
    assert sign_test(59, 26) < 0.001
    assert sign_test(6, 5) == 1.0
    assert sign_test(0, 0) == 1.0


def test_sign_test_known_pair() -> None:
    """Two lost and five gained. The exact two-sided p-value of that pair is 0.453125."""
    assert sign_test(2, 5) == 0.453125
    assert sign_test(5, 2) == 0.453125


def test_crossover_interpolates_on_log2() -> None:
    # 1.5 at 8 and 0.5 at 32: halfway on log2 between 8 and 32 is 16.
    assert crossover([1, 8, 32, 128], [2.0, 1.5, 0.5, 0.4]) == pytest.approx(16.0)
    assert crossover([1, 8], [1.2, 1.1]) is None
    assert crossover([1, 8], [0.9, 0.8]) == 1.0
    assert crossover([8, 1], [0.5, 1.5]) == pytest.approx(2 ** (math.log2(8) * 0.5))


def test_mean_in_flight() -> None:
    assert mean_in_flight([(0, 1), (0, 1)]) == 2
    assert mean_in_flight([(0, 1), (1, 2)]) == 1
    assert mean_in_flight([(0, 2), (1, 2)]) == pytest.approx(1.5)
    assert mean_in_flight([]) == 0.0
