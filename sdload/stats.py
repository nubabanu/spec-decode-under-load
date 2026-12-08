# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Statistics without dependencies: percentiles, bootstrap intervals, the sign test, crossovers."""

import itertools
import math
import random
from collections.abc import Callable, Sequence


def percentile(values: Sequence[float], q: float) -> float:
    """The q-th percentile (0 to 100) with linear interpolation, as numpy's default does."""
    if not values:
        raise ValueError("percentile of no values")
    if not 0 <= q <= 100:
        raise ValueError(f"q must be between 0 and 100, not {q}")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return float(ordered[low])
    return float(ordered[low] + (ordered[high] - ordered[low]) * (position - low))


def median(values: Sequence[float]) -> float:
    return percentile(values, 50)


def bootstrap_interval(
    values: Sequence[float],
    statistic: Callable[[Sequence[float]], float] = median,
    rounds: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """A percentile bootstrap interval for `statistic` of `values`. Same seed, same interval."""
    if not values:
        raise ValueError("bootstrap of no values")
    generator = random.Random(seed)
    count = len(values)
    estimates = sorted(statistic([values[generator.randrange(count)] for _ in range(count)]) for _ in range(rounds))
    tail = (1 - level) / 2 * 100
    return percentile(estimates, tail), percentile(estimates, 100 - tail)


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score interval for a share. Copied from sql-under-compression."""
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError(f"cannot compute an interval for {successes} out of {trials}")
    share = successes / trials
    denominator = 1 + z * z / trials
    centre = (share + z * z / (2 * trials)) / denominator
    half_width = z * math.sqrt(share * (1 - share) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def sign_test(lost: int, gained: int) -> float:
    """Exact two-sided sign test on the questions where two runs differ. Copied from sql-under-compression."""
    if lost < 0 or gained < 0:
        raise ValueError(f"cannot test {lost} lost and {gained} gained questions")
    tosses = lost + gained
    if tosses == 0:
        return 1.0
    smaller = min(lost, gained)
    one_side = sum(math.comb(tosses, heads) for heads in range(smaller + 1)) / 2**tosses
    return float(min(1.0, 2 * one_side))


def crossover(concurrencies: Sequence[int], speedups: Sequence[float]) -> float | None:
    """The load at which a speedup first falls to 1.0, interpolated on a log2 scale.

    Returns None if the speedup stays above 1.0 at every measured load,
    and the first load if it is already at or below 1.0 there.
    """
    if len(concurrencies) != len(speedups) or not concurrencies:
        raise ValueError("need one speedup per load")
    pairs = sorted(zip(concurrencies, speedups, strict=True))
    if pairs[0][1] <= 1.0:
        return float(pairs[0][0])
    for (c_low, s_low), (c_high, s_high) in itertools.pairwise(pairs):
        if s_high <= 1.0:
            x_low, x_high = math.log2(c_low), math.log2(c_high)
            fraction = (s_low - 1.0) / (s_low - s_high)
            return float(2 ** (x_low + fraction * (x_high - x_low)))
    return None


def mean_in_flight(intervals: Sequence[tuple[float, float]]) -> float:
    """Average number of requests in flight between the first start and the last end."""
    if not intervals:
        return 0.0
    start = min(begin for begin, _ in intervals)
    end = max(finish for _, finish in intervals)
    if end <= start:
        return float(len(intervals))
    busy = sum(finish - begin for begin, finish in intervals)
    return busy / (end - start)
