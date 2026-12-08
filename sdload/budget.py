# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The time budget: before each step, will it end in time?

The deadline is a wall-clock time. The last `reserve_minutes` before it stay
free, so there is time to copy the results home before the machine stops.
Estimates come from matrix.py and are corrected by what the run has measured
so far: the median of actual / estimated over the finished steps.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from sdload.stats import median

SAFETY_FACTOR = 1.25
MIN_CORRECTION, MAX_CORRECTION = 0.25, 4.0


@dataclass
class Budget:
    deadline: float  # seconds since the epoch
    reserve_minutes: float = 15.0
    ratios: list[float] = field(default_factory=list)
    clock: Callable[[], float] = time.time

    def correction(self) -> float:
        if not self.ratios:
            return 1.0
        return min(MAX_CORRECTION, max(MIN_CORRECTION, median(self.ratios)))

    def corrected(self, estimate_minutes: float) -> float:
        return estimate_minutes * self.correction()

    def minutes_left(self) -> float:
        """Minutes until the reserve starts."""
        return (self.deadline - self.clock()) / 60 - self.reserve_minutes

    def can_start(self, estimate_minutes: float) -> bool:
        return self.corrected(estimate_minutes) * SAFETY_FACTOR <= self.minutes_left()

    def record(self, estimate_minutes: float, actual_minutes: float) -> None:
        if estimate_minutes > 0 and actual_minutes > 0:
            self.ratios.append(actual_minutes / estimate_minutes)

    def timeout_seconds(self, estimate_minutes: float, floor_minutes: float = 10.0) -> float:
        """A step may run three times its corrected estimate, but never past the deadline."""
        allowed = max(floor_minutes, 3 * self.corrected(estimate_minutes)) * 60
        return max(60.0, min(allowed, self.deadline - self.clock()))
