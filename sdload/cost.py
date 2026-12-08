# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""What one million output tokens cost on a rented GPU.

The price is a parameter: what one GPU hour costs the person who pays,
taxes included, in one currency. The formula assumes the GPU serves at the
measured rate for the whole hour; idle time is not counted.
"""


def gross_hourly_price(net_price_per_hour: float, vat_rate: float = 0.0) -> float:
    """The hourly price with value added tax, e.g. 4.50 with 0.19 gives 5.355."""
    if net_price_per_hour < 0 or vat_rate < 0:
        raise ValueError("price and tax rate cannot be negative")
    return net_price_per_hour * (1 + vat_rate)


def cost_per_million_tokens(price_per_hour: float, tokens_per_second: float) -> float:
    """Price of 1,000,000 output tokens at a steady `tokens_per_second`."""
    if tokens_per_second <= 0:
        raise ValueError("tokens per second must be positive")
    if price_per_hour < 0:
        raise ValueError("price cannot be negative")
    return price_per_hour / (tokens_per_second * 3600) * 1_000_000


def run_cost(price_per_hour: float, seconds: float) -> float:
    """What a stretch of GPU time cost."""
    if seconds < 0:
        raise ValueError("seconds cannot be negative")
    return price_per_hour * seconds / 3600
