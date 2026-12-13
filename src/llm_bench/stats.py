"""Percentiles and cost maths, kept pure so they are easy to test and audit."""

from __future__ import annotations


def percentile(values: list[float], p: float) -> float | None:
    """Linear-interpolated percentile, p in [0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def self_hosted_cost_per_1k_output(gpu_hourly_usd: float, aggregate_tokens_per_s: float) -> float | None:
    """GPU cost spread over the output tokens it produced at this load.

    This is utilisation-sensitive on purpose: a GPU serving 1 user at a time is expensive
    per token; the same GPU at 16 concurrent users can be far cheaper.
    """
    if aggregate_tokens_per_s <= 0:
        return None
    return gpu_hourly_usd / (aggregate_tokens_per_s * 3600) * 1000


def api_cost_per_1k_output(
    input_tokens: int, output_tokens: int, price_in_per_1m: float, price_out_per_1m: float
) -> float | None:
    """Blended: total spend (input + output) per 1K output tokens, comparable to self-hosted."""
    if output_tokens <= 0:
        return None
    total = input_tokens * price_in_per_1m / 1e6 + output_tokens * price_out_per_1m / 1e6
    return total / output_tokens * 1000
