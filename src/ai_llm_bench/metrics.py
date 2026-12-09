"""Metric primitives and endpoint aggregation."""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from math import ceil, floor

from .models import (
    BenchmarkReport,
    Distribution,
    EndpointBenchmark,
    EndpointSummary,
    RunSettings,
)


def percentile(values: Sequence[float], q: float) -> float:
    """Return the linear-interpolated percentile ``q`` (0-100) of ``values``."""
    if not values:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= q <= 100.0:
        raise ValueError("percentile must be between 0 and 100")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (q / 100.0)
    lower = floor(rank)
    upper = ceil(rank)
    if lower == upper:
        return float(ordered[lower])
    weight = rank - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * weight)


def distribution_stats(values: Sequence[float]) -> Distribution | None:
    """Summarise numeric samples, returning ``None`` for an empty sequence."""
    if not values:
        return None
    return Distribution(
        p50=percentile(values, 50.0),
        p95=percentile(values, 95.0),
        mean=sum(values) / len(values),
    )


def inter_token_latencies(token_times_s: Sequence[float]) -> tuple[float, ...]:
    """Return successive gaps between token arrival times."""
    return tuple(later - earlier for earlier, later in itertools.pairwise(token_times_s))


def tokens_per_second(output_tokens: int, token_times_s: Sequence[float]) -> float | None:
    """Decode throughput over the interval between the first and last token.

    The first token is excluded because its arrival is already captured by TTFT.
    ``None`` is returned when fewer than two tokens or a non-positive span makes
    a decode rate undefined.
    """
    if output_tokens < 2 or len(token_times_s) < 2:
        return None
    span = token_times_s[-1] - token_times_s[0]
    if span <= 0:
        return None
    return (output_tokens - 1) / span


def summarize_endpoint(benchmark: EndpointBenchmark) -> EndpointSummary:
    """Aggregate one endpoint's raw samples into report-ready statistics."""
    samples = benchmark.samples
    successes = [sample for sample in samples if sample.success]
    failures = [sample for sample in samples if not sample.success]
    runs = len(samples)
    succeeded = len(successes)

    ttft_values = [sample.ttft_s for sample in successes if sample.ttft_s is not None]
    latency_values = [sample.total_s for sample in successes]
    itl_values = [latency for sample in successes for latency in sample.inter_token_latencies_s]
    rate_values = [
        sample.tokens_per_second for sample in successes if sample.tokens_per_second is not None
    ]
    total_output_tokens = sum(sample.output_tokens for sample in successes)
    wall_seconds = benchmark.wall_seconds
    error_counts = Counter(sample.error_kind or "unknown" for sample in failures)

    return EndpointSummary(
        name=benchmark.endpoint.name,
        base_url=benchmark.endpoint.base_url,
        model=benchmark.endpoint.model,
        runs=runs,
        succeeded=succeeded,
        failed=len(failures),
        success_rate=(succeeded / runs) if runs else 0.0,
        ttft=distribution_stats(ttft_values),
        latency=distribution_stats(latency_values),
        inter_token_latency=distribution_stats(itl_values),
        tokens_per_second=distribution_stats(rate_values),
        mean_output_tokens=(total_output_tokens / succeeded) if succeeded else 0.0,
        total_output_tokens=total_output_tokens,
        requests_per_second=(succeeded / wall_seconds) if wall_seconds > 0 else 0.0,
        duration_s=wall_seconds,
        rss_before_bytes=benchmark.rss_before_bytes,
        rss_after_bytes=benchmark.rss_after_bytes,
        errors=dict(error_counts),
        samples=samples,
    )


def build_report(benchmarks: Sequence[EndpointBenchmark], settings: RunSettings) -> BenchmarkReport:
    """Build the final report from per-endpoint raw results."""
    return BenchmarkReport(
        settings=settings,
        endpoints=tuple(summarize_endpoint(benchmark) for benchmark in benchmarks),
    )
