from __future__ import annotations

import pytest

from ai_llm_bench.metrics import (
    build_report,
    distribution_stats,
    inter_token_latencies,
    percentile,
    summarize_endpoint,
    tokens_per_second,
)
from ai_llm_bench.models import (
    Endpoint,
    EndpointBenchmark,
    RequestSample,
    RunSettings,
)


def test_percentile_returns_single_value_and_bounds() -> None:
    assert percentile([7.5], 50.0) == 7.5
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.0) == 1.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 100.0) == 4.0


def test_percentile_interpolates_p50_and_p95() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 50.0) == 2.5
    assert percentile(values, 75.0) == 3.25
    assert percentile(list(range(101)), 95.0) == pytest.approx(95.0)


def test_percentile_rejects_empty_or_invalid_quantile() -> None:
    with pytest.raises(ValueError, match="at least one"):
        percentile([], 50.0)
    with pytest.raises(ValueError, match="between 0 and 100"):
        percentile([1.0], 101.0)


def test_distribution_stats_is_none_for_no_samples() -> None:
    assert distribution_stats([]) is None


def test_distribution_stats_summarises_values() -> None:
    stats = distribution_stats([10.0, 20.0, 30.0])
    assert stats is not None
    assert stats.p50 == 20.0
    assert stats.p95 == pytest.approx(29.0)
    assert stats.mean == 20.0


def test_inter_token_latencies_uses_successive_gaps() -> None:
    assert inter_token_latencies([1.0, 1.25, 1.6, 2.0]) == pytest.approx((0.25, 0.35, 0.4))
    assert inter_token_latencies([1.0]) == ()
    assert inter_token_latencies([]) == ()


def test_tokens_per_second_excludes_first_token_arrival() -> None:
    # Three tokens arrived at 1.0, 1.5, 2.0: two intervals over one second.
    assert tokens_per_second(3, [1.0, 1.5, 2.0]) == pytest.approx(2.0)


def test_tokens_per_second_is_undefined_without_two_tokens_or_span() -> None:
    assert tokens_per_second(1, [1.0]) is None
    assert tokens_per_second(3, [1.0]) is None
    assert tokens_per_second(3, [1.0, 1.0, 1.0]) is None


def _benchmark(samples: tuple[RequestSample, ...]) -> EndpointBenchmark:
    return EndpointBenchmark(
        endpoint=Endpoint(name="local", base_url="http://localhost:8000/v1", model="m"),
        samples=samples,
        wall_seconds=4.0,
        rss_before_bytes=1_000,
        rss_after_bytes=1_500,
    )


def test_summarize_endpoint_combines_successes_and_failures() -> None:
    benchmark = _benchmark(
        (
            RequestSample(
                success=True,
                total_s=1.0,
                ttft_s=0.2,
                output_tokens=10,
                tokens_per_second=12.5,
                inter_token_latencies_s=(0.1, 0.2),
                used_usage=True,
            ),
            RequestSample(
                success=True,
                total_s=2.0,
                ttft_s=0.4,
                output_tokens=20,
                tokens_per_second=10.0,
                inter_token_latencies_s=(0.3,),
            ),
            RequestSample(
                success=False,
                total_s=0.5,
                error_kind="timeout",
                error_message="too slow",
            ),
        )
    )
    summary = summarize_endpoint(benchmark)
    assert (summary.runs, summary.succeeded, summary.failed) == (3, 2, 1)
    assert summary.success_rate == pytest.approx(2 / 3)
    assert summary.ttft is not None
    assert summary.ttft.p50 == pytest.approx(0.3)
    assert summary.ttft.p95 == pytest.approx(0.39)
    assert summary.latency is not None
    assert summary.latency.mean == pytest.approx(1.5)
    assert summary.inter_token_latency is not None
    assert summary.inter_token_latency.p50 == pytest.approx(0.2)
    assert summary.inter_token_latency.p95 == pytest.approx(0.29)
    assert summary.tokens_per_second is not None
    assert summary.tokens_per_second.p50 == pytest.approx(11.25)
    assert summary.total_output_tokens == 30
    assert summary.mean_output_tokens == pytest.approx(15.0)
    assert summary.requests_per_second == pytest.approx(0.5)
    assert summary.errors == {"timeout": 1}
    assert summary.memory_delta_bytes == 500


def test_summarize_endpoint_handles_all_failures() -> None:
    summary = summarize_endpoint(
        _benchmark(
            (
                RequestSample(success=False, total_s=0.1, error_kind="http_500"),
                RequestSample(success=False, total_s=0.2, error_kind="http_500"),
            )
        )
    )
    assert summary.succeeded == 0
    assert summary.success_rate == 0.0
    assert summary.ttft is None
    assert summary.latency is None
    assert summary.inter_token_latency is None
    assert summary.tokens_per_second is None
    assert summary.requests_per_second == 0.0
    assert summary.total_output_tokens == 0
    assert summary.mean_output_tokens == 0.0
    assert summary.errors == {"http_500": 2}


def test_endpoint_json_converts_durations_to_ms_but_rates_to_units() -> None:
    summary = summarize_endpoint(
        _benchmark(
            (
                RequestSample(
                    success=True,
                    total_s=1.0,
                    ttft_s=0.25,
                    output_tokens=10,
                    tokens_per_second=20.0,
                    inter_token_latencies_s=(0.05, 0.06),
                ),
            )
        )
    )
    data = summary.to_dict()
    assert data["ttft_ms"] == {"p50": 250.0, "p95": 250.0, "mean": 250.0}
    assert data["inter_token_latency_ms"]["p50"] == pytest.approx(55.0)
    assert data["tokens_per_second"]["p50"] == pytest.approx(20.0)
    assert data["memory"] == {
        "rss_before_bytes": 1_000,
        "rss_after_bytes": 1_500,
        "delta_bytes": 500,
    }


def test_build_report_preserves_order_and_counts_failures() -> None:
    first = _benchmark((RequestSample(success=False, total_s=0.1, error_kind="timeout"),))
    second = EndpointBenchmark(
        endpoint=Endpoint(name="remote", base_url="https://example.test/v1", model="r"),
        samples=(RequestSample(success=True, total_s=1.0, ttft_s=0.1, output_tokens=2),),
        wall_seconds=1.0,
        rss_before_bytes=10,
        rss_after_bytes=20,
    )
    report = build_report([first, second], RunSettings(runs=1, warmup=0))
    assert [endpoint.name for endpoint in report.endpoints] == ["local", "remote"]
    assert report.failed_requests == 1
    payload = report.to_dict()
    assert payload["schema_version"] == 1
    assert payload["tool"] == "ai-llm-bench"
    assert payload["endpoints"][1]["requests"]["succeeded"] == 1
