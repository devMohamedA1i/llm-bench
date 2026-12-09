from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from ai_llm_bench.engine import BenchmarkEngine
from ai_llm_bench.models import Endpoint, RunSettings


class FakeClock:
    def __init__(self, step: float = 0.1, start: float = 0.0) -> None:
        self._value = start
        self._step = step

    def __call__(self) -> float:
        value = self._value
        self._value += self._step
        return value


class ChunkedStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> Any:
        for chunk in self._chunks:
            yield chunk


def _endpoint(**overrides: Any) -> Endpoint:
    values: dict[str, Any] = {
        "name": "local",
        "base_url": "http://localhost:11434/v1",
        "model": "llama",
    }
    values.update(overrides)
    return Endpoint(**values)


def _settings(**overrides: Any) -> RunSettings:
    values: dict[str, Any] = {
        "runs": 1,
        "warmup": 0,
        "concurrency": 1,
        "prompt": "hello",
        "max_tokens": 16,
        "timeout": 5.0,
    }
    values.update(overrides)
    return RunSettings(**values)


async def test_engine_measures_ttft_tokens_and_inter_token_latency(sse_body) -> None:
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        captured["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, content=sse_body(["one", "two", "three"]))

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler), clock=FakeClock(0.1))
    report = await engine.run(
        [_endpoint(api_key="secret")],
        _settings(prompt="measure me", max_tokens=4, seed=3),
    )
    sample = report.endpoints[0].samples[0]

    assert sample.success is True
    assert sample.ttft_s == pytest.approx(0.1)
    assert sample.total_s == pytest.approx(0.4)
    assert sample.output_tokens == 3
    assert sample.token_chunks == 3
    assert sample.used_usage is False
    assert sample.tokens_per_second == pytest.approx(10.0)
    assert sample.inter_token_latencies_s == pytest.approx((0.1, 0.1))
    assert captured["authorization"] == "Bearer secret"
    assert captured["payload"]["model"] == "llama"
    assert captured["payload"]["stream"] is True
    assert captured["payload"]["max_tokens"] == 4
    assert captured["payload"]["seed"] == 3
    assert captured["payload"]["messages"] == [{"role": "user", "content": "measure me"}]


async def test_engine_prefers_usage_completion_tokens(sse_body) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body(["a", "b"], usage=7))

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler), clock=FakeClock(0.1))
    report = await engine.run([_endpoint()], _settings())
    sample = report.endpoints[0].samples[0]

    assert sample.success is True
    assert sample.output_tokens == 7
    assert sample.token_chunks == 2
    assert sample.used_usage is True
    assert sample.tokens_per_second == pytest.approx(60.0)


async def test_engine_records_http_status_failure() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, content=b'{"error": {"message": "bad key"}}')

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler))
    report = await engine.run([_endpoint()], _settings())
    summary = report.endpoints[0]

    assert summary.succeeded == 0
    assert summary.failed == 1
    assert summary.errors == {"http_401": 1}
    sample = summary.samples[0]
    assert sample.success is False
    assert sample.error_message is not None
    assert "bad key" in sample.error_message


async def test_engine_records_protocol_error_for_bad_json() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"data: {not-json}\n\n")

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler))
    report = await engine.run([_endpoint()], _settings())
    assert report.endpoints[0].errors == {"protocol_error": 1}


async def test_engine_records_empty_response() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"data: [DONE]\n\n")

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler))
    report = await engine.run([_endpoint()], _settings())
    assert report.endpoints[0].errors == {"empty_response": 1}


async def test_engine_records_httpx_timeout() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow endpoint", request=request)

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler))
    report = await engine.run([_endpoint()], _settings(timeout=1.0))
    assert report.endpoints[0].errors == {"timeout": 1}


async def test_engine_enforces_total_timeout() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1.0)
        return httpx.Response(200, content=b"data: [DONE]\n\n")

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler))
    report = await engine.run([_endpoint()], _settings(timeout=0.01))
    assert report.endpoints[0].errors == {"timeout": 1}


async def test_engine_records_request_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler))
    report = await engine.run([_endpoint()], _settings())
    assert report.endpoints[0].errors == {"request_error": 1}


async def test_engine_stops_at_done_marker() -> None:
    body = (
        'data: {"choices": [{"delta": {"content": "ok"}}]}\n\n'
        "data: [DONE]\n\n"
        "data: {broken json that must never be parsed}\n\n"
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body.encode())

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler))
    report = await engine.run([_endpoint()], _settings())
    sample = report.endpoints[0].samples[0]
    assert sample.success is True
    assert sample.output_tokens == 1


async def test_engine_parses_sse_split_across_transport_chunks(sse_body) -> None:
    body = sse_body(["split", "chunks"])

    async def handler(request: httpx.Request) -> httpx.Response:
        chunks = [body[index : index + 7] for index in range(0, len(body), 7)]
        return httpx.Response(200, stream=ChunkedStream(chunks))

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler), clock=FakeClock(0.1))
    report = await engine.run([_endpoint()], _settings())
    sample = report.endpoints[0].samples[0]
    assert sample.success is True
    assert sample.output_tokens == 2


async def test_engine_excludes_warmups_and_honours_concurrency(sse_body) -> None:
    calls = 0
    active = 0
    max_active = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls, active, max_active
        calls += 1
        active += 1
        max_active = max(max_active, active)
        try:
            await asyncio.sleep(0.01)
            return httpx.Response(200, content=sse_body(["token"]))
        finally:
            active -= 1

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler))
    report = await engine.run(
        [_endpoint()],
        _settings(runs=4, warmup=1, concurrency=2, timeout=5.0),
    )
    summary = report.endpoints[0]
    assert calls == 5
    assert len(summary.samples) == 4
    assert summary.succeeded == 4
    assert max_active == 2
    assert summary.requests_per_second > 0
    assert summary.duration_s > 0


async def test_engine_reports_process_memory_delta(sse_body) -> None:
    readings = iter([1_000, 2_500])

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body(["token"]))

    engine = BenchmarkEngine(
        transport=httpx.MockTransport(handler), rss_sampler=lambda: next(readings)
    )
    report = await engine.run([_endpoint()], _settings())
    summary = report.endpoints[0]
    assert summary.rss_before_bytes == 1_000
    assert summary.rss_after_bytes == 2_500
    assert summary.memory_delta_bytes == 1_500


async def test_engine_benchmarks_multiple_endpoints_in_order(sse_body) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        contents = ["a", "b"] if host == "localhost" else ["a"]
        return httpx.Response(200, content=sse_body(contents))

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler), clock=FakeClock(0.1))
    report = await engine.run(
        [
            _endpoint(name="local", model="small"),
            _endpoint(name="remote", base_url="https://example.test/v1", model="large"),
        ],
        _settings(),
    )
    assert [endpoint.name for endpoint in report.endpoints] == ["local", "remote"]
    assert [endpoint.model for endpoint in report.endpoints] == ["small", "large"]
    assert report.endpoints[0].total_output_tokens == 2
    assert report.endpoints[1].total_output_tokens == 1


async def test_engine_sends_custom_headers(sse_body) -> None:
    captured: dict[str, str] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["custom"] = request.headers["X-Custom"]
        return httpx.Response(200, content=sse_body(["token"]))

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler))
    endpoint = _endpoint(headers={"X-Custom": "present"})
    await engine.run([endpoint], _settings())
    assert captured["custom"] == "present"


async def test_engine_continues_after_failed_request(sse_body) -> None:
    call_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(500, content=b"server exploded")
        return httpx.Response(200, content=sse_body(["token"]))

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler))
    report = await engine.run([_endpoint()], _settings(runs=3))
    summary = report.endpoints[0]
    assert summary.succeeded == 2
    assert summary.failed == 1
    assert summary.errors == {"http_500": 1}


async def test_engine_rejects_duplicate_or_missing_endpoints() -> None:
    engine = BenchmarkEngine(transport=httpx.MockTransport(lambda request: httpx.Response(200)))
    with pytest.raises(ValueError, match="at least one endpoint"):
        await engine.run([], _settings())
    endpoint = _endpoint()
    with pytest.raises(ValueError, match="unique"):
        await engine.run([endpoint, endpoint], _settings())


async def test_engine_accepts_full_chat_completions_url(sse_body) -> None:
    requested: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, content=sse_body(["token"]))

    engine = BenchmarkEngine(transport=httpx.MockTransport(handler))
    endpoint = _endpoint(base_url="https://example.test/v1/chat/completions")
    await engine.run([endpoint], _settings())
    assert requested == ["https://example.test/v1/chat/completions"]
