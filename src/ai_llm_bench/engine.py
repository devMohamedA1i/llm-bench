"""Async benchmark engine for OpenAI-compatible streaming chat endpoints."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx
import psutil

from .metrics import build_report, inter_token_latencies, tokens_per_second
from .models import (
    BenchmarkReport,
    Endpoint,
    EndpointBenchmark,
    RequestSample,
    RunSettings,
)
from .sse import SSEEvent, SSEParser


def process_rss_bytes() -> int:
    """Return the current process resident set size in bytes."""
    return int(psutil.Process().memory_info().rss)


class BenchmarkEngine:
    """Run warmups and measured streaming requests against one or more endpoints.

    Endpoints are benchmarked sequentially so their memory deltas and request
    rates are isolated from one another. Requests within an endpoint run
    concurrently according to ``RunSettings.concurrency``.
    """

    def __init__(
        self,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        rss_sampler: Callable[[], int] = process_rss_bytes,
    ) -> None:
        self._transport = transport
        self._clock = clock
        self._rss_sampler = rss_sampler

    async def run(self, endpoints: Sequence[Endpoint], settings: RunSettings) -> BenchmarkReport:
        """Benchmark every endpoint and return a complete report."""
        if not endpoints:
            raise ValueError("at least one endpoint is required")
        names = [endpoint.name for endpoint in endpoints]
        if len(set(names)) != len(names):
            raise ValueError("endpoint names must be unique")

        benchmarks: list[EndpointBenchmark] = []
        async with httpx.AsyncClient(transport=self._transport, follow_redirects=False) as client:
            for endpoint in endpoints:
                benchmarks.append(await self._benchmark_endpoint(client, endpoint, settings))
        return build_report(benchmarks, settings)

    async def _benchmark_endpoint(
        self,
        client: httpx.AsyncClient,
        endpoint: Endpoint,
        settings: RunSettings,
    ) -> EndpointBenchmark:
        timeout = endpoint.timeout or settings.timeout
        for _ in range(settings.warmup):
            await self._request(client, endpoint, settings, timeout)

        rss_before = self._rss_sampler()
        started = self._clock()
        semaphore = asyncio.Semaphore(settings.concurrency)

        async def measured_request() -> RequestSample:
            async with semaphore:
                return await self._request(client, endpoint, settings, timeout)

        samples = await asyncio.gather(*(measured_request() for _ in range(settings.runs)))
        elapsed = max(self._clock() - started, 0.0)
        rss_after = self._rss_sampler()
        return EndpointBenchmark(
            endpoint=endpoint,
            samples=tuple(samples),
            wall_seconds=elapsed,
            rss_before_bytes=rss_before,
            rss_after_bytes=rss_after,
        )

    async def _request(
        self,
        client: httpx.AsyncClient,
        endpoint: Endpoint,
        settings: RunSettings,
        timeout: float,
    ) -> RequestSample:
        started = self._clock()
        token_times: list[float] = []
        usage_tokens: int | None = None
        payload: dict[str, Any] = {
            "model": endpoint.model,
            "messages": [{"role": "user", "content": settings.prompt}],
            "max_tokens": settings.max_tokens,
            "stream": True,
        }
        if settings.seed is not None:
            payload["seed"] = settings.seed

        def handle_event(event: SSEEvent) -> bool:
            nonlocal usage_tokens
            raw = event.data.strip()
            if not raw:
                return False
            if raw == "[DONE]":
                return True
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise _ProtocolError(f"invalid JSON in SSE data: {exc.msg}") from exc
            if not isinstance(data, Mapping):
                raise _ProtocolError("SSE data is not a JSON object")
            if data.get("error"):
                raise _ProtocolError(f"endpoint error: {_error_message(data['error'])}")

            usage = data.get("usage")
            if isinstance(usage, Mapping):
                completion_tokens = usage.get("completion_tokens")
                if (
                    isinstance(completion_tokens, int)
                    and not isinstance(completion_tokens, bool)
                    and completion_tokens >= 0
                ):
                    usage_tokens = completion_tokens

            choices = data.get("choices")
            if isinstance(choices, list):
                for choice in choices:
                    if not isinstance(choice, Mapping):
                        continue
                    delta = choice.get("delta")
                    if not isinstance(delta, Mapping):
                        continue
                    content = _content_text(delta.get("content"))
                    if content:
                        token_times.append(self._clock())
            return False

        try:
            request_timeout = httpx.Timeout(timeout)
            async with asyncio.timeout(timeout):
                async with client.stream(
                    "POST",
                    endpoint.chat_completions_url,
                    json=payload,
                    headers=endpoint.request_headers,
                    timeout=request_timeout,
                ) as response:
                    if response.status_code >= 400:
                        body = (await response.aread()).decode("utf-8", errors="replace")
                        raise _HttpStatusError(response.status_code, body)

                    parser = SSEParser()
                    finished = False
                    async for text in response.aiter_text():
                        for event in parser.feed(text):
                            if handle_event(event):
                                finished = True
                                break
                        if finished:
                            break
                    if not finished:
                        for event in parser.flush():
                            if handle_event(event):
                                break
        except _HttpStatusError as exc:
            return self._failure(
                started, f"http_{exc.status_code}", _status_message(exc), token_times
            )
        except _ProtocolError as exc:
            return self._failure(started, "protocol_error", str(exc), token_times)
        except (TimeoutError, httpx.TimeoutException) as exc:
            return self._failure(
                started, "timeout", f"request exceeded {timeout:g}s: {exc}", token_times
            )
        except httpx.RequestError as exc:
            return self._failure(
                started, "request_error", f"{type(exc).__name__}: {exc}", token_times
            )
        except Exception as exc:  # keep one bad response from aborting the whole report
            return self._failure(
                started, "unexpected_error", f"{type(exc).__name__}: {exc}", token_times
            )

        total_s = max(self._clock() - started, 0.0)
        if not token_times:
            return RequestSample(
                success=False,
                total_s=total_s,
                error_kind="empty_response",
                error_message="stream contained no content tokens",
            )

        output_tokens = usage_tokens if usage_tokens is not None else len(token_times)
        return RequestSample(
            success=True,
            total_s=total_s,
            ttft_s=max(token_times[0] - started, 0.0),
            output_tokens=output_tokens,
            token_chunks=len(token_times),
            tokens_per_second=tokens_per_second(output_tokens, token_times),
            inter_token_latencies_s=inter_token_latencies(token_times),
            used_usage=usage_tokens is not None,
        )

    def _failure(
        self,
        started: float,
        kind: str,
        message: str,
        token_times: Sequence[float],
    ) -> RequestSample:
        total_s = max(self._clock() - started, 0.0)
        return RequestSample(
            success=False,
            total_s=total_s,
            ttft_s=(max(token_times[0] - started, 0.0) if token_times else None),
            output_tokens=len(token_times),
            token_chunks=len(token_times),
            tokens_per_second=tokens_per_second(len(token_times), token_times),
            inter_token_latencies_s=inter_token_latencies(token_times),
            error_kind=kind,
            error_message=message[:500],
        )


class _ProtocolError(Exception):
    """Raised when a streamed response violates the expected chat format."""


class _HttpStatusError(Exception):
    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.body = body


def _status_message(exc: _HttpStatusError) -> str:
    body = " ".join(exc.body.split())
    return f"HTTP {exc.status_code}" + (f": {body[:300]}" if body else "")


def _content_text(content: object) -> str:
    """Extract text from a string delta or an OpenAI content-parts list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, Mapping):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _error_message(error: object) -> str:
    if isinstance(error, Mapping):
        for key in ("message", "type", "code"):
            value = error.get(key)
            if value:
                return str(value)[:300]
    if error:
        return str(error)[:300]
    return "unknown endpoint error"
