"""Typed data structures shared by the benchmark engine and CLI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final

SCHEMA_VERSION: Final = 1
TOOL_NAME: Final = "ai-llm-bench"

DEFAULT_PROMPT: Final = (
    "Explain in three short paragraphs why time-to-first-token matters for "
    "interactive LLM applications, and name one technique that reduces it."
)


@dataclass(frozen=True, slots=True)
class Endpoint:
    """An OpenAI-compatible chat-completions endpoint."""

    name: str
    base_url: str
    model: str
    api_key: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("endpoint name must not be empty")
        if not self.base_url.strip():
            raise ValueError(f"endpoint {self.name!r} is missing base_url")
        if not self.model.strip():
            raise ValueError(f"endpoint {self.name!r} is missing model")
        if self.timeout is not None and self.timeout <= 0:
            raise ValueError(f"endpoint {self.name!r} timeout must be positive")
        if self.api_key is not None and not self.api_key:
            raise ValueError(f"endpoint {self.name!r} api_key must not be empty")
        for key, value in self.headers.items():
            if not isinstance(key, str) or not key or not isinstance(value, str):
                raise ValueError(f"endpoint {self.name!r} has an invalid header")

    @property
    def chat_completions_url(self) -> str:
        """Return the full chat-completions URL, tolerating a complete base URL."""
        base = self.base_url.strip().rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    @property
    def request_headers(self) -> dict[str, str]:
        """Build request headers; explicit endpoint headers win over defaults."""
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.headers)
        return headers


@dataclass(frozen=True, slots=True)
class RunSettings:
    """Settings that apply to every endpoint in a benchmark run."""

    runs: int = 5
    warmup: int = 1
    concurrency: int = 1
    prompt: str = DEFAULT_PROMPT
    max_tokens: int = 128
    timeout: float = 60.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.runs < 1:
            raise ValueError("runs must be at least 1")
        if self.warmup < 0:
            raise ValueError("warmup must be zero or greater")
        if self.concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if not self.prompt.strip():
            raise ValueError("prompt must not be empty")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "runs": self.runs,
            "warmup": self.warmup,
            "concurrency": self.concurrency,
            "prompt": self.prompt,
            "max_tokens": self.max_tokens,
            "timeout_s": self.timeout,
            "seed": self.seed,
        }


@dataclass(frozen=True, slots=True)
class RequestSample:
    """Measurements from one HTTP request."""

    success: bool
    total_s: float
    ttft_s: float | None = None
    output_tokens: int = 0
    token_chunks: int = 0
    tokens_per_second: float | None = None
    inter_token_latencies_s: tuple[float, ...] = ()
    used_usage: bool = False
    error_kind: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "ttft_ms": _ms(self.ttft_s),
            "latency_ms": _ms(self.total_s),
            "output_tokens": self.output_tokens,
            "token_chunks": self.token_chunks,
            "tokens_per_second": _round(self.tokens_per_second),
            "used_usage": self.used_usage,
            "error_kind": self.error_kind,
            "error_message": self.error_message,
        }


@dataclass(frozen=True, slots=True)
class EndpointBenchmark:
    """Raw output for one endpoint, before summary statistics are computed."""

    endpoint: Endpoint
    samples: tuple[RequestSample, ...]
    wall_seconds: float
    rss_before_bytes: int
    rss_after_bytes: int


@dataclass(frozen=True, slots=True)
class Distribution:
    """A distribution of numeric samples."""

    p50: float
    p95: float
    mean: float


@dataclass(frozen=True, slots=True)
class EndpointSummary:
    """Aggregated metrics for one endpoint."""

    name: str
    base_url: str
    model: str
    runs: int
    succeeded: int
    failed: int
    success_rate: float
    ttft: Distribution | None
    latency: Distribution | None
    inter_token_latency: Distribution | None
    tokens_per_second: Distribution | None
    mean_output_tokens: float
    total_output_tokens: int
    requests_per_second: float
    duration_s: float
    rss_before_bytes: int
    rss_after_bytes: int
    errors: dict[str, int]
    samples: tuple[RequestSample, ...]

    @property
    def memory_delta_bytes(self) -> int:
        return self.rss_after_bytes - self.rss_before_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "requests": {
                "total": self.runs,
                "succeeded": self.succeeded,
                "failed": self.failed,
                "success_rate": round(self.success_rate, 6),
            },
            "duration_s": round(self.duration_s, 6),
            "requests_per_second": round(self.requests_per_second, 3),
            "ttft_ms": _stats_dict(self.ttft, scale=1000.0),
            "latency_ms": _stats_dict(self.latency, scale=1000.0),
            "inter_token_latency_ms": _stats_dict(self.inter_token_latency, scale=1000.0),
            "tokens_per_second": _stats_dict(self.tokens_per_second),
            "output_tokens": {
                "total": self.total_output_tokens,
                "mean": round(self.mean_output_tokens, 3),
            },
            "memory": {
                "rss_before_bytes": self.rss_before_bytes,
                "rss_after_bytes": self.rss_after_bytes,
                "delta_bytes": self.memory_delta_bytes,
            },
            "errors": dict(sorted(self.errors.items())),
            "samples": [sample.to_dict() for sample in self.samples],
        }


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """The complete result of a benchmark run."""

    settings: RunSettings
    endpoints: tuple[EndpointSummary, ...]

    @property
    def failed_requests(self) -> int:
        return sum(endpoint.failed for endpoint in self.endpoints)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "tool": TOOL_NAME,
            "settings": self.settings.to_dict(),
            "endpoints": [endpoint.to_dict() for endpoint in self.endpoints],
        }


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds * 1000.0, 3)


def _stats_dict(stats: Distribution | None, *, scale: float = 1.0) -> dict[str, float] | None:
    if stats is None:
        return None
    return {
        "p50": round(stats.p50 * scale, 3),
        "p95": round(stats.p95 * scale, 3),
        "mean": round(stats.mean * scale, 3),
    }
