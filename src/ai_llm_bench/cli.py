"""Command-line interface for ai-llm-bench."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence

import httpx

from . import __version__
from .config import ConfigError, build_endpoints
from .engine import BenchmarkEngine
from .models import DEFAULT_PROMPT, TOOL_NAME, BenchmarkReport, EndpointSummary, RunSettings

_TABLE_HEADERS = (
    "Endpoint",
    "Model",
    "Req",
    "OK",
    "Err",
    "TTFT p50",
    "TTFT p95",
    "Lat p50",
    "Lat p95",
    "tok/s",
    "ITL p50",
    "ITL p95",
    "Req/s",
    "RSS delta",
)
_LEFT_ALIGNED = {0, 1}


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser (exposed for help-text tests)."""
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Measure TTFT, decode throughput, inter-token latency, request rate, "
            "and process memory delta for OpenAI-compatible chat endpoints."
        ),
        epilog=(
            "example: ai-llm-bench --endpoint local=http://localhost:11434/v1 "
            "--model local=llama3.2 --runs 5 --json"
        ),
    )
    parser.add_argument(
        "--endpoint",
        action="append",
        default=[],
        metavar="NAME=URL",
        help="endpoint name and base URL; repeat for multiple endpoints",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="[NAME=]MODEL",
        help="per-endpoint model (NAME=MODEL) or a default model for unnamed endpoints",
    )
    parser.add_argument(
        "--api-key",
        action="append",
        default=[],
        metavar="NAME=KEY",
        help="bearer token per endpoint; use env:VARIABLE to read it from the environment",
    )
    parser.add_argument(
        "--config",
        metavar="FILE",
        help="JSON endpoint config (model, api_key, headers, timeout)",
    )
    parser.add_argument("--runs", type=_positive_int, default=5, help="measured runs per endpoint")
    parser.add_argument(
        "--warmup", type=_non_negative_int, default=1, help="unmeasured warmup requests"
    )
    parser.add_argument(
        "--concurrency", type=_positive_int, default=1, help="concurrent measured requests"
    )
    parser.add_argument(
        "--prompt", default=DEFAULT_PROMPT, help="user prompt sent to every request"
    )
    parser.add_argument(
        "--max-tokens", type=_positive_int, default=128, help="maximum generated tokens"
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=60.0,
        help="request timeout in seconds when the endpoint has none (default: 60)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="sampling seed forwarded to endpoints that support deterministic decoding",
    )
    parser.add_argument("--json", action="store_true", dest="json_output", help="emit JSON")
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="exit 1 when any measured request fails",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """Run the CLI and return a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        endpoints = build_endpoints(
            config_path=args.config,
            endpoint_specs=args.endpoint,
            api_key_specs=args.api_key,
            model_specs=args.model,
        )
        settings = RunSettings(
            runs=args.runs,
            warmup=args.warmup,
            concurrency=args.concurrency,
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            seed=args.seed,
        )
        report = asyncio.run(BenchmarkEngine(transport=transport).run(endpoints, settings))
    except (ConfigError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130

    if args.json_output:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_report(report))
    if args.fail_on_error and report.failed_requests:
        return 1
    return 0


def format_report(report: BenchmarkReport) -> str:
    """Render an aligned, human-readable report."""
    settings = report.settings
    lines = [
        f"{TOOL_NAME} | runs={settings.runs} warmup={settings.warmup} "
        f"concurrency={settings.concurrency} max_tokens={settings.max_tokens} "
        f"timeout={settings.timeout:g}s",
        f"prompt: {_truncate(settings.prompt, 88)}",
        "",
    ]
    rows = [_table_row(endpoint) for endpoint in report.endpoints]
    widths = [
        max(len(header), *(len(row[index]) for row in rows)) if rows else len(header)
        for index, header in enumerate(_TABLE_HEADERS)
    ]

    def render(values: Sequence[str]) -> str:
        cells = [
            value.ljust(width) if index in _LEFT_ALIGNED else value.rjust(width)
            for index, (value, width) in enumerate(zip(values, widths, strict=True))
        ]
        return "  ".join(cells).rstrip()

    lines.append(render(_TABLE_HEADERS))
    lines.append("  ".join("-" * width for width in widths))
    lines.extend(render(row) for row in rows)

    failures = [
        f"{endpoint.name} "
        + ", ".join(f"{kind}={count}" for kind, count in endpoint.errors.items())
        for endpoint in report.endpoints
        if endpoint.errors
    ]
    if failures:
        lines.append("")
        lines.append("failures: " + "; ".join(failures))
    lines.append("")
    lines.append(
        "durations in ms; ITL = inter-token latency; tok/s excludes TTFT; "
        "RSS delta = process RSS before/after each endpoint run"
    )
    return "\n".join(lines)


def _table_row(endpoint: EndpointSummary) -> list[str]:
    return [
        endpoint.name,
        endpoint.model,
        str(endpoint.runs),
        str(endpoint.succeeded),
        str(endpoint.failed),
        _format_ms(endpoint.ttft.p50 if endpoint.ttft else None),
        _format_ms(endpoint.ttft.p95 if endpoint.ttft else None),
        _format_ms(endpoint.latency.p50 if endpoint.latency else None),
        _format_ms(endpoint.latency.p95 if endpoint.latency else None),
        _format_number(endpoint.tokens_per_second.mean if endpoint.tokens_per_second else None, 1),
        _format_ms(endpoint.inter_token_latency.p50 if endpoint.inter_token_latency else None),
        _format_ms(endpoint.inter_token_latency.p95 if endpoint.inter_token_latency else None),
        f"{endpoint.requests_per_second:.2f}",
        _format_bytes(endpoint.memory_delta_bytes),
    ]


def _format_ms(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    return f"{seconds * 1000.0:.1f}"


def _format_number(value: float | None, digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _format_bytes(delta: int) -> str:
    sign = "+" if delta > 0 else ("-" if delta < 0 else "")
    size = float(abs(delta))
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024.0 or unit == "GiB":
            if unit == "B":
                return f"{sign}{int(size)} B"
            return f"{sign}{size:.1f} {unit}"
        size /= 1024.0
    return f"{sign}{size:.1f} GiB"


def _truncate(value: str, limit: int) -> str:
    flat = " ".join(value.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 3].rstrip() + "..."


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be zero or greater")
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed
