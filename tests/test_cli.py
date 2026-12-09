from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from ai_llm_bench.cli import main


def _transport(body: bytes, status: int = 200) -> httpx.MockTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=body)

    return httpx.MockTransport(handler)


def _base_args(*extra: str) -> list[str]:
    return [
        "--endpoint",
        "local=http://localhost:11434/v1",
        "--model",
        "local=llama3.2",
        "--runs",
        "2",
        "--warmup",
        "0",
        *extra,
    ]


def test_cli_json_output_has_documented_schema(
    sse_body, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        _base_args("--json", "--max-tokens", "8", "--seed", "4"),
        transport=_transport(sse_body(["a", "b"], usage=4)),
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == 1
    assert payload["tool"] == "ai-llm-bench"
    assert payload["settings"]["runs"] == 2
    assert payload["settings"]["warmup"] == 0
    assert payload["settings"]["max_tokens"] == 8
    assert payload["settings"]["seed"] == 4
    assert len(payload["endpoints"]) == 1
    endpoint = payload["endpoints"][0]
    assert endpoint["name"] == "local"
    assert endpoint["model"] == "llama3.2"
    assert endpoint["base_url"] == "http://localhost:11434/v1"
    assert endpoint["requests"] == {
        "total": 2,
        "succeeded": 2,
        "failed": 0,
        "success_rate": 1.0,
    }
    assert endpoint["output_tokens"] == {"total": 8, "mean": 4.0}
    assert set(endpoint["ttft_ms"]) == {"p50", "p95", "mean"}
    assert set(endpoint["latency_ms"]) == {"p50", "p95", "mean"}
    assert set(endpoint["inter_token_latency_ms"]) == {"p50", "p95", "mean"}
    assert set(endpoint["tokens_per_second"]) == {"p50", "p95", "mean"}
    assert endpoint["memory"]["delta_bytes"] == (
        endpoint["memory"]["rss_after_bytes"] - endpoint["memory"]["rss_before_bytes"]
    )
    assert len(endpoint["samples"]) == 2
    assert endpoint["samples"][0]["output_tokens"] == 4
    assert endpoint["samples"][0]["used_usage"] is True


def test_cli_human_output_is_an_aligned_table(sse_body, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(_base_args("--prompt", "hello"), transport=_transport(sse_body(["one", "two"])))
    assert code == 0
    output = capsys.readouterr().out
    lines = output.splitlines()
    header = next(line for line in lines if line.startswith("Endpoint"))
    assert "TTFT p50" in header
    assert "ITL p95" in header
    assert "RSS delta" in header
    row = next(line for line in lines if line.startswith("local"))
    assert re.match(r"local\s+llama3\.2\s+2\s+2\s+0\s+", row)
    assert "prompt: hello" in output
    assert lines[-1].startswith("durations in ms")


def test_cli_human_output_contains_failure_breakdown(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(_base_args(), transport=_transport(b"nope", status=503))
    assert code == 0
    output = capsys.readouterr().out
    assert "failures: local http_503=2" in output
    assert "durations in ms" in output


def test_cli_fail_on_error_controls_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(_base_args(), transport=_transport(b"nope", status=500)) == 0
    assert main(_base_args("--fail-on-error"), transport=_transport(b"nope", status=500)) == 1
    capsys.readouterr()


def test_cli_reads_config_file_and_cli_model_override(
    tmp_path: Path, sse_body, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "endpoints.json"
    config.write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "name": "local",
                        "base_url": "http://localhost:11434/v1",
                        "model": "old-model",
                        "headers": {"X-Test": "yes"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    code = main(
        [
            "--config",
            str(config),
            "--model",
            "local=new-model",
            "--runs",
            "1",
            "--warmup",
            "0",
            "--json",
        ],
        transport=_transport(sse_body(["token"])),
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["endpoints"][0]["model"] == "new-model"
    assert payload["endpoints"][0]["requests"]["total"] == 1


def test_cli_reports_config_errors_to_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "bad.json"
    config.write_text(
        json.dumps({"endpoints": [{"name": "local", "base_url": "http://localhost:1/v1"}]}),
        encoding="utf-8",
    )
    code = main(["--config", str(config), "--json"])
    assert code == 2
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert "model" in captured.err
    assert captured.out == ""


def test_cli_reports_missing_endpoint_configuration(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--json"]) == 2
    assert "no endpoints configured" in capsys.readouterr().err


def test_cli_reports_unknown_api_key_endpoint(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(_base_args("--api-key", "other=key"))
    assert code == 2
    assert "unknown endpoint" in capsys.readouterr().err


def test_cli_rejects_invalid_numeric_flags() -> None:
    with pytest.raises(SystemExit) as runs_error:
        main(["--runs", "0", "--endpoint", "local=http://localhost:1/v1", "--model", "m"])
    assert runs_error.value.code == 2
    with pytest.raises(SystemExit) as timeout_error:
        main(
            [
                "--timeout",
                "-1",
                "--endpoint",
                "local=http://localhost:1/v1",
                "--model",
                "m",
            ]
        )
    assert timeout_error.value.code == 2


def test_cli_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--version"])
    assert error.value.code == 0
    assert "ai-llm-bench 0.1.0" in capsys.readouterr().out


def test_cli_sends_seed_and_max_tokens_to_request(
    sse_body, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, content=sse_body(["token"]))

    code = main(
        _base_args("--json", "--seed", "11", "--max-tokens", "33", "--prompt", "say hi"),
        transport=httpx.MockTransport(handler),
    )
    assert code == 0
    capsys.readouterr()
    assert captured["seed"] == 11
    assert captured["max_tokens"] == 33
    assert captured["messages"] == [{"role": "user", "content": "say hi"}]
    assert captured["stream"] is True
