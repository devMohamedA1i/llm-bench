from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ai_llm_bench.config import (
    ConfigError,
    build_endpoints,
    expand_secret,
    load_endpoint_config,
    parse_assignment,
)
from ai_llm_bench.models import Endpoint


def _write_config(tmp_path: Path, payload: Any) -> Path:
    path = tmp_path / "endpoints.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_config_from_object_with_headers_timeout_and_env_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "secret-key")
    path = _write_config(
        tmp_path,
        {
            "endpoints": [
                {
                    "name": "remote",
                    "base_url": "https://example.test/v1",
                    "model": "small",
                    "api_key": "env:TEST_LLM_KEY",
                    "headers": {"X-Title": "bench"},
                    "timeout": 12.5,
                }
            ]
        },
    )
    endpoints = load_endpoint_config(path)
    assert len(endpoints) == 1
    endpoint = endpoints[0]
    assert endpoint.name == "remote"
    assert endpoint.model == "small"
    assert endpoint.api_key == "secret-key"
    assert endpoint.headers == {"X-Title": "bench"}
    assert endpoint.timeout == 12.5


def test_load_config_accepts_top_level_list(tmp_path: Path) -> None:
    path = _write_config(
        tmp_path,
        [{"name": "local", "base_url": "http://localhost:11434/v1", "model": "llama"}],
    )
    assert [endpoint.name for endpoint in load_endpoint_config(path)] == ["local"]


def test_load_config_requires_model(tmp_path: Path) -> None:
    path = _write_config(
        tmp_path,
        {"endpoints": [{"name": "local", "base_url": "http://localhost:11434/v1"}]},
    )
    with pytest.raises(ConfigError, match="requires a non-empty string 'model'"):
        load_endpoint_config(path)


def test_load_config_rejects_unknown_keys(tmp_path: Path) -> None:
    path = _write_config(
        tmp_path,
        {
            "endpoints": [
                {
                    "name": "local",
                    "base_url": "http://localhost:11434/v1",
                    "model": "llama",
                    "modle": "typo",
                }
            ]
        },
    )
    with pytest.raises(ConfigError, match="unknown key"):
        load_endpoint_config(path)


def test_load_config_reports_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid JSON"):
        load_endpoint_config(path)


def test_load_config_rejects_bad_timeout_and_headers(tmp_path: Path) -> None:
    base = {"name": "local", "base_url": "http://localhost:11434/v1", "model": "llama"}
    path = _write_config(tmp_path, {"endpoints": [{**base, "timeout": 0}]})
    with pytest.raises(ConfigError, match="timeout must be positive"):
        load_endpoint_config(path)
    path = _write_config(tmp_path, {"endpoints": [{**base, "headers": {"X": 1}}]})
    with pytest.raises(ConfigError, match="map strings to strings"):
        load_endpoint_config(path)


def test_load_config_rejects_duplicate_names(tmp_path: Path) -> None:
    entry = {"name": "same", "base_url": "http://localhost:1/v1", "model": "m"}
    path = _write_config(tmp_path, {"endpoints": [entry, entry]})
    with pytest.raises(ConfigError, match="duplicate endpoint name"):
        load_endpoint_config(path)


def test_build_endpoints_from_cli_with_per_endpoint_models_and_keys() -> None:
    endpoints = build_endpoints(
        endpoint_specs=[
            "local=http://localhost:11434/v1",
            "remote=https://api.example.test/v1",
        ],
        model_specs=["local=llama3.2", "remote=gpt-4o-mini"],
        api_key_specs=["remote=sk-test"],
    )
    assert [endpoint.model for endpoint in endpoints] == ["llama3.2", "gpt-4o-mini"]
    assert endpoints[0].api_key is None
    assert endpoints[1].api_key == "sk-test"
    assert endpoints[1].chat_completions_url == "https://api.example.test/v1/chat/completions"


def test_build_endpoints_default_model_applies_only_where_missing(tmp_path: Path) -> None:
    path = _write_config(
        tmp_path,
        {
            "endpoints": [
                {"name": "fixed", "base_url": "http://localhost:1/v1", "model": "fixed-model"},
                {"name": "open", "base_url": "http://localhost:2/v1", "model": "needs-model"},
            ]
        },
    )
    endpoints = build_endpoints(
        config_path=path,
        endpoint_specs=["cli=http://localhost:3/v1"],
        model_specs=["default-model"],
    )
    assert [endpoint.model for endpoint in endpoints] == [
        "fixed-model",
        "needs-model",
        "default-model",
    ]


def test_build_endpoints_cli_overrides_config_model_and_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OVERRIDE_KEY", "from-env")
    path = _write_config(
        tmp_path,
        {
            "endpoints": [
                {
                    "name": "remote",
                    "base_url": "https://example.test/v1",
                    "model": "old",
                    "api_key": "old-key",
                    "headers": {"X-Keep": "yes"},
                }
            ]
        },
    )
    endpoints = build_endpoints(
        config_path=path,
        model_specs=["remote=new"],
        api_key_specs=["remote=env:OVERRIDE_KEY"],
    )
    assert endpoints[0].model == "new"
    assert endpoints[0].api_key == "from-env"
    assert endpoints[0].headers == {"X-Keep": "yes"}


def test_build_endpoints_reports_missing_model() -> None:
    with pytest.raises(ConfigError, match="missing model for endpoint"):
        build_endpoints(endpoint_specs=["local=http://localhost:1/v1"])


def test_build_endpoints_rejects_duplicate_endpoint_names() -> None:
    with pytest.raises(ConfigError, match="duplicate endpoint name"):
        build_endpoints(
            endpoint_specs=["same=http://localhost:1/v1", "same=http://localhost:2/v1"],
            model_specs=["m"],
        )


def test_build_endpoints_rejects_unknown_model_and_api_key_names() -> None:
    with pytest.raises(ConfigError, match="unknown endpoint"):
        build_endpoints(
            endpoint_specs=["local=http://localhost:1/v1"],
            model_specs=["other=m"],
        )
    with pytest.raises(ConfigError, match="unknown endpoint"):
        build_endpoints(
            endpoint_specs=["local=http://localhost:1/v1"],
            model_specs=["local=m"],
            api_key_specs=["other=key"],
        )


def test_build_endpoints_requires_at_least_one_endpoint() -> None:
    with pytest.raises(ConfigError, match="no endpoints configured"):
        build_endpoints()


def test_parse_assignment_preserves_equals_in_value() -> None:
    assert parse_assignment("remote=a=b=c", "--api-key") == ("remote", "a=b=c")
    with pytest.raises(ConfigError, match="expects NAME=VALUE"):
        parse_assignment("missing-separator", "--endpoint")
    with pytest.raises(ConfigError, match="expects NAME=VALUE"):
        parse_assignment("=value", "--endpoint")


def test_expand_secret_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECRET_TOKEN", "abc123")
    assert expand_secret("literal") == "literal"
    assert expand_secret("env:SECRET_TOKEN") == "abc123"
    monkeypatch.delenv("SECRET_TOKEN")
    with pytest.raises(ConfigError, match="not set or empty"):
        expand_secret("env:SECRET_TOKEN")
    with pytest.raises(ConfigError, match="missing a variable name"):
        expand_secret("env:")


def test_endpoint_url_and_header_behaviour() -> None:
    endpoint = Endpoint(
        name="local",
        base_url="http://localhost:11434/v1/",
        model="llama",
        api_key="key",
        headers={"X-Custom": "1", "Authorization": "Bearer explicit"},
    )
    assert endpoint.chat_completions_url == "http://localhost:11434/v1/chat/completions"
    full = Endpoint(
        name="full",
        base_url="https://example.test/v1/chat/completions",
        model="m",
    )
    assert full.chat_completions_url == "https://example.test/v1/chat/completions"
    assert endpoint.request_headers["X-Custom"] == "1"
    assert endpoint.request_headers["Authorization"] == "Bearer explicit"
    assert "Authorization" not in full.request_headers


def test_endpoint_validates_required_fields() -> None:
    with pytest.raises(ValueError, match="missing model"):
        Endpoint(name="x", base_url="http://localhost", model=" ")
    with pytest.raises(ValueError, match="timeout must be positive"):
        Endpoint(name="x", base_url="http://localhost", model="m", timeout=0)
