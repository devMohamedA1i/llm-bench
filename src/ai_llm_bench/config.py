"""Endpoint configuration from JSON files and CLI assignments."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .models import Endpoint

_ENDPOINT_KEYS = {"name", "base_url", "model", "api_key", "headers", "timeout"}


class ConfigError(ValueError):
    """Raised when endpoint configuration is missing, malformed, or inconsistent."""


def load_endpoint_config(path: str | Path) -> list[Endpoint]:
    """Load endpoints from a JSON list or an object with an ``endpoints`` list."""
    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config file {config_path}: {exc}") from exc
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"invalid JSON in {config_path} at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc

    if isinstance(document, Mapping):
        unknown = set(document) - {"endpoints"}
        if unknown:
            raise ConfigError(f"unknown top-level config key(s): {', '.join(sorted(unknown))}")
        entries = document.get("endpoints")
        if not isinstance(entries, list):
            raise ConfigError("config object must contain an 'endpoints' list")
    elif isinstance(document, list):
        entries = document
    else:
        raise ConfigError("config must be a JSON list or an object with an 'endpoints' list")

    endpoints: list[Endpoint] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries, start=1):
        endpoint = _parse_endpoint_entry(entry, index)
        if endpoint.name in seen:
            raise ConfigError(f"duplicate endpoint name {endpoint.name!r} in {config_path}")
        seen.add(endpoint.name)
        endpoints.append(endpoint)
    return endpoints


def build_endpoints(
    *,
    config_path: str | Path | None = None,
    endpoint_specs: Sequence[str] = (),
    api_key_specs: Sequence[str] = (),
    model_specs: Sequence[str] = (),
) -> list[Endpoint]:
    """Merge config-file and CLI endpoint definitions into validated endpoints.

    CLI values override config values for the same endpoint name. ``--model``
    accepts ``name=model`` for one endpoint or a bare model id that acts as the
    default for every endpoint without an explicit model.
    """
    drafts: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    if config_path is not None:
        for endpoint in load_endpoint_config(config_path):
            drafts[endpoint.name] = {
                "base_url": endpoint.base_url,
                "model": endpoint.model,
                "api_key": endpoint.api_key,
                "headers": dict(endpoint.headers),
                "timeout": endpoint.timeout,
            }
            order.append(endpoint.name)

    for spec in endpoint_specs:
        name, base_url = parse_assignment(spec, "--endpoint")
        if name in drafts:
            raise ConfigError(f"duplicate endpoint name {name!r}")
        drafts[name] = {
            "base_url": base_url,
            "model": None,
            "api_key": None,
            "headers": {},
            "timeout": None,
        }
        order.append(name)

    if not drafts:
        raise ConfigError("no endpoints configured; pass --endpoint or --config")

    named_models: dict[str, str] = {}
    default_model: str | None = None
    for spec in model_specs:
        if "=" in spec:
            name, model = parse_assignment(spec, "--model")
            if name in named_models:
                raise ConfigError(f"duplicate --model for endpoint {name!r}")
            named_models[name] = model
        else:
            model = spec.strip()
            if not model:
                raise ConfigError("--model must not be empty")
            if default_model is not None:
                raise ConfigError("--model default specified more than once")
            default_model = model

    unknown_models = set(named_models) - set(drafts)
    if unknown_models:
        raise ConfigError(
            f"--model refers to unknown endpoint(s): {', '.join(sorted(unknown_models))}"
        )

    api_keys: dict[str, str] = {}
    for spec in api_key_specs:
        name, key = parse_assignment(spec, "--api-key")
        if name not in drafts:
            raise ConfigError(f"--api-key refers to unknown endpoint {name!r}")
        if name in api_keys:
            raise ConfigError(f"duplicate --api-key for endpoint {name!r}")
        api_keys[name] = expand_secret(key)

    missing: list[str] = []
    for name in order:
        draft = drafts[name]
        if name in named_models:
            draft["model"] = named_models[name]
        elif draft["model"] is None and default_model is not None:
            draft["model"] = default_model
        if not draft["model"]:
            missing.append(name)
        if name in api_keys:
            draft["api_key"] = api_keys[name]
    if missing:
        raise ConfigError(
            "missing model for endpoint(s): "
            + ", ".join(missing)
            + "; use --model or set model in the config file"
        )

    endpoints: list[Endpoint] = []
    for name in order:
        draft = drafts[name]
        try:
            endpoints.append(
                Endpoint(
                    name=name,
                    base_url=draft["base_url"],
                    model=draft["model"],
                    api_key=draft["api_key"],
                    headers=draft["headers"],
                    timeout=draft["timeout"],
                )
            )
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    return endpoints


def parse_assignment(raw: str, option: str) -> tuple[str, str]:
    """Parse a ``NAME=VALUE`` CLI assignment, preserving ``=`` inside VALUE."""
    name, separator, value = raw.partition("=")
    name = name.strip()
    value = value.strip()
    if not separator or not name or not value:
        raise ConfigError(f"{option} expects NAME=VALUE, got {raw!r}")
    return name, value


def expand_secret(value: str) -> str:
    """Resolve ``env:VARIABLE`` secrets without ever printing their contents."""
    if not value.startswith("env:"):
        return value
    variable = value.removeprefix("env:").strip()
    if not variable:
        raise ConfigError("env: secret reference is missing a variable name")
    resolved = os.environ.get(variable)
    if not resolved:
        raise ConfigError(f"environment variable {variable!r} is not set or empty")
    return resolved


def _parse_endpoint_entry(entry: object, index: int) -> Endpoint:
    if not isinstance(entry, Mapping):
        raise ConfigError(f"config endpoint #{index} must be an object")
    unknown = set(entry) - _ENDPOINT_KEYS
    if unknown:
        raise ConfigError(
            f"config endpoint #{index} has unknown key(s): {', '.join(sorted(unknown))}"
        )
    name = _required_string(entry, "name", index)
    base_url = _required_string(entry, "base_url", index)
    model = _required_string(entry, "model", index)

    api_key: str | None = None
    if "api_key" in entry:
        raw_key = entry["api_key"]
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ConfigError(f"config endpoint {name!r} api_key must be a non-empty string")
        api_key = expand_secret(raw_key.strip())

    headers: dict[str, str] = {}
    if "headers" in entry:
        raw_headers = entry["headers"]
        if not isinstance(raw_headers, Mapping):
            raise ConfigError(f"config endpoint {name!r} headers must be an object")
        for header_name, header_value in raw_headers.items():
            if not isinstance(header_name, str) or not isinstance(header_value, str):
                raise ConfigError(f"config endpoint {name!r} headers must map strings to strings")
            headers[header_name] = header_value

    timeout: float | None = None
    if "timeout" in entry:
        raw_timeout = entry["timeout"]
        if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, int | float):
            raise ConfigError(f"config endpoint {name!r} timeout must be a number")
        timeout = float(raw_timeout)
        if timeout <= 0:
            raise ConfigError(f"config endpoint {name!r} timeout must be positive")

    try:
        return Endpoint(
            name=name,
            base_url=base_url,
            model=model,
            api_key=api_key,
            headers=headers,
            timeout=timeout,
        )
    except ValueError as exc:
        raise ConfigError(f"config endpoint {name!r}: {exc}") from exc


def _required_string(entry: Mapping[str, object], key: str, index: int) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"config endpoint #{index} requires a non-empty string {key!r}")
    return value.strip()
