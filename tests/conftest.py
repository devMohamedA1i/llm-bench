from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import pytest


def _event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@pytest.fixture
def sse_body():
    """Build a realistic streaming chat-completions body."""

    def build(
        contents: Sequence[str],
        *,
        usage: int | None = None,
        done: bool = True,
        role: bool = True,
    ) -> bytes:
        events: list[str] = []
        if role:
            events.append(_event({"choices": [{"index": 0, "delta": {"role": "assistant"}}]}))
        for content in contents:
            events.append(_event({"choices": [{"index": 0, "delta": {"content": content}}]}))
        if usage is not None:
            events.append(_event({"choices": [], "usage": {"completion_tokens": usage}}))
        if done:
            events.append("data: [DONE]\n\n")
        return "".join(events).encode()

    return build
