from __future__ import annotations

import json

import pytest

from ai_llm_bench.sse import SSEParser, parse_sse


def test_parse_single_event_from_complete_document() -> None:
    events = parse_sse('data: {"ok": true}\n\n')
    assert len(events) == 1
    assert json.loads(events[0].data) == {"ok": True}
    assert events[0].event is None
    assert events[0].id is None
    assert events[0].retry is None


def test_parser_survives_every_single_character_chunk() -> None:
    document = (
        'event: message\nid: 42\nretry: 1500\ndata: {"choices": [\n'
        'data: {"delta": {"content": "hi"}}]}\n\n'
    )
    parser = SSEParser()
    events = []
    for character in document:
        events.extend(parser.feed(character))
    assert len(events) == 1
    assert events[0].event == "message"
    assert events[0].id == "42"
    assert events[0].retry == 1500
    assert json.loads(events[0].data) == {"choices": [{"delta": {"content": "hi"}}]}


def test_parser_dispatches_multiple_events_in_one_chunk() -> None:
    parser = SSEParser()
    events = parser.feed("data: one\n\ndata: two\n\ndata: three\n\n")
    assert [event.data for event in events] == ["one", "two", "three"]


def test_parser_handles_crlf_split_across_chunks() -> None:
    parser = SSEParser()
    assert parser.feed("data: first\r") == []
    events = parser.feed("\n\r\ndata: second\r\n\r\n")
    assert [event.data for event in events] == ["first", "second"]


def test_parser_handles_lone_cr_line_endings() -> None:
    parser = SSEParser()
    events = parser.feed("data: alpha\r\rdata: beta\r\r")
    events.extend(parser.flush())
    assert [event.data for event in events] == ["alpha", "beta"]


def test_parser_joins_multiline_data_with_newline() -> None:
    parser = SSEParser()
    events = parser.feed('data: {"a":\ndata: 1}\n\n')
    assert len(events) == 1
    assert events[0].data == '{"a":\n1}'


def test_parser_ignores_comments_and_events_without_data() -> None:
    parser = SSEParser()
    events = parser.feed(": keep-alive\n\nevent: ping\n\nid: 9\n\n")
    assert events == []


def test_parser_flushes_unterminated_final_event() -> None:
    parser = SSEParser()
    assert parser.feed("data: tail") == []
    events = parser.flush()
    assert len(events) == 1
    assert events[0].data == "tail"
    assert parser.flush() == []


def test_parser_preserves_done_marker_and_trailing_data() -> None:
    events = parse_sse("data: [DONE]\n\ndata: ignored-after-done\n\n")
    assert [event.data for event in events] == ["[DONE]", "ignored-after-done"]


def test_parser_removes_one_leading_space_only() -> None:
    events = parse_sse("data:  two spaces\n\n")
    assert events[0].data == " two spaces"


def test_parser_rejects_bytes_input() -> None:
    parser = SSEParser()
    with pytest.raises(TypeError, match="decoded text"):
        parser.feed(b"data: nope\n\n")  # type: ignore[arg-type]
