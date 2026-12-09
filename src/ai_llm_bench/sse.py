"""Incremental Server-Sent Events parsing that survives arbitrary chunk boundaries."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SSEEvent:
    """A single dispatched SSE event."""

    data: str
    event: str | None = None
    id: str | None = None
    retry: int | None = None


class SSEParser:
    """Parse SSE text incrementally.

    ``feed`` accepts decoded text chunks of any size, including chunks that split
    a field, a line, or a blank-line event delimiter. It returns only complete
    events; call ``flush`` once the stream ends to dispatch a final event that
    was not followed by a blank line.
    """

    __slots__ = ("_buffer", "_data_lines", "_event", "_id", "_retry")

    def __init__(self) -> None:
        self._buffer = ""
        self._data_lines: list[str] = []
        self._event: str | None = None
        self._id: str | None = None
        self._retry: int | None = None

    def feed(self, chunk: str) -> list[SSEEvent]:
        if not isinstance(chunk, str):
            raise TypeError("SSEParser.feed expects decoded text, not bytes")
        self._buffer += chunk
        events: list[SSEEvent] = []
        while True:
            line, remainder = self._take_line(self._buffer)
            if line is None:
                break
            self._buffer = remainder
            self._consume_line(line, events)
        return events

    def flush(self) -> list[SSEEvent]:
        """Dispatch buffered text and any unterminated final event."""
        events: list[SSEEvent] = []
        if self._buffer:
            pending = self._buffer
            self._buffer = ""
            events.extend(self.feed(pending + "\n"))
        if self._data_lines:
            events.append(self._dispatch())
        return events

    @staticmethod
    def _take_line(buffer: str) -> tuple[str | None, str]:
        """Split off one line, treating CRLF, LF, and CR as line endings."""
        for index, character in enumerate(buffer):
            if character == "\n":
                return buffer[:index], buffer[index + 1 :]
            if character == "\r":
                if index + 1 == len(buffer):
                    return None, buffer
                if buffer[index + 1] == "\n":
                    return buffer[:index], buffer[index + 2 :]
                return buffer[:index], buffer[index + 1 :]
        return None, buffer

    def _consume_line(self, line: str, events: list[SSEEvent]) -> None:
        if line == "":
            if self._data_lines:
                events.append(self._dispatch())
            return
        if line.startswith(":"):
            return
        if ":" in line:
            field, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            field, value = line, ""
        if field == "data":
            self._data_lines.append(value)
        elif field == "event":
            self._event = value
        elif field == "id":
            self._id = value
        elif field == "retry" and value.isdigit():
            self._retry = int(value)

    def _dispatch(self) -> SSEEvent:
        event = SSEEvent(
            data="\n".join(self._data_lines),
            event=self._event,
            id=self._id,
            retry=self._retry,
        )
        self._data_lines = []
        self._event = None
        self._id = None
        self._retry = None
        return event


def parse_sse(text: str) -> list[SSEEvent]:
    """Parse a complete SSE document."""
    parser = SSEParser()
    return [*parser.feed(text), *parser.flush()]
