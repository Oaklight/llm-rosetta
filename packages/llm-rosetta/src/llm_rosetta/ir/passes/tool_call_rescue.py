"""Rescue a tool call a model wrote into assistant text.

Some chat templates have no structured tool-call field: the model writes the
call into its text.  This module holds the format-agnostic Hermes dialect
(``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``) and the safety
gates around it.

A call is rescued only when it is complete, occupies a line of its own, its
name was declared by the request, and the assistant turn did not already carry
a structured call.  Prose that mentions the marker, an inline example, a
partial marker, or an undeclared name stays text; a detected but unparsed
marker is reported so the caller can see the miss.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from ...conversion_warnings import report_loss

_OPEN = "<tool_call>"
_CLOSE = "</tool_call>"
#: A marker on its own line.  An inline example is prose; a fenced example is
#: still text-only ambiguity the protocol cannot resolve.
_COMPLETE = re.compile(
    r"^[ \t]*<tool_call>\s*(\{.*?\})\s*</tool_call>[ \t]*(?:\n|$)",
    re.M | re.S,
)
_LINE = re.compile(r"[ \t]*<tool_call>\s*(\{.*?\})\s*</tool_call>[ \t]*", re.S)


@dataclass
class RescueResult:
    """What one text produced: its surviving text and any rescued calls."""

    text: str
    calls: list[dict[str, Any]] = field(default_factory=list)


def _declared_names(tools: list[dict[str, Any]] | None) -> set[str]:
    names: set[str] = set()
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        name = tool.get("name")
        if isinstance(name, str):
            names.add(name)
    return names


def _parse_call(
    raw: str, declared: set[str], occurrence: int = 0
) -> dict[str, Any] | None:
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(value, dict):
        return None
    name = value.get("name")
    if not isinstance(name, str) or name not in declared:
        return None
    args = value.get("arguments", value.get("parameters", {}))
    if not isinstance(args, dict):
        return None
    digest = hashlib.sha256(
        f"{name}:{json.dumps(args, sort_keys=True)}:{occurrence}".encode()
    ).hexdigest()[:16]
    return {
        "type": "tool_call",
        "tool_call_id": f"rescued_{digest}",
        "tool_name": name,
        "tool_input": args,
        "tool_type": "function",
    }


def _report_unparsed() -> None:
    report_loss(
        "a Hermes tool-call marker was present but not a complete "
        "call to a declared tool; it stayed text"
    )


def rescue_hermes_text(
    text: str,
    tools: list[dict[str, Any]] | None,
    *,
    already_has_call: bool = False,
) -> RescueResult:
    """Rescue whole, line-isolated Hermes calls from one assistant text.

    Args:
        text: The assistant text to inspect.
        tools: The request's declared tools; only their names may be called.
        already_has_call: The turn already carries a structured tool call, so
            the text is left alone.

    Returns:
        The text with rescued marker lines removed, plus the IR tool calls.
    """
    declared = _declared_names(tools)
    if already_has_call or not declared or _OPEN not in text:
        return RescueResult(text)
    calls: list[dict[str, Any]] = []

    def replace(match: re.Match[str]) -> str:
        call = _parse_call(match.group(1), declared, len(calls))
        if call is None:
            _report_unparsed()
            return match.group(0)
        calls.append(call)
        return ""

    return RescueResult(_COMPLETE.sub(replace, text), calls)


def _text_event(text: str) -> dict[str, Any]:
    return {"type": "text_delta", "text": text}


def _call_events(call: dict[str, Any]) -> list[dict[str, Any]]:
    """The IR events one rescued call needs: a start and its whole arguments."""
    return [
        {
            "type": "tool_call_start",
            "tool_call_id": call["tool_call_id"],
            "tool_name": call["tool_name"],
            "tool_type": "function",
        },
        {
            "type": "tool_call_delta",
            "tool_call_id": call["tool_call_id"],
            "arguments_delta": json.dumps(call["tool_input"], ensure_ascii=False),
        },
    ]


def _line_could_be_marker(prefix: str) -> bool:
    """Whether a newline-less line prefix may still become a marker line."""
    rest = prefix.lstrip(" \t")
    if not rest:
        return True
    return _OPEN.startswith(rest) or rest.startswith(_OPEN)


@dataclass
class HermesStreamRescuer:
    """Line-aware prefix state for Hermes markers split across stream chunks.

    A marker must occupy a line of its own, exactly as on the body path.  A
    line that may still become one is held until it closes; ordinary lines are
    released immediately.  The buffered marker may span chunks (and JSON may
    span lines) as long as the closing tag arrives before :meth:`finish`.
    """

    tools: list[dict[str, Any]] | None
    already_has_call: bool = False
    _buffer: str = ""
    _candidate: bool = False
    _call_count: int = 0

    def push(self, fragment: str) -> list[dict[str, Any]]:
        """Consume one text fragment and return the events it releases."""
        if self.already_has_call:
            return [_text_event(fragment)]
        self._buffer += fragment
        events: list[dict[str, Any]] = []
        while True:
            if self._candidate:
                if _CLOSE not in self._buffer:
                    break
                close = self._buffer.index(_CLOSE) + len(_CLOSE)
                newline = self._buffer.find("\n", close)
                if newline < 0:
                    break
                line, self._buffer = (
                    self._buffer[: newline + 1],
                    self._buffer[newline + 1 :],
                )
                self._candidate = False
                events.extend(self._consume_marker_line(line))
                continue
            if "\n" not in self._buffer:
                break
            line, self._buffer = self._buffer.split("\n", 1)
            line += "\n"
            if line.lstrip(" \t").startswith(_OPEN):
                if _CLOSE in line:
                    events.extend(self._consume_marker_line(line))
                else:
                    self._candidate = True
                    self._buffer = line + self._buffer
                continue
            events.append(_text_event(line))
        if (
            not self._candidate
            and self._buffer
            and not _line_could_be_marker(self._buffer)
        ):
            events.append(_text_event(self._buffer))
            self._buffer = ""
        return events

    def finish(self) -> list[dict[str, Any]]:
        """Decide the final line, then release any incomplete marker as text."""
        if not self._buffer:
            return []
        line, self._buffer = self._buffer, ""
        candidate, self._candidate = self._candidate, False
        if candidate or (line.lstrip(" \t").startswith(_OPEN) and _CLOSE in line):
            return self._consume_marker_line(line)
        return [_text_event(line)]

    def abort(self) -> list[dict[str, Any]]:
        """Release buffered text verbatim (a structured call took over)."""
        if not self._buffer:
            return []
        out = [_text_event(self._buffer)]
        self._buffer = ""
        self._candidate = False
        return out

    def _consume_marker_line(self, line: str) -> list[dict[str, Any]]:
        body = line.removesuffix("\n").removesuffix("\r")
        match = _LINE.fullmatch(body)
        if match is None:
            return [_text_event(line)]
        call = _parse_call(
            match.group(1), _declared_names(self.tools), self._call_count
        )
        if call is None:
            _report_unparsed()
            return [_text_event(line)]
        self._call_count += 1
        return _call_events(call)
