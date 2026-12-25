"""Rescue a tool call a model wrote into assistant text.

Some chat templates have no structured tool-call field: the model writes the
call into its text.  This module holds the Hermes dialect
(``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``), the Mistral
dialect (``[TOOL_CALLS][{"name": ..., "arguments": {...}}]``), the Llama 3
dialect (``<|python_tag|>{"name": ..., "arguments": {...}}``), the Qwen3
XML dialect (``<tool_call><function=NAME>...</function></tool_call>``), the
Kimi K2 section dialect, the XML invoke dialect
(``<function_calls><invoke name="NAME">...</invoke></function_calls>``), the
JSON fence dialect (a ```` ```json ```` block holding
``{"name": ..., "arguments": {...}}``), and the safety gates around them.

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
from typing import Any, Literal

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
_MISTRAL_OPEN = "[TOOL_CALLS]"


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


def _report_unparsed(dialect: str) -> None:
    report_loss(
        f"a {dialect} tool-call marker was present but not a complete "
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
            _report_unparsed("Hermes")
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


def _line_could_be_marker(prefix: str, opening: str = _OPEN) -> bool:
    """Whether a newline-less line prefix may still become a marker line."""
    rest = prefix.lstrip(" \t")
    if not rest:
        return True
    return opening.startswith(rest) or rest.startswith(opening)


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
            _report_unparsed("Hermes")
            return [_text_event(line)]
        self._call_count += 1
        return _call_events(call)


_MISTRAL_LINE = re.compile(r"[ \t]*\[TOOL_CALLS\][ \t]*(.*?)[ \t]*")


def _mistral_marker_detected(text: str, *, minimum: int = 2) -> bool:
    if _MISTRAL_OPEN in text:
        return True
    return any(
        len(text) - start >= minimum and _MISTRAL_OPEN.startswith(text[start:])
        for start, char in enumerate(text)
        if char == "["
    )


def _parse_mistral_calls(
    raw: str, declared: set[str], occurrence: int = 0
) -> list[dict[str, Any]] | None:
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(value, list) or not value:
        return None
    calls: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            return None
        call = _parse_call(json.dumps(item), declared, occurrence + len(calls))
        if call is None:
            return None
        calls.append(call)
    return calls


def _parse_mistral_line(
    line: str, declared: set[str], occurrence: int = 0
) -> list[dict[str, Any]] | None:
    match = _MISTRAL_LINE.fullmatch(line)
    if match is None:
        return None
    return _parse_mistral_calls(match.group(1), declared, occurrence)


def rescue_mistral_text(
    text: str,
    tools: list[dict[str, Any]] | None,
    *,
    already_has_call: bool = False,
) -> RescueResult:
    """Rescue complete, line-isolated Mistral call arrays from assistant text."""
    declared = _declared_names(tools)
    if already_has_call or not declared or not _mistral_marker_detected(text):
        return RescueResult(text)
    calls: list[dict[str, Any]] = []
    surviving: list[str] = []
    for line in text.splitlines(keepends=True):
        body = line.removesuffix("\n").removesuffix("\r")
        if not body.lstrip(" \t").startswith(_MISTRAL_OPEN):
            if _mistral_marker_detected(body):
                _report_unparsed("Mistral")
            surviving.append(line)
            continue
        parsed = _parse_mistral_line(body, declared, len(calls))
        if parsed is None:
            _report_unparsed("Mistral")
            surviving.append(line)
            continue
        calls.extend(parsed)
    return RescueResult("".join(surviving), calls)


@dataclass
class MistralStreamRescuer(HermesStreamRescuer):
    """Line-aware prefix state for Mistral markers split across chunks."""

    def push(self, fragment: str) -> list[dict[str, Any]]:
        if self.already_has_call:
            return [_text_event(fragment)]
        self._buffer += fragment
        events: list[dict[str, Any]] = []
        while True:
            if "\n" not in self._buffer:
                break
            line, self._buffer = self._buffer.split("\n", 1)
            line += "\n"
            if line.lstrip(" \t").startswith(_MISTRAL_OPEN):
                events.extend(self._consume_marker_line(line))
            else:
                if _mistral_marker_detected(line.rstrip("\r\n")):
                    _report_unparsed("Mistral")
                events.append(_text_event(line))
        could_be_marker = _line_could_be_marker(
            self._buffer, _MISTRAL_OPEN
        ) or _mistral_marker_detected(self._buffer, minimum=1)
        if self._buffer and not could_be_marker:
            if _mistral_marker_detected(self._buffer):
                _report_unparsed("Mistral")
            events.append(_text_event(self._buffer))
            self._buffer = ""
        return events

    def finish(self) -> list[dict[str, Any]]:
        if not self._buffer:
            return []
        line, self._buffer = self._buffer, ""
        self._candidate = False
        if line.lstrip(" \t").startswith(_MISTRAL_OPEN):
            return self._consume_marker_line(line)
        if _mistral_marker_detected(line):
            _report_unparsed("Mistral")
        return [_text_event(line)]

    def _consume_marker_line(self, line: str) -> list[dict[str, Any]]:
        body = line.removesuffix("\n").removesuffix("\r")
        calls = _parse_mistral_line(body, _declared_names(self.tools), self._call_count)
        if calls is None:
            _report_unparsed("Mistral")
            return [_text_event(line)]
        self._call_count += len(calls)
        return [event for call in calls for event in _call_events(call)]


_LLAMA3_OPEN = "<|python_tag|>"


def _llama3_marker_detected(text: str, *, minimum: int = 2) -> bool:
    if _LLAMA3_OPEN in text:
        return True
    return any(
        len(text) - start >= minimum and _LLAMA3_OPEN.startswith(text[start:])
        for start, char in enumerate(text)
        if char == "<"
    )


def _llama3_calls(
    value: Any, declared: set[str], occurrence: int = 0
) -> list[dict[str, Any]] | None:
    items = value if isinstance(value, list) else [value]
    if not items:
        return None
    calls: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            return None
        call = _parse_call(json.dumps(item), declared, occurrence + len(calls))
        if call is None:
            return None
        calls.append(call)
    return calls


@dataclass
class Llama3StreamRescuer:
    """Incremental parser for line-anchored Llama 3 JSON tool calls."""

    tools: list[dict[str, Any]] | None
    already_has_call: bool = False
    _buffer: str = ""
    _candidate: bool = False
    _call_count: int = 0
    _decoder: json.JSONDecoder = field(default_factory=json.JSONDecoder, init=False)

    def push(self, fragment: str) -> list[dict[str, Any]]:
        """Consume one text fragment and return the events it releases."""
        if self.already_has_call or not _declared_names(self.tools):
            return [_text_event(fragment)]
        self._buffer += fragment
        return self._parse(final=False)

    def finish(self) -> list[dict[str, Any]]:
        """Release a final complete call, or all incomplete marker text."""
        if self.already_has_call or not _declared_names(self.tools):
            return self.abort()
        return self._parse(final=True)

    def abort(self) -> list[dict[str, Any]]:
        """Release buffered text verbatim when a structured call takes over."""
        if not self._buffer:
            return []
        out = [_text_event(self._buffer)]
        self._buffer = ""
        self._candidate = False
        return out

    def _parse(self, *, final: bool) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        while self._buffer:
            if self._candidate:
                status = self._parse_candidate(final=final)
                if status == "wait":
                    break
                events.extend(status)
                continue
            marker = self._buffer.find(_LLAMA3_OPEN)
            newline = self._buffer.find("\n")
            if marker < 0:
                if newline >= 0:
                    line = self._buffer[: newline + 1]
                    self._buffer = self._buffer[newline + 1 :]
                    if _llama3_marker_detected(line.rstrip("\r\n")):
                        _report_unparsed("Llama 3")
                    events.append(_text_event(line))
                    continue
                break
            line_start = self._buffer.rfind("\n", 0, marker) + 1
            prefix = self._buffer[line_start:marker]
            if prefix.strip(" \t\r"):
                end = self._buffer.find("\n", marker)
                if end < 0:
                    if not final:
                        break
                    end = len(self._buffer) - 1
                line = self._buffer[: end + 1]
                self._buffer = self._buffer[end + 1 :]
                _report_unparsed("Llama 3")
                events.append(_text_event(line))
                continue
            if line_start:
                events.append(_text_event(self._buffer[:line_start]))
                self._buffer = self._buffer[line_start:]
            self._candidate = True
        if final and self._buffer and not self._candidate:
            if _llama3_marker_detected(self._buffer):
                _report_unparsed("Llama 3")
            events.append(_text_event(self._buffer))
            self._buffer = ""
        return events

    def _parse_candidate(
        self, *, final: bool
    ) -> Literal["wait"] | list[dict[str, Any]]:
        marker = self._buffer.find(_LLAMA3_OPEN)
        raw_start = marker + len(_LLAMA3_OPEN)
        while raw_start < len(self._buffer) and self._buffer[raw_start].isspace():
            raw_start += 1
        if raw_start == len(self._buffer):
            if not final:
                return "wait"
            return self._invalid_line()
        try:
            value, value_end = self._decoder.raw_decode(self._buffer, raw_start)
        except (TypeError, ValueError):
            if not final:
                return "wait"
            return self._invalid_line()
        block_end = value_end
        while block_end < len(self._buffer) and self._buffer[block_end] in " \t\r":
            block_end += 1
        if block_end == len(self._buffer) and not final:
            return "wait"
        if block_end < len(self._buffer) and self._buffer[block_end] != "\n":
            return self._invalid_line()
        if block_end < len(self._buffer):
            block_end += 1
        block, self._buffer = self._buffer[:block_end], self._buffer[block_end:]
        self._candidate = False
        calls = _llama3_calls(value, _declared_names(self.tools), self._call_count)
        if calls is None:
            _report_unparsed("Llama 3")
            return [_text_event(block)]
        self._call_count += len(calls)
        return [event for call in calls for event in _call_events(call)]

    def _invalid_line(self) -> list[dict[str, Any]]:
        newline = self._buffer.find("\n")
        if newline < 0:
            line, self._buffer = self._buffer, ""
        else:
            line = self._buffer[: newline + 1]
            self._buffer = self._buffer[newline + 1 :]
        self._candidate = False
        _report_unparsed("Llama 3")
        return [_text_event(line)]


def rescue_llama3_text(
    text: str,
    tools: list[dict[str, Any]] | None,
    *,
    already_has_call: bool = False,
) -> RescueResult:
    """Rescue complete Llama 3 JSON calls written after ``<|python_tag|>``."""
    if already_has_call or not _declared_names(tools):
        return RescueResult(text)
    rescuer = Llama3StreamRescuer(tools)
    events = rescuer.push(text) + rescuer.finish()
    surviving = "".join(
        event["text"] for event in events if event["type"] == "text_delta"
    )
    calls: list[dict[str, Any]] = []
    for event in events:
        if event["type"] == "tool_call_start":
            calls.append(
                {
                    "type": "tool_call",
                    "tool_call_id": event["tool_call_id"],
                    "tool_name": event["tool_name"],
                    "tool_input": {},
                    "tool_type": "function",
                }
            )
        elif event["type"] == "tool_call_delta":
            calls[-1]["tool_input"] = json.loads(event["arguments_delta"])
    return RescueResult(surviving, calls)


_QWEN_FUNCTION_OPEN = "<function="
_QWEN_FUNCTION_CLOSE = "</function>"
_QWEN_PARAMETER_OPEN = "<parameter="
_QWEN_PARAMETER_CLOSE = "</parameter>"


def _qwen_marker_detected(text: str, *, minimum: int = 2) -> bool:
    if _OPEN in text:
        return True
    return any(
        len(text) - start >= minimum and _OPEN.startswith(text[start:])
        for start, char in enumerate(text)
        if char == "<"
    )


def _qwen_parameters(raw: str) -> dict[str, str] | None:
    arguments: dict[str, str] = {}
    position = 0
    while position < len(raw):
        while position < len(raw) and raw[position].isspace():
            position += 1
        if position == len(raw):
            break
        if not raw.startswith(_QWEN_PARAMETER_OPEN, position):
            return None
        key_start = position + len(_QWEN_PARAMETER_OPEN)
        key_end = raw.find(">", key_start)
        if key_end < 0:
            return None
        key = raw[key_start:key_end]
        if not key:
            return None
        value_start = key_end + 1
        value_end = raw.find(_QWEN_PARAMETER_CLOSE, value_start)
        if value_end < 0:
            return None
        value = raw[value_start:value_end]
        arguments[key] = value.removeprefix("\n").removesuffix("\n")
        position = value_end + len(_QWEN_PARAMETER_CLOSE)
    return arguments


def _parse_qwen_block(
    block: str, declared: set[str], occurrence: int = 0
) -> list[dict[str, Any]] | None:
    raw = block[block.index(_OPEN) + len(_OPEN) : block.rindex(_CLOSE)]
    calls: list[dict[str, Any]] = []
    position = 0
    while position < len(raw):
        while position < len(raw) and raw[position].isspace():
            position += 1
        if position == len(raw):
            break
        if not raw.startswith(_QWEN_FUNCTION_OPEN, position):
            return None
        name_start = position + len(_QWEN_FUNCTION_OPEN)
        name_end = raw.find(">", name_start)
        if name_end < 0:
            return None
        name = raw[name_start:name_end]
        if not name or name not in declared:
            return None
        body_start = name_end + 1
        body_end = raw.find(_QWEN_FUNCTION_CLOSE, body_start)
        if body_end < 0:
            return None
        arguments = _qwen_parameters(raw[body_start:body_end])
        if arguments is None:
            return None
        call = _parse_call(
            json.dumps({"name": name, "arguments": arguments}),
            declared,
            occurrence + len(calls),
        )
        if call is None:
            return None
        calls.append(call)
        position = body_end + len(_QWEN_FUNCTION_CLOSE)
    return calls or None


@dataclass
class Qwen3StreamRescuer:
    """Incremental parser for standalone Qwen3 XML tool-call blocks."""

    tools: list[dict[str, Any]] | None
    already_has_call: bool = False
    _buffer: str = ""
    _candidate: bool = False
    _call_count: int = 0

    def push(self, fragment: str) -> list[dict[str, Any]]:
        """Consume one text fragment and return the events it releases."""
        if self.already_has_call or not _declared_names(self.tools):
            return [_text_event(fragment)]
        self._buffer += fragment
        return self._parse(final=False)

    def finish(self) -> list[dict[str, Any]]:
        """Release a final complete call, or all incomplete marker text."""
        if self.already_has_call or not _declared_names(self.tools):
            return self.abort()
        return self._parse(final=True)

    def abort(self) -> list[dict[str, Any]]:
        """Release buffered text verbatim when a structured call takes over."""
        if not self._buffer:
            return []
        out = [_text_event(self._buffer)]
        self._buffer = ""
        self._candidate = False
        return out

    def _parse(self, *, final: bool) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        while self._buffer:
            if self._candidate:
                status = self._parse_candidate(final=final)
                if status == "wait":
                    break
                events.extend(status)
                continue
            marker = self._buffer.find(_OPEN)
            newline = self._buffer.find("\n")
            if marker < 0:
                if newline >= 0:
                    line = self._buffer[: newline + 1]
                    self._buffer = self._buffer[newline + 1 :]
                    if _qwen_marker_detected(line.rstrip("\r\n")):
                        _report_unparsed("Qwen3 XML")
                    events.append(_text_event(line))
                    continue
                break
            line_start = self._buffer.rfind("\n", 0, marker) + 1
            prefix = self._buffer[line_start:marker]
            if prefix.strip(" \t\r"):
                end = self._buffer.find("\n", marker)
                if end < 0:
                    if not final:
                        break
                    end = len(self._buffer) - 1
                line = self._buffer[: end + 1]
                self._buffer = self._buffer[end + 1 :]
                _report_unparsed("Qwen3 XML")
                events.append(_text_event(line))
                continue
            if line_start:
                events.append(_text_event(self._buffer[:line_start]))
                self._buffer = self._buffer[line_start:]
            self._candidate = True
        if final and self._buffer and not self._candidate:
            if _qwen_marker_detected(self._buffer):
                _report_unparsed("Qwen3 XML")
            events.append(_text_event(self._buffer))
            self._buffer = ""
        return events

    def _parse_candidate(
        self, *, final: bool
    ) -> Literal["wait"] | list[dict[str, Any]]:
        close = self._buffer.find(_CLOSE, len(_OPEN))
        if close < 0:
            if not final:
                return "wait"
            return self._invalid_block()
        close_end = close + len(_CLOSE)
        newline = self._buffer.find("\n", close_end)
        if newline < 0 and not final:
            return "wait"
        block_end = len(self._buffer) if newline < 0 else newline + 1
        if self._buffer[close_end:block_end].strip(" \t\r\n"):
            return self._invalid_block(block_end)
        block, self._buffer = self._buffer[:block_end], self._buffer[block_end:]
        self._candidate = False
        calls = _parse_qwen_block(block, _declared_names(self.tools), self._call_count)
        if calls is None:
            _report_unparsed("Qwen3 XML")
            return [_text_event(block)]
        self._call_count += len(calls)
        return [event for call in calls for event in _call_events(call)]

    def _invalid_block(self, end: int | None = None) -> list[dict[str, Any]]:
        if end is None:
            newline = self._buffer.find("\n")
            end = len(self._buffer) if newline < 0 else newline + 1
        block, self._buffer = self._buffer[:end], self._buffer[end:]
        self._candidate = False
        _report_unparsed("Qwen3 XML")
        return [_text_event(block)]


def rescue_qwen3_text(
    text: str,
    tools: list[dict[str, Any]] | None,
    *,
    already_has_call: bool = False,
) -> RescueResult:
    """Rescue complete Qwen3 XML calls from standalone assistant-text blocks."""
    if already_has_call or not _declared_names(tools):
        return RescueResult(text)
    rescuer = Qwen3StreamRescuer(tools)
    events = rescuer.push(text) + rescuer.finish()
    surviving = "".join(
        event["text"] for event in events if event["type"] == "text_delta"
    )
    calls: list[dict[str, Any]] = []
    for event in events:
        if event["type"] == "tool_call_start":
            calls.append(
                {
                    "type": "tool_call",
                    "tool_call_id": event["tool_call_id"],
                    "tool_name": event["tool_name"],
                    "tool_input": {},
                    "tool_type": "function",
                }
            )
        elif event["type"] == "tool_call_delta":
            calls[-1]["tool_input"] = json.loads(event["arguments_delta"])
    return RescueResult(surviving, calls)


_KIMI_SECTION_BEGIN = "<|tool_calls_section_begin|>"
_KIMI_SECTION_END = "<|tool_calls_section_end|>"
_KIMI_CALL_BEGIN = "<|tool_call_begin|>"
_KIMI_ARGUMENT_BEGIN = "<|tool_call_argument_begin|>"
_KIMI_CALL_END = "<|tool_call_end|>"
_KIMI_MARKERS = (
    _KIMI_SECTION_BEGIN,
    _KIMI_SECTION_END,
    _KIMI_CALL_BEGIN,
    _KIMI_ARGUMENT_BEGIN,
    _KIMI_CALL_END,
)
_KIMI_HEADER = re.compile(r"functions\.(.+):([0-9]+)")


def _kimi_marker_detected(text: str) -> bool:
    if any(marker in text for marker in _KIMI_MARKERS):
        return True
    return any(
        len(text) - start >= 2
        and any(marker.startswith(text[start:]) for marker in _KIMI_MARKERS)
        for start, char in enumerate(text)
        if char == "<"
    )


def _kimi_partial_marker_suffix(text: str) -> int:
    maximum = min(len(text), max(map(len, _KIMI_MARKERS)) - 1)
    for length in range(maximum, 0, -1):
        suffix = text[-length:]
        if any(
            marker != suffix and marker.startswith(suffix) for marker in _KIMI_MARKERS
        ):
            return length
    return 0


def _parse_kimi_section(
    block: str, declared: set[str], occurrence: int = 0
) -> list[dict[str, Any]] | None:
    raw = block[
        block.index(_KIMI_SECTION_BEGIN) + len(_KIMI_SECTION_BEGIN) : block.rindex(
            _KIMI_SECTION_END
        )
    ]
    calls: list[dict[str, Any]] = []
    position = 0
    while position < len(raw):
        while position < len(raw) and raw[position].isspace():
            position += 1
        if position == len(raw):
            break
        if not raw.startswith(_KIMI_CALL_BEGIN, position):
            return None
        header_start = position + len(_KIMI_CALL_BEGIN)
        argument_marker = raw.find(_KIMI_ARGUMENT_BEGIN, header_start)
        if argument_marker < 0:
            return None
        header = raw[header_start:argument_marker].strip()
        match = _KIMI_HEADER.fullmatch(header)
        if match is None:
            return None
        name = match.group(1)
        arguments_start = argument_marker + len(_KIMI_ARGUMENT_BEGIN)
        call_end = raw.find(_KIMI_CALL_END, arguments_start)
        if call_end < 0:
            return None
        try:
            arguments = json.loads(raw[arguments_start:call_end])
        except (TypeError, ValueError):
            return None
        if not isinstance(arguments, dict):
            return None
        call = _parse_call(
            json.dumps({"name": name, "arguments": arguments}),
            declared,
            occurrence + len(calls),
        )
        if call is None:
            return None
        calls.append(call)
        position = call_end + len(_KIMI_CALL_END)
    return calls or None


@dataclass
class KimiK2StreamRescuer:
    """Incremental parser for standalone Kimi K2 tool-call sections."""

    tools: list[dict[str, Any]] | None
    already_has_call: bool = False
    _buffer: str = ""
    _candidate: bool = False
    _call_count: int = 0

    def push(self, fragment: str) -> list[dict[str, Any]]:
        """Consume one text fragment and return the events it releases."""
        if self.already_has_call or not _declared_names(self.tools):
            return [_text_event(fragment)]
        self._buffer += fragment
        return self._parse(final=False)

    def finish(self) -> list[dict[str, Any]]:
        """Release a final complete section, or all incomplete marker text."""
        if self.already_has_call or not _declared_names(self.tools):
            return self.abort()
        return self._parse(final=True)

    def abort(self) -> list[dict[str, Any]]:
        """Release buffered text verbatim when a structured call takes over."""
        if not self._buffer:
            return []
        out = [_text_event(self._buffer)]
        self._buffer = ""
        self._candidate = False
        return out

    def _parse(self, *, final: bool) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        while self._buffer:
            if self._candidate:
                status = self._parse_section(final=final)
                if status == "wait":
                    break
                events.extend(status)
                continue
            marker = self._buffer.find(_KIMI_SECTION_BEGIN)
            if marker < 0:
                hold = 0 if final else _kimi_partial_marker_suffix(self._buffer)
                end = len(self._buffer) - hold
                if end:
                    text, self._buffer = self._buffer[:end], self._buffer[end:]
                    if _kimi_marker_detected(text):
                        _report_unparsed("Kimi K2")
                    events.append(_text_event(text))
                if final and self._buffer:
                    text, self._buffer = self._buffer, ""
                    if _kimi_marker_detected(text):
                        _report_unparsed("Kimi K2")
                    events.append(_text_event(text))
                break
            line_start = self._buffer.rfind("\n", 0, marker) + 1
            prefix = self._buffer[line_start:marker]
            if prefix.strip(" \t\r"):
                end = marker + len(_KIMI_SECTION_BEGIN)
                text, self._buffer = self._buffer[:end], self._buffer[end:]
                _report_unparsed("Kimi K2")
                events.append(_text_event(text))
                continue
            if line_start:
                events.append(_text_event(self._buffer[:line_start]))
                self._buffer = self._buffer[line_start:]
            self._candidate = True
        return events

    def _parse_section(self, *, final: bool) -> Literal["wait"] | list[dict[str, Any]]:
        close = self._buffer.find(_KIMI_SECTION_END, len(_KIMI_SECTION_BEGIN))
        if close < 0:
            if not final:
                return "wait"
            return self._invalid_section()
        close_end = close + len(_KIMI_SECTION_END)
        newline = self._buffer.find("\n", close_end)
        if newline < 0 and not final:
            return "wait"
        block_end = len(self._buffer) if newline < 0 else newline + 1
        if self._buffer[close_end:block_end].strip(" \t\r\n"):
            return self._invalid_section(block_end)
        block, self._buffer = self._buffer[:block_end], self._buffer[block_end:]
        self._candidate = False
        calls = _parse_kimi_section(
            block, _declared_names(self.tools), self._call_count
        )
        if calls is None:
            _report_unparsed("Kimi K2")
            return [_text_event(block)]
        self._call_count += len(calls)
        return [event for call in calls for event in _call_events(call)]

    def _invalid_section(self, end: int | None = None) -> list[dict[str, Any]]:
        if end is None:
            end = len(self._buffer)
        block, self._buffer = self._buffer[:end], self._buffer[end:]
        self._candidate = False
        _report_unparsed("Kimi K2")
        return [_text_event(block)]


def rescue_kimi_k2_text(
    text: str,
    tools: list[dict[str, Any]] | None,
    *,
    already_has_call: bool = False,
) -> RescueResult:
    """Rescue complete Kimi K2 calls from standalone assistant-text sections."""
    if already_has_call or not _declared_names(tools):
        return RescueResult(text)
    rescuer = KimiK2StreamRescuer(tools)
    events = rescuer.push(text) + rescuer.finish()
    surviving = "".join(
        event["text"] for event in events if event["type"] == "text_delta"
    )
    calls: list[dict[str, Any]] = []
    for event in events:
        if event["type"] == "tool_call_start":
            calls.append(
                {
                    "type": "tool_call",
                    "tool_call_id": event["tool_call_id"],
                    "tool_name": event["tool_name"],
                    "tool_input": {},
                    "tool_type": "function",
                }
            )
        elif event["type"] == "tool_call_delta":
            calls[-1]["tool_input"] = json.loads(event["arguments_delta"])
    return RescueResult(surviving, calls)


_XML_OPEN = "<function_calls>"
_XML_CLOSE = "</function_calls>"
_XML_INVOKE_OPEN = "<invoke"
_XML_INVOKE_CLOSE = "</invoke>"
_XML_PARAMETER_OPEN = "<parameter"
_XML_PARAMETER_CLOSE = "</parameter>"
_XML_MARKERS = (
    _XML_OPEN,
    _XML_CLOSE,
    _XML_INVOKE_OPEN,
    _XML_INVOKE_CLOSE,
    _XML_PARAMETER_OPEN,
    _XML_PARAMETER_CLOSE,
)


def _xml_marker_detected(text: str) -> bool:
    if any(marker in text for marker in _XML_MARKERS):
        return True
    return any(
        len(text) - start >= 2
        and any(marker.startswith(text[start:]) for marker in _XML_MARKERS)
        for start, char in enumerate(text)
        if char == "<"
    )


def _xml_partial_marker_suffix(text: str) -> int:
    maximum = min(len(text), max(map(len, _XML_MARKERS)) - 1)
    for length in range(maximum, 0, -1):
        suffix = text[-length:]
        if any(
            marker != suffix and marker.startswith(suffix) for marker in _XML_MARKERS
        ):
            return length
    return 0


def _xml_tag(raw: str, position: int, opening: str) -> tuple[str, int] | None:
    """Read one tag whose only attribute is ``name="value"``."""
    if not raw.startswith(opening, position):
        return None
    cursor = position + len(opening)
    if cursor >= len(raw) or raw[cursor] not in " \t\r\n":
        return None
    while cursor < len(raw) and raw[cursor].isspace():
        cursor += 1
    prefix = 'name="'
    if not raw.startswith(prefix, cursor):
        return None
    value_start = cursor + len(prefix)
    value_end = raw.find('"', value_start)
    if value_end < 0:
        return None
    name = raw[value_start:value_end]
    tag_end = raw.find(">", value_end + 1)
    if not name or tag_end < 0 or raw[value_end + 1 : tag_end].strip():
        return None
    return name, tag_end + 1


def _xml_parameters(raw: str, start: int, end: int) -> dict[str, str] | None:
    arguments: dict[str, str] = {}
    position = start
    while position < end:
        while position < end and raw[position].isspace():
            position += 1
        if position == end:
            break
        parameter = _xml_tag(raw, position, _XML_PARAMETER_OPEN)
        if parameter is None:
            return None
        key, value_start = parameter
        value_end = raw.find(_XML_PARAMETER_CLOSE, value_start, end)
        if value_end < 0:
            return None
        value = raw[value_start:value_end]
        arguments[key] = value.removeprefix("\n").removesuffix("\n")
        position = value_end + len(_XML_PARAMETER_CLOSE)
    return arguments


def _xml_invokes(
    raw: str, declared: set[str], occurrence: int = 0
) -> list[dict[str, Any]] | None:
    calls: list[dict[str, Any]] = []
    position = 0
    while position < len(raw):
        while position < len(raw) and raw[position].isspace():
            position += 1
        if position == len(raw):
            break
        invoke = _xml_tag(raw, position, _XML_INVOKE_OPEN)
        if invoke is None:
            return None
        name, body_start = invoke
        if name not in declared:
            return None
        body_end = raw.find(_XML_INVOKE_CLOSE, body_start)
        if body_end < 0:
            return None
        arguments = _xml_parameters(raw, body_start, body_end)
        if arguments is None:
            return None
        call = _parse_call(
            json.dumps({"name": name, "arguments": arguments}),
            declared,
            occurrence + len(calls),
        )
        if call is None:
            return None
        calls.append(call)
        position = body_end + len(_XML_INVOKE_CLOSE)
    return calls or None


@dataclass
class XmlInvokeStreamRescuer:
    """Incremental parser for standalone XML invoke tool-call blocks."""

    tools: list[dict[str, Any]] | None
    already_has_call: bool = False
    _buffer: str = ""
    _candidate: bool = False
    _call_count: int = 0

    def push(self, fragment: str) -> list[dict[str, Any]]:
        """Consume one text fragment and return the events it releases."""
        if self.already_has_call or not _declared_names(self.tools):
            return [_text_event(fragment)]
        self._buffer += fragment
        return self._parse(final=False)

    def finish(self) -> list[dict[str, Any]]:
        """Release a final complete block, or all incomplete marker text."""
        if self.already_has_call or not _declared_names(self.tools):
            return self.abort()
        return self._parse(final=True)

    def abort(self) -> list[dict[str, Any]]:
        """Release buffered text verbatim when a structured call takes over."""
        if not self._buffer:
            return []
        out = [_text_event(self._buffer)]
        self._buffer = ""
        self._candidate = False
        return out

    def _parse(self, *, final: bool) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        while self._buffer:
            if self._candidate:
                status = self._parse_block(final=final)
                if status == "wait":
                    break
                events.extend(status)
                continue
            marker = self._buffer.find(_XML_OPEN)
            if marker < 0:
                hold = 0 if final else _xml_partial_marker_suffix(self._buffer)
                end = len(self._buffer) - hold
                if end:
                    text, self._buffer = self._buffer[:end], self._buffer[end:]
                    if _xml_marker_detected(text):
                        _report_unparsed("XML invoke")
                    events.append(_text_event(text))
                if final and self._buffer:
                    text, self._buffer = self._buffer, ""
                    if _xml_marker_detected(text):
                        _report_unparsed("XML invoke")
                    events.append(_text_event(text))
                break
            line_start = self._buffer.rfind("\n", 0, marker) + 1
            prefix = self._buffer[line_start:marker]
            if prefix.strip(" \t\r"):
                end = marker + len(_XML_OPEN)
                text, self._buffer = self._buffer[:end], self._buffer[end:]
                _report_unparsed("XML invoke")
                events.append(_text_event(text))
                continue
            if line_start:
                events.append(_text_event(self._buffer[:line_start]))
                self._buffer = self._buffer[line_start:]
            self._candidate = True
        return events

    def _parse_block(self, *, final: bool) -> Literal["wait"] | list[dict[str, Any]]:
        close = self._buffer.find(_XML_CLOSE, len(_XML_OPEN))
        if close < 0:
            if not final:
                return "wait"
            return self._invalid_block()
        close_end = close + len(_XML_CLOSE)
        newline = self._buffer.find("\n", close_end)
        if newline < 0 and not final:
            return "wait"
        block_end = len(self._buffer) if newline < 0 else newline + 1
        if self._buffer[close_end:block_end].strip(" \t\r\n"):
            return self._invalid_block(block_end)
        block, self._buffer = self._buffer[:block_end], self._buffer[block_end:]
        self._candidate = False
        raw = block[block.index(_XML_OPEN) + len(_XML_OPEN) : block.rindex(_XML_CLOSE)]
        calls = _xml_invokes(raw, _declared_names(self.tools), self._call_count)
        if calls is None:
            _report_unparsed("XML invoke")
            return [_text_event(block)]
        self._call_count += len(calls)
        return [event for call in calls for event in _call_events(call)]

    def _invalid_block(self, end: int | None = None) -> list[dict[str, Any]]:
        if end is None:
            end = len(self._buffer)
        block, self._buffer = self._buffer[:end], self._buffer[end:]
        self._candidate = False
        _report_unparsed("XML invoke")
        return [_text_event(block)]


def rescue_xml_invoke_text(
    text: str,
    tools: list[dict[str, Any]] | None,
    *,
    already_has_call: bool = False,
) -> RescueResult:
    """Rescue complete XML invoke calls from standalone assistant-text blocks."""
    if already_has_call or not _declared_names(tools):
        return RescueResult(text)
    rescuer = XmlInvokeStreamRescuer(tools)
    events = rescuer.push(text) + rescuer.finish()
    surviving = "".join(
        event["text"] for event in events if event["type"] == "text_delta"
    )
    calls: list[dict[str, Any]] = []
    for event in events:
        if event["type"] == "tool_call_start":
            calls.append(
                {
                    "type": "tool_call",
                    "tool_call_id": event["tool_call_id"],
                    "tool_name": event["tool_name"],
                    "tool_input": {},
                    "tool_type": "function",
                }
            )
        elif event["type"] == "tool_call_delta":
            calls[-1]["tool_input"] = json.loads(event["arguments_delta"])
    return RescueResult(surviving, calls)


_JSON_FENCE_MARKER = "```json"
_JSON_FENCE_CLOSE = "```"
_JSON_FENCE_RE = re.compile(r"```[jJ][sS][oO][nN]")
_JSON_FENCE_MIN_DETECT = 4


def _json_fence_marker_detected(text: str) -> bool:
    if _JSON_FENCE_RE.search(text):
        return True
    marker = _JSON_FENCE_MARKER
    for start, char in enumerate(text):
        if char != "`":
            continue
        end = start
        while (
            end < len(text)
            and end - start < len(marker)
            and text[end].lower() == marker[end - start]
        ):
            end += 1
        if end - start >= _JSON_FENCE_MIN_DETECT:
            return True
    return False


def _parse_json_fence_value(
    value: Any, declared: set[str], occurrence: int = 0
) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    if "name" not in value or "arguments" not in value:
        return None
    name = value["name"]
    arguments = value["arguments"]
    if not isinstance(name, str) or name not in declared:
        return None
    if not isinstance(arguments, dict):
        return None
    return _parse_call(
        json.dumps({"name": name, "arguments": arguments}), declared, occurrence
    )


@dataclass
class JsonFenceStreamRescuer:
    """Incremental parser for fenced JSON tool-call blocks."""

    tools: list[dict[str, Any]] | None
    already_has_call: bool = False
    _buffer: str = ""
    _candidate: bool = False
    _call_count: int = 0
    _decoder: json.JSONDecoder = field(default_factory=json.JSONDecoder, init=False)

    def push(self, fragment: str) -> list[dict[str, Any]]:
        """Consume one text fragment and return the events it releases."""
        if self.already_has_call or not _declared_names(self.tools):
            return [_text_event(fragment)]
        self._buffer += fragment
        return self._parse(final=False)

    def finish(self) -> list[dict[str, Any]]:
        """Release a final complete block, or all incomplete marker text."""
        if self.already_has_call or not _declared_names(self.tools):
            return self.abort()
        return self._parse(final=True)

    def abort(self) -> list[dict[str, Any]]:
        """Release buffered text verbatim when a structured call takes over."""
        if not self._buffer:
            return []
        out = [_text_event(self._buffer)]
        self._buffer = ""
        self._candidate = False
        return out

    def _parse(self, *, final: bool) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        while self._buffer:
            if self._candidate:
                status = self._parse_block(final=final)
                if status == "wait":
                    break
                events.extend(status)
                continue
            match = _JSON_FENCE_RE.search(self._buffer)
            if match is None:
                if final:
                    text, self._buffer = self._buffer, ""
                else:
                    newline = self._buffer.rfind("\n")
                    if newline < 0:
                        break
                    text, self._buffer = (
                        self._buffer[: newline + 1],
                        self._buffer[newline + 1 :],
                    )
                if _json_fence_marker_detected(text):
                    _report_unparsed("JSON fence")
                events.append(_text_event(text))
                break
            marker = match.start()
            line_start = self._buffer.rfind("\n", 0, marker) + 1
            prefix = self._buffer[line_start:marker]
            if prefix.strip(" \t\r"):
                end = self._buffer.find("\n", marker)
                if end < 0:
                    if not final:
                        break
                    end = len(self._buffer) - 1
                line = self._buffer[: end + 1]
                self._buffer = self._buffer[end + 1 :]
                _report_unparsed("JSON fence")
                events.append(_text_event(line))
                continue
            if line_start:
                events.append(_text_event(self._buffer[:line_start]))
                self._buffer = self._buffer[line_start:]
            self._candidate = True
        return events

    def _parse_block(self, *, final: bool) -> Literal["wait"] | list[dict[str, Any]]:
        match = _JSON_FENCE_RE.search(self._buffer)
        if match is None:
            return self._invalid_block()
        marker_end = match.end()
        newline = self._buffer.find("\n", marker_end)
        if newline < 0:
            if not final:
                return "wait"
            return self._invalid_block()
        if self._buffer[marker_end:newline].strip(" \t\r"):
            return self._invalid_block(newline + 1)
        position = newline + 1
        while position < len(self._buffer) and self._buffer[position].isspace():
            position += 1
        if position == len(self._buffer):
            if not final:
                return "wait"
            return self._invalid_block()
        try:
            value, value_end = self._decoder.raw_decode(self._buffer, position)
        except (TypeError, ValueError):
            if not final:
                return "wait"
            return self._invalid_block()
        block_end = self._closing_end(value_end, final=final)
        if block_end == "wait":
            return "wait"
        if block_end is None:
            return self._invalid_block()
        block, self._buffer = self._buffer[:block_end], self._buffer[block_end:]
        self._candidate = False
        call = _parse_json_fence_value(
            value, _declared_names(self.tools), self._call_count
        )
        if call is None:
            _report_unparsed("JSON fence")
            return [_text_event(block)]
        self._call_count += 1
        return _call_events(call)

    def _closing_end(
        self, value_end: int, *, final: bool
    ) -> int | Literal["wait"] | None:
        """Find the closing fence after the JSON value, or wait/fail."""
        close = value_end
        while close < len(self._buffer) and self._buffer[close].isspace():
            close += 1
        if close == len(self._buffer):
            return "wait" if not final else None
        if not self._buffer.startswith(_JSON_FENCE_CLOSE, close):
            if not final and _JSON_FENCE_CLOSE.startswith(self._buffer[close:]):
                return "wait"
            return None
        close_end = close + len(_JSON_FENCE_CLOSE)
        tail_newline = self._buffer.find("\n", close_end)
        if tail_newline < 0:
            if self._buffer[close_end:].strip(" \t\r"):
                return "wait" if not final else None
            return "wait" if not final else len(self._buffer)
        if self._buffer[close_end:tail_newline].strip(" \t\r"):
            return None
        return tail_newline + 1

    def _invalid_block(self, end: int | None = None) -> list[dict[str, Any]]:
        if end is None:
            newline = self._buffer.find("\n")
            end = len(self._buffer) if newline < 0 else newline + 1
        block, self._buffer = self._buffer[:end], self._buffer[end:]
        self._candidate = False
        _report_unparsed("JSON fence")
        return [_text_event(block)]


def rescue_json_fence_text(
    text: str,
    tools: list[dict[str, Any]] | None,
    *,
    already_has_call: bool = False,
) -> RescueResult:
    """Rescue complete fenced JSON calls from standalone assistant-text blocks."""
    if already_has_call or not _declared_names(tools):
        return RescueResult(text)
    rescuer = JsonFenceStreamRescuer(tools)
    events = rescuer.push(text) + rescuer.finish()
    surviving = "".join(
        event["text"] for event in events if event["type"] == "text_delta"
    )
    calls: list[dict[str, Any]] = []
    for event in events:
        if event["type"] == "tool_call_start":
            calls.append(
                {
                    "type": "tool_call",
                    "tool_call_id": event["tool_call_id"],
                    "tool_name": event["tool_name"],
                    "tool_input": {},
                    "tool_type": "function",
                }
            )
        elif event["type"] == "tool_call_delta":
            calls[-1]["tool_input"] = json.loads(event["arguments_delta"])
    return RescueResult(surviving, calls)
